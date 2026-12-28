# cuFINUFFT (FINUFFT.jl's wrapper of cufinufft_jll, or a local build through the preference
# `libcufinufft_path` of cufinufft_jll) on an Nvidia GPU, data on the device. FINUFFT's conventions as
# in finufft.jl: x = 2πk, modes in increasing order, type 2 with iflag -1 the NFFT, type 1 with
# iflag +1 its adjoint, batches through ntrans. The task's `lib_opts` sets options of
# cufinufft_opts as "name=value;…" (e.g. "gpu_method=2;upsampfac=1.25"); the suite `cuda` runs every
# combination, so that the best one per case can be taken. A direction for which the library rejects
# the method (FINUFFT_ERR_METHOD_NOTVALID, e.g. a spreading method for the interpolation) runs with
# the library's default method; `lib_opts_used` records what each direction ran with. A tolerance
# below the library's floor (2.6: FINUFFT_ERR_TOL_TOO_SMALL; 2.5 only warns) is doubled until
# accepted (`tol_used`); every other error ends the task.
#
# cuFINUFFT runs on CUDA's legacy default stream (no gpu_stream is set), which CUDA.synchronize()
# (CUDA.jl's task stream) does not wait for: `sync` synchronises the whole device.
import FINUFFT, cufinufft_jll, CUDA

supports(task) = task["transform"] == "nfft" ? nothing : "cuFINUFFT is benchmarked for the NFFT only"

function lib_opts(task)
  kw = Dict{Symbol,Any}()
  for item in split(get(task, "lib_opts", ""), ";"; keepempty=false)
    k, v = strip.(split(item, "="; limit=2))
    kw[Symbol(k)] = something(tryparse(Int, v), tryparse(Float64, v), v)
  end
  kw
end

const ERR_METHOD_NOTVALID = 17
const ERR_TOL_TOO_SMALL = 26
const OPTS_USED = Ref("")

function plan(prob, tol)
  T = prob.T; L = size(prob.y, 2)
  x = ntuple(d -> CUDA.CuArray(T(2π) .* prob.k[d, :]), size(prob.k, 1))
  opts = lib_opts(prob.task)
  plans = []; used = String[]
  try
    for (name, type, iflag) in (("trafo", 2, -1), ("adj", 1, 1))
      o = copy(opts); e = tol
      p = nothing
      while p === nothing
        try
          p = FINUFFT.cufinufft_makeplan(type, collect(prob.N), iflag, L, e; dtype=T, modeord=0, o...)
        catch err
          err isa FINUFFT.FINUFFTError || rethrow()
          if err.errno == ERR_METHOD_NOTVALID && haskey(o, :gpu_method)
            delete!(o, :gpu_method)
          elseif err.errno == ERR_TOL_TOO_SMALL && e < 0.25
            e *= 2
          else
            rethrow()
          end
        end
      end
      push!(plans, p)
      FINUFFT.cufinufft_setpts!(p, x...)
      TOL_USED[] = max(isnan(TOL_USED[]) ? e : TOL_USED[], e)
      push!(used, name * ": " * join(["$k=$v" for (k, v) in sort(collect(o))], ";"))
    end
  catch
    foreach(FINUFFT.cufinufft_destroy!, plans)
    rethrow()
  end
  OPTS_USED[] = join(used, " | ")
  (plans[1], plans[2])
end
trafo!(p, out, x) = FINUFFT.cufinufft_exec!(p[1], x, out)
adjoint!(p, out, y) = FINUFFT.cufinufft_exec!(p[2], y, out)
release!(p) = foreach(FINUFFT.cufinufft_destroy!, p)
upload(x) = CUDA.CuArray(x)
tohost(x) = Array(x)
sync() = CUDA.device_synchronize()
params(p) = Dict{String,Any}("fft_backend" => "cuFFT $(CUDA.CUFFT.version())", "lib_opts_used" => OPTS_USED[])

function libinfo()
  lib = cufinufft_jll.libcufinufft_path
  src, build = build_of(lib)
  m = isempty(src) ? nothing : match(r"project\(FINUFFT VERSION ([0-9.]+)", read(joinpath(src, "CMakeLists.txt"), String))
  version = isempty(src) ? "cuFINUFFT $(pkgversion(cufinufft_jll))" :
            "cuFINUFFT " * (m === nothing ? "?" : m[1]) * " (" * basename(src) * ")"
  Dict{String,Any}("version" => version, "wrapper" => "FINUFFT.jl $(pkgversion(FINUFFT))", "library" => lib,
                   "build" => build * ", CUDA.jl $(pkgversion(CUDA))")
end

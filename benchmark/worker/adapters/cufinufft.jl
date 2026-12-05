# cuFINUFFT (FINUFFT.jl's wrapper of cufinufft_jll, or a local build through the preference
# `libcufinufft_path` of cufinufft_jll) on an Nvidia GPU, data on the device. FINUFFT's conventions as
# in finufft.jl: x = 2πk, modes in increasing order, type 2 with iflag -1 the NFFT, type 1 with
# iflag +1 its adjoint, batches through ntrans. The task's `lib_opts` sets options of
# cufinufft_opts as "name=value;…" (e.g. "gpu_method=2;upsampfac=1.25"); the suite `cuda` runs every
# combination that the library version offers, so that the best one per case can be taken.
# Tolerances below cuFINUFFT's floor are raised as in finufft.jl.
import FINUFFT, cufinufft_jll, CUDA

function supports(task)
  task["transform"] == "nfft" || return "cuFINUFFT is benchmarked for the NFFT only"
  get(lib_opts(task), :gpu_method, 1) == 3 && library_version() < v"2.6" &&
    return "gpu_method 3 (output driven) needs cuFINUFFT 2.6"
  nothing
end
library_version() = VersionNumber(match(r"([0-9]+\.[0-9]+\.[0-9]+)", libinfo()["version"])[1])

function lib_opts(task)
  kw = Dict{Symbol,Any}()
  for item in split(get(task, "lib_opts", ""), ";"; keepempty=false)
    k, v = strip.(split(item, "="; limit=2))
    kw[Symbol(k)] = something(tryparse(Int, v), tryparse(Float64, v), v)
  end
  (; kw...)
end

function plan(prob, tol)
  T = prob.T; L = size(prob.y, 2)
  x = ntuple(d -> CUDA.CuArray(T(2π) .* prob.k[d, :]), size(prob.k, 1))
  opts = lib_opts(prob.task)
  while true
    plans = []
    try
      for (type, iflag) in ((2, -1), (1, 1))
        p = FINUFFT.cufinufft_makeplan(type, collect(prob.N), iflag, L, tol; dtype=T, modeord=0, opts...)
        push!(plans, p)
        FINUFFT.cufinufft_setpts!(p, x...)
      end
      TOL_USED[] = tol
      return (plans[1], plans[2])
    catch e
      foreach(FINUFFT.cufinufft_destroy!, plans)
      tol < 0.25 || throw(Unsupported("tolerance below cuFINUFFT's floor: " * first(sprint(showerror, e), 100)))
      tol *= 2
    end
  end
end
trafo!(p, out, x) = FINUFFT.cufinufft_exec!(p[1], x, out)
adjoint!(p, out, y) = FINUFFT.cufinufft_exec!(p[2], y, out)
release!(p) = foreach(FINUFFT.cufinufft_destroy!, p)
upload(x) = CUDA.CuArray(x)
tohost(x) = Array(x)
sync() = CUDA.synchronize()
params(p) = Dict{String,Any}("fft_backend" => "cuFFT $(CUDA.CUFFT.version())")

function libinfo()
  lib = cufinufft_jll.libcufinufft_path
  src, build = build_of(lib)
  m = isempty(src) ? nothing : match(r"project\(FINUFFT VERSION ([0-9.]+)", read(joinpath(src, "CMakeLists.txt"), String))
  version = isempty(src) ? "cuFINUFFT $(pkgversion(cufinufft_jll))" :
            "cuFINUFFT " * (m === nothing ? "?" : m[1]) * " (" * basename(src) * ")"
  Dict{String,Any}("version" => version, "wrapper" => "FINUFFT.jl $(pkgversion(FINUFFT))", "library" => lib,
                   "build" => build * ", CUDA.jl $(pkgversion(CUDA))")
end

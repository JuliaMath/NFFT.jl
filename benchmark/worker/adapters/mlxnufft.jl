# mlx-nufft (Python, MLX on Apple GPUs, Float32) through PythonCall, with the Python interpreter in
# the environment variable MLX_NUFFT_PYTHON (a Python with `pip install mlx-nufft`). FINUFFT's
# conventions: x = 2πk, modes in increasing order; type 2 with isign −1 is the NFFT, type 1 with
# isign +1 its adjoint. The data stay on the GPU as MLX arrays: the inner plans of `mlx_nufft.Plan`
# are called with `return_np = False`, since `Plan.execute` copies through NumPy both ways. MLX
# evaluates lazily: `sync` evaluates the results of all calls since the last one (with several
# calls per synchronisation, every call is computed; mlx-nufft 0.3.3 also evaluates inside
# `execute`).
const PYEXE = get(ENV, "MLX_NUFFT_PYTHON", "")
if !isempty(PYEXE)
  ENV["JULIA_CONDAPKG_BACKEND"] = "Null"
  ENV["JULIA_PYTHONCALL_EXE"] = PYEXE
  import PythonCall
end

supports(task) = isempty(PYEXE) ? "set MLX_NUFFT_PYTHON to a Python with mlx-nufft" :
                 task["transform"] != "nfft" ? "only the NFFT" :
                 task["T"] != "Float32" ? "mlx-nufft runs in Float32" :
                 get(task, "L", 1) != 1 ? "no batches in this adapter" : nothing

py(name) = PythonCall.pyimport(name)
mutable struct MLX                       # an MLX array, replaced by every transform
  a::Any
end
Base.similar(::MLX) = MLX(nothing)
const PENDING = Any[]

upload(x) = MLX(py("mlx.core").array(py("numpy").asarray(ComplexF32.(x))))
tohost(x::MLX) = PythonCall.pyconvert(Array, py("numpy").array(x.a))
sync() = isempty(PENDING) || (py("mlx.core").eval(PENDING...); empty!(PENDING))

function plan(prob, tol)
  m = py("mlx_nufft"); np = py("numpy")
  N = Tuple(prob.N)
  xs = [np.asarray(Float32.(2π .* prob.k[d, :])) for d in axes(prob.k, 1)]
  p2 = m.Plan(2, N; eps=tol, isign=-1, dtype="complex64"); p2.setpts(xs...)
  p1 = m.Plan(1, N; eps=tol, isign=1, dtype="complex64"); p1.setpts(xs...)
  (p2, p1)
end
trafo!(p, out, x) = (out.a = p[1]._plan.execute(x.a; return_np=false); push!(PENDING, out.a); out)
adjoint!(p, out, y) = (out.a = p[2]._plan.execute(y.a; return_np=false); push!(PENDING, out.a); out)

params(p) = Dict{String,Any}("W" => PythonCall.pyconvert(Int, p[1]._plan.w),
                             "sigma" => PythonCall.pyconvert(Float64, p[1]._plan.sigma), "window" => "ES",
                             "fft_backend" => "MLX FFT")

# The version of the package and, if it was installed from a git checkout, its commit (PEP 610).
function libinfo()
  isempty(PYEXE) && return Dict{String,Any}()
  md = py("importlib.metadata")
  url = PythonCall.pyconvert(Union{Nothing,String}, md.distribution("mlx-nufft").read_text("direct_url.json"))
  commit = url === nothing ? nothing : match(r"\"commit_id\":\s*\"([0-9a-f]{7})", url)
  Dict{String,Any}("version" => "mlx-nufft " * PythonCall.pyconvert(String, py("mlx_nufft").__version__) *
                                (commit === nothing ? "" : " (" * commit[1] * ")"),
                   "wrapper" => "PythonCall $(pkgversion(PythonCall))", "library" => PYEXE,
                   "build" => "MLX " * PythonCall.pyconvert(String, py("mlx.core").__version__))
end

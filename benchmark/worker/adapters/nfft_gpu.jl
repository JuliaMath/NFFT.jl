# NFFT.jl on a GPU, included by nfft_metal.jl and nfft_cuda.jl after they define `AT` (the array
# type), `sync()`, `DEVICE` (the GPU package) and `VENDOR_FFT` (the name of its FFT). Plans with
# `storage = AT`, data on the device. The task's `fft_backend` is "FFTL" (the default) or "vendor"
# (`AbstractFFTsBackend()`, the GPU package's FFT).
import NFFT, AbstractNFFTs, FFTL, AbstractFFTs
using LinearAlgebra: mul!

fft_kw(task) = get(task, "fft_backend", "FFTL") == "vendor" ? (; fft = NFFT.AbstractFFTsBackend()) :
               (; fft = NFFT.FFTLBackend())

function plan(prob, tol)
  D = length(prob.N); L = size(prob.y, 2)
  N = L == 1 ? prob.N : (prob.N..., L)
  kw = fft_kw(prob.task)
  haskey(prob.task, "sigma_req") ||
    return AbstractNFFTs.plan_nfft(NFFT.backend(), prob.k, N; reltol=tol, dims=1:D, storage=AT, kw...)
  e = smallest_width(prob.task["sigma_req"], tol, prob.N, eltype(prob.k))
  AbstractNFFTs.plan_nfft(NFFT.backend(), prob.k, N; reltol=tol, dims=1:D, storage=AT,
                          window=e.window, W=e.W, σ=e.σ, kw...)
end

# as in nfft.jl: the smallest W that reaches tol at the tabulated σ nearest to σ
function smallest_width(σ, tol, N, ::Type{T}) where {T}
  cands = NFFT.kernel_candidates(:auto, nothing, σ, T)
  ok = filter(e -> NFFT.predicted_error(e, Tuple(N), T) <= tol, cands)
  isempty(ok) && throw(Unsupported("no W reaches tol at σ = $σ"))
  argmin(e -> (e.W, NFFT.predicted_error(e, Tuple(N), T)), ok)
end
trafo!(p, out, x) = mul!(out, p, x)
adjoint!(p, out, y) = mul!(out, adjoint(p), y)
upload(x) = AT(x)
tohost(x) = Array(x)

fft_name(b) = b isa NFFT.AbstractFFTsBackend ? VENDOR_FFT : "FFTL $(pkgversion(FFTL))"
fft_label(task) = get(task, "fft_backend", "FFTL") == "vendor" ? VENDOR_FFT * ", in place" :
                  "FFTL $(pkgversion(FFTL)), out of place"

# W, σ, the grid, the FFT, the batch strategy and the cost model's prediction of trafo + adjoint (s)
function params(p)
  q = NFFT.parameters(p); N = p.N[p.dims]; g = collect(NFFT.grid_size(q.σ, N, q.W))
  Dict{String,Any}("W" => q.W, "sigma" => q.σ, "window" => string(nameof(typeof(q.window))), "grid" => g,
                   "fft_backend" => fft_name(p.fft), "strategy" => string(p.strategy),
                   "t_model" => 1e-3 * NFFT.predicted_cost(AT, real(eltype(p)), q.W, prod(g), size(p.k, 2), length(N)))
end

# The FFT alone (worker's measure_fft): FFTL out of place with mul! on the random array; the
# vendor's FFT in place, as NFFT.jl runs it. An in-place plan is timed on an array of zeros (repeated
# transforms of the data would grow it to overflow; the time does not depend on the values) and
# checked on the data first.
function fft_plans(x, task)
  if get(task, "fft_backend", "FFTL") == "vendor"
    pf = AbstractFFTs.plan_fft!(similar(x)); pb = AbstractFFTs.plan_bfft!(similar(x))
    check = (pf * copy(x), pb * copy(x))
    z = fill!(similar(x), 0)
    return (() -> pf * z, () -> pb * z, check)
  end
  pf = FFTL.plan_fft(x); pb = FFTL.plan_bfft(x)
  yf = similar(x); yb = similar(x)
  (() -> mul!(yf, pf, x), () -> mul!(yb, pb, x), nothing)
end

libinfo() = Dict{String,Any}("version" => "NFFT.jl $(pkgversion(NFFT))", "library" => dirname(dirname(pathof(NFFT))),
                             "build" => "Julia $(VERSION), $(nameof(DEVICE)).jl $(pkgversion(DEVICE)), FFTL $(pkgversion(FFTL))")

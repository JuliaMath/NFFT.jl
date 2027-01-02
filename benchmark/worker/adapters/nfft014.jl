# NFFT.jl 0.14, the last release before the rewrite (0.15): NFFT only.
import NFFT, FFTW
using LinearAlgebra: mul!

supports(task) = task["transform"] == "nfft" ? nothing : "NFFT.jl 0.14 has no fast $(task["transform"])"

function plan(prob, tol)
  D = length(prob.N); L = size(prob.y, 2)
  N = L == 1 ? prob.N : (prob.N..., L)
  NFFT.plan_nfft(prob.k, N; reltol=tol, dims=1:D, fftflags=FFTW.ESTIMATE)
end
trafo!(p, out, x) = mul!(out, p, x)
adjoint!(p, out, y) = mul!(out, adjoint(p), y)
params(p) = Dict{String,Any}("W" => 2p.params.m, "sigma" => p.params.σ, "fft_backend" => "FFTW $(pkgversion(FFTW)) ESTIMATE")

libinfo() = Dict{String,Any}("version" => "NFFT.jl $(pkgversion(NFFT))", "library" => dirname(dirname(pathof(NFFT))),
                             "build" => "Julia $(VERSION), FFTW.jl $(pkgversion(FFTW))")
fft_backend(p) = "FFTW $(pkgversion(FFTW)) ESTIMATE"

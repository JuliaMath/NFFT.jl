# # Add an FFT Backend
#
# This guide shows how to run the plans of NFFT.jl on the CPU with another FFT. An FFT backend is a
# subtype of [`AbstractFFTBackend`](@ref) with a method that plans transforms along one dimension
# of an array view. The example multiplies with the matrix of the discrete Fourier transform.
#
# ## Define the backend
#
# [`NFFT.pass_plan`](@ref) gets the direction as `Val(-1)` (forward) or `Val(1)` (unnormalized
# backward), the view `v` and the dimension `d`:

using NFFT, LinearAlgebra

struct MatrixFFT <: AbstractFFTBackend end

struct MatrixPass{C}
  F::Matrix{C}
  d::Int
end

function NFFT.pass_plan(::MatrixFFT, ::Val{K}, v::AbstractArray{C}, d) where {K,C}
  n = size(v, d)
  MatrixPass{C}([cispi(2K * mod(j * l, n) / n) for j in 0:n-1, l in 0:n-1], d)
end

# A plan that works in place is applied with `plan * v` and needs nothing else. For other plans the
# package defines how they are applied. The transform must overwrite `v`:

function NFFT.apply_pass!(p::MatrixPass, v)
  v .= mapslices(x -> p.F * x, v; dims=p.d)
  nothing
end

# ## Use the backend

k = rand(2, 100) .- 0.5
f = randn(ComplexF64, 16, 16)
p = plan_nfft(k, size(f); fft=MatrixFFT())
p * f ≈ plan_nfft(k, size(f)) * f

# The other transforms take the same option. NFFT.jl runs the passes in parallel itself, so the FFT
# should use one thread per plan. If its planner has a setting for the number of threads,
# a method of [`NFFT.planning`](@ref) applies it while the plans are made.

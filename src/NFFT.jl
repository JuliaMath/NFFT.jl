module NFFT

using LinearAlgebra
using FFTL
using StaticArrays
using Reexport

@reexport using AbstractNFFTs
using AbstractNFFTs: AdjointPlan

export NFFTBackend, NFFTPlan, NFCTPlan, NFSTPlan, RNFFTPlan, NNFFTPlan, NDFTPlan, NDCTPlan, NDSTPlan, NNDFTPlan
export AbstractWindow, KaiserBessel, ExpSemicircle, CustomWindow
export AbstractFFTBackend, FFTWBackend, FFTABackend, FFTLBackend, AbstractFFTsBackend

# `public` needs Julia 1.11
VERSION >= v"1.11" && eval(Meta.parse("public activate!, backend, parameters, calibrate_cost, set_cost_model!, " *
                                      "pass_plan, apply_pass!, planning"))

"""
    NFFTBackend()

The AbstractNFFTs backend of NFFT.jl. Activated when the package is loaded and no backend is
active; activate it with `NFFT.activate!()`.
"""
struct NFFTBackend <: AbstractNFFTBackend end
activate!() = AbstractNFFTs.set_active_backend!(NFFTBackend())
backend() = NFFTBackend()

include("util.jl")
include("team.jl")
include("windows.jl")
include("simd.jl")
include("kernel.jl")
include("geometry.jl")
include("binning.jl")
include("fft.jl")
include("resampling.jl")
include("correction.jl")
include("parameters.jl")
include("batch.jl")
include("plan.jl")
include("ablation.jl")
include("real.jl")
include("rnfft.jl")
include("plans.jl")
include("nnfft.jl")
include("direct.jl")
include("precompile.jl")

function __init__()
  ismissing(AbstractNFFTs.active_backend()) && activate!()
end

end

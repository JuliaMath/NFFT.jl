using Test
using NFFT
using Random
using LinearAlgebra
using Zygote
using NFFTTools
using SparseArrays
using FFTA

# Contract tests of the AbstractNFFTs interface (implementation-independent), then NFFT.jl's own
# behaviour, then NFFTTools, the GPU code on the CPU and Aqua. The tests on GPU devices run
# separately (test/gpu/run.jl, on Buildkite).
include("contract.jl")

# NFFT_TEST_FULL=false (CI jobs other than ubuntu / Julia 1) leaves out what mostly compiles: Float128
# and most of Double64, the GPU code with AbstractFFTs on JLArrays, Enzyme.
const FULL_TESTS = get(ENV, "NFFT_TEST_FULL", "true") != "false"

nfft_plan(k, N; kwargs...) = plan_nfft(NFFT.backend(), k, N; kwargs...)

@testset "NFFT" begin
  @testset "contract Float64" begin contract_tests(nfft_plan; T=Float64) end
  @testset "contract Float32" begin contract_tests(nfft_plan; T=Float32) end
  include("interface.jl")
  include("plan.jl")
  include("worstcase.jl")
  include("batch.jl")
  include("real.jl")
  include("rnfft.jl")
  include("nnfft.jl")
  include("highdim.jl")
  include("stages.jl")
  include("balance.jl")
  include("kernel.jl")
  include("team.jl")
  include("ablation.jl")
  include("stability.jl")
  include("fftbackend.jl")
  fft_backend_tests(FFTLBackend())
  fft_backend_tests(FFTABackend())
  include("precision.jl")
  include("issues.jl")
  include("chainrules.jl")
  FULL_TESTS && include("enzyme.jl")
  include("samplingDensity.jl")
  include("testToeplitz.jl")
end

# The GPU code on the CPU (JLArrays); the GPU devices run in test/gpu/run.jl.
include("gpu/jlarrays.jl")
include("aqua.jl")

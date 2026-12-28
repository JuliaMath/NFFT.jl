# NFFT.jl on an Nvidia GPU (CUDA): plans with `storage = CuArray`, data on the device.
import CUDA
const AT = CUDA.CuArray
const DEVICE = CUDA
const VENDOR_FFT = "cuFFT $(CUDA.CUFFT.version())"
sync() = CUDA.synchronize()

supports(task) = task["transform"] ∉ ("nfft", "fft") ? "only the NFFT and the FFT alone on CUDA" : nothing

include(joinpath(@__DIR__, "nfft_gpu.jl"))

# NFFT.jl on an Apple GPU (Metal, Float32): plans with `storage = MtlArray`, data on the device.
import Metal
const AT = Metal.MtlArray
const DEVICE = Metal
const VENDOR_FFT = "Metal FFT $(pkgversion(Metal))"
sync() = Metal.synchronize()

supports(task) = task["transform"] ∉ ("nfft", "fft") ? "only the NFFT and the FFT alone on Metal" :
                 task["T"] != "Float32" ? "Metal has no Float64" : nothing

include(joinpath(@__DIR__, "nfft_gpu.jl"))

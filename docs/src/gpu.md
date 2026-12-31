# GPU

This guide shows how to run the transforms of NFFT.jl on a GPU. All transforms (NFFT, RNFFT, NFCT,
NFST, NNFFT) run there, including batch dimensions. The kernels are written with
[KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl), so the same code serves
CUDA.jl, AMDGPU.jl and Metal.jl arrays. The FFTs are those of the GPU package through AbstractFFTs
or FFTL's KernelAbstractions kernels (see below). The GPU code is a
package extension that is loaded together with the GPU package.

## Create a plan on the GPU

A plan works on the GPU when its storage is a GPU array type: give the nodes as a GPU array, or pass
`storage` with nodes on the CPU.

```julia
using NFFT, CUDA                     # or AMDGPU, Metal

k = rand(Float32, 2, 100_000) .- 0.5f0
f = CUDA.randn(ComplexF32, 256, 256)

p = plan_nfft(k, size(f); reltol=1e-5, storage=CuArray)   # or plan_nfft(CuArray(k), size(f))
fHat = p * f                         # CuArray
g = adjoint(p) * fHat
nodes(p)                             # the nodes as a CuArray (in the precision of the plan)
```

The other transforms take the same option:

```julia
plan_rnfft(k, (256, 256); storage=CuArray)
plan_nfct(abs.(k), (256, 256); storage=CuArray)
plan_nnfft(k, y; storage=CuArray)
plan_nfft(k, (256, 256, 16); dims=1:2, storage=CuArray)   # 16 coils in one call
```

`sdc` from NFFTTools.jl and the stage interface work with GPU plans as well. Data on the CPU passed
to a GPU plan raise an error instead of being copied.

## FFT on the GPU

The option `fft` chooses the FFT of the oversampled grid: `FFTLBackend()` (the default) runs FFTL's
GPU kernels, the same pure-Julia FFT as on the CPU; `AbstractFFTsBackend()` takes the FFT of the GPU
package (cuFFT, rocFFT, Metal's FFT).

```julia
p = plan_nfft(k, (256, 256); storage=CuArray, fft=AbstractFFTsBackend())
```

On an M1 Max FFTL's FFT takes 0.5–0.7 of the time of Metal's on the grids of power-of-two modes. On
grid sizes with large powers of 3 or 5, which the planner may choose, Metal's FFT is 2–3 times slower
than FFTL's.

FFTL's GPU plans write into a second grid of the same size and share one scratch array, the padded
grid of the resampling. A plan with `FFTLBackend()` holds one grid more of NFFT.jl's own; the FFT
plans of the GPU package keep work buffers of their own instead (on an M1 Max a plan with FFTL takes
0.9–1.45 times the device memory). In 3D both transform only the lines that hold modes.

The options `tilesize` and `gridsize` belong to the CPU code; GPU plans reject them. Timings are on the
[Performance](@ref "On GPUs") page, the kernels are explained in [How NFFT.jl Works](@ref "GPUs").

## Parameter choice on a GPU

A plan chooses window width and oversampling factor by a cost model (see
[Accuracy and Parameters](@ref)). GPUs have their own: resampling, FFT and fixed costs weigh
differently there than on the CPU. It is fitted on an Apple M1 Max. For another GPU,
`NFFT.calibrate_cost` times NFFTs for a range of parameters (about three minutes) and makes the
plans of the session use the fit:

```julia
coef = NFFT.calibrate_cost(CuArray; eltype=Float32)
NFFT.set_cost_model!(CuArray, Float32, coef)   # in a later session
```

`measure = true` times the four best candidates of the cost model when the plan is created.

## Window sums in single precision

Many GPUs compute much faster in single than in double precision: on an RTX A6000 the ratio is 32 to 1, on data
centre GPUs often 2 to 1. For double precision data and a moderate tolerance,

```julia
p = plan_nfft(k, N; reltol=1e-4, storage=CuArray, mixed=true)
```

computes the sums over the window in `Float32`; data, grid, FFT and resampling correction stay in
`Float64`. The rounding errors are part of the predicted error, so `reltol` holds as for every plan. If
`Float32` does not reach it (below about ``10^{-5}``), the plan computes in `Float64` throughout. The
transform and its adjoint are then adjoint to each other up to about ``10^{-7}`` instead of ``10^{-16}``.
The option is off by default and exists for the NFFT only.

## Run the GPU tests

`test/gpu.jl` compares every transform on the GPU with the CPU plan. It runs with

```
julia test/gpu/run.jl cuda      # or rocm, metal
```

in a temporary environment with the GPU package.

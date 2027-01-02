# Migrating from NFFT.jl 0.14

This guide shows how to update code written for NFFT.jl 0.14 and AbstractNFFTs 0.9. Version 0.15 is a
new implementation with a cleaner interface. Most code that only uses `plan_nfft(k, N)`, `*`, `mul!`,
`adjoint`, `nodes!`, `dims` and `reltol` runs unchanged.

## Plan options

| NFFT.jl 0.14 | NFFT.jl 0.15 |
|:--|:--|
| `m`, `σ` | `W = 2m` (window width; odd widths allowed), `σ` |
| `window = :kaiser_bessel` | `window = KaiserBessel()` or `ExpSemicircle()`; default `:auto` |
| `window = :gauss`, `:spline`, `:cosh_type`, `:kaiser_bessel_rev` | `window = CustomWindow(φ)` with `W` and `σ`, see [Choosing Parameters](@ref) |
| `precompute = POLYNOMIAL / TENSOR / LINEAR / FULL` | removed; the window is always evaluated as a piecewise polynomial |
| `blocking`, `sortNodes`, `blockSize` | removed (always tiled); `tilesize` as an expert option |
| `storeDeconvolutionIdx`, `LUTSize` | removed |
| `fftflags = FFTW.MEASURE` | `fft = FFTWBackend(flags=FFTW.MEASURE)` with `using FFTW` |
| positional array type `plan_nfft(Array, k, N)` | `storage = Array` |
| `using CuNFFT`, `plan_nfft(CuArray, k, N)` | `using CUDA`, `plan_nfft(k, N; storage=CuArray)` |
| `NFFT._use_threads[] = false` | `nthreads = 1` |

## Functions and plans

| NFFT.jl 0.14 | NFFT.jl 0.15 |
|:--|:--|
| `convolve!`, `convolve_transpose!` | `resampling!`, `resampling_adjoint!` |
| `deconvolve!`, `deconvolve_transpose!` | `resampling_correction!`, `resampling_correction_adjoint!` |
| `timing` and `verbose` keywords, `TimingStats` | removed; time the [stages](@ref "Stages of the NFFT") instead |
| `accuracyParams`, `reltolToParams`, `paramsToReltol` | removed; `accuracy(p)` and `NFFT.parameters(p)` describe a plan |
| `ndft(k, f)`, `ndct(k, f)` | `NDFTPlan(k, size(f)) * f`, `NDCTPlan(k, size(f)) * f` |
| `p.Ñ`, `p.J`, `p.k`, `p.N`, `p.params` | `oversampled_size(p)`, `size(nodes(p), 2)`, `nodes(p)`, `size_in(p)`, `NFFT.parameters(p)` |
| `adjoint(p) isa Adjoint` | an [`AbstractNFFTs.AdjointPlan`](@ref), which is not an `AbstractMatrix` |
| `length(p)` | `prod(size(p))` |
| `NFFT.FFTW`, `NFFTTools.FFTW` | FFTW is not a dependency; add it to your own project |

## Changed behavior

- **The default tolerance** is `reltol = 1e-8` for `Float64` and 1.2e-5 for `Float32`; it was 1e-9 for both.
- **`reltol` is met.** The plan chooses window, width and oversampling from tables of measured
  errors; `accuracy(p)` reports the predicted error. A tolerance out of reach throws an `ArgumentError`.
- **`W` and `σ` can be given separately.** In 0.14 a plan with only one of `m` and `σ` ignored it.
- **Nodes** in ``[-1, 1]`` are folded into ``[-1/2, 1/2]``; nodes beyond or not finite throw an
  `ArgumentError`. A plan keeps its own copy of the nodes.
- **`nodes!`** accepts another number of nodes.
- **`NDSTPlan(k, N)`** takes an array of size `N`; it was `N .- 1`.
- **`nfft(backend, k, f)`** and the other functions without a plan use the given backend; 0.14 ignored it.
- **Loading NFFT.jl** activates its backend only if none is active; 0.14 always activated it.
- **`dims`** uses batch kernels, and works on GPUs.
- **GPU plans** come from `storage` (or GPU nodes) instead of a positional array type and need no
  extra package besides the GPU package; see [GPU](@ref).

## Changes in NFFTTools

- `calculateToeplitzKernel` passes its keywords on to `plan_nfft`, so the changes of the plan options apply.
- `sdc` no longer takes work arrays; [`sdc!`](@ref) does. The weights depend on the window of the plan,
  which now follows from `reltol`. `plan_nfft(k, N; W=4, σ=2.0)` suits density compensation, see
  [Density Compensation and Toeplitz Kernels](@ref).

## Implementations of AbstractNFFTs

- `plan_nfft(::MyBackend, k::AbstractMatrix, N::Dims; kwargs...)` has no positional array type.
- The adjoint is `mul!(f, ::AbstractNFFTs.AdjointPlan{<:MyPlan}, fHat)`, also for the cosine and sine
  transforms (was `Adjoint` or `Transpose`).
- `nodes(p)`, `accuracy(p)` and `AbstractNFFTs.backend(p)` are new and required.

[Implement the Abstract Interface](@ref) shows a complete example.

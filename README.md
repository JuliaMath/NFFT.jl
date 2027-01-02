# NFFT.jl

This package provides a Julia implementation of the Non-equidistant Fast Fourier Transform (NFFT)
that runs multi-threaded on the CPU and on GPUs (CUDA, AMD, Apple) from the same code base.

[![](https://img.shields.io/badge/docs-stable-blue.svg)](https://JuliaMath.github.io/NFFT.jl/stable)
[![](https://img.shields.io/badge/docs-dev-blue.svg)](https://JuliaMath.github.io/NFFT.jl/dev)
[![Build status](https://github.com/JuliaMath/NFFT.jl/workflows/CI/badge.svg)](https://github.com/JuliaMath/NFFT.jl/actions)
[![codecov.io](http://codecov.io/github/JuliaMath/NFFT.jl/coverage.svg?branch=main)](http://codecov.io/github/JuliaMath/NFFT.jl?branch=main)

> [!NOTE]
> **Towards version 1.0.** NFFT.jl 0.15 is a new implementation with a new interface
> (AbstractNFFTs 0.10). The releases from 0.15 on lead to 1.0 and
> serve as its release candidates: the interface can still change in response to
> [feedback](https://github.com/JuliaMath/NFFT.jl/issues).
>
> The [migration guide](https://JuliaMath.github.io/NFFT.jl/dev/migration/) lists what changed.
> Version 0.14 has its own [documentation](https://JuliaMath.github.io/NFFT.jl/v0.14) and the branch
> [`release-0.14`](https://github.com/JuliaMath/NFFT.jl/tree/release-0.14).

## What is new in 0.15

- **One accuracy parameter**: `plan_nfft(k, N; reltol=1e-8)` chooses window, window width and
  oversampling factor at the lowest predicted cost; `accuracy(p)` reports what it expects.
- **Faster**: on par with or ahead of FINUFFT and ducc (up to 2× in 1D), and up to several times
  faster than 0.14 in 2D and 3D.
- **Transforms along dimensions** (`dims`) with batch kernels, e.g. for multi-coil MRI or OCT.
- **Real data**: `plan_rnfft` (real values at the nodes), fast NFCT and NFST.
- **The stages of the algorithm** (resampling correction, FFT, resampling) as an interface.
- **A benchmark suite** in `benchmark/` that compares with other libraries and with earlier
  revisions.
- **Experimental: a C library and a Python package** compiled from the same code with
  `juliac --trim`, no Julia installation needed to use them: `libnfftjl/` (C interface
  `nfftjl.h`) and `bindings/python/` (`nfftjl`). NFFT in 1–3 dimensions with batches, single and double precision, CPU.

```julia
using NFFT

k = rand(2, 10_000) .- 0.5           # nodes in [-1/2, 1/2)²
f = randn(ComplexF64, 256, 256)
p = plan_nfft(k, size(f))            # relative error 1e-8 by default
fHat = p * f
g = adjoint(p) * fHat
```

## How to give credit
If you use this package please acknowledge it by citing:

T. Knopp, M. Boberg and M. Grosser, NFFT.jl: Generic and Fast Julia Implementation of the Nonequidistant
 Fast Fourier Transform, SIAM Journal on Scientific Computing, 45(3), C179-C205, 2023 [url](https://epubs.siam.org/doi/abs/10.1137/22M1510935) [*arXiv:2208.00049*](http://arxiv.org/abs/2208.00049)

A BibTeX file `NFFT.bib` can be found in the root folder of the Github repository.

## Community Standards

This project is part of the Julia community and follows the [Julia community standards](https://julialang.org/community/standards/).

# Internal ablation switches (src/ablation.jl): each gives the default result up to rounding, with
# nodes on the periodic seam and several tasks sharing the flushes. The plans are made with the
# FFTW backend, which the `fft` variants need; the other switches also run on FFTL (below).
using FFTW

@testset "Ablation switches" begin
  rng = Xoshiro(5)
  switches = [(fft=:full,), (fft=:unpruned,), (fft=:pruned_fftw,), (interp=:global,), (interp=:buffer,), (halo=false,),
              (flush=:globallock,), (flush=:atomic,), (halo=false, flush=:atomic), (flush=:reentrant,),
              (halo=false, flush=:reentrant), (halo=false, wrap=:index), (halo=false, wrap=:index, flush=:reentrant),
              (window=:fullhorner,), (coords=:permutation,), (rowregs=false,),
              (prefetch=false,), (ablated=true,), (slide=false,), (schedule=:chunks,), (bufs=:pertile,),
              (schedule=:chunks, bufs=:pertile), (interp=:global, window=:fullhorner, coords=:permutation),
              (fft=:full, flush=:reentrant, halo=false, window=:fullhorner, coords=:permutation, rowregs=false,
               prefetch=false, slide=false, schedule=:chunks, bufs=:pertile),
              (fft=:full, halo=false, wrap=:index, flush=:reentrant, coords=:permutation, slide=false, schedule=:chunks)]
  for N in ((3000,), (60, 50), (24, 20, 28))
    D = length(N); J = 3000
    k = rand(rng, D, J) .- 0.5
    k[:, 1] .= -0.5; k[:, 2] .= prevfloat(0.5)
    f = randn(rng, ComplexF64, N); v = randn(rng, ComplexF64, J)
    for nthreads in (1, 3)
      p = plan_nfft(k, N; nthreads, fft=FFTWBackend())
      r, a = p * f, adjoint(p) * v
      for sw in switches
        try
          NFFT.ablate!(; sw...)
          q = plan_nfft(k, N; nthreads, fft=FFTWBackend())
          @test q.core isa NFFT.AblatedCore
          @test q * f ≈ r rtol = 1e-13
          @test adjoint(q) * v ≈ a rtol = 1e-13
        finally
          NFFT.ablate!()
        end
      end
      @test plan_nfft(k, N; nthreads, fft=FFTWBackend()).core isa NFFT.NFFTCore
      # the copies of the resampling loops in the ablated core, all switches at their default
      q = plan_nfft(k, N; nthreads, fft=FFTWBackend())
      q.core = NFFT.ablated_core(q.core, k, NFFT.ABLATION_DEFAULT)
      # not bitwise: FFTW chooses its codelets by the alignment of the grids, which differ between
      # the two plans (seen on Windows)
      @test q * f ≈ r rtol = (nthreads == 1 ? 1e-15 : 1e-13)
      @test adjoint(q) * v ≈ a rtol = (nthreads == 1 ? 1e-15 : 1e-13)
    end
  end
  # FFTL: the switches other than fft, and stagetasks on the default core
  N = (100, 80); D = 2; J = 2000
  k = rand(rng, D, J) .- 0.5
  f = randn(rng, ComplexF64, N); v = randn(rng, ComplexF64, J)
  p = plan_nfft(k, N; nthreads=3)
  r, a = p * f, adjoint(p) * v
  for sw in [(halo=false, flush=:atomic), (window=:fullhorner, coords=:permutation), (schedule=:chunks, bufs=:pertile)]
    try
      NFFT.ablate!(; sw...)
      q = plan_nfft(k, N; nthreads=3)
      @test q.core isa NFFT.AblatedCore && q.core.core.fft isa FFTLBackend
      @test q * f ≈ r rtol = 1e-13
      @test adjoint(q) * v ≈ a rtol = 1e-13
    finally
      NFFT.ablate!()
    end
  end
  try
    NFFT.ablate!(fft=:full)
    @test_throws ArgumentError plan_nfft(k, N)
    NFFT.ablate!(stagetasks=:all, team=false)
    q = plan_nfft(k, N; nthreads=3)
    @test q.core isa NFFT.NFFTCore && all(==(3), values(q.core.nt))
    @test q * f ≈ r rtol = 1e-13
    @test adjoint(q) * v ≈ a rtol = 1e-13
  finally
    NFFT.ablate!()
  end
  @test any(<(3), values(plan_nfft(k, N; nthreads=3).core.nt))

  @test_throws ArgumentError NFFT.ablate!(fft=:other)
  @test_throws ArgumentError NFFT.ablate!(stagetasks=:some)
  @test_throws ArgumentError NFFT.ablate!(ablated=:yes)
  @test_throws ArgumentError NFFT.ablate!(interp=:global, halo=false)
  @test_throws ArgumentError NFFT.ablate!(schedule=:static)
  @test_throws ArgumentError NFFT.ablate!(wrap=:index)
  @test_throws ArgumentError NFFT.ablate!(halo=false, wrap=:other)
  @test_throws ArgumentError NFFT.ablate!(prefetch=:no)
  NFFT.ablate!()
end

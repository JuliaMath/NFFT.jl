# The resampling of one node and its adjoint on the CPU against the plain sum over its support: every method, all
# widths of the table, supports up to the last grid point.
@testset "Resampling of one node" begin
  rng = Xoshiro(17)
  for T in (Float32, Float64), D in 1:4, W in (D == 4 ? (4:7) : 2:17)
    g = randn(rng, Complex{T}, ntuple(d -> W + d, D))
    ws = ntuple(_ -> NFFT.SVector{W}(rand(rng, T, W)), D)
    methods = D == 1 ? (NFFT.resample_node, NFFT.resample_node1) :
      (NFFT.resample_node, NFFT.resample_node1, NFFT.resample_node_rows, NFFT.resample_node_chains)
    for off in (ntuple(_ -> 0, D), ntuple(d -> d, D), ntuple(d -> rand(rng, 0:d), D))
      box = CartesianIndices(ntuple(_ -> W, D))
      ref = sum(ComplexF64(g[I + CartesianIndex(off)]) * prod(d -> Float64(ws[d][I[d]]), 1:D) for I in box)
      scale = sum(abs(g[I + CartesianIndex(off)]) * prod(d -> ws[d][I[d]], 1:D) for I in box)
      for m in methods
        @test abs(m(g, off, ws) - ref) <= 8 * sqrt(W^D) * eps(T) * scale
      end
      # the adjoint: v times the window product on the support, nothing outside
      v = randn(rng, Complex{T}); a = copy(g); NFFT.resample_adjoint_node!(a, off, ws, v)
      r = copy(g)
      for I in box; r[I + CartesianIndex(off)] += v * prod(d -> ws[d][I[d]], 1:D); end
      @test isapprox(a, r; rtol=8eps(T))
      @test all(i -> CartesianIndex(Tuple(i) .- off) in box || a[i] == g[i], CartesianIndices(g))
      D >= 2 && @test NFFT.resample_adjoint_node_rows!(copy(g), off, ws, v) ≈ r rtol = 8eps(T)
    end
  end
end

# The window evaluated per register (CPU), element-wise (GPU) and piece by piece without the symmetry (ablation).
@testset "Window evaluation" begin
  est = Dict(W => minimum(e.est for e in NFFT.KERNEL_TABLE if e.W == W) for W in 3:16)
  for T in (Float32, Float64), W in 2:17
    φ = NFFT.window_function(NFFT.KaiserBessel(), W, 2.3W, 0.0)
    K = NFFT.make_kernel(φ, W, T); F = NFFT.FullKernel(K)
    for s in range(-one(T), one(T); length=21)
      w = NFFT.weights(K, s); m = maximum(abs, w)
      @test maximum(abs, NFFT.cpu_weights(K, s) - w) <= 16eps(T) * m
      @test maximum(abs, NFFT.weights(F, s) - w) <= 64eps(T) * m
      # the polynomials are far more accurate than the window's aliasing error
      3 <= W <= 16 && @test maximum(i -> abs(w[i] - φ(i - W / 2 - (Float64(s) + 1) / 2)), 1:W) <= max(est[W] / 100, 64eps(T)) * m
    end
  end
end

# One task: the 3D adjoint with few nodes per tile adds to the grid directly, with many through the buffer. Nodes on the seam.
@testset "Adjoint on the grid" begin
  rng = Xoshiro(8); N = (20, 24, 18)
  for T in (Float32, Float64), (J, direct) in ((300, true), (60_000, false))
    k = rand(rng, T, 3, J) .- T(0.5); k[:, 1] .= -T(0.5); k[:, 2] .= prevfloat(T(0.5))
    c = NFFT.plan_nfft(NFFT.NFFTBackend(), k, N; W=7, σ=1.5, reltol=T(1e-3), eltype=T, nthreads=1).core
    @test NFFT.adjoint_on_grid(c.kernel, c.binned, c.bufs[1]) == direct
    v = randn(rng, Complex{T}, J); g = [fill!(similar(c.gp), 0) for _ in 1:3]
    NFFT.resample_adjoint!(g[1], c.kernel, c.binned, v, c.Ñ, c.locks, c.bufs)
    NFFT.resample_adjoint_slide!(g[2], c.kernel, c.binned, v, c.Ñ, c.locks, c.bufs)
    NFFT.resample_adjoint_grid!(g[3], c.kernel, c.binned, v, c.Ñ)
    @test g[1] ≈ g[2] rtol = 20eps(T)
    @test g[3] ≈ g[2] rtol = 20eps(T)
  end
end

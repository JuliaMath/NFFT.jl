# The units of work of the resampling loops with crowded tiles: every node in exactly one unit, no unit
# far above the bound, and the transforms equal those of one thread.
@testset "Load balance" begin
  rng = Xoshiro(11)
  crowded(D, J) = 0.02 .* randn(rng, D, J)
  radial(D, J) = (x = randn(rng, D, J); x ./ sqrt.(sum(abs2, x; dims=1)) .* (rand(rng, 1, J) .- 0.5))
  covered(units, J) = sort!(reduce(vcat, collect.(units))) == 1:J

  @testset "units, D = $D, $(nameof(nodes)), $ntasks tasks" for D in 1:3, nodes in (crowded, radial, rand), ntasks in (1, 3, 64)
    J = 20_000; W = 6; B = D == 3 ? 12 : 32; E = B + W + 1
    k = nodes === rand ? rand(rng, D, J) .- 0.5 : clamp.(nodes(D, J), -0.5, 0.49)
    b = NFFT.Binned(k, ntuple(_ -> 96, D), B, 2)
    for (order, c) in ((b.order1, NFFT.TRAFO_UNIT), (1:length(b.order1), NFFT.ADJOINT_UNIT))
      limit = NFFT.unit_limit(b, W, E, ntasks, c)
      u = NFFT.TileUnits(b, order, limit)
      us = [u[i] for i in 1:length(u)]
      @test covered(last.(us), J)
      @test maximum(length ∘ last, us) <= limit
      @test all(((t, r),) -> isempty(r) || issubset(r, b.tileptr[t]:b.tileptr[t+1]-1), us)
      ntasks == 1 && @test isempty(u.parts)
    end
    D == 3 || continue
    segs = NFFT.column_segments(b, W, E, B, ntasks)
    @test covered(last.(segs), J)
    @test all(((ts, r),) -> issubset(r, b.tileptr[first(ts)]:b.tileptr[last(ts)+1]-1), segs)
    @test all(((ts, _),) -> cld(first(ts), b.ntiles[D]) == cld(last(ts), b.ntiles[D]), segs)
    ntasks == 1 && @test all(((ts, _),) -> length(ts) == b.ntiles[D], segs)
    whole = NFFT.column_segments(b, W, E, B, ntasks; split=false)
    @test covered(last.(whole), J) && allunique(reduce(vcat, collect.(first.(whole))))
    tilecost = 3B * E^2
    work((ts, r)) = length(r) * W^D + length(ts) * tilecost
    total = J * W^D + length(b.order1) * tilecost
    ntasks > 1 && @test maximum(work, segs) <= max(1.5total / (8ntasks), NFFT.ADJOINT_UNIT * E^D) + tilecost
  end

  @testset "nodes sorted by cells, D = $D, $T" for D in (2, 3), T in (Float64, Float32)
    J = 5000; Ñ = ntuple(d -> 40 + 6d, D); B = 16; cell = 4
    k = T.(clamp.(crowded(D, J) .* 10, -0.5, 0.49)); k[:, 1] .= -T(0.5); k[:, 2] .= prevfloat(T(0.5))
    a = NFFT.Binned(k, Ñ, B, 1); b = NFFT.Binned(k, Ñ, B, 3; cell)
    @test b.tileptr == a.tileptr && isperm(b.perm)
    @test all(q -> b.xs[q] == Tuple(k[:, b.perm[q]]), 1:J)
    key(q, t) = reverse((floor.(Int, NFFT.gridpos.(b.xs[q], Ñ)) .- b.origins[t]) .÷ cell)
    for t in eachindex(b.origins)
      r = b.tileptr[t]:b.tileptr[t+1]-1
      @test sort(b.perm[r]) == sort(a.perm[r])
      @test issorted([(key(q, t), b.perm[q]) for q in r])
    end
  end

  @testset "transforms, N = $N, $(nameof(nodes))" for N in ((500,), (40, 36), (20, 24, 18)), nodes in (crowded, radial)
    D = length(N); J = 20_000
    k = clamp.(nodes(D, J), -0.5, 0.49)
    f = randn(rng, ComplexF64, N); v = randn(rng, ComplexF64, J)
    kernel = (W=9, σ=1.5)    # the planner's choice depends on the threads
    p1 = nfft_plan(k, N; nthreads=1, kernel...); p = nfft_plan(k, N; nthreads=8, kernel...)
    @test p * f ≈ p1 * f rtol = 1e-13
    @test adjoint(p) * v ≈ adjoint(p1) * v rtol = 1e-13
    # batch dimensions run in loops of their own
    F = randn(rng, ComplexF64, 3, N...); V = randn(rng, ComplexF64, 3, J)
    b1 = nfft_plan(k, size(F); dims=2:D+1, nthreads=1, kernel...); b = nfft_plan(k, size(F); dims=2:D+1, nthreads=8, kernel...)
    @test b * F ≈ b1 * F rtol = 1e-13
    @test adjoint(b) * V ≈ adjoint(b1) * V rtol = 1e-13
  end
end

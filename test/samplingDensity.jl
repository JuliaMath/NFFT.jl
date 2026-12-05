using NFFTTools: sdc, sdc!

@testset "Sampling density" begin
  # nodes on a 9×8 grid: all weights equal 1/prod(N)
  N = (9, 8)
  for T in (Float32, Float64)
    grid1(n) = T.((0:n-1) ./ n .- 0.5)
    k = reduce(hcat, [[x; y] for x in grid1(N[1]), y in grid1(N[2])])
    p = plan_nfft(k, N; reltol = T == Float32 ? 1e-5 : 1e-8)
    w = sdc(p; iters = 10)
    @test w isa Vector{T}
    @test all(>(0), w)
    @test w ≈ fill(T(1 / prod(N)), length(w)) rtol = 1e-3

    # with work arrays: same result
    w2 = similar(w)
    workg = Array{Complex{T}}(undef, oversampled_size(p))
    workf = Array{Complex{T}}(undef, size(k, 2))
    workv = Array{Complex{T}}(undef, N)
    sdc!(w2, p; iters = 10, workg, workf, workv)
    @test w2 == w
  end

  # with work arrays only the task overhead of the threaded stages is allocated, far less than
  # one array of the problem size per iteration
  k = rand(Xoshiro(1), 2, 5000) .- 0.5
  p = plan_nfft(k, (128, 128))
  w = Vector{Float64}(undef, 5000)
  workg = Array{ComplexF64}(undef, oversampled_size(p))
  workf = Array{ComplexF64}(undef, 5000)
  workv = Array{ComplexF64}(undef, 128, 128)
  sdc!(w, p; iters = 10, workg, workf, workv)
  @test (@allocated sdc!(w, p; iters = 10, workg, workf, workv)) < 10 * sizeof(workv)

  # radial trajectory: the weights grow with the distance from the centre
  nr, na = 32, 64
  r = range(-0.5, 0.5; length = nr + 1)[1:end-1]
  θ = range(0, π; length = na + 1)[1:end-1]
  k = reduce(hcat, [[ρ * cos(t); ρ * sin(t)] for ρ in r, t in θ])
  w = sdc(plan_nfft(k, (32, 32)); iters = 20)
  w = reshape(w, nr, na)
  @test all(>(0), w)
  @test w[nr ÷ 2 + 9, 1] > 2 * w[nr ÷ 2 + 3, 1]

  # Frobenius-optimal weights: with more nodes than the doubled array has modes (jittered grid,
  # 40² nodes for 2·16 × 2·16 modes) Aᴴ diag(w) A is the identity; for an undersampled radial
  # trajectory the Frobenius error is below that of Pipe–Menon. Checked with the dense matrix.
  rng = Xoshiro(3)
  N = (16, 16)
  dense(k) = reshape([cispi(-2 * (k[1, j] * a + k[2, j] * b)) for j in axes(k, 2), a in -8:7, b in -8:7], :, prod(N))
  frob(A, w) = norm(A' * (w .* A) - I) / sqrt(prod(N))
  k = reduce(hcat, [[(a + 0.5 + 0.6rand(rng) - 0.3) / 40 - 0.5; (b + 0.5 + 0.6rand(rng) - 0.3) / 40 - 0.5]
                    for a in 0:39, b in 0:39])
  p = plan_nfft(k, N)
  w = sdc(p; method = :frobenius, iters = 100)
  @test frob(dense(k), w) < 1e-4
  @test frob(dense(k), sdc(p)) > 1e-2

  r = range(-0.5, 0.5; length = 33)[1:end-1]
  θ = range(0, π; length = 21)[1:end-1]
  k = reduce(hcat, [[ρ * cos(t); ρ * sin(t)] for ρ in r, t in θ])
  p = plan_nfft(k, N)
  A = dense(k)
  @test frob(A, sdc(p; method = :frobenius)) < frob(A, sdc(p))
  @test_throws ArgumentError sdc(p; method = :voronoi)

  # plans with batch dimensions (#128): the weights of the plan on the transformed dimensions
  k1 = rand(Xoshiro(3), 11) .- 0.5
  @test sdc(plan_nfft(k1, (16, 20); dims = 1)) ≈ sdc(plan_nfft(k1, (16,)))
  k2 = rand(Xoshiro(4), 2, 30) .- 0.5
  @test sdc(plan_nfft(k2, (5, 8, 8); dims = 2:3)) ≈ sdc(plan_nfft(k2, (8, 8)))
  # (4, 6, 4) → (4, 4) with 4 nodes: dims 1:2 or 2:3
  @test_throws ArgumentError sdc(plan_nfft(rand(2, 4) .- 0.5, (4, 6, 4); dims = 1:2))

  # further plans come from the backend of p, not from the active one
  pb = plan_nfft(k1, (16, 20); dims = 1); pf = plan_nfft(k, (8, 8))
  wb, wf = sdc(pb), sdc(pf; method = :frobenius, iters = 10)
  b = AbstractNFFTs.active_backend()
  try
    AbstractNFFTs.set_active_backend!(missing)
    @test sdc(pb) ≈ wb
    @test sdc(pf; method = :frobenius, iters = 10) ≈ wf
  finally
    AbstractNFFTs.set_active_backend!(b)
  end
end

@testset "Issues Encountered during Development" begin

  # https://github.com/JuliaMath/NFFT.jl/issues/106: an out-of-bounds access for Float32 nodes
  # close to a grid point (in the linear-interpolation lookup of 0.14).
  T = Float32
  Nz = 120
  N = (2Nz,)
  λ = Array{Complex{T}}(undef, N)
  trj = zeros(T, 1, 2)
  trj[1, :] .= 0.008333333
  p = plan_nfft(trj, N)
  mul!(λ, adjoint(p), ones(Complex{T}, size(trj, 2)))
  @test all(isfinite, λ)

  # A node just below 0 lies at the end of the grid after wrapping; binning and support once
  # computed its grid position differently and wrote outside the tile buffer (odd widths).
  for W in (9, 10, 11)
    k = [-eps(0.5) 0.0 -1e-9 0.25]
    q = plan_nfft(k, 16; W, σ=2.0, window=KaiserBessel())
    @test all(isfinite, adjoint(q) * ones(ComplexF64, 4))
  end

  # arrays smaller than the window: the grid must hold the halo (a grid of 2 points with W = 10
  # gave errors of 1e-2)
  @testset "tiny arrays" begin
    rng = Xoshiro(3)
    for N in (1, 2, 3), D in 1:3
      NN = ntuple(_ -> N, D)
      k = rand(rng, D, 50) .- 0.5
      p = plan_nfft(k, NN; reltol=1e-9); q = NDFTPlan(k, NN)
      f = randn(rng, ComplexF64, NN); y = randn(rng, ComplexF64, 50)
      @test norm(p * f - q * f) < 1e-8 * norm(q * f)
      @test norm(adjoint(p) * y - adjoint(q) * y) < 1e-8 * norm(adjoint(q) * y)
    end
  end

  @testset "real data for complex plans (#81)" begin
    k = rand(Xoshiro(5), 2, 50) .- 0.5
    f, y = randn(Xoshiro(6), 16, 16), randn(Xoshiro(7), 50)
    for T in (Float32, Float64)
      p = plan_nfft(T.(k), (16, 16))
      @test p * f ≈ p * Complex{T}.(f)
      @test eltype(p * f) == Complex{T}
      @test adjoint(p) * y ≈ adjoint(p) * Complex{T}.(y)
      r = plan_nnfft(T.(k), T.(4 .* k))
      @test r * y ≈ r * Complex{T}.(y)
    end
    pb = plan_nfft(k, (16, 16, 3); dims = 1:2)
    @test adjoint(pb) * randn(50, 3) |> size == (16, 16, 3)
  end

  # A plan keeps its own copy of the nodes: changing the caller's array afterwards changes
  # neither the transform nor nodes(p).
  @testset "nodes are copied" begin
    k = rand(2, 40) .- 0.5; k0 = copy(k)
    p = plan_nfft(k, (12, 10)); q = plan_nnfft(k, k ./ 4)
    k .= 0
    @test nodes(p) == k0 && nodes(q) == k0
    @test p * ones(ComplexF64, 12, 10) ≈ plan_nfft(k0, (12, 10)) * ones(ComplexF64, 12, 10)
    r = plan_nfct(abs.(k0) ./ 2, (8, 8)); kr = copy(nodes(r))
    nodes!(r, kr); kr .= 0
    @test nodes(r) == abs.(k0) ./ 2
  end

  # The direct plans sum in double precision but round the phase k·n, so their predicted error is
  # positive and grows with N.
  @testset "accuracy of the direct plans" begin
    setprecision(BigFloat, 128) do
      for T in (Float32, Float64)
        k = rand(T, 1, 20) .- T(0.5); f = randn(Complex{T}, 1024)
        p = NDFTPlan(k, 1024)
        ref = [sum(big(f[n]) * cispi(-2 * big(k[j]) * (n - 1 - 512)) for n in 1:1024) for j in 1:20]
        @test 0 < Float64(norm(p * f - ref) / norm(ref)) <= accuracy(p)
        @test accuracy(NNDFTPlan(k, 2 .* k)) > 0
      end
    end
  end
end

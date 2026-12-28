# The resampling of one node on the CPU against the plain sum over its support: every method of resample_node, all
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
    end
  end
end

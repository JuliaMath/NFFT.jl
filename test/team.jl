# The team of tasks of a transform (team.jl): every part once, errors reach the caller, nesting, more tasks than threads, and transforms
# started from several tasks at once.
@testset "Team" begin
  for n in (2, 5, 16)
    hits = zeros(Int, n, 200)
    NFFT.with_team(n) do
      for s in 1:200; NFFT.tasks(i -> hits[i, s] += 1, 1 + s % n); end
      NFFT.without_team(() -> NFFT.tasks(i -> hits[i, 1] += 1, n))
      NFFT.tasks(i -> hits[i, 2] += 1, n)
    end
    @test hits == [(i <= 1 + s % n) + (s <= 2) for i in 1:n, s in 1:200]
    @test NFFT.current_team() === nothing
  end
  total = Threads.Atomic{Int}(0)     # tasks inside a part are ordinary tasks
  NFFT.with_team(4) do
    NFFT.tasks(_ -> NFFT.tasks(_ -> Threads.atomic_add!(total, 1), 3), 4)
  end
  @test total[] == 12
  @test_throws DomainError NFFT.with_team(() -> NFFT.tasks(i -> i == 3 && throw(DomainError(i)), 4), 4)
  @test NFFT.current_team() === nothing

  rng = Xoshiro(3)
  for N in ((2^15,), (64, 64), (16, 16, 16))
    k = rand(rng, length(N), 20_000) .- 0.5; f = randn(rng, ComplexF64, N); v = randn(rng, ComplexF64, 20_000)
    p1 = nfft_plan(k, N; nthreads=1, W=9, σ=1.5); g = p1 * f; h = adjoint(p1) * v
    plans = [nfft_plan(k, N; nthreads=n, W=9, σ=1.5) for n in (2, 4, 9, 4)]
    ts = map(p -> Threads.@spawn(all(_ -> p * f ≈ g && adjoint(p) * v ≈ h, 1:10)), plans)
    @test all(fetch, ts)
  end
end

# Every number once, whatever the tasks do: all together, one alone, more tasks than numbers.
@testset "Ranges of work" begin
  for n in (0, 1, 7, 1000), nt in (1, 3, 16), alone in (false, true)
    w = NFFT.WorkRanges(n, nt); got = [Int[] for _ in 1:nt]
    run(it) = (s = 0; while true; i, s = NFFT.claim(w, it, s); i == 0 && break; push!(got[it], i); end)
    alone ? run(nt) : NFFT.tasks(run, nt)
    @test sort!(reduce(vcat, got)) == 1:n
  end
end

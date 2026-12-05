# NFFT.jl in a fresh process on the problem of a case file (adapter nfft_fresh.jl, format in the
# worker's write_case): the time of `import NFFT` (t_init), of the first plan and the first transform
# and adjoint (compilation included), then the plan time (minimum of 3 more plans) and transform and
# adjoint (minimum and median within the budget, at least 3, at most 1000 calls). Prints key=value
# pairs and writes the outputs of transform and adjoint to the output file.
#
#   julia --project=<env with NFFT> -t <threads> fresh_nfft.jl <case file> <output file> <budget>
t = time_ns()
import NFFT, AbstractNFFTs
using LinearAlgebra: mul!
const t_init = 1e-9 * (time_ns() - t)
using Statistics: median

const KINDS = (:plan_nfft, :plan_rnfft, :plan_nfct, :plan_nfst, :plan_nnfft)

function main(case, outfile, budget)
  io = open(case)
  h = read!(io, Vector{Int64}(undef, 7))
  kind, prec, D, J, L, nt, M = h
  N = Tuple(read!(io, Vector{Int64}(undef, D)))
  tol = read(io, Float64)
  k = read!(io, Matrix{Float64}(undef, D, J)); y = read!(io, Matrix{Float64}(undef, D, M))
  T = prec == 1 ? Float32 : Float64
  Nin = kind == 1 ? (N[1] ÷ 2 + 1, Base.tail(N)...) : kind == 4 ? (M,) : N
  Tin = kind in (2, 3) ? T : Complex{T}; Tout = kind in (1, 2, 3) ? T : Complex{T}
  x = read!(io, Array{Tin}(undef, Nin..., L)); v = read!(io, Array{Tout}(undef, J, L))
  close(io)
  if L == 1
    x = reshape(x, Nin); v = vec(v)
  end
  f = getfield(AbstractNFFTs, KINDS[kind+1])
  mk() = kind == 4 ? f(NFFT.backend(), T.(k), T.(y); reltol=tol, nthreads=nt) :
                     f(NFFT.backend(), T.(k), L == 1 ? N : (N..., L); reltol=tol, dims=1:D, nthreads=nt)
  back(p) = kind in (2, 3) ? transpose(p) : adjoint(p)
  outT = similar(v); outA = similar(x)
  t0 = time_ns(); p = mk(); t_first_plan = 1e-9 * (time_ns() - t0)
  t0 = time_ns(); mul!(outT, p, x); t_first_trafo = 1e-9 * (time_ns() - t0)
  t0 = time_ns(); mul!(outA, back(p), v); t_first_adj = 1e-9 * (time_ns() - t0)
  t_plan = minimum(1e-9 * (t0 = time_ns(); mk(); time_ns() - t0) for _ in 1:3)
  function timeit(g)
    g(); ts = Float64[]; s = time()
    while length(ts) < 3 || (time() - s < budget && length(ts) < 1000)
      push!(ts, @elapsed g())
    end
    minimum(ts), median(ts)
  end
  tt, ttm = timeit(() -> mul!(outT, p, x))
  ta, tam = timeit(() -> mul!(outA, back(p), v))
  mul!(outT, p, x); mul!(outA, back(p), v)
  open(io -> (write(io, outT); write(io, outA)), outfile, "w")
  info = if kind == 4
    "W=$(p.outer.W) sigma=$(p.outer.σ) grid=$(join(p.n, "x")) strategy=single"
  else
    # the grid as libnfftjl reports it (NFCT/NFST: the virtual periodic grid)
    q = NFFT.parameters(p)
    g = NFFT.grid_size(q.σ, kind in (2, 3) ? NFFT.virtual_size(kind == 2 ? :cos : :sin, N) : N, q.W)
    "W=$(q.W) sigma=$(q.σ) grid=$(join(g, "x")) strategy=$(p.strategy)"
  end
  println("runtime_threads=$(Threads.nthreads()) plan_threads=$nt t_init=$t_init t_first_plan=$t_first_plan ",
          "t_first_trafo=$t_first_trafo t_first_adj=$t_first_adj t_plan=$t_plan t_trafo=$tt t_trafo_med=$ttm ",
          "t_adj=$ta t_adj_med=$tam $info")
end

main(ARGS[1], ARGS[2], parse(Float64, ARGS[3]))

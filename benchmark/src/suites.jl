# Benchmark suites: each returns a list of tasks (Dicts), one per library and measurement. The
# options given on the command line (`libs`, `dims`, `tols`, `T`, `threads`, `budget`) replace the
# defaults of a suite where they apply.

const SIZES = Dict(1 => [2^18], 2 => [512, 512], 3 => [64, 64, 64])
const COMPETITORS = ["NFFT", "FINUFFT", "ducc"]

# NFFT.jl libraries that are interpolated at the others' errors
const NFFT_LIBS = ["NFFT"]
isnfft(lib) = lib in NFFT_LIBS

# sigma_req: a fixed oversampling factor (NFFT.jl: the smallest W that reaches tol at it) instead of
# the library's own choice
# Variants of a library's plan, each recorded in the row and, together, in `variant` (part of the key
# that matches measurements across runs): `fft_backend` (NFFT.jl: "FFTL", "FFTW"; on a GPU "FFTL",
# "vendor"), `ablate` (NFFT.jl's ablation switches, "name=value;…", see the adapter), `measure`
# (NFFT.jl's plan option), `lib_opts` (cuFINUFFT's options, "name=value;…"), `calls_per_sync` (GPU
# timing). `variant` can also be given, as a name for the combination.
function task(; lib, N, J=prod(N), transform="nfft", L=1, nodes="uniform", data="random", T="Float64", tol=1e-8,
              threads=8, budget=0.1, seed=1234, suite="", stages=false, plans=3, sigma_req=nothing, rule=nothing,
              fft_flag=nothing, fft_backend=nothing, ablate=nothing, measure=false, lib_opts=nothing,
              calls_per_sync=nothing, variant=nothing)
  t = Dict{String,Any}("lib" => lib, "transform" => transform, "N" => collect(N), "J" => J, "L" => L,
                       "nodes" => nodes, "data" => data, "T" => T, "tol" => tol, "threads" => threads, "budget" => budget,
                       "seed" => seed, "suite" => suite, "stages" => stages, "plans" => plans)
  sigma_req === nothing || (t["sigma_req"] = sigma_req)
  rule === nothing || (t["rule"] = rule)
  fft_flag === nothing || (t["fft_flag"] = fft_flag)
  fft_backend === nothing || (t["fft_backend"] = fft_backend)
  ablate === nothing || isempty(ablate) || (t["ablate"] = ablate)
  measure && (t["measure"] = true)
  lib_opts === nothing || (t["lib_opts"] = lib_opts)
  calls_per_sync === nothing || (t["calls_per_sync"] = calls_per_sync)
  v = something(variant, join(filter(!isempty, [fft_backend === nothing ? "" : "fft=" * fft_backend,
                                                 something(ablate, ""), measure ? "measure" : "",
                                                 something(lib_opts, "")]), ";"))
  isempty(v) || (t["variant"] = v)
  t
end

opt(o, key, default) = get(o, key, default)

# Options that apply to the tasks of every suite: `--stages` (stage times of the NFFT.jl CPU rows),
# `--calls-per-sync n` (calls per synchronisation on a GPU).
function with_options(tasks, o)
  get(o, :stages, false) && foreach(t -> t["lib"] in ("NFFT", "NFFT FFTL") && (t["stages"] = true), tasks)
  haskey(o, :calls_per_sync) && foreach(t -> t["calls_per_sync"] = o[:calls_per_sync][1], tasks)
  tasks
end
# Performance cores only: on Apple silicon the efficiency cores slow down threaded loops with static
# work distribution.
function cores()
  Sys.isapple() || return Sys.CPU_THREADS
  something(tryparse(Int, try readchomp(`sysctl -n hw.perflevel0.physicalcpu`) catch; "" end), Sys.CPU_THREADS)
end
default_threads() = min(8, cores())
tolsweep(T) = T == "Float32" ? [10.0^-e for e in 2:6] : [10.0^-e for e in 2:14]

const SUITES = Dict{String,Any}()
const SUITE_HELP = Dict{String,String}()
macro suite(name, help, body)
  quote
    SUITE_HELP[$name] = $help
    SUITES[$name] = $(esc(body))
  end
end

@suite "fast" "agent check of NFFT.jl alone: D = 1…3, tol 1e-4/1e-8, one plan (≈ 15 s)" o -> [
  task(; lib, N=SIZES[D], tol, T, threads=opt(o, :threads, [default_threads()])[1], budget=opt(o, :budget, 0.1),
       plans=1, suite="fast")
  for D in opt(o, :dims, [1, 2, 3]) for T in opt(o, :T, ["Float64"])
  for tol in opt(o, :tols, [1e-4, 1e-8]) for lib in opt(o, :libs, ["NFFT"])]

@suite "quick" "agent check: NFFT vs FINUFFT vs ducc, D = 1…3, tol 1e-4/1e-8/1e-12 (≈ 1 min)" o -> [
  task(; lib, N=SIZES[D], tol, T, threads=opt(o, :threads, [default_threads()])[1], budget=opt(o, :budget, 0.1), suite="quick")
  for D in opt(o, :dims, [1, 2, 3]) for T in opt(o, :T, ["Float64"])
  for tol in opt(o, :tols, [1e-4, 1e-8, 1e-12]) for lib in opt(o, :libs, COMPETITORS)]

# NFFT.jl also half a decade below each tolerance but the last: the others are compared with it at
# their measured errors, and its time is interpolated between neighbouring points, which on decades
# alone miss choices in between (on Zen 3 W = 10 on a 120³ instead of a 128³ grid at 64³ modes).
pareto_tols(lib, tol, T) = isnfft(lib) && tol > last(tolsweep(T)) ? [tol, tol / sqrt(10)] : [tol]
@suite "pareto" "time against measured error, tolerance sweep, Float64 and Float32, D = 1…3" o -> [
  task(; lib, N=SIZES[D], tol=t, T, threads, budget=opt(o, :budget, 0.1), suite="pareto")
  for threads in opt(o, :threads, [default_threads()]) for D in opt(o, :dims, [1, 2, 3])
  for T in opt(o, :T, ["Float64", "Float32"]) for tol in opt(o, :tols, tolsweep(T))
  for lib in opt(o, :libs, [COMPETITORS; "NonuniformFFTs"]) for t in pareto_tols(lib, tol, T)]

@suite "threads" "strong scaling over the number of threads, tol 1e-4 and 1e-8" o -> [
  task(; lib, N=SIZES[D], tol, threads, budget=opt(o, :budget, 0.1), suite="threads")
  for threads in opt(o, :threads, unique(min.([1, 2, 4, 8, 16], cores())))
  for D in opt(o, :dims, [1, 2, 3]) for tol in opt(o, :tols, [1e-4, 1e-8])
  for lib in opt(o, :libs, COMPETITORS)]

# Comparisons at equal measured error: the other libraries run at `tol`, NFFT.jl on half decades
# around it, so that its time can be interpolated at the error each of them delivers.
own_tols(lib, tol) = isnfft(lib) ? [tol * 10.0^(e / 2) for e in -4:4] : [tol]

const SWEEP_SIZES = Dict(1 => [[2^e] for e in 10:2:22], 2 => [[n, n] for n in (32, 64, 128, 256, 512, 1024, 2048)],
                         3 => [[n, n, n] for n in (16, 24, 32, 48, 64, 96, 128)])
@suite "sizes" "problem size sweep with J = |N| nodes, tol 1e-8" o -> [
  task(; lib, N, tol=t, threads=opt(o, :threads, [default_threads()])[1], budget=opt(o, :budget, 0.1), suite="sizes")
  for D in opt(o, :dims, [1, 2, 3]) for N in SWEEP_SIZES[D] for tol in opt(o, :tols, [1e-8])
  for lib in opt(o, :libs, COMPETITORS) for t in own_tols(lib, tol)]

# Node density J/|N|: N as in the suite sigma (the larger N below J/|N| = 1, so that the sparse cases
# take more than ≈ 2 ms).
const DENSITIES = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
@suite "density" "node density J/|N| = 0.01…100, tol 1e-8, D = 1…3" o -> [
  task(; lib, N, J=round(Int, ρ * prod(N)), tol=t, threads=opt(o, :threads, [default_threads()])[1],
       budget=opt(o, :budget, 0.1), plans=1, suite="density")
  for D in opt(o, :dims, [1, 2, 3]) for ρ in DENSITIES for N in [ρ < 1 ? SIGMA_SIZES_SPARSE[D] : SIGMA_SIZES[D]]
  for tol in opt(o, :tols, [1e-8]) for lib in opt(o, :libs, COMPETITORS) for t in own_tols(lib, tol)]

@suite "nodes" "node distributions (uniform, radial, clustered), D = 2, 3" o -> [
  task(; lib, N=SIZES[D], nodes, tol, threads=opt(o, :threads, [default_threads()])[1], budget=opt(o, :budget, 0.1), suite="nodes")
  for D in opt(o, :dims, [2, 3]) for nodes in ["uniform", "radial", "clustered"]
  for tol in opt(o, :tols, [1e-4, 1e-8]) for lib in opt(o, :libs, COMPETITORS)]

# Accuracy contract (paper M1): delivered error against the requested tolerance for every CPU library,
# uniform random nodes and nodes on a Cartesian lattice, random data and data at the band edge (see
# worker/problems.jl), the tolerance sweep of `pareto`, J = |N|.
@suite "contract" "delivered error against tolerance: all CPU libraries, uniform and Cartesian nodes, random data and the band edge, D = 1…3" o -> [
  task(; lib, N=SIZES[D], nodes, data, tol, T, threads=opt(o, :threads, [default_threads()])[1], budget=opt(o, :budget, 0.05),
       plans=1, suite="contract")
  for D in opt(o, :dims, [1, 2, 3]) for nodes in ["uniform", "cartesian"] for data in ["random", "edge"] for T in opt(o, :T, ["Float64", "Float32"])
  for tol in opt(o, :tols, tolsweep(T))
  for lib in opt(o, :libs, ["NFFT", "FINUFFT", "FINUFFT 2.5", "ducc", "NonuniformFFTs", "NFFT 0.14"])]

# OCT: 1D A-scans; MRI: multi-coil 2D; 3D volumes
const BATCH_CASES = [("oct", [2048], 2048, [1, 8, 64, 512]), ("mri", [256, 256], 65536, [1, 4, 16, 32]),
                     ("volume", [64, 64, 64], 2^18, [1, 4, 8])]
@suite "batch" "many transforms with the same nodes (OCT, multi-coil MRI, volumes)" o -> [
  task(; lib, N, J, L, tol, T, threads=opt(o, :threads, [default_threads()])[1], budget=opt(o, :budget, 0.1),
       suite="batch:" * name)
  for (name, N, J, Ls) in BATCH_CASES if length(N) in opt(o, :dims, [1, 2, 3])
  for L in Ls for T in opt(o, :T, ["Float64"]) for tol in opt(o, :tols, [1e-4, 1e-8])
  for lib in opt(o, :libs, COMPETITORS)]

@suite "real" "real data: RNFFT, NFCT, NFST against the complex NFFT of the same size" o -> [
  [task(; lib, N=SIZES[D], transform, tol, threads=opt(o, :threads, [default_threads()])[1],
        budget=opt(o, :budget, 0.1), suite="real")
   for lib in opt(o, :libs, NFFT_LIBS) if isnfft(lib)
   for D in opt(o, :dims, [1, 2, 3]) for tol in opt(o, :tols, [1e-4, 1e-8])
   for transform in ["nfft", "rnfft", "nfct", "nfst"]];
  [task(; lib, N=SIZES[D], tol, threads=opt(o, :threads, [default_threads()])[1], budget=opt(o, :budget, 0.1), suite="real")
   for lib in opt(o, :libs, ["FINUFFT", "ducc"]) if !isnfft(lib)
   for D in opt(o, :dims, [1, 2, 3]) for tol in opt(o, :tols, [1e-4, 1e-8])];
  [task(; lib="NFFT", N=[2048], J=2048, L=512, transform, tol, threads=opt(o, :threads, [default_threads()])[1],
        budget=opt(o, :budget, 0.1), suite="real:oct")
   for tol in opt(o, :tols, [1e-4, 1e-8]) for transform in ["nfft", "rnfft"]]]

@suite "history" "NFFT.jl against NFFT.jl 0.14 (1 and all threads)" o -> [
  task(; lib, N=SIZES[D], tol, threads, budget=opt(o, :budget, 0.1), suite="history")
  for threads in opt(o, :threads, unique([1, default_threads()])) for D in opt(o, :dims, [1, 2, 3])
  for tol in opt(o, :tols, [10.0^-e for e in 2:2:12]) for lib in opt(o, :libs, ["NFFT", "NFFT 0.14"])]

@suite "nnfft" "NNFFT (type 3) against FINUFFT: time against measured error, D = 1…3" o -> [
  task(; lib, transform="nnfft", N=NNFFT_SIZES[D], J=prod(NNFFT_SIZES[D]), tol, T, threads=opt(o, :threads, [default_threads()])[1],
       budget=opt(o, :budget, 0.1), suite="nnfft")
  for D in opt(o, :dims, [1, 2, 3]) for T in opt(o, :T, ["Float64", "Float32"])
  for tol in opt(o, :tols, T == "Float32" ? [1e-2, 1e-4, 1e-6] : [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12])
  for lib in opt(o, :libs, ["NFFT", "FINUFFT"])]
# sources and targets: prod(N) each, with the space-frequency extent of an NFFT of size N
const NNFFT_SIZES = Dict(1 => [2^16], 2 => [256, 256], 3 => [32, 32, 32])

# GPU timing: throughput, GPU_CALLS_PER_SYNC calls back to back per synchronisation, for every library
# (`--calls-per-sync` overrides it).
const GPU_CALLS_PER_SYNC = 10

@suite "metal" "Apple GPU: NFFT.jl on Metal against mlx-nufft, Float32, tolerance sweep, D = 1…3" o -> [
  task(; lib, N=SIZES[D], tol, T="Float32", threads=opt(o, :threads, [default_threads()])[1],
       budget=opt(o, :budget, 0.1), suite="metal", calls_per_sync=GPU_CALLS_PER_SYNC)
  for D in opt(o, :dims, [1, 2, 3]) for tol in opt(o, :tols, [1e-2, 1e-3, 1e-4, 1e-5])
  for lib in opt(o, :libs, ["NFFT Metal", "mlx-nufft"])]

# Nvidia GPU: NFFT.jl and NonuniformFFTs.jl on CUDA, data on the device; `--sizes big` for J = |N| ≈ 2^22
const BIG_SIZES = Dict(1 => [2^22], 2 => [2048, 2048], 3 => [160, 160, 160])
# cuFINUFFT runs with every combination of its GPU method and upsampling factor (`lib_opts`), so that
# the evaluation takes the best one per case: methods 1 (nonuniform points driven, sorted), 2 (shared
# memory, subproblems) and 3 (output driven; a direction that rejects a method runs the library's
# default, see `lib_opts_used`), σ = 2 and 1.25.
const CUFINUFFT_OPTS = ["gpu_method=$m;upsampfac=$s" for m in (1, 2, 3) for s in (2.0, 1.25)]
lib_variants(lib) = lib == "cuFINUFFT" ? CUFINUFFT_OPTS : [nothing]
@suite "cuda" "Nvidia GPU: NFFT.jl against NonuniformFFTs.jl and cuFINUFFT on CUDA, tolerance sweep, Float64 and Float32, D = 1…3" o -> [
  task(; lib, N=(get(o, :sizes, ["default"])[1] == "big" ? BIG_SIZES : SIZES)[D], tol, T, lib_opts,
       threads=opt(o, :threads, [default_threads()])[1], budget=opt(o, :budget, 0.1), suite="cuda",
       calls_per_sync=GPU_CALLS_PER_SYNC)
  for D in opt(o, :dims, [1, 2, 3]) for T in opt(o, :T, ["Float64", "Float32"]) for tol in opt(o, :tols, tolsweep(T))
  for lib in opt(o, :libs, ["NFFT CUDA", "NonuniformFFTs CUDA", "cuFINUFFT"]) for lib_opts in lib_variants(lib)]

# The optimal σ against the node density J/N: for every σ of the kernel table the smallest W that
# reaches tol (for each of `libs` but revisions NFFT@<rev>), and the planner's choice of every lib
# (an NFFT@<rev> with another cost model, "NFFT Metal" with `--T Float32`). N such that J = 100·N stays
# below ≈ 10^10 taps per transform at 1e-12; for J/N ≤ 1 also a larger N, so that the sparse cases
# take more than ≈ 2 ms (at J/N = 0.3 and 1 both sizes: the effect of N on the optimum). The sizes are
# powers of two, so σ = 2 alone gets a power-of-two grid; at J/N = 0.1, 1, 10 also N without that
# (60000 = 2⁵·3·5⁴, 240², 30³).
const SIGMA_SIZES = Dict(1 => [2^16], 2 => [256, 256], 3 => [32, 32, 32])
const SIGMA_SIZES_SPARSE = Dict(1 => [2^20], 2 => [1024, 1024], 3 => [64, 64, 64])
const SIGMA_SIZES_NOT2 = Dict(1 => [60000], 2 => [240, 240], 3 => [30, 30, 30])
const SIGMA_DENSITIES = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
const SIGMA_TABLE = [round.(1.2:0.05:2.5; digits=2); 2.75:0.25:4]
sigma_cases(o) = [(D, N, ρ, T, tol) for D in opt(o, :dims, [1, 2, 3]) for ρ in opt(o, :densities, SIGMA_DENSITIES)
                  for N in [ρ >= 0.3 ? [SIGMA_SIZES[D]] : []; ρ <= 1 ? [SIGMA_SIZES_SPARSE[D]] : [];
                            ρ in (0.1, 1, 10) ? [SIGMA_SIZES_NOT2[D]] : []]
                  for T in opt(o, :T, ["Float64", "Float32"])
                  for tol in opt(o, :tols, T == "Float32" ? [1e-3, 1e-5] : [1e-4, 1e-8, 1e-12])]
# `--fft FFTL,vendor` (a GPU library) or `--fft FFTL,FFTW` (CPU): every task with each FFT backend.
# A GPU library times throughput (GPU_CALLS_PER_SYNC).
isgpu(lib) = lib in ("NFFT Metal", "NFFT CUDA", "NonuniformFFTs CUDA", "cuFINUFFT", "mlx-nufft")
gpu_cps(lib) = isgpu(lib) ? GPU_CALLS_PER_SYNC : nothing
sigma_tasks(o, suite, threads) = [
  [task(; lib, N, J=round(Int, ρ * prod(N)), tol, T, sigma_req=σ, plans=1, fft_backend, threads,
        budget=opt(o, :budget, 0.1), suite, calls_per_sync=gpu_cps(lib))
   for lib in filter(l -> !startswith(l, "NFFT@"), opt(o, :libs, ["NFFT"])) for fft_backend in opt(o, :fft, [nothing])
   for (D, N, ρ, T, tol) in sigma_cases(o) for σ in SIGMA_TABLE];
  [task(; lib, N, J=round(Int, ρ * prod(N)), tol, T, plans=1, fft_backend, threads, budget=opt(o, :budget, 0.1),
        suite, calls_per_sync=gpu_cps(lib))
   for (D, N, ρ, T, tol) in sigma_cases(o) for lib in opt(o, :libs, ["NFFT"]) for fft_backend in opt(o, :fft, [nothing])]]
@suite "sigma" "σ against node density J/N = 0.01…100: every σ with its smallest W, and the planner (M13)" o ->
  sigma_tasks(o, "sigma", opt(o, :threads, [default_threads()])[1])

# The planner against `measure = true` and against the fastest admissible candidate (paper #3): the
# tasks of `sigma` (every σ of the table with its smallest W, and the planner's choice) and the plan
# with the option `measure`, 1 and 8 threads. Every NFFT.jl row records the cost model's prediction
# `t_model` of trafo + adjoint next to the measured times.
@suite "measure" "planner, measure = true and every σ of the table (the cases of sigma), 1 and 8 threads, cost model against time" o -> [
  [t for threads in opt(o, :threads, unique([1, default_threads()])) for t in sigma_tasks(o, "measure", threads)];
  [task(; lib, N, J=round(Int, ρ * prod(N)), tol, T, plans=1, measure=true, threads, budget=opt(o, :budget, 0.1),
        suite="measure")
   for threads in opt(o, :threads, unique([1, default_threads()]))
   for (D, N, ρ, T, tol) in sigma_cases(o) for lib in filter(l -> l in ("NFFT", "NFFT FFTL"), opt(o, :libs, ["NFFT"]))]]

# Decomposition of a speed ratio NFFT.jl : X (paper M15) into a parameter factor T_jl(rule X)/T_jl(own)
# and an implementation factor T_X/T_jl(rule X): per case the original libraries (with the rule of
# their own choice, to compare the emulation with what they report) and NFFT.jl with the parameters of
# every rule in src/rules.jl, at the tolerances of DECOMP_PRECISIONS; NFFT.jl with its own choice on
# half decades over the whole range (DECOMP_OWN_TOLS), so that its time can be interpolated at the
# error each original delivers (unreachable tolerances end as errors). N as in the suite sigma (J/N =
# 0.1 on the larger N, so that the cases take more than ≈ 2 ms). mlx-nufft runs in Float32 only. FFT
# planning belongs to the implementation: every library, NFFT.jl with a rule included, plans with its
# own default flag and threading (the adapter's default); suite `fftflags` compares the flags.
const DECOMP_LIBS = ["FINUFFT", "FINUFFT 2.5", "ducc", "NonuniformFFTs"]
const DECOMP_PRECISIONS = [("Float64", 1e-4), ("Float64", 1e-8), ("Float64", 1e-12), ("Float32", 1e-5)]
const DECOMP_OWN_TOLS = Dict("Float64" => [10.0^(-e / 2) for e in 4:28], "Float32" => [10.0^(-e / 2) for e in 4:12])
decomp_sizes(o) = [(N, ρ) for D in opt(o, :dims, [1, 2, 3]) for ρ in [0.1, 1, 10]
                   for N in [ρ < 1 ? SIGMA_SIZES_SPARSE[D] : SIGMA_SIZES[D]]]
decomp_rules(T) = filter(r -> T == "Float32" || !startswith(r, "mlx-nufft"), Rules.RULES)
decomp_task(o; lib, N, ρ, T, tol, rule=nothing) =
  task(; lib, N, J=round(Int, ρ * prod(N)), tol, T, rule, plans=1, threads=opt(o, :threads, [default_threads()])[1],
       budget=opt(o, :budget, 0.1), suite="decomposition")
@suite "decomposition" "speed ratio = parameter factor × implementation factor: NFFT.jl with the rules of other libraries (M15)" o -> [
  [decomp_task(o; lib, N, ρ, T, tol, rule)
   for (N, ρ) in decomp_sizes(o) for (T, tol) in DECOMP_PRECISIONS
   if T in opt(o, :T, ["Float64", "Float32"]) && tol in opt(o, :tols, [tol])
   for (lib, rule) in [[("NFFT", r) for r in decomp_rules(T)];
                       [(l, get(Rules.RULE_OF_LIB, l, nothing)) for l in opt(o, :libs, DECOMP_LIBS)]]];
  [decomp_task(o; lib="NFFT", N, ρ, T, tol)
   for (N, ρ) in decomp_sizes(o) for T in opt(o, :T, ["Float64", "Float32"]) for tol in DECOMP_OWN_TOLS[T]]]

# The originals on FFTW with both planning flags, each at its own rule, on the 8 cases of the probes
# (decomp_sizes without 1D at J/N = 10), Float64 1e-8 and Float32 1e-5.
const FLAG_LIBS = Dict("FINUFFT" => ["ESTIMATE", "MEASURE"], "FINUFFT 2.5" => ["ESTIMATE", "MEASURE"],
                       "NonuniformFFTs" => ["MEASURE", "ESTIMATE"])
@suite "fftflags" "the originals on FFTW with FFTW_ESTIMATE and FFTW_MEASURE, 8 cases of the decomposition" o -> [
  task(; lib, N, J=round(Int, ρ * prod(N)), tol, T, rule=get(Rules.RULE_OF_LIB, lib, nothing), fft_flag, plans=1,
       threads=opt(o, :threads, [default_threads()])[1], budget=opt(o, :budget, 0.1), suite="fftflags")
  for (N, ρ) in decomp_sizes(o) if !(length(N) == 1 && ρ == 10)
  for (T, tol) in [("Float64", 1e-8), ("Float32", 1e-5)] if T in opt(o, :T, ["Float64", "Float32"])
  for lib in filter(in(keys(FLAG_LIBS)), opt(o, :libs, DECOMP_LIBS)) for fft_flag in FLAG_LIBS[lib]]

# Ablation (paper #8): NFFT.jl's techniques replaced one at a time by another library's, and the
# cumulative paths towards NFFT.jl 0.14 and FINUFFT, on the 8 cases of the decomposition (Probe 3),
# Float64 1e-8, 1 and 8 threads; every NFFT.jl row with its stage times. `variant` names the
# configuration: "single:<switch>" (NFFT.jl's own parameters; "single:ablated=true" runs the copies
# of the loops with every switch at its default, the control that must time like "single:default"),
# "<path>:base" (the parameters of the
# path's rule on FFTL), "<path>:<steps>" (the steps of the path that are on, by number: forward 1,
# 1+2, …; reverse from the last step) and the original library at its rule ("<path>:original").
# The FFT is a step of its own: FFTL → FFTW's per-dimension passes, then FFTW's whole-grid plan.
const ABL_CASES = [([2^16], 1.0), ([2^20], 0.1), ([256, 256], 1.0), ([256, 256], 10.0), ([1024, 1024], 0.1),
                   ([32, 32, 32], 1.0), ([32, 32, 32], 10.0), ([64, 64, 64], 0.1)]
const ABL_SINGLES = [("default", nothing, nothing), ("fft=FFTW", "FFTW", nothing),
                     ("fft=FFTW;fft=full", "FFTW", "fft=full"), ("fft=FFTW;fft=unpruned", "FFTW", "fft=unpruned"),
                     ("fft=FFTW;fft=pruned_fftw", "FFTW", "fft=pruned_fftw"),
                     [(s, nothing, s) for s in ["ablated=true", "interp=global", "interp=buffer", "halo=false", "halo=false;wrap=index",
                                                "flush=globallock", "flush=reentrant", "flush=atomic", "window=fullhorner",
                                                "coords=permutation", "rowdot2=false", "prefetch=false", "slide=false",
                                                "schedule=chunks", "bufs=pertile", "stagetasks=all"]]...]
# path steps: (name, ablation switch or "fft=FFTW" for the backend or "tile" for 0.14's tile edge)
const ABL_PATHS = [
  ("0.14", "NFFT.jl 0.14", "NFFT 0.14",
   ["fft=FFTW", "fft=full", "flush=reentrant", "halo=false", "window=fullhorner", "coords=permutation", "rowdot2=false",
    "prefetch=false", "tile", "slide=false", "schedule=chunks", "bufs=pertile"]),
  ("finufft", "FINUFFT 2.6-dev", "FINUFFT",
   ["fft=FFTW", "fft=full", "halo=false", "wrap=index", "flush=reentrant", "coords=permutation", "slide=false",
    "schedule=chunks"])]
tile014(D) = D == 1 ? 1024 : D == 2 ? 64 : 16     # NFFT.jl 0.14's _blockSize
function path_config(steps, on, D)
  names = steps[sort(on)]
  sw = filter(s -> s != "fft=FFTW", names)
  # FFTW's whole-grid plan runs on FFTW: in the reverse path it comes on before the backend step
  fftw = "fft=FFTW" in names || any(startswith("fft="), sw)
  sw = [s == "tile" ? "tilesize=$(tile014(D))" : s for s in sw]
  # wrap=index needs halo=false: in the reverse path it comes on before halo=false
  "wrap=index" in sw && !("halo=false" in sw) && push!(sw, "halo=false")
  (fftw ? "FFTW" : nothing), join(sw, ";")
end
function ablation_tasks(o)
  ts = Dict{String,Any}[]
  base(; kw...) = task(; T="Float64", tol=1e-8, plans=1, budget=opt(o, :budget, 0.2), suite="ablation", kw...)
  for threads in opt(o, :threads, unique([1, default_threads()])), (N, ρ) in ABL_CASES
    length(N) in opt(o, :dims, [1, 2, 3]) || continue
    J = round(Int, ρ * prod(N))
    for (name, fb, sw) in ABL_SINGLES
      push!(ts, base(; lib="NFFT", N, J, threads, fft_backend=fb, ablate=sw, stages=true, variant="single:" * name))
    end
    for (path, rule, orig, steps) in ABL_PATHS
      n = length(steps)
      configs = unique([[collect(1:i) for i in 0:n]; [collect(n-i+1:n) for i in 1:n-1]])
      for on in configs
        fb, sw = path_config(steps, on, length(N))
        push!(ts, base(; lib="NFFT", N, J, threads, rule, fft_backend=fb, ablate=sw, stages=true,
                       variant=path * ":" * (isempty(on) ? "base" : join(on, "+"))))
      end
      push!(ts, base(; lib=orig, N, J, threads, rule, variant=path * ":original"))
    end
  end
  filter(t -> t["lib"] in opt(o, :libs, unique(t["lib"] for t in ts)), ts)
end
@suite "ablation" "techniques one at a time and the cumulative paths to NFFT.jl 0.14 and FINUFFT, 8 cases, 1 and 8 threads, stage times (#8)" ablation_tasks

# Share of the FFT and of the other stages (paper #9): NFFT.jl alone with its stage times, on the
# sizes and tolerances of pareto, the densities of density and the sizes of sizes. `--fft FFTL,FFTW`
# for both CPU backends.
@suite "fftshare" "stage times (FFT, resampling, correction, zero fill) of NFFT.jl on the sizes of pareto, density and sizes (#9)" o -> [
  [task(; lib="NFFT", N=SIZES[D], tol, T, fft_backend, stages=true, plans=1, threads, budget=opt(o, :budget, 0.1),
        suite="fftshare:pareto")
   for threads in opt(o, :threads, [default_threads()]) for D in opt(o, :dims, [1, 2, 3])
   for T in opt(o, :T, ["Float64", "Float32"]) for tol in opt(o, :tols, T == "Float32" ? [1e-3, 1e-5] : [1e-4, 1e-8, 1e-12])
   for fft_backend in opt(o, :fft, [nothing])];
  [task(; lib="NFFT", N, J=round(Int, ρ * prod(N)), tol=1e-8, fft_backend, stages=true, plans=1, threads,
        budget=opt(o, :budget, 0.1), suite="fftshare:density")
   for threads in opt(o, :threads, [default_threads()]) for D in opt(o, :dims, [1, 2, 3])
   for ρ in [0.01, 0.1, 1, 10, 100] for N in [ρ < 1 ? SIGMA_SIZES_SPARSE[D] : SIGMA_SIZES[D]]
   for fft_backend in opt(o, :fft, [nothing])];
  [task(; lib="NFFT", N, tol=1e-8, fft_backend, stages=true, plans=1, threads, budget=opt(o, :budget, 0.1),
        suite="fftshare:sizes")
   for threads in opt(o, :threads, [default_threads()]) for D in opt(o, :dims, [1, 2, 3]) for N in SWEEP_SIZES[D]
   for fft_backend in opt(o, :fft, [nothing])]]

# The FFT alone on a GPU (paper #12a): FFTL and the vendor's FFT (Metal's, cuFFT) on powers of two and
# on grids with factors 3 and 5 (those NFFT.jl's planner chooses, workspace notes/gpu.md), forward
# and backward, throughput timing. Time per point: t_trafo / prod(N).
const GPU_FFT_GRIDS = Dict(1 => [[131072], [1048576], [104976], [163840], [90000], [983040]],
                           2 => [[512, 512], [1024, 1024], [432, 432], [400, 400], [1280, 1280], [1250, 1250]],
                           3 => [[64, 64, 64], [128, 128, 128], [72, 72, 72], [80, 80, 80], [120, 120, 120]])
@suite "gpufft" "the FFT alone on a GPU: FFTL against the vendor's FFT, powers of two and 3-/5-smooth grids (#12)" o -> [
  task(; lib, transform="fft", N, T, fft_backend, plans=1, threads=opt(o, :threads, [default_threads()])[1],
       budget=opt(o, :budget, 0.1), suite="gpufft", calls_per_sync=GPU_CALLS_PER_SYNC)
  for D in opt(o, :dims, [1, 2, 3]) for N in GPU_FFT_GRIDS[D] for T in opt(o, :T, ["Float32"])
  for lib in opt(o, :libs, ["NFFT Metal"]) for fft_backend in opt(o, :fft, ["FFTL", "vendor"])]

# Small transforms (paper #16): about 10³ modes in 1D and 2D and the sizes around, J = |N|, NFFT.jl
# with and without its limit on the tasks per stage (ablation switch stagetasks), and ducc.
const SMALL_SIZES = Dict(1 => [[256], [512], [1024], [2048], [4096]], 2 => [[16, 16], [24, 24], [32, 32], [48, 48], [64, 64]])
@suite "small" "small transforms (≈ 10³ modes, 1D and 2D): NFFT.jl with and without its tasks-per-stage limit, ducc (#16)" o -> [
  task(; lib, N, tol, ablate, threads, budget=opt(o, :budget, 0.1), suite="small")
  for threads in opt(o, :threads, [default_threads()]) for D in opt(o, :dims, [1, 2]) for N in SMALL_SIZES[D]
  for tol in opt(o, :tols, [1e-4, 1e-8]) for lib in opt(o, :libs, ["NFFT", "ducc"])
  for ablate in (lib == "NFFT" ? [nothing, "stagetasks=all"] : [nothing])]

# NFFT.jl as a C library and from Python (paper #21), J = |N|, uniform nodes:
# (a) libnfftjl called from C (libnfftjl/bench/bench.c) against NFFT.jl in Julia, same problems,
#     NFFT and adjoint on the standard sizes at 1e-4 and 1e-8, and one case each of RNFFT, NFCT,
#     NFST, NNFFT and a batch (16 transforms of 256²), 1 and 8 threads;
# (b) the Python package nfftjl against FINUFFT's Python interface, built natively and as the PyPI
#     wheel, on the tolerances of pareto (Float64), 8 threads;
# (c) the first plan and transforms in a fresh process: every row of (a) and (b) records them
#     (t_init, t_first_*), and NFFT.jl in a fresh Julia process ("NFFT fresh") on the cases of (a).
# Each part is a suite of its own ("clib-a" …), `clib` runs all three.
clib_a(o) = [
  [task(; lib, N=SIZES[D], tol, threads, budget=opt(o, :budget, 0.1), suite="clib:a")
   for threads in opt(o, :threads, unique([1, default_threads()])) for D in opt(o, :dims, [1, 2, 3])
   for tol in opt(o, :tols, [1e-4, 1e-8]) for lib in opt(o, :libs, ["libnfftjl", "NFFT"])];
  [task(; lib, N, J, L, transform, tol=1e-8, threads, budget=opt(o, :budget, 0.1), suite="clib:a")
   for threads in opt(o, :threads, unique([1, default_threads()]))
   for (transform, N, J, L) in [("rnfft", SIZES[2], prod(SIZES[2]), 1), ("nfct", SIZES[2], prod(SIZES[2]), 1),
                                ("nfst", SIZES[2], prod(SIZES[2]), 1), ("nnfft", NNFFT_SIZES[2], prod(NNFFT_SIZES[2]), 1),
                                ("nfft", [256, 256], 65536, 16)]
   for lib in opt(o, :libs, ["libnfftjl", "NFFT"])]]
clib_b(o) = [task(; lib, N=SIZES[D], tol, threads, budget=opt(o, :budget, 0.1), suite="clib:b")
             for threads in opt(o, :threads, [default_threads()]) for D in opt(o, :dims, [1, 2, 3])
             for tol in opt(o, :tols, tolsweep("Float64"))
             for lib in opt(o, :libs, ["nfftjl Python", "FINUFFT Python native", "FINUFFT Python wheel"])]
clib_c(o) = [merge(t, Dict("lib" => "NFFT fresh", "suite" => "clib:c")) for t in clib_a(o) if t["lib"] == "NFFT"]
@suite "clib-a" "libnfftjl called from C against NFFT.jl in Julia (#21 a)" clib_a
@suite "clib-b" "nfftjl from Python against FINUFFT's Python interface, native and wheel (#21 b)" clib_b
@suite "clib-c" "NFFT.jl in a fresh process: package load, first plan, first transform (#21 c)" clib_c
@suite "clib" "NFFT.jl as a C library and from Python: clib-a, clib-b, clib-c (#21)" o -> [clib_a(o); clib_b(o); clib_c(o)]

const HOMEPAGE = ["pareto", "density", "sizes", "threads", "batch", "real", "nnfft", "nodes", "history"]
@suite "all" "all suites of the documentation (" * join(HOMEPAGE, ", ") * ")" o ->
  reduce(vcat, [SUITES[s](o) for s in HOMEPAGE])

# The figures of the documentation in a fraction of the time: every other point of each sweep
# (NFFT.jl keeps all tolerances, since it is interpolated at the others' errors), only the tolerance
# a figure shows, one plan, half the time budget, two rounds (the report takes the fastest); without
# nodes and history (only in the explorer).
const LITE = ["pareto", "density", "sizes", "threads", "batch", "real", "nnfft"]
decade(x) = isapprox(log10(x), round(log10(x)); atol=1e-3)   # J = round(ρ|N|)
function lite_keep(t)
  s = first(split(t["suite"], ":")); e = round(Int, -log10(t["tol"]))
  s == "pareto" ? isnfft(t["lib"]) || iseven(e) :   # NFFT.jl on the full sweep: interpolated
  s == "nnfft" ? t["lib"] == "NFFT" || t["T"] == "Float32" || e % 4 == 0 :
  s == "density" ? decade(t["J"] / prod(t["N"])) && decade(t["tol"]) :
  s == "sizes" ? decade(t["tol"]) && isodd(findfirst(==(t["N"]), SWEEP_SIZES[length(t["N"])])) :
  s == "threads" ? t["tol"] == 1e-8 && t["threads"] in (1, default_threads()) :
  s == "batch" ? t["tol"] == 1e-8 && t["L"] in (1, last(only(c[4] for c in BATCH_CASES if "batch:" * c[1] == t["suite"]))) :
  s == "real" ? t["tol"] == 1e-8 : true
end
@suite "lite" "the figures of the documentation in less time (" * join(LITE, ", ") * "), ≈ 10 min" o ->
  [merge(t, Dict("budget" => opt(o, :budget, 0.05), "plans" => 1))
   for s in LITE for t in SUITES[s](o) if lite_keep(t)]

# What the plans of NFFT, RNFFT, NFCT and NFST share: construction from the generic and the
# NFFT.jl options, the strategy for batch dimensions, transforms, copies, new nodes and printing.
# A variant provides its core (`make_core`), the node range (`check_nodes`), the size the error
# model sees (`error_size`) and its input size (`input_size`).

const FastPlan{T,D,R} = Union{NFFTPlan{T,D,R},RNFFTPlan{T,D,R},NFCTPlan{T,D,R},NFSTPlan{T,D,R}}

const NFFT_OPTIONS = (:window, :W, :σ, :fft, :tilesize, :gridsize, :measure, :mixed)

# Candidates timed with `measure = true`.
const MEASURE_CANDIDATES = 4

# Number of dimensions of the output, from the type of the `dims` keyword where that determines it
# (all dimensions, a single one), so that the type of the plan is inferred in these cases.
out_ndims(::Val{D}, ::Colon) where {D} = 1
out_ndims(::Val{D}, ::Integer) where {D} = D
out_ndims(::Val{D}, dims) where {D} = D - length(dims) + 1
out_ndims(::NTuple{D,Int}, kwargs) where {D} = Val(out_ndims(Val(D), get(kwargs, :dims, Colon())))

function fast_plan(::Type{P}, k::AbstractMatrix, N::NTuple{D,Int}, g::GenericOptions{T}, ::Val{R}=Val(D - length(g.dims) + 1);
                   window=:auto, W=nothing, σ=nothing, fft=nothing, tilesize=nothing, gridsize=nothing,
                   measure=false, mixed=false) where {P,D,T,R}
  fft = fft_option(g.storage, fft, tilesize, gridsize, T)
  measure isa Bool || throw(ArgumentError("measure must be true or false, got $(repr(measure))"))
  k = fold_nodes(P, k)
  dims = g.dims; Nd = N[dims]; J = size(k, 2)
  mixed = mixed_option(P, mixed, g.storage, T) && mixed_reaches(window, W, σ, g.reltol, Nd)
  kernels = select_kernels(window, W, σ, g.reltol, error_size(P, Nd), J, mixed ? MixedPrecision : T; Ncost=Nd, fft,
                           n=measure ? MEASURE_CANDIDATES : 1, storage=g.storage, nthreads=g.nthreads)
  gridsize = check_gridsize(P, gridsize, Nd, kernels)
  NOut = out_size(N, dims, J)
  build((kernel, acc)) = P{T,D,R}(N, input_size(P, N, dims), NOut, dims, own_nodes(g.storage, k, T),
    kernel, acc, g, fft, tilesize, gridsize, mixed,
    make_engine(P, k, N, dims, kernel, T, fft, tilesize, gridsize, g.nthreads, g.storage, mixed)...)
  p = build(kernels[1])
  length(kernels) == 1 && return p
  # measure: the cost model cannot see how fast the FFT is for a particular grid size
  t = time_plan(p)
  for kernel in kernels[2:end]
    q = build(kernel)
    tq = time_plan(q)
    tq < t && ((p, t) = (q, tq))
  end
  p
end

# Element types of the input and the output of a transform.
data_eltypes(::NFFTPlan{T}) where {T} = (Complex{T}, Complex{T})
data_eltypes(::RNFFTPlan{T}) where {T} = (Complex{T}, T)
data_eltypes(::Union{NFCTPlan{T},NFSTPlan{T}}) where {T} = (T, T)

# Time of a transform and its adjoint (or transpose) on random data, the fastest of `nrep`.
function time_plan(p; nrep=3)
  Tin, Tout = data_eltypes(p)
  S = p.options.storage
  f = to_storage(S, randn(Tin, size_in(p))); fHat = to_storage(S, randn(Tout, size_out(p)))
  back = Tout <: Real && Tin <: Real ? transpose(p) : adjoint(p)
  run() = (mul!(fHat, p, f); mul!(f, back, fHat); synchronize(f))
  run()
  minimum(@elapsed(run()) for _ in 1:nrep)
end

# Wait for the transforms on a device to finish (GPU extension).
synchronize(x) = nothing

# Relative least squares (the small times weigh as much as the large ones) with nonnegative
# coefficients: every term is a cost, and a negative coefficient makes the model predict costs below
# the measured ones, even negative, outside the fitted range. Exact: the best fit over all subsets of
# terms whose free solution is nonnegative (the models have at most five terms).
function nonneg_fit(A, t)
  B = A ./ t; n = size(A, 2); y = ones(length(t))
  best = zeros(n); res = sum(abs2, y)
  for mask in 1:(2^n - 1)
    keep = [isodd(mask >> (i - 1)) for i in 1:n]
    c = zeros(n)
    c[keep] = B[:, keep] \ y
    all(>=(0), c) || continue
    r = sum(abs2, B * c - y)
    r < res && ((best, res) = (c, r))
  end
  best
end

# Two sizes per dimension, each with J = ρ·|N| nodes for every density ρ of `calibrate_cost`.
const CALIBRATION_SIZES = (((2^12,), (2^16,)), ((64, 64), (256, 256)), ((16, 16, 16), (32, 32, 32)))
const CALIBRATION_DENSITIES = (0.01, 0.1, 1, 10, 100)

"""
    NFFT.calibrate_cost(storage=Array; eltype=Float64, densities=(0.01, 0.1, 1, 10, 100), W=4:2:14,
                        σ=(1.25, 1.5, 2.0, 2.5, 4.0), dims=1:3, sizes=CALIBRATION_SIZES, nrep=3, set=true)

Fit the cost model by which plans choose window width and oversampling to NFFTs timed on this
machine: transform and adjoint for random nodes and every combination of the node density `J/|N|`,
`W`, `σ` and the sizes in `sizes[D]` (default 2^12 and 2^16, 64² and 256², 16³ and 32³) in the
dimensions `dims`. The coefficients are nonnegative, so that the model also extrapolates to
densities outside the sweep. With `set`, plans with this `storage` and `eltype` use the result for
the rest of the session. Returns a `Dict` from the dimension to the coefficients, for
[`NFFT.set_cost_model!`](@ref) in a later session.

The built-in models are fitted on an Apple M1 Max (ARM CPUs, 8 threads; GPUs with Metal and
`Float32`), an AMD EPYC 7702 (x86 CPUs, 8 threads) and, for GPUs with `Float64`, on an Nvidia RTX
A6000 (CUDA). Other machines, thread counts and GPUs have other ratios of resampling, FFT and fixed
costs. The default sweep takes a few minutes; fewer densities, widths and sizes keep it short.
"""
function calibrate_cost(S=Array; eltype::Type{T}=Float64, densities=CALIBRATION_DENSITIES, W=4:2:14,
                        σ=(1.25, 1.5, 2.0, 2.5, 4.0), dims=1:3, sizes=CALIBRATION_SIZES, nrep=3, set=true) where {T}
  coef = Dict{Int,Any}()
  for D in dims
    # called without inference: across the dimensions and storages it takes many minutes for GPU plans
    rows = [Base.invokelatest(calibration_row, S, T, N, ρ, w, s, nrep)::Tuple{Vector{Float64},Float64}
            for ρ in densities for w in W for s in σ for N in sizes[D]]
    A = reduce(vcat, permutedims(first(r)) for r in rows)
    t = [last(r) for r in rows]
    coef[D] = Tuple(nonneg_fit(A, t))
  end
  set && set_cost_model!(S, T, merge(Dict{Int,Any}(cost_model(S, T)), coef))
  coef
end

# Cost terms and measured time (ms) of one configuration of `calibrate_cost`.
function calibration_row(S, ::Type{T}, N::NTuple{D,Int}, ρ, w, s, nrep) where {T,D}
  j = max(1, round(Int, ρ * prod(N)))
  k = rand(D, j) .- 0.5
  p = plan_nfft(NFFTBackend(), k, N; precision_options(T)..., storage=S, W=w, σ=s, reltol=1e-2)
  q = parameters(p)
  collect(Float64, cost_terms(S, D, q.W, prod(grid_size(q.σ, N)), j, T)), 1e3 * time_plan(p; nrep)
end

# plan options for the element type of a cost model
precision_options(::Type{T}) where {T} = (; eltype=T)
precision_options(::Type{MixedPrecision}) = (; eltype=Float64, mixed=true)

error_size(P, Nd) = Nd
input_size(P, N, dims) = N
out_size(N, dims, J) = (N[1:first(dims)-1]..., J, N[last(dims)+1:end]...)
# products of the sizes before and after dims (a loop, so that the result is inferred as Int)
function batch_sizes(N, dims)
  L1 = L3 = 1
  for d in eachindex(N)
    d < first(dims) && (L1 *= N[d])
    d > last(dims) && (L3 *= N[d])
  end
  L1, L3
end

# How batch dimensions are handled (`strategy`):
# - :single: no batch dimensions, or a device core that handles them itself
# - :slices: many or small slices in parallel on single-threaded cores (`core` is the vector of cores)
# - :loop: one transform per slice on the threaded core
# - :lead, :trail: the batch kernels of the NFFT (`batch_strategy`)
# The plan is set up on the CPU (parameters, binning, window); a device core moves what the
# transforms need to the device.
function make_engine(P, k, N, dims, kernel::KernelEntry, ::Type{T}, fft, tilesize, gridsize, nthreads,
                     storage, mixed=false) where {T}
  Nd = N[dims]; J = size(k, 2)
  L1, L3 = batch_sizes(N, dims); L = L1 * L3
  k = k isa Array ? k : Array(k)
  check_nodes(P, k)
  if mixed
    return :single, mixed_core(k, Nd, kernel, T, fft, nthreads, storage, L1, L3)
  elseif !(storage <: Array) || L == 1
    return :single, make_core(P, k, Nd, kernel, T, fft, tilesize, gridsize, nthreads, storage, L1, L3)
  end
  use_slices(L, J + prod(Nd), nthreads) &&
    return :slices, single_cores(make_core(P, k, Nd, kernel, T, fft, tilesize, gridsize, nthreads, storage, 1, 1), L)
  strategy = batch_strategy(P, length(dims), L1, L3)
  strategy === :loop || return batch_engine(strategy, k, Nd, kernel, T, fft, tilesize, gridsize, nthreads, L1, L3)
  :loop, make_core(P, k, Nd, kernel, T, fft, tilesize, gridsize, nthreads, storage, 1, 1)
end

batch_strategy(P, Dd, L1, L3) = :loop

# Nodes must be finite and in [−1/2, 1/2] (1/2 is the same node as −1/2); anything else would be
# binned outside the grid.
check_nodes(P, k) = check_range(k, -0.5, 0.5, "nodes must be finite and in [-1/2, 1/2]")

# The NFFT and the RNFFT are 1-periodic in each node coordinate, so nodes in [−1, 1] are folded into
# [−1/2, 1/2] (a copy, only if one lies outside). Measured trajectories slightly beyond the edge
# (MRI after a gradient delay correction) thus need no clipping. Nodes beyond ±1 are rejected: more
# likely nodes in other units (radians) than a trajectory. The NFCT and NFST are not folded: the
# sine is odd, folding would change the sign of the data.
fold_nodes(P, k) = k
function fold_nodes(::Type{<:Union{NFFTPlan,RNFFTPlan}}, k::AbstractMatrix)
  kc = k isa Array ? k : Array(k)
  in_range(kc, -0.5, 0.5) && return k
  check_range(kc, -1.0, 1.0, "nodes must be finite and in [-1, 1] (folded into [-1/2, 1/2])")
  return map(x -> x - round(x), kc)
end

function in_range(k, lo, hi)
  ok = true
  @inbounds @simd for i in eachindex(k)
    ok &= (lo <= k[i]) & (k[i] <= hi)
  end
  ok
end

# Throws for the first entry of k outside [lo, hi] (NaN fails both comparisons). The reduction
# without an early exit vectorises; a branch per node costs as much as the binning.
function check_range(k, lo, hi, msg)
  in_range(k, lo, hi) || throw(ArgumentError("$msg, found $(k[findfirst(x -> !(lo <= x <= hi), k)])"))
  nothing
end

# The FFT backend of a plan. The tile size and the grid size are options of the CPU code; plans on
# a device reject them instead of ignoring them. FFTL is the default everywhere; on a device the
# array type's FFT (AbstractFFTs) is the alternative.
function fft_option(storage, fft, tilesize, gridsize, ::Type{T}) where {T}
  fft === nothing || fft isa AbstractFFTBackend || throw(ArgumentError(
    "fft must be an FFT backend such as FFTLBackend() or FFTWBackend(), got $(repr(fft))"))
  T === Float16 && throw(ArgumentError("eltype = Float16 is not supported, use Float32"))
  tilesize === nothing || (tilesize isa Integer && tilesize >= 1) ||
    throw(ArgumentError("tilesize must be a positive integer, got $(repr(tilesize))"))
  if storage <: Array
    fft = something(fft, FFTLBackend())
    fft isa FFTLBackend && !(T <: Union{Float32,Float64}) && throw(ArgumentError(
      "FFTL computes in Float32 and Float64; for eltype = $T use fft = FFTABackend() (needs `using FFTA`)"))
    return fft
  end
  tilesize === nothing && gridsize === nothing ||
    throw(ArgumentError("the options tilesize and gridsize are not supported with storage = $storage"))
  fft === nothing || fft isa Union{FFTLBackend,AbstractFFTsBackend} ||
    throw(ArgumentError("storage = $storage supports fft = FFTLBackend() or AbstractFFTsBackend(), got $fft"))
  something(fft, FFTLBackend())
end

# `mixed = true`: the window sums of a Float64 plan on a device may run in Float32.
function mixed_option(P, mixed, storage, ::Type{T}) where {T}
  mixed isa Bool || throw(ArgumentError("mixed must be true or false, got $(repr(mixed))"))
  mixed || return false
  P <: NFFTPlan && !(storage <: Array) && T === Float64 || throw(ArgumentError(
    "mixed = true is supported for the NFFT with eltype = Float64 on a GPU, got $(nameof(P)) with " *
    "eltype = $T and storage = $storage"))
  true
end

# The grid size of a plan: `nothing` (from σ and W, see `grid_size`) or Ñ per dimension of dims. A
# given Ñ must hold the oversampled modes (Ñ ≥ σN, the window is designed for σ) and the halo (Ñ ≥ W).
check_gridsize(P, ::Nothing, Nd::NTuple{D,Int}, kernels) where {D} = nothing
function check_gridsize(P, gridsize, Nd::NTuple{D,Int}, kernels) where {D}
  P <: NFFTPlan || throw(ArgumentError("the option gridsize is supported for the NFFT only"))
  Ñ = gridsize isa Integer ? ntuple(_ -> Int(gridsize), D) : Tuple(gridsize)
  (Ñ isa NTuple{D,Integer}) ||
    throw(ArgumentError("gridsize must be an integer or have one entry per transformed dimension ($D)"))
  for (kernel, _) in kernels, d in 1:D
    Ñ[d] >= kernel.W && Ñ[d] >= kernel.σ * Nd[d] || throw(ArgumentError(
      "gridsize $(Ñ[d]) in dimension $d is below σN = $(kernel.σ * Nd[d]) or W = $(kernel.W)"))
  end
  collect(Int, Ñ)
end

plan_grid(kernel, Nd::NTuple{D,Int}, gridsize) where {D} =
  gridsize === nothing ? grid_size(kernel.σ, Nd, kernel.W) : NTuple{D,Int}(gridsize)

# Core of a plan whose data live on a device (GPU array types); implemented by the GPU extension.
device_core(storage, args...) = throw(ArgumentError(
  "storage = $storage is not supported; for GPU arrays load the GPU package (CUDA, AMDGPU, Metal, …)"))

# The nodes as the plan returns them (`nodes(p)`): in the storage of the plan, on a device in the
# precision T of the plan (devices may lack Float64).
to_storage(::Type{S}, k) where {S} = k isa S ? k : S(Array(k))
to_storage(::Type{S}, k, ::Type{T}) where {S,T} = S <: Array || k isa S ? k : S(Array{T}(k))
# A plan keeps its own copy of the nodes: `nodes(p)` must keep showing the nodes the plan transforms
# with, also after the caller changes the array it passed in.
own_nodes(::Type{S}, k, ::Type{T}) where {S,T} = (c = to_storage(S, k, T); c === k ? copy(k) : c)

AbstractNFFTs.size_in(p::FastPlan) = p.Nin
AbstractNFFTs.size_out(p::FastPlan) = p.NOut
AbstractNFFTs.nodes(p::FastPlan) = p.k
AbstractNFFTs.backend(::FastPlan) = NFFTBackend()
AbstractNFFTs.accuracy(p::FastPlan) = p.accuracy

"""
    NFFT.parameters(p) -> (; window, W, σ)

Window family, window width and oversampling factor the plan uses.
"""
parameters(p::FastPlan) = (window=p.kernel.window, W=p.kernel.W, σ=p.kernel.σ)

Base.copy(c::Union{NFFTCore,BatchCore,RNFFTCore,RealCore}) = copy_core(c, c.nthreads)

# A copy shares the read-only parts of its cores (kernel, correction factors, binned nodes) and
# gets its own work arrays, so that copies can run concurrently.
function Base.copy(p::FastPlan)
  core = p.strategy === :slices ? single_cores(p.core[1], length(p.core)) : copy(p.core)
  typeof(p)(p.N, p.Nin, p.NOut, p.dims, p.k, p.kernel, p.accuracy, p.options, p.fft, p.tilesize, p.gridsize, p.mixed, p.strategy,
            core)
end

function AbstractNFFTs.nodes!(p::FastPlan{T}, k::AbstractMatrix) where {T}
  size(k, 1) == length(p.dims) || throw(DimensionMismatch("nodes must have $(length(p.dims)) rows"))
  k = fold_nodes(typeof(p), k)
  p.strategy, p.core = make_engine(typeof(p), k, p.N, p.dims, p.kernel, T, p.fft, p.tilesize, p.gridsize,
                                                   p.options.nthreads, p.options.storage, p.mixed)
  p.k = own_nodes(p.options.storage, k, T)
  p.NOut = out_size(p.N, p.dims, size(k, 2))
  p
end

function Base.show(io::IO, p::FastPlan{T}) where {T}
  e = p.kernel
  print(io, "$(nameof(typeof(p))){$T} of size $(p.N) along dims $(p.dims) at $(size(p.k, 2)) nodes: ",
        "$(nameof(typeof(e.window))) window, W = $(e.W), σ = $(e.σ), predicted error $(p.accuracy)", p.mixed ? ", window sums in Float32" : "")
end

# the core of a plan without batch dimensions, for the stage interface
function full_core(p::FastPlan{T,D}) where {T,D}
  p.dims == 1:D || throw(ArgumentError("the stage interface needs a plan without batch dimensions"))
  p.core
end

check_size(a, sz, what) = size(a) == sz ||
  throw(DimensionMismatch("$what has size $(size(a)), the plan expects $sz"))
check_sizes(p, f, fHat) = (check_size(f, p.Nin, "input"); check_size(fHat, p.NOut, "output"))

function LinearAlgebra.mul!(fHat::AbstractArray, p::FastPlan, f::AbstractArray)
  check_sizes(p, f, fHat)
  transform!(Val(p.strategy), p, p.core, fHat, f)
  fHat
end

function LinearAlgebra.mul!(f::AbstractArray, pl::AdjointPlan{<:FastPlan}, fHat::AbstractArray)
  p = parent(pl)
  check_sizes(p, f, fHat)
  transform_adjoint!(Val(p.strategy), p, p.core, f, fHat)
  f
end

# The core argument makes these the function barrier into code specialised on the kernel.
transform!(::Val{:single}, p, c, fHat, f) = trafo_core!(vec(fHat), c, core_input(c, f))
transform_adjoint!(::Val{:single}, p, c, f, fHat) = adjoint_core!(core_input(c, f), c, vec(fHat))

# Without batch dimensions the input may still have size-1 dimensions around dims, e.g. (1, N) with
# dims = 2. The RNFFT core halves the first dimension of its input, so it gets the slice shape.
core_input(c, f) = f
core_input(c::RNFFTCore, f) = reshape(f, slice_size(c))

# Batch dimensions before and after `dims`: the arrays are viewed as (L1, slice..., L3) and
# (L1, J, L3); `slice_size(c)` is the input size of one transform of the core.
function slice_views(p, c, f, fHat)
  L1, L3 = batch_sizes(p.N, p.dims)
  S = slice_size(c)
  reshape(f, L1, S..., L3), reshape(fHat, L1, :, L3), L1, L3, ntuple(_ -> Colon(), Val(length(S)))
end

function transform!(::Val{:loop}, p, c, fHat, f)
  fr, gr, L1, L3, cs = slice_views(p, c, f, fHat)
  for b in 1:L3, a in 1:L1
    trafo_core!(view(gr, a, :, b), c, view(fr, a, cs..., b))
  end
end
function transform_adjoint!(::Val{:loop}, p, c, f, fHat)
  fr, gr, L1, L3, cs = slice_views(p, c, f, fHat)
  for b in 1:L3, a in 1:L1
    adjoint_core!(view(fr, a, cs..., b), c, view(gr, a, :, b))
  end
end

function transform!(::Val{:slices}, p, cores, fHat, f)
  fr, gr, L1, L3, cs = slice_views(p, cores[1], f, fHat)
  slices_parallel(cores, L1, L3) do c, a, b
    trafo_core!(view(gr, a, :, b), c, view(fr, a, cs..., b))
  end
end
function transform_adjoint!(::Val{:slices}, p, cores, f, fHat)
  fr, gr, L1, L3, cs = slice_views(p, cores[1], f, fHat)
  slices_parallel(cores, L1, L3) do c, a, b
    adjoint_core!(view(fr, a, cs..., b), c, view(gr, a, :, b))
  end
end

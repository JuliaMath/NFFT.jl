# NFFT, RNFFT, NFCT and NFST on GPUs: the stages as KernelAbstractions kernels, the FFTs from FFTL
# (its KernelAbstractions kernels) or through AbstractFFTs (cuFFT, rocFFT, Metal's FFT). The plan is set up on the CPU (parameters, binning,
# window polynomial); the device holds, per node in binned order, the offset into the padded grid
# and the fractional coordinate s ∈ [−1, 1] of every dimension, so that the kernels evaluate the
# window in the working precision T (Metal has no Float64) while the grid position itself was
# computed in Float64.
#
# Batch dimensions: the data are viewed as (L1, N..., L3) and (L1, J, L3), the grids as (..., L)
# with L = L1·L3; every kernel runs over all L transforms at once and the FFTs are batched.
#
# Closures inside a @kernel that capture its local variables are boxed (KernelAbstractions wraps the
# body), and a boxed variable crashes the Metal compiler instead of raising an error: kernels call
# helper functions that take everything as arguments.
module NFFTGPUExt

using NFFT, NFFT.AbstractNFFTs
using NFFT: halo, gridpos, weights, mirror, FFTL
using AbstractFFTs: plan_fft!, plan_bfft!, plan_rfft, plan_brfft
using LinearAlgebra: LinearAlgebra, mul!
using GPUArrays: AbstractGPUArray
using KernelAbstractions
const KA = KernelAbstractions

const WORKGROUP = 128

# Adjoint resampling by tiles of the padded grid (`adjoint_tile_kernel!`): workgroup size, nodes per
# chunk, preferred tile edge, and the local memory a workgroup may use (32 KB: Metal's limit, below
# CUDA's 48 KB of static shared memory).
const TILE_WORKGROUP = 64
const TILE_CHUNK = 32
tile_edge(D) = D == 2 ? 32 : 8
const LOCAL_BYTES = 32 * 1024
# Float64 does not run on Metal: up to CUDA's 48 KB (AMD has 64 KB).
local_bytes(T) = T === Float64 ? 48 * 1024 : LOCAL_BYTES

# Resampling by subproblems (`adjoint_sub_kernel!`, `resample_sub_kernel!`, Float32): workgroup
# size, nodes per subproblem and per chunk, largest bin edge. The edges in 1D and 2D are below what
# the local memory allows: with smaller tiles several workgroups share a core, measured 12–15 %
# faster on the M1 Max than the largest tiles.
const SUB_WORKGROUP = 256
const SUB_MAX = 1024
const SUB_CHUNK = 32
sub_edge(D) = D == 1 ? 1024 : D == 2 ? 32 : 16

## nodes and resampling (shared by all transforms)

# Nodes are sorted by bins of the start of their support in the padded grid; bin edges are the tile
# edges. `nt` tiles per dimension, linear tile index with dimension 1 fastest (`tstr` its strides),
# nodes of tile t at tileptr[t]:tileptr[t+1]-1.
struct Tiles{D,P}
  B::NTuple{D,Int}
  nt::NTuple{D,Int}
  tstr::NTuple{D,Int}
  bstr::NTuple{D,Int}
  C::Int                    # nodes per iteration: their weights fit next to the tile
  tileptr::P
end

# Subproblems: the nodes of bin `bin[i]` (linear bin index, dimension 1 fastest) from `start[i]`,
# `count[i]` ≤ SUB_MAX of them; `nb` bins of edge B per dimension.
struct Subproblems{D,P}
  B::NTuple{D,Int}
  nb::NTuple{D,Int}
  bstr::NTuple{D,Int}
  start::P
  count::P
  bin::P
end

struct Nodes{K,O,S,P,TL,SP}
  W::Int
  kernel::K
  offs::O                    # (D, J) Int32: index of support point 0 in the padded grid, minus 1
  ss::S                      # (D, J) fractional coordinates s = 2t − 1 in T
  perm::P                    # binned order → input index
  tiles::TL                  # Tiles: adjoint resampling by tiles
  subs::SP                   # Subproblems: by subproblems; both nothing: by atomic additions
end

col_strides(n) = (s = 1; map(x -> (r = s; s *= x; r), n))

# Tile edges for the adjoint resampling by tiles: at least W − 1, so that a tile needs the nodes of
# its own bin and of the previous one per dimension; nothing in 1D (one work-item per node with
# atomics is fast there) and when the local buffers do not fit.
function tile_edges(D, W, T)
  D in (2, 3) || return nothing
  B = ntuple(_ -> max(tile_edge(D), W - 1), D)
  # the largest chunk of nodes per iteration whose weights, offsets and values fit the local memory
  # next to the tile accumulators
  C = min(TILE_CHUNK, max(1, (local_bytes(T) - 2sizeof(T) * prod(B)) ÷ (D * (W * sizeof(T) + 4) + 2 * sizeof(T))))
  bytes = 2sizeof(T) * prod(B) + C * D * (W * sizeof(T) + 4) + 2C * sizeof(T)
  bytes <= local_bytes(T) ? (B, C) : nothing
end

# Bin edges for the resampling by subproblems: the largest up to `sub_edge` for which the padded
# tile (B + W per dimension, two values of the accumulation type), a chunk of nodes and the reduction
# buffer fit into the local memory; the larger the bins, the fewer tile points overlap and are
# flushed twice. In Float64 in 3D up to W = 8, with bins of 5 to 8 points: wider windows leave bins
# of 3 points and less, and the adjoint resampling by tiles is as fast or faster (RTX A6000).
sub_edges(D, W, ::Type{NFFT.MixedPrecision}) = sub_edges(D, W, Float32)
function sub_edges(D, W, T)
  T === Float32 || (T === Float64 && (D <= 2 || W <= 8)) || return nothing
  bytes = D == 3 ? local_bytes(T) : LOCAL_BYTES
  chunk = SUB_CHUNK * (D * W * sizeof(T) + 4D + 2sizeof(T)) + SUB_WORKGROUP * sizeof(T)
  for b in sub_edge(D):-1:1
    2sizeof(acc_type(T)) * (b + W)^D + chunk <= bytes && return ntuple(_ -> b, D)
  end
  nothing
end

# Whether the direct transform gathers by subproblems too. In Float64 in 3D the small bins make
# loading the tiles more expensive than gathering from the padded grid (RTX A6000: 1.3× at W = 6,
# 2× at W = 8).
gather_by_subs(D, T) = !(D == 3 && T === Float64)

# Accumulation type of the adjoint subproblems: Int32 fixed point for Float32 (Metal has no atomic
# float additions in local memory), the float itself for Float64 (which Metal does not support).
acc_type(::Type{Float32}) = Int32
acc_type(::Type{T}) where {T} = T
@inline to_acc(::Type{A}, x) where {A<:Integer} = fixed(x)
@inline to_acc(::Type{A}, x) where {A} = A(x)

# Cost model (see NFFT.cost_terms): fixed cost, nodes, taps J·W^D, grid points and the tile points
# flushed by the adjoint resampling by subproblems, for uniformly distributed nodes (bins of edge b,
# nb = M/b^D of them, ≈ nb·(1 − e^(−J/nb)) occupied, at least J/SUB_MAX subproblems).
function NFFT.cost_terms(::Type{<:AbstractGPUArray}, D, W, M, J, T)
  B = sub_edges(D, W, T)
  flush = B === nothing ? 0.0 :
    (b = B[1]; nb = M / b^D; (b + W)^D * max(nb * (1 - exp(-J / nb)), J / SUB_MAX))
  (1.0, Float64(J), Float64(J) * W^D, Float64(M), flush)
end

# Fitted on an M1 Max (Metal, Float32) by `NFFT.calibrate_cost(MtlArray; eltype=Float32)`.
const GPU_COST = Dict(1 => [0.611, 0.0, 1.23e-7, 4.17e-7, 2.68e-8],
                      2 => [0.546, 0.0, 3.69e-8, 1.87e-7, 3.56e-7],
                      3 => [0.642, 3.20e-7, 1.01e-8, 0.0, 3.05e-7])
# Float64 (not on Metal): fitted on an RTX A6000 (CUDA) by `NFFT.calibrate_cost(CuArray; eltype=Float64,
# densities=(0.1, 1, 10), sizes=(((2^16,), (2^20,)), ((256, 256), (1024, 1024)), ((32, 32, 32), (96, 96, 96))))`:
# the default sizes are too small for the grid term on a GPU.
const GPU_COST_F64 = Dict(1 => [0.0640, 0.0, 1.01e-7, 1.25e-6, 0.0],
                          2 => [0.156, 3.58e-6, 5.42e-8, 8.79e-7, 0.0],
                          3 => [0.0859, 0.0, 4.98e-8, 5.71e-7, 0.0])
# Window sums in Float32 on a Float64 grid (`mixed = true`): fitted on an RTX A6000 with the same densities and sizes,
# W = 4, 6, 8 and σ = 1.25, 1.75; model/measured 0.75–1.2.
const GPU_COST_MIXED = Dict(1 => [0.0775, 3.33e-7, 7.11e-10, 9.78e-7, 6.63e-8],
                            2 => [0.0582, 3.65e-7, 2.0e-9, 8.59e-7, 5.76e-8],
                            3 => [0.0894, 3.5e-7, 3.08e-9, 5.84e-7, 4.16e-8])
NFFT.default_cost(::Type{<:AbstractGPUArray}, T) = GPU_COST
NFFT.default_cost(::Type{<:AbstractGPUArray}, ::Type{Float64}) = GPU_COST_F64
NFFT.default_cost(::Type{<:AbstractGPUArray}, ::Type{NFFT.MixedPrecision}) = GPU_COST_MIXED
NFFT.device_cost(S::Type{<:AbstractGPUArray}, T, W, M, J, D) = NFFT.model_cost(S, T, W, M, J, D)
# Widths whose subproblem tiles do not fit into local memory fall back to the tile kernel or to
# global atomics: on an M1 Max (Float32, 3D, W = 14) 6–26× slower than the best kernel that fits.
# In Float64 in 3D the tile kernel takes over without a loss, so there every width is as good.
NFFT.device_preferred_width(::Type{<:AbstractGPUArray}, T, W, D) =
  (D == 3 && T === Float64) || sub_edges(D, W, T) !== nothing || sub_edges(D, 1, T) === nothing

# JLArrays (tests) run synchronously and have no `synchronize`
function NFFT.synchronize(x::AbstractGPUArray)
  b = KA.get_backend(x)
  applicable(KA.synchronize, b) && KA.synchronize(b)
  nothing
end

# Whether a backend runs the tile and subproblem kernels, whose barriers sit inside loops: GPUs do,
# backends that execute kernels as CPU loops (JLArrays in the tests) do not.
use_tiles(backend) = true

# Nodes k (CPU) on a periodic grid of Ñ points per dimension (`gridpos`), padded grid of size P.
function Nodes(storage, k::Matrix, Ñ::NTuple{D,Int}, P::NTuple{D,Int}, W, φ, ::Type{T}) where {D,T}
  K = NFFT.make_kernel(φ, W, T)
  # binned order: work-items with neighbouring indices touch neighbouring parts of the grid
  gpu = use_tiles(KA.get_backend(storage(Int32[])))
  Bs = gpu ? sub_edges(D, W, T) : nothing
  BC = gpu && Bs === nothing ? tile_edges(D, W, T) : nothing
  Bt = BC === nothing ? nothing : first(BC)
  B = something(Bs, Bt, ntuple(_ -> D == 1 ? 1024 : 16, D))
  nt = cld.(P, B)
  offs, ss, perm, tileptr = bin_nodes(k, Ñ, W, T, B, nt)
  tiles = Bt === nothing ? nothing : Tiles(B, nt, col_strides(nt), col_strides(B), last(BC), storage(Int32.(tileptr)))
  subs = Bs === nothing ? nothing : subproblems(storage, B, nt, tileptr)
  Nodes(W, K, storage(offs), storage(ss), storage(perm), tiles, subs)
end

# Support offsets and fractional positions of the nodes, sorted (stably, by counting) by the bin of
# edges B, nt bins per dimension, that holds the start of their support; the permutation and the
# start of each bin's nodes.
function bin_nodes(k, Ñ::NTuple{D,Int}, W, ::Type{T}, B::NTuple{D,Int}, nt::NTuple{D,Int}) where {D,T}
  J = size(k, 2)
  tstr = col_strides(nt)
  offs = Matrix{Int32}(undef, D, J)
  ss = Matrix{T}(undef, D, J)
  bin = Vector{Int32}(undef, J)
  Threads.@threads for j in 1:J
    t = 1
    for d in 1:D
      o, x = NFFT.support_offset(k[d, j], Ñ[d], W, T)
      offs[d, j] = o; ss[d, j] = x
      t += (o ÷ B[d]) * tstr[d]
    end
    bin[j] = t
  end
  counts = zeros(Int, prod(nt))
  for t in bin
    counts[t] += 1
  end
  binptr = cumsum([1; counts])
  next = binptr[1:end-1]
  perm = Vector{Int32}(undef, J)
  for j in 1:J
    t = bin[j]
    perm[next[t]] = j
    next[t] += 1
  end
  offs_s = Matrix{Int32}(undef, D, J)
  ss_s = Matrix{T}(undef, D, J)
  Threads.@threads for i in 1:J
    j = perm[i]
    for d in 1:D
      offs_s[d, i] = offs[d, j]; ss_s[d, i] = ss[d, j]
    end
  end
  offs_s, ss_s, perm, binptr
end

function subproblems(storage, B, nb, binptr)
  start = Int32[]; count = Int32[]; bin = Int32[]
  for t in 1:prod(nb), q in binptr[t]:SUB_MAX:binptr[t+1]-1
    push!(start, q); push!(count, min(SUB_MAX, binptr[t+1] - q)); push!(bin, t)
  end
  Subproblems(B, nb, col_strides(nb), storage(start), storage(count), storage(bin))
end

# Written out per dimension: through ntuple's closure the weights become a device function that
# receives the kernel by pointer, and every work-item copies its coefficients to local memory.
@generated function node_weights(K, ss, q, ::Val{D}) where {D}
  quote
    $(Expr(:meta, :inline))
    ($([:(weights(K, @inbounds(ss[$d, q]))) for d in 1:D]...),)
  end
end
@inline node_offset(offs, q, ::Val{D}) where {D} = ntuple(d -> Int(@inbounds(offs[d, q])), Val(D))
# the first D indices
@inline front(I, ::Val{D}) where {D} = ntuple(d -> I[d], Val(D))
# batch index l = a + (b − 1)·L1
@inline batch(l, L1) = ((l - 1) % L1 + 1, (l - 1) ÷ L1 + 1)

# One work-item per node and transform, the nodes of transform 1 first; `out` is (L1, J, L3), `g`
# the padded grids (P points each, strides `str`) as one vector.
@kernel function resample_kernel!(out, @Const(g), K, @Const(offs), @Const(ss), @Const(perm), J, L1, str, ng,
                                  ::Val{D}, ::Val{W}) where {D,W}
  r, l = split_batch(@index(Global, Linear), J)
  q = Int(r) + 1
  ws = node_weights(K, ss, q, Val(D))
  base = sum(ntuple(d -> @inbounds(offs[d, q]) * str[d], Val(D)))
  a, b = batch(l, L1)
  @inbounds out[a, perm[q], b] = gather(g, (l - 1) * ng, base, ws, str, Val(D), Val(W))
end

# Σ weights × grid values over the support whose first point has the 0-based index `base` in the
# grid starting after `o`. Fully unrolled: with loops the weights are indexed at run time and go to
# local memory (on CUDA 2–3× slower in Float64 from W = 10).
# Accumulated term by term: a sum over a tuple of the terms keeps all of them live.
@inline gather(g, o, base, ws, str, ::Val{D}, ::Val{W}) where {D,W} = gather_unrolled(g, o, base, ws, str, Val(D), Val(W))

# LLVM 15 (Julia 1.10) compiles the W^3 terms in 3D for minutes from W = 10 on CUDA (W = 13: 135 s
# against 8 s with LLVM 20). There the last dimension is a loop: W^2 terms per iteration, run time
# 2–2.5× of the unrolled form in Float64 (W = 10, 13), unchanged in Float32 (W ≤ 8).
@static if Base.libllvm_version < v"16"
  @inline function gather(g, o, base, ws, str, ::Val{3}, ::Val{W}) where {W}
    s = zero(eltype(g))
    for i in Int32(1):Int32(W)
      s += @inbounds(ws[3][i]) * gather_unrolled(g, o, base + (i - Int32(1)) * str[3], ws, str, Val(2), Val(W))
    end
    s
  end
end

@generated function gather_unrolled(g, o, base, ws, str, ::Val{D}, ::Val{W}) where {D,W}
  term = D == 1 ? :(@inbounds(ws[1][i]) * @inbounds(g[o + Int(base + Int32(i))])) :
    :(@inbounds(ws[D][i]) * gather_unrolled(g, o, base + Int32(i - 1) * str[D], ws, str, Val(D - 1), Val(W)))
  quote
    $(Expr(:meta, :inline))
    s = zero(eltype(g))
    Base.Cartesian.@nexprs $W i -> (s += $term)
    s
  end
end

# `gr` is the padded grid as real numbers with a leading dimension (re, im) for complex grids, of
# length 1 for real grids: atomic additions exist for real numbers only.
@kernel function resample_adjoint_kernel!(gr, K, @Const(offs), @Const(ss), @Const(perm), @Const(vals), L1,
                                          ::Val{D}, ::Val{W}) where {D,W}
  q, l = @index(Global, NTuple)
  ws = node_weights(K, ss, q, Val(D))
  off = node_offset(offs, q, Val(D))
  a, b = batch(l, L1)
  v = @inbounds vals[a, perm[q], b]
  w1v = ws[1] .* v
  for It in CartesianIndices(ntuple(_ -> Base.OneTo(W), Val(D - 1)))
    wt = prod(ntuple(d -> ws[d+1][It[d]], Val(D - 1)); init=one(eltype(gr)))
    jt = Base.tail(off) .+ Tuple(It)
    for i in 1:W
      atomic_add!(gr, (off[1] + i, jt..., l), wt * w1v[i])
    end
  end
end

@inline atomic_add!(gr, I, c::Real) = (KA.@atomic :monotonic gr[1, I...] += c; nothing)
@inline function atomic_add!(gr, I, c::Complex)
  KA.@atomic :monotonic gr[1, I...] += real(c)
  KA.@atomic :monotonic gr[2, I...] += imag(c)
  nothing
end

real_view(gp::AbstractArray{<:Complex}) = reinterpret(reshape, real(eltype(gp)), gp)
real_view(gp::AbstractArray{<:Real}) = reshape(gp, 1, size(gp)...)

# Adjoint resampling by tiles, without atomics and deterministic: one workgroup per tile of the
# padded grid and transform accumulates in local memory. It takes the nodes of the 2^D bins that can
# reach the tile in chunks (weights, offsets and values into local memory); for each node the
# work-items split the intersection of its support with the tile, and a barrier separates the nodes.
# The tile is then written to the padded grid, which it covers exactly once. D = 2, 3.
@kernel function adjoint_tile_kernel!(gp, K, @Const(offs), @Const(ss), @Const(perm),
                                      @Const(vals), @Const(tileptr), nt, B, tstr, bstr, L1,
                                      ::Val{D}, ::Val{W}, ::Val{S}, ::Val{C}, ::Type{T}) where {D,W,S,C,T}
  t, lb = batch(@index(Group, Linear), prod(nt))
  a0, b0 = batch(lb, L1)
  li = @index(Local, Linear)
  gs = @groupsize()[1]
  bre = @localmem T (S,)
  bim = @localmem T (S,)
  wb = @localmem T (C * D * W,)
  ob = @localmem Int32 (C * D,)
  vre = @localmem T (C,)
  vim = @localmem T (C,)
  for i in li:gs:S
    @inbounds bre[i] = zero(T); @inbounds bim[i] = zero(T)
  end
  tc = lin2cart(t, tstr, nt)
  o = map(*, tc, B)                  # the tile covers padded indices o .+ (1:B)
  for nb in 0:(1<<D)-1
    # bin tc − δ, δ ∈ {0, 1}^D
    tn = 1; ok = true
    for d in 1:D
      cd = tc[d] - ((nb >> (d - 1)) & 1)
      ok &= cd >= 0
      tn += cd * tstr[d]
    end
    ok || continue
    q0 = Int(@inbounds tileptr[tn]); q1 = Int(@inbounds tileptr[tn+1]) - 1
    for qc in q0:C:q1
      cnt = min(C, q1 - qc + 1)
      @synchronize
      for a in li:gs:cnt*D
        c = (a - 1) ÷ D; d = (a - 1) % D + 1
        q = qc + c
        ws = weights(K, @inbounds ss[d, q])
        for i in 1:W
          @inbounds wb[(c * D + d - 1) * W + i] = ws[i]
        end
        @inbounds ob[c * D + d] = offs[d, q]
      end
      for a in li:gs:cnt
        v = @inbounds vals[a0, perm[qc + a - 1], b0]
        @inbounds vre[a] = real(v); @inbounds vim[a] = imag(v)
      end
      @synchronize
      for c in 0:cnt-1
        # support point i ∈ 1:W lies at padded index off + i; its intersection with the tile is
        # lo .+ (0:len-1), the same for all work-items, so the barrier below is uniform
        lo1, l1 = intersection(ob[c*D+1], o[1], B[1], W)
        lo2, l2 = intersection(ob[c*D+2], o[2], B[2], W)
        lo3, l3 = D == 3 ? intersection(ob[c*D+3], o[3], B[3], W) : (Int32(1), Int32(1))
        n = l1 * l2 * l3
        if n > 0
          v1 = @inbounds vre[c+1]; v2 = @inbounds vim[c+1]
          for p in Int32(li - 1):Int32(gs):n-Int32(1)
            r = p ÷ l1
            i1 = p - r * l1 + lo1
            i2 = r % l2 + lo2
            i3 = r ÷ l2 + lo3
            w = @inbounds wb[c*D*W+i1] * wb[(c*D+1)*W+i2]
            l = (@inbounds(ob[c*D+1]) + i1 - Int32(o[1]) - Int32(1)) +
                (@inbounds(ob[c*D+2]) + i2 - Int32(o[2]) - Int32(1)) * Int32(bstr[2])
            if D == 3
              w *= @inbounds wb[(c*D+2)*W+i3]
              l += (@inbounds(ob[c*D+3]) + i3 - Int32(o[3]) - Int32(1)) * Int32(bstr[3])
            end
            @inbounds bre[l+1] += w * v1
            @inbounds bim[l+1] += w * v2
          end
          @synchronize
        end
      end
    end
  end
  @synchronize
  for i in li:gs:prod(B)
    gi = map((x, y) -> x + y + 1, o, lin2cart(i, bstr, B))
    if all(map(<=, gi, front(size(gp), Val(D))))
      @inbounds gp[gi..., lb] = grid_value(eltype(gp), bre[i], bim[i])
    end
  end
end

# Adjoint resampling by subproblems (after cuFINUFFT's subproblems, Shih et al. 2021, and the
# fixed-point accumulation of mlx-nufft): one workgroup per subproblem and transform accumulates
# into the padded tile of its bin, o .+ (0:B+W-1), in local memory. The work-items split the pairs of
# a node of a chunk and its support points in dimensions 2…D and run along dimension 1, which is
# contiguous in the tile and the grid (in 1D they split the pairs of node and support point). They
# add with atomics of `acc_type(T)`. For Float32 these are Int32 atomics: Metal has no atomic float
# additions in local memory, and integer additions make the tile independent of their order. The
# scale 2^30/(count·vmax), vmax the largest |re|, |im| of the subproblem's values, keeps every tile
# value below 2^30 (weights ≤ 1); each of the at most `count` additions to a value rounds by half a
# unit, together at most 2^-21 of count·vmax. Float64 adds floats, unscaled. The
# tile is then added with atomic additions to the padded grid, or with WRAP directly to the periodic
# grid (`gv`: the grids as a vector of real numbers).
#
# Loops run on Int32 with the workgroup size as a constant: 64-bit and dynamic index arithmetic make
# the kernel 2.5× slower on Apple GPUs. The atomics are relaxed (`:monotonic`): with the default
# sequential consistency Metal.jl fences every one, 4× slower.
@kernel function adjoint_sub_kernel!(gv, K, @Const(offs), @Const(ss), @Const(perm), @Const(vals),
                                     @Const(sstart), @Const(scount), @Const(sbin), nsub, nb, h, n, L1,
                                     ::Val{D}, ::Val{W}, ::Val{B}, ::Val{S}, ::Val{C}, ::Type{T}, ::Type{G},
                                     ::Type{A}, ::Val{WRAP}) where {D,W,B,S,C,T,G,A,WRAP}
  s, l = batch(@index(Group, Linear), nsub)
  a0, b0 = batch(l, L1)
  li = Int32(@index(Local, Linear)) - Int32(1)
  gs = Int32(SUB_WORKGROUP)
  bre = @localmem A (S,)
  bim = @localmem A (S,)
  wb = @localmem T (C * D * W,)
  ob = @localmem Int32 (C * D,)
  vre = @localmem T (C,)
  vim = @localmem T (C,)
  red = @localmem real(eltype(vals)) (SUB_WORKGROUP,)
  R = real(eltype(vals))
  pe = map(b -> Int32(b + W), B)       # tile edges
  pstr = strides_of(pe, Val(D))
  i = li
  while i < Int32(S)
    @inbounds bre[i+1] = zero(A); @inbounds bim[i+1] = zero(A)
    i += gs
  end
  q0 = @inbounds sstart[s]; cnt = @inbounds scount[s]
  o = map(*, cart0(UInt32(@inbounds(sbin[s]) - Int32(1)), nb), map(Int32, B))
  scale = one(R)
  if A <: Integer
    # largest |re|, |im| of the subproblem's values, reduced in local memory
    vm = zero(R); i = li
    while i < cnt
      v = @inbounds vals[a0, perm[q0 + i], b0]
      vm = max(vm, abs(real(v)), abs(imag(v)))
      i += gs
    end
    @inbounds red[li+1] = vm
    k = gs ÷ Int32(2)
    while k > Int32(0)
      @synchronize
      li < k && (@inbounds red[li+1] = max(red[li+1], red[li+k+1]))
      k ÷= Int32(2)
    end
    @synchronize
    vm = @inbounds red[1]
    scale = vm > 0 ? R(2^30) / (R(cnt) * vm) : zero(R)
  end
  TPN = Int32(W^D ÷ inner_taps(Val(D), Val(W)))     # tasks per node
  qc = Int32(0)
  while qc < cnt
    m = min(Int32(C), cnt - qc)
    a = li
    while a < m * Int32(D)
      c = a ÷ Int32(D); d = a - c * Int32(D)
      q = q0 + qc + c
      ws = weights(K, @inbounds ss[d+1, q])
      for t in 1:W
        @inbounds wb[(c * Int32(D) + d) * Int32(W) + t] = ws[t]
      end
      @inbounds ob[c * Int32(D) + d + 1] = offs[d+1, q] - o[d+1]
      a += gs
    end
    a = li
    while a < m
      v = @inbounds vals[a0, perm[q0 + qc + a], b0]
      @inbounds vre[a+1] = real(v) * scale; @inbounds vim[a+1] = imag(v) * scale
      a += gs
    end
    @synchronize
    j = li
    while j < m * TPN
      c = j ÷ TPN; r = j - c * TPN
      w0, i0, t0 = outer_taps(wb, ob, c, r, pstr, Val(D), Val(W))
      vr = @inbounds(vre[c+1]) * w0; vi = @inbounds(vim[c+1]) * w0
      for t in Int32(0):Int32(inner_taps(Val(D), Val(W)) - 1)
        w = @inbounds wb[c * Int32(D * W) + t0 + t + Int32(1)]
        i = i0 + t0 + t
        @inbounds KA.@atomic :monotonic bre[i] += to_acc(A, w * vr)
        G <: Complex && (@inbounds KA.@atomic :monotonic bim[i] += to_acc(A, w * vi))
      end
      j += gs
    end
    @synchronize
    qc += Int32(C)
  end
  isc = scale > 0 ? inv(scale) : zero(R)
  ng = prod(n)
  i = li
  while i < Int32(S)
    re = @inbounds bre[i+1]; im = @inbounds bim[i+1]
    if re != zero(A) || im != zero(A)
      gi = target_index(o, cart0(UInt32(i), pe), h, n, Val(WRAP))
      if WRAP || all(map((x, m) -> 1 <= x <= m, gi, n))
        cell = Int(linear0(gi, n, Val(D))) + (l - 1) * Int(ng)
        flush_add!(gv, cell, R(re) * isc, R(im) * isc, G)
      end
    end
    i += gs
  end
end

# Interpolation by subproblems: one workgroup per subproblem and transform loads the tile of its bin,
# o .+ (0:B+W-1), from the grid (with WRAP the periodic grid, else the padded one) into local memory,
# then each work-item resamples nodes from the tile. Gathers from local memory are cheaper than from
# the grid in global memory.
@kernel function resample_sub_kernel!(vals, @Const(gv), scales, K, @Const(offs), @Const(ss), @Const(perm),
                                      @Const(sstart), @Const(scount), @Const(sbin), nsub, nb, h, n, L1,
                                      ::Val{D}, ::Val{W}, ::Val{B}, ::Val{S}, ::Type{T}, ::Type{G},
                                      ::Val{WRAP}) where {D,W,B,S,T,G,WRAP}
  s, l = batch(@index(Group, Linear), nsub)
  a0, b0 = batch(l, L1)
  li = Int32(@index(Local, Linear)) - Int32(1)
  gs = Int32(SUB_WORKGROUP)
  tre = @localmem T (S,)
  tim = @localmem T (S,)
  pe = map(b -> Int32(b + W), B)
  pstr = strides_of(pe, Val(D))
  o = map(*, cart0(UInt32(@inbounds(sbin[s]) - Int32(1)), nb), map(Int32, B))
  ng = prod(n)
  # the padded grid has n + W points (WRAP) or n; tile points beyond it are never read
  P = padded_size(n, Val(W), Val(WRAP))
  i = li
  while i < Int32(S)
    t = cart0(UInt32(i), pe)
    gi = target_index(o, t, h, n, Val(WRAP))
    re = zero(eltype(gv)); im = zero(eltype(gv))
    if all(map((x, y, m) -> x + y < m, o, t, P))
      re, im = grid_load(gv, Int(linear0(gi, n, Val(D))) + (l - 1) * Int(ng), G)
    end
    @inbounds tre[i+1] = to_tile(re, scales, l); @inbounds tim[i+1] = to_tile(im, scales, l)
    i += gs
  end
  @synchronize
  q0 = @inbounds sstart[s]; cnt = @inbounds scount[s]
  a = li
  while a < cnt
    q = q0 + a
    ws = node_weights(K, ss, q, Val(D))
    off = tile_offset(offs, q, o, Val(D))
    re, im = tile_gather(tre, tim, off, pstr, ws, Val(D), Val(W), G)
    @inbounds vals[a0, perm[q], b0] = grid_value(eltype(vals), from_tile(re, scales, l), from_tile(im, scales, l))
    a += gs
  end
end

# Scales of the grids (1, L) for tiles in Float32 of a Float64 grid, whose range they do not cover: the
# largest |re|, |im| of every grid and its reciprocal (the kernel scales every tile point, and divisions in
# Float64 are slow on many GPUs); nothing if both have the same precision.
function grid_scales(g, ::Type{T}, ::Val{D}) where {T,D}
  R = real(eltype(g))
  T === R && return nothing
  m = mapreduce(x -> max(abs(real(x)), abs(imag(x))), max, reshape(g, :, size(g, D + 1)); dims=1, init=zero(R))
  m .= ifelse.(m .< floatmin(R), one(R), m)
  m, inv.(m)
end
@inline to_tile(x, ::Nothing, l) = x
@inline to_tile(x, scales, l) = Float32(x * @inbounds(scales[2][l]))
@inline from_tile(x, ::Nothing, l) = x
@inline from_tile(x, scales, l) = x * @inbounds(scales[1][l])

# Kernels must not define closures over their local variables (they crash Metal's compiler): helpers.
@inline tile_offset(offs, q, o, ::Val{D}) where {D} = ntuple(d -> @inbounds(offs[d, q]) - o[d], Val(D))
@inline padded_size(n, ::Val{W}, ::Val{WRAP}) where {W,WRAP} = WRAP ? map(m -> m + Int32(W), n) : n
@inline grid_load(gv, cell, ::Type{<:Complex}) = (@inbounds(gv[2cell+1]), @inbounds(gv[2cell+2]))
@inline grid_load(gv, cell, ::Type{<:Real}) = (@inbounds(gv[cell+1]), zero(eltype(gv)))

# Σ weights × tile values of a node with tile offset `off` (0-based), along dimension 1 innermost.
@inline function tile_gather(tre, tim, off, pstr, ws, ::Val{D}, ::Val{W}, ::Type{G}) where {D,W,G}
  sr = zero(eltype(tre)); si = zero(eltype(tre))
  for It in CartesianIndices(ntuple(_ -> Base.OneTo(W), Val(D - 1)))
    wt = prod(ntuple(d -> @inbounds(ws[d+1][It[d]]), Val(D - 1)); init=one(eltype(tre)))
    j = Int32(1) + off[1] + sum(ntuple(d -> (off[d+1] + Int32(It[d] - 1)) * pstr[d+1], Val(D - 1)); init=Int32(0))
    ar = zero(eltype(tre)); ai = zero(eltype(tre))
    for t in 1:W
      w = @inbounds ws[1][t]
      ar += w * @inbounds(tre[j + Int32(t - 1)])
      G <: Complex && (ai += w * @inbounds(tim[j + Int32(t - 1)]))
    end
    sr += wt * ar; si += wt * ai
  end
  sr, si
end

# Index of tile point t (0-based) of the bin at o in the target: the padded grid, or with WRAP the
# grid of n points, padded point p at grid point mod(p − h, n) (one correction: p ∈ 0:n+W−1, W ≤ n).
@inline target_index(o, t, h, n, ::Val{false}) = map((x, y) -> x + y + Int32(1), o, t)
@inline function target_index(o, t, h, n, ::Val{true})
  map(o, t, n) do x, y, m
    p = x + y - h
    p + m * (p < 0) - m * (p >= m) + Int32(1)
  end
end

# column-major strides of an array of size n, for kernels (`col_strides` mutates a captured variable)
@inline strides_of(n, ::Val{D}) where {D} = ntuple(d -> prod(ntuple(i -> i < d ? n[i] : one(eltype(n)), Val(D))), Val(D))
@inline fixed(x) = unsafe_trunc(Int32, x + copysign(oftype(x, 0.5), x))
# Index r (0-based) of an array of size n as 0-based Int32 indices. Unsigned: signed divisions by
# values known only at run time are an order of magnitude slower on Apple GPUs.
@inline cart0(r::UInt32, n::Tuple{}) = ()
@inline cart0(r::UInt32, n::Tuple) = (m = UInt32(first(n)); (Int32(r % m), cart0(r ÷ m, Base.tail(n))...))
# Work-item i (1-based) of a 1D range over L arrays of M elements: 0-based index in the array and
# 1-based array index.
@inline split_batch(i, M) = (r = UInt32(i - 1); l = r ÷ UInt32(M); (r - l * UInt32(M), Int(l) + 1))
@inline repeat_tuple(x, ::Val{D}) where {D} = ntuple(_ -> x, Val(D))
@inline wrap_index(x, n, h) = (y = x - h; y + n * (y < Int32(0)) - n * (y >= n))
@inline linear0(gi, n, ::Val{D}) where {D} = sum(ntuple(d -> (gi[d] - Int32(1)) * strides_of(n, Val(D))[d], Val(D)))
@inline flush_add!(gv, cell, re, im, ::Type{<:Complex}) =
  (@inbounds KA.@atomic :monotonic gv[2cell+1] += re; @inbounds KA.@atomic :monotonic gv[2cell+2] += im; nothing)
@inline flush_add!(gv, cell, re, im, ::Type{<:Real}) = (@inbounds KA.@atomic :monotonic gv[cell+1] += re; nothing)

# Support points per task along dimension 1: all W from dimension 2 on, one in 1D.
@inline inner_taps(::Val{D}, ::Val{W}) where {D,W} = D == 1 ? 1 : W
# For node c of the chunk and task r: the weight product over dimensions 2…D, the tile index of its
# support point 0 in dimension 1 and, in 1D, the support point of the task.
@inline function outer_taps(wb, ob, c, r, pstr, ::Val{D}, ::Val{W}) where {D,W}
  D == 1 && return one(eltype(wb)), Int32(1) + @inbounds(ob[c+1]), r
  tp = ntuple(d -> (r ÷ Int32(W^(d - 1))) % Int32(W), Val(D - 1))
  w = prod(ntuple(d -> @inbounds(wb[(c * Int32(D) + d) * Int32(W) + tp[d] + Int32(1)]), Val(D - 1)))
  i = Int32(1) + @inbounds(ob[c * Int32(D) + 1]) +
      sum(ntuple(d -> (@inbounds(ob[c * Int32(D) + d + 1]) + tp[d]) * pstr[d+1], Val(D - 1)))
  w, i, Int32(0)
end

@inline lin2cart(i, str, n) = map((s, m) -> ((i - 1) ÷ s) % m, str, n)
@inline grid_value(::Type{<:Complex}, re, im) = complex(re, im)
@inline grid_value(::Type{<:Real}, re, im) = re

# Support points lo .+ (0:len-1) (of 1:W) of a node with offset `off` inside the tile o .+ (1:B).
@inline function intersection(off, o, B, W)
  lo = max(Int32(1), Int32(o) + Int32(1) - Int32(off))
  hi = min(Int32(W), Int32(o) + Int32(B) - Int32(off))
  lo, max(hi - lo + Int32(1), Int32(0))
end

launch(backend, k, args...; ndrange) = prod(ndrange) == 0 || k(backend, WORKGROUP)(args...; ndrange)

# values (L1, J, L3) at the nodes from the padded grids gp
function resample!(backend, nd::Nodes, vals, gp, L1, ::Val{D}) where {D}
  P = size(gp)[1:D]; J = length(nd.perm)
  launch(backend, resample_kernel!, vals, vec(gp), nd.kernel, nd.offs, nd.ss, nd.perm, J, L1,
         strides_of(map(Int32, P), Val(D)), prod(P), Val(D), Val(nd.W); ndrange=J * size(gp, D + 1))
end

# values from the grids g (periodic): by subproblems directly from g (`gather_by_subs`), else from the
# padded grids gp
function resample_periodic!(backend, nd::Nodes, vals, g, gp, W, L1, ::Val{D}) where {D}
  sp = nd.subs
  T = eltype(nd.ss)
  if sp === nothing || !gather_by_subs(D, T)
    pad!(backend, gp, g, W, Val(D))
    resample!(backend, nd, vals, gp, L1, Val(D))
    return vals
  end
  nsub = length(sp.start)
  nsub == 0 && return vals
  gv = eltype(g) <: Complex ? reinterpret(real(eltype(g)), vec(g)) : vec(g)
  resample_sub_kernel!(backend, SUB_WORKGROUP)(vals, gv, grid_scales(g, T, Val(D)), nd.kernel, nd.offs, nd.ss, nd.perm, sp.start,
    sp.count, sp.bin, nsub, map(Int32, sp.nb), Int32(halo(W)[1]), map(Int32, size(g)[1:D]), L1, Val(D),
    Val(nd.W), Val(sp.B), Val(prod(sp.B .+ nd.W)), T, eltype(g), Val(true);
    ndrange=nsub * size(g, D + 1) * SUB_WORKGROUP)
  vals
end

# padded grids gp (all points written) from the values (L1, J, L3)
function resample_adjoint!(backend, nd::Nodes, gp, vals, L1, ::Val{D}) where {D}
  tl = nd.tiles; sp = nd.subs
  if sp !== nothing
    adjoint_sub!(backend, nd, gp, vals, L1, 0, Val(D), Val(false))
  elseif tl === nothing
    fill!(gp, 0)
    launch(backend, resample_adjoint_kernel!, real_view(gp), nd.kernel, nd.offs, nd.ss, nd.perm, vals, L1,
           Val(D), Val(nd.W); ndrange=(length(nd.perm), size(gp, D + 1)))
  else
    adjoint_tile_kernel!(backend, TILE_WORKGROUP)(gp, nd.kernel, nd.offs, nd.ss, nd.perm, vals, tl.tileptr,
      tl.nt, tl.B, tl.tstr, tl.bstr, L1, Val(D), Val(nd.W), Val(prod(tl.B)), Val(tl.C), real(eltype(gp));
      ndrange=prod(tl.nt) * size(gp, D + 1) * TILE_WORKGROUP)
  end
  gp
end

# Grids g (periodic) from the values: by subproblems directly into g, else into the padded grids gp
# and folded.
function resample_adjoint_periodic!(backend, nd::Nodes, g, gp, vals, L1, ::Val{D}) where {D}
  nd.subs === nothing && return unpad!(backend, g, resample_adjoint!(backend, nd, gp, vals, L1, Val(D)), nd.W, Val(D))
  adjoint_sub!(backend, nd, g, vals, L1, halo(nd.W)[1], Val(D), Val(true))
end

function adjoint_sub!(backend, nd, g, vals, L1, h, ::Val{D}, ::Val{WRAP}) where {D,WRAP}
  sp = nd.subs
  fill!(g, 0)
  nsub = length(sp.start)
  nsub == 0 && return g
  T = eltype(nd.ss)
  gv = eltype(g) <: Complex ? reinterpret(real(eltype(g)), vec(g)) : vec(g)
  adjoint_sub_kernel!(backend, SUB_WORKGROUP)(gv, nd.kernel, nd.offs, nd.ss, nd.perm, vals, sp.start,
    sp.count, sp.bin, nsub, map(Int32, sp.nb), Int32(h), map(Int32, size(g)[1:D]), L1, Val(D), Val(nd.W),
    Val(sp.B), Val(prod(sp.B .+ nd.W)), Val(SUB_CHUNK), T, eltype(g), acc_type(T), Val(WRAP);
    ndrange=nsub * size(g, D + 1) * SUB_WORKGROUP)
  g
end

## periodic padding (NFFT, RNFFT)

# Padded grids from the grids: every padded point reads its periodic partner (interior and halo),
# on the grids as matrices (|P|, L) and (|Ñ|, L). The grid has at least W points, so one correction
# wraps a padded index.
@kernel function pad_kernel!(gp, @Const(gf), h::Int32, P, Ñ, ::Val{D}) where {D}
  r, l = split_batch(@index(Global, Linear), prod(P))
  src = map(wrap_index, cart0(r, P), Ñ, repeat_tuple(h, Val(D)))
  @inbounds gp[Int(r) + 1, l] = gf[linear0(map(x -> x + Int32(1), src), Ñ, Val(D)) + Int32(1), l]
end

# Grids from the padded grids: every point sums its periodic images (folds the halo without
# atomics). The grid has at least W points, so the images are p − Ñ, p, p + Ñ.
@kernel function unpad_kernel!(gf, @Const(gp), h::Int, ::Val{D}) where {D}
  I = Tuple(@index(Global, Cartesian))
  acc = zero(eltype(gf))
  for c in CartesianIndices(ntuple(_ -> 3, Val(D)))
    p = image(front(I, Val(D)), Tuple(c), h, front(size(gf), Val(D)))
    if all(map((x, s) -> 1 <= x <= s, p, front(size(gp), Val(D))))
      @inbounds acc += gp[p..., I[D+1]]
    end
  end
  @inbounds gf[I...] = acc
end
@inline image(i, c, h, Ñ) = map((x, s, n) -> x + h + (s - 2) * n, i, c, Ñ)

pad!(backend, gp, gf, W, ::Val{D}) where {D} =
  launch(backend, pad_kernel!, reshape(gp, :, size(gp, D + 1)), reshape(gf, :, size(gf, D + 1)), Int32(halo(W)[1]),
         map(Int32, size(gp)[1:D]), map(Int32, size(gf)[1:D]), Val(D); ndrange=length(gp))
unpad!(backend, gf, gp, W, ::Val{D}) where {D} = launch(backend, unpad_kernel!, gf, gp, halo(W)[1], Val(D); ndrange=size(gf))

function check_device(backend, xs...)
  for x in xs
    KA.get_backend(x) == backend ||
      throw(ArgumentError("the data must be on the device of the plan, got $(typeof(x))"))
  end
end

nbatch(c) = c.L1 * c.L3
node_values(c, v) = reshape(v, c.L1, :, c.L3)

# In-place FFTs of A along the dimensions `region` (a range). rocFFT (AMDGPU.jl) only plans regions
# that start at dimension 1 or end at the last one and rejects the others with an ArgumentError;
# for those the plan runs on every slice of A along the dimensions after the region, which are
# contiguous and end with the region.
struct SlicedPlan{P,A,S}
  p::P
  parent::A
  slices::Vector{S}
end
function Base.:*(s::SlicedPlan, x)
  x === s.parent || throw(ArgumentError("a sliced FFT plan applies to the array it was made for"))
  foreach(y -> s.p * y, s.slices)
  x
end

function inplace_plan(plan!, A, region)
  try
    plan!(A, region)
  catch e
    e isa ArgumentError || rethrow()
    b = last(region)
    B = reshape(A, size(A)[1:b]..., :)
    slices = [view(B, ntuple(_ -> Colon(), b)..., l) for l in axes(B, b + 1)]
    SlicedPlan(plan!(first(slices), region), A, slices)
  end
end

## NFFT

struct GPUCore{D,ND,V,G,PF,PB,F,B}
  N::NTuple{D,Int}
  Ñ::NTuple{D,Int}
  L1::Int                    # batch size before and after the transformed dimensions
  L3::Int
  W::Int
  nodes::ND
  invphi::NTuple{D,V}        # 1/φ̂ of the kept modes per dimension
  gp::G                      # padded grids (Ñ .+ W..., L) (halo as in geometry.jl)
  gf::G                      # grids (Ñ..., L), input of the FFT
  go::G                      # output of the FFT: gf itself for in-place FFTs
  pf::PF
  pb::PB
  fft::F                     # the FFT backend (nothing: no FFT)
  backend::B
end

# FFTs per backend. AbstractFFTs plans run in place; FFTL's GPU plans run out of place, into a
# second array of the same size (zeroed: the pruned passes rely on zeros it holds), without own
# buffers: the plans of a core share one scratch array. `apply_fft!` returns the array that holds
# the result.
fft_output(::Union{Nothing,AbstractFFTsBackend}, x) = x
fft_output(::FFTLBackend, x) = fill!(similar(x), 0)
fft_plan(::AbstractFFTsBackend, x, region, forward) = inplace_plan(forward ? plan_fft! : plan_bfft!, x, region)
fft_plan(::FFTLBackend, x, region, forward; kw...) =
  forward ? FFTL.plan_fft(x, region; buffers=false, kw...) : FFTL.plan_bfft(x, region; buffers=false, kw...)
apply_fft!(p, y, x) = y === x ? (p * x; x) : (mul!(y, p, x); y)

# An FFTL plan with the scratch array it shares with the other plans of its core.
struct ScratchPlan{P,S}
  p::P
  scratch::S
end
LinearAlgebra.mul!(y, q::ScratchPlan, x) = mul!(y, q.p, x, q.scratch)

# Scratch for FFTL plans without own buffers: `spare` (a complex array the core does not use while
# it runs the FFTs) if it is large enough, else a new array.
function scratch_for(plans, spare, backend, ::Type{C}) where {C}
  n = maximum(FFTL.scratch_size, plans; init=0)
  spare !== nothing && length(spare) >= n ? spare : KA.allocate(backend, C, max(n, 1))
end

# FFTL plans (`nothing` for a missing one) wrapped with one new scratch array; other backends unchanged
shared_scratch(fft, plans, backend, C) = plans
function shared_scratch(::FFTLBackend, plans, backend, C)
  s = scratch_for(filter(!isnothing, collect(plans)), nothing, backend, C)
  map(q -> q === nothing ? nothing : ScratchPlan(q, s), plans)
end

# fft = nothing: a core for the resampling stages only (the spreading of the NNFFT), without FFT
# grids, FFT plans and correction factors.
function NFFT.device_core(storage::Type{<:AbstractGPUArray}, k::Matrix, N::NTuple{D,Int}, Ñ::NTuple{D,Int}, W, φ,
                          ::Type{T}, nthreads, L1, L3, fft; mixed=false) where {D,T}
  invphi = fft !== nothing ? NFFT.inv_kernel_ft(φ, W, N, Ñ, T, nthreads) : ntuple(_ -> T[], D)
  nd = Nodes(storage, k, Ñ, Ñ .+ W, W, φ, mixed ? Float32 : T)
  backend = KA.get_backend(nd.offs)
  gf = KA.zeros(backend, Complex{T}, (fft !== nothing ? Ñ : map(zero, Ñ))..., L1 * L3)
  gp = KA.zeros(backend, Complex{T}, (Ñ .+ W)..., L1 * L3)
  go = fft_output(fft, gf)
  GPUCore(N, Ñ, L1, L3, W, nd, map(storage, invphi), gp, gf, go, fft_plans(fft, gf, go, gp, N, Val(D))..., fft, backend)
end

fft_plans(::Nothing, gf, go, gp, N, ::Val{D}) where {D} = nothing, nothing
fft_plans(::AbstractFFTsBackend, gf, go, gp, N, ::Val{D}) where {D} = vendor_plans(gf, N, Val(D))
# FFTL: the padded grid gp is the scratch (the FFT runs between the resampling stages). In 3D the
# passes run over boxes of lines (`LinePasses`).
function fft_plans(fft::FFTLBackend, gf, go, gp, N, ::Val{D}) where {D}
  if D == 3
    pf, pb = line_passes(gf, go, N), line_passes_adjoint(gf, N)
    s = scratch_for([pf.plans..., pb.plans...], gp, KA.get_backend(gf), eltype(gf))
    return LinePasses(map(q -> ScratchPlan(q, s), pf.plans), pf.zero), LinePasses(map(q -> ScratchPlan(q, s), pb.plans), pb.zero)
  end
  pf, pb = fft_plan(fft, gf, 1:D, true), fft_plan(fft, gf, 1:D, false)
  s = scratch_for((pf, pb), gp, KA.get_backend(gf), eltype(gf))
  ScratchPlan(pf, s), ScratchPlan(pb, s)
end

# FFTL passes over boxes of lines in 3D, out of place between the grid x = gf and the output
# y = go: one pass per dimension, from x to y, y to x, x to y. Lines whose input is zero (trafo) or
# whose output is not needed (adjoint) are left out; K_d are the one or two index ranges of the
# modes along d. FFTL writes only the selected lines, so every pass reads data that is zero outside
# the lines written before it:
# - trafo, dimension 3 on (K₁, K₂), 2 on (K₁, :), 1 on all lines: x is zero outside the modes (the
#   correction zeroes it, the pass along 2 writes only K₁); y[K₁, ∉K₂, :] is zeroed first (the last
#   pass and the adjoint write all of y), by `zero_box_kernel!`: fill! on the views of the box is a
#   generic strided kernel, on an M1 Max 7× slower (128³ modes: 0.52 against 0.07 ms).
# - adjoint, dimension 1 on all lines, 2 on (K₁, :), 3 on (K₁, K₂): each pass reads only what the
#   one before wrote. The correction reads y at the modes.
# The result is in y (three passes).
struct LinePasses{P,Z}
  plans::P
  zero::Z                    # the box of y zeroed before the passes (`ZeroBox`), or nothing
end
function apply_fft!(p::LinePasses, y, x)
  p.zero === nothing || zero_box!(y, p.zero)
  a, b = x, y
  for q in p.plans
    mul!(b, q, a)
    a, b = b, a
  end
  a
end

# the one or two index ranges of the modes N along a grid dimension of size Ñ (1-based)
kept(n, ñ) = (1:n-n÷2, ñ-n÷2+1:ñ)

function line_passes(gf, go, N)
  Ñ = size(gf)[1:3]
  K1, K2 = kept(N[1], Ñ[1]), kept(N[2], Ñ[2])
  plans = (FFTL.plan_fft(gf, 3; buffers=false, lines=(K1, K2, Colon())),
           FFTL.plan_fft(gf, 2; buffers=false, lines=(K1, Colon(), Colon())),
           FFTL.plan_fft(gf, 1; buffers=false))
  mid2 = N[2]-N[2]÷2+1:Ñ[2]-N[2]÷2
  zero = isempty(mid2) ? nothing : ZeroBox(K1, mid2, size(go))
  (; plans, zero)
end

# y[i₁, i₂, :] = 0 for i₁ in the one or two ranges r1 and i₂ in the range r2, y of size (S₁, S₂, …)
struct ZeroBox
  a1::UInt32                 # 0-based start and length of the first range of r1
  n1a::UInt32
  b1::UInt32                 # 0-based start of the second range
  n1::UInt32                 # total length of r1
  a2::UInt32
  n2::UInt32
  S1::UInt32
  S12::UInt32                # S₁·S₂
  n::Int                     # elements to zero
end
function ZeroBox(r1, r2, sz)
  r1 = filter(!isempty, collect(r1))
  n1 = sum(length, r1)
  n = n1 * length(r2) * prod(sz[3:end])
  n < typemax(UInt32) || throw(ArgumentError("grid too large for the 32-bit index of zero_box_kernel!"))
  b1 = length(r1) > 1 ? first(r1[2]) - 1 : 0
  ZeroBox(first(r1[1]) - 1, length(r1[1]), b1, n1, first(r2) - 1, length(r2), sz[1], sz[1] * sz[2], n)
end
@kernel function zero_box_kernel!(y, z::ZeroBox)
  i = UInt32(@index(Global, Linear) - 1)
  j1 = i % z.n1; t = i ÷ z.n1
  j2 = t % z.n2; r = t ÷ z.n2
  i1 = j1 < z.n1a ? z.a1 + j1 : z.b1 + (j1 - z.n1a)
  @inbounds y[Int(i1 + z.S1 * (z.a2 + j2)) + Int(z.S12) * Int(r) + 1] = zero(eltype(y))
end
zero_box!(y, z::ZeroBox) = launch(KA.get_backend(y), zero_box_kernel!, vec(y), z; ndrange=z.n)

function line_passes_adjoint(gf, N)
  Ñ = size(gf)[1:3]
  K1, K2 = kept(N[1], Ñ[1]), kept(N[2], Ñ[2])
  plans = (FFTL.plan_bfft(gf, 1; buffers=false),
           FFTL.plan_bfft(gf, 2; buffers=false, lines=(K1, Colon(), Colon())),
           FFTL.plan_bfft(gf, 3; buffers=false, lines=(K1, K2, Colon())))
  (; plans, zero=nothing)
end

function vendor_plans(gf, N, ::Val{D}) where {D}
  if D >= 3 && size(gf, D + 1) == 1 && N[D] >= 2
    try
      return pruned_plans(gf, N, Val(D))
    catch e
      e isa ArgumentError || e isa MethodError || rethrow()
    end
  end
  plan_fft!(gf, 1:D), plan_bfft!(gf, 1:D)
end

# AbstractFFTs FFTs of one grid with the modes N, pruned as on the CPU: along dimensions 1…D−1 only
# the two slabs of dimension D that hold modes are transformed, before the FFT along D (direct) or
# after it (adjoint); the other slabs are zero there, and the adjoint's correction does not read
# them. For FFTs that do not accept the slabs (views) `fft_plans` falls back to the full FFT; FFTL's
# GPU plans take whole arrays only. 3D only: on an RTX A6000 cuFFT's 2D FFT of the whole grid is faster in Float32 than the pruned passes (2048²:
# 0.85 against 1.35 ms), in 3D the pruned FFT takes 0.6–0.7 of the time.
struct PrunedFFT{P,Q,S,G,A}
  slab::P                    # plans of the two slabs along 1…D−1
  last::Q                    # plan along D
  slabs::S
  grid::G                    # the grid without its batch dimension
  parent::A
  forward::Bool
end
function pruned_plans(gf, N, ::Val{D}) where {D}
  Ñ = size(gf)[1:D]
  g = reshape(gf, Ñ)
  n = N[D]; m = Ñ[D]
  front = ntuple(_ -> Colon(), Val(D - 1))
  slabs = (view(g, front..., 1:n-n÷2), view(g, front..., m-n÷2+1:m))
  PrunedFFT(map(x -> plan_fft!(x, 1:D-1), slabs), plan_fft!(g, D), slabs, g, gf, true),
    PrunedFFT(map(x -> plan_bfft!(x, 1:D-1), slabs), plan_bfft!(g, D), slabs, g, gf, false)
end
function Base.:*(p::PrunedFFT, x)
  x === p.parent || throw(ArgumentError("a pruned FFT plan applies to the array it was made for"))
  p.forward || p.last * p.grid
  foreach((q, y) -> q * y, p.slab, p.slabs)
  p.forward && p.last * p.grid
  x
end

# A copy has its own grids and FFT plans and shares the rest.
function Base.copy(c::GPUCore{D}) where {D}
  gp = similar(c.gp); gf = similar(c.gf); go = fft_output(c.fft, gf)
  GPUCore(c.N, c.Ñ, c.L1, c.L3, c.W, c.nodes, c.invphi, gp, gf, go, fft_plans(c.fft, gf, go, gp, c.N, Val(D))...,
          c.fft, c.backend)
end

# Resampling correction between the modes f, (L1, N..., L3), and the grids gf, (Ñ..., L): one
# work-item per mode and transform (as arrays (L1, |N|, L3) and (|Ñ|, L)).
@kernel function correction_kernel!(gf, f, @Const(invphi), N, Ñ, L1, ::Val{D}, adjoint::Bool) where {D}
  r, l = split_batch(@index(Global, Linear), prod(N))
  m = cart0(r, N)
  a, b = batch(l, L1)
  c = one(real(eltype(gf)))
  for d in 1:D
    @inbounds c *= invphi[d][m[d]+1]
  end
  gi = map(mode_index, m, N, Ñ)
  i = Int(r) + 1; j = linear0(gi, Ñ, Val(D)) + Int32(1)
  if adjoint
    @inbounds f[a, i, b] = c * gf[j, l]
  else
    @inbounds gf[j, l] = c * f[a, i, b]
  end
end
# grid index (1-based) of mode m (0-based, of N)
@inline mode_index(m, N, Ñ) = (y = m - N ÷ Int32(2); y + Ñ * (y < Int32(0)) + Int32(1))

modes(c::GPUCore, f) = reshape(f, c.L1, c.N..., c.L3)

correction!(c::GPUCore{D}, g, f) where {D} = (fill!(g, 0); launch_correction(c, g, f, false); g)
correction_adjoint!(c::GPUCore{D}, f, g) where {D} = (launch_correction(c, g, f, true); f)
launch_correction(c::GPUCore{D}, g, f, adjoint) where {D} =
  launch(c.backend, correction_kernel!, reshape(g, :, size(g, D + 1)), reshape(f, size(f, 1), :, size(f, D + 2)),
         c.invphi, map(Int32, c.N), map(Int32, c.Ñ), c.L1, Val(D), adjoint; ndrange=prod(c.N) * nbatch(c))
resampling!(c::GPUCore{D}, vals, g) where {D} =
  resample_periodic!(c.backend, c.nodes, vals, g, c.gp, c.W, c.L1, Val(D))
resampling_adjoint!(c::GPUCore{D}, g, vals) where {D} =
  (resample_adjoint_periodic!(c.backend, c.nodes, g, c.gp, vals, c.L1, Val(D)); g)

function NFFT.trafo_core!(out, c::GPUCore, f)
  check_device(c.backend, out, f)
  correction!(c, c.gf, modes(c, f))
  g = apply_fft!(c.pf, c.go, c.gf)
  resampling!(c, node_values(c, out), g)
  out
end

function NFFT.adjoint_core!(f, c::GPUCore, vals)
  check_device(c.backend, f, vals)
  resampling_adjoint!(c, c.gf, node_values(c, vals))
  g = apply_fft!(c.pb, c.go, c.gf)
  correction_adjoint!(c, modes(c, f), g)
  f
end

# Stage interface: plans without batch dimensions, g of size Ñ.
grids(g) = reshape(g, size(g)..., 1)
NFFT.correction_stage!(c::GPUCore, g, f) =
  (check_device(c.backend, g, f); correction!(c, grids(g), modes(c, f)); g)
NFFT.correction_adjoint_stage!(c::GPUCore, f, g) =
  (check_device(c.backend, f, g); correction_adjoint!(c, modes(c, f), grids(g)); f)
NFFT.resampling_stage!(c::GPUCore, fHat, g) =
  (check_device(c.backend, fHat, g); resampling!(c, node_values(c, fHat), grids(g)); fHat)
NFFT.resampling_adjoint_stage!(c::GPUCore, g, fHat) =
  (check_device(c.backend, g, fHat); resampling_adjoint!(c, grids(g), node_values(c, fHat)); g)

## RNFFT (see rnfft.jl): half spectra, backward FFTs along 2…D, c2r FFT along 1 into real grids

struct RGPUCore{D,ND,V,G,H,P1,P2,P3,P4,F,B}
  N::NTuple{D,Int}           # logical size; the input has Nh = N₁÷2 + 1 modes along dimension 1
  Nh::Int
  Ñ::NTuple{D,Int}
  L1::Int
  L3::Int
  W::Int
  nodes::ND
  invphi::NTuple{D,V}        # dimension 1: n₁ = 0…Nh−1; others as in the NFFT
  gp::G                      # padded real grids (Ñ .+ W..., L)
  gf::G                      # real grids (Ñ..., L)
  H::H                       # half spectra (Ñ₁÷2+1, Ñ₂, …, L)
  Ho::H                      # output of the FFTs along 2…D: H itself for in-place FFTs and in 1D
  pb::P1                     # backward FFTs along 2…D (nothing in 1D)
  pf::P2                     # forward FFTs along 2…D
  c2r::P3
  r2c::P4
  fft::F
  backend::B
end

rfft_plan(::AbstractFFTsBackend, x, region) = plan_rfft(x, region)
rfft_plan(::FFTLBackend, x, region) = FFTL.plan_rfft(x, region; buffers=false)
brfft_plan(::AbstractFFTsBackend, X, n, region) = plan_brfft(X, n, region)
brfft_plan(::FFTLBackend, X, n, region) = FFTL.plan_brfft(X, n, region; buffers=false)

function NFFT.device_rnfft_core(storage::Type{<:AbstractGPUArray}, k::Matrix, N::NTuple{D,Int}, Ñ::NTuple{D,Int},
                                W, φ, ::Type{T}, nthreads, L1, L3, fft) where {D,T}
  Nh = N[1] ÷ 2 + 1
  invphi = NFFT.rnfft_invphi(φ, W, N, Ñ, T, nthreads)
  nd = Nodes(storage, k, Ñ, Ñ .+ W, W, φ, T)
  gf = storage(zeros(T, Ñ..., L1 * L3))
  backend = KA.get_backend(gf)
  gp = KA.zeros(backend, T, (Ñ .+ W)..., L1 * L3)
  rnfft_core(N, Nh, Ñ, L1, L3, W, nd, map(storage, invphi), gp, gf, fft, backend)
end

function rnfft_core(N::NTuple{D}, Nh, Ñ, L1, L3, W, nd, invphi, gp, gf, fft, backend) where {D}
  H = KA.zeros(backend, complex(eltype(gf)), Ñ[1] ÷ 2 + 1, Base.tail(Ñ)..., L1 * L3)
  Ho = D == 1 ? H : fft_output(fft, H)
  pb = D == 1 ? nothing : fft_plan(fft, H, 2:D, false)
  pf = D == 1 ? nothing : fft_plan(fft, H, 2:D, true)
  pb, pf, c2r, r2c = shared_scratch(fft, (pb, pf, brfft_plan(fft, H, Ñ[1], 1), rfft_plan(fft, gf, 1)), backend, eltype(H))
  RGPUCore(N, Nh, Ñ, L1, L3, W, nd, invphi, gp, gf, H, Ho, pb, pf, c2r, r2c, fft, backend)
end

Base.copy(c::RGPUCore) =
  rnfft_core(c.N, c.Nh, c.Ñ, c.L1, c.L3, c.W, c.nodes, c.invphi, similar(c.gp), similar(c.gf), c.fft, c.backend)

# the input of the plan is (L1, Nh, N₂…, L3)
modes(c::RGPUCore, h) = reshape(h, c.L1, c.Nh, Base.tail(c.N)..., c.L3)

# Correction between the half input h and the half spectra H: conj(h)/φ̂, halved for n₁ ≥ 1 in the
# direct transform (the c2r FFT doubles those modes); one work-item per mode and transform.
@kernel function rnfft_correction_kernel!(H, h, @Const(invphi), N, L1, ::Val{D}, adjoint::Bool) where {D}
  I = Tuple(@index(Global, Cartesian))
  m = front(I, Val(D)); l = I[D+1]
  a, b = batch(l, L1)
  c = one(real(eltype(H)))
  for d in 1:D
    @inbounds c *= invphi[d][m[d]]
  end
  gi = (m[1], map(NFFT.gridindex, Base.tail(m), Base.tail(N), Base.tail(front(size(H), Val(D))))...)
  if adjoint
    @inbounds h[a, m..., b] = c * conj(H[gi..., l])
  else
    @inbounds H[gi..., l] = (m[1] == 1 ? c : c / 2) * conj(h[a, m..., b])
  end
end

function NFFT.trafo_core!(out, c::RGPUCore{D}, h) where {D}
  check_device(c.backend, out, h)
  fill!(c.H, 0)
  launch(c.backend, rnfft_correction_kernel!, c.H, modes(c, h), c.invphi, c.N, c.L1, Val(D), false;
         ndrange=(c.Nh, Base.tail(c.N)..., nbatch(c)))
  D > 1 && apply_fft!(c.pb, c.Ho, c.H)
  mul!(c.gf, c.c2r, c.Ho)
  resample_periodic!(c.backend, c.nodes, node_values(c, out), c.gf, c.gp, c.W, c.L1, Val(D))
  out
end

function NFFT.adjoint_core!(h, c::RGPUCore{D}, vals) where {D}
  check_device(c.backend, h, vals)
  resample_adjoint_periodic!(c.backend, c.nodes, c.gf, c.gp, node_values(c, vals), c.L1, Val(D))
  mul!(c.H, c.r2c, c.gf)
  D > 1 && apply_fft!(c.pf, c.Ho, c.H)
  launch(c.backend, rnfft_correction_kernel!, c.Ho, modes(c, h), c.invphi, c.N, c.L1, Val(D), true;
         ndrange=(c.Nh, Base.tail(c.N)..., nbatch(c)))
  h
end

# the core handles all batch dimensions at once

## NFCT, NFST (see real.jl): stored points F of the even/odd extension, DCT-I/DST-I per dimension

struct RealGPUCore{S,D,ND,V,G,E,P,F,B}
  N::NTuple{D,Int}
  Ñ::NTuple{D,Int}           # stored points l = 0…Ñ; virtual periodic grid 2Ñ
  L1::Int
  L3::Int
  W::Int
  nodes::ND
  cfwd::NTuple{D,V}          # correction factors per mode, direct and transposed transform
  cadj::NTuple{D,V}
  gp::G                      # padded real grids ((Ñ + 1) .+ W..., L)
  F::G                       # stored points (Ñ + 1 resp. Ñ − 1 per dimension, L)
  E::E                       # per dimension d: F with dimension d extended to 2Ñ[d], complex
  Eo::E                      # outputs of the FFTs of E[d]: E[d] itself for in-place FFTs
  pE::P                      # FFTs of E[d] along d
  fft::F
  backend::B
end

nstored(S, Ñ) = S === :cos ? Ñ .+ 1 : Ñ .- 1

function NFFT.device_real_core(::Val{S}, storage::Type{<:AbstractGPUArray}, k::Matrix, N::NTuple{D,Int},
                               Ñv::NTuple{D,Int}, W, φ, ::Type{T}, nthreads, L1, L3, fft) where {S,D,T}
  Ñ = Ñv .÷ 2
  cfwd, cadj = NFFT.real_factors(Val(S), φ, W, N, Ñv, T, nthreads)
  nd = Nodes(storage, k, Ñv, (Ñ .+ 1) .+ W, W, φ, T)
  F = storage(zeros(T, nstored(S, Ñ)..., L1 * L3))
  backend = KA.get_backend(F)
  gp = KA.zeros(backend, T, ((Ñ .+ 1) .+ W)..., L1 * L3)
  real_core(Val(S), N, Ñ, L1, L3, W, nd, map(storage, cfwd), map(storage, cadj), gp, F, fft, backend)
end

function real_core(::Val{S}, N::NTuple{D}, Ñ, L1, L3, W, nd, cfwd, cadj, gp, F, fft, backend) where {S,D}
  E = ntuple(d -> KA.zeros(backend, complex(eltype(F)), Base.setindex(size(F), 2Ñ[d], d)...), D)
  Eo = map(x -> fft_output(fft, x), E)
  pE = shared_scratch(fft, ntuple(d -> fft_plan(fft, E[d], d:d, true), D), backend, eltype(E[1]))
  RealGPUCore{S,D,typeof(nd),eltype(cfwd),typeof(gp),typeof(E),typeof(pE),typeof(fft),typeof(backend)}(
    N, Ñ, L1, L3, W, nd, cfwd, cadj, gp, F, E, Eo, pE, fft, backend)
end

Base.copy(c::RealGPUCore{S}) where {S} =
  real_core(Val(S), c.N, c.Ñ, c.L1, c.L3, c.W, c.nodes, c.cfwd, c.cadj, similar(c.gp), similar(c.F), c.fft, c.backend)

modes(c::RealGPUCore, f) = reshape(f, c.L1, c.N..., c.L3)

# Correction between the modes f and the stored points F: mode i (1-based) sits at F index i for
# both transforms (point l = i − 1 of the DCT-I, l = i of the DST-I).
@kernel function real_correction_kernel!(F, f, @Const(cs), L1, ::Val{D}, adjoint::Bool) where {D}
  I = Tuple(@index(Global, Cartesian))
  m = front(I, Val(D)); l = I[D+1]
  a, b = batch(l, L1)
  c = one(eltype(F))
  for d in 1:D
    @inbounds c *= cs[d][m[d]]
  end
  if adjoint
    @inbounds f[a, m..., b] = c * F[m..., l]
  else
    @inbounds F[m..., l] = c * f[a, m..., b]
  end
end

# DCT-I / DST-I along dimension d: each line extended to the even (odd) sequence of length 2Ñ, a
# complex FFT, then the real part (cosine: Y_k = Σ_l x_l (2 − δ_l0 − δ_lÑ) cos(πkl/Ñ)) or minus the
# imaginary part (sine: Y_k = 2 Σ_l x_l sin(πkl/Ñ)).
@kernel function extend_kernel!(E, @Const(F), Ñ::Int, d::Int, ::Val{S}) where {S}
  I = Tuple(@index(Global, Cartesian))
  @inbounds E[I...] = extended(F, I, I[d] - 1, Ñ, d, Val(S))
end
@inline function extended(F, I, m, Ñ, d, ::Val{S}) where {S}
  r, σ = mirror(m, Ñ, -1)
  if S === :cos
    @inbounds F[Base.setindex(I, r + 1, d)...]
  elseif 0 < r < Ñ
    @inbounds σ * F[Base.setindex(I, r, d)...]
  else
    zero(eltype(F))
  end
end

@kernel function take_kernel!(F, @Const(E), d::Int, ::Val{S}) where {S}
  I = Tuple(@index(Global, Cartesian))
  if S === :cos
    @inbounds F[I...] = real(E[I...])
  else
    @inbounds F[I...] = -imag(E[Base.setindex(I, I[d] + 1, d)...])
  end
end

function r2r!(c::RealGPUCore{S}, d) where {S}
  launch(c.backend, extend_kernel!, c.E[d], c.F, c.Ñ[d], d, Val(S); ndrange=size(c.E[d]))
  apply_fft!(c.pE[d], c.Eo[d], c.E[d])
  launch(c.backend, take_kernel!, c.F, c.Eo[d], d, Val(S); ndrange=size(c.F))
end

# Padded grids from the stored points: every padded point is a stored point of the even (odd)
# extension, with a sign; the sine grid vanishes at l = 0 and l = Ñ.
@kernel function pad_mirror_kernel!(gp, @Const(F), Ñ, h::Int, ::Val{D}, ::Val{S}) where {D,S}
  I = Tuple(@index(Global, Cartesian))
  @inbounds gp[I...] = mirrored(F, front(I, Val(D)), I[D+1], Ñ, h, Val(S))
end
@inline function mirrored(F, p, l, Ñ, h, ::Val{S}) where {S}
  rs = map((x, n) -> mirror(x - 1 - h, n, -1), p, Ñ)
  r = map(first, rs)
  if S === :cos
    @inbounds F[map(x -> x + 1, r)..., l]
  elseif all(map((x, n) -> 0 < x < n, r, Ñ))
    @inbounds prod(map(last, rs)) * F[r..., l]
  else
    zero(eltype(F))
  end
end

# Stored points from the padded grids: every stored point sums its images with their signs (folds
# the halo without atomics). The transposed DCT-I has the end points l = 0 and l = Ñ doubled.
@kernel function fold_mirror_kernel!(F, @Const(gp), Ñ, h::Int, ::Val{D}, ::Val{S}) where {D,S}
  I = Tuple(@index(Global, Cartesian))
  r = map(x -> S === :cos ? x - 1 : x, front(I, Val(D)))
  acc = zero(eltype(F))
  for c in CartesianIndices(ntuple(_ -> 5, Val(D)))
    w, p = mirror_image(r, Tuple(c), Ñ, h, front(size(gp), Val(D)), Val(S))
    if w != 0
      @inbounds acc += w * gp[p..., I[D+1]]
    end
  end
  @inbounds F[I...] = endpoint_factor(r, Ñ, Val(S)) * acc
end
@inline endpoint_factor(r, Ñ, ::Val{:cos}) = prod(map((x, n) -> (x == 0 || x == n) ? 2 : 1, r, Ñ))
@inline endpoint_factor(r, Ñ, ::Val{:sin}) = 1

# Image c[d] ∈ 1:5 of the stored point r[d] in every dimension (point l = r, −r, 2Ñ − r, r − 2Ñ,
# 2Ñ + r): its padded index and the product of the signs; weight 0 if an image lies outside the
# padded grid, repeats an earlier one, or is not mapped back onto r by `mirror`.
@inline function mirror_image(r, c, Ñ, h, P, ::Val{S}) where {S}
  ws = map((x, k, n, q) -> image_sign(x, k, n, h, q, S === :cos ? 1 : -1), r, c, Ñ, P)
  prod(map(first, ws)), map(last, ws)
end
@inline candidate(k, r, Ñ) = k == 1 ? r : k == 2 ? -r : k == 3 ? 2Ñ - r : k == 4 ? r - 2Ñ : 2Ñ + r
@inline function image_sign(r, k, Ñ, h, P, s)
  l = candidate(k, r, Ñ)
  dup = false
  for j in 1:k-1
    dup |= candidate(j, r, Ñ) == l
  end
  rr, σ = mirror(l, Ñ, s)
  p = l + h + 1
  (1 <= p <= P && !dup && rr == r ? σ : zero(σ)), p
end

function NFFT.trafo_core!(out, c::RealGPUCore{S,D}, f) where {S,D}
  check_device(c.backend, out, f)
  fill!(c.F, 0)
  launch(c.backend, real_correction_kernel!, c.F, modes(c, f), c.cfwd, c.L1, Val(D), false; ndrange=(c.N..., nbatch(c)))
  for d in D:-1:1
    r2r!(c, d)
  end
  launch(c.backend, pad_mirror_kernel!, c.gp, c.F, c.Ñ, halo(c.W)[1], Val(D), Val(S); ndrange=size(c.gp))
  resample!(c.backend, c.nodes, node_values(c, out), c.gp, c.L1, Val(D))
  out
end

function NFFT.adjoint_core!(f, c::RealGPUCore{S,D}, vals) where {S,D}
  check_device(c.backend, f, vals)
  resample_adjoint!(c.backend, c.nodes, c.gp, node_values(c, vals), c.L1, Val(D))
  launch(c.backend, fold_mirror_kernel!, c.F, c.gp, c.Ñ, halo(c.W)[1], Val(D), Val(S); ndrange=size(c.F))
  for d in 1:D
    r2r!(c, d)
  end
  launch(c.backend, real_correction_kernel!, c.F, modes(c, f), c.cadj, c.L1, Val(D), true; ndrange=(c.N..., nbatch(c)))
  f
end

# the core handles all batch dimensions at once

end

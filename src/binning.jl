# Nodes binned into tiles of edge B by a parallel counting sort. Tiles are numbered with the last
# dimension running fastest, so a column of tiles along dimension D is a contiguous range of tiles
# and of sorted nodes (the sliding buffer of the adjoint resampling walks such columns).
struct Binned{D,T}
  xs::Vector{NTuple{D,T}}          # node coordinates in sorted order, in the precision given
  perm::Vector{Int}                # xs[q] is node perm[q] of the input
  tileptr::Vector{Int}             # nodes of tile t are tileptr[t]:tileptr[t+1]-1
  ntiles::NTuple{D,Int}
  origins::Vector{NTuple{D,Int}}   # tile t covers grid positions origins[t] .+ (0:B-1)
  # tiles with dimension 1 fastest, the order for the resampling: neighbouring tasks copy
  # neighbouring blocks of memory (3D, W = 10: 8.5 ms instead of 10.2 ms in column order)
  order1::Vector{Int}
end

nodetype(::Binned{D,T}) where {D,T} = T

# With cell > 0 the nodes of a tile are sorted by cells of that edge (see sort_cells!), otherwise they
# keep the order of the input.
function Binned(k::AbstractMatrix{T}, Ñ::NTuple{D,Int}, B::Int, nthreads; cell::Int=0) where {D,T}
  J = size(k, 2)
  ntiles = cld.(Ñ, B)
  nt = prod(ntiles)
  L = LinearIndices(reverse(ntiles))
  # tile of the grid position (gridpos, as in support); tiles at the periodic seam do not interact
  # because the halo keeps their writes apart in memory. gridpos is in [0, Ñ) for checked nodes, so
  # floor_int skips the range check of floor(Int, ·) (1.5× faster).
  @inline tile(j) = L[CartesianIndex(reverse(ntuple(d -> min(floor_int(gridpos(k[d, j], Ñ[d]) / B), ntiles[d] - 1) + 1, D)))]
  cks = chunks(1:J, nthreads)
  t = Vector{Int32}(undef, J)
  counts = zeros(Int, nt, length(cks))
  @maybe_threads nthreads for c in eachindex(cks)
    @inbounds for j in cks[c]
      ti = tile(j); t[j] = ti; counts[ti, c] += 1
    end
  end
  tileptr = Vector{Int}(undef, nt + 1)
  pos = similar(counts)
  acc = 1
  @inbounds for ti in 1:nt
    tileptr[ti] = acc
    for c in eachindex(cks)
      pos[ti, c] = acc; acc += counts[ti, c]
    end
  end
  tileptr[nt+1] = acc
  perm = Vector{Int}(undef, J)
  xs = Vector{NTuple{D,T}}(undef, J)
  @maybe_threads nthreads for c in eachindex(cks)
    @inbounds for j in cks[c]
      ti = t[j]; q = pos[ti, c]; pos[ti, c] = q + 1
      perm[q] = j; xs[q] = ntuple(d -> k[d, j], D)
    end
  end
  origins = Vector{NTuple{D,Int}}(undef, nt)
  order1 = Vector{Int}(undef, nt)
  for (i, I) in enumerate(CartesianIndices(ntiles))
    ti = L[CartesianIndex(reverse(Tuple(I)))]
    origins[ti] = (Tuple(I) .- 1) .* B
    order1[i] = ti
  end
  b = Binned{D,T}(xs, perm, tileptr, ntiles, origins, order1)
  0 < cell < B && sort_cells!(b, Ñ, B, cell, nthreads)
  b
end

# Sort the nodes of every tile by cells of edge `cell` grid points, dimension 1 fastest, by a counting
# sort per tile (stable: nodes of a cell keep their order). Consecutive nodes then touch mostly the same
# rows of the tile buffer, which stay in the L1 cache even where the buffer does not fit into it.
function sort_cells!(b::Binned{D,T}, Ñ, B, cell, nthreads) where {D,T}
  nc = cld(B, cell); ncells = nc^D
  strides = ntuple(d -> nc^(d - 1), Val(D))
  nt = length(b.origins)
  nmax = maximum(t -> b.tileptr[t+1] - b.tileptr[t], 1:nt; init=0)
  next = Threads.Atomic{Int}(1)
  tasks(min(nthreads, nt)) do _
    key = Vector{Int32}(undef, nmax); perm = Vector{Int}(undef, nmax); xs = Vector{NTuple{D,T}}(undef, nmax)
    ptr = Vector{Int}(undef, ncells + 1)
    while (t = Threads.atomic_add!(next, 1)) <= nt
      q0 = b.tileptr[t] - 1; n = b.tileptr[t+1] - 1 - q0
      n > 1 || continue
      o = b.origins[t]
      fill!(ptr, 0)
      @inbounds for i in 1:n
        x = b.xs[q0+i]
        c = 1 + sum(ntuple(d -> min((floor_int(gridpos(x[d], Ñ[d])) - o[d]) ÷ cell, nc - 1) * strides[d], Val(D)))
        key[i] = c; perm[i] = b.perm[q0+i]; xs[i] = x
        ptr[c+1] += 1
      end
      ptr[1] = q0 + 1
      @inbounds for c in 1:ncells; ptr[c+1] += ptr[c]; end
      @inbounds for i in 1:n
        c = key[i]; q = ptr[c]; ptr[c] = q + 1
        b.perm[q] = perm[i]; b.xs[q] = xs[i]
      end
    end
  end
  b
end

# The work of a loop over the tiles, as pairs (tile, sorted nodes): tiles with more than `limit` nodes
# in several parts, first, then the others in the given order. A task that takes a part copies or
# flushes the whole tile. Without the parts a tile in the centre of a radial trajectory can hold more
# nodes than the share of a task, and the other tasks wait for it.
struct TileUnits{O<:AbstractVector{Int}}
  tileptr::Vector{Int}
  order::O
  limit::Int
  parts::Vector{Tuple{Int,UnitRange{Int}}}
end

function TileUnits(b::Binned, order, limit)
  parts = Tuple{Int,UnitRange{Int}}[]
  for t in order
    r = b.tileptr[t]:b.tileptr[t+1]-1
    length(r) > limit && append!(parts, ((t, c) for c in chunks(r, cld(length(r), limit))))
  end
  TileUnits(b.tileptr, order, limit, parts)
end
Base.length(u::TileUnits) = length(u.parts) + length(u.order)
@inline function Base.getindex(u::TileUnits, i::Int)
  n = length(u.parts)
  i <= n && return u.parts[i]
  t = u.order[i-n]
  r = u.tileptr[t]:u.tileptr[t+1]-1
  t, length(r) > u.limit ? (1:0) : r
end

# Most nodes per unit: 1/8 of the share of a task, but at least the number that touches c E^D grid points
# (W^D per node), so that handling the tile once more is cheap. The trafo copies the tile (c = 4, as in
# direct_below), the adjoint zeroes it and flushes it under locks (c = 32: smaller parts cost up to 1.4× the
# time for uniform nodes on a small 2D grid; M1 Max, 8 threads).
const TRAFO_UNIT, ADJOINT_UNIT = 4, 32
unit_limit(b::Binned{D}, W, E, ntasks, c) where {D} =
  ntasks == 1 ? typemax(Int) : max(cld(length(b.perm), 8ntasks), cld(c * E^D, W^D))

# The same for the sliding buffer of the 3D adjoint: segments of the columns of tiles, as pairs (tiles,
# sorted nodes), cut where the work reaches 1/8 of the share of a task; a tile with more than that alone is
# split by nodes. Work in grid points: W^D per node, and per tile B slices of E^(D-1) points zeroed,
# moved and flushed. `split = false` keeps every tile in one segment.
function column_segments(b::Binned{D}, W, E, B, ntasks; split=true) where {D}
  ntD = b.ntiles[D]; nodecost = W^D; tilecost = 3B * E^(D - 1)
  segs = Tuple{UnitRange{Int},UnitRange{Int}}[]
  nodes(s, e) = b.tileptr[s]:b.tileptr[e+1]-1
  cols = [c:c+ntD-1 for c in 1:ntD:length(b.order1) if !isempty(nodes(c, c + ntD - 1))]
  total = length(b.perm) * nodecost + length(cols) * ntD * tilecost
  limit = ntasks == 1 ? Inf : max(1.5total / (8ntasks), ADJOINT_UNIT * E^D)
  add(s, e) = s <= e && !isempty(nodes(s, e)) && push!(segs, (s:e, nodes(s, e)))
  for col in cols
    s = first(col); work = 0
    for t in col
      r = nodes(t, t)
      w = length(r) * nodecost + tilecost
      if split && w > limit && !isempty(r)
        add(s, t - 1)
        append!(segs, ((t:t, c) for c in chunks(r, ceil(Int, 1.5w / limit))))
        s = t + 1; work = 0
      elseif work + w > limit
        add(s, t - 1)
        s = t; work = w
      else
        work += w
      end
    end
    add(s, last(col))
  end
  segs
end

# Tile edge (grid points). The resampling wants small tiles (buffers in the cache), the adjoint resampling
# large ones (zeroing and flushing (B+W+1)^D buffer points per tile). In 3D, with the nodes sorted by
# cells, one edge per W serves all node densities: best sum of trafo and adjoint, or within 10 % of
# it, for J/N = 0.1…10 on an M1 Max with 1 and 8 threads.
default_tile(D, W) = D == 1 ? 1024 : D == 2 ? 64 : D == 3 && W <= 12 ? 16 : 12

# Edge of the cells by which the nodes are sorted within a tile (sort_cells!), 0: not sorted. In 1D and 2D
# the buffers fit into the L1 cache (of an M1) and the order makes no difference. ducc sorts its nodes in this
# way.
default_cell(D) = D >= 3 ? 4 : 0

# One lock per tile of edge B of the padded grid, for flushing the private buffers of the adjoint resampling.
struct TileLocks{D}
  locks::Array{Threads.SpinLock,D}
  B::Int
end
TileLocks(sz::NTuple{D,Int}, B) where {D} = TileLocks{D}([Threads.SpinLock() for _ in CartesianIndices(cld.(sz, B))], B)

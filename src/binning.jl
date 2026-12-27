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

function Binned(k::AbstractMatrix{T}, Ñ::NTuple{D,Int}, B::Int, nthreads) where {D,T}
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
  Binned{D,T}(xs, perm, tileptr, ntiles, origins, order1)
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

# Tile edge (grid points) for ν nodes per grid point. The resampling wants small tiles (buffers in
# L1/L2), the adjoint resampling large ones (zeroing and flushing (B+W+1)^D buffer points per tile).
# In 3D the balance shifts with ν: few nodes per tile leave the per-tile cost dominant, many nodes
# per tile the per-node cost. Measured best sum of trafo and adjoint on an M1 Max, 1 and 8 threads.
function default_tile(D, W, ν=0.1)
  D == 1 && return 1024
  D == 2 && return 64
  ν < 0.02 && return W <= 12 ? 16 : 12
  W <= 6 && return ν >= 1 ? 10 : 16
  W <= 8 && return 12
  B = W <= 10 ? 12 : 10
  ν >= 0.2 ? B - 2 : B
end

# One lock per tile of edge B of the padded grid, for flushing the private buffers of the adjoint resampling.
struct TileLocks{D}
  locks::Array{Threads.SpinLock,D}
  B::Int
end
TileLocks(sz::NTuple{D,Int}, B) where {D} = TileLocks{D}([Threads.SpinLock() for _ in CartesianIndices(cld.(sz, B))], B)

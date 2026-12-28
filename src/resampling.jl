# Resampling (equidistant grid → nodes) and adjoint resampling (nodes → grid) on the CPU, on the
# padded grid of geometry.jl. Loops run over the support rows: an explicit inner loop along the
# contiguous first dimension, weights of the other dimensions multiplied once per row (as fast as
# Base.Cartesian code, and generic in D).

@inline function resample_node(g::AbstractArray{C,D}, off::NTuple{D,Int}, ws::NTuple{D,SVector{W,T}}) where {C,D,W,T}
  # The first H points of a row and the rest in two loops, faster for W > 8 than one. One loop for W = 16 in Float32 is
  # faster on x86, but on ARM LLVM (Julia 1.13) aborts the process on it under --check-bounds=yes, the default of Pkg.test.
  H = W == 16 && T === Float32 && Sys.ARCH === :x86_64 ? 16 : 8
  s = zero(C)
  @inbounds for It in CartesianIndices(ntuple(_ -> Base.OneTo(W), Val(D - 1)))
    wt = prod(ntuple(d -> ws[d+1][It[d]], Val(D - 1)); init=one(T))
    jt = Base.tail(off) .+ Tuple(It)
    a = zero(C); b = zero(C)
    # @inbounds on the statements themselves: on the outer loop it does not reach into @simd
    @simd for i in 1:min(W, H)
      @inbounds a += ws[1][i] * g[off[1]+i, jt...]
    end
    @simd for i in H+1:W
      @inbounds b += ws[1][i] * g[off[1]+i, jt...]
    end
    s += wt * (a + b)
  end
  s
end

# On the CPU: the row sums above in 1D, in registers over all rows (resample_node_rows) in 3D and on x86 also in
# 2D. In 2D on ARM two chains per row from W = 8 (resample_node_chains): the registers take 1.05–1.2× their time on
# an M1 Max, where the few rows of a node do not pay for the final sum.
@inline function resample_node(g::Array{Complex{T},D}, off::NTuple{D,Int}, ws::NTuple{D,SVector{W,T}}) where {T<:Union{Float32,Float64},D,W}
  if D >= 3 || (D == 2 && ROWS_IN_2D)
    GC.@preserve g resample_node_rows(g, off, ws)
  elseif D == 2 && W >= 8
    resample_node_chains(g, off, ws)
  else
    invoke(resample_node, Tuple{AbstractArray{Complex{T},D},NTuple{D,Int},NTuple{D,SVector{W,T}}}, g, off, ws)
  end
end
const ROWS_IN_2D = Sys.ARCH === :x86_64

# Each row summed in two independent chains. The loop above runs all W FMAs of a row into one accumulator (no
# reassociation for complex sums), a chain of W · 4 cycles; two chains are 4–14 % faster for W = 10…14 and 1.2–1.7×
# for W = 16, a little slower for W = 6.
@inline function resample_node_chains(g::AbstractArray{C,D}, off::NTuple{D,Int}, ws::NTuple{D,SVector{W,T}}) where {C,D,W,T}
  s = zero(C)
  @inbounds for It in CartesianIndices(ntuple(_ -> Base.OneTo(W), Val(D - 1)))
    wt = prod(ntuple(d -> ws[d+1][It[d]], Val(D - 1)); init=one(T))
    s = muladd(wt, rowdot2(g, off[1], Base.tail(off) .+ Tuple(It), ws[1]), s)
  end
  s
end

# Σᵢ w[i] g[o1+i, jt...], odd and even i in separate chains.
@generated function rowdot2(g, o1, jt, w::SVector{W}) where {W}
  ex = [:(a1 = w[1] * g[o1+1, jt...]), :(a2 = w[2] * g[o1+2, jt...])]
  for i in 3:W
    a = isodd(i) ? :a1 : :a2
    push!(ex, :($a = muladd(w[$i], g[o1+$i, jt...], $a)))
  end
  quote
    Base.@_inline_meta
    @inbounds begin $(ex...) end
    a1 + a2
  end
end

# The rows, weighted by w₂⋯w_D, added up as vectors of 2W reals; w₁ is applied once per node to the sum. A grid
# value takes one FMA, and the complex row needs no weights duplicated for the real and the imaginary part, which
# costs AVX2 a shuffle per register and row. ROWS rows go into separate sums, so that more FMAs are in flight;
# from W = 13 (Float64) on their registers no longer fit into the 16 of AVX2. 3D direct transforms with W = 8…12
# take 0.65–0.87 of the time of the two chains on Zen 2 and 0.8–1.0 on an M1 Max.
const ROW_REGISTER = 32    # bytes: one register of AVX2, two of NEON
# A row of W complex values in registers, the rest in halves, so that nothing beyond the support is touched:
# (first real, length) of each.
function row_registers(W, T)
  parts = Tuple{Int,Int}[]; i = 0
  while i < 2W
    l = ROW_REGISTER ÷ sizeof(T)
    while i + l > 2W; l ÷= 2; end
    push!(parts, (i, l)); i += l
  end
  parts
end

@generated function resample_node_rows(g::Array{Complex{T},D}, off::NTuple{D,Int}, ws::NTuple{D,SVector{W,T}}) where {T,D,W}
  parts = row_registers(W, T)
  ROWS = length(parts) <= 6 ? 2 : 1
  acc(r, c) = Symbol(:a, r, :_, c)
  addrow(r, j) = quote
    wt = ws[2][$j] * w3
    p = p3 + ($j - 1) * stride
    $([:($(acc(r, c)) = vmuladd(wt, vload(p + $(i * sizeof(T)), Val($l)), $(acc(r, c)))) for (c, (i, l)) in enumerate(parts)]...)
  end
  real_of(r, x) = (c = findlast(q -> q[1] <= x, parts); :($(acc(r, c))[$(x - parts[c][1] + 1)].value))
  # the sum over a row as a tree: a chain of W additions per node would dominate in 2D
  tree(x) = length(x) == 1 ? x[1] : (n = length(x) ÷ 2; :($(tree(x[1:n])) + $(tree(x[n+1:end]))))
  dot1(im) = tree([:(ws[1][$(i + 1)] * $(tree([real_of(r, 2i + im) for r in 1:ROWS]))) for i in 0:W-1])
  quote
    Base.@_inline_meta
    $((:($(acc(r, c)) = $(Expr(:tuple, (:(VecElement(zero(T))) for _ in 1:l)...))) for r in 1:ROWS for (c, (_, l)) in enumerate(parts))...)
    stride = size(g, 1) * $(2sizeof(T))
    @inbounds begin
      for It in $(CartesianIndices(ntuple(_ -> W, D - 2)))
        w3 = $(Expr(:call, :*, :(one(T)), (:(ws[$(d + 2)][It[$d]]) for d in 1:D-2)...))
        p3 = Ptr{T}(pointer(g, LinearIndices(g)[off[1]+1, off[2]+1, (Base.tail(Base.tail(off)) .+ Tuple(It))...]))
        for j in 1:$ROWS:$(W - ROWS + 1)
          $((addrow(r, :(j + $(r - 1))) for r in 1:ROWS)...)
        end
        $((addrow(1, j) for j in W-W%ROWS+1:W)...)
      end
      complex($(dot1(0)), $(dot1(1)))
    end
  end
end

# w₁·v is formed once per node, so every grid point of a row takes one FMA.
@inline function resample_adjoint_node!(g::AbstractArray{C,D}, off::NTuple{D,Int}, ws::NTuple{D,SVector{W,T}}, v) where {C,D,W,T}
  w1v = ws[1] .* convert(C, v)
  @inbounds for It in CartesianIndices(ntuple(_ -> Base.OneTo(W), Val(D - 1)))
    wt = prod(ntuple(d -> ws[d+1][It[d]], Val(D - 1)); init=one(T))
    jt = Base.tail(off) .+ Tuple(It)
    for i in 1:W
      g[off[1]+i, jt...] = muladd(wt, w1v[i], g[off[1]+i, jt...])
    end
  end
  g
end

# On the CPU: the same row updates with w₁·v and the rows in registers, in 3D and for wide windows in 2D. LLVM vectorises
# the loop above by itself, but not equally well for every W. Time against the loop, one thread, result equal up to
# rounding: 3D on an EPYC 7702 0.72–0.75 for W ≥ 12 and 0.97–1.02 below, on an M1 Max 0.81 for W = 6 and 0.93–1.02
# for the others; 2D in Float64 for W ≥ 9 0.71–0.92 and 0.84–0.95. In 2D with narrower windows and in Float32 the loop
# is mostly faster.
@inline resample_adjoint_node!(g::Array{Complex{T},D}, off::NTuple{D,Int}, ws::NTuple{D,SVector{W,T}}, v) where {T<:Union{Float32,Float64},D,W} =
  D >= 3 || (D == 2 && (T === Float64 && W >= 9 || Sys.ARCH === :aarch64 && W >= 4)) ? GC.@preserve(g, resample_adjoint_node_rows!(g, off, ws, v)) :
    invoke(resample_adjoint_node!, Tuple{AbstractArray{Complex{T},D},NTuple{D,Int},NTuple{D,SVector{W,T}},Any}, g, off, ws, v)

@generated function resample_adjoint_node_rows!(g::Array{Complex{T},D}, off::NTuple{D,Int}, ws::NTuple{D,SVector{W,T}}, v) where {T,D,W}
  parts = row_registers(W, T)
  w1v(i) = :(VecElement(ws[1][$(i ÷ 2 + 1)] * $(iseven(i) ? :vr : :vi)))
  quote
    Base.@_inline_meta
    vr = T(real(v)); vi = T(imag(v))
    stride = size(g, 1) * $(2sizeof(T))
    @inbounds begin
      $((:($(Symbol(:x, c)) = $(Expr(:tuple, (w1v(i + m) for m in 0:l-1)...))) for (c, (i, l)) in enumerate(parts))...)
      for It in $(CartesianIndices(ntuple(_ -> W, D - 2)))
        w3 = $(Expr(:call, :*, :(one(T)), (:(ws[$(d + 2)][It[$d]]) for d in 1:D-2)...))
        p3 = Ptr{T}(pointer(g, LinearIndices(g)[off[1]+1, off[2]+1, (Base.tail(Base.tail(off)) .+ Tuple(It))...]))
        for j in 1:W
          wt = ws[2][j] * w3
          p = p3 + (j - 1) * stride
          $((:(vstore!(p + $(i * sizeof(T)), vmuladd(wt, $(Symbol(:x, c)), vload(p + $(i * sizeof(T)), Val($l))))) for (c, (i, l)) in enumerate(parts))...)
        end
      end
    end
    g
  end
end

# Resampling from a private copy of each tile with its halo, or directly from the padded grid for
# tiles with few nodes. Read directly, the time depends on the grid strides through cache set
# conflicts (3D, W = 10: 8.3–13.7 ms for Ñ = 96…128); from the compact buffer it does not, but the
# copy of E^D points (E = B + W + 1) is paid per tile. A tile with n nodes reads n·W^D grid points;
# below 4 E^D of them reading directly was never slower than the copy over 1D–3D, W = 8 and 16,
# σ = 1.25 and 2, Float64 and Float32, 1 and 8 threads (0.2–1.0× the resampling time; above it up to
# 1.6× slower where the strides conflict). With uniform nodes this is the low density end (2D, W = 8,
# σ = 2: ρ < 0.3; 3D, W = 16, σ = 1.25: ρ < 0.04).
# In 3D with W ≥ 8 the rows of a node are long and the copy pays off only for about four times as many nodes: with 50–120
# nodes per tile the whole trafo takes 0.7–0.9 of the time without it (M1 Max and EPYC 7702, 1 and 8 threads).
direct_below(::SymKernel{W}, bufs::AbstractVector{<:AbstractArray{<:Any,D}}) where {W,D} =
  (D >= 3 && W >= 8 ? 16 : 4) * length(bufs[1]) ÷ W^D

# CP, and FL below: Julia does not specialise on a function that is only passed on.
function resample!(out, gp, K::SymKernel{W}, b::Binned{D}, Ñ, bufs, cp::CP=tile_copy!; direct=direct_below(K, bufs)) where {W,D,CP}
  # in 3D in the order of the grid in memory: up to 1.1 times faster than in the order of the nodes
  units = TileUnits(b, D >= 3 ? b.order1 : 1:length(b.origins), unit_limit(b, W, size(bufs[1], 1), length(bufs), TRAFO_UNIT))
  nt = min(length(bufs), length(units))
  work = WorkRanges(length(units), nt)
  tasks(nt) do it
    i, s = claim(work, it, 0)
    i == 0 && return      # a part claimed after the others have done all the work
    buf = bufs[it]
    fill!(buf, 0)
    while i > 0
      t, r = units[i]
      isempty(r) || resample_unit!(out, gp, K, b, Ñ, buf, cp, direct, t, r)
      i, s = claim(work, it, s)
    end
  end
  out
end

# The sorted nodes r, all in tile t.
@inline function resample_unit!(out, gp, K, b::Binned{D}, Ñ, buf, cp::CP, direct, t, r) where {D,CP}
  if length(r) < direct
    gather_nodes!(out, gp, K, b, Ñ, ntuple(_ -> 0, Val(D)), r)
  else
    o = b.origins[t]
    cp(buf, gp, o)
    gather_nodes!(out, buf, K, b, Ñ, o, r)
  end
end

# The sorted nodes q ∈ r from g, whose first point is the grid point o.
@inline function gather_nodes!(out, g, K::SymKernel, b::Binned{D}, Ñ, o, r) where {D}
  each_support(K, b.xs, Ñ, r, blocked_trafo(K, Val(D))) do q, off, ws
    @inline
    @inbounds begin
      q + 6 <= last(r) && prefetch_w(out, b.perm[q + 6])
      out[b.perm[q]] = resample_node(g, off .- o, ws)
    end
  end
end

# f(q, offsets, weights) for the nodes q ∈ r. With blocks, the windows of WINDOW_BLOCK nodes are evaluated into a
# buffer on the stack first. The polynomial of the window is one long chain of dependent operations. Evaluated right before the rows
# of its node, it keeps all their FMAs and stores waiting in the scheduler of the core; from the buffer the rows start
# at once, and the chains of several nodes overlap. In 1D the copy costs more
# than it saves.
const WINDOW_BLOCK = 16
struct NodeSupport{D,W,T}
  off::NTuple{D,Int}
  ws::NTuple{D,SVector{W,T}}
end
@inline function each_support(f::F, K::SymKernel{W,H,NE,NO,T}, xs, Ñ::NTuple{D,Int}, r, ::Val{blocks}) where {F,W,H,NE,NO,T,D,blocks}
  @inline sup(q) = map(@inline((x, n) -> support(K, x, n)), @inbounds(xs[q]), Ñ)
  if blocks
    buf = Ref{NTuple{WINDOW_BLOCK,NodeSupport{D,W,T}}}()
    GC.@preserve buf begin
      p = Ptr{NodeSupport{D,W,T}}(pointer_from_objref(buf))
      q0 = first(r) - 1
      while q0 < last(r)
        n = min(WINDOW_BLOCK, last(r) - q0)
        for i in 1:n
          sw = sup(q0 + i)
          unsafe_store!(p, NodeSupport{D,W,T}(map(first, sw), map(last, sw)), i)
        end
        for i in 1:n
          s = unsafe_load(p, i)
          f(q0 + i, s.off, s.ws)
        end
        q0 += n
      end
    end
  else
    for q in r
      sw = sup(q)
      f(q, map(first, sw), map(last, sw))
    end
  end
  nothing
end

# Where the blocks pay in whole transforms with one thread. Direct: narrow windows, on an EPYC 7702 0.86–0.98 of the time for W ≤ 6
# and 1.02–1.11 for W ≥ 9, on an M1 Max 0.80–0.98 in 3D and 0.98–1.12 in 2D. Adjoint: M1 Max 0.72–0.95 in 2D except
# Float32 with W = 4, 0.87–0.98 in 3D for W ≤ 6; EPYC 7702 0.93–0.98 in 2D in Float32 for W = 5 and 6, 1.2 for W = 7, no gain otherwise.
@inline blocked_trafo(::SymKernel{W}, ::Val{D}) where {W,D} = Val(Sys.ARCH === :x86_64 ? D >= 2 && W <= 7 : D == 3 && W <= 6)
@inline blocked_adjoint(::SymKernel{W,H,NE,NO,T}, ::Val{D}) where {W,H,NE,NO,T,D} =
  Val(Sys.ARCH === :x86_64 ? D == 2 && T === Float32 && 5 <= W <= 6 : D == 2 ? !(T === Float32 && W <= 4) : D == 3 && W <= 7)

# Copy the tile at origin o with its halo into buf (the part inside the padded grid).
function tile_copy!(buf, gp, o)
  hi = min.(o .+ size(buf), size(gp))
  src = view(gp, map((a, z) -> a+1:z, o, hi)...)
  copyto!(view(buf, map(s -> 1:s, size(src))...), src)
end

# Add a private buffer (padded indices o+1 … o+size(buf)) to the grid, locking each overlapped lock
# tile separately (one lock at a time, so no ordering problem). Explicit SIMD loop along the first
# dimension: a CartesianIndices loop over the box does not vectorise.
function flush!(gp, buf, o::NTuple{D,Int}, L::TileLocks{D}) where {D}
  B = L.B
  lo = o .+ 1
  hi = min.(lo .+ size(buf) .- 1, size(gp))
  for I in CartesianIndices(ntuple(d -> fld(lo[d] - 1, B):fld(hi[d] - 1, B), D))
    r = ntuple(d -> max(lo[d], I[d] * B + 1):min(hi[d], (I[d] + 1) * B), D)
    lock(L.locks[(Tuple(I) .+ 1)...])
    @inbounds for Jt in CartesianIndices(Base.tail(r))
      jt = Tuple(Jt); bt = jt .- Base.tail(o)
      @simd for j1 in r[1]
        gp[j1, jt...] += buf[j1 - o[1], bt...]
      end
    end
    unlock(L.locks[(Tuple(I) .+ 1)...])
  end
end

# Spread the sorted nodes q ∈ r into the buffer of a tile with origin o. vals[perm[q]] is read in
# random order and misses the cache; behind the stores of one node the load for the next issues too
# late to overlap, so the value 16 nodes ahead is prefetched (2D, W = 10: a quarter more time
# without).
@inline function spread_nodes!(buf, K::SymKernel{W}, b::Binned{D}, vals, Ñ, o, r) where {W,D}
  each_support(K, b.xs, Ñ, r, blocked_adjoint(K, Val(D))) do q, off, ws
    @inline
    @inbounds begin
      q + 16 <= last(r) && prefetch(vals, b.perm[q+16])
      resample_adjoint_node!(buf, off .- o, ws, vals[b.perm[q]])
    end
  end
  buf
end

# Hint to load a[i] into the cache (read, high locality); no effect on the result.
# Julia < 1.12 rejects the intrinsic in ccall(…, llvmcall, …) and needs it as typed-pointer IR.
@static if VERSION >= v"1.12"
  @inline prefetch(a::StridedArray, i) =
    ccall("llvm.prefetch", llvmcall, Cvoid, (Ptr{Cvoid}, Int32, Int32, Int32), pointer(a, i), 0, 3, 1)
else
  @inline prefetch(a::StridedArray, i) = Base.llvmcall(("""
    declare void @llvm.prefetch(i8*, i32, i32, i32)
    define void @entry(i64 %p) {
      %ptr = inttoptr i64 %p to i8*
      call void @llvm.prefetch(i8* %ptr, i32 0, i32 3, i32 1)
      ret void
    }""", "entry"), Cvoid, Tuple{Int}, Int(pointer(a, i)))
end
@inline prefetch(a, i) = nothing

# Write hint for the gather's output (the stores go through `b.perm` in random order and miss the
# cache); ducc's interpolation issues the same hint 6 points ahead. Neutral on aarch64 (the
# out-of-order engine covers it), 1.2–1.45× on x86 (measured on the EPYC 7702, Zen 2, 3D, W = 10).
# Julia < 1.12 rejects the intrinsic in ccall(…, llvmcall, …) and needs it as typed-pointer IR.
@static if VERSION >= v"1.12"
  @inline prefetch_w(a::StridedArray, i) =
    ccall("llvm.prefetch", llvmcall, Cvoid, (Ptr{Cvoid}, Int32, Int32, Int32), pointer(a, i), 1, 3, 1)
else
  @inline prefetch_w(a::StridedArray, i) = Base.llvmcall(("""
    declare void @llvm.prefetch(i8*, i32, i32, i32)
    define void @entry(i64 %p) {
      %ptr = inttoptr i64 %p to i8*
      call void @llvm.prefetch(i8* %ptr, i32 1, i32 3, i32 1)
      ret void
    }""", "entry"), Cvoid, Tuple{Int}, Int(pointer(a, i)))
end

# Adjoint resampling: each task takes the next tile (or part of one, see TileUnits), adds its nodes into a private zeroed buffer of
# edge B+W+1 (it stays in L1/L2) and flushes it into the grid (ducc's scheme; checkerboard colouring
# of tiles without buffers is slower because neighbouring tiles reload shared halo rows).
function resample_adjoint_tiles!(gp, K::SymKernel{W}, b::Binned{D}, vals, Ñ, L::TileLocks{D}, bufs, fl::FL=flush!) where {W,D,FL}
  units = TileUnits(b, 1:length(b.order1), unit_limit(b, W, size(bufs[1], 1), length(bufs), ADJOINT_UNIT))
  nt = min(length(bufs), length(units))
  work = WorkRanges(length(units), nt)
  tasks(nt) do it
    buf = bufs[it]
    s = 0
    while true
      i, s = claim(work, it, s)
      i == 0 && break
      t, r = units[i]
      isempty(r) && continue
      o = b.origins[t]
      fill!(buf, 0)
      spread_nodes!(buf, K, b, vals, Ñ, o, r)
      fl(gp, buf, o, L)
    end
  end
  gp
end

# 3D: the buffer slides along dimension D over a segment of a tile column (ducc's shift-and-flush):
# after each tile only the B slices the next tile no longer touches are flushed, the remaining W+1
# slices move to the front. Every grid point is flushed from (E/B)^(D−1) instead of (E/B)^D
# buffers, E = B+W+1 (3D, W = 13: 37.6 → 29.4 ms).
function resample_adjoint_slide!(gp, K::SymKernel{W}, b::Binned{D}, vals, Ñ, L::TileLocks{D}, bufs, fl::FL=flush!) where {W,D,FL}
  ntasks = length(bufs); B = L.B
  E = size(bufs[1], 1)
  segs = column_segments(b, W, E, B, ntasks)
  nt = min(ntasks, length(segs))
  work = WorkRanges(length(segs), nt)
  tasks(nt) do it
    buf = bufs[it]
    S = E^(D - 1)
    s = 0
    while true
      i, s = claim(work, it, s)
      i == 0 && break
      tiles, nodes = segs[i]
      fill!(buf, 0)
      for t in tiles
        o = b.origins[t]
        spread_nodes!(buf, K, b, vals, Ñ, o, intersect(b.tileptr[t]:b.tileptr[t+1]-1, nodes))
        if t == last(tiles)
          fl(gp, buf, o, L)
        else
          fl(gp, lastdim_view(buf, 1:B), o, L)
          # forward copy is safe: the destination starts before the source
          @inbounds for i in 1:(E-B)*S
            buf[i] = buf[i+B*S]
          end
          @inbounds for i in (E-B)*S+1:E*S
            buf[i] = zero(eltype(buf))
          end
        end
      end
    end
  end
  gp
end

# `fl` flushes a buffer into the grid (the ablation switches replace it).
resample_adjoint!(gp, K, b::Binned{D}, vals, Ñ, L, bufs, fl::FL=flush!) where {D,FL} =
  D >= 3 && length(bufs) == 1 && adjoint_on_grid(K, b, bufs[1]) ? resample_adjoint_grid!(gp, K, b, vals, Ñ) :
  D >= 3 ? resample_adjoint_slide!(gp, K, b, vals, Ñ, L, bufs, fl) :
           resample_adjoint_tiles!(gp, K, b, vals, Ñ, L, bufs, fl)

# One task needs no buffers against races, and in 3D adding the nodes to the padded grid directly takes 0.3-0.6 of the
# time of the buffers with 20-120 nodes per tile and 0.65-0.95 with 500-1200 (M1 Max, EPYC 7702). With many nodes the
# buffer wins for grids whose strides conflict in the cache (W = 9 on 54³: up to 1.5 times). In 2D it wins on the EPYC.
adjoint_on_grid(::SymKernel{W}, b::Binned{D}, buf) where {W,D} =
  length(b.perm) * W^D < 16 * length(buf) * length(b.origins)

# Tiles in the order of the grid in memory.
function resample_adjoint_grid!(gp, K, b::Binned{D}, vals, Ñ) where {D}
  for t in b.order1
    spread_nodes!(gp, K, b, vals, Ñ, ntuple(_ -> 0, Val(D)), b.tileptr[t]:b.tileptr[t+1]-1)
  end
  gp
end

# Halo of the padded grid, h = halo(W): fill it periodically from the interior before resampling,
# fold it back onto the interior after the adjoint resampling. One dimension after the other (this
# covers edges and corners), threaded over another dimension. `dims` are the dimensions with a halo
# (2:ndims for the batch-first grid of the batch kernels), Ñ[d] the grid size along dimension d of
# gp (points behind the upper halo, see padded_size, are left alone).
function halo_chunks(gp, d, nthreads, dims)
  nd = ndims(gp)
  nd == 1 && return d, [1:size(gp, 1)]
  e = d != nd ? nd : first(dims) != d ? first(dims) : 1
  e, chunks(1:size(gp, e), nthreads)
end
function fill_halo!(gp, h::Tuple, nthreads, dims=1:ndims(gp); Ñs=size(gp) .- (h[1] + h[2]))
  for d in dims
    Ñ = Ñs[d]
    e, cs = halo_chunks(gp, d, nthreads, dims)
    @maybe_threads length(cs) for c in cs
      @inbounds for I in halo_slab(gp, d, e, c, 1:h[1])
        gp[I] = gp[shift(I, d, Ñ)]
      end
      @inbounds for I in halo_slab(gp, d, e, c, Ñ+h[1]+1:Ñ+h[1]+h[2])
        gp[I] = gp[shift(I, d, -Ñ)]
      end
    end
  end
  gp
end
function fold_halo!(gp, h::Tuple, nthreads, dims=1:ndims(gp); Ñs=size(gp) .- (h[1] + h[2]))
  for d in reverse(dims)
    Ñ = Ñs[d]
    e, cs = halo_chunks(gp, d, nthreads, dims)
    @maybe_threads length(cs) for c in cs
      @inbounds for I in halo_slab(gp, d, e, c, 1:h[1])
        gp[shift(I, d, Ñ)] += gp[I]
      end
      @inbounds for I in halo_slab(gp, d, e, c, Ñ+h[1]+1:Ñ+h[1]+h[2])
        gp[shift(I, d, -Ñ)] += gp[I]
      end
    end
  end
  gp
end
# The indices r along dimension d, the chunk c along dimension e (e = d in 1D: one chunk).
halo_slab(gp::AbstractArray{T,N}, d, e, c, r) where {T,N} =
  CartesianIndices(ntuple(i -> i == d ? r : i == e ? c : (1:size(gp, i)), Val(N)))
@inline shift(I::CartesianIndex{N}, d, s) where {N} = I + CartesianIndex(ntuple(i -> i == d ? s : 0, Val(N)))
interior(gp, h::Tuple) = view(gp, map(n -> h[1]+1:n-h[2], size(gp))...)
interior(gp, h::Tuple, Ñ) = view(gp, map(n -> h[1]+1:h[1]+n, Ñ)...)
# the batch-first grid: all of dimension 1
interior_b(gp, h::Tuple) = view(gp, :, map(n -> h[1]+1:n-h[2], Base.tail(size(gp)))...)

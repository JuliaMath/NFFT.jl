# Resampling correction (Knopp et al. 2023): divide by the Fourier transform of the window and
# place the kept modes into the corners of the oversampled grid g (unpadded view), and the adjoint
# (crop and divide). `invphi[d]` holds 1/φ̂ for the N[d] kept modes of dimension d.

# The input of the forward FFT is zero in the interior outside the corners of the kept modes, which
# the correction overwrites; the halo is overwritten by fill_halo!. So the trafo zeroes only that
# region (as FINUFFT does), as boxes of the padded grid (size sz, halo h): along dimension d the
# modes not kept, the dimensions after d kept, those before d whole, including the halo, so that a
# box is contiguous in memory for each index of the dimensions after d. Returned as linear index
# ranges, adjacent ones merged, in about 4 nthreads groups of similar length for zero_runs!.
function unkept_runs(N::NTuple{D,Int}, Ñ::NTuple{D,Int}, h, sz, nthreads) where {D}
  LI = LinearIndices(sz)
  runs = UnitRange{Int}[]
  for d in D:-1:1
    mid = h[1] .+ (N[d]-N[d]÷2+1:Ñ[d]-N[d]÷2)
    isempty(mid) && continue
    # boxes of kept ranges along the dimensions after d; the dimensions up to d get a placeholder
    # range whose index is not used (D-tuples throughout keep this type-stable for juliac --trim)
    sets = ntuple(e -> e > d ? UnitRange{Int}[r for r in keptranges(N[e], Ñ[e]) if !isempty(r)] : UnitRange{Int}[1:1], Val(D))
    for kept in Iterators.product(sets...), J in CartesianIndices(map(r -> h[1] .+ r, kept))
      lo = ntuple(e -> e < d ? 1 : e == d ? first(mid) : J[e], Val(D))
      hi = ntuple(e -> e < d ? sz[e] : e == d ? last(mid) : J[e], Val(D))
      push!(runs, LI[lo...]:LI[hi...])
    end
  end
  sort!(runs; by=first)
  merged = UnitRange{Int}[]
  for r in runs
    !isempty(merged) && last(merged[end]) + 1 == first(r) ? (merged[end] = first(merged[end]):last(r)) : push!(merged, r)
  end
  runs = merged
  # groups of about total / (4 nthreads) points (long runs split)
  total = sum(length, runs; init=0); target = max(cld(total, 4nthreads), 1)
  groups = [UnitRange{Int}[]]; n = 0
  for r in runs, c in chunks(r, cld(length(r), target))
    n >= target && (push!(groups, UnitRange{Int}[]); n = 0)
    push!(groups[end], c); n += length(c)
  end
  groups
end

# memset on IEEE floats (fill_range!): on a grid that is not in the cache (after the resampling),
# libc's memset zeroes long runs without reading the cache lines (M1: `dc zva`). The short runs
# inside the kept columns lose part of that: at 1 thread in 2D and 3D these runs take 1.2–1.6×
# one memset of the whole padded grid, at 8 threads 0.6–1.0×, in 1D 0.2–0.9×.
function zero_runs!(gp, groups, nthreads)
  @maybe_threads nthreads for g in groups
    for r in g
      fill_range!(gp, zero(eltype(gp)), r)
    end
  end
  gp
end

# The kept modes r of a dimension as two runs that are contiguous in the grid: (modes, shift to the grid index). With
# them the inner loops need no integer division per mode and vectorise.
@inline kept_runs(r, N, Ñ) = ((first(r):min(last(r), N ÷ 2), Ñ - N ÷ 2), (max(first(r), N ÷ 2 + 1):last(r), -(N ÷ 2)))

# f(c, modes along dimension 1, mode indices of the others, grid indices of the others) for every line along
# dimension 1, c the product of the factors of the other dimensions.
@inline function correction_lines(f::F, invphi::NTuple{D,Vector{T}}, N, Ñ, nthreads) where {F,D,T}
  @maybe_threads nthreads for r in chunks(1:N[D], nthreads)
    if D == 1
      f(one(T), r, (), ())
    else
      @inbounds for il in r
        jl = gridindex(il, N[D], Ñ[D]); cl = invphi[D][il]
        for I in CartesianIndices(ntuple(d -> N[d+1], Val(max(D - 2, 0))))
          c = cl
          for d in 2:D-1
            c *= invphi[d][I[d-1]]
          end
          f(c, 1:N[1], (Tuple(I)..., il), (ntuple(d -> gridindex(I[d], N[d+1], Ñ[d+1]), Val(max(D - 2, 0)))..., jl))
        end
      end
    end
  end
end

function resampling_correction_core!(g, f, invphi, N::NTuple{D,Int}, Ñ::NTuple{D,Int}, nthreads) where {D}
  correction_lines(invphi, N, Ñ, nthreads) do c, r, it, jt
    ip = invphi[1]
    for (modes, shift) in kept_runs(r, N[1], Ñ[1])
      @inbounds @simd for i in modes
        g[i+shift, jt...] = (c * ip[i]) * f[i, it...]
      end
    end
  end
  g
end

function resampling_correction_adjoint_core!(f, g, invphi, N::NTuple{D,Int}, Ñ::NTuple{D,Int}, nthreads) where {D}
  correction_lines(invphi, N, Ñ, nthreads) do c, r, it, jt
    ip = invphi[1]
    for (modes, shift) in kept_runs(r, N[1], Ñ[1])
      @inbounds @simd for i in modes
        f[i, it...] = (c * ip[i]) * g[i+shift, jt...]
      end
    end
  end
  f
end

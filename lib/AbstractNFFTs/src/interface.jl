abstract type AbstractNFFTBackend end
struct BackendReference
    ref::Base.RefValue{Union{Missing, AbstractNFFTBackend}}
    BackendReference(val::Union{Missing, AbstractNFFTBackend}) = new(Ref{Union{Missing, AbstractNFFTBackend}}(val))
end
Base.setindex!(ref::BackendReference, val::Union{Missing, AbstractNFFTBackend}) = ref.ref[] = val
Base.setindex!(ref::BackendReference, val::Module) = setindex!(ref, val.backend())
Base.getindex(ref::BackendReference) = getindex(ref.ref)::Union{Missing, AbstractNFFTBackend}
# `with(nfft_backend => x)` takes what `set_active_backend!` takes
Base.convert(::Type{BackendReference}, val::Union{Missing, AbstractNFFTBackend}) = BackendReference(val)
Base.convert(::Type{BackendReference}, val::Module) = BackendReference(val.backend())
const nfft_backend = ScopedValue(BackendReference(missing))

"""
    set_active_backend!(back::Union{Missing, Module, AbstractNFFTBackend})

Set the default NFFT plan backend. A module `back` must implement `back.backend()`.

A package that implements a backend activates it when it is loaded only if no backend is active,
in its `__init__`: `ismissing(AbstractNFFTs.active_backend()) && activate!()`. Loading a second
backend, also as a dependency of another package, then leaves the user's choice unchanged.
"""
set_active_backend!(back::Module) = set_active_backend!(back.backend())
function set_active_backend!(back::Union{Missing, AbstractNFFTBackend})
  nfft_backend[][] = back
end
"""
    active_backend()

The backend that `plan_nfft(k, N)` and the other functions without a backend argument use:
the one set within a scope with `with(nfft_backend => …)`, otherwise the one set with
[`set_active_backend!`](@ref AbstractNFFTs.set_active_backend!); `missing` if none is set.
"""
active_backend() = nfft_backend[][]
function no_backend_error() 
  error(
    """
    No default backend available!
    Make sure to also "import/using" an NFFT backend such as NFFT or NonuniformFFTs.
    """
  )
end

not_implemented_error(b, planfunc) =
  throw(ArgumentError("the backend $(nameof(typeof(b))) does not implement $planfunc"))

"""
    AbstractFTPlan{T,D,R}

Abstract type for any NFFT-like plan (NFFT, NNFFT, RNFFT, NFCT, NFST).
* T is the element type (Float32/Float64)
* D is the number of dimensions of the input array.
* R is the number of dimensions of the output array.
"""
abstract type AbstractFTPlan{T,D,R} end

"""
    AbstractRealFTPlan{T,D,R}

Abstract type for either an NFCT plan or an NFST plan.
* T is the element type (Float32/Float64)
* D is the number of dimensions of the input array.
* R is the number of dimensions of the output array.
"""
abstract type AbstractRealFTPlan{T,D,R} <: AbstractFTPlan{T,D,R} end

"""
    AbstractComplexFTPlan{T,D,R}

Abstract type for either an NFFT plan or an NNFFT plan.
* T is the element type (Float32/Float64)
* D is the number of dimensions of the input array.
* R is the number of dimensions of the output array.
"""
abstract type AbstractComplexFTPlan{T,D,R} <: AbstractFTPlan{T,D,R} end


"""
    AbstractNFFTPlan{T,D,R}

Abstract type for an NFFT plan.
* T is the element type (Float32/Float64)
* D is the number of dimensions of the input array.
* R is the number of dimensions of the output array.
"""
abstract type AbstractNFFTPlan{T,D,R} <: AbstractComplexFTPlan{T,D,R} end

"""
    AbstractNFCTPlan{T,D,R}

Abstract type for an NFCT plan.
* T is the element type (Float32/Float64)
* D is the number of dimensions of the input array.
* R is the number of dimensions of the output array.
"""
abstract type AbstractNFCTPlan{T,D,R} <: AbstractRealFTPlan{T,D,R} end

"""
    AbstractNFSTPlan{T,D,R}

Abstract type for an NFST plan.
* T is the element type (Float32/Float64)
* D is the number of dimensions of the input array.
* R is the number of dimensions of the output array.
"""
abstract type AbstractNFSTPlan{T,D,R} <: AbstractRealFTPlan{T,D,R} end

"""
    AbstractNNFFTPlan{T,D,R}

Abstract type for an NNFFT plan.
* T is the element type (Float32/Float64)
* D is the number of dimensions of the input array.
* R is the number of dimensions of the output array.
"""
abstract type AbstractNNFFTPlan{T,D,R} <: AbstractComplexFTPlan{T,D,R} end

"""
    AbstractRNFFTPlan{T,D,R}

Abstract type for an NFFT plan with real values at the nodes (the NFFT counterpart of FFTW's
`brfft`/`rfft`): the direct transform maps the half `n₁ ≥ 0` of the complex coefficients to
real values at the nodes, the adjoint maps real values at the nodes to that half.
* T is the real element type (Float32/Float64)
* D is the number of dimensions of the input array.
* R is the number of dimensions of the output array.
"""
abstract type AbstractRNFFTPlan{T,D,R} <: AbstractFTPlan{T,D,R} end

#####################
# Function needed to make AbstractFTPlan an operator
#####################

Base.eltype(p::AbstractComplexFTPlan{T}) where T = Complex{T}
Base.eltype(p::AbstractRealFTPlan{T}) where T = T
# complex like the input of the plan and the output of its adjoint
Base.eltype(p::AbstractRNFFTPlan{T}) where T = Complex{T}

# the size of the plan as a matrix, `(prod(size_out(p)), prod(size_in(p)))`, used by operator wrappers
Base.size(p::AbstractFTPlan) = (prod(size_out(p)), prod(size_in(p)))

"""
    AdjointPlan{P}

The adjoint `adjoint(p)` of a plan `p::P`. For the real transforms (NFCT, NFST) it is also the
transpose: `transpose(p) == adjoint(p)`. For the RNFFT, whose direct transform takes the real
part, the adjoint is taken with respect to the real inner product `Re⟨x, y⟩`.

An `AdjointPlan` applies with `*` and `mul!` like a plan and has `size_in`, `size_out`, `size`,
`eltype`, `copy` and `parent`. An implementation of the interface defines
`LinearAlgebra.mul!(f, p::AdjointPlan{<:MyPlan}, fHat)`.
"""
struct AdjointPlan{P<:AbstractFTPlan}
  parent::P
end

LinearAlgebra.adjoint(p::AbstractFTPlan) = AdjointPlan(p)
LinearAlgebra.transpose(p::AbstractRealFTPlan) = AdjointPlan(p)
LinearAlgebra.adjoint(p::AdjointPlan) = parent(p)
LinearAlgebra.transpose(p::AdjointPlan{<:AbstractRealFTPlan}) = parent(p)

Base.parent(p::AdjointPlan) = p.parent
Base.eltype(p::AdjointPlan) = eltype(parent(p))
Base.size(p::AdjointPlan) = reverse(size(parent(p)))
size_in(p::AdjointPlan) = size_out(parent(p))
size_out(p::AdjointPlan) = size_in(parent(p))
Base.copy(p::AdjointPlan) = AdjointPlan(copy(parent(p)))

function Base.show(io::IO, p::AdjointPlan)
  print(io, parent(p) isa AbstractRealFTPlan ? "Transposed " : "Adjoint ")
  print(io, parent(p))
end
Base.show(io::IO, ::MIME{Symbol("text/plain")}, p::AdjointPlan) = show(io, p)

#####################
# define interface
#####################


"""
    mul!(fHat, p, f) -> fHat

In-place transform of `f` (size `size_in(p)`) into `fHat` (size `size_out(p)`).
"""
@mustimplement LinearAlgebra.mul!( fHat::AbstractArray, p::AbstractFTPlan{T}, f::AbstractArray) where {T}

"""
    mul!(f, adjoint(p), fHat) -> f

In-place adjoint transform of `fHat` (size `size_out(p)`) into `f` (size `size_in(p)`); for the
NFCT and NFST the adjoint is the transpose.
"""
@mustimplement LinearAlgebra.mul!(f::AbstractArray, p::AdjointPlan, fHat::AbstractArray)

"""
    AbstractNFFTs.backend(p)

The backend that made the plan `p`, e.g. `NFFTBackend()`. Code that makes further plans from `p`,
such as `sdc` of NFFTTools, uses it, so that they come from the same implementation as `p`
whatever backend is active.
"""
@mustimplement backend(p::AbstractFTPlan)

"""
    size_in(p)

Size of the input array for the plan p (NFFT/NFCT/NFST/NNFFT). 
The returned tuple has `D` entries.
Note that this will be the output size for the transposed / adjoint operator.
"""
@mustimplement size_in(p::AbstractFTPlan{T,D,R}) where {T,D,R}

"""
    size_out(p)

Size of the output array for the plan p (NFFT/NFCT/NFST/NNFFT). 
The returned tuple has `R` entries. 
Note that this will be the input size for the transposed / adjoint operator.
"""
@mustimplement size_out(p::AbstractFTPlan{T,D,R}) where {T,D,R}

"""
    nodes!(p, k) -> p

Change nodes `k` in the plan `p` operation and return the plan.
"""
@mustimplement nodes!(p::AbstractFTPlan, k::AbstractMatrix)


"""
    nodes(p) -> k

Nodes of the plan `p` (a d × J matrix).
"""
@mustimplement nodes(p::AbstractFTPlan)

"""
    accuracy(p) -> Float64

Bound on the relative error (ℓ² norm) of the plan `p`; at most the requested `reltol`, unless the
implementation's parameters were fixed by the caller.
"""
@mustimplement accuracy(p::AbstractFTPlan)

## Optional interface ##
# Stage interface for implementations built from the three steps of Knopp et al. 2023:
# resampling correction → FFT → resampling (direct), and the adjoint steps in reverse order.
# The resampling correction writes the oversampled spectrum `ĝ` of size `spectrum_size(p)`, the FFT
# turns it into the equidistant oversampled array `g` of size `oversampled_size(p)`. For NFFT, NFCT
# and NFST plans both have the same size and the FFT stages also work in place; for NFCT and NFST
# plans they are the DCT-I/DST-I and its transpose, and the adjoint steps are transposes. For RNFFT
# plans `ĝ` is the complex half spectrum of the real array `g`, and the FFT stages only exist out of
# place.

"""
    oversampled_size(p) -> NTuple

Size of the oversampled equidistant array the FFT of plan `p` acts on. The stage interface is
defined for plans without batch dimensions; an implementation throws an `ArgumentError` for others.
"""
@mustimplement oversampled_size(p::AbstractFTPlan)

"""
    spectrum_size(p) -> NTuple

Size of the oversampled spectrum `ĝ` that the resampling correction writes and the FFT stage
reads: `oversampled_size(p)`, except for RNFFT plans (the half spectrum `(Ñ₁÷2+1, Ñ₂, …)`).
"""
spectrum_size(p::AbstractFTPlan) = oversampled_size(p)

"""
    resampling_correction!(p, f, ĝ) -> ĝ

First step of the direct NFFT: divide `f` by the Fourier transform of the window function and
place it into the zero-padded oversampled spectrum `ĝ`.
"""
@mustimplement resampling_correction!(p::AbstractFTPlan, f::AbstractArray, ĝ::AbstractArray)

"""
    oversampled_fft!(p, g) -> g
    oversampled_fft!(p, ĝ, g) -> g

Second step of the direct NFFT: the FFT of the oversampled spectrum, in place on `g` or from `ĝ`
into `g`. The out-of-place form leaves `ĝ` unchanged.
"""
@mustimplement oversampled_fft!(p::AbstractFTPlan, g::AbstractArray)
oversampled_fft!(p::AbstractFTPlan, ĝ::AbstractArray, g::AbstractArray) = oversampled_fft!(p, copyto!(g, ĝ))

"""
    resampling!(p, g, fHat) -> fHat

Third step of the direct NFFT: resample the oversampled equidistant array `g` at the nodes.
"""
@mustimplement resampling!(p::AbstractFTPlan, g::AbstractArray, fHat::AbstractArray)

"""
    resampling_adjoint!(p, fHat, g) -> g

First step of the adjoint NFFT: the adjoint resampling of the values `fHat` at the nodes onto
the oversampled equidistant array `g` (overwritten).
"""
@mustimplement resampling_adjoint!(p::AbstractFTPlan, fHat::AbstractArray, g::AbstractArray)

"""
    oversampled_bfft!(p, g) -> g
    oversampled_bfft!(p, g, ĝ) -> ĝ

Second step of the adjoint NFFT: the adjoint (unnormalised backward) FFT, in place on `g` or from
`g` into `ĝ`. The out-of-place form leaves `g` unchanged.
"""
@mustimplement oversampled_bfft!(p::AbstractFTPlan, g::AbstractArray)
oversampled_bfft!(p::AbstractFTPlan, g::AbstractArray, ĝ::AbstractArray) = oversampled_bfft!(p, copyto!(ĝ, g))

"""
    resampling_correction_adjoint!(p, ĝ, f) -> f

Third step of the adjoint NFFT: crop the oversampled spectrum `ĝ` and divide by the Fourier
transform of the window function.
"""
@mustimplement resampling_correction_adjoint!(p::AbstractFTPlan, ĝ::AbstractArray, f::AbstractArray)

# The pullback of a plan is its adjoint, the pullback of an adjoint plan is the plan itself.
pullback_plan(plan::Union{AbstractFTPlan,AdjointPlan}) = adjoint(plan)

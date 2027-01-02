# # Implement the Abstract Interface
#
# This guide shows how to make another NFFT available through `AbstractNFFTs.jl`, so that code
# written against the interface runs with it. A package defines a backend type, a plan type and
# methods for these two types. Every method below has one of them in its signature, so the package
# extends the interface without type piracy. The example computes the sums directly with a matrix.
#
# ## Define the backend and the plan
#
# The backend is an empty type that selects the implementation. In the parameters of the plan type
# `T` is the real element type, `D` the number of dimensions of the input and the last one that of the output, here
# always 1:

using AbstractNFFTs, LinearAlgebra

struct MatrixBackend <: AbstractNFFTBackend end

struct MatrixPlan{T,D} <: AbstractNFFTPlan{T,D,1}
  A::Matrix{Complex{T}}
  N::NTuple{D,Int}
  k::Matrix{T}
end

# ## Create plans
#
# The package adds one method per transform it has, for the nodes as a matrix and the size as a
# tuple; vectors and single numbers are converted before. `generic_options` resolves the keywords
# that every implementation shares and returns the others, which `check_options` compares with
# those of the package, here none. The example leaves out batch
# dimensions (`dims`), which a full implementation supports:

function AbstractNFFTs.plan_nfft(b::MatrixBackend, k::AbstractMatrix, N::Dims{D}; kwargs...) where {D}
  options, rest = generic_options(k, N; kwargs...)
  check_options(b, rest, ())
  options.dims == 1:D || throw(ArgumentError("MatrixBackend does not support dims"))
  T = options.eltype
  A = [cispi(-2 * sum(k[d, j] * (n[d] - 1 - N[d] ÷ 2) for d in 1:D)) for j in axes(k, 2), n in vec(CartesianIndices(N))]
  MatrixPlan{T,D}(A, N, k)
end

# ## Define the operations
#
# The adjoint of a plan is an `AdjointPlan` that holds the plan; its method dispatches on the plan
# type as well:

AbstractNFFTs.size_in(p::MatrixPlan) = p.N
AbstractNFFTs.size_out(p::MatrixPlan) = (size(p.k, 2),)
AbstractNFFTs.nodes(p::MatrixPlan) = p.k
AbstractNFFTs.accuracy(p::MatrixPlan{T}) where {T} = sum(p.N) * Float64(eps(T))
AbstractNFFTs.backend(p::MatrixPlan) = MatrixBackend()

LinearAlgebra.mul!(fHat::AbstractArray, p::MatrixPlan, f::AbstractArray) = mul!(fHat, p.A, vec(f))
function LinearAlgebra.mul!(f::AbstractArray, p::AbstractNFFTs.AdjointPlan{<:MatrixPlan}, fHat::AbstractArray)
  mul!(vec(f), adjoint(parent(p).A), fHat)
  f
end

# `*`, `nfft`, `nfft_adjoint`, `size` and the rules for automatic differentiation follow from these
# methods. `nodes!(p, k)` exchanges the nodes of a plan; this example leaves it out.
#
# ## Use the backend
#
# The backend is the first argument, or the active one within a scope:

k = rand(2, 100) .- 0.5
f = randn(ComplexF64, 16, 16)

fHat = nfft(MatrixBackend(), k, f)
fHat == with(() -> nfft(k, f), nfft_backend => MatrixBackend())

# The result agrees with that of NFFT.jl:

using NFFT
norm(nfft(NFFT.backend(), k, f) - fHat) / norm(fHat)

# A transform that the package does not have gives an error that says so:

try
  plan_nfct(MatrixBackend(), abs.(k), (16, 16))
catch e
  showerror(stdout, e)
end

# ## Activate the backend
#
# By convention a package has the functions `activate!` and `backend`, and activates its backend when
# it is loaded only if none is active. Loading a second implementation then leaves the choice of the
# user unchanged:
#
# ```julia
# backend() = MatrixBackend()
# activate!() = AbstractNFFTs.set_active_backend!(MatrixBackend())
# __init__() = ismissing(AbstractNFFTs.active_backend()) && activate!()
# ```
#
# ## Test the implementation
#
# The test suite of NFFT.jl contains contract tests (`test/contract.jl`) that check an implementation
# against the NDFT, for several tolerances `reltol` and with batch dimensions (`dims`). They take a
# plan constructor as an argument and can be run against any backend.

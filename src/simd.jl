# Vectors of L reals: load from and store to an address aligned to T, and s·x + a.
@inline vload(p::Ptr{T}, ::Val{L}) where {T,L} = unsafe_load(Ptr{NTuple{L,VecElement{T}}}(p))
@inline vstore!(p::Ptr{T}, x::NTuple{L,VecElement{T}}) where {T,L} = unsafe_store!(Ptr{NTuple{L,VecElement{T}}}(p), x)
@generated function vmuladd(s::T, x::NTuple{L,VecElement{T}}, a::NTuple{L,VecElement{T}}) where {T,L}
  t = T == Float64 ? "double" : "float"
  ir = """
    %i = insertelement <$L x $t> undef, $t %0, i32 0
    %s = shufflevector <$L x $t> %i, <$L x $t> undef, <$L x i32> zeroinitializer
    %m = fmul contract <$L x $t> %s, %1
    %r = fadd contract <$L x $t> %m, %2
    ret <$L x $t> %r"""
  quote
    Base.@_inline_meta
    Base.llvmcall($ir, NTuple{L,VecElement{T}}, Tuple{T,NTuple{L,VecElement{T}},NTuple{L,VecElement{T}}}, s, x, a)
  end
end

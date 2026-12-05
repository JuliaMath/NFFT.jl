module AbstractNFFTsChainRulesCoreExt

using AbstractNFFTs, LinearAlgebra
import ChainRulesCore

const NT = ChainRulesCore.NoTangent

###############
# mul-interface
###############
const WrappedPlan = AbstractNFFTs.WrappedPlan
const pullback_plan = AbstractNFFTs.pullback_plan

# Adjoint and Transpose are AbstractMatrix: the second signature is more specific than the
# matrix-times-vector rule of ChainRules.
for X in (AbstractArray, AbstractVecOrMat{<:Union{Real,Complex}})
  @eval begin
    function ChainRulesCore.frule((_, _, Δx), ::typeof(*), plan::Union{AbstractFTPlan,WrappedPlan}, x::$X)
      return plan * x, plan * Δx
    end
    function ChainRulesCore.rrule(::typeof(*), plan::Union{AbstractFTPlan,WrappedPlan}, x::$X)
      y = plan * x
      project_x = ChainRulesCore.ProjectTo(x)
      mul_pullback(ȳ) = (NT(), NT(), project_x(pullback_plan(plan) * ChainRulesCore.unthunk(ȳ)))
      return y, mul_pullback
    end
  end
end

# Planning only looks at the nodes and sizes; a plan made inside a differentiated function is a
# constant of the computation.
for planfunc in (:plan_nfft, :plan_nfct, :plan_nfst, :plan_rnfft, :plan_nnfft)
  @eval ChainRulesCore.@non_differentiable $(planfunc)(::Any...)
end

##################
# NFFT, NFCT, NFST
##################
# The rules differentiate with respect to the data only; the nodes get no tangent.
# `b...` is empty or the backend.
for (op, trans) in zip([:nfft, :nfct, :nfst], [:adjoint, :transpose, :transpose])

  func_trans = Symbol("$(op)_$(trans)")
  @eval begin

    # direct transform
    function ChainRulesCore.frule((_, _, Δx), ::typeof($(op)), k::AbstractArray, x::AbstractArray; kwargs...)
      return $(op)(k, x; kwargs...), $(op)(k, Δx; kwargs...)
    end
    function ChainRulesCore.frule((_, _, _, Δx), ::typeof($(op)), b::AbstractNFFTBackend, k::AbstractArray,
                                  x::AbstractArray; kwargs...)
      return $(op)(b, k, x; kwargs...), $(op)(b, k, Δx; kwargs...)
    end
    function ChainRulesCore.rrule(::typeof($(op)), k::AbstractArray, x::AbstractArray; kwargs...)
      y = $(op)(k, x; kwargs...)
      project_x = ChainRulesCore.ProjectTo(x)
      pullback(ȳ) = (NT(), NT(), project_x($(func_trans)(k, size(x), ChainRulesCore.unthunk(ȳ); kwargs...)))
      return y, pullback
    end
    function ChainRulesCore.rrule(::typeof($(op)), b::AbstractNFFTBackend, k::AbstractArray, x::AbstractArray;
                                  kwargs...)
      y = $(op)(b, k, x; kwargs...)
      project_x = ChainRulesCore.ProjectTo(x)
      pullback(ȳ) = (NT(), NT(), NT(), project_x($(func_trans)(b, k, size(x), ChainRulesCore.unthunk(ȳ); kwargs...)))
      return y, pullback
    end

    # adjoint / transposed transform
    function ChainRulesCore.frule((_, _, _, Δx), ::typeof($(func_trans)), k::AbstractArray, N, x::AbstractArray; kwargs...)
      return $(func_trans)(k, N, x; kwargs...), $(func_trans)(k, N, Δx; kwargs...)
    end
    function ChainRulesCore.frule((_, _, _, _, Δx), ::typeof($(func_trans)), b::AbstractNFFTBackend, k::AbstractArray, N,
                                  x::AbstractArray; kwargs...)
      return $(func_trans)(b, k, N, x; kwargs...), $(func_trans)(b, k, N, Δx; kwargs...)
    end
    function ChainRulesCore.rrule(::typeof($(func_trans)), k::AbstractArray, N, x::AbstractArray; kwargs...)
      y = $(func_trans)(k, N, x; kwargs...)
      project_x = ChainRulesCore.ProjectTo(x)
      pullback(ȳ) = (NT(), NT(), NT(), project_x($(op)(k, ChainRulesCore.unthunk(ȳ); kwargs...)))
      return y, pullback
    end
    function ChainRulesCore.rrule(::typeof($(func_trans)), b::AbstractNFFTBackend, k::AbstractArray, N,
                                  x::AbstractArray; kwargs...)
      y = $(func_trans)(b, k, N, x; kwargs...)
      project_x = ChainRulesCore.ProjectTo(x)
      pullback(ȳ) = (NT(), NT(), NT(), NT(), project_x($(op)(b, k, ChainRulesCore.unthunk(ȳ); kwargs...)))
      return y, pullback
    end

  end
end

end # module

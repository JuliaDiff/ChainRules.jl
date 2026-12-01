module ChainRulesNNlibExt

using ChainRules: ChainRules
using GPUArraysCore: AbstractGPUArray, AnyGPUArray
using NNlib: NNlib

# Indices left by `to_indices` which this handles. Others, such as logical indices
# or arrays of `CartesianIndex`, keep the method which copies to the CPU.
const DeviceIndex = Union{
    Integer,AbstractRange{<:Integer},Array{<:Integer},AbstractGPUArray{<:Integer}
}

# `NNlib.scatter!` adds atomically, so repeated indices don't race.
function ChainRules._∇getindex_gpu!(
    dx::AbstractGPUArray{T}, dy::AnyGPUArray, inds::Vararg{DeviceIndex,N}
) where {T<:Union{Float32,Float64},N}
    isempty(dy) && return dx
    # the linear index into `dx` of each element of `dy`
    lin = similar(dx, Int, size(dy))
    li = LinearIndices(dx)
    broadcast!((i...) -> @inbounds(li[i...]), lin, _spread(dx, (), inds...)...)
    src = dy isa AbstractGPUArray{T} ? dy : (similar(dx, T, size(dy)) .= dy)
    NNlib.scatter!(+, vec(dx), src, lin; checkbounds=false)
    return dx
end

# Moves each index to the device, reshaped so that its dimensions come after those of
# the previous indices, as in `x[inds...]`.
_spread(dx, pad) = ()
_spread(dx, pad, i::Integer, rest...) = (i, _spread(dx, pad, rest...)...)
function _spread(dx, pad, i::AbstractArray, rest...)
    i_dev = reshape(_to_device(dx, i), pad..., size(i)...)
    return (i_dev, _spread(dx, (pad..., map(one, size(i))...), rest...)...)
end

_to_device(dx, i::Array) = copyto!(similar(dx, eltype(i), size(i)), i)
_to_device(dx, i) = i  # device arrays, and ranges, which are isbits

end

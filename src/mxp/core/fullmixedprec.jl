"""
    FullMixedPrec{T_Base} <: AbstractMixedPrec{T_Base}

A hierarchical, recursive mixed-precision data structure that maps to full dense square matrices.
It recursively partitions a matrix into four sub-blocks (`A11`, `A22`, `A21`, `A12`), enabling 
varying precision levels to be stored dynamically at different depths of the recursive hierarchy.
"""
mutable struct FullMixedPrec{T_Base<:AbstractFloat} <: AbstractMixedPrec{T_Base}
    A11::Union{FullMixedPrec{T_Base}, Nothing}
    A22::Union{FullMixedPrec{T_Base}, Nothing}
    A21::Union{AbstractMatrix{<:AbstractFloat}, Nothing}
    A12::Union{AbstractMatrix{<:AbstractFloat}, Nothing}
    A21_scale::Float32
    A12_scale::Float32
    Base_scale::Float32
    Base::Union{AbstractMatrix{T_Base}, Nothing}
    n::Int
end

"""
    FullMixedPrec(A::AbstractMatrix; precisions::Vector{DataType})

Builds the recursive block form of the square matrix `A`: two diagonal blocks and the two off-diagonal blocks
`A21`, `A12` at each level, with `precisions` per level as for `SymmMixedPrec` (leaves in `precisions[end]`).

A block whose largest magnitude exceeds the largest value of its type is stored divided by a `Float32` scale
(`Base_scale` / `A21_scale` / `A12_scale`), so that block holds value / scale; the scale of the other blocks is 1.
The scale of an off-diagonal block grows when an update or a solve goes past the largest value of its type. The scale
of a leaf is chosen once, here.
`precisions` may hold `Float8_E5M2`, `BFloat16`, `Float16`, `Float32` and `Float64`. Any other type, leaves that are
not `Float32` or `Float64`, or NaN or Inf in the stored part throw an `ArgumentError`.

The input is copied; it is not changed.
"""
function FullMixedPrec(
    A::AbstractMatrix;
    precisions::Vector{DataType}
)
    _check_mixedprec_args(A, precisions)
    n = size(A, 1)
    T_Base = precisions[end]
    if length(precisions) == 1 || n == 1
        base, base_scale = _quantize_mixedprec_block(A, T_Base)
        return FullMixedPrec{T_Base}(nothing, nothing, nothing, nothing, 1f0, 1f0, base_scale, base, n)
    end
    mid = _rec_split(n)
    remaining_precisions = precisions[2:end]
    A11 = FullMixedPrec(view(A, 1:mid, 1:mid); precisions=remaining_precisions)
    A22 = FullMixedPrec(view(A, mid+1:n, mid+1:n); precisions=remaining_precisions)
    A21, A21_scale = _quantize_mixedprec_block(view(A, mid+1:n, 1:mid), precisions[1])
    A12, A12_scale = _quantize_mixedprec_block(view(A, 1:mid, mid+1:n), precisions[1])
    return FullMixedPrec{T_Base}(A11, A22, A21, A12, A21_scale, A12_scale, 1f0, nothing, n)
end

Base.size(A::FullMixedPrec) = (A.n, A.n)

Base.@propagate_inbounds function Base.getindex(A::FullMixedPrec{T_Base}, i::Int, j::Int) where {T_Base}
    @boundscheck checkbounds(A, i, j)
    A.Base !== nothing && return T_Base(A.Base[i, j] * T_Base(A.Base_scale))
    mid = size(A.A11, 1)
    i <= mid && j <= mid && return @inbounds A.A11[i, j]
    i > mid && j > mid && return @inbounds A.A22[i - mid, j - mid]
    return i <= mid ? T_Base(A.A12[i, j - mid] * T_Base(A.A12_scale)) :
                      T_Base(A.A21[i - mid, j] * T_Base(A.A21_scale))
end

"""
    reconstruct_matrix(A::FullMixedPrec{T_Base})

The matrix `A` holds, as one dense `T_Base` matrix on `A`'s device: every block times its scale (fix E).
"""
function reconstruct_matrix(A::FullMixedPrec{T_Base}) where {T_Base}
    B = A.Base !== nothing ? A.Base : A.A21
    return _reconstruct!(similar(B, T_Base, A.n, A.n), A)
end

function _reconstruct!(C::AbstractMatrix, A::FullMixedPrec{T_Base}) where {T_Base}
    if A.Base !== nothing
        C .= T_Base.(A.Base .* T_Base(A.Base_scale))
        return C
    end
    mid, n = size(A.A11, 1), A.n
    @inbounds _reconstruct!(view(C, 1:mid, 1:mid), A.A11)
    @inbounds _reconstruct!(view(C, mid+1:n, mid+1:n), A.A22)
    @inbounds @views C[mid+1:n, 1:mid] .= T_Base.(A.A21 .* T_Base(A.A21_scale))
    @inbounds @views C[1:mid, mid+1:n] .= T_Base.(A.A12 .* T_Base(A.A12_scale))
    return C
end

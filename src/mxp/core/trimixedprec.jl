"""
    TriMixedPrec{T_Base} <: AbstractMixedPrec{T_Base}

A hierarchical, recursive mixed-precision data structure that maps to triangular matrices.
It partitions the matrix into two recursive diagonal blocks (`A11`, `A22`) and a single dense 
off-diagonal block (`OffDiag`), structured according to its `uplo` ('U' for upper, 'L' for lower) character.
"""
mutable struct TriMixedPrec{T_Base<:AbstractFloat} <: AbstractMixedPrec{T_Base}
    A11::Union{TriMixedPrec{T_Base}, Nothing}
    A22::Union{TriMixedPrec{T_Base}, Nothing}
    OffDiag::Union{AbstractMatrix{<:AbstractFloat}, Nothing}
    OffDiag_scale::Float32
    Base_scale::Float32
    Base::Union{AbstractMatrix{T_Base}, Nothing}
    uplo::Char
    n::Int
end

"""
    TriMixedPrec(A::AbstractMatrix, uplo::Char; precisions::Vector{DataType})

Builds the recursive block form of the triangular matrix `A` (`uplo` `'L'` or `'U'`), with `precisions` per level as
for `SymmMixedPrec` (leaves in `precisions[end]`). Indexing `A[i, j]` returns zero outside the `uplo` triangle.

A block whose largest magnitude exceeds the largest value of its type is stored divided by a `Float32` scale
(`Base_scale` / `OffDiag_scale`), so that block holds value / scale; the scale of the other blocks is 1. The scale
is chosen once, here.
`precisions` may hold `Float8_E5M2`, `BFloat16`, `Float16`, `Float32` and `Float64`. Any other type, leaves that are
not `Float32` or `Float64`, or NaN or Inf in the stored part throw an `ArgumentError`.

The input is copied; it is not changed.
"""
function TriMixedPrec(
    A::AbstractMatrix,
    uplo::Char;
    precisions::Vector{DataType}
)
    _check_mixedprec_args(A, precisions)
    uplo = uppercase(uplo)
    LinearAlgebra.BLAS.chkuplo(uplo)
    return _triangular_mixedprec(TriMixedPrec, A, uplo, precisions)
end

Base.size(A::TriMixedPrec) = (A.n, A.n)

Base.@propagate_inbounds function Base.getindex(A::TriMixedPrec{T_Base}, i::Int, j::Int) where {T_Base}
    @boundscheck checkbounds(A, i, j)
    (A.uplo == 'L' ? i >= j : i <= j) || return zero(T_Base)
    A.Base !== nothing && return T_Base(A.Base[i, j] * T_Base(A.Base_scale))
    mid = size(A.A11, 1)
    i <= mid && j <= mid && return @inbounds A.A11[i, j]
    i > mid && j > mid && return @inbounds A.A22[i - mid, j - mid]
    x = A.uplo == 'L' ? A.OffDiag[i - mid, j] : A.OffDiag[i, j - mid]
    return T_Base(x * T_Base(A.OffDiag_scale))
end

"""
    TriMixedPrec(A::SymmMixedPrec{T_Base})

Dynamically converts an existing `SymmMixedPrec` matrix structure into a `TriMixedPrec` format.
"""
function TriMixedPrec(A::SymmMixedPrec{T_Base}) where {T_Base}
    A.Base !== nothing &&
        return TriMixedPrec{T_Base}(nothing, nothing, nothing, 1f0, A.Base_scale, A.Base, A.uplo, A.n)
    return TriMixedPrec{T_Base}(TriMixedPrec(A.A11), TriMixedPrec(A.A22), A.OffDiag,
                                A.OffDiag_scale, 1f0, nothing, A.uplo, A.n)
end

"""
    reconstruct_matrix(A::TriMixedPrec{T_Base}) -> T_Base matrix

The triangular matrix `A` holds, as one dense `T_Base` matrix on `A`'s device: every block times its scale, the
stored triangle (`A.uplo`) filled and the other triangle zero. (vicki-clean, from live, item 8; `T_Base` as fix E.)
"""
function reconstruct_matrix(A::TriMixedPrec{T_Base}) where {T_Base}
    B = A.Base !== nothing ? A.Base : A.OffDiag
    C = _reconstruct!(similar(B, T_Base, A.n, A.n), A)
    return A.uplo == 'L' ? tril!(C) : triu!(C)
end

function _reconstruct!(C::AbstractMatrix, A::TriMixedPrec{T_Base}) where {T_Base}
    if A.Base !== nothing
        C .= T_Base.(A.Base .* T_Base(A.Base_scale))
        return C
    end
    mid, n = size(A.A11, 1), A.n
    @inbounds _reconstruct!(view(C, 1:mid, 1:mid), A.A11)
    @inbounds _reconstruct!(view(C, mid+1:n, mid+1:n), A.A22)
    offdiag = A.uplo == 'L' ? view(C, mid+1:n, 1:mid) : view(C, 1:mid, mid+1:n)
    offdiag .= T_Base.(A.OffDiag .* T_Base(A.OffDiag_scale))
    return C
end

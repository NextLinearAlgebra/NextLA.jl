"""
    SymmMixedPrec{T_Base} <: AbstractMixedPrec{T_Base}

A hierarchical, recursive mixed-precision data structure that maps to symmetric matrices.
Only one triangle (specified by `uplo` as 'U' or 'L') is explicitly stored. It recursively 
partitions the symmetric matrix into two symmetric diagonal sub-blocks (`A11`, `A22`) and 
one corresponding off-diagonal block (`OffDiag`).
"""
mutable struct SymmMixedPrec{T_Base<:AbstractFloat} <: AbstractMixedPrec{T_Base}
    A11::Union{SymmMixedPrec{T_Base}, Nothing}
    A22::Union{SymmMixedPrec{T_Base}, Nothing}
    OffDiag::Union{AbstractMatrix{<:AbstractFloat}, Nothing}
    OffDiag_scale::Float32
    Base_scale::Float32
    Base::Union{AbstractMatrix{T_Base}, Nothing}
    uplo::Char
    n::Int
end

"""
    SymmMixedPrec(A::AbstractMatrix, uplo::Char; precisions::Vector{DataType})

Builds the recursive block form of the symmetric matrix `A` from its `uplo` triangle (`'L'` or `'U'`).
`precisions[1]` is the type of the top off-diagonal block,
`precisions[2]` the next level's, and so on; the leaves (the diagonal blocks of the last level) are stored in
`precisions[end]`. An `n` that is a power of 2 is halved; otherwise the split is at the largest power of 2 below `n`.

A block whose largest magnitude exceeds the largest value of its type is stored divided by a `Float32` scale
(`Base_scale` / `OffDiag_scale`), so that block holds value / scale; the scale of the other blocks is 1. The scale
of an off-diagonal block grows when an update or a solve goes past the largest value of its type. The scale of a leaf
is chosen once, here.
`precisions` may hold `Float8_E5M2`, `BFloat16`, `Float16`, `Float32` and `Float64`. Any other type, leaves that are
not `Float32` or `Float64`, or NaN or Inf in the stored part throw an `ArgumentError`.

The input is copied; it is not changed.
"""
function SymmMixedPrec(
    A::AbstractMatrix,
    uplo::Char;
    precisions::Vector{DataType}
)
    _check_mixedprec_args(A, precisions)
    uplo = uppercase(uplo)
    LinearAlgebra.BLAS.chkuplo(uplo)
    return _triangular_mixedprec(SymmMixedPrec, A, uplo, precisions)
end

Base.size(A::SymmMixedPrec) = (A.n, A.n)

Base.transpose(A::SymmMixedPrec) = A

Base.@propagate_inbounds function Base.getindex(A::SymmMixedPrec{T_Base}, i::Int, j::Int) where {T_Base}
    @boundscheck checkbounds(A, i, j)
    if A.Base !== nothing
        (A.uplo == 'L' ? i >= j : i <= j) || ((i, j) = (j, i))
        return T_Base(A.Base[i, j] * T_Base(A.Base_scale))
    end
    mid = size(A.A11, 1)
    i <= mid && j <= mid && return @inbounds A.A11[i, j]
    i > mid && j > mid && return @inbounds A.A22[i - mid, j - mid]
    r, c = i > mid ? (i - mid, j) : (j - mid, i)
    x = A.uplo == 'L' ? A.OffDiag[r, c] : A.OffDiag[c, r]
    return T_Base(x * T_Base(A.OffDiag_scale))
end

"""
    reconstruct_matrix(A::SymmMixedPrec{T_Base})

The symmetric matrix `A` holds, as one dense `T_Base` matrix on `A`'s device, both triangles filled: every block
times its scale.
"""
function reconstruct_matrix(A::SymmMixedPrec{T_Base}) where {T_Base}
    B = A.Base !== nothing ? A.Base : A.OffDiag
    C = _reconstruct!(similar(B, T_Base, A.n, A.n), A)
    return copytri!(C, A.uplo)
end

function _reconstruct!(C::AbstractMatrix, A::SymmMixedPrec{T_Base}) where {T_Base}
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

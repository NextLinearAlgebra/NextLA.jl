@inline _is_block_precision(T) = T in (Float16, BFloat16, Float32, Float64) || nameof(T) === :Float8_E5M2

function _check_mixedprec_args(A::AbstractMatrix, precisions::Vector{DataType})
    isempty(A) && throw(ArgumentError("input matrix must not be empty"))
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("input matrix must be square"))
    isempty(precisions) &&
        throw(ArgumentError("precisions must not be empty"))
    all(_is_block_precision, precisions) ||
        throw(ArgumentError("precisions must be Float8_E5M2, BFloat16, Float16, Float32 or Float64"))
    floatmax(precisions[end]) >= floatmax(Float32) ||
        throw(ArgumentError("the leaf precision, precisions[end], must be Float32 or Float64"))
    return nothing
end

function _quantize_mixedprec_block(B::AbstractMatrix, ::Type{T}) where {T<:AbstractFloat}
    blockamax = maximum(x -> abs(float(x)), B)
    isfinite(blockamax) || throw(ArgumentError("input matrix must be finite"))
    return _quantize_with_amax(B, T, blockamax)
end

# The same, writing into dest (a matrix of the narrow type, B's size) instead of a new array.
function _quantize_with_amax!(dest::AbstractMatrix{T}, B::AbstractMatrix, blockamax) where {T<:AbstractFloat}
    limit = convert(typeof(blockamax), floatmax(T))
    blockamax > limit || (dest .= B; return (dest, 1f0))
    scale = Float32(blockamax / limit)
    scale * limit < blockamax && (scale = nextfloat(scale))
    isfinite(scale) ||
        throw(ArgumentError("A block of the input matrix has values too large for $T storage with a Float32 scale"))
    dest .= B ./ convert(typeof(blockamax), scale)
    return (dest, scale)
end

# The rest of _quantize_mixedprec_block, for a caller that already has the block's finite max |x|.
function _quantize_with_amax(B::AbstractMatrix, ::Type{T}, blockamax) where {T<:AbstractFloat}
    limit = convert(typeof(blockamax), floatmax(T))
    blockamax > limit || return (T.(B), 1f0)
    scale = Float32(blockamax / limit)
    scale * limit < blockamax && (scale = nextfloat(scale))
    isfinite(scale) ||
        throw(ArgumentError("A block of the input matrix has values too large for $T storage with a Float32 scale"))
    return (T.(B ./ convert(typeof(blockamax), scale)), scale)
end

function _requantize_mixedprec_offdiag_block!(block::AbstractMatrix{T}, W::AbstractMatrix{R}, scale::Float32) where {T<:AbstractFloat, R<:AbstractFloat}
    blockamax = maximum(abs, W)
    limit = R(floatmax(T))
    (isfinite(blockamax) && blockamax > limit) || (block .= W; return scale)
    growth = Float64(blockamax) / limit
    newscale = Float32(scale * growth)
    newscale < scale * growth && (newscale = nextfloat(newscale))
    isfinite(newscale) ||
        throw(ArgumentError("an update or solve took an off-diagonal block past what $T storage with a Float32 scale can hold"))
    block .= W ./ R(Float64(newscale) / scale)
    return newscale
end

function _update_mixedprec_offdiag_block!(update!, block::AbstractMatrix{T}, scale::Float32) where {T<:AbstractFloat}
    floatmax(T) < floatmax(Float32) || (update!(block); return scale)
    P = _scratch(block, Float32, size(block), :offdiag_update)
    P .= block
    update!(P)
    return _requantize_mixedprec_offdiag_block!(block, P, scale)
end

# A Float16 block whose operands are Float16 too is updated in place: gemmEx sums in Float32 and rounds once on
# store, as the Float32 copy would, without the copy and its range pass (measured 2026-11-29: recgemm! with
# Float16 operands 1.12-1.30x, identical error). A Float16 backup lets an update that reached floatmax(Float16)
# (an Inf, or a value that rounded to floatmax and would have raised the scale) be undone and redone through
# the Float32 copy, which raises the scale, so the scales are exactly as before. Other operand types keep the
# copy: cuBLAS takes no wider operand into a Float16 output without rounding it first. A backend whose Float16
# x Float16 product into a Float16 array does not sum in Float32 keeps the copy too (_inplace_half_ok).
function _update_offdiag!(update!, block::AbstractMatrix, scale::Float32, X, Y)
    (eltype(block) == Float16 && eltype(X) == Float16 && eltype(Y) == Float16 && _inplace_half_ok(block)) ||
        return _update_mixedprec_offdiag_block!(update!, block, scale)
    backup = _scratch(block, Float16, size(block), :offdiag_backup)
    backup .= block
    update!(block)
    m = maximum(x -> abs(Float32(x)), block)
    (isfinite(m) && m < floatmax(Float16)) && return scale
    block .= backup
    return _update_mixedprec_offdiag_block!(update!, block, scale)
end

# Whether the top-level off-diagonal blocks are stored narrower than Float32 (a leaf never is). Where they are,
# that storage sets the error, and the mixed LU and recgemm! let their Float32 GEMMs use TF32 (_with_tf32).
# (A is a FullMixedPrec, defined after this file, so the argument is not annotated.)
_top_narrow(A) = A.Base === nothing && (sizeof(real(eltype(A.A21))) < 4 || sizeof(real(eltype(A.A12))) < 4)

function _solve_mixedprec_offdiag_block!(solve!, block::AbstractMatrix{T}, scale::Float32, ::Type{T_Base}) where {T<:AbstractFloat, T_Base<:AbstractFloat}
    T == T_Base && (solve!(block); return scale)
    W = _scratch(block, T_Base, size(block), :offdiag_solve)
    W .= block
    solve!(W)
    return _requantize_mixedprec_offdiag_block!(block, W, scale)
end

@inline _in_stored_triangle(lo::Bool, i, j) = lo ? i >= j : i <= j

# The stored triangle of A (lower when lo) in T with zeros in the other half, and its Float32 scale: what
# _quantize_mixedprec_block(tril!(copy(A)), T) gives, in one masked max pass and one masked convert pass over A and
# one allocation, instead of a copy, a tril!, a max pass and a convert (two n x n allocations). The other half of A
# is never read into the result or the scale, so it may hold anything. Both passes are broadcasts, so they run where
# A is, and a view of a GPU array needs no copy first.
function _quantize_triangle_block(A::AbstractMatrix, lo::Bool, ::Type{T}) where {T<:AbstractFloat}
    r, c = axes(A, 1), axes(A, 2)
    blockamax = maximum(Broadcast.instantiate(Broadcast.broadcasted(
        (x, i, j) -> _in_stored_triangle(lo, i, j) ? abs(float(x)) : zero(float(x)), A, r, c')))
    isfinite(blockamax) || throw(ArgumentError("input matrix must be finite"))
    limit = convert(typeof(blockamax), floatmax(T))
    dest = similar(A, T, size(A))
    if !(blockamax > limit)
        dest .= ifelse.(_in_stored_triangle.(lo, r, c'), A, zero(T))
        return (dest, 1f0)
    end
    scale = Float32(blockamax / limit)
    scale * limit < blockamax && (scale = nextfloat(scale))
    isfinite(scale) ||
        throw(ArgumentError("A block of the input matrix has values too large for $T storage with a Float32 scale"))
    s = convert(typeof(blockamax), scale)
    dest .= ifelse.(_in_stored_triangle.(lo, r, c'), A ./ s, zero(T))
    return (dest, scale)
end

function _triangular_mixedprec(::Type{C}, A::AbstractMatrix, uplo::Char, precisions::AbstractVector{DataType}) where {C}
    n = size(A, 1)
    T_Base = precisions[end]
    if length(precisions) == 1 || n == 1
        # Masked broadcasts, not tril(A): from Julia 1.11 tril of a view goes through
        # copytrito! to LAPACK.lacpy!, a CPU call that fails for a view of a GPU array.
        # tiledtrimixedprec.jl and adaptive.jl take tril!(copy(A)) for the same reason.
        base, base_scale = _quantize_triangle_block(A, uplo == 'L', T_Base)
        return C{T_Base}(nothing, nothing, nothing, 1f0, base_scale, base, uplo, n)
    end
    mid = _rec_split(n)
    remaining_precisions = @view precisions[2:end]
    A11 = _triangular_mixedprec(C, view(A, 1:mid, 1:mid), uplo, remaining_precisions)
    A22 = _triangular_mixedprec(C, view(A, mid+1:n, mid+1:n), uplo, remaining_precisions)
    offdiag_view = uplo == 'L' ? view(A, mid+1:n, 1:mid) : view(A, 1:mid, mid+1:n)
    OffDiag, OffDiag_scale = _quantize_mixedprec_block(offdiag_view, precisions[1])
    return C{T_Base}(A11, A22, OffDiag, OffDiag_scale, 1f0, nothing, uplo, n)
end

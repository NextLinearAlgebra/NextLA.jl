_is_block_precision(T) = T in (Float16, Float32, Float64) || nameof(T) in (:BFloat16, :Float8_E5M2)

function _check_mixedprec_args(A::AbstractMatrix, precisions::Vector{DataType})
    isempty(A) && throw(ArgumentError("input matrix must not be empty"))
    checksquare(A)
    isempty(precisions) &&
        throw(ArgumentError("precisions must not be empty"))
    all(_is_block_precision, precisions) ||
        throw(ArgumentError("precisions must be Float8_E5M2, BFloat16, Float16, Float32 or Float64"))
    precisions[end] in (Float32, Float64) ||
        throw(ArgumentError("the leaf type, precisions[end], must be Float32 or Float64"))
    return nothing
end

function _quantize_mixedprec_block(B::AbstractMatrix, ::Type{T}) where {T<:AbstractFloat}
    blockamax = maximum(x -> abs(float(x)), B)
    isfinite(blockamax) || throw(ArgumentError("input matrix must be finite"))
    limit = convert(typeof(blockamax), floatmax(T))
    blockamax > limit || return (T.(B), 1f0)
    scale = Float32(blockamax / limit)
    scale * limit < blockamax && (scale = nextfloat(scale))
    isfinite(scale) ||
        throw(ArgumentError("A block of the input matrix has values too large for $T storage with a Float32 scale"))
    return (T.(B ./ convert(typeof(blockamax), scale)), scale)
end

function _update_offdiag!(update!, block::AbstractMatrix{T}, scale::Float32) where {T<:AbstractFloat}
    floatmax(T) < floatmax(Float32) || (update!(block); return scale)
    backup = copy(block)
    update!(block)
    maximum(x -> abs(Float32(x)), block) < Float32(floatmax(T)) && return scale
    W = Float32.(backup)
    update!(W)
    all(isfinite, W) || (block .= W; return scale)
    stored, growth = _quantize_mixedprec_block(W, T)
    isfinite(scale * growth) ||
        throw(ArgumentError("the update needs a scale past floatmax(Float32) for its $T block"))
    block .= stored
    return scale * growth
end

function _triangular_mixedprec(::Type{C}, A::AbstractMatrix, uplo::Char, precisions::AbstractVector{DataType}) where {C}
    n = size(A, 1)
    T_Base = precisions[end]
    if length(precisions) == 1 || n == 1
        leaf = copy(view(A, :, :))
        uplo == 'L' ? tril!(leaf) : triu!(leaf)
        base, base_scale = _quantize_mixedprec_block(leaf, T_Base)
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

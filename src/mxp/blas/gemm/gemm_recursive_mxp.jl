function _gemm_recursive_mxp_check(A, B, C::FullMixedPrec)
    n = size(C, 1)
    size(A, 1) == n && size(B, 2) == n && size(A, 2) == size(B, 1) ||
        throw(DimensionMismatch("A must be $n×k and B k×$n, for C $n×$n; got A $(size(A, 1))×$(size(A, 2)) and B $(size(B, 1))×$(size(B, 2))"))
    backend = get_backend(C.Base !== nothing ? C.Base : C.A21)
    get_backend(A) == backend && get_backend(B) == backend ||
        throw(ArgumentError("gemm_recursive_mxp!: A, B and C must be on one backend; got $(get_backend(A)), $(get_backend(B)) and $backend"))
    return nothing
end

_gemm_recursive_mxp_strided(X) = applicable(strides, X) && try strides(X); true catch e; e isa Union{MethodError, ArgumentError} || rethrow(); false end
_gemm_recursive_mxp_dense(X::AbstractMatrix) = _gemm_recursive_mxp_strided(X) ? X : (allocate(get_backend(X), eltype(X), size(X)) .= X)

"""
    gemm_recursive_mxp!(alpha, A, B, beta, C::FullMixedPrec; parallel = size(C, 1) > 512)

`C = alpha * A * B + beta * C` in place on the recursive block form of the square matrix `C` (`A` is n×p, `B` is
p×n). Each block of `C` takes its products from the matching blocks of `A` and `B`; a block's scale
divides `alpha`. Operands of another type than the block are converted to the block's type for each
product; updates into `Float16` blocks sum in `Float16`. With `parallel`, the four quadrants run as `@async`
tasks. An `A` or `B` without strides (`Diagonal`, `Symmetric`, ...) is first copied to a dense matrix. Sizes that do not
fit throw a `DimensionMismatch`. `A`, `B` and `C` must be on one NVIDIA or AMD GPU. Returns `C`.
"""
function gemm_recursive_mxp!(alpha, A::AbstractMatrix, B::AbstractMatrix, beta, C::FullMixedPrec; parallel::Bool=(size(C, 1) > 512))
    _gemm_recursive_mxp_check(A, B, C)
    A, B = _gemm_recursive_mxp_dense(A), _gemm_recursive_mxp_dense(B)
    if C.Base !== nothing
        _gemm_dispatch!(alpha / C.Base_scale, A, B, beta, C.Base)
        return C
    end

    n = size(C, 1)
    mid = size(C.A11, 1)

    A1, A2 = view(A, 1:mid, :), view(A, mid+1:n, :)
    B1, B2 = view(B, :, 1:mid), view(B, :, mid+1:n)

    a12, a21 = alpha / C.A12_scale, alpha / C.A21_scale
    update12() = C.A12_scale = _update_offdiag!(P -> _gemm_dispatch!(a12, A1, B2, beta, P), C.A12, C.A12_scale)
    update21() = C.A21_scale = _update_offdiag!(P -> _gemm_dispatch!(a21, A2, B1, beta, P), C.A21, C.A21_scale)

    if parallel
        @sync begin
            @async gemm_recursive_mxp!(alpha, A1, B1, beta, C.A11; parallel=false)
            @async update12()
            @async update21()
            @async gemm_recursive_mxp!(alpha, A2, B2, beta, C.A22; parallel=false)
        end
    else
        # Sequential updates
        gemm_recursive_mxp!(alpha, A1, B1, beta, C.A11; parallel=false)
        update12()
        update21()
        gemm_recursive_mxp!(alpha, A2, B2, beta, C.A22; parallel=false)
    end
    return C
end

gemm_recursive_mxp!(alpha, A::AbstractMatrix, B::AbstractMatrix, beta, C::TransposedMixedPrec; parallel::Bool=false) =
    throw(ArgumentError("gemm_recursive_mxp!: C must be the container itself, not its transpose; for Cᵀ use " *
                        "gemm_recursive_mxp!(alpha, copy(transpose(B)), copy(transpose(A)), beta, C)"))

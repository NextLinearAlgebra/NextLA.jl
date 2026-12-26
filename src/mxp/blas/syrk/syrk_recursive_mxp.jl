"""
    _syrk_recursive_mxp!(alpha::Number, A::AbstractMatrix, beta::Number, C::SymmMixedPrec; parallel::Bool)

Internal implementation for nested recursive symmetric rank-k updates specifically for the `SymmMixedPrec` block structure.
Recursively divides matrices into sub-blocks and applies updates in-place, falling back to standard hardware routines using the dispatch helper at the base case.
"""
function _syrk_recursive_mxp!(
    alpha::Number, A::AbstractMatrix, beta::Number,
    C::SymmMixedPrec;
    parallel::Bool
)
    if C.Base !== nothing
        C.Base_scale == 1 || (A = A ./ sqrt(C.Base_scale))
        syrk_recursive!(alpha, A, beta, C.Base, 4096; uplo=C.uplo)
        return
    end

    n1 = size(C.A11, 1)
    A1 = @view A[1:n1, :]
    A2 = @view A[n1+1:end, :]

    X, Y = C.uplo == 'L' ? (A2, A1) : (A1, A2)
    a = alpha / C.OffDiag_scale
    C.OffDiag_scale = _update_offdiag!(P -> _syrk_dispatch!(:GEMM, a, X, Y, beta, P), C.OffDiag, C.OffDiag_scale)

    if parallel
        @sync begin
            @async _syrk_recursive_mxp!(
                alpha, A1, beta, C.A11; parallel=false
            )
            @async _syrk_recursive_mxp!(
                alpha, A2, beta, C.A22; parallel=false
            )
        end
    else
        _syrk_recursive_mxp!(alpha, A1, beta, C.A11; parallel=false)
        _syrk_recursive_mxp!(alpha, A2, beta, C.A22; parallel=false)
    end
end

"""
    syrk_recursive_mxp!(alpha::Number, A::AbstractMatrix, beta::Number, C::SymmMixedPrec)

`C = alpha * A * A' + beta * C` on the `C.uplo` triangle of the recursive block form.
The scale of an off-diagonal block divides `alpha`; a leaf with a scale takes `A` divided by the scale's square
root, so that `A * A'` stays in range. An update into a `Float16` block sums in `Float32` (a `Float32` copy of
the block, then rounded back); a `Float64` leaf updated by narrower rows is computed in `Float64`. The two
halves run as `@async` tasks when the first has more than 4096 rows. `A` and `C` must be on an NVIDIA GPU. Returns `C`.
"""
function syrk_recursive_mxp!(
    alpha::Number, A::AbstractMatrix, beta::Number,
    C::SymmMixedPrec
)
    size(A, 1) == size(C, 1) || throw(DimensionMismatch("A must have $(size(C, 1)) rows, like C"))

    should_parallelize =
        C.Base === nothing &&
        size(C.A11, 1) > PARALLEL_THRESHOLD

    _syrk_recursive_mxp!(
        alpha, A, beta, C;
        parallel=should_parallelize
    )
    return C
end


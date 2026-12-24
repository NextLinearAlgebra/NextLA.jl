"""
    potrf_recursive_mxp!(A::SymmMixedPrec, block_size::Integer = 4096)

Cholesky factorization in place on the recursive block form: `A = L * L'` for `A.uplo == 'L'`, `A = U' * U` for `'U'`. At
each level: the top-left block is factored recursively, the off-diagonal block is solved against it
(`trxm_recursive_mxp!`), and the bottom-right block is updated with `syrk_recursive_mxp!` and factored recursively. A leaf
is factored by cuSOLVER `potrf`, with leaf size `block_size` inside the dense
recursion. A scaled leaf is divided by `sqrt(scale)` after factoring so that it again holds L / scale.
Throws `PosDefException` at the failing row of the whole matrix if `A` is not positive definite. Returns `A`.
"""
function potrf_recursive_mxp!(A::SymmMixedPrec, block_size::Integer=4096)
    if A.Base !== nothing
        potrf_recursive!(A.Base, block_size; uplo=A.uplo)
        A.Base_scale == 1 || (A.Base ./= sqrt(A.Base_scale))
        return A
    end

    potrf_recursive_mxp!(A.A11, block_size)

    side = A.uplo == 'L' ? 'R' : 'L'
    A.OffDiag_scale = _update_offdiag!(A.OffDiag, A.OffDiag_scale) do W
        trxm_recursive_mxp!(side, A.uplo, 'T', 'N', 1.0, 'S', TriMixedPrec(A.A11), W)
    end

    # syrk_recursive_mxp!(-1.0, A.OffDiag, 1.0, A.A22)
    X = A.uplo == 'L' ? A.OffDiag : copy(transpose(A.OffDiag))
    syrk_recursive_mxp!(-(Float64(A.OffDiag_scale)^2), X, 1.0, A.A22)

    try
        potrf_recursive_mxp!(A.A22, block_size)
    catch e
        e isa LinearAlgebra.PosDefException && throw(LinearAlgebra.PosDefException(e.info + size(A.A11, 1)))
        rethrow()
    end
    return A
end

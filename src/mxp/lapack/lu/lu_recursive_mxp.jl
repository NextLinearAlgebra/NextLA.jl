lu_recursive_mxp!(::TransposedMixedPrec, block_size::Integer=2048) =
    throw(ArgumentError("lu_recursive_mxp! factors a FullMixedPrec, not its transpose; build the container " *
                        "from the transposed matrix, or factor A and solve with trans = 'T'"))

"""
    lu_recursive_mxp!(A::FullMixedPrec, block_size::Int = 2048)

LU factorization without pivoting, `A = L * U`, in place on the recursive block form.
At each level: the top-left block is factored recursively, `A12` and `A21` are solved against it,
and `A22 -= A21 * A12` (`gemm_recursive_mxp!`, using both blocks' scales) is factored recursively. A leaf is factored by
`lu_recursive!` with `block_size`, without pivoting, so `A` must be on an NVIDIA GPU and must not need pivoting
(e.g. diagonally dominant); a zero pivot throws `ZeroPivotException`. A scaled leaf has its L part divided by the
scale after factoring. Updates
into `Float16` blocks sum in `Float16`. Returns `A`.
"""
function lu_recursive_mxp!(A::FullMixedPrec{T_Base}, block_size::Int=2048) where {T_Base}
    if A.Base !== nothing
        lu_recursive!(A.Base, block_size)
        if A.Base_scale != 1
            B = A.Base
            B .= ifelse.(axes(B, 1) .> axes(B, 2)', B ./ A.Base_scale, B)
        end
        return A
    end

    lu_recursive_mxp!(A.A11, block_size)

    A.A12_scale = _update_offdiag!(W -> trxm_recursive_mxp!('L', 'L', 'N', 'U', 1.0f0, 'S', A.A11, W), A.A12, A.A12_scale)
    A.A21_scale = _update_offdiag!(W -> trxm_recursive_mxp!('R', 'U', 'N', 'N', 1.0f0, 'S', A.A11, W), A.A21, A.A21_scale)

    gemm_recursive_mxp!(-Float64(A.A21_scale) * A.A12_scale, A.A21, A.A12, 1.0f0, A.A22)

    try
        lu_recursive_mxp!(A.A22, block_size)
    catch e
        e isa LinearAlgebra.ZeroPivotException && throw(LinearAlgebra.ZeroPivotException(e.info + size(A.A11, 1)))
        rethrow()
    end
    return A
end

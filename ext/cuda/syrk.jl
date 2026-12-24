# ==============================================================================
# --- SYRK (Symmetric Rank-k Update) ---
# ==============================================================================

NextLA.syrk!(uplo::Char, trans::Char, alpha, A::StridedCuVecOrMat{T}, beta, C::StridedCuMatrix{T}) where T =
    _with_contig(Cc -> CUBLAS.syrk!(uplo, trans, alpha, _contig(A), beta, Cc), C)

"""
    _syrk_dispatch!(op::Symbol, alpha::Number, A::CUDA.StridedCuArray, B::CUDA.StridedCuArray, beta::Number, C::CUDA.StridedCuArray)

Handles type-conversion and hardware routing for symmetric rank-k updates and general matrix multiplications.
"""
function NextLA._syrk_dispatch!(
    op::Symbol,
    alpha::Number,
    A::CUDA.StridedCuArray,
    B::CUDA.StridedCuArray,
    beta::Number,
    C::CUDA.StridedCuArray,
    uplo::Char='L'
)
    TC = eltype(C)
    TA = eltype(A)

    if op === :SYRK
        if TA == TC && TC in (Float32, Float64)
            NextLA.syrk!(uplo, 'N', TC(alpha), A, TC(beta), C)

        else
            compute_type = promote_type(Float32, TA, TC)
            A_temp = TA == compute_type ? A : compute_type.(A)
            C_temp = TC == compute_type ? C : compute_type.(C)

            NextLA.syrk!(
                uplo, 'N', compute_type(alpha), A_temp,
                compute_type(beta), C_temp
            )

            if C !== C_temp
                copyto!(C, C_temp)
            end
        end

    elseif op === :GEMM
        TB = eltype(B)

        if TA == TB == TC && TC in (Float32, Float64)
            NextLA.gemm!('N', 'T', TC(alpha), A, B, TC(beta), C)

        elseif TA == Float16 && TB == Float16 &&
               TC in (Float16, Float32)
            C_temp = TC == Float16 ? Float32.(C) : C
            NextLA.gemmEx!(
                'N', 'T', Float32(alpha), A, B,
                Float32(beta), C_temp
            )
            if C !== C_temp
                copyto!(C, C_temp)
            end

        else
            compute_type = promote_type(Float32, TA, TB, TC)
            A_temp = TA == compute_type ? A : compute_type.(A)
            B_temp = TB == compute_type ? B : compute_type.(B)
            C_temp = TC == compute_type ? C : compute_type.(C)

            NextLA.gemm!(
                'N', 'T', compute_type(alpha), A_temp, B_temp,
                compute_type(beta), C_temp
            )

            if C !== C_temp
                copyto!(C, C_temp)
            end
        end
    end
end


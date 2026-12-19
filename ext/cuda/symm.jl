# Symmetric matrix-matrix multiply on CUDA.
#
# The four BLAS element types go to cuBLAS's xSYMM. Anything else (Float16,
# mixed types) takes NextLA's generic path: a recursive split into cuBLAS GEMMs,
# with a symmetric pack at the leaves (src/psymm.jl).
#
# psymm! reaches this method at its leaves, so on CUDA the recursive driver is
# GEMM off the diagonal and cuBLAS SYMM on it.

function NextLA.symm!(side::Char,
                      uplo::Char,
                      alpha,
                      A::CUDA.StridedCuMatrix{T},
                      B::CUDA.StridedCuMatrix{T},
                      beta,
                      C::CUDA.StridedCuMatrix{T}) where {T<:Union{Float32,Float64,ComplexF32,ComplexF64}}
    m, n, _ = NextLA._symm_dims(side, uplo, A, B, C)
    (m == 0 || n == 0) && return C
    return CUBLAS.symm!(side, uplo, T(alpha), A, B, T(beta), C)
end

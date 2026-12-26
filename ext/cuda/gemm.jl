# ==============================================================================
# --- GEMM (General Matrix Multiply) ---
# ==============================================================================

NextLA.gemm!(transA::Char, transB::Char, alpha, A::StridedCuVecOrMat{T}, B::StridedCuVecOrMat{T}, beta, C::StridedCuVecOrMat{T}) where T =
    _with_contig(Cc -> CUBLAS.gemm!(transA, transB, alpha, _contig(A), _contig(B), beta, Cc), C)

# ==============================================================================
# --- GEMM EX (Mixed-Precision General Matrix Multiply) ---
# ==============================================================================

NextLA.gemmEx!(transA::Char, transB::Char, alpha, A::StridedCuVecOrMat, B::StridedCuVecOrMat, beta, C::StridedCuVecOrMat) =
    _with_contig(Cc -> CUBLAS.gemmEx!(transA, transB, alpha, _contig(A), _contig(B), beta, Cc), C)


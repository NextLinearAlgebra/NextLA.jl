# ==============================================================================
# --- TRSM (Triangular Solve) ---
# ==============================================================================

NextLA.trsm!(side::Char, uplo::Char, transa::Char, diag::Char, alpha, A::StridedCuMatrix{T}, B::StridedCuMatrix{T}) where T =
    _with_contig(Bc -> CUBLAS.trsm!(side, uplo, transa, diag, alpha, _contig(A), Bc), B)

# ==============================================================================
# --- TRMM (Triangular Multiply) ---
# ==============================================================================

NextLA.trmm!(side::Char, uplo::Char, transa::Char, diag::Char, alpha, A::StridedCuMatrix{T}, B::StridedCuMatrix{T}, C::StridedCuMatrix{T}) where T =
    _with_contig(Cc -> CUBLAS.trmm!(side, uplo, transa, diag, alpha, _contig(A), B === C ? Cc : _contig(B), Cc), C)


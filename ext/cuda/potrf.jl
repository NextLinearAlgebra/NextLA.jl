# ==============================================================================
# --- POTRF (Cholesky Factorization) ---
# ==============================================================================

function NextLA.potrf!(uplo::Char, A::StridedCuMatrix)
    Ac = _contig(A)
    _, info = CUSOLVER.potrf!(uplo, Ac)
    Ac === A || (A .= Ac)
    return A, info
end

# CUDA (cuBLAS) pieces of NextLA's recursive triangular solve and multiply (unified_rectrxm!).

# CUDA methods for the recursion in src/dense/blas/trsm/rectrxm.jl. unified_rectrxm! itself is not
# overridden here: on CUDA, as on every backend, it recurses for every element type, Float32 and
# Float64 included, down to 256-row blocks (16 for the multiply), and only those blocks and the updates between them go
# to cuBLAS (the paper's design, as vicki-development's dispatch_trsm!/dispatch_trmm!). The
# whole-call cuBLAS method that was here (PR #22) is removed so the routine is the recursive
# algorithm on CUDA too (user, 2026-12-02). The same holds for the leaves of the mixed-precision TRSM.
# There, as in vicki-development's dispatch_trsm! and GEMM_SUB!,
# the leaf solve is cuBLAS trsm! and the update C -= X*Y is a cuBLAS GEMM (Sgemm/Dgemm through _cublas_gemm!,
# TF32 inside _with_tf32). cuBLAS has no Float16
# TRSM, so a Float16 leaf is solved in Float32 copies, and a Float16 update accumulates in Float32 (gemmEx!).
# Operands that are not plain strided device arrays keep the portable methods.
function NextLA._rec_solve_leaf!(side, uplo, A, B::CUDA.StridedCuMatrix{T}, unitdiag) where {T<:Union{Float16,Float32,Float64}}
    Am, tA = _untrans(A)
    Am isa CUDA.StridedCuMatrix || return NextLA._trxm_base!('S', side, uplo, A, B, unitdiag)
    if _rowstrided(Am) || _rowstrided(B)   # cuBLAS takes unit-stride columns only: copy, solve, copy back
        Bc = _contig(B)
        NextLA._rec_solve_leaf!(side, uplo, _retrans(_contig(Am), tA), Bc, unitdiag)
        Bc === B || (B .= Bc)
        return B
    end
    # The recursion flipped uplo when it wrapped A in a transpose; cuBLAS takes the stored triangle.
    upl = tA == 'N' ? uplo : (uplo == 'L' ? 'U' : 'L')
    diag = unitdiag ? 'U' : 'N'
    if T == Float16
        B32 = NextLA._widened(B, Float32, :leaf32_B)
        CUBLAS.trsm!(side, upl, tA == 'C' ? 'T' : tA, diag, 1f0, NextLA._widened(Am, Float32, :leaf32_A), B32)
        B .= Float16.(B32)
    else
        CUBLAS.trsm!(side, upl, tA, diag, one(T), Am, B)
    end
    return B
end

function NextLA._rec_solve_update!(C::CUDA.StridedCuMatrix{T}, X, Y) where {T<:Union{Float16,Float32,Float64}}
    Xm, tX = _untrans(X)
    Ym, tY = _untrans(Y)
    (Xm isa CUDA.StridedCuMatrix && Ym isa CUDA.StridedCuMatrix) || return NextLA.GEMM_SUB!(C, X, Y)
    T == Float16 ? NextLA.gemmEx!(tX, tY, -1f0, Xm, Ym, 1f0, C; compute_type=Float32) :
                   _cublas_gemm!(tX, tY, -one(T), Xm, Ym, one(T), C)   # as #7's GEMM_SUB! (user, 2026-12-03)
    return C
end

function NextLA._rec_mult_leaf!(side, uplo, A, B::CUDA.StridedCuMatrix{T}, unitdiag) where {T<:Union{Float16,Float32,Float64}}
    Am, tA = _untrans(A)
    Am isa CUDA.StridedCuMatrix || return NextLA._trxm_base!('M', side, uplo, A, B, unitdiag)
    if _rowstrided(Am) || _rowstrided(B)   # as the solve leaf: cuBLAS takes unit-stride columns only
        Bc = _contig(B)
        NextLA._rec_mult_leaf!(side, uplo, _retrans(_contig(Am), tA), Bc, unitdiag)
        Bc === B || (B .= Bc)
        return B
    end
    upl = tA == 'N' ? uplo : (uplo == 'L' ? 'U' : 'L')
    diag = unitdiag ? 'U' : 'N'
    if T == Float16
        B32 = NextLA._widened(B, Float32, :leaf32_B)
        CUBLAS.trmm!(side, upl, tA == 'C' ? 'T' : tA, diag, 1f0, NextLA._widened(Am, Float32, :leaf32_A), B32, B32)
        B .= Float16.(B32)
    else
        CUBLAS.trmm!(side, upl, tA, diag, one(T), Am, B, B)
    end
    return B
end

function NextLA._rec_mult_update!(X, Y, C::CUDA.StridedCuMatrix{T}) where {T<:Union{Float16,Float32,Float64}}
    Xm, tX = _untrans(X)
    Ym, tY = _untrans(Y)
    (Xm isa CUDA.StridedCuMatrix && Ym isa CUDA.StridedCuMatrix) || return NextLA.GEMM_ADD!(X, Y, C)
    T == Float16 ? NextLA.gemmEx!(tX, tY, 1f0, Xm, Ym, 1f0, C; compute_type=Float32) :
                   _cublas_gemm!(tX, tY, one(T), Xm, Ym, one(T), C)    # as #7's GEMM_ADD!
    return C
end

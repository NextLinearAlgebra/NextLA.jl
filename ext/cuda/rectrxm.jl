# CUBLAS fast path for unified_rectrxm!.
#
# src/dense/blas/trsm/rectrxm.jl solves and multiplies by recursing over NextLA's own
# KernelAbstractions TRSM/TRMM kernels. That is what makes the routine portable,
# and it stays the path for CPU, oneAPI and Metal. On CUDA the vendor library is
# much faster — measured on an RTX 2000 Ada, Float32, lower/left solve:
# 7.47 ms vs 2.92 ms at n=512, and 32.45 ms vs 5.10 ms at n=2048.
#
# The approach is from vicki-development, which routes the base case to
# CUBLAS/rocBLAS. That branch does it by replacing the generic method, which
# also removes the routine from every backend without a vendor BLAS. Here it is
# an added method instead: typed on StridedCuMatrix it is strictly more specific
# than the AbstractMatrix method in src/dense/blas/trsm/rectrxm.jl, so nothing is overwritten
# and the recursive path is untouched.
#
# The argument mapping is not one-to-one with the generic version:
#
#   - src/dense/blas/trsm/rectrxm.jl handles trans='T'/'C' by wrapping A in Transpose/Adjoint
#     and flipping uplo. CUBLAS takes transa itself, so the ORIGINAL uplo is
#     passed through unflipped.
#   - For a solve it scales B by alpha before recursing, and for a multiply it
#     scales after. CUBLAS takes alpha directly, so neither scaling is applied
#     here.
#
# Typed on the four element types cuBLAS trsm/trmm take -- Float32, Float64,
# ComplexF32 and ComplexF64 -- which are also the types the generic path in
# src/dense/blas/trsm/rectrxm.jl accepts, so what is supported does not depend on the
# backend. Float16 keeps the recursion, whose leaf solves, leaf multiplies and updates go to
# cuBLAS in Float32 (end of this file).

function NextLA.unified_rectrxm!(side::Char,
                                 uplo::Char,
                                 trans::Char,
                                 diag::Char,
                                 alpha::Number,
                                 func::Char,
                                 A::CUDA.StridedCuMatrix{T},
                                 B::CUDA.StridedCuMatrix{T}) where {T<:Union{Float32,Float64,ComplexF32,ComplexF64}}
    side, uplo, trans, diag, func = NextLA._trxm_flags(side, uplo, trans, diag, func)
    if _rowstrided(A) || _rowstrided(B)
        Bc = _contig(B)
        NextLA.unified_rectrxm!(side, uplo, trans, diag, alpha, func, _contig(A), Bc)
        Bc === B || (B .= Bc)
        return B
    end
    if func == 'S'
        CUBLAS.trsm!(side, uplo, trans, diag, T(alpha), A, B)
    elseif func == 'M'
        # CUBLAS trmm! writes into a separate output; passing B as both operand
        # and destination gives the in-place form the generic method provides.
        CUBLAS.trmm!(side, uplo, trans, diag, T(alpha), A, B, B)
    end
    return B
end

# Inside the recursion. unified_rectrxm! above sends whole Float32/Float64/complex solves to cuBLAS,
# but the recursion in src/dense/blas/trsm/rectrxm.jl still runs on CUDA for Float16 and for the
# leaves of the mixed-precision TRSM. There, as in vicki-development's dispatch_trsm! and GEMM_SUB!,
# the leaf solve is cuBLAS trsm! and the update C -= X*Y is a cuBLAS GEMM. cuBLAS has no Float16
# TRSM, so a Float16 leaf is solved in Float32 copies, and a Float16 update accumulates in Float32.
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
    W = T == Float16 ? Float32 : T
    NextLA.gemmEx!(tX, tY, -one(W), Xm, Ym, one(W), C; compute_type=W)
    return C
end

# The multiply recursion on CUDA: cuBLAS trmm! at a 256-wide leaf (vicki-development's
# dispatch_trmm!) and a cuBLAS GEMM for C += X*Y, Float16 again through Float32.
_cuda_leaf_ok(A, B) = _untrans(A)[1] isa CUDA.StridedCuMatrix && B isa CUDA.StridedCuMatrix{<:Union{Float16,Float32,Float64}}
NextLA._rec_mult_leafmax(A, B::CUDA.StridedCuMatrix) = _cuda_leaf_ok(A, B) ? 256 : 16

function NextLA._rec_mult_leaf!(side, uplo, A, B::CUDA.StridedCuMatrix{T}, unitdiag) where {T<:Union{Float16,Float32,Float64}}
    Am, tA = _untrans(A)
    Am isa CUDA.StridedCuMatrix || return NextLA._trxm_base!('M', side, uplo, A, B, unitdiag)
    if _rowstrided(Am) || _rowstrided(B)   # as the solve leaf: the portable multiply kernel would be wrong at 256 rows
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
    W = T == Float16 ? Float32 : T
    NextLA.gemmEx!(tX, tY, one(W), Xm, Ym, one(W), C; compute_type=W)
    return C
end

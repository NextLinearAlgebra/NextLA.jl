"""
    trxm_recursive_mxp!(side, uplo, trans, diag, alpha, func, A, B) -> B
    trxm_recursive_mxp!(side, uplo, trans, alpha, func, A, B) -> B

Triangular solve (TRSM) or multiply (TRMM) with a mixed-precision `A`, in place on `B`.

Arguments:
- side::Char: Specifies the side of the operation:
    - 'L': Left multiplication (A * B or inv(A) * B).
    - 'R': Right multiplication (B * A or B * inv(A)).
- uplo::Char: Specifies the triangular part of the matrix to reference:
    - 'U': Use the upper triangle.
    - 'L': Use the lower triangle.
- trans::Char: Specifies the transposition operation:
    - 'N': No transpose.
    - 'T': Transpose.
    - 'C': Same as 'T', since the containers are real.
- diag::Char: Specifies the diagonal:
    - 'N': Use the stored diagonal. The form without `diag` takes this one.
    - 'U': Take the diagonal as ones.
- alpha::Number: Scalar multiplier applied to the operation.
- func::Char: Specifies the function type:
    - 'S': Solve (TRSM, A * X = alpha * B or X * A = alpha * B).
    - 'M': Multiply (TRMM, Update B = alpha * A * B or alpha * B * A).
- A: The triangular matrix, a `TriMixedPrec`, `SymmMixedPrec` or `FullMixedPrec`; only its `uplo` triangle is used.
- B::AbstractMatrix: The matrix to multiply or solve for.

Returns:
- Updated matrix `B` after performing the specified operation.

Notes:
- `A` and `B` must be on an NVIDIA or AMD GPU.
- The flags can be lower case. A wrong flag throws an `ArgumentError`, a `B` that does not fit `A` a `DimensionMismatch`.
- `uplo` must be `A.uplo` for a `SymmMixedPrec` or `TriMixedPrec`. Pass `A` itself with `trans = 'T'`, not `transpose(A)`.
"""
function trxm_recursive_mxp!(
        side::Char, 
        uplo::Char, 
        trans::Char, 
        diag::Char,
        alpha::Number, 
        func::Char, 
        A::AbstractMixedPrec, 
        B::AbstractMatrix
    )
    side, uplo, trans, diag, func = uppercase(side), uppercase(uplo), uppercase(trans), uppercase(diag), uppercase(func)
    LinearAlgebra.LAPACK.chkside(side)
    LinearAlgebra.BLAS.chkuplo(uplo)
    LinearAlgebra.LAPACK.chktrans(trans)
    LinearAlgebra.LAPACK.chkdiag(diag)
    func in ('S', 'M') || throw(ArgumentError("func must be 'S' or 'M', got '$func'"))
    A isa FullMixedPrec || uplo == A.uplo ||
        throw(ArgumentError("uplo must be A.uplo, '$(A.uplo)', for a $(nameof(typeof(A))), got '$uplo'"))
    size(B, side == 'L' ? 1 : 2) == size(A, 1) ||
        throw(DimensionMismatch("B must have $(size(A, 1)) $(side == 'L' ? "rows" : "columns") for this A, got $(size(B, 1))×$(size(B, 2))"))
    threshold = 16
    if trans == 'T' || trans == 'C'
        A = TransposedMixedPrec(A) 
        uplo = (uplo == 'L') ? 'U' : 'L'
    end    

    if func == 'S'
        threshold = 256
        isone(alpha) || (B .= alpha .* B)
    end
    _trxm_recursive_mxp!(func, side, uplo, diag, A, B, threshold)
    if func == 'M'
        isone(alpha) || (B .= alpha .* B)
    end
    return B
end

trxm_recursive_mxp!(side::Char, uplo::Char, trans::Char, diag::Char, alpha::Number, func::Char,
                 A::TransposedMixedPrec, B::AbstractMatrix) =
    throw(ArgumentError("trxm_recursive_mxp!: pass the container itself, not its transpose, with trans flipped and uplo = A.uplo"))

function trxm_recursive_mxp!(
        side::Char, uplo::Char, trans::Char, alpha::Number, func::Char, A::AbstractMixedPrec, B::AbstractMatrix
    )
    return trxm_recursive_mxp!(side, uplo, trans, 'N', alpha, func, A, B)
end

"""
    _trxm_recursive_mxp!(func::Char, side::Char, uplo::Char, diag::Char, A, B, threshold::Int=256)

Recursive core function for mixed-precision triangular solve/multiply operations.
Recursively divides matrices into blocks, handling necessary scaling and element type
conversions between the precision hierarchies of `A` and `B`.
"""
function _trxm_recursive_mxp!(
    func::Char, side::Char, uplo::Char, diag::Char,
    A::AbstractMixedPrec{T_Base},
    B::AbstractMatrix,
    threshold::Int=256
) where {T_Base}
    if A.Base !== nothing
        A_block = A.Base
        A_scale = A.Base_scale
        T_work = promote_type(Float32, eltype(A_block), eltype(B))
        A_work = eltype(A_block) == T_work ? A_block : T_work.(A_block)
        B_work = eltype(B) == T_work ? B : T_work.(B)
        _trxm_recursive!(func, side, uplo, diag, A_work, B_work, threshold; A_scale=A_scale)
        if B_work !== B
            copyto!(B, B_work)
        end
        return B
    else
        mid = size(A.A11, 1)
        n = size(A, 1)

        if side == 'L'
            B1 = view(B, 1:mid,     :)
            B2 = view(B, mid+1:n,   :)
        else
            B1 = view(B, :,         1:mid)
            B2 = view(B, :,         mid+1:n)
        end

        if hasproperty(A, :A21)
            OffDiag_block = (uplo == 'L') ? A.A21 : A.A12
        else
            OffDiag_block = A.OffDiag
        end

        if (side == 'L' && uplo == 'L' && func == 'S') || 
        (side == 'R' && uplo == 'U' && func == 'S') || 
        (side == 'L' && uplo == 'U' && func == 'M') || 
        (side == 'R' && uplo == 'L' && func == 'M')

            _trxm_recursive_mxp!(func, side, uplo, diag, A.A11, B1, threshold)

            A_type = eltype(OffDiag_block)
            if hasproperty(A, :A21_scale)
                A_scale = (uplo == 'L') ? A.A21_scale : A.A12_scale
            else
                A_scale = A.OffDiag_scale
            end
            B_type = eltype(B) 

            if A_type != B_type
                B_source = func == 'S' ? B1 : B2
                if A_type == Float16
                    B_operand, B_scale = quantize(B_source)
                    A_scale *= B_scale
                else
                    B_operand = A_type.(B_source)
                end
                if side == 'L' && func == 'S'
                    if A_type == Float16
                        if B_type !== Float64
                            GEMM_SUB!(B2, OffDiag_block, B_operand, A_scale)
                        else
                            B2_lp = Float32.(B2) 
                            GEMM_SUB!(B2_lp, OffDiag_block, B_operand, A_scale)
                            copy!(B2, B2_lp)
                        end
                    else
                        B2_lp = A_type.(B2) 
                        GEMM_SUB!(B2_lp, OffDiag_block, B_operand, A_scale)
                        copy!(B2, B2_lp)
                    end
                elseif side == 'L' && func == 'M'
                    if A_type == Float16
                        if B_type !== Float64
                            GEMM_ADD!(OffDiag_block, B_operand, B1, A_scale)
                        else
                            B1_lp = Float32.(B1)
                            GEMM_ADD!(OffDiag_block, B_operand, B1_lp, A_scale)
                            copy!(B1, B1_lp)
                        end
                    else
                        B1_lp = A_type.(B1)
                        GEMM_ADD!(OffDiag_block, B_operand, B1_lp, A_scale)
                        copy!(B1, B1_lp)
                    end
                elseif side == 'R' && func == 'S'
                    if A_type == Float16
                        if B_type !== Float64
                            GEMM_SUB!(B2, B_operand, OffDiag_block, A_scale)
                        else
                            B2_lp = Float32.(B2) 
                            GEMM_SUB!(B2_lp, B_operand, OffDiag_block, A_scale)
                            copy!(B2, B2_lp)
                        end
                    else
                        B2_lp = A_type.(B2) 
                        GEMM_SUB!(B2_lp, B_operand, OffDiag_block, A_scale)
                        copy!(B2, B2_lp)
                    end
                else 
                    if A_type == Float16
                        if B_type !== Float64
                            GEMM_ADD!(B_operand, OffDiag_block, B1, A_scale)
                        else
                            B1_lp = Float32.(B1)
                            GEMM_ADD!(B_operand, OffDiag_block, B1_lp, A_scale)
                            copy!(B1, B1_lp) 
                        end
                    else
                        B1_lp = A_type.(B1)
                        GEMM_ADD!(B_operand, OffDiag_block, B1_lp, A_scale)
                        copy!(B1, B1_lp) 
                    end
                end
            else
                if side == 'L' && func == 'S'
                    GEMM_SUB!(B2, OffDiag_block, B1, A_scale)
                elseif side == 'L' && func == 'M'
                    GEMM_ADD!(OffDiag_block, B2, B1, A_scale)
                elseif side == 'R' && func == 'S'
                    GEMM_SUB!(B2, B1, OffDiag_block, A_scale)
                else 
                    GEMM_ADD!(B2, OffDiag_block, B1, A_scale)
                end
            end

            _trxm_recursive_mxp!(func, side, uplo, diag, A.A22, B2, threshold)
        else 
            _trxm_recursive_mxp!(func, side, uplo, diag, A.A22, B2, threshold)

            A_type = eltype(OffDiag_block)
            if hasproperty(A, :A21_scale)
                A_scale = (uplo == 'L') ? A.A21_scale : A.A12_scale
            else
                A_scale = A.OffDiag_scale
            end
            B_type = eltype(B)

            if A_type != B_type
                B_source = func == 'S' ? B2 : B1
                if A_type == Float16
                    B_operand, B_scale = quantize(B_source)
                    A_scale *= B_scale
                else
                    B_operand = A_type.(B_source)
                end
                if side == 'L' && func == 'S'
                    if A_type == Float16
                        if B_type !== Float64
                            GEMM_SUB!(B1, OffDiag_block, B_operand, A_scale)
                        else
                            B1_lp = Float32.(B1)
                            GEMM_SUB!(B1_lp, OffDiag_block, B_operand, A_scale)
                            copy!(B1, B1_lp)
                        end
                    else
                        B1_lp = A_type.(B1)
                        GEMM_SUB!(B1_lp, OffDiag_block, B_operand, A_scale)
                        copy!(B1, B1_lp)
                    end
                elseif side == 'L' && func == 'M'
                    if A_type == Float16
                        if B_type !== Float64
                            GEMM_ADD!(OffDiag_block, B_operand, B2, A_scale)
                        else
                            B2_lp = Float32.(B2)
                            GEMM_ADD!(OffDiag_block, B_operand, B2_lp, A_scale)
                            copy!(B2, B2_lp)
                        end
                    else
                        B2_lp = A_type.(B2)
                        GEMM_ADD!(OffDiag_block, B_operand, B2_lp, A_scale)
                        copy!(B2, B2_lp)
                    end
                elseif side == 'R' && func == 'S'
                    if A_type == Float16
                        if B_type !== Float64
                            GEMM_SUB!(B1, B_operand, OffDiag_block, A_scale)
                        else
                            B1_lp = Float32.(B1)
                            GEMM_SUB!(B1_lp, B_operand, OffDiag_block, A_scale)
                            copy!(B1, B1_lp)
                        end
                    else
                        B1_lp = A_type.(B1)
                        GEMM_SUB!(B1_lp, B_operand, OffDiag_block, A_scale)
                        copy!(B1, B1_lp)
                    end
                else 
                    if A_type == Float16
                        if B_type !== Float64
                            GEMM_ADD!(B_operand, OffDiag_block, B2, A_scale)
                        else
                            B2_lp = Float32.(B2)
                            GEMM_ADD!(B_operand, OffDiag_block, B2_lp, A_scale)
                            copy!(B2, B2_lp) 
                        end
                    else
                        B2_lp = A_type.(B2)
                        GEMM_ADD!(B_operand, OffDiag_block, B2_lp, A_scale)
                        copy!(B2, B2_lp) 
                    end
                end
            else
                if side == 'L' && func == 'S'
                    GEMM_SUB!(B1, OffDiag_block, B2, A_scale)
                elseif side == 'L' && func == 'M'
                    GEMM_ADD!(OffDiag_block, B1, B2, A_scale)
                elseif side == 'R' && func == 'S'
                    GEMM_SUB!(B1, B2, OffDiag_block, A_scale)
                else 
                    GEMM_ADD!(B1, OffDiag_block, B2, A_scale)
                end
            end

            _trxm_recursive_mxp!(func, side, uplo, diag, A.A11, B1, threshold)
        end

        return B
    end

end

function _trxm_recursive_mxp!(
    func::Char, side::Char, uplo::Char, diag::Char,
    A::TransposedMixedPrec,
    B::AbstractMatrix,
    threshold::Int=256
)
    A_orig = parent(A)

    if A_orig.Base !== nothing
        A_block = A_orig.Base
        A_scale = A_orig.Base_scale
        T_work = promote_type(Float32, eltype(A_block), eltype(B))
        A_work = eltype(A_block) == T_work ? A_block : T_work.(A_block)
        B_work = eltype(B) == T_work ? B : T_work.(B)
        _trxm_recursive!(func, side, uplo, diag, transpose(A_work), B_work, threshold; A_scale=A_scale)
        if B_work !== B
            copyto!(B, B_work)
        end
        return B
    end
    mid = size(A_orig.A11, 1)
    n = size(A_orig, 1)

    if side == 'L'
        B1 = view(B, 1:mid,   :)
        B2 = view(B, mid+1:n, :)
    else
        B1 = view(B, :, 1:mid)
        B2 = view(B, :, mid+1:n)
    end

    A11_trans = TransposedMixedPrec(A_orig.A11)
    A22_trans = TransposedMixedPrec(A_orig.A22)
    if hasproperty(A_orig, :A21)
        OffDiag_block = uplo == 'U' ? A_orig.A21 : A_orig.A12
        off_scale = uplo == 'U' ? A_orig.A21_scale : A_orig.A12_scale
    else
        OffDiag_block = A_orig.OffDiag
        off_scale = A_orig.OffDiag_scale
    end
    OffDiag_block_trans = transpose(OffDiag_block) 

    if (side == 'L' && uplo == 'L' && func == 'S') || 
       (side == 'R' && uplo == 'U' && func == 'S') || 
       (side == 'L' && uplo == 'U' && func == 'M') || 
       (side == 'R' && uplo == 'L' && func == 'M')

        _trxm_recursive_mxp!(func, side, uplo, diag, A11_trans, B1, threshold)

        A_type = eltype(OffDiag_block)
        A_scale = off_scale
        B_type = eltype(B) 

        if A_type != B_type
            B_source = func == 'S' ? B1 : B2
            if A_type == Float16
                B_operand, B_scale = quantize(B_source)
                A_scale *= B_scale
            else
                B_operand = A_type.(B_source)
            end
            if side == 'L' && func == 'S'
                if A_type == Float16
                    if B_type !== Float64
                        GEMM_SUB!(B2, OffDiag_block_trans, B_operand, A_scale)
                    else
                        B2_lp = Float32.(B2) 
                        GEMM_SUB!(B2_lp, OffDiag_block_trans, B_operand, A_scale)
                        copy!(B2, B2_lp)
                    end
                else
                    B2_lp = A_type.(B2) 
                    GEMM_SUB!(B2_lp, OffDiag_block_trans, B_operand, A_scale)
                    copy!(B2, B2_lp)
                end
            elseif side == 'L' && func == 'M'
                 if A_type == Float16
                     if B_type !== Float64
                         GEMM_ADD!(OffDiag_block_trans, B_operand, B1, A_scale)
                     else
                         B1_lp = Float32.(B1)
                         GEMM_ADD!(OffDiag_block_trans, B_operand, B1_lp, A_scale)
                         copy!(B1, B1_lp)
                     end
                 else
                     B1_lp = A_type.(B1)
                     GEMM_ADD!(OffDiag_block_trans, B_operand, B1_lp, A_scale)
                     copy!(B1, B1_lp)
                 end
            elseif side == 'R' && func == 'S'
                 if A_type == Float16
                     if B_type !== Float64
                         GEMM_SUB!(B2, B_operand, OffDiag_block_trans, A_scale)
                     else
                         B2_lp = Float32.(B2) 
                         GEMM_SUB!(B2_lp, B_operand, OffDiag_block_trans, A_scale)
                         copy!(B2, B2_lp)
                     end
                 else
                     B2_lp = A_type.(B2) 
                     GEMM_SUB!(B2_lp, B_operand, OffDiag_block_trans, A_scale)
                     copy!(B2, B2_lp)
                 end
            else 
                 if A_type == Float16
                     if B_type !== Float64
                         GEMM_ADD!(B_operand, OffDiag_block_trans, B1, A_scale)
                     else
                         B1_lp = Float32.(B1)
                         GEMM_ADD!(B_operand, OffDiag_block_trans, B1_lp, A_scale)
                         copy!(B1, B1_lp) 
                     end
                 else
                     B1_lp = A_type.(B1)
                     GEMM_ADD!(B_operand, OffDiag_block_trans, B1_lp, A_scale)
                     copy!(B1, B1_lp) 
                 end
            end
        else 
            if side == 'L' && func == 'S'
                GEMM_SUB!(B2, OffDiag_block_trans, B1, A_scale)
            elseif side == 'L' && func == 'M'
                GEMM_ADD!(OffDiag_block_trans, B2, B1, A_scale)
            elseif side == 'R' && func == 'S'
                GEMM_SUB!(B2, B1, OffDiag_block_trans, A_scale)
            else
                GEMM_ADD!(B2, OffDiag_block_trans, B1, A_scale)
            end
        end

        _trxm_recursive_mxp!(func, side, uplo, diag, A22_trans, B2, threshold)
    else 
        _trxm_recursive_mxp!(func, side, uplo, diag, A22_trans, B2, threshold)

        A_type = eltype(OffDiag_block)
        A_scale = off_scale
        B_type = eltype(B)

        if A_type != B_type
            B_source = func == 'S' ? B2 : B1
            if A_type == Float16
                B_operand, B_scale = quantize(B_source)
                A_scale *= B_scale
            else
                B_operand = A_type.(B_source)
            end
            if side == 'L' && func == 'S'
                if A_type == Float16
                    if B_type !== Float64
                        GEMM_SUB!(B1, OffDiag_block_trans, B_operand, A_scale)
                    else
                        B1_lp = Float32.(B1)
                        GEMM_SUB!(B1_lp, OffDiag_block_trans, B_operand, A_scale)
                        copy!(B1, B1_lp)
                    end
                else
                    B1_lp = A_type.(B1)
                    GEMM_SUB!(B1_lp, OffDiag_block_trans, B_operand, A_scale)
                    copy!(B1, B1_lp)
                end
            elseif side == 'L' && func == 'M'
                if A_type == Float16
                    if B_type !== Float64
                        GEMM_ADD!(OffDiag_block_trans, B_operand, B2, A_scale)
                    else
                        B2_lp = Float32.(B2)
                        GEMM_ADD!(OffDiag_block_trans, B_operand, B2_lp, A_scale)
                        copy!(B2, B2_lp)
                    end
                else
                    B2_lp = A_type.(B2)
                    GEMM_ADD!(OffDiag_block_trans, B_operand, B2_lp, A_scale)
                    copy!(B2, B2_lp)
                end
            elseif side == 'R' && func == 'S'
                if A_type == Float16
                    if B_type !== Float64
                        GEMM_SUB!(B1, B_operand, OffDiag_block_trans, A_scale)
                    else
                        B1_lp = Float32.(B1)
                        GEMM_SUB!(B1_lp, B_operand, OffDiag_block_trans, A_scale)
                        copy!(B1, B1_lp)
                    end
                else
                    B1_lp = A_type.(B1)
                    GEMM_SUB!(B1_lp, B_operand, OffDiag_block_trans, A_scale)
                    copy!(B1, B1_lp)
                end
            else 
                if A_type == Float16
                    if B_type !== Float64
                        GEMM_ADD!(B_operand, OffDiag_block_trans, B2, A_scale)
                    else
                        B2_lp = Float32.(B2)
                        GEMM_ADD!(B_operand, OffDiag_block_trans, B2_lp, A_scale)
                        copy!(B2, B2_lp) 
                    end
                else
                    B2_lp = A_type.(B2)
                    GEMM_ADD!(B_operand, OffDiag_block_trans, B2_lp, A_scale)
                    copy!(B2, B2_lp) 
                end
            end
        else 
            if side == 'L' && func == 'S'
                GEMM_SUB!(B1, OffDiag_block_trans, B2, A_scale)
            elseif side == 'L' && func == 'M'
                GEMM_ADD!(OffDiag_block_trans, B1, B2, A_scale)
            elseif side == 'R' && func == 'S'
                GEMM_SUB!(B1, B2, OffDiag_block_trans, A_scale)
            else
                GEMM_ADD!(B1, OffDiag_block_trans, B2, A_scale)
            end
        end

        _trxm_recursive_mxp!(func, side, uplo, diag, A11_trans, B1, threshold)
    end

    return B
end

function _trxm_recursive_mxp!(
    func::Char, side::Char, uplo::Char,
    A::TransposedMixedPrec,
    B::AbstractMatrix,
    threshold::Int=256
)
    return _trxm_recursive_mxp!(func, side, uplo, 'N', A, B, threshold)
end

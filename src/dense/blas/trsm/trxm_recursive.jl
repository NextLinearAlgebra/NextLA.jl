"""
    trsm!(side, uplo, trans, diag, alpha, A, B)

Solve `op(A) * X = alpha * B` for `side = 'L'`, or `X * op(A) = alpha * B` for 'R', with the `uplo` triangle of `A`,
by the TRSM of the GPU library, cuBLAS or rocBLAS. `B` is overwritten with `X`. `A` and `B` have one element type.
"""
function trsm! end

"""
    trmm!(side, uplo, trans, diag, alpha, A, B, C)

`C = alpha * op(A) * B` for `side = 'L'`, or `C = alpha * B * op(A)` for 'R', with the `uplo` triangle of `A`, by the
TRMM of the GPU library, cuBLAS or rocBLAS. `C` may be `B`. All three have one element type.
"""
function trmm! end

"""
    GEMM_ADD!(A, B, C::AnyGPUArray, scale::Float32=1.0f0)
    GEMM_ADD!(A, B, C::oneAPI.oneDeviceArray, scale::Float32=1.0f0)

Performs a generalized matrix multiplication addition `C = C + scale * A * B`
with the GPU library. `A` and `B` may be a `transpose` or an `adjoint`. When both are `Float16`, the sum is
taken in `Float32` and rounded back for a `Float16` `C`; otherwise all three must have one element type.
The oneAPI method takes a `transpose` but no `adjoint`, and always needs one element type.
"""
function GEMM_ADD!(A, B, C::AnyGPUArray, scale::Float32=1.0f0)
    transA = A isa Transpose ? 'T' : A isa Adjoint ? 'C' : 'N'
    transB = B isa Transpose ? 'T' : B isa Adjoint ? 'C' : 'N'
    A_mat = transA == 'N' ? A : parent(A)
    B_mat = transB == 'N' ? B : parent(B)
    if eltype(A_mat) == Float16 && eltype(B_mat) == Float16
        if eltype(C) == Float16
            C_op = Float32.(C)
            gemmEx!(transA, transB, scale, A_mat, B_mat, 1.0f0, C_op)
            # clamp!(C_op, floatmin(Float16), floatmax(Float16))
            # copy!(C, C_op)
            copyto!(C, C_op)
        else
            gemmEx!(transA, transB, scale, A_mat, B_mat, 1.0f0, C)
        end
    else
        T_C = eltype(C)
        gemm!(transA, transB, T_C(scale), A_mat, B_mat, T_C(1.0), C)
    end
end

"""
    GEMM_SUB!(C::AnyGPUArray, A, B, scale::Float32=1.0f0)
    GEMM_SUB!(C::oneAPI.oneDeviceArray, A, B, scale::Float32=1.0f0)

Performs a generalized matrix multiplication subtraction `C = C - scale * A * B`
with the GPU library. `A` and `B` may be a `transpose` or an `adjoint`. When both are `Float16`, the sum is
taken in `Float32` and rounded back for a `Float16` `C`; otherwise all three must have one element type.
The oneAPI method takes a `transpose` but no `adjoint`, and always needs one element type.
"""
function GEMM_SUB!(C::AnyGPUArray, A, B, scale::Float32=1.0f0)
    transA = A isa Transpose ? 'T' : A isa Adjoint ? 'C' : 'N'
    transB = B isa Transpose ? 'T' : B isa Adjoint ? 'C' : 'N'
    A_mat = transA == 'N' ? A : parent(A)
    B_mat = transB == 'N' ? B : parent(B)
    if eltype(A_mat) == Float16 && eltype(B_mat) == Float16
        if eltype(C) == Float16
            C_op = Float32.(C)
            gemmEx!(transA, transB, -scale, A_mat, B_mat, 1.0f0, C_op)
            # clamp!(C_op, floatmin(Float16), floatmax(Float16))
            # copy!(C, C_op)
            copyto!(C, C_op)
        else
            gemmEx!(transA, transB, -scale, A_mat, B_mat, 1.0f0, C)
        end
    else
        T_C = eltype(C)
        gemm!(transA, transB, T_C(-scale), A_mat, B_mat, T_C(1.0), C)
    end
end

function dispatch_trsm!(side, uplo, trans, diag, alpha, A, B; A_scale=1.0f0)
    T = promote_type(Float32, eltype(A), eltype(B))
    A_op = eltype(A) == T ? A : T.(A)
    if A_scale != 1.0f0
        A_op = A_op .* T(A_scale)
    end
    B_op = eltype(B) == T ? B : T.(B)
    trsm!(side, uplo, trans, diag, T(alpha), A_op, B_op)
    if B_op !== B
        copyto!(B, B_op)
    end
    return B
end
function dispatch_trmm!(side, uplo, trans, diag, alpha, A, B; A_scale=1.0f0)
    T = promote_type(Float32, eltype(A), eltype(B))
    A_op = eltype(A) == T ? A : T.(A)
    if A_scale != 1.0f0
        A_op = A_op .* T(A_scale)
    end
    B_op = eltype(B) == T ? B : T.(B)
    trmm!(side, uplo, trans, diag, T(alpha), A_op, B_op, B_op)
    if B_op !== B
        copyto!(B, B_op)
    end
    return B
end
"""
    trxm_recursive!(side, uplo, trans, diag, alpha, func, A, B) -> B
    trxm_recursive!(side, uplo, trans, alpha, func, A, B) -> B

Unified recursive function for triangular matrix solve (TRSM) and multiply (TRMM) operations.

This function supports both solving triangular systems of equations and performing triangular matrix multiplications.

# Arguments
- `side::Char`: Specifies the side of the operation:
    - 'L': Left multiplication (A * B or inv(A) * B).
    - 'R': Right multiplication (B * A or B * inv(A)).
- `uplo::Char`: Specifies the triangular part of the matrix to reference:
    - 'U': Use the upper triangle.
    - 'L': Use the lower triangle.
- `trans::Char`: Specifies the transposition operation:
    - 'N': No transpose.
    - 'T': Transpose.
    - 'C': Conjugate transpose.
- `diag::Char`: Specifies the diagonal:
    - 'N': Read the stored diagonal. The form without `diag` takes this one.
    - 'U': Take the diagonal as ones, without reading it.
- `alpha::Number`: Scalar multiplier applied to the operation.
- `func::Char`: Specifies the function type:
    - 'S': Solve (TRSM, A * X = alpha * B or X * A = alpha * B).
    - 'M': Multiply (TRMM, Update B = alpha * A * B or alpha * B * A).
- `A::AbstractMatrix`: The triangular matrix.
- `B::AbstractMatrix`: The matrix to multiply or solve for.

# Returns
- Updated matrix `B` after performing the specified operation.

# Implementation Notes
- The function modifies `B` in place. `A` and `B` must have one element type
  and be on an NVIDIA or AMD GPU.
- The recursion stops at 256 rows for a solve and at 16 rows for a multiply.

# Examples
```julia
using NextLA, CUDA, LinearAlgebra

n = 1024
A = rand(n, n) + n * I
B = rand(n, 256)

C = trxm_recursive!('L', 'U', 'N', 1.0, 'M', CuArray(A), CuArray(B))
Array(trxm_recursive!('L', 'U', 'N', 1.0, 'S', CuArray(A), C)) ≈ B
```
"""
function trxm_recursive!(
        side::Char, 
        uplo::Char, 
        trans::Char, 
        diag::Char,
        alpha::Number, 
        func::Char, 
        A::AbstractMatrix, 
        B::AbstractMatrix
    )
    side, uplo, trans, diag, func = uppercase(side), uppercase(uplo), uppercase(trans), uppercase(diag), uppercase(func)
    LinearAlgebra.LAPACK.chkside(side)
    LinearAlgebra.BLAS.chkuplo(uplo)
    LinearAlgebra.LAPACK.chktrans(trans)
    LinearAlgebra.LAPACK.chkdiag(diag)
    func in ('S', 'M') || throw(ArgumentError("func must be 'S' or 'M', got '$func'"))
    threshold = 16
    n = LinearAlgebra.checksquare(A)
    size(B, side == 'L' ? 1 : 2) == n ||
        throw(DimensionMismatch("B must have $n $(side == 'L' ? "rows" : "columns") for this A, got $(size(B, 1))×$(size(B, 2))"))
    isempty(B) && return B

    if trans == 'T' || trans == 'C'
        A = trans == 'T' ? transpose(A) : adjoint(A)
        uplo = (uplo == 'L') ? 'U' : 'L'
    end    

    if func == 'S'
        threshold = 256
        isone(alpha) || (B .= alpha .* B)
    end
    _trxm_recursive!(func, side, uplo, diag, A, B, threshold)
    if func == 'M'
        isone(alpha) || (B .= alpha .* B)
    end
    return B
end

function trxm_recursive!(
        side::Char, uplo::Char, trans::Char, alpha::Number, func::Char, A::AbstractMatrix, B::AbstractMatrix
    )
    return trxm_recursive!(side, uplo, trans, 'N', alpha, func, A, B)
end

function _trxm_recursive!(func::Char, side::Char, uplo::Char, diag::Char,
    A::Union{Transpose{T, M}, Adjoint{T, M}},
    B::AbstractMatrix{T}, threshold::Int=256;
    A_scale::Float32=1.0f0
) where {T <: Union{AbstractFloat, Complex}, M <: AbstractMatrix{T}}

    A_orig = parent(A)
    op, trans = A isa Adjoint ? (adjoint, 'C') : (transpose, 'T')
    n = size(A, 1)

    if n <= threshold
        orig_uplo = (uplo == 'L') ? 'U' : 'L'

        if func == 'S'
            dispatch_trsm!(side, orig_uplo, trans, diag, 1.0f0, A_orig, B; A_scale=A_scale)
        else 
            dispatch_trmm!(side, orig_uplo, trans, diag, 1.0f0, A_orig, B; A_scale=A_scale)
        end
        return B
    end

    mid = isinteger(log2(n)) ? div(n, 2) : 2^floor(Int, log2(n))

    A11 = op(view(A_orig, 1:mid,     1:mid))
    A22 = op(view(A_orig, mid+1:n,   mid+1:n))
    A21 = op(view(A_orig, 1:mid,     mid+1:n)) 
    A12 = op(view(A_orig, mid+1:n,   1:mid))  

    if side == 'L'
        B1 = view(B, 1:mid, :)
        B2 = view(B, mid+1:n, :)
    else 
        B1 = view(B, :, 1:mid)
        B2 = view(B, :, mid+1:n)
    end

    if (side == 'L' && uplo == 'L' && func == 'S') ||
       (side == 'R' && uplo == 'U' && func == 'S') ||
       (side == 'L' && uplo == 'U' && func == 'M') ||
       (side == 'R' && uplo == 'L' && func == 'M')

        _trxm_recursive!(func, side, uplo, diag, A11, B1, threshold; A_scale = A_scale)

        if side == 'L'
            func == 'S' ? GEMM_SUB!(B2, A21, B1, A_scale) : GEMM_ADD!(A12, B2, B1, A_scale)
        else 
            func == 'S' ? GEMM_SUB!(B2, B1, A12, A_scale) : GEMM_ADD!(B2, A21, B1, A_scale)
        end

        _trxm_recursive!(func, side, uplo, diag, A22, B2, threshold; A_scale = A_scale)

    else
        _trxm_recursive!(func, side, uplo, diag, A22, B2, threshold; A_scale = A_scale)

        if side == 'L'
            func == 'S' ? GEMM_SUB!(B1, A12, B2, A_scale) : GEMM_ADD!(A21, B1, B2, A_scale)
        else 
            func == 'S' ? GEMM_SUB!(B1, B2, A21, A_scale) : GEMM_ADD!(B1, A12, B2, A_scale)
        end

        _trxm_recursive!(func, side, uplo, diag, A11, B1, threshold; A_scale = A_scale)
    end

    return B
end

function _trxm_recursive!(func::Char, side::Char, uplo::Char,
    A::AbstractMatrix{T},
    B::AbstractMatrix{T}, threshold::Int=256;
    A_scale::Float32=1.0f0
) where {T <: Union{AbstractFloat, Complex}}
    return _trxm_recursive!(func, side, uplo, 'N', A, B, threshold; A_scale=A_scale)
end

"""
    _trxm_recursive!(func, side, uplo, diag, A, B, threshold=256; A_scale=1.0f0) -> B
    _trxm_recursive!(func, side, uplo, A, B, threshold=256; A_scale=1.0f0) -> B

Recursive kernel for unified triangular matrix operations.

This function implements the divide-and-conquer recursive algorithm that partitions
matrices into 2x2 block structure and applies the appropriate sequence of operations.

# Arguments
- `func::Char`: Operation type ('S' for solve, 'M' for multiply)
- `side::Char`: Operation side ('L' for left, 'R' for right)  
- `uplo::Char`: Triangular part ('U' for upper, 'L' for lower)
- `diag::Char`: Diagonal type ('N' for the stored one, 'U' for ones); 'N' when left out
- `A::AbstractMatrix{T}`: Triangular coefficient matrix
- `B::AbstractMatrix{T}`: Target matrix (modified in-place)
- `threshold::Int`: Recursion base case threshold (default: 256)
- `A_scale::Float32`: Scale of `A`; the matrix used is `A_scale * A` (default: 1)

# Algorithm
The recursion follows different orderings based on the operation type:
1. For forward substitution: A11 → GEMM → A22
2. For backward substitution: A22 → GEMM → A11
A multiply takes the opposite order of the solve with the same `side` and `uplo`.
"""
function _trxm_recursive!(func::Char, side::Char, uplo::Char, diag::Char,
    A::AbstractMatrix{T},
    B::AbstractMatrix{T}, threshold::Int=256;
    A_scale::Float32=1.0f0) where T <: Union{AbstractFloat, Complex}

    n = size(A, 1)
    if n <= threshold
        if func == 'S'
            dispatch_trsm!(side, uplo, 'N', diag, 1.0f0, A, B; A_scale=A_scale)
        else 
            dispatch_trmm!(side, uplo, 'N', diag, 1.0f0, A, B; A_scale=A_scale)
        end
        return B    
    end

    if isinteger(log2(n))
        mid = div(n, 2)
    else
        mid = 2 ^ floor(Int, log2(n))
    end

    A11 = view(A, 1:mid,       1:mid)
    A22 = view(A, mid+1:n,     mid+1:n)
    A21 = view(A, mid+1:n,     1:mid)
    A12 = view(A, 1:mid,       mid+1:n)

    if side == 'L'
        B1 = view(B, 1:mid,     :)
        B2 = view(B, mid+1:n,   :)
    else
        B1 = view(B, :,         1:mid)
        B2 = view(B, :,         mid+1:n)
    end

    if (side == 'L' && uplo == 'L' && func == 'S') || 
        (side == 'R' && uplo == 'U' && func == 'S') || 
        (side == 'L' && uplo == 'U' && func == 'M') || 
        (side == 'R' && uplo == 'L' && func == 'M')

        _trxm_recursive!(func, side, uplo, diag, A11, B1, threshold; A_scale = A_scale)

        if side == 'L'
            if func == 'S'
                GEMM_SUB!(B2, A21, B1, A_scale)
            else  
                GEMM_ADD!(A12, B2, B1, A_scale)
            end
        else  
            if func == 'S'
                GEMM_SUB!(B2, B1, A12, A_scale)
            else  
                GEMM_ADD!(B2, A21, B1, A_scale)
            end
        end

        _trxm_recursive!(func, side, uplo, diag, A22, B2, threshold; A_scale = A_scale)

    else
        _trxm_recursive!(func, side, uplo, diag, A22, B2, threshold; A_scale = A_scale)

        if side == 'L'
            if func == 'S'
                GEMM_SUB!(B1, A12, B2, A_scale)
            else  
                GEMM_ADD!(A21, B1, B2, A_scale)
            end
        else  
            if func == 'S'
                GEMM_SUB!(B1, B2, A21, A_scale)
            else  
                GEMM_ADD!(B1, A12, B2, A_scale)
            end
        end

        _trxm_recursive!(func, side, uplo, diag, A11, B1, threshold; A_scale = A_scale)
    end

    return B
end


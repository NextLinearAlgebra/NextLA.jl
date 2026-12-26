function getrf_nopiv! end

const LU_BLOCK_SIZE = 2048

"""
    lu_recursive!(A::AbstractMatrix, block_size::Integer=LU_BLOCK_SIZE) -> A

Recursive unpivoted LU of a square matrix, in place: `A = L * U` with `L` unit lower
triangular and `U` upper triangular, packed into `A`. The recursion splits `n` at the largest
power of two below it and factors blocks of at most `block_size` rows without
pivoting, keeping the bulk of operations in `A`'s precision. A `Float16` block is factored in
`Float32`. The blocks are factored by cuSOLVER, so `A` must be on an NVIDIA GPU.

!!! warning
    Unpivoted, leaves included, so the matrix must need no pivoting -- a diagonally
    dominant one, for instance. A zero pivot throws `ZeroPivotException`; a small one is
    not checked.

# Examples
```julia
using NextLA, CUDA, LinearAlgebra

A = rand(1024, 1024) + 1024I  # diagonally dominant: needs no pivoting

F = Array(lu_recursive!(CuArray(A), 256))
UnitLowerTriangular(F) * UpperTriangular(F) ≈ A
```
"""
function lu_recursive!(A::AbstractMatrix, block_size::Integer=LU_BLOCK_SIZE)
    block_size >= 1 || throw(ArgumentError("block_size must be at least 1"))
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("lu_recursive!: A must be square, got $(size(A))"))

    if n <= block_size
        if eltype(A) == Float16
            A_f32 = Float32.(A)
            getrf_nopiv!(A_f32)
            A .= Float16.(A_f32)
        else
            getrf_nopiv!(A)
        end
        return A
    end

    n1 = _rec_split(n)

    A11 = @view A[1:n1, 1:n1]
    A12 = @view A[1:n1, n1+1:end]
    A21 = @view A[n1+1:end, 1:n1]
    A22 = @view A[n1+1:end, n1+1:end]

    lu_recursive!(A11, block_size)

    trxm_recursive!('L', 'L', 'N', 'U', 1.0f0, 'S', A11, A12)

    trxm_recursive!('R', 'U', 'N', 'N', 1.0f0, 'S', A11, A21)

    gemm_recursive!(-1.0f0, A21, A12, 1.0f0, A22)

    try
        lu_recursive!(A22, block_size)
    catch e
        e isa LinearAlgebra.ZeroPivotException && throw(LinearAlgebra.ZeroPivotException(e.info + n1))
        rethrow()
    end
    return A
end


"""
    lu_recursive_nopiv!(A::StridedMatrix{T}, b::Integer=LU_BLOCK_SIZE) where {T<:Real} -> A

Recursive unpivoted LU of a `Float32` or `Float64` matrix of any shape, in place:
`A = L * U` with `L` unit lower trapezoidal and `U` upper trapezoidal, packed into `A`. It uses the CPU library.

Splits at half the shorter side, factors the left panel over the full height, solves for the
`U` block to its right and updates the trailing block before recurring into it. Blocks whose
shorter side is at most `b` are factored by `lu!(A, NoPivot())`.

!!! warning
    Unpivoted, leaves included, so the matrix must need no pivoting -- a
    diagonally dominant one, for instance. A zero pivot throws
    `ZeroPivotException`; a small one is not checked.

# Examples
```jldoctest
using NextLA, LinearAlgebra

A = rand(2048, 1024)
A[1:1024, :] += 2048I  # tall, needs no pivoting

F = NextLA.lu_recursive_nopiv!(copy(A), 256)
L = tril(F, -1) + Matrix(I, 2048, 1024)
U = triu(F[1:1024, :])
L * U ≈ A

# output

true
```
"""
function lu_recursive_nopiv!(A::StridedMatrix{T}, b::Integer=LU_BLOCK_SIZE) where {T<:Real}
    b >= 1 || throw(ArgumentError("block_size must be at least 1"))
    m, n = size(A)
    if min(m, n) ≤ b
        # Leaf: local LU with pivoting only on diagonal 
        lu!(A, NoPivot())  # stores U in upper, L (unit) in strict lower
        return A
    end

    # Split by columns: A = [A1 | A2]
    n1 = min(m, n) ÷ 2
    A1 = @view A[:, 1:n1]        # panel (m × n1)
    A2 = @view A[:, n1+1:n]      # trailing (m × n2)

    # 1) Factor the left panel recursively: [A11; A21] ← L-panel + U11
    lu_recursive_nopiv!(A1, b)

    # Extract block views (all are contiguous range views)
    A11 = @view A[1:n1,     1:n1]      # contains L11 (lower, unit) + U11 (upper)
    A12 = @view A[1:n1,   n1+1:n]      # will become U12
    A21 = @view A[n1+1:m, 1:n1]        # holds L21 (already computed)
    A22 = @view A[n1+1:m, n1+1:n]

    # 2) U12 = L11^{-1} * A12  (Left, Lower, NoTrans, Unit)
    LinearAlgebra.BLAS.trsm!('L','L','N','U', one(T), A11, A12)

    # 3) Schur update: A22 -= L21 * U12
    LinearAlgebra.BLAS.gemm!('N','N', -one(T), A21, A12, one(T), A22)

    # 4) Recurse on trailing submatrix
    try
        lu_recursive_nopiv!(A22, b)
    catch e
        e isa LinearAlgebra.ZeroPivotException && throw(LinearAlgebra.ZeroPivotException(e.info + n1))
        rethrow()
    end
    return A
end

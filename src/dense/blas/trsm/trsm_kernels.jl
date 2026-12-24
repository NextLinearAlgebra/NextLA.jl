

# Kernel function for solving lower triangular system Ax = b
@kernel function lower_left_kernel(A, B, n)
    col = @index(Group)
    row = @index(Local)

    # Allocate shared memory for B column
    B_c = @localmem eltype(B) 1024

    # Initialize diagonal and B column
    if row <= n
        @inbounds d = A[row, row]
        d = iszero(d) ? oftype(d, eps(real(eltype(A)))) : d
        @inbounds B_c[row] = B[row, col] / d
    end

    # Forward substitution
    for i in 1:n
        @synchronize
        if row > i
            @inbounds d = A[row, row]
            d = iszero(d) ? oftype(d, eps(real(eltype(A)))) : d
            @inbounds val = A[i, row] / d
            @inbounds B_c[row] -= val * B_c[i]
        end
    end

    # Write result back to global memory
    if row <= n
        @inbounds B[row, col] = B_c[row]
    end
end

# Kernel function for solving upper triangular system Ax = b
@kernel function upper_left_kernel(A, B, n)
    col = @index(Group)
    row = @index(Local)

    # Allocate shared memory for B column
    B_c = @localmem eltype(B) 1024

    # Initialize diagonal and B column
    if row <= n
        @inbounds d = A[row, row]
        d = iszero(d) ? oftype(d, eps(real(eltype(A)))) : d
        @inbounds B_c[row] = B[row, col] / d
    end

    # Backward substitution
    for i in n:-1:1
        @synchronize
        if row < i
            @inbounds d = A[row, row]
            d = iszero(d) ? oftype(d, eps(real(eltype(A)))) : d
            @inbounds val = A[row, i] / d
            @inbounds B_c[row] -= val * B_c[i]
        end
    end

    # Write result back to global memory
    if row <= n
        @inbounds B[row, col] = B_c[row]
    end
end

# Kernel function for solving lower triangular system xA = b
@kernel function right_lower_kernel(A, B, n)
    row = @index(Group)
    col = @index(Local)

    # Allocate shared memory for B row
    B_r = @localmem eltype(B) 1024

    # Initialize diagonal and B row
    if col <= n
        @inbounds d = A[col, col]
        d = iszero(d) ? oftype(d, eps(real(eltype(A)))) : d
        @inbounds B_r[col] = B[row, col] / d
    end

    # Backward substitution
    for i in n:-1:1
        @synchronize
        if col < i
            @inbounds d = A[col, col]
            d = iszero(d) ? oftype(d, eps(real(eltype(A)))) : d
            @inbounds val = A[i, col] / d
            @inbounds B_r[col] -= B_r[i] * val 
        end
    end

    # Write result back to global memory
    if col <= n
        @inbounds B[row, col] = B_r[col]
    end
end

# Kernel function for solving upper triangular system xA = b
@kernel function right_upper_kernel(A, B, n)
    row = @index(Group)
    col = @index(Local)

    # Allocate shared memory for B row
    B_r = @localmem eltype(B) 1024

    # Initialize diagonal and B row
    if col <= n
        @inbounds d = A[col, col]
        d = iszero(d) ? oftype(d, eps(real(eltype(A)))) : d
        @inbounds B_r[col] = B[row, col] / d
    end
    
    # Forward substitution
    for i in 1:n
        @synchronize
        if col > i
            @inbounds d = A[col, col]
            d = iszero(d) ? oftype(d, eps(real(eltype(A)))) : d
            @inbounds val = A[col, i] / d
            @inbounds B_r[col] -= B_r[i] * val
        end
    end

    # Write result back to global memory
    if col <= n
        @inbounds B[row, col] = B_r[col]
    end
end

function _check_trxm_kernel_size(A, k, limit)
    size(A) == (k, k) || throw(DimensionMismatch("A must be $k×$k for this B, got $(size(A, 1))×$(size(A, 2))"))
    k <= limit || throw(ArgumentError("this kernel takes a triangle of at most $limit rows, got $k; trxm_recursive! recurses for larger ones"))
    return nothing
end

"""
    LeftLowerTRSM!(A, B) -> nothing

Solve `A * X = B` in place for a lower triangular `A` (left side): `B` is
overwritten with `X`. Only the lower triangle of `A` is read. A
zero on its diagonal is replaced by `eps(real(eltype(A)))`.

This is one GPU kernel launch, with no `alpha` and no transpose. `A` must be
`k×k`, where `k` is the number of rows of `B`; otherwise it throws
`DimensionMismatch`. `k` may be at most 1024; a larger triangle throws
`ArgumentError`. Use [`trxm_recursive!`](@ref) for larger triangles. Returns `nothing`
and does not synchronize.
"""
function LeftLowerTRSM!(A, B)
    n, m = size(B)
    _check_trxm_kernel_size(A, n, 1024)
    isempty(B) && return nothing
    backend = get_backend(A)
    lower_left_kernel(backend, (n,))(transpose(A), B, n, ndrange=(n, m))
end

"""
    LeftUpperTRSM!(A, B) -> nothing

Solve `A * X = B` in place for an upper triangular `A` (left side): `B` is
overwritten with `X`. Only the upper triangle of `A` is read. A
zero on its diagonal is replaced by `eps(real(eltype(A)))`.

This is one GPU kernel launch, with no `alpha` and no transpose. `A` must be
`k×k`, where `k` is the number of rows of `B`; otherwise it throws
`DimensionMismatch`. `k` may be at most 1024; a larger triangle throws
`ArgumentError`. Use [`trxm_recursive!`](@ref) for larger triangles. Returns `nothing`
and does not synchronize.
"""
function LeftUpperTRSM!(A, B)
    n, m = size(B)
    _check_trxm_kernel_size(A, n, 1024)
    isempty(B) && return nothing
    backend = get_backend(A)
    upper_left_kernel(backend, (n,))(A, B, n, ndrange=(n, m))
end

"""
    RightLowerTRSM!(A, B) -> nothing

Solve `X * A = B` in place for a lower triangular `A` (right side): `B` is
overwritten with `X`. Only the lower triangle of `A` is read. A
zero on its diagonal is replaced by `eps(real(eltype(A)))`.

This is one GPU kernel launch, with no `alpha` and no transpose. `A` must be
`k×k`, where `k` is the number of columns of `B`; otherwise it throws
`DimensionMismatch`. `k` may be at most 1024; a larger triangle throws
`ArgumentError`. Use [`trxm_recursive!`](@ref) for larger triangles. Returns `nothing`
and does not synchronize.
"""
function RightLowerTRSM!(A, B)
    n, m = size(B)
    _check_trxm_kernel_size(A, m, 1024)
    isempty(B) && return nothing
    backend = get_backend(A)
    right_lower_kernel(backend, (m,))(A, B, m, ndrange=(m, n))
end

"""
    RightUpperTRSM!(A, B) -> nothing

Solve `X * A = B` in place for an upper triangular `A` (right side): `B` is
overwritten with `X`. Only the upper triangle of `A` is read. A
zero on its diagonal is replaced by `eps(real(eltype(A)))`.

This is one GPU kernel launch, with no `alpha` and no transpose. `A` must be
`k×k`, where `k` is the number of columns of `B`; otherwise it throws
`DimensionMismatch`. `k` may be at most 1024; a larger triangle throws
`ArgumentError`. Use [`trxm_recursive!`](@ref) for larger triangles. Returns `nothing`
and does not synchronize.
"""
function RightUpperTRSM!(A, B)
    n, m = size(B)
    _check_trxm_kernel_size(A, m, 1024)
    isempty(B) && return nothing
    backend = get_backend(A)
    right_upper_kernel(backend, (m,))(transpose(A), B, m, ndrange=(m, n))
end

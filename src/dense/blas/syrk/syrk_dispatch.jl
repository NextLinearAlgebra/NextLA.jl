export syrk!

@inline function _syrk_dims(uplo::Char, trans::Char, A::AbstractMatrix, C::AbstractMatrix)
    # Checked first: any flag but 'N' would otherwise be read as a transpose.
    trans in ('N', 'T', 'C') || throw(ArgumentError("Unsupported transpose flag `$trans`"))
    n = size(A, trans == 'N' ? 1 : 2)
    k = size(A, trans == 'N' ? 2 : 1)
    size(C, 1) == size(C, 2) || throw(DimensionMismatch("syrk!: C must be square"))
    size(C, 1) == n || throw(DimensionMismatch("syrk!: A and C have incompatible dimensions"))
    (uplo == 'U' || uplo == 'L') || throw(ArgumentError("Unsupported uplo flag `$uplo`"))
    return n, k
end

"""
    syrk!(uplo, trans, alpha, A, beta, C)

Perform a symmetric rank-k update and store the result in `C`:

`C := alpha * op(A) * transpose(op(A)) + beta * C`

where `op(A)` is determined by `trans`. SYRK uses a transpose, not an adjoint,
also for complex `A`.

`uplo` selects which triangle of `C` is updated:
- `'U'`: upper triangle
- `'L'`: lower triangle

`trans` may be:
- `'N'`: no transpose
- `'T'`: transpose
- `'C'`: for real types only, where it means `'T'`

## Notes
- On the CPU, `syrk!` is a thin wrapper around `LinearAlgebra.BLAS.syrk!`.
- GPU backends may dispatch to native SYRK kernels when available.

# Examples
```jldoctest
julia> using LinearAlgebra

julia> A = rand(1024, 512); C = zeros(1024, 1024);

julia> syrk!('L', 'N', 1.0, A, 0.0, C);   # lower triangle of A * Aᵀ

julia> LowerTriangular(C) ≈ LowerTriangular(A * A')
true
```
"""
function syrk!(uplo::Char,
               trans::Char,
               alpha,
               A::AbstractMatrix,
               beta,
               C::AbstractMatrix)
    uplo, trans = uppercase(uplo), uppercase(trans)   # flags in either case, as BLAS and LAPACK take them
    _syrk_dims(uplo, trans, A, C)
    return BLAS.syrk!(uplo, trans, eltype(C)(alpha), A, eltype(C)(beta), C)
end

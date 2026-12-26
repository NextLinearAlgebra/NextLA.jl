const POTRF_BLOCK_SIZE = 4096

"""
    potrf_recursive!(A, block_size=POTRF_BLOCK_SIZE; uplo='L') -> A

Perform an in-place, nested recursive Cholesky factorization of the symmetric
positive definite matrix `A`: `A = L * Lᵀ` with `L` written into the lower triangle
for `uplo = 'L'`, or `A = Uᵀ * U` with `U` in the upper triangle for `'U'`.

The recursion splits `A` into a 2x2 block scheme, at the largest power of two below `n`,
and stops once a sub-block is `block_size` or smaller, at which point it falls back to
[`potrf!`](@ref). The panel solve and the rank-k update call `trsm!` and `syrk!` of the GPU
library. `Float16` takes [`trxm_recursive!`](@ref) and [`syrk_recursive!`](@ref) instead, as no GPU
library has these two in `Float16`. `A` must be on an NVIDIA GPU, or on an AMD GPU for types other than
`Float16`.

A matrix that is not positive definite throws `PosDefException(k)`, `k` the order of the first
leading minor that is not, as `LinearAlgebra.cholesky!` does; `A` is then partly factored. A
complex matrix larger than `block_size` is not supported.

# Examples
```julia
using NextLA, CUDA, LinearAlgebra

n = 1024
M = rand(n, n)
S = M * M' + n * I

L = LowerTriangular(Array(potrf_recursive!(CuArray(S), 256)))
L * L' ≈ S
```
"""
function potrf_recursive!(A::AbstractMatrix, block_size::Integer=POTRF_BLOCK_SIZE, offset::Int = 0; uplo::Char='L')
    uplo = uppercase(uplo)
    LinearAlgebra.BLAS.chkuplo(uplo)
    block_size >= 1 || throw(ArgumentError("block_size must be at least 1"))
    n = LinearAlgebra.checksquare(A)

    if n <= block_size
        info = potrf!(A, uplo)
        info > 0 && throw(LinearAlgebra.PosDefException(offset + info))
        return A
    end

    n1 = _rec_split(n)
    
    A11 = @view A[1:n1, 1:n1]
    A22 = @view A[n1+1:end, n1+1:end]

    potrf_recursive!(A11, block_size, offset; uplo=uplo)

    if uplo == 'L'
        A21 = @view A[n1+1:end, 1:n1]
        if (eltype(A11) == Float16)
            trxm_recursive!('R', 'L', 'T', 'N', 1.0, 'S', A11, A21)
            syrk_recursive!(-1.0, A21, 1.0, A22)
        else
            trsm!('R', 'L', 'T', 'N', 1.0, A11, A21)
            syrk!('L', 'N', -1.0, A21, 1.0, A22)
        end
    else
        A12 = @view A[1:n1, n1+1:end]
        if (eltype(A11) == Float16)
            trxm_recursive!('L', 'U', 'T', 'N', 1.0, 'S', A11, A12)
            syrk_recursive!(-1.0, copy(transpose(A12)), 1.0, A22; uplo='U')
        else
            trsm!('L', 'U', 'T', 'N', 1.0, A11, A12)
            syrk!('U', 'T', -1.0, A12, 1.0, A22)
        end
    end
    
    potrf_recursive!(A22, block_size, offset + n1; uplo=uplo)
    return A
end

"""
    potrf!(A, uplo='L') -> info

Cholesky factorization in place with the GPU library: `L` in the lower triangle for
`uplo = 'L'`, `U` in the upper triangle for `'U'`. A `Float16` `A` is factored in `Float32`
and rounded back. `info` is 0, or the order of the first leading minor that is not
positive definite.
"""
function potrf!(A::AbstractMatrix{T}, uplo::Char='L') where T
    if eltype(A) == Float16
        A_f32 = Float32.(A)
        _, info = potrf!(uplo, A_f32)
        A .= Float16.(A_f32)
    else
        _, info = potrf!(uplo, A)
    end
    return Int(info)
end

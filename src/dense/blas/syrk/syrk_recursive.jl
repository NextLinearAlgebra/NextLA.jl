"""
    syrk!(uplo, trans, alpha, A, beta, C)

`C = alpha * A * Aᵀ + beta * C` for `trans = 'N'`, or `C = alpha * Aᵀ * A + beta * C` for 'T', on the `uplo`
triangle of `C`, by the SYRK of the GPU library, cuBLAS or rocBLAS. `A` and `C` have one element type.
"""
function syrk! end
function _syrk_dispatch! end

"""
    _syrk_recursive!(alpha, A, beta, C, threshold, uplo; parallel)

Internal implementation for nested recursive symmetric rank-k updates of the `uplo`
triangle of `C`.
Recursively divides matrices into sub-blocks and applies updates in-place,
falling back to standard hardware routines using the dispatch helper at the
base case.
"""
function _syrk_recursive!(
    alpha::Number, A::AbstractMatrix, beta::Number, C::AbstractMatrix,
    threshold::Int, uplo::Char='L'; parallel::Bool
)
    n = size(C, 1)
    if n <= threshold
        _syrk_dispatch!(:SYRK, alpha, A, A, beta, C, uplo)
        return
    end

    n1 = _rec_split(n)
    m = size(A, 2)

    A1 = @view A[1:n1, 1:m]; A2 = @view A[n1+1:end, 1:m]
    C11 = @view C[1:n1, 1:n1]; C22 = @view C[n1+1:end, n1+1:end]

    if uplo == 'L'
        _syrk_dispatch!(:GEMM, alpha, A2, A1, beta, @view C[n1+1:end, 1:n1])
    else
        _syrk_dispatch!(:GEMM, alpha, A1, A2, beta, @view C[1:n1, n1+1:end])
    end

    if parallel
        @sync begin
            @async _syrk_recursive!(alpha, A1, beta, C11, threshold, uplo, parallel=false)
            @async _syrk_recursive!(alpha, A2, beta, C22, threshold, uplo, parallel=false)
        end
    else
        _syrk_recursive!(alpha, A1, beta, C11, threshold, uplo, parallel=false)
        _syrk_recursive!(alpha, A2, beta, C22, threshold, uplo, parallel=false)
    end
end

const PARALLEL_THRESHOLD = 4096

"""
    syrk_recursive!(alpha, A, beta, C, threshold=256; uplo='L') -> C

Performs an in-place, nested recursive block symmetric rank-k update
(`C = alpha*A*Aᵀ + beta*C`), writing the `uplo` triangle, `'L'` or `'U'`. Diagonal blocks
of at most `threshold` rows use the GPU library's SYRK, the blocks beside them its GEMM.
`A` and `C` must be on an NVIDIA GPU.

# Examples
```julia
using NextLA, CUDA, LinearAlgebra

A = rand(1024, 512)
C = CUDA.zeros(Float64, 1024, 1024)

syrk_recursive!(1.0, CuArray(A), 0.0, C; uplo='U')
UpperTriangular(Array(C)) ≈ UpperTriangular(A * A')
```
"""
function syrk_recursive!(
    alpha::Number, A::AbstractMatrix, beta::Number, C::AbstractMatrix, threshold::Int=256;
    uplo::Char='L'
)
    uplo = uppercase(uplo)
    LinearAlgebra.BLAS.chkuplo(uplo)
    isempty(C) && (size(A, 1) == size(C, 1) == size(C, 2) ||
        throw(DimensionMismatch("syrk_recursive!: A has $(size(A, 1)) rows, C is $(size(C, 1))×$(size(C, 2))")); return C)
    should_parallelize = size(C, 1) > PARALLEL_THRESHOLD
    _syrk_recursive!(alpha, A, beta, C, threshold, uplo, parallel=should_parallelize)
    return C
end

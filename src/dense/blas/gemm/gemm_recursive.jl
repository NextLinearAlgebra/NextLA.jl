"""
    gemm!(transA, transB, alpha, A, B, beta, C)

`C = alpha * op(A) * op(B) + beta * C` by the GEMM of the GPU library, cuBLAS or rocBLAS. `op` is set by
`transA` and `transB`: 'N', 'T' or 'C'. `A`, `B` and `C` have one element type.
"""
function gemm! end

"""
    gemmEx!(transA, transB, alpha, A, B, beta, C)

`gemm!` for matrices of different element types, such as `Float16` `A` and `B` with a `Float32` `C`.
On NVIDIA it is cuBLAS GEMMEx; on AMD `A` and `B` are first converted to the type of `C`.
"""
function gemmEx! end

function _gemm_dispatch!(alpha, A::AbstractMatrix, B::AbstractMatrix, beta, C::AbstractMatrix)
    TA, TB, TC = eltype(A), eltype(B), eltype(C)
    
    if TA == TB == TC && TC in (Float32, Float64, ComplexF32, ComplexF64)
        gemm!('N', 'N', TC(alpha), A, B, TC(beta), C)
    elseif TA == Float16 && TB == Float16 && TC in (Float16, Float32)
        gemmEx!('N', 'N', alpha, A, B, beta, C)
    else
        A_final = (TA == TC) ? A : TC.(A)
        B_final = (TB == TC) ? B : TC.(B)
        if TC in (Float32, Float64, ComplexF32, ComplexF64)
            gemm!('N', 'N', TC(alpha), A_final, B_final, TC(beta), C)
        else
            gemmEx!('N', 'N', alpha, A_final, B_final, beta, C)
        end
    end
end

"""
    gemm_recursive!(alpha, A::AbstractMatrix, B::AbstractMatrix, beta, C::AbstractMatrix)

Compute `C := alpha * A * B + beta * C` in place, for dense matrices on an NVIDIA or AMD GPU. This
method does not recurse: it makes one GEMM call, chosen by element type.

- Same-type `Float32`, `Float64`, `ComplexF32` or `ComplexF64`: `gemm!`.
- `Float16` `A` and `B` into a `Float16` or `Float32` `C`: `gemmEx!`.
- Other mixes: `A` and `B` are first converted to `eltype(C)`.

No transpose is applied. For a mixed-precision `C` use `gemm_recursive_mxp!`.
"""
function gemm_recursive!(alpha, A::AbstractMatrix, B::AbstractMatrix, beta, C::AbstractMatrix)
    _gemm_dispatch!(alpha, A, B, beta, C)
end


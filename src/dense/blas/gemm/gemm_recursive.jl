function gemm! end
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

Compute `C := alpha * A * B + beta * C` in place, for dense matrices on a GPU. This
method does not recurse: it makes one GEMM call, chosen by element type.

- Same-type `Float32`, `Float64`, `ComplexF32` or `ComplexF64`: `gemm!`.
- `Float16` `A` and `B` into a `Float16` or `Float32` `C`: `gemmEx!`.
- Other mixes: `A` and `B` are first converted to `eltype(C)`.

No transpose is applied. The method for a mixed-precision `C` is documented separately.
"""
function gemm_recursive!(alpha, A::AbstractMatrix, B::AbstractMatrix, beta, C::AbstractMatrix)
    _gemm_dispatch!(alpha, A, B, beta, C)
end


"""
    syrk_batched!(uplo, trans, alpha, A, beta, C)

Perform a batched symmetric rank-k update.

Two storage forms are supported:
- `AbstractArray{T,3}` for strided batches
- `AbstractVector` of matrices for pointer batches

Each batch entry applies

`C[i] := alpha * op(A[i]) * transpose(op(A[i])) + beta * C[i]`

where `op(A)` is determined by `trans`.

This is currently an internal `NextLA` API and is not part of the primary
exported surface.

## Notes
- If a backend does not provide a native batched SYRK kernel, `syrk_batched!`
  falls back to a loop of single-matrix [`syrk!`](@ref) calls. Metal is the one
  exception: both its strided and its vector paths go through
  [`gemm_batched!`](@ref) instead. On Metal that takes only the 3-D form, so
  the vector form throws `ArgumentError`.
- When any fallback is used, `syrk_batched!` emits `@warn` naming the layout.

# Examples
```jldoctest; filter = r"└ @ NextLA .*"
julia> using LinearAlgebra

julia> A = rand(1024, 512, 4); C = zeros(1024, 1024, 4);

julia> NextLA.syrk_batched!('L', 'N', 1.0, A, 0.0, C);   # on the CPU this loops syrk! and says so
┌ Warning: syrk_batched! has no native batched SYRK here; looping syrk!
│   backend = "Array{Float64, 3}"
│   layout = :strided
└ @ NextLA src/dense/blas/syrk/syrk_batched.jl

julia> all(LowerTriangular(C[:, :, i]) ≈ LowerTriangular(A[:, :, i] * A[:, :, i]') for i in 1:4)
true
```
"""
function syrk_batched!(uplo::Char,
                       trans::Char,
                       alpha,
                       A::AbstractArray{<:Any, 3},
                       beta,
                       C::AbstractArray{<:Any, 3})
    uplo, trans = uppercase(uplo), uppercase(trans)   # flags in either case, as BLAS and LAPACK take them
    size(A, 3) == size(C, 3) || size(A, 3) == 1 ||
        throw(DimensionMismatch("syrk_batched!: A and C batch sizes are incompatible"))
    @warn "syrk_batched! has no native batched SYRK here; looping syrk!" backend=string(typeof(A)) layout=:strided
    return _syrk_batched_fallback!(uplo, trans, alpha, A, beta, C)
end

function _syrk_batched_fallback!(uplo::Char,
                                 trans::Char,
                                 alpha,
                                 A::AbstractArray{<:Any, 3},
                                 beta,
                                 C::AbstractArray{<:Any, 3})
    batchA = size(A, 3)
    batchC = size(C, 3)

    for i in 1:batchC
        Ai = @view A[:, :, batchA == 1 ? 1 : i]
        Ci = @view C[:, :, i]
        syrk!(uplo, trans, alpha, Ai, beta, Ci)
    end

    return C
end

function syrk_batched!(uplo::Char,
                       trans::Char,
                       alpha,
                       A::AbstractVector{<:AbstractMatrix},
                       beta,
                       C::AbstractVector{<:AbstractMatrix})
    uplo, trans = uppercase(uplo), uppercase(trans)   # flags in either case, as BLAS and LAPACK take them
    length(A) == length(C) || throw(DimensionMismatch("syrk_batched!: matrix batches must have matching lengths"))
    @warn "syrk_batched! has no native batched SYRK here; looping syrk!" backend=string(typeof(A)) layout=:pointer
    return _syrk_batched_fallback!(uplo, trans, alpha, A, beta, C)
end

function _syrk_batched_fallback!(uplo::Char,
                                 trans::Char,
                                 alpha,
                                 A::AbstractVector{<:AbstractMatrix},
                                 beta,
                                 C::AbstractVector{<:AbstractMatrix})
    for i in eachindex(A, C)
        syrk!(uplo, trans, alpha, A[i], beta, C[i])
    end

    return C
end

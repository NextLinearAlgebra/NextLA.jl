# cuBLAS SYMM and SYR2K for the element types it takes. Other types (Float16)
# keep the portable kernels of src/kernels/blas3.jl.

function NextLA.symm!(side::Char, uplo::Char, alpha::Number, A::CUDA.StridedCuMatrix{T},
                      B::CUDA.StridedCuMatrix{T}, beta::Number,
                      C::CUDA.StridedCuMatrix{T}) where {T<:Union{Float32,Float64,ComplexF32,ComplexF64}}
    NextLA._symm_dims(side, uplo, A, B, C)
    return CUBLAS.symm!(side, uplo, T(alpha), A, B, T(beta), C)
end

function NextLA.syr2k!(uplo::Char, trans::Char, alpha::Number, A::CUDA.StridedCuMatrix{T},
                       B::CUDA.StridedCuMatrix{T}, beta::Number,
                       C::CUDA.StridedCuMatrix{T}) where {T<:Union{Float32,Float64,ComplexF32,ComplexF64}}
    NextLA._syr2k_dims(uplo, trans, A, B, C)
    return CUBLAS.syr2k!(uplo, trans, T(alpha), A, B, T(beta), C)
end

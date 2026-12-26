if isdefined(@__MODULE__, :AMDGPU)
    NextLA.trsm!(side::Char, uplo::Char, transa::Char, diag::Char, alpha, A::AMDGPU.StridedROCMatrix{T}, B::AMDGPU.StridedROCMatrix{T}) where T = AMDGPU.rocBLAS.trsm!(side, uplo, transa, diag, T.(alpha), A, B)
end

if isdefined(@__MODULE__, :AMDGPU)
    NextLA.trmm!(side::Char, uplo::Char, transa::Char, diag::Char, alpha, A::AMDGPU.StridedROCMatrix{T}, B::AMDGPU.StridedROCMatrix{T}, C::AMDGPU.StridedROCMatrix{T}) where T = AMDGPU.rocBLAS.trmm!(side, uplo, transa, diag, T.(alpha), A, B, C)
end

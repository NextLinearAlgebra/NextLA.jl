if isdefined(@__MODULE__, :AMDGPU)
    NextLA.gemm!(transA::Char, transB::Char, alpha::T, A::AMDGPU.StridedROCVecOrMat{T}, B::AMDGPU.StridedROCVecOrMat{T}, beta::T, C::AMDGPU.StridedROCVecOrMat{T}) where T = AMDGPU.rocBLAS.gemm!(transA, transB, alpha, A, B, beta, C)
end

if isdefined(@__MODULE__, :AMDGPU)
    NextLA.gemmEx!(transA::Char, transB::Char, alpha, A::AMDGPU.StridedROCVecOrMat, B::AMDGPU.StridedROCVecOrMat, beta, C::AMDGPU.StridedROCVecOrMat{T}) where T = AMDGPU.rocBLAS.gemm!(transA, transB, T.(alpha), T.(A), T.(B), T.(beta), C)
end


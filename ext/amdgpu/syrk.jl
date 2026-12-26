if isdefined(@__MODULE__, :AMDGPU)
    NextLA.syrk!(uplo::Char, trans::Char, alpha, A::AMDGPU.StridedROCVecOrMat{T}, beta, C::AMDGPU.StridedROCMatrix{T}) where T = AMDGPU.rocBLAS.syrk!(uplo, trans, T.(alpha), A, T.(beta), C)
end

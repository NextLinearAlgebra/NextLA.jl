if isdefined(@__MODULE__, :AMDGPU)
    NextLA.potrf!(uplo::Char, A::AMDGPU.StridedROCMatrix) = AMDGPU.rocSOLVER.potrf!(uplo, A)
end

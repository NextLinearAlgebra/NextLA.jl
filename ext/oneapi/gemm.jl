if isdefined(@__MODULE__, :oneAPI)
function NextLA.GEMM_ADD!(A, B, C::oneAPI.oneDeviceArray, scale::Float32=1.0f0)
    transA = A isa Transpose ? 'T' : 'N'
    transB = B isa Transpose ? 'T' : 'N'
    A_mat = A isa Transpose ? parent(A) : A
    B_mat = B isa Transpose ? parent(B) : B
    T_C = eltype(C)
    oneMKL.gemm!(transA, transB, T_C(scale), A_mat, B_mat, T_C(1.0), C)
end

function NextLA.GEMM_SUB!(C::oneAPI.oneDeviceArray, A, B, scale::Float32=1.0f0)
    transA = A isa Transpose ? 'T' : 'N'
    transB = B isa Transpose ? 'T' : 'N'
    A_mat = A isa Transpose ? parent(A) : A
    B_mat = B isa Transpose ? parent(B) : B
    T_C = eltype(C)
    oneMKL.gemm!(transA, transB, T_C(-scale), A_mat, B_mat, T_C(1.0), C)
end
end # Optional Intel backend; CUDA-only runs do not need oneAPI installed.

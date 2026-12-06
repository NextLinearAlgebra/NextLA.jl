const CUBLAS = CUDA.CUBLAS
# CUSOLVER is the solver library rather than BLAS, and nothing in the GEMM
# layer touches it; it arrives with the Cholesky work that first needs it.
const CUSOLVER = CUDA.CUSOLVER

@inline NextLA.SUBGROUP_SIZE(::Type{<:CUDA.CUDABackend}) = Val(32)
@inline NextLA.supports_pointer_batched(::Type{<:CUDA.CUDABackend}) = true

@inline _cublas_compute_type(::Type{Float16}) = CUBLAS.CUBLAS_COMPUTE_16F
@inline _cublas_compute_type(::Type{NextLA.BFloat16}) = CUBLAS.CUBLAS_COMPUTE_32F
@inline _cublas_compute_type(::Type{Float32}) = CUBLAS.CUBLAS_COMPUTE_32F
@inline _cublas_compute_type(::Type{Float64}) = CUBLAS.CUBLAS_COMPUTE_64F
@inline _cublas_compute_type(::Type{ComplexF32}) = CUBLAS.CUBLAS_COMPUTE_32F
@inline _cublas_compute_type(::Type{ComplexF64}) = CUBLAS.CUBLAS_COMPUTE_64F
@inline _cublas_compute_type(::Type{Int32}) = CUBLAS.CUBLAS_COMPUTE_32I

@inline _cublas_scalar_type(::Type{Float16}) = Float16
@inline _cublas_scalar_type(::Type{NextLA.BFloat16}) = Float32
@inline _cublas_scalar_type(::Type{Float32}) = Float32
@inline _cublas_scalar_type(::Type{Float64}) = Float64
@inline _cublas_scalar_type(::Type{ComplexF32}) = ComplexF32
@inline _cublas_scalar_type(::Type{ComplexF64}) = ComplexF64
@inline _cublas_scalar_type(::Type{Int32}) = Int32

function NextLA.gemm_signature_supported(::CUDA.CUDABackend,
                                         ::Type{TA}, ::Type{TB}, ::Type{TC},
                                         ::NextLA.GEMMCompute{T}) where {TA,TB,TC,T}
    return NextLA._tensor_core_gemm_supported(TA, TB, TC, T)
end

@inline NextLA.supports_bfloat16_grouped_gemm(::CUDA.CUDABackend) =
    CUDA.capability(CUDA.device()) >= v"8.0"

@inline NextLA.gemm_signature_supported(::CUDA.CUDABackend,
                                        ::Type{Float32}, ::Type{Float32}, ::Type{Float32},
                                        ::NextLA.TF32) = true

@inline function _unsafe_batch_strided(batch::AbstractVector{<:CUDA.StridedCuMatrix{T}}) where {T}
    return CUDA.CuArray(pointer.(batch))
end

@inline NextLA._build_batch_ptrs(batch::AbstractVector{<:CUDA.StridedCuMatrix}) =
    _unsafe_batch_strided(batch)

# cuBLAS and cuSOLVER take one leading dimension, so a view whose rows are not consecutive would be read
# and written at the wrong places; such arguments are copied to contiguous arrays and the results back.
_rowstrided(X) = stride(X, 1) != 1
_contig(X) = _rowstrided(X) ? copy(X) : X

# The vendor batched calls take every size and leading dimension from the first member: a batch whose
# members differ in size or stride, or have rows that are not consecutive, is done member by member.
_batch_uniform(Xs...) = all(X -> all(x -> size(x) == size(first(X)) && stride(x, 2) == stride(first(X), 2) && stride(x, 1) == 1, X), Xs)

# A device matrix behind a Transpose/Adjoint wrapper (or a view of one), with the cuBLAS flag that
# undoes the wrapper: (parent array, 'T' / 'C'), or (X, 'N') for anything else.
using LinearAlgebra: Transpose, Adjoint
_untrans(X::Transpose) = (parent(X), 'T')
_untrans(X::Adjoint) = (parent(X), 'C')
_untrans(X::SubArray{<:Any,2,<:Transpose}) = (view(parent(parent(X)), reverse(parentindices(X))...), 'T')
_untrans(X::SubArray{<:Any,2,<:Adjoint}) = (view(parent(parent(X)), reverse(parentindices(X))...), 'C')
_untrans(X) = (X, 'N')

NextLA._release!(x::CUDA.CuArray) = CUDA.unsafe_free!(x)
# The inverse: the wrapper again around a (possibly copied) parent.
_retrans(X, t::Char) = t == 'N' ? X : t == 'T' ? transpose(X) : adjoint(X)

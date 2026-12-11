# Kernel backends under the mixed-precision containers.
#
# The recursions over a container (Cholesky, SYRK, triangular solve) do their
# arithmetic through four dense operations: a product into a block, a rank-k
# update of a leaf, a triangular solve with a leaf, and the factorization of a
# leaf. With `DefaultKernels` those are the calls the routines have always
# made. With any other backend they go to that backend's `gemm!`, `syrk!`,
# `trsm!` and dense `potrf_recursive!`, so the container algorithm, the block
# precisions and the scaling are the same and only the kernels differ.

_flip_uplo(uplo::Char) = uplo == 'L' ? 'U' : 'L'

@inline _unwrap(A::Union{Transpose, Adjoint}) = ('T', parent(A))
@inline _unwrap(A::AbstractMatrix) = ('N', A)

# The backend for one product, from the storage type of its operands. A tile
# backend multiplies Float16 blocks in its FP16 mode (Float16 operands, Float32
# accumulation) whatever precision it was built with: that precision is for
# the Float32 blocks.
@inline _block_kernels(kb::AbstractKernelBackend, ::Type) = kb
@inline _block_kernels(kb::CuTileKernels, ::Type{Float16}) =
    CuTileKernels(:fp16, kb.tile, kb.flush, kb.leaf, kb.block, kb.trsm_leaf, kb.potrf_leaf)
_block_kernels(::LevelKernels, ::Type) = throw(ArgumentError(
    "LevelKernels is not supported under a mixed-precision container: the container's block " *
    "precisions already vary by level"))

# Operands of one type, and no Float64 beside a narrower destination or the
# reverse: the tile kernels take Float16 and Float32 together only as "Float16
# operands, wider accumulator". Widening is exact; narrowing to the
# destination is what the vendor path does on a device.
function _common_operands(A::AbstractMatrix, B::AbstractMatrix, ::Type{TC}) where {TC}
    TA, TB = eltype(A), eltype(B)
    W = promote_type(TA, TB)
    (W == Float64 || TC == Float64) && W != TC && (W = TC)
    return (TA == W ? A : W.(A), TB == W ? B : W.(B))
end

# C = alpha * A * B + beta * C; A or B may be a `transpose` wrapper.
_kgemm!(::DefaultKernels, alpha, A, B, beta, C) = _gemm_dispatch!(alpha, A, B, beta, C)
function _kgemm!(kb::AbstractKernelBackend, alpha, A, B, beta, C)
    tA, Ap = _unwrap(A)
    tB, Bp = _unwrap(B)
    Ap, Bp = _common_operands(Ap, Bp, eltype(C))
    NextLA.gemm!(_block_kernels(kb, eltype(Ap)), tA, tB, alpha, Ap, Bp, beta, C)
    return C
end

# C = alpha * A * transpose(B) + beta * C, the off-diagonal block of a rank-k update.
_kgemm_nt!(::DefaultKernels, alpha, A, B, beta, C) = _syrk_dispatch!(:GEMM, alpha, A, B, beta, C)
_kgemm_nt!(kb::AbstractKernelBackend, alpha, A, B, beta, C) =
    _kgemm!(kb, alpha, A, transpose(B), beta, C)

# The `uplo` triangle of C = alpha * A * transpose(A) + beta * C, C a dense leaf.
_ksyrk!(::DefaultKernels, uplo::Char, alpha, A, beta, C) = recsyrk!(alpha, A, beta, C; uplo=uplo)
function _ksyrk!(kb::AbstractKernelBackend, uplo::Char, alpha, A, beta, C)
    Ap, _ = _common_operands(A, A, eltype(C))
    NextLA.syrk!(_block_kernels(kb, eltype(Ap)), uplo, 'N', alpha, Ap, beta, C)
    return C
end

# Solve (func = 'S') or multiply (func = 'M') B in place by the `uplo` triangle
# of the dense leaf `block`, which may be a `transpose` wrapper; `uplo` is the
# triangle of the wrapper. The backends have no triangular multiply, so that
# stays on the recursive kernel.
_ktrxm_leaf!(::DefaultKernels, func::Char, side::Char, uplo::Char, diag::Char, block, B, threshold) =
    unified_rec(func, side, uplo, block, size(block, 1), B, threshold; unitdiag=(diag == 'U'))
function _ktrxm_leaf!(kb::AbstractKernelBackend, func::Char, side::Char, uplo::Char, diag::Char,
                      block, B, threshold)
    func == 'S' || return _ktrxm_leaf!(DefaultKernels(), func, side, uplo, diag, block, B, threshold)
    tr, P = _unwrap(block)
    NextLA.trsm!(_block_kernels(kb, eltype(P)), side, tr == 'T' ? _flip_uplo(uplo) : uplo, tr, diag,
                 one(eltype(B)), P, B)
    return B
end

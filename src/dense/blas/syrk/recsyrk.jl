export recsyrk!

# Recursive blocked symmetric rank-k update: C := alpha*A*Aᵀ + beta*C, split
# 2x2 and driven down to a vendor SYRK at the leaves. The off-diagonal block is
# not symmetric, so it takes a GEMM while the two diagonal blocks recurse.
#
# Source: vicki-development @ 694d019, by Vicki <vickicar@mit.edu>. Ported the
# same way recgemm.jl was, and for the same reasons:
#
#  - include("wrappers.jl") is not carried over. That file declares its own
#    gemm!, gemmEx!, potrf!, trsm!, trmm! and syrk! as thin CUBLAS/rocBLAS
#    wrappers behind a top-level `using CUDA` and `using AMDGPU`. The vendor
#    code now lives in ext/ as package extensions, those wrappers have no CPU
#    method at all, and four of the six names belong to other features.
#  - `using CUDA` goes with it, and `using StochasticRounding` was imported and
#    never referenced -- as on the branch's other files.
#  - _syrk_dispatch! was typed on CUDA.StridedCuArray, which is what made the
#    routine CUDA-only. It takes AbstractMatrix here and reaches the device
#    through syrk!/gemm!/gemmEx!, all of which dispatch per backend.
#
# The vendor-pinned siblings are worth a note: vicki-development-amd and its
# three relatives add separate AMDGPU and oneAPI methods to this file, and
# vicki-development-intel-v2 collapses those two into one AnyGPUArray method.
# None of that is needed once the vendor split lives in ext/, but -intel-v2 is
# the one place that generalisation was written down.
#
# The branch's GEMM calls, gemm!('N', 'T', alpha, A, B, beta, C), are kept as
# written: this package's gemm! has that BLAS-order form too
# (src/dense/blas/gemm/gemmEx.jl), forwarding to the output-first method with the second
# operand transposed -- the whole point of the off-diagonal update. 'T', not
# 'C': SYRK does not conjugate.

# Float16 storage, accumulated in Float32 and rounded once on store. gemmEx!
# does that on the CPU, CUDA and AMDGPU. oneAPI has no gemmEx!, so
# ext/oneapi/syrk.jl adds a method through gemm!, as the branch's
# recsyrk_dev.jl did with oneMKL.gemm!.
# A SYRK leaves the other triangle of C as it was; a GEMM writes all of it. So the
# half-precision SYRK computes the full product in a copy and stores back only the
# uplo triangle -- twice the arithmetic a triangular update needs and one copy of C,
# where there is no Float16 SYRK to call.
@inline _in_triangle(uplo::Char, i, j) = uplo == 'L' ? i >= j : i <= j

function _syrk_half_tri!(uplo::Char, alpha, A, beta, C)
    W = copy(C)
    _syrk_half_gemm!(alpha, A, A, beta, W)
    # one fused broadcast, so the mask is computed on the device, not as a host BitMatrix
    C .= ifelse.(_in_triangle.(uplo, axes(C, 1), axes(C, 2)'), W, C)
    return C
end

_syrk_half_gemm!(alpha, A, B, beta, C) =
    _half_gemm_ok(C) ? gemmEx!('N', 'T', alpha, A, B, beta, C; compute_type=Float32) :
                       _half_gemm_widened!('N', 'T', alpha, A, B, beta, C)   # Metal, oneAPI (B50)

# A Transpose/Adjoint, or a view of one: BLAS syrk! refuses it (its columns are not contiguous), so the mixed-type
# branch of _syrk_dispatch! copies it. Plain arrays and views of them are passed as they are.
_lazy_transposed(A) = A isa Union{Transpose, Adjoint} || (A isa SubArray && _lazy_transposed(parent(A)))

function _syrk_dispatch!(
    op::Symbol,
    alpha::Number, A::AbstractMatrix, B::AbstractMatrix, beta::Number, C::AbstractMatrix,
    uplo::Char='L'
)
    TC = eltype(C)
    TA = eltype(A)

    if op === :SYRK
        if TA == TC && TC in (Float32, Float64, ComplexF32, ComplexF64)
            syrk!(uplo, 'N', TC(alpha), A, TC(beta), C)
        elseif TA == Float16 && TC in (Float16, Float32)
            _syrk_half_tri!(uplo, alpha, A, beta, C)
        else
            # A and C differ in type: compute in the wider of the two (at least Float32), as the other branches
            # (#2's recsyrk.jl, #4/#7's ext/cuda/syrk.jl; user, 2026-12-03). Widening is exact, so only the result
            # is rounded, once, on the copy back; the other triangle of C goes out and back unchanged.
            W = promote_type(Float32, TA, TC)
            # A transposed A (a Transpose/Adjoint or a view of one) is copied: BLAS takes only contiguous columns.
            A_W = TA == W && !_lazy_transposed(A) ? A : W.(A)
            C_W = TC == W ? C : W.(C)
            syrk!(uplo, 'N', W(alpha), A_W, W(beta), C_W)
            C_W === C || copyto!(C, C_W)
        end

    elseif op === :GEMM
        TB = eltype(B)
        if TA == TB == TC && TC in (Float32, Float64, ComplexF32, ComplexF64)
            gemm!('N', 'T', TC(alpha), A, B, TC(beta), C)
        elseif TA == Float16 && TB == Float16 && TC in (Float16, Float32)
            _syrk_half_gemm!(alpha, A, B, beta, C)
        else
            # Mixed types: a GEMM in the widest of them (at least Float32), C rounded once on the copy back, as #7.
            W = promote_type(Float32, TA, TB, TC)
            A_W = TA == W ? A : W.(A)
            B_W = TB == W ? B : W.(B)
            C_W = TC == W ? C : W.(C)
            gemm!('N', 'T', W(alpha), A_W, B_W, W(beta), C_W)
            C_W === C || copyto!(C, C_W)
        end
    end
end

"""
    _recsyrk_impl!(alpha, A, beta, C, threshold, uplo; parallel)

Internal implementation for nested recursive symmetric rank-k updates of the `uplo`
triangle of `C`.
Recursively divides matrices into sub-blocks and applies updates in-place,
falling back to standard hardware routines using the dispatch helper at the
base case.
"""
function _recsyrk_impl!(
    alpha::Number, A::AbstractMatrix, beta::Number, C::AbstractMatrix,
    threshold::Int, uplo::Char='L'; parallel::Bool
)
    n = size(C, 1)
    if n <= threshold
        _syrk_dispatch!(:SYRK, alpha, A, A, beta, C, uplo)
        return
    end

    n1 = _rec_split(n)
    m = size(A, 2)

    A1 = @view A[1:n1, 1:m]; A2 = @view A[n1+1:end, 1:m]
    C11 = @view C[1:n1, 1:n1]; C22 = @view C[n1+1:end, n1+1:end]

    # The off-diagonal block of the stored triangle: A2 * A1ᵀ below, A1 * A2ᵀ above.
    if uplo == 'L'
        _syrk_dispatch!(:GEMM, alpha, A2, A1, beta, @view C[n1+1:end, 1:n1])
    else
        _syrk_dispatch!(:GEMM, alpha, A1, A2, beta, @view C[1:n1, n1+1:end])
    end

    if parallel
        @sync begin
            @async _recsyrk_impl!(alpha, A1, beta, C11, threshold, uplo, parallel=false)
            @async _recsyrk_impl!(alpha, A2, beta, C22, threshold, uplo, parallel=false)
        end
    else
        _recsyrk_impl!(alpha, A1, beta, C11, threshold, uplo, parallel=false)
        _recsyrk_impl!(alpha, A2, beta, C22, threshold, uplo, parallel=false)
    end
end

const RECSYRK_PARALLEL_THRESHOLD = 4096

"""
    recsyrk!(alpha, A, beta, C, threshold=256; uplo='L')

Performs an in-place, nested recursive block symmetric rank-k update
(`C = alpha*A*Aᵀ + beta*C`), writing the `uplo` triangle, `'L'` or `'U'`. Falls back
to standard hardware routines using the dispatch helper at the specified base case
threshold.

# Examples
```jldoctest
julia> using LinearAlgebra

julia> A = rand(1024, 512); C = zeros(1024, 1024);

julia> recsyrk!(1.0, A, 0.0, C; uplo='U');

julia> UpperTriangular(C) ≈ UpperTriangular(A * A')
true
```
"""
function recsyrk!(
    alpha::Number, A::AbstractMatrix, beta::Number, C::AbstractMatrix, threshold::Int=256;
    uplo::Char='L'
)
    uplo = uppercase(uplo)   # flags in either case, as BLAS and LAPACK take them
    uplo in ('L', 'U') || throw(ArgumentError("uplo must be 'L' or 'U', got '$uplo'"))
    isempty(C) && (size(A, 1) == size(C, 1) == size(C, 2) ||
        throw(DimensionMismatch("recsyrk!: A has $(size(A, 1)) rows, C is $(size(C, 1))×$(size(C, 2))")); return C)   # n = 0: nothing to update
    # Spawn when C has more than RECSYRK_PARALLEL_THRESHOLD rows, as vicki-development's recsyrk! does.
    should_parallelize = size(C, 1) > RECSYRK_PARALLEL_THRESHOLD
    _recsyrk_impl!(alpha, A, beta, C, threshold, uplo, parallel=should_parallelize)
    return C
end

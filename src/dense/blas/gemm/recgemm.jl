export recgemm!

# Recursive GEMM over the mixed-precision containers in src/mxp/.
#
# Source: vicki-development @ 694d019, by Vicki <vickicar@mit.edu>. Only the
# three routines below are taken; the branch file also began with
# include("wrappers.jl"), which is not carried over. That file declares its own
# gemm!, gemmEx!, potrf!, trsm!, trmm! and syrk! as thin CUBLAS/rocBLAS
# wrappers behind a top-level `using CUDA` and `using AMDGPU`. It cannot be
# used here: the vendor code now lives in ext/ as package extensions, those
# wrappers have no CPU method at all, and four of the six names belong to other
# features.
#
# The two gemm! call sites are therefore adapted to the signature this package
# provides, gemm!(C, A, B, alpha, beta) in gemmEx.jl, rather than the BLAS
# argument order the branch used. Both calls pass 'N', 'N', so no transpose is
# lost. The gemmEx! calls are unchanged — that signature already is BLAS-ordered
# here and matches verbatim.
#
# The branch's second recgemm! method dispatches on FullMixedPrec, so it does
# not live here: mixed precision owns its own tree under src/mxp/, one folder
# per feature, and that method arrives with it. This file is the dense half and
# depends on nothing above it.

# A transposed (for a real type, also an adjoint) operand as a BLAS flag on its parent.
_gemm_flag(X::Union{Transpose{<:Real}, Adjoint{<:Real}}) = ('T', parent(X))
_gemm_flag(X::AbstractMatrix) = ('N', X)

# Metal and oneAPI refuse gemmEx! (B50). There a Float16 x Float16 product is formed in Float32 instead: the
# operands widened (exact), one Float32 gemm!, C rounded once on store -- the sums gemmEx! gives elsewhere.
function _half_gemm_widened!(tA::Char, tB::Char, alpha, A, B, beta, C)
    # alpha = 0 reads neither A nor B (an Inf there would give 0 * Inf = NaN), as gemmEx! on the CPU
    iszero(alpha) && return iszero(beta) ? fill!(C, zero(eltype(C))) : (C .= Float32(beta) .* C)
    W = eltype(C) === Float32 ? C : iszero(beta) ? similar(C, Float32) : Float32.(C)
    gemm!(tA, tB, Float32(alpha), Float32.(A), Float32.(B), Float32(beta), W)
    W === C || (C .= W)
    return C
end

# The compute type is stated rather than inferred. Inferred from the storage,
# a Float16 triple would accumulate in Float16.
# Float32 is the accumulation _tensor_core_gemm_supported blesses for Float16
# and BFloat16 storage on both CUDA and AMDGPU, and it is what the CPU wants
# anyway: wider than the storage, rounded once on store.
# Complex is admitted alongside the real types. Without it a complex triple falls
# to the else branch below, which states compute_type=Float32 -- and Float32.(A)
# on a complex matrix is an InexactError, so recgemm! did not work on complex at
# all. mul! handles it; nothing else in the library is real-only.
function _gemm_dispatch!(alpha, A::AbstractMatrix, B::AbstractMatrix, beta, C::AbstractMatrix)
    TA, TB, TC = eltype(A), eltype(B), eltype(C)

    if TA == TB == TC && TC in (Float32, Float64, ComplexF32, ComplexF64)
        gemm!(C, A, B, TC(alpha), TC(beta))
    elseif TA == Float16 && TB == Float16 && TC in (Float16, Float32)
        _half_gemm_ok(C) || return _half_gemm_widened!('N', 'N', alpha, A, B, beta, C)   # Metal, oneAPI (B50)
        # A transposed operand goes to gemmEx! as a 'T' flag on its parent: the vendor methods take plain arrays
        # only (B48: a transposed Float16 CuArray block had no CUDA method), and cuBLAS and rocBLAS transpose natively.
        (tA, A), (tB, B) = _gemm_flag(A), _gemm_flag(B)
        gemmEx!(tA, tB, alpha, A, B, beta, C; compute_type=Float32)
    else
        # Converting the operands to the destination type first throws away
        # precision the destination never needed to lose: Float32 operands into
        # a Float16 C were rounded to Float16 and only then multiplied. Widen
        # instead -- accumulate at least as wide as the operands and round once,
        # on store, which is what gemmEx! does natively.
        W = promote_type(TA, TB)
        if TC in (Float32, Float64, ComplexF32, ComplexF64) && promote_type(W, TC) == TC
            # C is at least as wide as both operands (Float32 into Float64, or a
            # Float32 operand beside a Float64 one into Float64). Widening is
            # exact, so convert whichever operand differs from C and make one
            # call in C's type. Passing mixed types on instead sends mul! to
            # Julia's generic loop rather than BLAS -- 10x slower at n=1024 for
            # Float32 x Float64 -- and computing in W gave the result only W's
            # accuracy, while cuBLAS refuses a Float64 C under Float32 compute.
            gemm!(C, TA == TC ? A : TC.(A), TB == TC ? B : TC.(B), TC(alpha), TC(beta))
        else
            # C is narrower than the operands (Float64 into Float32, Float32 into
            # Float16). The CPU accumulates at the operands' width and rounds
            # once on store. cuBLAS refuses those pairings (NOT_SUPPORTED), so a
            # device rounds the operands to C's type first and takes the
            # same-type or Float16 arm, as vicki-development did.
            if promote_type(W, TC) != TC && !(get_backend(C) isa KernelAbstractions.CPU)
                return _gemm_dispatch!(alpha, TC.(A), TC.(B), beta, C)
            end
            # Accumulate in at least Float32: BFloat16 and Float8 carry too few
            # bits to hold a running sum, as Float16 does.
            _half_gemm_ok(C) || return _half_gemm_widened!('N', 'N', alpha, A, B, beta, C)   # Metal, oneAPI (B50)
            gemmEx!('N', 'N', alpha, A, B, beta, C;
                    compute_type=promote_type(W, Float32))
        end
    end
end

"""
    recgemm!(alpha, A::AbstractMatrix, B::AbstractMatrix, beta, C::AbstractMatrix) -> C

Compute `C := alpha * A * B + beta * C` in place, for dense matrices. This
method does not recurse: it makes one GEMM call, chosen by element type.

- Same-type `Float32`, `Float64`, `ComplexF32` or `ComplexF64`: [`gemm!`](@ref).
- `Float16` `A` and `B` into a `Float16` or `Float32` `C`: [`gemmEx!`](@ref)
  with a `Float32` sum. On Metal and oneAPI, which have no `gemmEx!`, the same
  sum comes from one `Float32` [`gemm!`](@ref) on widened copies.
- Other mixes: when `C` is at least as wide as `A` and `B`, the operands are
  widened to `eltype(C)` and passed to `gemm!`. Otherwise `gemmEx!` sums in at
  least `Float32` and rounds once on store. On a GPU, when `C` is narrower
  than `A` and `B`, they are first rounded to `eltype(C)`.

No transpose is applied. Sizes that do not fit throw `DimensionMismatch`. The
method for a mixed-precision `C` is documented separately.
"""
function recgemm!(alpha, A::AbstractMatrix, B::AbstractMatrix, beta, C::AbstractMatrix)
    _gemm_dispatch!(alpha, A, B, beta, C)
end

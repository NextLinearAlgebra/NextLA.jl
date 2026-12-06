# Symmetric rank-k update on CUDA.
#
# Source: origin/pr/19, by Alessandro <axelcar482@gmail.com>, carved out of
# that branch's monolithic ext/NextLACUDAExt.jl into this repo's per-backend
# ext layout. Only the @warn wording differs, for the reason in
# src/dense/blas/syrk/syrk.jl.
#
# CUBLAS has no batched SYRK entry point, so both batch layouts loop single
# syrk! calls rather than dispatching natively. That is a library gap, not an
# oversight here; see KNOWN_ISSUES.md.

function NextLA.syrk!(uplo::Char,
                      trans::Char,
                      alpha,
                      A::CUDA.StridedCuMatrix{<:Any},
                      beta,
                      C::CUDA.StridedCuMatrix{<:Any})
    uplo, trans = uppercase(uplo), uppercase(trans)   # flags in either case, as BLAS and LAPACK take them
    trans in ('N', 'T', 'C') || throw(ArgumentError("Unsupported transpose flag `$trans`"))   # the vendor wrapper reads any other as 'T'
    if _rowstrided(A) || _rowstrided(C)
        Cc = _contig(C)
        CUBLAS.syrk!(uplo, trans, alpha, _contig(A), beta, Cc)
        Cc === C || (C .= Cc)
        return C
    end
    return CUBLAS.syrk!(uplo, trans, alpha, A, beta, C)
end

function NextLA.syrk_batched!(uplo::Char,
                              trans::Char,
                              alpha,
                              A::AbstractVector{<:CUDA.CuArray{<:Any,2}},
                              beta,
                              C::AbstractVector{<:CUDA.CuArray{<:Any,2}})
    uplo, trans = uppercase(uplo), uppercase(trans)   # flags in either case, as BLAS and LAPACK take them
    @warn "syrk_batched! has no native batched SYRK here; looping syrk!" backend = "CUDA" layout = :pointer
    return NextLA._syrk_batched_fallback!(uplo, trans, alpha, A, beta, C)
end

function NextLA.syrk_batched!(uplo::Char,
                              trans::Char,
                              alpha,
                              A::CUDA.StridedCuArray{<:Any,3},
                              beta,
                              C::CUDA.StridedCuArray{<:Any,3})
    uplo, trans = uppercase(uplo), uppercase(trans)   # flags in either case, as BLAS and LAPACK take them
    @warn "syrk_batched! has no native batched SYRK here; looping syrk!" backend = "CUDA" layout = :strided
    return NextLA._syrk_batched_fallback!(uplo, trans, alpha, A, beta, C)
end


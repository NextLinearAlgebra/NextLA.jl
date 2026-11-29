function NextLA.gemmEx!(transA::Char,
                        transB::Char,
                        alpha,
                        A::oneAPI.oneArray{<:Any, 2},
                        B::oneAPI.oneArray{<:Any, 2},
                        beta,
                        C::oneAPI.oneArray{<:Any, 2};
                        compute_type::Type = NextLA.default_compute_type(alpha, A, B, beta, C))
    throw(ArgumentError("NextLA.gemmEx! is not supported on oneAPI"))
end

function NextLA.gemm_batched!(transA::Char,
                              transB::Char,
                              alpha,
                              A::AbstractVector{<:oneAPI.oneArray{<:Any,2}},
                              B::AbstractVector{<:oneAPI.oneArray{<:Any,2}},
                              beta,
                              C::AbstractVector{<:oneAPI.oneArray{<:Any,2}})
    transA, transB = uppercase(transA), uppercase(transB)   # BLAS takes either case
    NextLA._check_batch_lengths(A, B, C)
    oneMKL.gemm_batched!(transA, transB, alpha, A, B, beta, C)
    return C
end

function NextLA.gemm_batched!(transA::Char,
                              transB::Char,
                              alpha,
                              A::oneAPI.oneStridedArray{<:Any,3},
                              B::oneAPI.oneStridedArray{<:Any,3},
                              beta,
                              C::oneAPI.oneStridedArray{<:Any,3})
    transA, transB = uppercase(transA), uppercase(transB)   # BLAS takes either case
    # Every other backend validates the batch shape before handing it to the
    # vendor; this one did not, so a mismatched batch reached oneMKL as an
    # opaque failure instead of a DimensionMismatch naming the sizes.
    NextLA._check_batch_dims(A, B, C)
    oneMKL.gemm_strided_batched!(transA, transB, alpha, A, B, beta, C)
    return C
end

function NextLA.gemmEx_batched!(transA::Char,
                                transB::Char,
                                alpha,
                                A::AbstractVector{<:oneAPI.oneArray{<:Any, 2}},
                                B::AbstractVector{<:oneAPI.oneArray{<:Any, 2}},
                                beta,
                                C::AbstractVector{<:oneAPI.oneArray{<:Any, 2}};
                                compute_type::Type = NextLA.default_compute_type(alpha, A, B, beta, C))
    transA, transB = uppercase(transA), uppercase(transB)   # BLAS takes either case
    r = NextLA._try_same_type_batched!(transA, transB, alpha, A, B, beta, C, compute_type)
    r === nothing || return r
    throw(ArgumentError("NextLA.gemmEx_batched! mixed-type batched GEMM is not supported on oneAPI"))
end

function NextLA.gemmEx_batched!(transA::Char,
                                transB::Char,
                                alpha,
                                A::oneAPI.oneStridedArray{<:Any, 3},
                                B::oneAPI.oneStridedArray{<:Any, 3},
                                beta,
                                C::oneAPI.oneStridedArray{<:Any, 3};
                                compute_type::Type = NextLA.default_compute_type(alpha, A, B, beta, C))
    transA, transB = uppercase(transA), uppercase(transB)   # BLAS takes either case
    r = NextLA._try_same_type_batched!(transA, transB, alpha, A, B, beta, C, compute_type)
    r === nothing || return r
    throw(ArgumentError("NextLA.gemmEx_batched! mixed-type batched GEMM is not supported on oneAPI"))
end

function NextLA.gemm_batched!(transA::Char,
                              transB::Char,
                              alpha,
                              Aptrs::oneAPI.oneArray,
                              Aref::AbstractMatrix,
                              Bptrs::oneAPI.oneArray,
                              Bref::AbstractMatrix,
                              beta,
                              Cptrs::oneAPI.oneArray,
                              Cref::AbstractMatrix,
                              batch_count::Integer)
    transA, transB = uppercase(transA), uppercase(transB)   # BLAS takes either case
    throw(ArgumentError("NextLA.gemm_batched! pointer-batched GEMM is not supported on oneAPI"))
end

function NextLA.gemmEx_batched!(transA::Char,
                                transB::Char,
                                alpha,
                                Aptrs::oneAPI.oneArray,
                                Aref::AbstractMatrix,
                                Bptrs::oneAPI.oneArray,
                                Bref::AbstractMatrix,
                                beta,
                                Cptrs::oneAPI.oneArray,
                                Cref::AbstractMatrix,
                                batch_count::Integer;
                                compute_type::Type = NextLA.default_compute_type(alpha, Aref, Bref, beta, Cref))
    transA, transB = uppercase(transA), uppercase(transB)   # BLAS takes either case
    throw(ArgumentError("NextLA.gemmEx_batched! pointer-batched mixed-type GEMM is not supported on oneAPI"))
end

# gemmEx! is refused here: recgemm! keeps wider operands wide, Float16 products go to _half_gemm_widened! (B50).
NextLA._half_gemm_ok(::oneAPI.oneAPIBackend) = false

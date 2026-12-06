function NextLA.potrf_batched!(uplo::Char,
                              Av::AbstractVector{<:CUDA.StridedCuMatrix{T}}) where {T}
    uplo = uppercase(uplo)   # flags in either case, as BLAS and LAPACK take them
    isempty(Av) && return Av, Cint[]   # an empty batch: nothing to factor
    # Members of different sizes: one factorization each (the batched call reads Av[1]'s size).
    T <: Union{Float32, Float64, ComplexF32, ComplexF64} && !all(A -> size(A) == size(first(Av)), Av) &&
        return Av, Cint[Cint(last(NextLA.potrf!(uplo, A))) for A in Av]
    eltype(Av) <: CUDA.CuArray && return CUSOLVER.potrfBatched!(uplo, Av)

    # CUSOLVER's batched-pointer path (`unsafe_batch`) only accepts literal
    # CuArray elements. A CUDA.jl view collapses to one only when contiguous;
    # a non-full-width slice of a padded workspace arena (e.g. ARA's
    # fixed-width Cholesky scratch) stays a lazy SubArray, so materialize a
    # compact copy, factorize it, and write the factors back into `Av`.
    Ac = CUDA.CuArray.(Av)
    _, info = CUSOLVER.potrfBatched!(uplo, Ac)
    foreach(copyto!, Av, Ac)
    return Av, info
end

function NextLA.potrf_batched!(uplo::Char,
                               A::CUDA.StridedCuArray{T,3}) where {T}
    uplo = uppercase(uplo)   # flags in either case, as BLAS and LAPACK take them
    Av = [@view A[:, :, bid] for bid in axes(A, 3)]
    _, info = NextLA.potrf_batched!(uplo, Av)   # the slices are views of A, so A holds the factors
    return A, info                              # (A, status), as the CPU and AMDGPU methods and the docstring
end

function NextLA.potrf!(uplo::Char, A::CUDA.StridedCuMatrix{T}) where {T<:Union{Float32,Float64,ComplexF32,ComplexF64}}
    uplo = uppercase(uplo)   # flags in either case, as BLAS and LAPACK take them
    NextLA._potrf_dims(uplo, A)
    if _rowstrided(A)
        Ac = copy(A)
        _, info = CUSOLVER.potrf!(uplo, Ac)
        A .= Ac
        return A, info
    end
    return CUSOLVER.potrf!(uplo, A)
end

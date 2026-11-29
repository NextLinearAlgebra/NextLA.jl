# NextLAMatrix (src/dense/core/NextLAMatrix.jl): a wrapper of a host Matrix with BLAS methods forwarded to it.

_nlm(A) = NextLAMatrix{eltype(A)}(A)

cpu_wanted() && @testset "NextLAMatrix [CPU]" begin
    # Size, length and indexing read and write the wrapped matrix itself.
    @testset "container, $T" for T in test_types((Float16, TEST_TYPES...))
        A = rand(T, 5, 3)
        M = _nlm(A)
        @test M.data === A
        @test size(M) == (5, 3) && size(M, 1) == 5 && size(M, 2) == 3 && length(M) == 15
        @test M[2, 3] == A[2, 3] && M[7] == A[7]
        M[2, 3] = T(7); M[1] = T(5)
        @test A[2, 3] == T(7) && A[1] == T(5)
        @test_throws BoundsError M[6, 1]
    end

    # The forwarded BLAS calls give exactly what BLAS gives on the raw matrices.
    @testset "BLAS wrappers, $T" for T in test_types(TEST_TYPES)
        A, B, C = rand(T, 4, 4), rand(T, 4, 4), rand(T, 4, 4)
        y = copy(B); BLAS.axpy!(T(2), _nlm(copy(A)), _nlm(y))
        @test y == reshape(BLAS.axpy!(T(2), vec(copy(A)), vec(copy(B))), 4, 4)
        c = copy(C); BLAS.gemm!('N', 'T', T(2), _nlm(A), _nlm(B), T(0.5), _nlm(c))
        @test c == BLAS.gemm!('N', 'T', T(2), A, B, T(0.5), copy(C))
        c = copy(C); BLAS.syrk!('U', 'N', T(2), _nlm(A), T(0.5), _nlm(c))
        @test c == BLAS.syrk!('U', 'N', T(2), A, T(0.5), copy(C))
        c = copy(C); BLAS.syr2k!('U', 'N', T(2), _nlm(A), _nlm(B), T(0.5), _nlm(c))
        @test c == BLAS.syr2k!('U', 'N', T(2), A, B, T(0.5), copy(C))
        if T <: Complex
            c = copy(C); BLAS.herk!('U', 'N', real(T)(2), _nlm(A), real(T)(0.5), _nlm(c))
            @test c == BLAS.herk!('U', 'N', real(T)(2), A, real(T)(0.5), copy(C))
            c = copy(C); BLAS.her2k!('U', 'N', T(2), _nlm(A), _nlm(B), real(T)(0.5), _nlm(c))
            @test c == BLAS.her2k!('U', 'N', T(2), A, B, real(T)(0.5), copy(C))
        end
    end

    # gemv!, trmm! and trsm! have no NextLAMatrix wrapper (the old ones could not work, B42).
    @testset "no gemv!, trmm!, trsm! wrappers" begin
        @test all(f -> !any(m -> m.module === NextLA, methods(f)), (BLAS.gemv!, BLAS.trmm!, BLAS.trsm!))
    end

    @testset "the plain constructor" begin
        A = rand(Float32, 3, 3)
        @test NextLAMatrix(A) isa NextLAMatrix{Float32} && NextLAMatrix(A).data === A
    end

    @testset "Float16 has no BLAS" begin
        @test_throws MethodError BLAS.gemm!('N', 'N', Float16(1), _nlm(rand(Float16, 3, 3)), _nlm(rand(Float16, 3, 3)), Float16(0), _nlm(zeros(Float16, 3, 3)))
    end
end

# The wrapped matrix is a host Matrix: a device array is refused.
for (backend_name, ArrayType, synchronize) in available_backends()
    backend_name == "CPU" && continue
    @testset "NextLAMatrix refuses a device array [$backend_name]" begin
        @test_throws MethodError NextLAMatrix{Float32}(ArrayType(rand(Float32, 3, 3)))
    end
end

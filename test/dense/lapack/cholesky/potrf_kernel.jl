# cholesky_lower! (src/dense/lapack/cholesky/potrf_kernel.jl): unblocked Cholesky in one work-group.

test_params(n = "order of A")   # the number options it takes (--params)

_cholk_spd(T, n) = (R = rand(T, n, n) .- T(0.5); S = R * R' + T(n) * I; (S + S') / 2)

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "CHOLESKY_LOWER [$backend_name]" begin
        # Factor within dpot01's ratio, upper triangle zeroed; n past the 512 threads too.
        @testset "$T, n=$n" for T in backend_types(ArrayType, (Float16, Float32, Float64)), n in test_values(:n, (1, 2, 7, 33, 100, 513, 700))
            A0 = _cholk_spd(T, n)
            Ad = ArrayType(copy(A0))
            @test NextLA.cholesky_lower!(Ad) === Ad
            synchronize(Ad)
            @test chol_ratio(Ad, 'L', A0; eps=eps(T)) <= LAPACK_TEST_THRESHOLD
            @test all(iszero, triu(Array(Ad), 1))
        end

        # A view inside a larger matrix: only the view changes.
        @testset "a view" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A0 = _cholk_spd(T, 10)
            Big = zeros(T, 12, 13)
            Big[2:11, 3:12] .= A0
            Bd = ArrayType(copy(Big))
            NextLA.cholesky_lower!(view(Bd, 2:11, 3:12))
            synchronize(Bd)
            B = Array(Bd)
            @test chol_ratio(B[2:11, 3:12], 'L', A0; eps=eps(T)) <= LAPACK_TEST_THRESHOLD
            outside = trues(12, 13); outside[2:11, 3:12] .= false
            @test B[outside] == Big[outside]
        end

        # A matrix that is not positive definite throws PosDefException at its first bad pivot; the device stays usable.
        @testset "not positive definite, $T, minor $k of $n" for T in backend_types(ArrayType, (Float16, Float32, Float64)), (n, k) in ((8, 5), (600, 520))
            S = Matrix{T}(I, n, n); S[k, k] = -1
            @test_throws LinearAlgebra.PosDefException(k) NextLA.cholesky_lower!(ArrayType(S))
            A0 = _cholk_spd(T, 33)
            @test chol_ratio(NextLA.cholesky_lower!(ArrayType(copy(A0))), 'L', A0; eps=eps(T)) <= LAPACK_TEST_THRESHOLD
        end

        @testset "n = 0 factors nothing" begin
            @test size(NextLA.cholesky_lower!(ArrayType(zeros(Float32, 0, 0)))) == (0, 0)
        end

        @testset "rejects a non-square matrix" begin
            @test_throws DimensionMismatch NextLA.cholesky_lower!(ArrayType(rand(supports_float64(ArrayType) ? Float64 : Float32, 4, 5)))
        end
    end
end

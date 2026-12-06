# SYRK_KERNEL! (src/dense/blas/syrk/syrk_kernel.jl): tiled SYRK on every backend and type; the alpha = 0 part of B23 untested.

test_params(n = "order of C", k = "columns of A")   # the number options it takes (--params)

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "SYRK_KERNEL [$backend_name]" begin
        @testset "$T, uplo=$uplo, trans=$trans" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)),
                uplo in test_flags(:uplo, ('L', 'U')), trans in test_flags(:trans, ('N', 'T'))
            for n in test_values(:n, (1, 31, 33, 100)), k in test_values(:k, (0, 1, 33))
                A0 = trans == 'N' ? rand(T, n, k) : rand(T, k, n)
                C0 = rand(T, n, n)
                Cd = ArrayType(copy(C0))
                @test NextLA.SYRK_KERNEL!(uplo, trans, T(1.5), ArrayType(A0), T(0.5), Cd) === Cd
                synchronize(Cd)
                @test syrk_ratio(Cd, uplo, trans, 1.5, A0, 0.5, C0; eps=Float64(eps(real(T)))) <= BLAS_TEST_THRESHOLD
                @test other_triangle(uplo, Cd) == other_triangle(uplo, C0)
            end
        end

        @testset "lower-case flags" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A0, C0 = rand(T, 2, 4), rand(T, 4, 4)
            Cd = ArrayType(copy(C0))
            NextLA.SYRK_KERNEL!('l', 't', one(T), ArrayType(A0), one(T), Cd)
            synchronize(Cd)
            @test syrk_ratio(Cd, 'L', 'T', 1, A0, 1, C0; eps=eps(T)) <= BLAS_TEST_THRESHOLD
            @test other_triangle('L', Cd) == other_triangle('L', C0)
        end

        # A view with rows two apart and C inside a larger matrix: only the view changes.
        @testset "views, $T" for T in backend_types(ArrayType, TEST_TYPES)
            Ap, Cp = rand(T, 12, 3), rand(T, 8, 8)
            Ad, Cd = ArrayType(copy(Ap)), ArrayType(copy(Cp))
            NextLA.SYRK_KERNEL!('U', 'N', T(1.5), view(Ad, 1:2:12, :), T(0.5), view(Cd, 2:7, 2:7))
            synchronize(Cd)
            C = Array(Cd)
            @test syrk_ratio(C[2:7, 2:7], 'U', 'N', 1.5, Ap[1:2:12, :], 0.5, Cp[2:7, 2:7]; eps=eps(real(T))) <= BLAS_TEST_THRESHOLD
            outside = trues(8, 8); outside[2:7, 2:7] .= false
            @test C[outside] == Cp[outside]
            @test tril(C[2:7, 2:7], -1) == tril(Cp[2:7, 2:7], -1)
        end

        @testset "n = 0" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            @test NextLA.SYRK_KERNEL!('L', 'N', one(T), ArrayType(rand(T, 0, 3)), zero(T), ArrayType(rand(T, 0, 0))) isa AbstractMatrix
        end

        # beta = 0 never reads C (NaN there stays out); Float16 sums in Float32 and rounds once; k = 1024 to 4096.
        @testset "beta = 0, k = $k, $T" for T in backend_types(ArrayType, (Float16, Float32)), k in (1024, 2048, 4096)
            n = 64
            A0 = rand(T, n, k)   # positive entries: the running sums grow, so a Float16 sum loses digits
            Cd = ArrayType(fill(T(NaN), n, n))
            NextLA.SYRK_KERNEL!('L', 'N', one(T), ArrayType(A0), zero(T), Cd)
            synchronize(Cd)
            Af = Float64.(A0)
            ref = tril(Af * Af')
            got = tril(Float64.(Array(Cd)))
            tol = T === Float16 ? eps(Float16) + k * eps(Float32) : (k + 1) * eps(Float32)
            @test all(isfinite, got) && all(abs.(got .- ref) .<= tol .* ref)
        end

        @testset "rejects bad arguments" begin
            A = ArrayType(rand(Float32, 8, 4))
            C = ArrayType(rand(Float32, 8, 8))
            @test_throws ArgumentError NextLA.SYRK_KERNEL!('X', 'N', 1f0, A, 0f0, C)
            @test_throws ArgumentError NextLA.SYRK_KERNEL!('L', 'X', 1f0, A, 0f0, C)
            @test_throws ArgumentError NextLA.SYRK_KERNEL!('L', 'C', 1f0, A, 0f0, C)
            @test_throws DimensionMismatch NextLA.SYRK_KERNEL!('L', 'N', 1f0, A, 0f0, ArrayType(rand(Float32, 8, 4)))
            @test_throws DimensionMismatch NextLA.SYRK_KERNEL!('L', 'N', 1f0, A, 0f0, ArrayType(rand(Float32, 4, 4)))
        end
    end
end

# potrf! (src/dense/lapack/cholesky/potrf.jl): LAPACK on the CPU, cuSOLVER/rocSOLVER on a GPU.

test_params(n = "order of A")   # the number options it takes (--params)

_potrf_spd(T, n) = (R = rand(T, n, n) .- T(0.5); S = R * R' + T(n) * I; (S + S') / 2)
# Float16 built in Float32 and rounded (Float16 matmul is slow).
_potrf_spd16(T, n) = T === Float16 ? Float16.(_potrf_spd(Float32, n)) : _potrf_spd(T, n)

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "POTRF [$backend_name]" begin
        # Factor within dpot01's ratio; the other triangle unchanged.
        @testset "$T, uplo=$uplo, n=$n" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)), uplo in test_flags(:uplo, ('L', 'U')), n in test_values(:n, (1, 2, 7, 33, 100))
            A0 = _potrf_spd(T, n)
            Ad = ArrayType(copy(A0))
            F, info = NextLA.potrf!(uplo, Ad)
            synchronize(F)
            @test F === Ad && info == 0
            @test chol_ratio(F, uplo, A0; eps=eps(real(T))) <= LAPACK_TEST_THRESHOLD
            @test other_triangle(uplo, F) == other_triangle(uplo, A0)
        end

        # info is the order of the first leading minor that is not positive definite.
        @testset "not positive definite, $T" for T in backend_types(ArrayType, (Float16, TEST_TYPES...))
            A = Matrix{T}(I, 6, 6)
            A[4, 4] = -1
            @test NextLA.potrf!('L', ArrayType(A))[2] == 4
        end

        # The opposite triangle is not read: NaN there leaves the factor right and stays as it was.
        has_device_potrf(backend_name) && @testset "opposite triangle not read, $T, uplo=$uplo, n=$n" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
                uplo in test_flags(:uplo, ('L', 'U')), n in test_values(:n, (2, 33, 100))
            A0 = _potrf_spd(T, n)
            Ain = copy(A0)
            Ain[uplo == 'L' ? triu(trues(n, n), 1) : tril(trues(n, n), -1)] .= T(NaN)
            F, info = NextLA.potrf!(uplo, ArrayType(copy(Ain)))
            synchronize(F)
            @test info == 0
            @test chol_ratio(F, uplo, A0; eps=eps(T)) <= LAPACK_TEST_THRESHOLD
            @test isequal(other_triangle(uplo, F), other_triangle(uplo, Ain))
        end

        # Float16 is exactly the Float32 factor rounded once, computed on the same backend.
        has_device_potrf(backend_name) && @testset "Float16 is the rounded Float32 factor, uplo=$uplo" for T in backend_types(ArrayType, (Float16,)), uplo in test_flags(:uplo, ('L', 'U'))
            A0 = _potrf_spd16(T, 32)
            want, _ = NextLA.potrf!(uplo, ArrayType(Float32.(A0)))
            @test Array(NextLA.potrf!(uplo, ArrayType(copy(A0)))[1]) == Float16.(Array(want))
        end

        # Big sizes and multiples; Float16 also exactly the rounded Float32 factor.
        has_device_potrf(backend_name) && @testset "n = $n, $T, uplo=$uplo" for n in test_values(:n, (1024, 2048, 4096)), T in backend_types(ArrayType, (Float16, Float32, Float64)),
                uplo in test_flags(:uplo, ('L', 'U'))
            A0 = _potrf_spd16(T, n)
            F, info = NextLA.potrf!(uplo, ArrayType(copy(A0)))
            synchronize(F)
            @test info == 0
            @test chol_ratio(F, uplo, A0; eps=eps(T)) <= LAPACK_TEST_THRESHOLD
            @test other_triangle(uplo, F) == other_triangle(uplo, A0)
            T === Float16 && @test Array(F) == Float16.(Array(NextLA.potrf!(uplo, ArrayType(Float32.(A0)))[1]))
        end

        has_device_potrf(backend_name) && @testset "n = 0" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            @test NextLA.potrf!('L', ArrayType(zeros(T, 0, 0)))[2] == 0
        end

        # A view inside a larger matrix (a Float16 view is the recursive Cholesky's leaf): only the view's triangle changes.
        has_device_potrf(backend_name) && @testset "a view, $T, uplo=$uplo" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)), uplo in test_flags(:uplo, T <: Real ? ('L', 'U') : ('L',))
            A0 = _potrf_spd(T, 10)
            Big = zeros(T, 12, 13)
            Big[2:11, 3:12] .= A0
            Bd = ArrayType(copy(Big))
            V = view(Bd, 2:11, 3:12)
            F, info = NextLA.potrf!(uplo, V)
            synchronize(Bd)
            @test F === V && info == 0
            B = Array(Bd)
            @test chol_ratio(B[2:11, 3:12], uplo, A0; eps=eps(real(T))) <= LAPACK_TEST_THRESHOLD
            @test other_triangle(uplo, B[2:11, 3:12]) == other_triangle(uplo, A0)
            outside = trues(12, 13); outside[2:11, 3:12] .= false
            @test B[outside] == Big[outside]
        end

        has_device_potrf(backend_name) && @testset "defaults to lower" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A0 = _potrf_spd(T, 16)
            a, b = ArrayType(copy(A0)), ArrayType(copy(A0))
            NextLA.potrf!(a)
            NextLA.potrf!('L', b)
            @test Array(a) == Array(b)
        end

        # uplo in either case, as LAPACK takes it.
        has_device_potrf(backend_name) && @testset "lowercase uplo, $T, uplo=$uplo" for T in backend_types(ArrayType, (Float16, Float32)), uplo in test_flags(:uplo, ('L', 'U'))
            A0 = T.(_potrf_spd(Float32, 16))
            a, b = ArrayType(copy(A0)), ArrayType(copy(A0))
            NextLA.potrf!(uplo, a)
            NextLA.potrf!(lowercase(uplo), b)
            @test Array(b) == Array(a)
        end

        @testset "dispatches to its own backend" begin
            @test occursin(_expected_potrf_file(backend_name), _method_file(NextLA.potrf!, 'L', ArrayType(rand(Float32, 8, 8))))
        end

        @testset "argument errors" begin
            @test_throws ArgumentError NextLA.potrf!('X', ArrayType(rand(Float32, 4, 4) + 4I))
            @test_throws DimensionMismatch NextLA.potrf!('L', ArrayType(rand(Float32, 4, 5)))
        end
    end
end

# A device view whose rows are not consecutive: factored through a contiguous copy, rows outside the view kept (B29).
@testset "a row-strided device view [$name]" for (name, AT, sync) in filter(b -> b[1] == "CUDA", available_backends())
    S = Float32.(_potrf_spd(Float64, 8))
    P = rand(Float32, 16, 8); P[1:2:16, :] .= S
    Pd = AT(copy(P))
    _, info = NextLA.potrf!('L', view(Pd, 1:2:16, :))
    R = Array(Pd)
    @test info == 0 && chol_ratio(R[1:2:16, :], 'L', S; eps=eps(Float32)) <= LAPACK_TEST_THRESHOLD && R[2:2:16, :] == P[2:2:16, :]
end

# lu_base! (src/dense/lapack/lu/lu_base.jl): LU with partial pivoting in one work-group (n <= 32 on a GPU).

test_params(n = "order of A (at most 32 on a GPU)")   # the number options it takes (--params)

# ‖L U - PA‖ / ‖PA‖ in Float64; Float16 checks it against 8 sqrt(n) u, as lu_ratio's 30 n u is above 1 from n = 34 on.
_lu_base_backward_error(L, U, PA) = (A = Float64.(PA); norm(Float64.(L) * Float64.(U) - A) / norm(A))

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "lu_base! [$backend_name]" begin
        TF = supports_float64(ArrayType) ? Float64 : Float32   # Float64 data, Float32 on a device without it (Metal)
        sizes = backend_name == "CPU" ? (1, 2, 5, 16, 32, 64, 100) : (1, 2, 5, 16, 32)
        # A diagonally dominant matrix, and a random one of condition 1e3 where pivoting has work to do.
        @testset "$T, n=$n, $kind" for T in backend_types(ArrayType, (TEST_TYPES..., Float16)), n in test_values(:n, sizes; valid = n -> backend_name == "CPU" || n <= 32 || "lu_base! takes n ≤ 32 on a GPU"), kind in (:dominant, :random)
            A0 = kind == :dominant ? rand(T, n, n) + T(n) * I : randsvd(T, n, n; cond=1e3)
            Af, p, info = NextLA.lu_base!(ArrayType(copy(A0)))
            synchronize(Af)
            A = Array(Af)
            @test info == 0
            @test p isa Vector{Int} && sort(p) == 1:n
            @test lu_ratio(UnitLowerTriangular(A), UpperTriangular(A), A0[p, :]; eps=Float64(eps(real(T)))) <= LAPACK_TEST_THRESHOLD
            T === Float16 && @test _lu_base_backward_error(UnitLowerTriangular(A), UpperTriangular(A), A0[p, :]) <= 8 * sqrt(n) * eps(Float16) / 2
        end

        # Big sizes on the CPU: the docstring's 1024 and its multiples.
        backend_name == "CPU" && @testset "$T, n=$n, random" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
                n in test_values(:n, (1024, 2048, 4096))
            A0 = T.(randsvd(Float64, n, n; cond=1e3))
            Af, p, info = NextLA.lu_base!(copy(A0))
            L, U = UnitLowerTriangular(Af), UpperTriangular(Af)
            @test info == 0
            @test p isa Vector{Int} && sort(p) == 1:n
            @test lu_ratio(L, U, A0[p, :]; eps=Float64(eps(T))) <= LAPACK_TEST_THRESHOLD
            T === Float16 && @test _lu_base_backward_error(L, U, A0[p, :]) <= 8 * sqrt(n) * eps(Float16) / 2
        end

        # An exact zero pivot is reported through info: a zero matrix at column 1, a zero column k at k.
        @testset "a zero pivot is reported through info" begin
            @test NextLA.lu_base!(ArrayType(zeros(TF, 4, 4)))[3] == 1
            A = rand(TF, 8, 8) + TF(8) * I
            A[:, 5] .= 0
            @test NextLA.lu_base!(ArrayType(A))[3] == 5
        end

        if backend_name != "CPU"
            @testset "a work-group past 32 × 32 is refused" begin
                @test_throws ArgumentError NextLA.lu_base!(ArrayType(rand(TF, 33, 33) + TF(33) * I))
            end
        end
    end
end

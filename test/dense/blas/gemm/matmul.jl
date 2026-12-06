# GEMM_ADD! (C .+= s A B) and GEMM_SUB! (A .-= s B C), the matmul! kernel of src/dense/blas/gemm/matmul.jl.

test_params(m = "rows of C", n = "columns of C", k = "inner dimension")   # the number options it takes (--params)

# Float16 sums in Float32 and is rounded once to Float16.
_mm_eps(T) = T === Float16 ? gemm_eps(Float32, Float16) : gemm_eps(T, T)

# gemm_ratio against a Float64 reference, for sizes where BigFloat is too slow.
function _mm_ratio64(C, ta, tb, α, A, B, β, C0; eps)
    opA, opB, C0h = _test_op(Float64.(Array(A)), ta), _test_op(Float64.(Array(B)), tb), Float64.(Array(C0))
    exact = Float64(α) .* (opA * opB) .+ Float64(β) .* C0h
    gauge = abs(Float64(α)) .* (abs.(opA) * abs.(opB)) .+ abs(Float64(β)) .* abs.(C0h)
    return maximum(_elem_ratio.(abs.(Float64.(Array(C)) .- exact), gauge); init=0.0) / eps
end

# Long sums: the element ratio grows like sqrt(k) (probabilistic bound λ√n·u, Higham & Mary 2019), so the bound does too.
_mm_bound(k) = BLAS_TEST_THRESHOLD * max(1, sqrt(k / 256))

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "MATMUL [$backend_name]" begin
        # Every type, every operand form, sizes off and on the 32 tile, mixed signs, complex scale for complex.
        @testset "GEMM_ADD! $T, $ta$tb, n=$n r=$r m=$m" for T in backend_types(ArrayType, (TEST_TYPES..., Float16)),
                ta in test_flags(:trans, ('N', 'T', 'C')), tb in test_flags(:trans, ('N', 'T', 'C')),
                (n, r, m) in test_cases((:m, :k, :n), ((16, 16, 16), (33, 17, 9), (64, 32, 16), (16, 96, 16)))
            A = ta == 'N' ? rand(T, n, r) .- T(0.5) : rand(T, r, n) .- T(0.5)
            B = tb == 'N' ? rand(T, r, m) .- T(0.5) : rand(T, m, r) .- T(0.5)
            C0 = rand(T, n, m) .- T(0.5)
            sc = T <: Complex ? T(1.5, 0.5) : T(1.5)
            Cd = ArrayType(copy(C0))
            NextLA.GEMM_ADD!(_test_op(ArrayType(A), ta), _test_op(ArrayType(B), tb), Cd, sc)
            synchronize(Cd)
            @test gemm_ratio(Cd, ta, tb, sc, A, B, 1, C0; eps=_mm_eps(T)) <= BLAS_TEST_THRESHOLD
        end

        # A .-= scale B C, every type.
        @testset "GEMM_SUB! $T, scale=$sc" for T in backend_types(ArrayType, (TEST_TYPES..., Float16)), sc in (1, 0.5)
            A0, B, C = rand(T, 30, 20) .- T(0.5), rand(T, 30, 25) .- T(0.5), rand(T, 25, 20) .- T(0.5)
            Ad = ArrayType(copy(A0))
            NextLA.GEMM_SUB!(Ad, ArrayType(B), ArrayType(C), sc)
            synchronize(Ad)
            @test gemm_ratio(Ad, 'N', 'N', -sc, B, C, 1, A0; eps=_mm_eps(T)) <= BLAS_TEST_THRESHOLD
        end

        @testset "GEMM_ADD! scale=$sc, $T" for T in (supports_float64(ArrayType) ? Float64 : Float32,), sc in (1, 2.5, -0.5)
            A, B, C0 = rand(T, 32, 24), rand(T, 24, 16), rand(T, 32, 16)
            Cd = ArrayType(copy(C0))
            NextLA.GEMM_ADD!(ArrayType(A), ArrayType(B), Cd, sc)
            synchronize(Cd)
            @test gemm_ratio(Cd, 'N', 'N', sc, A, B, 1, C0; eps=_mm_eps(T)) <= BLAS_TEST_THRESHOLD
        end

        # Partial second row, column and inner tiles of 32 (m, k, n = 33, 40, 40), every operand form.
        @testset "GEMM_ADD! $T, $ta$tb, m=33 k=40 n=40" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
                ta in test_flags(:trans, ('N', 'T', 'C')), tb in test_flags(:trans, ('N', 'T', 'C'))
            n, r, m = 33, 40, 40
            A = ta == 'N' ? rand(T, n, r) .- T(0.5) : rand(T, r, n) .- T(0.5)
            B = tb == 'N' ? rand(T, r, m) .- T(0.5) : rand(T, m, r) .- T(0.5)
            C0 = rand(T, n, m) .- T(0.5)
            Cd = ArrayType(copy(C0))
            NextLA.GEMM_ADD!(_test_op(ArrayType(A), ta), _test_op(ArrayType(B), tb), Cd, T(1.5))
            synchronize(Cd)
            @test gemm_ratio(Cd, ta, tb, 1.5, A, B, 1, C0; eps=_mm_eps(T)) <= BLAS_TEST_THRESHOLD
        end

        # Long sums k = 1024, 2048, 4096 (32 to 128 inner tiles), Float64 reference; positive entries, so the sums grow with k.
        @testset "GEMM_ADD! $T, m=64 k=$k n=64" for T in backend_types(ArrayType, (Float16, Float32, Float64)), k in test_values(:k, (1024, 2048, 4096))
            A, B, C0 = rand(T, 64, k), rand(T, k, 64), rand(T, 64, 64)
            Cd = ArrayType(copy(C0))
            NextLA.GEMM_ADD!(ArrayType(A), ArrayType(B), Cd)
            synchronize(Cd)
            @test _mm_ratio64(Cd, 'N', 'N', 1, A, B, 1, C0; eps=_mm_eps(T)) <= _mm_bound(k)
        end

        # Big squares n = 256, 512, 1024 (8 to 32 tiles a side), plain and with a transposed A, Float64 reference.
        @testset "GEMM_ADD! $T, $ta, n=$n" for T in backend_types(ArrayType, (Float16, Float32, Float64)), ta in test_flags(:trans, ('N', 'T')), n in test_values(:n, (256, 512, 1024))
            A, B, C0 = rand(T, n, n) .- T(0.5), rand(T, n, n) .- T(0.5), rand(T, n, n) .- T(0.5)
            Cd = ArrayType(copy(C0))
            NextLA.GEMM_ADD!(_test_op(ArrayType(A), ta), ArrayType(B), Cd, T(-1))
            synchronize(Cd)
            @test _mm_ratio64(Cd, ta, 'N', -1, A, B, 1, C0; eps=_mm_eps(T)) <= BLAS_TEST_THRESHOLD
        end

        # An empty dimension: nothing to add for r = 0, nothing to do for n or m = 0.
        @testset "n=$n r=$r m=$m" for (n, r, m) in ((0, 4, 5), (4, 0, 5), (4, 5, 0), (1, 1, 1))
            A, B, C0 = rand(Float32, n, r), rand(Float32, r, m), rand(Float32, n, m)
            Cd = ArrayType(copy(C0))
            NextLA.GEMM_ADD!(ArrayType(A), ArrayType(B), Cd)
            synchronize(Cd)
            @test size(Cd) == (n, m)
            if r == 0 || n * m == 0
                @test Array(Cd) == C0
            else
                @test gemm_ratio(Cd, 'N', 'N', 1, A, B, 1, C0; eps=_mm_eps(Float32)) <= BLAS_TEST_THRESHOLD
            end
        end

        # Strided views as an operand and as the output; the rest of the output's parent is unchanged.
        @testset "strided views" begin
            P, M0, B = rand(Float32, 20, 20), rand(Float32, 40, 40), rand(Float32, 6, 5)
            M = ArrayType(copy(M0))
            Av = view(ArrayType(P), 1:2:15, 1:6)
            NextLA.GEMM_ADD!(Av, ArrayType(B), view(M, 2:2:16, 3:7))
            synchronize(M)
            Mh = Array(M)
            @test gemm_ratio(Mh[2:2:16, 3:7], 'N', 'N', 1, P[1:2:15, 1:6], B, 1, M0[2:2:16, 3:7]; eps=_mm_eps(Float32)) <= BLAS_TEST_THRESHOLD
            Mh[2:2:16, 3:7] .= M0[2:2:16, 3:7]
            @test Mh == M0
        end

        # Views of a transpose or adjoint as operands, as rectrxm's recursion passes them (_untranspose sees a SubArray).
        @testset "views of $(nameof(w)) as operands, $T" for T in backend_types(ArrayType, (Float16, Float32, Float64)), w in (transpose, adjoint)
            P, Q, C0 = rand(T, 50, 50) .- T(0.5), rand(T, 50, 50) .- T(0.5), rand(T, 33, 9) .- T(0.5)
            Av, Bv = view(w(ArrayType(P)), 3:35, 2:41), view(w(ArrayType(Q)), 5:44, 1:9)
            Ah, Bh = Matrix(w(P))[3:35, 2:41], Matrix(w(Q))[5:44, 1:9]
            Cd = ArrayType(copy(C0))
            NextLA.GEMM_ADD!(Av, Bv, Cd, T(1.5))
            synchronize(Cd)
            @test gemm_ratio(Cd, 'N', 'N', 1.5, Ah, Bh, 1, C0; eps=_mm_eps(T)) <= BLAS_TEST_THRESHOLD
            Cd = ArrayType(copy(C0))
            NextLA.GEMM_SUB!(Cd, Av, Bv)
            synchronize(Cd)
            @test gemm_ratio(Cd, 'N', 'N', -1, Ah, Bh, 1, C0; eps=_mm_eps(T)) <= BLAS_TEST_THRESHOLD
        end

        # 16 terms of +40000 then 16 of -40000 sum to 0; a Float16 running sum overflows at the second term.
        @testset "Float16 destination accumulates in Float32" begin
            A = ArrayType(fill(Float16(200), 32, 32))
            B = ArrayType(Float16[k <= 16 ? 200 : -200 for k in 1:32, j in 1:32])
            C = ArrayType(zeros(Float16, 32, 32))
            NextLA.GEMM_ADD!(A, B, C)
            synchronize(C)
            @test all(iszero, Array(C))
        end

        # NextLA.gemm! itself on Float16 sums in Float32 on the CPU and CUDA (mul! summed in Float16: Inf here).
        backend_name in ("CPU", "CUDA") && @testset "gemm! on Float16 accumulates in Float32, $ta$tb" for ta in ('N', 'T'), tb in ('N', 'T')
            A0 = fill(Float16(200), 32, 32)
            B0 = Float16[k <= 16 ? 200 : -200 for k in 1:32, j in 1:32]
            A = ta == 'N' ? ArrayType(A0) : transpose(ArrayType(copy(transpose(A0))))
            B = tb == 'N' ? ArrayType(B0) : transpose(ArrayType(copy(transpose(B0))))
            C = ArrayType(fill(Float16(NaN), 32, 32))   # beta = 0: C is not read
            NextLA.gemm!(C, A, B, 1, 0)
            synchronize(C)
            @test all(iszero, Array(C))
        end

        # 32 * 200 * 200 is beyond floatmax(Float16): it is Inf, not clamped.
        @testset "a Float16 result past floatmax is Inf" begin
            A = ArrayType(fill(Float16(200), 32, 32))
            B = ArrayType(fill(Float16(200), 32, 32))
            C = ArrayType(zeros(Float16, 32, 32))
            NextLA.GEMM_ADD!(A, B, C)
            synchronize(C)
            @test all(isinf, Array(C))
        end

        @testset "shapes that do not fit throw" begin
            @test_throws DimensionMismatch NextLA.GEMM_ADD!(ArrayType(rand(Float32, 8, 3)),
                                                            ArrayType(rand(Float32, 5, 8)),
                                                            ArrayType(zeros(Float32, 8, 8)))
            @test_throws DimensionMismatch NextLA.GEMM_ADD!(ArrayType(rand(Float32, 8, 5)),
                                                            ArrayType(rand(Float32, 5, 8)),
                                                            ArrayType(zeros(Float32, 4, 4)))
            @test_throws DimensionMismatch NextLA.GEMM_SUB!(ArrayType(zeros(Float32, 4, 4)),
                                                            ArrayType(rand(Float32, 8, 5)),
                                                            ArrayType(rand(Float32, 5, 8)))
        end
    end
end

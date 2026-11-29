# geqrt! (src/dense/lapack/qr/geqrt.jl): blocked QR, ib columns at a time, with the T blocks.

test_params(m = "rows of A", n = "columns of A", ib = "inner block size")   # the number options it takes (--params)

# LAPACK dqrt01's ratios ‖A - QR‖₁/(m ‖A‖₁ eps) and ‖I - QᴴQ‖₁/(m eps), Q formed exactly from the blocks.
# wide = Float64 for big tiles, where BigFloat is too slow (LAPACK's own ratios are in working precision).
function _geqrt_ratios(F, Tm, A0, ib; wide = big)
    m, n = size(A0)
    k = min(m, n)
    W, Tb = wide.(Array(F)), wide.(Array(Tm))
    Q = Matrix{eltype(W)}(I, m, m)
    for i in reverse(collect(1:ib:k))
        sb = min(ib, k - i + 1)
        V = zeros(eltype(W), m, sb)
        for j in 1:sb
            V[i+j-1, j] = 1
            V[i+j:m, j] = W[i+j:m, i+j-1]
        end
        Q -= V * (UpperTriangular(Tb[1:sb, i:i+sb-1]) * (V' * Q))
    end
    Ab, e = wide.(A0), wide(eps(real(eltype(A0))))
    return Float64(opnorm(Ab - Q[:, 1:k] * triu(W[1:k, :]), 1) / (m * opnorm(Ab, 1) * e)), Float64(opnorm(Q' * Q - I, 1) / (m * e))
end

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "GEQRT [$backend_name]" begin
        # Tall, wide, square and odd shapes, block sizes 1 to larger than the matrix.
        @testset "$T, ib=$ib" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)), ib in test_values(:ib, (1, 3, 8, 32, 64))
            for (m, n) in test_cases((:m, :n), ((1, 1), (5, 1), (1, 5), (20, 15), (15, 20), (33, 33), (64, 32), (32, 64), (100, 37)))
                T === Float16 && backend_name != "CPU" && n > min(ib, m) && continue   # these reach larfb!, below
                k = min(m, n)
                A0 = randn(T, m, n)
                Ad, Td = ArrayType(copy(A0)), ArrayType(zeros(T, ib, k))
                NextLA.geqrt!(m, n, ib, Ad, Td, ArrayType(zeros(T, k)), ArrayType(zeros(T, ib * n)))
                synchronize(Ad)
                res, orth = _geqrt_ratios(Ad, Td, A0, ib)
                @test res <= LAPACK_TEST_THRESHOLD
                @test orth <= LAPACK_TEST_THRESHOLD
            end
        end

        # Float16 with more than one block on a GPU: larfb! falls back to scalar indexing (source issue B36).
        backend_name == "CPU" || @testset "Float16, more than one block" begin
            @test_broken (NextLA.geqrt!(20, 15, 3, ArrayType(randn(Float16, 20, 15)), ArrayType(zeros(Float16, 3, 15)),
                                        ArrayType(zeros(Float16, 15)), ArrayType(zeros(Float16, 45))); true)
        end

        # Tiles of the size tiled QR uses (nb = 256, ib = 32) and multiples of it; Float16 on a GPU fails (B36, above).
        @testset "tile m=$m, n=$n, ib=$ib, $T" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
                (m, n, ib) in test_cases((:m, :n, :ib), ((256, 256, 32), (512, 512, 32), (1024, 1024, 32)))
            T === Float16 && backend_name != "CPU" && continue
            k = min(m, n)
            A0 = randn(T, m, n)
            Ad, Td = ArrayType(copy(A0)), ArrayType(zeros(T, ib, k))
            NextLA.geqrt!(m, n, ib, Ad, Td, ArrayType(zeros(T, k)), ArrayType(zeros(T, ib * n)))
            synchronize(Ad)
            res, orth = _geqrt_ratios(Ad, Td, A0, ib; wide = Float64)
            @test res <= LAPACK_TEST_THRESHOLD
            @test orth <= LAPACK_TEST_THRESHOLD
        end

        # A a view inside a larger matrix: only the view changes.
        @testset "A a view, $T" for T in backend_types(ArrayType, TEST_TYPES)
            Big0 = randn(T, 12, 9)
            Bd, Td = ArrayType(copy(Big0)), ArrayType(zeros(T, 2, 4))
            NextLA.geqrt!(8, 4, 2, view(Bd, 3:10, 2:5), Td, ArrayType(zeros(T, 4)), ArrayType(zeros(T, 8)))
            B = Array(Bd)
            @test maximum(_geqrt_ratios(B[3:10, 2:5], Td, Big0[3:10, 2:5], 2)) <= LAPACK_TEST_THRESHOLD
            outside = trues(12, 9); outside[3:10, 2:5] .= false
            @test B[outside] == Big0[outside]
        end

        @testset "the short form equals the long form" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A0 = randn(T, 30, 20)
            a, b = ArrayType(copy(A0)), ArrayType(copy(A0))
            T1, T2 = ArrayType(zeros(T, 8, 20)), ArrayType(zeros(T, 8, 20))
            NextLA.geqrt!(a, T1)
            NextLA.geqrt!(30, 20, 8, b, T2, ArrayType(zeros(T, 20)), ArrayType(zeros(T, 160)))
            @test Array(a) == Array(b) && Array(T1) == Array(T2)
        end

        @testset "m or n = 0 leave A; bad sizes and ib are refused" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A = ArrayType(zeros(T, 0, 3))
            NextLA.geqrt!(0, 3, 2, A, ArrayType(zeros(T, 2, 0)), ArrayType(zeros(T, 0)), ArrayType(zeros(T, 6)))
            @test size(A) == (0, 3)
            Z, Tz, tz, wz = ArrayType(zeros(T, 5, 5)), ArrayType(zeros(T, 2, 5)), ArrayType(zeros(T, 5)), ArrayType(zeros(T, 10))
            @test_throws ArgumentError NextLA.geqrt!(-1, 5, 2, Z, Tz, tz, wz)
            @test_throws ArgumentError NextLA.geqrt!(5, -1, 2, Z, Tz, tz, wz)
            @test_throws ArgumentError NextLA.geqrt!(5, 5, -1, Z, Tz, tz, wz)
            @test_throws ArgumentError NextLA.geqrt!(5, 5, 0, Z, Tz, tz, wz)
        end
    end
end

# A and the T blocks within 2 max(m, n) eps of LAPACK's geqrt, relative (tall shapes, ib <= min(m, n)).
cpu_wanted() && @testset "GEQRT against LAPACK, $T, m=$m, n=$n, ib=$ib" for T in test_types(TEST_TYPES),
        (m, n, ib) in test_cases((:m, :n, :ib), ((20, 15, 3), (64, 32, 8), (100, 37, 32), (34, 33, 33));
                              valid = (m, n, ib) -> ib > min(m, n) ? "LAPACK's geqrt needs ib ≤ min(m, n)" :
                                  T <: Complex && m <= n ? "complex m ≤ n: the last diagonal entry is not made real as in LAPACK (B37)" : true)
    A0 = randn(T, m, n)
    F, Tm = copy(A0), zeros(T, ib, n)
    NextLA.geqrt!(m, n, ib, F, Tm, zeros(T, n), zeros(T, ib * n))
    G, Tl = copy(A0), zeros(T, ib, n)
    LAPACK.geqrt!(G, Tl)
    d = max(maximum(abs.(big.(F) .- big.(G))) / maximum(abs, G), maximum(abs.(triu(big.(Tm)) .- triu(big.(Tl)))) / maximum(abs, Tl))
    @test Float64(d) / eps(real(T)) <= 2 * max(m, n)
end

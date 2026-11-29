# tsqrt! (src/dense/lapack/qr/tsqrt.jl): QR of [A1; A2], A1 n×n upper triangular, A2 m×n (LAPACK tpqrt, l = 0).

test_params(m = "rows of A2", n = "columns of A1 and A2", ib = "inner block size")   # the number options it takes (--params)

# tpqr_q (test/setup/accuracy.jl) in Float64, for big tiles where BigFloat is too slow (LAPACK's own ratios are in working precision).
function _tpqr_q64(V2, Tm, n, m, ib)
    Vb, Tb = Float64.(Array(V2)), Float64.(Array(Tm))
    Q = Matrix{Float64}(I, n + m, n + m)
    for ii in reverse(collect(1:ib:n))
        sb = min(ib, n - ii + 1)
        V = zeros(n + m, sb)
        for j in 1:sb
            V[ii+j-1, j] = 1
            V[n+1:n+m, j] = Vb[:, ii+j-1]
        end
        Q -= V * (UpperTriangular(Tb[1:sb, ii:ii+sb-1]) * (V' * Q))
    end
    return Q
end

# LAPACK dqrt01's ratios of [A1; A2] = Q R, Q from (A2, T) exactly (tpqr_q, test/setup/accuracy.jl), or in Float64 (wide = Float64).
function _tsqrt_ratios(R, V2, Tm, A0, n, m, ib; wide = big)
    Q = wide === big ? tpqr_q(V2, Tm, n, m, ib) : _tpqr_q64(V2, Tm, n, m, ib)
    e = wide(eps(real(eltype(A0))))
    res = opnorm(wide.(A0) - Q[:, 1:n] * wide.(triu(Array(R))), 1) / ((n + m) * opnorm(wide.(A0), 1) * e)
    return Float64(res), Float64(opnorm(Q' * Q - I, 1) / ((n + m) * e))
end

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "TSQRT [$backend_name]" begin
        # Tall, wide and small shapes, block sizes 1 to larger than n; Float16 also far from 1 (squares summed in Float32, B37).
        @testset "$T, ib=$ib, scale=$sc" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)), ib in test_values(:ib, (1, 3, 8, 40)),
                sc in (T === Float16 ? (1, 1e-4, 2e2) : (1,))
            T === Float16 && backend_name != "CPU" && VERSION >= v"1.11" && continue   # below
            for (m, n) in test_cases((:m, :n), ((1, 1), (5, 1), (1, 5), (20, 7), (7, 20), (48, 33)))
                A1, A2 = T(sc) .* (triu(randn(T, n, n)) + T(2) * I), T(sc) .* randn(T, m, n)
                a1, a2, Td = ArrayType(copy(A1)), ArrayType(copy(A2)), ArrayType(zeros(T, ib, n))
                NextLA.tsqrt!(m, n, ib, a1, a2, Td, ArrayType(zeros(T, n)), ArrayType(zeros(T, ib * n)))
                synchronize(a1)
                res, orth = _tsqrt_ratios(a1, a2, Td, [A1; A2], n, m, ib)
                @test res <= LAPACK_TEST_THRESHOLD
                @test orth <= LAPACK_TEST_THRESHOLD
            end
        end

        # Float16 on a GPU from Julia 1.11 falls back to scalar indexing (source issue B40; 1.10 works).
        (backend_name == "CPU" || VERSION < v"1.11") || @testset "Float16" begin
            @test_broken (NextLA.tsqrt!(4, 5, 2, ArrayType(triu(randn(Float16, 5, 5)) + 2I), ArrayType(randn(Float16, 4, 5)),
                                        ArrayType(zeros(Float16, 2, 5)), ArrayType(zeros(Float16, 5)), ArrayType(zeros(Float16, 10))); true)
        end

        # Square tiles of the size tiled QR uses (nb = 256, ib = 32) and multiples of it; Float16 on a GPU fails (B40, above).
        @testset "tiles m=$m, n=$n, ib=$ib, $T" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
                (m, n, ib) in test_cases((:m, :n, :ib), ((256, 256, 32), (512, 512, 32), (1024, 1024, 32)))
            T === Float16 && backend_name != "CPU" && continue
            A1, A2 = triu(randn(T, n, n)) + T(2) * I, randn(T, m, n)
            a1, a2, Td = ArrayType(copy(A1)), ArrayType(copy(A2)), ArrayType(zeros(T, ib, n))
            NextLA.tsqrt!(m, n, ib, a1, a2, Td, ArrayType(zeros(T, n)), ArrayType(zeros(T, ib * n)))
            synchronize(a1)
            res, orth = _tsqrt_ratios(a1, a2, Td, [A1; A2], n, m, ib; wide = Float64)
            @test res <= LAPACK_TEST_THRESHOLD
            @test orth <= LAPACK_TEST_THRESHOLD
        end

        # A tall A1 (m1 > n): the top n rows give the square result, the zero rows below stay zero.
        @testset "tall A1, $T" for T in backend_types(ArrayType, TEST_TYPES)
            n, m, m1, ib = 8, 6, 12, 3
            A1, A2 = triu(randn(T, n, n)) + T(2) * I, randn(T, m, n)
            tall, sq = ArrayType([A1; zeros(T, m1 - n, n)]), ArrayType(copy(A1))
            a2t, a2s = ArrayType(copy(A2)), ArrayType(copy(A2))
            Tt, Ts = ArrayType(zeros(T, ib, n)), ArrayType(zeros(T, ib, n))
            NextLA.tsqrt!(m, n, ib, tall, a2t, Tt, ArrayType(zeros(T, n)), ArrayType(zeros(T, ib * n)))
            NextLA.tsqrt!(m, n, ib, sq, a2s, Ts, ArrayType(zeros(T, n)), ArrayType(zeros(T, ib * n)))
            @test Array(tall)[1:n, :] == Array(sq) && iszero(Array(tall)[n+1:m1, :])
            @test Array(a2t) == Array(a2s) && Array(Tt) == Array(Ts)
        end

        @testset "the short form equals the long form" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A1, A2 = triu(randn(T, 24, 24)) + 2I, randn(T, 32, 24)
            a, b = ArrayType(copy(A1)), ArrayType(copy(A1))
            a2, b2 = ArrayType(copy(A2)), ArrayType(copy(A2))
            Ta, Tb = ArrayType(zeros(T, 8, 24)), ArrayType(zeros(T, 8, 24))
            NextLA.tsqrt!(a, a2, Ta)
            NextLA.tsqrt!(32, 24, 8, b, b2, Tb, ArrayType(zeros(T, 24)), ArrayType(zeros(T, 192)))
            @test Array(a) == Array(b) && Array(a2) == Array(b2) && Array(Ta) == Array(Tb)
        end

        @testset "m, n or ib = 0 leave A; negative sizes are refused" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A1, A2 = ArrayType(triu(ones(T, 4, 4))), ArrayType(ones(T, 3, 4))
            for (m, n, ib) in ((0, 4, 2), (3, 0, 2), (3, 4, 0))
                NextLA.tsqrt!(m, n, ib, A1, A2, ArrayType(zeros(T, 2, 4)), ArrayType(zeros(T, 4)), ArrayType(zeros(T, 8)))
            end
            @test Array(A1) == triu(ones(T, 4, 4)) && Array(A2) == ones(T, 3, 4)
            Z = ArrayType(zeros(T, 8, 8))
            for (m, n, ib) in ((-1, 8, 4), (8, -1, 4), (8, 8, -1))
                @test_throws ArgumentError NextLA.tsqrt!(m, n, ib, Z, Z, ArrayType(zeros(T, 4, 8)), ArrayType(zeros(T, 8)), ArrayType(zeros(T, 32)))
            end
        end
    end
end

# R, V and T within 2(n + m) eps of LAPACK's tpqrt with l = 0, relative.
cpu_wanted() && @testset "TSQRT against LAPACK, $T, m=$m, n=$n, ib=$ib" for T in test_types(TEST_TYPES), (m, n, ib) in test_cases((:m, :n, :ib), ((20, 7, 3), (7, 20, 8), (48, 33, 8));
                                                                                              valid = (m, n, ib) -> ib <= n || "LAPACK's tpqrt needs ib ≤ n")
    A1, A2 = triu(randn(T, n, n)) + T(2) * I, randn(T, m, n)
    a1, a2, Tn = copy(A1), copy(A2), zeros(T, ib, n)
    NextLA.tsqrt!(m, n, ib, a1, a2, Tn, zeros(T, n), zeros(T, ib * n))
    L1, L2, Tl = copy(A1), copy(A2), zeros(T, ib, n)
    lapack_tpqrt!(T, m, n, 0, ib, L1, n, L2, m, Tl, ib, zeros(T, ib * n))
    d = max(maximum(abs.(big.(triu(a1)) .- big.(triu(L1)))) / maximum(abs, L1), maximum(abs.(big.(a2) .- big.(L2))) / maximum(abs, L2),
            maximum(abs.(triu(big.(Tn)) .- triu(big.(Tl)))) / maximum(abs, Tl))
    @test Float64(d) / eps(real(T)) <= 2 * (n + m)
end

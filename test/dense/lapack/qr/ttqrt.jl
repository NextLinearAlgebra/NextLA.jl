# ttqrt! (src/dense/lapack/qr/ttqrt.jl): QR of [A1; A2], both upper triangular (LAPACK tpqrt, l = n).

test_params(n = "order of the triangles A1 and A2", ib = "inner block size")   # the number options it takes (--params)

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

# LAPACK dqrt01's ratios of [A1; A2] = Q R, Q from (triu(A2), T) exactly (tpqr_q, test/setup/accuracy.jl), or in Float64 (wide = Float64).
function _ttqrt_ratios(R, V2, Tm, A0, n, m, ib; wide = big)
    Q = wide === big ? tpqr_q(triu(Array(V2)), Tm, n, m, ib) : _tpqr_q64(triu(Array(V2)), Tm, n, m, ib)
    e = wide(eps(real(eltype(A0))))
    res = opnorm(wide.(A0) - Q[:, 1:n] * wide.(triu(Array(R))), 1) / ((n + m) * opnorm(wide.(A0), 1) * e)
    return Float64(res), Float64(opnorm(Q' * Q - I, 1) / ((n + m) * e))
end

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "TTQRT [$backend_name]" begin
        # Square tiles, block sizes 1 to larger than n; T is checked through Q; Float16 also far from 1 (B37).
        @testset "$T, ib=$ib, scale=$sc" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)), ib in test_values(:ib, (1, 3, 8, 40)),
                sc in (T === Float16 ? (1, 1e-4, 2e2) : (1,))
            T === Float16 && backend_name != "CPU" && continue   # B40, pinned below
            for n in test_values(:n, (1, 5, 24, 33))
                A1, A2 = T(sc) .* (triu(randn(T, n, n)) + T(2) * I), T(sc) .* triu(randn(T, n, n))
                a1, a2, Td = ArrayType(copy(A1)), ArrayType(copy(A2)), ArrayType(zeros(T, ib, n))
                NextLA.ttqrt!(n, n, ib, a1, a2, Td, ArrayType(zeros(T, n)), ArrayType(zeros(T, ib * n)))
                synchronize(a1)
                res, orth = _ttqrt_ratios(a1, a2, Td, [A1; A2], n, n, ib)
                @test res <= LAPACK_TEST_THRESHOLD
                @test orth <= LAPACK_TEST_THRESHOLD
            end
        end

        # Float16 on a GPU: the trailing update falls back to scalar indexing (B40).
        backend_name == "CPU" || @testset "Float16" begin
            @test_broken (NextLA.ttqrt!(5, 5, 2, ArrayType(triu(randn(Float16, 5, 5)) + 2I), ArrayType(triu(randn(Float16, 5, 5))),
                                        ArrayType(zeros(Float16, 2, 5)), ArrayType(zeros(Float16, 5)), ArrayType(zeros(Float16, 10))); true)
        end

        # Tiles of the size tiled QR uses (nb = 256, ib = 32) and its multiples; Float16 on a GPU is skipped (B40).
        @testset "tiles n=$n, ib=$ib, $T" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
                (n, ib) in test_cases((:n, :ib), ((256, 32), (512, 32), (1024, 32)))
            T === Float16 && backend_name != "CPU" && continue
            A1, A2 = triu(randn(T, n, n)) + T(2) * I, triu(randn(T, n, n))
            a1, a2, Td = ArrayType(copy(A1)), ArrayType(copy(A2)), ArrayType(zeros(T, ib, n))
            NextLA.ttqrt!(n, n, ib, a1, a2, Td, ArrayType(zeros(T, n)), ArrayType(zeros(T, ib * n)))
            synchronize(a1)
            res, orth = _ttqrt_ratios(a1, a2, Td, [A1; A2], n, n, ib; wide = Float64)
            @test res <= LAPACK_TEST_THRESHOLD
            @test orth <= LAPACK_TEST_THRESHOLD
        end

        # A2 with fewer rows than columns is factored only partly (B39).
        @testset "m < n, ib=$ib" for ib in (3, 8)
            T = supports_float64(ArrayType) ? Float64 : Float32
            m, n = 3, 7
            A1, A2 = triu(randn(T, n, n)) + 2I, triu(randn(T, m, n))
            a1, a2, Td = ArrayType(copy(A1)), ArrayType(copy(A2)), ArrayType(zeros(T, ib, n))
            ok = try
                NextLA.ttqrt!(m, n, ib, a1, a2, Td, ArrayType(zeros(T, n)), ArrayType(zeros(T, ib * n)))
                maximum(_ttqrt_ratios(a1, a2, Td, [A1; A2], n, m, ib)) <= LAPACK_TEST_THRESHOLD
            catch
                false
            end
            @test_broken ok
        end

        # Only A2's upper triangle is read, as the docstring says: junk below it changes nothing and is left (C21).
        @testset "junk below A2's diagonal, $T, n=$n, m=$m, ib=$ib" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)),
                (n, m, ib) in test_cases((:n, nothing, :ib), ((24, 24, 8), (7, 9, 3), (256, 256, 32), (512, 512, 32)))
            T === Float16 && backend_name != "CPU" && continue   # B40
            n > 24 && !(T <: Union{Float32, Float64}) && continue   # big tiles in the real types, as the tile tests
            A1, A2, J = triu(randn(T, n, n)) + T(2) * I, triu(randn(T, m, n)), tril(randn(T, m, n), -1)
            (x1, x2, Tx), (y1, y2, Ty) = map((A2, A2 + J)) do B
                a1, a2, Td = ArrayType(copy(A1)), ArrayType(copy(B)), ArrayType(zeros(T, ib, n))
                NextLA.ttqrt!(m, n, ib, a1, a2, Td, ArrayType(zeros(T, n)), ArrayType(zeros(T, ib * n)))
                synchronize(a1)
                Array(a1), Array(a2), Array(Td)
            end
            @test y1 == x1 && triu(y2) == triu(x2) && Ty == Tx
            @test tril(y2, -1) == J
        end

        @testset "the short form equals the long form" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A1, A2 = triu(randn(T, 24, 24)) + 2I, triu(randn(T, 24, 24))
            a, b = ArrayType(copy(A1)), ArrayType(copy(A1))
            a2, b2 = ArrayType(copy(A2)), ArrayType(copy(A2))
            Ta, Tb = ArrayType(zeros(T, 8, 24)), ArrayType(zeros(T, 8, 24))
            NextLA.ttqrt!(a, a2, Ta)
            NextLA.ttqrt!(24, 24, 8, b, b2, Tb, ArrayType(zeros(T, 24)), ArrayType(zeros(T, 192)))
            @test Array(a) == Array(b) && Array(a2) == Array(b2) && Array(Ta) == Array(Tb)
        end

        @testset "m, n or ib = 0 leave A; negative sizes are refused" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A1, A2 = ArrayType(triu(ones(T, 4, 4))), ArrayType(triu(ones(T, 4, 4)))
            for (m, n, ib) in ((0, 4, 2), (4, 0, 2), (4, 4, 0))
                NextLA.ttqrt!(m, n, ib, A1, A2, ArrayType(zeros(T, 2, 4)), ArrayType(zeros(T, 4)), ArrayType(zeros(T, 8)))
            end
            @test Array(A1) == triu(ones(T, 4, 4)) && Array(A2) == triu(ones(T, 4, 4))
            Z = ArrayType(zeros(T, 8, 8))
            for (m, n, ib) in ((-1, 8, 4), (8, -1, 4), (8, 8, -1))
                @test_throws ArgumentError NextLA.ttqrt!(m, n, ib, Z, Z, ArrayType(zeros(T, 4, 8)), ArrayType(zeros(T, 8)), ArrayType(zeros(T, 32)))
            end
        end
    end
end

# R, the reflectors (upper triangle of A2) and T within 4n eps of LAPACK's tpqrt with l = n, relative.
cpu_wanted() && @testset "TTQRT against LAPACK, $T, n=$n, ib=$ib" for T in test_types(TEST_TYPES), (n, ib) in test_cases((:n, :ib), ((7, 3), (24, 8), (33, 8)); valid = (n, ib) -> ib <= n || "LAPACK's tpqrt needs ib ≤ n")
    A1, A2 = triu(randn(T, n, n)) + T(2) * I, triu(randn(T, n, n))
    a1, a2, Tn = copy(A1), copy(A2), zeros(T, ib, n)
    NextLA.ttqrt!(n, n, ib, a1, a2, Tn, zeros(T, n), zeros(T, ib * n))
    L1, L2, Tl = copy(A1), copy(A2), zeros(T, ib, n)
    lapack_tpqrt!(T, n, n, n, ib, L1, n, L2, n, Tl, ib, zeros(T, ib * n))
    d = max(maximum(abs.(big.(triu(a1)) .- big.(triu(L1)))) / maximum(abs, L1), maximum(abs.(triu(big.(a2)) .- triu(big.(L2)))) / maximum(abs, L2),
            maximum(abs.(triu(big.(Tn)) .- triu(big.(Tl)))) / maximum(abs, Tl))
    @test Float64(d) / eps(real(T)) <= 4n
end

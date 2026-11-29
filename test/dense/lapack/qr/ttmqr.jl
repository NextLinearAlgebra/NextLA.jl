# ttmqr! (src/dense/lapack/qr/ttmqr.jl): apply Q from ttqrt! to [C1; C2] or [C1 C2] (LAPACK tpmqrt, l = n).

test_params(m = "rows of A2", n = "order of the triangle A1", ib = "inner block size")   # the number options it takes (--params)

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

# A ttqrt! factor (V2, T) of [A1; A2], A2 m×n upper triangular, and its Q formed exactly (tpqr_q) or in Float64.
function _ttmqr_factor(T, n, m, ib; wide = big)
    A1, A2 = triu(randn(T, n, n)) + T(2) * I, triu(randn(T, m, n))
    Tm = zeros(T, ib, n)
    NextLA.ttqrt!(m, n, ib, A1, A2, Tm, zeros(T, n), zeros(T, ib * n))
    return A2, Tm, wide === big ? tpqr_q(triu(A2), Tm, n, m, ib) : _tpqr_q64(triu(A2), Tm, n, m, ib)
end

# dqrt03-style ratio ‖C - op(Q) C0‖₁ / ((n + m) ‖C0‖₁ eps) of the stacked [C1; C2] or [C1 C2].
function _ttmqr_ratio(c1, c2, side, trans, Q, C1, C2; wide = big)
    Qt = trans == 'N' ? Q : Q'
    C0 = side == 'L' ? wide.([C1; C2]) : wide.([C1 C2])
    got = side == 'L' ? wide.([Array(c1); Array(c2)]) : wide.([Array(c1) Array(c2)])
    exact = side == 'L' ? Qt * C0 : C0 * Qt
    return Float64(opnorm(got - exact, 1) / (size(Q, 1) * opnorm(C0, 1) * wide(eps(real(eltype(C1))))))
end

# Applies op(Q) of order n + m to C1 (n rows or columns) and C2 (m), with q the other dimension.
function _ttmqr_apply!(side, trans, n, m, q, ib, c1, c2, V2, Tm, AT)
    T = eltype(c1)
    side == 'L' ? NextLA.ttmqr!('L', trans, n, q, m, q, n, ib, c1, c2, AT(V2), AT(Tm), AT(zeros(T, ib * q))) :
                  NextLA.ttmqr!('R', trans, q, n, q, m, n, ib, c1, c2, AT(V2), AT(Tm), AT(zeros(T, ib * q)))
end

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "TTMQR [$backend_name]" begin
        # Both sides and trans, Q from a real factorization, several shapes and block sizes.
        @testset "$T, side=$side, trans=$trans" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)),
                side in test_flags(:side, ('L', 'R')), trans in test_flags(:trans, ('N', 'C'))
            T === Float16 && backend_name != "CPU" && continue   # B40, pinned below
            for (n, m, ib) in test_cases((:n, :m, :ib), ((1, 1, 1), (5, 5, 2), (7, 7, 3), (7, 9, 3), (24, 24, 8), (16, 16, 4), (5, 5, 8)))
                V2, Tm, Q = _ttmqr_factor(T, n, m, ib)
                q = 9
                C1, C2 = side == 'L' ? (randn(T, n, q), randn(T, m, q)) : (randn(T, q, n), randn(T, q, m))
                c1, c2 = ArrayType(copy(C1)), ArrayType(copy(C2))
                _ttmqr_apply!(side, trans, n, m, q, ib, c1, c2, V2, Tm, ArrayType)
                synchronize(c1)
                @test _ttmqr_ratio(c1, c2, side, trans, Q, C1, C2) <= LAPACK_TEST_THRESHOLD
            end
        end

        # Float16 on a GPU: parfb! falls back to scalar indexing (B40).
        backend_name == "CPU" || @testset "Float16" begin
            V2, Tm, _ = _ttmqr_factor(Float16, 7, 7, 3)
            @test_broken (_ttmqr_apply!('L', 'N', 7, 7, 9, 3, ArrayType(randn(Float16, 7, 9)), ArrayType(randn(Float16, 7, 9)), V2, Tm, ArrayType); true)
        end

        # Square tiles of the size tiled QR uses (nb = 256, ib = 32) and its multiples, Q in Float64; Float16 on a GPU is skipped (B40).
        @testset "tiles n=$n, m=$m, ib=$ib, $T" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
                (n, m, ib) in test_cases((:n, :m, :ib), ((256, 256, 32), (512, 512, 32), (1024, 1024, 32));
                                                                        valid = (n, m, ib) -> m >= n || "m < n is factored only partly (B39)")
            T === Float16 && backend_name != "CPU" && continue
            V2, Tm, Q = _ttmqr_factor(T, n, m, ib; wide = Float64)
            for side in test_flags(:side, ('L', 'R')), trans in test_flags(:trans, ('N', 'C'))
                C1, C2 = side == 'L' ? (randn(T, n, n), randn(T, m, n)) : (randn(T, n, n), randn(T, n, m))
                c1, c2 = ArrayType(copy(C1)), ArrayType(copy(C2))
                _ttmqr_apply!(side, trans, n, m, n, ib, c1, c2, V2, Tm, ArrayType)
                synchronize(c1)
                @test _ttmqr_ratio(c1, c2, side, trans, Q, C1, C2; wide = Float64) <= LAPACK_TEST_THRESHOLD
            end
        end

        # Only V2's upper triangle is read: junk below it changes nothing (C21; the last block's l was one short).
        @testset "junk below V2's diagonal, $T, n=$n, m=$m, ib=$ib" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)),
                (n, m, ib) in test_cases((:n, :m, :ib), ((7, 9, 3), (8, 8, 3), (7, 7, 4), (24, 24, 8), (256, 256, 32), (512, 512, 32)))   # 8,8,3 and 7,7,4: a last partial block
            T === Float16 && backend_name != "CPU" && continue   # B40
            n > 24 && !(T <: Union{Float32, Float64}) && continue   # big tiles in the real types, as the tile tests
            A1, V2, Tm = triu(randn(T, n, n)) + T(2) * I, triu(randn(T, m, n)), zeros(T, ib, n)
            NextLA.ttqrt!(m, n, ib, A1, V2, Tm, zeros(T, n), zeros(T, ib * n))
            Vj = triu(V2) + tril(randn(T, m, n), -1)
            for side in test_flags(:side, ('L', 'R')), trans in test_flags(:trans, ('N', 'C'))
                C1, C2 = side == 'L' ? (randn(T, n, 9), randn(T, m, 9)) : (randn(T, 9, n), randn(T, 9, m))
                (a1, b1), (a2, b2) = ((ArrayType(copy(C)) for _ in 1:2) for C in (C1, C2))
                _ttmqr_apply!(side, trans, n, m, 9, ib, a1, a2, triu(V2), Tm, ArrayType)
                _ttmqr_apply!(side, trans, n, m, 9, ib, b1, b2, Vj, Tm, ArrayType)
                synchronize(b1)
                @test Array(b1) == Array(a1) && Array(b2) == Array(a2)
            end
        end

        @testset "real trans = 'T' is 'C', $T" for T in backend_types(ArrayType, (Float32, Float64))
            V2, Tm, _ = _ttmqr_factor(T, 7, 7, 3)
            C1, C2 = randn(T, 7, 9), randn(T, 7, 9)
            a1, a2, b1, b2 = ArrayType(copy(C1)), ArrayType(copy(C2)), ArrayType(copy(C1)), ArrayType(copy(C2))
            _ttmqr_apply!('L', 'T', 7, 7, 9, 3, a1, a2, V2, Tm, ArrayType)
            _ttmqr_apply!('L', 'C', 7, 7, 9, 3, b1, b2, V2, Tm, ArrayType)
            @test Array(a1) == Array(b1) && Array(a2) == Array(b2)
        end

        @testset "the short form equals the long form, side=$side" for side in test_flags(:side, ('L', 'R'))
            T = supports_float64(ArrayType) ? Float64 : Float32
            V2, Tm, _ = _ttmqr_factor(T, 7, 7, 3)
            C1, C2 = side == 'L' ? (randn(T, 7, 9), randn(T, 7, 9)) : (randn(T, 9, 7), randn(T, 9, 7))
            a1, a2, b1, b2 = ArrayType(copy(C1)), ArrayType(copy(C2)), ArrayType(copy(C1)), ArrayType(copy(C2))
            NextLA.ttmqr!(side, 'C', a1, a2, ArrayType(V2), ArrayType(Tm))
            _ttmqr_apply!(side, 'C', 7, 7, 9, 3, b1, b2, V2, Tm, ArrayType)
            @test Array(a1) == Array(b1) && Array(a2) == Array(b2)
        end

        @testset "k = 0 leaves C; bad side or trans is refused" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            C1, C2 = randn(T, 8, 8), randn(T, 8, 8)
            a1, a2 = ArrayType(copy(C1)), ArrayType(copy(C2))
            NextLA.ttmqr!('L', 'N', 8, 8, 8, 8, 0, 0, a1, a2, ArrayType(zeros(T, 8, 0)), ArrayType(zeros(T, 0, 0)), ArrayType(zeros(T, 0)))
            @test Array(a1) == C1 && Array(a2) == C2
            Z = ArrayType(zeros(T, 8, 8))
            @test_throws ArgumentError NextLA.ttmqr!('X', 'N', 8, 8, 8, 8, 4, 2, Z, Z, ArrayType(zeros(T, 8, 4)), ArrayType(zeros(T, 2, 4)), ArrayType(zeros(T, 16)))
            @test_throws ArgumentError NextLA.ttmqr!('L', 'X', 8, 8, 8, 8, 4, 2, Z, Z, ArrayType(zeros(T, 8, 4)), ArrayType(zeros(T, 2, 4)), ArrayType(zeros(T, 16)))
        end

        @testset "lowercase flags give the same result" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            V2, Tm, _ = _ttmqr_factor(T, 7, 7, 3)
            Vd, Td = ArrayType(V2), ArrayType(Tm)
            for side in test_flags(:side, ('L', 'R')), trans in test_flags(:trans, ('N', 'C', 'T'))
                C1, C2 = side == 'L' ? (randn(T, 7, 9), randn(T, 7, 9)) : (randn(T, 9, 7), randn(T, 9, 7))
                (a1, b1, c1, d1), (a2, b2, c2, d2) = ((ArrayType(copy(C)) for _ in 1:4) for C in (C1, C2))
                dims = side == 'L' ? (7, 9, 7, 9) : (9, 7, 9, 7)
                NextLA.ttmqr!(side, trans, dims..., 7, 3, a1, a2, Vd, Td, ArrayType(zeros(T, 27)))
                NextLA.ttmqr!(lowercase(side), lowercase(trans), dims..., 7, 3, b1, b2, Vd, Td, ArrayType(zeros(T, 27)))
                NextLA.ttmqr!(side, trans, c1, c2, Vd, Td)
                NextLA.ttmqr!(lowercase(side), lowercase(trans), d1, d2, Vd, Td)
                @test Array(b1) == Array(a1) && Array(b2) == Array(a2)
                @test Array(d1) == Array(c1) && Array(d2) == Array(c2)
            end
        end
    end
end

# The same C1, C2 as LAPACK's tpmqrt (l = n), within 2(n + m) eps relative.
cpu_wanted() && @testset "TTMQR against LAPACK, $T, side=$side, trans=$trans" for T in test_types(TEST_TYPES), side in test_flags(:side, ('L', 'R')), trans in test_flags(:trans, ('N', 'C'))
    for (n, m, ib) in test_cases((:n, :m, :ib), ((7, 7, 3), (24, 24, 8), (16, 16, 4)); valid = (n, m, ib) -> ib > n ? "LAPACK's tpmqrt needs ib ≤ n" :
                                                                                     m != n ? "this comparison takes m = n (ttqrt!'s triangle is the top of A2, LAPACK's l = n triangle the bottom)" : true)
        V2, Tm, _ = _ttmqr_factor(T, n, m, ib)
        C1, C2 = side == 'L' ? (randn(T, n, 9), randn(T, m, 9)) : (randn(T, 9, n), randn(T, 9, m))
        c1, c2, L1, L2 = copy(C1), copy(C2), copy(C1), copy(C2)
        _ttmqr_apply!(side, trans, n, m, 9, ib, c1, c2, V2, Tm, Array)
        lapack_tpmqrt!(T, side, (T <: Real && trans == 'C') ? 'T' : trans, m, V2, Tm, L1, L2)
        L = side == 'L' ? [L1; L2] : [L1 L2]
        got = side == 'L' ? [c1; c2] : [c1 c2]
        @test maximum(abs.(big.(got) .- big.(L))) / (maximum(abs, L) * eps(real(T))) <= 2 * (n + m)
    end
end

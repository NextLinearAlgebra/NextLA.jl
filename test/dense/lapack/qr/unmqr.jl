# unmqr! (src/dense/lapack/qr/unmqr.jl): C := op(Q) C or C op(Q), Q from geqrt!, block by block.

test_params(m = "rows of C", n = "columns of C", ib = "inner block size")   # the number options it takes (--params)

# A geqrt! factor of an nq×k panel with block size ib, and its Q formed from the blocks in BigFloat (or Float64 for big tiles).
function _unmqr_panel(T, nq, k, ib; wide = big)
    F, Tm = randn(T, nq, k), zeros(T, ib, k)
    NextLA.geqrt!(nq, k, ib, F, Tm, zeros(T, k), zeros(T, ib * k))
    W, Tb = wide.(F), wide.(Tm)
    Q = Matrix{eltype(W)}(I, nq, nq)
    for i in reverse(collect(1:ib:k))
        sb = min(ib, k - i + 1)
        V = zeros(eltype(W), nq, sb)
        for j in 1:sb
            V[i+j-1, j] = 1
            V[i+j:nq, j] = W[i+j:nq, i+j-1]
        end
        Q -= V * (UpperTriangular(Tb[1:sb, i:i+sb-1]) * (V' * Q))
    end
    return F, Tm, Q
end

# dqrt03-style ratio ‖C - op(Q) C0‖₁ / (max(m, n) ‖C0‖₁ eps).
function _unmqr_ratio(C, side, trans, Q, C0; wide = big)
    Qt = trans == 'N' ? Q : Q'
    exact = side == 'L' ? Qt * wide.(C0) : wide.(C0) * Qt
    return Float64(opnorm(wide.(Array(C)) - exact, 1) / (max(size(C0)...) * opnorm(wide.(C0), 1) * wide(eps(real(eltype(C0))))))
end

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "UNMQR [$backend_name]" begin
        # Both sides and trans, square and rectangular C, k = 1, 5 and the whole order, ib = 1 to 32.
        @testset "$T, side=$side, trans=$trans" for T in backend_types(ArrayType, TEST_TYPES),
                side in test_flags(:side, ('L', 'R')), trans in test_flags(:trans, ('N', 'C'))
            for (m, n) in test_cases((:m, :n), ((1, 1), (5, 1), (1, 5), (33, 20), (20, 33), (64, 64))), ib in test_values(:ib, (1, 3, 8, 32))
                nq = side == 'L' ? m : n
                for k in unique((1, min(5, nq), nq))
                    F, Tm, Q = _unmqr_panel(T, nq, k, ib)
                    C0 = randn(T, m, n)
                    Cd = ArrayType(copy(C0))
                    NextLA.unmqr!(side, trans, m, n, k, ib, ArrayType(F), nq, ArrayType(Tm), Cd, ArrayType(zeros(T, side == 'L' ? n : m, ib)))
                    synchronize(Cd)
                    @test _unmqr_ratio(Cd, side, trans, Q, C0) <= LAPACK_TEST_THRESHOLD
                end
            end
        end

        # Float16: the CPU is checked; on a GPU larfb! falls back to scalar indexing (B36).
        @testset "Float16, side=$side, trans=$trans" for side in test_flags(:side, ('L', 'R')), trans in test_flags(:trans, ('N', 'C'))
            F, Tm, Q = _unmqr_panel(Float16, 20, 7, 3)
            C0 = side == 'L' ? randn(Float16, 20, 9) : randn(Float16, 9, 20)
            Cd = ArrayType(copy(C0))
            apply_q!() = NextLA.unmqr!(side, trans, size(C0)..., 7, 3, ArrayType(F), 20, ArrayType(Tm), Cd, ArrayType(zeros(Float16, 9, 3)))
            if backend_name == "CPU"
                apply_q!()
                @test _unmqr_ratio(Cd, side, trans, Q, C0) <= LAPACK_TEST_THRESHOLD
            else
                @test_broken (apply_q!(); true)
            end
        end

        # Tiles of the size tiled QR uses (nb = 256, ib = 32) and its multiples, Q in Float64; Float16 on a GPU is skipped (B36).
        @testset "tile m=$m, n=$n, ib=$ib, $T, side=$side" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
                (m, n, ib) in test_cases((:m, :n, :ib), ((256, 256, 32), (512, 512, 32), (1024, 1024, 32))), side in test_flags(:side, ('L', 'R'))
            T === Float16 && backend_name != "CPU" && continue
            nq = side == 'L' ? m : n
            F, Tm, Q = _unmqr_panel(T, nq, nq, ib; wide = Float64)
            for trans in test_flags(:trans, ('N', 'C'))
                C0 = randn(T, m, n)
                Cd = ArrayType(copy(C0))
                NextLA.unmqr!(side, trans, m, n, nq, ib, ArrayType(F), nq, ArrayType(Tm), Cd, ArrayType(zeros(T, side == 'L' ? n : m, ib)))
                synchronize(Cd)
                @test _unmqr_ratio(Cd, side, trans, Q, C0; wide = Float64) <= LAPACK_TEST_THRESHOLD
            end
        end

        @testset "real trans = 'T' is 'C', $T" for T in backend_types(ArrayType, (Float32, Float64))
            F, Tm, _ = _unmqr_panel(T, 10, 4, 2)
            C0 = randn(T, 10, 6)
            a, b = ArrayType(copy(C0)), ArrayType(copy(C0))
            NextLA.unmqr!('L', 'T', 10, 6, 4, 2, ArrayType(F), 10, ArrayType(Tm), a, ArrayType(zeros(T, 6, 2)))
            NextLA.unmqr!('L', 'C', 10, 6, 4, 2, ArrayType(F), 10, ArrayType(Tm), b, ArrayType(zeros(T, 6, 2)))
            @test Array(a) == Array(b)
        end

        # k larger than the order of Q is clamped to it, as the tile routines rely on.
        @testset "k is clamped to the order of Q" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            F, Tm, _ = _unmqr_panel(T, 10, 4, 2)
            C0 = randn(T, 10, 6)
            a, b = ArrayType(copy(C0)), ArrayType(copy(C0))
            NextLA.unmqr!('L', 'N', 10, 6, 40, 2, ArrayType(F), 10, ArrayType(Tm), a, ArrayType(zeros(T, 6, 2)))
            NextLA.unmqr!('L', 'N', 10, 6, 4, 2, ArrayType(F), 10, ArrayType(Tm), b, ArrayType(zeros(T, 6, 2)))
            @test Array(a) == Array(b)
        end

        # C a view inside a larger matrix: only the view changes.
        @testset "C a view, $T" for T in backend_types(ArrayType, TEST_TYPES)
            F, Tm, Q = _unmqr_panel(T, 10, 4, 2)
            Big0 = randn(T, 14, 9)
            Bd = ArrayType(copy(Big0))
            NextLA.unmqr!('L', 'C', 10, 6, 4, 2, ArrayType(F), 10, ArrayType(Tm), view(Bd, 3:12, 2:7), ArrayType(zeros(T, 6, 2)))
            B = Array(Bd)
            @test _unmqr_ratio(B[3:12, 2:7], 'L', 'C', Q, Big0[3:12, 2:7]) <= LAPACK_TEST_THRESHOLD
            outside = trues(14, 9); outside[3:12, 2:7] .= false
            @test B[outside] == Big0[outside]
        end

        @testset "the short form equals the long form and checks C" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            F, Tm, _ = _unmqr_panel(T, 10, 4, 2)
            C0 = randn(T, 10, 6)
            a, b = ArrayType(copy(C0)), ArrayType(copy(C0))
            @test NextLA.unmqr!('L', 'C', ArrayType(F), ArrayType(Tm), a) === a   # the short form returns C
            NextLA.unmqr!('L', 'C', 10, 6, 4, 2, ArrayType(F), 10, ArrayType(Tm), b, ArrayType(zeros(T, 6, 2)))
            @test Array(a) == Array(b)
            @test_throws ArgumentError NextLA.unmqr!('L', 'C', ArrayType(F), ArrayType(Tm), ArrayType(randn(T, 9, 6)))
        end

        @testset "k = 0 leaves C; bad arguments are refused" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            F, Tm, _ = _unmqr_panel(T, 10, 4, 2)
            C0 = randn(T, 10, 6)
            Cd, w = ArrayType(copy(C0)), ArrayType(zeros(T, 6, 2))
            NextLA.unmqr!('L', 'N', 10, 6, 0, 2, ArrayType(F), 10, ArrayType(Tm), Cd, w)
            @test Array(Cd) == C0
            Fd, Td = ArrayType(F), ArrayType(Tm)
            @test_throws ArgumentError NextLA.unmqr!('X', 'N', 10, 6, 4, 2, Fd, 10, Td, Cd, w)
            @test_throws ArgumentError NextLA.unmqr!('L', 'X', 10, 6, 4, 2, Fd, 10, Td, Cd, w)
            @test_throws ArgumentError NextLA.unmqr!('L', 'N', -1, 6, 4, 2, Fd, 10, Td, Cd, w)
            @test_throws ArgumentError NextLA.unmqr!('L', 'N', 10, 6, -1, 2, Fd, 10, Td, Cd, w)
            @test_throws ArgumentError NextLA.unmqr!('L', 'N', 10, 6, 4, 2, Fd, 5, Td, Cd, w)
        end

        @testset "lowercase flags give the same result" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            F, Tm, _ = _unmqr_panel(T, 10, 4, 2)
            F, Tm = ArrayType(F), ArrayType(Tm)
            for side in test_flags(:side, ('L', 'R')), trans in test_flags(:trans, ('N', 'C', 'T'))
                C0 = side == 'L' ? randn(T, 10, 6) : randn(T, 6, 10)
                a, b, c, d = (ArrayType(copy(C0)) for _ in 1:4)
                NextLA.unmqr!(side, trans, size(C0)..., 4, 2, F, 10, Tm, a, ArrayType(zeros(T, 6, 2)))
                NextLA.unmqr!(lowercase(side), lowercase(trans), size(C0)..., 4, 2, F, 10, Tm, b, ArrayType(zeros(T, 6, 2)))
                NextLA.unmqr!(side, trans, F, Tm, c)
                NextLA.unmqr!(lowercase(side), lowercase(trans), F, Tm, d)
                @test Array(b) == Array(a) && Array(d) == Array(c)
            end
        end
    end
end

# The same C as LAPACK's gemqrt, within 2 max(m, n) eps relative (ib <= k, which LAPACK requires).
cpu_wanted() && @testset "UNMQR against LAPACK, $T, side=$side, trans=$trans" for T in test_types(TEST_TYPES), side in test_flags(:side, ('L', 'R')), trans in test_flags(:trans, ('N', 'C'))
    for (m, n, k, ib) in test_cases((:m, :n, nothing, :ib), ((33, 20, 5, 3), (64, 64, 64, 8), (20, 33, 20, 8));
                                    valid = (m, n, k, ib) -> ib <= min(k, side == 'L' ? m : n) || "LAPACK's gemqrt needs ib ≤ k = $(min(k, side == 'L' ? m : n))")
        nq = side == 'L' ? m : n
        k = min(k, nq)
        F, Tm, _ = _unmqr_panel(T, nq, k, ib)
        C0 = randn(T, m, n)
        Cn, Cl = copy(C0), copy(C0)
        NextLA.unmqr!(side, trans, m, n, k, ib, F, nq, Tm, Cn, zeros(T, side == 'L' ? n : m, ib))
        LAPACK.gemqrt!(side, (T <: Real && trans == 'C') ? 'T' : trans, F, Tm, Cl)
        @test maximum(abs.(big.(Cn) .- big.(Cl))) / (maximum(abs, Cl) * eps(real(T))) <= 2 * max(m, n)
    end
end

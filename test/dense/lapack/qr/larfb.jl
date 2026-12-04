# larfb! (src/dense/lapack/qr/larfb.jl): C := H C, Hᴴ C, C H or C Hᴴ with H = I - V T Vᴴ (forward, columnwise).

test_params(m = "rows of C", n = "columns of C")   # the number options it takes (--params)

# Returns V (p×k, junk above and on the unit diagonal), W (V as larfb! reads it), Tu = larft's T, Tj = Tu with junk below.
function _larfb_inputs(T, p, k)
    V = 3 .* randn(T, p, k)
    W = tril(V, -1) + Matrix{T}(I, p, k)
    tau = T[2 / real(sum(abs2, W[:, j])) for j in 1:k]
    Tm = zeros(T, k, k)
    NextLA.larft!('F', 'C', p, k, W, tau, Tm)
    return V, W, triu(Tm), triu(Tm) + tril(3 .* randn(T, k, k), -1)
end

# dqrt03-style ratio ‖C - op(H) C0‖₁ / (max(m, n) ‖C0‖₁ eps), op(H) built exactly in BigFloat.
function _larfb_ratio(C, side, trans, W, Tu, C0)
    Wb, Cb = big.(W), big.(C0)
    H = I - Wb * big.(Tu) * Wb'
    Ht = trans == 'N' ? H : H'
    exact = side == 'L' ? Ht * Cb : Cb * Ht
    return Float64(opnorm(big.(Array(C)) - exact, 1) / (max(size(C0)...) * opnorm(Cb, 1) * big(eps(real(eltype(C0))))))
end

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "LARFB [$backend_name]" begin
        # Both sides and trans, square and rectangular, k = 1, 4 and the whole panel.
        @testset "$T, side=$side, trans=$trans" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)),
                side in test_flags(:side, ('L', 'R')), trans in test_flags(:trans, ('N', 'C'))
            if T === Float16 && backend_name != "CPU"
                # Float16 on a GPU: no device triangular multiply, so scalar indexing (B36).
                V, W, Tu, Tj = _larfb_inputs(T, 5, 3)
                @test_broken (NextLA.larfb!(side, trans, 'F', 'C', ArrayType(V), ArrayType(Tj), ArrayType(randn(T, 5, 5))); true)
                continue
            end
            for (m, n) in test_cases((:m, :n), ((1, 1), (5, 4), (4, 5), (33, 20), (20, 33), (64, 64)))
                p = side == 'L' ? m : n
                for k in unique((1, min(4, p), p))
                    V, W, Tu, Tj = _larfb_inputs(T, p, k)
                    C0 = randn(T, m, n)
                    Cd = ArrayType(copy(C0))
                    NextLA.larfb!(side, trans, 'F', 'C', ArrayType(V), ArrayType(Tj), Cd)
                    synchronize(Cd)
                    @test _larfb_ratio(Cd, side, trans, W, Tu, C0) <= LAPACK_TEST_THRESHOLD
                end
            end
        end

        @testset "trans = 'T' is 'C' for real $T" for T in backend_types(ArrayType, (Float32, Float64))
            V, _, _, Tj = _larfb_inputs(T, 8, 3)
            C0 = randn(T, 8, 5)
            a, b = ArrayType(copy(C0)), ArrayType(copy(C0))
            NextLA.larfb!('L', 'T', 'F', 'C', ArrayType(V), ArrayType(Tj), a)
            NextLA.larfb!('L', 'C', 'F', 'C', ArrayType(V), ArrayType(Tj), b)
            @test Array(a) == Array(b)
        end

        # C and V views of larger matrices: only C's view changes.
        @testset "views, $T" for T in backend_types(ArrayType, TEST_TYPES)
            V, W, Tu, Tj = _larfb_inputs(T, 8, 3)
            Big0 = randn(T, 12, 9)
            Bd = ArrayType(copy(Big0))
            Vb = ArrayType(zeros(T, 10, 5)); Vb[2:9, 2:4] .= ArrayType(V)
            NextLA.larfb!('L', 'C', 'F', 'C', view(Vb, 2:9, 2:4), ArrayType(Tj), view(Bd, 3:10, 2:6))
            synchronize(Bd)
            B = Array(Bd)
            @test _larfb_ratio(B[3:10, 2:6], 'L', 'C', W, Tu, Big0[3:10, 2:6]) <= LAPACK_TEST_THRESHOLD
            outside = trues(12, 9); outside[3:10, 2:6] .= false
            @test B[outside] == Big0[outside]
        end

        @testset "the short form equals the long form, side=$side" for side in test_flags(:side, ('L', 'R'))
            T = supports_float64(ArrayType) ? Float64 : Float32
            V, _, _, Tj = _larfb_inputs(T, 10, 3)
            C0 = side == 'L' ? randn(T, 10, 8) : randn(T, 8, 10)
            a, b = ArrayType(copy(C0)), ArrayType(copy(C0))
            NextLA.larfb!(side, 'N', 'F', 'C', size(C0)..., 3, ArrayType(V), 10, ArrayType(Tj), a, ArrayType(zeros(T, 8, 3)))
            NextLA.larfb!(side, 'N', 'F', 'C', ArrayType(V), ArrayType(Tj), b)
            @test Array(a) == Array(b)
        end

        @testset "m, n or k = 0 leave C" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            C0 = randn(T, 5, 5)
            Cd = ArrayType(copy(C0))
            NextLA.larfb!('L', 'N', 'F', 'C', 5, 5, 0, ArrayType(zeros(T, 5, 0)), 5, ArrayType(zeros(T, 0, 0)), Cd, ArrayType(zeros(T, 5, 0)))
            NextLA.larfb!('L', 'N', 'F', 'C', 0, 5, 2, ArrayType(zeros(T, 0, 2)), 1, ArrayType(zeros(T, 2, 2)), ArrayType(zeros(T, 0, 5)), ArrayType(zeros(T, 5, 2)))
            @test Array(Cd) == C0
        end

        @testset "backward or rowwise reflectors and bad flags are refused" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            V, C = ArrayType(randn(T, 5, 3)), ArrayType(randn(T, 5, 4))
            Tm = ArrayType(randn(T, 3, 3))
            for (d, s) in (('B', 'C'), ('F', 'R'), ('B', 'R'))
                @test_throws ArgumentError NextLA.larfb!('L', 'N', d, s, V, Tm, C)
            end
            @test_throws ArgumentError NextLA.larfb!('X', 'N', 'F', 'C', V, Tm, C)
            @test_throws ArgumentError NextLA.larfb!('L', 'X', 'F', 'C', V, Tm, C)
        end

        @testset "lowercase flags give the same result" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            V, _, _, Tj = ArrayType.(_larfb_inputs(T, 10, 3))
            for side in test_flags(:side, ('L', 'R')), trans in test_flags(:trans, ('N', 'C', 'T'))
                C0 = side == 'L' ? randn(T, 10, 8) : randn(T, 8, 10)
                a, b, c, d = (ArrayType(copy(C0)) for _ in 1:4)
                NextLA.larfb!(side, trans, 'F', 'C', size(C0)..., 3, V, 10, Tj, a, ArrayType(zeros(T, 8, 3)))
                NextLA.larfb!(lowercase(side), lowercase(trans), 'f', 'c', size(C0)..., 3, V, 10, Tj, b, ArrayType(zeros(T, 8, 3)))
                NextLA.larfb!(side, trans, 'F', 'C', V, Tj, c)
                NextLA.larfb!(lowercase(side), lowercase(trans), 'f', 'c', V, Tj, d)
                @test Array(b) == Array(a) && Array(d) == Array(c)
            end
        end
    end
end

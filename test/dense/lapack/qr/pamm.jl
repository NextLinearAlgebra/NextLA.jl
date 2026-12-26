# pamm! (src/dense/lapack/qr/pamm.jl): W = A1 + op(V) A2 or A2 = A2 - op(V) W, the products inside parfb!.

test_params(m = "rows of A2", n = "columns of A1 and A2", k = "number of reflectors")   # the number options it takes (--params)

# op(V) and the side it multiplies on, per PLASMA core_zpamm: Vᴴ or V by side and storage, for 'W'; the other for 'A'.
_pamm_opV(op, side, storev, V) = ((side == 'L') == (storev == 'C')) == (op == 'W') ? V' : V

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "PAMM [$backend_name]" begin
        # Every op, side, storage and direction (l = 0; the pentagonal l > 0 is checked through parfb!).
        @testset "$T, op=$op, $side$storev$direct" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)), op in ('W', 'A'),
                side in test_flags(:side, ('L', 'R')), storev in ('C', 'R'), direct in ('F', 'B')
            T === Float16 && backend_name != "CPU" && VERSION >= v"1.11" && continue   # B40, pinned below
            for (k, m, n) in test_cases((:k, :m, :n), ((1, 1, 1), (4, 7, 5), (8, 20, 13)))
                V = randn(T, storev == 'C' ? (m, k) : (k, m))
                A1, A2, W0 = side == 'L' ? (randn(T, k, n), randn(T, m, n), randn(T, k, n)) : (randn(T, n, k), randn(T, n, m), randn(T, n, k))
                a1, a2, w = ArrayType(copy(A1)), ArrayType(copy(A2)), ArrayType(copy(W0))
                NextLA.pamm!(op, side, storev, direct, size(A2)..., k, 0, a1, a2, ArrayType(V), w)
                synchronize(w)
                P = big.(_pamm_opV(op, side, storev, V))
                B, X, Y = op == 'W' ? (big.(A1), P, big.(A2)) : (big.(A2), P, big.(W0))
                exact = op == 'W' ? (side == 'L' ? B + X * Y : B + Y * X) : (side == 'L' ? B - X * Y : B - Y * X)
                gauge = abs.(B) .+ (side == 'L' ? abs.(X) * abs.(Y) : abs.(Y) * abs.(X))
                got = big.(Array(op == 'W' ? w : a2))
                @test Float64(maximum(abs.(got .- exact) ./ gauge)) / eps(real(T)) <= k + 2
            end
        end

        # Float16 on a GPU from Julia 1.11 falls back to scalar indexing (B40; 1.10 works).
        (backend_name == "CPU" || VERSION < v"1.11") || @testset "Float16" begin
            ok = try
                for op in ('W', 'A'), side in test_flags(:side, ('L', 'R')), storev in ('C', 'R')
                    V = ArrayType(randn(Float16, storev == 'C' ? (7, 4) : (4, 7)))
                    A1, A2, W = side == 'L' ? (randn(Float16, 4, 5), randn(Float16, 7, 5), randn(Float16, 4, 5)) :
                                              (randn(Float16, 5, 4), randn(Float16, 5, 7), randn(Float16, 5, 4))
                    NextLA.pamm!(op, side, storev, 'F', size(A2)..., 4, 0, ArrayType(A1), ArrayType(A2), V, ArrayType(W))
                end
                true
            catch
                false
            end
            @test_broken ok
        end

        @testset "m, n or k = 0 leave W" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A1, A2, V = ArrayType(rand(T, 5, 5)), ArrayType(rand(T, 10, 5)), ArrayType(rand(T, 10, 5))
            W0 = rand(T, 5, 5)
            for (m, n, k) in ((0, 5, 5), (10, 0, 5), (10, 5, 0))
                W = ArrayType(copy(W0))
                NextLA.pamm!('W', 'L', 'C', 'F', m, n, k, 3, A1, A2, V, W)
                @test Array(W) == W0
            end
        end

        @testset "bad flags and negative sizes are refused" begin
            Z = ArrayType(zeros(supports_float64(ArrayType) ? Float64 : Float32, 4, 4))
            for args in (('X', 'L', 'C', 'F', 4, 4, 4, 0), ('W', 'X', 'C', 'F', 4, 4, 4, 0), ('W', 'L', 'X', 'F', 4, 4, 4, 0),
                         ('W', 'L', 'C', 'X', 4, 4, 4, 0), ('W', 'L', 'C', 'F', -1, 4, 4, 0), ('W', 'L', 'C', 'F', 4, 4, 4, -1))
                @test_throws ArgumentError NextLA.pamm!(args..., Z, Z, Z, Z)
            end
        end

        @testset "lowercase flags give the same result" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            for op in ('W', 'A'), side in test_flags(:side, ('L', 'R')), storev in ('C', 'R'), direct in ('F', 'B')
                V = ArrayType(randn(T, storev == 'C' ? (7, 4) : (4, 7)))
                A1, A2, W0 = side == 'L' ? (randn(T, 4, 5), randn(T, 7, 5), randn(T, 4, 5)) : (randn(T, 5, 4), randn(T, 5, 7), randn(T, 5, 4))
                (a1, b1), (a2, b2), (w, x) = ((ArrayType(copy(A)) for _ in 1:2) for A in (A1, A2, W0))
                NextLA.pamm!(op, side, storev, direct, size(A2)..., 4, 0, a1, a2, V, w)
                NextLA.pamm!(lowercase.((op, side, storev, direct))..., size(A2)..., 4, 0, b1, b2, V, x)
                @test Array(x) == Array(w) && Array(b2) == Array(a2)
            end
        end
    end
end

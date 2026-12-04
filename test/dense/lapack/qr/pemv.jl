# pemv! (src/dense/lapack/qr/pemv.jl): y = α op(A) x + β y with A pentagonal (PLASMA core_zpemv).

test_params(m = "rows of A", n = "columns of A")   # the number options it takes (--params)

# A as pemv! reads it: columnwise, the last l rows upper triangular; rowwise, the last l columns lower triangular.
_pemv_pentagon(A, storev, m, n, l) = storev == 'C' ? [A[1:m-l, :]; triu(A[m-l+1:m, :])] : [A[:, 1:n-l] tril(A[:, n-l+1:n])]

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "PEMV [$backend_name]" begin
        # Columnwise with (conjugate) transpose and rowwise without, l from 0 to min(m, n); per element within γ.
        @testset "$T, storev=$storev" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)), storev in ('C', 'R')
            T === Float16 && backend_name != "CPU" && continue   # B40, pinned below
            trans = storev == 'R' ? 'N' : (T <: Complex ? 'C' : 'T')
            for (m, n, l) in test_cases((:m, :n, nothing), ((1, 1, 1), (7, 5, 0), (7, 5, 1), (7, 5, 3), (7, 5, 5), (5, 7, 5), (9, 9, 9), (33, 20, 7));
                                       valid = (m, n, l) -> l <= min(m, n) || "needs l = $l ≤ min(m, n)")
                A, α, β = randn(T, m, n), T(1.5), T(-0.5)
                x, y = randn(T, storev == 'C' ? m : n), randn(T, storev == 'C' ? n : m)
                yd = ArrayType(copy(y))
                NextLA.pemv!(trans, storev, m, n, l, α, ArrayType(A), ArrayType(copy(x)), β, yd, ArrayType(zeros(T, max(m, n))))
                synchronize(yd)
                P = big.(_pemv_pentagon(A, storev, m, n, l))
                opP = storev == 'R' ? P : (trans == 'C' ? P' : transpose(P))
                exact = big(α) .* (opP * big.(x)) .+ big(β) .* big.(y)
                gauge = abs(big(α)) .* (abs.(opP) * abs.(big.(x))) .+ abs(big(β)) .* abs.(big.(y))
                @test Float64(maximum(abs.(big.(Array(yd)) .- exact) ./ gauge)) / eps(real(T)) <= max(m, n) + 2
            end
        end

        # Float16 on a GPU falls back to scalar indexing (B40).
        backend_name == "CPU" || @testset "Float16" begin
            ok = try
                for (trans, storev) in (('T', 'C'), ('N', 'R'))
                    NextLA.pemv!(trans, storev, 7, 5, 3, Float16(1.5), ArrayType(randn(Float16, 7, 5)), ArrayType(randn(Float16, storev == 'C' ? 7 : 5)),
                                 Float16(0.5), ArrayType(randn(Float16, storev == 'C' ? 5 : 7)), ArrayType(zeros(Float16, 7)))
                end
                true
            catch
                false
            end
            @test_broken ok
        end

        @testset "α = 0 gives β y" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            y = ArrayType(T[1, 2, 3, 4])
            NextLA.pemv!('C', 'C', 5, 4, 2, zero(T), ArrayType(randn(T, 5, 4)), ArrayType(randn(T, 5)), T(2), y, ArrayType(zeros(T, 5)))
            @test Array(y) == [2, 4, 6, 8]
        end

        # The short form uses l = min(m, n).
        @testset "the short form equals the long form, storev=$storev" for storev in ('C', 'R')
            T = supports_float64(ArrayType) ? ComplexF64 : ComplexF32
            trans, (m, n, l) = storev == 'C' ? 'C' : 'N', (9, 7, 7)
            A, x0 = randn(T, m, n), randn(T, storev == 'C' ? m : n)
            y0 = randn(T, storev == 'C' ? n : m)
            a, b = ArrayType(copy(y0)), ArrayType(copy(y0))
            NextLA.pemv!(trans, storev, m, n, l, T(1.5), ArrayType(A), ArrayType(copy(x0)), T(0.5), a, ArrayType(zeros(T, max(m, n))))
            NextLA.pemv!(trans, storev, T(1.5), ArrayType(A), ArrayType(copy(x0)), T(0.5), b)
            @test Array(a) == Array(b)
        end

        @testset "bad flags and l are refused" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A, x, y, w = ArrayType(randn(T, 5, 4)), ArrayType(randn(T, 5)), ArrayType(zeros(T, 4)), ArrayType(zeros(T, 5))
            for (trans, storev) in (('X', 'C'), ('C', 'X'), ('N', 'C'), ('C', 'R'))
                @test_throws ArgumentError NextLA.pemv!(trans, storev, 5, 4, 2, one(T), A, x, zero(T), y, w)
            end
            @test_throws ArgumentError NextLA.pemv!('C', 'C', 5, 4, 5, one(T), A, x, zero(T), y, w)
        end

        @testset "lowercase flags give the same result" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A = ArrayType(randn(T, 7, 5))
            for (trans, storev) in (('T', 'C'), ('C', 'C'), ('N', 'R'))
                x, y0 = ArrayType(randn(T, storev == 'C' ? 7 : 5)), randn(T, storev == 'C' ? 5 : 7)
                a, b, c, d = (ArrayType(copy(y0)) for _ in 1:4)
                NextLA.pemv!(trans, storev, 7, 5, 3, T(1.5), A, x, T(0.5), a, ArrayType(zeros(T, 7)))
                NextLA.pemv!(lowercase(trans), lowercase(storev), 7, 5, 3, T(1.5), A, x, T(0.5), b, ArrayType(zeros(T, 7)))
                NextLA.pemv!(trans, storev, T(1.5), A, x, T(0.5), c)
                NextLA.pemv!(lowercase(trans), lowercase(storev), T(1.5), A, x, T(0.5), d)
                @test Array(b) == Array(a) && Array(d) == Array(c)
            end
        end
    end
end

# larf! (src/dense/lapack/qr/larf.jl): C := (I - τ v vᴴ) C, or C (I - τ v vᴴ).

test_params(m = "rows of C", n = "columns of C")   # the number options it takes (--params)

# Largest per-element |C - exact| / (gauge eps (k + 2)): the dot-product bound γ_k with a margin, exact in BigFloat.
function _larf_ratio(C, side, v, τ, C0)
    Vb, Cb, t = big.(v), big.(C0), big(τ)
    k = length(v)
    exact = side == 'L' ? Cb .- t .* Vb * (Vb' * Cb) : Cb .- t .* (Cb * Vb) * Vb'
    gauge = side == 'L' ? abs.(Cb) .+ abs(t) .* abs.(Vb) * (abs.(Vb)' * abs.(Cb)) :
                          abs.(Cb) .+ abs(t) .* (abs.(Cb) * abs.(Vb)) * abs.(Vb)'
    err = abs.(big.(Array(C)) .- exact)
    return Float64(maximum(ifelse.(iszero.(gauge), err, err ./ gauge); init=big(0)) / (big(eps(real(eltype(C0)))) * (k + 2)))
end

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "LARF [$backend_name]" begin
        # Both sides, square and rectangular, v with stride 1 and 2.
        @testset "$T, side=$side, incv=$incv" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)),
                side in test_flags(:side, ('L', 'R')), incv in (1, 2)
            for (m, n) in test_cases((:m, :n), ((1, 1), (5, 4), (4, 5), (33, 20), (100, 7)))
                k = side == 'L' ? m : n
                vfull = randn(T, 1 + (k - 1) * incv)
                τ, C0 = randn(T), randn(T, m, n)
                Cd = ArrayType(copy(C0))
                NextLA.larf!(side, m, n, ArrayType(vfull), incv, τ, Cd, ArrayType(zeros(T, side == 'L' ? n : m)))
                synchronize(Cd)
                @test _larf_ratio(Cd, side, vfull[1:incv:end], τ, C0) <= 1
            end
        end

        @testset "τ = 0 leaves C unchanged, $T" for T in backend_types(ArrayType, (Float16, TEST_TYPES...))
            C0 = randn(T, 6, 5)
            Cd = ArrayType(copy(C0))
            @test NextLA.larf!('L', 6, 5, ArrayType(randn(T, 6)), 1, zero(T), Cd, ArrayType(zeros(T, 5))) === Cd   # C is returned also for τ = 0
            @test Array(Cd) == C0
        end

        # C a view inside a larger matrix: only the view changes.
        @testset "C a view, $T" for T in backend_types(ArrayType, TEST_TYPES)
            Big0 = randn(T, 7, 6)
            v, τ = randn(T, 4), randn(T)
            Bd = ArrayType(copy(Big0))
            NextLA.larf!('L', 4, 3, ArrayType(v), 1, τ, view(Bd, 2:5, 3:5), ArrayType(zeros(T, 3)))
            B = Array(Bd)
            @test _larf_ratio(B[2:5, 3:5], 'L', v, τ, Big0[2:5, 3:5]) <= 1
            outside = trues(7, 6); outside[2:5, 3:5] .= false
            @test B[outside] == Big0[outside]
        end

        @testset "m = 0" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            @test (NextLA.larf!('L', 0, 3, ArrayType(zeros(T, 0)), 1, T(0.5), ArrayType(zeros(T, 0, 3)), ArrayType(zeros(T, 3))); true)
        end

        @testset "the short form equals the long form, side=$side" for side in test_flags(:side, ('L', 'R'))
            T = supports_float64(ArrayType) ? Float64 : Float32
            C0 = randn(T, 10, 8)
            v, τ = randn(T, side == 'L' ? 10 : 8), randn(T)
            C1, C2 = ArrayType(copy(C0)), ArrayType(copy(C0))
            NextLA.larf!(side, 10, 8, ArrayType(v), 1, τ, C1, ArrayType(zeros(T, side == 'L' ? 8 : 10)))
            NextLA.larf!(side, ArrayType(v), 1, τ, C2)
            @test Array(C1) == Array(C2)
        end

        @testset "the short form checks its arguments" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            @test_throws ArgumentError NextLA.larf!('X', ArrayType(randn(T, 3)), 1, T(0.5), ArrayType(randn(T, 3, 2)))
            @test_throws ArgumentError NextLA.larf!('L', ArrayType(randn(T, 4)), 1, T(0.5), ArrayType(randn(T, 3, 2)))
            @test_throws ArgumentError NextLA.larf!('R', ArrayType(randn(T, 3)), 1, T(0.5), ArrayType(randn(T, 3, 2)))
        end

        @testset "lowercase flags give the same result; the long form refuses a bad side" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            C0 = randn(T, 10, 8)
            for side in test_flags(:side, ('L', 'R'))
                v, τ, w = ArrayType(randn(T, side == 'L' ? 10 : 8)), randn(T), ArrayType(zeros(T, side == 'L' ? 8 : 10))
                a, b, c, d = (ArrayType(copy(C0)) for _ in 1:4)
                NextLA.larf!(side, 10, 8, v, 1, τ, a, w)
                NextLA.larf!(lowercase(side), 10, 8, v, 1, τ, b, w)
                NextLA.larf!(side, v, 1, τ, c)
                NextLA.larf!(lowercase(side), v, 1, τ, d)
                @test Array(b) == Array(a) && Array(d) == Array(c)
            end
            @test_throws "Invalid side parameter" NextLA.larf!('X', 10, 8, ArrayType(randn(T, 10)), 1, T(0.5), ArrayType(copy(C0)), ArrayType(zeros(T, 8)))
        end
    end
end

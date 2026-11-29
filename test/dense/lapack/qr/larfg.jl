# larfg! (src/dense/lapack/qr/larfg.jl): the Householder reflector H with Hᴴ [α; x] = [β; 0], β real.

test_params(n = "length of x")   # the number options it takes (--params)

# dqrt01-style ratio ‖Hᴴ y - [β; 0]‖ / (n ‖y‖ eps), and τ within zlarfg's range.
function _larfg_check(α, x0, β, τ, v)
    y, w, t = big.(vcat(α, x0)), big.(vcat(one(eltype(v)), Array(v))), big(τ)
    r = y .- conj(t) .* w .* (w' * y)
    r[1] -= big(β)
    e = big(eps(real(typeof(α))))
    ratio = Float64(norm(r) / (length(y) * max(norm(y), big(floatmin(real(typeof(α))))) * e))
    in_range = iszero(t) || (1 - 4e <= real(t) <= 2 + 4e && abs(t - 1) <= 1 + 4e)
    return ratio, in_range && imag(big(β)) == 0
end

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "LARFG [$backend_name]" begin
        # Unit-scale entries for every type, scaled ones (Float16 squares are summed in Float32, B33).
        @testset "$T, n=$n, scale=$sc" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)), n in test_values(:n, (2, 3, 7, 33, 100)),
                sc in (T === Float16 ? (1, 1e-4, 2e2) : (1, 1e-3, 1e2))
            α, x0 = T(sc) * randn(T), T(sc) .* randn(T, n - 1)
            x = ArrayType(copy(x0))
            β, τ = NextLA.larfg!(n, α, x, 1, zero(T))
            synchronize(x)
            ratio, ok = _larfg_check(α, x0, β, τ, x)
            @test ratio <= LAPACK_TEST_THRESHOLD
            @test ok
        end

        # x = 0: no reflection for real α; complex α still needs one (τ ≠ 0, β = -|α|).
        @testset "x = 0, $T" for T in backend_types(ArrayType, (Float16, TEST_TYPES...))
            @test NextLA.larfg!(3, T(5), ArrayType(zeros(T, 2)), 1, zero(T)) == (T(5), zero(T))
            if T <: Complex
                β, τ = NextLA.larfg!(3, T(3, 4), ArrayType(zeros(T, 2)), 1, zero(T))
                @test β == -5 && τ ≈ T(1.6, 0.8)
            end
        end

        @testset "n = 1 and n = 0 leave α and x, τ = 0, $T" for T in backend_types(ArrayType, (Float16, TEST_TYPES...))
            x = ArrayType(T[3, 4])
            @test NextLA.larfg!(1, T(2), x, 1, zero(T)) == (T(2), zero(T))
            @test NextLA.larfg!(0, T(2), x, 1, zero(T)) == (T(2), zero(T))
            @test Array(x) == T[3, 4]
        end

        # x a column or a row of a matrix: the view holds v, the rest is unchanged.
        @testset "x a view, $T" for T in backend_types(ArrayType, TEST_TYPES)
            X0 = randn(T, 6, 4)
            Xd = ArrayType(copy(X0))
            β, τ = NextLA.larfg!(6, X0[1, 2], view(Xd, 2:6, 2), 1, zero(T))
            X = Array(Xd)
            @test _larfg_check(X0[1, 2], X0[2:6, 2], β, τ, X[2:6, 2])[1] <= LAPACK_TEST_THRESHOLD
            @test X[:, [1, 3, 4]] == X0[:, [1, 3, 4]] && X[1, 2] == X0[1, 2]
            Xd = ArrayType(copy(X0))
            β, τ = NextLA.larfg!(4, X0[3, 4], view(Xd, 3, 1:3), 1, zero(T))
            X = Array(Xd)
            @test _larfg_check(X0[3, 4], X0[3, 1:3], β, τ, X[3, 1:3])[1] <= LAPACK_TEST_THRESHOLD
            @test X[[1, 2, 4, 5, 6], :] == X0[[1, 2, 4, 5, 6], :] && X[3, 4] == X0[3, 4]
        end

        @testset "the short form equals the n form, $T" for T in backend_types(ArrayType, TEST_TYPES)
            α, x0 = randn(T), randn(T, 5)
            a, b = ArrayType(copy(x0)), ArrayType(copy(x0))
            @test NextLA.larfg!(α, a, 1, zero(T)) == NextLA.larfg!(6, α, b, 1, zero(T))
            @test Array(a) == Array(b)
        end
    end
end

# β, τ and v within 8 eps of LAPACK's ?larfg, relative.
cpu_wanted() && @testset "LARFG against LAPACK, $T, n=$n" for T in test_types(TEST_TYPES), n in test_values(:n, (2, 7, 33))
    α, x0 = randn(T), randn(T, n - 1)
    x = copy(x0)
    β, τ = NextLA.larfg!(n, α, x, 1, zero(T))
    y = vcat([α], x0)
    τr, βr = lapack_larfg!(y)
    got, want = big.([β; τ; x]), big.([βr; τr; y[2:end]])
    @test Float64(maximum(abs.(got .- want) ./ max.(abs.(want), 1))) / eps(real(T)) <= 8
end

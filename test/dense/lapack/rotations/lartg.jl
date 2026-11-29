# lartg (src/dense/lapack/rotations/lartg.jl): the plane rotation [c s; -s̄ c] [f; g] = [r; 0].

# Largest error, in eps units, of c² + |s|² = 1, c f + s g = r and -s̄ f + c g = 0 (relative to ‖(f, g)‖).
function _lartg_err(f, g, c, s, r)
    e = big(eps(real(typeof(f))))
    fb, gb, cb, sb, rb = big(f), big(g), big(c), big(s), big(r)
    n = max(sqrt(abs2(fb) + abs2(gb)), big(floatmin(real(typeof(f)))))
    return Float64(max(abs(cb^2 + abs2(sb) - 1), abs(cb * fb + sb * gb - rb) / n, abs(cb * gb - conj(sb) * fb) / n) / e)
end

# Pairs (f, g) for every branch: unscaled, f or g zero, both tiny, both huge, mixed scales, subnormal f.
function _lartg_cases(T)
    RT = real(T)
    x() = RT((rand() + 0.5) * rand((-1, 1)))
    v() = T <: Complex ? T(x(), x()) : T(x())
    tiny, huge = 4floatmin(RT), floatmax(RT) / 8
    pairs = [(v(), v()) for _ in 1:20]
    append!(pairs, [(v(), zero(T)), (v() * tiny, v() * tiny), (v() * huge, v() * huge), (v() * tiny, v() * huge),
                    (v() * huge, v() * tiny), (T(nextfloat(zero(RT))), v())])
    T <: Real && append!(pairs, [(zero(T), v()), (zero(T), v() * tiny), (zero(T), v() * huge)])   # complex f = 0: B32
    return first.(pairs), last.(pairs)
end

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "LARTG [$backend_name]" begin
        # The identities hold within 10 eps in every branch, element by element of a broadcast.
        @testset "$T" for T in backend_types(ArrayType, (Float16, TEST_TYPES...))
            F, G = _lartg_cases(T)
            out = Array(NextLA.lartg.(ArrayType(F), ArrayType(G)))
            @test all(o -> o[1] isa real(T) && o[2] isa T && o[3] isa T, out)
            @test maximum(_lartg_err(F[i], G[i], out[i]...) for i in eachindex(F)) <= 10
        end

        # g = 0 gives c = 1, s = 0, r = f exactly; complex f = 0 gives c = 0 and r = |g|.
        @testset "exact cases, $T" for T in backend_types(ArrayType, (Float16, TEST_TYPES...))
            F = T[0, 1.5, -2]; G = zeros(T, 3)
            @test Array(NextLA.lartg.(ArrayType(F), ArrayType(G))) == [(one(real(T)), zero(T), f) for f in F]
            g = T <: Complex ? T(3, 4) : T(-5)
            c, s, r = Array(NextLA.lartg.(ArrayType([zero(T)]), ArrayType([g])))[1]
            @test c == 0 && r == 5 && abs(s) ≈ 1
        end

        @testset "NaN propagates, $T" for T in backend_types(ArrayType, (Float16, TEST_TYPES...))
            @test isnan(Array(NextLA.lartg.(ArrayType([T(NaN)]), ArrayType([one(T)])))[1][3])
        end
    end
end

# Each of c, s, r within 8 eps of LAPACK's ?lartg, relative, in every branch.
cpu_wanted() && @testset "LARTG against LAPACK, $T" for T in test_types(TEST_TYPES)
    F, G = _lartg_cases(T)
    rel(a, b) = abs(big(a) - big(b)) / max(abs(big(b)), big(floatmin(real(T))))
    worst = maximum(maximum(rel.(NextLA.lartg(F[i], G[i]), lapack_lartg(F[i], G[i]))) for i in eachindex(F))
    @test Float64(worst) / eps(real(T)) <= 8
end

cpu_wanted() && @testset "LARTG argument types" begin
    @test NextLA.lartg(1.0f0, 2.0) isa NTuple{3, Float64}   # promoted
    @test_throws MethodError NextLA.lartg(1, 2)             # integers are refused
end

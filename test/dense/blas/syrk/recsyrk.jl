# recsyrk! (src/dense/blas/syrk/recsyrk.jl): recursive C = alpha A Aᵀ + beta C on one triangle (B25's size and threshold checks untested).

test_params(n = "order of C", k = "columns of A", block = "size where the recursion stops")   # the number options it takes (--params)

# syrk_ratio against a Float64 reference, for sizes where BigFloat is too slow.
function _recsyrk_ratio64(C, uplo, α, A, β, C0; eps)
    Ad, C0d = Float64.(Array(A)), Float64.(Array(C0))
    E = abs.(Float64.(Array(C)) .- (α .* (Ad * Ad') .+ β .* C0d))
    G = abs(α) .* (abs.(Ad) * abs.(Ad)') .+ abs(β) .* abs.(C0d)
    return maximum((uplo == 'L' ? tril : triu)(ifelse.(iszero.(G), E, E ./ G)); init=0.0) / eps
end

# syrk_ratio over the entries I × J of the uplo triangle in BigFloat (on the CPU the Float64 reference is BLAS syrk itself).
function _recsyrk_block_ratio(C, uplo, α, A, β, C0, I, J; eps)
    X, Y, Z = big.(Array(A)[I, :]), big.(Array(A)[J, :]), big.(Array(C0)[I, J])
    E = abs.(big.(Array(C)[I, J]) .- (big(α) .* (X * transpose(Y)) .+ big(β) .* Z))
    G = abs(big(α)) .* (abs.(X) * transpose(abs.(Y))) .+ abs(big(β)) .* abs.(Z)
    return Float64(maximum((_elem_ratio(E[a, b], G[a, b]) for a in eachindex(I), b in eachindex(J) if (uplo == 'L') == (I[a] >= J[b]) || I[a] == J[b]); init=big(0))) / eps
end

# The eps of a k-term sum scaled by √k, its probabilistic bound (Higham and Mary 2019); Float16 sums in Float32 and rounds once.
_recsyrk_eps(T, k) = T === Float16 ? Float64(eps(Float16)) + sqrt(k) * eps(Float32) : sqrt(k) * Float64(eps(T))

for (backend_name, ArrayType, synchronize) in available_backends()
    # Metal: syrk! takes no views, which every leaf past the first is, so the testsets marked metal || skip it.
    metal = backend_name == "Metal"

    @testset "RECSYRK [$backend_name]" begin
        @testset "$T, uplo=$uplo, n=$n" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)), uplo in test_flags(:uplo, ('L', 'U')),
                n in test_values(:n, (1, 7, 50, 100, 129))
            for k in test_values(:k, (1, 16)), th in test_values(:block, (1, 16, 256))
                A0, C0 = rand(T, n, k), rand(T, n, n)
                Cd = ArrayType(copy(C0))
                NextLA.recsyrk!(T(1.5), ArrayType(A0), T(0.5), Cd, th; uplo)
                synchronize(Cd)
                @test syrk_ratio(Cd, uplo, 'N', 1.5, A0, 0.5, C0; eps=Float64(eps(real(T)))) <= BLAS_TEST_THRESHOLD
                @test other_triangle(uplo, Cd) == other_triangle(uplo, C0)
            end
        end

        # A wider C takes A exactly, a narrower one A rounded once (a Float16 C: computed in Float32).
        @testset "A $TA, C $TC, uplo=$uplo" for (TA, TC) in ((Float32, Float64), (Float16, Float64), (Float64, Float32),
                                                             (ComplexF32, ComplexF64), (ComplexF64, ComplexF32),
                                                             (Float16, Float32), (Float32, Float16),
                                                             (Float64, ComplexF64)),
                uplo in test_flags(:uplo, ('L', 'U'))
            supports_float64(ArrayType) || all(t -> real(t) !== Float64, (TA, TC)) || continue
            A0, C0 = rand(TA, 96, 40), rand(TC, 96, 96)
            Cd = ArrayType(copy(C0))
            NextLA.recsyrk!(TC(2), ArrayType(A0), TC(3), Cd, 32; uplo)
            synchronize(Cd)
            @test syrk_ratio(Cd, uplo, 'N', 2, A0, 3, C0; eps=Float64(eps(real(TC)))) <= BLAS_TEST_THRESHOLD
            @test other_triangle(uplo, Cd) == other_triangle(uplo, C0)
        end

        # Signed A with potrf_recursive!'s alpha = -1, beta = 1 (Float64 scalars, as it passes them).
        metal || @testset "signed, alpha = -1, beta = 1, $T, uplo=$uplo, n=$n" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
                uplo in test_flags(:uplo, ('L', 'U')), n in test_values(:n, (1, 7, 50, 100, 129))
            for k in test_values(:k, (1, 16)), th in test_values(:block, (1, 16, 256))
                A0, C0 = randn(T, n, k), randn(T, n, n)
                Cd = ArrayType(copy(C0))
                NextLA.recsyrk!(-1.0, ArrayType(A0), 1.0, Cd, th; uplo)
                synchronize(Cd)
                @test syrk_ratio(Cd, uplo, 'N', -1, A0, 1, C0; eps=Float64(eps(T))) <= BLAS_TEST_THRESHOLD
                @test other_triangle(uplo, Cd) == other_triangle(uplo, C0)
            end
        end

        # Float16: A Aᵀ past floatmax(Float16), brought back by alpha; finite only if the sums stay in Float32.
        @testset "Float16 sums in Float32, uplo=$uplo" for T in backend_types(ArrayType, (Float16,)), uplo in test_flags(:uplo, ('L', 'U'))
            A0, C0 = T.(300 .+ 10 .* rand(40, 16)), rand(T, 40, 40)
            Cd = ArrayType(copy(C0))
            NextLA.recsyrk!(T(2)^-10, ArrayType(A0), T(0.5), Cd, 16; uplo)
            synchronize(Cd)
            @test all(isfinite, Array(Cd))
            @test syrk_ratio(Cd, uplo, 'N', 2.0^-10, A0, 0.5, C0; eps=Float64(eps(T))) <= BLAS_TEST_THRESHOLD
        end

        # Views at the top level, as callers pass them: only the view's own triangle changes.
        metal || @testset "views, $T, uplo=$uplo" for T in backend_types(ArrayType, (Float16, Float32, Float64)), uplo in test_flags(:uplo, ('L', 'U'))
            Ap, Cp = randn(T, 60, 20), randn(T, 60, 60)
            Ad, Cd = ArrayType(copy(Ap)), ArrayType(copy(Cp))
            V = view(Cd, 5:54, 6:55)
            @test NextLA.recsyrk!(-1.0, view(Ad, 3:52, 2:17), 1.0, V, 16; uplo) === V
            synchronize(Cd)
            C = Array(Cd)
            @test syrk_ratio(C[5:54, 6:55], uplo, 'N', -1, Ap[3:52, 2:17], 1, Cp[5:54, 6:55]; eps=Float64(eps(T))) <= BLAS_TEST_THRESHOLD
            @test other_triangle(uplo, C[5:54, 6:55]) == other_triangle(uplo, Cp[5:54, 6:55])
            outside = trues(60, 60); outside[5:54, 6:55] .= false
            @test C[outside] == Cp[outside]
        end

        # k = 0: the triangle becomes beta C exactly (beta = 2 scales without rounding).
        metal || @testset "k = 0, $T, uplo=$uplo" for T in backend_types(ArrayType, (Float16, Float32, Float64)), uplo in test_flags(:uplo, ('L', 'U'))
            C0 = randn(T, 50, 50)
            Cd = ArrayType(copy(C0))
            NextLA.recsyrk!(1.5, ArrayType(zeros(T, 50, 0)), 2.0, Cd, 16; uplo)
            synchronize(Cd)
            keep = uplo == 'L' ? tril : triu
            @test keep(Array(Cd)) == keep(2 .* C0)
            @test other_triangle(uplo, Cd) == other_triangle(uplo, C0)
        end

        # Big sizes and multiples with the default threshold (256), k = n/2 as in a Cholesky update.
        metal || @testset "n = $n, default threshold, $T, uplo=$uplo" for n in test_values(:n, (600, 1200, 2400)),
                T in backend_types(ArrayType, (Float16, Float32, Float64)), uplo in test_flags(:uplo, ('L', 'U'))
            k = n ÷ 2
            A0, C0 = randn(T, n, k), randn(T, n, n)
            Cd = ArrayType(copy(C0))
            NextLA.recsyrk!(-1.0, ArrayType(A0), 1.0, Cd; uplo)
            synchronize(Cd)
            @test _recsyrk_ratio64(Cd, uplo, -1, A0, 1, C0; eps=_recsyrk_eps(T, k)) <= BLAS_TEST_THRESHOLD
            S = [1:4; n÷2-1:n÷2+2; n-3:n]   # rows and columns at the start, the middle and the end, in BigFloat
            @test _recsyrk_block_ratio(Cd, uplo, -1, A0, 1, C0, S, S; eps=_recsyrk_eps(T, k)) <= BLAS_TEST_THRESHOLD
            @test other_triangle(uplo, Cd) == other_triangle(uplo, C0)
        end

        metal || @testset "beta = 0 ignores NaN in C" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A0 = rand(T, 40, 4)
            Cd = ArrayType(fill(T(NaN), 40, 40))
            NextLA.recsyrk!(one(T), ArrayType(A0), zero(T), Cd, 16)
            synchronize(Cd)
            @test syrk_ratio(Cd, 'L', 'N', 1, A0, 0, zeros(T, 40, 40); eps=eps(T)) <= BLAS_TEST_THRESHOLD
        end

        @testset "n = 0 updates nothing" begin
            C = ArrayType(zeros(Float32, 0, 0))
            @test NextLA.recsyrk!(1.0f0, ArrayType(zeros(Float32, 0, 3)), 0.0f0, C) === C
        end

        @testset "an unknown uplo throws" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            @test_throws ArgumentError NextLA.recsyrk!(one(T), ArrayType(rand(T, 8, 2)), one(T), ArrayType(rand(T, 8, 8)); uplo='X')
        end

        # uplo in either case, as BLAS and LAPACK take it.
        @testset "lowercase uplo gives the same result, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
            T = supports_float64(ArrayType) ? Float64 : Float32
            A, C0 = ArrayType(rand(T, 40, 8)), rand(T, 40, 40)
            c, d = ArrayType(copy(C0)), ArrayType(copy(C0))
            NextLA.recsyrk!(one(T), A, one(T), c, 16; uplo=uplo)
            NextLA.recsyrk!(one(T), A, one(T), d, 16; uplo=lowercase(uplo))
            @test Array(d) == Array(c)
        end
    end
end

# The parallel diagonal-block path equals the sequential one, in a child Julia with test_threads() threads (--threads, default 4).
cpu_wanted() && @testset "RECSYRK parallel with 4 threads [CPU]" begin
    code = """
    using NextLA, Random
    Random.seed!($(rand(UInt32)))   # from this test's seeded RNG, so --seed replays it
    same = all(1:20) do i
        uplo = isodd(i) ? 'L' : 'U'
        A, C0 = rand(200, 24), rand(200, 200)
        seq, par = copy(C0), copy(C0)
        NextLA._recsyrk_impl!(1.5, A, 0.5, seq, 32, uplo; parallel=false)
        NextLA._recsyrk_impl!(1.5, A, 0.5, par, 32, uplo; parallel=true)
        seq == par
    end
    print(Threads.nthreads(), " ", same)
    """
    @test with_threads(code; threads=test_threads()) == "$(test_threads()) true"
end

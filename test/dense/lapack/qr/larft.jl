# larft! (src/dense/lapack/qr/larft.jl): the triangular T with H = I - V T Vᴴ for k reflectors.

test_params(n = "length of the reflectors", k = "number of reflectors")   # the number options it takes (--params)

# V as LAPACK reads it: the unit entry and the zeros of each reflector imposed, whatever V holds there.
function _larft_structured(direct, storev, V, n, k)
    W = copy(V)
    for i in 1:k
        p, zr = direct == 'F' ? (i, 1:i-1) : (n - k + i, n-k+i+1:n)
        storev == 'C' ? (W[p, i] = 1; W[zr, i] .= 0) : (W[i, p] = 1; W[i, zr] .= 0)
    end
    return W
end

# dqrt01-style ratio of I - V T Vᴴ against the product of the k reflectors, in BigFloat.
function _larft_ratio(direct, storev, W, tau, Tm, n, k)
    Wb, Tb = big.(W), big.(direct == 'F' ? triu(Tm) : tril(Tm))
    H = Matrix{eltype(Wb)}(I, n, n)
    for j in 1:k
        v = storev == 'C' ? Wb[:, j] : conj(Wb[j, :])
        Hj = I - big(tau[j]) * v * v'
        H = direct == 'F' ? H * Hj : Hj * H
    end
    Hc = storev == 'C' ? I - Wb * Tb * Wb' : I - Wb' * Tb * Wb
    return Float64(opnorm(Hc - H, 1) / (n * opnorm(H, 1) * big(eps(real(eltype(W))))))
end

# k reflectors of length n: a given --n, --k pair needs 1 ≤ k ≤ n.
_larft_valid(n, k) = 1 <= k <= n || "needs 1 ≤ k ≤ n"

# V with junk outside the reflectors (LAPACK does not read it), W as read, and Householder τ = 2/‖v‖².
function _larft_inputs(T, direct, storev, n, k)
    V = 3 .* randn(T, storev == 'C' ? (n, k) : (k, n))
    W = _larft_structured(direct, storev, V, n, k)
    tau = T[2 / real(sum(abs2, storev == 'C' ? W[:, j] : W[j, :])) for j in 1:k]
    return V, W, tau
end

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "LARFT [$backend_name]" begin
        # H = I - V T Vᴴ is the product of the reflectors; the unused triangle of T is left alone.
        @testset "$T, direct=$direct, storev=$storev" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)),
                (direct, storev) in (('F', 'C'), ('F', 'R'), ('B', 'R'))
            for (n, k) in test_cases((:n, :k), ((1, 1), (5, 3), (10, 4), (20, 8), (33, 33), (40, 7)); valid = _larft_valid)
                V, W, tau = _larft_inputs(T, direct, storev, n, k)
                Td = ArrayType(fill(T(7), k, k))
                NextLA.larft!(direct, storev, n, k, ArrayType(V), ArrayType(tau), Td)
                synchronize(Td)
                Tm = Array(Td)
                unused = direct == 'F' ? (X -> tril(X, -1)) : (X -> triu(X, 1))   # the triangle T does not use
                @test _larft_ratio(direct, storev, W, tau, Tm, n, k) <= LAPACK_TEST_THRESHOLD
                @test unused(Tm) == unused(fill(T(7), k, k))
            end
        end

        # Backward and columnwise is wrong (B35).
        @testset "$T, direct=B, storev=C" for T in backend_types(ArrayType, (Float16, TEST_TYPES...))
            for (n, k) in test_cases((:n, :k), ((10, 4), (40, 7)); valid = _larft_valid)
                V, W, tau = _larft_inputs(T, 'B', 'C', n, k)
                Td = ArrayType(zeros(T, k, k))
                NextLA.larft!('B', 'C', n, k, ArrayType(V), ArrayType(tau), Td)
                @test_broken _larft_ratio('B', 'C', W, tau, Array(Td), n, k) <= LAPACK_TEST_THRESHOLD
            end
        end

        # τ = 0 makes its column of T zero; n = 0 leaves T alone.
        @testset "τ = 0 and n = 0" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            Td = ArrayType(fill(T(7), 3, 3))
            NextLA.larft!('F', 'C', 5, 3, ArrayType(randn(T, 5, 3)), ArrayType(T[0.5, 0.0, 0.7]), Td)
            @test Array(Td)[1:2, 2] == [0, 0]
            Td = ArrayType(ones(T, 2, 2))
            NextLA.larft!('F', 'C', 0, 2, ArrayType(zeros(T, 0, 2)), ArrayType(zeros(T, 2)), Td)
            @test Array(Td) == ones(T, 2, 2)
        end

        # V a view of a larger matrix.
        @testset "V a view" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            Big0 = randn(T, 12, 6)
            W = _larft_structured('F', 'C', Big0[3:10, 2:4], 8, 3)
            tau = T[2 / sum(abs2, W[:, j]) for j in 1:3]
            Td = ArrayType(zeros(T, 3, 3))
            NextLA.larft!('F', 'C', 8, 3, view(ArrayType(Big0), 3:10, 2:4), ArrayType(tau), Td)
            @test _larft_ratio('F', 'C', W, tau, Array(Td), 8, 3) <= LAPACK_TEST_THRESHOLD
        end

        @testset "the short form equals the long form, storev=$storev" for storev in ('C', 'R')
            T = supports_float64(ArrayType) ? Float64 : Float32
            V, _, tau = _larft_inputs(T, 'F', storev, 10, 4)
            T1, T2 = ArrayType(zeros(T, 4, 4)), ArrayType(zeros(T, 4, 4))
            NextLA.larft!('F', storev, 10, 4, ArrayType(V), ArrayType(tau), T1)
            NextLA.larft!('F', storev, ArrayType(V), ArrayType(tau), T2)
            @test Array(T1) == Array(T2)
            @test_throws ArgumentError NextLA.larft!('F', storev, ArrayType(V), ArrayType(tau[1:3]), T2)
        end

        @testset "lowercase flags give the same result; bad direct or storev is refused" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            for (direct, storev) in (('F', 'C'), ('F', 'R'), ('B', 'R'))
                V, _, tau = ArrayType.(_larft_inputs(T, direct, storev, 10, 4))
                a, b, c, d = (ArrayType(zeros(T, 4, 4)) for _ in 1:4)
                NextLA.larft!(direct, storev, 10, 4, V, tau, a)
                NextLA.larft!(lowercase(direct), lowercase(storev), 10, 4, V, tau, b)
                NextLA.larft!(direct, storev, V, tau, c)
                NextLA.larft!(lowercase(direct), lowercase(storev), V, tau, d)
                @test Array(b) == Array(a) && Array(d) == Array(c)
            end
            V, _, tau = ArrayType.(_larft_inputs(T, 'F', 'C', 10, 4))
            Td = ArrayType(zeros(T, 4, 4))
            @test_throws "direct must be" NextLA.larft!('X', 'C', 10, 4, V, tau, Td)
            @test_throws "storev must be" NextLA.larft!('F', 'X', 10, 4, V, tau, Td)
            @test_throws "direct must be" NextLA.larft!('X', 'C', V, tau, Td)
            @test_throws "storev must be" NextLA.larft!('F', 'X', V, tau, Td)
        end
    end
end

# T within 8 eps of LAPACK's ?larft (relative to its largest entry).
cpu_wanted() && @testset "LARFT against LAPACK, $T, direct=$direct, storev=$storev" for T in test_types(TEST_TYPES),
        (direct, storev) in (('F', 'C'), ('F', 'R'), ('B', 'R'))
    for (n, k) in test_cases((:n, :k), ((5, 3), (20, 8), (40, 7)); valid = _larft_valid)
        V, _, tau = _larft_inputs(T, direct, storev, n, k)
        Tm = zeros(T, k, k)
        NextLA.larft!(direct, storev, n, k, V, tau, Tm)
        keep = direct == 'F' ? triu : tril
        Tl = lapack_larft(direct, storev, n, k, V, tau)
        @test maximum(abs.(keep(Tm) .- keep(Tl))) / (maximum(abs, Tl) * eps(real(T))) <= 8
    end
end

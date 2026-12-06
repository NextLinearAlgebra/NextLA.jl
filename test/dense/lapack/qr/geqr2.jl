# geqr2! (src/dense/lapack/qr/geqr2.jl): unblocked Householder QR, A = QR, in one work-item kernel.

test_params(m = "rows of A", n = "columns of A")   # the number options it takes (--params)

# LAPACK dqrt01's ratios ‖A - QR‖₁ / (m ‖A‖₁ eps) and ‖I - QᴴQ‖₁ / (m eps), Q formed exactly.
function _geqr2_ratios(F, tau, A0)
    m, n = size(A0)
    k = min(m, n)
    W = big.(Array(F))
    Q = Matrix{eltype(W)}(I, m, m)
    for i in k:-1:1
        v = [zeros(eltype(W), i - 1); one(eltype(W)); W[i+1:m, i]]
        Q -= big(Array(tau)[i]) * v * (v' * Q)
    end
    Ab, e = big.(A0), big(eps(real(eltype(A0))))
    res = opnorm(Ab - Q[:, 1:k] * triu(W[1:k, :]), 1) / (m * max(opnorm(Ab, 1), big(floatmin(real(eltype(A0))))) * e)
    return Float64(res), Float64(opnorm(Q' * Q - I, 1) / (m * e))
end

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "GEQR2 [$backend_name]" begin
        # Tall, wide and square; uniform or Gaussian entries at three scales (Float16 norms are summed in Float32, B37).
        @testset "$T, $gen, scale=$sc" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)), gen in (rand, randn),
                sc in (T === Float16 ? (1, 1e-4, 2e2) : (1, 1e-3, 1e2))
            for (m, n) in test_cases((:m, :n), ((1, 1), (1, 5), (5, 1), (10, 8), (8, 10), (33, 33), (100, 33), (33, 100)))
                A0 = T(sc) .* gen(T, m, n)
                Ad, tau = ArrayType(copy(A0)), ArrayType(zeros(T, min(m, n)))
                NextLA.geqr2!(m, n, Ad, tau, ArrayType(zeros(T, n)))
                synchronize(Ad)
                res, orth = _geqr2_ratios(Ad, tau, A0)
                @test res <= LAPACK_TEST_THRESHOLD
                @test orth <= LAPACK_TEST_THRESHOLD
            end
        end

        # A zero column needs no reflector (τ = 0); a complex α over zeros still needs one (β real).
        @testset "zero columns, $T" for T in backend_types(ArrayType, TEST_TYPES)
            A0 = randn(T, 6, 4)
            A0[:, 2] .= 0
            Ad, tau = ArrayType(copy(A0)), ArrayType(zeros(T, 4))
            NextLA.geqr2!(6, 4, Ad, tau, ArrayType(zeros(T, 4)))
            @test Array(tau)[2] == 0
            @test maximum(_geqr2_ratios(Ad, tau, A0)) <= LAPACK_TEST_THRESHOLD
            if T <: Complex
                A0 = zeros(T, 4, 3); A0[1, 1] = T(3, 4); A0[2:4, 2:3] .= randn(T, 3, 2)
                Ad, tau = ArrayType(copy(A0)), ArrayType(zeros(T, 3))
                NextLA.geqr2!(4, 3, Ad, tau, ArrayType(zeros(T, 3)))
                @test Array(Ad)[1, 1] == -5 && Array(tau)[1] ≈ T(1.6, 0.8)
            end
        end

        # A a view inside a larger matrix: only the view changes.
        @testset "A a view, $T" for T in backend_types(ArrayType, TEST_TYPES)
            Big0 = randn(T, 12, 9)
            Bd, tau = ArrayType(copy(Big0)), ArrayType(zeros(T, 4))
            NextLA.geqr2!(6, 4, view(Bd, 3:8, 2:5), tau, ArrayType(zeros(T, 4)))
            B = Array(Bd)
            @test maximum(_geqr2_ratios(B[3:8, 2:5], tau, Big0[3:8, 2:5])) <= LAPACK_TEST_THRESHOLD
            outside = trues(12, 9); outside[3:8, 2:5] .= false
            @test B[outside] == Big0[outside]
        end

        @testset "the short form equals the long form" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A0 = randn(T, 20, 15)
            a, b = ArrayType(copy(A0)), ArrayType(copy(A0))
            ta, tb = ArrayType(zeros(T, 15)), ArrayType(zeros(T, 15))
            NextLA.geqr2!(20, 15, a, ta, ArrayType(zeros(T, 15)))
            NextLA.geqr2!(b, tb)
            @test Array(a) == Array(b) && Array(ta) == Array(tb)
        end

        @testset "m or n = 0 leave A; negative sizes are refused" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A = ArrayType(ones(T, 0, 3))
            NextLA.geqr2!(0, 3, A, ArrayType(zeros(T, 0)), ArrayType(zeros(T, 3)))
            @test size(A) == (0, 3)
            @test_throws ArgumentError NextLA.geqr2!(-1, 5, ArrayType(zeros(T, 5, 5)), ArrayType(zeros(T, 5)), ArrayType(zeros(T, 5)))
            @test_throws ArgumentError NextLA.geqr2!(5, -1, ArrayType(zeros(T, 5, 5)), ArrayType(zeros(T, 5)), ArrayType(zeros(T, 5)))
        end
    end
end

# R, the reflectors and τ within 2 max(m, n) eps of LAPACK's geqrf (m > n only; m ≤ n differs: B37).
cpu_wanted() && @testset "GEQR2 against LAPACK, $T, m=$m, n=$n" for T in test_types(TEST_TYPES), (m, n) in test_cases((:m, :n), ((5, 1), (10, 8), (34, 33), (100, 33));
        valid = (m, n) -> m > n || "this comparison takes m > n (m ≤ n differs from LAPACK: B37)")
    A0 = randn(T, m, n)
    F, tau = copy(A0), zeros(T, n)
    NextLA.geqr2!(m, n, F, tau, zeros(T, n))
    G = copy(A0)
    _, tl = LAPACK.geqrf!(G)
    d = max(maximum(abs.(big.(F) .- big.(G))) / maximum(abs, G), maximum(abs.(big.(tau) .- big.(tl))) / 2)
    @test Float64(d) / eps(real(T)) <= 2 * max(m, n)
end

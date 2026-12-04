# syrk!, syrk_batched! (src/dense/blas/syrk/syrk_dispatch.jl, syrk_batched.jl, ext/*/syrk.jl); B22 and B23 untested, B25 skipped on CUDA.

test_params(n = "order of C", k = "columns of A", batch = "matrices in a batch")   # the number options it takes (--params)

# syrk_ratio against a Float64 reference, for sizes where BigFloat is too slow.
function _syrk_ratio64(C, uplo, trans, α, A, β, C0; eps)
    Ad, C0d = Float64.(Array(A)), Float64.(Array(C0))
    opA = trans == 'N' ? Ad : transpose(Ad)
    E = abs.(Float64.(Array(C)) .- (α .* (opA * transpose(opA)) .+ β .* C0d))
    G = abs(α) .* (abs.(opA) * transpose(abs.(opA))) .+ abs(β) .* abs.(C0d)
    return maximum((uplo == 'L' ? tril : triu)(ifelse.(iszero.(G), E, E ./ G)); init=0.0) / eps
end

# syrk_ratio over the entries I × J of the uplo triangle in BigFloat (on the CPU the Float64 reference is BLAS syrk itself).
function _syrk_block_ratio(C, uplo, trans, α, A, β, C0, I, J; eps)
    opA = trans == 'N' ? Array(A) : transpose(Array(A))
    X, Y, Z = big.(opA[I, :]), big.(opA[J, :]), big.(Array(C0)[I, J])
    E = abs.(big.(Array(C)[I, J]) .- (big(α) .* (X * transpose(Y)) .+ big(β) .* Z))
    G = abs(big(α)) .* (abs.(X) * transpose(abs.(Y))) .+ abs(big(β)) .* abs.(Z)
    return Float64(maximum((_elem_ratio(E[a, b], G[a, b]) for a in eachindex(I), b in eachindex(J) if (uplo == 'L') == (I[a] >= J[b]) || I[a] == J[b]); init=big(0))) / eps
end

for (name, AT, sync) in backends
    # Metal has no SYRK: its syrk! is a GEMM and writes the whole square (ext/metal/syrk.jl).
    metal = name == "Metal"

    @testset "SYRK [$name]" begin
        @testset "syrk!, $T, uplo=$uplo, trans=$trans" for T in backend_types(AT, TEST_TYPES), uplo in test_flags(:uplo, ('L', 'U')),
                trans in test_flags(:trans, (T <: Real ? ('N', 'T', 'C') : ('N', 'T')))
            for n in test_values(:n, (0, 1, 7, 33)), k in test_values(:k, (0, 1, 5))
                A0 = trans == 'N' ? rand(T, n, k) : rand(T, k, n)
                C0 = rand(T, n, n)
                Cd = AT(copy(C0))
                @test NextLA.syrk!(uplo, trans, T(1.5), AT(A0), T(0.5), Cd) === Cd
                sync(Cd)
                @test syrk_ratio(Cd, uplo, trans, 1.5, A0, 0.5, C0; eps=eps(real(T))) <= BLAS_TEST_THRESHOLD
                if metal
                    @test_broken other_triangle(uplo, Cd) == other_triangle(uplo, C0)
                else
                    @test other_triangle(uplo, Cd) == other_triangle(uplo, C0)
                end
            end
        end

        # Signed data and the callers' scalars (potrf_recursive!: alpha = -1, beta = 1; alpha = 0 scales C only).
        @testset "signed, alpha=$alpha, beta=$beta, $T, uplo=$uplo, trans=$trans" for T in backend_types(AT, (Float32, Float64)),
                uplo in test_flags(:uplo, ('L', 'U')), trans in test_flags(:trans, ('N', 'T', 'C')), (alpha, beta) in ((1.5, 0.5), (-1, 1), (0, 0.5))
            for n in test_values(:n, (7, 33)), k in test_values(:k, (1, 5))
                A0 = trans == 'N' ? randn(T, n, k) : randn(T, k, n)
                C0 = randn(T, n, n)
                Cd = AT(copy(C0))
                NextLA.syrk!(uplo, trans, T(alpha), AT(A0), T(beta), Cd)
                sync(Cd)
                @test syrk_ratio(Cd, uplo, trans, alpha, A0, beta, C0; eps=eps(T)) <= BLAS_TEST_THRESHOLD
                metal || @test other_triangle(uplo, Cd) == other_triangle(uplo, C0)   # Metal writes the whole square
            end
        end

        # beta = 0: C is not read, so NaN there does not reach the result; the other triangle keeps its NaN.
        @testset "beta = 0 ignores NaN in C, $T, uplo=$uplo" for T in backend_types(AT, TEST_TYPES), uplo in test_flags(:uplo, T <: Real ? ('L', 'U') : ('L',))
            A0 = rand(T, 6, 3)
            Cd = AT(fill(T(NaN), 6, 6))
            NextLA.syrk!(uplo, 'N', one(T), AT(A0), zero(T), Cd)
            sync(Cd)
            @test syrk_ratio(Cd, uplo, 'N', 1, A0, 0, zeros(T, 6, 6); eps=eps(real(T))) <= BLAS_TEST_THRESHOLD
            metal || @test isequal(other_triangle(uplo, Cd), other_triangle(uplo, fill(T(NaN), 6, 6)))   # Metal writes the whole square
        end

        @testset "views, $T" for T in backend_types(AT, TEST_TYPES)
            Ap, Cp = rand(T, 9, 6), rand(T, 8, 8)
            Ad, Cd = AT(copy(Ap)), AT(copy(Cp))
            NextLA.syrk!('L', 'N', T(1.5), view(Ad, 2:7, 2:5), T(0.5), view(Cd, 2:7, 2:7))
            sync(Cd)
            C = Array(Cd)
            @test syrk_ratio(C[2:7, 2:7], 'L', 'N', 1.5, Ap[2:7, 2:5], 0.5, Cp[2:7, 2:7]; eps=eps(real(T))) <= BLAS_TEST_THRESHOLD
            outside = trues(8, 8); outside[2:7, 2:7] .= false
            @test C[outside] == Cp[outside]
        end

        # Views as potrf_recursive! passes them (('U', 'T'), alpha = -1, beta = 1); not on Metal, whose syrk! takes no views.
        metal || @testset "views, $T, uplo=$uplo, trans=$trans" for T in backend_types(AT, (Float32, Float64)), uplo in test_flags(:uplo, ('L', 'U')),
                trans in test_flags(:trans, ('N', 'T'))
            Ap, Cp = randn(T, 9, 8), randn(T, 8, 8)
            Ad, Cd = AT(copy(Ap)), AT(copy(Cp))
            ia, ja = trans == 'N' ? (2:7, 2:5) : (2:5, 2:7)
            NextLA.syrk!(uplo, trans, -one(T), view(Ad, ia, ja), one(T), view(Cd, 2:7, 2:7))
            sync(Cd)
            C = Array(Cd)
            @test syrk_ratio(C[2:7, 2:7], uplo, trans, -1, Ap[ia, ja], 1, Cp[2:7, 2:7]; eps=eps(T)) <= BLAS_TEST_THRESHOLD
            outside = trues(8, 8); outside[2:7, 2:7] .= false
            @test C[outside] == Cp[outside]
            @test other_triangle(uplo, C[2:7, 2:7]) == other_triangle(uplo, Cp[2:7, 2:7])
        end

        # Big sizes and multiples, k = n/2; eps scaled by √k, the probabilistic bound of a k-term sum (Higham and Mary 2019).
        @testset "n = $n, $T, uplo=$uplo, trans=$trans" for n in test_values(:n, (512, 1024, 2048)), T in backend_types(AT, (Float32, Float64)),
                uplo in test_flags(:uplo, ('L', 'U')), trans in test_flags(:trans, ('N', 'T'))
            k = n ÷ 2
            A0 = trans == 'N' ? randn(T, n, k) : randn(T, k, n)
            C0 = randn(T, n, n)
            Cd = AT(copy(C0))
            NextLA.syrk!(uplo, trans, -one(T), AT(A0), one(T), Cd)
            sync(Cd)
            @test _syrk_ratio64(Cd, uplo, trans, -1, A0, 1, C0; eps=sqrt(k) * eps(T)) <= BLAS_TEST_THRESHOLD
            S = [1:4; n÷2-1:n÷2+2; n-3:n]   # rows and columns at the start, the middle and the end, in BigFloat
            @test _syrk_block_ratio(Cd, uplo, trans, -1, A0, 1, C0, S, S; eps=sqrt(k) * eps(T)) <= BLAS_TEST_THRESHOLD
            metal || @test other_triangle(uplo, Cd) == other_triangle(uplo, C0)   # Metal writes the whole square
        end

        @testset "Float16 is refused" begin
            @test_throws MethodError NextLA.syrk!('L', 'N', one(Float16), AT(rand(Float16, 4, 2)), zero(Float16), AT(rand(Float16, 4, 4)))
        end

        # Each backend serves the call with its own ext method, not CPU BLAS.
        @testset "dispatches to its own backend" begin
            Ad, Cd = AT(rand(Float32, 2, 3)), AT(rand(Float32, 2, 2))
            @test endswith(_method_file(NextLA.syrk!, 'L', 'N', 1.5f0, Ad, 0.25f0, Cd), _expected_syrk_file(name))
        end

        @testset "rejects bad arguments" begin
            Ad, Cd = AT(rand(Float32, 2, 3)), AT(rand(Float32, 2, 2))
            @test_throws ArgumentError NextLA.syrk!('X', 'N', 1f0, Ad, 0f0, Cd)
            @test_throws "Unsupported transpose flag" NextLA.syrk!('L', 'X', 1f0, Ad, 0f0, Cd)   # was read as 'T'
            @test_throws DimensionMismatch NextLA.syrk!('L', 'N', 1f0, Ad, 0f0, AT(rand(Float32, 3, 2)))
            @test_throws DimensionMismatch NextLA.syrk!('L', 'N', 1f0, Ad, 0f0, AT(rand(Float32, 3, 3)))
        end

        # Flags in either case, as BLAS takes them (Metal read 'n' as a transpose).
        @testset "lowercase flags, uplo=$uplo, trans=$trans" for uplo in test_flags(:uplo, ('L', 'U')), trans in test_flags(:trans, ('N', 'T'))
            A = AT(trans == 'N' ? rand(Float32, 5, 3) : rand(Float32, 3, 5))
            C0 = rand(Float32, 5, 5)
            Cu, Cl = AT(copy(C0)), AT(copy(C0))
            NextLA.syrk!(uplo, trans, 2f0, A, 3f0, Cu)
            NextLA.syrk!(lowercase(uplo), lowercase(trans), 2f0, A, 3f0, Cl)
            @test Array(Cl) == Array(Cu)
        end

        # Native batched SYRK: AMDGPU in both layouts, oneAPI strided; elsewhere it warns and falls back.
        warns_pointer = name != "AMDGPU"
        warns_strided = !(name in ("AMDGPU", "oneAPI"))
        batched!(warns, args...) = warns ?
            (@test_logs (:warn, r"no native batched SYRK") match_mode = :any NextLA.syrk_batched!(args...)) :
            NextLA.syrk_batched!(args...)

        @testset "syrk_batched!, $T, uplo=$uplo, trans=$trans" for T in backend_types(AT, TEST_TYPES), uplo in test_flags(:uplo, ('L', 'U')), trans in test_flags(:trans, ('N', 'T'))
            As = [trans == 'N' ? rand(T, 5, 3) : rand(T, 3, 5) for _ in 1:3]
            Cs = [rand(T, 5, 5) for _ in 1:3]
            Cd = [AT(copy(C)) for C in Cs]
            batched!(warns_pointer, uplo, trans, T(2), [AT(A) for A in As], T(3), Cd)
            sync(Cd[end])
            C3d = AT(cat(Cs...; dims=3))
            batched!(warns_strided, uplo, trans, T(2), AT(cat(As...; dims=3)), T(3), C3d)
            sync(C3d)
            C3 = Array(C3d)
            for i in 1:3
                @test syrk_ratio(Cd[i], uplo, trans, 2, As[i], 3, Cs[i]; eps=eps(real(T))) <= BLAS_TEST_THRESHOLD
                @test syrk_ratio(C3[:, :, i], uplo, trans, 2, As[i], 3, Cs[i]; eps=eps(real(T))) <= BLAS_TEST_THRESHOLD
                if metal
                    @test_broken other_triangle(uplo, C3[:, :, i]) == other_triangle(uplo, Cs[i])
                else
                    @test other_triangle(uplo, Cd[i]) == other_triangle(uplo, Cs[i])
                    @test other_triangle(uplo, C3[:, :, i]) == other_triangle(uplo, Cs[i])
                end
            end
        end

        # Edge sizes: batches of 0, 1 and 3 members of order 0, 1 and 5 (k = 0 leaves beta C); both layouts; Metal has its own path.
        metal || @testset "syrk_batched!: batch=$nb, n=$n, k=$k, $T" for T in backend_types(AT, (Float32, Float64)), nb in test_values(:batch, (0, 1, 3)),
                (n, k) in test_cases((:n, :k), ((0, 0), (1, 1), (5, 0), (5, 3)))
            As = [randn(T, n, k) for _ in 1:nb]
            Cs = [randn(T, n, n) for _ in 1:nb]
            Cd = typeof(AT(zeros(T, 0, 0)))[AT(copy(C)) for C in Cs]
            @test batched!(warns_pointer, 'L', 'N', T(-1), typeof(AT(zeros(T, 0, 0)))[AT(A) for A in As], T(0.5), Cd) === Cd
            C3d = AT(reshape(reduce(hcat, Cs; init=zeros(T, n, 0)), n, n, nb))
            @test batched!(warns_strided, 'L', 'N', T(-1), AT(reshape(reduce(hcat, As; init=zeros(T, n, 0)), n, k, nb)), T(0.5), C3d) === C3d
            nb > 0 && sync(Cd[end]); sync(C3d)
            C3 = Array(C3d)
            for i in 1:nb
                @test syrk_ratio(Cd[i], 'L', 'N', -1, As[i], 0.5, Cs[i]; eps=eps(T)) <= BLAS_TEST_THRESHOLD
                @test syrk_ratio(C3[:, :, i], 'L', 'N', -1, As[i], 0.5, Cs[i]; eps=eps(T)) <= BLAS_TEST_THRESHOLD
            end
        end

        metal || @testset "syrk_batched!: lowercase flags" begin
            As = [AT(rand(Float32, 5, 3)) for _ in 1:2]; C0 = [rand(Float32, 5, 5) for _ in 1:2]
            Cu, Cl = [AT(copy(C)) for C in C0], [AT(copy(C)) for C in C0]
            batched!(warns_pointer, 'L', 'N', 2f0, As, 3f0, Cu)
            batched!(warns_pointer, 'l', 'n', 2f0, As, 3f0, Cl)
            @test all(Array(Cl[i]) == Array(Cu[i]) for i in 1:2)
        end

        # An empty strided batch comes back as it is, on every backend (B51, fixed: AMDGPU, oneAPI and Metal read member 1).
        @testset "syrk_batched!: an empty strided batch" begin
            C3d = AT(zeros(Float32, 5, 5, 0))
            @test Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
                NextLA.syrk_batched!('L', 'N', -1f0, AT(zeros(Float32, 5, 3, 0)), 0.5f0, C3d)
            end === C3d
        end

        # A strided batch of one A updates every C; a vector batch may mix sizes (Metal has its own path).
        metal || @testset "syrk_batched!: one A for every C, members of different sizes" begin
            T = supports_float64(AT) ? Float64 : Float32
            A1, Cs = rand(T, 5, 3, 1), rand(T, 5, 5, 3)
            C3d = AT(copy(Cs))
            batched!(warns_strided, 'L', 'N', one(T), AT(A1), T(0.5), C3d)
            sync(C3d)
            C3 = Array(C3d)
            for i in 1:3
                @test syrk_ratio(C3[:, :, i], 'L', 'N', 1, A1[:, :, 1], 0.5, Cs[:, :, i]; eps=eps(T)) <= BLAS_TEST_THRESHOLD
            end
            As, Cv = [rand(T, 4, 2), rand(T, 7, 3)], [rand(T, 4, 4), rand(T, 7, 7)]
            Cd = [AT(copy(C)) for C in Cv]
            batched!(warns_pointer, 'L', 'N', one(T), [AT(A) for A in As], T(0.5), Cd)
            sync(Cd[end])
            for i in 1:2
                @test syrk_ratio(Cd[i], 'L', 'N', 1, As[i], 0.5, Cv[i]; eps=eps(T)) <= BLAS_TEST_THRESHOLD
            end
        end

        metal || @testset "syrk_batched!: batches of different lengths are refused" begin
            T = supports_float64(AT) ? Float64 : Float32
            nolog(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
            @test_throws DimensionMismatch nolog(() -> NextLA.syrk_batched!('L', 'N', one(T),
                [AT(rand(T, 5, 3)) for _ in 1:2], zero(T), [AT(rand(T, 5, 5)) for _ in 1:3]))
            name == "CUDA" || @test_throws DimensionMismatch nolog(() -> NextLA.syrk_batched!('L', 'N', one(T),
                AT(rand(T, 5, 3, 2)), zero(T), AT(rand(T, 5, 5, 3))))   # B25 on CUDA
        end
    end
end

# A device view whose rows are not consecutive (as A or as C): the vendor call runs on a contiguous copy (B24).
@testset "row-strided device views [$name]" for (name, AT, sync) in filter(b -> b[1] == "CUDA", available_backends())
    D = rand(Float32, 16, 3)
    Cd = AT(zeros(Float32, 8, 8))
    NextLA.syrk!('L', 'N', 1f0, view(AT(D), 1:2:16, :), 0f0, Cd)
    @test tril(Array(Cd)) ≈ tril(D[1:2:16, :] * D[1:2:16, :]')
    P, A = rand(Float32, 16, 8), rand(Float32, 8, 3)
    Pd = AT(copy(P))
    NextLA.syrk!('L', 'N', 1f0, AT(A), 0f0, view(Pd, 1:2:16, :))
    R = Array(Pd)
    @test tril(R[1:2:16, :]) ≈ tril(A * A') && R[2:2:16, :] == P[2:2:16, :]
end

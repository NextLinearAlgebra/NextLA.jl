# adaptive_precisions (src/mxp/core/adaptive.jl). Helpers: test/setup/mxp.jl.

test_params(n = "order of A")   # the number options it takes (--params)

cpu_wanted() && @testset "adaptive_precisions [CPU]" begin
    n = 16
    A = mxp_trimat(Float64, n, 'L')

    @testset "one precision per level, then the leaf precision" begin
        u = adaptive_precisions(A)
        @test u isa Vector{DataType}
        @test all(T -> T in (Float32, Float64), u)
        @test u[end] === Float64
        @test size(FullMixedPrec(A; precisions=u)) == (n, n)
    end

    # One level (n = 8, n_min = 4): the level takes the coarsest type with u(T) <= epsilon / (sqrt(2) E).
    @testset "the level type follows the documented rule, epsilon=$ϵ" for (ϵ, T) in
            ((1e-2, Float16), (1e-7, Float32), (1e-12, Float64))
        B = Matrix(1.0I, 8, 8)
        B[5:8, 1:4] .= 0.01
        E = norm(B[5:8, 1:4]) / norm(tril(B))
        U = DataType[Float16, Float32, Float64]
        @test U[findfirst(S -> mxp_u(S) <= ϵ / (sqrt(2) * E), U)] === T
        @test adaptive_precisions(B, U, 4, ϵ) == DataType[T, Float64]
    end

    # At the boundary ('F': norm 2, E = 1/2 on level 1) the level-1 target equals epsilon; 'L' reads norm sqrt(3).
    @testset "the rule at its boundary, $T data" for T in test_types((Float16, Float32, Float64))
        B = zeros(T, 16, 16)
        B[1, 1] = B[5, 1] = B[1, 5] = B[13, 9] = 1
        U = DataType[Float16, Float32, Float64]
        leaf = T === Float64 ? Float64 : Float32
        @test adaptive_precisions(B, U, 4, mxp_u(Float16); uplo='F') == DataType[Float16, Float16, leaf]
        @test adaptive_precisions(B, U, 4, prevfloat(mxp_u(Float16)); uplo='F') == DataType[Float16, Float32, leaf]
        @test adaptive_precisions(B, U, 4, mxp_u(Float16); uplo='L') == DataType[Float16, Float32, leaf]
    end

    # Zero off-diagonal blocks need no digits, so every level gets the coarsest type.
    @testset "zero off-diagonal blocks get the coarsest type" begin
        U = DataType[Float16, Float32, Float64]
        @test adaptive_precisions(Matrix(1.0I, 16, 16), U, 4, 1e-12) == DataType[Float16, Float16, Float64]
    end

    # Equal block norms on two levels give different types through the depth factor 2^((k+1)/2).
    @testset "two levels with equal block norms get different types" begin
        B = Matrix(1.0I, 16, 16)
        B[9:16, 1:8] .= 0.01                          # level 0: one 8×8 block
        B[5:8, 1:4] .= 0.02; B[13:16, 9:12] .= 0.02   # level 1: two 4×4 blocks of the same norm
        E = norm(B[9:16, 1:8]) / norm(tril(B))
        ϵ = 6e-4 * sqrt(2) * E
        @test adaptive_precisions(B, DataType[Float16, Float32, Float64], 4, ϵ) ==
              DataType[Float16, Float32, Float64]
    end

    # The levels match the containers' split: n = 13 splits once (8 + 5).
    @testset "the levels match the containers' split, n=13" begin
        A13 = tril(mxp_rand(Float64, 13, 13)) + 13I
        p = adaptive_precisions(A13, DataType[Float16, Float32, Float64], 4, 1e-2)
        @test length(p) == 2
        M = TriMixedPrec(A13, 'L'; precisions=p)
        @test size(M.A11, 1) == 8 && M.A11.Base !== nothing && M.A22.Base !== nothing
    end

    # A container built from the result reconstructs A within the error the rule implies: graded matrices with a
    # dominant diagonal (d > 0), and matrices whose off-diagonal blocks carry most of the norm (d = 0).
    @testset "a container from the result meets the error the rule implies, n=$n, n_min=$n_min, d=$d, epsilon=$ϵ, uplo=$uplo" for
            (n, n_min) in test_cases((:n, nothing), ((256, 16), (300, 4))), (d, ϵ) in ((0.0, 1e-4), (0.0, 1e-6), (0.2, 1e-6)),
            uplo in test_flags(:uplo, ('L', 'U', 'F'))
        G = [exp(-d * abs(i - j)) for i in 1:n, j in 1:n] .* mxp_rand(Float64, n, n)
        S = d == 0 ? (uplo == 'F' ? G : G + G' + 2I) : G + G' + n * I
        p = adaptive_precisions(S, DataType[Float16, Float32, Float64], n_min, ϵ; uplo)
        L = length(p) - 1
        n == 300 && n_min == 4 && @test L == 3   # 300 splits unevenly over three levels
        if uplo == 'F'
            R = reconstruct_matrix(FullMixedPrec(S; precisions=p))
            @test norm(R - S) / norm(S) <= ϵ * sqrt(L) + mxp_u(p[end])
        else
            T = mxp_tri(uplo, S)
            R = reconstruct_matrix(TriMixedPrec(S, uplo; precisions=p))
            @test norm(R - T) / norm(T) <= ϵ * sqrt(L / 2) + mxp_u(p[end])
        end
    end

    @testset "n_min controls the number of levels" begin
        @test length(adaptive_precisions(A, DataType[Float32, Float64], 2)) >
              length(adaptive_precisions(A, DataType[Float32, Float64], 8))
    end

    @testset "a matrix too small to split gets only the leaf precision" begin
        @test adaptive_precisions(A[1:3, 1:3]) == DataType[Float64]
    end

    # At epsilon 1e-12 every level needs Float64; no level is finer than the leaves.
    @testset "no level is finer than the leaves" begin
        U = DataType[Float16, Float32, Float64]
        @test adaptive_precisions(A, U, 4, 1e-12) == DataType[Float64, Float64, Float64]
        @test adaptive_precisions(Float32.(A), U, 4, 1e-12) == DataType[Float32, Float32, Float32]
        @test adaptive_precisions(Float16.(A), U, 4, 1e-12) == DataType[Float32, Float32, Float32]
        @test adaptive_precisions(A, DataType[Float16, Float32], 4, 1e-12) == DataType[Float32, Float32, Float32]
        @test adaptive_precisions(Float32.(A), DataType[Float16])[end] === Float16
    end

    @testset "a non-float matrix gets the finest type of U for its leaves" begin
        @test adaptive_precisions(round.(Int, 10A))[end] === Float64
    end

    @testset "a 16-bit matrix with large block norms is finite" begin
        H = Float16.(fill(100, 2048, 2048) + 1000I)
        @test adaptive_precisions(H; uplo='F')[end] === Float32
    end

    # The rule is relative: scaling A by a power of 2 leaves every level, up to the edges of each type's range.
    @testset "scaling by 2^$e leaves the result, $T data" for T in test_types((Float16, Float32, Float64)),
            e in (T === Float16 ? (-20, 10) : T === Float32 ? (100, -140) : (500, -500, -1060))
        X = T.(mxp_rand(Float64, 16, 16) + 16I)
        U = DataType[Float16, Float32, Float64]
        @test adaptive_precisions(ldexp.(X, e), U, 4, 1e-4; uplo='F') == adaptive_precisions(X, U, 4, 1e-4; uplo='F')
    end

    @testset "small and wrapped inputs" begin
        U = DataType[Float16, Float32, Float64]
        @test adaptive_precisions(ones(1, 1)) == DataType[Float64]
        @test adaptive_precisions([1.0 0; 0.5 1], U, 1, 1e-2) == DataType[Float16, Float64]   # 2 splits 1 + 1
        Big = zeros(2n, 2n)
        Big[1:2:2n, 1:2:2n] .= A
        @test adaptive_precisions(view(Big, 1:2:2n, 1:2:2n)) == adaptive_precisions(A)
        @test adaptive_precisions(A'; uplo='U') == adaptive_precisions(A)
    end

    # B9: the rule is scale-free, but blocks are not scaled up, so small values lose digits in storage.
    @testset "small values miss the error the rule implies (B9)" begin
        X = ldexp.(mxp_rand(Float64, 64, 64), -24)
        p = adaptive_precisions(X, DataType[Float16, Float32, Float64], 16, 1e-2; uplo='F')
        @test_broken norm(reconstruct_matrix(FullMixedPrec(X; precisions=p)) - X) / norm(X) <= 1e-2 * sqrt(length(p) - 1) + mxp_u(p[end])
    end

    @testset "U may be given in any order" begin
        @test adaptive_precisions(A, DataType[Float64, Float32]) == adaptive_precisions(A)
    end

    @testset "uplo='F' measures both off-diagonal blocks" begin
        F = [i == j ? 1.0 : i > j ? 1.0e-12 : 1.0 for i in 1:n, j in 1:n]
        @test adaptive_precisions(F; uplo='L')[1] === Float32
        @test adaptive_precisions(F; uplo='F')[1] === Float64
        @test size(FullMixedPrec(F; precisions=adaptive_precisions(F; uplo='F'))) == (n, n)
    end

    # A NaN in the other triangle's off-diagonal block and in a leaf's other half is not read.
    @testset "the other triangle is not read, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        X = uplo == 'L' ? A : copy(transpose(A))
        G = copy(X)
        if uplo == 'L'
            G[1, n] = NaN; G[1, 2] = NaN
        else
            G[n, 1] = NaN; G[2, 1] = NaN
        end
        @test adaptive_precisions(G; uplo) == adaptive_precisions(X; uplo)
    end

    @testset "arguments are checked" begin
        @test_throws DimensionMismatch adaptive_precisions(rand(Float64, 4, 8))
        @test_throws ArgumentError adaptive_precisions(zeros(0, 0))
        @test_throws ArgumentError adaptive_precisions(A, DataType[])
        @test_throws ArgumentError adaptive_precisions(A, DataType[Int])
        @test_throws ArgumentError adaptive_precisions(A, DataType[Float32, Float64], 0)
        @test_throws ArgumentError adaptive_precisions(A, DataType[Float32, Float64], 4, 0.0)
        @test_throws ArgumentError adaptive_precisions(A; uplo='X')
        @test_throws ArgumentError adaptive_precisions(zeros(n, n))
        @test_throws ArgumentError adaptive_precisions(fill(NaN, n, n))
    end

    # One NaN or Inf in the part that is read, or a read triangle of zeros, is refused.
    @testset "a non-finite entry or a zero triangle is refused" begin
        X = copy(A); X[10, 2] = Inf
        @test_throws "A must be finite" adaptive_precisions(X)
        X = copy(A); X[3, 3] = NaN
        @test_throws "A must be finite" adaptive_precisions(X)
        X = Float16.(A); X[10, 2] = Inf16
        @test_throws "A must be finite" adaptive_precisions(X)
        Z = zeros(n, n); Z[1, n] = 1
        @test_throws "A must not be zero" adaptive_precisions(Z; uplo='L')
    end

    # B46: a complex matrix is accepted, though no container takes complex data.
    @testset "complex input is refused, $T" for T in test_types((ComplexF32,))
        @test_broken (try adaptive_precisions(T.(A)); false catch e; e isa ArgumentError end)
    end
end

# On each GPU backend: the same precisions from a device matrix.
@testset "adaptive_precisions [$name]" for (name, AT, _) in filter(b -> b[1] != "CPU", MXP_BACKENDS)
    U = DataType[Float16, Float32, Float64]

    # Each uplo and each element type on the device, signed, with the default arguments too.
    @testset "a device matrix, $T, uplo=$uplo, n=$n" for T in backend_types(AT, (Float16, Float32, Float64)), uplo in test_flags(:uplo, ('L', 'U', 'F')),
            n in test_values(:n, (13,))
        G = mxp_rand(Float64, n, n)
        S = G + G' + n * I
        X = T.(uplo == 'U' ? triu(S) : S)
        if !supports_float64(AT) && T === Float16
            # B44: a Float16 matrix's block norms are summed in Float64 on the device. NEXTLA_TEST_NO_FLOAT64 only keeps
            # Float64 data off a device that has Float64 inside its kernels, so B44 shows only on a real device without it.
            if get(ENV, "NEXTLA_TEST_NO_FLOAT64", "0") == "1"
                _test_note("Float16 device rows skipped under NEXTLA_TEST_NO_FLOAT64: B44 shows only on a device without Float64")
            else
                @test_broken adaptive_precisions(AT(X), U, 4, 1e-4; uplo) == adaptive_precisions(X, U, 4, 1e-4; uplo)
            end
            continue
        end
        @test adaptive_precisions(AT(X), U, 4, 1e-4; uplo) == adaptive_precisions(X, U, 4, 1e-4; uplo)
        T === Float32 && uplo == 'L' && @test adaptive_precisions(AT(X); uplo) == adaptive_precisions(X; uplo)   # the defaults, once
    end

    # Several levels and a scaled block, compared with the CPU; refusals on the device.
    @testset "several levels, a scaled block and refusals on the device" begin
        X = mxp_rand(Float32, 64, 64) + 64f0 * I
        X[40:48, 3:10] .*= 1f20
        for uplo in test_flags(:uplo, ('L', 'U', 'F'))
            @test adaptive_precisions(AT(X), U, 4, 1e-4; uplo) == adaptive_precisions(X, U, 4, 1e-4; uplo)
        end
        Y = copy(X); Y[10, 2] = NaN32
        @test_throws "A must be finite" adaptive_precisions(AT(Y))
        Y = copy(X); Y[10, 2] = Inf32
        @test_throws "A must be finite" adaptive_precisions(AT(Y))
        Y = copy(X); Y[3, 3] = NaN32   # in a leaf
        @test_throws "A must be finite" adaptive_precisions(AT(Y))
        Z = zeros(Float32, 16, 16); Z[1, 16] = 1
        @test_throws "A must not be zero" adaptive_precisions(AT(Z); uplo='L')
        Big = zeros(Float32, 128, 128)
        Big[1:2:128, 1:2:128] .= X
        @test adaptive_precisions(view(AT(Big), 1:2:128, 1:2:128)) == adaptive_precisions(X)
    end

    # The rule is relative on the device too.
    @testset "scaling by 2^$e leaves the result, $T data" for T in backend_types(AT, (Float16, Float32, Float64)),
            e in (T === Float16 ? (-20, 10) : T === Float32 ? (100, -140) : (500, -500))
        T === Float16 && !supports_float64(AT) && continue   # B44, pinned above
        X = ldexp.(T.(mxp_rand(Float64, 16, 16) + 16I), e)
        @test adaptive_precisions(AT(X), U, 4, 1e-4; uplo='F') == adaptive_precisions(X, U, 4, 1e-4; uplo='F')
    end

    # B46: a complex matrix is accepted, though no container takes complex data.
    @testset "complex input is refused, $T" for T in backend_types(AT, (ComplexF32,))
        @test_broken (try adaptive_precisions(AT(T.(mxp_rand(Float64, 8, 8) + 8I))); false catch e; e isa ArgumentError end)
    end
end

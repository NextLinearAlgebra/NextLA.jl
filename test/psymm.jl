# symm!.
#
# SYMM's contract is that only the `uplo` triangle of A is read. Testing with a
# symmetric A cannot tell a correct SYMM from a GEMM on A, so the unused
# triangle here is filled with NaN: any read of it poisons C.

# A copy of `S` with the triangle opposite `uplo` (diagonal excluded) set to NaN.
function _symm_poisoned(uplo::Char, S::AbstractMatrix{T}) where {T}
    A = copy(S)
    n = size(A, 1)
    for j in 1:n, i in 1:n
        if (uplo == 'L' && i < j) || (uplo == 'U' && i > j)
            A[i, j] = T(NaN)
        end
    end
    return A
end

function _symm_case(::Type{T}, side, m, n; seed = 7) where {T}
    rng = MersenneTwister(seed)
    k = side == 'L' ? m : n
    R = rand(rng, T, k, k)
    S = R + transpose(R)                      # symmetric, not Hermitian
    @assert issymmetric(S)
    B = rand(rng, T, m, n)
    C = rand(rng, T, m, n)
    return S, B, C
end

_symm_expected(side, alpha, S, B, beta, C) =
    side == 'L' ? alpha * S * B + beta * C : alpha * B * S + beta * C

_symm_tol(::Type{T}) where {T} = sqrt(eps(real(T)))

@testset "SYMM" begin
    for (name, AT, sync) in backends
        f64 = name == "CPU" || supports_float64(AT)
        types = f64 ? (Float32, Float64, ComplexF32, ComplexF64) : (Float32, ComplexF32)

        @testset "[$name] symm! $T side=$side uplo=$uplo" for T in types,
                                                              side in ('L', 'R'),
                                                              uplo in ('L', 'U')
            S, B, C = _symm_case(T, side, 9, 6)
            alpha, beta = T(1.5), T(-0.5)
            expected = _symm_expected(side, alpha, S, B, beta, C)

            Ad = _to_backend(AT, _symm_poisoned(uplo, S))
            Bd = _to_backend(AT, copy(B))
            Cd = _to_backend(AT, copy(C))
            NextLA.symm!(side, uplo, alpha, Ad, Bd, beta, Cd)
            sync(Cd)
            @test isapprox(Array(Cd), expected; rtol = _symm_tol(T))
            @test Array(Bd) == B                # B is read-only
        end

        # Sizes straddle a 32×32 block, so partial blocks and the mirror across a
        # block edge are both hit.
        @testset "[$name] SYMM_KERNEL! across tiles $T side=$side uplo=$uplo" for T in types,
                                                                                          side in ('L', 'R'),
                                                                                          uplo in ('L', 'U')
            S, B, C = _symm_case(T, side, 45, 37)
            alpha, beta = T(1.25), T(-0.5)
            expected = _symm_expected(side, alpha, S, B, beta, C)
            Ad = _to_backend(AT, _symm_poisoned(uplo, S))
            Bd = _to_backend(AT, copy(B))

            Cd = _to_backend(AT, copy(C))
            NextLA.SYMM_KERNEL!(side, uplo, alpha, Ad, Bd, beta, Cd); sync(Cd)
            @test isapprox(Array(Cd), expected; rtol = _symm_tol(T))
        end

        # Every register block size. Small matrices only ever pick regs = 2, so force
        # it, on a C with whole and partial blocks of each (32, 64 and 128).
        @testset "[$name] SYMM_KERNEL! regs=$regs $T side=$side uplo=$uplo" for regs in (2, 4, 8),
                                                                               T in types,
                                                                               side in ('L', 'R'),
                                                                               uplo in ('L', 'U')
            regs == 8 && sizeof(T) > 8 && continue     # rejected, see below
            S, B, C = _symm_case(T, side, 150, 131)
            alpha, beta = T(1.25), T(-0.5)
            expected = _symm_expected(side, alpha, S, B, beta, C)
            Cd = _to_backend(AT, copy(C))
            NextLA.SYMM_KERNEL!(side, uplo, alpha, _to_backend(AT, _symm_poisoned(uplo, S)),
                                _to_backend(AT, B), beta, Cd; regs); sync(Cd)
            @test isapprox(Array(Cd), expected; rtol = _symm_tol(T))
        end

        @testset "[$name] SYMM_KERNEL! rejects bad regs" begin
            A, B, C = (_to_backend(AT, rand(Float32, 4, 4)) for _ in 1:3)
            @test_throws ArgumentError NextLA.SYMM_KERNEL!('L', 'L', 1f0, A, B, 0f0, C; regs = 3)
            if f64
                A, B, C = (_to_backend(AT, rand(ComplexF64, 4, 4)) for _ in 1:3)
                @test_throws ArgumentError NextLA.SYMM_KERNEL!('L', 'L', 1, A, B, 0, C; regs = 8)
            end
        end

        # Reference BLAS on the host (SYMM is BLAS; LAPACK has no routine for it). It
        # has the same read-one-triangle contract, so both get the poisoned A.
        # m != n, so a swapped dimension shows.
        @testset "[$name] symm! matches BLAS $T side=$side uplo=$uplo m=$m n=$n" for T in types,
                                                                     side in ('L', 'R'),
                                                                     uplo in ('L', 'U'),
                                                                     (m, n) in ((1, 1), (32, 64), (150, 131))
            S, B, C = _symm_case(T, side, m, n)
            A = _symm_poisoned(uplo, S)
            alpha, beta = T(1.25), T(-0.5)
            Cd = _to_backend(AT, copy(C))
            NextLA.symm!(side, uplo, alpha, _to_backend(AT, A), _to_backend(AT, B), beta, Cd)
            sync(Cd)
            BLAS.symm!(side, uplo, alpha, A, B, beta, C)
            @test isapprox(Array(Cd), C; rtol = test_rtol(T))
        end

        @testset "[$name] SYMM_KERNEL! beta=0 and Float16" begin
            S, B, _ = _symm_case(Float32, 'L', 33, 5)
            Cd = _to_backend(AT, fill(NaN32, 33, 5))
            NextLA.SYMM_KERNEL!('L', 'U', 1f0, _to_backend(AT, _symm_poisoned('U', S)),
                                _to_backend(AT, B), 0f0, Cd); sync(Cd)
            @test isapprox(Array(Cd), S * B; rtol = _symm_tol(Float32))

            # All-Float16 accumulates in Float32: closer to the Float32 answer
            # than Float16 summation would get at k = 300.
            S, B, C = _symm_case(Float16, 'L', 300, 4)
            expected = Float32.(S) * Float32.(B) + Float32.(C)
            Cd = _to_backend(AT, copy(C))
            NextLA.SYMM_KERNEL!('L', 'L', Float16(1), _to_backend(AT, _symm_poisoned('L', S)),
                                _to_backend(AT, B), Float16(1), Cd); sync(Cd)
            @test isapprox(Float32.(Array(Cd)), expected; rtol = 2f-3)
        end

        @testset "[$name] alpha and beta edge cases" begin
            S, B, C = _symm_case(Float32, 'L', 6, 4)
            Ad = _to_backend(AT, _symm_poisoned('L', S))
            Bd = _to_backend(AT, copy(B))

            # beta == 0 overwrites C without reading it: NaN in C must not survive.
            Cd = _to_backend(AT, fill(NaN32, 6, 4))
            NextLA.symm!('L', 'L', 1f0, Ad, Bd, 0f0, Cd); sync(Cd)
            @test isapprox(Array(Cd), S * B; rtol = _symm_tol(Float32))

            # alpha == 0 reads neither A nor B (A is NaN-poisoned, so a read shows).
            Cd = _to_backend(AT, copy(C))
            NextLA.symm!('L', 'L', 0f0, Ad, Bd, 3f0, Cd); sync(Cd)
            @test Array(Cd) ≈ 3f0 * C

            Cd = _to_backend(AT, copy(C))
            NextLA.symm!('L', 'L', 0f0, Ad, Bd, 0f0, Cd); sync(Cd)
            @test all(iszero, Array(Cd))

            # beta == 0 again, across tiles and on both sides.
            for side in ('L', 'R')
                S, B, _ = _symm_case(Float32, side, 45, 37)
                Cd = _to_backend(AT, fill(NaN32, 45, 37))
                NextLA.symm!(side, 'L', 1f0, _to_backend(AT, _symm_poisoned('L', S)),
                             _to_backend(AT, B), 0f0, Cd); sync(Cd)
                @test isapprox(Array(Cd), side == 'L' ? S * B : B * S;
                               rtol = _symm_tol(Float32))
            end
        end

        @testset "[$name] strided views" begin
            S, B, C = _symm_case(Float32, 'R', 5, 6)
            big = rand(MersenneTwister(1), Float32, 10, 10)
            big[3:8, 2:7] .= _symm_poisoned('U', S)
            expected = _symm_expected('R', 1f0, S, B, 1f0, C)

            Ad = _to_backend(AT, big)
            Bd = _to_backend(AT, copy(B))
            Cd = _to_backend(AT, copy(C))
            NextLA.symm!('R', 'U', 1f0, @view(Ad[3:8, 2:7]), Bd, 1f0, Cd)
            sync(Cd)
            @test isapprox(Array(Cd), expected; rtol = _symm_tol(Float32))
        end

        @testset "[$name] symm! Float16" begin
            S, B, C = _symm_case(Float16, 'L', 7, 5)
            expected = _symm_expected('L', 1f0, Float32.(S), Float32.(B), 1f0, Float32.(C))
            Ad = _to_backend(AT, _symm_poisoned('U', S))
            Bd = _to_backend(AT, copy(B))
            Cd = _to_backend(AT, copy(C))
            NextLA.symm!('L', 'U', Float16(1), Ad, Bd, Float16(1), Cd)
            sync(Cd)
            @test isapprox(Float32.(Array(Cd)), expected; rtol = 1f-2)
        end

        @testset "[$name] rejects bad arguments" begin
            A = _to_backend(AT, rand(Float32, 4, 4))
            B = _to_backend(AT, rand(Float32, 4, 3))
            C = _to_backend(AT, rand(Float32, 4, 3))
            @test_throws ArgumentError NextLA.symm!('X', 'L', 1f0, A, B, 0f0, C)
            @test_throws ArgumentError NextLA.symm!('L', 'X', 1f0, A, B, 0f0, C)
            @test_throws DimensionMismatch NextLA.symm!('R', 'L', 1f0, A, B, 0f0, C)
            @test_throws DimensionMismatch NextLA.symm!('L', 'L', 1f0, A, B,
                                                        0f0, _to_backend(AT, rand(Float32, 4, 4)))
        end
    end

    @testset "CPU reversed views" begin
        # Negative column strides, which BLAS cannot take.
        S, B, C = _symm_case(Float64, 'L', 9, 6)
        A = _symm_poisoned('L', S)
        D = copy(C)
        NextLA.symm!('L', 'L', 1.5, A, view(B, :, 6:-1:1), -0.5, view(D, :, 6:-1:1))
        @test D ≈ 1.5 * S * B - 0.5 * C
    end

    @testset "rejects non-isbits element types" begin
        A = big.(rand(4, 4)); B = big.(rand(4, 3)); C = big.(rand(4, 3))
        @test_throws ArgumentError NextLA.symm!('L', 'L', 1, A, B, 0, C)
    end
end

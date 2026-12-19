# ptrmm!.
#
# TRMM's contract is that only the `uplo` triangle of A is used, and with
# diag = 'U' not its diagonal either. Those entries are filled with NaN here: any
# use of one poisons B.

# A copy of `A` with what TRMM must not use set to NaN.
function _trmm_poisoned(uplo::Char, diag::Char, A::AbstractMatrix{T}) where {T}
    P = copy(A)
    n = size(P, 1)
    for j in 1:n, i in 1:n
        if (uplo == 'L' ? i < j : i > j) || (diag == 'U' && i == j)
            P[i, j] = T(NaN)
        end
    end
    return P
end

# Poisoned A, and B.
function _trmm_case(::Type{T}, side, uplo, diag, m, n; seed = 7) where {T}
    rng = MersenneTwister(seed)
    k = side == 'L' ? m : n
    A = _trmm_poisoned(uplo, diag, rand(rng, T, k, k))
    return A, rand(rng, T, m, n)
end

# Reference BLAS on the host (TRMM is BLAS; LAPACK has no routine for it). It has
# the same contract, so it gets the poisoned A too.
_trmm_expected(side, uplo, transa, diag, alpha, A, B) =
    BLAS.trmm!(side, uplo, transa, diag, alpha, A, copy(B))

@testset "TRMM" begin
    for (name, AT, sync) in backends
        f64 = name == "CPU" || supports_float64(AT)
        types = f64 ? (Float32, Float64, ComplexF32, ComplexF64) : (Float32, ComplexF32)

        # m != n, so a swapped dimension shows. The sizes are a single element, part
        # of a 32×32 block, and several blocks with partial ones at the edges.
        @testset "[$name] ptrmm! matches BLAS $T $side$uplo$transa$diag" for T in types,
                                                                            side in ('L', 'R'),
                                                                            uplo in ('L', 'U'),
                                                                            transa in ('N', 'T', 'C'),
                                                                            diag in ('N', 'U')
            for (m, n) in ((1, 1), (9, 6), (32, 64), (150, 131))
                A, B = _trmm_case(T, side, uplo, diag, m, n)
                alpha = T <: Complex ? T(1.25, -0.5) : T(1.25)
                expected = _trmm_expected(side, uplo, transa, diag, alpha, A, B)
                Ad = _to_backend(AT, A)

                # In place.
                Bd = _to_backend(AT, copy(B))
                @test NextLA.ptrmm!(side, uplo, transa, diag, alpha, Ad, Bd) === Bd
                sync(Bd)
                @test isapprox(Array(Bd), expected; rtol = test_rtol(T))

                # In place, with a workspace. Its old contents must not matter.
                Bd = _to_backend(AT, copy(B))
                work = _to_backend(AT, fill(T(NaN), m, n))
                NextLA.ptrmm!(side, uplo, transa, diag, alpha, Ad, Bd; work); sync(Bd)
                @test isapprox(Array(Bd), expected; rtol = test_rtol(T))

                # Into C, which is overwritten without being read. B is read-only.
                Bd = _to_backend(AT, copy(B))
                Cd = _to_backend(AT, fill(T(NaN), m, n))
                @test NextLA.ptrmm!(side, uplo, transa, diag, alpha, Ad, Bd, Cd) === Cd
                sync(Cd)
                @test isapprox(Array(Cd), expected; rtol = test_rtol(T))
                @test Array(Bd) == B
            end
        end

        # Every register block size. Small matrices only ever pick regs = 2, so force
        # it, on a C with whole and partial blocks of each (up to 128×256).
        @testset "[$name] TRMM_KERNEL! regs=$regs $T $side$uplo$transa" for regs in (2, 4, 8, 16),
                                                                           T in types,
                                                                           side in ('L', 'R'),
                                                                           uplo in ('L', 'U'),
                                                                           transa in ('N', 'T', 'C')
            # Larger elements are rejected, see below. The CPU never picks 16, and
            # compiling it there is slow.
            regs >= 8 && sizeof(T) > 64 ÷ regs && continue
            regs == 16 && name == "CPU" && continue
            for (m, n) in ((300, 270), (40, 270), (270, 40))
                A, B = _trmm_case(T, side, uplo, 'N', m, n)
                expected = _trmm_expected(side, uplo, transa, 'N', T(1.25), A, B)
                Cd = _to_backend(AT, fill(T(NaN), m, n))
                NextLA.TRMM_KERNEL!(side, uplo, transa, 'N', T(1.25), _to_backend(AT, A),
                                    _to_backend(AT, B), Cd; regs); sync(Cd)
                @test isapprox(Array(Cd), expected; rtol = test_rtol(T))
            end
        end

        @testset "[$name] TRMM_KERNEL! rejects bad regs" begin
            A, B, C = (_to_backend(AT, rand(Float32, 4, 4)) for _ in 1:3)
            @test_throws ArgumentError NextLA.TRMM_KERNEL!('L', 'L', 'N', 'N', 1f0, A, B, C; regs = 3)
            A, B, C = (_to_backend(AT, rand(ComplexF32, 4, 4)) for _ in 1:3)
            @test_throws ArgumentError NextLA.TRMM_KERNEL!('L', 'L', 'N', 'N', 1, A, B, C; regs = 16)
            if f64
                A, B, C = (_to_backend(AT, rand(ComplexF64, 4, 4)) for _ in 1:3)
                @test_throws ArgumentError NextLA.TRMM_KERNEL!('L', 'L', 'N', 'N', 1, A, B, C; regs = 8)
            end
        end

        @testset "[$name] C === B is in place" begin
            A, B = _trmm_case(Float32, 'L', 'U', 'N', 45, 37)
            Bd = _to_backend(AT, copy(B))
            NextLA.ptrmm!('L', 'U', 'N', 'N', 2f0, _to_backend(AT, A), Bd, Bd); sync(Bd)
            @test isapprox(Array(Bd), _trmm_expected('L', 'U', 'N', 'N', 2f0, A, B);
                           rtol = test_rtol(Float32))
        end

        # alpha == 0 zeroes the output and reads neither input: both hold NaN.
        @testset "[$name] alpha = 0" begin
            A = _to_backend(AT, fill(NaN32, 6, 6))
            Bd = _to_backend(AT, fill(NaN32, 6, 4))
            Cd = _to_backend(AT, fill(NaN32, 6, 4))
            NextLA.ptrmm!('L', 'L', 'N', 'N', 0f0, A, Bd, Cd); sync(Cd)
            @test all(iszero, Array(Cd))
            NextLA.ptrmm!('L', 'L', 'N', 'N', 0f0, A, Bd); sync(Bd)
            @test all(iszero, Array(Bd))
        end

        @testset "[$name] empty side=$side" for side in ('L', 'R')
            for (m, n) in ((0, 3), (3, 0), (0, 0))
                A, B = _trmm_case(Float32, side, 'L', 'N', m, n)
                Bd = _to_backend(AT, B)
                @test NextLA.ptrmm!(side, 'L', 'N', 'N', 1f0, _to_backend(AT, A), Bd) === Bd
            end
        end

        # Views of A and B, with the rest of B's parent left alone.
        @testset "[$name] strided views side=$side transa=$transa" for side in ('L', 'R'),
                                                                      transa in ('N', 'T')
            A, B = _trmm_case(Float32, side, 'U', 'N', 35, 20)
            k = size(A, 1)
            bigA = rand(MersenneTwister(1), Float32, 40, 40)
            bigB = rand(MersenneTwister(2), Float32, 40, 40)
            bigA[3:(k + 2), 2:(k + 1)] .= A
            bigB[4:38, 5:24] .= B
            expected = copy(bigB)
            expected[4:38, 5:24] .= _trmm_expected(side, 'U', transa, 'N', 1.5f0, A, B)

            Ad = _to_backend(AT, bigA)
            Bd = _to_backend(AT, copy(bigB))
            NextLA.ptrmm!(side, 'U', transa, 'N', 1.5f0, @view(Ad[3:(k + 2), 2:(k + 1)]),
                          @view(Bd[4:38, 5:24])); sync(Bd)
            @test isapprox(Array(Bd), expected; rtol = test_rtol(Float32))
        end

        # All-Float16 accumulates in Float32: closer to the Float32 answer than
        # Float16 summation would get at k = 300.
        @testset "[$name] ptrmm! Float16" begin
            A, B = _trmm_case(Float16, 'L', 'L', 'N', 300, 4)
            expected = _trmm_expected('L', 'L', 'N', 'N', 1f0, Float32.(A), Float32.(B))
            Bd = _to_backend(AT, copy(B))
            NextLA.ptrmm!('L', 'L', 'N', 'N', Float16(1), _to_backend(AT, A), Bd); sync(Bd)
            @test isapprox(Float32.(Array(Bd)), expected; rtol = 2f-3)
        end

        @testset "[$name] rejects bad arguments" begin
            A = _to_backend(AT, rand(Float32, 4, 4))
            B = _to_backend(AT, rand(Float32, 4, 3))
            @test_throws ArgumentError NextLA.ptrmm!('X', 'L', 'N', 'N', 1f0, A, B)
            @test_throws ArgumentError NextLA.ptrmm!('L', 'X', 'N', 'N', 1f0, A, B)
            @test_throws ArgumentError NextLA.ptrmm!('L', 'L', 'X', 'N', 1f0, A, B)
            @test_throws ArgumentError NextLA.ptrmm!('L', 'L', 'N', 'X', 1f0, A, B)
            @test_throws ArgumentError NextLA.ptrmm!('L', 'L', 'N', 'N', 1f0, A, B; work = B)
            @test_throws DimensionMismatch NextLA.ptrmm!('R', 'L', 'N', 'N', 1f0, A, B)
            @test_throws DimensionMismatch NextLA.ptrmm!('L', 'L', 'N', 'N', 1f0, B, B)
            @test_throws DimensionMismatch NextLA.ptrmm!('L', 'L', 'N', 'N', 1f0, A, B, A)
            @test_throws DimensionMismatch NextLA.ptrmm!('L', 'L', 'N', 'N', 1f0, A, B; work = A)
        end
    end

    @testset "CPU reversed views" begin
        # Negative column strides, which BLAS cannot take.
        A, B = _trmm_case(Float64, 'L', 'L', 'N', 9, 6)
        D = copy(B)
        NextLA.ptrmm!('L', 'L', 'N', 'N', 1.5, A, view(D, :, 6:-1:1))
        @test D ≈ 1.5 * LowerTriangular(A) * B
    end

    @testset "rejects non-isbits element types" begin
        A = big.(rand(4, 4)); B = big.(rand(4, 3))
        @test_throws ArgumentError NextLA.ptrmm!('L', 'L', 'N', 'N', 1, A, B)
    end
end

# trsm_batched! (src/dense/blas/trsm/trsm_batched.jl): batched triangular solves.

test_params(batch = "matrices in a batch")   # the number options it takes (--params)

using LinearAlgebra
using Random
using Test

# A well-conditioned triangle: diagonal in [1, 1.5], off-diagonal of size 1/n.
function _trsmb_triangle(T, n, uplo)
    A = (uplo == 'L' ? tril : triu)((rand(T, n, n) .- T(0.5)) ./ T(n))
    A[LinearAlgebra.diagind(A)] .= one(T) .+ rand(T, n) ./ 2
    return A
end

@testset "batched TRSM [$name]" for (name, AT, sync) in backends
    # Dispatch: each backend serves the call with its own method.
    @testset "dispatch" begin
        A3, B3 = rand(Float32, 4, 4, 2), rand(Float32, 4, 2, 2)
        @test occursin(_expected_trsm_batched_file(name),
                       _method_file(NextLA.trsm_batched!, 'L', 'U', 'N', 'N', _to_backend(AT, A3), _to_backend(AT, B3)))
    end

    if name == "Metal"
        @testset "refused" begin
            A3, B3 = _to_backend(AT, rand(Float32, 4, 4, 2)), _to_backend(AT, rand(Float32, 4, 2, 2))
            @test_throws ArgumentError NextLA.trsm_batched!('L', 'U', 'N', 'N', A3, B3)
            @test_throws ArgumentError NextLA.trsm_batched!('L', 'U', 'N', 'N', [A3[:, :, 1]], [B3[:, :, 1]])
        end
        continue
    end

    # Every flag combination, both layouts, four types, α ≠ 1, batches of 1 and 3.
    @testset "$layout, $T, side=$side uplo=$uplo trans=$tr diag=$dg, batch $nb" for layout in (:array3, :vector),
            T in backend_types(AT, TEST_TYPES), side in test_flags(:side, ('L', 'R')), uplo in test_flags(:uplo, ('L', 'U')), tr in test_flags(:trans, ('N', 'T', 'C')),
            dg in test_flags(:diag, ('N', 'U')), nb in test_values(:batch, (1, 3))
        n, m, α = 17, 5, T(1.5)
        As = [_trsmb_triangle(T, n, uplo) for _ in 1:nb]
        Bs = [side == 'L' ? rand(T, n, m) .- T(0.5) : rand(T, m, n) .- T(0.5) for _ in 1:nb]
        if layout == :array3
            Bd = AT(cat(Bs..., dims=3))
            NextLA.trsm_batched!(side, uplo, tr, dg, AT(cat(As..., dims=3)), Bd, α)
            sync(Bd)
            res = [Array(Bd)[:, :, i] for i in 1:nb]
        else
            Bd = [AT(copy(b)) for b in Bs]
            NextLA.trsm_batched!(side, uplo, tr, dg, [AT(a) for a in As], Bd, α)
            sync(Bd[1])
            res = [Array(b) for b in Bd]
        end
        @test maximum(trsm_ratio(res[i], side, uplo, tr, dg, α, As[i], Bs[i]; eps=Float64(eps(real(T)))) for i in 1:nb) <= BLAS_TEST_THRESHOLD
    end

    # A vector batch whose members differ in size: each member solved with its own size (B17).
    name in ("CPU", "CUDA") && @testset "members of different sizes" begin
        As = [Float32.(tril(rand(3, 3)) + 3I), Float32.(tril(rand(5, 5)) + 5I)]; Bs = [rand(Float32, 3, 2), rand(Float32, 5, 2)]
        Bd = [AT(copy(b)) for b in Bs]
        NextLA.trsm_batched!('L', 'L', 'N', 'N', [AT(a) for a in As], Bd)
        for i in 1:2
            @test Array(Bd[i]) ≈ LowerTriangular(As[i]) \ Bs[i]
        end
    end

    @testset "batches of different lengths throw DimensionMismatch" begin
        @test_throws DimensionMismatch NextLA.trsm_batched!('L', 'L', 'N', 'N', AT(rand(Float32, 3, 3, 2)), AT(rand(Float32, 3, 2, 3)))
    end

    @testset "a 3-D batch with no members" begin
        Bd = AT(zeros(Float32, 3, 2, 0))
        @test NextLA.trsm_batched!('L', 'L', 'N', 'N', AT(zeros(Float32, 3, 3, 0)), Bd) === Bd
    end

    # Float16 is refused (CPU: BLAS has no Float16 trsm, a MethodError, B45).
    @testset "Float16 is refused" begin
        A3, B3 = AT(cat(_trsmb_triangle(Float16, 4, 'L'), _trsmb_triangle(Float16, 4, 'L'); dims=3)), AT(rand(Float16, 4, 2, 2))
        @test_throws (name == "CPU" ? MethodError : name == "CUDA" ? ArgumentError : Exception) NextLA.trsm_batched!('L', 'L', 'N', 'N', A3, B3)
    end
end

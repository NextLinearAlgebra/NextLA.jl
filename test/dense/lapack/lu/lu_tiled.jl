# tile_lu_factor! (src/dense/lapack/lu/lu_tiled.jl): tiled LU with partial pivoting, GPU only.

test_params(n = "order of A", tile = "tile size (at most 32, divides n)")   # the number options it takes (--params)

# Signed SPD (built in Float32) with rows shuffled inside each tile, and the shuffle q: the in-tile pivoting must undo it.
function _lu_tiled_shuffled(T, N, tile)
    q = reduce(vcat, [(t - 1) * tile .+ randperm(tile) for t in 1:(N ÷ tile)]; init=Int[])
    d = rand((-1, 1), N)
    return T.(spd(Float32, N) .* (d * d'))[q, :], q
end

# ‖L U - PA‖ / ‖PA‖ in Float64; Float16 checks it against 8 sqrt(N) u, as lu_ratio's 30 N u is above 1 from N = 34 on.
_lu_tiled_backward_error(L, U, PA) = (A = Float64.(PA); norm(Float64.(L) * Float64.(U) - A) / norm(A))

# No :random for real types: tile_lu_factor! pivots only inside each tile, and randsvd input at times needs more; tile 1 pivots nothing.
_lu_tiled_kinds(T, tile) = tile == 1 ? (T <: Complex ? () : (:dominant,)) :
                           T <: Complex ? (:dominant, :random) : (:dominant, :shuffled)

@testset "tile_lu_factor! [$backend_name]" for (backend_name, ArrayType, synchronize) in available_gpu_backends()
    @testset "$T, N=$N, tile=$tile, $kind" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)), (N, tile) in test_cases((:n, :tile), ((8, 1), (16, 4), (16, 8), (32, 8), (64, 16), (96, 32));
                valid = (N, t) -> t > 32 ? "the tile is at most 32" : N % t != 0 ? "the tile must divide n" : true),
            kind in _lu_tiled_kinds(T, tile)
        A0, q = kind == :shuffled ? _lu_tiled_shuffled(T, N, tile) :
                kind == :dominant ? (rand(T, N, N) + T(N) * I, nothing) : (randsvd(T, N, N; cond=1e3), nothing)
        Af, p, info = NextLA.tile_lu_factor!(ArrayType(copy(A0)), tile)
        synchronize(Af)
        A = Array(Af)
        @test info == 0
        @test p isa Vector{Int} && sort(p) == 1:N
        kind == :shuffled && @test p == invperm(q)
        @test lu_ratio(UnitLowerTriangular(A), UpperTriangular(A), A0[p, :]; eps=Float64(eps(real(T)))) <= LAPACK_TEST_THRESHOLD
        T === Float16 && @test _lu_tiled_backward_error(UnitLowerTriangular(A), UpperTriangular(A), A0[p, :]) <= 8 * sqrt(N) * eps(Float16) / 2
    end

    # Big sizes: the docstring's 1024 with tile 32, and its multiples; dominant input needs no swaps (q = 1:N).
    @testset "$T, N=$N, tile=$tile, $kind" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
            (N, tile) in test_cases((:n, :tile), ((1024, 32), (2048, 32), (4096, 32));
                valid = (N, t) -> t > 32 ? "the tile is at most 32" : N % t != 0 ? "the tile must divide n" : true),
            kind in (:dominant, :shuffled)
        A0, q = kind == :shuffled ? _lu_tiled_shuffled(T, N, tile) : (rand(T, N, N) + T(N) * I, collect(1:N))
        Af, p, info = NextLA.tile_lu_factor!(ArrayType(copy(A0)), tile)
        synchronize(Af)
        A = Array(Af)
        @test info == 0
        @test p == invperm(q)
        @test lu_ratio(UnitLowerTriangular(A), UpperTriangular(A), A0[p, :]; eps=Float64(eps(T))) <= LAPACK_TEST_THRESHOLD
        T === Float16 && @test _lu_tiled_backward_error(UnitLowerTriangular(A), UpperTriangular(A), A0[p, :]) <= 8 * sqrt(N) * eps(Float16) / 2
    end

    @testset "a zero pivot is reported through info" begin
        @test NextLA.tile_lu_factor!(ArrayType(zeros(Float32, 8, 8)), 4)[3] == 1
    end

    @testset "a work-group past 32 × 32 is refused" begin
        @test_throws ArgumentError NextLA.tile_lu_factor!(ArrayType(rand(Float32, 66, 66) + 66I), 33)
    end

    @testset "the tile size must divide the matrix" begin
        @test_throws ArgumentError NextLA.tile_lu_factor!(ArrayType(rand(Float32, 16, 16) + 16I), 5)
    end
end

# The CPU backend is refused (its path gives wrong numbers; KNOWN_ISSUES.md).
cpu_wanted() && @testset "tile_lu_factor! refuses the CPU backend" begin
    @test_throws ArgumentError NextLA.tile_lu_factor!(rand(Float64, 16, 16) + 16I, 4)
end

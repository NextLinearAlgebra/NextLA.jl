# TiledTriMixedPrec (src/mxp/core/tiledtrimixedprec.jl). Helpers: test/setup/mxp.jl.

test_params(n = "order of A", tile = "largest tile (the threshold)")   # the number options it takes (--params)

# A given --precisions list: a tiled container takes one or two types (off-diagonal, then diagonal).
_tiled_precisions(P) = length(P) <= 2 || "TiledTriMixedPrec takes one or two precisions"
_tiled_valid(n, t) = (n >= 1 && t >= 1) || "n and tile must be at least 1"

# Tile sizes written out for the default layouts, checked against mxp_tile_sizes.
const _TILED_SIZES = Dict((8, 4) => [4, 4], (8, 2) => [2, 2, 2, 2], (7, 3) => [2, 2, 3], (13, 4) => [4, 4, 4, 1],
                          (5, 1) => [1, 1, 1, 1, 1], (6, 6) => [6], (1, 4) => [1], (2, 1) => [1, 1])

# Every stored off-diagonal tile reads back as its stored value times its scale, rounded once to the diagonal type.
function _tiled_exact(M, R)
    o, T = M.offsets, eltype(R)
    return all(R[o[r]:o[r+1]-1, o[c]:o[c+1]-1] == T.(Float64.(M.off[r, c]) .* Float64(M.off_scales[r, c]))
               for r in axes(M.off, 1), c in axes(M.off, 2) if M.off[r, c] !== nothing)
end

cpu_wanted() && @testset "TiledTriMixedPrec [CPU]" begin
    # The tile sizes are TriMixedPrec's split (n/2 or the largest power of 2 below n) down to threshold rows.
    @testset "$T input, uplo=$uplo, n=$n, threshold=$t, precisions=$P" for T in test_types((Float16, Float32, Float64)), uplo in test_flags(:uplo, ('L', 'U')),
            (n, t) in test_cases((:n, :tile), ((8, 4), (8, 2), (7, 3), (13, 4), (5, 1), (6, 6), (1, 4), (2, 1)); valid = _tiled_valid),
            P in test_precisions((DataType[Float32, Float64], DataType[Float16, Float64], DataType[Float16, Float32],
                  DataType[Float64]); valid = _tiled_precisions)
        A = mxp_tri(uplo, mxp_rand(T, n, n))
        M = TiledTriMixedPrec(A, uplo; precisions=P, threshold=t)
        @test size(M) == (n, n) && size(M, 1) == n
        @test size.(M.diag, 1) == mxp_tile_sizes(n, t)
        haskey(_TILED_SIZES, (n, t)) && @test mxp_tile_sizes(n, t) == _TILED_SIZES[(n, t)]
        @test count(!isnothing, M.off) == length(M.diag) * (length(M.diag) - 1) ÷ 2   # the other triangle is not stored
        R = reconstruct_matrix(M)
        @test eltype(R) === P[end]
        @test mxp_eltype_map(M) == mxp_expected_tile_map(n, t, P)
        @test mxp_storage_ok(R, A, mxp_expected_tile_map(n, t, P))
        @test all(M[i, j] == R[i, j] for i in 1:n, j in 1:n)
    end

    # Two off-diagonal tiles with different scales (signed values), and one with scale 1: each read through its own.
    @testset "tiles with different scales read back unscaled, $T, uplo=$uplo" for T in test_types((Float32, Float64)),
            uplo in test_flags(:uplo, ('L', 'U'))
        A = ones(T, 6, 6)
        A[3:4, 1:2] .= T.(1e5 .* [1 -0.7; 0.3 -0.55])
        A[5:6, 1:2] .= T(3e5)
        A = uplo == 'L' ? tril(A) : triu(copy(transpose(A)))
        M = TiledTriMixedPrec(A, uplo; precisions=DataType[Float16, T], threshold=2)
        s = uplo == 'L' ? (M.off_scales[2, 1], M.off_scales[3, 1], M.off_scales[3, 2]) : (M.off_scales[1, 2], M.off_scales[1, 3], M.off_scales[2, 3])
        @test s[1] != 1 && s[2] != 1 && s[1] != s[2] && s[3] == 1
        r(i, j) = uplo == 'L' ? M[i, j] : M[j, i]
        @test r(3, 1) ≈ 1.0e5 rtol=2mxp_u(Float16)
        @test r(4, 2) ≈ -0.55e5 rtol=2mxp_u(Float16)
        @test r(5, 1) ≈ 3.0e5 rtol=2mxp_u(Float16)
        @test r(5, 3) == 1
        R = reconstruct_matrix(M)
        @test _tiled_exact(M, R)
        @test all(M[i, j] == R[i, j] for i in 1:6, j in 1:6)
    end

    # A diagonal tile past floatmax of its type is kept scaled: Inf in the stored triangle, zero in the other.
    @testset "a diagonal tile past floatmax of its type is stored with a scale, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        A = mxp_tri(uplo, fill(1.0e39, 8, 8)) + 1.0e40I
        M = TiledTriMixedPrec(A, uplo; precisions=DataType[Float32, Float32], threshold=4)
        @test all(!=(1), M.diag_scales)
        @test Float64.(M.diag[2]) .* M.diag_scales[2] ≈ mxp_tri(uplo, A[5:8, 5:8]) rtol=2mxp_u(Float32)
        R = reconstruct_matrix(M)
        @test all(isinf(R[i, j]) for i in 1:8, j in 1:8 if (uplo == 'L' ? i >= j : i <= j))
        @test all(iszero(R[i, j]) for i in 1:8, j in 1:8 if (uplo == 'L' ? i < j : i > j))
        @test isinf(M[1, 1]) && isinf(M[6, 6])   # getindex applies each diagonal tile's scale too
    end

    # Only the uplo triangle of a full input is read: a NaN in the other triangle is never read.
    @testset "only the uplo triangle of a full input is read, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        A = mxp_rand(Float64, 8, 8)
        G = copy(A)
        uplo == 'L' ? (G[1, 8] = NaN; G[1, 2] = NaN) : (G[8, 1] = NaN; G[2, 1] = NaN)
        G0 = copy(G)
        M = TiledTriMixedPrec(G, uplo; precisions=DataType[Float32, Float64], threshold=4)
        @test isequal(G, G0)   # the input is left as it was
        @test mxp_storage_ok(reconstruct_matrix(M), mxp_tri(uplo, A), mxp_expected_tile_map(8, 4, DataType[Float32, Float64]))
        # NaN or Inf in a stored off-diagonal tile (the uplo triangle) is refused.
        for bad in (NaN, Inf)
            H = mxp_tri(uplo, mxp_rand(Float64, 8, 8))
            uplo == 'L' ? (H[8, 1] = bad) : (H[1, 8] = bad)
            @test_throws ArgumentError TiledTriMixedPrec(H, uplo; precisions=DataType[Float32, Float64], threshold=4)
        end
    end

    # The tiles are copies of A (also diagonal tiles of A's own type): overwriting A leaves the container as it was.
    @testset "every tile is a copy of A, uplo=$uplo, precisions=$P" for uplo in test_flags(:uplo, ('L', 'U')),
            P in test_precisions((DataType[Float32, Float64],); valid = _tiled_precisions)
        A = mxp_tri(uplo, mxp_rand(Float64, 13, 13))
        M = TiledTriMixedPrec(A, uplo; precisions=P, threshold=4)
        R = reconstruct_matrix(M)
        A .= 0
        @test reconstruct_matrix(M) == R
    end

    # A view as input: the same container as from a copy of the view.
    @testset "a view as input, uplo=$uplo, precisions=$P" for uplo in test_flags(:uplo, ('L', 'U')),
            P in test_precisions((DataType[Float32, Float64], DataType[Float16, Float64]); valid = _tiled_precisions)
        V = view(mxp_rand(Float64, 16, 16), 2:14, 3:15)
        M = TiledTriMixedPrec(V, uplo; precisions=P, threshold=4)
        R = reconstruct_matrix(M)
        @test R == reconstruct_matrix(TiledTriMixedPrec(copy(V), uplo; precisions=P, threshold=4))
        @test mxp_eltype_map(M) == mxp_expected_tile_map(13, 4, P)
        @test mxp_storage_ok(R, mxp_tri(uplo, copy(V)), mxp_expected_tile_map(13, 4, P))
    end

    @testset "arguments are checked" begin
        A = tril(rand(8, 8))
        @test_throws ArgumentError TiledTriMixedPrec(A, 'X'; precisions=DataType[Float64], threshold=2)
        @test_throws ArgumentError TiledTriMixedPrec(A, 'L'; precisions=DataType[Float64], threshold=0)
        @test_throws ArgumentError TiledTriMixedPrec(A, 'L'; precisions=DataType[Float16, Float32, Float64], threshold=2)
    end

    @testset "uplo in either case, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        A = rand(8, 8)
        a = TiledTriMixedPrec(A, uplo; precisions=DataType[Float32, Float64], threshold=2)
        b = TiledTriMixedPrec(A, lowercase(uplo); precisions=DataType[Float32, Float64], threshold=2)
        @test b.uplo == uplo && reconstruct_matrix(b) == reconstruct_matrix(a)
    end

    @testset "out-of-bounds indexing throws" begin
        M = TiledTriMixedPrec(tril(rand(8, 8)), 'L'; precisions=DataType[Float32, Float64], threshold=2)
        @test_throws BoundsError M[0, 1]
        @test_throws BoundsError M[9, 1]
    end
end

# On each GPU backend: built and read back on the device.
@testset "TiledTriMixedPrec [$name]" for (name, AT, _) in filter(b -> b[1] != "CPU", MXP_BACKENDS)
    f64 = supports_float64(AT)

    # Every input type and precision list, equal to the CPU result; Float64 cases need Float64 on the device.
    @testset "$T input, n=$n, threshold=$t, precisions=$P, uplo=$uplo" for T in backend_types(AT, (Float16, Float32, Float64)),
            P in test_precisions((DataType[Float32], DataType[Float16, Float32], DataType[Float16, Float64]); valid = _tiled_precisions),
            (n, t) in test_cases((:n, :tile), ((8, 2), (13, 4), (6, 6), (5, 1), (1, 4), (2, 1)); valid = _tiled_valid), uplo in test_flags(:uplo, ('L', 'U'))
        f64 || Float64 ∉ P || continue
        A = mxp_tri(uplo, mxp_rand(T, n, n))
        M = TiledTriMixedPrec(AT(A), uplo; precisions=P, threshold=t)
        R = reconstruct_matrix(M)
        @test R isa AT && eltype(R) === P[end]
        @test mxp_eltype_map(M) == mxp_expected_tile_map(n, t, P)
        @test Array(R) == reconstruct_matrix(TiledTriMixedPrec(A, uplo; precisions=P, threshold=t))
    end

    # Two off-diagonal tiles with different scales built on the device equal the CPU container.
    @testset "tiles with different scales on the device, $T, uplo=$uplo" for T in backend_types(AT, (Float32, Float64)),
            uplo in test_flags(:uplo, ('L', 'U'))
        A = ones(T, 6, 6)
        A[3:4, 1:2] .= T(1e5)
        A[5:6, 1:2] .= T(3e5)
        A = uplo == 'L' ? tril(A) : triu(copy(transpose(A)))
        P = DataType[Float16, T]
        M, Mc = TiledTriMixedPrec(AT(A), uplo; precisions=P, threshold=2), TiledTriMixedPrec(A, uplo; precisions=P, threshold=2)
        @test M.off_scales == Mc.off_scales && count(!=(1), M.off_scales) == 2
        @test Array(reconstruct_matrix(M)) == reconstruct_matrix(Mc)
    end

    # A view of a device array as input equals the CPU container of the copied view.
    @testset "a view of a device array as input, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        B = mxp_rand(Float32, 16, 16)
        P = DataType[Float16, Float32]
        R = reconstruct_matrix(TiledTriMixedPrec(view(AT(B), 2:14, 3:15), uplo; precisions=P, threshold=4))
        @test R isa AT
        @test Array(R) == reconstruct_matrix(TiledTriMixedPrec(B[2:14, 3:15], uplo; precisions=P, threshold=4))
    end

    # NaN in the unread triangle (in an off-diagonal tile and inside a diagonal tile) is ignored; NaN or Inf in the stored one is refused.
    @testset "unread and stored triangle on the device, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        P = DataType[Float16, Float32]
        G = mxp_tri(uplo, mxp_rand(Float32, 8, 8))
        uplo == 'L' ? (G[1, 8] = NaN32; G[1, 2] = NaN32) : (G[8, 1] = NaN32; G[2, 1] = NaN32)
        @test Array(reconstruct_matrix(TiledTriMixedPrec(AT(G), uplo; precisions=P, threshold=4))) ==
              reconstruct_matrix(TiledTriMixedPrec(G, uplo; precisions=P, threshold=4))
        for bad in (NaN32, Inf32)
            H = mxp_tri(uplo, mxp_rand(Float32, 8, 8))
            uplo == 'L' ? (H[8, 1] = bad) : (H[1, 8] = bad)
            @test_throws ArgumentError TiledTriMixedPrec(AT(H), uplo; precisions=P, threshold=4)
        end
    end
end

# A scaled diagonal tile built on the device equals the CPU container, scales too (values past floatmax(Float32) need Float64).
@testset "TiledTriMixedPrec scaled diagonal tile [$name], uplo=$uplo" for (name, AT, _) in filter(b -> b[1] != "CPU" && supports_float64(b[2]), MXP_BACKENDS), uplo in test_flags(:uplo, ('L', 'U'))
    A = mxp_tri(uplo, fill(1.0e39, 8, 8)) + 1.0e40I
    Md, Mc = TiledTriMixedPrec(AT(A), uplo; precisions=DataType[Float32, Float32], threshold=4), TiledTriMixedPrec(A, uplo; precisions=DataType[Float32, Float32], threshold=4)
    @test Array(reconstruct_matrix(Md)) == reconstruct_matrix(Mc) && Md.diag_scales == Mc.diag_scales
end

# The tiles are copies of the device input: overwriting the input leaves the container as it was.
@testset "TiledTriMixedPrec copies the device input [$name], uplo=$uplo" for (name, AT, _) in filter(b -> b[1] != "CPU", MXP_BACKENDS), uplo in test_flags(:uplo, ('L', 'U'))
    Ad = AT(mxp_tri(uplo, mxp_rand(Float32, 13, 13)))
    M = TiledTriMixedPrec(Ad, uplo; precisions=DataType[Float16, Float32], threshold=4)
    R = Array(reconstruct_matrix(M))
    fill!(Ad, 0)
    @test Array(reconstruct_matrix(M)) == R
end

# TriMixedPrec (src/mxp/core/trimixedprec.jl). Helpers: test/setup/mxp.jl.

test_params(n = "order of A")   # the number options it takes (--params)

# A triangle with distinct signed values past floatmax(Float16): one scale at the top level, another inside A11.
function _tri_two_levels(T, uplo)
    L = tril(ones(T, 8, 8))
    L[5:8, 1:4] .= T.(1e5 .* reshape(range(-1, 1; length=16), 4, 4))
    L[3:4, 1:2] .= T.(3e5 .* [1 -0.7; 0.3 -0.55])
    return uplo == 'L' ? L : copy(transpose(L))
end

# The off-diagonal block of the stored triangle with rows/columns r1, r2 ('L': A[r2, r1]; 'U': A[r1, r2]).
_tri_block(R, uplo, r1, r2) = uplo == 'L' ? R[r2, r1] : R[r1, r2]

# A scaled block reads back as the stored value times its scale, rounded once to T.
_tri_unscaled(B, s, T) = T.(Float64.(B) .* Float64(s))

cpu_wanted() && @testset "TriMixedPrec [CPU]" begin
    @testset "$T, uplo=$uplo, n=$n, precisions=$P" for T in test_types((Float32, Float64)), uplo in test_flags(:uplo, ('L', 'U')),
            n in test_values(:n, (1, 2, 7, 8, 13)), P in test_precisions((DataType[Float32, T], DataType[Float16, Float32, T],
                                      DataType[Float16, Float16, Float32, T]); valid = P -> P[end] === T || "this check keeps the input type, so the list must end with $T")
        A = mxp_tri(uplo, mxp_rand(T, n, n))
        M = TriMixedPrec(A, uplo; precisions=P)
        @test size(M) == (n, n)
        R = reconstruct_matrix(M)
        @test eltype(R) === T
        @test mxp_eltype_map(M) == mxp_expected_type_map(n, P)
        @test mxp_storage_ok(R, A, mxp_expected_type_map(n, P))
        @test all(M[i, j] == R[i, j] for i in 1:n, j in 1:n)
    end

    @testset "one precision: a single leaf, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        A = mxp_tri(uplo, mxp_rand(Float64, 8, 8))
        M = TriMixedPrec(A, uplo; precisions=DataType[Float64])
        @test M.Base !== nothing && M.OffDiag === nothing
        @test reconstruct_matrix(M) == A
    end

    # A leaf past floatmax of T_Base is kept scaled: Inf in the stored triangle, zero in the other.
    @testset "a leaf past floatmax of its type is stored with a scale" begin
        uplo = 'L'
        A = mxp_tri(uplo, fill(1.0e39, 4, 4)) + 1.0e40I
        M = TriMixedPrec(A, uplo; precisions=DataType[Float32])
        @test M.Base_scale != 1
        @test Float64.(M.Base) .* M.Base_scale ≈ A rtol=2mxp_u(Float32)
        R = reconstruct_matrix(M)
        @test all(isinf(R[i, j]) for i in 1:4, j in 1:4 if (uplo == 'L' ? i >= j : i <= j))
        @test all(iszero(R[i, j]) for i in 1:4, j in 1:4 if (uplo == 'L' ? i < j : i > j))
        @test isinf(M[1, 1])   # getindex applies the leaf's scale too
    end

    # A NaN in the unread triangle, the other off-diagonal block and inside a leaf is never read.
    @testset "the other triangle is not read, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        A = mxp_tri(uplo, mxp_rand(Float64, 8, 8))
        G = copy(A)
        uplo == 'L' ? (G[1, 8] = NaN; G[1, 2] = NaN) : (G[8, 1] = NaN; G[2, 1] = NaN)
        M = TriMixedPrec(G, uplo; precisions=DataType[Float32, Float64])
        @test mxp_storage_ok(reconstruct_matrix(M), A, mxp_expected_type_map(8, DataType[Float32, Float64]))
    end

    # [Float64, Float64]: every block has the input's type, so a block that aliased A would show.
    @testset "every block is a copy of A, uplo=$uplo, precisions=$P" for uplo in test_flags(:uplo, ('L', 'U')),
            P in test_precisions((DataType[Float64], DataType[Float32, Float64], DataType[Float64, Float64]))
        A = mxp_tri(uplo, mxp_rand(Float64, 8, 8))
        M = TriMixedPrec(A, uplo; precisions=P)
        R = reconstruct_matrix(M)
        A .= 0
        @test reconstruct_matrix(M) == R
    end

    # The input is left as it is: the other triangle is dropped from copies only.
    @testset "only the uplo triangle of a full input is kept, uplo=$uplo, precisions=$P" for uplo in test_flags(:uplo, ('L', 'U')),
            P in test_precisions((DataType[Float64], DataType[Float32, Float64]))
        A = mxp_rand(Float64, 8, 8)
        A0 = copy(A)
        M = TriMixedPrec(A, uplo; precisions=P)
        @test A == A0
        @test mxp_storage_ok(reconstruct_matrix(M), mxp_tri(uplo, A), mxp_expected_type_map(8, P))
    end

    @testset "converts from SymmMixedPrec without copying, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        n = 13
        X = mxp_rand(Float64, n, n)
        S = SymmMixedPrec(X + X', uplo; precisions=DataType[Float16, Float32, Float64])
        M = TriMixedPrec(S)
        @test size(M) == size(S) && M.uplo == uplo
        @test M.OffDiag === S.OffDiag && M.A11.OffDiag === S.A11.OffDiag
        @test all(M[i, j] == S[i, j] for i in 1:n, j in 1:n if (uplo == 'L' ? i >= j : i <= j))
        @test all(iszero(M[i, j]) for i in 1:n, j in 1:n if (uplo == 'L' ? i < j : i > j))
    end

    @testset "converting from SymmMixedPrec keeps the scales, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        A = ones(4, 4)
        A[3:4, 1:2] .= 1.0e5
        A[1:2, 3:4] .= 1.0e5
        S = SymmMixedPrec(A, uplo; precisions=DataType[Float16, Float64])
        M = TriMixedPrec(S)
        @test M.OffDiag_scale == S.OffDiag_scale != 1
        @test mxp_storage_ok(reconstruct_matrix(M), mxp_tri(uplo, A), mxp_expected_type_map(4, DataType[Float16, Float64]))
        L = SymmMixedPrec(fill(1.0e39, 4, 4) + 1.0e40I, uplo; precisions=DataType[Float32])
        ML = TriMixedPrec(L)
        @test ML.Base === L.Base && ML.Base_scale == L.Base_scale != 1
    end

    # Two levels with different scales, each read back exactly; the other side stays zero.
    @testset "off-diagonal blocks of two levels with different scales, $T leaf, uplo=$uplo" for T in test_types((Float32,)),
            uplo in test_flags(:uplo, ('L', 'U'))
        A = _tri_two_levels(T, uplo)
        P = DataType[Float16, Float16, T]
        M = TriMixedPrec(A, uplo; precisions=P)
        @test M.OffDiag_scale != 1 && M.A11.OffDiag_scale != 1 && M.OffDiag_scale != M.A11.OffDiag_scale
        R = reconstruct_matrix(M)
        @test _tri_block(R, uplo, 1:4, 5:8) == _tri_unscaled(M.OffDiag, M.OffDiag_scale, T)
        @test _tri_block(R, uplo, 1:2, 3:4) == _tri_unscaled(M.A11.OffDiag, M.A11.OffDiag_scale, T)
        @test iszero(_tri_block(R, uplo, 5:8, 1:4)) && iszero(_tri_block(R, uplo, 3:4, 1:2))
        @test mxp_storage_ok(R, A, mxp_expected_type_map(8, P))
        @test all(M[i, j] == R[i, j] for i in 1:8, j in 1:8)
    end

    # Float16 input: stored exactly (Float16 and Float32 hold it).
    @testset "Float16 input, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        P = DataType[Float16, Float32]
        A = Float16.(mxp_tri(uplo, mxp_rand(Float32, 13, 13)))
        M = TriMixedPrec(A, uplo; precisions=P)
        R = reconstruct_matrix(M)
        @test eltype(R) === Float32
        @test mxp_eltype_map(M) == mxp_expected_type_map(13, P)
        @test mxp_storage_ok(R, A, mxp_expected_type_map(13, P))
        @test R == Float32.(A)
    end

    # A view as input: the same container as from a copy of the view.
    @testset "a view as input, uplo=$uplo, precisions=$P" for uplo in test_flags(:uplo, ('L', 'U')),
            P in test_precisions((DataType[Float16, Float32, Float64],))
        V = view(mxp_rand(Float64, 16, 16), 2:14, 3:15)
        M = TriMixedPrec(V, uplo; precisions=P)
        R = reconstruct_matrix(M)
        @test R == reconstruct_matrix(TriMixedPrec(copy(V), uplo; precisions=P))
        @test mxp_eltype_map(M) == mxp_expected_type_map(13, P)
        @test mxp_storage_ok(R, mxp_tri(uplo, copy(V)), mxp_expected_type_map(13, P))
    end

    @testset "arguments are checked" begin
        @test_throws ArgumentError TriMixedPrec(rand(4, 4), 'X'; precisions=DataType[Float64])
    end

    @testset "uplo in either case, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        A = rand(8, 8); A = A + A'
        a, b = TriMixedPrec(A, uplo; precisions=DataType[Float32, Float64]), TriMixedPrec(A, lowercase(uplo); precisions=DataType[Float32, Float64])
        @test b.uplo == uplo && reconstruct_matrix(b) == reconstruct_matrix(a)
    end

    @testset "out-of-bounds indexing throws" begin
        @test_throws BoundsError TriMixedPrec(rand(4, 4), 'L'; precisions=DataType[Float64])[1, 0]
    end
end

# On each GPU backend: built, stored and read back on the device.
@testset "TriMixedPrec [$name]" for (name, AT, _) in filter(b -> b[1] != "CPU", MXP_BACKENDS)
    f64 = supports_float64(AT)

    # Every input type and precision list, equal to the CPU result; Float64 cases need Float64 on the device.
    @testset "$T input, n=$n, precisions=$P, uplo=$uplo" for T in test_types((Float16, Float32, Float64)), n in test_values(:n, (5, 13)),
            P in test_precisions((DataType[Float32], DataType[Float16, Float32], DataType[Float16, Float32, Float64])), uplo in test_flags(:uplo, ('L', 'U'))
        f64 || (T !== Float64 && Float64 ∉ P) || continue
        A = mxp_tri(uplo, mxp_rand(T, n, n))
        M = TriMixedPrec(AT(A), uplo; precisions=P)
        R = reconstruct_matrix(M)
        @test R isa AT && eltype(R) === P[end]
        @test length(P) == 1 || n == 1 || M.OffDiag isa AT   # n = 1 is a single leaf
        length(P) == 1 && @test M.Base isa AT
        @test mxp_eltype_map(mxp_host(M)) == mxp_expected_type_map(n, P)
        @test Array(R) == reconstruct_matrix(TriMixedPrec(A, uplo; precisions=P))
    end

    # Converting a device SymmMixedPrec shares its device blocks and equals the CPU conversion.
    @testset "converts from SymmMixedPrec on the device, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        X = mxp_rand(Float32, 13, 13)
        S = SymmMixedPrec(AT(X + X'), uplo; precisions=DataType[Float16, Float16, Float32])
        M = TriMixedPrec(S)
        @test M.OffDiag === S.OffDiag && M.OffDiag isa AT
        @test M.A11.OffDiag === S.A11.OffDiag && M.A11.OffDiag isa AT
        @test Array(reconstruct_matrix(M)) == reconstruct_matrix(TriMixedPrec(mxp_host(S)))
    end

    # A view of a device array as input equals the CPU container of the copied view.
    @testset "a view of a device array as input, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        B = mxp_rand(Float32, 16, 16)
        P = DataType[Float16, Float32]
        R = reconstruct_matrix(TriMixedPrec(view(AT(B), 2:14, 3:15), uplo; precisions=P))
        @test R isa AT
        @test Array(R) == reconstruct_matrix(TriMixedPrec(B[2:14, 3:15], uplo; precisions=P))
    end

    # Two levels of scaled blocks built on the device equal the CPU container, scales too.
    @testset "scaled off-diagonal blocks on the device, $T leaf, uplo=$uplo" for T in backend_types(AT, (Float32,)),
            uplo in test_flags(:uplo, ('L', 'U'))
        A = _tri_two_levels(T, uplo)
        P = DataType[Float16, Float16, T]
        M, Mc = TriMixedPrec(AT(A), uplo; precisions=P), TriMixedPrec(A, uplo; precisions=P)
        @test M.OffDiag_scale == Mc.OffDiag_scale != 1 && M.A11.OffDiag_scale == Mc.A11.OffDiag_scale != 1
        @test Array(reconstruct_matrix(M)) == reconstruct_matrix(Mc)
    end
end

# On the device NaN in the unread triangle, also inside a leaf, is ignored (equal to the CPU container); one in the stored triangle is refused.
@testset "TriMixedPrec unread triangle on the device [$name], uplo=$uplo" for (name, AT, _) in filter(b -> b[1] != "CPU", MXP_BACKENDS), uplo in test_flags(:uplo, ('L', 'U'))
    P = DataType[Float16, Float32]
    G = mxp_tri(uplo, mxp_rand(Float32, 8, 8))
    uplo == 'L' ? (G[1, 8] = NaN32; G[1, 2] = NaN32) : (G[8, 1] = NaN32; G[2, 1] = NaN32)
    @test Array(reconstruct_matrix(TriMixedPrec(AT(G), uplo; precisions=P))) == reconstruct_matrix(TriMixedPrec(G, uplo; precisions=P))
    for bad in (NaN32, Inf32)
        H = mxp_tri(uplo, mxp_rand(Float32, 8, 8))
        uplo == 'L' ? (H[8, 1] = bad) : (H[1, 8] = bad)
        @test_throws ArgumentError TriMixedPrec(AT(H), uplo; precisions=P)
    end
end

# The blocks are copies of the device input: overwriting the input leaves the container as it was.
@testset "TriMixedPrec copies the device input [$name], uplo=$uplo" for (name, AT, _) in filter(b -> b[1] != "CPU", MXP_BACKENDS), uplo in test_flags(:uplo, ('L', 'U'))
    A = mxp_rand(Float32, 13, 13)
    Ad = AT(A)
    M = TriMixedPrec(Ad, uplo; precisions=DataType[Float16, Float32])
    @test Array(Ad) == A   # the input is left as it is
    R = Array(reconstruct_matrix(M))
    fill!(Ad, 0)
    @test Array(reconstruct_matrix(M)) == R
end

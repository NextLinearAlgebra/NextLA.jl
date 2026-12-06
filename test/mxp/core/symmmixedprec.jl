# SymmMixedPrec (src/mxp/core/symmmixedprec.jl). Helpers: test/setup/mxp.jl.

test_params(n = "order of A")   # the number options it takes (--params)

# A symmetric test matrix with entries of both signs.
_symm_rand(T, n) = (X = mxp_rand(T, n, n); X + X')

# A symmetric matrix with distinct signed values past floatmax(Float16): one scale at the top level, another inside A11.
function _symm_two_levels(T)
    A = ones(T, 8, 8)
    A[5:8, 1:4] .= T.(1e5 .* reshape(range(-1, 1; length=16), 4, 4))
    A[3:4, 1:2] .= T.(3e5 .* [1 -0.7; 0.3 -0.55])
    A[1:4, 5:8] .= transpose(A[5:8, 1:4])
    A[1:2, 3:4] .= transpose(A[3:4, 1:2])
    return A
end

# The lower off-diagonal block as read back: the stored block (transposed for 'U') times its scale, rounded once to T.
_symm_unscaled(B, s, T, uplo) = T.(Float64.(uplo == 'L' ? B : transpose(B)) .* Float64(s))

cpu_wanted() && @testset "SymmMixedPrec [CPU]" begin
    @testset "$T, uplo=$uplo, n=$n, precisions=$P" for T in test_types((Float32, Float64)), uplo in test_flags(:uplo, ('L', 'U')),
            n in test_values(:n, (1, 2, 7, 8, 13)), P in test_precisions((DataType[Float32, T], DataType[Float16, Float32, T],
                                      DataType[Float16, Float16, Float32, T]); valid = P -> P[end] === T || "this check keeps the input type, so the list must end with $T")
        A = _symm_rand(T, n)
        M = SymmMixedPrec(A, uplo; precisions=P)
        @test size(M) == (n, n)
        R = reconstruct_matrix(M)
        @test eltype(R) === T
        @test R == transpose(R)
        @test mxp_eltype_map(M) == mxp_expected_type_map(n, P)
        @test mxp_storage_ok(R, A, mxp_expected_type_map(n, P))
        @test all(M[i, j] == R[i, j] for i in 1:n, j in 1:n)
    end

    @testset "one precision: a single leaf, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        A = _symm_rand(Float64, 8)
        M = SymmMixedPrec(A, uplo; precisions=DataType[Float64])
        @test M.Base !== nothing && M.OffDiag === nothing
        @test reconstruct_matrix(M) == A
        @test transpose(M) === M
    end

    # A leaf past floatmax(T_Base) is kept scaled; it reads back as Inf.
    @testset "a leaf past floatmax of its type is stored with a scale" begin
        uplo = 'U'
        A = fill(1.0e39, 4, 4) + 1.0e40I
        M = SymmMixedPrec(A, uplo; precisions=DataType[Float32])
        @test M.Base_scale != 1
        @test Float64.(M.Base) .* M.Base_scale ≈ (uplo == 'L' ? tril(A) : triu(A)) rtol=2mxp_u(Float32)
        @test all(isinf, reconstruct_matrix(M))
        @test isinf(M[1, 1])   # getindex applies the leaf's scale too
    end

    # Two levels with different scales, each read back exactly.
    @testset "off-diagonal blocks of two levels with different scales, $T leaf, uplo=$uplo" for T in test_types((Float32,)),
            uplo in test_flags(:uplo, ('L', 'U'))
        A = _symm_two_levels(T)
        M = SymmMixedPrec(A, uplo; precisions=DataType[Float16, Float16, T])
        @test M.OffDiag_scale != 1 && M.A11.OffDiag_scale != 1 && M.OffDiag_scale != M.A11.OffDiag_scale
        R = reconstruct_matrix(M)
        @test R[5:8, 1:4] == _symm_unscaled(M.OffDiag, M.OffDiag_scale, T, uplo)
        @test R[3:4, 1:2] == _symm_unscaled(M.A11.OffDiag, M.A11.OffDiag_scale, T, uplo)
        @test R == transpose(R)
        @test all(abs.(R .- A) .<= 2mxp_u(Float16) .* abs.(A))
        @test all(M[i, j] == R[i, j] for i in 1:8, j in 1:8)
    end

    # Float16 input: stored exactly (Float16 and Float32 hold it).
    @testset "Float16 input, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        P = DataType[Float16, Float32]
        A = Float16.(_symm_rand(Float32, 13))
        M = SymmMixedPrec(A, uplo; precisions=P)
        R = reconstruct_matrix(M)
        @test eltype(R) === Float32
        @test mxp_eltype_map(M) == mxp_expected_type_map(13, P)
        @test mxp_storage_ok(R, A, mxp_expected_type_map(13, P))
        @test R == Float32.(A)
    end

    @testset "arguments are checked" begin
        @test_throws ArgumentError SymmMixedPrec(rand(4, 4), 'X'; precisions=DataType[Float64])
    end

    @testset "uplo in either case, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        A = rand(8, 8); A = A + A'
        a, b = SymmMixedPrec(A, uplo; precisions=DataType[Float32, Float64]), SymmMixedPrec(A, lowercase(uplo); precisions=DataType[Float32, Float64])
        @test b.uplo == uplo && reconstruct_matrix(b) == reconstruct_matrix(a)
    end

    @testset "out-of-bounds indexing throws" begin
        @test_throws BoundsError SymmMixedPrec(rand(4, 4), 'L'; precisions=DataType[Float64])[5, 1]
    end
end

# On each GPU backend: built, stored and read back on the device.
@testset "SymmMixedPrec [$name]" for (name, AT, _) in filter(b -> b[1] != "CPU", MXP_BACKENDS)
    f64 = supports_float64(AT)

    # Every input type and precision list, equal to the CPU result; Float64 cases need Float64 on the device.
    @testset "$T input, n=$n, precisions=$P, uplo=$uplo" for T in test_types((Float16, Float32, Float64)), n in test_values(:n, (1, 2, 5, 13)),
            P in test_precisions((DataType[Float32], DataType[Float16, Float32], DataType[Float16, Float32, Float64])), uplo in test_flags(:uplo, ('L', 'U'))
        f64 || (T !== Float64 && Float64 ∉ P) || continue
        n <= 2 && T !== Float32 && continue   # the smallest sizes in one type
        A = _symm_rand(T, n)
        M = SymmMixedPrec(AT(A), uplo; precisions=P)
        R = reconstruct_matrix(M)
        @test R isa AT && eltype(R) === P[end]
        @test length(P) == 1 || n == 1 || M.OffDiag isa AT   # n = 1 is a single leaf
        length(P) == 1 && @test M.Base isa AT
        @test mxp_eltype_map(mxp_host(M)) == mxp_expected_type_map(n, P)
        @test Array(R) == reconstruct_matrix(SymmMixedPrec(A, uplo; precisions=P))
    end

    # Scaled off-diagonal blocks of two levels built on the device equal the CPU container, scales too.
    @testset "scaled off-diagonal blocks on the device, $T leaf, uplo=$uplo" for T in backend_types(AT, (Float32,)),
            uplo in test_flags(:uplo, ('L', 'U'))
        A = _symm_two_levels(T)
        P = DataType[Float16, Float16, T]
        M, Mc = SymmMixedPrec(AT(A), uplo; precisions=P), SymmMixedPrec(A, uplo; precisions=P)
        @test M.OffDiag_scale == Mc.OffDiag_scale != 1 && M.A11.OffDiag_scale == Mc.A11.OffDiag_scale != 1
        @test Array(reconstruct_matrix(M)) == reconstruct_matrix(Mc)
    end

    @testset "NaN and Inf are refused on the device" begin
        @test_throws ArgumentError SymmMixedPrec(AT(Float32[1 NaN; NaN 1]), 'L'; precisions=DataType[Float32])
        @test_throws ArgumentError SymmMixedPrec(AT(Float32[1 Inf; Inf 1]), 'L'; precisions=DataType[Float32])
    end
end

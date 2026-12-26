# FullMixedPrec (src/mxp/core/fullmixedprec.jl). Helpers: test/setup/mxp.jl.

test_params(n = "order of A")   # the number options it takes (--params)

_full_valid(n) = n >= 1 || "FullMixedPrec needs n >= 1"

# Distinct signed values past floatmax(Float16): one scale at the top level, another inside A11.
function _full_two_levels(T)
    A = ones(T, 8, 8)
    A[5:8, 1:4] .= T.(1e5 .* reshape(range(-1, 1; length=16), 4, 4))
    A[1:4, 5:8] .= T.(2e5 .* reshape(range(1, -0.5; length=16), 4, 4))
    A[3:4, 1:2] .= T.(3e5 .* [1 -0.7; 0.3 -0.55])
    A[1:2, 3:4] .= T.(3e5 .* [-1 0.6; 0.25 0.8])
    return A
end

# A scaled block reads back as the stored value times its scale, rounded once to the leaf type.
_full_unscaled(B, s, T) = T.(Float64.(B) .* Float64(s))

cpu_wanted() && @testset "FullMixedPrec [CPU]" begin
    @testset "$T, n=$n" for T in test_types((Float32, Float64)), n in test_values(:n, (1, 2, 5, 8, 13); valid=_full_valid)
        A = mxp_rand(T, n, n)

        @testset "one precision round-trips exactly" begin
            M = FullMixedPrec(A; precisions=DataType[T])
            @test size(M) == (n, n)
            @test reconstruct_matrix(M) == A
        end

        # Float64 input also with a Float32 leaf, narrower than the input.
        @testset "precisions=$P" for P in test_precisions((DataType[Float32, T], DataType[Float16, Float32, T],
                                           DataType[Float16, Float16, Float32, T],
                                           (T === Float64 ? (DataType[Float16, Float32],) : ())...))
            M = FullMixedPrec(A; precisions=P)
            R = reconstruct_matrix(M)
            E = mxp_expected_type_map(n, P)
            @test eltype(R) === P[end]
            @test mxp_eltype_map(M) == E
            @test mxp_storage_ok(R, A, E)
            @test all(M[i, j] == R[i, j] for i in 1:n, j in 1:n)
            @test M[1, 1] isa P[end]
        end
    end

    # Float16 input: stored exactly (every block type holds it).
    @testset "$T input, n=$n, precisions=$P" for T in test_types((Float16,)), n in test_values(:n, (1, 2, 5, 13); valid=_full_valid),
            P in test_precisions((DataType[Float32], DataType[Float16, Float32], DataType[Float16, Float32, Float64]))
        A = T.(mxp_rand(Float32, n, n))
        M = FullMixedPrec(A; precisions=P)
        R = reconstruct_matrix(M)
        @test eltype(R) === P[end]
        @test mxp_eltype_map(M) == mxp_expected_type_map(n, P)
        @test R == P[end].(A)
        @test all(M[i, j] == R[i, j] for i in 1:n, j in 1:n)
    end

    # A view as input gives the same container as its copy.
    @testset "a view as input, n=$n, precisions=$P" for n in test_values(:n, (13,); valid=_full_valid),
            P in test_precisions((DataType[Float16, Float32, Float64],))
        B = mxp_rand(Float64, n + 3, n + 3)
        V = view(B, 2:n+1, 3:n+2)
        M = FullMixedPrec(V; precisions=P)
        R = reconstruct_matrix(M)
        @test R == reconstruct_matrix(FullMixedPrec(copy(V); precisions=P))
        @test mxp_storage_ok(R, copy(V), mxp_expected_type_map(n, P))
    end

    # Scaled off-diagonal blocks of two levels, each read back exactly through its own scale, element by element.
    @testset "scaled off-diagonal blocks of two levels, $T leaf" for T in test_types((Float32,))
        A = _full_two_levels(T)
        M = FullMixedPrec(A; precisions=DataType[Float16, Float16, T])
        @test M.A21_scale != 1 && M.A12_scale != 1 && M.A11.A21_scale != 1
        @test M.A21_scale != M.A12_scale && M.A21_scale != M.A11.A21_scale
        R = reconstruct_matrix(M)
        @test R[5:8, 1:4] == _full_unscaled(M.A21, M.A21_scale, T)
        @test R[1:4, 5:8] == _full_unscaled(M.A12, M.A12_scale, T)
        @test R[3:4, 1:2] == _full_unscaled(M.A11.A21, M.A11.A21_scale, T)
        @test R[1:2, 3:4] == _full_unscaled(M.A11.A12, M.A11.A12_scale, T)
        @test all(abs.(R .- A) .<= 2mxp_u(Float16) .* abs.(A))
        @test all(M[i, j] == R[i, j] for i in 1:8, j in 1:8)
    end

    # A leaf past floatmax(T_Base) is kept scaled; it reads back as Inf.
    @testset "a leaf past floatmax of its type is stored with a scale" begin
        A = fill(1.0e39, 4, 4) + 1.0e40I
        M = FullMixedPrec(A; precisions=DataType[Float32])
        @test M.Base_scale != 1
        @test Float64.(M.Base) .* M.Base_scale ≈ A rtol=2mxp_u(Float32)
        @test all(isinf, reconstruct_matrix(M))
        @test isinf(M[1, 1])   # getindex applies the leaf's scale too
    end

    @testset "out-of-bounds indexing throws" begin
        M = FullMixedPrec(rand(8, 8); precisions=DataType[Float32, Float64])
        @test_throws BoundsError M[0, 1]
        @test_throws BoundsError M[1, 9]
    end
end

# On each GPU backend: built, stored and read back on the device.
@testset "FullMixedPrec [$name]" for (name, AT, _) in filter(b -> b[1] != "CPU", MXP_BACKENDS)
    f64 = supports_float64(AT)

    # Every input type and precision list, equal to the CPU result; Float64 cases need Float64 on the device.
    @testset "$T input, n=$n, precisions=$P" for T in test_types((Float16, Float32, Float64)), n in test_values(:n, (5, 13); valid=_full_valid),
            P in test_precisions((DataType[Float32], DataType[Float16, Float32], DataType[Float16, Float16, Float32],
                                  DataType[Float16, Float32, Float64]))
        f64 || (T !== Float64 && Float64 ∉ P) || continue
        A = mxp_rand(T, n, n)
        M = FullMixedPrec(AT(A); precisions=P)
        R = reconstruct_matrix(M)
        @test R isa AT
        @test eltype(R) === P[end]
        @test length(P) == 1 || n == 1 || (M.A21 isa AT && M.A12 isa AT)   # n = 1 is a single leaf
        @test mxp_eltype_map(mxp_host(M)) == mxp_expected_type_map(n, P)
        @test mxp_storage_ok(Array(R), A, mxp_expected_type_map(n, P))
        @test Array(R) == reconstruct_matrix(FullMixedPrec(A; precisions=P))
    end

    # Scaled off-diagonal blocks of two levels built on the device equal the CPU container, scales too.
    @testset "scaled off-diagonal blocks of two levels, $T leaf" for T in backend_types(AT, (Float32,))
        A = _full_two_levels(T)
        P = DataType[Float16, Float16, T]
        M, Mc = FullMixedPrec(AT(A); precisions=P), FullMixedPrec(A; precisions=P)
        @test M.A21_scale == Mc.A21_scale != 1 && M.A12_scale == Mc.A12_scale && M.A11.A21_scale == Mc.A11.A21_scale
        @test Array(reconstruct_matrix(M)) == reconstruct_matrix(Mc)
    end

    @testset "a view of a device array as input" begin
        B = mxp_rand(Float32, 16, 16)
        P = DataType[Float16, Float32]
        R = reconstruct_matrix(FullMixedPrec(view(AT(B), 2:14, 3:15); precisions=P))
        @test R isa AT
        @test Array(R) == reconstruct_matrix(FullMixedPrec(B[2:14, 3:15]; precisions=P))
    end

    f64 && @testset "NaN and Inf are refused on the device" begin
        @test_throws ArgumentError FullMixedPrec(AT([1.0 NaN; 0.0 1.0]); precisions=DataType[Float64])
        @test_throws ArgumentError FullMixedPrec(AT([1.0 Inf; 0.0 1.0]); precisions=DataType[Float64])
    end
end

# The blocks are copies of the input: overwriting the input leaves the container as it was.
@testset "FullMixedPrec copies the input [$name]" for (name, AT, _) in MXP_BACKENDS
    Ad = mxp_on(AT, mxp_rand(Float32, 13, 13))
    M = FullMixedPrec(Ad; precisions=DataType[Float16, Float32])
    R = Array(reconstruct_matrix(M))
    fill!(Ad, 0)
    @test Array(reconstruct_matrix(M)) == R
end


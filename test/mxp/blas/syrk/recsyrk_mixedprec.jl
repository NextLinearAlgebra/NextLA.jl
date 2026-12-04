# recsyrk! over a SymmMixedPrec container (src/mxp/blas/syrk/recsyrk_mixedprec.jl), against Float64 BLAS.

test_params(n = "order of C", k = "columns of A")   # the number options it takes (--params)

const MXP_SYRK_PRECISIONS = (DataType[Float32], DataType[Float32, Float32], DataType[Float16, Float32],
                             DataType[Float64, Float64], DataType[Float16, Float32, Float64],
                             DataType[Float16, Float16, Float32, Float64])

_mxp_syrk_err(C, ref, uplo) = mxp_relerr(mxp_tri(uplo, Float64.(Array(reconstruct_matrix(C)))), mxp_tri(uplo, ref))

# Whether each element of C sits in a leaf block.
_mxp_leaf_mask!(M, C, o) = C.Base !== nothing ? (M[o .+ (1:size(C, 1)), o .+ (1:size(C, 1))] .= true; M) :
                           (_mxp_leaf_mask!(M, C.A11, o); _mxp_leaf_mask!(M, C.A22, o + size(C.A11, 1)))

# Per element (Higham 2002, §3.5): rounding in each block's storage type plus a k-term product in its compute type.
function _mxp_syrk_ok(C, alpha, A, beta, C0)
    E, leaf = mxp_eltype_map(C), _mxp_leaf_mask!(falses(size(C)), C, 0)
    Ad, C0d, a, b = Float64.(A), Float64.(C0), Float64(alpha), Float64(beta)
    G = abs(a) .* (abs.(Ad) * transpose(abs.(Ad)))
    ref = a .* (Ad * transpose(Ad)) .+ b .* C0d
    # Float16 blocks, and Float64 leaves updated by Float16 or Float32 A, sum in Float32
    narrow = eltype(A) in (Float16, Float32)
    uc = map((T, l) -> mxp_u(T == Float16 || (T == Float64 && l && narrow) ? Float32 : T), E, leaf)
    bound = MXP_LAMBDA .* (mxp_u.(E) .* (G .+ abs(b) .* abs.(C0d)) .+ (size(A, 2) + 1) .* uc .* G)
    return all(abs.(Float64.(Array(reconstruct_matrix(C))) .- ref) .<= bound)
end

# Whether the other triangle of every leaf is still zero (a host container).
_mxp_syrk_leaves(C) = C.Base !== nothing ? [C.Base] : [_mxp_syrk_leaves(C.A11); _mxp_syrk_leaves(C.A22)]
_mxp_syrk_other_zero(C) = all(L -> all(iszero, C.uplo == 'L' ? triu(L, 1) : tril(L, -1)), _mxp_syrk_leaves(C))

# The main cases, on the CPU (AT = Array) and on each GPU, read through a host copy of the container.
function _mxp_syrk_main(AT, ns)
    @testset "$S input, precisions=$P, uplo=$uplo, n=$n, k=$k, alpha=$alpha, beta=$beta" for P in test_precisions(MXP_SYRK_PRECISIONS),
            S in backend_types(AT, (Float16, Float32, Float64)), uplo in test_flags(:uplo, ('L', 'U')), n in test_values(:n, ns),
            k in test_values(:k, (1, 16)), (alpha, beta) in ((1.5, 0.5), (-0.7, -2.0))
        supports_float64(AT) || Float64 ∉ P || continue
        n == 300 && P != DataType[Float32] && continue   # only a single leaf recurses inside the leaf at 300
        A, C0 = mxp_rand(S, n, k), mxp_spd(S, n)
        C = SymmMixedPrec(mxp_on(AT, copy(C0)), uplo; precisions=P)
        @test recsyrk!(S(alpha), mxp_on(AT, A), S(beta), C) === C
        H = mxp_host(C)
        @test _mxp_syrk_ok(H, S(alpha), A, S(beta), C0)
        @test _mxp_syrk_other_zero(H)
    end
end

# Cases run on the CPU and on each GPU backend, read through a host copy of the container.
function _mxp_syrk_more(AT, name)
    TC = supports_float64(AT) ? Float64 : Float32

    # Big sizes and multiples with k = n; at 300 a single leaf recurses inside the leaf.
    @testset "n = k = $n, precisions=$P, uplo=$uplo" for (n, P) in test_cases((:n, nothing), ((300, DataType[Float32]),
            (600, DataType[Float16, Float16, Float32]), (1200, DataType[Float16, Float16, Float32]), (2400, DataType[Float16, Float16, Float32]),
            (600, DataType[Float16, Float32, Float64]), (1200, DataType[Float16, Float32, Float64]), (2400, DataType[Float16, Float32, Float64]))),
            uplo in test_flags(:uplo, ('L', 'U'))
        supports_float64(AT) || Float64 ∉ P || continue
        A, C0 = mxp_rand(Float32, n, n), mxp_spd(Float32, n)
        C = SymmMixedPrec(mxp_on(AT, copy(C0)), uplo; precisions=P)
        recsyrk!(1.5f0, mxp_on(AT, A), 0.5f0, C)
        ref = 1.5 .* Float64.(A) * transpose(Float64.(A)) .+ 0.5 .* Float64.(C0)
        @test _mxp_syrk_err(mxp_host(C), ref, uplo) <= mxp_tol(mxp_narrowest(P), n + 1)
    end

    @testset "beta = 0 overwrites the stored triangle, k = 0 leaves beta C, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        n, k = 45, 8
        P = DataType[Float16, Float32, supports_float64(AT) ? Float64 : Float32]
        T = P[end]
        A, C0 = mxp_rand(T, n, k), mxp_spd(T, n)
        C = SymmMixedPrec(mxp_on(AT, copy(C0)), uplo; precisions=P)
        recsyrk!(one(T), mxp_on(AT, A), zero(T), C)
        @test _mxp_syrk_err(mxp_host(C), Float64.(A) * transpose(Float64.(A)), uplo) <= mxp_tol(Float16, k + 1)
        C = SymmMixedPrec(mxp_on(AT, copy(C0)), uplo; precisions=P)
        recsyrk!(one(T), mxp_on(AT, zeros(T, n, 0)), T(0.5), C)
        @test _mxp_syrk_err(mxp_host(C), 0.5 .* Float64.(C0), uplo) <= mxp_tol(Float16, 1)
    end

    # Float32 sums into a Float64 leaf: beta = 0 does not read the leaf, as BLAS syrk (a NaN there stays out).
    supports_float64(AT) && @testset "beta = 0 does not read a Float64 leaf, $TA A, uplo=$uplo" for TA in backend_types(AT, (Float16, Float32)),
            uplo in test_flags(:uplo, ('L', 'U'))
        n, k = 45, 8
        C = SymmMixedPrec(mxp_on(AT, mxp_spd(Float64, n)), uplo; precisions=DataType[Float16, Float32, Float64])
        foreach(L -> copyto!(L, (uplo == 'L' ? tril : triu)(fill(NaN, size(L)))), _mxp_syrk_leaves(C))
        A = TA.(mxp_rand(Float64, n, k))
        recsyrk!(1.0, mxp_on(AT, A), 0.0, C)
        @test _mxp_syrk_err(mxp_host(C), Float64.(A) * transpose(Float64.(A)), uplo) <= mxp_tol(Float16, k + 1)
    end

    # Float16 and Float32 A into Float16 blocks at two levels.
    @testset "A $TA into Float16 blocks, uplo=$uplo" for TA in backend_types(AT, (Float16, Float32)), uplo in test_flags(:uplo, ('L', 'U'))
        n, k = 45, 8
        A, C0 = TA.(mxp_rand(Float64, n, k)), mxp_spd(TC, n)
        P = DataType[Float16, Float16, Float32]
        C = SymmMixedPrec(mxp_on(AT, copy(C0)), uplo; precisions=P)
        recsyrk!(one(TC), mxp_on(AT, A), one(TC), C)
        ref = Float64.(A) * transpose(Float64.(A)) + C0
        @test _mxp_syrk_err(mxp_host(C), ref, uplo) <= mxp_tol(mxp_narrowest(vcat(P, TA)), k + 1)
    end

    # An update of a Float32 leaf keeps only the stored triangle: Float16 A takes the GEMM copy, Float32 A syrk!.
    @testset "a leaf's other triangle stays zero after an update with $TA A, uplo=$uplo" for TA in backend_types(AT, (Float16, Float32)),
            uplo in test_flags(:uplo, ('L', 'U'))
        C = SymmMixedPrec(mxp_on(AT, mxp_spd(TC, 8)), uplo; precisions=DataType[Float32])
        A = mxp_on(AT, TA.(mxp_rand(Float64, 8, 3)))
        recsyrk!(one(TC), A, one(TC), C)
        L = Array(C.Base)
        @test all(iszero, uplo == 'L' ? triu(L, 1) : tril(L, -1))
    end

    # alpha = -1e5 makes the update as large as the 1e5 block, so a missing alpha / scale shows.
    @testset "a scaled block takes alpha divided by its scale, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        n = 8
        C0 = ones(TC, n, n)
        C0[5:8, 1:4] .= 1.0e5
        C0[1:4, 5:8] .= 1.0e5
        C = SymmMixedPrec(mxp_on(AT, copy(C0)), uplo; precisions=DataType[Float16, TC])
        @test C.OffDiag_scale != 1
        A = mxp_rand(TC, n, 4)
        recsyrk!(TC(-1e5), mxp_on(AT, A), one(TC), C)
        @test _mxp_syrk_err(mxp_host(C), -1e5 * Float64.(A) * transpose(Float64.(A)) + Float64.(C0), uplo) <= mxp_tol(Float16, 5)
    end

    # Off-diagonal blocks at levels 1 (2e5, scale 3.05) and 2 (1e5, scale 1.53), each with its own alpha / scale.
    @testset "two scaled levels take alpha divided by their own scales, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        C0 = ones(TC, 16, 16)
        C0[9:16, 1:8] .= 2.0e5
        C0[1:8, 9:16] .= 2.0e5
        C0[13:16, 9:12] .= 1.0e5
        C0[9:12, 13:16] .= 1.0e5
        C = SymmMixedPrec(mxp_on(AT, copy(C0)), uplo; precisions=DataType[Float16, Float16, TC])
        @test C.OffDiag_scale != 1
        @test C.A22.OffDiag_scale != 1
        A = mxp_rand(TC, 16, 4)
        recsyrk!(TC(-1e5), mxp_on(AT, A), one(TC), C)
        @test _mxp_syrk_err(mxp_host(C), -1e5 * Float64.(A) * transpose(Float64.(A)) + Float64.(C0), uplo) <= mxp_tol(Float16, 5)
    end

    # A wider A takes the Float32 copy; an update past floatmax(Float16) raises the block's scale.
    @testset "an update that overflows a Float16 block raises its scale, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        C = SymmMixedPrec(mxp_on(AT, zeros(TC, 4, 4)), uplo; precisions=DataType[Float16, Float32])
        A = fill(TC(1000), 4, 2)
        recsyrk!(one(TC), mxp_on(AT, A), zero(TC), C)
        @test C.OffDiag_scale > 1
        @test _mxp_syrk_err(mxp_host(C), Float64.(A) * transpose(Float64.(A)), uplo) <= mxp_tol(Float16, 2)
    end

    # Float16 A takes the in-place update; an overflow there is undone and redone through the Float32 copy.
    @testset "Float16 A overflowing a Float16 block raises its scale, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        C = SymmMixedPrec(mxp_on(AT, zeros(TC, 4, 4)), uplo; precisions=DataType[Float16, Float32])
        A = fill(Float16(1000), 4, 2)
        recsyrk!(one(TC), mxp_on(AT, A), zero(TC), C)
        @test C.OffDiag_scale > 1
        @test _mxp_syrk_err(mxp_host(C), Float64.(A) * transpose(Float64.(A)), uplo) <= mxp_tol(Float16, 2)
    end

    # A leaf holding 1e39 has a scale (5.88); reconstruct_matrix overflows Float32 here, so the leaf is read directly.
    supports_float64(AT) && @testset "a scaled Float32 leaf takes alpha divided by its scale, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        C0 = fill(1e39, 4, 4) + 1e39 * I
        C = SymmMixedPrec(mxp_on(AT, C0), uplo; precisions=DataType[Float32])
        @test C.Base_scale != 1
        A = mxp_rand(Float64, 4, 3)
        recsyrk!(-1e37, mxp_on(AT, A), 1.0, C)
        H = mxp_host(C)
        @test mxp_relerr(mxp_tri(uplo, Float64.(H.Base) .* H.Base_scale), mxp_tri(uplo, -1e37 * A * transpose(A) + C0)) <= mxp_tol(Float32, 4)
        C = SymmMixedPrec(mxp_on(AT, C0), uplo; precisions=DataType[Float32])
        recsyrk!(1e38, mxp_on(AT, ones(4, 1)), 1.0, C)
        @test_broken all(isfinite, Array(C.Base))   # B10: the leaf's scale is not raised, so the update overflows to Inf
    end

    # BLAS does not read A when alpha = 0; CUBLAS gemmEx! and syrk! do, so 0 * Inf gives NaN there (B16, B23).
    @testset "alpha = 0 with Inf in A gives beta C, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        n, k = 45, 8
        C0 = mxp_spd(TC, n)
        C = SymmMixedPrec(mxp_on(AT, copy(C0)), uplo; precisions=DataType[Float16, Float32, TC])
        recsyrk!(zero(TC), mxp_on(AT, fill(TC(Inf), n, k)), TC(2), C)
        if name == "CUDA"
            @test_broken _mxp_syrk_err(mxp_host(C), 2 .* Float64.(C0), uplo) <= mxp_tol(Float16, 1)
        else
            @test _mxp_syrk_err(mxp_host(C), 2 .* Float64.(C0), uplo) <= mxp_tol(Float16, 1)
        end
    end

    @testset "alpha = 0 and beta = 1 leave C bit for bit, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        C = SymmMixedPrec(mxp_on(AT, mxp_spd(TC, 45)), uplo; precisions=DataType[Float16, Float32, TC])
        R0 = reconstruct_matrix(mxp_host(C))
        recsyrk!(zero(TC), mxp_on(AT, mxp_rand(TC, 45, 8)), one(TC), C)
        @test reconstruct_matrix(mxp_host(C)) == R0
    end

    # C[i, j] sums A[i, l] * A[j, l], so a NaN in row 40 of A reaches exactly row and column 40.
    @testset "a NaN in row 40 of A reaches only row and column 40, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        n = 45
        A = mxp_rand(Float32, n, 8)
        A[40, 2] = NaN
        C = SymmMixedPrec(mxp_on(AT, mxp_spd(Float32, n)), uplo; precisions=DataType[Float16, Float32])
        recsyrk!(1f0, mxp_on(AT, A), 1f0, C)
        @test isnan.(reconstruct_matrix(mxp_host(C))) == [i == 40 || j == 40 for i in 1:n, j in 1:n]
    end

    # The parallel path on device arrays: the two tasks share A and write disjoint blocks.
    @testset "parallel and sequential give the same result on $name, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        n = 64
        A, C0 = mxp_rand(Float32, n, 8), mxp_spd(Float32, n)
        P = DataType[Float16, Float16, Float32]
        seq = SymmMixedPrec(mxp_on(AT, copy(C0)), uplo; precisions=P)
        par = SymmMixedPrec(mxp_on(AT, copy(C0)), uplo; precisions=P)
        MixedPrecision._recsyrk_mixed!(1, mxp_on(AT, A), 1, seq; parallel=false)
        MixedPrecision._recsyrk_mixed!(1, mxp_on(AT, A), 1, par; parallel=true)
        @test reconstruct_matrix(mxp_host(seq)) == reconstruct_matrix(mxp_host(par))
    end

    # A Float16 block holding 1e42 has scale 1.5e37; the update needs one past floatmax(Float32).
    supports_float64(AT) && @testset "an update too large for a Float32 scale throws" begin
        C = SymmMixedPrec(mxp_on(AT, fill(1e42, 4, 4) + 1e42 * I), 'L'; precisions=DataType[Float16, Float64])
        @test_throws ArgumentError recsyrk!(1e44, mxp_on(AT, ones(4, 1)), 1.0, C)
    end

    # Pinned limits of the off-diagonal block scales.
    @testset "off-diagonal scale limits" begin
        # 1e40 passes floatmax(Float32) in the Float32 working copy and is stored as Inf with scale 1.
        C = SymmMixedPrec(mxp_on(AT, zeros(TC, 4, 4)), 'L'; precisions=DataType[Float16, TC])
        recsyrk!(one(TC), mxp_on(AT, fill(TC(1e20), 4, 1)), zero(TC), C)
        @test_broken isapprox(Float64.(Array(C.OffDiag)) .* C.OffDiag_scale, fill(1e40, 2, 2); rtol=2 * mxp_u(Float16))
        # B9: a 2e-10 update is below the Float16 range and becomes 0, as scales are only raised.
        C = SymmMixedPrec(mxp_on(AT, zeros(TC, 16, 16)), 'L'; precisions=DataType[Float16, TC])
        recsyrk!(one(TC), mxp_on(AT, fill(TC(1e-5), 16, 2)), zero(TC), C)
        @test_broken isapprox(Float64.(Array(C.OffDiag)) .* C.OffDiag_scale, fill(2 * Float64(TC(1e-5))^2, 8, 8); rtol=2 * mxp_u(Float16))
        # beta = 0 into a block with scale 1.5e25 (from 1e30) keeps the stale scale, so the new 1s become 0.
        C = SymmMixedPrec(mxp_on(AT, fill(TC(1e30), 4, 4)), 'L'; precisions=DataType[Float16, TC])
        recsyrk!(one(TC), mxp_on(AT, ones(TC, 4, 1)), zero(TC), C)
        @test_broken all(x -> abs(x - 1) <= 2 * mxp_u(Float16), Float64.(Array(reconstruct_matrix(mxp_host(C))))[3:4, 1:2])
    end

    # alpha / C.Base_scale divides by a Float32, so a non-float alpha reaches a Float64 leaf rounded to Float32.
    supports_float64(AT) && @testset "a non-float alpha keeps Float64 accuracy: $alpha" for alpha in (1 // 3,)
        A = mxp_rand(Float64, 8, 3)
        C = SymmMixedPrec(mxp_on(AT, zeros(8, 8)), 'L'; precisions=DataType[Float64])
        recsyrk!(alpha, mxp_on(AT, A), 0, C)
        @test_broken _mxp_syrk_err(mxp_host(C), Float64(alpha) * A * transpose(A), 'L') <= mxp_tol(Float64, 4)
    end
end

cpu_wanted() && @testset "RECSYRK mixed precision [CPU]" begin
    _mxp_syrk_main(Array, (13, 32, 45, 64, 300))

    @testset "n=$n, k=$k, alpha=$alpha, beta=$beta, uplo=$uplo" for n in (1, 2), k in (1, 16), uplo in test_flags(:uplo, ('L', 'U')),
            (alpha, beta) in ((1.5, 0.5), (-0.7, -2.0))
        A, C0 = mxp_rand(Float32, n, k), mxp_spd(Float32, n)
        C = SymmMixedPrec(copy(C0), uplo; precisions=DataType[Float16, Float32, Float64])
        recsyrk!(Float32(alpha), A, Float32(beta), C)
        @test _mxp_syrk_ok(C, Float32(alpha), A, Float32(beta), C0)
    end

    @testset "A with the wrong number of rows throws" begin
        C = SymmMixedPrec(rand(8, 8), 'L'; precisions=DataType[Float64])
        @test_throws DimensionMismatch recsyrk!(1.0, rand(7, 3), 1.0, C)
    end

    # Complex input is later work (B46); a complex A should be refused with an ArgumentError, not an InexactError.
    # CPU only: on a GPU the conversion throws inside a kernel.
    @testset "complex A is refused" begin
        C = SymmMixedPrec(mxp_spd(Float64, 8), 'L'; precisions=DataType[Float16, Float64])
        @test_broken try recsyrk!(1.0, mxp_rand(ComplexF64, 8, 3), 1.0, C); false catch e; e isa ArgumentError end
    end

    # A contiguous view of a larger matrix as A.
    @testset "a contiguous view as A" begin
        B, C0 = mxp_rand(Float64, 32, 12), mxp_spd(Float64, 32)
        C = SymmMixedPrec(copy(C0), 'L'; precisions=DataType[Float16, Float32])
        recsyrk!(1.0, view(B, :, 3:10), 1.0, C)
        @test _mxp_syrk_err(C, B[:, 3:10] * B[:, 3:10]' + C0, 'L') <= mxp_tol(Float16, 9)
    end

    # B11: a transposed A works when it is converted to the leaf type ([F16, F32]); of the leaf's type, BLAS refuses it.
    @testset "a transposed A, precisions=$P" for P in (DataType[Float16, Float32], DataType[Float16, Float64])
        At, C0 = mxp_rand(Float64, 8, 32), mxp_spd(Float64, 32)
        C = SymmMixedPrec(copy(C0), 'L'; precisions=P)
        ok = try
            recsyrk!(1.0, transpose(At), 1.0, C)
            _mxp_syrk_err(C, transpose(At) * At + C0, 'L') <= mxp_tol(Float16, 9)
        catch
            false
        end
        if P[end] == Float64
            @test_broken ok
        else
            @test ok
        end
    end

    _mxp_syrk_more(Array, "CPU")
end

# Parallel against sequential in a child Julia with 4 threads (CPU only).
cpu_wanted() && @testset "RECSYRK mixed precision, parallel with 4 threads [CPU]" begin
    code = """
    using NextLA, NextLA.MixedPrecision, LinearAlgebra, Random
    Random.seed!($(rand(UInt32)))   # from this test's seeded RNG, so --seed replays it
    same = all(1:20) do i
        uplo = isodd(i) ? 'L' : 'U'
        n = 64
        A, R = 2 .* rand(n, 8) .- 1, rand(n, n)
        S = R * R' + n * I
        P = i <= 10 ? DataType[Float16, Float16, Float32] : DataType[Float16, Float32, Float64]
        seq = SymmMixedPrec(copy(S), uplo; precisions=P)
        par = SymmMixedPrec(copy(S), uplo; precisions=P)
        MixedPrecision._recsyrk_mixed!(1.0, A, 1.0, seq; parallel=false)
        MixedPrecision._recsyrk_mixed!(1.0, A, 1.0, par; parallel=true)
        reconstruct_matrix(seq) == reconstruct_matrix(par)
    end
    # The public decision: n = 8193 puts 8192 rows in the first half, past RECSYRK_PARALLEL_THRESHOLD.
    n = 8193
    A = 2 .* rand(Float32, n, 1) .- 1
    par = SymmMixedPrec(Matrix{Float32}(I, n, n), 'L'; precisions=DataType[Float16, Float32])
    seq = SymmMixedPrec(Matrix{Float32}(I, n, n), 'L'; precisions=DataType[Float16, Float32])
    recsyrk!(1f0, A, 1f0, par)
    MixedPrecision._recsyrk_mixed!(1f0, A, 1f0, seq; parallel=false)
    big = par.OffDiag == seq.OffDiag && par.A11.Base == seq.A11.Base && par.A22.Base == seq.A22.Base
    print(Threads.nthreads(), " ", same, " ", big)
    """
    @test with_threads(code; threads=test_threads()) == "$(test_threads()) true true"
end

# On a GPU: the update runs on the device and is checked on the CPU through a host copy.
@testset "RECSYRK mixed precision [$name]" for (name, AT, _) in filter(b -> b[1] != "CPU", MXP_BACKENDS)
    _mxp_syrk_main(AT, (13, 45, 64, 300))
    _mxp_syrk_more(AT, name)
end

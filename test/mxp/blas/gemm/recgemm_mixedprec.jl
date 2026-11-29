# recgemm! into a FullMixedPrec destination (src/mxp/blas/gemm/recgemm_mixedprec.jl), against Float64 BLAS.

test_params(n = "order of C", k = "inner dimension")   # the number options it takes (--params)

const MXP_GEMM_PRECISIONS = (DataType[Float32], DataType[Float32, Float32], DataType[Float16, Float32],
                             DataType[Float16, Float32, Float64],
                             DataType[Float16, Float16, Float32, Float64])

# Per element (Higham 2002, eq. 3.13, plus one rounding on store): |R - ref| <= u(E)(|ref| + mag) + (k+1)u(W)mag + eta(E),
# with mag = |alpha||A||B| + |beta||C0|, E each element's storage type and W = E but at least Float32.
_recgemm_ok(R, ref, mag, E, k) = (R = Array(R); all(abs(Float64(R[i]) - ref[i]) <= mxp_u(E[i]) * (abs(ref[i]) + mag[i]) +
    (k + 1) * mxp_u(promote_type(E[i], Float32)) * mag[i] + 2mxp_eta(E[i]) for i in eachindex(ref)))   # 2η: C0 is rounded when stored and again on store

# B50: Metal and oneAPI refuse gemmEx!, which a Float16 × Float16 product into a Float16 or Float32 block takes.
_recgemm_b50(name, TA, TB, C) = name in ("Metal", "oneAPI") && TA === TB === Float16 &&
    any(T -> T in (Float16, Float32), mxp_eltype_map(C isa FullMixedPrec ? C : parent(C)))

# The one operand type of the edge testsets: Float16, or Float32 where B50 refuses Float16 × Float16.
_recgemm_one(name) = name in ("Metal", "oneAPI") ? Float32 : Float16

# Relative error of each block in `blocks` (row and column ranges).
_recgemm_block_errs(R, ref, blocks) = [mxp_relerr(R[I, J], ref[I, J]) for (I, J) in blocks]

@testset "RECGEMM mixed precision [$name]" for (name, AT, _) in MXP_BACKENDS
    @testset "$S input, precisions=$P, n=$n, k=$k" for P in test_precisions(MXP_GEMM_PRECISIONS),
            S in backend_types(AT, (Float16, Float32, Float64)), n in test_values(:n, (1, 2, 5, 13, 16)), k in test_values(:k, (1, 7, 16))
        supports_float64(AT) || Float64 ∉ P || continue
        A, B, C0 = mxp_rand(S, n, k), mxp_rand(S, k, n), mxp_rand(S, n, n)
        alpha, beta = S(1.5), S(0.5)
        C = FullMixedPrec(mxp_on(AT, copy(C0)); precisions=P)
        E = mxp_eltype_map(C)
        ref = 1.5 * Float64.(A) * Float64.(B) + 0.5 * Float64.(C0)
        mag = 1.5 * abs.(Float64.(A)) * abs.(Float64.(B)) + 0.5 * abs.(Float64.(C0))
        if _recgemm_b50(name, S, S, C)
            @test_broken (try recgemm!(alpha, mxp_on(AT, A), mxp_on(AT, B), beta, C); _recgemm_ok(reconstruct_matrix(C), ref, mag, E, k) catch; false end)
            continue
        end
        @test recgemm!(alpha, mxp_on(AT, A), mxp_on(AT, B), beta, C) === C
        @test _recgemm_ok(reconstruct_matrix(C), ref, mag, E, k)
    end

    # Operands of other types than the container, against the operands as given.
    @testset "operands $TA × $TB" for (TA, TB) in ((Float32, Float64), (Float16, Float32))
        supports_float64(AT) || Float64 ∉ (TA, TB) || continue
        n, k = 16, 8
        TC = supports_float64(AT) ? Float64 : Float32
        A, B, C0 = TA.(mxp_rand(Float64, n, k)), TB.(mxp_rand(Float64, k, n)), mxp_rand(TC, n, n)
        P = DataType[Float16, Float32]
        C = FullMixedPrec(mxp_on(AT, copy(C0)); precisions=P)
        E = mxp_eltype_map(C)
        ref = Float64.(A) * Float64.(B) + C0
        mag = abs.(Float64.(A)) * abs.(Float64.(B)) + abs.(Float64.(C0))
        if _recgemm_b50(name, TA, TB, C)
            @test_broken (try recgemm!(one(TC), mxp_on(AT, A), mxp_on(AT, B), one(TC), C); _recgemm_ok(reconstruct_matrix(C), ref, mag, E, k) catch; false end)
            continue
        end
        recgemm!(one(TC), mxp_on(AT, A), mxp_on(AT, B), one(TC), C)
        @test _recgemm_ok(reconstruct_matrix(C), ref, mag, E, k)
    end

    # Against beta times C as stored, so a Float16 subnormal is not rounded twice in the reference.
    @testset "k = 0 leaves beta * C, $S operands" for S in backend_types(AT, (Float16, Float32, Float64))
        n = 16
        TC = supports_float64(AT) ? Float64 : Float32
        C = FullMixedPrec(mxp_on(AT, mxp_rand(TC, n, n)); precisions=DataType[Float16, Float32])
        E, R0 = mxp_eltype_map(C), Float64.(Array(reconstruct_matrix(C)))
        if _recgemm_b50(name, S, S, C)
            @test_broken (try recgemm!(one(S), mxp_on(AT, zeros(S, n, 0)), mxp_on(AT, zeros(S, 0, n)), S(0.5), C)
                              mxp_storage_ok(Array(reconstruct_matrix(C)), 0.5 .* R0, E) catch; false end)
            continue
        end
        recgemm!(one(S), mxp_on(AT, zeros(S, n, 0)), mxp_on(AT, zeros(S, 0, n)), S(0.5), C)
        @test mxp_storage_ok(Array(reconstruct_matrix(C)), 0.5 .* R0, E)
    end

    @testset "beta = 0 overwrites C, $S operands" for S in backend_types(AT, (Float16, Float32, Float64))
        n = 8
        P = DataType[Float32, supports_float64(AT) ? Float64 : Float32]
        A, B = mxp_rand(S, n, n), mxp_rand(S, n, n)
        C = FullMixedPrec(mxp_on(AT, mxp_rand(P[end], n, n)); precisions=P)
        E = mxp_eltype_map(C)
        ref, mag = Float64.(A) * Float64.(B), abs.(Float64.(A)) * abs.(Float64.(B))
        if _recgemm_b50(name, S, S, C)
            @test_broken (try recgemm!(one(S), mxp_on(AT, A), mxp_on(AT, B), zero(S), C); _recgemm_ok(reconstruct_matrix(C), ref, mag, E, n) catch; false end)
            continue
        end
        recgemm!(one(S), mxp_on(AT, A), mxp_on(AT, B), zero(S), C)
        @test _recgemm_ok(reconstruct_matrix(C), ref, mag, E, n)
    end

    # A21 and A12 with different scales and an update as large as them; each block is checked on its own.
    @testset "scaled blocks take alpha divided by their own scale, $S operands, precisions=$P" for S in backend_types(AT, (_recgemm_one(name),)),
            P in (DataType[Float16, supports_float64(AT) ? Float64 : Float32], DataType[Float16, Float16, Float32])
        n = length(P) == 2 ? 8 : 16
        TC = supports_float64(AT) ? Float64 : Float32
        C0 = mxp_rand(TC, n, n)
        C0[5:8, 1:4] .*= 1.0e5; C0[5, 1] = -1.0e5   # A21 of C (n = 8) or of C.A11 (n = 16), scale 1e5 / floatmax(Float16)
        C0[1:4, 5:8] .*= 3.0e5; C0[1, 5] = 3.0e5    # its A12, scale 3e5 / floatmax(Float16)
        C = FullMixedPrec(mxp_on(AT, copy(C0)); precisions=P)
        D = length(P) == 2 ? C : C.A11
        @test D.A21_scale > 1 && D.A12_scale > D.A21_scale
        A, B = mxp_rand(S, n, n), mxp_rand(S, n, n)
        ref = -2.0e4 * Float64.(A) * Float64.(B) + C0
        q = [(1:4, 1:4), (5:8, 1:4), (1:4, 5:8), (5:8, 5:8)]
        blocks = length(P) == 2 ? q : [q; (9:16, 1:8); (1:8, 9:16); (9:16, 9:16)]
        tol = mxp_tol(Float16, n + 1)
        if _recgemm_b50(name, S, S, C)
            @test_broken (try recgemm!(S(-2.0e4), mxp_on(AT, A), mxp_on(AT, B), one(S), C)
                              all(<=(tol), _recgemm_block_errs(Array(reconstruct_matrix(C)), ref, blocks)) catch; false end)
            continue
        end
        recgemm!(S(-2.0e4), mxp_on(AT, A), mxp_on(AT, B), one(S), C)
        @test all(<=(tol), _recgemm_block_errs(Array(reconstruct_matrix(C)), ref, blocks))
    end

    # The leaf's own scale (src :42): its stored values are read directly, as reconstruct_matrix of a scaled Float32 leaf is Inf.
    supports_float64(AT) && @testset "a scaled leaf takes alpha divided by its scale, $S operands" for S in backend_types(AT, (_recgemm_one(name),))
        C0 = 1.0e39 .* (1 .+ rand(4, 4)) .* rand((-1, 1), 4, 4)
        C = FullMixedPrec(mxp_on(AT, copy(C0)); precisions=DataType[Float32])
        @test C.Base_scale > 1
        A, B = mxp_rand(S, 4, 2), mxp_rand(S, 2, 4)
        ref = 1.0e37 * Float64.(A) * Float64.(B) + 0.5 * C0
        if _recgemm_b50(name, S, S, C)
            @test_broken (try recgemm!(1.0e37, mxp_on(AT, A), mxp_on(AT, B), 0.5, C)
                              mxp_relerr(Float64.(Array(C.Base)) .* C.Base_scale, ref) <= mxp_tol(Float32, 3) catch; false end)
            continue
        end
        recgemm!(1.0e37, mxp_on(AT, A), mxp_on(AT, B), 0.5, C)
        @test mxp_relerr(Float64.(Array(C.Base)) .* C.Base_scale, ref) <= mxp_tol(Float32, 3)
    end

    # An update past floatmax of a Float16 off-diagonal block raises its scale, so the result stays finite (negative entries).
    @testset "an update that overflows a Float16 block raises its scale, $S operands" for S in backend_types(AT, (Float16, Float32, Float64))
        TC = supports_float64(AT) ? Float64 : Float32
        C = FullMixedPrec(mxp_on(AT, zeros(TC, 4, 4)); precisions=DataType[Float16, Float32])
        A, B = fill(S(-1000), 4, 4), fill(S(1000), 4, 4)
        ref = Float64.(A) * Float64.(B)
        if _recgemm_b50(name, S, S, C)
            @test_broken (try recgemm!(one(S), mxp_on(AT, A), mxp_on(AT, B), zero(S), C); mxp_relerr(reconstruct_matrix(C), ref) <= mxp_tol(Float16, 4) catch; false end)
            continue
        end
        recgemm!(one(S), mxp_on(AT, A), mxp_on(AT, B), zero(S), C)
        @test C.A12_scale > 1 && C.A21_scale > 1
        R = reconstruct_matrix(C)
        @test all(isfinite, Array(R))
        @test mxp_relerr(R, ref) <= mxp_tol(Float16, 4)
    end

    # A signed update raises a scale that is already above 1 (scale times growth).
    @testset "a signed update raises a scale above 1, $S operands" for S in backend_types(AT, (Float16, Float32, Float64))
        TC = supports_float64(AT) ? Float64 : Float32
        C0 = mxp_rand(TC, 8, 8)
        C0[5:8, 1:4] .*= 1.0e5; C0[5, 1] = -1.0e5
        C = FullMixedPrec(mxp_on(AT, copy(C0)); precisions=DataType[Float16, TC])
        s0 = C.A21_scale
        @test s0 > 1
        A, B = S.(1.0e3 .* mxp_rand(Float64, 8, 8)), S.(1.0e3 .* mxp_rand(Float64, 8, 8))
        ref = -Float64.(A) * Float64.(B) + C0
        if _recgemm_b50(name, S, S, C)
            @test_broken (try recgemm!(-one(S), mxp_on(AT, A), mxp_on(AT, B), one(S), C)
                              mxp_relerr(Array(reconstruct_matrix(C))[5:8, 1:4], ref[5:8, 1:4]) <= mxp_tol(Float16, 9) catch; false end)
            continue
        end
        recgemm!(-one(S), mxp_on(AT, A), mxp_on(AT, B), one(S), C)
        @test C.A21_scale > s0
        @test mxp_relerr(Array(reconstruct_matrix(C))[5:8, 1:4], ref[5:8, 1:4]) <= mxp_tol(Float16, 9)
    end

    # An Inf or NaN in A[6, 1] makes only row 6 non-finite; then beta = 0 over that C gives a finite result.
    @testset "a $v in A, then beta = 0 over it, $S operands, precisions=$P" for v in (Inf, NaN), S in backend_types(AT, (_recgemm_one(name),)),
            P in (DataType[Float16, Float32], DataType[Float32])
        TC = supports_float64(AT) ? Float64 : Float32
        A, B, C0 = mxp_rand(S, 8, 3), mxp_rand(S, 3, 8), mxp_rand(TC, 8, 8)
        A[6, 1] = v
        A2, B2 = mxp_rand(S, 8, 3), mxp_rand(S, 3, 8)
        C = FullMixedPrec(mxp_on(AT, copy(C0)); precisions=P)
        E = mxp_eltype_map(C)
        rows = [1:5; 7:8]
        ref, mag = Float64.(A) * Float64.(B) + C0, abs.(Float64.(A)) * abs.(Float64.(B)) + abs.(C0)
        ref2, mag2 = Float64.(A2) * Float64.(B2), abs.(Float64.(A2)) * abs.(Float64.(B2))
        if _recgemm_b50(name, S, S, C)
            @test_broken (try recgemm!(one(S), mxp_on(AT, A), mxp_on(AT, B), one(S), C)
                              all(!isfinite, Array(reconstruct_matrix(C))[6, :]) catch; false end)
            continue
        end
        recgemm!(one(S), mxp_on(AT, A), mxp_on(AT, B), one(S), C)
        R = Array(reconstruct_matrix(C))
        @test all(!isfinite, R[6, :])
        @test _recgemm_ok(R[rows, :], ref[rows, :], mag[rows, :], E[rows, :], 3)
        recgemm!(1, mxp_on(AT, A2), mxp_on(AT, B2), 0, C)
        @test _recgemm_ok(reconstruct_matrix(C), ref2, mag2, E, 3)
    end

    # alpha = 0: A and B are not read, so an Inf in a Float16 operand leaves beta * C (R / 2 is exact).
    @testset "alpha = 0 with an Inf in a Float16 operand" begin
        TC = supports_float64(AT) ? Float64 : Float32
        A, B, C0 = mxp_rand(Float16, 8, 4), mxp_rand(Float16, 4, 8), mxp_rand(TC, 8, 8)
        A[rand(1:8), rand(1:4)] = Inf
        C = FullMixedPrec(mxp_on(AT, copy(C0)); precisions=DataType[Float16, Float32])
        E = mxp_eltype_map(C)
        if name == "CUDA" || _recgemm_b50(name, Float16, Float16, C)   # CUDA: B16, cublasGemmEx reads A and B
            @test_broken (try recgemm!(zero(TC), mxp_on(AT, A), mxp_on(AT, B), TC(2), C)
                              mxp_storage_ok(Array(reconstruct_matrix(C)) ./ 2, C0, E) catch; false end)
        else
            recgemm!(zero(TC), mxp_on(AT, A), mxp_on(AT, B), TC(2), C)
            @test mxp_storage_ok(Array(reconstruct_matrix(C)) ./ 2, C0, E)
        end
    end

    # B9: the update path only raises a block's scale, so products below Float16's range are lost in A21.
    @testset "small products into a Float16 block" begin
        TC = supports_float64(AT) ? Float64 : Float32
        C = FullMixedPrec(mxp_on(AT, zeros(TC, 8, 8)); precisions=DataType[Float16, Float32])
        A, B = TC(1.0e-4) .* mxp_rand(TC, 8, 8), TC(1.0e-4) .* mxp_rand(TC, 8, 8)
        recgemm!(one(TC), mxp_on(AT, A), mxp_on(AT, B), zero(TC), C)
        ref = Float64.(A) * Float64.(B)
        @test_broken mxp_relerr(Array(reconstruct_matrix(C))[5:8, 1:4], ref[5:8, 1:4]) <= mxp_tol(Float16, 9)
    end

    # B10: a leaf never raises its scale, so an update past floatmax(Float32) is Inf.
    supports_float64(AT) && @testset "an update past floatmax(Float32) in a Float32 leaf" begin
        C = FullMixedPrec(mxp_on(AT, fill(1.0e38, 4, 4)); precisions=DataType[Float32])
        recgemm!(3.0, mxp_on(AT, fill(1.0e19, 4, 1)), mxp_on(AT, fill(1.0e19, 1, 4)), 1.0, C)
        @test_broken all(isfinite, Array(C.Base))
    end

    # B49 family: alpha and beta are rounded to Float32 before the GEMM, so a value past floatmax(Float32) is Inf.
    @testset "alpha or beta past floatmax(Float32) into a Float32 leaf" begin
        TC = supports_float64(AT) ? Float64 : Float32
        A = fill(1.0f-18, 4, 2)
        C = FullMixedPrec(mxp_on(AT, ones(TC, 4, 4)); precisions=DataType[Float32])
        @test_broken (try recgemm!(1.0e40, mxp_on(AT, A), mxp_on(AT, copy(A')), 1.0, C); all(isfinite, Array(reconstruct_matrix(C))) catch; false end)
        C = FullMixedPrec(mxp_on(AT, fill(TC(1.0e-30), 4, 4)); precisions=DataType[Float32])
        @test_broken (try recgemm!(1.0, mxp_on(AT, ones(Float32, 4, 2)), mxp_on(AT, ones(Float32, 2, 4)), 1.0e40, C)
                          all(isfinite, Array(reconstruct_matrix(C))) catch; false end)
    end

    # A Rational alpha divided by a Float32 scale is a Float32, so Float64 blocks get Float32 accuracy.
    supports_float64(AT) && @testset "alpha = $alpha into Float64 blocks, precisions=$P" for alpha in (1 // 3,),
            P in (DataType[Float32, Float64],)
        n, k = 8, 4
        A, B = mxp_rand(Float64, n, k), mxp_rand(Float64, k, n)
        C = FullMixedPrec(mxp_on(AT, mxp_rand(Float64, n, n)); precisions=P)
        F = mxp_eltype_map(C) .== Float64
        recgemm!(alpha, mxp_on(AT, A), mxp_on(AT, B), 0, C)
        R, ref = Float64.(Array(reconstruct_matrix(C))), Float64.(big.(A) * big.(B) * alpha)
        @test_broken norm(R[F] - ref[F]) / norm(ref[F]) <= mxp_tol(Float64, k + 1)
    end

    # B46: complex operands into the real container throw an InexactError (a kernel exception on a GPU), not an ArgumentError.
    @testset "$T operands are refused" for T in backend_types(AT, (ComplexF32,))
        TC = supports_float64(AT) ? Float64 : Float32
        C = FullMixedPrec(mxp_on(AT, mxp_rand(TC, 8, 8)); precisions=DataType[Float16, Float32])
        @test_broken (try recgemm!(one(TC), mxp_on(AT, mxp_rand(T, 8, 4)), mxp_on(AT, mxp_rand(T, 4, 8)), zero(TC), C)
                          Array(reconstruct_matrix(C)); false catch e; e isa ArgumentError end)
    end

    # The threaded and sequential runs give the same bits on the CPU (the quadrant updates touch disjoint blocks);
    # on a GPU each task has its own stream, and cuBLAS is bitwise reproducible only on one stream.
    @testset "parallel and sequential give the same result" begin
        n = 16
        A, B, C0 = mxp_rand(Float32, n, n), mxp_rand(Float32, n, n), mxp_rand(Float32, n, n)
        seq = FullMixedPrec(mxp_on(AT, copy(C0)); precisions=DataType[Float16, Float32])
        par = FullMixedPrec(mxp_on(AT, copy(C0)); precisions=DataType[Float16, Float32])
        recgemm!(1f0, mxp_on(AT, A), mxp_on(AT, B), 1f0, seq; parallel=false)
        recgemm!(1f0, mxp_on(AT, A), mxp_on(AT, B), 1f0, par; parallel=true)
        if AT === Array
            @test Array(reconstruct_matrix(seq)) == Array(reconstruct_matrix(par))
        else
            @test mxp_relerr(reconstruct_matrix(par), Float64.(Array(reconstruct_matrix(seq)))) <= mxp_tol(Float16, n + 1)
        end
    end

    # The transpose of a container is refused as C, before C is touched; for Cᵀ the transposed operands go into C.
    @testset "a transposed C is refused" begin
        T = supports_float64(AT) ? Float64 : Float32
        C0 = mxp_rand(T, 8, 8)
        C = FullMixedPrec(mxp_on(AT, copy(C0)); precisions=DataType[Float16, T])
        @test_throws ArgumentError("recgemm!: C must be the container itself, not its transpose; for Cᵀ use recgemm!(alpha, copy(transpose(B)), copy(transpose(A)), beta, C)") recgemm!(one(T), mxp_on(AT, mxp_rand(T, 8, 4)), mxp_on(AT, mxp_rand(T, 4, 8)), one(T), transpose(C))
        @test Array(reconstruct_matrix(C)) == Array(reconstruct_matrix(FullMixedPrec(mxp_on(AT, C0); precisions=DataType[Float16, T])))
    end

    # A transposed operand; on a GPU a view of a transposed device matrix fails (scalar indexing or the generic gemmEx!).
    @testset "a transposed operand, $S" for S in backend_types(AT, (Float16,))
        n, k = 16, 8
        TC = supports_float64(AT) ? Float64 : Float32
        A, B, C0 = mxp_rand(S, n, k), mxp_rand(S, k, n), mxp_rand(TC, n, n)
        C = FullMixedPrec(mxp_on(AT, copy(C0)); precisions=DataType[Float16, Float32])
        E = mxp_eltype_map(C)
        ref, mag = Float64.(A) * Float64.(B) + C0, abs.(Float64.(A)) * abs.(Float64.(B)) + abs.(C0)
        if AT !== Array
            @test_broken (try recgemm!(one(S), transpose(mxp_on(AT, copy(transpose(A)))), mxp_on(AT, B), one(S), C)
                              _recgemm_ok(reconstruct_matrix(C), ref, mag, E, k) catch; false end)
            continue
        end
        recgemm!(one(S), transpose(copy(transpose(A))), B, one(S), C)
        @test _recgemm_ok(reconstruct_matrix(C), ref, mag, E, k)
    end

    # Adjoint and strided-view operands (CPU; on a GPU they fail as the transposed operand does, and B15 below).
    AT === Array && @testset "$what operand, $S" for what in ("an adjoint", "a strided-view"), S in backend_types(AT, (Float16,))
        n, k = 16, 8
        D, A, B, C0 = mxp_rand(S, 2n, 2k), mxp_rand(S, n, k), mxp_rand(S, k, n), mxp_rand(Float64, n, n)
        X, Y = what == "an adjoint" ? (A, copy(B')') : (view(D, 1:2:2n-1, 1:2:2k-1), B)
        C = FullMixedPrec(copy(C0); precisions=DataType[Float16, Float32])
        E = mxp_eltype_map(C)
        recgemm!(one(S), X, Y, one(S), C)
        @test _recgemm_ok(reconstruct_matrix(C), Float64.(X) * Float64.(Y) + C0, abs.(Float64.(X)) * abs.(Float64.(Y)) + abs.(C0), E, k)
    end

    # B15: a Float16 view with rows not next to each other; CUDA's gemmEx! passes only stride(A, 2) as the leading dimension.
    @testset "a strided-row Float16 view as A" begin
        n, k = 16, 8
        TC = supports_float64(AT) ? Float64 : Float32
        D, B, C0 = mxp_rand(Float16, 2n, k), mxp_rand(Float16, k, n), mxp_rand(TC, n, n)
        C = FullMixedPrec(mxp_on(AT, copy(C0)); precisions=DataType[Float16, Float32])
        E = mxp_eltype_map(C)
        ref = Float64.(D[1:2:2n-1, :]) * Float64.(B) + C0
        mag = abs.(Float64.(D[1:2:2n-1, :])) * abs.(Float64.(B)) + abs.(C0)
        if name == "AMDGPU" || _recgemm_b50(name, Float16, Float16, C)   # B15 on AMDGPU (from reading); CUDA copies such views
            @test_broken (try recgemm!(one(TC), view(mxp_on(AT, D), 1:2:2n-1, :), mxp_on(AT, B), one(TC), C)
                              _recgemm_ok(reconstruct_matrix(C), ref, mag, E, k) catch; false end)
        else
            recgemm!(one(TC), view(mxp_on(AT, D), 1:2:2n-1, :), mxp_on(AT, B), one(TC), C)
            @test _recgemm_ok(reconstruct_matrix(C), ref, mag, E, k)
        end
    end

    # The operands must be on C's backend.
    AT !== Array && @testset "operands on another backend are refused" begin
        T = supports_float64(AT) ? Float64 : Float32
        P = DataType[Float16, T]
        S0 = mxp_rand(T, 8, 8)
        A, B = mxp_on(AT, mxp_rand(T, 8, 4)), mxp_on(AT, mxp_rand(T, 4, 8))
        C = FullMixedPrec(mxp_on(AT, copy(S0)); precisions=P)
        R0 = Array(reconstruct_matrix(C))   # every refusal comes before C is changed
        @test_throws "must be on one backend" recgemm!(one(T), mxp_rand(T, 8, 4), mxp_rand(T, 4, 8), one(T), C)
        @test_throws "must be on one backend" recgemm!(one(T), A, mxp_rand(T, 4, 8), one(T), C)   # B alone on the host
        @test Array(reconstruct_matrix(C)) == R0
        @test_throws "must be on one backend" recgemm!(one(T), A, B, one(T), FullMixedPrec(copy(S0); precisions=P))
    end

    # A structured operand (copied to dense first) gives the result of its dense copy.
    @testset "structured $(first(mk)) operand" for mk in ("Diagonal" => (X, d) -> Diagonal(d), "Symmetric" => (X, d) -> Symmetric(X))
        T = supports_float64(AT) ? Float64 : Float32
        P = DataType[Float16, T]
        S0, M, d = mxp_rand(T, 8, 8), mxp_rand(T, 8, 8), vec(mxp_rand(T, 8, 1))
        W, Wd, D = last(mk)(M, d), last(mk)(mxp_on(AT, M), mxp_on(AT, d)), mxp_on(AT, mxp_rand(T, 8, 8))
        for (A, B, Ad, Bd) in ((Wd, D, mxp_on(AT, Matrix(W)), D), (D, Wd, D, mxp_on(AT, Matrix(W))))
            C1 = FullMixedPrec(mxp_on(AT, copy(S0)); precisions=P); C2 = FullMixedPrec(mxp_on(AT, copy(S0)); precisions=P)
            recgemm!(T(1.5), A, B, T(-0.5), C1); recgemm!(T(1.5), Ad, Bd, T(-0.5), C2)
            @test Array(reconstruct_matrix(C1)) == Array(reconstruct_matrix(C2))
        end
    end

    @testset "mismatched shapes throw DimensionMismatch" begin
        T = supports_float64(AT) ? Float64 : Float32
        C = FullMixedPrec(mxp_on(AT, rand(T, 8, 8)); precisions=DataType[T])
        @test_throws DimensionMismatch recgemm!(one(T), mxp_on(AT, rand(T, 7, 4)), mxp_on(AT, rand(T, 4, 8)), one(T), C)
        @test_throws DimensionMismatch recgemm!(one(T), mxp_on(AT, rand(T, 8, 4)), mxp_on(AT, rand(T, 4, 7)), one(T), C)
        @test_throws DimensionMismatch recgemm!(one(T), mxp_on(AT, rand(T, 8, 4)), mxp_on(AT, rand(T, 5, 8)), one(T), C)
        @test_throws "got A 8×4 and B 5×8" recgemm!(one(T), mxp_on(AT, rand(T, 8, 4)), mxp_on(AT, rand(T, 5, 8)), one(T), C)
    end
end

# Parallel against sequential in a child Julia with 4 threads (CPU only), signed values and two precision lists.
cpu_wanted() && @testset "RECGEMM mixed precision, parallel with 4 threads [CPU]" begin
    code = """
    using NextLA, NextLA.MixedPrecision, Random
    Random.seed!($(rand(UInt32)))   # from this test's seeded RNG, so --seed replays it
    signed(n) = rand(Float32, n, n) .* rand((-1, 1), n, n)   # as mxp_rand, which the child does not load
    same = all(Iterators.product(1:10, (DataType[Float16, Float16, Float32], DataType[Float16, Float32, Float64]))) do (_, P)
        n = 64
        A, B, C0 = signed(n), signed(n), signed(n)
        seq = FullMixedPrec(copy(C0); precisions=P)
        par = FullMixedPrec(copy(C0); precisions=P)
        recgemm!(1f0, A, B, 1f0, seq; parallel=false)
        recgemm!(1f0, A, B, 1f0, par; parallel=true)
        reconstruct_matrix(seq) == reconstruct_matrix(par)
    end
    print(Threads.nthreads(), " ", same)
    """
    @test with_threads(code; threads=test_threads()) == "$(test_threads()) true"
end

# Big sizes and multiples (k = n): three recursion levels and, above RECGEMM_PARALLEL_THRESHOLD (512), the parallel default.
@testset "RECGEMM mixed precision, n = k = $n [$name]" for (name, AT, _) in MXP_BACKENDS, n in test_values(:n, (520, 1040, 2080))
    P = supports_float64(AT) ? DataType[Float16, Float32, Float64] : DataType[Float16, Float16, Float32]
    A, B, C0 = mxp_rand(Float32, n, n), mxp_rand(Float32, n, n), mxp_rand(Float32, n, n)
    C = FullMixedPrec(mxp_on(AT, copy(C0)); precisions=P)
    recgemm!(1f0, mxp_on(AT, A), mxp_on(AT, B), 1f0, C)
    Ad, Bd = Float64.(A), Float64.(B)
    @test _recgemm_ok(reconstruct_matrix(C), Ad * Bd + C0, abs.(Ad) * abs.(Bd) + abs.(C0), mxp_eltype_map(C), n)   # per element: the top off-diagonal slivers are small
end

# lu_recursive_mxp! over a FullMixedPrec matrix (src/mxp/lapack/lu/lu_recursive_mxp.jl), by backward error. Helpers: test/setup/mxp.jl.

test_params(n = "order of A", block = "block size of the leaf LU")   # the number options it takes (--params)

# [Float32] alone is one leaf, run once below (the dense method's test covers it).
const MXP_LU_PRECISIONS = (DataType[Float32, Float32], DataType[Float16, Float32],
                           DataType[Float16, Float32, Float64],
                           DataType[Float16, Float16, Float32, Float64])

# Signed inputs that need no pivoting: diagonally dominant, and SPD with random row and column signs.
lu_diagdom(T, n) = mxp_rand(T, n, n) + T(2n) * I
lu_spd(T, n) = (d = rand((-1, 1), n); mxp_spd(T, n) .* (d * d'))

# 8x8, A21 up to 6e4 over pivots near 0.5: solving it against U11 goes past floatmax(Float16).
function lu_raised()
    A0 = [0.5f0 * I + 0.01f0 * mxp_rand(Float32, 4, 4)  mxp_rand(Float32, 4, 4)
          6.0f4 * mxp_rand(Float32, 4, 4)               1.0f6 * I + mxp_rand(Float32, 4, 4)]
    A0[5, 1] = 6.0f4
    return A0
end

# Residual of A0 X = B solved with the factors in M, L (unit diagonal) then U, as the docs do.
function lu_solve_residual(M, A0, B, AT)
    X = mxp_on(AT, copy(B))
    trxm_recursive_mxp!('L', 'L', 'N', 'U', one(eltype(B)), 'S', M, X)
    trxm_recursive_mxp!('L', 'U', 'N', 'N', one(eltype(B)), 'S', M, X)
    A, Xd, Bd = Float64.(A0), Float64.(Array(X)), Float64.(B)
    return norm(A * Xd - Bd) / (norm(A) * norm(Xd) + norm(Bd))
end

@testset "RECLU mixed precision [$name]" for (name, AT, _) in MXP_CUDA_BACKENDS
    # SPD too (on diagdom input a missing trailing update passes the Float16 bound); Float32 stands in for Float64 on a device without it.
    @testset "$kind $S input, precisions=$P, n=$n, block_size=$bs" for P in map(P -> supports_float64(AT) ? P : replace(P, Float64 => Float32),
                                                                                 test_precisions(MXP_LU_PRECISIONS)),
            S in backend_types(AT, (Float16, Float32, Float64)), kind in ("diagdom", "spd"),
            n in test_values(:n, (13, 32, 50, 100)), bs in test_values(:block, (8,))
        A0 = kind == "spd" ? lu_spd(S, n) : lu_diagdom(S, n)
        A = FullMixedPrec(mxp_on(AT, copy(A0)); precisions=P)
        @test lu_recursive_mxp!(A, bs) === A
        @test mxp_lu_backward_error(reconstruct_matrix(A), Float64.(A0)) <= mxp_tol(mxp_narrowest(P), n)
    end

    @testset "one leaf, $S input, precisions=$P, n=$n, block_size=$bs" for P in filter(P -> length(P) == 1, test_precisions((DataType[Float32],))),
            S in backend_types(AT, (Float32,)), n in test_values(:n, (50,)), bs in test_values(:block, (8,))
        supports_float64(AT) || Float64 ∉ P || continue
        A0 = lu_diagdom(S, n)
        A = FullMixedPrec(mxp_on(AT, copy(A0)); precisions=P)
        @test lu_recursive_mxp!(A, bs) === A
        @test mxp_lu_backward_error(reconstruct_matrix(A), Float64.(A0)) <= mxp_tol(Float32, n)
    end

    @testset "$S input, n=$n" for S in backend_types(AT, (Float32,)), n in (1, 2)
        A0 = lu_diagdom(S, n)
        A = FullMixedPrec(mxp_on(AT, copy(A0)); precisions=DataType[Float16, Float32])
        lu_recursive_mxp!(A, 8)
        @test mxp_lu_backward_error(reconstruct_matrix(A), Float64.(A0)) <= mxp_tol(Float16, n)
    end

    # cond(A) above 1/u(Float16) still gives a small backward error; no Float16 input (rounding A to Float16 shifts eigenvalues by more than the smallest).
    @testset "SPD with cond $c, $S input, precisions=$P, n=$n" for c in (1e4, 1e6), P in test_precisions(filter(P -> Float16 in P, MXP_LU_PRECISIONS)),
            S in backend_types(AT, (Float32,)), n in test_values(:n, (64,); valid = n -> n >= 2 || "a condition number needs n >= 2")
        supports_float64(AT) || Float64 ∉ P || continue
        A0 = S.(spd(Float64, n; cond=c))
        A = FullMixedPrec(mxp_on(AT, copy(A0)); precisions=P)
        lu_recursive_mxp!(A, 8)
        F = reconstruct_matrix(A)
        @test mxp_lu_backward_error(F, Float64.(A0)) <= mxp_tol(mxp_narrowest(P), n)
        # Unpivoted LU of an SPD matrix has no growth; at cond 1e6 Float16 storage leaves the stored matrix not SPD, so only 1e4.
        c == 1e4 && @test maximum(abs, triu(Array(F))) <= 2 * maximum(abs, A0)
    end

    # A21's solve against U11 goes past floatmax(Float16): its scale is raised from 1, and the factors still solve A X = B.
    @testset "an off-diagonal block solved past floatmax(Float16)" begin
        A0 = lu_raised()
        A = FullMixedPrec(mxp_on(AT, copy(A0)); precisions=DataType[Float16, Float32])
        @test A.A21_scale == 1
        lu_recursive_mxp!(A, 8)
        @test A.A21_scale > 1
        @test mxp_lu_backward_error(reconstruct_matrix(A), Float64.(A0)) <= mxp_tol(Float16, 8)
        @test lu_solve_residual(A, A0, mxp_rand(Float32, 8, 3), AT) <= mxp_tol(Float16, 8)
    end

    # A21 and A12 scaled differently: the trailing update's alpha is the product of the two scales.
    @testset "both off-diagonal blocks scaled" begin
        A0 = lu_spd(Float32, 64) .* 1f5
        A0[1:32, 33:64] .*= 3; A0[33:64, 1:32] ./= 3   # same L21 * U12, different scales
        A = FullMixedPrec(mxp_on(AT, copy(A0)); precisions=DataType[Float16, Float16, Float32])
        @test A.A21_scale > 1 && A.A12_scale > 1 && A.A21_scale != A.A12_scale
        lu_recursive_mxp!(A, 8)
        @test mxp_lu_backward_error(reconstruct_matrix(A), Float64.(A0)) <= mxp_tol(Float16, 64)
    end

    @testset "solve A X = B with the factors, precisions=$P, n=$n" for
            P in test_precisions((DataType[Float16, Float32], DataType[Float16, Float32, Float64], DataType[Float32, Float64])), n in test_values(:n, (50,))
        supports_float64(AT) || Float64 ∉ P || continue
        A0 = lu_diagdom(P[end], n)
        A = FullMixedPrec(mxp_on(AT, copy(A0)); precisions=P)
        lu_recursive_mxp!(A, 8)
        @test lu_solve_residual(A, A0, mxp_rand(P[end], n, 3), AT) <= mxp_tol(mxp_narrowest(P), n)
    end

    # At 1e-6 the Float16 off-diagonal entries are subnormal but kept; at 1e-9 they flush to zero (B9: scales are only raised).
    @testset "diagdom scaled by $c, $S input" for S in backend_types(AT, (Float32,)), c in (1e-6, 1e-9)
        A0 = S(c) .* lu_diagdom(S, 32)
        A = FullMixedPrec(mxp_on(AT, copy(A0)); precisions=DataType[Float16, Float32])
        lu_recursive_mxp!(A, 8)
        err = mxp_lu_backward_error(reconstruct_matrix(A), Float64.(A0))
        if c == 1e-6
            @test err <= mxp_tol(Float16, 32)
        else
            @test_broken err <= mxp_tol(Float16, 32)   # B9
        end
    end

    @testset "the default block size" begin
        A0 = mxp_diagdom(Float32, 64)
        A = FullMixedPrec(mxp_on(AT, copy(A0)); precisions=DataType[Float16, Float32])
        lu_recursive_mxp!(A)
        @test mxp_lu_backward_error(reconstruct_matrix(A), Float64.(A0)) <= mxp_tol(Float16, 64)
    end

    # Big sizes and multiples (800, 1600, 3200); with more than 512 rows in A22 (n = 1600 and 3200) its gemm_recursive_mxp! runs in parallel.
    @testset "n=$n, default arguments, precisions=$P" for (n, P) in test_cases((:n, nothing), ((520, DataType[Float16, Float32]),
            (800, DataType[Float16, Float16, Float32]), (1600, DataType[Float16, Float16, Float32]), (3200, DataType[Float16, Float16, Float32])))
        A0 = lu_spd(Float32, n)
        A = FullMixedPrec(mxp_on(AT, copy(A0)); precisions=P)
        lu_recursive_mxp!(A)
        @test mxp_lu_backward_error(reconstruct_matrix(A), Float64.(A0)) <= mxp_tol(Float16, n)
    end

    @testset "two large Float32 scales do not overflow the trailing update, $TL leaf" for TL in backend_types(AT, (Float32, Float64))
        n = 8
        A0 = TL.(mxp_rand(Float64, n, n) .* 2.0e24 + 1.0e27I)
        A = FullMixedPrec(mxp_on(AT, copy(A0)); precisions=DataType[Float16, TL])
        @test isinf(A.A21_scale * A.A12_scale)
        if TL === Float32   # B49: the product of the two scales, about 1e44, overflows a Float32 leaf's GEMM alpha.
            @test_broken (try lu_recursive_mxp!(A, 4); mxp_lu_backward_error(reconstruct_matrix(A), Float64.(A0)) <= mxp_tol(Float16, n) catch e; e isa ArgumentError || rethrow(); false end)
            continue
        end
        lu_recursive_mxp!(A, 4)
        R = reconstruct_matrix(A)
        @test all(isfinite, Array(R))
        @test mxp_lu_backward_error(R, Float64.(A0)) <= mxp_tol(Float16, n)
    end

    # The factors of a scaled leaf are its stored values times the scale; read directly, as U is past floatmax(Float32) here.
    supports_float64(AT) && @testset "a leaf stored with a scale factor" begin
        A0 = fill(1.0e39, 4, 4) + 1.0e40I
        A = FullMixedPrec(mxp_on(AT, copy(A0)); precisions=DataType[Float32])
        @test A.Base_scale != 1
        lu_recursive_mxp!(A)
        F = Float64.(Array(A.Base)) .* A.Base_scale
        @test mxp_lu_backward_error(F, A0) <= mxp_tol(Float32, 4)
    end

    # The LU of transpose(A) is not A's factors stored another way: refused, A unchanged.
    @testset "transpose(A) throws ArgumentError, $f" for f in (transpose, adjoint)
        T = supports_float64(AT) ? Float64 : Float32
        A = FullMixedPrec(mxp_on(AT, mxp_diagdom(T, 16)); precisions=DataType[Float16, T])
        R0 = Array(reconstruct_matrix(A))
        @test_throws ArgumentError lu_recursive_mxp!(f(A))
        @test_throws ArgumentError lu_recursive_mxp!(f(A), 8)
        @test Array(reconstruct_matrix(A)) == R0
    end

    # A zero pivot in A11 or A22 throws ZeroPivotException, as lu!(A, NoPivot()) does.
    @testset "a zero pivot throws ZeroPivotException, in $place" for place in ("A11", "A22")
        P = DataType[Float16, Float32, supports_float64(AT) ? Float64 : Float32]
        Z = Matrix(one(P[end])I, 16, 16) + P[end](0.01) .* mxp_rand(P[end], 16, 16)
        if place == "A11"
            Z[1, 1] = 0
        else
            Z[9, 9] = 0
            Z[9, 1:8] .= 0
            Z[1:8, 9] .= 0
        end
        A = FullMixedPrec(mxp_on(AT, Z); precisions=P)
        @test_throws LinearAlgebra.ZeroPivotException lu_recursive_mxp!(A, 4)
        e = try lu_recursive_mxp!(FullMixedPrec(mxp_on(AT, Z); precisions=P), 4) catch err; err end
        @test e isa LinearAlgebra.ZeroPivotException && e.info == (place == "A11" ? 1 : 9)
    end
end

@testset "the dense method still takes a dense matrix [$name]" for (name, AT, _) in MXP_CUDA_BACKENDS
    @test lu_recursive!(mxp_on(AT, mxp_rand(Float32, 4, 4) + 8I), 2) isa AT
end

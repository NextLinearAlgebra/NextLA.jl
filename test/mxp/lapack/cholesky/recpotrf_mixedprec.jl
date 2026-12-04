# potrf_recursive! over a SymmMixedPrec container (src/mxp/lapack/cholesky/recpotrf_mixedprec.jl). Helpers: test/setup/mxp.jl.

test_params(n = "order of A", block = "block size of the leaf Cholesky")   # the number options it takes (--params)

const MXP_POTRF_PRECISIONS = (DataType[Float32], DataType[Float32, Float32], DataType[Float16, Float32],
                              DataType[Float16, Float32, Float64],
                              DataType[Float16, Float16, Float32, Float64])

# The dense factor of a factored container: its uplo triangle, zeros in the other.
_mxp_factor(A) = reconstruct_matrix(TriMixedPrec(A))

# A signed SPD matrix: R*R' + n*I with R of random signs.
_mxp_potrf_spd(T, n) = (R = mxp_rand(T, n, n); S = R * R' + T(n) * I; (S + S') / 2)

# A precision list with Float32 for Float64 on a device without Float64.
_mxp_potrf_list(AT, P) = supports_float64(AT) ? P : DataType[T === Float64 ? Float32 : T for T in P]

# Relative error of the factored off-diagonal block of the host container H against a Float64 solve
# with its stored first leaf; B0 is the block (times its scale) before the call.
function _mxp_offdiag_err(H, B0)
    L11 = Float64.(H.A11.Base)
    L21 = Float64.(H.OffDiag) * H.OffDiag_scale
    ref = H.uplo == 'L' ? B0 / LowerTriangular(L11)' : UpperTriangular(L11)' \ B0
    return norm(L21 - ref) / norm(ref)
end

# Cases run on the CPU and on each GPU backend, read through a host copy of the container.
function _mxp_potrf_more(name, AT)
    supports_float64(AT) && @testset "a leaf stored with a scale factor throws" begin
        A = SymmMixedPrec(mxp_on(AT, 1.0e39 * ones(4, 4) + 1.0e40I), 'L'; precisions=DataType[Float32])
        @test A.Base_scale != 1
        @test_throws ArgumentError potrf_recursive!(A)
    end

    # Metal refuses potrf! and oneAPI has none, so the leaves cannot be factored there.
    if !has_device_potrf(name)
        @testset "no device potrf! for the leaves throws ArgumentError" begin
            @test_throws ArgumentError potrf_recursive!(SymmMixedPrec(AT(Matrix(1.0f0I, 8, 8)), 'L'; precisions=DataType[Float32]))
        end
        return
    end

    # Signed SPD input; on a device without Float64 the lists take Float32 for it.
    @testset "$S input, precisions=$P, uplo=$uplo, n=$n, block_size=$bs" for P in map(P -> _mxp_potrf_list(AT, P), test_precisions(MXP_POTRF_PRECISIONS)),
            S in backend_types(AT, (Float16, Float32, Float64)), uplo in test_flags(:uplo, ('L', 'U')),
            n in test_values(:n, AT === Array ? (13, 32, 40, 64) : (13, 64)), bs in test_values(:block, (8,))
        A0 = _mxp_potrf_spd(S, n)
        A = SymmMixedPrec(mxp_on(AT, copy(A0)), uplo; precisions=P)
        @test potrf_recursive!(A, bs) === A
        F = _mxp_factor(mxp_host(A))
        @test uplo == 'L' ? istril(F) : istriu(F)
        @test mxp_chol_backward_error(F, Float64.(A0), uplo) <= mxp_tol(mxp_narrowest(P), n)
        if AT !== Array
            # The blocks stay on the device, and the factor rebuilt there equals the host's.
            @test (A.Base === nothing ? A.OffDiag : A.Base) isa AT
            @test Array(_mxp_factor(A)) == F
        end
    end

    # Big sizes and multiples with the default block size (POTRF_BLOCK_SIZE).
    @testset "n=$n, default block size, uplo=$uplo" for n in test_values(:n, (800, 1600, 3200)), uplo in test_flags(:uplo, ('L', 'U'))
        d = rand((-1, 1), n)
        A0 = mxp_spd(Float32, n) .* (d * d')   # off-diagonal blocks carry the norm, so a missing update shows
        A = SymmMixedPrec(mxp_on(AT, copy(A0)), uplo; precisions=DataType[Float16, Float16, Float32])
        potrf_recursive!(A)
        @test mxp_chol_backward_error(_mxp_factor(mxp_host(A)), Float64.(A0), uplo) <= mxp_tol(Float16, n)
    end

    @testset "n=$n, uplo=$uplo" for n in (1, 2), uplo in test_flags(:uplo, ('L', 'U'))
        A0 = mxp_spd(Float32, n)
        A = SymmMixedPrec(mxp_on(AT, copy(A0)), uplo; precisions=DataType[Float16, Float32])
        potrf_recursive!(A, 8)
        @test mxp_chol_backward_error(_mxp_factor(mxp_host(A)), Float64.(A0), uplo) <= mxp_tol(Float16, n)
    end

    # Condition numbers 1e3 and 1e4 with Float16 off-diagonal blocks: the backward error still meets the bound.
    @testset "condition number $c, $S input, uplo=$uplo" for c in (1e3, 1e4), S in backend_types(AT, (Float32,)),
            uplo in test_flags(:uplo, ('L', 'U'))
        n = 64
        A0 = spd(S, n; cond=c)
        A = SymmMixedPrec(mxp_on(AT, copy(A0)), uplo; precisions=DataType[Float16, Float32])
        potrf_recursive!(A, 8)
        @test mxp_chol_backward_error(_mxp_factor(mxp_host(A)), Float64.(A0), uplo) <= mxp_tol(Float16, n)
    end

    # The factor is read through TriMixedPrec(A); reconstruct_matrix mirrors it into both triangles.
    @testset "the factor is read through TriMixedPrec, $S input, uplo=$uplo" for S in backend_types(AT, (Float32,)),
            uplo in test_flags(:uplo, ('L', 'U'))
        A = SymmMixedPrec(mxp_on(AT, mxp_spd(S, 16)), uplo; precisions=_mxp_potrf_list(AT, DataType[Float32, Float64]))
        potrf_recursive!(A)
        H = mxp_host(A)
        F, R = _mxp_factor(H), reconstruct_matrix(H)
        @test mxp_tri(uplo, R) == F
        @test R == transpose(R)
    end

    # An off-diagonal block stored with a scale: the solve runs on the stored values and the scale carries through.
    @testset "a scaled off-diagonal block, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        S = 1.0f6 * mxp_spd(Float32, 16)
        A = SymmMixedPrec(mxp_on(AT, copy(S)), uplo; precisions=DataType[Float16, Float32])
        @test A.OffDiag_scale != 1
        potrf_recursive!(A, 4)
        @test mxp_chol_backward_error(_mxp_factor(mxp_host(A)), Float64.(S), uplo) <= mxp_tol(Float16, 16)
    end

    # Graded input: the solved block passes floatmax(Float16) and is stored with its scale raised.
    @testset "a solve past floatmax(Float16) raises the scale, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        D = Diagonal(Float32[fill(1.0f-3, 4); fill(1.0f6, 4)])
        S = D * mxp_spd(Float32, 8) * D
        A = SymmMixedPrec(mxp_on(AT, copy(S)), uplo; precisions=DataType[Float16, Float32])
        @test A.OffDiag_scale == 1
        potrf_recursive!(A, 2)
        F = _mxp_factor(mxp_host(A))
        @test A.OffDiag_scale > 1
        @test all(isfinite, F)
        @test mxp_chol_backward_error(F, Float64.(S), uplo) <= mxp_tol(Float16, 8)
    end

    # Per block with Float16 off-diagonal blocks: solved in Float32 and rounded once; the first leaf factored in Float32.
    @testset "per-block accuracy, uplo=$uplo, n=$n" for uplo in test_flags(:uplo, ('L', 'U')),
            n in test_values(:n, (16, 64); valid = n -> n >= 2 || "needs an off-diagonal block")
        A0 = _mxp_potrf_spd(Float32, n)
        A = SymmMixedPrec(mxp_on(AT, copy(A0)), uplo; precisions=DataType[Float16, Float32])
        n1 = A.A11.n
        B0 = Float64.(Array(A.OffDiag)) * A.OffDiag_scale
        potrf_recursive!(A, 8)
        H = mxp_host(A)
        @test _mxp_offdiag_err(H, B0) <= mxp_u(Float16) + mxp_tol(Float32, n1)
        @test mxp_chol_backward_error(H.A11.Base, Float64.(A0[1:n1, 1:n1]), uplo) <= mxp_tol(Float32, n1)
    end

    # Too ill-conditioned for its Float16 blocks: PosDefException or a factor within the bound, never NaN.
    @testset "condition number $c fails cleanly, uplo=$uplo" for c in (1e5, 1e8), uplo in test_flags(:uplo, ('L', 'U'))
        S = spd(Float32, 64; cond=c)
        A = SymmMixedPrec(mxp_on(AT, copy(S)), uplo; precisions=DataType[Float16, Float32])
        @test (try
            potrf_recursive!(A, 8)
            mxp_chol_backward_error(_mxp_factor(mxp_host(A)), Float64.(S), uplo) <= mxp_tol(Float16, 64)
        catch e
            e isa PosDefException
        end)
    end

    # A matrix that is not positive definite throws PosDefException, from a small leaf or the dense recursion.
    @testset "a matrix that is not positive definite throws, uplo=$uplo, block_size=$bs" for uplo in test_flags(:uplo, ('L', 'U')),
            bs in (2, 4096)
        P = _mxp_potrf_list(AT, DataType[Float32, Float64])
        A = SymmMixedPrec(mxp_on(AT, -Matrix{P[end]}(I, 8, 8)), uplo; precisions=P)
        @test_throws PosDefException potrf_recursive!(A, bs)
    end

    # A leaf of A22 that is not positive definite throws; its info counts in the whole matrix.
    @testset "not positive definite further down throws, uplo=$uplo, block_size=$bs" for uplo in test_flags(:uplo, ('L', 'U')),
            bs in (2, 4096)
        S = Matrix(1.0f0I, 16, 16)
        S[16, 16] = -1
        P = _mxp_potrf_list(AT, DataType[Float16, Float32, Float64])
        @test_throws PosDefException potrf_recursive!(SymmMixedPrec(mxp_on(AT, S), uplo; precisions=P), bs)
        e = try potrf_recursive!(SymmMixedPrec(mxp_on(AT, S), uplo; precisions=P), bs) catch err; err end
        @test e.info == 16
    end

    # A Schur complement that is not positive definite ([I 2I; 2I I]) throws at its first row, info 9.
    @testset "a Schur complement that is not positive definite throws, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        P = _mxp_potrf_list(AT, DataType[Float32, Float64])
        S = kron(P[end][1 2; 2 1], Matrix{P[end]}(I, 8, 8))
        @test_throws PosDefException potrf_recursive!(SymmMixedPrec(mxp_on(AT, S), uplo; precisions=P), 2)
        e = try potrf_recursive!(SymmMixedPrec(mxp_on(AT, S), uplo; precisions=P), 2) catch err; err end
        @test e.info == 9
    end

    # A scaled leaf below the top level throws, after A11 is factored and A22 updated.
    supports_float64(AT) && @testset "a leaf of A22 stored with a scale factor throws, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        D = Diagonal([fill(1.0, 4); fill(1.0e20, 4)])
        A = SymmMixedPrec(mxp_on(AT, D * mxp_spd(Float64, 8) * D), uplo; precisions=DataType[Float32, Float32])
        @test A.A22.Base_scale != 1
        @test_throws ArgumentError potrf_recursive!(A, 2)
    end

    # Source issue B9: tiny values in Float16 blocks are never scaled up, so the factor is wrong with no exception.
    @testset "tiny values in Float16 blocks, uplo=$uplo" for uplo in test_flags(:uplo, ('L',))
        S = 1.0f-8 * mxp_spd(Float32, 16)
        A = SymmMixedPrec(mxp_on(AT, copy(S)), uplo; precisions=DataType[Float16, Float32])
        @test_broken (try
            potrf_recursive!(A, 4)
            mxp_chol_backward_error(_mxp_factor(mxp_host(A)), Float64.(S), uplo) <= mxp_tol(Float16, 16)
        catch
            false
        end)
    end

    # Source issue (B49 pattern): the update alpha -(scale^2) rounds to -Inf in Float32, so a PD matrix throws.
    @testset "an off-diagonal scale past sqrt(floatmax(Float32)), uplo=$uplo" for uplo in test_flags(:uplo, ('L',))
        R = randn(16, 16)
        C = R * R' + 16I
        d = 1 ./ sqrt.(diag(C))
        D = [fill(1.0e6, 8); fill(1.5e19, 8)]
        A0 = Float32.(D .* (d .* C .* d') .* D')
        A = SymmMixedPrec(mxp_on(AT, copy(A0)), uplo; precisions=DataType[Float16, Float32])
        @test Float64(A.OffDiag_scale)^2 > floatmax(Float32)
        @test_broken (try
            potrf_recursive!(A, 4)
            mxp_chol_backward_error(_mxp_factor(mxp_host(A)), Float64.(A0), uplo) <= mxp_tol(Float16, 16)
        catch
            false
        end)
    end

    # Source issue B9, uniform scaling: the scale is only raised, so the stored Float16 L21 underflows.
    @testset "a uniformly scaled matrix, uplo=$uplo" for uplo in test_flags(:uplo, ('L',))
        A0 = Float32.(1.0e20 * mxp_spd(Float64, 16))
        A = SymmMixedPrec(mxp_on(AT, copy(A0)), uplo; precisions=DataType[Float16, Float32])
        B0 = Float64.(Array(A.OffDiag)) * A.OffDiag_scale
        @test_broken (try
            potrf_recursive!(A, 4)
            _mxp_offdiag_err(mxp_host(A), B0) <= mxp_u(Float16) + mxp_tol(Float32, 8)
        catch
            false
        end)
    end
end

cpu_wanted() && @testset "POTRF_RECURSIVE mixed precision [CPU]" begin
    @testset "block_size 0 and an all-zero matrix throw, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
        @test_throws ArgumentError potrf_recursive!(SymmMixedPrec(mxp_spd(Float64, 8), uplo; precisions=DataType[Float32, Float64]), 0)
        @test_throws PosDefException potrf_recursive!(SymmMixedPrec(zeros(8, 8), uplo; precisions=DataType[Float32, Float64]))
    end

    _mxp_potrf_more("CPU", Array)
end

# On a GPU: the factorization runs on the device and is checked on the CPU through a host copy.
@testset "POTRF_RECURSIVE mixed precision [$name]" for (name, AT, _) in filter(b -> b[1] != "CPU", MXP_BACKENDS)
    _mxp_potrf_more(name, AT)
end

# unified_rectrxm! with a mixed-precision A (src/mxp/blas/trsm/rectrxm_mixed.jl): solve and multiply.

test_params(n = "order of the triangle A")   # the number options it takes (--params)

# A triangle with O(1) diagonal and off-diagonal part, well conditioned with or without a unit diagonal.
function _mxp_trxm_matrix(T, n, uplo)
    S = mxp_tri(uplo, mxp_rand(T, n, n) ./ T(n))
    S[LinearAlgebra.diagind(S)] .= one(T) .+ rand(T, n)
    return S
end

_mxp_flip(c) = c == 'L' ? 'U' : 'L'

# The triangle uplo of A with another triangle of other values, so a FullMixedPrec of it has A12 ≠ transpose(A21).
function _mxp_trxm_full(A, uplo)
    Other = mxp_tri(_mxp_flip(uplo), 4 .* mxp_rand(eltype(A), size(A)...))
    Other[LinearAlgebra.diagind(Other)] .= 0
    return A + Other
end

function _mxp_trxm_container(kind, T, n, uplo, P, AT=Array)
    A = _mxp_trxm_matrix(T, n, uplo)
    kind === TriMixedPrec && return TriMixedPrec(mxp_on(AT, A), uplo; precisions=P)
    kind === SymmMixedPrec && return SymmMixedPrec(mxp_on(AT, A + transpose(A) - Diagonal(A)), uplo; precisions=P)
    return FullMixedPrec(mxp_on(AT, _mxp_trxm_full(A, uplo)); precisions=P)
end

# The triangle the routine reads, in Float64, from what the container stores.
_mxp_stored(Amp, uplo) = mxp_tri(uplo, Float64.(Array(reconstruct_matrix(Amp))))

function _mxp_trxm_err(side, uplo, trans, diag, func, alpha, Ad, X, B)
    if func == 'S'
        return mxp_trsm_backward_error(side, uplo, trans, diag, Ad, X, alpha .* Float64.(B))
    end
    return mxp_relerr(X, alpha .* mxp_trmm_reference(side, uplo, trans == 'C' ? 'T' : trans, diag, Ad, B))
end

# B48: on a GPU a transposed Float16 block meets a Float16 B in gemmEx!, which takes no Transpose there.
_mxp_trxm_b48(S, P, trans) = S === Float16 && Float16 in P && trans != 'N'

# B50: Metal and oneAPI refuse gemmEx!, which a split container's products take on a device with a Float16 block or B.
_mxp_trxm_b50(name, S, P, n) = name in ("Metal", "oneAPI") && n > 1 && length(P) > 1 && (S === Float16 || Float16 in P)

# f() for a B48 or B50 case, false when gemmEx! refuses it; run outside @test_broken, which counts any error as Broken.
function _mxp_trxm_gemmex(f)
    try
        return f()
    catch e
        e isa ArgumentError && occursin("gemmEx!", sprint(showerror, e)) || rethrow()
        return false
    end
end

cpu_wanted() && @testset "RECTRXM mixed [CPU]" begin
    @testset "$S input, $(nameof(kind)) uplo=$uplo side=$side func=$func trans=$trans diag=$diag precisions=$P" for
            kind in (TriMixedPrec, SymmMixedPrec, FullMixedPrec), uplo in test_flags(:uplo, ('L', 'U')), side in test_flags(:side, ('L', 'R')),
            func in ('S', 'M'), trans in test_flags(:trans, ('N', 'T')), diag in test_flags(:diag, ('N', 'U')),
            P in test_precisions((DataType[Float32, Float32], DataType[Float16, Float32], DataType[Float16, Float32, Float64])),
            S in test_types((Float16, Float32, Float64))
        n, m = 37, 5
        Amp = _mxp_trxm_container(kind, S, n, uplo, P)
        B = side == 'L' ? mxp_rand(S, n, m) : mxp_rand(S, m, n)
        X = copy(B)
        @test unified_rectrxm!(side, uplo, trans, diag, S(2), func, Amp, X) === X
        @test _mxp_trxm_err(side, uplo, trans, diag, func, 2.0, _mxp_stored(Amp, uplo), X, B) <=
              mxp_tol(mxp_narrowest(vcat(P, S)), n)
    end

    # All-Float64 containers are held to Float64 accuracy (the lists above all have a narrower block).
    @testset "Float64 accuracy, $(nameof(kind)) side=$side func=$func trans=$trans precisions=$P" for
            P in (DataType[Float64], DataType[Float64, Float64]), kind in (TriMixedPrec, FullMixedPrec),
            side in test_flags(:side, ('L', 'R')), func in ('S', 'M'), trans in test_flags(:trans, ('N', 'T', 'C'))
        n = 37
        Amp = _mxp_trxm_container(kind, Float64, n, 'L', P)
        B = side == 'L' ? mxp_rand(Float64, n, 5) : mxp_rand(Float64, 5, n)
        X = copy(B)
        unified_rectrxm!(side, 'L', trans, 'N', 2.0, func, Amp, X)
        @test _mxp_trxm_err(side, 'L', trans, 'N', func, 2.0, _mxp_stored(Amp, 'L'), X, B) <= mxp_tol(Float64, n)
    end

    # n = 300 with [Float32] and n = 600 with [Float16, Float32] give a leaf past the threshold 256; 1200 is the next multiple.
    @testset "$S input, n=$n, precisions=$P" for n in test_values(:n, (1, 2, 16, 64, 300, 600, 1200)),
            P in test_precisions((DataType[Float32], DataType[Float16, Float32], DataType[Float16, Float16, Float32, Float64])),
            S in test_types((Float16, Float32, Float64))
        for side in test_flags(:side, ('L', 'R')), func in ('S', 'M')
            Amp = _mxp_trxm_container(TriMixedPrec, S, n, 'L', P)
            B = side == 'L' ? mxp_rand(S, n, 3) : mxp_rand(S, 3, n)
            X = copy(B)
            unified_rectrxm!(side, 'L', 'N', 'N', one(S), func, Amp, X)
            @test _mxp_trxm_err(side, 'L', 'N', 'N', func, 1.0, _mxp_stored(Amp, 'L'), X, B) <=
                  mxp_tol(mxp_narrowest(vcat(P, S)), n)
        end
    end

    # B with no columns (side 'L') or no rows (side 'R').
    @testset "an empty $S B, side=$side func=$func" for S in test_types((Float32,)),
            side in test_flags(:side, ('L', 'R')), func in ('S', 'M')
        Amp = _mxp_trxm_container(TriMixedPrec, Float32, 37, 'L', DataType[Float16, Float32])
        X = side == 'L' ? zeros(S, 37, 0) : zeros(S, 0, 37)
        @test unified_rectrxm!(side, 'L', 'N', 'N', one(S), func, Amp, X) === X
    end

    # B of another type than the container: wider, narrower, and a transposed narrow block.
    @testset "B $TB with precisions=$P, trans=$trans" for (TB, P) in
            ((Float64, DataType[Float16, Float32]), (Float64, DataType[Float32, Float32]),
             (Float32, DataType[Float64, Float64]), (Float32, DataType[Float16, Float64])),
            trans in test_flags(:trans, ('N', 'T'))
        n = 37
        Amp = _mxp_trxm_container(TriMixedPrec, P[end], n, 'L', P)
        for side in test_flags(:side, ('L', 'R')), func in ('S', 'M')
            B = side == 'L' ? mxp_rand(TB, n, 4) : mxp_rand(TB, 4, n)
            X = copy(B)
            unified_rectrxm!(side, 'L', trans, 'N', one(TB), func, Amp, X)
            @test eltype(X) === TB
            @test _mxp_trxm_err(side, 'L', trans, 'N', func, 1.0, _mxp_stored(Amp, 'L'), X, B) <=
                  mxp_tol(mxp_narrowest(vcat(P, TB)), n)
        end
    end

    # A Float16 B keeps its type: leaves run in Float32 and round to B's type.
    @testset "B Float16, func=$func" for func in ('S', 'M')
        n = 37
        Amp = _mxp_trxm_container(TriMixedPrec, Float32, n, 'L', DataType[Float16, Float32])
        B = Float16.(mxp_rand(Float64, n, 4))
        X = copy(B)
        unified_rectrxm!('L', 'L', 'N', 'N', one(Float16), func, Amp, X)
        @test eltype(X) === Float16
        @test _mxp_trxm_err('L', 'L', 'N', 'N', func, 1.0, _mxp_stored(Amp, 'L'), X, B) <= mxp_tol(Float16, n)
    end

    # B a strided view of a larger matrix: the view is solved and nothing else changes.
    @testset "B a strided view" begin
        n = 37
        Amp = _mxp_trxm_container(TriMixedPrec, Float32, n, 'L', DataType[Float16, Float32])
        Bbig = mxp_rand(Float32, 2n, 8)
        B0 = copy(Bbig)
        Bv = view(Bbig, 1:2:2n-1, 2:2:8)
        unified_rectrxm!('L', 'L', 'N', 'N', 1f0, 'S', Amp, Bv)
        @test _mxp_trxm_err('L', 'L', 'N', 'N', 'S', 1.0, _mxp_stored(Amp, 'L'), Bv, B0[1:2:2n-1, 2:2:8]) <=
              mxp_tol(Float16, n)
        @test Bbig[2:2:2n, :] == B0[2:2:2n, :] && Bbig[:, 1:2:7] == B0[:, 1:2:7]
    end

    # B the transpose of a matrix.
    @testset "B the $w of a $S matrix, func=$func" for S in test_types((Float32,)), w in (transpose,), func in ('S',)
        n = 37
        Amp = _mxp_trxm_container(TriMixedPrec, Float32, n, 'L', DataType[Float16, Float32])
        B0 = mxp_rand(S, 3, n)
        X = w(copy(B0))
        @test unified_rectrxm!('L', 'L', 'N', 'N', one(S), func, Amp, X) === X
        @test _mxp_trxm_err('L', 'L', 'N', 'N', func, 1.0, _mxp_stored(Amp, 'L'), X, w(B0)) <= mxp_tol(Float16, n)
    end

    # B46: a complex B through a real split container reaches quantize, which has no complex method.
    @testset "a $S B through a real container, func=$func" for S in test_types((ComplexF32,)), func in ('S',)
        n = 37
        Amp = _mxp_trxm_container(TriMixedPrec, Float32, n, 'L', DataType[Float16, Float32])
        B = mxp_rand(S, n, 3)
        @test_broken (try X = unified_rectrxm!('L', 'L', 'N', 'N', one(S), func, Amp, copy(B))
                          maximum(f -> _mxp_trxm_err('L', 'L', 'N', 'N', func, 1.0, _mxp_stored(Amp, 'L'), f(X), f(B)),
                                  (real, imag)) <= mxp_tol(Float16, n)
                      catch; false end)
    end

    @testset "a zero B, func=$func" for func in ('S', 'M')
        Amp = _mxp_trxm_container(TriMixedPrec, Float32, 37, 'L', DataType[Float16, Float32])
        X = zeros(Float32, 37, 3)
        unified_rectrxm!('L', 'L', 'N', 'N', 1f0, func, Amp, X)
        @test iszero(X)
    end

    # A diagonal A: the off-diagonal blocks are zero, so the result is exact.
    @testset "a diagonal A, func=$func" for func in ('S', 'M')
        d = 1f0 .+ rand(Float32, 37)
        Amp = TriMixedPrec(Matrix(Diagonal(d)), 'L'; precisions=DataType[Float16, Float32])
        B = mxp_rand(Float32, 37, 3)
        X = copy(B)
        unified_rectrxm!('L', 'L', 'N', 'N', 1f0, func, Amp, X)
        @test X == (func == 'S' ? Diagonal(d) \ B : Diagonal(d) * B)
    end

    @testset "a NaN in B stays in its column" begin
        Amp = _mxp_trxm_container(TriMixedPrec, Float32, 37, 'L', DataType[Float16, Float32])
        X = mxp_rand(Float32, 37, 2)
        X[2, 1] = NaN32
        unified_rectrxm!('L', 'L', 'N', 'N', 1f0, 'S', Amp, X)
        @test isnan(X[2, 1]) && all(isfinite, X[:, 2])
    end

    # A zero on the diagonal gives a non-finite result, not an error (BLAS ?trsm does no singularity test).
    @testset "a singular A" begin
        A = _mxp_trxm_matrix(Float32, 37, 'L')
        A[3, 3] = 0
        Amp = TriMixedPrec(A, 'L'; precisions=DataType[Float16, Float32])
        X = mxp_rand(Float32, 37, 3)
        unified_rectrxm!('L', 'L', 'N', 'N', 1f0, 'S', Amp, X)
        @test !all(isfinite, X)
    end

    # O(1) off-diagonal entries and a diagonal in [-0.5, 1.5]: ill-conditioned, the solve stays backward stable.
    @testset "an ill-conditioned triangle, uplo=$uplo, n=$n" for uplo in test_flags(:uplo, ('L', 'U')),
            n in test_values(:n, (64,); valid = n -> n <= 64 || "a random O(1) triangle's solution overflows Float32 past n = 64")
        A = mxp_tri(uplo, mxp_rand(Float32, n, n)) + 0.5f0I
        Amp = TriMixedPrec(A, uplo; precisions=DataType[Float16, Float32])
        B = mxp_rand(Float32, n, 3)
        X = copy(B)
        unified_rectrxm!('L', uplo, 'N', 'N', 1f0, 'S', Amp, X)
        @test _mxp_trxm_err('L', uplo, 'N', 'N', 'S', 1.0, _mxp_stored(Amp, uplo), X, B) <= mxp_tol(Float16, n)
    end

    @testset "scaled off-diagonal blocks, func=$func" for func in ('S', 'M')
        n, m = 16, 4
        A = mxp_tri('L', mxp_rand(Float32, n, n)) .* 1f5 + 1f6I
        Amp = TriMixedPrec(A, 'L'; precisions=DataType[Float16, Float32])
        @test Amp.OffDiag_scale != 1
        B = mxp_rand(Float32, n, m)
        X = copy(B)
        unified_rectrxm!('L', 'L', 'N', 'N', 1f0, func, Amp, X)
        @test _mxp_trxm_err('L', 'L', 'N', 'N', func, 1.0, _mxp_stored(Amp, 'L'), X, B) <= mxp_tol(Float16, n)
    end

    @testset "a scaled leaf, func=$func" for func in ('S', 'M')
        n, m = 16, 4
        A = mxp_tri('L', mxp_rand(Float64, n, n)) .* 1.0e39 + 2.0e39I
        Amp = TriMixedPrec(A, 'L'; precisions=DataType[Float32])
        @test Amp.Base_scale != 1
        B = mxp_rand(Float64, n, m)
        X = copy(B)
        unified_rectrxm!('L', 'L', 'N', 'N', 1.0, func, Amp, X)
        Ad = tril(Float64.(Amp.Base) .* Amp.Base_scale)
        @test _mxp_trxm_err('L', 'L', 'N', 'N', func, 1.0, Ad, X, B) <= mxp_tol(Float32, n)
    end

    # diag 'U' with a scaled leaf: the stored unit diagonal stands for the scale, not 1 (src :143-148), so the result is wrong.
    @testset "diag U with a scaled leaf, $(nameof(kind)) side=$side func=$func" for kind in (TriMixedPrec, FullMixedPrec),
            side in test_flags(:side, ('L',)), func in ('S',)
        n, P = kind === TriMixedPrec ? (8, DataType[Float32]) : (37, DataType[Float16, Float32])
        A = _mxp_trxm_matrix(Float64, n, 'L')
        A[LinearAlgebra.diagind(A)] .= 1e39
        Amp = kind === TriMixedPrec ? TriMixedPrec(A, 'L'; precisions=P) : FullMixedPrec(_mxp_trxm_full(A, 'L'); precisions=P)
        B = side == 'L' ? mxp_rand(Float64, n, 3) : mxp_rand(Float64, 3, n)
        X = copy(B)
        unified_rectrxm!(side, 'L', 'N', 'U', 1.0, func, Amp, X)
        @test_broken _mxp_trxm_err(side, 'L', 'N', 'U', func, 1.0, _mxp_stored(Amp, 'L'), X, B) <= mxp_tol(mxp_narrowest(P), n)
    end

    @testset "a multiply that overflows gives Inf, not floatmax" begin
        Amp = TriMixedPrec(Matrix(1.0e39I, 4, 4), 'L'; precisions=DataType[Float32])
        @test Amp.Base_scale != 1
        B = fill(1f34, 4, 2)
        unified_rectrxm!('L', 'L', 'N', 'N', 1, 'M', Amp, B)
        @test all(isinf, B)
    end

    # A Float64 B of ~1e42 overflows the Float32 partial product through a narrow off-diagonal block (Float32-range limit).
    @testset "a large Float64 B through a narrow off-diagonal block, precisions=$P, B×$c, func=$func" for
            P in (DataType[Float16, Float64],), c in (1e42,), func in ('S', 'M')
        Amp = TriMixedPrec(tril(rand(8, 8)) + 8I, 'L'; precisions=P)
        B = c .* mxp_rand(Float64, 8, 2)
        @test_broken (try X = unified_rectrxm!('L', 'L', 'N', 'N', 1.0, func, Amp, copy(B))
                          all(isfinite, X) && _mxp_trxm_err('L', 'L', 'N', 'N', func, 1.0, _mxp_stored(Amp, 'L'), X, B) <= mxp_tol(P[1], 8)
                      catch; false end)
    end

    # A non-finite source is converted as it is, not quantized (which would throw).
    @testset "a non-finite B through a narrow off-diagonal block" begin
        Amp = _mxp_trxm_container(TriMixedPrec, Float32, 8, 'L', DataType[Float16, Float32])
        B = mxp_rand(Float32, 8, 2)
        B[2, 1] = Inf32
        unified_rectrxm!('L', 'L', 'N', 'N', 1f0, 'M', Amp, B)
        @test !isfinite(B[2, 1]) && all(isfinite, B[:, 2])
    end

    # An off-diagonal product keeps B values past floatmax(Float16) through a scaled copy; O(1) off-diagonal entries so the update shows.
    @testset "an off-diagonal product keeps B values past floatmax(Float16), func=$func" for func in ('S', 'M')
        n = 16
        A = mxp_tri('L', mxp_rand(Float32, n, n))
        A[LinearAlgebra.diagind(A)] .= 2 .+ rand(Float32, n)
        Amp = TriMixedPrec(A, 'L'; precisions=DataType[Float16, Float32])
        B = 1.0f6 .* mxp_rand(Float32, n, 3)
        X = copy(B)
        unified_rectrxm!('L', 'L', 'N', 'N', 1f0, func, Amp, X)
        @test all(isfinite, X)
        @test _mxp_trxm_err('L', 'L', 'N', 'N', func, 1.0, _mxp_stored(Amp, 'L'), X, B) <= mxp_tol(Float16, n)
    end

    @testset "the form without diag takes 'N', $(nameof(kind))" for kind in (TriMixedPrec, FullMixedPrec)
        Amp = _mxp_trxm_container(kind, Float32, 16, 'L', DataType[Float32, Float32])
        B = mxp_rand(Float32, 16, 3)
        B1, B2 = copy(B), copy(B)
        unified_rectrxm!('L', 'L', 'N', 1f0, 'S', Amp, B1)
        unified_rectrxm!('L', 'L', 'N', 'N', 1f0, 'S', Amp, B2)
        @test B1 == B2
    end

    # The transpose of a container is refused (pass trans = 'T'), and a B that does not match A too, before B is touched.
    @testset "a transposed container and a mismatched B are refused" begin
        Amp = _mxp_trxm_container(TriMixedPrec, Float32, 16, 'L', DataType[Float16, Float32])
        B = mxp_rand(Float32, 16, 3)
        msg = ArgumentError("unified_rectrxm!: pass the container itself, not its transpose, with trans flipped and uplo = A.uplo")
        @test_throws msg unified_rectrxm!('L', 'U', 'N', 'N', 1f0, 'S', transpose(Amp), copy(B))
        @test_throws msg unified_rectrxm!('L', 'U', 'N', 1f0, 'S', transpose(Amp), copy(B))
        X = mxp_rand(Float32, 17, 3); X0 = copy(X)
        @test_throws DimensionMismatch unified_rectrxm!('L', 'L', 'N', 'N', 1f0, 'S', Amp, X)
        @test X == X0
        @test_throws DimensionMismatch unified_rectrxm!('R', 'L', 'N', 'N', 1f0, 'M', Amp, mxp_rand(Float32, 3, 15))
    end

    @testset "uplo must be A.uplo for a triangular or symmetric container" begin
        Tri = _mxp_trxm_container(TriMixedPrec, Float32, 16, 'L', DataType[Float32, Float32])
        Sym = _mxp_trxm_container(SymmMixedPrec, Float32, 16, 'L', DataType[Float32, Float32])
        B = mxp_rand(Float32, 16, 3)
        @test_throws ArgumentError unified_rectrxm!('L', 'U', 'N', 'N', 1, 'S', Tri, copy(B))
        @test_throws ArgumentError unified_rectrxm!('R', 'U', 'T', 'N', 1, 'M', Tri, copy(B'))
        @test_throws ArgumentError unified_rectrxm!('L', 'U', 'N', 'N', 1, 'S', Sym, copy(B))
    end

    @testset "the flags are checked" begin
        Amp = _mxp_trxm_container(TriMixedPrec, Float32, 8, 'L', DataType[Float32])
        B = mxp_rand(Float32, 8, 2)
        @test_throws ArgumentError unified_rectrxm!('X', 'L', 'N', 'N', 1f0, 'S', Amp, B)
        @test_throws ArgumentError unified_rectrxm!('L', 'X', 'N', 'N', 1f0, 'S', Amp, B)
        @test_throws ArgumentError unified_rectrxm!('L', 'L', 'X', 'N', 1f0, 'S', Amp, B)
        @test_throws ArgumentError unified_rectrxm!('L', 'L', 'N', 'X', 1f0, 'S', Amp, B)
        @test_throws ArgumentError unified_rectrxm!('L', 'L', 'N', 'N', 1f0, 'X', Amp, B)
        X = unified_rectrxm!('L', 'L', 'T', 'N', 1f0, 'S', Amp, copy(B))
        @test unified_rectrxm!('l', 'l', 't', 'n', 1f0, 's', Amp, copy(B)) == X   # BLAS takes either case
    end
end

# On a GPU: solve and multiply run on the device and are checked on the CPU through a host copy.
@testset "RECTRXM mixed [$name]" for (name, AT, _) in filter(b -> b[1] != "CPU", MXP_BACKENDS)
    n = 37

    @testset "$S input, FullMixedPrec uplo=$uplo side=$side func=$func trans=$trans diag=$diag precisions=$P" for
            uplo in test_flags(:uplo, ('L', 'U')), side in test_flags(:side, ('L', 'R')), func in ('S', 'M'),
            trans in test_flags(:trans, ('N', 'T')), diag in test_flags(:diag, ('N', 'U')),
            P in test_precisions((DataType[Float32, Float32], DataType[Float16, Float32], DataType[Float16, Float32, Float64])),
            S in backend_types(AT, (Float16, Float32, Float64))
        supports_float64(AT) || Float64 ∉ P || continue
        Amp = _mxp_trxm_container(FullMixedPrec, S, n, uplo, P, AT)
        B = side == 'L' ? mxp_rand(S, n, 4) : mxp_rand(S, 4, n)
        X = AT(copy(B))
        tol = mxp_tol(mxp_narrowest(vcat(P, S)), n)
        if _mxp_trxm_b48(S, P, trans) || _mxp_trxm_b50(name, S, P, n)
            ok = _mxp_trxm_gemmex(() -> (unified_rectrxm!(side, uplo, trans, diag, S(2), func, Amp, X);
                                         _mxp_trxm_err(side, uplo, trans, diag, func, 2.0, _mxp_stored(Amp, uplo), X, B) <= tol))
            @test_broken ok
            continue
        end
        unified_rectrxm!(side, uplo, trans, diag, S(2), func, Amp, X)
        @test X isa AT
        @test _mxp_trxm_err(side, uplo, trans, diag, func, 2.0, _mxp_stored(Amp, uplo), X, B) <= tol
    end

    @testset "$S input, $(nameof(kind)) uplo=$uplo side=$side func=$func trans=$trans diag=$diag precisions=$P" for
            kind in (TriMixedPrec, SymmMixedPrec), uplo in test_flags(:uplo, ('L', 'U')), side in test_flags(:side, ('L', 'R')), func in ('S', 'M'),
            trans in test_flags(:trans, ('N', 'T')), diag in test_flags(:diag, ('N', 'U')),
            P in test_precisions((DataType[Float32, Float32], DataType[Float16, Float32], DataType[Float16, Float32, Float64])),
            S in backend_types(AT, (Float16, Float32, Float64))
        supports_float64(AT) || Float64 ∉ P || continue
        Amp = _mxp_trxm_container(kind, S, n, uplo, P, AT)
        B = side == 'L' ? mxp_rand(S, n, 4) : mxp_rand(S, 4, n)
        X = AT(copy(B))
        tol = mxp_tol(mxp_narrowest(vcat(P, S)), n)
        Ad = _mxp_stored(mxp_host(Amp), uplo)
        if _mxp_trxm_b48(S, P, trans) || _mxp_trxm_b50(name, S, P, n)
            ok = _mxp_trxm_gemmex(() -> (unified_rectrxm!(side, uplo, trans, diag, S(2), func, Amp, X);
                                         _mxp_trxm_err(side, uplo, trans, diag, func, 2.0, Ad, X, B) <= tol))
            @test_broken ok
            continue
        end
        unified_rectrxm!(side, uplo, trans, diag, S(2), func, Amp, X)
        @test X isa AT
        @test _mxp_trxm_err(side, uplo, trans, diag, func, 2.0, Ad, X, B) <= tol
    end

    # trans = 'C', unit diagonal, Float16 blocks at two levels, each container, on the device.
    @testset "$(nameof(kind)) uplo=$uplo side=$side trans=C diag=U, Float16 blocks" for
            kind in (TriMixedPrec, SymmMixedPrec, FullMixedPrec), uplo in test_flags(:uplo, ('L', 'U')), side in test_flags(:side, ('L', 'R'))
        P = DataType[Float16, Float16, Float32, supports_float64(AT) ? Float64 : Float32]
        T = P[end]
        A = _mxp_trxm_matrix(T, n, uplo)
        A = kind === TriMixedPrec ? A : A + transpose(A) - Diagonal(A)
        Amp = kind === FullMixedPrec ? FullMixedPrec(AT(A); precisions=P) : kind(AT(A), uplo; precisions=P)
        B = side == 'L' ? mxp_rand(T, n, 4) : mxp_rand(T, 4, n)
        X = AT(copy(B))
        tol = mxp_tol(Float16, n)
        if _mxp_trxm_b50(name, T, P, n)
            ok = _mxp_trxm_gemmex(() -> (unified_rectrxm!(side, uplo, 'C', 'U', T(2), 'S', Amp, X);
                                         _mxp_trxm_err(side, uplo, 'C', 'U', 'S', 2.0, _mxp_stored(mxp_host(Amp), uplo), X, B) <= tol))
            @test_broken ok
            continue
        end
        unified_rectrxm!(side, uplo, 'C', 'U', T(2), 'S', Amp, X)
        @test X isa AT
        @test _mxp_trxm_err(side, uplo, 'C', 'U', 'S', 2.0, _mxp_stored(mxp_host(Amp), uplo), X, B) <= tol
    end

    @testset "B a strided view of a device matrix, B $TB" for TB in backend_types(AT, (Float32, Float64))
        P = DataType[Float16, Float32, supports_float64(AT) ? Float64 : Float32]
        Amp = TriMixedPrec(AT(_mxp_trxm_matrix(P[end], n, 'L')), 'L'; precisions=P)
        Bbig = mxp_rand(TB, 2n, 8)
        D = AT(copy(Bbig))
        Ad = _mxp_stored(mxp_host(Amp), 'L')
        if _mxp_trxm_b50(name, TB, P, n)
            ok = _mxp_trxm_gemmex(() -> (unified_rectrxm!('L', 'L', 'N', 'N', one(TB), 'S', Amp, view(D, 1:2:2n-1, 2:2:8));
                                         _mxp_trxm_err('L', 'L', 'N', 'N', 'S', 1.0, Ad, Array(D)[1:2:2n-1, 2:2:8],
                                                       Bbig[1:2:2n-1, 2:2:8]) <= mxp_tol(Float16, n)))
            @test_broken ok
            continue
        end
        unified_rectrxm!('L', 'L', 'N', 'N', one(TB), 'S', Amp, view(D, 1:2:2n-1, 2:2:8))
        R = Array(D)
        @test _mxp_trxm_err('L', 'L', 'N', 'N', 'S', 1.0, Ad, R[1:2:2n-1, 2:2:8], Bbig[1:2:2n-1, 2:2:8]) <= mxp_tol(Float16, n)
        # B15: a Float16 block's product goes into a Float32 view through gemmEx! (CUDA copies such views; AMDGPU from reading).
        @test R[2:2:2n, :] == Bbig[2:2:2n, :] && R[:, 1:2:7] == Bbig[:, 1:2:7] broken=(TB === Float32 && name == "AMDGPU")
    end

    # B the transpose of a device matrix: the update's all(isfinite) and generic matmul index it scalar by scalar.
    @testset "B the $w of a device $S matrix, func=$func" for S in backend_types(AT, (Float32,)), w in (transpose,), func in ('S',)
        Amp = _mxp_trxm_container(TriMixedPrec, Float32, n, 'L', DataType[Float16, Float32], AT)
        B0 = mxp_rand(S, 3, n)
        X = w(AT(copy(B0)))
        @test_broken (try unified_rectrxm!('L', 'L', 'N', 'N', one(S), func, Amp, X)
                          _mxp_trxm_err('L', 'L', 'N', 'N', func, 1.0, _mxp_stored(mxp_host(Amp), 'L'), w(Array(parent(X))), w(B0)) <=
                          mxp_tol(Float16, n)
                      catch; false end)
    end

    # B46: a complex B through a real split container reaches quantize, which has no complex method.
    @testset "a $S B through a real container, func=$func" for S in backend_types(AT, (ComplexF32,)), func in ('S',)
        Amp = _mxp_trxm_container(TriMixedPrec, Float32, n, 'L', DataType[Float16, Float32], AT)
        B = mxp_rand(S, n, 3)
        @test_broken (try X = Array(unified_rectrxm!('L', 'L', 'N', 'N', one(S), func, Amp, AT(copy(B))))
                          maximum(f -> _mxp_trxm_err('L', 'L', 'N', 'N', func, 1.0, _mxp_stored(mxp_host(Amp), 'L'), f(X), f(B)),
                                  (real, imag)) <= mxp_tol(Float16, n)
                      catch; false end)
    end

    # All-Float64 containers are held to Float64 accuracy.
    supports_float64(AT) && @testset "Float64 accuracy, $(nameof(kind)) side=$side func=$func trans=$trans precisions=$P" for
            P in (DataType[Float64], DataType[Float64, Float64]), kind in (TriMixedPrec, FullMixedPrec),
            side in test_flags(:side, ('L', 'R')), func in ('S', 'M'), trans in test_flags(:trans, ('N', 'T'))
        Amp = _mxp_trxm_container(kind, Float64, n, 'L', P, AT)
        B = side == 'L' ? mxp_rand(Float64, n, 5) : mxp_rand(Float64, 5, n)
        X = AT(copy(B))
        unified_rectrxm!(side, 'L', trans, 'N', 2.0, func, Amp, X)
        @test X isa AT
        @test _mxp_trxm_err(side, 'L', trans, 'N', func, 2.0, _mxp_stored(mxp_host(Amp), 'L'), X, B) <= mxp_tol(Float64, n)
    end

    # n = 300 with [Float32] and n = 600 with [Float16, Float32] give a leaf past the threshold 256; 1200 is the next multiple.
    @testset "$S input, n=$n1, precisions=$P" for n1 in test_values(:n, (300, 600, 1200)),
            P in test_precisions((DataType[Float32], DataType[Float16, Float32])), S in backend_types(AT, (Float16, Float32, Float64))
        supports_float64(AT) || Float64 ∉ P || continue
        for side in test_flags(:side, ('L', 'R')), func in ('S', 'M')
            Amp = _mxp_trxm_container(TriMixedPrec, S, n1, 'L', P, AT)
            B = side == 'L' ? mxp_rand(S, n1, 3) : mxp_rand(S, 3, n1)
            X = AT(copy(B))
            tol = mxp_tol(mxp_narrowest(vcat(P, S)), n1)
            Ad = _mxp_stored(mxp_host(Amp), 'L')
            if _mxp_trxm_b50(name, S, P, n1)
                ok = _mxp_trxm_gemmex(() -> (unified_rectrxm!(side, 'L', 'N', 'N', one(S), func, Amp, X);
                                             _mxp_trxm_err(side, 'L', 'N', 'N', func, 1.0, Ad, X, B) <= tol))
                @test_broken ok
                continue
            end
            unified_rectrxm!(side, 'L', 'N', 'N', one(S), func, Amp, X)
            @test _mxp_trxm_err(side, 'L', 'N', 'N', func, 1.0, Ad, X, B) <= tol
        end
    end

    @testset "n=$n1" for n1 in (1, 2)
        T = supports_float64(AT) ? Float64 : Float32
        P = DataType[Float16, Float32]
        Amp = TriMixedPrec(AT(_mxp_trxm_matrix(T, n1, 'L')), 'L'; precisions=P)
        B = mxp_rand(T, n1, 3)
        X = AT(copy(B))
        Ad = _mxp_stored(mxp_host(Amp), 'L')
        if _mxp_trxm_b50(name, T, P, n1)
            ok = _mxp_trxm_gemmex(() -> (unified_rectrxm!('L', 'L', 'N', 'N', one(T), 'S', Amp, X);
                                         _mxp_trxm_err('L', 'L', 'N', 'N', 'S', 1.0, Ad, X, B) <= mxp_tol(Float16, n1)))
            @test_broken ok
            continue
        end
        unified_rectrxm!('L', 'L', 'N', 'N', one(T), 'S', Amp, X)
        @test _mxp_trxm_err('L', 'L', 'N', 'N', 'S', 1.0, Ad, X, B) <= mxp_tol(Float16, n1)
    end

    # B with no columns (side 'L') or no rows (side 'R').
    @testset "an empty $S B, side=$side func=$func" for S in backend_types(AT, (Float32,)),
            side in test_flags(:side, ('L', 'R')), func in ('S', 'M')
        P = DataType[Float16, Float32]
        Amp = _mxp_trxm_container(TriMixedPrec, Float32, n, 'L', P, AT)
        X = AT(side == 'L' ? zeros(S, n, 0) : zeros(S, 0, n))
        if _mxp_trxm_b50(name, S, P, n)
            ok = _mxp_trxm_gemmex(() -> unified_rectrxm!(side, 'L', 'N', 'N', one(S), func, Amp, X) === X)
            @test_broken ok
            continue
        end
        @test unified_rectrxm!(side, 'L', 'N', 'N', one(S), func, Amp, X) === X
    end

    # Off-diagonal blocks past floatmax(Float16), scaled at two levels, with signed values in Float32.
    @testset "scaled off-diagonal blocks, uplo=$uplo side=$side func=$func trans=$trans diag=$diag" for
            uplo in test_flags(:uplo, ('L', 'U')), side in test_flags(:side, ('L', 'R')), trans in test_flags(:trans, ('N', 'T')),
            (func, diag) in test_flags((nothing, :diag), (('S', 'N'), ('M', 'N'), ('M', 'U')))
        ns, P = 32, DataType[Float16, Float16, Float32]
        Amp = TriMixedPrec(AT(mxp_tri(uplo, mxp_rand(Float32, ns, ns)) .* 1f5 + 1f6I), uplo; precisions=P)
        @test Amp.OffDiag_scale != 1 && Amp.A11.OffDiag_scale != 1 && Amp.A22.OffDiag_scale != 1
        B = side == 'L' ? mxp_rand(Float32, ns, 3) : mxp_rand(Float32, 3, ns)
        X = AT(copy(B))
        Ad = _mxp_stored(mxp_host(Amp), uplo)
        if _mxp_trxm_b50(name, Float32, P, ns)
            ok = _mxp_trxm_gemmex(() -> (unified_rectrxm!(side, uplo, trans, diag, 2f0, func, Amp, X);
                                         _mxp_trxm_err(side, uplo, trans, diag, func, 2.0, Ad, X, B) <= mxp_tol(Float16, ns)))
            @test_broken ok
            continue
        end
        unified_rectrxm!(side, uplo, trans, diag, 2f0, func, Amp, X)
        @test _mxp_trxm_err(side, uplo, trans, diag, func, 2.0, Ad, X, B) <= mxp_tol(Float16, ns)
    end

    # A non-finite source is converted as it is, not quantized (which would throw).
    @testset "a non-finite B through a narrow off-diagonal block" begin
        P = DataType[Float16, Float32]
        Amp = _mxp_trxm_container(TriMixedPrec, Float32, 8, 'L', P, AT)
        B = mxp_rand(Float32, 8, 2)
        B[2, 1] = Inf32
        X = AT(B)
        if _mxp_trxm_b50(name, Float32, P, 8)
            ok = _mxp_trxm_gemmex(() -> (unified_rectrxm!('L', 'L', 'N', 'N', 1f0, 'M', Amp, X);
                                         R = Array(X); !isfinite(R[2, 1]) && all(isfinite, R[:, 2])))
            @test_broken ok
        else
            unified_rectrxm!('L', 'L', 'N', 'N', 1f0, 'M', Amp, X)
            R = Array(X)
            @test !isfinite(R[2, 1]) && all(isfinite, R[:, 2])
        end
    end

    # An off-diagonal product keeps B values past floatmax(Float16) through a scaled copy.
    @testset "an off-diagonal product keeps B values past floatmax(Float16), func=$func" for func in ('S', 'M')
        ns, P = 16, DataType[Float16, Float32]
        A = mxp_tri('L', mxp_rand(Float32, ns, ns))
        A[LinearAlgebra.diagind(A)] .= 2 .+ rand(Float32, ns)
        Amp = TriMixedPrec(AT(A), 'L'; precisions=P)
        B = 1.0f6 .* mxp_rand(Float32, ns, 3)
        X = AT(copy(B))
        Ad = _mxp_stored(mxp_host(Amp), 'L')
        if _mxp_trxm_b50(name, Float32, P, ns)
            ok = _mxp_trxm_gemmex(() -> (unified_rectrxm!('L', 'L', 'N', 'N', 1f0, func, Amp, X);
                                         _mxp_trxm_err('L', 'L', 'N', 'N', func, 1.0, Ad, X, B) <= mxp_tol(Float16, ns)))
            @test_broken ok
        else
            unified_rectrxm!('L', 'L', 'N', 'N', 1f0, func, Amp, X)
            @test all(isfinite, Array(X))
            @test _mxp_trxm_err('L', 'L', 'N', 'N', func, 1.0, Ad, X, B) <= mxp_tol(Float16, ns)
        end
    end

    # A leaf past floatmax(Float32) needs Float64 data.
    @testset "a scaled leaf, func=$func" for func in ('S', 'M')
        supports_float64(AT) || continue
        ns = 16
        Amp = TriMixedPrec(AT(mxp_tri('L', mxp_rand(Float64, ns, ns)) .* 1.0e39 + 2.0e39I), 'L'; precisions=DataType[Float32])
        @test Amp.Base_scale != 1
        B = mxp_rand(Float64, ns, 4)
        X = AT(copy(B))
        unified_rectrxm!('L', 'L', 'N', 'N', 1.0, func, Amp, X)
        Ad = tril(Float64.(Array(Amp.Base)) .* Amp.Base_scale)
        @test _mxp_trxm_err('L', 'L', 'N', 'N', func, 1.0, Ad, X, B) <= mxp_tol(Float32, ns)
    end

    # diag 'U' with a scaled leaf: the stored unit diagonal stands for the scale, not 1 (src :143-148); needs Float64 data.
    @testset "diag U with a scaled leaf, $(nameof(kind)) side=$side func=$func" for kind in (TriMixedPrec, FullMixedPrec),
            side in test_flags(:side, ('L',)), func in ('S',)
        supports_float64(AT) || continue
        ns, P = kind === TriMixedPrec ? (8, DataType[Float32]) : (37, DataType[Float16, Float32])
        A = _mxp_trxm_matrix(Float64, ns, 'L')
        A[LinearAlgebra.diagind(A)] .= 1e39
        Amp = kind === TriMixedPrec ? TriMixedPrec(AT(A), 'L'; precisions=P) : FullMixedPrec(AT(_mxp_trxm_full(A, 'L')); precisions=P)
        B = side == 'L' ? mxp_rand(Float64, ns, 3) : mxp_rand(Float64, 3, ns)
        X = AT(copy(B))
        unified_rectrxm!(side, 'L', 'N', 'U', 1.0, func, Amp, X)
        @test_broken _mxp_trxm_err(side, 'L', 'N', 'U', func, 1.0, _mxp_stored(mxp_host(Amp), 'L'), X, B) <= mxp_tol(mxp_narrowest(P), ns)
    end

    # A Float32 block wider than a Float16 B is rounded to Float16 before the product (recgemm.jl:59-61), so values past 65504 overflow.
    @testset "a Float32 block past floatmax(Float16) with a Float16 B, side=$side" for side in test_flags(:side, ('L', 'R'))
        ns = 32
        A = mxp_tri('L', 1f5 .* mxp_rand(Float32, ns, ns))
        A[LinearAlgebra.diagind(A)] .= 1
        Amp = TriMixedPrec(AT(A), 'L'; precisions=DataType[Float32, Float32])
        B = Float16.(1f-3 .* (side == 'L' ? mxp_rand(Float32, ns, 2) : mxp_rand(Float32, 2, ns)))
        X = AT(copy(B))
        @test_broken (try unified_rectrxm!(side, 'L', 'N', 'N', Float16(1), 'M', Amp, X)
                          all(isfinite, Array(X)) &&
                              _mxp_trxm_err(side, 'L', 'N', 'N', 'M', 1.0, _mxp_stored(mxp_host(Amp), 'L'), X, B) <= mxp_tol(Float16, ns)
                      catch; false end)
    end
end

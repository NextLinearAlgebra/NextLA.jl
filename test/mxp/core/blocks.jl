# The block helpers (src/mxp/core/blocks.jl): argument checks and storing blocks with their scale. Helpers: test/setup/mxp.jl.

# A leaf built from the stored triangle (_quantize_triangle_block) equals tril!/triu! then _quantize_mixedprec_block,
# scaled or not, from a matrix or a view, with junk in the other half; Inf in the stored half throws.
function _mxp_tri_block_check(AT)
    @testset "leaf from the stored triangle, $S into $T, n=$n, lo=$lo, view=$v, scaled=$sc" for S in backend_types(AT, (Float16, Float32, Float64)),
            T in backend_types(AT, (Float16, Float32, Float64)), n in (33, 1024), lo in (true, false), v in (false, true), sc in (false, true)
        x = 4 * Float64(floatmax(T))
        sc && !(x < floatmax(S)) && continue   # a scale only where S holds a value past T's range
        R = S.(mxp_rand(Float64, n + 1, n) .* (sc ? x : 1))
        lo ? (R[1:n, :] .= ifelse.((1:n) .< (1:n)', S(NaN), R[1:n, :])) : (R[1:n, :] .= ifelse.((1:n) .> (1:n)', S(NaN), R[1:n, :]))
        D = mxp_on(AT, R)
        X = v ? view(D, 1:n, :) : mxp_on(AT, R[1:n, :])
        q, s = MixedPrecision._quantize_triangle_block(X, lo, T)
        q0, s0 = MixedPrecision._quantize_mixedprec_block((lo ? tril : triu)(R[1:n, :]), T)
        @test Array(q) == q0 && s == s0 && (s != 1) == sc
        AT === Array || @test q isa AT
        R[lo ? n : 1, lo ? 1 : n] = S(Inf)
        @test_throws "must be finite" MixedPrecision._quantize_triangle_block(mxp_on(AT, R[1:n, :]), lo, T)
    end
end

cpu_wanted() && @testset "block helpers [CPU]" begin
    _mxp_tri_block_check(Array)

    @testset "leaves narrower than Float32 are refused, $S input" for S in test_types((Float64,))
        @test_throws "leaf precision" FullMixedPrec(rand(S, 4, 4); precisions=DataType[Float16])
        @test_throws "leaf precision" SymmMixedPrec(rand(S, 4, 4), 'L'; precisions=DataType[Float16, Float16])
        @test_throws "leaf precision" TriMixedPrec(rand(S, 4, 4), 'L'; precisions=DataType[Float16, Float16])
        @test_throws "leaf precision" TiledTriMixedPrec(rand(S, 4, 4), 'L'; precisions=DataType[Float16, Float16], threshold=2)
        @test FullMixedPrec(rand(S, 4, 4); precisions=DataType[Float16, Float32]) isa FullMixedPrec
    end

    # The shared argument checks, on every constructor.
    @testset "arguments are checked, $(nameof(C)), $S input" for C in (FullMixedPrec, SymmMixedPrec, TriMixedPrec, TiledTriMixedPrec),
            S in test_types((Float64,))
        make(A, P) = C === FullMixedPrec ? C(A; precisions=P) :
                     C === TiledTriMixedPrec ? C(A, 'L'; precisions=P, threshold=2) : C(A, 'L'; precisions=P)
        @test_throws "input matrix must not be empty" make(zeros(S, 0, 0), DataType[Float64])
        @test_throws DimensionMismatch make(rand(S, 4, 8), DataType[Float64])
        @test_throws "precisions must not be empty" make(rand(S, 4, 4), DataType[])
        @test_throws "precisions must be Float8_E5M2" make(rand(S, 4, 4), DataType[Int])
        @test_throws "precisions must be Float8_E5M2" make(rand(S, 4, 4), DataType[Float16, ComplexF64])
        @test_throws "must be finite" make(S[1 0; NaN 1], DataType[Float64])
        @test_throws "must be finite" make(S[1 0; Inf 1], DataType[Float64])
        # Float64 input too large for a block with a Float32 scale (here the Float32 leaf refuses it).
        @test_throws "too large for Float32 storage" make(fill(1.0e300, 4, 4), DataType[Float16, Float32])
    end

    # The precisions are used in the order given (as adaptive_precisions returns them); a narrow leaf is refused.
    @testset "precisions keep their order" begin
        M = FullMixedPrec(mxp_rand(Float64, 8, 8); precisions=DataType[Float32, Float16, Float64])
        @test eltype(M.A21) === Float32 && eltype(M.A11.A21) === Float16 && eltype(M.A11.A11.Base) === Float64
        @test_throws "the leaf precision" FullMixedPrec(mxp_rand(Float64, 8, 8); precisions=DataType[Float64, Float16])
    end

    # An all-zero matrix is stored and read back exactly, every scale 1.
    @testset "a zero matrix, $(nameof(C)), $S input" for C in (FullMixedPrec, SymmMixedPrec, TriMixedPrec, TiledTriMixedPrec),
            S in test_types((Float64,))
        P = DataType[Float16, Float64]
        Z = zeros(S, 5, 5)
        M = C === FullMixedPrec ? C(Z; precisions=P) :
            C === TiledTriMixedPrec ? C(Z, 'L'; precisions=P, threshold=2) : C(Z, 'L'; precisions=P)
        scales = C === FullMixedPrec ? [M.A21_scale, M.A12_scale, M.A11.Base_scale, M.A22.Base_scale] :
                 C === TiledTriMixedPrec ? [M.diag_scales; vec(M.off_scales)] : [M.OffDiag_scale, M.A11.Base_scale, M.A22.Base_scale]
        @test all(iszero, reconstruct_matrix(M)) && all(==(1), scales)
    end

    # A block of tiny values is not scaled up, so Float16 loses its digits (source issue B9).
    @testset "a tiny Float16 block keeps its digits, FullMixedPrec, Float64 input" begin
        A = ones(4, 4)
        A[3:4, 1:2] .= 1e-7
        R = reconstruct_matrix(FullMixedPrec(A; precisions=DataType[Float16, Float64]))
        @test_broken all(abs.(R[3:4, 1:2] .- A[3, 1]) .<= 2mxp_u(Float16) * A[3, 1])
    end

    # The largest value a Float16 off-diagonal block holds is floatmax(Float32) * floatmax(Float16) ≈ 2.23e43.
    @testset "the scaling limit of a Float16 block, FullMixedPrec" begin
        make(A) = FullMixedPrec(A; precisions=DataType[Float16, Float64])
        A = ones(4, 4)
        A[3:4, 1:2] .= 2.0e43
        M = make(A)
        B, s = M.A21, M.A21_scale
        @test 1 < s <= floatmax(Float32) && all(isfinite, B) && maximum(abs, B) <= floatmax(Float16)
        @test reconstruct_matrix(M)[3:4, 1:2] ≈ fill(2.0e43, 2, 2) rtol=2mxp_u(Float16)
        A[3:4, 1:2] .= 2.3e43
        @test_throws "too large for Float16 storage" make(A)
    end

    # The exact limit is stored with scale floatmax(Float32); the next float needs a larger scale and throws.
    @testset "the exact scaling limit of a Float16 block" begin
        L = Float64(floatmax(Float32)) * floatmax(Float16)
        q, s = MixedPrecision._quantize_mixedprec_block(fill(L, 2, 2), Float16)
        @test s == floatmax(Float32) && maximum(abs, q) == floatmax(Float16)
        @test_throws "too large for Float16 storage" MixedPrecision._quantize_mixedprec_block(fill(nextfloat(L), 2, 2), Float16)
    end

    # Integer input is converted to floats; a typemin(Int) block (|typemin| past typemax) is stored scaled.
    @testset "Int input, FullMixedPrec" begin
        B = ones(Int, 4, 4)
        B[3:4, 1:2] .= typemin(Int)
        M = FullMixedPrec(B; precisions=DataType[Float16, Float64])
        @test reconstruct_matrix(M)[3:4, 1:2] ≈ fill(Float64(typemin(Int)), 2, 2) rtol=2mxp_u(Float16)
    end

    # From a block already scaled by 4: the new scale carries the old one.
    @testset "a solve that outgrows a scaled Float16 block" begin
        blk = fill(Float16(100), 2, 2)
        s = MixedPrecision._solve_mixedprec_offdiag_block!(W -> (W .*= 1000), blk, 4f0, Float32)
        @test s > 4
        @test Float32.(blk) .* s ≈ fill(4f5, 2, 2) rtol=2mxp_u(Float16)
    end

    # A Float64 base: the solve works on a Float64 copy, past floatmax(Float32).
    @testset "a solve with a Float64 base outgrows a $T block" for (T, x) in ((Float16, 1e40), (Float32, 1e39))
        blk = fill(T(1), 2, 2)
        s = MixedPrecision._solve_mixedprec_offdiag_block!(W -> (W .*= x), blk, 1f0, Float64)
        @test s > 1
        @test Float64.(blk) .* s ≈ fill(x, 2, 2) rtol=2mxp_u(T)
    end

    @testset "a block of the base type is solved in place, scale unchanged" begin
        same = fill(1f0, 2, 2)
        @test MixedPrecision._solve_mixedprec_offdiag_block!(W -> (W .*= 2), same, 1f0, Float32) == 1f0
        @test same == fill(2f0, 2, 2)
    end

    @testset "a solve past what the scale can carry throws" begin
        blk = fill(1f0, 2, 2)
        @test_throws "past what Float32 storage" MixedPrecision._solve_mixedprec_offdiag_block!(W -> (W .*= 1e80), blk, 1f0, Float64)
        @test blk == fill(1f0, 2, 2)
    end

    @testset "an update of a Float32 block runs in place" begin
        blk = fill(1f0, 2, 2)
        @test MixedPrecision._update_mixedprec_offdiag_block!(P -> (P .+= 1), blk, 1f0) == 1f0
        @test blk == fill(2f0, 2, 2)
    end

    @testset "an update past floatmax of a Float16 block raises its scale" begin
        blk = fill(Float16(1), 2, 2)
        s = MixedPrecision._update_mixedprec_offdiag_block!(P -> (P .= 1f6), blk, 4f0)
        @test s > 4
        @test Float32.(blk) .* s ≈ fill(4f6, 2, 2) rtol=2mxp_u(Float16)
    end

    # The in-place Float16 update (Float16 operands) gives the bits and the scale of the Float32-copy update.
    @testset "in-place Float16 update equals the Float32 copy" begin
        X, Y, B0 = Float16.(mxp_rand(Float32, 8, 5)), Float16.(mxp_rand(Float32, 5, 8)), Float16.(mxp_rand(Float32, 8, 8))
        upd = P -> NextLA._gemm_dispatch!(0.7f0, X, Y, 0.5f0, P)
        b1, b2 = copy(B0), copy(B0)
        @test MixedPrecision._update_offdiag!(upd, b1, 1f0, X, Y) == MixedPrecision._update_mixedprec_offdiag_block!(upd, b2, 1f0)
        @test b1 == b2
    end

    # The update runs in Float32, so a result past floatmax(Float32) gives Inf even with a Float64 leaf (review G2, as B10/B49).
    @testset "an off-diagonal update past floatmax(Float32), $P" for P in (DataType[Float16, Float64],)
        M = FullMixedPrec(ones(8, 8); precisions=P)
        recgemm!(1e38, ones(8, 8), ones(8, 8), 1.0, M)
        @test_broken reconstruct_matrix(M)[1, 8] ≈ 8e38 + 1 rtol=2mxp_u(P[1])
    end

    # A result with NaN or Inf is stored as it is and the scale stays (constructors refuse non-finite input).
    @testset "a non-finite result is stored as it is, $T block, $x" for T in test_types((Float16, Float32)), x in (NaN32, -Inf32)
        blk = fill(T(1), 2, 2)
        @test MixedPrecision._update_mixedprec_offdiag_block!(P -> (P[1, 1] = x), blk, 1f0) == 1f0
        @test isequal(blk[1, 1], T(x)) && blk[2, 2] == 1
        blk = fill(T(1), 2, 2)
        @test MixedPrecision._solve_mixedprec_offdiag_block!(W -> (W[1, 1] = x), blk, 2f0, Float64) == 2f0
        @test isequal(blk[1, 1], T(x)) && blk[2, 2] == 1
    end

    # B46: complex input is not supported yet; this becomes @test when it is.
    @testset "a complex matrix round-trips, FullMixedPrec, ComplexF64" begin
        A = rand(ComplexF64, 4, 4)
        @test_broken (try reconstruct_matrix(FullMixedPrec(A; precisions=DataType[Float16, Float64])) ≈ A catch; false end)
    end
end

# On each GPU backend: the same helpers on device blocks.
@testset "block helpers [$name]" for (name, AT, _) in filter(b -> b[1] != "CPU", MXP_BACKENDS)
    _mxp_tri_block_check(AT)

    @testset "a solve that outgrows a scaled Float16 block" begin
        blk = AT(fill(Float16(100), 2, 2))
        s = MixedPrecision._solve_mixedprec_offdiag_block!(W -> (W .*= 1000), blk, 4f0, Float32)
        @test blk isa AT
        @test s > 4
        @test Float32.(Array(blk)) .* s ≈ fill(4f5, 2, 2) rtol=2mxp_u(Float16)
    end

    supports_float64(AT) && @testset "a solve with a Float64 base outgrows a $T block" for (T, x) in ((Float16, 1e40), (Float32, 1e39))
        blk = AT(fill(T(1), 2, 2))
        s = MixedPrecision._solve_mixedprec_offdiag_block!(W -> (W .*= x), blk, 1f0, Float64)
        @test blk isa AT
        @test s > 1
        @test Float64.(Array(blk)) .* s ≈ fill(x, 2, 2) rtol=2mxp_u(T)
    end

    @testset "a block of the base type is solved in place, scale unchanged" begin
        same = AT(fill(1f0, 2, 2))
        @test MixedPrecision._solve_mixedprec_offdiag_block!(W -> (W .*= 2), same, 1f0, Float32) == 1f0
        @test Array(same) == fill(2f0, 2, 2)
    end

    # With a Float64 base: refused, and the block is left as it was.
    supports_float64(AT) && @testset "a solve past what the scale can carry throws" begin
        blk = AT(fill(1f0, 2, 2))
        @test_throws "past what Float32 storage" MixedPrecision._solve_mixedprec_offdiag_block!(W -> (W .*= 1e80), blk, 1f0, Float64)
        @test Array(blk) == fill(1f0, 2, 2)
    end

    @testset "an update past floatmax of a Float16 block raises its scale, from scale $s0" for s0 in (4f0,)
        blk = AT(fill(Float16(1), 2, 2))
        s = MixedPrecision._update_mixedprec_offdiag_block!(P -> (P .= 1f6), blk, s0)
        @test blk isa AT && s > s0
        @test Float64.(Array(blk)) .* s ≈ fill(1e6 * s0, 2, 2) rtol=2mxp_u(Float16)
    end

    # As on the CPU: a result past floatmax(Float32) gives Inf (review G2, as B10/B49).
    supports_float64(AT) && @testset "an off-diagonal update past floatmax(Float32), $P" for P in (DataType[Float16, Float64],)
        M = FullMixedPrec(AT(ones(8, 8)); precisions=P)
        recgemm!(1e38, AT(ones(8, 8)), AT(ones(8, 8)), 1.0, M)
        @test_broken Array(reconstruct_matrix(M))[1, 8] ≈ 8e38 + 1 rtol=2mxp_u(P[1])
    end

    @testset "an update of a Float32 block runs in place" begin
        blk = AT(fill(1f0, 2, 2))
        @test MixedPrecision._update_mixedprec_offdiag_block!(P -> (P .+= 1), blk, 1f0) == 1f0
        @test blk isa AT && Array(blk) == fill(2f0, 2, 2)
    end

    @testset "a non-finite result is stored as it is, $T block, $x" for T in test_types((Float16, Float32)), x in (NaN32, -Inf32)
        TB = supports_float64(AT) ? Float64 : Float32
        blk = AT(fill(T(1), 2, 2))
        @test MixedPrecision._update_mixedprec_offdiag_block!(P -> fill!(view(P, 1:1, 1:1), x), blk, 1f0) == 1f0
        @test isequal(Array(blk)[1, 1], T(x)) && Array(blk)[2, 2] == 1
        blk = AT(fill(T(1), 2, 2))
        @test MixedPrecision._solve_mixedprec_offdiag_block!(W -> fill!(view(W, 1:1, 1:1), x), blk, 2f0, TB) == 2f0
        @test isequal(Array(blk)[1, 1], T(x)) && Array(blk)[2, 2] == 1
    end
end

# Values too large for any scale are refused on the device too, for each container (needs Float64).
@testset "too-large values are refused [$name], FullMixedPrec" for (name, AT, _) in filter(b -> b[1] != "CPU" && supports_float64(b[2]), MXP_BACKENDS)
    @test_throws "too large for Float32 storage" FullMixedPrec(AT(fill(1.0e300, 4, 4)); precisions=DataType[Float16, Float32])
end

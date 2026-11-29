# The lazy transpose and adjoint (src/mxp/core/transposedmixedprec.jl). Helpers: test/setup/mxp.jl.

test_params(n = "order of A")   # the number options it takes (--params)

const _TMP = MixedPrecision.TransposedMixedPrec

# Full, Tri and TiledTri with each uplo --uplo keeps.
const _TMP_KINDS = ((FullMixedPrec, nothing), ((TriMixedPrec, u) for u in test_flags(:uplo, ('L', 'U')))...,
                    ((TiledTriMixedPrec, u) for u in test_flags(:uplo, ('L', 'U')))...)
const _TMP_PRECISIONS = (DataType[Float32], DataType[Float16, Float32], DataType[Float16, Float32, Float64])

# scaled = true multiplies the data by 3e5, so the Float16 blocks are stored scaled, with both signs.
function _tmp_data(S, n, scaled)
    A = mxp_rand(S, n, n)
    scaled && (A .*= S(3.0e5))
    return A
end

function _tmp_container(kind, uplo, A, P)
    kind === FullMixedPrec && return FullMixedPrec(A; precisions=P)
    kind === TriMixedPrec && return TriMixedPrec(A, uplo; precisions=P)
    return TiledTriMixedPrec(A, uplo; precisions=P, threshold=4)
end

_tmp_scaled(M::FullMixedPrec) = M.A21_scale != 1
_tmp_scaled(M::TriMixedPrec) = M.OffDiag_scale != 1
_tmp_scaled(M::TiledTriMixedPrec) = any(!=(1), M.off_scales)

# The cases a container cannot take or that have nothing to scale; a note when a run option caused it.
function _tmp_skip(kind, n, P, S, scaled)
    if kind === TiledTriMixedPrec && length(P) > 2
        _test_option(:precisions) === nothing ||
            _test_note("TiledTriMixedPrec skipped for precisions=$(join(P, ",")): it takes one or two types")
        return true
    end
    scaled || return false
    S === Float16 && _test_option(:types) !== nothing &&
        _test_note("scaled cases skipped for Float16 input: 3e5 overflows Float16")
    Float16 ∉ P && _test_option(:precisions) !== nothing &&
        _test_note("scaled cases skipped for precisions=$(join(P, ",")): no Float16 block to scale")
    n == 1 && _test_option(:n) !== nothing &&
        _test_note("scaled cases skipped for n=1: a single leaf has no block to scale")
    S === Float64 && _test_option(:types) !== nothing &&
        _test_note("scaled cases skipped for Float64 input: they run once, with Float32 input")
    return n == 1 || S !== Float32 || Float16 ∉ P   # scaled blocks once per container kind and list, Float32 input
end

cpu_wanted() && @testset "TransposedMixedPrec [CPU]" begin
    # Each element is the container's at the swapped index, exactly; n = 13 is one leaf, two or three levels.
    # adjoint is transpose for these real containers: one check per case.
    @testset "$S input, $(nameof(kind))$(uplo === nothing ? "" : " uplo=$uplo"), n=$n, precisions=$P$(scaled ? ", scaled" : "")" for
            (kind, uplo) in _TMP_KINDS, n in test_values(:n, (1, 13)), P in test_precisions(_TMP_PRECISIONS),
            S in test_types((Float16, Float32, Float64)), scaled in (false, true)
        _tmp_skip(kind, n, P, S, scaled) && continue
        M = _tmp_container(kind, uplo, _tmp_data(S, n, scaled), P)
        scaled && @test _tmp_scaled(M)
        Mᵀ = transpose(M)
        @test adjoint(M) isa _TMP && parent(adjoint(M)) === M
        @test Mᵀ isa _TMP
        @test parent(Mᵀ) === M
        @test transpose(Mᵀ) === M
        @test adjoint(Mᵀ) === M
        @test eltype(Mᵀ) === eltype(M)
        @test all(Mᵀ[i, j] == M[j, i] for i in 1:n, j in 1:n)
        @test reconstruct_matrix(Mᵀ) == [M[j, i] for i in 1:n, j in 1:n]
    end

    @testset "out-of-bounds indexing throws" begin
        @test_throws BoundsError transpose(FullMixedPrec(rand(4, 4); precisions=DataType[Float32, Float64]))[5, 1]
    end

    # transpose of a SymmMixedPrec is itself; the wrapper the recursive TRSM builds reads the container's values.
    @testset "$S input, SymmMixedPrec uplo=$uplo, n=$n, precisions=$P" for uplo in test_flags(:uplo, ('L', 'U')), n in test_values(:n, (13,)),
            P in test_precisions((DataType[Float16, Float32, Float64],)), S in test_types((Float32,))
        A = mxp_rand(S, n, n)
        M = SymmMixedPrec(A + transpose(A), uplo; precisions=P)
        @test transpose(M) === M
        @test adjoint(M) === M
        W = _TMP(M)
        @test parent(W) === M
        @test transpose(W) === M
        @test adjoint(W) === M
        @test all(W[i, j] == M[j, i] for i in 1:n, j in 1:n)
        @test reconstruct_matrix(W) == [M[j, i] for i in 1:n, j in 1:n]
    end
end

# On each GPU backend: wrapping copies nothing, and reconstruct_matrix transposes on the device (no element is read).
@testset "TransposedMixedPrec [$name]" for (name, AT, _) in filter(b -> b[1] != "CPU", MXP_BACKENDS)
    @testset "$S input, $(nameof(kind))$(uplo === nothing ? "" : " uplo=$uplo"), n=$n, precisions=$P$(scaled ? ", scaled" : "")" for
            (kind, uplo) in _TMP_KINDS, n in test_values(:n, (13,)), P in test_precisions(_TMP_PRECISIONS), S in backend_types(AT, (Float16, Float32, Float64)),
            scaled in (false, true)
        supports_float64(AT) || Float64 ∉ P || continue
        _tmp_skip(kind, n, P, S, scaled) && continue
        M = _tmp_container(kind, uplo, AT(_tmp_data(S, n, scaled)), P)
        scaled && @test _tmp_scaled(M)
        Mᵀ = transpose(M)
        @test adjoint(M) isa _TMP && parent(adjoint(M)) === M
        @test Mᵀ isa _TMP
        @test parent(Mᵀ) === M
        @test transpose(Mᵀ) === M
        @test adjoint(Mᵀ) === M
        @test eltype(Mᵀ) === eltype(M)
        R = reconstruct_matrix(Mᵀ)
        @test R isa AT
        @test Array(R) == transpose(Array(reconstruct_matrix(M)))
    end
end

# gemmEx! and gemm! (src/dense/blas/gemm/gemmEx.jl): mixed-storage GEMM on CPU, CUDA and AMDGPU, refused elsewhere (B16 untested).

test_params(m = "rows of C", n = "columns of C", k = "inner dimension")   # the number options it takes (--params)

# gemm_ratio against a Float64 reference, for sizes where BigFloat is too slow.
function _gx_ratio64(C, ta, tb, α, A, B, β, C0; eps)
    opA, opB, C0h = _test_op(Float64.(Array(A)), ta), _test_op(Float64.(Array(B)), tb), Float64.(Array(C0))
    exact = Float64(α) .* (opA * opB) .+ Float64(β) .* C0h
    gauge = abs(Float64(α)) .* (abs.(opA) * abs.(opB)) .+ abs(Float64(β)) .* abs.(C0h)
    return maximum(_elem_ratio.(abs.(Float64.(Array(C)) .- exact), gauge); init=0.0) / eps
end

# gemm_ratio (BigFloat) on the top-left 4x4 block of C: for Float64 data the Float64 reference is the same dgemm as the CPU path.
function _gx_block(C, ta, tb, α, A, B, β, C0; eps)
    r, c = 1:min(4, size(C0, 1)), 1:min(4, size(C0, 2))
    return gemm_ratio(Array(C)[r, c], ta, tb, α, ta == 'N' ? A[r, :] : A[:, r], tb == 'N' ? B[:, c] : B[c, :], β, C0[r, c]; eps)
end

# Long sums: the element ratio grows like sqrt(n) (probabilistic bound λ√n·u, Higham & Mary 2019), so the bound does too.
_gx_bound(n) = BLAS_TEST_THRESHOLD * max(1, sqrt(n / 256))

# q in each position of p + q - p: |p| = 1.5 * 2^e absorbs q in a narrow sum taken in any order, in two rows at least.
_gx_absorb(p, q) = Float16[q p -p; p q -p; p -p q]

for (backend_name, ArrayType, synchronize) in available_backends()
    if !(backend_name in ("CPU", "CUDA", "AMDGPU"))   # Metal and oneAPI have no gemmEx!
        @testset "GEMMEX [$backend_name] refuses" begin
            A = ArrayType(rand(Float32, 4, 4))
            C = ArrayType(zeros(Float32, 4, 4))
            @test_throws ArgumentError NextLA.gemmEx!('N', 'N', 1.0f0, A, A, 0.0f0, C)
        end
        continue
    end
    @testset "GEMMEX [$backend_name]" begin

        # Same type: every type, nine transpose pairs, mixed signs, k from 5 to 64.
        @testset "same type $T, trans $ta$tb, m=$m n=$n k=$k" for T in backend_types(ArrayType, (TEST_TYPES..., Float16)),
                ta in test_flags(:trans, ('N', 'T', 'C')), tb in test_flags(:trans, ('N', 'T', 'C')),
                (m, n, k) in test_cases((:m, :n, :k), ((16, 16, 16), (32, 16, 8), (17, 9, 5), (16, 16, 64)))
            A = ta == 'N' ? rand(T, m, k) .- T(0.5) : rand(T, k, m) .- T(0.5)
            B = tb == 'N' ? rand(T, k, n) .- T(0.5) : rand(T, n, k) .- T(0.5)
            C0 = rand(T, m, n) .- T(0.5)
            alpha, beta = T(1.5), T(-0.5)
            Cd = ArrayType(copy(C0))
            NextLA.gemmEx!(ta, tb, alpha, ArrayType(A), ArrayType(B), beta, Cd)
            synchronize(Cd)
            @test gemm_ratio(Cd, ta, tb, alpha, A, B, beta, C0; eps=gemm_eps(T, T)) <= BLAS_TEST_THRESHOLD
        end

        # Lowercase flags mean the same as uppercase on every path (BLAS takes either case).
        @testset "lowercase flags, $T" for T in backend_types(ArrayType, (Float16, Float32, Float64))
            A, B, C0 = rand(T, 9, 7) .- T(0.5), rand(T, 5, 7) .- T(0.5), rand(T, 9, 5) .- T(0.5)
            lo, up = ArrayType(copy(C0)), ArrayType(copy(C0))
            NextLA.gemmEx!('n', 't', T(1.5), ArrayType(A), ArrayType(B), T(-0.5), lo)
            NextLA.gemmEx!('N', 'T', T(1.5), ArrayType(A), ArrayType(B), T(-0.5), up)
            @test Array(lo) == Array(up)
        end

        @testset "alpha=0 scales C only, $T" for T in backend_types(ArrayType, (TEST_TYPES..., Float16))
            n = 8
            A, B, C0 = rand(T, n, n), rand(T, n, n), rand(T, n, n)
            Cd = ArrayType(copy(C0))
            NextLA.gemmEx!('N', 'N', zero(T), ArrayType(A), ArrayType(B), T(2), Cd)
            synchronize(Cd)
            @test Array(Cd) == 2 .* C0
        end

        # beta = 0: C is not read, so a NaN already in it does not reach the result.
        @testset "beta=0 overwrites C, NaN in it ignored, $T" for T in backend_types(ArrayType, (TEST_TYPES..., Float16))
            n = 8
            A, B = rand(T, n, n), rand(T, n, n)
            Cd = ArrayType(fill(T(NaN), n, n))
            NextLA.gemmEx!('N', 'N', one(T), ArrayType(A), ArrayType(B), zero(T), Cd)
            synchronize(Cd)
            @test gemm_ratio(Cd, 'N', 'N', one(T), A, B, zero(T), zeros(T, n, n); eps=gemm_eps(T, T)) <= BLAS_TEST_THRESHOLD
        end

        # Empty, 1x1 and thin shapes; k = 0 leaves exactly beta C.
        @testset "edge $T, trans $ta$tb, m=$m n=$n k=$k" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
                ta in test_flags(:trans, ('N', 'T', 'C')), tb in test_flags(:trans, ('N', 'T', 'C')),
                (m, n, k) in ((1, 1, 1), (2, 1, 2), (0, 3, 2), (3, 0, 2), (2, 2, 0))
            A = ta == 'N' ? rand(T, m, k) .- T(0.5) : rand(T, k, m) .- T(0.5)
            B = tb == 'N' ? rand(T, k, n) .- T(0.5) : rand(T, n, k) .- T(0.5)
            C0 = rand(T, m, n) .- T(0.5)
            Cd = ArrayType(copy(C0))
            NextLA.gemmEx!(ta, tb, T(1.5), ArrayType(A), ArrayType(B), T(0.5), Cd)
            synchronize(Cd)
            @test size(Cd) == (m, n)
            if k == 0
                @test Array(Cd) == T(0.5) .* C0
            else
                @test gemm_ratio(Cd, ta, tb, 1.5, A, B, 0.5, C0; eps=gemm_eps(T, T)) <= BLAS_TEST_THRESHOLD
            end
        end

        # Blocks of larger parents as A and B (leading dimension > rows), as recgemm! passes them; Float16 computes in Float32 as there.
        @testset "block views as A and B, $T, $ta$tb" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
                ta in test_flags(:trans, ('N', 'T', 'C')), tb in test_flags(:trans, ('N', 'T', 'C'))
            m, n, k = 9, 7, 5
            PA, PB, C0 = rand(T, 20, 20) .- T(0.5), rand(T, 20, 20) .- T(0.5), rand(T, m, n) .- T(0.5)
            ia, ja = ta == 'N' ? (3:2+m, 4:3+k) : (3:2+k, 4:3+m)
            ib, jb = tb == 'N' ? (5:4+k, 2:1+n) : (5:4+n, 2:1+k)
            Cd = ArrayType(copy(C0))
            NextLA.gemmEx!(ta, tb, 1.5, view(ArrayType(PA), ia, ja), view(ArrayType(PB), ib, jb), -0.5, Cd;
                           compute_type=T === Float16 ? Float32 : T)
            synchronize(Cd)
            @test gemm_ratio(Cd, ta, tb, 1.5, PA[ia, ja], PB[ib, jb], -0.5, C0; eps=gemm_eps(T, T)) <= BLAS_TEST_THRESHOLD
        end

        # The callers' update C - A B (untyped -1.0, 1.0) into a nonzero C: recgemm! ('N','N') and recsyrk! ('N','T').
        @testset "C - A B, $TA -> $TC, compute $W, $ta$tb" for (TA, TC, W) in ((Float16, Float16, Float32), (Float16, Float32, Float32),
                                                                             (Float32, Float32, Float32), (Float64, Float64, Float64)),
                (ta, tb) in (('N', 'N'), ('N', 'T'))
            length(backend_types(ArrayType, unique((TA, TC)))) == length(unique((TA, TC))) || continue
            m, n, k = 24, 17, 40
            A = rand(TA, m, k) .- TA(0.5)
            B = tb == 'N' ? rand(TA, k, n) .- TA(0.5) : rand(TA, n, k) .- TA(0.5)
            C0 = rand(TC, m, n) .- TC(0.5)
            Cd = ArrayType(copy(C0))
            NextLA.gemmEx!(ta, tb, -1.0, ArrayType(A), ArrayType(B), 1.0, Cd; compute_type=W)
            synchronize(Cd)
            @test gemm_ratio(Cd, ta, tb, -1, A, B, 1, C0; eps=gemm_eps(W, TC)) <= BLAS_TEST_THRESHOLD
        end

        # Big sizes n, 2n, 4n of the same update, Float64 reference; positive entries, so the sums grow with n.
        @testset "C - A B, n=$n, $T, $ta$tb" for n in test_values(:n, (512, 1024, 2048)), T in backend_types(ArrayType, (Float16, Float32, Float64)),
                (ta, tb) in (('N', 'N'), ('N', 'T'))
            A, B, C0 = rand(T, n, n), rand(T, n, n), rand(T, n, n)
            Cd = ArrayType(copy(C0))
            NextLA.gemmEx!(ta, tb, -1.0, ArrayType(A), ArrayType(B), 1.0, Cd; compute_type=T === Float16 ? Float32 : T)
            synchronize(Cd)
            @test _gx_ratio64(Cd, ta, tb, -1, A, B, 1, C0; eps=gemm_eps(T, T)) <= _gx_bound(n)
            T === Float64 && @test _gx_block(Cd, ta, tb, -1, A, B, 1, C0; eps=gemm_eps(T, T)) <= _gx_bound(n)
        end

        # A view with consecutive rows as C: the rest of the parent is not touched.
        @testset "a column-block view as C" begin
            M0, A, B = rand(Float32, 10, 10), rand(Float32, 4, 3) .- 0.5f0, rand(Float32, 3, 5) .- 0.5f0
            M = ArrayType(copy(M0))
            NextLA.gemmEx!('N', 'N', 1.5f0, ArrayType(A), ArrayType(B), -0.5f0, view(M, 2:5, 3:7))
            synchronize(M)
            Mh = Array(M)
            @test gemm_ratio(Mh[2:5, 3:7], 'N', 'N', 1.5f0, A, B, -0.5f0, M0[2:5, 3:7]; eps=gemm_eps(Float32, Float32)) <= BLAS_TEST_THRESHOLD
            Mh[2:5, 3:7] .= M0[2:5, 3:7]
            @test Mh == M0
        end

        # 'C' (adjoint) is not collapsed into 'T'.
        @testset "adjoint is not transpose, $T" for T in backend_types(ArrayType, (ComplexF32, ComplexF64))
            n = 12
            A, B = rand(T, n, n), rand(T, n, n)
            Cc = ArrayType(zeros(T, n, n))
            Ct = ArrayType(zeros(T, n, n))
            NextLA.gemmEx!('C', 'N', one(T), ArrayType(A), ArrayType(B), zero(T), Cc)
            NextLA.gemmEx!('T', 'N', one(T), ArrayType(A), ArrayType(B), zero(T), Ct)
            synchronize(Cc); synchronize(Ct)
            Z = zeros(T, n, n)
            @test gemm_ratio(Cc, 'C', 'N', 1, A, B, 0, Z; eps=gemm_eps(T, T)) <= BLAS_TEST_THRESHOLD
            @test gemm_ratio(Ct, 'T', 'N', 1, A, B, 0, Z; eps=gemm_eps(T, T)) <= BLAS_TEST_THRESHOLD
            @test !(Array(Cc) ≈ Array(Ct))
        end

        @testset "Float16 storage, C $TC" for TC in test_types((Float16, Float32))
            n = 16
            A, B = rand(Float16, n, n) .- Float16(0.5), rand(Float16, n, n) .- Float16(0.5)
            Z = zeros(TC, n, n)
            Cd = ArrayType(copy(Z))
            # Storage, not the scalars, decides the compute type: Float16, or Float32 once C is Float32.
            NextLA.gemmEx!('N', 'N', 1.0f0, ArrayType(A), ArrayType(B), 0.0f0, Cd)
            synchronize(Cd)
            @test gemm_ratio(Cd, 'N', 'N', 1, A, B, 0, Z; eps=gemm_eps(TC, TC)) <= BLAS_TEST_THRESHOLD
        end

        # compute_type=Float32 over Float16 storage and C: 0.5 survives 3072 + 0.5 - 3072 exactly (Float16 compute loses it).
        @testset "compute_type is honoured, $ta$tb" for (ta, tb) in (('N', 'N'), ('N', 'T'))
            A = ta == 'N' ? _gx_absorb(3072, 0.5) : permutedims(_gx_absorb(3072, 0.5))
            B = tb == 'N' ? ones(Float16, 3, 2) : ones(Float16, 2, 3)
            Cd = ArrayType(zeros(Float16, 3, 2))
            NextLA.gemmEx!(ta, tb, -1.0, ArrayType(A), ArrayType(B), 1.0, Cd; compute_type=Float32)
            synchronize(Cd)
            @test Array(Cd) == fill(Float16(-0.5), 3, 2)
        end

        # CPU: Float64 compute over Float16 storage: 2^-10 survives 49152 + 2^-10 - 49152 exactly (Float32 compute loses it).
        if backend_name == "CPU"
            @testset "Float64 compute over Float16 storage, $ta$tb" for (ta, tb) in (('N', 'N'), ('N', 'T'))
                A = ta == 'N' ? _gx_absorb(49152, 2.0^-10) : permutedims(_gx_absorb(49152, 2.0^-10))
                B = tb == 'N' ? ones(Float16, 3, 2) : ones(Float16, 2, 3)
                C = zeros(Float16, 3, 2)
                NextLA.gemmEx!(ta, tb, -1.0, A, B, 1.0, C; compute_type=Float64)
                @test C == fill(Float16(-2.0^-10), 3, 2)
            end

            # A zero scalar does not read its operand, so an Inf or NaN there does not give NaN.
            @testset "a zero scalar does not read its operand" begin
                n = 4
                Binf = ones(Float16, n, n)

                # wide path: alpha = 0 ignores an Inf in A
                Ainf = fill(Float16(Inf), n, n)
                C = fill(Float16(2), n, n)
                NextLA.gemmEx!('N', 'N', 0.0, Ainf, Binf, 3.0, C; compute_type=Float32)
                @test all(C .== 6)

                # wide path: beta = 0 ignores a NaN already in C
                Cnan = fill(Float16(NaN), n, n)
                NextLA.gemmEx!('N', 'N', 1.0, ones(Float16, n, n), Binf, 0.0, Cnan;
                               compute_type=Float32)
                @test all(Cnan .== n)

                # both zero: C is zeroed, operands untouched
                Cz = fill(Float16(7), n, n)
                NextLA.gemmEx!('N', 'N', 0.0, Ainf, Binf, 0.0, Cz; compute_type=Float32)
                @test all(iszero, Cz)

                # BLAS-type operands: alpha = 0 does not reach BLAS
                Ad = fill(Inf, n, n)
                Cd = fill(2.0, n, n)
                NextLA.gemmEx!('N', 'N', 0.0, Ad, ones(n, n), 3.0, Cd)
                @test all(Cd .== 6)
            end

            @testset "argument errors" begin
                n = 8
                A, B = rand(Float32, n, n), rand(Float32, n, n)
                @test_throws DimensionMismatch NextLA.gemmEx!(
                    'N', 'N', 1.0f0, A, B, 0.0f0, zeros(Float32, n + 1, n))
                @test_throws ArgumentError NextLA.gemmEx!(
                    'N', 'N', 1.0f0, A, B, 0.0f0, zeros(Float32, n, n);
                    compute_type=Int8)
            end
        end
    end
end

# gemm! (output first, keyword scalars) and gemmEx! are NextLA's own, exported.
cpu_wanted() && @testset "gemm! and gemmEx! are NextLA's, exported" begin
    @test :gemmEx! in names(NextLA)
    @test NextLA.gemm! !== LinearAlgebra.mul!
    @test parentmodule(NextLA.gemm!) === NextLA
    A = Float64[1 2; 3 4]
    B = Float64[5 6; 7 8]
    C = zeros(2, 2)
    @test NextLA.gemm!(C, A, B) === C
    @test C == A * B
    @test NextLA.gemm!(C, A, B; alpha=2.0, beta=3.0) === C
    @test C == 5 .* (A * B)
end

# gemm! in BLAS argument order, every type, all transposes, alpha and beta away from 1 and 0.
@testset "gemm! flag form [$backend_name]" for (backend_name, ArrayType, synchronize) in available_backends()
    types = backend_name in ("CPU", "CUDA", "AMDGPU") ?
        (Float32, Float64, ComplexF32, ComplexF64, Float16) : (Float32, Float64, Float16)
    @testset "$T $ta$tb" for T in backend_types(ArrayType, types), ta in test_flags(:trans, ('N', 'T', 'C')), tb in test_flags(:trans, ('N', 'T', 'C'))
        m, k, n = 7, 5, 6
        A0 = ta == 'N' ? rand(T, m, k) : rand(T, k, m)
        B0 = tb == 'N' ? rand(T, k, n) : rand(T, n, k)
        C0 = rand(T, m, n)
        alpha, beta = T(1.5), T(-0.5)
        C = ArrayType(copy(C0))
        out = gemm!(ta, tb, alpha, ArrayType(A0), ArrayType(B0), beta, C)
        synchronize(C)
        @test out === C
        @test gemm_ratio(C, ta, tb, alpha, A0, B0, beta, C0; eps=gemm_eps(T, T)) <= BLAS_TEST_THRESHOLD
    end
    @testset "rejects a bad flag" begin
        A = ArrayType(rand(Float32, 2, 2))
        @test_throws ArgumentError gemm!('X', 'N', 1f0, A, A, 0f0, similar(A))
    end
end

# The compute type follows the storage types; an untyped Float64 alpha or beta does not raise it.
@testset "compute type follows the data [$backend_name]" for (backend_name, ArrayType, synchronize) in available_backends()
    backend_name in ("CPU", "CUDA", "AMDGPU") || continue
    A0, B0, C0 = rand(Float32, 6, 4), rand(Float32, 4, 5), rand(Float32, 6, 5)
    A, B, C = ArrayType(A0), ArrayType(B0), ArrayType(copy(C0))
    @test NextLA.default_compute_type(0.5, A, B, 2.0, C) == Float32
    @test NextLA.default_compute_type(1.0, A0, B0, 0.0, zeros(Float64, 6, 5)) == Float64
    NextLA.gemmEx!('N', 'N', 0.5, A, B, 2.0, C)
    synchronize(C)
    @test gemm_ratio(C, 'N', 'N', 0.5, A0, B0, 2.0, C0; eps=gemm_eps(Float32, Float32)) <= BLAS_TEST_THRESHOLD
end

# A device view whose rows are not consecutive (as A or as C): the vendor call runs on a contiguous copy (B15).
@testset "row-strided device views [$name]" for (name, AT, sync) in filter(b -> b[1] == "CUDA", available_backends())
    P, A, B = rand(Float32, 16, 5), rand(Float32, 8, 3), rand(Float32, 3, 5)
    Pd = AT(copy(P))
    NextLA.gemmEx!('N', 'N', 1.5f0, AT(A), AT(B), 0.5f0, view(Pd, 1:2:16, :))
    R = Array(Pd)
    @test R[1:2:16, :] ≈ 1.5f0 * A * B + 0.5f0 * P[1:2:16, :] && R[2:2:16, :] == P[2:2:16, :]
    D = rand(Float32, 16, 3); Cd = AT(zeros(Float32, 8, 5))
    NextLA.gemmEx!('N', 'N', 1f0, view(AT(D), 1:2:16, :), AT(B), 0f0, Cd)
    @test Array(Cd) ≈ D[1:2:16, :] * B
end

# TF32 is scoped: Float32 GEMMs use it only inside _with_tf32 (the mixed LU opens it), and child tasks start without it.
@testset "TF32 scope [$name]" for (name, AT, sync) in filter(b -> b[1] in ("CPU", "CUDA"), available_backends())
    @test !NextLA._tf32_on()
    @test NextLA._with_tf32(NextLA._tf32_on) && !NextLA._with_tf32(NextLA._tf32_on, false)
    @test NextLA._with_tf32(() -> fetch(@async NextLA._tf32_on())) == false
    @test !NextLA._tf32_on()
    if name == "CUDA"   # TF32 rounds the inputs to a 10-bit fraction: error near 2^-11, far above Float32's
        n = 512
        A, B = rand(Float32, n, n), rand(Float32, n, n)
        ref = Float64.(A) * Float64.(B)
        err(C) = maximum(abs.(Float64.(Array(C)) .- ref) ./ ref)
        C32, Ctf = AT(zeros(Float32, n, n)), AT(zeros(Float32, n, n))
        NextLA.gemmEx!('N', 'N', 1f0, AT(A), AT(B), 0f0, C32; compute_type=Float32)
        NextLA._with_tf32(() -> NextLA.gemmEx!('N', 'N', 1f0, AT(A), AT(B), 0f0, Ctf; compute_type=Float32))
        @test err(C32) < 1e-5 && err(Ctf) < 1e-2
        get(ENV, "NVIDIA_TF32_OVERRIDE", "") == "0" || @test err(Ctf) > 1e-5   # TF32 ran (unless disabled globally)
    end
end

# gemmEx! and gemm! (ext/cuda/gemm.jl, ext/amdgpu/gemm.jl): the GEMMs of the GPU library, gemmEx! with a C of another type (B16 untested).

test_params(m = "rows of C", n = "columns of C", k = "inner dimension")   # the number options it takes (--params)

# gemm_ratio against a Float64 reference, for sizes where BigFloat is too slow.
function _gx_ratio64(C, ta, tb, α, A, B, β, C0; eps)
    opA, opB, C0h = _test_op(Float64.(Array(A)), ta), _test_op(Float64.(Array(B)), tb), Float64.(Array(C0))
    exact = Float64(α) .* (opA * opB) .+ Float64(β) .* C0h
    gauge = abs(Float64(α)) .* (abs.(opA) * abs.(opB)) .+ abs(Float64(β)) .* abs.(C0h)
    return maximum(_elem_ratio.(abs.(Float64.(Array(C)) .- exact), gauge); init=0.0) / eps
end

# gemm_ratio (BigFloat) on the top-left 4x4 block of C: for Float64 data the Float64 reference is itself a dgemm.
function _gx_block(C, ta, tb, α, A, B, β, C0; eps)
    r, c = 1:min(4, size(C0, 1)), 1:min(4, size(C0, 2))
    return gemm_ratio(Array(C)[r, c], ta, tb, α, ta == 'N' ? A[r, :] : A[:, r], tb == 'N' ? B[:, c] : B[c, :], β, C0[r, c]; eps)
end

# Long sums: the element ratio grows like sqrt(n) (probabilistic bound λ√n·u, Higham & Mary 2019), so the bound does too.
_gx_bound(n) = BLAS_TEST_THRESHOLD * max(1, sqrt(n / 256))

for (backend_name, ArrayType, synchronize) in blas_backends()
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

        # Blocks of larger parents as A and B (leading dimension > rows), as gemm_recursive! passes them.
        @testset "block views as A and B, $T, $ta$tb" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
                ta in test_flags(:trans, ('N', 'T', 'C')), tb in test_flags(:trans, ('N', 'T', 'C'))
            m, n, k = 9, 7, 5
            PA, PB, C0 = rand(T, 20, 20) .- T(0.5), rand(T, 20, 20) .- T(0.5), rand(T, m, n) .- T(0.5)
            ia, ja = ta == 'N' ? (3:2+m, 4:3+k) : (3:2+k, 4:3+m)
            ib, jb = tb == 'N' ? (5:4+k, 2:1+n) : (5:4+n, 2:1+k)
            Cd = ArrayType(copy(C0))
            NextLA.gemmEx!(ta, tb, 1.5, view(ArrayType(PA), ia, ja), view(ArrayType(PB), ib, jb), -0.5, Cd)
            synchronize(Cd)
            @test gemm_ratio(Cd, ta, tb, 1.5, PA[ia, ja], PB[ib, jb], -0.5, C0; eps=gemm_eps(T, T)) <= BLAS_TEST_THRESHOLD
        end

        # The callers' update C - A B (untyped -1.0, 1.0) into a nonzero C: gemm_recursive! ('N','N') and syrk_recursive! ('N','T').
        @testset "C - A B, $TA -> $TC, $ta$tb" for (TA, TC) in ((Float16, Float16), (Float16, Float32), (Float32, Float32), (Float64, Float64)),
                (ta, tb) in (('N', 'N'), ('N', 'T'))
            length(backend_types(ArrayType, unique((TA, TC)))) == length(unique((TA, TC))) || continue
            m, n, k = 24, 17, 40
            A = rand(TA, m, k) .- TA(0.5)
            B = tb == 'N' ? rand(TA, k, n) .- TA(0.5) : rand(TA, n, k) .- TA(0.5)
            C0 = rand(TC, m, n) .- TC(0.5)
            Cd = ArrayType(copy(C0))
            NextLA.gemmEx!(ta, tb, -1.0, ArrayType(A), ArrayType(B), 1.0, Cd)
            synchronize(Cd)
            @test gemm_ratio(Cd, ta, tb, -1, A, B, 1, C0; eps=gemm_eps(TC, TC)) <= BLAS_TEST_THRESHOLD
        end

        # Big sizes n, 2n, 4n of the same update, Float64 reference; positive entries, so the sums grow with n.
        @testset "C - A B, n=$n, $T, $ta$tb" for n in test_values(:n, (512, 1024, 2048)), T in backend_types(ArrayType, (Float16, Float32, Float64)),
                (ta, tb) in (('N', 'N'), ('N', 'T'))
            A, B, C0 = rand(T, n, n), rand(T, n, n), rand(T, n, n)
            Cd = ArrayType(copy(C0))
            NextLA.gemmEx!(ta, tb, -1.0, ArrayType(A), ArrayType(B), 1.0, Cd)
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
            # Storage, not the scalars, decides the type the GPU library computes in: Float32 once C is Float32.
            NextLA.gemmEx!('N', 'N', 1.0f0, ArrayType(A), ArrayType(B), 0.0f0, Cd)
            synchronize(Cd)
            @test gemm_ratio(Cd, 'N', 'N', 1, A, B, 0, Z; eps=gemm_eps(TC, TC)) <= BLAS_TEST_THRESHOLD
        end

        @testset "argument errors" begin
            A, B = ArrayType(rand(Float32, 8, 8)), ArrayType(rand(Float32, 8, 8))
            @test_throws DimensionMismatch NextLA.gemmEx!('N', 'N', 1.0f0, A, B, 0.0f0, ArrayType(zeros(Float32, 9, 8)))
        end
    end
end

# gemm! and gemmEx! are NextLA's own, exported.
cpu_wanted() && @testset "gemm! and gemmEx! are NextLA's, exported" begin
    @test :gemm! in names(NextLA) && :gemmEx! in names(NextLA)
    @test NextLA.gemm! !== LinearAlgebra.BLAS.gemm!
    @test parentmodule(NextLA.gemm!) === NextLA
end

# gemm! in BLAS argument order, every type, all transposes, alpha and beta away from 1 and 0.
@testset "gemm! flag form [$backend_name]" for (backend_name, ArrayType, synchronize) in blas_backends()
    @testset "$T $ta$tb" for T in backend_types(ArrayType, (TEST_TYPES..., Float16)), ta in test_flags(:trans, ('N', 'T', 'C')), tb in test_flags(:trans, ('N', 'T', 'C'))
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

# Float64 alpha and beta go with Float32 data.
@testset "gemmEx! with Float64 scalars on Float32 data [$backend_name]" for (backend_name, ArrayType, synchronize) in blas_backends()
    A0, B0, C0 = rand(Float32, 6, 4), rand(Float32, 4, 5), rand(Float32, 6, 5)
    A, B, C = ArrayType(A0), ArrayType(B0), ArrayType(copy(C0))
    NextLA.gemmEx!('N', 'N', 0.5, A, B, 2.0, C)
    synchronize(C)
    @test gemm_ratio(C, 'N', 'N', 0.5, A0, B0, 2.0, C0; eps=gemm_eps(Float32, Float32)) <= BLAS_TEST_THRESHOLD
end

# A device view whose rows are not consecutive (as A or as C): only those rows are read or written (B15).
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

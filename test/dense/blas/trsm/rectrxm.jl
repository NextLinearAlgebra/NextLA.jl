# unified_rectrxm! (src/dense/blas/trsm/rectrxm.jl): recursive triangular solve ('S') and multiply ('M'), Float32 and Float64
# (complex: rectrxm_complex.jl; Float16: rectrxm_float16.jl).

test_params(m = "the other dimension of B", n = "order of the triangle A")   # the number options it takes (--params)

# The triangle the routine reads: stored part in [1, 2), diagonal plus 10.
_urx_triangle(T, n, uplo) = (uplo == 'L' ? tril : triu)(rand(T, n, n) .+ 1) + Diagonal(10 * ones(T, n))

# A as callers pass it (recpotrf: a full matrix): NaN in the triangle not referenced, and on the diagonal for diag = 'U' (dblat3's ROGUE value).
function _urx_rogue(A, uplo, diag = 'N')
    R = copy(A)
    for j in axes(R, 2), i in axes(R, 1)
        (uplo == 'L' ? i < j : i > j) && (R[i, j] = NaN)
    end
    diag == 'U' && (R[LinearAlgebra.diagind(R)] .= NaN)
    return R
end

# Every flag on every backend: portable recursion on the CPU, oneAPI, Metal; vendor library on CUDA, AMDGPU.
for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "unified_rectrxm! [$backend_name]" begin
        @testset "$T func=$func side=$side uplo=$uplo trans=$trans n=$n m=$m" for
                T in backend_types(ArrayType, (Float32, Float64)),
                n in test_values(:n, (16, 33, 64)), m in test_values(:m, (1, 8)), side in test_flags(:side, ('L', 'R')), uplo in test_flags(:uplo, ('L', 'U')),
                trans in test_flags(:trans, ('N', 'T', 'C')), func in ('S', 'M')
            A = _urx_triangle(T, n, uplo)
            Ar = _urx_rogue(A, uplo)
            B = side == 'L' ? rand(T, n, m) .- T(0.5) : rand(T, m, n) .- T(0.5)
            X, Ag = ArrayType(copy(B)), ArrayType(Ar)
            unified_rectrxm!(side, uplo, trans, one(T), func, Ag, X)
            synchronize(X)
            @test all(isfinite, Array(X))
            @test trxm_ratio(X, func, side, uplo, trans, 'N', one(T), A, B; eps=eps(T)) <= BLAS_TEST_THRESHOLD
            @test isequal(Array(Ag), Ar)   # A is not written
        end

        # Past the solve's base case (256 rows) the recursion's GEMM updates run: one row over (257), two levels (513), and a big n with multiples.
        for T in backend_types(ArrayType, (Float32, Float64)), n in test_values(:n, (257, 300, 513, 1025, 2050, 4100)), uplo in test_flags(:uplo, ('L', 'U'))
            A = _urx_triangle(T, n, uplo)
            Ar = _urx_rogue(A, uplo)
            Ag = ArrayType(Ar)   # one A for the cases below, checked unchanged after them
            @testset "past the threshold, $T func=$func side=$side uplo=$uplo trans=$trans n=$n" for
                    func in ('S', 'M'), side in test_flags(:side, ('L', 'R')), trans in test_flags(:trans, ('N', 'T', 'C'))
                B = side == 'L' ? rand(T, n, 4) .- T(0.5) : rand(T, 4, n) .- T(0.5)
                X = ArrayType(copy(B))
                unified_rectrxm!(side, uplo, trans, T(1.5), func, Ag, X)
                synchronize(X)
                @test all(isfinite, Array(X))
                @test trxm_residual_ratio(X, func, side, uplo, trans, 'N', T(1.5), A, B) <= LAPACK_TEST_THRESHOLD
            end
            @testset "A not written, $T, n=$n, uplo=$uplo" begin
                @test isequal(Array(Ag), Ar)
            end
        end
    end
end

# Each call lands in the expected source file (src/ or the backend's extension).
@testset "unified_rectrxm! dispatch" begin
    _slashes(p) = replace(p, "\\" => "/")
    n = 8
    A = Matrix(LowerTriangular(rand(Float32, n, n) .+ 1)) + Diagonal(10 * ones(Float32, n))
    B = rand(Float32, n, 2) .+ 1
    # The seven-argument form only delegates, so it lands in src/; extensions specialise the eight-argument one.
    @test endswith(_slashes(_method_file(unified_rectrxm!, 'L', 'L', 'N', 1.0f0, 'S', A, B)),
                   "src/dense/blas/trsm/rectrxm.jl")
    @test endswith(_slashes(_method_file(unified_rectrxm!, 'L', 'L', 'N', 'N', 1.0f0, 'S', A, B)),
                   "src/dense/blas/trsm/rectrxm.jl")

    # Backends with a vendor fast path; the rest stay on the portable kernels.
    fast = Dict("CUDA" => "ext/cuda/rectrxm.jl", "AMDGPU" => "ext/amdgpu/rectrxm.jl")
    for (name, AT, _) in available_gpu_backends()
        haskey(fast, name) || continue
        Ag, Bg = AT(A), AT(B)
        @test endswith(_slashes(_method_file(unified_rectrxm!, 'L', 'L', 'N', 'N', 1.0f0, 'S', Ag, Bg)),
                       fast[name])
    end
end

# diag = 'U' does not read the diagonal (NaN there), and the CPU kernels and vendor extensions agree on it.
@testset "unified_rectrxm! unit diagonal" begin
    @testset "$T func=$func side=$side uplo=$uplo trans=$trans diag=$dg" for
            T     in test_types((Float32, Float64)),
            func  in ['S', 'M'],
            side  in test_flags(:side, ['L', 'R']),
            uplo  in test_flags(:uplo, ['L', 'U']),
            trans in test_flags(:trans, ['N', 'T']),
            dg    in ['N', 'U']

        n, m = 32, 8
        A = uplo == 'L' ? Matrix(LowerTriangular(rand(T, n, n) .+ 1)) :
                          Matrix(UpperTriangular(rand(T, n, n) .+ 1))
        A += Diagonal(10 * ones(T, n))
        Ar = _urx_rogue(A, uplo, dg)
        B = side == 'L' ? rand(T, n, m) .+ 1 : rand(T, m, n) .+ 1

        B_cpu, A_cpu = copy(B), copy(Ar)
        unified_rectrxm!(side, uplo, trans, dg, one(T), func, A_cpu, B_cpu)
        @test all(isfinite, B_cpu)
        @test trxm_ratio(B_cpu, func, side, uplo, trans, dg, one(T), A, B; eps=eps(T)) <= BLAS_TEST_THRESHOLD
        @test isequal(A_cpu, Ar)

        for (name, AT, sync) in available_gpu_backends()
            name in ("CUDA", "AMDGPU") || continue
            T in backend_types(AT, (T,)) || continue
            Ag, Bg = AT(copy(Ar)), AT(copy(B))
            unified_rectrxm!(side, uplo, trans, dg, one(T), func, Ag, Bg)
            sync(Bg)
            @test all(isfinite, Array(Bg))
            @test trxm_ratio(Bg, func, side, uplo, trans, dg, one(T), A, B; eps=eps(T)) <= BLAS_TEST_THRESHOLD
            @test isequal(Array(Ag), Ar)
            # both paths give the same answer, within the two paths' error bounds
            @test Array(Bg) ≈ B_cpu rtol=1000 * n * eps(T)
        end
    end
end

# A B that does not match A is refused before any work; an empty B comes back as it is (n = 0 threw DivideError).
@testset "unified_rectrxm! sizes [$backend_name]" for (backend_name, ArrayType, _) in available_backends()
    A = ArrayType(Matrix{Float32}(I, 4, 4))
    @test_throws DimensionMismatch unified_rectrxm!('L', 'L', 'N', 'N', 1f0, 'S', A, ArrayType(zeros(Float32, 5, 2)))
    @test_throws DimensionMismatch unified_rectrxm!('R', 'L', 'N', 'N', 1f0, 'M', A, ArrayType(zeros(Float32, 2, 5)))
    @testset "empty B, func=$func" for func in ('S', 'M')
        @test size(unified_rectrxm!('L', 'L', 'N', 'N', 1f0, func, ArrayType(zeros(Float32, 0, 0)), ArrayType(zeros(Float32, 0, 3)))) == (0, 3)
    end
end

# BLAS reads flag letters regardless of case: lower case gives the upper-case result; any other letter is refused.
@testset "unified_rectrxm! flags [$backend_name]" for (backend_name, ArrayType, _) in available_backends()
    A, B = Float32.(tril(rand(8, 8)) + 8I), rand(Float32, 8, 3)
    @testset "lower case, side=$s uplo=$u trans=$t diag=$d func=$f" for s in ('L', 'R'), u in ('L', 'U'), t in ('N', 'T'), d in ('N', 'U'), f in ('S', 'M')
        Bs = s == 'L' ? B : copy(transpose(B))
        X = unified_rectrxm!(s, u, t, d, 1f0, f, ArrayType(A), ArrayType(copy(Bs)))
        @test Array(unified_rectrxm!(lowercase(s), lowercase(u), lowercase(t), lowercase(d), 1f0, lowercase(f), ArrayType(A), ArrayType(copy(Bs)))) == Array(X)
    end
    Ad, Bd = ArrayType(A), ArrayType(copy(B))
    @test_throws ArgumentError unified_rectrxm!('X', 'L', 'N', 'N', 1f0, 'S', Ad, Bd)
    @test_throws ArgumentError unified_rectrxm!('L', 'X', 'N', 'N', 1f0, 'S', Ad, Bd)
    @test_throws ArgumentError unified_rectrxm!('L', 'L', 'X', 'N', 1f0, 'S', Ad, Bd)
    @test_throws ArgumentError unified_rectrxm!('L', 'L', 'N', 'X', 1f0, 'S', Ad, Bd)
    @test_throws ArgumentError unified_rectrxm!('L', 'L', 'N', 'N', 1f0, 'X', Ad, Bd)
end

# A device view whose rows are not consecutive: the vendor solve runs on a contiguous copy (trsm G1).
@testset "a row-strided device view [$name]" for (name, AT, sync) in filter(b -> b[1] == "CUDA", available_backends())
    A = Float32.(tril(rand(8, 8)) + 8I)
    P = rand(Float32, 16, 3)
    Pd = AT(copy(P))
    NextLA.trsm!('L', 'L', 'N', 'N', 1f0, AT(A), view(Pd, 1:2:16, :))
    R = Array(Pd)
    @test R[1:2:16, :] ≈ LowerTriangular(A) \ P[1:2:16, :] && R[2:2:16, :] == P[2:2:16, :]
end

# The cuTile.jl kernel backend (ext/NextLAcuTileExt.jl).
#
# Needs an NVIDIA GPU of compute capability 8.0 or newer, CUDA.jl and cuTile.jl.
# cuTile is not a test dependency -- it requires Julia 1.11 and a CUDA 13
# driver -- so the file loads it if it can and is skipped otherwise.

function _cutile_available()
    try
        cuda = Base.require(Main, :CUDA)
        Base.invokelatest(cuda.functional) || return nothing
        Base.require(Main, :cuTile)
        Base.get_extension(NextLA, :NextLAcuTileExt) === nothing && return nothing
        return cuda
    catch e
        get(ENV, "NEXTLA_GPU_DEBUG", "0") == "1" && @warn "cuTile unavailable" exception = e
        return nothing
    end
end

const _CUTILE_CUDA = _cutile_available()

if _CUTILE_CUDA === nothing
    @info "cuTile backend tests skipped: CUDA.jl + cuTile.jl + a functional NVIDIA GPU are required"
else
Base.invokelatest() do
    CuArray = _CUTILE_CUDA.CuArray
    f64(X) = Float64.(Array(X))
    relerr(X, R) = norm(f64(X) - R) / norm(R)
    tri(uplo, M) = uplo == 'L' ? tril(M) : triu(M)
    # Float32 storage: the modes and the relative error each is allowed on
    # products of operands uniform in [-1/2, 1/2). TF32 and FP16 operands carry
    # 11 significant bits, so 2^-11 ~ 5e-4 per product.
    f32modes = ((:fp32, 1e-5), (:tf32, 2e-3), (:tf32x3, 1e-5), (:fp16, 2e-3))
    spd(n) = (X = rand(n, n) .- 0.5; X * X' / n + I)

    @testset "cuTile GEMM" begin
        @testset "$T :$p $tA$tB $dims" for (T, modes) in ((Float32, f32modes), (Float64, ((:fp64, 1e-13),))),
                (p, tol) in modes, tA in ('N', 'T'), tB in ('N', 'T'),
                dims in ((64, 128, 96), (97, 131, 67), (1, 5, 3))
            m, n, k = dims
            A = CuArray(rand(T, tA == 'N' ? (m, k) : (k, m)) .- T(0.5))
            B = CuArray(rand(T, tB == 'N' ? (k, n) : (n, k)) .- T(0.5))
            C = CuArray(rand(T, m, n))
            R = 0.75 .* (tA == 'N' ? f64(A) : f64(A)') * (tB == 'N' ? f64(B) : f64(B)') .- 0.5 .* f64(C)
            @test gemm!(CuTileKernels(precision=p), tA, tB, 0.75, A, B, -0.5, C) === C
            @test relerr(C, R) < tol
        end

        @testset "beta = 0 does not read C" begin
            A = CuArray(rand(Float32, 70, 40)); B = CuArray(rand(Float32, 40, 50))
            C = CuArray(fill(NaN32, 70, 50))
            gemm!(CuTileKernels(precision=:tf32x3), 'N', 'N', 1, A, B, 0, C)
            @test all(isfinite, Array(C))
            @test relerr(C, f64(A) * f64(B)) < 1e-5
        end

        @testset "alpha = 0 and empty contraction scale C" begin
            C0 = rand(Float32, 9, 7); C = CuArray(copy(C0))
            A = CuArray(fill(Inf32, 9, 4)); B = CuArray(rand(Float32, 4, 7))
            gemm!(CuTileKernels(), 'N', 'N', 0, A, B, 2, C)
            @test Array(C) ≈ 2 .* C0
            gemm!(CuTileKernels(), 'N', 'N', 1, CuArray(zeros(Float32, 9, 0)), CuArray(zeros(Float32, 0, 7)), 0, C)
            @test all(iszero, Array(C))
        end

        @testset "Float16 operands, Float32 accumulation" begin
            A = CuArray(Float16.(rand(Float32, 100, 80) .- 0.5f0)); B = CuArray(Float16.(rand(Float32, 80, 60) .- 0.5f0))
            R = f64(A) * f64(B)
            C32 = CuArray(zeros(Float32, 100, 60)); C16 = CuArray(zeros(Float16, 100, 60))
            gemm!(CuTileKernels(precision=:fp16), 'N', 'N', 1, A, B, 0, C32)
            gemm!(CuTileKernels(), 'N', 'N', 1, A, B, 0, C16)          # :native is :fp16 here
            @test relerr(C32, R) < 1e-5          # exact inputs: only the accumulation rounds
            @test relerr(C16, R) < 2e-3          # one rounding to Float16 on store
        end

        @testset "views" begin
            P = CuArray(rand(Float32, 200, 200) .- 0.5f0)
            A = view(P, 3:102, 5:84); B = view(P, 101:180, 1:60); C = CuArray(zeros(Float32, 100, 60))
            gemm!(CuTileKernels(precision=:fp32), 'N', 'N', 1, A, B, 0, C)
            @test relerr(C, f64(A) * f64(B)) < 1e-5
        end

        @testset "flush = $fl :$p" for fl in (0, 1, 2, 4), p in (:tf32, :tf32x3, :fp16)
            A = CuArray(rand(Float32, 130, 300) .- 0.5f0); B = CuArray(rand(Float32, 300, 70) .- 0.5f0)
            C = CuArray(zeros(Float32, 130, 70))
            gemm!(CuTileKernels(precision=p, flush=fl), 'N', 'N', 1, A, B, 0, C)
            @test relerr(C, f64(A) * f64(B)) < (p === :tf32x3 ? 1e-4 : 2e-3)
        end

        @testset "tile = $tile" for tile in ((32, 32, 16), (64, 128, 64), (128, 64, 8))
            A = CuArray(rand(Float32, 150, 90) .- 0.5f0); B = CuArray(rand(Float32, 90, 110) .- 0.5f0)
            C = CuArray(zeros(Float32, 150, 110))
            gemm!(CuTileKernels(precision=:tf32x3, tile=tile), 'N', 'N', 1, A, B, 0, C)
            @test relerr(C, f64(A) * f64(B)) < 1e-5
        end

        @testset "unsupported precision is an error, not a substitution" begin
            A64 = CuArray(rand(Float64, 8, 8)); C64 = CuArray(zeros(Float64, 8, 8))
            A32 = CuArray(rand(Float32, 8, 8)); C32 = CuArray(zeros(Float32, 8, 8))
            @test_throws ArgumentError gemm!(CuTileKernels(precision=:tf32), 'N', 'N', 1, A64, A64, 0, C64)
            @test_throws ArgumentError gemm!(CuTileKernels(precision=:fp16), 'N', 'N', 1, A64, A64, 0, C64)
            @test_throws ArgumentError gemm!(CuTileKernels(precision=:fp64), 'N', 'N', 1, A32, A32, 0, C32)
            @test_throws ArgumentError gemm!(CuTileKernels(precision=:fp32), 'N', 'N', 1, A32, A32, 0, C64)
            @test_throws ArgumentError gemm!(CuTileKernels(), 'N', 'N', 1, CuArray(rand(ComplexF32, 4, 4)),
                                             CuArray(rand(ComplexF32, 4, 4)), 0, CuArray(zeros(ComplexF32, 4, 4)))
            @test_throws DimensionMismatch gemm!(CuTileKernels(), 'N', 'N', 1, A32, CuArray(rand(Float32, 7, 8)), 0, C32)
            @test_throws ArgumentError gemm!(CuTileKernels(), 'X', 'N', 1, A32, A32, 0, C32)
        end
    end

    # The tiles the backend picks by size, on every transposition and with a
    # contracted dimension that is and is not a multiple of the tile: a tile
    # shape that the Tile IR compiler gets wrong shows up here.
    @testset "cuTile GEMM default tiles $T :$p $tA$tB $m×$n k=$k" for (T, modes) in ((Float32, f32modes), (Float16, ((:fp16, 2e-3),)), (Float64, ((:fp64, 1e-13),))),
            (p, tol) in modes, (tA, tB) in (('N', 'N'), ('N', 'T'), ('T', 'N'), ('T', 'T')),
            (m, n, k) in ((40, 40, 300), (200, 180, 100), (400, 500, 64), (600, 600, 70))
        A = CuArray(T.(rand(Float32, tA == 'N' ? (m, k) : (k, m)) .- 0.5f0))
        B = CuArray(T.(rand(Float32, tB == 'N' ? (k, n) : (n, k)) .- 0.5f0))
        C = CuArray(zeros(T === Float64 ? Float64 : Float32, m, n))
        gemm!(CuTileKernels(precision=p), tA, tB, 1, A, B, 0, C)
        R = (tA == 'N' ? f64(A) : f64(A)') * (tB == 'N' ? f64(B) : f64(B)')
        @test norm(f64(C) - R) / norm(R) < tol
    end

    @testset "cuTile SYRK" begin
        @testset "$T :$p $uplo$trans n=$n k=$k" for (T, modes) in ((Float32, f32modes), (Float64, ((:fp64, 1e-13),))),
                (p, tol) in modes, uplo in ('L', 'U'), trans in ('N', 'T'), (n, k) in ((128, 64), (150, 97), (40, 300), (1, 3))
            A = CuArray(rand(T, trans == 'N' ? (n, k) : (k, n)) .- T(0.5)); C = CuArray(rand(T, n, n))
            Ah, Ch = f64(A), f64(C)
            P = trans == 'N' ? Ah * Ah' : Ah' * Ah
            R = tri(uplo, -1.5 .* P .+ 0.5 .* Ch)
            @test syrk!(CuTileKernels(precision=p), uplo, trans, -1.5, A, 0.5, C) === C
            F = f64(C)
            # Relative to the size of the terms, not of their sum: alpha and beta
            # have opposite signs here, and on a 1 x 1 result the sum can cancel.
            Pabs = trans == 'N' ? abs.(Ah) * abs.(Ah)' : abs.(Ah)' * abs.(Ah)
            @test norm(tri(uplo, F) - R) / norm(tri(uplo, 1.5 .* Pabs .+ 0.5 .* abs.(Ch))) < tol
            @test (F - tri(uplo, F)) == (Ch - tri(uplo, Ch))        # other triangle untouched
        end

        @testset "beta = 0 and alpha = 0" begin
            A = CuArray(rand(Float32, 90, 50)); C0 = rand(Float32, 90, 90); C = CuArray(copy(C0))
            syrk!(CuTileKernels(precision=:tf32x3), 'L', 'N', 1, A, 0, C)
            F = f64(C); P = f64(A) * f64(A)'
            @test norm(tril(F) - tril(P)) / norm(P) < 1e-5
            @test triu(F, 1) == triu(Float64.(C0), 1)
            C = CuArray(copy(C0))
            syrk!(CuTileKernels(), 'U', 'N', 0, A, 3, C)
            @test triu(Array(C)) ≈ 3 .* triu(C0)
            @test tril(Array(C), -1) == tril(C0, -1)
        end

        @testset "errors" begin
            A = CuArray(rand(Float32, 8, 4))
            @test_throws DimensionMismatch syrk!(CuTileKernels(), 'L', 'N', 1, A, 0, CuArray(zeros(Float32, 9, 9)))
            @test_throws ArgumentError syrk!(CuTileKernels(), 'X', 'N', 1, A, 0, CuArray(zeros(Float32, 8, 8)))
            @test_throws ArgumentError syrk!(CuTileKernels(precision=:tf32), 'L', 'N', 1, CuArray(rand(Float64, 8, 4)),
                                             0, CuArray(zeros(Float64, 8, 8)))
        end
    end

    @testset "cuTile TRSM" begin
        @testset "$T :$p $leaf $side$uplo$tr$diag n=$n" for (T, modes) in ((Float32, ((:fp32, 1e-5), (:tf32, 1e-4), (:tf32x3, 1e-5), (:fp16, 1e-4))), (Float64, ((:fp64, 1e-13),))),
                (p, tol) in modes, leaf in (:invert, :substitute), side in ('L', 'R'), uplo in ('L', 'U'),
                tr in ('N', 'T'), diag in ('N', 'U'), n in (48, 200)
            m = 77
            Ah = tri(uplo, rand(n, n) .- 0.5) + n * I
            diag == 'U' && (Ah ./= n)
            A = CuArray(T.(Ah)); B = CuArray(T.(side == 'L' ? rand(n, m) .- 0.5 : rand(m, n) .- 0.5))
            Ah, Bh = f64(A), f64(B)
            M = tri(uplo, Ah); diag == 'U' && (M = M - Diagonal(M) + I)
            op = tr == 'N' ? M : M'
            R = side == 'L' ? op \ (0.5 .* Bh) : (0.5 .* Bh) / op
            kb = CuTileKernels(precision=p, trsm_leaf=leaf)
            @test trsm!(kb, side, uplo, tr, diag, 0.5, A, B) === B
            @test relerr(B, R) < tol
        end

        @testset "the strictly other triangle of A is never read" begin
            n = 100
            Ah = tril(rand(n, n) .- 0.5) + n * I
            A = CuArray(Float32.(Ah + triu(fill(NaN, n, n), 1))); B = CuArray(rand(Float32, n, 40))
            R = tril(f64(CuArray(Float32.(Ah)))) \ f64(B)
            trsm!(CuTileKernels(precision=:fp32), 'L', 'L', 'N', 'N', 1, A, B)
            @test relerr(B, R) < 1e-5
        end

        @testset "alpha = 0, leaf sizes, errors" begin
            A = CuArray(Float32.(tril(rand(64, 64)) + 64I)); B = CuArray(rand(Float32, 64, 10))
            trsm!(CuTileKernels(), 'L', 'L', 'N', 'N', 0, A, B)
            @test all(iszero, Array(B))
            for leaf in (16, 32, 128)
                n = 300
                Ah = tril(rand(n, n) .- 0.5) + n * I
                A = CuArray(Float32.(Ah)); B = CuArray(rand(Float32, n, 33)); R = tril(f64(A)) \ f64(B)
                trsm!(CuTileKernels(precision=:tf32x3, leaf=leaf), 'L', 'L', 'N', 'N', 1, A, B)
                @test relerr(B, R) < 1e-5
            end
            @test_throws DimensionMismatch trsm!(CuTileKernels(), 'L', 'L', 'N', 'N', 1, A, CuArray(rand(Float32, 63, 10)))
            @test_throws ArgumentError trsm!(CuTileKernels(), 'X', 'L', 'N', 'N', 1, A, B)
            @test_throws ArgumentError trsm!(CuTileKernels(precision=:fp64), 'L', 'L', 'N', 'N', 1, A, B)
        end
    end

    @testset "cuTile Cholesky" begin
        function check(T, n, uplo, kb, bs)
            A = CuArray(T.(spd(n))); A0 = f64(A)
            potrf_recursive!(A, bs; uplo=uplo, kernels=kb)
            F = f64(A); L = tri(uplo, F)
            res = (uplo == 'L' ? norm(L * L' - A0) : norm(L' * L - A0)) / norm(A0)
            return res, (F - L) == (A0 - tri(uplo, A0))
        end

        @testset "leaf $T $uplo n=$n" for T in (Float32, Float64, Float16), uplo in ('L', 'U'), n in (1, 7, 64)
            A = CuArray(T.(spd(n))); A0 = f64(A)
            _, info = potrf!(CuTileKernels(), uplo, A)
            F = f64(A); L = tri(uplo, F)
            res = (uplo == 'L' ? norm(L * L' - A0) : norm(L' * L - A0)) / norm(A0)
            @test info == 0
            @test res < (T === Float64 ? 1e-13 : T === Float32 ? 1e-5 : 5e-3)
            @test (F - L) == (A0 - tri(uplo, A0))
        end

        @testset "recursive $T :$p $uplo n=$n" for (T, modes) in ((Float32, ((:fp32, 1e-5), (:tf32, 1e-4), (:tf32x3, 1e-5), (:fp16, 1e-4))), (Float64, ((:fp64, 1e-13),)), (Float16, ((:fp16, 5e-3),))),
                (p, tol) in modes, uplo in ('L', 'U'), n in (64, 200, 513)
            res, untouched = check(T, n, uplo, CuTileKernels(precision=p), 4096)
            @test res < tol
            @test untouched
        end

        @testset "options: $name" for (name, kb, bs) in (
                ("substitution leaf", CuTileKernels(precision=:fp32, trsm_leaf=:substitute), 4096),
                ("leaf = 16", CuTileKernels(precision=:fp32, leaf=16), 4096),
                ("leaf = 64", CuTileKernels(precision=:fp32, leaf=64), 4096),
                ("block = leaf", CuTileKernels(precision=:fp32, block=32), 4096),
                ("block = 1024", CuTileKernels(precision=:tf32x3, block=1024), 4096),
                ("block size not a power of two", CuTileKernels(precision=:fp32), 100),
                ("leaf = 128", CuTileKernels(precision=:fp32, leaf=128), 4096),
                ("block size below the leaf", CuTileKernels(precision=:fp32), 24),
                ("vendor leaf", CuTileKernels(precision=:fp32, potrf_leaf=:vendor), 128),
                ("vendor leaf, substitution", CuTileKernels(precision=:fp32, potrf_leaf=:vendor, trsm_leaf=:substitute), 96),
                ("TF32 on top, FP32 below", LevelKernels(CuTileKernels(precision=:tf32), CuTileKernels(precision=:fp32)), 4096),
                ("TF32 on top, vendor below", LevelKernels(CuTileKernels(precision=:tf32), DefaultKernels()), 64),
                ("vendor on top, tiles below", LevelKernels(DefaultKernels(), CuTileKernels(precision=:tf32x3)), 4096))
            for uplo in ('L', 'U')
                res, untouched = check(Float32, 700, uplo, kb, bs)
                @test res < 1e-4
                @test untouched
            end
        end

        @testset "not positive definite: same pivot as the vendor path" begin
            for kb in (CuTileKernels(), CuTileKernels(trsm_leaf=:substitute), CuTileKernels(potrf_leaf=:vendor))
                Ah = spd(500); Ah[300, 300] = -1.0
                err = try
                    potrf_recursive!(CuArray(Float32.(Ah)), 128; kernels=kb); nothing
                catch e
                    e
                end
                @test err isa LinearAlgebra.PosDefException
                @test err.info == 300
            end
            A = CuArray(Float32[1 2; 2 1])
            @test potrf!(CuTileKernels(), 'L', A)[2] == 2
        end
    end

    # The mixed-storage container of NextLA.MixedPrecision, factored with the
    # tile kernels under it and with the vendor kernels: same container, same
    # block precisions, so the two residuals must be of the same size.
    @testset "cuTile under SymmMixedPrec" begin
        MP = NextLA.MixedPrecision
        function mixed_residual(A0, uplo, precisions, kb)
            H = f64(A0)
            mp = MP.SymmMixedPrec(A0, uplo; precisions=precisions)
            @test potrf_recursive!(mp; kernels=kb) === mp
            F = f64(MP.reconstruct_matrix(MP.TriMixedPrec(mp)))
            @test uplo == 'L' ? istril(F) : istriu(F)
            return (uplo == 'L' ? norm(F * F' - H) : norm(F' * F - H)) / norm(H)
        end
        @testset "$name $uplo n=$n $kn" for (name, precisions, tol) in (
                    ("f32", DataType[Float32], 1e-5), ("f32>f32", DataType[Float32, Float32], 1e-5),
                    ("f16>f32", DataType[Float16, Float32], 2e-3),
                    ("f16>f16>f32", DataType[Float16, Float16, Float32], 2e-3)),
                uplo in ('L', 'U'), n in (300, 1000),
                (kn, kb) in (("tf32x3", CuTileKernels(precision=:tf32x3)), ("native", CuTileKernels()))
            A0 = CuArray(Float32.(spd(n)))
            rv = mixed_residual(A0, uplo, precisions, DefaultKernels())
            rt = mixed_residual(A0, uplo, precisions, kb)
            @test rt < tol
            @test rt < 4 * rv + 1e-6
        end
        @testset "Float64 leaves" begin
            A0 = CuArray(Float32.(spd(300)))
            @test mixed_residual(A0, 'L', DataType[Float32, Float64], CuTileKernels()) < 1e-6
            # a tensor-core mode has no Float64 path: an error, not a substitution
            mp = MP.SymmMixedPrec(A0, 'L'; precisions=DataType[Float32, Float64])
            @test_throws ArgumentError potrf_recursive!(mp; kernels=CuTileKernels(precision=:tf32))
        end
        @testset "LevelKernels is refused" begin
            mp = MP.SymmMixedPrec(CuArray(Float32.(spd(200))), 'L'; precisions=DataType[Float16, Float32])
            @test_throws ArgumentError potrf_recursive!(mp; kernels=LevelKernels(CuTileKernels(), CuTileKernels()))
        end
    end
end
end

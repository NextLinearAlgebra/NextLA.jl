# Kernel backends: DefaultKernels, PortableKernels, LevelKernels and the
# CuTileKernels configuration. Everything here runs on the CPU and on whatever
# GPU backends are available; the cuTile kernels themselves are in cutile.jl.

@testset "kernel backends: configuration" begin
    @test DefaultKernels() isa AbstractKernelBackend
    @test PortableKernels() isa AbstractKernelBackend
    kb = CuTileKernels()
    @test kb.precision === :native && kb.leaf == 32 && kb.block == 0 && kb.trsm_leaf === :invert
    @test CuTileKernels(precision=:tf32x3, tile=(64, 64, 32), flush=2, leaf=32).tile == (64, 64, 32)
    @test_throws ArgumentError CuTileKernels(precision=:fp8)
    @test_throws ArgumentError CuTileKernels(leaf=48)          # not a power of two
    @test_throws ArgumentError CuTileKernels(leaf=256)
    @test CuTileKernels(leaf=64, block=512).block == 512
    @test_throws ArgumentError CuTileKernels(block=48)         # not a power of two
    @test_throws ArgumentError CuTileKernels(leaf=64, block=32) # smaller than the leaf
    @test_throws ArgumentError CuTileKernels(flush=-2)
    @test_throws ArgumentError CuTileKernels(trsm_leaf=:lu)
    @test_throws ArgumentError CuTileKernels(potrf_leaf=:cpu)
    @test_throws ArgumentError CuTileKernels(tile=(64, -1, 32))

    lk = LevelKernels(CuTileKernels(precision=:tf32), CuTileKernels(precision=:fp32), DefaultKernels())
    @test kernels_at(lk, 0).precision === :tf32
    @test kernels_at(lk, 1).precision === :fp32
    @test kernels_at(lk, 2) isa DefaultKernels
    @test kernels_at(lk, 17) isa DefaultKernels               # the last one, for every deeper level
    @test kernels_at(DefaultKernels(), 3) isa DefaultKernels
    @test_throws ArgumentError LevelKernels()
    @test_throws ArgumentError LevelKernels(lk, DefaultKernels())
end

@testset "kernel backends: CuTileKernels needs CuArrays and the extension" begin
    # On host arrays there is no tile kernel to run, whether or not cuTile is loaded.
    A = rand(Float32, 8, 8); B = rand(Float32, 8, 8); C = zeros(Float32, 8, 8)
    kb = CuTileKernels()
    @test_throws ArgumentError gemm!(kb, 'N', 'N', 1, A, B, 0, C)
    @test_throws ArgumentError syrk!(kb, 'L', 'N', 1, A, 0, C)
    @test_throws ArgumentError trsm!(kb, 'L', 'L', 'N', 'N', 1, A, B)
    @test_throws ArgumentError potrf!(kb, 'L', C)
end

@testset "kernel backends: $(nameof(typeof(kb))) [$backend_name]" for
        (backend_name, ArrayType, synchronize) in available_backends(),
        kb in (DefaultKernels(), PortableKernels())
    # The portable Cholesky/TRSM kernels are KernelAbstractions GPU kernels on
    # devices and plain loops on the CPU; both must give BLAS's answer.
    @testset "$T" for T in (Float32, Float64)
        rtol = test_rtol(T)
        m, n, k = 40, 28, 33

        @testset "gemm! $tA$tB" for tA in ('N', 'T'), tB in ('N', 'T')
            A0 = rand(T, tA == 'N' ? (m, k) : (k, m)); B0 = rand(T, tB == 'N' ? (k, n) : (n, k))
            C0 = rand(T, m, n)
            C = ArrayType(copy(C0))
            gemm!(kb, tA, tB, T(0.5), ArrayType(A0), ArrayType(B0), T(-2), C); synchronize(C)
            ref = T(0.5) * (tA == 'N' ? A0 : A0') * (tB == 'N' ? B0 : B0') - 2 * C0
            @test norm(Array(C) - ref) / norm(ref) < rtol
        end

        @testset "syrk! $uplo$trans" for uplo in ('L', 'U'), trans in ('N', 'T')
            A0 = rand(T, trans == 'N' ? (n, k) : (k, n)); C0 = rand(T, n, n)
            C = ArrayType(copy(C0))
            syrk!(kb, uplo, trans, T(-1), ArrayType(A0), T(1), C); synchronize(C)
            P = trans == 'N' ? A0 * A0' : A0' * A0
            tri = uplo == 'L' ? tril : triu
            F = Array(C)
            @test norm(tri(F) - tri(C0 - P)) / norm(P) < rtol
            @test (F - tri(F)) == (C0 - tri(C0))          # other triangle untouched
        end

        @testset "trsm! $side$uplo$tr" for side in ('L', 'R'), uplo in ('L', 'U'), tr in ('N', 'T')
            A0 = (uplo == 'L' ? tril : triu)(rand(T, n, n)) + T(n) * I
            B0 = rand(T, side == 'L' ? (n, k) : (k, n))
            B = ArrayType(copy(B0))
            trsm!(kb, side, uplo, tr, 'N', T(1), ArrayType(A0), B); synchronize(B)
            op = tr == 'N' ? A0 : A0'
            ref = side == 'L' ? op \ B0 : B0 / op
            @test norm(Array(B) - ref) / norm(ref) < rtol
        end

        @testset "potrf_recursive! $uplo n=$nn bs=$bs" for uplo in ('L', 'U'), (nn, bs) in ((64, 16), (100, 32))
            R = rand(T, nn, nn); A0 = R * R' + T(nn) * I
            A = ArrayType(copy(A0))
            potrf_recursive!(A, bs; uplo=uplo, kernels=kb); synchronize(A)
            F = Array(A)
            res = uplo == 'L' ? LowerTriangular(F) * LowerTriangular(F)' : UpperTriangular(F)' * UpperTriangular(F)
            @test norm(res - A0) / norm(A0) < rtol
        end
    end

    @testset "the kernels keyword changes nothing by default" begin
        R = rand(Float64, 96, 96); A0 = R * R' + 96I
        A1 = ArrayType(copy(A0)); A2 = ArrayType(copy(A0))
        potrf_recursive!(A1, 16); potrf_recursive!(A2, 16; kernels=DefaultKernels())
        synchronize(A1); synchronize(A2)
        @test Array(A1) == Array(A2)
    end

    @testset "LevelKernels of host backends" begin
        R = rand(Float64, 96, 96); A0 = R * R' + 96I
        A = ArrayType(copy(A0))
        potrf_recursive!(A, 16; kernels=LevelKernels(kb, DefaultKernels())); synchronize(A)
        L = LowerTriangular(Array(A))
        @test norm(L * L' - A0) / norm(A0) < test_rtol(Float64)
    end

    @testset "not positive definite" begin
        R = rand(Float64, 64, 64); A0 = R * R' + 64I; A0[40, 40] = -1.0
        @test_throws LinearAlgebra.PosDefException potrf_recursive!(ArrayType(copy(A0)), 16; kernels=kb)
    end
end

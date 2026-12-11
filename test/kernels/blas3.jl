# SYMM, SYR2K and TRMM behind the kernel backends (src/kernels/blas3.jl,
# ext/cutile/blas3.jl): every side, triangle, transposition and diagonal
# option, on sizes that are and are not multiples of a tile, against a Float64
# result formed on the host from the stored operands.
#
# The host part runs everywhere. The device part needs what cutile.jl needs and
# is included after it (it uses that file's _CUTILE_CUDA).

function _blas3_checks(toarr, kb, T, tol, dims)
    f64(X) = Float64.(Array(X))
    sym(A, uplo) = uplo == 'L' ? tril(A) + tril(A, -1)' : triu(A) + triu(A, 1)'
    function tri(A, uplo, diag)
        M = uplo == 'L' ? tril(A) : triu(A)
        return diag == 'U' ? M - Diagonal(M) + I : M
    end
    rel(X, R) = norm(f64(X) - R) / norm(R)
    for (m, n) in dims
        for side in ('L', 'R'), uplo in ('L', 'U')
            na = side == 'L' ? m : n
            A = toarr(T.(randn(na, na))); B = toarr(T.(randn(m, n))); C = toarr(T.(randn(m, n)))
            Ah, Bh, Ch = f64(A), f64(B), f64(C)
            S = sym(Ah, uplo)
            for (al, be) in ((1.0, 0.0), (-0.5, 1.5))
                C2 = copy(C)
                @test symm!(kb, side, uplo, al, A, B, be, C2) === C2
                R = side == 'L' ? al * S * Bh + be * Ch : al * Bh * S + be * Ch
                @test rel(C2, R) < tol
            end
            for trans in ('N', 'T'), diag in ('N', 'U')
                B2 = copy(B)
                @test trmm!(kb, side, uplo, trans, diag, 0.75, A, B2) === B2
                M = tri(Ah, uplo, diag); M = trans == 'N' ? M : Matrix(M')
                R = side == 'L' ? 0.75 * M * Bh : 0.75 * Bh * M
                @test rel(B2, R) < tol
            end
        end
        for uplo in ('L', 'U'), trans in ('N', 'T')
            A = toarr(T.(randn(trans == 'N' ? (m, n) : (n, m)) ./ 4))
            B = toarr(T.(randn(size(A)) ./ 4))
            C = toarr(T.(randn(m, m)))
            Ah, Bh, Ch = f64(A), f64(B), f64(C)
            tr = uplo == 'L' ? tril : triu
            for (al, be) in ((1.0, 0.0), (0.5, 1.5))
                C2 = copy(C)
                @test syr2k!(kb, uplo, trans, al, A, B, be, C2) === C2
                P = trans == 'N' ? Ah * Bh' + Bh * Ah' : Ah' * Bh + Bh' * Ah
                Pabs = trans == 'N' ? abs.(Ah) * abs.(Bh)' : abs.(Ah)' * abs.(Bh)
                F = f64(C2)
                # relative to the size of the terms (the two products can cancel)
                @test norm(tr(F) - tr(al * P + be * Ch)) / norm(tr(2al * Pabs + be * abs.(Ch))) < tol
                @test (F - tr(F)) == (Ch - tr(Ch))                 # other triangle untouched
            end
        end
    end
end

@testset "BLAS-3 backends: host" begin
    dims = ((70, 45), (64, 64), (33, 130))
    @testset "$(nameof(typeof(kb))) $T" for (kb, T, tol) in (
            (DefaultKernels(), Float64, 1e-13), (DefaultKernels(), Float32, 1e-5),
            (PortableKernels(), Float64, 1e-13), (PortableKernels(), Float32, 1e-5),
            (PortableKernels(), Float16, 5e-3))
        _blas3_checks(identity, kb, T, tol, dims)
    end
    @testset "arguments" begin
        A = randn(4, 4); B = randn(4, 3); C = randn(4, 3)
        for kb in (DefaultKernels(), PortableKernels())
            @test_throws DimensionMismatch symm!(kb, 'R', 'L', 1.0, A, B, 0.0, C)
            @test_throws ArgumentError symm!(kb, 'X', 'L', 1.0, A, B, 0.0, C)
            @test_throws DimensionMismatch syr2k!(kb, 'L', 'N', 1.0, B, B, 0.0, randn(3, 3))
            @test_throws ArgumentError syr2k!(kb, 'L', 'C', 1.0, B, B, 0.0, A)
            @test_throws DimensionMismatch trmm!(kb, 'R', 'L', 'N', 'N', 1.0, A, B)
            @test_throws ArgumentError trmm!(kb, 'L', 'L', 'N', 'X', 1.0, A, B)
        end
        kb = CuTileKernels()
        @test_throws ArgumentError symm!(kb, 'L', 'L', 1.0, A, B, 0.0, C)       # host arrays
        @test_throws ArgumentError syr2k!(kb, 'L', 'N', 1.0, B, B, 0.0, A)
        @test_throws ArgumentError trmm!(kb, 'L', 'L', 'N', 'N', 1.0, A, B)
        # degenerate
        @test symm!(PortableKernels(), 'L', 'L', 1.0, zeros(0, 0), zeros(0, 3), 0.0, zeros(0, 3)) == zeros(0, 3)
    end
end

if @isdefined(_CUTILE_CUDA) && _CUTILE_CUDA !== nothing
Base.invokelatest() do
    CuArray = _CUTILE_CUDA.CuArray
    dims = ((70, 45), (128, 128), (300, 257))
    @testset "BLAS-3 backends: device" begin
        @testset "$name $T" for (name, kb, T, tol) in (
                ("vendor", DefaultKernels(), Float64, 1e-13), ("vendor", DefaultKernels(), Float32, 1e-5),
                ("portable", PortableKernels(), Float64, 1e-13), ("portable", PortableKernels(), Float32, 1e-5),
                ("portable", PortableKernels(), Float16, 5e-3),
                ("cutile :fp64", CuTileKernels(precision=:fp64), Float64, 1e-13),
                ("cutile :fp32", CuTileKernels(precision=:fp32), Float32, 1e-5),
                ("cutile :tf32", CuTileKernels(precision=:tf32), Float32, 3e-3),
                ("cutile :tf32x3", CuTileKernels(precision=:tf32x3), Float32, 1e-5),
                ("cutile :fp16", CuTileKernels(precision=:fp16), Float32, 3e-3),
                ("cutile :fp16", CuTileKernels(precision=:fp16), Float16, 5e-3))
            _blas3_checks(CuArray, kb, T, tol, dims)
        end
        @testset "cuTile: views, modes the operands cannot serve" begin
            A = CuArray(randn(Float32, 200, 200)); B = CuArray(randn(Float32, 200, 200))
            Av, Bv = view(A, 3:150, 5:152), view(B, 9:156, 20:99)
            kb = CuTileKernels(precision=:tf32x3)
            R = 0.5 * tril(Float64.(Array(Av))) * Float64.(Array(Bv))
            trmm!(kb, 'L', 'L', 'N', 'N', 0.5, Av, Bv)
            @test norm(Float64.(Array(Bv)) - R) / norm(R) < 1e-5
            D = CuArray(randn(4, 4))
            @test_throws ArgumentError symm!(CuTileKernels(precision=:tf32), 'L', 'L', 1.0, D, D, 0.0, copy(D))
            @test_throws ArgumentError trmm!(CuTileKernels(precision=:fp16), 'L', 'L', 'N', 'N', 1.0, D, copy(D))
        end
    end
end
end

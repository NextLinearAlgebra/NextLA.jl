# TRMM kernel drivers and trmm! (src/dense/blas/trsm/trmm.jl); the short form trmm forwards to trmm!.

test_params(m = "the other dimension of B", n = "order of the triangle A")   # the number options it takes (--params)

const _TRMM_DRIVERS = Dict(('L', 'L') => LeftLowerTRMM!, ('L', 'U') => LeftUpperTRMM!,
                           ('R', 'L') => RightLowerTRMM!, ('R', 'U') => RightUpperTRMM!)

# A as callers pass it: NaN in the triangle not referenced, and on the diagonal for a unit diagonal (dblat3's ROGUE value).
function _trmm_rogue(A, uplo, unit)
    R = copy(A)
    for j in axes(R, 2), i in axes(R, 1)
        (uplo == 'L' ? i < j : i > j) && (R[i, j] = NaN)
    end
    unit && (R[LinearAlgebra.diagind(R)] .= NaN)
    return R
end

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "TRMM kernel drivers [$backend_name]" begin
        @testset "$T, side=$side, uplo=$uplo, unitdiag=$unit, n=$n, m=$m" for T in backend_types(ArrayType, (TEST_TYPES..., Float16)),
                side in test_flags(:side, ('L', 'R')), uplo in test_flags(:uplo, ('L', 'U')), unit in test_flags(:diag, (false, true)),
                n in test_values(:n, (1, 8, 16); valid = n -> n <= 16 || "the kernels hold up to 16 rows"), m in test_values(:m, (1, 5, 16, 17, 40))
            A = (uplo == 'L' ? tril : triu)(rand(T, n, n) .- T(0.5))
            Ar = _trmm_rogue(A, uplo, unit)
            B = side == 'L' ? rand(T, n, m) .- T(0.5) : rand(T, m, n) .- T(0.5)
            X, Ag = ArrayType(copy(B)), ArrayType(Ar)
            _TRMM_DRIVERS[(side, uplo)](Ag, X, unit)
            synchronize(X)
            @test all(isfinite, Array(X))
            @test trmm_ratio(X, side, uplo, 'N', unit ? 'U' : 'N', 1, A, B; eps=Float64(eps(real(T)))) <= BLAS_TEST_THRESHOLD
            @test isequal(Array(Ag), Ar)   # A is not written
        end

        # The short form trmm honours every flag and returns B, as trmm! does (B3).
        @testset "trmm equals trmm!, $T, transa=$ta, diag=$dg" for T in backend_types(ArrayType, (Float16, Float32, Float64)), ta in ('N', 'T'), dg in ('N', 'U')
            A, B = ArrayType(T.(triu(rand(40, 40)))), rand(T, 40, 4)
            X1, X2 = ArrayType(copy(B)), ArrayType(copy(B))
            @test NextLA.trmm('L', 'U', ta, dg, A, X1, T(2)) === X1
            NextLA.trmm!('L', 'U', ta, dg, T(2), A, X2)
            @test Array(X1) == Array(X2)
        end

        # A triangle past the 16-row tile, or one that does not match B, is refused before any work.
        @testset "driver sizes" begin
            @test_throws ArgumentError LeftLowerTRMM!(ArrayType(Matrix{Float32}(I, 17, 17)), ArrayType(zeros(Float32, 17, 2)))
            @test_throws DimensionMismatch RightUpperTRMM!(ArrayType(Matrix{Float32}(I, 4, 4)), ArrayType(zeros(Float32, 2, 5)))
        end
    end
end

# trmm! on every backend: every flag, every type, alpha != 1, vendor path.
@testset "trmm! (BLAS order, over unified_rectrxm!)" begin
    _slashes(p) = replace(p, "\\" => "/")
    @test :trmm! in names(NextLA)
    @test NextLA.trmm! !== LinearAlgebra.BLAS.trmm!

    fast = Dict("CUDA" => "ext/cuda/rectrxm.jl", "AMDGPU" => "ext/amdgpu/rectrxm.jl")
    targets = [("CPU", Array, _ -> nothing); available_gpu_backends()]
    for (name, AT, sync) in targets
        @testset "[$name] $fn T=$T side=$side uplo=$uplo trans=$trans diag=$dg" for
                T     in backend_types(AT, (Float32, Float64, ComplexF32, ComplexF64, Float16)),
                fn    in (trmm!,),
                side  in test_flags(:side, ('L', 'R')),
                uplo  in test_flags(:uplo, ('L', 'U')),
                trans in test_flags(:trans, ('N', 'T', 'C')),
                dg    in test_flags(:diag, ('N', 'U'))

            n, m = 48, 5
            # Small off-diagonal part, so the triangle is well conditioned with or without its diagonal.
            L = T(0.1) .* rand(T, n, n)
            A = (uplo == 'L' ? Matrix(LowerTriangular(L)) : Matrix(UpperTriangular(L))) +
                Diagonal(fill(T(2), n))
            Ar = _trmm_rogue(A, uplo, dg == 'U')
            B = side == 'L' ? rand(T, n, m) .+ 1 : rand(T, m, n) .+ 1
            alpha = T(1.5)

            Ag, Bg = AT(Ar), AT(B)
            out = fn(side, uplo, trans, dg, alpha, Ag, Bg)
            sync(Bg)
            @test out === Bg                        # in place, like BLAS
            @test all(isfinite, Array(Bg))
            @test trxm_ratio(Bg, fn === trsm! ? 'S' : 'M', side, uplo, trans, dg, alpha, A, B; eps=Float64(eps(real(T)))) <= BLAS_TEST_THRESHOLD
            @test isequal(Array(Ag), Ar)
        end

        if haskey(fast, name)
            @testset "[$name] reaches the vendor library" begin
                for T in backend_types(AT, (Float32, Float64, ComplexF32, ComplexF64))
                    Ag = AT(Matrix(LowerTriangular(rand(T, 8, 8))) + Diagonal(fill(T(2), 8)))
                    Bg = AT(rand(T, 8, 3))
                    # the wrapper is generic; what it calls is the extension method
                    @test endswith(_slashes(_method_file(unified_rectrxm!, 'L', 'L', 'N', 'N',
                                                         T(1), 'M', Ag, Bg)), fast[name])
                end
                # Float16 keeps the portable path.
                Ag, Bg = AT(Matrix(LowerTriangular(rand(Float16, 8, 8))) + 2I), AT(rand(Float16, 8, 3))
                @test endswith(_slashes(_method_file(unified_rectrxm!, 'L', 'L', 'N', 'N',
                                                     Float16(1), 'M', Ag, Bg)), "src/dense/blas/trsm/rectrxm.jl")
            end
        end
    end
end


# trmm! into a separate C: C = alpha op(A) B (or B op(A)), B untouched; C = B is in place.
@testset "trmm! with a separate output" begin
    targets = [("CPU", Array, _ -> nothing); available_gpu_backends()]
    for (name, AT, sync) in targets
        @testset "[$name] $T side=$side uplo=$uplo trans=$trans" for
                T     in backend_types(AT, (Float32, Float64, ComplexF32, ComplexF64, Float16)),
                side  in test_flags(:side, ('L', 'R')),
                uplo  in test_flags(:uplo, ('L', 'U')),
                trans in test_flags(:trans, ('N', 'T', 'C'))

            n, m = 24, 5
            L = T(0.1) .* rand(T, n, n)
            A = (uplo == 'L' ? Matrix(LowerTriangular(L)) : Matrix(UpperTriangular(L))) +
                Diagonal(fill(T(2), n))
            Ar = _trmm_rogue(A, uplo, false)
            B = side == 'L' ? rand(T, n, m) : rand(T, m, n)
            alpha = T(1.5)

            Ag, Bg = AT(Ar), AT(B)
            Cg = AT(zeros(T, size(B)))
            out = trmm!(side, uplo, trans, 'N', alpha, Ag, Bg, Cg)
            sync(Cg)
            e = Float64(eps(real(T)))
            @test out === Cg
            @test all(isfinite, Array(Cg))
            @test trmm_ratio(Cg, side, uplo, trans, 'N', alpha, A, B; eps=e) <= BLAS_TEST_THRESHOLD
            @test Array(Bg) == B                      # B untouched

            Bi = AT(B)                                 # C = B: the in-place form
            trmm!(side, uplo, trans, 'N', alpha, Ag, Bi, Bi)
            sync(Bi)
            @test trmm_ratio(Bi, side, uplo, trans, 'N', alpha, A, B; eps=e) <= BLAS_TEST_THRESHOLD
        end
    end
    @testset "rejects a C of the wrong size" begin
        A = Matrix(LowerTriangular(rand(4, 4))) + 2I
        @test_throws DimensionMismatch trmm!('L', 'L', 'N', 'N', 1.0, A, rand(4, 2), zeros(3, 2))
    end
end

# trmm! takes lower-case flags, as BLAS does (it read 't' as 'N').
@testset "trmm! lower-case flags [$backend_name]" for (backend_name, ArrayType, _) in available_backends()
    A, B = Float32.(tril(rand(8, 8)) + 8I), rand(Float32, 8, 3)
    X = NextLA.trmm!('L', 'L', 'T', 'U', 2f0, ArrayType(A), ArrayType(copy(B)))
    @test Array(NextLA.trmm!('l', 'l', 't', 'u', 2f0, ArrayType(A), ArrayType(copy(B)))) == Array(X)
end

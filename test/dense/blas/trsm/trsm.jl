# TRSM kernel drivers (src/dense/blas/trsm/trsm_kernels.jl) and trsm!; more than 1024 rows are refused (B20), the short form trsm forwards to trsm!.

test_params(m = "the other dimension of B", n = "order of the triangle A")   # the number options it takes (--params)

const _TRSM_DRIVERS = Dict(('L', 'L') => LeftLowerTRSM!, ('L', 'U') => LeftUpperTRSM!,
                           ('R', 'L') => RightLowerTRSM!, ('R', 'U') => RightUpperTRSM!)

# A well-conditioned triangle: diagonal in [1, 1.5], off-diagonal of size 1/n.
function _trsm_triangle(T, n, uplo)
    A = (uplo == 'L' ? tril : triu)((rand(T, n, n) .- T(0.5)) ./ T(n))
    A[LinearAlgebra.diagind(A)] .= one(T) .+ rand(T, n) ./ 2
    return A
end

# A as callers pass it: NaN in the triangle not referenced, and on the diagonal for a unit diagonal (dblat3's ROGUE value).
function _trsm_rogue(A, uplo, unit)
    R = copy(A)
    for j in axes(R, 2), i in axes(R, 1)
        (uplo == 'L' ? i < j : i > j) && (R[i, j] = NaN)
    end
    unit && (R[LinearAlgebra.diagind(R)] .= NaN)
    return R
end

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "TRSM kernel drivers [$backend_name]" begin
        @testset "$T, side=$side, uplo=$uplo, unitdiag=$unit, n=$n, m=$m" for T in backend_types(ArrayType, (TEST_TYPES..., Float16)),
                side in test_flags(:side, ('L', 'R')), uplo in test_flags(:uplo, ('L', 'U')), unit in test_flags(:diag, (false, true)),
                n in test_values(:n, (1, 16, 33, 256); valid = n -> n <= 1024 || "the kernels hold up to 1024 rows"), m in test_values(:m, (1, 8))
            A = _trsm_triangle(T, n, uplo)
            Ar = _trsm_rogue(A, uplo, unit)
            B = side == 'L' ? rand(T, n, m) .- T(0.5) : rand(T, m, n) .- T(0.5)
            X, Ag = ArrayType(copy(B)), ArrayType(Ar)
            _TRSM_DRIVERS[(side, uplo)](Ag, X, unit)
            synchronize(X)
            @test all(isfinite, Array(X))
            @test trsm_ratio(X, side, uplo, 'N', unit ? 'U' : 'N', 1, A, B; eps=Float64(eps(real(T)))) <= BLAS_TEST_THRESHOLD
            @test isequal(Array(Ag), Ar)   # A is not written
        end

        # The largest size the kernels hold (the normwise LAPACK ratio: the element ratio nears 16 at this n); a fixed size, so not run with --n.
        _test_option(:n) === nothing || _test_note("skipped the n = 1024 and n = 1025 limit cases: their sizes are fixed")
        _test_option(:n) === nothing && @testset "n = 1024, $T, $(side)$(uplo), unitdiag=$unit" for T in backend_types(ArrayType, (Float32, Float64)),
                side in test_flags(:side, ('L', 'R')), uplo in test_flags(:uplo, ('L', 'U')), unit in test_flags(:diag, (false, true))
            A = _trsm_triangle(T, 1024, uplo)
            Ar = _trsm_rogue(A, uplo, unit)
            B = side == 'L' ? rand(T, 1024, 2) .- T(0.5) : rand(T, 2, 1024) .- T(0.5)
            X, Ag = ArrayType(copy(B)), ArrayType(Ar)
            _TRSM_DRIVERS[(side, uplo)](Ag, X, unit)
            synchronize(X)
            @test all(isfinite, Array(X))
            @test trxm_residual_ratio(X, 'S', side, uplo, 'N', unit ? 'U' : 'N', 1, A, B) <= LAPACK_TEST_THRESHOLD
            @test isequal(Array(Ag), Ar)
        end

        # The short form trsm honours every flag and returns B, as trsm! does (B3).
        @testset "trsm equals trsm!, $T, transa=$ta, diag=$dg" for T in backend_types(ArrayType, (Float16, Float32, Float64)), ta in ('N', 'T'), dg in ('N', 'U')
            A, B = ArrayType(T.(triu(rand(9, 9)) + 9I)), rand(T, 9, 4)
            X1, X2 = ArrayType(copy(B)), ArrayType(copy(B))
            @test NextLA.trsm('L', 'U', ta, dg, A, X1, T(2)) === X1
            NextLA.trsm!('L', 'U', ta, dg, T(2), A, X2)
            @test Array(X1) == Array(X2)
        end

        # Sizes the kernels cannot hold (1025 rows; 1024 is held, above) or that do not match B are refused before any work (B20); an empty B is a no-op.
        @testset "driver sizes" begin
            Id(n) = ArrayType(Matrix{Float32}(I, n, n))
            for (side, uplo) in (('L', 'L'), ('L', 'U'), ('R', 'L'), ('R', 'U'))
                @test_throws ArgumentError _TRSM_DRIVERS[(side, uplo)](Id(1025), ArrayType(zeros(Float32, side == 'L' ? (1025, 1) : (1, 1025))))
            end
            @test_throws DimensionMismatch LeftLowerTRSM!(Id(4), ArrayType(zeros(Float32, 5, 2)))
            @test_throws DimensionMismatch RightUpperTRSM!(Id(4), ArrayType(zeros(Float32, 2, 5)))
            @test LeftUpperTRSM!(Id(0), ArrayType(zeros(Float32, 0, 3))) === nothing
        end

        # trsm! takes the 1025 rows the kernels refuse: it recurses (unified_rectrxm!; larger n in rectrxm.jl).
        _test_option(:n) === nothing && @testset "trsm! at n = 1025, $T, $(side)$(uplo)" for T in backend_types(ArrayType, (Float32, Float64)),
                side in test_flags(:side, ('L', 'R')), uplo in test_flags(:uplo, ('L', 'U'))
            A = _trsm_triangle(T, 1025, uplo)
            B = side == 'L' ? rand(T, 1025, 2) .- T(0.5) : rand(T, 2, 1025) .- T(0.5)
            X = ArrayType(copy(B))
            NextLA.trsm!(side, uplo, 'N', 'N', T(1.5), ArrayType(_trsm_rogue(A, uplo, false)), X)
            synchronize(X)
            @test trxm_residual_ratio(X, 'S', side, uplo, 'N', 'N', T(1.5), A, B) <= LAPACK_TEST_THRESHOLD
        end
    end
end

# trsm! on every backend: every flag, every type, alpha != 1, vendor path.
@testset "trsm! (BLAS order, over unified_rectrxm!)" begin
    _slashes(p) = replace(p, "\\" => "/")
    @test :trsm! in names(NextLA)
    @test NextLA.trsm! !== LinearAlgebra.BLAS.trsm!
    @test :unified_rectrxm! in names(NextLA)

    fast = Dict("CUDA" => "ext/cuda/rectrxm.jl", "AMDGPU" => "ext/amdgpu/rectrxm.jl")
    targets = [("CPU", Array, _ -> nothing); available_gpu_backends()]
    for (name, AT, sync) in targets
        @testset "[$name] $fn T=$T side=$side uplo=$uplo trans=$trans diag=$dg" for
                T     in backend_types(AT, (Float32, Float64, ComplexF32, ComplexF64, Float16)),
                fn    in (trsm!,),
                side  in test_flags(:side, ('L', 'R')),
                uplo  in test_flags(:uplo, ('L', 'U')),
                trans in test_flags(:trans, ('N', 'T', 'C')),
                dg    in test_flags(:diag, ('N', 'U'))

            n, m = 48, 5
            # Small off-diagonal part, so the triangle is well conditioned with or without its diagonal.
            L = T(0.1) .* rand(T, n, n)
            A = (uplo == 'L' ? Matrix(LowerTriangular(L)) : Matrix(UpperTriangular(L))) +
                Diagonal(fill(T(2), n))
            Ar = _trsm_rogue(A, uplo, dg == 'U')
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
                                                         T(1), 'S', Ag, Bg)), fast[name])
                end
                # Float16 keeps the portable path.
                Ag, Bg = AT(Matrix(LowerTriangular(rand(Float16, 8, 8))) + 2I), AT(rand(Float16, 8, 3))
                @test endswith(_slashes(_method_file(unified_rectrxm!, 'L', 'L', 'N', 'N',
                                                     Float16(1), 'S', Ag, Bg)), "src/dense/blas/trsm/rectrxm.jl")
            end
        end
    end
end

# trsm! takes lower-case flags, as BLAS does (it read 't' as 'N').
@testset "trsm! lower-case flags [$backend_name]" for (backend_name, ArrayType, _) in available_backends()
    A, B = Float32.(tril(rand(8, 8)) + 8I), rand(Float32, 8, 3)
    X = NextLA.trsm!('L', 'L', 'T', 'U', 2f0, ArrayType(A), ArrayType(copy(B)))
    @test Array(NextLA.trsm!('l', 'l', 't', 'u', 2f0, ArrayType(A), ArrayType(copy(B)))) == Array(X)
end

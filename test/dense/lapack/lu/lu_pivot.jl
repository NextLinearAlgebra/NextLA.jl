# LU with pivoting on a NextLAMatrix, getrf2!, geru!, laswp (src/dense/lapack/lu/lu_pivot.jl); CPU only; Float16 through the generic path.

test_params(m = "rows of A", n = "columns of A")   # the number options it takes (--params)

function _lu_factors(F)
    m, n = size(F.factors)
    L = tril(F.factors[1:m, 1:min(m, n)])
    for i in 1:min(m, n); L[i, i] = 1; end
    return L, triu(F.factors[1:min(m, n), 1:n])
end

# Diagonally dominant in its leading min(m, n) square, so LU needs no pivoting.
function _lu_dominant(T, m, n)
    A = rand(T, m, n) .- T(0.5)
    k = min(m, n)
    A[1:k, 1:k] += T(2 * max(m, n)) * I
    return A
end

const _LU_SHAPES = ((1, 1), (2, 2), (10, 10), (10, 9), (10, 11), (100, 100), (100, 90), (100, 110),
                    (257, 257), (20, 1), (1, 20))

cpu_wanted() && @testset "LU on a NextLAMatrix" begin
    @testset "$entry, $(nameof(typeof(pivot))), $T, $m×$n, $kind" for T in test_types((Float16, TEST_TYPES...)),
            (entry, pivot) in (("lu!", NoPivot()), ("lu!", RowNonZero()), ("lu!", RowMaximum()), ("lu!", CompletePivoting()),
                               ("lu! default", nothing),
                               ("generic_lufact!", NoPivot()), ("generic_lufact!", RowNonZero()),
                               ("generic_lufact!", RowMaximum()), ("generic_lufact!", CompletePivoting())),
            (m, n) in test_cases((:m, :n), _LU_SHAPES), kind in (:matrix1, :matrix2)
        pivots = !(pivot isa Union{NoPivot, RowNonZero})
        big_scale, big_cond = T === Float16 ? (10, 1e3) : (1e3, 1e6)   # Float16 overflows past 65504
        A = !pivots ? (kind == :matrix1 ? _lu_dominant(T, m, n) : _lu_dominant(T, m, n) .* T(big_scale)) :
            randsvd(T, m, n; cond = kind == :matrix1 ? 1e2 : big_cond, mode = kind == :matrix1 ? :geometric : :one_large)
        M = NextLAMatrix{T}(copy(A))
        F = entry == "lu! default" ? LinearAlgebra.lu!(M) :
            entry == "lu!" ? LinearAlgebra.lu!(M, pivot) : LinearAlgebra.generic_lufact!(M, pivot)
        L, U = _lu_factors(F)
        p = LinearAlgebra.ipiv2perm(F.ipiv, m)
        q = hasproperty(F, :jpiv) ? LinearAlgebra.ipiv2perm(F.jpiv, n) : (1:n)
        @test lu_ratio(L, U, A[p, q]; eps=Float64(eps(real(T)))) <= LAPACK_TEST_THRESHOLD
    end

    @testset "empty matrices, $m×$n" for (m, n) in ((0, 0), (0, 3), (3, 0))
        F = LinearAlgebra.lu!(NextLAMatrix{Float64}(zeros(m, n)), RowMaximum())
        @test size(F.factors) == (m, n)
    end

    @testset "geru!, $T, $m×$n" for T in test_types((Float16, TEST_TYPES...)), (m, n) in test_cases((:m, :n), ((0, 3), (3, 0), (1, 1), (5, 4), (40, 33)))
        α = T <: Complex ? T(-0.7, 0.3) : T(-0.7)
        x, y, A0 = rand(T, m) .- T(0.5), rand(T, n) .- T(0.5), rand(T, m, n) .- T(0.5)
        A = copy(A0)
        NextLA.geru!(α, x, y, A)
        exact = big.(A0) .+ big(α) .* big.(x) .* transpose(big.(y))
        scale = abs.(big.(A0)) .+ abs(big(α)) .* abs.(big.(x)) .* transpose(abs.(big.(y)))
        # two products and a sum: γ3 for real types, about 6.7u for complex
        @test all(abs.(big.(A) .- exact) .<= (T <: Complex ? 8 : 4) * eps(real(T)) / 2 .* scale)
    end

    @testset "geru! with α = 0 leaves A unchanged, even with NaN in x, $T" for T in test_types((Float16, TEST_TYPES...))
        A0 = rand(T, 3, 3)
        A = copy(A0)
        NextLA.geru!(zero(T), T[NaN, Inf, 1], rand(T, 3), A)
        @test A == A0
    end

    # laswp applies ipiv[k1:k2] in order (incx = 1), reversed (-1) or not at all (0), as dlaswp.
    @testset "laswp, n=$n, incx=$incx" for n in test_values(:n, (5, 40, 70)), incx in (1, -1, 0)
        m = 8
        A0, ipiv = rand(m, n), [rand(k:m) for k in 1:m]
        A = copy(A0)
        NextLA.laswp(A, 2, 6, ipiv, incx)
        ref = copy(A0)
        for k in (incx > 0 ? (2:6) : incx < 0 ? (6:-1:2) : (1:0))
            ref[[k, ipiv[k]], :] = ref[[ipiv[k], k], :]
        end
        @test A == ref
    end
end

# getrf2! returns (A, ipiv, info) on every path, including the early exits and singular blocks.
cpu_wanted() && @testset "getrf2! returns (A, ipiv, info) on every path" begin
    for T in test_types(TEST_TYPES)
        # quick return (0×0)
        A = zeros(T, 0, 0)
        Af, ipiv, info = NextLA.getrf2!(A, Int[], 0)
        @test Af === A
        @test info == 0

        # m == 1 with a zero pivot: singular, reported through info
        A = zeros(T, 1, 1)
        _, _, info = NextLA.getrf2!(A, Vector{Int}(undef, 1), 0)
        @test info == 1

        # n == 1, all zero: the other single-column exit
        A = zeros(T, 4, 1)
        _, _, info = NextLA.getrf2!(A, Vector{Int}(undef, 1), 0)
        @test info == 1

        # a singular block inside the recursion: info is the failing column, offset by the split
        A = T[1 0; 0 0]
        _, _, info = NextLA.getrf2!(A, Vector{Int}(undef, 2), 0)
        @test info == 2

        # and a non-singular matrix still factors, with info == 0
        A0 = T[4 1; 1 3]
        A = copy(A0)
        Af, ipiv, info = NextLA.getrf2!(A, Vector{Int}(undef, 2), 0)
        @test info == 0
        L = UnitLowerTriangular(Af)
        U = UpperTriangular(Af)
        @test L * U ≈ A0[LinearAlgebra.ipiv2perm(ipiv, 2), :]

        # lu! with check=false reports the singular matrix through info
        F = LinearAlgebra.lu!(NextLAMatrix{T}(T[1 0; 0 0]), RowMaximum(); check=false)
        @test F.info == 2
        @test_throws LinearAlgebra.SingularException LinearAlgebra.lu!(
            NextLAMatrix{T}(T[1 0; 0 0]), RowMaximum())
    end

    # getrf2! takes BLAS types only.
    @test_throws MethodError NextLA.getrf2!(Float16[4 1; 1 3], Vector{Int}(undef, 2), 0)
end

# getc2! on 0×0 and 1×1 returns its LU; a tiny 1×1 pivot is set to smlnum with info = 1.
cpu_wanted() && @testset "getc2! on 0×0 and 1×1, $T" for T in test_types((Float32, Float64))
    F = getc2!(NextLAMatrix{T}(zeros(T, 0, 0)), CompletePivoting())
    @test F isa NextLA.LU && isempty(F.ipiv) && isempty(F.jpiv) && F.info == 0
    F = getc2!(NextLAMatrix{T}(fill(T(3), 1, 1)), CompletePivoting())
    @test F.factors == fill(T(3), 1, 1) && F.ipiv == [1] && F.jpiv == [1] && F.info == 0
    tiny = fill(floatmin(T), 1, 1)   # below smlnum = floatmin / eps
    @test_throws LinearAlgebra.SingularException getc2!(NextLAMatrix{T}(copy(tiny)), CompletePivoting())
    F = getc2!(NextLAMatrix{T}(copy(tiny)), CompletePivoting(); allowsingular=true)
    @test F.info == 1 && F.factors[1, 1] > floatmin(T)
end

# cholesky_blocked! (src/dense/lapack/cholesky/potrf_blocked.jl): blocked Cholesky, GPU only, real types.

test_params(n = "order of A", block = "block size (at most 64)")   # the number options it takes (--params)

# Float16 built in Float32 and rounded (Float16 matmul is slow at the big sizes).
_cholb_spd(T, n) = T === Float16 ? Float16.(_cholb_spd(Float32, n)) : (R = rand(T, n, n) .- T(0.5); S = R * R' + T(n) * I; (S + S') / 2)

# Componentwise backward error max |LLᵀ - A| ./ (|L||Lᵀ| + (n+1) η max lᵢᵢ), η the type's smallest subnormal (Higham 2002, §2.1, Thm 10.3).
function _cholb_cw(F, A)
    Fd = Float64.(tril(Array(F))); n = size(Fd, 1)
    L = LowerTriangular(Fd)
    G = abs.(L) * abs.(L') .+ (n + 1) * Float64(nextfloat(zero(eltype(A)))) * maximum(abs, diag(Fd))
    return maximum(abs.(L * L' .- Float64.(Array(A))) ./ G)
end

# Float16 roundings allowed per entry: a host model in Float16 arithmetic needs at most 10 up to n = 2000, a skipped block update over 900.
const _CHOLB_F16_ROUNDINGS = 30

for (backend_name, ArrayType, synchronize) in available_gpu_backends()
    @testset "CHOLESKY_BLOCKED [$backend_name]" begin
        # dpot01's ratio (Float16 also componentwise: dpot01 cannot fail past n = 34), both kernels, which agree exactly; 128 is two full blocks.
        @testset "$T, n=$n, block=$bs" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
                (n, bs) in test_cases((:n, :block), ((1, 1), (7, 4), (32, 32), (64, 64), (65, 64), (100, 64), (128, 64), (129, 16), (200, 1),
                                                         (500, 64), (1000, 64), (2000, 64));
                                   valid = (n, bs) -> bs <= NextLA.CHOL_BLOCK || "the block is at most $(NextLA.CHOL_BLOCK)")
            A0 = _cholb_spd(T, n)
            As, Ar = ArrayType(copy(A0)), ArrayType(copy(A0))
            @test NextLA.cholesky_blocked!(As; block=bs, kernel=:shared) === As
            NextLA.cholesky_blocked!(Ar; block=bs, kernel=:register)
            synchronize(As); synchronize(Ar)
            @test chol_ratio(As, 'L', A0; eps=eps(T)) <= LAPACK_TEST_THRESHOLD
            @test chol_ratio(Ar, 'L', A0; eps=eps(T)) <= LAPACK_TEST_THRESHOLD
            @test tril(Array(As)) == tril(Array(Ar))
            T === Float16 && @test _cholb_cw(As, A0) <= _CHOLB_F16_ROUNDINGS * Float64(eps(Float16)) / 2
        end

        # One block leaves the strict upper triangle alone (more blocks do not: source issue B28).
        @testset "one block leaves the upper triangle, kernel=$kernel" for kernel in (:shared, :register)
            A0 = _cholb_spd(supports_float64(ArrayType) ? Float64 : Float32, 64)
            Ad = ArrayType(copy(A0))
            NextLA.cholesky_blocked!(Ad; block=64, kernel)
            synchronize(Ad)
            @test triu(Array(Ad), 1) == triu(A0, 1)
        end

        @testset "threads=$th" for th in (1, 32, 100, 1024)
            T = supports_float64(ArrayType) ? Float64 : Float32
            A0 = _cholb_spd(T, 100)
            Ad = ArrayType(copy(A0))
            NextLA.cholesky_blocked!(Ad; block=64, threads=th)
            synchronize(Ad)
            @test chol_ratio(Ad, 'L', A0; eps=eps(T)) <= LAPACK_TEST_THRESHOLD
        end

        # A view inside a larger matrix: only the view changes.
        @testset "a view" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A0 = _cholb_spd(T, 70)
            Big = zeros(T, 80, 80)
            Big[5:74, 6:75] .= A0
            Bd = ArrayType(copy(Big))
            NextLA.cholesky_blocked!(view(Bd, 5:74, 6:75); block=32)
            synchronize(Bd)
            B = Array(Bd)
            @test chol_ratio(B[5:74, 6:75], 'L', A0; eps=eps(T)) <= LAPACK_TEST_THRESHOLD
            outside = trues(80, 80); outside[5:74, 6:75] .= false
            @test B[outside] == Big[outside]
        end

        @testset "n = 0" begin
            @test size(NextLA.cholesky_blocked!(ArrayType(zeros(supports_float64(ArrayType) ? Float64 : Float32, 0, 0)))) == (0, 0)
        end

        # A matrix that is not positive definite throws PosDefException at its first bad pivot; the device stays usable.
        @testset "not positive definite, $T, minor $k of $n, kernel=$kernel" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
                (n, k) in ((64, 5), (200, 150)), kernel in (:shared, :register)
            S = Matrix{T}(I, n, n); S[k, k] = -1
            @test_throws LinearAlgebra.PosDefException(k) NextLA.cholesky_blocked!(ArrayType(S); kernel)
            A0 = _cholb_spd(T, 100)
            L = tril(Array(NextLA.cholesky_blocked!(ArrayType(copy(A0)); kernel)))
            @test chol_ratio(L, 'L', A0; eps=eps(T)) <= LAPACK_TEST_THRESHOLD
        end

        @testset "argument errors" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A = ArrayType(_cholb_spd(T, 64))
            @test_throws ArgumentError NextLA.cholesky_blocked!(A; kernel=:nosuch)
            @test_throws ArgumentError NextLA.cholesky_blocked!(A; block=0)
            @test_throws ArgumentError NextLA.cholesky_blocked!(A; block=65)
            @test_throws DimensionMismatch NextLA.cholesky_blocked!(ArrayType(rand(T, 8, 6)))
        end
    end
end

# The CPU backend is refused.
cpu_wanted() && @testset "CHOLESKY_BLOCKED refuses the CPU" begin
    @test_throws ArgumentError NextLA.cholesky_blocked!(_cholb_spd(Float64, 32))
end

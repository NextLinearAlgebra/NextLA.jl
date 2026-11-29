# potrf_recursive! (src/dense/lapack/cholesky/recpotrf.jl): recursive Cholesky; potrf! leaves, unified_rectrxm! panels, syrk! updates (recsyrk! for Float16).

test_params(n = "order of A", block = "size where the recursion stops")   # the number options it takes (--params)

_recp_spd(T, n) = (R = rand(T, n, n) .- T(0.5); S = R * R' + T(n) * I; (S + S') / 2)

# Componentwise backward error max |LLᵀ - A| ./ (|L||Lᵀ| + (n+1) η max lᵢᵢ), η the type's smallest subnormal (Higham 2002, §2.1, Thm 10.3).
function _recp_cw(F, uplo, A)
    Fd = Float64.(Array(F)); n = size(Fd, 1)
    L = uplo == 'L' ? LowerTriangular(Fd) : UpperTriangular(Fd)'
    G = abs.(L) * abs.(L') .+ (n + 1) * Float64(nextfloat(zero(eltype(A)))) * maximum(abs, diag(Fd))
    return maximum(abs.(L * L' .- Float64.(Array(A))) ./ G)
end

# Float16 roundings allowed per entry: measured at most 4 up to n = 4353; a skipped trailing update needs over 180.
const _RECP_F16_ROUNDINGS = 30

# The bound: γ(n+1) = (n+1)u / (1 - (n+1)u); for Float16, γ(n+1) of Float32 plus _RECP_F16_ROUNDINGS Float16 roundings.
_recp_γ(T, m) = (u = Float64(eps(T)) / 2; m * u / (1 - m * u))
_recp_cw_bound(T, n) = T === Float16 ? _recp_γ(Float32, n + 1) + _RECP_F16_ROUNDINGS * Float64(eps(Float16)) / 2 : _recp_γ(T, n + 1)

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "POTRF_RECURSIVE [$backend_name]" begin
        TF = supports_float64(ArrayType) ? Float64 : Float32   # Float32 on a device without Float64 (Metal)

        # Factor within dpot01's ratio, other triangle unchanged; block 1 recurses to 1×1, 256 is one leaf.
        @testset "$T, uplo=$uplo, n=$n" for T in backend_types(ArrayType, (Float16, Float32, Float64)), uplo in test_flags(:uplo, ('L', 'U')), n in test_values(:n, (1, 7, 33, 100, 129))
            for bs in test_values(:block, (1, 8, 32, 256))
                A0 = _recp_spd(T, n)
                Ad = ArrayType(copy(A0))
                @test NextLA.potrf_recursive!(Ad, bs; uplo) === Ad
                synchronize(Ad)
                @test chol_ratio(Ad, uplo, A0; eps=eps(T)) <= LAPACK_TEST_THRESHOLD
                @test other_triangle(uplo, Ad) == other_triangle(uplo, A0)
            end
        end

        # Complex within one leaf (potrf!); the recursion is not Hermitian yet (source issue B26).
        @testset "$T in one leaf, uplo=$uplo" for T in backend_types(ArrayType, (ComplexF32, ComplexF64)), uplo in test_flags(:uplo, ('L', 'U'))
            A0 = _recp_spd(T, 33)
            Ad = ArrayType(copy(A0))
            NextLA.potrf_recursive!(Ad, 64; uplo)
            synchronize(Ad)
            @test chol_ratio(Ad, uplo, A0; eps=eps(real(T))) <= LAPACK_TEST_THRESHOLD
        end

        # Signed SPD input of condition 100 rounded to T, where the trailing update matters; a new matrix per uplo and block.
        has_device_potrf(backend_name) && @testset "componentwise, condition 100, $T, n=$n" for T in backend_types(ArrayType, (Float16, Float32)),
                n in test_values(:n, (7, 33, 100, 129))
            for uplo in test_flags(:uplo, ('L', 'U')), bs in test_values(:block, (1, 8, 32))
                A0 = T.(spd(Float64, n; cond=100))
                Ad = ArrayType(copy(A0))
                NextLA.potrf_recursive!(Ad, bs; uplo)
                synchronize(Ad)
                @test _recp_cw(Ad, uplo, A0) <= _recp_cw_bound(T, n)
            end
        end

        # The default block (4096): n = 4353 is a 4096 leaf, a 257-row update and a panel solve past 256 rows.
        has_device_potrf(backend_name) && @testset "default block, n = $n, $T" for n in test_values(:n, (4353,);
                    valid = n -> n > NextLA.POTRF_BLOCK_SIZE || "n must pass the default block $(NextLA.POTRF_BLOCK_SIZE)"),
                T in backend_types(ArrayType, (Float16, Float32, Float64))
            for uplo in test_flags(:uplo, ('L', 'U'))
                A0 = T.(_recp_spd(T === Float16 ? Float32 : T, n))   # Float16 built in Float32 (Float16 matmul is slow)
                Ad = ArrayType(copy(A0))
                @test NextLA.potrf_recursive!(Ad; uplo) === Ad
                synchronize(Ad)
                @test _recp_cw(Ad, uplo, A0) <= _recp_cw_bound(T, n)
                @test other_triangle(uplo, Ad) == other_triangle(uplo, A0)
            end
        end

        # Big sizes and multiples with block 256: each doubling adds a level and the panel solves pass 256 rows.
        has_device_potrf(backend_name) && @testset "n = $n, block 256, $T" for n in test_values(:n, (1000, 2000, 4000)),
                T in backend_types(ArrayType, (Float16, Float32, Float64))
            for uplo in test_flags(:uplo, ('L', 'U'))
                A0 = T.(_recp_spd(T === Float16 ? Float32 : T, n))
                Ad = ArrayType(copy(A0))
                NextLA.potrf_recursive!(Ad, 256; uplo)
                synchronize(Ad)
                @test _recp_cw(Ad, uplo, A0) <= _recp_cw_bound(T, n)
                @test other_triangle(uplo, Ad) == other_triangle(uplo, A0)
            end
        end

        @testset "block_size >= n is potrf! exactly, $T" for T in backend_types(ArrayType, (Float32, Float64))
            A0 = _recp_spd(T, 32)
            a, b = ArrayType(copy(A0)), ArrayType(copy(A0))
            NextLA.potrf_recursive!(a, 64)
            NextLA.potrf!('L', b)
            @test tril(Array(a)) == tril(Array(b))
        end

        # A view inside a larger matrix: only the view changes.
        has_device_potrf(backend_name) && @testset "a view" begin
            A0 = _recp_spd(TF, 33)
            Big = zeros(TF, 40, 40)
            Big[3:35, 4:36] .= A0
            Bd = ArrayType(copy(Big))
            NextLA.potrf_recursive!(view(Bd, 3:35, 4:36), 8)
            synchronize(Bd)
            B = Array(Bd)
            @test chol_ratio(B[3:35, 4:36], 'L', A0; eps=eps(TF)) <= LAPACK_TEST_THRESHOLD
            outside = trues(40, 40); outside[3:35, 4:36] .= false
            @test B[outside] == Big[outside]
        end

        has_device_potrf(backend_name) && @testset "n = 0" begin
            @test size(NextLA.potrf_recursive!(ArrayType(zeros(TF, 0, 0)), 4)) == (0, 0)
        end

        # PosDefException names the failing minor in the whole matrix, not in its leaf.
        has_device_potrf(backend_name) && @testset "not positive definite throws PosDefException, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
            A0 = Matrix{TF}(I, 12, 12)
            A0[10, 10] = -1
            err = try NextLA.potrf_recursive!(ArrayType(A0), 4; uplo); nothing catch e; e end
            @test err isa PosDefException && err.info == 10
        end

        # uplo in either case, as LAPACK takes it.
        has_device_potrf(backend_name) && @testset "lowercase uplo gives the same result, uplo=$uplo" for uplo in test_flags(:uplo, ('L', 'U'))
            S = _recp_spd(TF, 40)
            a, b = ArrayType(copy(S)), ArrayType(copy(S))
            NextLA.potrf_recursive!(a, 16; uplo=uplo)
            NextLA.potrf_recursive!(b, 16; uplo=lowercase(uplo))
            @test Array(b) == Array(a)
        end

        @testset "argument errors" begin
            @test_throws ArgumentError NextLA.potrf_recursive!(ArrayType(Matrix{TF}(I, 4, 4)), 0)
            @test_throws ArgumentError NextLA.potrf_recursive!(ArrayType(Matrix{TF}(I, 4, 4)); uplo='X')
            @test_throws DimensionMismatch NextLA.potrf_recursive!(ArrayType(zeros(TF, 4, 6)), 2)
        end
    end
end

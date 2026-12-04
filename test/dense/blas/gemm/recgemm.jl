# recgemm! on dense matrices (src/dense/blas/gemm/recgemm.jl): the type dispatch of _gemm_dispatch!.

test_params(m = "rows of C", n = "columns of C", k = "inner dimension")   # the number options it takes (--params)

# A Float16 triple accumulates in Float32 and is rounded once to Float16.
_rg_eps(T) = T === Float16 ? gemm_eps(Float32, Float16) : gemm_eps(T, T)

# gemm_ratio against a Float64 reference, for sizes where BigFloat is too slow.
function _rg_ratio64(C, α, A, B, β, C0; eps)
    Ah, Bh, C0h = Float64.(Array(A)), Float64.(Array(B)), Float64.(Array(C0))
    exact = Float64(α) .* (Ah * Bh) .+ Float64(β) .* C0h
    gauge = abs(Float64(α)) .* (abs.(Ah) * abs.(Bh)) .+ abs(Float64(β)) .* abs.(C0h)
    return maximum(_elem_ratio.(abs.(Float64.(Array(C)) .- exact), gauge); init=0.0) / eps
end

# gemm_ratio (BigFloat) on the top-left 4x4 block of C: for Float64 data the Float64 reference is the same dgemm as the CPU path.
function _rg_block(C, ta, tb, α, A, B, β, C0; eps)
    r, c = 1:min(4, size(C0, 1)), 1:min(4, size(C0, 2))
    return gemm_ratio(Array(C)[r, c], ta, tb, α, ta == 'N' ? A[r, :] : A[:, r], tb == 'N' ? B[:, c] : B[c, :], β, C0[r, c]; eps)
end

# Long sums: the element ratio grows like sqrt(n) (probabilistic bound λ√n·u, Higham & Mary 2019), so the bound does too.
_rg_bound(n) = BLAS_TEST_THRESHOLD * max(1, sqrt(n / 256))

# The (A, B, C) types of each _gemm_dispatch! path: same type, Float16 operands, a wider C, a narrower C.
const _RG_PATHS = ((Float16, Float16, Float16), (Float32, Float32, Float32), (Float64, Float64, Float64),
                   (Float16, Float16, Float32), (Float32, Float32, Float64), (Float16, Float32, Float64),
                   (Float64, Float64, Float32), (Float64, Float32, Float32), (Float32, Float32, Float16),
                   (Float32, Float16, Float16))
_rg_paths(AT, paths = _RG_PATHS) = Tuple(p for p in paths if all(T -> !isempty(backend_types(AT, (T,))), p))

# q in each position of p + q - p: |p| = 1.5 * 2^e absorbs q in a narrow sum taken in any order, in two rows at least.
_rg_absorb(p, q) = Float16[q p -p; p q -p; p -p q]

for (backend_name, ArrayType, synchronize) in filter(b -> b[1] in ("CPU", "CUDA", "AMDGPU"), available_backends())
    @testset "RECGEMM [$backend_name]" begin
        @testset "$T, m=$m k=$k n=$n" for T in backend_types(ArrayType, (TEST_TYPES..., Float16)), (m, k, n) in test_cases((:m, :k, :n), ((4, 4, 4), (16, 8, 32), (33, 17, 9)))
            A, B, C0 = rand(T, m, k) .- T(0.5), rand(T, k, n) .- T(0.5), rand(T, m, n) .- T(0.5)
            C = ArrayType(copy(C0))
            NextLA.recgemm!(T(1.5), ArrayType(A), ArrayType(B), T(-0.5), C)
            synchronize(C)
            @test gemm_ratio(C, 'N', 'N', 1.5, A, B, -0.5, C0; eps=_rg_eps(T)) <= BLAS_TEST_THRESHOLD
        end

        # Empty, 1x1 and k = 0 shapes on every path; k = 0 leaves exactly beta C.
        @testset "$TA, $TB -> $TC, m=$m k=$k n=$n" for (TA, TB, TC) in _rg_paths(ArrayType),
                (m, k, n) in ((1, 1, 1), (0, 3, 4), (3, 4, 0), (3, 0, 4))
            A, B, C0 = rand(TA, m, k) .- TA(0.5), rand(TB, k, n) .- TB(0.5), rand(TC, m, n) .- TC(0.5)
            C = ArrayType(copy(C0))
            NextLA.recgemm!(1.5, ArrayType(A), ArrayType(B), 0.5, C)
            synchronize(C)
            @test size(C) == (m, n)
            if k == 0
                @test Array(C) == TC.(0.5 .* C0)
            else
                @test gemm_ratio(C, 'N', 'N', 1.5, A, B, 0.5, C0; eps=gemm_eps(TC, TC)) <= BLAS_TEST_THRESHOLD
            end
        end

        # Big sizes n, 2n, 4n on the main paths, Float64 reference; positive entries, so the sums grow with n.
        @testset "n=$n, $TA, $TB -> $TC" for n in test_values(:n, (512, 1024, 2048)),
                (TA, TB, TC) in _rg_paths(ArrayType, ((Float16, Float16, Float16), (Float32, Float32, Float32), (Float64, Float64, Float64),
                                                      (Float16, Float16, Float32), (Float32, Float32, Float16), (Float64, Float64, Float32)))
            A, B, C0 = rand(TA, n, n), rand(TB, n, n), rand(TC, n, n)
            C = ArrayType(copy(C0))
            NextLA.recgemm!(-1.0, ArrayType(A), ArrayType(B), 1.0, C)
            synchronize(C)
            # Device Float16 × Float16 → Float32 runs on tensor cores, which accumulate with round-toward-zero (Fasi et al. 2021): deterministic bound k + 1.
            bound = ArrayType !== Array && TA === Float16 && TC === Float32 ? n + 1 : _rg_bound(n)
            @test _rg_ratio64(C, -1, A, B, 1, C0; eps=gemm_eps(TC, TC)) <= bound
            TA === TC === Float64 && @test _rg_block(C, 'N', 'N', -1, A, B, 1, C0; eps=gemm_eps(TC, TC)) <= _rg_bound(n)
        end

        @testset "beta=0 overwrites C, NaN in it ignored, $T" for T in backend_types(ArrayType, (TEST_TYPES..., Float16))
            A, B = rand(T, 8, 8), rand(T, 8, 8)
            C = ArrayType(fill(T(NaN), 8, 8))
            NextLA.recgemm!(one(T), ArrayType(A), ArrayType(B), zero(T), C)
            synchronize(C)
            @test gemm_ratio(C, 'N', 'N', 1, A, B, 0, zeros(T, 8, 8); eps=_rg_eps(T)) <= BLAS_TEST_THRESHOLD
        end

        @testset "alpha=0 scales C only, $T" for T in backend_types(ArrayType, (TEST_TYPES..., Float16))
            A, B, C0 = rand(T, 8, 8), rand(T, 8, 8), rand(T, 8, 8)
            C = ArrayType(copy(C0))
            NextLA.recgemm!(zero(T), ArrayType(A), ArrayType(B), T(2), C)
            synchronize(C)
            @test Array(C) == 2 .* C0
        end

        # Float16 operands, Float32 accumulation, rounded once to C's type.
        @testset "$TA operands into $TC" for (TA, TC) in ((Float16, Float16), (Float16, Float32))
            A, B, C0 = rand(TA, 16, 24) .- TA(0.5), rand(TA, 24, 8) .- TA(0.5), rand(TC, 16, 8) .- TC(0.5)
            C = ArrayType(copy(C0))
            NextLA.recgemm!(1.5, ArrayType(A), ArrayType(B), -0.5, C)
            synchronize(C)
            @test gemm_ratio(C, 'N', 'N', 1.5, A, B, -0.5, C0; eps=gemm_eps(Float32, TC)) <= BLAS_TEST_THRESHOLD
        end

        # Float16 operands sum in Float32, exactly: 300*300 - 300*300 is 0 (each product overflows Float16), and 0.5 survives 3072 + 0.5 - 3072.
        @testset "Float16 operands into $TC sum in Float32, exact" for TC in (Float16, Float32)
            C = ArrayType(fill(TC(7), 1, 1))
            NextLA.recgemm!(1.0, ArrayType(Float16[300 300]), ArrayType(reshape(Float16[300, -300], 2, 1)), 0.0, C)
            synchronize(C)
            @test Array(C) == zeros(TC, 1, 1)
            C = ArrayType(zeros(TC, 3, 2))
            NextLA.recgemm!(1.0, ArrayType(_rg_absorb(3072, 0.5)), ArrayType(ones(Float16, 3, 2)), 0.0, C)
            synchronize(C)
            @test Array(C) == fill(TC(0.5), 3, 2)
        end

        # The untyped literals recgemm!'s own callers use (-1.0, 1.0) over Float16 storage.
        @testset "accumulate and subtract, Float16" begin
            A, B, C0 = rand(Float16, 16, 16), rand(Float16, 16, 16), rand(Float16, 16, 16)
            C = ArrayType(copy(C0))
            NextLA.recgemm!(-1.0, ArrayType(A), ArrayType(B), 1.0, C)
            synchronize(C)
            @test gemm_ratio(C, 'N', 'N', -1, A, B, 1, C0; eps=gemm_eps(Float32, Float16)) <= BLAS_TEST_THRESHOLD
        end

        # A destination wider than both operands takes them exactly, so the result carries C's precision.
        supports_float64(ArrayType) && @testset "$TA, $TB -> wider $TC" for (TA, TB, TC) in ((Float32, Float32, Float64), (Float16, Float16, Float64),
                                                              (Float16, Float32, Float64), (ComplexF32, ComplexF32, ComplexF64))
            A, B, C0 = rand(TA, 32, 32) .- TA(0.5), rand(TB, 32, 32) .- TB(0.5), rand(TC, 32, 32) .- TC(0.5)
            C = ArrayType(copy(C0))
            NextLA.recgemm!(2, ArrayType(A), ArrayType(B), 3, C)
            synchronize(C)
            @test gemm_ratio(C, 'N', 'N', 2, A, B, 3, C0; eps=gemm_eps(TC, TC)) <= BLAS_TEST_THRESHOLD
        end

        # A destination narrower than the operands: the result has C's precision.
        @testset "$TA, $TB -> narrower $TC" for (TA, TB, TC) in ((Float64, Float64, Float32), (Float64, Float32, Float32),
                                                                 (Float32, Float32, Float16), (Float32, Float16, Float16))
            supports_float64(ArrayType) || all(t -> real(t) !== Float64, (TA, TB, TC)) || continue
            A, B, C0 = rand(TA, 32, 32) .- TA(0.5), rand(TB, 32, 32) .- TB(0.5), rand(TC, 32, 32) .- TC(0.5)
            C = ArrayType(copy(C0))
            NextLA.recgemm!(2, ArrayType(A), ArrayType(B), 3, C)
            synchronize(C)
            @test gemm_ratio(C, 'N', 'N', 2, A, B, 3, C0; eps=gemm_eps(TC, TC)) <= BLAS_TEST_THRESHOLD
        end

        # The mixed-precision recgemm! passes row blocks of A and column blocks of B.
        @testset "row and column block views as operands, $T" for T in (supports_float64(ArrayType) ? Float64 : Float32,)
            P, Q, C0 = rand(T, 20, 7) .- T(0.5), rand(T, 7, 20) .- T(0.5), rand(T, 8, 12) .- T(0.5)
            C = ArrayType(copy(C0))
            NextLA.recgemm!(1.5, view(ArrayType(P), 3:10, :), view(ArrayType(Q), :, 5:16), -0.5, C)
            synchronize(C)
            @test gemm_ratio(C, 'N', 'N', 1.5, P[3:10, :], Q[:, 5:16], -0.5, C0; eps=gemm_eps(T, T)) <= BLAS_TEST_THRESHOLD
        end
    end
end

# CPU: a narrower C does not round the operands first, so (1 + s) - 1 gives s exactly; rounding first gives 0 (devices round first).
cpu_wanted() && @testset "$TA, $TB -> narrower $TC keeps the operands' digits" for (TA, TB, TC, s) in
        ((Float64, Float64, Float32, 2.0^-30), (Float64, Float32, Float32, 2.0^-30),
         (Float32, Float32, Float16, 2.0^-12), (Float32, Float16, Float16, 2.0^-12))
    C = zeros(TC, 1, 1)
    NextLA.recgemm!(1.0, reshape(TA[1 + s, -1], 1, 2), ones(TB, 2, 1), 0.0, C)
    @test C[1] == TC(s)
end

# The Float16 path on Metal and oneAPI (B50), checked on the CPU: partial sums pass floatmax(Float16), the result is 0.
cpu_wanted() && @testset "_half_gemm_widened! into $TC, tB=$tB, beta=$beta" for TC in (Float16, Float32), tB in ('N', 'T'), beta in (0.0, 0.5)
    A, B = fill(Float16(200), 16, 200), Float16[fill(4, 100, 16); fill(-4, 100, 16)]
    C0 = beta == 0 ? fill(TC(NaN), 16, 16) : TC.(rand(-8:8, 16, 16))
    C = copy(C0)
    @test NextLA._half_gemm_widened!('N', tB, 1.0, A, tB == 'N' ? B : copy(B'), beta, C) === C
    @test Float64.(C) == Float64.(A) * Float64.(B) .+ (beta == 0 ? 0.0 : beta .* Float64.(C0))
end

# alpha = 0 on that path reads neither A nor B: an Inf in A leaves beta C (B16 is the cuBLAS case).
cpu_wanted() && @testset "_half_gemm_widened! with alpha = 0, $TC, beta=$beta" for TC in (Float16, Float32), beta in (0.0, 0.5)
    A = fill(Float16(Inf), 4, 3); C0 = TC.(rand(-8:8, 4, 4)); C = copy(C0)
    @test NextLA._half_gemm_widened!('N', 'N', 0.0, A, ones(Float16, 3, 4), beta, C) === C
    @test C == TC.(beta .* C0)
end

# precision_gemm!, precision_gemm_batched! and the signature table (src/dense/blas/gemm/gemm_precision.jl).

test_params(m = "rows of C", n = "columns of C", k = "inner dimension")   # the number options it takes (--params)

# gemm_ratio against a Float64 reference, for sizes where BigFloat is too slow.
function _gp_ratio64(C, ta, tb, α, A, B, β, C0; eps)
    opA, opB, C0h = _test_op(Float64.(Array(A)), ta), _test_op(Float64.(Array(B)), tb), Float64.(Array(C0))
    exact = Float64(α) .* (opA * opB) .+ Float64(β) .* C0h
    gauge = abs(Float64(α)) .* (abs.(opA) * abs.(opB)) .+ abs(Float64(β)) .* abs.(C0h)
    return maximum(_elem_ratio.(abs.(Float64.(Array(C)) .- exact), gauge); init=0.0) / eps
end

# gemm_ratio (BigFloat) on the top-left 4x4 block of C: for Float64 data the Float64 reference is the same dgemm as the CPU path.
function _gp_block(C, ta, tb, α, A, B, β, C0; eps)
    r, c = 1:min(4, size(C0, 1)), 1:min(4, size(C0, 2))
    return gemm_ratio(Array(C)[r, c], ta, tb, α, ta == 'N' ? A[r, :] : A[:, r], tb == 'N' ? B[:, c] : B[c, :], β, C0[r, c]; eps)
end

# q in each position of p + q - p: |p| = 1.5 * 2^e absorbs q in a narrow sum taken in any order, in two rows at least.
_gp_absorb(p, q) = Float16[q p -p; p q -p; p -p q]

# (operand type, C type, mode, bound eps) per signature: GEMMCompute{W} in eps of W and C; TF32 (10 fraction bits) in 2^-10.
function _gp_modes(name, AT)
    modes = Any[(Float32, Float32, NextLA.GEMMCompute{Float32}(), gemm_eps(Float32, Float32)),
                (Float64, Float64, NextLA.GEMMCompute{Float64}(), gemm_eps(Float64, Float64))]
    if name in ("CUDA", "AMDGPU")
        push!(modes, (Float16, Float16, NextLA.GEMMCompute{Float16}(), gemm_eps(Float16, Float16)),
                     (Float16, Float16, NextLA.GEMMCompute{Float32}(), gemm_eps(Float32, Float16)),
                     (Float16, Float32, NextLA.GEMMCompute{Float32}(), gemm_eps(Float32, Float32)))
        name == "CUDA" && push!(modes, (Float32, Float32, NextLA.TF32(), Float64(eps(Float16))))
    end
    return Tuple(c for c in modes if length(backend_types(AT, unique(c[1:2]))) == length(unique(c[1:2])))
end

# Metal and oneAPI have no gemmEx!, which precision_gemm! calls on a device, so they are not run.
for (backend_name, ArrayType, synchronize) in filter(b -> b[1] in ("CPU", "CUDA", "AMDGPU"), available_backends())
    @testset "PRECISION GEMM [$backend_name]" begin
        # Accuracy of every signature the backend takes, small and big (n, 2n, 4n), against a Float64 reference.
        @testset "precision_gemm! $TA -> $TC, $(typeof(mode)), $ta$tb, m=$m n=$n k=$k" for (TA, TC, mode, ε) in _gp_modes(backend_name, ArrayType),
                ta in test_flags(:trans, ('N', 'T', 'C')), tb in test_flags(:trans, ('N', 'T', 'C')),
                (m, n, k) in test_cases((:m, :n, :k), ((17, 9, 5), (256, 256, 256), (512, 512, 512), (1024, 1024, 1024)))
            A = ta == 'N' ? rand(TA, m, k) .- TA(0.5) : rand(TA, k, m) .- TA(0.5)
            B = tb == 'N' ? rand(TA, k, n) .- TA(0.5) : rand(TA, n, k) .- TA(0.5)
            C0 = rand(TC, m, n) .- TC(0.5)
            Cd = ArrayType(copy(C0))
            NextLA.precision_gemm!(ta, tb, TC(1.5), ArrayType(A), ArrayType(B), TC(-0.5), Cd, mode)
            synchronize(Cd)
            @test _gp_ratio64(Cd, ta, tb, 1.5, A, B, -0.5, C0; eps=ε) <= BLAS_TEST_THRESHOLD
            TA === TC === Float64 && @test _gp_block(Cd, ta, tb, 1.5, A, B, -0.5, C0; eps=ε) <= BLAS_TEST_THRESHOLD
        end

        # The batched entry point, vector and 3-D batches of three, every member against a Float64 reference.
        @testset "precision_gemm_batched! $TA -> $TC, $(typeof(mode)), $layout, $ta$tb, n=$n" for (TA, TC, mode, ε) in _gp_modes(backend_name, ArrayType),
                layout in (:vector, :array3), ta in test_flags(:trans, ('N', 'T')), tb in test_flags(:trans, ('N', 'T')), n in test_values(:n, (9, 256))
            m, k = n + 8, n ÷ 2 + 1
            As = [ta == 'N' ? rand(TA, m, k) .- TA(0.5) : rand(TA, k, m) .- TA(0.5) for _ in 1:3]
            Bs = [tb == 'N' ? rand(TA, k, n) .- TA(0.5) : rand(TA, n, k) .- TA(0.5) for _ in 1:3]
            Cs = [rand(TC, m, n) .- TC(0.5) for _ in 1:3]
            if layout == :vector
                Cd = [ArrayType(copy(c)) for c in Cs]
                NextLA.precision_gemm_batched!(ta, tb, TC(1.5), [ArrayType(a) for a in As], [ArrayType(b) for b in Bs], TC(-0.5), Cd, mode)
                synchronize(Cd[1])
                res = [Array(c) for c in Cd]
            else
                Cd = ArrayType(cat(Cs..., dims=3))
                NextLA.precision_gemm_batched!(ta, tb, TC(1.5), ArrayType(cat(As..., dims=3)), ArrayType(cat(Bs..., dims=3)), TC(-0.5), Cd, mode)
                synchronize(Cd)
                res = [Array(Cd)[:, :, i] for i in 1:3]
            end
            @test maximum(_gp_ratio64(res[i], ta, tb, 1.5, As[i], Bs[i], -0.5, Cs[i]; eps=ε) for i in 1:3) <= BLAS_TEST_THRESHOLD
            TA === TC === Float64 && @test maximum(_gp_block(res[i], ta, tb, 1.5, As[i], Bs[i], -0.5, Cs[i]; eps=ε) for i in 1:3) <= BLAS_TEST_THRESHOLD
        end

        # GEMMCompute{Float32} over Float16 storage and C: 0.5 survives 3072 + 0.5 - 3072 exactly (Float16 compute loses it).
        backend_name in ("CUDA", "AMDGPU") && @testset "precision_gemm! Float16 storage, GEMMCompute{Float32}, exact, $ta$tb" for (ta, tb) in (('N', 'N'), ('N', 'T'))
            A = ta == 'N' ? _gp_absorb(3072, 0.5) : permutedims(_gp_absorb(3072, 0.5))
            B = tb == 'N' ? ones(Float16, 3, 2) : ones(Float16, 2, 3)
            Cd = ArrayType(zeros(Float16, 3, 2))
            NextLA.precision_gemm!(ta, tb, Float16(-1), ArrayType(A), ArrayType(B), Float16(1), Cd, NextLA.GEMMCompute{Float32}())
            synchronize(Cd)
            @test Array(Cd) == fill(Float16(-0.5), 3, 2)
        end
    end
end

# The signature table CUDA and AMDGPU read; no computation, so it runs anywhere.
cpu_wanted() && @testset "precision signatures the table claims" begin
    sig(TA, TB, TC, W) = NextLA._tensor_core_gemm_supported(TA, TB, TC, W)

    @test sig(Float32, Float32, Float32, Float32)
    @test sig(Float64, Float64, Float64, Float64)
    @test sig(Float16, Float16, Float16, Float16)
    @test sig(Float16, Float16, Float32, Float32)

    # Int8 operands into Int32 are allowed.
    @test sig(Int8, Int8, Int32, Int32)

    # Signatures that stay refused.
    @test !sig(Float32, Float32, Float64, Float64)
    @test !sig(Float64, Float64, Float64, Float32)
    @test !sig(ComplexF32, ComplexF32, ComplexF32, ComplexF32)
    @test !sig(ComplexF64, ComplexF64, ComplexF64, ComplexF64)
end

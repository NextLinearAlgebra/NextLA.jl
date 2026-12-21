# Correctness of SYMM_KERNEL! across its tiling choices, and what its PTX does
# with local memory. Run before timing a change to the kernel (symm_tune.sbatch
# does): any failure exits 1.
#
#   julia --project=bench bench/symm_check.jl
#
# CPU: every element type, side, uplo, regs = 2/4/8 and split = 1/2/3/7 (uneven
# last slices, more slices than tiles), on sizes that do not fit the tiles, with
# NaN in the triangle of A that must not be read; beta = 0 with NaN in C; Float16.
# GPU, when CUDA works: a count of the local-memory loads in the FP32 kernels'
# PTX (ld.shared.v4 = 128-bit loads), then the default plan and forced
# regs/split on the same kind of cases.
using NextLA, LinearAlgebra, Random, CUDA

const RNG = MersenneTwister(3)
fails = String[]
passed = Ref(0)

function check(to, T, side, uplo, m, n; regs = nothing, split = nothing, beta0 = false)
    k = side == 'L' ? m : n
    X = rand(RNG, T, k, k)
    S = X + transpose(X)
    A = copy(S)
    for j in 1:k, i in 1:k
        ((uplo == 'L' && i < j) || (uplo == 'U' && i > j)) && (A[i, j] = T(NaN))
    end
    B = rand(RNG, T, m, n)
    C = beta0 ? fill(T(NaN), m, n) : rand(RNG, T, m, n)
    α, β = T(1.5), beta0 ? zero(T) : T(0.5)
    W = T == Float16 ? Float32 : T
    Cw = beta0 ? zeros(W, m, n) : W.(C)
    ref = side == 'L' ? W(α) * W.(S) * W.(B) + W(β) * Cw : W(α) * W.(B) * W.(S) + W(β) * Cw
    Cd = to(C)
    NextLA.SYMM_KERNEL!(side, uplo, α, to(A), to(B), β, Cd; regs, split)
    e = norm(W.(Array(Cd)) - ref) / norm(ref)
    if e < sqrt(eps(real(T)))
        passed[] += 1
    else
        push!(fails, "$(to) $T side=$side uplo=$uplo $m×$n regs=$regs split=$split beta0=$beta0 err=$e")
    end
end

const SIZES = ((37, 150), (129, 64), (300, 17))

println("CPU")
for T in (Float32, Float64, ComplexF32, ComplexF64), side in ('L', 'R'), uplo in ('L', 'U'),
    R in (2, 4, 8), P in (1, 2, 3, 7), (m, n) in SIZES
    R == 8 && sizeof(T) > 8 && continue
    check(identity, T, side, uplo, m, n; regs = R, split = P)
end
for side in ('L', 'R'), P in (1, 3), R in (4, 8)
    check(identity, Float32, side, 'L', 200, 70; regs = R, split = P, beta0 = true)
    check(identity, Float16, side, 'U', 100, 90; regs = R, split = P)
end
println("  passed ", passed[], ", failed ", length(fails))

if CUDA.functional()
    println("GPU: ", CUDA.name(CUDA.device()))
    # First, before any check compiles these kernels: @device_code_ptx sees only
    # what it compiles. Local-memory loads in the PTX of the FP32 kernels, per regs.
    for R in (2, 4, 8)
        A = CUDA.rand(Float32, 512, 512); B = CUDA.rand(Float32, 512, 512); C = similar(B)
        io = IOBuffer()
        CUDA.@device_code_ptx io = io NextLA.SYMM_KERNEL!('L', 'L', 1f0, A, B, 0f0, C; regs = R, split = 1)
        ptx = String(take!(io))
        cnt(pat) = count(pat, ptx)
        println("  PTX regs=$R: ld.shared.f32 ", cnt(r"ld\.shared\.f32"),
                "  ld.shared.v2.f32 ", cnt(r"ld\.shared\.v2\.f32"),
                "  ld.shared.v4.f32 ", cnt(r"ld\.shared\.v4\.f32"),
                "  st.shared ", cnt(r"st\.shared"), "  fma.rn.f32 ", cnt(r"fma\.rn\.f32"),
                "  bytes ", length(ptx))
    end
    n0 = passed[]
    tocu(x) = CuArray(x)
    for T in (Float32, Float64, ComplexF32), side in ('L', 'R'), uplo in ('L', 'U')
        for (m, n) in ((37, 150), (300, 17), (700, 33), (1000, 1000), (2100, 256))
            sm, sn = side == 'L' ? (m, n) : (n, m)
            check(tocu, T, side, uplo, sm, sn)                       # default plan
        end
        for R in (2, 4, 8), P in (1, 3)
            R == 8 && sizeof(T) > 8 && continue
            check(tocu, T, side, uplo, 300, 129; regs = R, split = P)
        end
    end
    for side in ('L', 'R')
        check(tocu, Float32, side, 'L', 700, 300; beta0 = true)
        check(tocu, Float16, side, 'U', 700, 256)
    end
    println("  passed ", passed[] - n0)
end

if isempty(fails)
    println("ALL PASSED (", passed[], ")")
else
    println("FAILED ", length(fails), ":")
    foreach(f -> println("  ", f), first(fails, 20))
    exit(1)
end

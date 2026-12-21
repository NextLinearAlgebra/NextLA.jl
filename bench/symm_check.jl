# Correctness of SYMM_KERNEL! across its tiling choices, and what its PTX does
# with local memory. Run before timing a change to the kernel (symm_tune.sbatch
# does): any failure exits 1.
#
#   julia --project=bench bench/symm_check.jl        (GPU node: CPU and GPU)
#   SYMM_CHECK_CPU=1 julia --project=. bench/symm_check.jl   (log-in node: CPU only)
#
# Do not load CUDA on a log-in node: CUDA.jl precompiled there, with no driver,
# finds no CUDA runtime afterwards on the GPU nodes that share ~/.julia.
#
# CPU: every element type, side, uplo, regs = 2/4/8 and split = 1/2/3/7 (uneven
# last slices, more slices than tiles), on sizes that do not fit the tiles, with
# NaN in the triangle of A that must not be read; beta = 0 with NaN in C; Float16.
# GPU, when CUDA works: a count of the local-memory loads in the FP32 kernels'
# PTX (ld.shared.v4 = 128-bit loads), then the default plan and forced
# regs/split on the same kind of cases.
using NextLA, LinearAlgebra, Random
const CPU_ONLY = get(ENV, "SYMM_CHECK_CPU", "") == "1"
CPU_ONLY || using CUDA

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

if !CPU_ONLY && CUDA.functional()
    include(joinpath(@__DIR__, "symm_check_gpu.jl"))
end

if isempty(fails)
    println("ALL PASSED (", passed[], ")")
else
    println("FAILED ", length(fails), ":")
    foreach(f -> println("  ", f), first(fails, 20))
    exit(1)
end

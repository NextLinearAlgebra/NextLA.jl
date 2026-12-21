# Speed of NextLA's KernelAbstractions SYMM on CUDA, against cuBLAS SYMM/GEMM.
#
#   julia --project=bench bench/symm_bench.jl       (on a GPU node)
#
# Settings, as environment variables:
#   BENCH_SIZES       n for n×n problems       (512,1024,2048,4096,8192)
#   BENCH_TYPES       element types            (Float32)   e.g. Float16,Float32,Float64
#                     Float16: cuBLAS has no SYMM; the baseline is cuBLAS GEMM with
#                     Float32 accumulation, and the reference SYMM runs in Float32
#   BENCH_SIDES       L and/or R               (L,R)
#   BENCH_BCOLS       B's other dimension k: a number, or n for square B   (n)
#                     side L: B is n×k;  side R: B is k×n
#   BENCH_SECONDS     sampling time per row    (1.0)
#   BENCH_REGS        also time SYMM_KERNEL! with regs forced to each of these,
#                     as rows "NextLA regs=R"   (none)   e.g. 2,4,8
#   BENCH_CSV         output file              (bench/results/symm_<time>.csv)
#
# Cases too big for the GPU's free memory are skipped (e.g. Float64, square B, n = 32768 on 48 GB).
#
using NextLA, CUDA, LinearAlgebra, Printf
using Dates: now, format

_list(key, default) = String.(strip.(split(get(ENV, key, default), ',')))
const SIZES      = parse.(Int, _list("BENCH_SIZES", "512,1024,2048,4096,8192"))
const TYPES      = [getfield(Base, Symbol(t)) for t in _list("BENCH_TYPES", "Float32")]
const SIDES      = first.(_list("BENCH_SIDES", "L,R"))
const BCOLS      = _list("BENCH_BCOLS", "n")
const SECONDS    = parse(Float64, get(ENV, "BENCH_SECONDS", "1.0"))
const REGS       = isempty(get(ENV, "BENCH_REGS", "")) ? Int[] : parse.(Int, _list("BENCH_REGS", ""))
const CSV        = get(ENV, "BENCH_CSV") do
    joinpath(@__DIR__, "results", "symm_$(format(now(), "yyyymmdd_HHMMSS")).csv")
end

# Seconds per call. One untimed call compiles; each sample waits for the GPU,
# since a launch returns before the work is done.
function sample(f)
    f(); CUDA.synchronize()
    times = Float64[]
    start = time_ns()
    while length(times) < 3 || (time_ns() - start < SECONDS * 1e9 && length(times) < 200)
        CUDA.synchronize()
        t = time_ns()
        f()
        CUDA.synchronize()
        push!(times, (time_ns() - t) / 1e9)
    end
    return sort!(times)
end

# In at least Float32: a Float16 sum of squares overflows.
function relerr(X, Y)
    W = promote_type(Float32, real(eltype(X)), real(eltype(Y)))
    return Float64(norm(W.(X) .- W.(Y)) / norm(W.(Y)))
end

# cuBLAS has SYMM only for these.
has_cublas_symm(T) = T in (Float32, Float64, ComplexF32, ComplexF64)

# C = X*Y through cublasGemmEx, accumulating in Tc. For Float16: Tc = Float32 is
# what NextLA does; Tc = Float16 is Hgemm, whose CUDA.jl 5.11 gemm! wrapper is
# broken (it passes alpha by value).
function gemm_ex!(::Type{Tc}, X, Y, C) where {Tc}
    m, k = size(X)
    n = size(Y, 2)
    ct = Tc == Float32 ? CUDA.CUBLAS.CUBLAS_COMPUTE_32F : CUDA.CUBLAS.CUBLAS_COMPUTE_16F
    CUDA.CUBLAS.cublasGemmEx(CUDA.CUBLAS.handle(), 'N', 'N', m, n, k,
        CuRef{Tc}(one(Tc)), X, eltype(X), stride(X, 2), Y, eltype(Y), stride(Y, 2),
        CuRef{Tc}(zero(Tc)), C, eltype(C), stride(C, 2), ct, CUDA.CUBLAS.CUBLAS_GEMM_DEFAULT)
    return C
end

# Rough peak GPU bytes of one case: S and A, B, C, ref and the error check's
# temporaries, and the Float32 copies a Float16 reference needs.
function bytes_needed(::Type{T}, n, k) where {T}
    w = max(sizeof(T), 4)
    return 2sizeof(T) * n^2 + 6w * n * k + (T == Float16 ? 4 * (n^2 + n * k) : 0)
end

function run_case(io, ::Type{T}, side, n, k) where {T}
    bdims = side == 'L' ? (n, k) : (k, n)
    GC.gc(); CUDA.reclaim()   # else memory the pool keeps for reuse counts as used
    if bytes_needed(T, n, k) > 0.9 * CUDA.available_memory()
        @printf("\n%s  side=%s  n=%d  B=%d×%d: skipped, too big for GPU memory\n", T, side, n, bdims...)
        return nothing
    end
    CUDA.seed!(1)
    R = CUDA.rand(T, n, n)
    S = R .+ transpose(R)
    CUDA.unsafe_free!(R)
    all(S .== transpose(S)) || error("benchmark matrix is not symmetric")
    # SYMM gets only the lower triangle: NaN above the diagonal makes any read of
    # the wrong triangle show up as an error. GEMM needs the full S.
    A = ifelse.((1:n) .>= (1:n)', S, T(NaN))
    B = CUDA.rand(T, bdims...)
    C = CUDA.zeros(T, bdims...)
    X, Y = side == 'L' ? (S, B) : (B, S)
    uplo, α, β = 'L', one(T), zero(T)

    # Reference from cuBLAS SYMM; for Float16, SYMM in Float32 on the same values.
    if has_cublas_symm(T)
        ref = CUDA.zeros(T, bdims...)
        CUDA.CUBLAS.symm!(side, uplo, α, A, B, β, ref)
    else
        A32, B32 = Float32.(A), Float32.(B)
        ref = CUDA.zeros(Float32, bdims...)
        CUDA.CUBLAS.symm!(side, uplo, 1f0, A32, B32, 0f0, ref)
        foreach(CUDA.unsafe_free!, (A32, B32))
    end

    # Call the source kernel directly: symm! dispatches to cuBLAS for these types.
    # The first case is the baseline of the "vs" column.
    nextla = ("NextLA SYMM_KERNEL!", () -> NextLA.SYMM_KERNEL!(side, uplo, α, A, B, β, C))
    gemm = ("cuBLAS GEMM", T == Float16 ? () -> gemm_ex!(Float16, X, Y, C) :
                                          () -> CUDA.CUBLAS.gemm!('N', 'N', α, X, Y, β, C))
    cases = has_cublas_symm(T) ?
        Any[("cuBLAS SYMM", () -> CUDA.CUBLAS.symm!(side, uplo, α, A, B, β, C)), nextla, gemm] :
        Any[("cuBLAS GEMM f32acc", () -> gemm_ex!(Float32, X, Y, C)), nextla, gemm]
    for R in REGS
        push!(cases, ("NextLA regs=$R", () -> NextLA.SYMM_KERNEL!(side, uplo, α, A, B, β, C; regs=R)))
    end
    basename = cases[1][1]

    @printf("\n%s  side=%s  n=%d  B=%d×%d  (default regs = %d)\n", T, side, n, bdims...,
            NextLA._symm_regs(CUDA.CUDABackend(), T, bdims...))
    @printf("  %-22s %12s %12s %10s %12s %9s\n",
            "routine", "min ms", "median ms", "GFLOP/s", "vs baseline", "rel err")
    flops = 2.0 * n^2 * k
    base = 0.0
    tol = sqrt(eps(real(T)))
    for (name, f) in cases
        ts = sample(f)
        tmin, tmed = ts[1], ts[cld(end, 2)]
        name == basename && (base = tmin)
        err = relerr(C, ref)
        err < tol || @warn "$name is WRONG, ignore its speed" err
        @printf("  %-22s %12.3f %12.3f %10.1f %11.2fx %9.1e\n", name,
                1e3tmin, 1e3tmed, flops / tmin / 1e9, tmin / base, err)
        println(io, join((T, side, n, k, name, tmin, tmed, length(ts),
                          flops / tmin / 1e9, basename, tmin / base, err), ','))
        flush(io)
    end
    foreach(CUDA.unsafe_free!, (S, A, B, C, ref))
    return nothing
end

function main()
    CUDA.functional() || error("no working CUDA GPU here; run this on a GPU node")
    println("GPU: ", CUDA.name(CUDA.device()), "   Julia ", VERSION,
            "   CUDA.jl ", pkgversion(CUDA))
    BLAS.set_num_threads(parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", string(Sys.CPU_THREADS))))
    println("CPU BLAS: ", BLAS.get_num_threads(), " threads on ", Sys.cpu_info()[1].model)
    println("vs baseline = time relative to cuBLAS SYMM (Float16: cuBLAS GEMM with Float32 accumulation), lower is better")
    mkpath(dirname(abspath(CSV)))
    open(CSV, "w") do io
        println(io, "type,side,n,k,routine,min_s,median_s,samples,gflops,baseline,vs_baseline,rel_err")
        for T in TYPES, kspec in BCOLS, side in SIDES, n in SIZES
            k = kspec == "n" ? n : parse(Int, kspec)
            run_case(io, T, side, n, k)
        end
    end
    println("\nSaved ", CSV)
end

main()

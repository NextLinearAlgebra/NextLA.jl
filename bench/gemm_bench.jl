# Speed of NextLA's KernelAbstractions GEMM (GEMM_ADD!, src/gemm/matmul.jl) on
# CUDA, against cuBLAS GEMM. NextLA's gemm!/gemmEx! (src/gemm/gemm.jl) forward to
# cuBLAS on CUDA, so the native kernel is the one worth timing.
#
#   julia --project=bench bench/gemm_bench.jl       (on a GPU node)
#
# Problem: C (n×k) = A (n×n) * B (n×k), the same shapes symm_bench.jl times for side L.
#
# Settings, as environment variables:
#   BENCH_SIZES       n                        (512,1024,2048,4096,8192)
#   BENCH_TYPES       element types            (Float32)   e.g. Float16,Float32,Float64
#                     Float16: the baseline is cuBLAS GEMM with Float32 accumulation,
#                     as NextLA accumulates; the reference GEMM runs in Float32
#   BENCH_BCOLS       k: a number, or n for square B   (n)
#   BENCH_SECONDS     sampling time per row    (1.0)
#   BENCH_CSV         output file              (bench/results/gemm_<time>.csv)
#
# Float32 also times cuBLAS GEMM on TF32 tensor cores, which CUDA.jl's default math
# mode does not use: the gap to it is what tensor cores buy.
#
using NextLA, CUDA, LinearAlgebra, Printf
using Dates: now, format

_list(key, default) = String.(strip.(split(get(ENV, key, default), ',')))
const SIZES      = parse.(Int, _list("BENCH_SIZES", "512,1024,2048,4096,8192"))
const TYPES      = [getfield(Base, Symbol(t)) for t in _list("BENCH_TYPES", "Float32")]
const BCOLS      = _list("BENCH_BCOLS", "n")
const SECONDS    = parse(Float64, get(ENV, "BENCH_SECONDS", "1.0"))
const CSV        = get(ENV, "BENCH_CSV") do
    joinpath(@__DIR__, "results", "gemm_$(format(now(), "yyyymmdd_HHMMSS")).csv")
end

# Seconds per call. One untimed call compiles; each sample waits for the GPU.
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

function relerr(X, Y)
    W = promote_type(Float32, real(eltype(X)), real(eltype(Y)))
    return Float64(norm(W.(X) .- W.(Y)) / norm(W.(Y)))
end

# C = X*Y through cublasGemmEx with compute type ct.
function gemm_ex!(ct, ::Type{Ts}, X, Y, C) where {Ts}
    m, k = size(X)
    n = size(Y, 2)
    CUDA.CUBLAS.cublasGemmEx(CUDA.CUBLAS.handle(), 'N', 'N', m, n, k,
        CuRef{Ts}(one(Ts)), X, eltype(X), stride(X, 2), Y, eltype(Y), stride(Y, 2),
        CuRef{Ts}(zero(Ts)), C, eltype(C), stride(C, 2), ct, CUDA.CUBLAS.CUBLAS_GEMM_DEFAULT)
    return C
end

# Rough peak GPU bytes: A, B, C, ref, the error check's temporaries, and the
# Float32 copies a Float16 reference needs.
function bytes_needed(::Type{T}, n, k) where {T}
    w = max(sizeof(T), 4)
    return sizeof(T) * n^2 + 6w * n * k + (T == Float16 ? 4 * (n^2 + n * k) : 0)
end

function run_case(io, ::Type{T}, n, k) where {T}
    GC.gc(); CUDA.reclaim()
    if bytes_needed(T, n, k) > 0.9 * CUDA.available_memory()
        @printf("\n%s  n=%d  B=%d×%d: skipped, too big for GPU memory\n", T, n, n, k)
        return nothing
    end
    CUDA.seed!(1)
    A = CUDA.rand(T, n, n)
    B = CUDA.rand(T, n, k)
    C = CUDA.zeros(T, n, k)

    if T == Float16
        A32, B32 = Float32.(A), Float32.(B)
        ref = A32 * B32
        foreach(CUDA.unsafe_free!, (A32, B32))
    else
        ref = A * B
    end

    C32 = CUDA.CUBLAS.CUBLAS_COMPUTE_32F
    # GEMM_ADD! adds to C (C .+= A*B): its error is checked from a zeroed C, then it
    # is timed on a growing C, which costs the same.
    nextla = ("NextLA GEMM_ADD!", () -> GEMM_ADD!(A, B, C), 1.0)
    cases = if T == Float16
        Any[("cuBLAS GEMM f32acc", () -> gemm_ex!(C32, Float32, A, B, C), 1.0), nextla,
            ("cuBLAS GEMM", () -> gemm_ex!(CUDA.CUBLAS.CUBLAS_COMPUTE_16F, Float16, A, B, C), 1.0)]
    elseif T == Float32
        # TF32 keeps a 10-bit mantissa: its error is near 1e-3, so judge it loosely.
        Any[("cuBLAS GEMM", () -> mul!(C, A, B), 1.0), nextla,
            ("cuBLAS GEMM TF32", () -> gemm_ex!(CUDA.CUBLAS.CUBLAS_COMPUTE_32F_FAST_TF32, Float32, A, B, C), 1e-2)]
    else
        Any[("cuBLAS GEMM", () -> mul!(C, A, B), 1.0), nextla]
    end
    basename = cases[1][1]

    @printf("\n%s  n=%d  B=%d×%d\n", T, n, n, k)
    @printf("  %-22s %12s %12s %10s %12s %9s\n",
            "routine", "min ms", "median ms", "GFLOP/s", "vs baseline", "rel err")
    flops = 2.0 * n^2 * k
    base = 0.0
    for (name, f, tolscale) in cases
        fill!(C, zero(T)); f(); CUDA.synchronize()
        err = relerr(C, ref)
        tol = tolscale == 1.0 ? sqrt(eps(real(T))) : tolscale
        err < tol || @warn "$name is WRONG, ignore its speed" err
        ts = sample(f)
        tmin, tmed = ts[1], ts[cld(end, 2)]
        name == basename && (base = tmin)
        @printf("  %-22s %12.3f %12.3f %10.1f %11.2fx %9.1e\n", name,
                1e3tmin, 1e3tmed, flops / tmin / 1e9, tmin / base, err)
        println(io, join((T, "N", n, k, name, tmin, tmed, length(ts),
                          flops / tmin / 1e9, basename, tmin / base, err), ','))
        flush(io)
    end
    foreach(CUDA.unsafe_free!, (A, B, C, ref))
    return nothing
end

function main()
    CUDA.functional() || error("no working CUDA GPU here; run this on a GPU node")
    println("GPU: ", CUDA.name(CUDA.device()), "   Julia ", VERSION,
            "   CUDA.jl ", pkgversion(CUDA), "   math mode ", CUDA.math_mode())
    println("vs baseline = time relative to cuBLAS GEMM (Float16: with Float32 accumulation), lower is better")
    mkpath(dirname(abspath(CSV)))
    open(CSV, "w") do io
        println(io, "type,side,n,k,routine,min_s,median_s,samples,gflops,baseline,vs_baseline,rel_err")
        for T in TYPES, kspec in BCOLS, n in SIZES
            k = kspec == "n" ? n : parse(Int, kspec)
            run_case(io, T, n, k)
        end
    end
    println("\nSaved ", CSV)
end

main()

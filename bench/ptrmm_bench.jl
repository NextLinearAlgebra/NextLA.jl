# Speed of NextLA's KernelAbstractions TRMM on CUDA, against cuBLAS.
#
#   julia --project=bench bench/ptrmm_bench.jl      (on a GPU node)
#
# Settings, as environment variables:
#   BENCH_SIZES       n for n×n problems       (512,1024,2048,4096,8192)
#   BENCH_TYPES       element types            (Float32)
#   BENCH_SIDES       L and/or R               (L,R)
#   BENCH_UPLOS       L and/or U               (L)
#   BENCH_TRANS       N, T and/or C            (N,T)
#   BENCH_REGS        block sizes to force     (none; e.g. 2,4,8,16)
#   BENCH_SECONDS     sampling time per row    (1.0)
#   BENCH_CSV         output file              (bench/results/ptrmm_<time>.csv)
#
# "C" rows write into a separate C, cuBLAS's own form; "in-place" rows overwrite B,
# as BLAS does. Each NextLA row is compared with the cuBLAS row of its form.
#
# symm! is the reference that matters for the KA code: it is the same kind of
# kernel over the whole of A, so ptrmm! C should take about half its time.

using NextLA, CUDA, LinearAlgebra, Printf
using Dates: now, format

_list(key, default) = String.(strip.(split(get(ENV, key, default), ','; keepempty = false)))
const SIZES      = parse.(Int, _list("BENCH_SIZES", "512,1024,2048,4096,8192"))
const TYPES      = [getfield(Base, Symbol(t)) for t in _list("BENCH_TYPES", "Float32")]
const SIDES      = first.(_list("BENCH_SIDES", "L,R"))
const UPLOS      = first.(_list("BENCH_UPLOS", "L"))
const TRANS      = first.(_list("BENCH_TRANS", "N,T"))
const REGS       = parse.(Int, _list("BENCH_REGS", ""))
const SECONDS    = parse(Float64, get(ENV, "BENCH_SECONDS", "1.0"))
const CSV        = get(ENV, "BENCH_CSV") do
    joinpath(@__DIR__, "results", "ptrmm_$(format(now(), "yyyymmdd_HHMMSS")).csv")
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

relerr(X, Y) = norm(X .- Y) / norm(Y)

function run_case(io, ::Type{T}, side, uplo, transa, n) where {T}
    CUDA.seed!(1)
    # Near the identity, so that in-place calls, which repeat on the same X, neither
    # overflow it nor shrink it into denormals.
    A = CUDA.rand(T, n, n) ./ real(T)(n)
    view(A, diagind(A)) .= one(T)
    B = CUDA.rand(T, n, n)
    C = CUDA.zeros(T, n, n)
    X = copy(B)
    W = similar(B)
    diag, α = 'N', one(T)

    ref = CUDA.zeros(T, n, n)
    CUDA.CUBLAS.trmm!(side, uplo, transa, diag, α, A, B, ref)

    # OpenBLAS on the host: TRMM is BLAS, so this is the CPU/LAPACK-side reference.
    hA, hX = Array(A), Array(B)

    cublas!() = CUDA.CUBLAS.trmm!(side, uplo, transa, diag, α, A, B, C)
    cublas_ip!() = CUDA.CUBLAS.trmm!(side, uplo, transa, diag, α, A, X, X)

    # name, form, call, and the output that should equal ref. In-place rows
    # accumulate, so they are checked after one call from a fresh B.
    cases = Any[
        ("cuBLAS trmm!", "C", cublas!, C),
        ("ptrmm!", "C", () -> NextLA.ptrmm!(side, uplo, transa, diag, α, A, B, C), C),
    ]
    for R in REGS
        R >= 8 && sizeof(T) > 64 ÷ R && continue
        push!(cases, ("ptrmm! regs=$R", "C",
                      () -> NextLA.TRMM_KERNEL!(side, uplo, transa, diag, α, A, B, C; regs = R), C))
    end
    append!(cases, Any[
        ("cuBLAS trmm!", "in-place", cublas_ip!, X),
        ("ptrmm!", "in-place", () -> NextLA.ptrmm!(side, uplo, transa, diag, α, A, X), X),
        ("ptrmm! work", "in-place", () -> NextLA.ptrmm!(side, uplo, transa, diag, α, A, X; work = W), X),
        ("symm!", "-", () -> NextLA.symm!(side, uplo, α, A, B, zero(T), C), nothing),
        ("CPU BLAS trmm!", "in-place", () -> BLAS.trmm!(side, uplo, transa, diag, α, hA, hX), nothing),
    ])

    @printf("\n%s  side=%s  uplo=%s  transa=%s  n=%d\n", T, side, uplo, transa, n)
    @printf("  %-14s %9s %12s %12s %10s %10s %9s\n",
            "routine", "form", "min ms", "median ms", "GFLOP/s", "vs cuBLAS", "rel err")
    # symm! does twice this, so its GFLOP/s is blank.
    flops = 1.0 * n^3 * (T <: Complex ? 4 : 1)
    base = Dict{String, Float64}()
    for (name, form, f, out) in cases
        f(); CUDA.synchronize()         # compile before the check too
        if form == "in-place" && out !== nothing
            copyto!(X, B)
            f()
        end
        err = out === nothing ? NaN : Float64(relerr(out, ref))
        out !== nothing && !(err < sqrt(eps(real(T)))) &&
            @warn "$name ($form) is WRONG, ignore its speed" err
        ts = sample(f)
        tmin, tmed = ts[1], ts[cld(end, 2)]
        startswith(name, "cuBLAS") && (base[form] = tmin)
        # symm! against the C form, the like-for-like one.
        ratio = tmin / get(base, form, base["C"])
        gflops = name == "symm!" ? NaN : flops / tmin / 1e9
        @printf("  %-14s %9s %12.3f %12.3f %10s %9.2fx %9s\n", name, form, 1e3tmin, 1e3tmed,
                isnan(gflops) ? "-" : @sprintf("%.1f", gflops), ratio,
                isnan(err) ? "-" : @sprintf("%.1e", err))
        println(io, join((T, side, uplo, transa, n, name, form, tmin, tmed, length(ts),
                          gflops, ratio, err), ','))
        flush(io)
    end
    foreach(CUDA.unsafe_free!, (A, B, C, X, W, ref))
    return nothing
end

function main()
    CUDA.functional() || error("no working CUDA GPU here; run this on a GPU node")
    println("GPU: ", CUDA.name(CUDA.device()), "   Julia ", VERSION,
            "   CUDA.jl ", pkgversion(CUDA))
    BLAS.set_num_threads(parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", string(Sys.CPU_THREADS))))
    println("CPU BLAS: ", BLAS.get_num_threads(), " threads on ", Sys.cpu_info()[1].model)
    println("vs cuBLAS = time relative to cuBLAS trmm! of the same form, lower is better")
    mkpath(dirname(abspath(CSV)))
    open(CSV, "w") do io
        println(io, "type,side,uplo,transa,n,routine,form,min_s,median_s,samples,gflops,vs_cublas_trmm,rel_err")
        for T in TYPES, side in SIDES, uplo in UPLOS, transa in TRANS, n in SIZES
            run_case(io, T, side, uplo, transa, n)
        end
    end
    println("\nSaved ", CSV)
end

main()

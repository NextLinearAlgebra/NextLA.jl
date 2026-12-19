# Speed of NextLA's KernelAbstractions SYMM on CUDA, against cuBLAS SYMM/GEMM.
#
#   julia --project=bench bench/symm_bench.jl       (on a GPU node)
#
# Settings, as environment variables:
#   BENCH_SIZES       n for n×n problems       (512,1024,2048,4096,8192)
#   BENCH_TYPES       element types            (Float32)
#   BENCH_SIDES       L and/or R               (L,R)
#   BENCH_BCOLS       B's other dimension k: a number, or n for square B   (n)
#                     side L: B is n×k;  side R: B is k×n
#   BENCH_SECONDS     sampling time per row    (1.0)
#   BENCH_CSV         output file              (bench/results/symm_<time>.csv)
#
using NextLA, CUDA, LinearAlgebra, Printf
using Dates: now, format

_list(key, default) = String.(strip.(split(get(ENV, key, default), ',')))
const SIZES      = parse.(Int, _list("BENCH_SIZES", "512,1024,2048,4096,8192"))
const TYPES      = [getfield(Base, Symbol(t)) for t in _list("BENCH_TYPES", "Float32")]
const SIDES      = first.(_list("BENCH_SIDES", "L,R"))
const BCOLS      = _list("BENCH_BCOLS", "n")
const SECONDS    = parse(Float64, get(ENV, "BENCH_SECONDS", "1.0"))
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

relerr(X, Y) = norm(X .- Y) / norm(Y)

function run_case(io, ::Type{T}, side, n, k) where {T}
    CUDA.seed!(1)
    R = CUDA.rand(T, n, n)
    S = R .+ transpose(R)
    CUDA.unsafe_free!(R)
    all(S .== transpose(S)) || error("benchmark matrix is not symmetric")
    # SYMM gets only the lower triangle: NaN above the diagonal makes any read of
    # the wrong triangle show up as an error. GEMM needs the full S.
    A = ifelse.((1:n) .>= (1:n)', S, T(NaN))
    bdims = side == 'L' ? (n, k) : (k, n)
    B = CUDA.rand(T, bdims...)
    C = CUDA.zeros(T, bdims...)
    X, Y = side == 'L' ? (S, B) : (B, S)
    uplo, α, β = 'L', one(T), zero(T)

    ref = CUDA.zeros(T, bdims...)
    CUDA.CUBLAS.symm!(side, uplo, α, A, B, β, ref)

    # Call the source kernel directly: symm! dispatches to cuBLAS for these types.
    cases = Any[
        ("cuBLAS SYMM", () -> CUDA.CUBLAS.symm!(side, uplo, α, A, B, β, C), C),
        ("NextLA SYMM_KERNEL!", () -> NextLA.SYMM_KERNEL!(side, uplo, α, A, B, β, C), C),
        ("cuBLAS GEMM", () -> CUDA.CUBLAS.gemm!('N', 'N', α, X, Y, β, C), C),
    ]

    @printf("\n%s  side=%s  n=%d  B=%d×%d\n", T, side, n, bdims...)
    @printf("  %-22s %12s %12s %10s %16s %9s\n",
            "routine", "min ms", "median ms", "GFLOP/s", "vs cuBLAS SYMM", "rel err")
    flops = 2.0 * n^2 * k
    base = 0.0
    for (name, f, out) in cases
        ts = sample(f)
        tmin, tmed = ts[1], ts[cld(end, 2)]
        name == "cuBLAS SYMM" && (base = tmin)
        checked = out !== nothing
        err = checked ? Float64(relerr(CuArray(out), ref)) : NaN
        checked && !(err < sqrt(eps(real(T)))) && @warn "$name is WRONG, ignore its speed" err
        @printf("  %-22s %12.3f %12.3f %10.1f %15.2fx %9s\n", name,
                1e3tmin, 1e3tmed, flops / tmin / 1e9,
                tmin / base, checked ? @sprintf("%.1e", err) : "-")
        println(io, join((T, side, n, k, name, tmin, tmed, length(ts),
                          flops / tmin / 1e9, tmin / base, err), ','))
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
    println("vs cuBLAS = time relative to cuBLAS symm!, lower is better")
    mkpath(dirname(abspath(CSV)))
    open(CSV, "w") do io
        println(io, "type,side,n,k,routine,min_s,median_s,samples,gflops,vs_cublas_symm,rel_err")
        for T in TYPES, kspec in BCOLS, side in SIDES, n in SIZES
            k = kspec == "n" ? n : parse(Int, kspec)
            run_case(io, T, side, n, k)
        end
    end
    println("\nSaved ", CSV)
end

main()

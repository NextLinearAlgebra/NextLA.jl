# How the benchmarks are run: device helpers, the timing rule, waiting for the GPU, and the results file.
#
# How one point (one line at one size n) is measured
#   1. The inputs are made fresh for this size, from a fixed seed (the same data every run).
#   2. On CUDA: wait until no other process uses the GPU, and (with --cool) until it is cool enough.
#   3. Time single calls: before each, reset the inputs (and rebuild any container) OUTSIDE the timer;
#      the call is timed with the device synchronized. Keep the FASTEST call.
#   4. At least MIN_CALLS calls, at most CFG.reps; stop early once a call is slow enough
#      (> ENOUGH_ONE s) or the calls add up (> ENOUGH_ALL s) that more would only cost time.

const GPU = CFG.gpu

# ---------------------------------------------------------------------------- device helpers
sync() = GPU ? CUDA.device_synchronize() : nothing   # wait for every stream: NextLA's tasks run on their own
dev(A) = GPU ? CuArray(A) : A                          # host matrix -> the benchmark device
rnd(T, d...) = GPU ? CUDA.rand(T, d...) : rand(T, d...)
freemem() = GPU ? (GC.gc(true); CUDA.reclaim()) : GC.gc(true)
seed(n) = (Random.seed!(n); GPU && CUDA.seed!(n))       # CUDA.rand needs its own seed
const VBLAS, VLAPACK = GPU ? ("cuBLAS", "cuSOLVER") : ("BLAS", "LAPACK")
const DEVICE = GPU ? CUDA.name(CUDA.device()) : Sys.cpu_info()[1].model

# ---------------------------------------------------------------------------- lines and points
# A point: what to call before each timed call (reset), the timed call (run), and optionally
# a container build that is timed once on its own (build, written as kind = "build").
Base.@kwdef struct Point
    reset::Function
    run::Function
    build::Union{Nothing,Function} = nothing
end

# A line: one curve on the docs page, timed at every size.
struct Line
    routine::String                    # "gemm", ...
    label::String                      # legend name, as on the docs page
    setting::String                    # results-file code: S0 dense F64, S4 dense F32, S2/S3/S5 mixed, S6 F16 inputs
    impl::String                       # what is called (results file)
    mixed::Union{Nothing,String}       # "F16/F32" etc. for container lines
    make::Function                     # (n, precisions) -> Point
end

# Container depth and precision list for a mixed line: off-diagonal precision at every level, then the leaf.
depth(n) = n <= CFG.leaf ? 0 : round(Int, log2(n / CFG.leaf))
function precisions(m, d)
    off, leaf = Dict("F32/F64" => (Float32, Float64), "F16/F64" => (Float16, Float64), "F16/F32" => (Float16, Float32))[m]
    return DataType[fill(off, d); leaf]
end
pstr(P) = P === nothing ? "" : join(string.(nameof.(P)), ",")

# ---------------------------------------------------------------------------- the timing rule
const MIN_CALLS = 2          # never trust a single call
const ENOUGH_ONE = 0.3       # seconds: one call this long is enough to stop early (after MIN_CALLS)
const ENOUGH_ALL = 1.0       # seconds: or once the calls add up to this

function time_point(p::Point)
    ts = Float64[]
    for _ in 1:CFG.reps
        p.reset(); sync()                                  # outside the timer
        push!(ts, @elapsed (p.run(); sync()))
        length(ts) >= MIN_CALLS && (ts[end] > ENOUGH_ONE || sum(ts) > ENOUGH_ALL) && break
    end
    return minimum(ts), length(ts)
end

# ---------------------------------------------------------------------------- waiting for the GPU
function gpu_others()                                      # other processes holding the GPU
    me = getpid()
    s = try read(`nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader`, String) catch; return String[] end
    return [strip(l) for l in split(s, '\n') if !isempty(strip(l)) && tryparse(Int, strip(split(l, ',')[1])) != me]
end

function wait_idle()
    said = false
    while !isempty(gpu_others())
        said || (println("  waiting for the GPU to be free: ", join(gpu_others(), "; ")); said = true)
        sleep(5)
    end
end

gpu_temp() = something(tryparse(Float64, strip(first(split(read(`nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader`, String), '\n')))), 0.0)

function wait_cool()
    CFG.cool === nothing && return
    said = false
    while gpu_temp() > CFG.cool
        said || (println("  waiting for the GPU to cool to $(CFG.cool) °C"); said = true)
        sleep(10)
    end
end

# ---------------------------------------------------------------------------- the results file
# One JSON object per line; the field names are the ones the docs page reads.
jsonvalue(v) = v isa Number && !(v isa Bool) ? (isfinite(v) ? string(v) : "null") :
               v === nothing ? "null" : "\"" * replace(string(v), "\\" => "\\\\", "\"" => "\\\"", "\n" => " ") * "\""
emit(io; kw...) = (println(io, "{" * join(("\"$k\":" * jsonvalue(v) for (k, v) in kw), ",") * "}"); flush(io))

# ---------------------------------------------------------------------------- running
function run_line(io, l::Line, results)
    t0 = time()
    for n in CFG.sizes
        d = depth(n)
        P = l.mixed === nothing ? nothing : precisions(l.mixed, d)
        record(; kw...) = emit(io; id=ROUTINE_ID[l.routine], backend=GPU ? "gpu" : "cpu", setting=l.setting, impl=l.impl,
                               variant=get(ROUTINE_VARIANT, l.routine, ""), n=n, depth=d, precisions=pstr(P), kw...)
        try
            seed(n)
            p = l.make(n, P); sync()
            GPU && (wait_idle(); wait_cool())
            t, calls = time_point(p)
            gf = ROUTINE_FLOPS[l.routine](n) / t / 1e9
            record(; kind="time", time_s=t, gflops=gf, reps=calls, status="ok")
            results[(l.routine, l.label, n)] = (t, gf)
            @printf("  %-24s n = %-6d %10.2f ms %10.0f GFLOP/s\n", l.label, n, 1e3t, gf)
            if p.build !== nothing
                tb = @elapsed (p.build(); sync())
                record(; kind="build", time_s=tb, status="ok")
            end
            freemem()
            if t > CFG.tmax
                println("  (larger sizes skipped: that call took more than $(CFG.tmax) s)"); break
            end
            time() - t0 > CFG.casemax && (println("  (larger sizes skipped: this line used $(CFG.casemax) s)"); break)
        catch e
            msg = first(sprint(showerror, e), 300)
            record(; kind="time", status="error", msg=msg)
            println("  $(l.label) n = $n: ERROR $msg")
            freemem(); break
        end
    end
end

function summary(results)
    println("\nGFLOP/s (higher is better):")
    for r in CFG.routines
        ls = lines_for(r)
        println("\n", r)
        @printf("  %-8s", "n")
        foreach(l -> @printf("%14s", first(l.label, 13)), ls)
        println()
        for n in CFG.sizes
            @printf("  %-8d", n)
            for l in ls
                v = get(results, (r, l.label, n), nothing)
                @printf("%14s", v === nothing ? "—" : @sprintf("%.0f", v[2]))
            end
            println()
        end
    end
end

function main()
    backend = GPU ? "CUDA" : "CPU"
    println("NextLA benchmarks on $backend ($DEVICE), Julia $VERSION, $(Threads.nthreads()) thread(s), ",
            "BLAS threads $(BLAS.get_num_threads())")
    println("routines: ", join(CFG.routines, " "), "; sizes: ", join(CFG.sizes, ", "), "; leaf: $(CFG.leaf)")
    if CFG.list
        for r in CFG.routines, l in lines_for(r)
            println("  ", rpad(r, 6), rpad(l.label, 24), l.impl, l.mixed === nothing ? "" : " ($(l.mixed) containers)")
        end
        return
    end
    results = Dict{Tuple{String,String,Int},Tuple{Float64,Float64}}()
    open(CFG.out, "w") do io
        emit(io; id="__env__", backend=GPU ? "gpu" : "cpu", julia=string(VERSION), device=DEVICE, leaf=CFG.leaf,
             jthreads=Threads.nthreads(), blas_threads=BLAS.get_num_threads(), date=string(now()),
             nextla=string(pkgversion(NextLA)))
        for r in CFG.routines
            println("\n", r)
            foreach(l -> run_line(io, l, results), lines_for(r))
        end
    end
    summary(results)
    println("\nresults written to ", CFG.out)
end

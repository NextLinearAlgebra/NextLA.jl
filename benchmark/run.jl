# Benchmarks of NextLA's recursive routines against the vendor libraries: the runs behind the
# Manual's Benchmarks page. See benchmark/README.md.
#
#   julia --project=benchmark benchmark/run.jl [routines...] [options]
#
# Routines: gemm syrk trsm trmm potrf lu (a name selects every routine that starts with it; '!'
# leaves it out). Options: --backends=CPU|CUDA, --types=Float64,Float32,Float16,
# --mixed=F32/F64,F16/F64,F16/F32 (or none), --n=..., --leaf=..., --reps=..., --tmax=...,
# --casemax=..., --cool=..., --no-vendor, --out=..., --list.
#
# Each line times one call: the vendor library on a dense matrix, NextLA's routine on a dense
# matrix, or NextLA's routine on a mixed-precision container. The rule is the one used for the
# docs page: the inputs (and any container) are rebuilt before every call, outside the timer;
# the result is the fastest of at least 2 calls (up to --reps), with the device synchronized. Every
# size is run, however long it takes (--tmax and --casemax can cap a line's time instead). On CUDA,
# each size first waits until no other process uses the GPU.

using LinearAlgebra, Printf, Random, Dates
using NextLA
using NextLA.MixedPrecision

# ------------------------------------------------------------------------------------- options

const ROUTINES = ["gemm", "syrk", "trsm", "trmm", "potrf", "lu"]
const MIXED_ALL = ["F32/F64", "F16/F64", "F16/F32"]

usage() = """
    julia --project=benchmark benchmark/run.jl [routines...] [options]

    routines      $(join(ROUTINES, " ")) (default: all); '!name' leaves one out
    --backends=   CPU or CUDA (default: CUDA if CUDA.jl is installed and works, else CPU)
    --types=      dense lines: Float64, Float32, Float16 (Float16: gemm and syrk only,
                  Float16 inputs with Float32 accumulation); default all three
    --mixed=      container lines: $(join(MIXED_ALL, ", ")) or none; default all three
    --n=          sizes, comma-separated (default 4096,8192,16384,32768 on CUDA,
                  2048,4096,8192,16384 on the CPU)
    --leaf=       leaf size of the containers (default 4096 on CUDA, 2048 on the CPU)
    --reps=       at most this many timed calls per point, the fastest is kept (default 5)
    --tmax=       optional: skip a line's larger sizes after a call longer than this (seconds)
    --casemax=    optional: skip a line's larger sizes once it has used this many seconds
    --cool=       CUDA: before each size, wait until the GPU is at or below this many °C
    --no-vendor   leave out the vendor library lines
    --out=        results file, one JSON object per line (default benchmark-<backend>-<date>.jsonl)
    --list        print what would run, and stop
    --help        this text
"""

function parse_args(args)
    o = Dict{String,Any}("routines" => String[], "skip" => String[], "list" => false, "vendor" => true)
    for a in args
        if a in ("--help", "-h")
            print(usage()); exit(0)
        elseif a == "--list"
            o["list"] = true
        elseif a == "--no-vendor"
            o["vendor"] = false
        elseif startswith(a, "--")
            k, v = occursin('=', a) ? split(a[3:end], '='; limit=2) : (a[3:end], "")
            k in ("backends", "types", "mixed", "n", "leaf", "reps", "tmax", "casemax", "cool", "out") ||
                error("unknown option --$k; see --help")
            isempty(strip(v)) && error("--$k needs a value; see --help")
            o[k] = String(v)
        elseif startswith(a, "!")
            push!(o["skip"], lowercase(a[2:end]))
        else
            push!(o["routines"], lowercase(a))
        end
    end
    return o
end

listarg(s) = String.(strip.(split(s, ',')))

function select_routines(o)
    sel = isempty(o["routines"]) ? copy(ROUTINES) :
          [r for r in ROUTINES if any(startswith(r, p) for p in o["routines"])]
    for p in o["routines"]
        any(startswith(r, p) for r in ROUTINES) || error("unknown routine '$p'; choose from $(join(ROUTINES, ", "))")
    end
    filter!(r -> !any(startswith(r, p) for p in o["skip"]), sel)
    isempty(sel) && error("no routine selected")
    return sel
end

const O = parse_args(ARGS)

function cuda_works()
    Base.find_package("CUDA") === nothing && return false
    try
        @eval Main using CUDA
        return Base.invokelatest(() -> Main.CUDA.functional())
    catch
        return false
    end
end

const BACKEND = if haskey(O, "backends")
    b = uppercase(O["backends"])
    b in ("CPU", "CUDA") || error("--backends: CPU or CUDA (other GPU backends are not in this runner yet), got $(O["backends"])")
    if b == "CUDA"
        Base.find_package("CUDA") === nothing && error("""--backends=CUDA needs CUDA.jl in the benchmark environment:
            julia --project=benchmark -e 'using Pkg; Pkg.add("CUDA")'""")
        @eval Main using CUDA
        Base.invokelatest(() -> Main.CUDA.functional()) || error("CUDA.jl is installed but no working GPU was found")
    end
    b
else
    cuda_works() ? "CUDA" : "CPU"
end
const GPU = BACKEND == "CUDA"
GPU && !isdefined(Main, :CUDA) && @eval using CUDA

const TYPES = haskey(O, "types") ? listarg(O["types"]) : ["Float64", "Float32", "Float16"]
for t in TYPES
    t in ("Float64", "Float32", "Float16") || error("--types: Float64, Float32 or Float16, got $t")
end
const MIXED = !haskey(O, "mixed") ? copy(MIXED_ALL) : lowercase(O["mixed"]) == "none" ? String[] : listarg(O["mixed"])
for m in MIXED
    m in MIXED_ALL || error("--mixed: $(join(MIXED_ALL, ", ")) or none, got $m")
end
const SIZES = haskey(O, "n") ? parse.(Int, listarg(O["n"])) : GPU ? [4096, 8192, 16384, 32768] : [2048, 4096, 8192, 16384]
const LEAF = haskey(O, "leaf") ? parse(Int, O["leaf"]) : GPU ? 4096 : 2048
const REPS = max(2, haskey(O, "reps") ? parse(Int, O["reps"]) : 5)
const TMAX = haskey(O, "tmax") ? parse(Float64, O["tmax"]) : Inf        # every size runs unless capped
const CASEMAX = haskey(O, "casemax") ? parse(Float64, O["casemax"]) : Inf
const COOL = haskey(O, "cool") ? parse(Float64, O["cool"]) : nothing
const OUT = get(O, "out", "benchmark-$(lowercase(BACKEND))-$(Dates.format(now(), "yyyymmdd-HHMM")).jsonl")
const SEL = select_routines(O)
all(n -> n >= 1, SIZES) || error("--n: sizes must be positive")
COOL !== nothing && !GPU && error("--cool is for --backends=CUDA")

# ------------------------------------------------------------------------------- device helpers

sync() = GPU ? CUDA.synchronize() : nothing
dev(A) = GPU ? CuArray(A) : A
rnd(T, d...) = GPU ? CUDA.rand(T, d...) : rand(T, d...)
freemem() = GPU ? (GC.gc(true); CUDA.reclaim()) : GC.gc(true)
seed(n) = (Random.seed!(n); GPU && CUDA.seed!(n))
const VBLAS, VLAPACK = GPU ? ("cuBLAS", "cuSOLVER") : ("BLAS", "LAPACK")
const DEVICE = GPU ? CUDA.name(CUDA.device()) : Sys.cpu_info()[1].model

# Vendor calls: CUBLAS on a CuMatrix, the system BLAS/LAPACK on a Matrix. LAPACK.potrf!/getrf! on a
# CuMatrix go to cuSOLVER.
vgemm!(A, B, C) = mul!(C, A, B, true, true)
vsyrk!(A, C) = GPU ? CUBLAS.syrk!('L', 'N', one(eltype(A)), A, one(eltype(C)), C) : BLAS.syrk!('L', 'N', one(eltype(A)), A, one(eltype(C)), C)
vtrsm!(L, B) = GPU ? CUBLAS.trsm!('L', 'L', 'N', 'N', one(eltype(L)), L, B) : BLAS.trsm!('L', 'L', 'N', 'N', one(eltype(L)), L, B)
vtrmm!(L, B, C) = GPU ? CUBLAS.trmm!('L', 'L', 'N', 'N', one(eltype(L)), L, B, C) : BLAS.trmm!('L', 'L', 'N', 'N', one(eltype(L)), L, B)
vpotrf!(A) = LAPACK.potrf!('L', A)
vgetrf!(A) = LAPACK.getrf!(A)

# Test matrices, as in the docs page's runs: random entries, made well conditioned.
function lowtri(T, n)                      # built on the host, then moved to the device
    A = tril(rand(T, n, n))
    @inbounds for i in 1:n
        A[i, i] += T(n)
    end
    return dev(A)
end
spd(T, n) = (A = rnd(T, n, n); A + A' + T(2n) * I)
diagdom(T, n) = rnd(T, n, n) + T(n) * I

depth(n) = n <= LEAF ? 0 : round(Int, log2(n / LEAF))
function precisions(m, d)
    m == "F32/F64" && return DataType[fill(Float32, d); Float64]
    m == "F16/F64" && return DataType[fill(Float16, d); Float64]
    m == "F16/F32" && return DataType[fill(Float16, d); Float32]
end
leaftype(m) = endswith(m, "F32") ? Float32 : Float64
pstr(P) = P === nothing ? "" : join(string.(nameof.(P)), ",")

# ------------------------------------------------------------------------------------- lines
# A line: name, the call (for the output), flops(n), and setup(n, P) -> (reset!, run!, build!|nothing).

struct Line
    routine::String
    label::String       # chart legend name, as on the docs page
    setting::String     # S0 dense Float64, S4 dense Float32, S2 F32/F64, S3 F16/F64, S5 F16/F32, S6 Float16 inputs
    impl::String        # what is called
    mixed::Union{Nothing,String}
    flops::Function
    setup::Function
end

const ID = Dict("gemm" => "M2", "syrk" => "M3", "trsm" => "M4", "trmm" => "M4", "potrf" => "M5", "lu" => "M6")
const VARIANT = Dict("syrk" => "uplo=L", "trsm" => "solve side=L uplo=L trans=N", "trmm" => "mult side=L uplo=L trans=N")
const SETTING = Dict("Float64" => "S0", "Float32" => "S4", "F32/F64" => "S2", "F16/F64" => "S3", "F16/F32" => "S5")
const FLOPS = Dict("gemm" => n -> 2.0n^3, "syrk" => n -> 1.0n^3, "trsm" => n -> 1.0n^3, "trmm" => n -> 1.0n^3,
                   "potrf" => n -> n^3 / 3, "lu" => n -> 2n^3 / 3)

function dense_lines(r, T)
    t = T == Float64 ? "FP64" : "FP32"
    S = SETTING[string(T)]
    v, n_ = (O["vendor"] ? [(true, "$t $(r in ("potrf", "lu") ? VLAPACK : VBLAS)")] : []), "$t NextLA"
    out = Line[]
    for (vendor, label) in [v; [(false, n_)]]
        if r == "gemm"
            setup = (n, P) -> (A = rnd(T, n, n); B = rnd(T, n, n); C0 = rnd(T, n, n); C = similar(C0);
                     (() -> copyto!(C, C0), vendor ? () -> vgemm!(A, B, C) : () -> NextLA.recgemm!(one(T), A, B, one(T), C), nothing))
            impl = vendor ? "$VBLAS mul!" : "NextLA dense recgemm!"
        elseif r == "syrk"
            setup = (n, P) -> (A = rnd(T, n, n); X = rnd(T, n, n); C0 = X + X'; C = similar(C0);
                     (() -> copyto!(C, C0), vendor ? () -> vsyrk!(A, C) : () -> NextLA.recsyrk!(one(T), A, one(T), C, 256; uplo='L'), nothing))
            impl = vendor ? "$VBLAS syrk!" : "NextLA dense recsyrk!"
        elseif r in ("trsm", "trmm")
            f = r == "trsm" ? 'S' : 'M'
            setup = (n, P) -> (L = lowtri(T, n); B0 = rnd(T, n, n); B = similar(B0); C = similar(B0);
                     (() -> copyto!(B, B0),
                      vendor ? (f == 'S' ? () -> vtrsm!(L, B) : () -> vtrmm!(L, B, C)) :
                               () -> unified_rectrxm!('L', 'L', 'N', 'N', one(T), f, L, B), nothing))
            impl = vendor ? "$VBLAS $(r)!" : "NextLA dense unified_rectrxm!"
        elseif r == "potrf"
            setup = (n, P) -> (A0 = spd(T, n); A = similar(A0);
                     (() -> copyto!(A, A0), vendor ? () -> vpotrf!(A) : () -> NextLA.potrf_recursive!(A; uplo='L'), nothing))
            impl = vendor ? "$VLAPACK potrf!" : "NextLA dense potrf_recursive!"
        else
            setup = (n, P) -> (A0 = diagdom(T, n); A = similar(A0);
                     (() -> copyto!(A, A0), vendor ? () -> vgetrf!(A) : () -> NextLA.lu_recursive_nopiv!(A), nothing))
            impl = vendor ? "$VLAPACK getrf! (pivoting)" : "NextLA dense lu_recursive_nopiv!"
        end
        push!(out, Line(r, label, S, impl, nothing, FLOPS[r], setup))
    end
    return out
end

function f16_line(r)          # Float16 inputs, Float32 accumulation (gemm and syrk only)
    r == "gemm" && return Line(r, "F16 dense, F32 accum.", "S6", "NextLA dense gemmEx! F16xF16->F32", nothing, FLOPS[r],
        (n, P) -> (A = rnd(Float16, n, n); B = rnd(Float16, n, n); C0 = rnd(Float32, n, n); C = similar(C0);
                   (() -> copyto!(C, C0), () -> NextLA.gemmEx!('N', 'N', 1f0, A, B, 1f0, C), nothing)))
    r == "syrk" && return Line(r, "F16 dense, F32 accum.", "S6", "NextLA dense recsyrk! F16 A", nothing, FLOPS[r],
        (n, P) -> (A = rnd(Float16, n, n); X = rnd(Float32, n, n); C0 = X + X'; C = similar(C0);
                   (() -> copyto!(C, C0), () -> NextLA.recsyrk!(1f0, A, 1f0, C, 256; uplo='L'), nothing)))
    return nothing
end

function mixed_line(r, m)
    Tl = leaftype(m)
    if r == "gemm"
        setup = (n, P) -> (A = rnd(Tl, n, n); B = rnd(Tl, n, n); C0 = rnd(Tl, n, n); C = Ref{Any}();
                 build = () -> (C[] = FullMixedPrec(copy(C0); precisions = P));
                 (build, () -> recgemm!(1.0, A, B, 1.0, C[]), build))
    elseif r == "syrk"
        setup = (n, P) -> (A = rnd(Tl, n, n); X = rnd(Tl, n, n); C0 = X + X'; C = Ref{Any}();
                 build = () -> (C[] = SymmMixedPrec(copy(C0), 'L'; precisions = P));
                 (build, () -> recsyrk!(1.0, A, 1.0, C[]), build))
    elseif r in ("trsm", "trmm")
        f = r == "trsm" ? 'S' : 'M'
        setup = (n, P) -> (L0 = lowtri(Tl, n); Lc = TriMixedPrec(L0, 'L'; precisions = P); B0 = rnd(Tl, n, n); B = similar(B0);
                 (() -> copyto!(B, B0), () -> unified_rectrxm!('L', 'L', 'N', 'N', 1.0, f, Lc, B),
                  () -> TriMixedPrec(L0, 'L'; precisions = P)))
    elseif r == "potrf"
        setup = (n, P) -> (A0 = spd(Tl, n); S = Ref{Any}();
                 build = () -> (S[] = SymmMixedPrec(copy(A0), 'L'; precisions = P));
                 (build, () -> potrf_recursive!(S[]), build))
    else
        setup = (n, P) -> (A0 = diagdom(Tl, n); F = Ref{Any}();
                 build = () -> (F[] = FullMixedPrec(copy(A0); precisions = P));
                 (build, () -> lu_recursive!(F[], NextLA.LU_BLOCK_SIZE), build))
    end
    return Line(r, m, SETTING[m], "NextLA mxp", m, FLOPS[r], setup)
end

function lines_for(r)
    out = Line[]
    for t in ("Float64", "Float32")
        t in TYPES && append!(out, dense_lines(r, t == "Float64" ? Float64 : Float32))
    end
    for m in MIXED
        push!(out, mixed_line(r, m))
    end
    if "Float16" in TYPES
        l = f16_line(r)
        l === nothing || push!(out, l)
    end
    return out
end

# --------------------------------------------------------------------------------------- timing

function gpu_others()
    GPU || return String[]
    me = getpid()
    s = try read(`nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader`, String) catch; return String[] end
    [strip(l) for l in split(s, '\n') if !isempty(strip(l)) && tryparse(Int, strip(split(l, ',')[1])) != me]
end

function wait_idle()
    said = false
    while !isempty(gpu_others())
        said || (println("  waiting for the GPU to be free: ", join(gpu_others(), "; ")); said = true)
        sleep(5)
    end
end

function wait_cool()
    COOL === nothing && return
    temp() = something(tryparse(Float64, strip(first(split(read(`nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader`, String), '\n')))), 0.0)
    said = false
    while temp() > COOL
        said || (println("  waiting for the GPU to cool to $(COOL) °C"); said = true)
        sleep(10)
    end
end

function time_point(reset!, run!)
    ts = Float64[]
    for _ in 1:REPS
        reset!(); sync()
        push!(ts, @elapsed (run!(); sync()))
        length(ts) >= 2 && (ts[end] > 0.3 || sum(ts) > 1.0) && break
    end
    return minimum(ts), length(ts)
end

jesc(s) = replace(string(s), "\\" => "\\\\", "\"" => "\\\"", "\n" => " ")
function emit(io; kw...)
    parts = ["\"$k\":" * (v isa Number && !(v isa Bool) ? (isfinite(v) ? string(v) : "null") :
                          v === nothing ? "null" : "\"" * jesc(v) * "\"") for (k, v) in kw]
    println(io, "{" * join(parts, ",") * "}"); flush(io)
end

function run_line(io, l, results)
    t0 = time()
    for n in SIZES
        d = depth(n)
        P = l.mixed === nothing ? nothing : precisions(l.mixed, d)
        rec(; kw...) = emit(io; id=ID[l.routine], backend=GPU ? "gpu" : "cpu", setting=l.setting, impl=l.impl,
                            variant=get(VARIANT, l.routine, ""), n=n, depth=d, precisions=pstr(P), kw...)
        try
            seed(n)
            reset!, run!, build! = l.setup(n, P); sync()
            GPU && (wait_idle(); wait_cool())
            t, reps = time_point(reset!, run!)
            gf = l.flops(n) / t / 1e9
            rec(; kind="time", time_s=t, gflops=gf, reps=reps, status="ok")
            results[(l.routine, l.label, n)] = (t, gf)
            @printf("  %-24s n = %-6d %10.2f ms %10.0f GFLOP/s\n", l.label, n, 1e3t, gf)
            if build! !== nothing
                tb = @elapsed (build!(); sync())
                rec(; kind="build", time_s=tb, status="ok")
            end
            freemem()
            if t > TMAX
                println("  (larger sizes skipped: that call took more than $(TMAX) s)"); break
            end
            time() - t0 > CASEMAX && (println("  (larger sizes skipped: this line used $(CASEMAX) s)"); break)
        catch e
            msg = first(sprint(showerror, e), 300)
            rec(; kind="time", status="error", msg=msg)
            println("  $(l.label) n = $n: ERROR $msg")
            freemem(); break
        end
    end
end

function summary(results)
    println("\nGFLOP/s (higher is better):")
    for r in SEL
        ls = lines_for(r)
        println("\n", r)
        @printf("  %-8s", "n")
        foreach(l -> @printf("%14s", first(l.label, 13)), ls)
        println()
        for n in SIZES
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
    println("NextLA benchmarks on $BACKEND ($DEVICE), Julia $VERSION, $(Threads.nthreads()) thread(s), ",
            "BLAS threads $(BLAS.get_num_threads())")
    println("routines: ", join(SEL, " "), "; sizes: ", join(SIZES, ", "), "; leaf: $LEAF")
    if O["list"]
        for r in SEL, l in lines_for(r)
            println("  ", rpad(r, 6), rpad(l.label, 24), l.impl, l.mixed === nothing ? "" : " ($(l.mixed) containers)")
        end
        return
    end
    results = Dict{Tuple{String,String,Int},Tuple{Float64,Float64}}()
    open(OUT, "w") do io
        emit(io; id="__env__", backend=GPU ? "gpu" : "cpu", julia=string(VERSION), device=DEVICE, leaf=LEAF,
             jthreads=Threads.nthreads(), blas_threads=BLAS.get_num_threads(), date=string(now()),
             nextla=string(pkgversion(NextLA)))
        for r in SEL
            println("\n", r)
            for l in lines_for(r)
                run_line(io, l, results)
            end
        end
    end
    summary(results)
    println("\nresults written to ", OUT)
end

main()

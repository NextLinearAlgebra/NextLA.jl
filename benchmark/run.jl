# NextLA benchmarks: NextLA's recursive routines against the vendor libraries, dense and mixed
# precision. These are the runs behind the Manual's Benchmarks page; see benchmark/README.md.
#
#   julia --project=benchmark benchmark/run.jl [routines...] [options]        (--help for the options)
#
# The script is in three files:
#   run.jl        this file: the command line, then main()
#   routines.jl   the six routines: their test matrices and what each line calls
#   harness.jl    how one point is timed, waiting for an idle (and cool) GPU, and the results file

using LinearAlgebra, Printf, Random, Dates
using NextLA
using NextLA.MixedPrecision

const ROUTINES = ["gemm", "syrk", "trsm", "trmm", "potrf", "lu"]
const MIXED_ALL = ["F32/F64", "F16/F64", "F16/F32"]     # off-diagonal precision / leaf precision

usage() = """
    julia --project=benchmark benchmark/run.jl [routines...] [options]

    routines      $(join(ROUTINES, " ")) (default: all); a prefix selects every routine that starts
                  with it, and '!name' leaves one out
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

# Everything the command line decides, in one place.
struct Config
    routines::Vector{String}
    gpu::Bool
    types::Vector{String}            # dense lines
    mixed::Vector{String}            # container lines
    sizes::Vector{Int}
    leaf::Int
    reps::Int
    tmax::Float64                    # Inf: every size runs
    casemax::Float64
    cool::Union{Nothing,Float64}
    vendor::Bool
    out::String
    list::Bool
end

commalist(s) = String.(strip.(split(s, ',')))

# Reads the arguments into option => value (strings), plus the routine names given and left out.
function read_args(args)
    opts = Dict{String,String}(); picked = String[]; dropped = String[]; flags = Set{String}()
    for a in args
        if a in ("--help", "-h")
            print(usage()); exit(0)
        elseif a in ("--list", "--no-vendor")
            push!(flags, a)
        elseif startswith(a, "--")
            k, v = occursin('=', a) ? split(a[3:end], '='; limit=2) : (a[3:end], "")
            k in ("backends", "types", "mixed", "n", "leaf", "reps", "tmax", "casemax", "cool", "out") ||
                error("unknown option --$k; see --help")
            isempty(strip(v)) && error("--$k needs a value; see --help")
            opts[k] = String(v)
        elseif startswith(a, "!")
            push!(dropped, lowercase(a[2:end]))
        else
            push!(picked, lowercase(a))
        end
    end
    return opts, picked, dropped, flags
end

function select_routines(picked, dropped)
    for p in picked
        any(startswith(r, p) for r in ROUTINES) || error("unknown routine '$p'; choose from $(join(ROUTINES, ", "))")
    end
    sel = isempty(picked) ? copy(ROUTINES) : [r for r in ROUTINES if any(startswith(r, p) for p in picked)]
    filter!(r -> !any(startswith(r, p) for p in dropped), sel)
    isempty(sel) && error("no routine selected")
    return sel
end

# CUDA if asked for (or, by default, if CUDA.jl is installed and finds a GPU). Loads CUDA.jl into Main.
function choose_gpu(opts)
    if haskey(opts, "backends")
        b = uppercase(opts["backends"])
        b in ("CPU", "CUDA") || error("--backends: CPU or CUDA (other GPU backends are not in this runner yet), got $(opts["backends"])")
        b == "CPU" && return false
        Base.find_package("CUDA") === nothing && error("""--backends=CUDA needs CUDA.jl in the benchmark environment:
            julia --project=benchmark -e 'using Pkg; Pkg.add("CUDA")'""")
        @eval Main using CUDA
        Base.invokelatest(() -> Main.CUDA.functional()) || error("CUDA.jl is installed but no working GPU was found")
        return true
    end
    Base.find_package("CUDA") === nothing && return false
    try
        @eval Main using CUDA
        return Base.invokelatest(() -> Main.CUDA.functional())
    catch
        return false
    end
end

function parse_config(args)
    opts, picked, dropped, flags = read_args(args)
    gpu = choose_gpu(opts)
    types = haskey(opts, "types") ? commalist(opts["types"]) : ["Float64", "Float32", "Float16"]
    for t in types
        t in ("Float64", "Float32", "Float16") || error("--types: Float64, Float32 or Float16, got $t")
    end
    mixed = !haskey(opts, "mixed") ? copy(MIXED_ALL) : lowercase(opts["mixed"]) == "none" ? String[] : commalist(opts["mixed"])
    for m in mixed
        m in MIXED_ALL || error("--mixed: $(join(MIXED_ALL, ", ")) or none, got $m")
    end
    sizes = haskey(opts, "n") ? parse.(Int, commalist(opts["n"])) : gpu ? [4096, 8192, 16384, 32768] : [2048, 4096, 8192, 16384]
    all(n -> n >= 1, sizes) || error("--n: sizes must be positive")
    cool = haskey(opts, "cool") ? parse(Float64, opts["cool"]) : nothing
    cool !== nothing && !gpu && error("--cool is for --backends=CUDA")
    backend = gpu ? "cuda" : "cpu"
    return Config(select_routines(picked, dropped), gpu, types, mixed, sizes,
                  haskey(opts, "leaf") ? parse(Int, opts["leaf"]) : gpu ? 4096 : 2048,
                  max(2, haskey(opts, "reps") ? parse(Int, opts["reps"]) : 5),
                  haskey(opts, "tmax") ? parse(Float64, opts["tmax"]) : Inf,
                  haskey(opts, "casemax") ? parse(Float64, opts["casemax"]) : Inf,
                  cool, !("--no-vendor" in flags),
                  get(opts, "out", "benchmark-$backend-$(Dates.format(now(), "yyyymmdd-HHMM")).jsonl"),
                  "--list" in flags)
end

const CFG = parse_config(ARGS)

include("harness.jl")
include("routines.jl")

main()

# Runs each test file in its own process with ParallelTestRunner.jl (usage: test/README.md).

using NextLA
using ParallelTestRunner
using Random

const TESTDIR = @__DIR__

# --backends=<names>: the backends every test runs on. --seed=<n>: see SEED below.
# The other options choose the cases inside the tests (TEST_OPTIONS below; test/setup/options.jl).
const NUMBER_OPTIONS = ["m", "n", "k", "ib", "block", "tile", "batch"]
args = parse_args(ARGS; custom=["backends", "seed", "types", "uplo", "side", "trans", "diag", "precisions",
                                NUMBER_OPTIONS..., "threads", "failfast", "no-float64", "gpu-debug", "params"])
const BACKENDS = let flag = args.custom["backends"]
    if flag === nothing                 # not given: every available backend
        ""
    elseif something(flag) === nothing  # given without a value
        error("--backends needs a value, e.g. --backends=CPU or --backends=CPU,CUDA")
    else
        String(something(flag))
    end
end
const WANTED = isempty(BACKENDS) ? String[] : lowercase.(strip.(split(BACKENDS, ',')))
# Backend names accepted by --backends; a misspelt name stops the run once.
const KNOWN_BACKENDS = ["cpu", "cuda", "amdgpu", "oneapi", "metal"]
let unknown = setdiff(WANTED, KNOWN_BACKENDS)
    isempty(unknown) || error("--backends: unknown ", join(unknown, ", "),
                              "; known: CPU, CUDA, AMDGPU, oneAPI, Metal")
end

# The run's random seed (new each run, or --seed=<n>); each test seeds Random from it and its name.
const SEED = let flag = args.custom["seed"]
    if flag === nothing
        rand(Random.RandomDevice(), UInt32)
    elseif something(flag) === nothing
        error("--seed needs a value, e.g. --seed=1234")
    else
        parse(UInt64, String(something(flag)))
    end
end
println("Random seed of this run: ", SEED, " (to repeat: --seed=", SEED, ")")

# --types, --uplo, --side, --trans, --diag, --precisions, the number options and --threads; a value
# that is not accepted stops the run with the accepted ones.
const TYPE_NAMES = Dict(string(T) => T for T in (Float16, Float32, Float64, ComplexF32, ComplexF64))
function _option_list(name)
    flag = args.custom[name]
    flag === nothing && return nothing
    v = something(flag)
    (v === nothing || isempty(strip(v))) && error("--$name needs a value, e.g. ", Dict(
        "types" => "--types=Float32,ComplexF64", "precisions" => "--precisions=Float16,Float32,Float64",
        "uplo" => "--uplo=L", "side" => "--side=R", "trans" => "--trans=N,T", "diag" => "--diag=U",
        "threads" => "--threads=8")[name])
    return String.(strip.(split(String(v), ',')))
end
function _option_types(name, accepted)
    l = _option_list(name)
    l === nothing && return nothing
    bad = filter(x -> !(haskey(TYPE_NAMES, x) && TYPE_NAMES[x] in accepted), l)
    isempty(bad) || error("--$name: unknown ", join(bad, ", "), "; accepted: ", join(sort(string.(collect(accepted))), ", "))
    return Tuple(TYPE_NAMES[x] for x in l)
end
function _option_chars(name, accepted)
    l = _option_list(name)
    l === nothing && return nothing
    bad = filter(x -> !(length(x) == 1 && uppercase(x[1]) in accepted), l)
    isempty(bad) || error("--$name: unknown ", join(bad, ", "), "; accepted: ", join(accepted, ", "))
    return Tuple(unique(uppercase(x[1]) for x in l))
end
function _option_ints(name, least; one = false)
    flag = args.custom[name]
    flag === nothing && return nothing
    v = something(flag)
    l = v === nothing ? String[] : String.(strip.(split(String(v), ',')))
    n = tryparse.(Int, l)
    (isempty(l) || any(isnothing, n) || any(<(least), n) || (one && length(n) != 1)) &&
        error("--$name needs ", one ? "a whole number" : "whole numbers", " of at least $least, e.g. --$name=",
              one ? least * 4 : join((least + 16, least + 100), ","))
    return one ? only(n) : Tuple(unique(n))
end
const LEAST = Dict("m" => 0, "n" => 0, "k" => 0, "ib" => 1, "block" => 1, "tile" => 1, "batch" => 0)
const TEST_OPTIONS = (; types = _option_types("types", values(TYPE_NAMES)),
                        precisions = _option_types("precisions", (Float16, Float32, Float64)),
                        uplo = _option_chars("uplo", ('L', 'U')), side = _option_chars("side", ('L', 'R')),
                        trans = _option_chars("trans", ('N', 'T', 'C')), diag = _option_chars("diag", ('N', 'U')),
                        (Symbol(o) => _option_ints(o, LEAST[o]) for o in NUMBER_OPTIONS)...,
                        threads = _option_ints("threads", 2; one = true))
let given = [string(k, "=", v isa Tuple ? join(v, ",") : v) for (k, v) in pairs(TEST_OPTIONS) if v !== nothing]
    isempty(given) || println("Test options: ", join(given, "; "))
end

# --failfast: each test file stops at its first failing check (Julia's Test, JULIA_TEST_FAILFAST).
# --no-float64: every GPU backend behaves as one without Float64 (NEXTLA_TEST_NO_FLOAT64=1, the Metal check).
# --gpu-debug: print why a GPU backend was skipped (NEXTLA_GPU_DEBUG=1).
for (flag, var, val) in (("failfast", "JULIA_TEST_FAILFAST", "true"), ("no-float64", "NEXTLA_TEST_NO_FLOAT64", "1"),
                         ("gpu-debug", "NEXTLA_GPU_DEBUG", "1"))
    f = args.custom[flag]
    f === nothing && continue
    something(f) === nothing || error("--$flag takes no value")
    ENV[var] = val    # the test processes inherit the environment of this one
end

# Code evaluated at the top level of each test's module, before the test.
const init_code = quote
    using NextLA, Test, LinearAlgebra, Random
    const TEST_BACKENDS_WANTED = $BACKENDS
    const TEST_OPTIONS = $TEST_OPTIONS
end

# One test per file under test/dense and test/mxp, preceded by the setup file of its part.
const SETUP = Dict(
    "dense" => [joinpath(TESTDIR, "setup", "dense.jl")],
    "mxp"   => [joinpath(TESTDIR, "setup", "gpu_backends.jl"), joinpath(TESTDIR, "setup", "mxp.jl")],
)
# Stop when a folder under test/ is not one of the parts above, so it cannot be skipped silently.
for d in readdir(TESTDIR)
    p = joinpath(TESTDIR, d)
    (isdir(p) && d != "setup" && !haskey(SETUP, d)) || continue
    any(f -> endswith(f, ".jl"), (f for (_, _, fs) in walkdir(p) for f in fs)) &&
        error("test/$d has test files but is not a part in SETUP (test/runtests.jl), so they would not run")
end

testsuite = Dict{String, Expr}()
const TEST_FILES = Dict{String, String}()
for (part, setup) in SETUP, (name, body) in find_tests(joinpath(TESTDIR, part))
    TEST_FILES["$part/$name"] = joinpath(TESTDIR, part, name * ".jl")
    testsuite["$part/$name"] = quote
        $((:(include($f)) for f in setup)...)
        Random.seed!(hash($("$part/$name"), $(UInt(SEED))))
        seed_backends!(hash($("$part/$name"), $(UInt(SEED))))   # device RNGs (setup/gpu_backends.jl)
        $body
        report_test_options()   # chosen values the test has no case for (setup/options.jl)
    end
end

# The number options a test declares with test_params(...) at the top of its file, and the values
# its loops have (test_values/test_cases), the types (test_types/backend_types) and the flags (test_flags),
# read from the file's syntax without running it.
function _literal(ex, names = Dict{Symbol, Any}())
    ex isa Union{Number, Char, String} && return ex
    ex isa QuoteNode && return ex.value
    ex isa Symbol && ex in (:nothing, :true, :false) && return eval(ex)
    ex isa Symbol && haskey(TYPE_NAMES, string(ex)) && return TYPE_NAMES[string(ex)]
    ex isa Symbol && haskey(names, ex) && return names[ex]
    Meta.isexpr(ex, :tuple) && return map(x -> _literal(x, names), Tuple(ex.args))
    if Meta.isexpr(ex, :if) && length(ex.args) == 3    # `c ? a : b`: the values of both
        a, b = _literal(ex.args[2], names), _literal(ex.args[3], names)
        a isa Tuple && b isa Tuple && return Tuple(unique((a..., b...)))
    end
    return missing
end
# Names assigned a literal list in the file (`const _LU_SHAPES = (...)`, `sizes = c ? (...) : (...)`).
function _assigned_lists(ex, names = Dict{Symbol, Any}())
    ex isa Expr || return names
    a = Meta.isexpr(ex, :const) ? ex.args[1] : ex
    if Meta.isexpr(a, :(=)) && a.args[1] isa Symbol
        v = _literal(a.args[2], names)
        v isa Tuple && (names[a.args[1]] = v)
    end
    foreach(x -> _assigned_lists(x, names), ex.args)
    return names
end
function test_declaration(file)
    params = Pair{Symbol, String}[]
    seen = Dict{Symbol, Set{Any}}()
    add!(name, v) = v === missing || v === nothing || push!(get!(Set{Any}, seen, name), v)
    lists = Dict{Symbol, Any}()
    _literal(x) = Main._literal(x, lists)
    function walk(ex)
        ex isa Expr || return
        if Meta.isexpr(ex, :call) && !isempty(ex.args)
            f, a = ex.args[1], ex.args[2:end]
            pos = filter(x -> !Meta.isexpr(x, :parameters) && !Meta.isexpr(x, :kw), a)
            if f === :test_params
                for x in a, kv in (Meta.isexpr(x, :parameters) ? x.args : (x,))
                    Meta.isexpr(kv, :kw) && push!(params, kv.args[1] => string(kv.args[2]))
                end
            elseif f === :test_values && length(pos) >= 2
                name, vals = _literal(pos[1]), _literal(pos[2])
                vals isa Tuple && foreach(v -> add!(name, v), vals)
            elseif f === :test_cases && length(pos) >= 2
                names, vals = _literal(pos[1]), _literal(pos[2])
                if names isa Tuple && vals isa Tuple
                    for c in vals, (i, n) in enumerate(names)
                        n === nothing || !(c isa Tuple) || add!(n, c[i])
                    end
                end
            elseif f in (:test_flags,) && length(pos) >= 2
                name, vals = _literal(pos[1]), _literal(pos[2])
                if name isa Symbol && vals isa Tuple
                    foreach(v -> add!(name, v isa Bool ? (v ? 'U' : 'N') : v), vals)
                elseif name isa Tuple && vals isa Tuple
                    for c in vals, (i, n) in enumerate(name)
                        n === nothing || !(c isa Tuple) || add!(n, c[i] isa Bool ? (c[i] ? 'U' : 'N') : c[i])
                    end
                end
            elseif f in (:test_types, :backend_types) && !isempty(pos)
                vals = _literal(pos[end])
                vals isa Tuple && foreach(T -> T isa DataType && add!(:types, T), vals)
                Meta.isexpr(pos[end], :tuple) && any(x -> Meta.isexpr(x, :...) && x.args[1] === :TEST_TYPES, pos[end].args) &&
                    foreach(T -> add!(:types, T), (Float32, Float64, ComplexF32, ComplexF64))
                pos[end] === :TEST_TYPES && foreach(T -> add!(:types, T), (Float32, Float64, ComplexF32, ComplexF64))
            end
        end
        foreach(walk, ex.args)
    end
    code = Meta.parseall(read(file, String); filename = file)
    _assigned_lists(code, lists)
    walk(code)
    return params, seen
end

const SELECTED = let s = copy(testsuite)
    filter_tests!(s, args)
    sort(collect(keys(s)))
end

# --params: print the options each selected test takes, with the values its loops have, and stop.
if args.custom["params"] !== nothing
    something(args.custom["params"]) === nothing || error("--params takes no value; name the tests after it")
    show_vals(vs) = join(sort(collect(vs); by = v -> v isa DataType ? string(v) : v), ", ")
    for t in SELECTED
        params, seen = test_declaration(TEST_FILES[t])
        println(t)
        for (p, meaning) in params
            println("  --", rpad(p, 7), rpad(meaning, 44), haskey(seen, p) ? show_vals(seen[p]) : "")
        end
        group = [p for (p, _) in params if p in (:m, :n, :k)]
        length(group) > 1 && println("  (give ", join(("--$p" for p in group), ", ", " and "), " together)")
        for f in (:types, :uplo, :side, :trans, :diag)
            haskey(seen, f) && println("  --", rpad(f, 7), rpad("", 44), show_vals(seen[f]))
        end
        println()
    end
    exit(0)
end

# The number options: one test at a time, only the options it declares, its sizes all together.
let given = [o for o in NUMBER_OPTIONS if TEST_OPTIONS[Symbol(o)] !== nothing]
    if !isempty(given)
        # A name selects every test that starts with it; with number options the test named exactly runs alone.
        exact = filter(t -> t in args.positionals, SELECTED)
        if length(exact) == 1
            foreach(t -> t == only(exact) || delete!(testsuite, t), collect(keys(testsuite)))
            empty!(SELECTED); push!(SELECTED, only(exact))
        end
        length(SELECTED) == 1 || error("--", join(given, ", --"), " can be given for one test only; ",
            isempty(SELECTED) ? "no test is selected" : "selected $(length(SELECTED)): " * join(first(SELECTED, 5), ", ") *
            (length(SELECTED) > 5 ? ", ..." : ""), " (see the options of a test with --params <test>)")
        t = only(SELECTED)
        params, _ = test_declaration(TEST_FILES[t])
        declared = string.(first.(params))
        bad = setdiff(given, declared)
        isempty(bad) || error("$t has no --", join(bad, ", --"), "; it takes ",
                              isempty(declared) ? "no number options" : "--" * join(declared, ", --"))
        group = intersect(["m", "n", "k"], declared)
        (isempty(intersect(group, given)) || issubset(group, given)) ||
            error("$t needs --", join(group, ", --"), " together; given --", join(intersect(group, given), ", --"))
    end
end

# Cap the number of test processes by the GPU's free memory when CUDA is used.
const GPU_MEMORY_PER_TEST = 2 * 2^30    # context + pool of one test process (estimate)
const HOST_MEMORY_PER_TEST = 2 * 2^30   # ParallelTestRunner's default per process
function cuda_job_cap()
    CUDA = getfield(Main, :CUDA)
    CUDA.functional() || return typemax(Int)
    dev = first(CUDA.devices())
    free = try   # NVML first: it needs no CUDA context in this process
        mig = CUDA.uuid(dev) != CUDA.parent_uuid(dev)
        Int(CUDA.NVML.memory_info(CUDA.NVML.Device(CUDA.uuid(dev); mig)).free)
    catch   # no NVML, or no memory report (some integrated GPUs)
        CUDA.device!(() -> Int(CUDA.free_memory()), dev)
    end
    integrated = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_INTEGRATED) == 1
    budget, per_test = integrated ? (min(free, Int(Sys.free_memory())), GPU_MEMORY_PER_TEST + HOST_MEMORY_PER_TEST) :
                                    (free, GPU_MEMORY_PER_TEST)
    jobs = max(1, budget ÷ per_test)
    @info "Test processes capped by GPU memory" device = CUDA.name(dev) integrated free = Base.format_bytes(free) jobs
    return jobs
end
const MAX_DEFAULT_JOBS = if (isempty(WANTED) || "cuda" in WANTED) && Base.find_package("CUDA") !== nothing
    try
        @eval Main using CUDA
        Base.invokelatest(cuda_job_cap)
    catch err
        @warn "Could not read free GPU memory; using ParallelTestRunner's default number of jobs" err
        typemax(Int)
    end
else
    typemax(Int)
end

# The backends the tests will run on, printed once (a GPU that fails to load would otherwise go unnoticed).
const BACKENDS_TESTED = let m = Module(:BackendsTested)
    Core.eval(m, :(const TEST_BACKENDS_WANTED = $BACKENDS))
    Base.include(m, joinpath(TESTDIR, "setup", "gpu_backends.jl"))
    first.(Base.invokelatest(() -> m.available_backends()))
end
println("Backends tested: ", join(BACKENDS_TESTED, ", "))

# Keep test times and last failures separately for each --backends choice (and each set of options).
const HISTORY_KEY = let parts = String[]
    isempty(WANTED) || push!(parts, join(sort(WANTED), ","))
    for (k, v) in pairs(TEST_OPTIONS)
        v === nothing || push!(parts, string(k, "=", v isa Tuple ? join(v, ",") : v))
    end
    isempty(parts) ? nothing : join(parts, ";")
end

runtests(NextLA, args; testsuite, init_code, max_default_jobs = MAX_DEFAULT_JOBS, history_key = HISTORY_KEY)

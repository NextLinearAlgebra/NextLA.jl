using CUDA, LinearAlgebra, SparseArrays, Statistics, TOML

include("common.jl")
include("matrix_io.jl")
include("accuracy.jl")
include("solver.jl")
include(joinpath(@__DIR__, "..", "..", "src", "cholesky_tree_subdiv_sparse.jl"))
using .RecursiveSparseCholesky
include(joinpath(@__DIR__, "..", "cholesky_tree_subdiv_sparse_cuda.jl"))

const COLUMNS = split("matrix,n,input_nnz,matrix_sha256,ordering,ordering_study_s,apply_permutation_s,device,status,detail,method,tile_width,empty_tile_fraction,setup_s,setup_repetition_s,median_s,repetition_s,potrf,trsm,gemm,syrk,factor_residual,forward_error,solve_residual,backward_error", ',')
const BASELINES = split(get(ENV, "BENCH_BASELINES", ""), ','; keepempty=false)
const BASELINES_ONLY = get(ENV, "BENCH_BASELINES_ONLY", "0") == "1"
const STILES_CORES = parse(Int, get(ENV, "STILES_CORES", "1"))
if "stiles" in BASELINES
    import sTiles
end

function accuracy(A, work, inputs)
    factor = tril!(work)
    omega = CuArray(inputs.omega)
    action = Array(factor * (transpose(factor) * omega))
    solution = CuArray(inputs.rhs)
    CUDA.CUBLAS.trsm!('L', 'L', 'N', 'N', 1.0, factor, solution)
    CUDA.CUBLAS.trsm!('L', 'L', 'T', 'N', 1.0, factor, solution)
    metrics = solution_metrics(A, Array(solution), inputs)
    metrics["factor_residual"] = probe_error(action, inputs)
    for key in ("factor_residual", "solve_residual", "backward_error")
        value = metrics[key]
        isfinite(value) && value <= 1e-8 || error("$key = $value")
    end
    isfinite(metrics["forward_error"]) || error("Nonfinite forward error")
    return metrics
end

function benchmark(A, clean, work, operation, inputs, repeats)
    reset!() = (copyto!(work, clean); CUDA.synchronize())
    reset!()
    operation()
    CUDA.synchronize()
    times = Float64[]
    counts = nothing
    for _ in 1:repeats
        reset!()
        elapsed = @elapsed begin
            counts = operation()
            CUDA.synchronize()
        end
        push!(times, elapsed)
    end
    metrics = accuracy(A, work, inputs)
    metrics["median_s"] = median(times)
    metrics["repetition_s"] = join(times, ';')
    if counts !== nothing
        for (key, value) in pairs(counts)
            metrics[string(key)] = value
        end
    end
    return metrics
end

function record_method(A, clean, work, inputs, repeats, output, base, method,
                       operation; tile_width="", plan_seconds=Float64[], empty_fraction="")
    row = merge(base, Dict{String,Any}("method" => method, "tile_width" => tile_width,
        "setup_s" => isempty(plan_seconds) ? 0.0 : median(plan_seconds),
        "setup_repetition_s" => join(plan_seconds, ';'), "empty_tile_fraction" => empty_fraction))
    try
        merge!(row, benchmark(A, clean, work, operation, inputs, repeats))
        row["status"] = "OK"
    catch err
        err isa InterruptException && rethrow()
        row["status"] = "FAILED"
        row["detail"] = sprint(showerror, err)
    end
    CatalogSweep.append_row(output, row; columns=COLUMNS)
    println(base["matrix"], "/", base["ordering"], " ", method, " ", tile_width, " ", row["status"],
            " median_s=", get(row, "median_s", ""), " ", get(row, "detail", ""))
    flush(stdout)
    return get(row, "median_s", NaN)
end

function record_stiles(A, inputs, base, output, repeats)
    row = merge(base, Dict{String,Any}("method" => "stiles_cpu",
        "device" => "CPU $(Sys.CPU_NAME), $STILES_CORES cores"))
    try
        analysis = Float64[]
        factor = Float64[]
        for repeat in 0:repeats
            F = nothing
            try
                setup = @elapsed F = sTiles.analyze(A; cores=STILES_CORES, inverse=false)
                numeric = @elapsed sTiles.factorize!(F)
                if repeat > 0
                    push!(analysis, setup)
                    push!(factor, numeric)
                end
                if repeat == repeats
                    solution = hcat((F \ inputs.rhs[:, j] for j in axes(inputs.rhs, 2))...)
                    merge!(row, solution_metrics(A, solution, inputs))
                    row["solve_residual"] <= 1e-8 && isfinite(row["forward_error"]) ||
                        error("sTiles solve failed the accuracy check")
                end
            finally
                F === nothing || close(F)
            end
        end
        row["status"] = "OK"
        row["setup_s"], row["setup_repetition_s"] = median(analysis), join(analysis, ';')
        row["median_s"], row["repetition_s"] = median(factor), join(factor, ';')
    catch err
        err isa InterruptException && rethrow()
        row["status"], row["detail"] = "FAILED", sprint(showerror, err)
    end
    CatalogSweep.append_row(output, row; columns=COLUMNS)
    println(base["matrix"], "/", base["ordering"], " stiles_cpu ", row["status"],
            " median_s=", get(row, "median_s", ""), " ", get(row, "detail", ""))
    flush(stdout)
    return row["status"] == "OK"
end

function benchmark_matrix(A, inputs, base, output, widths, repeats)
    completed = "stiles" in BASELINES && record_stiles(A, inputs, base, output, repeats)
    if !BASELINES_ONLY || "cusolver" in BASELINES
        clean = prepare_factor(A)
        work = similar(clean)
    end
    if "cusolver" in BASELINES
        seconds = record_method(A, clean, work, inputs, repeats, output, base, "cusolver_f64",
            () -> (CUDA.CUSOLVER.potrf!('L', work); nothing))
        completed |= isfinite(seconds)
    end
    BASELINES_ONLY && return completed
    existing = record_method(A, clean, work, inputs, repeats, output, base, "existing",
        () -> (CatalogSolver.potrf_recursive!(work, 4096); nothing))
    for width in widths
        plan = analyze_sparse_cholesky(A; tile_width=width)
        setup = [@elapsed(analyze_sparse_cholesky(A; tile_width=width)) for _ in 1:repeats]
        tiles = length(plan.ranges)
        empty = 1 - count(plan.active) / (tiles * (tiles + 1) / 2)
        all_tiles = record_method(A, clean, work, inputs, repeats, output, base, "tiled_all",
            () -> factor_work!(work, plan, false).kernels; tile_width=width, empty_fraction=empty)
        skip = record_method(A, clean, work, inputs, repeats, output, base, "tiled_skip",
            () -> factor_work!(work, plan, true).kernels; tile_width=width,
            plan_seconds=setup, empty_fraction=empty)
        completed |= all(isfinite, (existing, all_tiles, skip))
        println(base["matrix"], "/", base["ordering"], " tile=", width, " empty=", round(100 * empty; digits=1),
            "% | speedup from skipping=", round(all_tiles / skip; digits=2),
            "x | factor-only vs existing=", round(existing / skip; digits=2),
            "x | vs existing incl. setup=", round(existing / (skip + median(setup)); digits=2), "x")
        flush(stdout)
    end
    return completed
end

function benchmark_orders(A, input_path, base, output, widths, repeats, orders, plan_dir)
    inputs = accuracy_inputs(A, Dict("seed" => 42, "probes" => 4, "nrhs" => 2))
    name = base["matrix"]
    completed = false
    for order in orders
        row = merge(base, Dict{String,Any}("ordering" => order))
        try
            if order == "natural"
                row["ordering_study_s"] = 0.0
                row["apply_permutation_s"] = 0.0
                completed |= benchmark_matrix(A, inputs, row, output, widths, repeats)
                continue
            end
            path = joinpath(plan_dir, "cases", name, order, "plan.toml")
            if !isfile(path) && get(ENV, "BENCH_BUILD_PLANS", "0") == "1"
                ordering_dir = joinpath(CatalogSweep.ROOT, "test", "ordering")
                generator = joinpath(ordering_dir, "symbolic_case.jl")
                command = `$(Base.julia_cmd()) --startup-file=no --project=$ordering_dir $generator $name $(size(A, 1)) $input_path $order $(dirname(path))`
                run(addenv(command, "ORDERING_PLAN_ONLY" => "1"))
            end
            if !isfile(path)
                row["status"], row["detail"] = "MISSING_PLAN", path
                CatalogSweep.append_row(output, row; columns=COLUMNS)
                println(name, "/", order, " MISSING_PLAN ", path)
                continue
            end
            plan = TOML.parsefile(path)
            plan["matrix"] == name && plan["ordering"] == order || error("Permutation metadata mismatch")
            plan["matrix_sha256"] == base["matrix_sha256"] || error("Permutation input hash mismatch")
            p = Int.(plan["permutation"])
            length(p) == size(A, 1) && isperm(p) || error("Invalid permutation")
            row["ordering_study_s"] = get(plan, "ordering_seconds", "")
            row["apply_permutation_s"] = @elapsed reordered = A[p, p]
            reordered_inputs = (omega=inputs.omega[p, :], aomega=inputs.aomega[p, :],
                truth=inputs.truth[p, :], rhs=inputs.rhs[p, :], anorm=inputs.anorm)
            completed |= benchmark_matrix(reordered, reordered_inputs, row, output, widths, repeats)
        catch err
            err isa InterruptException && rethrow()
            row["status"], row["detail"] = "FAILED", sprint(showerror, err)
            CatalogSweep.append_row(output, row; columns=COLUMNS)
            println(name, "/", order, " FAILED ", row["detail"])
        finally
            GC.gc(true)
            CUDA.reclaim()
        end
    end
    return completed
end

function main()
    output = abspath(get(ENV, "BENCH_CSV", "gpu-real-cholesky.csv"))
    ispath(output) && error("Choose a new BENCH_CSV path to keep results from separate runs distinct")
    widths = parse.(Int, split(get(ENV, "BENCH_TILE_WIDTHS", "512,1024"), ','))
    repeats = parse(Int, get(ENV, "BENCH_REPEATS", "3"))
    max_n = parse(Int, get(ENV, "BENCH_MAX_N", "20000"))
    all(>(0), (widths..., repeats, max_n)) || error("Expected positive benchmark settings")
    all(method -> method in ("cusolver", "stiles"), BASELINES) ||
        error("BENCH_BASELINES accepts cusolver and stiles")
    BASELINES_ONLY && isempty(BASELINES) && error("BENCH_BASELINES_ONLY requires BENCH_BASELINES")
    if "stiles" in BASELINES
        STILES_CORES > 0 || error("STILES_CORES must be positive")
        BLAS.set_num_threads(1)
    end
    catalog = vcat(CatalogSweep.read_csv(joinpath(@__DIR__, "matrices.csv")),
                   CatalogSweep.read_csv(joinpath(@__DIR__, "legacy-matrices.csv")))
    selected = split(get(ENV, "REAL_MATRICES", "bodyy5,inla_graph_8rtKSK,inla_graph_sem_n2000,bcsstk15,nd3k,inla_graph_animal1"), ',')
    orders = unique(strip.(split(get(ENV, "BENCH_ORDERS", "natural"), ',')))
    all(order -> order in ("natural", "amd", "scotch", "stiles", "rcm"), orders) ||
        error("Unsupported BENCH_ORDERS entry")
    plan_dir = abspath(expanduser(get(ENV, "BENCH_PLAN_DIR", ".")))
    entries = selected == ["all"] ? catalog :
        [only(filter(row -> row["name"] == name, catalog)) for name in selected]
    scratch = joinpath(homedir(), "orcd", "scratch")
    dirs = unique(expanduser.([get(ENV, "MATRIX_DIR", joinpath(scratch, "nextla-matrices")),
        get(ENV, "LEGACY_MATRIX_DIR", joinpath(scratch, "nextla-legacy-matrices")),
        joinpath(homedir(), "NextLA.jl"), CatalogSweep.ROOT]))
    device = CUDA.name(CUDA.device())
    println("GPU $device | Julia $VERSION | Slurm ", get(ENV, "SLURM_JOB_ID", "none"),
            " | Synchronized factor timings exclude reset and transfers")
    completed = false
    for entry in entries
        name, n = entry["name"], parse(Int, entry["n"])
        base = Dict{String,Any}("matrix" => name, "n" => n, "device" => device)
        paths = [joinpath(dir, name * ".mtx") for dir in dirs]
        index = findfirst(isfile, paths)
        try
            if n > max_n || index === nothing
                base["status"] = n > max_n ? "SIZE_LIMIT" : "MISSING"
                base["detail"] = n > max_n ? "BENCH_MAX_N=$max_n" : join(paths, " | ")
                println(name, " ", base["status"], " ", base["detail"])
                CatalogSweep.append_row(output, base; columns=COLUMNS)
                continue
            end
            println("Loading ", paths[index])
            A = load_input(paths[index], n)
            base["input_nnz"] = nnz(A)
            base["matrix_sha256"] = CatalogSweep.file_hash(paths[index])
            completed |= benchmark_orders(A, paths[index], base, output, widths, repeats, orders, plan_dir)
        catch err
            err isa InterruptException && rethrow()
            base["status"] = "FAILED"
            base["detail"] = sprint(showerror, err)
            CatalogSweep.append_row(output, base; columns=COLUMNS)
            println(name, " FAILED ", base["detail"])
        finally
            GC.gc(true)
            CUDA.reclaim()
        end
    end
    println("Results saved to ", output)
    completed || error("No requested comparison completed. See the CSV for case statuses.")
end

main()

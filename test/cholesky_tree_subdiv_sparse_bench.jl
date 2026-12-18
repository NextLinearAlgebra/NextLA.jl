using LinearAlgebra, SparseArrays, Random, Statistics, Printf

include("cholesky_tree_subdiv_sparse_tests.jl")

const BENCH_BACKEND = get(ENV, "BENCH_BACKEND", "cpu")
prepare_factor(A) = A
run_factor(A, plan, skip_empty) = cholesky_recursive_sparse(A, plan; skip_empty)
host_factor(L) = L

if BENCH_BACKEND == "gpu"
    include("cholesky_tree_subdiv_sparse_cuda.jl")
elseif BENCH_BACKEND != "cpu"
    error("BENCH_BACKEND must be cpu or gpu")
end

function shifted_grid(side)
    T = spdiagm(-1 => fill(-1.0, side-1), 0 => fill(2.5, side),
                1 => fill(-1.0, side-1))
    I_side = spdiagm(0 => ones(side))
    kron(T, I_side) + kron(I_side, T)
end

function measure_factor(A, plan, skip_empty, probes, truth, rhs)
    GC.gc()
    work = prepare_factor(A)
    measurement = @timed run_factor(work, plan, skip_empty)
    L = host_factor(measurement.value.L)
    action_error = norm(L * (L' * probes) - A * probes) / norm(A * probes)
    x = L' \ (L \ rhs)
    solve_residual = norm(A * x - rhs) / norm(rhs)
    solve_error = norm(x - truth) / norm(truth)
    (; seconds=measurement.time, allocated_bytes=measurement.bytes,
       kernels=measurement.value.kernels, action_error, solve_residual, solve_error)
end

function benchmark_case(io, name, A, widths, repeats)
    n = size(A, 1)
    rng = MersenneTwister(42)
    probes = randn(rng, n, 4)
    truth = randn(rng, n)
    rhs = A * truth
    for width in widths
        plan = analyze_sparse_cholesky(A; tile_width=width)
        setup_samples = [@timed(analyze_sparse_cholesky(A; tile_width=width)) for _ in 1:repeats]
        setup_seconds = median([sample.time for sample in setup_samples])
        active = count(plan.active)
        tiles = length(plan.ranges)
        empty_fraction = 1 - active / (tiles * (tiles + 1) / 2)
        for skip in (false, true)
            measure_factor(A, plan, skip, probes, truth, rhs)
        end
        samples = Dict(false => [], true => [])
        for repeat in 1:repeats
            order = isodd(repeat) ? (false, true) : (true, false)
            for skip in order
                sample = measure_factor(A, plan, skip, probes, truth, rhs)
                push!(samples[skip], sample)
                @assert max(sample.action_error, sample.solve_residual, sample.solve_error) < 1e-10 "Accuracy check failed for $name / $width / skip=$skip"
            end
        end
        baseline = median([sample.seconds for sample in samples[false]])
        skipped = median([sample.seconds for sample in samples[true]])
        @printf("%-16s n=%5d tile=%4d  empty=%5.1f%%  setup=%.4fs  all=%.4fs  skip=%.4fs  factor speedup=%.2fx  incl. setup=%.2fx\n",
                name, n, width, 100 * empty_fraction, setup_seconds, baseline,
                skipped, baseline / skipped, baseline / (skipped + setup_seconds))
        for skip in (false, true), (repeat, sample) in enumerate(samples[skip])
            setup = setup_samples[repeat]
            row = (name, n, nnz(A), width, active, empty_fraction, setup.time,
                   setup.bytes, skip, repeat, sample.seconds, sample.allocated_bytes,
                   values(sample.kernels)..., sample.action_error,
                   sample.solve_residual, sample.solve_error)
            println(io, join(row, ','))
        end
        flush(io)
        flush(stdout)
    end
end

function main()
    threads = parse(Int, get(ENV, "BENCH_BLAS_THREADS", "1"))
    repeats = parse(Int, get(ENV, "BENCH_REPEATS", "5"))
    widths = parse.(Int, split(get(ENV, "BENCH_TILE_WIDTHS", "64,128,256,512"), ','))
    sides = parse.(Int, split(get(ENV, "BENCH_GRID_SIDES", "32,64"), ','))
    all(>(0), (threads, repeats, widths..., sides...)) ||
        throw(ArgumentError("Benchmark threads, repeats, tile widths, and grid sides must be positive"))
    BLAS.set_num_threads(threads)
    println("Backend: $BENCH_BACKEND | Julia $VERSION | ", Sys.CPU_NAME, " | BLAS threads: ", BLAS.get_num_threads(),
            " | ", BLAS.get_config(), " | Slurm job: ", get(ENV, "SLURM_JOB_ID", "none"))
    output = get(ENV, "BENCH_CSV", "sparse-cholesky-bench.csv")
    open(output, "w") do io
        println(io, "matrix,n,input_nnz,tile_width,active_tiles,empty_tile_fraction,setup_s,setup_bytes,skip_empty,repeat,factor_s,allocated_bytes,potrf,trsm,gemm,syrk,action_error,solve_residual,solve_error")
        for side in sides
            A = shifted_grid(side)
            benchmark_case(io, "grid_$side", A, widths, repeats)
            p = randperm(MersenneTwister(42), size(A, 1))
            benchmark_case(io, "shuffled_$side", A[p, p], widths, repeats)
        end
        benchmark_case(io, "banded", sparse_spd(maximum(sides)^2), widths, repeats)
    end
    println("Raw measurements saved to ", abspath(output))
end

main()

# Compare quick-bench runs of NextLA SYMM against a base run.
#
#   julia bench/symm_compare.jl bench/results/quick/NN_base bench/results/quick/MM_change [...]
#
# For each case (side, n, k) the score is NextLA SYMM_KERNEL! GFLOP/s divided by
# cuBLAS GEMM GFLOP/s from the same run, which cancels most of the difference
# between GPU nodes and clocks. Prints each run's score per case, its ratio to
# the base, and the geometric mean of those ratios; flags failed error checks.

function load(dir)
    lines = readlines(joinpath(dir, "data.csv"))
    hdr = split(lines[1], ',')
    col(name) = findfirst(==(name), hdr)
    nextla, gemm, err = Dict{Tuple{String,Int,Int},Float64}(), Dict{Tuple{String,Int,Int},Float64}(),
                        Dict{Tuple{String,Int,Int},Float64}()
    for l in lines[2:end]
        isempty(l) && continue
        r = split(l, ',')
        key = (String(r[col("side")]), parse(Int, r[col("n")]), parse(Int, r[col("k")]))
        g = parse(Float64, r[col("gflops")])
        if r[col("routine")] == "NextLA SYMM_KERNEL!"
            nextla[key] = g
            err[key] = parse(Float64, r[col("rel_err")])
        elseif r[col("routine")] == "cuBLAS GEMM"
            gemm[key] = g
        end
    end
    return Dict(k => (nextla[k] / gemm[k], nextla[k], err[k]) for k in keys(nextla) if haskey(gemm, k))
end

dirs = ARGS
base = load(dirs[1])
keys_ = sort!(collect(keys(base)); by = k -> (k[3] == k[2], k[1], k[2]))
shape(k) = k[3] == k[2] ? "square" : "k=$(k[3])"
name(d) = basename(rstrip(d, '/'))

print(rpad("case", 18), rpad(name(dirs[1]), 22))
foreach(d -> print(rpad(name(d), 28)), dirs[2:end]); println()
runs = [load(d) for d in dirs[2:end]]
logs = [Float64[] for _ in runs]
for k in keys_
    print(rpad("$(k[1]) n=$(k[2]) $(shape(k))", 18), rpad("$(round(Int, 100base[k][1]))% of GEMM", 22))
    for (ri, run) in enumerate(runs)
        if haskey(run, k)
            s, g, e = run[k]
            ratio = s / base[k][1]
            push!(logs[ri], log(ratio))
            flag = e < sqrt(eps(Float32)) ? "" : " WRONG"
            print(rpad("$(round(Int, 100s))%  x$(round(ratio; digits = 2))$flag", 28))
        else
            print(rpad("–", 28))
        end
    end
    println()
end
print(rpad("geomean", 40))
for l in logs
    print(rpad(isempty(l) ? "–" : "x$(round(exp(sum(l) / length(l)); digits = 3))  min x$(round(exp(minimum(l)); digits = 2))", 28))
end
println()

# Figure of SYMM tuning progress: NextLA SYMM_KERNEL! as a share of cuBLAS GEMM
# of the same run (higher is better, 100% = GEMM's speed), one bar per quick-bench
# run for each case, rectangle and square B in two panels. Writes an SVG; no
# packages. Bars carry a hover tooltip; the last run's bars are labelled.
#
#   julia bench/symm_progress_plot.jl out.svg "label=bench/results/quick/NN_x" ... [--gpu "NVIDIA L40S"]
#
# Runs are drawn in the order given, light to dark (an ordinal blue ramp).

args = copy(ARGS)
gpu = "NVIDIA"
if (g = findfirst(==("--gpu"), args)) !== nothing
    gpu = args[g + 1]
    deleteat!(args, g:(g + 1))
end
out = args[1]
runs = [(String(first(split(a, '=', limit = 2))), String(last(split(a, '=', limit = 2)))) for a in args[2:end]]
length(runs) <= 4 || error("at most 4 runs: the ramp has 4 steps")

function load(dir)
    lines = readlines(joinpath(dir, "data.csv"))
    hdr = split(lines[1], ',')
    col(name) = findfirst(==(name), hdr)
    nextla, gemm = Dict{Tuple{String,Int,Int},Float64}(), Dict{Tuple{String,Int,Int},Float64}()
    for l in lines[2:end]
        isempty(l) && continue
        r = split(l, ',')
        key = (String(r[col("side")]), parse(Int, r[col("n")]), parse(Int, r[col("k")]))
        g = parse(Float64, r[col("gflops")])
        r[col("routine")] == "NextLA SYMM_KERNEL!" && (nextla[key] = g)
        r[col("routine")] == "cuBLAS GEMM" && (gemm[key] = g)
    end
    return Dict(k => (100 * nextla[k] / gemm[k], nextla[k], gemm[k]) for k in keys(nextla) if haskey(gemm, k))
end
data = [load(d) for (_, d) in runs]

# Ordinal blue ramp of the reference palette (steps 250, 400, 550, 700): the
# lightest clears 2:1 on white.
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"][(5 - length(runs)):4]
INK, INK2, GRID, SURF = "#191919", "#666666", "#e3e3e3", "#ffffff"

allkeys = union((keys(d) for d in data)...)
sizes = sort!(unique(k[2] for k in allkeys))
sides = sort!(unique(k[1] for k in allkeys))
panels = [("rectangle B (n×256 / 256×n)", k -> k[3] != k[2]), ("square B (n×n)", k -> k[3] == k[2])]
kof(side, n, square) = square ? (side, n, n) : (side, n, only(unique(k[3] for k in allkeys if k[3] != k[2])))

W_PANEL, H_PLOT, TOP, LEFT, BOTTOM = 560, 300, 96, 64, 92
W = LEFT + 2 * W_PANEL + 24
H = TOP + H_PLOT + BOTTOM
io = IOBuffer()
p(s...) = println(io, s...)
esc(s) = replace(s, "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")
txt(x, y, s; size = 12, anchor = "middle", weight = "normal", fill = INK) =
    p("""<text x="$x" y="$y" font-size="$size" text-anchor="$anchor" font-weight="$weight" fill="$fill">$(esc(s))</text>""")

p("""<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$H" viewBox="0 0 $W $H" font-family="Helvetica, Arial, sans-serif">""")
p("""<rect width="100%" height="100%" fill="$SURF"/>""")
txt(LEFT, 28, "NextLA SYMM as a share of cuBLAS GEMM speed, FP32, $gpu"; size = 18, weight = "bold", anchor = "start")
txt(LEFT, 48, "Higher is better; 100% = cuBLAS GEMM (full precision, no TF32) in the same run"; size = 13, fill = INK2, anchor = "start")

# Legend, one row under the title
lx = LEFT
for (ri, (label, _)) in enumerate(runs)
    p("""<rect x="$lx" y="62" width="12" height="12" rx="2" fill="$(RAMP[ri])"/>""")
    txt(lx + 18, 72, label; anchor = "start", fill = INK)
    global lx += 30 + 7 * length(label)
end

ymax = 110
ypos(v) = TOP + H_PLOT - H_PLOT * min(v, ymax) / ymax
groups = [(s, n) for s in sides for n in sizes]
for (pi, (ptitle, _)) in enumerate(panels)
    x0 = LEFT + (pi - 1) * W_PANEL
    px0, px1 = x0 + 8, x0 + W_PANEL - 16
    txt((px0 + px1) / 2, TOP - 6, ptitle; size = 13, weight = "bold")
    for t in 0:20:100
        p("""<line x1="$px0" y1="$(ypos(t))" x2="$px1" y2="$(ypos(t))" stroke="$GRID" stroke-width="1"/>""")
        pi == 1 && txt(px0 - 8, ypos(t) + 4, "$t%"; size = 11, anchor = "end", fill = INK2)
    end
    slot = (px1 - px0) / length(groups)
    nb = length(runs)
    bw = min(14, (0.78slot - 2 * (nb - 1)) / nb)
    for (gi, (side, n)) in enumerate(groups)
        cx = px0 + (gi - 0.5) * slot
        key = kof(side, n, pi == 2)
        for ri in 1:nb
            haskey(data[ri], key) || continue
            v, gnl, ggm = data[ri][key]
            x = cx - (nb * bw + 2 * (nb - 1)) / 2 + (ri - 1) * (bw + 2)
            y, yb = ypos(v), ypos(0)
            r = min(4, bw / 2, yb - y)
            # bar rounded at its data end only, anchored to the baseline
            p("""<path d="M$x,$yb V$(y + r) Q$x,$y $(x + r),$y H$(x + bw - r) Q$(x + bw),$y $(x + bw),$(y + r) V$yb Z" fill="$(RAMP[ri])"><title>$(runs[ri][1]) — side $side, n=$n: $(round(Int, v))% of cuBLAS GEMM ($(round(Int, gnl)) vs $(round(Int, ggm)) GFLOP/s)</title></path>""")
            ri == nb && txt(x + bw / 2, y - 4, "$(round(Int, v))"; size = 10, fill = INK)
        end
        txt(cx, ypos(0) + 16, n >= 1024 ? "$(n ÷ 1024)k" : string(n); size = 11, fill = INK)
        n == sizes[1] && txt(px0 + (gi - 1 + length(sizes) / 2) * slot, ypos(0) + 34, "side $side"; size = 11, fill = INK2)
    end
    # side separator
    xs = px0 + length(sizes) * slot
    p("""<line x1="$xs" y1="$(ypos(0) + 4)" x2="$xs" y2="$(ypos(0) + 38)" stroke="$GRID" stroke-width="1"/>""")
    # baseline and the 100% reference
    p("""<line x1="$px0" y1="$(ypos(0))" x2="$px1" y2="$(ypos(0))" stroke="$INK2" stroke-width="1"/>""")
    p("""<line x1="$px0" y1="$(ypos(100))" x2="$px1" y2="$(ypos(100))" stroke="$INK" stroke-width="1.5" stroke-dasharray="6,4"/>""")
    pi == 2 && txt(px1, ypos(100) - 5, "cuBLAS GEMM"; size = 11, anchor = "end", fill = INK)
end
txt(LEFT + W_PANEL, H - 22, "matrix size n (A is n×n); value labels: last run"; size = 12, fill = INK2)
p("</svg>")
write(out, take!(io))
println("Saved ", out)

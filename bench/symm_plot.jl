# Figure from a symm_bench.jl or gemm_bench.jl CSV: runtime ratio baseline / NextLA
# (×100%), one panel per (side, shape of B). Higher is better for Julia. Writes an
# SVG; no packages. The CSV's NextLA routine says which benchmark it came from.
#
#   julia bench/symm_plot.jl bench/results/symm_<time>.csv [out.svg] [gpu label]
#
#   PLOT_TYPE      element type to plot: Float16, Float32 or Float64   (Float32)
#   PLOT_VALUES    1: print each bar's value on it   (off: hover for it)
#   PLOT_BASELINE  routine to divide by   (cuBLAS SYMM if the CSV has it for PLOT_TYPE,
#                  else cuBLAS GEMM f32acc, as for Float16, else cuBLAS GEMM)
#
# Shapes: rectangle is the k = 256 run, square the k = n run (BENCH_BCOLS=256,n).

const CSVFILE = ARGS[1]
const OUT     = length(ARGS) >= 2 ? ARGS[2] : replace(CSVFILE, r"\.csv$" => ".svg")
const GPU     = length(ARGS) >= 3 ? ARGS[3] : "NVIDIA"
const TYPE    = get(ENV, "PLOT_TYPE", "Float32")
const RECT_K  = parse(Int, get(ENV, "PLOT_RECT_K", "256"))
const GREEN   = "#76b900"
const VALUES  = get(ENV, "PLOT_VALUES", "") == "1"    # a number on each bar

lines = readlines(CSVFILE)
hdr = split(lines[1], ',')
col(name) = findfirst(==(name), hdr)
rows = [split(l, ',') for l in lines[2:end] if !isempty(l)]
routines = Set(r[col("routine")] for r in rows if r[col("type")] == TYPE)
const BASE = get(ENV, "PLOT_BASELINE") do
    "cuBLAS SYMM" in routines ? "cuBLAS SYMM" :
    "cuBLAS GEMM f32acc" in routines ? "cuBLAS GEMM f32acc" : "cuBLAS GEMM"
end
BASE in routines || error("no $BASE rows for $TYPE in $CSVFILE")
const NEXTLA = "NextLA GEMM_ADD!" in routines ? "NextLA GEMM_ADD!" : "NextLA SYMM_KERNEL!"
const OP     = NEXTLA == "NextLA GEMM_ADD!" ? "GEMM" : "SYMM"
BASELABEL = Dict("cuBLAS SYMM" => "cuBLAS", "cuBLAS GEMM f32acc" => "cuBLAS GEMM (FP32 accum.)",
                 "cuBLAS GEMM" => "cuBLAS GEMM")
TYPELABEL = Dict("Float16" => "FP16", "Float32" => "FP32", "Float64" => "FP64")

# (side, shape, n) => (baseline min s, NextLA min s, NextLA rel err)
data = Dict{Tuple{String,Symbol,Int},Vector{Float64}}()
for r in rows
    r[col("type")] == TYPE || continue
    n, k = parse(Int, r[col("n")]), parse(Int, r[col("k")])
    # n = RECT_K is both shapes at once
    shapes = filter(s -> s !== nothing, [k == n ? :square : nothing, k == RECT_K ? :rect : nothing])
    t = parse(Float64, r[col("min_s")])
    for shape in shapes
        v = get!(data, (r[col("side")], shape, n), [NaN, NaN, NaN])
        if r[col("routine")] == BASE
            v[1] = t
        elseif r[col("routine")] == NEXTLA
            v[2] = t
            v[3] = parse(Float64, r[col("rel_err")])
        end
    end
end
isempty(data) && error("no $TYPE rows with k = n or k = $RECT_K in $CSVFILE")

sizes = sort!(unique(key[3] for key in keys(data)))
sides = sort!(unique(key[1] for key in keys(data)))
label(n) = n >= 16384 ? "$(n ÷ 1024)k" : string(n)
tol = sqrt(eps(getfield(Base, Symbol(TYPE))))
# only the shapes this CSV has
shapes = [sh for sh in (:rect, :square) if any(key -> key[2] == sh, keys(data))]

# Layout
W_ROWLBL, W_PANEL, H_PANEL, H_TOP, H_COLHDR, H_LEG = 150, 520, 260, 80, 50, 60
W = W_ROWLBL + length(shapes) * W_PANEL
H = H_TOP + H_COLHDR + length(sides) * H_PANEL + H_LEG
io = IOBuffer()
p(s...) = println(io, s...)
esc(s) = replace(s, "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")
txt(x, y, s; size=14, anchor="middle", weight="normal", style="normal", fill="#222") =
    p("""<text x="$x" y="$y" font-size="$size" text-anchor="$anchor" font-weight="$weight" font-style="$style" fill="$fill">$(esc(s))</text>""")
line(x1, y1, x2, y2; stroke="#999", dash="", w=1) =
    p("""<line x1="$x1" y1="$y1" x2="$x2" y2="$y2" stroke="$stroke" stroke-width="$w"$(isempty(dash) ? "" : " stroke-dasharray=\"$dash\"")/>""")

p("""<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$H" viewBox="0 0 $W $H" font-family="Helvetica, Arial, sans-serif">""")
p("""<rect width="100%" height="100%" fill="white"/>""")
txt(W / 2, 32, "Runtime Ratio: $(get(BASELABEL, BASE, BASE)) vs. Julia $OP Implementation ($(get(TYPELABEL, TYPE, TYPE)))";
    size=20, weight="bold")
txt(W / 2, 56, "(Higher Values Indicate Better Julia Performance)"; size=15, style="italic")

y0 = H_TOP
for (ci, sh) in enumerate(shapes)
    # B ∈ ℝ^(n×k) (shape), as in the TRSM/TRMM figure
    sup, word = sh === :rect ? ("n×$RECT_K", "rectangle") : ("n×n", "square")
    p("""<text x="$(W_ROWLBL + (ci - 0.5) * W_PANEL)" y="$(y0 + 30)" font-size="17" text-anchor="middle" fill="#444"><tspan font-style="italic" font-family="Times New Roman, serif">B</tspan> ∈ ℝ<tspan dy="-8" font-size="12" font-style="italic" font-family="Times New Roman, serif">$sup</tspan><tspan dy="8" font-size="12"> ($word)</tspan></text>""")
    sh === :rect && OP == "SYMM" && txt(W_ROWLBL + (ci - 0.5) * W_PANEL, y0 + 46, "side R: B is $RECT_K×n"; size=11, fill="#777")
    ci > 1 && line(W_ROWLBL + (ci - 1) * W_PANEL, y0, W_ROWLBL + (ci - 1) * W_PANEL, H - H_LEG; stroke="#bbb")
end
line(W_ROWLBL - 10, y0, W_ROWLBL - 10, H - H_LEG; stroke="#bbb")

for (ri, side) in enumerate(sides)
    top = H_TOP + H_COLHDR + (ri - 1) * H_PANEL
    line(20, top, W - 20, top; dash="4,4", stroke="#bbb")
    txt(W_ROWLBL / 2 - 5, top + H_PANEL / 2, OP; size=20)
    OP == "SYMM" && txt(W_ROWLBL / 2 - 5, top + H_PANEL / 2 + 22, "side = $side"; size=14, fill="#555")
    for (ci, shape) in enumerate(shapes)
        left = W_ROWLBL + (ci - 1) * W_PANEL
        px0, px1 = left + 70, left + W_PANEL - 25          # plot area
        py0, py1 = top + 20, top + H_PANEL - 45            # top, baseline
        vals = map(sizes) do n
            v = get(data, (side, shape, n), [NaN, NaN, NaN])
            (100 * v[1] / v[2], v[3])
        end
        finite = filter(isfinite, first.(vals))
        ymax = max(150, isempty(finite) ? 150 : maximum(finite))
        step = ymax > 400 ? 200 : ymax > 200 ? 100 : 50
        ymax = step * ceil(ymax / step)
        ypos(v) = py1 - (py1 - py0) * v / ymax
        for t in 0:step:ymax
            txt(px0 - 8, ypos(t) + 4, string(Int(t)); size=11, anchor="end", fill="#555")
        end
        ci == 1 && ri == 1 && txt(px0 - 40, py0 - 6, "Runtime Ratio (%)"; size=11, anchor="start", fill="#333")
        line(px0, py1, px1, py1; stroke="#666")
        slot = (px1 - px0) / length(sizes)
        bw = 0.42slot
        for (i, n) in enumerate(sizes)
            cx = px0 + (i - 0.5) * slot
            v, err = vals[i]
            if isfinite(v)
                bad = !(err < tol)
                p("""<rect x="$(cx - bw / 2)" y="$(ypos(v))" width="$bw" height="$(py1 - ypos(v))" fill="$(bad ? "#bbbbbb" : GREEN)"><title>n=$n: $(round(v; digits=1))%  (rel err $(round(err; sigdigits=2)))</title></rect>""")
                VALUES && txt(cx, ypos(v) - 4, string(round(Int, v)); size=10, fill="#444")
                bad && txt(cx, ypos(v) - 16, "wrong"; size=10, fill="#c00")
            else
                txt(cx, py1 - 6, "–"; size=12, fill="#999")
            end
            txt(cx, py1 + 16, label(n); size=12, fill="#333")
        end
        line(px0, ypos(100), px1, ypos(100); dash="8,5", stroke="#888")
        ri == length(sides) && txt((px0 + px1) / 2, py1 + 36, "Matrix Size (n×n)"; size=12, fill="#333")
    end
end

ly = H - H_LEG / 2 + 5
p("""<rect x="$(W / 2 - 70)" y="$(ly - 13)" width="16" height="16" fill="$GREEN"/>""")
txt(W / 2 - 46, ly, GPU; size=16, anchor="start", weight="bold")
p("</svg>")

write(OUT, take!(io))
println("Saved ", OUT)

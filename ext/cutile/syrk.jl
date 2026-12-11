# SYRK as tile kernels: C := alpha * op(A) * op(A)ᵀ + beta * C on one triangle.
#
# Two launches. The strictly off-diagonal tiles of the requested triangle are
# ordinary GEMM tiles whose second operand is the transpose of the first; they
# are enumerated by a one-dimensional grid of exactly nt(nt-1)/2 blocks, so no
# block is launched for the half of C that is not referenced. The nt diagonal
# tiles compute their full square and store it through a triangular mask, so
# the opposite triangle of C keeps the values it had, as BLAS SYRK guarantees.
#
# A single kernel over the full nt × nt grid, with blocks outside the triangle
# returning at once, was measured 2.3x slower than half a GEMM on a 4096-order
# TF32 update (1.71 ms against 0.73 ms expected, RTX 5090); see
# docs/cutile_backend.md.

# Row and column of the b-th strictly-lower tile, b = 1, 2, ...: row r >= 2
# holds the r - 1 tiles b = (r-1)(r-2)/2 + 1 ... r(r-1)/2. The square root
# gives r to within one; the two corrections make it exact.
@inline function _tri_index(b::Int32)
    b0 = b - Int32(1)
    r0 = Int32(floor((sqrt(Float32(8) * Float32(b0) + Float32(1)) - Float32(1)) / Float32(2)))
    if (r0 + Int32(1)) * (r0 + Int32(2)) ÷ Int32(2) <= b0
        r0 += Int32(1)
    end
    if r0 * (r0 + Int32(1)) ÷ Int32(2) > b0
        r0 -= Int32(1)
    end
    c0 = b0 - r0 * (r0 + Int32(1)) ÷ Int32(2)
    return r0 + Int32(2), c0 + Int32(1)          # 1-based, row > column
end

function _syrk_offdiag_kernel(C::ct.TileArray{TC,2}, A::ct.TileArray{TA,2}, alpha, beta,
                              ::Val{lower}, ::Val{trans}, ::Val{ca}, ::Val{x3}, ::Val{beta0},
                              ::Type{TACC}, t::Int, tk::Int,
                              flush::Int) where {TC,TA,lower,trans,ca,x3,beta0,TACC}
    ct.@compiler_options occupancy=ct.ByTarget(v"12.0" => 2)
    r, c = _tri_index(ct.bid(1))
    i = lower ? r : c
    j = lower ? c : r
    # op(A) is n × k; the second operand is its transpose, k × n.
    acc = _tile_product(Val(ca), Val(ca), Val(x3), TACC, A, Val(trans), A, Val(!trans),
                        i, j, t, t, tk, flush)
    if beta0
        ct.store(C; index=(i, j), tile=convert(ct.Tile{TC}, alpha .* acc))
    else
        c0 = ct.load(C; index=(i, j), shape=(t, t), padding_mode=ct.PaddingMode.Zero)
        ct.store(C; index=(i, j),
                 tile=convert(ct.Tile{TC}, alpha .* acc .+ beta .* convert(ct.Tile{TACC}, c0)))
    end
    return
end

function _syrk_diag_kernel(C::ct.TileArray{TC,2}, A::ct.TileArray{TA,2}, alpha, beta,
                           ::Val{lower}, ::Val{trans}, ::Val{ca}, ::Val{x3}, ::Val{beta0},
                           ::Type{TACC}, t::Int, tk::Int,
                           flush::Int) where {TC,TA,lower,trans,ca,x3,beta0,TACC}
    ct.@compiler_options occupancy=ct.ByTarget(v"12.0" => 2)
    i = ct.bid(1)
    acc = _tile_product(Val(ca), Val(ca), Val(x3), TACC, A, Val(trans), A, Val(!trans),
                        i, i, t, t, tk, flush)
    c0 = ct.load(C; index=(i, i), shape=(t, t), padding_mode=ct.PaddingMode.Zero)
    r = beta0 ? alpha .* acc : alpha .* acc .+ beta .* convert(ct.Tile{TACC}, c0)
    rows = reshape(ct.arange(t; dtype=Int32), (t, 1))
    cols = reshape(ct.arange(t; dtype=Int32), (1, t))
    keep = lower ? (rows .>= cols) : (rows .<= cols)
    ct.store(C; index=(i, i), tile=ifelse.(keep, convert(ct.Tile{TC}, r), c0))
    return
end

# beta * C on one triangle, the product formed in the accumulator type. (A
# function barrier: element types must not be captured as values by a GPU
# broadcast.)
function _scale_triangle!(C::CuMat{TC}, b::TACC, lower::Bool) where {TC,TACC}
    f(c) = convert(TC, b * convert(TACC, c))
    idx = CUDA.CuArray(Int32(1):Int32(size(C, 1)))     # the mask is built on the device
    rows, cols = idx, idx'
    C .= ifelse.(lower ? (rows .>= cols) : (rows .<= cols), f.(C), C)
    return C
end

function NextLA.syrk!(kb::CuTileKernels, uplo::Char, trans::Char, alpha::Number,
                      A::CuMat{TA}, beta::Number, C::CuMat{TC}) where {TA,TC}
    _check_trans(trans)
    n, k = NextLA._syrk_dims(uplo, trans, A, C)
    mode, ca, _, TACC = _resolve(kb.precision, TA, TA, TC)
    n == 0 && return C
    lower = uplo == 'L'
    if k == 0 || iszero(alpha)
        isone(beta) && return C
        # beta * C on the triangle only; the other one must not change.
        _scale_triangle!(C, TACC(beta), lower)
        return C
    end
    tm, tn, tk = _tile(kb, mode)
    t = min(tm, tn)                     # diagonal tiles must be square
    nt = cld(n, t)
    args = (_ta(C), _ta(A), TACC(alpha), TACC(beta), Val(lower), Val(trans != 'N'), Val(ca),
            Val(mode === :tf32x3), Val(iszero(beta)), TACC,
            ct.Constant(t), ct.Constant(tk), ct.Constant(_flush(kb, mode)))
    if nt > 1
        @cuda backend=cuTile blocks=(nt * (nt - 1)) ÷ 2 _syrk_offdiag_kernel(args...)
    end
    @cuda backend=cuTile blocks=nt _syrk_diag_kernel(args...)
    return C
end

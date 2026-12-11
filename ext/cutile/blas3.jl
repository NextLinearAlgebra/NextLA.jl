# SYMM, SYR2K and TRMM as tile kernels.
#
# SYMM and TRMM are GEMM kernels in which one operand is *structured*: a tile
# of it is not loaded as stored but rebuilt from the stored triangle (SYMM) or
# masked to it (TRMM). SYR2K is the SYRK pair of kernels with two tile products
# per output tile. All three take every precision mode of the GEMM kernel.

# Global row and column numbers (0-based) of the elements of tile (r, c), as
# column and row tiles to broadcast against each other.
@inline _rows(r, sr::Int) =
    reshape(ct.arange(sr; dtype=Int32), (sr, 1)) .+ (r - Int32(1)) * Int32(sr)
@inline _cols(c, sc::Int) =
    reshape(ct.arange(sc; dtype=Int32), (1, sc)) .+ (c - Int32(1)) * Int32(sc)

# Every element of tile (r, c), sr × sc, has row >= column / row <= column.
@inline _all_below(r, c, sr::Int, sc::Int) = c * Int32(sc) <= (r - Int32(1)) * Int32(sr) + Int32(1)
@inline _all_above(r, c, sr::Int, sc::Int) = r * Int32(sr) <= (c - Int32(1)) * Int32(sc) + Int32(1)

# Tile (r, c) of the symmetric matrix whose `lower` (or upper) triangle is
# stored in A. Inside the stored triangle it is a plain load; outside, the
# mirror tile transposed in registers; a tile the diagonal crosses takes both
# and selects element by element, so the other triangle of A is never used.
@inline function _sym_tile(A, ::Val{lower}, r, c, sr::Int, sc::Int) where {lower}
    below = _all_below(r, c, sr, sc)
    above = _all_above(r, c, sr, sc)
    if lower ? below : above
        return ct.load(A; index=(r, c), shape=(sr, sc), padding_mode=ct.PaddingMode.Zero)
    elseif lower ? above : below
        return transpose(ct.load(A; index=(c, r), shape=(sc, sr),
                                 padding_mode=ct.PaddingMode.Zero))
    else
        d = ct.load(A; index=(r, c), shape=(sr, sc), padding_mode=ct.PaddingMode.Zero)
        t = transpose(ct.load(A; index=(c, r), shape=(sc, sr), padding_mode=ct.PaddingMode.Zero))
        rows, cols = _rows(r, sr), _cols(c, sc)
        return ifelse.(lower ? (rows .>= cols) : (rows .<= cols), d, t)
    end
end

# Tile (r, c) of the triangular matrix op(A). `el` says op(A) is lower
# triangular (A lower and not transposed, or upper and transposed). Tiles
# wholly inside the triangle are plain loads; the callers never ask for tiles
# wholly outside it; the ones the diagonal crosses are masked, and with a unit
# diagonal the stored diagonal is replaced by ones without being used.
@inline function _tri_tile(A::ct.TileArray{T,2}, tA::Val, ::Val{el}, ::Val{unit}, r, c, sr::Int,
                           sc::Int) where {T,el,unit}
    x = _load_op(A, tA, r, c, sr, sc)
    inside = el ? (c * Int32(sc) <= (r - Int32(1)) * Int32(sr)) :
                  (r * Int32(sr) <= (c - Int32(1)) * Int32(sc))
    if inside
        return x
    else
        rows, cols = _rows(r, sr), _cols(c, sc)
        z = zeros(T, sr, sc)
        if unit
            strict = el ? (rows .> cols) : (rows .< cols)
            return ifelse.(rows .== cols, z .+ one(T), ifelse.(strict, x, z))
        else
            return ifelse.(el ? (rows .>= cols) : (rows .<= cols), x, z)
        end
    end
end

# One operand-tile product added to the running sum. Tensor-core modes use a
# fresh accumulator per tile (the flush = 1 rule of the GEMM kernel; a longer
# flush interval is not offered by these kernels); IEEE modes fuse.
@inline function _accum(::Val{ca}, ::Val{cb}, ::Val{x3}, ::Type{TACC}, a, b, acc, tm::Int,
                        tn::Int, flush::Int) where {ca,cb,x3,TACC}
    if flush == 0 && !x3
        return muladd(_cvt(Val(ca), a), _cvt(Val(cb), b), acc)
    else
        return acc + _prod1(Val(ca), Val(cb), Val(x3), a, b, zeros(TACC, tm, tn))
    end
end

@inline function _store_axpby(C::ct.TileArray{TC,2}, i, j, alpha, beta, acc, ::Val{beta0},
                              ::Type{TACC}, tm::Int, tn::Int) where {TC,beta0,TACC}
    if beta0
        ct.store(C; index=(i, j), tile=convert(ct.Tile{TC}, alpha .* acc))
    else
        c = ct.load(C; index=(i, j), shape=(tm, tn), padding_mode=ct.PaddingMode.Zero)
        ct.store(C; index=(i, j),
                 tile=convert(ct.Tile{TC}, alpha .* acc .+ beta .* convert(ct.Tile{TACC}, c)))
    end
    return
end

# ── SYMM ──────────────────────────────────────────────────────────────────────

# ca converts the left operand of each product, cb the right one.
function _symm_kernel(C::ct.TileArray{TC,2}, A::ct.TileArray{TA,2}, B::ct.TileArray{TB,2},
                      alpha, beta, ::Val{left}, ::Val{lower}, ::Val{ca}, ::Val{cb}, ::Val{x3},
                      ::Val{beta0}, ::Type{TACC}, tm::Int, tn::Int, tk::Int,
                      flush::Int) where {TC,TA,TB,left,lower,ca,cb,x3,beta0,TACC}
    ct.@compiler_options occupancy=ct.ByTarget(v"12.0" => 2)
    i, j = ct.bid(1), ct.bid(2)
    nk = ct.num_tiles(A, 1, (tk, tk))
    acc = zeros(TACC, tm, tn)
    for k in Int32(1):nk
        if left
            a = _sym_tile(A, Val(lower), i, k, tm, tk)
            b = ct.load(B; index=(k, j), shape=(tk, tn), padding_mode=ct.PaddingMode.Zero)
        else
            a = ct.load(B; index=(i, k), shape=(tm, tk), padding_mode=ct.PaddingMode.Zero)
            b = _sym_tile(A, Val(lower), k, j, tk, tn)
        end
        acc = _accum(Val(ca), Val(cb), Val(x3), TACC, a, b, acc, tm, tn, flush)
    end
    _store_axpby(C, i, j, alpha, beta, acc, Val(beta0), TACC, tm, tn)
    return
end

function NextLA.symm!(kb::CuTileKernels, side::Char, uplo::Char, alpha::Number, A::CuMat{TA},
                      B::CuMat{TB}, beta::Number, C::CuMat{TC}) where {TA,TB,TC}
    m, n = NextLA._symm_dims(side, uplo, A, B, C)
    mode, ca, cb, TACC = _resolve(kb.precision, TA, TB, TC)
    (m == 0 || n == 0) && return C
    iszero(alpha) && return _scale!(C, beta)
    left = side in ('L', 'l')
    tm, tn, tk = _tile(kb, mode, m, n)
    _launch(_symm_kernel, (cld(m, tm), cld(n, tn)),
        _ta(C), _ta(A), _ta(B), TACC(alpha), TACC(beta), Val(left), Val(uplo in ('L', 'l')),
        Val(left ? ca : cb), Val(left ? cb : ca), Val(mode === :tf32x3), Val(iszero(beta)), TACC,
        ct.Constant(tm), ct.Constant(tn), ct.Constant(tk), ct.Constant(_flush(kb, mode)))
    return C
end

# ── SYR2K ─────────────────────────────────────────────────────────────────────

@inline function _syr2k_product(::Val{ca}, ::Val{x3}, ::Type{TACC}, A, B, ::Val{trans}, i, j,
                                t::Int, tk::Int, flush::Int) where {ca,x3,TACC,trans}
    return _tile_product(Val(ca), Val(ca), Val(x3), TACC, A, Val(trans), B, Val(!trans),
                         i, j, t, t, tk, flush) +
           _tile_product(Val(ca), Val(ca), Val(x3), TACC, B, Val(trans), A, Val(!trans),
                         i, j, t, t, tk, flush)
end

function _syr2k_offdiag_kernel(C::ct.TileArray{TC,2}, A::ct.TileArray{TA,2},
                               B::ct.TileArray{TA,2}, alpha, beta, ::Val{lower}, ::Val{trans},
                               ::Val{ca}, ::Val{x3}, ::Val{beta0}, ::Type{TACC}, t::Int, tk::Int,
                               flush::Int) where {TC,TA,lower,trans,ca,x3,beta0,TACC}
    ct.@compiler_options occupancy=ct.ByTarget(v"12.0" => 2)
    r, c = _tri_index(ct.bid(1))
    i = lower ? r : c
    j = lower ? c : r
    acc = _syr2k_product(Val(ca), Val(x3), TACC, A, B, Val(trans), i, j, t, tk, flush)
    _store_axpby(C, i, j, alpha, beta, acc, Val(beta0), TACC, t, t)
    return
end

function _syr2k_diag_kernel(C::ct.TileArray{TC,2}, A::ct.TileArray{TA,2}, B::ct.TileArray{TA,2},
                            alpha, beta, ::Val{lower}, ::Val{trans}, ::Val{ca}, ::Val{x3},
                            ::Val{beta0}, ::Type{TACC}, t::Int, tk::Int,
                            flush::Int) where {TC,TA,lower,trans,ca,x3,beta0,TACC}
    ct.@compiler_options occupancy=ct.ByTarget(v"12.0" => 2)
    i = ct.bid(1)
    acc = _syr2k_product(Val(ca), Val(x3), TACC, A, B, Val(trans), i, i, t, tk, flush)
    c0 = ct.load(C; index=(i, i), shape=(t, t), padding_mode=ct.PaddingMode.Zero)
    r = beta0 ? alpha .* acc : alpha .* acc .+ beta .* convert(ct.Tile{TACC}, c0)
    rows = reshape(ct.arange(t; dtype=Int32), (t, 1))
    cols = reshape(ct.arange(t; dtype=Int32), (1, t))
    keep = lower ? (rows .>= cols) : (rows .<= cols)
    ct.store(C; index=(i, i), tile=ifelse.(keep, convert(ct.Tile{TC}, r), c0))
    return
end

function NextLA.syr2k!(kb::CuTileKernels, uplo::Char, trans::Char, alpha::Number, A::CuMat{TA},
                       B::CuMat{TB}, beta::Number, C::CuMat{TC}) where {TA,TB,TC}
    n, k = NextLA._syr2k_dims(uplo, trans, A, B, C)
    TA === TB || throw(ArgumentError("syr2k! with CuTileKernels needs A and B of one element " *
                                     "type, got $TA and $TB"))
    mode, ca, _, TACC = _resolve(kb.precision, TA, TA, TC)
    n == 0 && return C
    lower = uplo in ('L', 'l')
    if k == 0 || iszero(alpha)
        isone(beta) && return C
        _scale_triangle!(C, TACC(beta), lower)
        return C
    end
    tm, tn, tk = _tile(kb, mode, n, n)
    t = min(tm, tn)
    nt = cld(n, t)
    args = (_ta(C), _ta(A), _ta(B), TACC(alpha), TACC(beta), Val(lower),
            Val(!(trans in ('N', 'n'))), Val(ca), Val(mode === :tf32x3), Val(iszero(beta)), TACC,
            ct.Constant(t), ct.Constant(tk), ct.Constant(_flush(kb, mode)))
    if nt > 1
        _launch(_syr2k_offdiag_kernel, (nt * (nt - 1)) ÷ 2, args...)
    end
    _launch(_syr2k_diag_kernel, nt, args...)
    return C
end

# ── TRMM ──────────────────────────────────────────────────────────────────────
#
# W := alpha * op(A) * B or alpha * B * op(A), out of place: a block of the
# grid reads tiles of B that other blocks produce, so B cannot be the output.
# The driver multiplies into a scratch matrix of the size of B and copies
# back. Only the tiles of op(A) inside its triangle enter the sum, which is
# half the work of a GEMM.

function _trmm_kernel(W::ct.TileArray{TB,2}, A::ct.TileArray{TA,2}, B::ct.TileArray{TB,2},
                      alpha, ::Val{left}, ::Val{tA}, ::Val{el}, ::Val{unit}, ::Val{ca},
                      ::Val{cb}, ::Val{x3}, ::Type{TACC}, tm::Int, tn::Int, tk::Int,
                      flush::Int) where {TB,TA,left,tA,el,unit,ca,cb,x3,TACC}
    ct.@compiler_options occupancy=ct.ByTarget(v"12.0" => 2)
    i, j = ct.bid(1), ct.bid(2)
    nk = ct.num_tiles(A, 1, (tk, tk))
    acc = zeros(TACC, tm, tn)
    if left
        # op(A)[i, k] is nonzero for k-tiles up to the one holding the last row
        # of tile i (lower), or from the one holding its first row (upper).
        k1 = el ? Int32(1) : ((i - Int32(1)) * Int32(tm)) ÷ Int32(tk) + Int32(1)
        k2 = el ? min(nk, (i * Int32(tm) + Int32(tk) - Int32(1)) ÷ Int32(tk)) : nk
        for k in k1:k2
            a = _tri_tile(A, Val(tA), Val(el), Val(unit), i, k, tm, tk)
            b = ct.load(B; index=(k, j), shape=(tk, tn), padding_mode=ct.PaddingMode.Zero)
            acc = _accum(Val(ca), Val(cb), Val(x3), TACC, a, b, acc, tm, tn, flush)
        end
    else
        k1 = el ? ((j - Int32(1)) * Int32(tn)) ÷ Int32(tk) + Int32(1) : Int32(1)
        k2 = el ? nk : min(nk, (j * Int32(tn) + Int32(tk) - Int32(1)) ÷ Int32(tk))
        for k in k1:k2
            a = ct.load(B; index=(i, k), shape=(tm, tk), padding_mode=ct.PaddingMode.Zero)
            b = _tri_tile(A, Val(tA), Val(el), Val(unit), k, j, tk, tn)
            acc = _accum(Val(ca), Val(cb), Val(x3), TACC, a, b, acc, tm, tn, flush)
        end
    end
    ct.store(W; index=(i, j), tile=convert(ct.Tile{TB}, alpha .* acc))
    return
end

function NextLA.trmm!(kb::CuTileKernels, side::Char, uplo::Char, transa::Char, diag::Char,
                      alpha::Number, A::CuMat{TA}, B::CuMat{TB}) where {TA,TB}
    m, n = NextLA._trmm_dims(side, uplo, transa, diag, A, B)
    mode, ca, cb, TACC = _resolve(kb.precision, TA, TB, TB)
    (m == 0 || n == 0) && return B
    iszero(alpha) && return fill!(B, zero(TB))
    left = side in ('L', 'l')
    tA = !(transa in ('N', 'n'))
    el = (uplo in ('L', 'l')) != tA
    tm, tn, tk = _tile(kb, mode, m, n)
    W = CUDA.CuArray{TB}(undef, m, n)
    _launch(_trmm_kernel, (cld(m, tm), cld(n, tn)),
        _ta(W), _ta(A), _ta(B), TACC(alpha), Val(left), Val(tA), Val(el),
        Val(diag in ('U', 'u')), Val(left ? ca : cb), Val(left ? cb : ca),
        Val(mode === :tf32x3), TACC,
        ct.Constant(tm), ct.Constant(tn), ct.Constant(tk), ct.Constant(_flush(kb, mode)))
    _copy!(B, W)
    CUDA.unsafe_free!(W)
    return B
end

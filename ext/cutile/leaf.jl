# Factorization and inversion of one tile, in registers, and the kernels built
# on them.
#
# A tile has no indexed element access, and a loop over its pivots written with
# masks and reductions was measured at 0.7 us per pivot on an RTX 5090 whatever
# the tile size: a 64 × 64 Cholesky took 46 us and the inversion of its factor
# 63 us of a single thread block, and with one such pair per 64 columns the
# factorization of a whole matrix was bound by them. Two changes brought the
# pair to about 32 us in one kernel:
#
#   * the tile is split 2 × 2 recursively (static slices, `ct.extract`) down to
#     _LEAF_BASE, so that all but the last few levels are tile products;
#   * at the base the loop over pivots is unrolled at compile time, so column
#     k is a static slice instead of a masked reduction.
#
# The recursion computes the factor and its inverse together: the inverse of
# the leading block is what the block below it is multiplied by, and the
# inverse of the whole tile is what the panel below the tile will be.
#
# Everything here is IEEE arithmetic in the accumulator type T (Float32, or
# Float64 for Float64 storage); no tensor cores.

const _LEAF_BASE = 8

# Unblocked Cholesky of an s × s tile whose lower triangle holds the matrix.
# Returns the factor (zero above the diagonal) and the first non-positive
# pivot as a 1 × 1 tile (0 for none). Entries above the diagonal are never
# read.
@generated function _chol_base(a, ::Type{T}, ::Val{s}) where {T,s}
    ex = quote
        rows = reshape(ct.arange($s; dtype=Int32), ($s, 1))
        bad = zeros(Int32, 1, 1)
    end
    for k in 1:s
        push!(ex.args, quote
            colk = ct.extract(a, (1, $k), ($s, 1))
            d = ct.extract(colk, ($k, 1), (1, 1))
            bad = ifelse.((bad .== Int32(0)) .& .!(d .> zero(T)), Int32($k), bad)
            sq = sqrt.(d)
            below = ifelse.(rows .> Int32($k), colk ./ sq, zero(T))
            a = a .- below .* transpose(below)
            a = ct.insert(a, (1, $k), ifelse.(rows .== Int32($k), sq, below))
        end)
    end
    push!(ex.args, :(return a, bad))
    return ex
end

# Inverse of a lower triangular s × s tile, one row per step:
#     x[k, :] = (e_k - l[k, 1:k-1] * x[1:k-1, :]) / l[k, k].
@generated function _inv_base(l, ::Type{T}, ::Val{s}) where {T,s}
    ex = quote
        cols = reshape(ct.arange($s; dtype=Int32), (1, $s))
        x = zeros(T, $s, $s)
    end
    for k in 1:s
        push!(ex.args, quote
            lrow = ct.extract(l, ($k, 1), (1, $s))
            d = ct.extract(lrow, (1, $k), (1, 1))
            lk = ifelse.(cols .< Int32($k), lrow, zero(T))
            r = ifelse.(cols .== Int32($k), one(T), zero(T)) .- muladd(lk, x, zeros(T, 1, $s))
            x = ct.insert(x, ($k, 1), r ./ d)
        end)
    end
    push!(ex.args, :(return x))
    return ex
end

@inline _mm(a, b, ::Type{T}, m::Int, n::Int) where {T} = muladd(a, b, zeros(T, m, n))

# Factor and inverse of the s × s tile `a` (lower triangle), and the first
# failing pivot as a 1 × 1 tile.
@inline function _chol_inv(a, ::Type{T}, ::Val{s}) where {T,s}
    if s <= _LEAF_BASE
        l, bad = _chol_base(a, T, Val(s))
        return l, _inv_base(l, T, Val(s)), bad
    end
    h = s ÷ 2
    l11, i11, b1 = _chol_inv(ct.extract(a, (1, 1), (h, h)), T, Val(h))
    l21 = _mm(ct.extract(a, (2, 1), (h, h)), transpose(i11), T, h, h)
    a22 = ct.extract(a, (2, 2), (h, h)) .- _mm(l21, transpose(l21), T, h, h)
    l22, i22, b2 = _chol_inv(a22, T, Val(h))
    z = zeros(T, h, h)
    i21 = z .- _mm(i22, _mm(l21, i11, T, h, h), T, h, h)
    bad = ifelse.(b1 .!= Int32(0), b1, ifelse.(b2 .!= Int32(0), b2 .+ Int32(h), Int32(0)))
    return [l11 z; l21 l22], [i11 z; i21 i22], bad
end

# Inverse of a lower triangular s × s tile.
@inline function _tri_inv(l, ::Type{T}, ::Val{s}) where {T,s}
    s <= _LEAF_BASE && return _inv_base(l, T, Val(s))
    h = s ÷ 2
    i11 = _tri_inv(ct.extract(l, (1, 1), (h, h)), T, Val(h))
    i22 = _tri_inv(ct.extract(l, (2, 2), (h, h)), T, Val(h))
    z = zeros(T, h, h)
    i21 = z .- _mm(i22, _mm(ct.extract(l, (2, 1), (h, h)), i11, T, h, h), T, h, h)
    return [i11 z; i21 i22]
end

# ── Conventions of the kernels below ──────────────────────────────────────────
#
# A is the caller's matrix (or a diagonal block of it); `upper` says its upper
# triangle is the one in use, and then every tile is read and written
# transposed, so that the kernels only ever see the lower factor L = Uᵀ.
# Indices are in units of the leaf nb: tile (i, j) is rows (i-1)nb+1 : i nb of
# L. W receives inverses of L's diagonal blocks, always in that lower form.

# Factor the diagonal tile (j, j) in place and write the inverse of its factor
# to tile (wi, wj) of W. `info[slot]` gets the first failing pivot.
#
# Only the triangle in use is written back. A partial last tile is padded with
# an identity, which factors and inverts to itself.
function _potrf_diag_kernel(A::ct.TileArray{TA,2}, W::ct.TileArray{T,2},
                            info::ct.TileArray{Int32,1}, slot::Int32, j::Int32, wi::Int32,
                            wj::Int32, ::Val{upper}, nb::Int) where {TA,T,upper}
    n0 = min(Int32(nb), Int32(size(A, 1)) - (j - Int32(1)) * Int32(nb))
    rows = reshape(ct.arange(nb; dtype=Int32), (nb, 1))
    cols = reshape(ct.arange(nb; dtype=Int32), (1, nb))
    a0 = ct.load(A; index=(j, j), shape=(nb, nb), padding_mode=ct.PaddingMode.Zero)
    a = convert(ct.Tile{T}, a0)
    a = upper ? transpose(a) : a
    a = ifelse.((rows .== cols) .& (rows .> n0), one(T), a)
    l, li, bad = _chol_inv(a, T, Val(nb))
    lt = convert(ct.Tile{TA}, upper ? transpose(l) : l)
    keep = upper ? (rows .<= cols) : (rows .>= cols)
    ct.store(A; index=(j, j), tile=ifelse.(keep, lt, a0))
    ct.store(W; index=(wi, wj), tile=li)
    info[slot] = sum(bad)
    return
end

# Step j of the blocked left-looking factorization, after the diagonal tile
# (j, j) is factored: one block per tile i > j of column j,
#
#     L[i, j] = (A[i, j] - sum_{k<j} L[i, k] L[j, k]ᵀ) * inv(L[j, j])ᵀ.
#
# The sum is the trailing update, in the backend's precision, each tile product
# with its own accumulator; the product with the inverse is IEEE. The first
# block (i = j + 1) then also brings the next diagonal tile up to date,
#
#     A[i, i] -= sum_{k<=j} L[i, k] L[i, k]ᵀ,
#
# so that the next diagonal kernel has nothing to do but factor it. That keeps
# the diagonal kernel, which is expensive to compile, independent of the
# precision mode, and the step at two launches.
function _potrf_panel_kernel(A::ct.TileArray{TA,2}, W::ct.TileArray{T,2}, j::Int32, wi::Int32,
                             wj::Int32, ::Val{upper}, ::Val{ca}, ::Val{x3},
                             nb::Int) where {TA,T,upper,ca,x3}
    ct.@compiler_options occupancy=ct.ByTarget(v"12.0" => 2)
    blk = ct.bid(1)
    i = j + blk
    acc = zeros(T, nb, nb)
    for k in Int32(1):(j - Int32(1))
        lik = _load_op(A, Val(upper), i, k, nb, nb)
        ljk = _load_op(A, Val(upper), j, k, nb, nb)
        acc = acc + _prod1(Val(ca), Val(ca), Val(x3), lik, transpose(ljk), zeros(T, nb, nb))
    end
    t = convert(ct.Tile{T}, _load_op(A, Val(upper), i, j, nb, nb)) .- acc
    w = ct.load(W; index=(wi, wj), shape=(nb, nb), padding_mode=ct.PaddingMode.Zero)
    x = convert(ct.Tile{TA}, muladd(t, transpose(w), zeros(T, nb, nb)))
    if upper
        ct.store(A; index=(j, i), tile=transpose(x))
    else
        ct.store(A; index=(i, j), tile=x)
    end
    if blk == Int32(1)
        rows = reshape(ct.arange(nb; dtype=Int32), (nb, 1))
        cols = reshape(ct.arange(nb; dtype=Int32), (1, nb))
        upd = _prod1(Val(ca), Val(ca), Val(x3), x, transpose(x), zeros(T, nb, nb))
        for k2 in Int32(1):(j - Int32(1))
            l2 = _load_op(A, Val(upper), i, k2, nb, nb)
            upd = upd + _prod1(Val(ca), Val(ca), Val(x3), l2, transpose(l2), zeros(T, nb, nb))
        end
        d0 = ct.load(A; index=(i, i), shape=(nb, nb), padding_mode=ct.PaddingMode.Zero)
        d = convert(ct.Tile{T}, d0) .- upd          # upd is symmetric: no transposition needed
        keep = upper ? (rows .<= cols) : (rows .>= cols)
        ct.store(A; index=(i, i), tile=ifelse.(keep, convert(ct.Tile{TA}, d), d0))
    end
    return
end

# Invert the nb-order diagonal blocks of a triangular matrix, one per block:
# block q goes to tile (((q-1) mod bt) + 1, q) of W.
function _trtri_leaf_kernel(W::ct.TileArray{T,2}, A::ct.TileArray{TA,2}, ::Val{upper},
                            ::Val{unit}, nb::Int, bt::Int) where {T,TA,upper,unit}
    q = ct.bid(1)
    n0 = min(Int32(nb), Int32(size(A, 1)) - (q - Int32(1)) * Int32(nb))
    rows = reshape(ct.arange(nb; dtype=Int32), (nb, 1))
    cols = reshape(ct.arange(nb; dtype=Int32), (1, nb))
    l = convert(ct.Tile{T}, _load_op(A, Val(upper), q, q, nb, nb))
    l = ifelse.(rows .> cols, l, ifelse.(rows .== cols, unit ? one(T) : l, zero(T)))
    l = ifelse.((rows .== cols) .& (rows .> n0), one(T), l)
    ct.store(W; index=((q - Int32(1)) % Int32(bt) + Int32(1), q), tile=_tri_inv(l, T, Val(nb)))
    return
end

# ── Inverses of the diagonal blocks of order b = bt * nb ──────────────────────
#
# W is b × (number of blocks * b): the inverse of diagonal block d of L occupies
# columns (d-1)b+1 : d b. It is assembled from the nb-order inverses on its
# diagonal by doubling: with inv11 and inv22 the inverses of the two halves of
# a 2s-order block,
#
#     inverse = [ inv11 0 ; -inv22 * L21 * inv11  inv22 ].
#
# The halves are independent, so every pair of a level, across all diagonal
# blocks, is done by one launch for S = L21 * inv11 and one for -inv22 * S: two
# launches per doubling, whatever the order of the matrix. Block (g, i, j)
# computes tile (i, j) of pair g; nt = s / nb.
function _trtri_merge1_kernel(S::ct.TileArray{T,2}, W::ct.TileArray{T,2}, A::ct.TileArray{TA,2},
                              ::Val{upper}, nb::Int, nt::Int, bt::Int) where {T,TA,upper}
    ct.@compiler_options occupancy=ct.ByTarget(v"12.0" => 2)
    g, i, j = ct.bid(1), ct.bid(2), ct.bid(3)
    o = (g - Int32(1)) * Int32(2 * nt)
    ow = o % Int32(bt)
    acc = zeros(T, nb, nb)
    for k in j:Int32(nt)                                  # inv11 is lower triangular
        l = convert(ct.Tile{T}, _load_op(A, Val(upper), o + Int32(nt) + i, o + k, nb, nb))
        w = ct.load(W; index=(ow + k, o + j), shape=(nb, nb), padding_mode=ct.PaddingMode.Zero)
        acc = muladd(l, w, acc)
    end
    ct.store(S; index=(ow + Int32(nt) + i, o + j), tile=acc)
    return
end

function _trtri_merge2_kernel(W::ct.TileArray{T,2}, S::ct.TileArray{T,2}, nb::Int, nt::Int,
                              bt::Int) where {T}
    ct.@compiler_options occupancy=ct.ByTarget(v"12.0" => 2)
    g, i, j = ct.bid(1), ct.bid(2), ct.bid(3)
    o = (g - Int32(1)) * Int32(2 * nt)
    ow = o % Int32(bt)
    acc = zeros(T, nb, nb)
    for k in Int32(1):i                                   # inv22 is lower triangular
        w = ct.load(W; index=(ow + Int32(nt) + i, o + Int32(nt) + k), shape=(nb, nb),
                    padding_mode=ct.PaddingMode.Zero)
        s = ct.load(S; index=(ow + Int32(nt) + k, o + j), shape=(nb, nb),
                    padding_mode=ct.PaddingMode.Zero)
        acc = muladd(w, s, acc)
    end
    ct.store(W; index=(ow + Int32(nt) + i, o + j), tile=zeros(T, nb, nb) .- acc)
    return
end

# Bring W from nb-order inverses to the inverses of the b-order diagonal blocks
# of the triangle in A (order n, starting on a block boundary). S is scratch of
# the shape of W.
function _trtri_blocks!(W::CuMat, S::CuMat, A::CuMat, upper::Bool, nb::Int, b::Int)
    n = size(A, 1)
    bt = b ÷ nb
    s = nb
    while s < b && s < n
        nt = s ÷ nb
        np = cld(n - s, 2s)                               # pairs whose second half exists
        _launch(_trtri_merge1_kernel, (np, nt, nt), _ta(S), _ta(W), _ta(A), Val(upper),
                ct.Constant(nb), ct.Constant(nt), ct.Constant(bt))
        _launch(_trtri_merge2_kernel, (np, nt, nt), _ta(W), _ta(S), ct.Constant(nb),
                ct.Constant(nt), ct.Constant(bt))
        s *= 2
    end
    return W
end

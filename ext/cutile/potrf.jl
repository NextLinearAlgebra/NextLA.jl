# Cholesky with tile kernels: the hooks that put the cuTile backend under
# NextLA.potrf_recursive!.
#
# The recursion, the splitting rule and the order of operations are
# src/cholesky/recpotrf.jl's and are shared with every other backend. What is
# here is what a backend may supply: where the recursion stops, what factors a
# block below that, the panel solve, and the bookkeeping for the fact that a
# device kernel cannot return `info`.
#
# Below order `block` the 2x2 recursion is the wrong tool on a GPU: it ends in
# thousands of launches, each of which costs the host more than its kernel
# costs the device. A block of that order is factored instead by the blocked
# left-looking algorithm, nb = `leaf` columns at a time and two launches per
# step (leaf.jl):
#
#     diagonal kernel   factor tile (j, j), invert its factor      1 block
#     panel kernel      update and solve the tiles below it,       J - j blocks
#                       update the next diagonal tile
#
# Above `block`, the panel solves multiply by the inverses of the block-order
# diagonal blocks, which are assembled from the leaf inverses the diagonal
# kernels left behind.

# Per-factorization state.
#
# `info` has one slot per factored leaf tile and is read back once, at the
# end: the only synchronization of the factorization. `offsets[slot]` is where
# that tile starts in the caller's matrix.
#
# `W` (b × n, zero-initialized) receives the inverses of the diagonal blocks of
# order b of the lower-form factor (leaf.jl), `S` is scratch of the same shape,
# and `merged[d]` says block d has been assembled beyond its leaf tiles. They
# are `nothing` when the blocks do not line up with the recursion (a block
# size that is not a power of two) or the backend substitutes; `Wleaf` then
# takes the leaf inverses of one block at a time.
mutable struct TilePotrfContext{TW}
    info::CUDA.CuVector{Int32}
    offsets::Vector{Int}
    nleaf::Int
    b::Int
    W::Union{Nothing,CUDA.CuMatrix{TW}}
    S::Union{Nothing,CUDA.CuMatrix{TW}}
    merged::BitVector
    Wleaf::Union{Nothing,CUDA.CuMatrix{TW}}
end

function NextLA._potrf_block_size(kb::CuTileKernels, block_size::Integer)
    kb.potrf_leaf === :vendor && return Int(block_size)
    # :substitute keeps the recursion going down to the leaf, where it substitutes.
    return min(Int(block_size), kb.trsm_leaf === :invert ? _block(kb) : kb.leaf)
end

function NextLA._potrf_context(kb::CuTileKernels, A::CuMat{T}, block_size::Integer) where {T}
    T <: TileReal || throw(ArgumentError(
        "CuTileKernels supports Float16, Float32 and Float64, got $T"))
    n, nb = size(A, 1), kb.leaf
    TW = _inverse_type(T)
    b = Int(block_size)
    # One slot per leaf tile; the recursion halves until a block fits, so there
    # are at most 2 cld(n, b/2) + 1 blocks, each with a possibly partial tile.
    nmax = kb.potrf_leaf === :tile ? cld(n, nb) + 2 * cld(n, max(1, cld(b, 2))) + 1 : 1
    cached = kb.trsm_leaf === :invert && ispow2(b) && b >= nb && n > b
    W = cached ? CUDA.zeros(TW, b, cld(n, b) * b) : nothing
    S = cached && b > nb ? CUDA.zeros(TW, b, cld(n, b) * b) : nothing
    return TilePotrfContext{TW}(CUDA.zeros(Int32, nmax), Int[], 0, b, W, S,
                                falses(cld(n, max(b, 1))), nothing)
end

# Blocked left-looking factorization of one block, which starts at `offset` in
# the caller's matrix.
function NextLA._potrf_leaf!(kb::CuTileKernels, uplo::Char, A::CuMat{T}, offset::Int,
                             ctx::TilePotrfContext{TW}) where {T,TW}
    if kb.potrf_leaf === :vendor
        _, info = NextLA.potrf!(uplo, A)
        info > 0 && throw(LinearAlgebra.PosDefException(offset + Int(info)))
        return A
    end
    m, nb = size(A, 1), kb.leaf
    J = cld(m, nb)
    ctx.nleaf + J <= length(ctx.info) || throw(ArgumentError("potrf_recursive!: too many leaves"))
    mode, ca, _, _ = _resolve(kb.precision, T, T, T)
    upper = uplo == 'U'
    # Where the leaf inverses go: into the block's own columns of W, tile j on
    # the block's diagonal, or into a strip that is reused from block to block.
    if ctx.W !== nothing && offset % ctx.b == 0
        Wv = view(ctx.W, :, (offset + 1):(offset + ctx.b))
        wrow = true
    else
        if ctx.Wleaf === nothing || size(ctx.Wleaf, 2) < J * nb
            ctx.Wleaf === nothing || CUDA.unsafe_free!(ctx.Wleaf)
            ctx.Wleaf = CUDA.zeros(TW, nb, J * nb)
        end
        Wv = ctx.Wleaf
        wrow = false
    end
    # The arrays are presented in the plain layout: one compilation per element
    # type, and tileiras 13.5.37 crashes (SIGSEGV) on the panel kernel when A
    # carries an alignment guarantee.
    ta, tw, ti = _ta_plain(A), _ta_plain(Wv), ct.TileArray(ctx.info)
    for j in 1:J
        ctx.nleaf += 1
        push!(ctx.offsets, offset + (j - 1) * nb)
        wi = Int32(wrow ? j : 1)
        _launch(_potrf_diag_kernel, 1, ta, tw, ti, Int32(ctx.nleaf), Int32(j), wi, Int32(j),
                Val(upper), ct.Constant(nb))
        j < J && _launch(_potrf_panel_kernel, J - j, ta, tw, Int32(j), wi, Int32(j), Val(upper),
                         Val(ca), Val(mode === :tf32x3), ct.Constant(nb))
    end
    return A
end

# The panel solve against the factored A11, which starts at `offset`. With the
# inverse cache it first assembles the block inverses of A11 nobody has asked
# for yet -- each run of them in one batch of launches -- and then solves by
# products alone.
function NextLA._potrf_panel!(kb::CuTileKernels, uplo::Char, A11::CuMat, P::CuMat,
                              offset::Int, ctx::TilePotrfContext)
    side, tri = uplo == 'L' ? ('R', 'L') : ('L', 'U')
    b = ctx.b
    n1 = size(A11, 1)
    if ctx.W === nothing || kb.potrf_leaf !== :tile || offset % b != 0 || n1 % b != 0
        return _trsm!(kb, side, tri, 'T', 'N', one(eltype(A11)), A11, P, nothing)
    end
    d0 = offset ÷ b
    nd = n1 ÷ b
    d = 1
    while ctx.S !== nothing && d <= nd
        if ctx.merged[d0 + d]
            d += 1
            continue
        end
        e = d
        while e < nd && !ctx.merged[d0 + e + 1]
            e += 1
        end
        r = ((d - 1) * b + 1):(e * b)
        c = (offset + (d - 1) * b + 1):(offset + e * b)
        _trtri_blocks!(view(ctx.W, :, c), view(ctx.S, :, c), view(A11, r, r), uplo == 'U',
                       kb.leaf, b)
        ctx.merged[(d0 + d):(d0 + e)] .= true
        d = e + 1
    end
    W11 = view(ctx.W, :, (offset + 1):(offset + n1))
    return _trsm!(kb, side, tri, 'T', 'N', one(eltype(A11)), A11, P, W11, b)
end

function NextLA._potrf_finish!(::CuTileKernels, ctx::TilePotrfContext)
    foreach(x -> x === nothing || CUDA.unsafe_free!(x), (ctx.W, ctx.S, ctx.Wleaf))
    if ctx.nleaf == 0
        CUDA.unsafe_free!(ctx.info)
        return nothing
    end
    info = Array(view(ctx.info, 1:ctx.nleaf))          # the one synchronization
    CUDA.unsafe_free!(ctx.info)
    bad = findfirst(!iszero, info)
    bad === nothing || throw(LinearAlgebra.PosDefException(ctx.offsets[bad] + Int(info[bad])))
    return nothing
end

# A standalone blocked factorization, without the recursion: for tests, kernel
# benchmarks and matrices of order up to about `block`.
function NextLA.potrf!(kb::CuTileKernels, uplo::Char, A::CuMat{T}) where {T}
    NextLA._potrf_dims(uplo, A)
    kt = CuTileKernels(kb.precision, kb.tile, kb.flush, kb.leaf, kb.block, kb.trsm_leaf, :tile)
    ctx = NextLA._potrf_context(kt, A, size(A, 1))
    NextLA._potrf_leaf!(kt, uplo, A, 0, ctx)
    info = Array(view(ctx.info, 1:ctx.nleaf))
    foreach(x -> x === nothing || CUDA.unsafe_free!(x), (ctx.W, ctx.S, ctx.Wleaf, ctx.info))
    bad = findfirst(!iszero, info)
    return A, bad === nothing ? 0 : ctx.offsets[bad] + Int(info[bad])
end

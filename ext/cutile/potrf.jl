# Cholesky leaf as a tile kernel, and the hooks that put the cuTile backend
# under NextLA.potrf_recursive!.
#
# The recursion, the splitting rule and the order of operations are
# src/cholesky/recpotrf.jl's and are shared with every other backend. What is
# here is only what a backend may supply: the leaf, and the bookkeeping for the
# fact that a device kernel cannot return `info`.

# One block factors one leaf, held entirely in an nb × nb tile, by the
# right-looking unblocked algorithm: at step k the pivot is square-rooted, the
# column below it scaled, and the trailing block downdated by the outer
# product of that column. The first pivot that is not positive is recorded in
# `info[slot]` (0 for none); the arithmetic then carries NaN, as LAPACK's
# would carry garbage, and the host raises PosDefException afterwards.
#
# Only the requested triangle is stored; the other one is written back
# unchanged.
function _potrf_leaf_kernel(A::ct.TileArray{T,2}, info::ct.TileArray{Int32,1}, slot::Int32,
                            ::Val{lower}, ::Type{TACC}, nb::Int) where {T,lower,TACC}
    n0 = Int32(size(A, 1))
    a0 = ct.load(A; index=(1, 1), shape=(nb, nb), padding_mode=ct.PaddingMode.Zero)
    a = convert(ct.Tile{TACC}, a0)
    # Work on the lower triangle; an upper factor is the transpose of one.
    a = lower ? a : transpose(a)
    rows = reshape(ct.arange(nb; dtype=Int32), (nb, 1))
    cols = reshape(ct.arange(nb; dtype=Int32), (1, nb))
    bad = Int32(0)
    for k in Int32(1):n0
        colk = sum(ifelse.(cols .== k, a, zero(TACC)); dims=2)             # nb × 1
        d = sum(ifelse.(rows .== k, colk, zero(TACC)))                     # a_kk
        if bad == Int32(0) && !(d > zero(TACC))
            bad = k
        end
        s = sqrt(d)
        below = ifelse.(rows .> k, colk ./ s, zero(TACC))                  # l_rk, r > k
        a = a .- below .* transpose(below)
        l = ifelse.(rows .== k, s, below)
        a = ifelse.((cols .== k) .& (rows .>= k), l, a)
    end
    a = lower ? a : transpose(a)
    keep = lower ? (rows .>= cols) : (rows .<= cols)
    ct.store(A; index=(1, 1), tile=ifelse.(keep, convert(ct.Tile{T}, a), a0))
    info[slot] = bad
    return
end

# Per-factorization state.
#
# `info` has one slot per tile-factored leaf and is read back once, at the end:
# the only synchronization of the factorization.
#
# `W` holds the inverses of the nb-order diagonal blocks of the factor (see
# trsm.jl), `inverted` which of them exist. A leaf block is inverted when the
# first panel solve needs it and reused by every panel solve above. `W` is
# `nothing` when the backend substitutes instead, or when the leaves are
# smaller than nb and so do not line up with the blocks.
mutable struct TilePotrfContext{TW}
    info::CUDA.CuVector{Int32}
    offsets::Vector{Int}
    nleaf::Int
    nb::Int
    W::Union{Nothing,CUDA.CuMatrix{TW}}
    inverted::BitVector
end

NextLA._potrf_block_size(kb::CuTileKernels, block_size::Integer) =
    kb.potrf_leaf === :tile ? min(Int(block_size), kb.leaf) : Int(block_size)

function NextLA._potrf_context(kb::CuTileKernels, A::CuMat{T}, block_size::Integer) where {T}
    T <: TileReal || throw(ArgumentError(
        "CuTileKernels supports Float16, Float32 and Float64, got $T"))
    n, nb = size(A, 1), kb.leaf
    # The recursion halves until a block fits, so it makes at most this many leaves.
    nmax = kb.potrf_leaf === :tile ? 2 * cld(n, max(1, cld(block_size, 2))) + 1 : 1
    TW = _inverse_type(T)
    nd = cld(n, nb)
    W = (kb.trsm_leaf === :invert && block_size >= nb) ?
        CUDA.CuMatrix{TW}(undef, nb, nd * nb) : nothing
    return TilePotrfContext{TW}(CUDA.zeros(Int32, nmax), Int[], 0, nb, W, falses(nd))
end

function NextLA._potrf_leaf!(kb::CuTileKernels, uplo::Char, A::CuMat{T}, offset::Int,
                             ctx::TilePotrfContext) where {T}
    if kb.potrf_leaf === :vendor
        _, info = NextLA.potrf!(uplo, A)
        info > 0 && throw(LinearAlgebra.PosDefException(offset + Int(info)))
        return A
    end
    size(A, 1) <= kb.leaf || throw(ArgumentError(
        "leaf of order $(size(A, 1)) exceeds CuTileKernels(leaf=$(kb.leaf))"))
    ctx.nleaf += 1
    ctx.nleaf <= length(ctx.info) || throw(ArgumentError("potrf_recursive!: too many leaves"))
    push!(ctx.offsets, offset)
    TACC = T === Float64 ? Float64 : Float32
    @cuda backend=cuTile blocks=1 _potrf_leaf_kernel(
        _ta(A), ctx.info, Int32(ctx.nleaf), Val(uplo == 'L'), TACC, ct.Constant(kb.leaf))
    return A
end

# The panel solve against the factored A11, which starts at `offset`. With the
# inverse cache it first inverts the leaf blocks of A11 nobody has asked for
# yet -- each run of them in one launch -- and then solves by products alone.
function NextLA._potrf_panel!(kb::CuTileKernels, uplo::Char, A11::CuMat, P::CuMat,
                              offset::Int, ctx::TilePotrfContext)
    side, tri = uplo == 'L' ? ('R', 'L') : ('L', 'U')
    nb = ctx.nb
    if ctx.W === nothing || kb.trsm_leaf !== :invert || kb.leaf != nb || offset % nb != 0
        return _trsm!(kb, side, tri, 'T', 'N', one(eltype(A11)), A11, P, nothing)
    end
    n1 = size(A11, 1)
    d0 = offset ÷ nb
    nd = cld(n1, nb)
    d = 1
    while d <= nd
        if ctx.inverted[d0 + d]
            d += 1
            continue
        end
        e = d
        while e < nd && !ctx.inverted[d0 + e + 1]
            e += 1
        end
        r = ((d - 1) * nb + 1):min(e * nb, n1)
        _trtri_leaves!(view(ctx.W, :, (offset + (d - 1) * nb + 1):(offset + e * nb)),
                       view(A11, r, r), uplo == 'L', false, nb)
        ctx.inverted[(d0 + d):(d0 + e)] .= true
        d = e + 1
    end
    W11 = view(ctx.W, :, (offset + 1):(offset + nd * nb))
    return _trsm!(kb, side, tri, 'T', 'N', one(eltype(A11)), A11, P, W11)
end

function NextLA._potrf_finish!(::CuTileKernels, ctx::TilePotrfContext)
    ctx.W === nothing || CUDA.unsafe_free!(ctx.W)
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

# A standalone leaf-sized factorization, for tests and kernel benchmarks.
function NextLA.potrf!(kb::CuTileKernels, uplo::Char, A::CuMat{T}) where {T}
    NextLA._potrf_dims(uplo, A)
    kt = CuTileKernels(kb.precision, kb.tile, kb.flush, kb.leaf, :substitute, :tile)
    ctx = NextLA._potrf_context(kt, A, kb.leaf)
    NextLA._potrf_leaf!(kt, uplo, A, 0, ctx)
    info = Int(Array(ctx.info)[1])
    CUDA.unsafe_free!(ctx.info)
    return A, info
end

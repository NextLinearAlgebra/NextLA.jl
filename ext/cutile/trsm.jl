# TRSM with tile kernels.
#
# A triangular solve is not a tile-parallel operation, so it is assembled the
# way src/trsm/rectrxm.jl assembles it: split the triangle 2x2, solve one half,
# eliminate it from the other with a GEMM, solve the rest. Here the GEMM is the
# tile kernel of gemm.jl, in the backend's precision. The base case, a
# triangular block of order at most `leaf`, has two implementations:
#
#   :substitute   one kernel substitutes through the leaf in the accumulator
#                 type (IEEE Float32 or Float64; a substitution has no product
#                 to hand to the tensor cores).
#   :invert       every leaf block of the triangle is inverted once, by the
#                 same substitution, in a single launch over all of them; a
#                 leaf solve is then one tile product with that inverse, in
#                 the backend's precision. This is the scheme MAGMA uses for
#                 its GPU TRSM. The Cholesky driver keeps the inverses, so a
#                 leaf block is inverted once per factorization.
#
# The recursion is on the host and works on views; the right-hand side is never
# copied. With `leaf` a power of two, the power-of-two splitting rule puts
# every leaf on a multiple of `leaf`, so the leaves of a triangle of order n
# are its cld(n, leaf) diagonal blocks.

# ── Substitution, shared by the leaf solve and the leaf inversion ─────────────
#
# Solve M * X = X0 in place of the tile `x` (nb rows), eliminating one unknown
# per step:
#
#     x_k := x_k / m_kk ;   X[r, :] -= m_rk * x_k   for the rows r after k
#
# Column k of M is read straight from the array each step: column c0 + k of T
# from row tile `d` when M = T, row r0 + k from column tile `d` when M = Tᵀ.
@inline function _substitute(x, T, d, ::Val{forward}, ::Val{mtrans}, ::Val{unit},
                             ::Type{TACC}, nb::Int, n0::Int32) where {forward,mtrans,unit,TACC}
    rows = reshape(ct.arange(nb; dtype=Int32), (nb, 1))
    base = (d - Int32(1)) * Int32(nb)
    for s in Int32(1):n0
        k = forward ? s : n0 + Int32(1) - s
        if mtrans
            m = reshape(ct.load(T; index=(base + k, d), shape=(1, nb),
                                padding_mode=ct.PaddingMode.Zero), (nb, 1))
        else
            m = ct.load(T; index=(d, base + k), shape=(nb, 1),
                        padding_mode=ct.PaddingMode.Zero)
        end
        m = convert(ct.Tile{TACC}, m)
        isk = rows .== k
        xk = sum(ifelse.(isk, x, zero(TACC)); dims=1)                  # row k of X
        if !unit
            xk = xk ./ sum(ifelse.(isk, m, zero(TACC)); dims=1)        # / m_kk
        end
        after = forward ? (rows .> k) : (rows .< k)
        mk = ifelse.(after, m, zero(TACC))
        x = ifelse.(isk, xk, x .- mk .* xk)
    end
    return x
end

# ── :substitute leaf ──────────────────────────────────────────────────────────
#
# One block per tile of right-hand sides. M is the matrix of the equivalent
# left solve: op(T) for side 'L', op(T)ᵀ for side 'R', since X * op(T) = B is
# op(T)ᵀ * Xᵀ = Bᵀ.
function _trsm_leaf_kernel(B::ct.TileArray{TB,2}, T::ct.TileArray{TT,2}, ::Val{left},
                           ::Val{forward}, ::Val{mtrans}, ::Val{unit}, ::Type{TACC},
                           nb::Int, tc::Int) where {TB,TT,left,forward,mtrans,unit,TACC}
    blk = ct.bid(1)
    n0 = Int32(size(T, 1))
    if left
        x = convert(ct.Tile{TACC}, ct.load(B; index=(1, blk), shape=(nb, tc),
                                           padding_mode=ct.PaddingMode.Zero))
    else
        x = transpose(convert(ct.Tile{TACC}, ct.load(B; index=(blk, 1), shape=(tc, nb),
                                                     padding_mode=ct.PaddingMode.Zero)))
    end
    x = _substitute(x, T, Int32(1), Val(forward), Val(mtrans), Val(unit), TACC, nb, n0)
    if left
        ct.store(B; index=(1, blk), tile=convert(ct.Tile{TB}, x))
    else
        ct.store(B; index=(blk, 1), tile=convert(ct.Tile{TB}, transpose(x)))
    end
    return
end

# ── :invert leaf ──────────────────────────────────────────────────────────────
#
# Block d inverts the d-th nb × nb diagonal block of the stored triangle of T
# into W[:, (d-1)nb+1 : d*nb], by substituting through the identity. A partial
# last block leaves the identity in its padding, which later only ever
# multiplies the zero padding of a right-hand side.
function _trtri_kernel(W::ct.TileArray{TACC,2}, T::ct.TileArray{TT,2}, ::Val{lower},
                       ::Val{unit}, nb::Int) where {TACC,TT,lower,unit}
    d = ct.bid(1)
    n0 = min(Int32(nb), Int32(size(T, 1)) - (d - Int32(1)) * Int32(nb))
    rows = reshape(ct.arange(nb; dtype=Int32), (nb, 1))
    cols = reshape(ct.arange(nb; dtype=Int32), (1, nb))
    x = ifelse.(rows .== cols, one(TACC), zero(TACC))
    x = _substitute(x, T, d, Val(lower), Val(false), Val(unit), TACC, nb, n0)
    ct.store(W; index=(1, d), tile=x)
    return
end

# X := op(Winv) * B (left) or B * op(Winv) (right) for one leaf, in place. A
# block loads its whole nb-row (or nb-column) piece of B before it stores, and
# blocks touch disjoint pieces, so overwriting B is safe.
#
# The leaf product is always done to the accuracy of the accumulator type,
# whatever the backend's precision: as an IEEE product for :fp64 and :fp32, and
# as a 3xTF32 product for the tensor-core modes (:tf32, :tf32x3, :fp16), the
# right-hand side widened to Float32 first when it is stored in Float16. A leaf
# is a 1/cld(n, leaf) share of a solve's arithmetic, so this costs little, and
# it keeps the reduced precision where the mode's name says it is -- in the
# GEMM updates -- instead of rounding every entry of the solution to 10 bits.
function _trsm_apply_kernel(B::ct.TileArray{TB,2}, Winv::ct.TileArray{TACC,2}, ::Val{left},
                            ::Val{wtrans}, ::Val{cw}, ::Val{x3}, nb::Int,
                            tc::Int) where {TB,TACC,left,wtrans,cw,x3}
    ct.@compiler_options occupancy=ct.ByTarget(v"12.0" => 2)
    blk = ct.bid(1)
    w = _load_op(Winv, Val(wtrans), Int32(1), Int32(1), nb, nb)
    if left
        x = convert(ct.Tile{TACC}, ct.load(B; index=(1, blk), shape=(nb, tc),
                                           padding_mode=ct.PaddingMode.Zero))
        r = _prod1(Val(cw), Val(cw), Val(x3), w, x, zeros(TACC, nb, tc))
        ct.store(B; index=(1, blk), tile=convert(ct.Tile{TB}, r))
    else
        x = convert(ct.Tile{TACC}, ct.load(B; index=(blk, 1), shape=(tc, nb),
                                           padding_mode=ct.PaddingMode.Zero))
        r = _prod1(Val(cw), Val(cw), Val(x3), x, w, zeros(TACC, tc, nb))
        ct.store(B; index=(blk, 1), tile=convert(ct.Tile{TB}, r))
    end
    return
end

# Invert the nb-blocks of the `lower`-or-upper stored triangle T into W.
function _trtri_leaves!(W::CuMat, T::CuMat, lower::Bool, unit::Bool, nb::Int)
    @cuda backend=cuTile blocks=cld(size(T, 1), nb) _trtri_kernel(
        _ta(W), _ta(T), Val(lower), Val(unit), ct.Constant(nb))
    return W
end

# The plan of one solve: everything the recursion needs that does not change
# from node to node.
struct TrsmPlan{TACC}
    left::Bool
    lower::Bool          # triangle of op(A), not of the stored A
    trans::Bool
    unit::Bool
    tensor::Bool         # leaf products on the tensor cores (3xTF32) or by FMA
    tc::Int
end

function _trsm_leaf!(kb::CuTileKernels, p::TrsmPlan{TACC}, T::CuMat, B::CuMat,
                     W::Union{Nothing,CuMat}) where {TACC}
    nb = kb.leaf
    nrhs = p.left ? size(B, 2) : size(B, 1)
    if W === nothing
        # M = op(T) on the left, op(T)ᵀ on the right. It is Tᵀ when exactly one
        # transposition applies, and it is lower triangular -- forward
        # substitution -- when op(T) is lower on the left or upper on the right.
        @cuda backend=cuTile blocks=cld(nrhs, p.tc) _trsm_leaf_kernel(
            _ta(B), _ta(T), Val(p.left), Val(p.left == p.lower), Val(p.left == p.trans), Val(p.unit),
            TACC, ct.Constant(nb), ct.Constant(p.tc))
    else
        @cuda backend=cuTile blocks=cld(nrhs, p.tc) _trsm_apply_kernel(
            _ta(B), _ta(W), Val(p.left), Val(p.trans), Val(p.tensor ? :tf32 : :keep),
            Val(p.tensor), ct.Constant(nb), ct.Constant(p.tc))
    end
    return B
end

function _trsm_rec!(kb::CuTileKernels, p::TrsmPlan, A::CuMat, B::CuMat,
                    W::Union{Nothing,CuMat})
    n = size(A, 1)
    n <= kb.leaf && return _trsm_leaf!(kb, p, A, B, W)

    n1 = NextLA._rec_split(n)
    A11 = view(A, 1:n1, 1:n1)
    A22 = view(A, (n1 + 1):n, (n1 + 1):n)
    B1 = p.left ? view(B, 1:n1, :) : view(B, :, 1:n1)
    B2 = p.left ? view(B, (n1 + 1):n, :) : view(B, :, (n1 + 1):n)
    W1 = W === nothing ? nothing : view(W, :, 1:n1)
    W2 = W === nothing ? nothing : view(W, :, (n1 + 1):size(W, 2))
    # The off-diagonal block of op(A): below the diagonal when it is lower,
    # above it otherwise; stored transposed when op is a transposition.
    tch = p.trans ? 'T' : 'N'
    Aoff = (p.lower != p.trans) ? view(A, (n1 + 1):n, 1:n1) : view(A, 1:n1, (n1 + 1):n)

    # Left solve, lower:  X1, then B2 -= op(A)21 * X1, then X2.
    # Left solve, upper:  X2, then B1 -= op(A)12 * X2, then X1.
    # Right solve, lower: X2, then B1 -= X2 * op(A)21, then X1.
    # Right solve, upper: X1, then B2 -= X1 * op(A)12, then X2.
    if p.left == p.lower
        _trsm_rec!(kb, p, A11, B1, W1)
        if p.left
            NextLA.gemm!(kb, tch, 'N', -1, Aoff, B1, 1, B2)
        else
            NextLA.gemm!(kb, 'N', tch, -1, B1, Aoff, 1, B2)
        end
        _trsm_rec!(kb, p, A22, B2, W2)
    else
        _trsm_rec!(kb, p, A22, B2, W2)
        if p.left
            NextLA.gemm!(kb, tch, 'N', -1, Aoff, B2, 1, B1)
        else
            NextLA.gemm!(kb, 'N', tch, -1, B2, Aoff, 1, B1)
        end
        _trsm_rec!(kb, p, A11, B1, W1)
    end
    return B
end

# The accumulator type a triangle of element type T is inverted in.
_inverse_type(::Type{Float64}) = Float64
_inverse_type(::Type) = Float32

# `W`: the inverses of the leaf blocks of the stored triangle of A, as
# _trtri_leaves! writes them, when the caller already has them; `nothing` to
# have them computed here (or not at all, for :substitute).
function _trsm!(kb::CuTileKernels, side::Char, uplo::Char, transa::Char, diag::Char,
                alpha::Number, A::CuMat{TA}, B::CuMat{TB},
                W::Union{Nothing,CuMat}) where {TA,TB}
    side in ('L', 'R') || throw(ArgumentError("side must be 'L' or 'R', got '$side'"))
    uplo in ('L', 'U') || throw(ArgumentError("uplo must be 'L' or 'U', got '$uplo'"))
    diag in ('N', 'U') || throw(ArgumentError("diag must be 'N' or 'U', got '$diag'"))
    _check_trans(transa)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("trsm!: A must be square, got $(size(A))"))
    left = side == 'L'
    size(B, left ? 1 : 2) == n || throw(DimensionMismatch(
        "trsm!: A is $(size(A)) and B is $(size(B)) for side '$side'"))
    # The GEMM updates read A and B and write B: validate that triple.
    mode, _, _, TACC = _resolve(kb.precision, TA, TB, TB)
    TW = _inverse_type(TA)
    isempty(B) && return B
    if iszero(alpha)
        return fill!(B, zero(TB))
    elseif !isone(alpha)
        B .= TB.(TACC(alpha) .* TACC.(B))
    end
    trans = transa != 'N'
    tm, tn, _ = _tile(kb, mode)
    plan = TrsmPlan{TACC}(left, (uplo == 'L') != trans, trans, diag == 'U',
                          mode in (:tf32, :tf32x3, :fp16), left ? tn : tm)
    if W === nothing && kb.trsm_leaf === :invert
        nb = kb.leaf
        Wown = CUDA.CuArray{TW}(undef, nb, cld(n, nb) * nb)
        _trtri_leaves!(Wown, A, uplo == 'L', diag == 'U', nb)
        _trsm_rec!(kb, plan, A, B, Wown)
        CUDA.unsafe_free!(Wown)
    else
        _trsm_rec!(kb, plan, A, B, W)
    end
    return B
end

NextLA.trsm!(kb::CuTileKernels, side::Char, uplo::Char, transa::Char, diag::Char,
             alpha::Number, A::CuMat, B::CuMat) =
    _trsm!(kb, side, uplo, transa, diag, alpha, A, B, nothing)

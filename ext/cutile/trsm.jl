# TRSM with tile kernels.
#
# A triangular solve is not a tile-parallel operation, so it is assembled the
# way src/trsm/rectrxm.jl assembles it: split the triangle 2x2, solve one half,
# eliminate it from the other with a GEMM, solve the rest. Here the GEMM is the
# tile kernel of gemm.jl, in the backend's precision. The base case has two
# implementations:
#
#   :invert       (default) the recursion stops at diagonal blocks of order
#                 `block`. Their inverses are assembled once (leaf.jl: every
#                 `leaf` block inverted in one launch, then two batched
#                 launches per doubling) and a base-case solve is one launch
#                 of tile products with the inverse. This is the scheme MAGMA
#                 uses for its GPU TRSM, with larger blocks. The Cholesky
#                 driver keeps the inverses, so a block is inverted once per
#                 factorization.
#   :substitute   the recursion goes down to `leaf`, where one kernel
#                 substitutes through the block in the accumulator type (IEEE
#                 Float32 or Float64; a substitution has no product to hand to
#                 the tensor cores).
#
# The recursion is on the host and works on views; the right-hand side is never
# copied. With `leaf` and `block` powers of two, the power-of-two splitting
# rule puts every base case on a multiple of its order.

# ── Substitution ──────────────────────────────────────────────────────────────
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

# The default block order: where the Cholesky recursion hands over to the
# blocked factorization, and the order of the inverted diagonal blocks.
_block(kb::CuTileKernels) = kb.block == 0 ? max(256, kb.leaf) : kb.block

# The plan of one solve: everything the recursion needs that does not change
# from node to node.
struct TrsmPlan{TACC,XT}
    left::Bool
    lower::Bool          # triangle of op(A), not of the stored A
    trans::Bool
    unit::Bool
    tc::Int              # strip of right-hand sides per thread block (:substitute)
    base::Int            # order at which the recursion stops
    kinv::CuTileKernels  # the kernels a block inverse is multiplied with
    X::XT                # scratch for one block of right-hand sides, or nothing
end

# The product with a block inverse is done to the accuracy of the accumulator
# type whatever the backend's precision -- IEEE for :fp64 and :fp32, 3xTF32
# for the tensor-core modes on Float32 storage -- because the entries of X,
# unlike a trailing update, are the result itself: a TF32 product here rounds
# every entry of the solution to 11 bits. (Float16 storage rounds them to 11
# bits anyway, and its product is the FP16 one.)
function _inverse_kernels(kb::CuTileKernels, mode::Symbol, ::Type{TB}) where {TB}
    p = TB === Float16 ? :fp16 : mode in (:tf32, :tf32x3, :fp16) ? :tf32x3 : :native
    return CuTileKernels(p, (0, 0, 0), kb.flush, kb.leaf, kb.block, kb.trsm_leaf, kb.potrf_leaf)
end

# Base case. W === nothing: substitute through a leaf. Otherwise W holds the
# inverse of this diagonal block of the lower-form triangle (leaf.jl), so the
# multiplier is W when op(A) is lower and Wᵀ when it is upper; the product goes
# to scratch and is copied back, since a tile product cannot overwrite its own
# operand.
function _trsm_base!(kb::CuTileKernels, p::TrsmPlan{TACC}, T::CuMat, B::CuMat,
                     W::Union{Nothing,CuMat}) where {TACC}
    if W === nothing
        nrhs = p.left ? size(B, 2) : size(B, 1)
        # M = op(T) on the left, op(T)ᵀ on the right. It is Tᵀ when exactly one
        # transposition applies, and it is lower triangular -- forward
        # substitution -- when op(T) is lower on the left or upper on the right.
        _launch(_trsm_leaf_kernel, cld(nrhs, p.tc),
            _ta(B), _ta(T), Val(p.left), Val(p.left == p.lower), Val(p.left == p.trans), Val(p.unit),
            TACC, ct.Constant(kb.leaf), ct.Constant(p.tc))
    else
        m = size(T, 1)
        Wm = view(W, 1:m, 1:m)
        X = view(p.X, 1:size(B, 1), 1:size(B, 2))
        wt = p.lower ? 'N' : 'T'
        if p.left
            NextLA.gemm!(p.kinv, wt, 'N', 1, Wm, B, 0, X)
        else
            NextLA.gemm!(p.kinv, 'N', wt, 1, B, Wm, 0, X)
        end
        _copy!(B, X)
    end
    return B
end

function _trsm_rec!(kb::CuTileKernels, p::TrsmPlan, A::CuMat, B::CuMat,
                    W::Union{Nothing,CuMat})
    n = size(A, 1)
    n <= p.base && return _trsm_base!(kb, p, A, B, W)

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

# `W`: the inverses of the diagonal blocks of order `b` of the lower-form
# triangle of A, when the caller already has them (the Cholesky driver);
# `nothing` to have them computed here (or not at all, for :substitute).
function _trsm!(kb::CuTileKernels, side::Char, uplo::Char, transa::Char, diag::Char,
                alpha::Number, A::CuMat{TA}, B::CuMat{TB},
                W::Union{Nothing,CuMat}, b::Int=0) where {TA,TB}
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
    tm, tn, _ = _tile(kb, mode, size(B, 1), size(B, 2))
    nb = kb.leaf
    lower = (uplo == 'L') != trans
    unit = diag == 'U'
    if W === nothing && kb.trsm_leaf !== :invert
        plan = TrsmPlan{TACC,Nothing}(left, lower, trans, unit, left ? tn : tm, nb, kb, nothing)
        return _trsm_rec!(kb, plan, A, B, nothing)
    end
    Wown = nothing
    if W === nothing
        # No larger than the matrix needs: the smallest nb * 2^l that covers it.
        b = min(_block(kb), nb * nextpow(2, cld(n, nb)))
        ncol = cld(n, b) * b
        Wown = CUDA.zeros(TW, b, ncol)
        _launch(_trtri_leaf_kernel, cld(n, nb), _ta_plain(Wown), _ta_plain(A), Val(uplo == 'U'), Val(unit),
                ct.Constant(nb), ct.Constant(b ÷ nb))
        if b > nb
            S = CUDA.zeros(TW, b, ncol)
            _trtri_blocks!(Wown, S, A, uplo == 'U', nb, b)
            CUDA.unsafe_free!(S)
        end
    end
    # One block of right-hand sides: b rows of B on the left, b columns on the right.
    X = left ? CUDA.CuArray{TB}(undef, min(b, n), size(B, 2)) :
               CUDA.CuArray{TB}(undef, size(B, 1), min(b, n))
    plan = TrsmPlan{TACC,typeof(X)}(left, lower, trans, unit, 0, b, _inverse_kernels(kb, mode, TB), X)
    _trsm_rec!(kb, plan, A, B, Wown === nothing ? W : Wown)
    CUDA.unsafe_free!(X)
    Wown === nothing || CUDA.unsafe_free!(Wown)
    return B
end

NextLA.trsm!(kb::CuTileKernels, side::Char, uplo::Char, transa::Char, diag::Char,
             alpha::Number, A::CuMat, B::CuMat) =
    _trsm!(kb, side, uplo, transa, diag, alpha, A, B, nothing)

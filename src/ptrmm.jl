export ptrmm!, TRMM_KERNEL!

# Triangular matrix-matrix multiply, reading only the `uplo` triangle of A.
# KernelAbstractions only: no BLAS or vendor library is called (trmm! in
# trsm/trmm.jl is the one that routes to those).
#
# It builds on symm!'s tiled kernel: A's other triangle loads as zeros, and each
# workgroup skips the tiles of A that are zero throughout, half the work.

# Validates and returns (m, n): B and C are m×n.
@inline function _ptrmm_dims(side::Char, uplo::Char, transa::Char, diag::Char,
                             A::AbstractMatrix, B::AbstractMatrix, C::AbstractMatrix)
    (side == 'L' || side == 'R') || throw(ArgumentError("Unsupported side flag `$side`"))
    (uplo == 'U' || uplo == 'L') || throw(ArgumentError("Unsupported uplo flag `$uplo`"))
    (transa == 'N' || transa == 'T' || transa == 'C') ||
        throw(ArgumentError("Unsupported transa flag `$transa`"))
    (diag == 'N' || diag == 'U') || throw(ArgumentError("Unsupported diag flag `$diag`"))
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("ptrmm!: A must be square"))
    size(B) == size(C) ||
        throw(DimensionMismatch("ptrmm!: B has size $(size(B)) but the other m×n array has size $(size(C))"))
    m, n = size(C)
    k = side == 'L' ? m : n
    size(A, 1) == k ||
        throw(DimensionMismatch("ptrmm!: A is $(size(A)) but side='$side' needs $k×$k for B of size $(size(B))"))
    # Required by @localmem.
    isbitstype(eltype(C)) ||
        throw(ArgumentError("ptrmm!: element type $(eltype(C)) is not isbits"))
    return m, n
end

# op(A)[r, c], with the zeros and the unit diagonal filled in. `lower` is the
# triangle of op(A), not of A. The load is unconditional and its value selected,
# so work-items do not branch apart.
@inline function _tri_at(A, r, c, lower::Bool, trans::Char, unit::Bool)
    x = @inbounds trans == 'N' ? A[r, c] : A[c, r]
    trans == 'C' && (x = conj(x))
    unit && (x = ifelse(r == c, one(x), x))
    return ifelse(lower ? r >= c : r <= c, x, zero(x))
end

# The workgroup's index, for bounding a loop that holds a @synchronize. On the CPU
# backend such a loop encloses the work-items, where @index(Group) is undefined.
@inline function _group_ntuple(ctx)
    g = ctx.groupindex                # nothing on a GPU
    return g === nothing ? KernelAbstractions.__index_Group_NTuple(ctx) : Tuple(g)
end

# acc += a * transpose(b), with the P×Q acc stored by columns.
@inline _trmm_rank1(acc::NTuple{PQ}, a::NTuple{P}, b::NTuple) where {PQ, P} =
    ntuple(q -> (@inbounds muladd(a[(q - 1) % P + 1], b[(q - 1) ÷ P + 1], acc[q])), Val(PQ))

@inline function _trmm_block(acc, tile1, tile2, i, j, p::Val, q::Val)
    for k in 1:SYMM_WG
        acc = _trmm_rank1(acc, _symm_tile(tile1, i, k, p), _symm_tile(tile2, j, k, q))
    end
    return acc
end

@inline function _trmm_store!(C, acc::NTuple{PQ}, I0, J0, N, M, alpha, ::Val{P}) where {PQ, P}
    ntuple(Val(PQ)) do q
        I = I0 + ((q - 1) % P) * SYMM_WG
        J = J0 + ((q - 1) ÷ P) * SYMM_WG
        if I <= N && J <= M
            @inbounds C[I, J] = alpha * acc[q]
        end
        nothing
    end
    return nothing
end

# With T = op(A):
#   left:  C (N×M) = alpha * T (N×N) * B,  K = N
#   right: C (N×M) = alpha * B * T (M×M),  K = M
#
# The tiling is symm_kernel!'s, whose comments explain it, with P×Q registers per
# work-item instead of R×R. The differences, all for global memory bandwidth and
# load balance, which bound the speed:
#
# - `tri` is the workgroup's block along T and `fr` its block along the other
#   dimension of C. Column block `tri` of T (right), or row block (left), is nonzero
#   only in tiles tfirst:tlast: up to its diagonal block when `head`, else from it.
# - Workgroups launch in the order of their first index, so that one is `fr`.
#   Those running together then do equal work and read the same tiles of A, which
#   the cache serves once. Blocks with the most tiles go first.
# - Work-item i is the one that walks down the columns of A or B, so that their
#   loads are contiguous: a transposed T is loaded with i and j swapped.
@kernel function trmm_kernel!(
    C, @Const(A), @Const(B), N::Int, K::Int, M::Int, ntri::Int, ::Type{TAcc}, alpha,
    ::Val{left}, ::Val{lower}, ::Val{trans}, ::Val{unit}, ::Val{P}, ::Val{Q}
) where {TAcc, left, lower, trans, unit, P, Q}

    i, j = @index(Local, NTuple)

    @uniform g      = _group_ntuple(__ctx__)
    @uniform head   = left == lower
    @uniform fr     = g[1]
    @uniform tri    = head ? ntri + 1 - g[2] : g[2]
    @uniform gi     = left ? tri : fr
    @uniform gj     = left ? fr : tri
    @uniform RT     = left ? P : Q
    @uniform tfirst = head ? 0 : (tri - 1) * RT
    @uniform tlast  = (head ? min(tri * RT, cld(K, SYMM_WG)) : cld(K, SYMM_WG)) - 1

    tile1 = @localmem TAcc (P * SYMM_WG, SYMM_WG)
    tile2 = @localmem TAcc (Q * SYMM_WG, SYMM_WG)

    acc = @private NTuple{P * Q, TAcc} 1
    @inbounds acc[1] = _symm_zeros(TAcc, Val(P * Q))

    for t in tfirst:tlast
        # (r1, k1) and (r2, k2) are the entries of the tiles this work-item loads.
        r1, k1 = left && trans != 'N' ? (j, i) : (i, j)
        I0 = (gi - 1) * P * SYMM_WG + r1
        k  = t * SYMM_WG + k1
        for r in 0:(P - 1)
            I = I0 + r * SYMM_WG
            @inbounds tile1[r1 + r * SYMM_WG, k1] = (I <= N && k <= K) ?
                TAcc(left ? _tri_at(A, I, k, lower, trans, unit) : B[I, k]) : zero(TAcc)
        end

        r2, k2 = !left && trans != 'N' ? (i, j) : (j, i)
        J0 = (gj - 1) * Q * SYMM_WG + r2
        k  = t * SYMM_WG + k2
        for r in 0:(Q - 1)
            J = J0 + r * SYMM_WG
            @inbounds tile2[r2 + r * SYMM_WG, k2] = (J <= M && k <= K) ?
                TAcc(left ? B[k, J] : _tri_at(A, k, J, lower, trans, unit)) : zero(TAcc)
        end

        @synchronize

        @inbounds acc[1] = _trmm_block(acc[1], tile1, tile2, i, j, Val(P), Val(Q))

        @synchronize
    end

    I0 = (gi - 1) * P * SYMM_WG + i
    J0 = (gj - 1) * Q * SYMM_WG + j
    @inbounds _trmm_store!(C, acc[1], I0, J0, N, M, alpha, Val(P))
end

# Registers along T and along the other dimension of C. 16 is 8×16: 16×16 values
# would not fit a work-item's registers. The long side goes to the dimension whose
# neighbouring workgroups run together, because that is the one that cuts how often
# A is read.
_trmm_shape(R::Int) = (min(R, 8), R)

# Workgroups below which a GPU runs short of work and a smaller regs is faster.
# Measured on an L40S, which has 142 compute units.
const TRMM_MIN_GROUPS = 144

# The largest regs that keeps the device busy. The limits by type are registers,
# except for Float64: there the L40S, slow at it, is bound by arithmetic, and
# bigger blocks only add idle workgroups and zeros along the diagonal.
function _trmm_regs(backend, ::Type{T}, nfree::Int, ntri::Int) where {T}
    rmax = sizeof(T) <= 4 && !(backend isa KernelAbstractions.CPU) ? 16 : 4
    for R in (16, 8, 4)
        rt, rf = _trmm_shape(R)
        groups = cld(nfree, rf * SYMM_WG) * cld(ntri, rt * SYMM_WG)
        R <= rmax && groups >= (T == Float64 ? 1024 : TRMM_MIN_GROUPS) && return R
    end
    return 2
end

function _trmm_launch!(side::Char, uplo::Char, transa::Char, diag::Char, alpha, A, B, C,
                       m::Int, n::Int, ::Type{TAcc}, ::Val{R}) where {TAcc, R}
    left = side == 'L'
    rt, rf = _trmm_shape(R)
    P, Q = left ? (rt, rf) : (rf, rt)
    ntri  = cld(left ? m : n, rt * SYMM_WG)           # workgroups along T
    nfree = cld(left ? n : m, rf * SYMM_WG)
    lower = (uplo == 'L') == (transa == 'N')          # of op(A)
    # Real 'C' is 'T': do not compile it twice.
    trans = transa == 'C' && eltype(A) <: Real ? 'T' : transa
    trmm_kernel!(KernelAbstractions.get_backend(C), (SYMM_WG, SYMM_WG))(
        C, A, B, m, size(A, 1), n, ntri, TAcc, TAcc(alpha),
        Val(left), Val(lower), Val(trans), Val(diag == 'U'), Val(P), Val(Q);
        ndrange = (nfree * SYMM_WG, ntri * SYMM_WG))
    return C
end

"""
    TRMM_KERNEL!(side, uplo, transa, diag, alpha, A, B, C; regs=nothing) -> C

The kernel launch behind [`ptrmm!`](@ref), into a `C` that must not alias `A` or
`B`. Element types must be isbits. An all-`Float16` call accumulates in `Float32`.
Does not synchronize.

`regs` (2, 4, 8 or 16) sets the block of `C` each work-item keeps in registers: 2×2,
4×4, 8×8 (elements of at most 8 bytes) or 8×16 (at most 4). By default it follows
from the size of `C` and its element type.
"""
function TRMM_KERNEL!(side::Char, uplo::Char, transa::Char, diag::Char, alpha,
                      A::AbstractMatrix, B::AbstractMatrix, C::AbstractMatrix;
                      regs::Union{Nothing, Int} = nothing)
    m, n = _ptrmm_dims(side, uplo, transa, diag, A, B, C)
    (m == 0 || n == 0) && return C
    iszero(alpha) && return fill!(C, zero(eltype(C)))
    TAcc = _needs_wide_accum(A, B, C) ? Float32 : eltype(C)
    R = regs === nothing ?
        _trmm_regs(KernelAbstractions.get_backend(C), TAcc,
                   (side == 'L' ? (n, m) : (m, n))...) : regs
    # Larger elements would overflow the local memory and registers of a GPU.
    R in (8, 16) && sizeof(TAcc) > 64 ÷ R &&
        throw(ArgumentError("regs = $R needs elements of at most $(64 ÷ R) bytes, got $TAcc"))
    R == 2 && return _trmm_launch!(side, uplo, transa, diag, alpha, A, B, C, m, n, TAcc, Val(2))
    R == 4 && return _trmm_launch!(side, uplo, transa, diag, alpha, A, B, C, m, n, TAcc, Val(4))
    R == 8 && return _trmm_launch!(side, uplo, transa, diag, alpha, A, B, C, m, n, TAcc, Val(8))
    R == 16 && return _trmm_launch!(side, uplo, transa, diag, alpha, A, B, C, m, n, TAcc, Val(16))
    throw(ArgumentError("regs must be 2, 4, 8 or 16, got $R"))
end

"""
    ptrmm!(side, uplo, transa, diag, alpha, A, B; work=nothing) -> B

Triangular matrix-matrix multiply, in place, with the arguments of BLAS `xTRMM`:

- `side = 'L'`: `B := alpha * op(A) * B`, with `A` of size `m×m`
- `side = 'R'`: `B := alpha * B * op(A)`, with `A` of size `n×n`

`op(A)` is `A`, `transpose(A)` or `A'` for `transa = 'N'`, `'T'` or `'C'`. Only the
`uplo` triangle of `A` (`'U'` or `'L'`) is used, and with `diag = 'U'` its diagonal
is taken to be ones instead. `alpha == 0` zeroes `B` and reads neither array. `B`
must not alias `A`.

The multiply runs from a copy of `B`. Pass an array like `B` as `work` to hold it,
and save an allocation per call.

Element types must be isbits. Does not synchronize.
"""
function ptrmm!(side::Char, uplo::Char, transa::Char, diag::Char, alpha,
                A::AbstractMatrix, B::AbstractMatrix;
                work::Union{Nothing, AbstractMatrix} = nothing)
    _ptrmm_dims(side, uplo, transa, diag, A, B, work === nothing ? B : work)
    work === B && throw(ArgumentError("ptrmm!: work must not be B"))
    isempty(B) && return B
    iszero(alpha) && return fill!(B, zero(eltype(B)))
    W = work === nothing ? similar(B) : work
    W .= B
    TRMM_KERNEL!(side, uplo, transa, diag, alpha, A, W, B)
    # Frees in queue order, so after the kernel is done with it.
    work === nothing && KernelAbstractions.unsafe_free!(W)
    return B
end

"""
    ptrmm!(side, uplo, transa, diag, alpha, A, B, C) -> C

The same into a separate `C`, leaving `B` as it was. `C` must not alias `A` or `B`,
except that `C === B` is the in-place form.
"""
function ptrmm!(side::Char, uplo::Char, transa::Char, diag::Char, alpha,
                A::AbstractMatrix, B::AbstractMatrix, C::AbstractMatrix)
    C === B && return ptrmm!(side, uplo, transa, diag, alpha, A, B)
    return TRMM_KERNEL!(side, uplo, transa, diag, alpha, A, B, C)
end

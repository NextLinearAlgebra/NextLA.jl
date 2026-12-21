export symm!, SYMM_KERNEL!

# Symmetric matrix-matrix multiply, reading only the `uplo` triangle of A.
# KernelAbstractions only: no BLAS or vendor library is called.
# symm! is one launch of the tiled kernel.

# Validates and returns (m, n, k): C and B are m×n, A is k×k.
# Thwese are based on previous files, although they may not be strictly necessary.
@inline function _symm_dims(side::Char, uplo::Char, A::AbstractMatrix,
                            B::AbstractMatrix, C::AbstractMatrix)
    (side == 'L' || side == 'R') || throw(ArgumentError("Unsupported side flag `$side`"))
    (uplo == 'U' || uplo == 'L') || throw(ArgumentError("Unsupported uplo flag `$uplo`"))
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("symm!: A must be square"))
    size(B) == size(C) ||
        throw(DimensionMismatch("symm!: B has size $(size(B)) but C has size $(size(C))"))
    m, n = size(C)
    k = side == 'L' ? m : n
    size(A, 1) == k ||
        throw(DimensionMismatch("symm!: A is $(size(A)) but side='$side' needs $k×$k for C of size $(size(C))"))
    # Required by @localmem.
    isbitstype(eltype(C)) ||
        throw(ArgumentError("symm!: element type $(eltype(C)) is not isbits"))
    return m, n, k
end

# C := beta*C. beta == 0 overwrites, clearing any NaN in C.
# Full simple beta multiply via matrix scalar product.
function _symm_scale!(beta, C::AbstractMatrix)
    if iszero(beta)
        fill!(C, zero(eltype(C))) # faster than mult
    elseif !isone(beta) # not necessary to scale by 1
        C .*= beta
    end
    return C
end

# A[r, c] of the full symmetric matrix, read from the stored triangle only.
# The indices are selected, not the load, so work-items do not branch apart. 
@inline function _sym_at(A, r, c, lower::Bool)
    stored = lower ? r >= c : r <= c
    return @inbounds A[ifelse(stored, r, c), ifelse(stored, c, r)]
end

# Work-items per side of a workgroup, and the depth of a tile.
const SYMM_WG = 16

# The helpers below are separate functions because a closure inside the kernel
# would capture its reassigned locals, which allocates and does not compile for
# a GPU. Tuples of constant length stay in registers.

# Which rows (columns) of the block work-item i (j) owns: R of them, in runs of
# V = min(R, 4) adjacent ones, the runs SYMM_WG*V apart. The q-th, 0-based:
#   R = 8:  4(i-1) .+ (0:3)  and  64 + 4(i-1) .+ (0:3)
# Adjacent values in local memory, at a 16-byte-aligned start, let one 128-bit
# load (ld.shared.v4) fetch four of them; the work-items of a quarter-warp read
# 8 adjacent runs, 128 bytes, without bank conflicts.
@inline function _symm_own(i, q, ::Val{R}) where {R}
    V = min(R, 4)
    return ((q - 1) ÷ V) * SYMM_WG * V + V * (i - 1) + (q - 1) % V
end

# tile[row .+ (0:3), k]: four adjacent values, row - 1 a multiple of 4 and each
# tile column a multiple of 16 bytes long. A backend with a 128-bit local load
# adds a method for its local-memory arrays (ext/cuda/symm.jl); LLVM does not
# merge these four loads by itself.
@inline _symm_ld4(tile, row, k) = ntuple(v -> (@inbounds tile[row + v - 1, k]), Val(4))

# The R values of tile column k that belong to work-item i. Both tiles are
# stored with the block's rows (tile1) or columns (tile2) down their rows.
@inline function _symm_tile(tile, i, k, r::Val{R}) where {R}
    R < 4 && return ntuple(q -> (@inbounds tile[_symm_own(i, q, r) + 1, k]), Val(R))
    runs = ntuple(g -> _symm_ld4(tile, _symm_own(i, 4(g - 1) + 1, r) + 1, k), Val(R ÷ 4))
    return ntuple(q -> runs[(q - 1) ÷ 4 + 1][(q - 1) % 4 + 1], Val(R))
end
@inline _symm_tile_t(tile, j, k, r::Val) = _symm_tile(tile, j, k, r)

# acc += a * transpose(b), with the R×R acc stored by columns.
@inline _symm_rank1(acc::NTuple{RR}, a::NTuple{R}, b::NTuple{R}) where {RR, R} =
    ntuple(q -> (@inbounds muladd(a[(q - 1) % R + 1], b[(q - 1) ÷ R + 1], acc[q])), Val(RR))

@inline function _symm_block(acc, tile1, tile2, i, j, r::Val)
    for k in 1:SYMM_WG
        acc = _symm_rank1(acc, _symm_tile(tile1, i, k, r), _symm_tile_t(tile2, j, k, r))
    end
    return acc
end

@inline _symm_zeros(::Type{T}, ::Val{RR}) where {T, RR} = ntuple(_ -> zero(T), Val(RR))

@inline function _symm_store!(C, acc::NTuple{RR}, I0, J0, i, j, N, M, alpha, beta, r::Val{R}) where {RR, R}
    ntuple(Val(RR)) do q
        I = I0 - i + 1 + _symm_own(i, (q - 1) % R + 1, r)
        J = J0 - j + 1 + _symm_own(j, (q - 1) ÷ R + 1, r)
        if I <= N && J <= M
            v = @inbounds alpha * acc[q]
            # beta == 0 must not read C.
            @inbounds C[I, J] = iszero(beta) ? v : muladd(beta, C[I, J], v)
        end
        nothing
    end
    return nothing
end

# W[I .+ (0:3), J, gk] = v. A backend with a 128-bit global store adds a method
# (ext/cuda/symm_kernel.jl): W's rows are padded to whole blocks, so I - 1 is a
# multiple of 4 and the four rows exist.
@inline function _symm_st4!(W, I, J, gk, v::NTuple{4})
    ntuple(q -> (@inbounds W[I + q - 1, J, gk] = v[q]; nothing), Val(4))
    return nothing
end

# Split-K: the partial sum of one slice of K, unscaled, into W[:, :, gk]. W has
# a row for every row of every block (padded past N), so the runs of 4 adjacent
# rows a work-item owns go out as single stores; only columns past M are skipped.
@inline function _symm_store_partial!(W, acc::NTuple{RR}, I0, J0, i, j, N, M, gk, r::Val{R}) where {RR, R}
    if R < 4
        ntuple(Val(RR)) do q
            I = I0 - i + 1 + _symm_own(i, (q - 1) % R + 1, r)
            J = J0 - j + 1 + _symm_own(j, (q - 1) ÷ R + 1, r)
            J <= M && (@inbounds W[I, J, gk] = acc[q])
            nothing
        end
        return nothing
    end
    ntuple(Val(R * (R ÷ 4))) do u
        c = (u - 1) ÷ (R ÷ 4) + 1          # column of the R×R share
        g = (u - 1) % (R ÷ 4)              # run of 4 rows
        I = I0 - i + 1 + _symm_own(i, 4g + 1, r)
        J = J0 - j + 1 + _symm_own(j, c, r)
        q0 = (c - 1) * R + 4g
        J <= M && _symm_st4!(W, I, J, gk, (acc[q0 + 1], acc[q0 + 2], acc[q0 + 3], acc[q0 + 4]))
        nothing
    end
    return nothing
end

# With split-K the second group index runs over (block column, slice of K): the
# block columns of slice 1, then those of slice 2, and so on. Without it, gj is
# the block column and there is one slice.
@inline _symm_ngj(M, ::Val{R}) where {R} = cld(M, R * SYMM_WG)
@inline _symm_gjj(gj, M, r::Val, ::Val{split}) where {split} =
    split ? (gj - 1) % _symm_ngj(M, r) + 1 : gj
@inline _symm_gk(gj, M, r::Val, ::Val{split}) where {split} =
    split ? (gj - 1) ÷ _symm_ngj(M, r) + 1 : 1

"""Tiled matmul with A's missing triangle mirrored during the tile load.
  left:  C (N×M) = alpha * A (N×N) * B + beta * C,  K = N
  right: C (N×M) = alpha * B * A (M×M) + beta * C,  K = M
A workgroup computes an S×S block of C, S = R*SYMM_WG, and each work-item an
R×R share of it in registers. Reading local memory is the bottleneck, and R
values from each tile feed R² muladds, so the reads per muladd fall as 2/R.

The tiles are loaded with work-item (i, j) at rows (columns) i + SYMM_WG*r of the
block, so that neighbouring work-items read neighbouring addresses of A and B.
For the multiply, work-item i owns other rows: runs of 4 adjacent ones
(_symm_own; R = 8: 4(i-1) .+ (0:3) and 64 + 4(i-1) .+ (0:3)), so that on CUDA one
128-bit load (ld.shared.v4) fetches four of them (_symm_ld4): at R = 8, 4 loads
per k instead of 16. Split-K partial sums go out the same way, 4 rows per
128-bit store (_symm_st4!). Other backends do the four loads or stores one by
one.

Both tiles hold the block's rows (tile1) or columns (tile2) down their rows, k
across. tile1 is padded to S+SYMM_WG rows: the two j of a warp then store 16
banks apart, not into one. tile2 is padded by 4 rows, which keeps its columns
16-byte aligned and leaves its stores (16 work-items, k varying) 2-way in conflict.

With split (split-K), the K-tiles are cut into slices of tps tiles, a workgroup
sums over one slice only, and writes its unscaled partial sum to W[:, :, slice];
symm_reduce! then adds the slices into C. That keeps R large when C has too few
blocks to fill the device (C tall and narrow, K long).

Indices are recomputed after each @synchronize because plain locals do not
survive one on the CPU backend."""
@kernel function symm_kernel!(
    C, W, @Const(A), @Const(B), N::Int, K::Int, M::Int, tps::Int, ::Type{TAcc}, alpha, beta,
    ::Val{left}, ::Val{lower}, ::Val{R}, ::Val{split}
) where {TAcc, left, lower, R, split}

    gi, gj = @index(Group, NTuple)
    i,  j  = @index(Local, NTuple)

    tile1 = @localmem TAcc ((R + 1) * SYMM_WG, SYMM_WG)
    # Columns of the block down tile2's rows, for 128-bit reads; padded by 4 so
    # that a store's 16 work-items (i, k varying) fall in 8 banks, not one.
    tile2 = @localmem TAcc (R * SYMM_WG + 4, SYMM_WG)

    acc = @private NTuple{R * R, TAcc} 1
    @inbounds acc[1] = _symm_zeros(TAcc, Val(R * R))

    # Every workgroup runs tps iterations: the bounds of a loop holding a
    # @synchronize must not depend on the group on the CPU backend. Tiles past K
    # (in the last slice) load as zeros.
    for tt in 0:(tps - 1)
        t = (_symm_gk(gj, M, Val(R), Val(split)) - 1) * tps + tt
        I0 = (gi - 1) * R * SYMM_WG + i # tile up the matrix with representative points
        J0 = (_symm_gjj(gj, M, Val(R), Val(split)) - 1) * R * SYMM_WG + j

        k1 = t * SYMM_WG + j
        for r in 0:(R - 1) # run through all rows
            I = I0 + r * SYMM_WG # access each element within the tile row
            @inbounds tile1[i + r * SYMM_WG, j] = (I <= N && k1 <= K) ?
                TAcc(left ? _sym_at(A, I, k1, lower) : B[I, k1]) : zero(TAcc)
        end

        k2 = t * SYMM_WG + i
        for r in 0:(R - 1)
            J = J0 + r * SYMM_WG
            @inbounds tile2[j + r * SYMM_WG, i] = (J <= M && k2 <= K) ?
                TAcc(left ? B[k2, J] : _sym_at(A, k2, J, lower)) : zero(TAcc)
        end

        @synchronize

        @inbounds acc[1] = _symm_block(acc[1], tile1, tile2, i, j, Val(R))

        @synchronize
    end

    I0 = (gi - 1) * R * SYMM_WG + i
    J0 = (_symm_gjj(gj, M, Val(R), Val(split)) - 1) * R * SYMM_WG + j
    if split
        # @inline at the call: without it the store stays a call, and the
        # R² accumulators go to it through local memory.
        @inbounds @inline _symm_store_partial!(W, acc[1], I0, J0, i, j, N, M,
                                       _symm_gk(gj, M, Val(R), Val(split)), Val(R))
    else
        @inbounds @inline _symm_store!(C, acc[1], I0, J0, i, j, N, M, alpha, beta, Val(R))
    end
end

# C := alpha * sum(W, dims = 3) + beta * C, for split-K. beta == 0 does not read C.
@kernel function symm_reduce!(C, @Const(W), P::Int, alpha, beta)
    I, J = @index(Global, NTuple)
    s = @inbounds W[I, J, 1]
    for p in 2:P
        s += @inbounds W[I, J, p]
    end
    v = alpha * s
    @inbounds C[I, J] = iszero(beta) ? v : muladd(beta, C[I, J], v)
end

# Workgroups below which a GPU runs short of work and a smaller R is faster.
const SYMM_MIN_GROUPS = 256

# The largest R that keeps the device busy. R = 8 needs 64 accumulators per
# work-item, too many registers for elements over 4 bytes.
function _symm_regs(backend, ::Type{T}, m::Int, n::Int) where {T}
    rmax = sizeof(T) <= 4 && !(backend isa KernelAbstractions.CPU) ? 8 : 4 # check [that backend is a] GPU
    for R in (8, 4)
        S = R * SYMM_WG
        R <= rmax && cld(m, S) * cld(n, S) >= SYMM_MIN_GROUPS && return R
    end
    return 2
end

# A slice of split-K has at least this many K-tiles, so that loading the first
# tile and writing the partial sum stay small next to the slice's work.
const SYMM_MIN_SLICE_TILES = 8

# Slices of K for blocks of side R*SYMM_WG: enough to make SYMM_MIN_GROUPS
# workgroups, no more than K has room for. 1 means no split.
function _symm_split(m::Int, n::Int, k::Int, R::Int)
    S = R * SYMM_WG
    groups = cld(m, S) * cld(n, S)
    groups >= SYMM_MIN_GROUPS && return 1
    return max(1, min(cld(SYMM_MIN_GROUPS, groups), cld(k, SYMM_WG) ÷ SYMM_MIN_SLICE_TILES))
end

# Workgroups, after splitting K, that a GPU needs at the least (about one per SM
# on an L40S). An R that cannot reach them even split gives way to a smaller R.
const SYMM_MIN_SPLIT_GROUPS = 128

# (R, slices). On a GPU, the largest R that, with K split as far as it allows,
# still makes SYMM_MIN_SPLIT_GROUPS workgroups. On an L40S, FP32: R = 8 from
# n = 1024, R = 4 split at n = 512, where R = 8 split had too few groups. The CPU
# backend does not split.
function _symm_plan(backend, ::Type{T}, m::Int, n::Int, k::Int) where {T}
    backend isa KernelAbstractions.CPU && return (_symm_regs(backend, T, m, n), 1)
    rmax = sizeof(T) <= 4 ? 8 : 4
    for R in (8, 4)
        R <= rmax || continue
        S = R * SYMM_WG
        P = _symm_split(m, n, k, R)
        cld(m, S) * cld(n, S) * P >= SYMM_MIN_SPLIT_GROUPS && return (R, P)
    end
    return (2, _symm_split(m, n, k, 2))
end

# Registers per work-item to compile the kernel for, or nothing for the
# compiler's choice. At R = 8, FP32, ptxas takes 156: one workgroup of 256 per
# SM (65536 registers); at 128, two fit. Used where the backend can set it
# (ext/cuda/symm_kernel.jl).
_symm_maxregs(::Type{T}, R::Int) where {T} = R == 8 && sizeof(T) <= 4 ? 128 : nothing

# Launches the KernelAbstractions kernel obj. A backend that can bound the
# registers of a kernel adds a method (ext/cuda/symm_kernel.jl).
_symm_run!(obj, maxregs, args...; ndrange) = obj(args...; ndrange)

function _symm_launch!(side::Char, uplo::Char, alpha, A, B, beta, C, m::Int, n::Int,
                       ::Type{TAcc}, r::Val{R}, P::Int) where {TAcc, R}
    S = R * SYMM_WG
    k = size(A, 1)
    backend = KernelAbstractions.get_backend(C)
    # Slices of tps whole tiles; recounted so that none is empty. Without split,
    # one slice of all the tiles.
    tps = cld(cld(k, SYMM_WG), P)
    P = cld(cld(k, SYMM_WG), tps)
    split = P > 1
    # Rows padded to whole blocks, for _symm_store_partial!'s 4-row stores.
    W = split ? KernelAbstractions.allocate(backend, TAcc, cld(m, S) * S, n, P) : nothing
    # side and uplo are Vals so that each case compiles its own kernel, without the
    # loads and branches of the others.
    _symm_run!(symm_kernel!(backend, (SYMM_WG, SYMM_WG)), _symm_maxregs(TAcc, R),
        C, W, A, B, m, k, n, tps, TAcc, TAcc(alpha), TAcc(beta),
        Val(side == 'L'), Val(uplo == 'L'), r, Val(split);
        ndrange = (cld(m, S) * SYMM_WG, cld(n, S) * P * SYMM_WG))
    split && symm_reduce!(backend, (32, 8))(C, W, P, TAcc(alpha), TAcc(beta); ndrange = (m, n))
    return C
end

"""
    SYMM_KERNEL!(side, uplo, alpha, A, B, beta, C; regs=nothing, split=nothing) -> C

The kernel launch behind [`symm!`](@ref). Element types must be isbits. An
all-`Float16` call accumulates in `Float32`. Does not synchronize.

`regs` (2, 4 or 8) is the side of the block of `C` each work-item keeps in
registers; 8 needs elements of at most 8 bytes. `split` is the number of slices K
is cut into (split-K): each slice's partial sums go to a workspace of
`m×n×split` elements, which a second kernel adds into `C`. By default both follow
from the sizes and the element type: on a GPU, when `C` has too few blocks to fill
the device, K is split rather than `regs` lowered.
"""
function SYMM_KERNEL!(side::Char, uplo::Char, alpha, A::AbstractMatrix,
                      B::AbstractMatrix, beta, C::AbstractMatrix;
                      regs::Union{Nothing, Int} = nothing,
                      split::Union{Nothing, Int} = nothing)
    m, n, _ = _symm_dims(side, uplo, A, B, C)
    (m == 0 || n == 0) && return C
    iszero(alpha) && return _symm_scale!(beta, C)
    TAcc = _needs_wide_accum(A, B, C) ? Float32 : eltype(C)
    backend = KernelAbstractions.get_backend(C)
    k = size(A, 1)
    R, P = regs === nothing ? _symm_plan(backend, TAcc, m, n, k) :
           (regs, backend isa KernelAbstractions.CPU ? 1 : _symm_split(m, n, k, regs))
    split === nothing || (P = split)
    P >= 1 || throw(ArgumentError("split must be at least 1, got $P"))
    # The tiles would take 64 KiB of local memory, more than GPUs allow.
    R == 8 && sizeof(TAcc) > 8 &&
        throw(ArgumentError("regs = 8 needs elements of at most 8 bytes, got $TAcc"))
    R == 2 && return _symm_launch!(side, uplo, alpha, A, B, beta, C, m, n, TAcc, Val(2), P)
    R == 4 && return _symm_launch!(side, uplo, alpha, A, B, beta, C, m, n, TAcc, Val(4), P)
    R == 8 && return _symm_launch!(side, uplo, alpha, A, B, beta, C, m, n, TAcc, Val(8), P)
    throw(ArgumentError("regs must be 2, 4 or 8, got $R"))
end

"""
    symm!(side, uplo, alpha, A, B, beta, C) -> C

Symmetric matrix-matrix multiply, in place, for `m×n` `B` and `C`:

- `side = 'L'`: `C := alpha * A * B + beta * C`, with `A` of size `m×m`
- `side = 'R'`: `C := alpha * B * A + beta * C`, with `A` of size `n×n`

Only the `uplo` triangle of `A` (`'U'` or `'L'`) is read. `alpha == 0` reads
neither `A` nor `B`; `beta == 0` overwrites `C` without reading it. `C` must not
alias `A` or `B`. Complex `A` is symmetric, not Hermitian.

Element types must be isbits. Does not synchronize.
"""
function symm!(side::Char, uplo::Char, alpha, A::AbstractMatrix,
               B::AbstractMatrix, beta, C::AbstractMatrix)
    return SYMM_KERNEL!(side, uplo, alpha, A, B, beta, C)
end
# Kernel backends: who executes the level-3 kernels an algorithm is built from.
#
# The recursive drivers in this package (potrf_recursive!, and the GEMM / SYRK /
# TRSM they are assembled from) were written against one implicit kernel
# provider: BLAS on the CPU and the vendor library on a GPU, reached through
# gemm!, syrk!, unified_rectrxm! and potrf!. This file makes that provider an
# explicit, optional argument, so that the same algorithm can be run with a
# different set of kernels and the two compared with nothing else changed.
#
#   DefaultKernels    the path the package always took. Nothing is rerouted:
#                     its methods call the existing entry points verbatim.
#   PortableKernels   the KernelAbstractions kernels in src/gemm/matmul.jl,
#                     src/syrk/syrk_kernel.jl and src/trsm/, on any backend.
#   CuTileKernels     tile kernels compiled to NVIDIA Tile IR by cuTile.jl.
#                     Only the configuration lives here; the kernels are in
#                     ext/NextLAcuTileExt.jl, loaded when CUDA.jl and cuTile.jl
#                     both are. NVIDIA only: there is no Tile IR for other
#                     vendors, and the methods are typed on CuArray.
#   LevelKernels      one backend per recursion level, for mixed precision
#                     across the levels of a recursive factorization.
#
# The backend is the first positional argument of a kernel call,
#
#     gemm!(kb, transA, transB, alpha, A, B, beta, C)
#     syrk!(kb, uplo, trans, alpha, A, beta, C)
#     trsm!(kb, side, uplo, transa, diag, alpha, A, B)
#
# which adds methods beside the existing ones (they differ in arity) and
# overwrites none. potrf_recursive! takes it as the `kernels` keyword.

export AbstractKernelBackend, DefaultKernels, PortableKernels, CuTileKernels, LevelKernels
export kernels_at, CUTILE_PRECISIONS

"""
    AbstractKernelBackend

Supertype of the kernel providers a NextLA algorithm can be run with. See
[`DefaultKernels`](@ref), [`PortableKernels`](@ref), [`CuTileKernels`](@ref) and
[`LevelKernels`](@ref).
"""
abstract type AbstractKernelBackend end

"""
    DefaultKernels()

The kernels NextLA uses when none are named: BLAS/LAPACK on the CPU and the
vendor library on a GPU (cuBLAS/cuSOLVER on CUDA), through `gemm!`, `gemmEx!`,
`syrk!`, `unified_rectrxm!` and `potrf!`.
"""
struct DefaultKernels <: AbstractKernelBackend end

"""
    PortableKernels()

NextLA's own KernelAbstractions kernels (`GEMM_ADD!`, `SYRK_KERNEL!`, the
recursive TRSM of `src/trsm/`), which need no vendor library. The Cholesky leaf
still goes to [`potrf!`](@ref): the portable unblocked kernel zeroes the
opposite triangle, which `potrf_recursive!` promises to leave alone.
"""
struct PortableKernels <: AbstractKernelBackend end

"""
    CUTILE_PRECISIONS

The precision modes a [`CuTileKernels`](@ref) backend accepts.

| mode | operand storage | operands fed to the multiply | accumulator | tensor cores |
|:-----|:----------------|:-----------------------------|:------------|:-------------|
| `:fp64`   | `Float64` | `Float64` | `Float64` | no |
| `:fp32`   | `Float32` | `Float32` | `Float32` | no |
| `:tf32`   | `Float32` | `TFloat32`: the mantissa truncated to 10 bits | `Float32` | yes |
| `:tf32x3` | `Float32` | three `TFloat32` products, see below | `Float32` | yes |
| `:fp16`   | `Float16`, or `Float32` rounded to nearest `Float16` in the kernel | `Float16` | `Float32` | yes |
| `:native` | any of the above | `:fp64`, `:fp32` or `:fp16` by storage type | | |

`:tf32x3` splits each operand element `x` into `xh = TF32(x)` and
`xl = TF32(x - xh)` (the subtraction is exact in `Float32`) and accumulates
`ah*bh + ah*bl + al*bh`; the `al*bl` term is omitted.

The result is rounded once, to the element type of the destination, on store.
"""
const CUTILE_PRECISIONS = (:native, :fp64, :fp32, :tf32, :tf32x3, :fp16)

"""
    CuTileKernels(; precision=:native, tile=(0, 0, 0), flush=-1, leaf=32, block=0,
                    trsm_leaf=:invert, potrf_leaf=:tile)

GEMM, SYRK, TRSM and the Cholesky leaf as cuTile.jl tile kernels. Requires
`using CUDA, cuTile`; operands must be `CuArray`s (or contiguous views of them)
of `Float16`, `Float32` or `Float64`. NVIDIA GPUs of compute capability 8.0 or
newer only.

- `precision`: one of [`CUTILE_PRECISIONS`](@ref). A mode the operand types
  cannot serve throws `ArgumentError`; nothing is substituted.
- `tile = (tm, tn, tk)`: output tile `tm × tn` and the tile length `tk` along
  the contracted dimension. A zero takes the tuned default for the precision.
- `flush`: the number of `tk`-tiles a tensor-core partial sum collects before it
  is added to the running sum with an ordinary IEEE addition. `0` accumulates
  everything in the tensor-core accumulator. `-1` takes the default (`1`).
- `tile = (tm, tn, tk)` left at zero also lets the backend pick smaller tiles
  for small operands, where the tuned ones would leave most of the GPU idle.
- `leaf`: the order of the diagonal blocks that a single thread block factors
  or inverts, held in one tile. A power of two between 16 and 128.
- `block`: the order below which the Cholesky recursion stops and a blocked,
  left-looking factorization takes over (two launches per `leaf` columns), and
  the order of the diagonal blocks whose inverses the triangular solve
  multiplies by. A power of two, at least `leaf`; `0` takes the default (256).
- `trsm_leaf`: how the diagonal blocks of a triangular solve are handled.
  `:invert` (default) inverts every `leaf` block in the accumulator type (IEEE
  arithmetic), assembles the inverses of the `block`-order diagonal blocks from
  them with one batched launch pair per doubling, and solves with a block by
  one tile product; the whole solve is then multiplications. It is the faster
  of the two and, like every inverse-based triangular solve, is backward
  stable only as far as the diagonal blocks are well conditioned.
  `:substitute` recurses down to `leaf` and substitutes there.
- `potrf_leaf`: `:tile` factors with tile kernels throughout, `:vendor` stops
  the recursion at the `block_size` passed to `potrf_recursive!` and hands the
  diagonal blocks to [`potrf!`](@ref) (cuSOLVER).
"""
struct CuTileKernels <: AbstractKernelBackend
    precision::Symbol
    tile::NTuple{3,Int}
    flush::Int
    leaf::Int
    block::Int
    trsm_leaf::Symbol
    potrf_leaf::Symbol
    function CuTileKernels(precision::Symbol, tile::NTuple{3,Int}, flush::Int, leaf::Int,
                           block::Int, trsm_leaf::Symbol, potrf_leaf::Symbol)
        precision in CUTILE_PRECISIONS ||
            throw(ArgumentError("precision must be one of $CUTILE_PRECISIONS, got :$precision"))
        all(>=(0), tile) || throw(ArgumentError("tile sizes must be non-negative, got $tile"))
        flush >= -1 || throw(ArgumentError("flush must be -1, 0 or positive, got $flush"))
        # A power of two keeps every leaf of the power-of-two recursion on a
        # multiple of `leaf`, which is what lets one launch invert them all.
        (ispow2(leaf) && 16 <= leaf <= 128) ||
            throw(ArgumentError("leaf must be a power of two between 16 and 128, got $leaf"))
        (block == 0 || (ispow2(block) && block >= leaf)) || throw(ArgumentError(
            "block must be 0 or a power of two no smaller than leaf, got $block"))
        trsm_leaf in (:substitute, :invert) ||
            throw(ArgumentError("trsm_leaf must be :substitute or :invert, got :$trsm_leaf"))
        potrf_leaf in (:tile, :vendor) ||
            throw(ArgumentError("potrf_leaf must be :tile or :vendor, got :$potrf_leaf"))
        return new(precision, tile, flush, leaf, block, trsm_leaf, potrf_leaf)
    end
end

CuTileKernels(; precision::Symbol=:native, tile::NTuple{3,Integer}=(0, 0, 0), flush::Integer=-1,
              leaf::Integer=32, block::Integer=0, trsm_leaf::Symbol=:invert,
              potrf_leaf::Symbol=:tile) =
    CuTileKernels(precision, Int.(tile), Int(flush), Int(leaf), Int(block), trsm_leaf, potrf_leaf)

"""
    LevelKernels(k0, k1, ...)

One kernel backend per recursion level: `k0` at the top level of a recursive
factorization (the largest panel solve and trailing update), `k1` one level
down, and the last one for every deeper level and for the leaves.

    LevelKernels(CuTileKernels(precision=:tf32), CuTileKernels(precision=:fp32))

runs the top-level TRSM and SYRK of `potrf_recursive!` in TF32 and everything
below in FP32.
"""
struct LevelKernels{K<:Tuple{Vararg{AbstractKernelBackend}}} <: AbstractKernelBackend
    levels::K
    function LevelKernels(levels::K) where {K<:Tuple{Vararg{AbstractKernelBackend}}}
        isempty(levels) && throw(ArgumentError("LevelKernels needs at least one backend"))
        any(k -> k isa LevelKernels, levels) &&
            throw(ArgumentError("LevelKernels cannot be nested"))
        return new{K}(levels)
    end
end
LevelKernels(levels::AbstractKernelBackend...) = LevelKernels(levels)

"""
    kernels_at(kb, level) -> AbstractKernelBackend

The backend `kb` uses at recursion depth `level` (0 at the top).
"""
@inline kernels_at(kb::AbstractKernelBackend, ::Integer) = kb
@inline kernels_at(kb::LevelKernels, level::Integer) =
    kb.levels[clamp(level + 1, 1, length(kb.levels))]

# The backend the leaves run on: the deepest one.
@inline _leaf_kernels(kb::AbstractKernelBackend) = kb
@inline _leaf_kernels(kb::LevelKernels) = last(kb.levels)

# ── DefaultKernels: the existing entry points, called as they always were ──────

"""
    gemm!(kb::AbstractKernelBackend, transA, transB, alpha, A, B, beta, C) -> C

`C := alpha * op(A) * op(B) + beta * C` with the kernels of `kb`.
"""
function gemm!(::DefaultKernels, transA::Char, transB::Char, alpha::Number, A::AbstractMatrix,
               B::AbstractMatrix, beta::Number, C::AbstractMatrix)
    TA, TB, TC = eltype(A), eltype(B), eltype(C)
    if TA == TB == TC && TC in (Float32, Float64, ComplexF32, ComplexF64)
        return gemm!(transA, transB, alpha, A, B, beta, C)
    end
    # Narrow storage accumulates in at least Float32, as recgemm! does.
    return gemmEx!(transA, transB, alpha, A, B, beta, C;
                   compute_type=promote_type(TA, TB, Float32))
end

"""
    syrk!(kb::AbstractKernelBackend, uplo, trans, alpha, A, beta, C) -> C

`C := alpha * op(A) * op(A)ᵀ + beta * C` on the `uplo` triangle of `C`, with the
kernels of `kb`. The other triangle is not written.
"""
function syrk!(::DefaultKernels, uplo::Char, trans::Char, alpha::Number, A::AbstractMatrix,
               beta::Number, C::AbstractMatrix)
    if eltype(A) == Float16
        # No vendor SYRK takes Float16; recsyrk! is the package's answer.
        trans == 'N' || throw(ArgumentError("Float16 syrk! supports trans = 'N' only"))
        recsyrk!(alpha, A, beta, C; uplo=uplo)
        return C
    end
    return syrk!(uplo, trans, alpha, A, beta, C)
end

"""
    trsm!(kb::AbstractKernelBackend, side, uplo, transa, diag, alpha, A, B) -> B

Triangular solve `op(A) * X = alpha * B` (`side = 'L'`) or `X * op(A) = alpha * B`
(`'R'`), `B` overwritten with `X`, with the kernels of `kb`.
"""
trsm!(::DefaultKernels, side::Char, uplo::Char, transa::Char, diag::Char, alpha::Number,
      A::AbstractMatrix, B::AbstractMatrix) =
    unified_rectrxm!(side, uplo, transa, diag, alpha, 'S', A, B)

# ── PortableKernels: the KernelAbstractions kernels ───────────────────────────

function gemm!(::PortableKernels, transA::Char, transB::Char, alpha::Number, A::AbstractMatrix,
               B::AbstractMatrix, beta::Number, C::AbstractMatrix)
    _gemm_dims(transA, transB, A, B, C)
    # The KA kernel only accumulates into C, so beta is applied first.
    if iszero(beta)
        fill!(C, zero(eltype(C)))
    elseif !isone(beta)
        C .*= eltype(C)(beta)
    end
    iszero(alpha) && return C
    return GEMM_ADD!(_gemm_op(transA, A), _gemm_op(transB, B), C, alpha)
end

syrk!(::PortableKernels, uplo::Char, trans::Char, alpha::Number, A::AbstractMatrix,
      beta::Number, C::AbstractMatrix) = SYRK_KERNEL!(uplo, trans, alpha, A, beta, C)

# invoke: on CUDA and AMDGPU the extensions add a vendor method for dense
# device matrices, and the portable recursion is the method they shadow.
trsm!(::PortableKernels, side::Char, uplo::Char, transa::Char, diag::Char, alpha::Number,
      A::AbstractMatrix, B::AbstractMatrix) =
    invoke(unified_rectrxm!,
           Tuple{Char,Char,Char,Char,Number,Char,AbstractMatrix,AbstractMatrix},
           side, uplo, transa, diag, alpha, 'S', A, B)

# ── CuTileKernels: implemented in ext/NextLAcuTileExt.jl ───────────────────────

_cutile_unavailable(op) = throw(ArgumentError(
    "$op with CuTileKernels needs the NextLAcuTileExt extension: load CUDA.jl and cuTile.jl " *
    "(`using CUDA, cuTile`) and pass CuArray operands of Float16, Float32 or Float64. " *
    "cuTile targets NVIDIA GPUs only; use DefaultKernels() or PortableKernels() elsewhere."))

gemm!(::CuTileKernels, ::Char, ::Char, ::Number, ::AbstractMatrix, ::AbstractMatrix, ::Number,
      ::AbstractMatrix) = _cutile_unavailable("gemm!")
syrk!(::CuTileKernels, ::Char, ::Char, ::Number, ::AbstractMatrix, ::Number, ::AbstractMatrix) =
    _cutile_unavailable("syrk!")
trsm!(::CuTileKernels, ::Char, ::Char, ::Char, ::Char, ::Number, ::AbstractMatrix,
      ::AbstractMatrix) = _cutile_unavailable("trsm!")

# ── LevelKernels outside a recursion: the top-level backend ───────────────────

gemm!(kb::LevelKernels, args...) = gemm!(kernels_at(kb, 0), args...)
syrk!(kb::LevelKernels, args...) = syrk!(kernels_at(kb, 0), args...)
trsm!(kb::LevelKernels, args...) = trsm!(kernels_at(kb, 0), args...)

# ── Hooks of the recursive Cholesky ───────────────────────────────────────────
#
# potrf_recursive! is the algorithm; these four are everything in it that
# touches a kernel. A backend customises the factorization by adding methods
# here and nowhere else.

# The largest block a backend's leaf can factor.
@inline _potrf_block_size(::AbstractKernelBackend, block_size::Integer) = Int(block_size)

# Per-factorization state. `nothing` for backends whose leaf reports at once.
@inline _potrf_context(::AbstractKernelBackend, A, block_size::Integer) = nothing
@inline _potrf_finish!(::AbstractKernelBackend, ::Nothing) = nothing

# Factor a leaf. `offset` is where it starts in the caller's matrix.
function _potrf_leaf!(::AbstractKernelBackend, uplo::Char, A, offset::Int, ctx)
    _, info = potrf!(uplo, A)
    info > 0 && throw(LinearAlgebra.PosDefException(offset + Int(info)))
    return A
end

# Panel solve: L21 := A21 * L11⁻ᵀ (lower) or U12 := U11⁻ᵀ * A12 (upper). `offset`
# is where A11 starts in the caller's matrix and `ctx` the factorization state,
# for a backend that keeps something about the factored leaves.
function _potrf_panel!(kb::AbstractKernelBackend, uplo::Char, A11, P, offset::Int, ctx)
    if uplo == 'L'
        trsm!(kb, 'R', 'L', 'T', 'N', one(eltype(A11)), A11, P)
    else
        trsm!(kb, 'L', 'U', 'T', 'N', one(eltype(A11)), A11, P)
    end
    return P
end

# Trailing update: A22 -= L21 * L21ᵀ (lower) or A22 -= U12ᵀ * U12 (upper).
function _potrf_update!(kb::AbstractKernelBackend, uplo::Char, P, A22)
    T = eltype(A22)
    if uplo == 'L'
        syrk!(kb, 'L', 'N', -one(T), P, one(T), A22)
    else
        syrk!(kb, 'U', 'T', -one(T), P, one(T), A22)
    end
    return A22
end

# The default update is the code potrf_recursive! always ran, kept as it was:
# a vendor SYRK, and recsyrk! for half precision, which no vendor SYRK takes.
function _potrf_update!(::DefaultKernels, uplo::Char, P, A22)
    if uplo == 'L'
        if eltype(P) == Float16
            recsyrk!(-1.0, P, 1.0, A22)
        else
            syrk!('L', 'N', -one(eltype(A22)), P, one(eltype(A22)), A22)
        end
    else
        if eltype(P) == Float16
            recsyrk!(-1.0, copy(transpose(P)), 1.0, A22; uplo='U')
        else
            syrk!('U', 'T', -one(eltype(A22)), P, one(eltype(A22)), A22)
        end
    end
    return A22
end

"""
    potrf!(kb::AbstractKernelBackend, uplo, A) -> (A, info)

Unblocked Cholesky of one leaf-sized matrix with the kernels of `kb`. For
[`CuTileKernels`](@ref) the order of `A` may not exceed its `leaf`.
"""
potrf!(::AbstractKernelBackend, uplo::Char, A::AbstractMatrix) = potrf!(uplo, A)
potrf!(::CuTileKernels, ::Char, ::AbstractMatrix) = _cutile_unavailable("potrf!")

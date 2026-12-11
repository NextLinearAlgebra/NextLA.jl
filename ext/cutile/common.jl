# Shared pieces of the cuTile backend: precision modes, tile-size defaults, and
# the tile product every kernel is built on.

const CuMat{T} = CUDA.StridedCuMatrix{T}
const TileReal = Union{Float16,Float32,Float64}

# ── Precision modes ───────────────────────────────────────────────────────────
#
# A mode fixes, per operand, the conversion applied to a loaded tile before it
# is multiplied, and the type the products are accumulated in.
#
#   :keep   the tile as stored                       (Float64, Float32, Float16)
#   :tf32   Float32 -> TFloat32. Measured on tileiras 13.5 / sm_120 this zeroes
#           the low 13 mantissa bits (truncation), it does not round to nearest.
#   :f16    Float32 -> Float16, round to nearest even

@inline _cvt(::Val{:keep}, x) = x
@inline _cvt(::Val{:tf32}, x) = convert(ct.Tile{ct.TFloat32}, x)
@inline _cvt(::Val{:f16}, x) = convert(ct.Tile{Float16}, x)

_native_precision(::Type{Float64}) = :fp64
_native_precision(::Type{Float32}) = :fp32
_native_precision(::Type{Float16}) = :fp16

# Resolve `precision` against the operand types. Returns the mode, the
# per-operand conversions and the accumulator type, or throws: a mode the
# operands cannot serve is an error, never a silent substitution.
function _resolve(precision::Symbol, ::Type{TA}, ::Type{TB}, ::Type{TC}) where {TA,TB,TC}
    all(T -> T <: TileReal, (TA, TB, TC)) || throw(ArgumentError(
        "CuTileKernels supports Float16, Float32 and Float64 operands; got $TA, $TB -> $TC"))
    mode = precision === :native ? _native_precision(promote_type(TA, TB)) : precision
    unsupported() = throw(ArgumentError(
        "CuTileKernels precision :$mode does not support operands $TA, $TB -> $TC"))
    if mode === :fp64
        TA === TB === TC === Float64 || unsupported()
        return mode, :keep, :keep, Float64
    elseif mode === :fp32
        TA === TB === Float32 && TC in (Float32, Float16) || unsupported()
        return mode, :keep, :keep, Float32
    elseif mode === :tf32 || mode === :tf32x3
        TA === TB === Float32 && TC === Float32 || unsupported()
        return mode, :tf32, :tf32, Float32
    elseif mode === :fp16
        TA in (Float16, Float32) && TB in (Float16, Float32) && TC in (Float16, Float32) ||
            unsupported()
        return mode, (TA === Float16 ? :keep : :f16), (TB === Float16 ? :keep : :f16), Float32
    end
    throw(ArgumentError("unknown CuTileKernels precision :$mode"))
end

# ── Array layouts ─────────────────────────────────────────────────────────────
#
# cuTile compiles a kernel per array *layout*: the pointer alignment (any power
# of two up to 128 bytes), the divisibility of each dimension (2, 4, 8 or 16)
# and of each stride. A recursive algorithm hands the same kernel hundreds of
# views that differ in exactly those facts, and left alone that is a
# compilation, about a second each, for nearly every one of them: the first
# Cholesky of a 2049-order matrix spent 10 to 30 s compiling.
#
# So the layout is coarsened before launch to two classes per array:
#
#   aligned     the pointer is 16-byte aligned and both dimensions are
#               multiples of 16
#   general     nothing is assumed beyond the element size
#
# Measured on a 4096³ TF32 GEMM (RTX 5090): the general layout costs 25%
# (1.78 ms against 1.42 ms); 128-byte alignment over 16-byte gains nothing.
# Matrices whose order and leading dimension are multiples of 16 put every
# block of a recursion in the aligned class; other sizes run their edge blocks
# in the general one. Every claim made is true of the array, only weaker than
# what cuTile would have derived, so this trades a little specialization for a
# bounded number of kernels and never correctness.
#
# The conversion runs on every launch, and a recursive factorization makes
# thousands of them, so the common case builds one of four concrete types by
# branching, without the run-time type construction cuTile's own conversion
# does (measured at 5 us per array, against a 13 us launch).
@generated function _tilearray_type(::Type{T}, ::Val{aligned}, ::Val{ld16}) where {T,aligned,ld16}
    q = 16 ÷ sizeof(T)
    spec = ct.ArraySpec{2}(aligned ? 16 : sizeof(T), true, (0, ld16 ? q : 0),
                           aligned ? (16, 16) : (0, 0), false, (false, false))
    return ct.TileArray{T,2,Int32,spec}
end

function _ta(A::CuMat{T}, may_align::Bool=true) where {T}
    m, n = size(A)
    s1, s2 = strides(A)
    # Rare layouts (a singleton dimension, a strided first dimension, 64-bit
    # extents) take the general conversion.
    if m <= 1 || n <= 1 || s1 != 1 || (m - 1) + (n - 1) * s2 > typemax(Int32)
        return _ta_general(A, may_align)
    end
    p = reinterpret(Ptr{T}, pointer(A))
    sz = (Int32(m), Int32(n))
    st = (Int32(1), Int32(s2))
    aligned = may_align & (UInt(p) & 0x0f == 0) & (m & 15 == 0) & (n & 15 == 0)
    ld16 = (s2 * sizeof(T)) & 15 == 0
    if aligned
        return ld16 ? _tilearray_type(T, Val(true), Val(true))(p, sz, st) :
                      _tilearray_type(T, Val(true), Val(false))(p, sz, st)
    else
        return ld16 ? _tilearray_type(T, Val(false), Val(true))(p, sz, st) :
                      _tilearray_type(T, Val(false), Val(false))(p, sz, st)
    end
end

# One layout for everything dense and column-major: no alignment, no
# divisibility. For the kernels that are expensive to compile and gain nothing
# from knowing more (the in-register factorizations of leaf.jl), so that each
# is compiled once per element type instead of once per layout class.
function _ta_plain(A::CuMat{T}) where {T}
    m, n = size(A)
    s1, s2 = strides(A)
    if m <= 1 || n <= 1 || s1 != 1 || (m - 1) + (n - 1) * s2 > typemax(Int32)
        return _ta_general(A, false)
    end
    return _tilearray_type(T, Val(false), Val(false))(
        reinterpret(Ptr{T}, pointer(A)), (Int32(m), Int32(n)), (Int32(1), Int32(s2)))
end

function _ta_general(A::CuMat{T}, may_align::Bool=true) where {T}
    ta = ct.TileArray(A)
    s = ct.array_spec(ta)
    aligned = may_align && s.alignment >= 16 && all(>=(16), s.shape_div_by)
    spec = ct.ArraySpec{2}(aligned ? 16 : sizeof(T), s.contiguous, s.stride_div_by,
                           aligned ? (16, 16) : (0, 0), s.may_alias_internally, s.singleton)
    return ct.TileArray{T,2,ct.indextype(ta),spec}(ta.ptr, ta.sizes, ta.strides)
end

# ── Launching ─────────────────────────────────────────────────────────────────
#
# `@cuda backend=cuTile` looks the compiled kernel up on every launch, which
# was measured at 7 of the 12 us a launch costs on the host. A factorization
# is thousands of launches of a dozen kernels, so the kernel objects are kept
# here, keyed by context and signature, and called directly.
const _KERNELS = Dict{Tuple{CUDA.CuContext,DataType},Any}()
const _KERNELS_LOCK = ReentrantLock()

@inline function _launch(f::F, blocks, args::Vararg{Any,N}) where {F,N}
    cargs = map(ct.cuTileconvert, args)
    key = (CUDA.context(), Tuple{F,map(Core.Typeof, cargs)...})
    kernel = lock(_KERNELS_LOCK) do
        get(_KERNELS, key, nothing)
    end
    if kernel === nothing
        kernel = @cuda backend=cuTile launch=false f(args...)
        lock(_KERNELS_LOCK) do
            _KERNELS[key] = kernel
        end
    end
    kernel(cargs...; blocks=blocks)
    return nothing
end

# ── Tile sizes ────────────────────────────────────────────────────────────────
#
# (tm, tn, tk): the output tile and the tile length along the contracted
# dimension. cuTile has no autotuner; these are the fastest of the sweep in the
# TICL project (nextla_cutile/benchmarks/tune_tiles*.jl) on an RTX 5090
# (sm_120, tileiras 13.5), 4096³ GEMM, median of 15 runs:
#
#   :tf32    (64, 128, 32)   106 TFLOPS   ((128, 128, 32): 95, (128, 256, 16): 28)
#   :tf32x3  (64,  64, 32)    38 TFLOPS   ((128, 128, 32): 30, (128, 128, 64): 10)
#   :fp16    (64, 128, 64)   206 TFLOPS on Float16 storage, 129 on Float32 storage
#   :fp32    (128, 64,  8)    24 TFLOPS   ((64, 64, 32): 8.8); no tensor cores
#   :fp64    (32,  32, 32)   1.75 TFLOPS  (flat across tiles)
#
# The spread is large -- a factor of 4 to 9 between the best and the worst
# tile of a mode -- and the optimum is specific to the architecture and the
# compiler version, so other GPUs will want their own sweep.
function _default_tile(mode::Symbol)
    mode === :fp64 && return (32, 32, 32)
    mode === :fp32 && return (128, 64, 8)
    mode === :tf32 && return (64, 128, 32)
    mode === :tf32x3 && return (64, 64, 32)
    mode === :fp16 && return (64, 128, 64)
    throw(ArgumentError("unknown CuTileKernels precision :$mode"))
end

# Those tiles suit large products. A factorization is mostly small ones, and
# there a large tile leaves the GPU idle: a 128 × 128 output is two thread
# blocks of (64, 128). The sweep over operand sizes (tune_tiles_sizes.jl, same
# GPU) gives, by the area m * n of the output:
#
#   :tf32              up to 256²: (32, 32, 32), 12-13 us against 17-20;
#                      up to 512²: (64, 32, 32), 17 us against 26
#   :fp16              up to 512²: (32, 32, 16) (see below)
#   :tf32x3            (32, 32, 32) at every size measured (80 us against 86
#                      at 1024³, 507 against 523 at 2048³)
#   :fp32, :fp64       up to 256²: (16, 16, 8), 15-23 us against 27-41 (:fp32);
#   :fp32              up to 512²: (32, 64, 8), 54 us against 70
#
# Above 512² the defaults were the fastest or within 5% of it for every shape
# measured, thin and wide ones included.
function _sized_tile(mode::Symbol, m::Int, n::Int)
    area = m * n
    if mode === :tf32x3
        return area <= 2048 * 2048 ? (32, 32, 32) : (64, 64, 32)
    elseif mode === :fp16
        # Not (32, 32, 32): with that tile, Float32 storage, a transposed second
        # operand and more than one tk-tile, the kernel tileiras 13.5.37
        # produces returns wrong products (relative error 0.2 to 0.9). The
        # same source is correct for every other tile and mode tested, so the
        # shape is avoided rather than explained.
        area <= 512 * 512 && return (32, 32, 16)
    elseif mode === :tf32
        area <= 256 * 256 && return (32, 32, 32)
        area <= 512 * 512 && return (64, 32, 32)
    elseif mode === :fp32
        area <= 256 * 256 && return (16, 16, 8)
        area <= 512 * 512 && return (32, 64, 8)
    elseif mode === :fp64
        area <= 256 * 256 && return (16, 16, 8)
    end
    return _default_tile(mode)
end

# Hopper (sm_90) has its own table. The same sweeps on an H100 NVL (tileiras
# 13.5.37; TICL nextla_cutile/results/raw_h100/tune_tiles*.csv) found the RTX
# 5090 shapes far from best for large products there:
#
#   :tf32    (64, 256, 128)  166 TFLOPS against 92 for (64, 128, 32), 4096³
#   :tf32x3  (64, 128,  32)   47 TFLOPS against 21 for (64,  64, 32)
#   :fp16    (64, 128, 128)  297 TFLOPS against 207 for (64, 128, 64)
#   :fp64    (64,  64,  32)   21 TFLOPS against 14 for (32,  32, 32)
#
# and, by output area, (64, 128, 64) for :tf32 and :fp16 and (64, 128, 32) for
# :tf32x3 from 1024² to 2048². Small products keep the RTX 5090 shapes, which
# were also the fastest of those swept on the H100 (and :fp16 keeps the
# (32, 32, 16) workaround). :fp32 is unchanged: its default was not in the
# H100 large-size sweep.
function _sized_tile_sm90(mode::Symbol, m::Int, n::Int)
    area = m * n
    if mode === :tf32
        area <= 256 * 256 && return (32, 32, 32)
        area <= 512 * 512 && return (64, 32, 32)
        area <= 2048 * 2048 && return (64, 128, 64)
        return (64, 256, 128)
    elseif mode === :tf32x3
        area <= 256 * 256 && return (32, 32, 32)
        area <= 512 * 512 && return (64, 32, 32)
        return (64, 128, 32)
    elseif mode === :fp16
        area <= 512 * 512 && return (32, 32, 16)
        area <= 2048 * 2048 && return (64, 128, 64)
        return (64, 128, 128)
    elseif mode === :fp64
        area <= 256 * 256 && return (16, 16, 8)
        area <= 512 * 512 && return (64, 32, 8)
        return (64, 64, 32)
    end
    return _sized_tile(mode, m, n)
end

# Whether the current device is Hopper, cached per device: _tile runs on every
# launch.
const _IS_SM90 = Dict{CUDA.CuDevice,Bool}()
function _is_sm90()
    dev = CUDA.device()
    return get!(_IS_SM90, dev) do
        cap = CUDA.capability(dev)
        cap.major == 9
    end
end

# The tile of an m × n output; an entry of `kb.tile` that is not 0 overrides it.
function _tile(kb::CuTileKernels, mode::Symbol, m::Int, n::Int)
    d = _is_sm90() ? _sized_tile_sm90(mode, m, n) : _sized_tile(mode, m, n)
    return ntuple(i -> kb.tile[i] == 0 ? d[i] : kb.tile[i], 3)
end

# The tensor-core accumulator is not an IEEE round-to-nearest sum: with
# operands that are exact in the tensor-core format, its error still grows with
# the number of accumulated tiles (measured 2e-6 at K = 1024 and 2e-5 at
# K = 8192, relative, against 2e-7 for IEEE Float32). Flushing the partial sum
# into an ordinary Float32 sum every `flush` tiles removes that growth. Modes
# that do not use tensor cores have nothing to flush.
_flush(kb::CuTileKernels, mode::Symbol) =
    mode in (:fp64, :fp32) ? 0 : (kb.flush == -1 ? 1 : kb.flush)

# ── Operand tiles ─────────────────────────────────────────────────────────────
#
# Tile (r, c) of op(X), of shape sr × sc, zero-padded past the edge. For a
# transposed operand the tile is loaded from X in X's own orientation and
# transposed in registers: loading through a transposed view of the array
# walks memory against its stride and was measured 1.5x slower on a 4096³ TF32
# GEMM (2.24 ms against 1.42 ms, RTX 5090).
@inline _load_op(X, ::Val{false}, r, c, sr::Int, sc::Int) =
    ct.load(X; index=(r, c), shape=(sr, sc), padding_mode=ct.PaddingMode.Zero)
@inline _load_op(X, ::Val{true}, r, c, sr::Int, sc::Int) =
    transpose(ct.load(X; index=(c, r), shape=(sc, sr), padding_mode=ct.PaddingMode.Zero))

# Number of tk-tiles along the contracted dimension of op(A), A being m × k.
@inline _num_k(A, ::Val{false}, tm::Int, tk::Int) = ct.num_tiles(A, 2, (tm, tk))
@inline _num_k(A, ::Val{true}, tm::Int, tk::Int) = ct.num_tiles(A, 1, (tk, tm))

# One tensor-core (or FMA) product of two operand tiles, added to `z`, in the
# accumulator type. 3xTF32: with xh = TF32(x) and xl = TF32(x - xh), where
# x - xh is exact in Float32, a*b is approximated by ah*bh + ah*bl + al*bh;
# al*bl, of relative size 2^-22, is dropped. The two small products are summed
# apart from the large one and joined to it by an IEEE addition.
@inline _prod1(::Val{ca}, ::Val{cb}, ::Val{false}, a, b, z) where {ca,cb} =
    muladd(_cvt(Val(ca), a), _cvt(Val(cb), b), z)
@inline function _prod1(::Val{:tf32}, ::Val{:tf32}, ::Val{true}, a, b, z)
    ah = convert(ct.Tile{ct.TFloat32}, a)
    bh = convert(ct.Tile{ct.TFloat32}, b)
    al = convert(ct.Tile{ct.TFloat32}, a - convert(ct.Tile{Float32}, ah))
    bl = convert(ct.Tile{ct.TFloat32}, b - convert(ct.Tile{Float32}, bh))
    return muladd(ah, bl, muladd(al, bh, z)) + muladd(ah, bh, z)
end

# ── The tile product ──────────────────────────────────────────────────────────
#
# acc = sum over k of op(A)[i, k] * op(B)[k, j], one tm × tn output tile. `tA`
# and `tB` say whether op is a transposition. Edge tiles are padded with zeros
# on load, which is what makes sizes that are no multiple of the tile correct.

@inline function _tile_product(::Val{ca}, ::Val{cb}, ::Val{false}, ::Type{TACC}, A, tA::Val,
                               B, tB::Val, i, j, tm::Int, tn::Int, tk::Int,
                               flush::Int) where {ca,cb,TACC}
    nk = _num_k(A, tA, tm, tk)
    acc = zeros(TACC, tm, tn)
    if flush == 0
        for k in Int32(1):nk
            a = _load_op(A, tA, i, k, tm, tk)
            b = _load_op(B, tB, k, j, tk, tn)
            acc = muladd(_cvt(Val(ca), a), _cvt(Val(cb), b), acc)
        end
        return acc
    elseif flush == 1
        for k in Int32(1):nk
            a = _load_op(A, tA, i, k, tm, tk)
            b = _load_op(B, tB, k, j, tk, tn)
            # a fresh tensor-core accumulator per tile
            acc = acc + _prod1(Val(ca), Val(cb), Val(false), a, b, zeros(TACC, tm, tn))
        end
        return acc
    else
        part = zeros(TACC, tm, tn)
        for k in Int32(1):nk
            a = _load_op(A, tA, i, k, tm, tk)
            b = _load_op(B, tB, k, j, tk, tn)
            part = muladd(_cvt(Val(ca), a), _cvt(Val(cb), b), part)
            if k % Int32(flush) == Int32(0)
                acc = acc + part
                part = zeros(TACC, tm, tn)
            end
        end
        return acc + part
    end
end

# 3xTF32: the three products of _prod1, with the flushing rule above.
@inline function _tile_product(::Val{:tf32}, ::Val{:tf32}, ::Val{true}, ::Type{Float32}, A,
                               tA::Val, B, tB::Val, i, j, tm::Int, tn::Int, tk::Int,
                               flush::Int)
    nk = _num_k(A, tA, tm, tk)
    acc = zeros(Float32, tm, tn)
    if flush == 0
        lo = zeros(Float32, tm, tn)
        for k in Int32(1):nk
            a = _load_op(A, tA, i, k, tm, tk)
            b = _load_op(B, tB, k, j, tk, tn)
            ah = convert(ct.Tile{ct.TFloat32}, a)
            bh = convert(ct.Tile{ct.TFloat32}, b)
            al = convert(ct.Tile{ct.TFloat32}, a - convert(ct.Tile{Float32}, ah))
            bl = convert(ct.Tile{ct.TFloat32}, b - convert(ct.Tile{Float32}, bh))
            lo = muladd(al, bh, lo)
            lo = muladd(ah, bl, lo)
            acc = muladd(ah, bh, acc)
        end
        return acc + lo
    elseif flush == 1
        for k in Int32(1):nk
            a = _load_op(A, tA, i, k, tm, tk)
            b = _load_op(B, tB, k, j, tk, tn)
            acc = acc + _prod1(Val(:tf32), Val(:tf32), Val(true), a, b, zeros(Float32, tm, tn))
        end
        return acc
    else
        hi = zeros(Float32, tm, tn)
        lo = zeros(Float32, tm, tn)
        for k in Int32(1):nk
            a = _load_op(A, tA, i, k, tm, tk)
            b = _load_op(B, tB, k, j, tk, tn)
            ah = convert(ct.Tile{ct.TFloat32}, a)
            bh = convert(ct.Tile{ct.TFloat32}, b)
            al = convert(ct.Tile{ct.TFloat32}, a - convert(ct.Tile{Float32}, ah))
            bl = convert(ct.Tile{ct.TFloat32}, b - convert(ct.Tile{Float32}, bh))
            lo = muladd(al, bh, lo)
            lo = muladd(ah, bl, lo)
            hi = muladd(ah, bh, hi)
            if k % Int32(flush) == Int32(0)
                acc = acc + (lo + hi)
                hi = zeros(Float32, tm, tn)
                lo = zeros(Float32, tm, tn)
            end
        end
        return acc + (lo + hi)
    end
end

@inline _check_trans(t::Char) = t in ('N', 'T', 'C') ||
    throw(ArgumentError("trans must be 'N', 'T' or 'C', got '$t'"))

# C := beta * C for the degenerate products (alpha == 0 or an empty contraction).
function _scale!(C, beta)
    if iszero(beta)
        fill!(C, zero(eltype(C)))
    elseif !isone(beta)
        C .= eltype(C).(Float32(beta) .* C)
    end
    return C
end
_scale!(C::AbstractMatrix{Float64}, beta) =
    iszero(beta) ? fill!(C, 0.0) : (isone(beta) ? C : (C .*= Float64(beta)))

# dst := src, tile by tile, for views that a memcpy cannot take.
function _copy_kernel(dst::ct.TileArray{T,2}, src::ct.TileArray{T,2}, tm::Int, tn::Int) where {T}
    i, j = ct.bid(1), ct.bid(2)
    ct.store(dst; index=(i, j),
             tile=ct.load(src; index=(i, j), shape=(tm, tn), padding_mode=ct.PaddingMode.Zero))
    return
end

function _copy!(dst::CuMat{T}, src::CuMat{T}) where {T}
    m, n = size(dst)
    _launch(_copy_kernel, (cld(m, 128), cld(n, 128)), _ta(dst), _ta(src), ct.Constant(128),
            ct.Constant(128))
    return dst
end

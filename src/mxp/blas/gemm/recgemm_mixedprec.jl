const RECGEMM_PARALLEL_THRESHOLD = 512

# The checks recgemm! makes before it changes C: matching sizes, and A, B and C on one backend.
function _recgemm_check(A, B, C::FullMixedPrec)
    n = size(C, 1)
    size(A, 1) == n && size(B, 2) == n && size(A, 2) == size(B, 1) ||
        throw(DimensionMismatch("A must be $n×k and B k×$n, for C $n×$n; got A $(size(A, 1))×$(size(A, 2)) and B $(size(B, 1))×$(size(B, 2))"))
    backend = get_backend(C.Base !== nothing ? C.Base : C.A21)
    get_backend(A) == backend && get_backend(B) == backend ||
        throw(ArgumentError("recgemm!: A, B and C must be on one backend; got $(get_backend(A)), $(get_backend(B)) and $backend"))
    return nothing
end


# The block GEMMs need strided operands: one whose strides are missing or throw (Diagonal, Symmetric,
# sparse, a view of one, ...) is copied to a dense matrix on its backend, before C is changed.
_recgemm_strided(X) = applicable(strides, X) && try strides(X); true catch e; e isa Union{MethodError, ArgumentError} || rethrow(); false end
_recgemm_dense(X::AbstractMatrix) = _recgemm_strided(X) ? X : (allocate(get_backend(X), eltype(X), size(X)) .= X)

# Operands wider than a Float16 off-diagonal block are rounded to the block's type, each with a scale (a value
# past floatmax is scaled, as the containers store a block), and the scales join alpha: the product then runs on
# Float16 tensor cores with Float32 sums, in place (_update_offdiag!). Measured 2026-11-29: [F16, F16, F32] at
# n = 16384, 2.0x; error 1.8e-4 to 3.1e-4, below Float16's unit roundoff 4.9e-4, which the block's storage costs.
function _recgemm_round(alpha, X, Y, block, site::Symbol)
    T = eltype(block)
    (sizeof(T) < 4 && (sizeof(eltype(X)) > sizeof(T) || sizeof(eltype(Y)) > sizeof(T))) || return alpha, X, Y
    _half_gemm_ok(block) || return alpha, X, Y   # Metal and oneAPI: no gemmEx!, so the wider product (as before T47)
    Xq, sX = _round_scaled(X, T, Symbol(site, :_X))
    Yq, sY = _round_scaled(Y, T, Symbol(site, :_Y))
    return alpha * Float64(sX) * Float64(sY), Xq, Yq
end

# X rounded to T in a reused buffer, with a scale when its values pass floatmax(T); non-finite values as they are.
function _round_scaled(X, ::Type{T}, site::Symbol) where {T}
    q = _scratch(X, T, size(X), site)
    amax = isempty(X) ? 0f0 : maximum(x -> abs(float(x)), X)
    isfinite(amax) && !isempty(X) || return (q .= X; (q, 1f0))
    return _quantize_with_amax!(q, X, amax)
end

"""
    recgemm!(alpha, A, B, beta, C::FullMixedPrec;
             parallel=size(C, 1) > RECGEMM_PARALLEL_THRESHOLD) -> C

Computes `C = alpha * A * B + beta * C` in place, where `C` is an `n × n` `FullMixedPrec`, `A`
is `n × k` and `B` is `k × n` for any `k`, else `DimensionMismatch`. It walks `C`'s block tree:
`A` is split by rows and `B` by columns at `C`'s split, so each quadrant of `C` takes one
product over the whole `k`, `A[1:mid, :] * B[:, 1:mid]` for `C11`. Off-diagonal blocks are
updated by a GEMM and diagonal blocks recursively. A block stored with a scale factor `s`
holds `C / s`, so its update uses `alpha / s`. Operands wider than a `Float16` off-diagonal
block are rounded to `Float16` first, each with a scale, so the product runs on `Float16` tensor
cores with `Float32` sums; that block is then updated in place (otherwise an off-diagonal block
with less range than `Float32` is updated in a `Float32` copy) and stored back with its scale
raised when the update took it past `floatmax` of its type; a leaf keeps its scale. When the
top-level off-diagonal blocks are narrower than `Float32`, the `Float32` GEMMs may run on TF32
tensor cores on CUDA (inputs rounded to a 10-bit fraction, as `Float16` storage rounds). Both
keep the error within `Float16`'s unit roundoff, which the `Float16` blocks already cost. With `parallel`, the four
quadrant updates of the top level run as concurrent tasks (`@async`): on a GPU each task has its
own stream, so their kernels can overlap; on the CPU they take turns and leave the cores to BLAS.

`C` is the container itself: its `transpose` throws an `ArgumentError` (for `Cᵀ`, pass the
transposed operands into `C`). An `A` or `B` without strides (`Diagonal`, `Symmetric`, a
triangular wrapper, sparse, ...) is first copied to a dense matrix on its backend. Operands on
another backend than `C` throw an `ArgumentError`.

# Examples
```jldoctest
julia> using NextLA.MixedPrecision, LinearAlgebra

julia> A = rand(1024, 512); B = rand(512, 1024); C = rand(1024, 1024);

julia> M = FullMixedPrec(C; precisions = DataType[Float32, Float64]);

julia> recgemm!(1.0, A, B, 0.5, M);   # M = A * B + 0.5 * M

julia> isapprox(reconstruct_matrix(M), A * B + 0.5 * C; rtol = 1e-5)
true
```
"""
function recgemm!(alpha, A::AbstractMatrix, B::AbstractMatrix, beta, C::FullMixedPrec;
                  parallel::Bool=(size(C, 1) > RECGEMM_PARALLEL_THRESHOLD))
    # With narrow top-level blocks their storage sets the error, so the Float32 GEMMs may use TF32 (measured
    # 2026-11-29: [F16, F32] at n = 16384, error 1.5e-4 to 3.3e-4, below Float16's unit roundoff 4.9e-4).
    return _with_tf32(() -> _recgemm_mixed!(alpha, A, B, beta, C, parallel), _top_narrow(C))
end

function _recgemm_mixed!(alpha, A, B, beta, C::FullMixedPrec, parallel::Bool)
    _recgemm_check(A, B, C)
    A, B = _recgemm_dense(A), _recgemm_dense(B)
    n = size(C, 1)

    if C.Base !== nothing
        _gemm_dispatch!(alpha / C.Base_scale, A, B, beta, C.Base)
        return C
    end

    mid = size(C.A11, 1)
    A1, A2 = view(A, 1:mid, :), view(A, mid+1:n, :)
    B1, B2 = view(B, :, 1:mid), view(B, :, mid+1:n)
    a12 = alpha / C.A12_scale
    a21 = alpha / C.A21_scale

    # Each off-diagonal block takes its product through _update_offdiag!, which raises the block's scale if
    # the product took it past floatmax of its type (in place for Float16 blocks with Float16 operands).
    function update12()
        a, X, Y = _recgemm_round(a12, A1, B2, C.A12, :recgemm_12)
        C.A12_scale = _update_offdiag!(P -> _gemm_dispatch!(a, X, Y, beta, P), C.A12, C.A12_scale, X, Y)
    end
    function update21()
        a, X, Y = _recgemm_round(a21, A2, B1, C.A21, :recgemm_21)
        C.A21_scale = _update_offdiag!(P -> _gemm_dispatch!(a, X, Y, beta, P), C.A21, C.A21_scale, X, Y)
    end

    if parallel
        tf = _tf32_on()   # task storage is not inherited: inside the mixed LU each task reopens its TF32 scope
        @sync begin
            @async _with_tf32(() -> recgemm!(alpha, A1, B1, beta, C.A11; parallel=false), tf)
            @async _with_tf32(update12, tf)
            @async _with_tf32(update21, tf)
            @async _with_tf32(() -> recgemm!(alpha, A2, B2, beta, C.A22; parallel=false), tf)
        end
    else
        recgemm!(alpha, A1, B1, beta, C.A11; parallel=false)
        update12()
        update21()
        recgemm!(alpha, A2, B2, beta, C.A22; parallel=false)
    end
    return C
end

# Cᵀ = alpha * A * B + beta * Cᵀ is C = alpha * Bᵀ * Aᵀ + beta * C: the container is passed, not its transpose.
recgemm!(alpha, A::AbstractMatrix, B::AbstractMatrix, beta, C::TransposedMixedPrec; parallel::Bool=false) =
    throw(ArgumentError("recgemm!: C must be the container itself, not its transpose; for Cᵀ use " *
                        "recgemm!(alpha, copy(transpose(B)), copy(transpose(A)), beta, C)"))

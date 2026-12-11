# The rest of level-3 BLAS behind the kernel backends: SYMM, SYR2K and TRMM.
# (GEMM, SYRK and TRSM are in kernel_backends.jl.)
#
#   symm!(kb, side, uplo, alpha, A, B, beta, C)     C := alpha*A*B + beta*C   or alpha*B*A + beta*C
#   syr2k!(kb, uplo, trans, alpha, A, B, beta, C)   C := alpha*(A*Bᵀ + B*Aᵀ) + beta*C on a triangle
#   trmm!(kb, side, uplo, transa, diag, alpha, A, B)  B := alpha*op(A)*B      or alpha*B*op(A)
#
# Real symmetric routines only: the Hermitian ones (HEMM, HERK, HER2K) need a
# complex element type, which Tile IR does not have.

export symm!, syr2k!, SYMM_KERNEL!, SYR2K_KERNEL!

@inline _is(c::Char, u::Char) = c == u || c == lowercase(u)

function _symm_dims(side::Char, uplo::Char, A::AbstractMatrix, B::AbstractMatrix, C::AbstractMatrix)
    (_is(side, 'L') || _is(side, 'R')) || throw(ArgumentError("side must be 'L' or 'R', got '$side'"))
    (_is(uplo, 'L') || _is(uplo, 'U')) || throw(ArgumentError("uplo must be 'L' or 'U', got '$uplo'"))
    m, n = size(C)
    size(B) == (m, n) || throw(DimensionMismatch("symm!: B is $(size(B)), C is $(size(C))"))
    na = _is(side, 'L') ? m : n
    size(A) == (na, na) || throw(DimensionMismatch(
        "symm!: A must be $na × $na for side '$side', got $(size(A))"))
    return m, n
end

function _syr2k_dims(uplo::Char, trans::Char, A::AbstractMatrix, B::AbstractMatrix, C::AbstractMatrix)
    (_is(uplo, 'L') || _is(uplo, 'U')) || throw(ArgumentError("uplo must be 'L' or 'U', got '$uplo'"))
    (_is(trans, 'N') || _is(trans, 'T')) || throw(ArgumentError("trans must be 'N' or 'T', got '$trans'"))
    n = size(C, 1)
    size(C, 2) == n || throw(DimensionMismatch("syr2k!: C must be square, got $(size(C))"))
    size(A) == size(B) || throw(DimensionMismatch("syr2k!: A is $(size(A)), B is $(size(B))"))
    d = _is(trans, 'N') ? 1 : 2
    size(A, d) == n || throw(DimensionMismatch("syr2k!: op(A) must have $n rows, A is $(size(A))"))
    return n, size(A, 3 - d)
end

function _trmm_dims(side::Char, uplo::Char, transa::Char, diag::Char, A::AbstractMatrix, B::AbstractMatrix)
    (_is(side, 'L') || _is(side, 'R')) || throw(ArgumentError("side must be 'L' or 'R', got '$side'"))
    (_is(uplo, 'L') || _is(uplo, 'U')) || throw(ArgumentError("uplo must be 'L' or 'U', got '$uplo'"))
    (_is(transa, 'N') || _is(transa, 'T') || _is(transa, 'C')) ||
        throw(ArgumentError("transa must be 'N', 'T' or 'C', got '$transa'"))
    (_is(diag, 'N') || _is(diag, 'U')) || throw(ArgumentError("diag must be 'N' or 'U', got '$diag'"))
    m, n = size(B)
    na = _is(side, 'L') ? m : n
    size(A) == (na, na) || throw(DimensionMismatch(
        "trmm!: A must be $na × $na for side '$side', got $(size(A))"))
    return m, n
end

# ── KernelAbstractions kernels ────────────────────────────────────────────────
#
# Both follow matmul!: one work group per TILE_DIM × TILE_DIM tile of C, the
# operand tiles staged in group-local memory, the sum kept per thread in TAcc
# and rounded once on store.

# SYMM. The symmetric operand is read through its stored triangle: element
# (p, q) is A[p, q] inside it and A[q, p] outside, so the other triangle of A
# is never touched.
@kernel function symm_kernel!(C, A, B, N::Int, M::Int, R::Int, ::Type{TAcc}, alpha, beta,
                              ::Val{LEFT}, ::Val{LOWER}, ::Val{BETA0},
                              ::Val{BANK} = Val(1)) where {TAcc, LEFT, LOWER, BETA0, BANK}
    gi, gj = @index(Group, NTuple)
    i,  j  = @index(Local, NTuple)

    TILE_DIM = @uniform @groupsize()[1]

    tile1 = @localmem TAcc (TILE_DIM + BANK, TILE_DIM)
    tile2 = @localmem TAcc (TILE_DIM + BANK, TILE_DIM)

    outval = @private TAcc 1
    @inbounds outval[1] = zero(TAcc)

    @uniform NUM_TILES = ceil(Int, R / TILE_DIM)

    # I, J are recomputed after every @synchronize (see matmul!).
    for t in 0:(NUM_TILES - 1)
        I = (gi - 1) * TILE_DIM + i
        J = (gj - 1) * TILE_DIM + j
        K = t * TILE_DIM + j
        if I <= N && K <= R
            if LEFT
                @inbounds tile1[i, j] = (LOWER ? I >= K : I <= K) ? A[I, K] : A[K, I]
            else
                @inbounds tile1[i, j] = B[I, K]
            end
        else
            @inbounds tile1[i, j] = zero(TAcc)
        end

        K = t * TILE_DIM + i
        if K <= R && J <= M
            if LEFT
                @inbounds tile2[i, j] = B[K, J]
            else
                @inbounds tile2[i, j] = (LOWER ? K >= J : K <= J) ? A[K, J] : A[J, K]
            end
        else
            @inbounds tile2[i, j] = zero(TAcc)
        end

        @synchronize

        I = (gi - 1) * TILE_DIM + i
        J = (gj - 1) * TILE_DIM + j
        if I <= N && J <= M
            tmp = zero(TAcc)
            @simd for k in 1:TILE_DIM
                @inbounds tmp += tile1[i, k] * tile2[k, j]
            end
            outval[1] += tmp
        end

        @synchronize
    end

    I = (gi - 1) * TILE_DIM + i
    J = (gj - 1) * TILE_DIM + j
    if I <= N && J <= M
        if BETA0
            @inbounds C[I, J] = alpha * outval[1]
        else
            @inbounds C[I, J] = alpha * outval[1] + beta * TAcc(C[I, J])
        end
    end
end

# SYR2K. Four staged tiles: op(A)[I, K], op(B)[J, K] and the pair with A and B
# exchanged. Work groups wholly outside the requested triangle load nothing and
# store nothing.
@kernel function syr2k_kernel!(C, A, B, N::Int, R::Int, ::Type{TAcc}, alpha, beta,
                               ::Val{LOWER}, ::Val{TRANS}, ::Val{BETA0},
                               ::Val{BANK} = Val(1)) where {TAcc, LOWER, TRANS, BETA0, BANK}
    gi, gj = @index(Group, NTuple)
    i,  j  = @index(Local, NTuple)

    TILE_DIM = @uniform @groupsize()[1]

    a1 = @localmem TAcc (TILE_DIM + BANK, TILE_DIM)
    b2 = @localmem TAcc (TILE_DIM + BANK, TILE_DIM)
    b1 = @localmem TAcc (TILE_DIM + BANK, TILE_DIM)
    a2 = @localmem TAcc (TILE_DIM + BANK, TILE_DIM)

    outval = @private TAcc 1
    @inbounds outval[1] = zero(TAcc)

    @uniform NUM_TILES = ceil(Int, R / TILE_DIM)

    for t in 0:(NUM_TILES - 1)
        I = (gi - 1) * TILE_DIM + i
        J = (gj - 1) * TILE_DIM + j
        active = LOWER ? gi >= gj : gi <= gj
        K = t * TILE_DIM + j
        if active && I <= N && K <= R
            @inbounds a1[i, j] = TRANS ? A[K, I] : A[I, K]
            @inbounds b1[i, j] = TRANS ? B[K, I] : B[I, K]
        else
            @inbounds a1[i, j] = zero(TAcc)
            @inbounds b1[i, j] = zero(TAcc)
        end
        K = t * TILE_DIM + i
        if active && K <= R && J <= N
            @inbounds b2[i, j] = TRANS ? B[K, J] : B[J, K]
            @inbounds a2[i, j] = TRANS ? A[K, J] : A[J, K]
        else
            @inbounds b2[i, j] = zero(TAcc)
            @inbounds a2[i, j] = zero(TAcc)
        end

        @synchronize

        I = (gi - 1) * TILE_DIM + i
        J = (gj - 1) * TILE_DIM + j
        active = LOWER ? gi >= gj : gi <= gj
        if active && I <= N && J <= N
            tmp = zero(TAcc)
            @simd for k in 1:TILE_DIM
                @inbounds tmp += a1[i, k] * b2[k, j] + b1[i, k] * a2[k, j]
            end
            outval[1] += tmp
        end

        @synchronize
    end

    I = (gi - 1) * TILE_DIM + i
    J = (gj - 1) * TILE_DIM + j
    if I <= N && J <= N && (LOWER ? I >= J : I <= J)
        if BETA0
            @inbounds C[I, J] = alpha * outval[1]
        else
            @inbounds C[I, J] = alpha * outval[1] + beta * TAcc(C[I, J])
        end
    end
end

# Half precision is accumulated in Float32 and rounded on store.
@inline _ka_acc(::Type{T}) where {T} = T === Float16 ? Float32 : T

"""
    SYMM_KERNEL!(side, uplo, alpha, A, B, beta, C) -> C

`C := alpha * A * B + beta * C` (`side = 'L'`) or `C := alpha * B * A + beta * C`
(`'R'`) for a symmetric `A` of which only the `uplo` triangle is read, with a
KernelAbstractions kernel: no vendor library, any backend, `Float16` included
(accumulated in `Float32`). `C` must not alias `A` or `B`.
"""
function SYMM_KERNEL!(side::Char, uplo::Char, alpha::Number, A::AbstractMatrix, B::AbstractMatrix,
                      beta::Number, C::AbstractMatrix)
    m, n = _symm_dims(side, uplo, A, B, C)
    (m == 0 || n == 0) && return C
    TAcc = _ka_acc(eltype(C))
    left = _is(side, 'L')
    backend = get_backend(C)
    symm_kernel!(backend, (TILE_DIM, TILE_DIM))(
        C, A, B, m, n, left ? m : n, TAcc, TAcc(alpha), TAcc(beta), Val(left),
        Val(_is(uplo, 'L')), Val(iszero(beta));
        ndrange = (cld(m, TILE_DIM) * TILE_DIM, cld(n, TILE_DIM) * TILE_DIM))
    return C
end

"""
    SYR2K_KERNEL!(uplo, trans, alpha, A, B, beta, C) -> C

Symmetric rank-2k update on the `uplo` triangle of `C`:
`C := alpha * (A*Bᵀ + B*Aᵀ) + beta * C` (`trans = 'N'`) or
`C := alpha * (Aᵀ*B + Bᵀ*A) + beta * C` (`'T'`), with a KernelAbstractions
kernel. The other triangle of `C` is not written.
"""
function SYR2K_KERNEL!(uplo::Char, trans::Char, alpha::Number, A::AbstractMatrix, B::AbstractMatrix,
                       beta::Number, C::AbstractMatrix)
    n, k = _syr2k_dims(uplo, trans, A, B, C)
    n == 0 && return C
    TAcc = _ka_acc(eltype(C))
    backend = get_backend(C)
    padded = cld(n, TILE_DIM) * TILE_DIM
    syr2k_kernel!(backend, (TILE_DIM, TILE_DIM))(
        C, A, B, n, k, TAcc, TAcc(alpha), TAcc(beta), Val(_is(uplo, 'L')), Val(!_is(trans, 'N')),
        Val(iszero(beta)); ndrange = (padded, padded))
    return C
end

# ── Entry points without a backend argument: the vendor library where there is
#    one (CPU BLAS here, cuBLAS in ext/cuda), the portable kernel otherwise ────

"""
    symm!(side, uplo, alpha, A, B, beta, C) -> C

`C := alpha * A * B + beta * C` or `C := alpha * B * A + beta * C`, `A` symmetric
with its `uplo` triangle stored.
"""
symm!(side::Char, uplo::Char, alpha::Number, A::AbstractMatrix, B::AbstractMatrix, beta::Number,
      C::AbstractMatrix) = SYMM_KERNEL!(side, uplo, alpha, A, B, beta, C)
function symm!(side::Char, uplo::Char, alpha::Number, A::StridedMatrix{T}, B::StridedMatrix{T},
               beta::Number, C::StridedMatrix{T}) where {T<:BlasFloat}
    _symm_dims(side, uplo, A, B, C)
    return BLAS.symm!(side, uplo, T(alpha), A, B, T(beta), C)
end

"""
    syr2k!(uplo, trans, alpha, A, B, beta, C) -> C

Symmetric rank-2k update of the `uplo` triangle of `C`.
"""
syr2k!(uplo::Char, trans::Char, alpha::Number, A::AbstractMatrix, B::AbstractMatrix, beta::Number,
       C::AbstractMatrix) = SYR2K_KERNEL!(uplo, trans, alpha, A, B, beta, C)
function syr2k!(uplo::Char, trans::Char, alpha::Number, A::StridedMatrix{T}, B::StridedMatrix{T},
                beta::Number, C::StridedMatrix{T}) where {T<:BlasFloat}
    _syr2k_dims(uplo, trans, A, B, C)
    return BLAS.syr2k!(uplo, trans, T(alpha), A, B, T(beta), C)
end

# ── Backend methods ───────────────────────────────────────────────────────────

"""
    symm!(kb::AbstractKernelBackend, side, uplo, alpha, A, B, beta, C) -> C

SYMM with the kernels of `kb`.
"""
symm!(::DefaultKernels, side::Char, uplo::Char, alpha::Number, A::AbstractMatrix,
      B::AbstractMatrix, beta::Number, C::AbstractMatrix) = symm!(side, uplo, alpha, A, B, beta, C)
symm!(::PortableKernels, side::Char, uplo::Char, alpha::Number, A::AbstractMatrix,
      B::AbstractMatrix, beta::Number, C::AbstractMatrix) =
    SYMM_KERNEL!(side, uplo, alpha, A, B, beta, C)
symm!(::CuTileKernels, ::Char, ::Char, ::Number, ::AbstractMatrix, ::AbstractMatrix, ::Number,
      ::AbstractMatrix) = _cutile_unavailable("symm!")
symm!(kb::LevelKernels, args...) = symm!(kernels_at(kb, 0), args...)

"""
    syr2k!(kb::AbstractKernelBackend, uplo, trans, alpha, A, B, beta, C) -> C

SYR2K with the kernels of `kb`.
"""
syr2k!(::DefaultKernels, uplo::Char, trans::Char, alpha::Number, A::AbstractMatrix,
       B::AbstractMatrix, beta::Number, C::AbstractMatrix) =
    syr2k!(uplo, trans, alpha, A, B, beta, C)
syr2k!(::PortableKernels, uplo::Char, trans::Char, alpha::Number, A::AbstractMatrix,
       B::AbstractMatrix, beta::Number, C::AbstractMatrix) =
    SYR2K_KERNEL!(uplo, trans, alpha, A, B, beta, C)
syr2k!(::CuTileKernels, ::Char, ::Char, ::Number, ::AbstractMatrix, ::AbstractMatrix, ::Number,
       ::AbstractMatrix) = _cutile_unavailable("syr2k!")
syr2k!(kb::LevelKernels, args...) = syr2k!(kernels_at(kb, 0), args...)

"""
    trmm!(kb::AbstractKernelBackend, side, uplo, transa, diag, alpha, A, B) -> B

Triangular multiply `B := alpha * op(A) * B` (`side = 'L'`) or
`B := alpha * B * op(A)` (`'R'`), in place, with the kernels of `kb`.
"""
function trmm!(::DefaultKernels, side::Char, uplo::Char, transa::Char, diag::Char, alpha::Number,
               A::AbstractMatrix, B::AbstractMatrix)
    _trmm_dims(side, uplo, transa, diag, A, B)
    return unified_rectrxm!(side, uplo, transa, diag, alpha, 'M', A, B)
end
# invoke: as for trsm!, the method the vendor extensions shadow.
function trmm!(::PortableKernels, side::Char, uplo::Char, transa::Char, diag::Char, alpha::Number,
               A::AbstractMatrix, B::AbstractMatrix)
    _trmm_dims(side, uplo, transa, diag, A, B)
    return invoke(unified_rectrxm!,
                  Tuple{Char,Char,Char,Char,Number,Char,AbstractMatrix,AbstractMatrix},
                  side, uplo, transa, diag, alpha, 'M', A, B)
end
trmm!(::CuTileKernels, ::Char, ::Char, ::Char, ::Char, ::Number, ::AbstractMatrix,
      ::AbstractMatrix) = _cutile_unavailable("trmm!")
trmm!(kb::LevelKernels, args...) = trmm!(kernels_at(kb, 0), args...)

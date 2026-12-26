# Helpers shared by the mixed-precision tests (test/mxp/**); error bounds in records/mxp-error-bounds.md.

using NextLA.MixedPrecision
include(joinpath(@__DIR__, "matrices.jl"))   # spd, diagdom, randsvd, graded

# Backends: every available one, or those given with --backends.
const MXP_BACKENDS = available_backends()
# Those with the GEMM, SYRK, solve and factorizations of the mixed routines: GEMM, solve and multiply on NVIDIA and AMD
# GPUs; SYRK, Cholesky and LU on NVIDIA GPUs.
const MXP_BLAS_BACKENDS = blas_backends()
const MXP_CUDA_BACKENDS = blas_backends(("CUDA",))
@info "Mixed-precision test backends" backends=first.(MXP_BACKENDS)

const MXP_LAMBDA = 8

mxp_u(::Type{T}) where {T} = Float64(eps(T)) / 2
# Largest absolute error of storing a value below the normal range of T (Higham 2002, §2.1).
mxp_eta(::Type{T}) where {T} = mxp_u(T) * Float64(floatmin(T))

"""
    mxp_tol(T, n)

Normwise relative error allowed for a result computed over `n` terms whose
narrowest precision is `T`: `MXP_LAMBDA * sqrt(n) * u(T)`.
"""
mxp_tol(::Type{T}, n::Integer) where {T} = MXP_LAMBDA * sqrt(n) * mxp_u(T)

"""The narrowest type in a `precisions` vector (largest unit roundoff)."""
mxp_narrowest(precisions) = argmax(mxp_u, precisions)

mxp_relerr(X, ref) = norm(Float64.(Array(X)) - ref) / norm(ref)

# Storage: the precision each element of a container is stored in.

"""
    mxp_eltype_map(M) -> Matrix{DataType}

The storage type of every element of the container `M`, from its block tree.
"""
function mxp_eltype_map(M)
    E = Matrix{DataType}(undef, size(M))
    _mxp_map!(E, M)
    return E
end

function _mxp_map!(E, M::FullMixedPrec)
    M.Base !== nothing && return fill!(E, eltype(M.Base))
    mid, n = size(M.A11, 1), M.n
    _mxp_map!(view(E, 1:mid, 1:mid), M.A11)
    _mxp_map!(view(E, mid+1:n, mid+1:n), M.A22)
    fill!(view(E, mid+1:n, 1:mid), eltype(M.A21))
    fill!(view(E, 1:mid, mid+1:n), eltype(M.A12))
    return E
end

function _mxp_map!(E, M::Union{SymmMixedPrec, TriMixedPrec})
    M.Base !== nothing && return fill!(E, eltype(M.Base))
    mid, n = size(M.A11, 1), M.n
    _mxp_map!(view(E, 1:mid, 1:mid), M.A11)
    _mxp_map!(view(E, mid+1:n, mid+1:n), M.A22)
    fill!(view(E, mid+1:n, 1:mid), eltype(M.OffDiag))
    fill!(view(E, 1:mid, mid+1:n), eltype(M.OffDiag))
    return E
end

function _mxp_map!(E, M::TiledTriMixedPrec{TD, TO}) where {TD, TO}
    fill!(E, TO)
    o = M.offsets
    for k in 1:length(M.diag)
        fill!(view(E, o[k]:o[k+1]-1, o[k]:o[k+1]-1), TD)
    end
    return E
end

"""
    mxp_expected_type_map(n, P) -> Matrix{DataType}

Expected storage type of each element of an n×n Full/Symm/TriMixedPrec with
precisions `P`, from `n` and `P` alone (the FullMixedPrec docstring rule), not from
the container.
"""
function mxp_expected_type_map(n::Integer, P)
    E = Matrix{DataType}(undef, n, n)
    _mxp_expected!(E, P)
    return E
end

function _mxp_expected!(E, P)
    n = size(E, 1)
    (length(P) == 1 || n == 1) && return fill!(E, P[end])
    mid = ispow2(n) ? n ÷ 2 : prevpow(2, n)
    _mxp_expected!(view(E, 1:mid, 1:mid), P[2:end])
    _mxp_expected!(view(E, mid+1:n, mid+1:n), P[2:end])
    fill!(view(E, mid+1:n, 1:mid), P[1])
    fill!(view(E, 1:mid, mid+1:n), P[1])
    return E
end

"""
    mxp_tile_sizes(n, threshold) -> Vector{Int}

The diagonal tile sizes of a TiledTriMixedPrec: TriMixedPrec's split, stopped at `threshold` rows.
"""
mxp_tile_sizes(n, t) = n <= t ? [n] : (mid = ispow2(n) ? n ÷ 2 : prevpow(2, n); [mxp_tile_sizes(mid, t); mxp_tile_sizes(n - mid, t)])

"""
    mxp_expected_tile_map(n, threshold, P) -> Matrix{DataType}

Expected storage type of each element of a TiledTriMixedPrec, from n, threshold and P alone:
`P[end]` on the diagonal tiles, `P[1]` elsewhere.
"""
function mxp_expected_tile_map(n, t, P)
    E = fill(P[1], n, n)
    o = cumsum([1; mxp_tile_sizes(n, t)])
    for k in 1:length(o)-1
        E[o[k]:o[k+1]-1, o[k]:o[k+1]-1] .= P[end]
    end
    return E
end

"""
    mxp_storage_ok(R, A, E)

Whether each element of `R` is within one rounding of `A` in its storage type
`E[i, j]`: u relative, plus mxp_eta below the normal range.
"""
function mxp_storage_ok(R, A, E)
    return all(abs(Float64(R[i]) - Float64(A[i])) <= mxp_u(E[i]) * abs(Float64(A[i])) + mxp_eta(E[i])
               for i in eachindex(A))
end

# Matrices (entries uniform in [0, 1) in magnitude, with random signs).

mxp_rand(T, m, n) = rand(T, m, n) .* rand((-1, 1), m, n)
mxp_spd(T, n) = spd(T, n)
mxp_diagdom(T, n) = diagdom(T, n)
mxp_tri(uplo, X) = uplo == 'L' ? tril(X) : triu(X)
mxp_trimat(T, n, uplo) = mxp_tri(uplo, mxp_rand(T, n, n)) + T(n) * I

# Backward errors in Float64 on the host: solve, LU, Cholesky.

function mxp_trsm_backward_error(side, uplo, trans, diag, A, X, B)
    Ad = Float64.(Array(A))
    Ad = uplo == 'L' ? tril(Ad) : triu(Ad)
    diag == 'U' && (Ad[LinearAlgebra.diagind(Ad)] .= 1)
    opA = trans == 'N' ? Ad : transpose(Ad)
    Xd, Bd = Float64.(Array(X)), Float64.(B)
    R = side == 'L' ? Bd - opA * Xd : Bd - Xd * opA
    return norm(R) / (norm(opA) * norm(Xd) + norm(Bd))
end

mxp_lu_backward_error(F, A) =
    (Fd = Float64.(Array(F)); norm(UnitLowerTriangular(Fd) * UpperTriangular(Fd) - A) / norm(A))

function mxp_chol_backward_error(F, A, uplo)
    Fd = Float64.(Array(F))
    return norm((uplo == 'L' ? Fd * Fd' : Fd' * Fd) - A) / norm(A)
end

# BLAS on Float64 copies: the exact answer of a triangular multiply, up to u(Float64).
function mxp_trmm_reference(side, uplo, trans, diag, A, B)
    ref = Float64.(B)
    LinearAlgebra.BLAS.trmm!(side, uplo, trans, diag, 1.0, Float64.(Array(A)), ref)
    return ref
end

"""
    mxp_on(AT, A)

`A` moved to the array type of a backend; `Array` leaves it as it is.
"""
mxp_on(AT, A) = AT === Array ? A : AT(A)

# GPU: a host copy of a device container.

"""
    mxp_host(M)

A copy of the container `M` with every block on the host.
"""
_mxp_host(x) = x === nothing ? nothing : x isa MixedPrecision.AbstractMixedPrec ? mxp_host(x) : Array(x)
mxp_host(M::FullMixedPrec{T}) where {T} =
    FullMixedPrec{T}(_mxp_host(M.A11), _mxp_host(M.A22), _mxp_host(M.A21), _mxp_host(M.A12),
                     M.A21_scale, M.A12_scale, M.Base_scale, _mxp_host(M.Base), M.n)
mxp_host(M::SymmMixedPrec{T}) where {T} =
    SymmMixedPrec{T}(_mxp_host(M.A11), _mxp_host(M.A22), _mxp_host(M.OffDiag), M.OffDiag_scale,
                     M.Base_scale, _mxp_host(M.Base), M.uplo, M.n)
mxp_host(M::TriMixedPrec{T}) where {T} =
    TriMixedPrec{T}(_mxp_host(M.A11), _mxp_host(M.A22), _mxp_host(M.OffDiag), M.OffDiag_scale,
                    M.Base_scale, _mxp_host(M.Base), M.uplo, M.n)

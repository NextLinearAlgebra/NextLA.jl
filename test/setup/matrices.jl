# Host test matrices of a chosen kind and condition number (dense and mxp tests, benchmark).

"""
    diagdom(T, n; rng) -> Matrix{T}

`rand + 2n I`: strictly diagonally dominant by rows and by columns, so LU
needs no pivoting (Higham 2002, §9.5).
"""
diagdom(T, n; rng=Random.default_rng()) = rand(rng, T, n, n) + T(2n) * I

"""
    spd(T, n; cond = nothing, rng) -> Matrix{T}

A symmetric positive definite matrix. Without `cond`: `R Rᵀ + n I` with `R =
rand`, well conditioned. With `cond`: `Q Λ Qᵀ`, `Q` from the QR factorization
of a Gaussian matrix and eigenvalues from 1 down to `1/cond` in geometric steps, so
its condition number is `cond`.
"""
function spd(T, n; cond=nothing, rng=Random.default_rng())
    if cond === nothing
        R = rand(rng, T, n, n)
        S = R * R' + T(n) * I
    else
        Q = Matrix(qr(randn(rng, T, n, n)).Q)
        S = Q * Diagonal(T.(exp10.(range(0, -log10(cond); length=n)))) * Q'
    end
    return (S + S') / 2
end

"""
    randsvd(T, m, n; cond, mode = :geometric, anorm = 1, rng) -> Matrix{T}

`U[:, 1:k] Σ V[:, 1:k]ᴴ`, `k = min(m, n)`, with `U` and `V` from the QR factorization
of Gaussian matrices and singular values set by `mode`: `:geometric`, from `anorm`
down to `anorm/cond` in geometric steps; `:one_large`, all 1 but the first, `cond`;
`:one_small`, all 1 but the last, `1/cond`. These are the modes of Higham's randsvd
(Higham 2002, §28.3) and of LAPACK's test-matrix generator dlatms.
"""
function randsvd(T, m, n; cond, mode=:geometric, anorm=one(real(T)), rng=Random.default_rng())
    (m == 0 || n == 0) && return zeros(T, m, n)
    k = min(m, n)
    σ = zeros(real(T), k)
    if mode === :geometric
        k == 1 ? (σ[1] = anorm) : (σ .= [anorm * (1 / cond)^((i - 1) / (k - 1)) for i in 1:k])
    elseif mode === :one_large
        σ .= 1; σ[1] = cond
    elseif mode === :one_small
        σ .= 1; σ[end] = 1 / cond
    else
        throw(ArgumentError("randsvd: mode must be :geometric, :one_large or :one_small, got $mode"))
    end
    U, _ = qr(randn(rng, T, m, m))
    V, _ = qr(randn(rng, T, n, n))
    return U[:, 1:k] * Diagonal(σ) * V[:, 1:k]'
end

"""
    graded(T, n; range = 1e6, rng) -> Matrix{T}

`D A D` with `A = rand` and `D` diagonal from 1 down to `1/sqrt(range)` in
geometric steps, so the entries span about `range`: a badly scaled matrix, the case
two-sided diagonal scaling is for (Higham and Pranesh, SIAM J. Sci. Comput. 2019).
"""
function graded(T, n; range=1e6, rng=Random.default_rng())
    d = T.(exp10.(Base.range(0, -log10(range) / 2; length=n)))
    return Diagonal(d) * rand(rng, T, n, n) * Diagonal(d)
end

# Accuracy ratios of the reference BLAS and LAPACK tests, computed on the host in BigFloat.

# Pass threshold of the reference BLAS level-3 element ratio (dblat3.f, DMMCH).
const BLAS_TEST_THRESHOLD = 16

# Pass threshold of LAPACK's test ratios (TESTING/dtest.in).
const LAPACK_TEST_THRESHOLD = 30

_test_op(X, t::Char) = t == 'N' ? X : t == 'T' ? transpose(X) : adjoint(X)

# One element's ratio before dividing by eps; the error alone where the gauge is zero, as DMMCH does.
_elem_ratio(e, g) = iszero(g) ? e : e / g

"""
    gemm_ratio(C, transA, transB, α, A, B, β, C0; eps) -> Float64

The largest per-element ratio of the reference BLAS test for `C = α op(A) op(B) +
β C0`: `|C - exact| / (eps (|α| |op(A)| |op(B)| + |β| |C0|))`. `C`, `A`, `B` and
`C0` may be device arrays. `eps` is that of the wider of the compute type and the
storage of `C` (see `gemm_eps`).
"""
function gemm_ratio(C, transA, transB, α, A, B, β, C0; eps)
    opA, opB = _test_op(big.(Array(A)), transA), _test_op(big.(Array(B)), transB)
    exact = big(α) .* (opA * opB) .+ big(β) .* big.(Array(C0))
    gauge = abs(big(α)) .* (abs.(opA) * abs.(opB)) .+ abs(big(β)) .* abs.(big.(Array(C0)))
    return Float64(maximum(_elem_ratio.(abs.(big.(Array(C)) .- exact), gauge); init=big(0))) / eps
end

"""
    gemm_eps(compute_type, TC)

The eps a product's error is measured in: that of the wider of the accumulation
type and the storage type of the result, as the result is rounded to the latter
once at the end.
"""
gemm_eps(compute_type, TC) = Float64(max(eps(real(compute_type)), eps(real(TC))))

"""
    trsm_ratio(X, side, uplo, trans, diag, α, A, B; eps) -> Float64

The largest per-element ratio of the reference BLAS test for a triangular solve
`op(A) X = α B` (`side = 'L'`) or `X op(A) = α B` (`'R'`): the computed `X` is put
back, `|op(A) X - α B| / (eps (|op(A)| |X| + |α| |B|))`, as dblat3 checks DTRSM.
`A` is read as its `uplo` triangle, with ones on the diagonal for `diag = 'U'`.
"""
function trsm_ratio(X, side, uplo, trans, diag, α, A, B; eps)
    Ab = big.(Array(A))
    Tr = uplo == 'L' ? tril(Ab) : triu(Ab)
    diag == 'U' && (Tr[LinearAlgebra.diagind(Tr)] .= 1)
    opT, Xb, αB = _test_op(Tr, trans), big.(Array(X)), big(α) .* big.(Array(B))
    R = side == 'L' ? opT * Xb .- αB : Xb * opT .- αB
    G = side == 'L' ? abs.(opT) * abs.(Xb) .+ abs.(αB) : abs.(Xb) * abs.(opT) .+ abs.(αB)
    return Float64(maximum(_elem_ratio.(abs.(R), G); init=big(0))) / eps
end

"""
    trmm_ratio(X, side, uplo, trans, diag, α, A, B; eps) -> Float64

The reference BLAS ratio for a triangular multiply `X = α op(A) B` (`side = 'L'`)
or `α B op(A)` (`'R'`): `gemm_ratio` with `A` read as its `uplo` triangle (ones on
the diagonal for `diag = 'U'`) and `β = 0`.
"""
function trmm_ratio(X, side, uplo, trans, diag, α, A, B; eps)
    Ab = Array(A)
    Tr = uplo == 'L' ? tril(Ab) : triu(Ab)
    diag == 'U' && (Tr[LinearAlgebra.diagind(Tr)] .= one(eltype(Tr)))
    Z = zeros(eltype(B), size(X))
    return side == 'L' ? gemm_ratio(X, trans, 'N', α, Tr, Array(B), 0, Z; eps) :
                         gemm_ratio(X, 'N', trans, α, Array(B), Tr, 0, Z; eps)
end

"""
    trxm_ratio(X, func, side, uplo, trans, diag, α, A, B; eps)

`trsm_ratio` for a solve (`func = 'S'`), `trmm_ratio` for a multiply (`'M'`).
"""
trxm_ratio(X, func, args...; eps) = func == 'S' ? trsm_ratio(X, args...; eps) : trmm_ratio(X, args...; eps)

"""
    trxm_residual_ratio(X, func, side, uplo, trans, diag, α, A, B) -> Float64

LAPACK's normwise checks of a triangular solve and multiply (TESTING/LIN/dtrt02.f,
dtrt03.f), for sizes where the per-element ratio in BigFloat is too slow: for a
solve `‖op(A) X - α B‖₁ / (‖op(A)‖₁ ‖X‖₁ eps)`, for a multiply
`‖X - α op(A) B‖₁ / (‖op(A)‖₁ ‖α B‖₁ eps)`, with the right-hand side on the side
of `side`; computed in Float64 (ComplexF64) with the eps of the data's type, and
compared with `LAPACK_TEST_THRESHOLD`.
"""
function trxm_residual_ratio(X, func, side, uplo, trans, diag, α, A, B)
    W = real(eltype(B)) === Float64 || real(eltype(B)) === Float32 || real(eltype(B)) === Float16 ?
        (eltype(B) <: Complex ? ComplexF64 : Float64) : eltype(B)
    Ab = W.(Array(A))
    Tr = uplo == 'L' ? tril(Ab) : triu(Ab)
    diag == 'U' && (Tr[LinearAlgebra.diagind(Tr)] .= one(W))
    opT, Xw, Bw = _test_op(Tr, trans), W.(Array(X)), W(α) .* W.(Array(B))
    e = Float64(eps(real(eltype(B))))
    if func == 'S'
        R = side == 'L' ? opT * Xw .- Bw : Xw * opT .- Bw
        return opnorm(R, 1) / (opnorm(opT, 1) * opnorm(Xw, 1) * e)
    else
        R = side == 'L' ? Xw .- opT * Bw : Xw .- Bw * opT
        return opnorm(R, 1) / (opnorm(opT, 1) * opnorm(Bw, 1) * e)
    end
end

"""
    lu_ratio(L, U, PAQ; eps) -> Float64

LAPACK's check of an LU factorization (TESTING/LIN/dget01.f):
`‖L U - P A Q‖₁ / (n ‖A‖₁ eps)`, `n` the number of columns, computed in Float64
(ComplexF64); compared with `LAPACK_TEST_THRESHOLD`.
"""
function lu_ratio(L, U, PAQ; eps)
    W = eltype(PAQ) <: Complex ? ComplexF64 : Float64
    return opnorm(W.(Array(L)) * W.(Array(U)) .- W.(Array(PAQ)), 1) /
           (max(size(PAQ, 2), 1) * opnorm(W.(Array(PAQ)), 1) * eps)
end

"""
    syrk_ratio(C, uplo, trans, α, A, β, C0; eps) -> Float64

The largest per-element ratio of the reference BLAS test of DSYRK (dblat3, DCHK4
through DMMCH) over the `uplo` triangle of `C = α op(A) op(A)ᵀ + β C0`, with
`op(A) = A` for `trans = 'N'` and `Aᵀ` otherwise (SYRK does not conjugate):
`|C - exact| / (eps (|α| |op(A)| |op(A)|ᵀ + |β| |C0|))`, exact in BigFloat.
"""
function syrk_ratio(C, uplo, trans, α, A, β, C0; eps)
    Ab = big.(Array(A))
    opA = trans == 'N' ? Ab : transpose(Ab)
    exact = big(α) .* (opA * transpose(opA)) .+ big(β) .* big.(Array(C0))
    gauge = abs(big(α)) .* (abs.(opA) * transpose(abs.(opA))) .+ abs(big(β)) .* abs.(big.(Array(C0)))
    keep = uplo == 'L' ? tril : triu
    return Float64(maximum(keep(_elem_ratio.(abs.(big.(Array(C)) .- exact), gauge)); init=big(0))) / eps
end

"""
    other_triangle(uplo, X)

The strict triangle of `X` that a SYRK of triangle `uplo` must leave as it was:
above the diagonal for `'L'`, below it for `'U'` (dblat3 checks it with LDERES).
"""
other_triangle(uplo, X) = uplo == 'L' ? triu(Array(X), 1) : tril(Array(X), -1)

"""
    chol_ratio(F, uplo, A; eps) -> Float64

LAPACK's check of a Cholesky factorization (dpot01): `‖LLᴴ - A‖₁ / (n ‖A‖₁ eps)` with
`L` the lower triangle of `F` (`uplo = 'L'`), or `‖UᴴU - A‖₁ / (n ‖A‖₁ eps)` with `U` the
upper one, in Float64 (ComplexF64).
"""
function chol_ratio(F, uplo, A; eps)
    W = eltype(A) <: Complex ? ComplexF64 : Float64
    Fd, Ad = W.(Array(F)), W.(Array(A))
    P = uplo == 'L' ? LowerTriangular(Fd) * LowerTriangular(Fd)' : UpperTriangular(Fd)' * UpperTriangular(Fd)
    return opnorm(P .- Ad, 1) / (max(size(Ad, 1), 1) * opnorm(Ad, 1) * eps)
end

"""
    tpqr_q(V2, Tm, n, m, ib) -> Matrix{BigFloat or Complex{BigFloat}}

The orthogonal factor, of order n + m, of a triangle-on-top factorization (tsqrt!, ttqrt!,
LAPACK tpqrt): block b of columns ii:ii+sb-1 is I - V T_b Vᴴ with V = [unit rows ii:ii+sb-1;
V2's columns ii:ii+sb-1], applied in order; computed exactly.
"""
function tpqr_q(V2, Tm, n, m, ib)
    Vb, Tb = big.(Array(V2)), big.(Array(Tm))
    Q = Matrix{eltype(Vb)}(I, n + m, n + m)
    for ii in reverse(collect(1:ib:n))
        sb = min(ib, n - ii + 1)
        V = zeros(eltype(Vb), n + m, sb)
        for j in 1:sb
            V[ii+j-1, j] = 1
            V[n+1:n+m, j] = Vb[:, ii+j-1]
        end
        Q -= V * (UpperTriangular(Tb[1:sb, ii:ii+sb-1]) * (V' * Q))
    end
    return Q
end

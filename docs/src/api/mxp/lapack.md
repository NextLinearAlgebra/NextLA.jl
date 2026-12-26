```@meta
CurrentModule = NextLA.MixedPrecision
```

# Mixed-precision LAPACK

The recursive Cholesky and LU of `NextLA.MixedPrecision`, in `src/mxp/lapack`. Load them
with `using NextLA.MixedPrecision`.

```@autodocs
Modules = [MixedPrecision]
Pages = [
    "potrf_recursive_mxp.jl",
    "lu_recursive_mxp.jl",
]
Filter = x -> !(x isa Function && startswith(String(nameof(x)), "_"))
```

## Usage examples

Each example stands on its own and ends with a check that prints `true`. They need an NVIDIA GPU, so they are not run when the documentation is built.

### Cholesky with precisions from `adaptive_precisions`, then a solve

`potrf_recursive_mxp!` factors a `SymmMixedPrec` in place, and `TriMixedPrec(M)` hands the factor to
`trxm_recursive_mxp!` for the two triangular solves.

```julia
using NextLA.MixedPrecision, CUDA, LinearAlgebra

n = 2048
A = CUDA.rand(Float64, n, n)
S = A * A' + n * I                                 # symmetric positive definite

p = adaptive_precisions(S, DataType[Float16, Float32, Float64], 256, 1e-6)
M = SymmMixedPrec(S, 'L'; precisions = p)
potrf_recursive_mxp!(M)                            # S = L * L', L stored in M

L = TriMixedPrec(M)                                # the factor, without copying
B = CUDA.rand(Float64, n, 256)
X = copy(B)
trxm_recursive_mxp!('L', 'L', 'N', 1.0, 'S', L, X)    # L * Y = B
trxm_recursive_mxp!('L', 'L', 'T', 1.0, 'S', L, X)    # L' * X = Y

relerr(X, Y) = norm(X - Y) / norm(Y)
Lf = reconstruct_matrix(L)
relerr(Lf * Lf', S) < 1e-5 && relerr(S * X, B) < 1e-5

# output

true
```

### LU without pivoting, then a solve

`lu_recursive_mxp!` stores `L` (unit diagonal) and `U` in the same `FullMixedPrec`, and
`trxm_recursive_mxp!` reads either triangle of it.

```julia
using NextLA.MixedPrecision, CUDA, LinearAlgebra

n = 2048
A = CuArray(rand(n, n) + n * I)                    # diagonally dominant: no pivoting needed
M = FullMixedPrec(A; precisions = DataType[Float32, Float64])
lu_recursive_mxp!(M)                               # A = L * U, both stored in M

B = CUDA.rand(Float64, n, 256)
X = copy(B)
trxm_recursive_mxp!('L', 'L', 'N', 'U', 1.0, 'S', M, X)   # L * Y = B, unit diagonal
trxm_recursive_mxp!('L', 'U', 'N', 'N', 1.0, 'S', M, X)   # U * X = Y

norm(A * X - B) / norm(B) < 1e-5

# output

true
```

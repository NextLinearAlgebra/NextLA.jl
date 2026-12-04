```@meta
CurrentModule = NextLA
```

# Getting started

This page shows how to install NextLA and use it. The examples in [Using NextLA](@ref) cover the
two parts of the library (dense matrices and mixed precision), then show NextLA on
NVIDIA, AMD, Intel and Apple GPUs.

## Installation

```julia
using Pkg
Pkg.add("NextLA")   # latest registered release

# development version (main)
Pkg.add(url = "https://github.com/NextLinearAlgebra/NextLA.jl")
```

NextLA needs Julia 1.10 or later and is tested on 1.10, the latest release and nightly. For GPU support, also add the
backend package you want: `CUDA`, `AMDGPU`, `oneAPI` or `Metal`. To check an installation, run the
test suite as described in [Running the tests](dev/testing.md).

## Using NextLA

In-place routines (names ending in `!`) overwrite their inputs and follow the BLAS/LAPACK argument
conventions, including the character flags `side`, `uplo`, `trans` and `diag`.

### Dense matrices: solve a symmetric positive definite system

[`syrk!`](@ref) builds `S = A Aᵀ + n I`, [`potrf_recursive!`](@ref) factors it as `S = L Lᵀ`, two
calls to [`trsm!`](@ref) solve `S X = B`, and [`gemm!`](@ref) computes the residual.

```jldoctest
using NextLA          # for syrk!, potrf_recursive!, trsm!, gemm!
using LinearAlgebra   # for I, norm

n = 2048
A = rand(n, n)
B = rand(n, 256)

S = Matrix{Float64}(n * I, n, n)       # start from n I
syrk!('L', 'N', 1.0, A, 1.0, S)        # lower triangle: S = A Aᵀ + n I
potrf_recursive!(S)                    # Cholesky: L in the lower triangle

X = copy(B)
trsm!('L', 'L', 'N', 'N', 1.0, S, X)   # solve L Y = B
trsm!('L', 'L', 'T', 'N', 1.0, S, X)   # solve Lᵀ X = Y

R = copy(B)                            # residual R = B - (A Aᵀ + n I) X
gemm!(R, A * A' + n * I, X; alpha = -1.0, beta = 1.0)
norm(R) / norm(B) < 1e-10

# output

true
```

The same dense part of NextLA covers other kinds of systems:

- **General square matrix:** [`getrf2!`](@ref) computes an LU factorization with row pivoting,
  `laswp` applies the same row swaps to `B`, and two calls to [`trsm!`](@ref) solve `A X = B`. See
  [LU](api/dense/lapack/lu.md).
- **Least squares:** `NextLA.geqrt!` computes a QR factorization of `A`, `NextLA.unmqr!` applies `Qᵀ`
  to the right-hand side, and a triangular solve with `R` gives the solution. See
  [QR](api/dense/lapack/qr.md).

The [Dense matrices](@ref) manual page explains this in detail: which routine to choose, how the
recursive routines work, and pivoting.

### Mixed precision: the same solve with fewer bits

[`adaptive_precisions`](@ref NextLA.MixedPrecision.adaptive_precisions) picks a precision for each level of the block tree,
[`SymmMixedPrec`](@ref NextLA.MixedPrecision.SymmMixedPrec) stores `S` that way, [`potrf_recursive!`](@ref) factors it in place, and
[`unified_rectrxm!`](@ref) solves with the mixed-precision factor.

```jldoctest
using NextLA                  # for potrf_recursive!, unified_rectrxm!
using NextLA.MixedPrecision   # for adaptive_precisions, mixed-precision types
using LinearAlgebra           # for I, norm

n = 2048
A = rand(n, n)
S = A * A' + n * I                     # symmetric positive definite
B = rand(n, 256)

# pick a precision for each block level, store S that way, and factor it
p = adaptive_precisions(S, DataType[Float16, Float32, Float64], 256, 1e-6)
M = SymmMixedPrec(S, 'L'; precisions = p)
potrf_recursive!(M)                    # S = L Lᵀ, L stored in M
L = TriMixedPrec(M)                    # the factor, without copying

X = copy(B)
unified_rectrxm!('L', 'L', 'N', 1.0, 'S', L, X)   # solve L Y = B
unified_rectrxm!('L', 'L', 'T', 1.0, 'S', L, X)   # solve Lᵀ X = Y
norm(S * X - B) / norm(B) < 1e-5       # residual of the solve

# output

true
```

The [Mixed precision](@ref) manual page explains this in detail: how the matrix is split into
blocks, how to choose their precisions, and the other mixed-precision routines.

### On a GPU

Build the matrices on the GPU and call the same routines: NextLA uses the vendor library where it
wraps one and its own portable kernels otherwise, and mixed-precision matrices keep their data on
the device.

#### NVIDIA GPUs (CUDA)

```julia
using NextLA          # for potrf_recursive!, trsm!
using CUDA            # for CUDA.rand
using LinearAlgebra   # for I

n = 4096
A = CUDA.rand(Float64, n, n)
S = A * A' + n * I                     # on the GPU
B = CUDA.rand(Float64, n, 256)

F = potrf_recursive!(copy(S))          # Cholesky on the GPU
X = trsm!('L', 'L', 'N', 'N', 1.0, F, copy(B))   # solve L Y = B
trsm!('L', 'L', 'T', 'N', 1.0, F, X)             # solve Lᵀ X = Y
S * X ≈ B                              # output: true
```

#### AMD GPUs (AMDGPU)

```julia
using NextLA                  # for lu_recursive!, unified_rectrxm!
using NextLA.MixedPrecision   # for FullMixedPrec
using AMDGPU                  # for ROCArray
using LinearAlgebra           # for I, norm

n = 4096
A = ROCArray(rand(n, n) + n * I)       # diagonally dominant, on the GPU
B = ROCArray(rand(n, 256))

# A = L U in mixed precision: the off-diagonal blocks are stored in Float32
M = FullMixedPrec(A; precisions = DataType[Float32, Float64])
lu_recursive!(M)

X = copy(B)
unified_rectrxm!('L', 'L', 'N', 'U', 1.0, 'S', M, X)   # solve L Y = B
unified_rectrxm!('L', 'U', 'N', 'N', 1.0, 'S', M, X)   # solve U X = Y
norm(A * X - B) / norm(B) < 1e-5       # output: true
```

#### Intel GPUs (oneAPI)

```julia
using NextLA          # for trsm!, trmm!
using oneAPI          # for oneArray
using LinearAlgebra   # for I

n = 4096
L = oneArray(rand(Float32, n, n) + n * I)   # only its lower triangle is used
B = oneArray(rand(Float32, n, 256))

X = copy(B)
trsm!('L', 'L', 'N', 'N', 1f0, L, X)   # solve L X = B
Y = copy(X)
trmm!('L', 'L', 'N', 'N', 1f0, L, Y)   # multiply back: Y = L X
Y ≈ B                                  # output: true
```

#### Apple GPUs (Metal)

```julia
using NextLA          # for unified_rectrxm!
using Metal           # for MtlArray
using LinearAlgebra   # for I

n = 4096
L = MtlArray(rand(Float32, n, n) + n * I)   # Metal GPUs work in Float32
B = MtlArray(rand(Float32, n, 256))

X = copy(B)
unified_rectrxm!('L', 'L', 'N', 1f0, 'M', L, X)   # multiply: X = L B
unified_rectrxm!('L', 'L', 'N', 1f0, 'S', L, X)   # solve L Z = X: back to B
X ≈ B                                  # output: true
```

## Getting help

Questions, bug reports and feature requests go to the
[GitHub issues](https://github.com/NextLinearAlgebra/NextLA.jl/issues).

## Where to go next

- [Dense matrices](@ref): choosing a routine, how the recursive routines work, pivoting, tile QR
  and batched routines.
- [Mixed precision](@ref): the full guide to `NextLA.MixedPrecision`.
- [Backends and GPUs](@ref): which routine runs on which backend, and with which element types.
- [Benchmarks](@ref): speed against the vendor libraries.
- [API reference](api/dense/core.md): every routine, organised like the source; each page ends with
  more worked examples.

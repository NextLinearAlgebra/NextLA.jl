```@meta
CurrentModule = NextLA
```

# Getting started

This page shows how to install NextLA and use it. The examples in [Using NextLA](@ref) cover the
two parts of the library, dense matrices and mixed precision, on a GPU, then the routines that run on the CPU.

## Installation

```julia
using Pkg
Pkg.add("NextLA")   # latest registered release

# development version (main)
Pkg.add(url = "https://github.com/NextLinearAlgebra/NextLA.jl")
```

NextLA needs Julia 1.10 or later and is tested on 1.10, the latest release and nightly. For GPU support, also add the
backend package you want: `CUDA`, `AMDGPU` or `oneAPI`. To check an installation, run the
test suite as described in [Running the tests](dev/testing.md).

## Using NextLA

In-place routines (names ending in `!`) overwrite their inputs and follow the BLAS/LAPACK argument
conventions, including the character flags `side`, `uplo`, `trans` and `diag`.

The recursive routines, the triangular solves and Cholesky run on a GPU; QR and LU with pivoting also run on the CPU.
[Backends and GPUs](@ref) lists what runs where.

### Dense matrices: solve a symmetric positive definite system

[`potrf_recursive!`](@ref) factors `S = L Lᵀ`, and two calls to [`trxm_recursive!`](@ref) solve `S X = B`.

```julia
using NextLA          # for potrf_recursive!, trxm_recursive!
using CUDA            # for CUDA.rand
using LinearAlgebra   # for I

n = 4096
A = CUDA.rand(Float64, n, n)
S = A * A' + n * I                     # symmetric positive definite, on the GPU
B = CUDA.rand(Float64, n, 256)

F = potrf_recursive!(copy(S))          # Cholesky: L in the lower triangle

X = copy(B)
trxm_recursive!('L', 'L', 'N', 1.0, 'S', F, X)   # solve L Y = B
trxm_recursive!('L', 'L', 'T', 1.0, 'S', F, X)   # solve Lᵀ X = Y
S * X ≈ B

# output

true
```

For an AMD GPU, load `AMDGPU` in place of `CUDA` and make the matrices with `AMDGPU.rand`.

The [Dense matrices](@ref) manual page explains this in detail: which routine to choose, how the
recursive routines work, and pivoting.

### Mixed precision: the same solve with fewer bits

[`adaptive_precisions`](@ref NextLA.MixedPrecision.adaptive_precisions) picks a precision for each level of the block tree,
[`SymmMixedPrec`](@ref NextLA.MixedPrecision.SymmMixedPrec) stores `S` that way,
[`potrf_recursive_mxp!`](@ref NextLA.MixedPrecision.potrf_recursive_mxp!) factors it in place, and
[`trxm_recursive_mxp!`](@ref NextLA.MixedPrecision.trxm_recursive_mxp!) solves with the mixed-precision factor.

```julia
using NextLA.MixedPrecision   # for the mixed-precision types and routines
using CUDA                    # for CUDA.rand
using LinearAlgebra           # for I, norm

n = 2048
A = CUDA.rand(Float64, n, n)
S = A * A' + n * I                     # symmetric positive definite
B = CUDA.rand(Float64, n, 256)

# pick a precision for each block level, store S that way, and factor it
p = adaptive_precisions(S, DataType[Float16, Float32, Float64], 256, 1e-6)
M = SymmMixedPrec(S, 'L'; precisions = p)
potrf_recursive_mxp!(M)                # S = L Lᵀ, L stored in M
L = TriMixedPrec(M)                    # the factor, without copying

X = copy(B)
trxm_recursive_mxp!('L', 'L', 'N', 1.0, 'S', L, X)   # solve L Y = B
trxm_recursive_mxp!('L', 'L', 'T', 1.0, 'S', L, X)   # solve Lᵀ X = Y
norm(S * X - B) / norm(B) < 1e-5       # residual of the solve

# output

true
```

The [Mixed precision](@ref manual-mixed-precision) manual page explains this in detail: how the matrix is split into
blocks, how to choose their precisions, and the other mixed-precision routines.

### On the CPU: LU with pivoting

[`getrf2!`](@ref) computes `P A = L U` with row pivoting, [`laswp`](@ref) applies the same row swaps to `B`, and two
triangular solves of `LinearAlgebra` give `X`.

```jldoctest
using NextLA          # for getrf2!, laswp
using LinearAlgebra   # for ldiv!

n = 2048
A = rand(n, n)
B = rand(n, 16)

F = copy(A)
ipiv = zeros(Int, n)
getrf2!(F, ipiv, 0)                    # P A = L U, both stored in F

X = copy(B)
laswp(X, 1, n, ipiv, 1)                # X = P B
ldiv!(UnitLowerTriangular(F), X)       # solve L Y = P B
ldiv!(UpperTriangular(F), X)           # solve U X = Y
A * X ≈ B

# output

true
```

For **least squares**, `NextLA.geqrt!` computes a QR factorization of `A`, `NextLA.unmqr!` applies `Qᵀ` to the right-hand
side, and a triangular solve with `R` gives the solution. See [QR](api/dense/lapack/qr.md).

### On an Intel GPU

oneAPI has the two products [`GEMM_ADD!`](@ref) and [`GEMM_SUB!`](@ref):

```julia
using NextLA          # for GEMM_ADD!
using oneAPI          # for oneArray

A = oneArray(rand(Float32, 1024, 512))
B = oneArray(rand(Float32, 512, 1024))
C = oneAPI.zeros(Float32, 1024, 1024)

GEMM_ADD!(A, B, C)                     # C = C + A B
Array(C) ≈ Array(A) * Array(B)

# output

true
```

## Getting help

Questions, bug reports and feature requests go to the
[GitHub issues](https://github.com/NextLinearAlgebra/NextLA.jl/issues).

## Where to go next

- [Dense matrices](@ref): choosing a routine, how the recursive routines work, pivoting and tile QR.
- [Mixed precision](@ref manual-mixed-precision): the full guide to `NextLA.MixedPrecision`.
- [Backends and GPUs](@ref): which routine runs on which backend, and with which element types.
- [Benchmarks](@ref): speed against the vendor libraries.
- [API reference](api/dense/core.md): every routine, organised like the source; each page ends with
  more worked examples.

```@meta
CurrentModule = NextLA
```

# Triangular solve and multiply

- [`trxm_recursive!`](@ref): recursive solve (`func = 'S'`) and multiply (`func = 'M'`). Its mixed-precision
  version, [`trxm_recursive_mxp!`](@ref MixedPrecision.trxm_recursive_mxp!), is under [Mixed-precision BLAS](@ref).
- [`trsm!`](@ref), [`trmm!`](@ref): the calls into the GPU library.
- `LeftLowerTRSM!`, `RightUpperTRMM!`, ...: KernelAbstractions kernels for one small triangle.

## Recursive TRSM and TRMM

```@docs
trxm_recursive!
trsm!
trmm!
```

## Kernels

```@autodocs
Modules = [NextLA]
Pages = [joinpath("trsm", "trsm_kernels.jl"), joinpath("trsm", "trmm.jl")]
Filter = x -> !(x isa Function && startswith(String(nameof(x)), "_"))
```

## Usage examples

The first two examples need an NVIDIA GPU, so they are not run when the documentation is built.

### Right-side solve with the conjugate transpose

```julia
using NextLA, CUDA, LinearAlgebra

n = 2048
A = CuArray(rand(ComplexF64, n, n) + n * I)
B = CUDA.rand(ComplexF64, 512, n)

X = trxm_recursive!('R', 'U', 'C', 0.5, 'S', A, copy(B))      # X * U' = 0.5 * B
X * triu(A)' ≈ 0.5 * B

# output

true
```

### Unit diagonal

With `diag = 'U'` the stored diagonal is not read, so here it holds `NaN`.

```julia
using NextLA, CUDA, LinearAlgebra

n = 2048
A = rand(n, n) / n
A[diagind(A)] .= NaN
B = rand(n, 256)

X = Array(trxm_recursive!('L', 'L', 'T', 'U', 1.0, 'S', CuArray(A), CuArray(B)))
transpose(UnitLowerTriangular(A)) * X ≈ B

# output

true
```

### A kernel on one small triangle

```jldoctest
using NextLA, LinearAlgebra

A = rand(256, 256) + 256I
B = rand(256, 64)

X = copy(B)
LeftLowerTRSM!(A, X)                     # L * X = B
LowerTriangular(A) * X ≈ B

# output

true
```

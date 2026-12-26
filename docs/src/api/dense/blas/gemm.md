```@meta
CurrentModule = NextLA
```

# Matrix multiply (GEMM)

`C := α op(A) op(B) + β C`:

- [`gemm_recursive!`](@ref): one GEMM call, chosen by the element types. Its mixed-precision version,
  [`gemm_recursive_mxp!`](@ref MixedPrecision.gemm_recursive_mxp!), is under [Mixed-precision BLAS](@ref).
- [`gemm!`](@ref), [`gemmEx!`](@ref): the calls into the GPU library.
- [`GEMM_ADD!`](@ref), [`GEMM_SUB!`](@ref): add or subtract a product, as the recursive solves use them.

## Routines

```@autodocs
Modules = [NextLA]
Pages = [joinpath("gemm", "gemm_recursive.jl")]
Filter = x -> !(x isa Function && startswith(String(nameof(x)), "_"))
```

```@docs
GEMM_ADD!
GEMM_SUB!
```

## Usage examples

These examples need an NVIDIA GPU, so they are not run when the documentation is built.

### One element type

```julia
using NextLA, CUDA

A = CUDA.rand(Float32, 2048, 1024)
B = CUDA.rand(Float32, 1024, 2048)
C = CUDA.rand(Float32, 2048, 2048)
C0 = copy(C)

gemm_recursive!(-1f0, A, B, 1f0, C)      # C = C - A * B
C ≈ C0 - A * B

# output

true
```

### `Float16` inputs, `Float32` result

```julia
using NextLA, CUDA

A = CUDA.rand(Float16, 2048, 1024)
B = CUDA.rand(Float16, 1024, 2048)
C = CUDA.zeros(Float32, 2048, 2048)

gemm_recursive!(1f0, A, B, 0f0, C)       # one cuBLAS GEMMEx call
isapprox(C, Float32.(A) * Float32.(B); rtol = 1e-4)

# output

true
```

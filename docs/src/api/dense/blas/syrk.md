```@meta
CurrentModule = NextLA
```

# Symmetric rank-k update (SYRK)

`C := α A Aᵀ + β C` on one triangle of `C`:

- [`syrk_recursive!`](@ref): recursive SYRK, also for `Float16`. Its mixed-precision version,
  [`syrk_recursive_mxp!`](@ref MixedPrecision.syrk_recursive_mxp!), is under [Mixed-precision BLAS](@ref).
- [`syrk!`](@ref): the call into the GPU library.

```@autodocs
Modules = [NextLA]
Pages = [joinpath("syrk", "syrk_recursive.jl")]
Filter = x -> !(x isa Function && startswith(String(nameof(x)), "_"))
```

## Usage examples

These examples need an NVIDIA GPU, so they are not run when the documentation is built.

The other triangle of `C` stays as it was:

```julia
using NextLA, CUDA, LinearAlgebra

A = CUDA.rand(Float64, 2048, 1024)
C = CUDA.rand(Float64, 2048, 2048)
C0 = copy(C)

syrk_recursive!(1.0, A, 1.0, C; uplo = 'U')      # upper triangle: C = C + A * Aᵀ
triu(C) ≈ triu(C0 + A * A') && tril(C, -1) == tril(C0, -1)

# output

true
```

`Float16` rows with a `Float32` result, which cuBLAS SYRK does not have:

```julia
using NextLA, CUDA, LinearAlgebra

A = CUDA.rand(Float16, 2048, 1024)
C = CUDA.zeros(Float32, 2048, 2048)

syrk_recursive!(1f0, A, 0f0, C)                  # lower triangle
isapprox(tril(C), tril(Float32.(A) * Float32.(A)'); rtol = 1e-4)

# output

true
```

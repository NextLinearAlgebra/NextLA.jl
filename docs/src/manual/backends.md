```@meta
CurrentModule = NextLA
```

# Backends and GPUs

NextLA picks the code to run from the arrays it is given. Calls into a GPU library live in
[package extensions](https://pkgdocs.julialang.org/v1/creating-packages/#Conditional-loading-of-code-in-packages-(Extensions))
under `ext/`, which Julia loads automatically when the matching GPU package is loaded:

| Extension         | Loaded by      | Libraries used     |
|:------------------|:---------------|:-------------------|
| `NextLACUDAExt`   | `using CUDA`   | cuBLAS, cuSOLVER   |
| `NextLAAMDGPUExt` | `using AMDGPU` | rocBLAS, rocSOLVER |
| `NextLAoneAPIExt` | `using oneAPI` | oneMKL             |

The small triangular kernels, the tiled LU and the QR kernels are written once with
[KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) and need no extension.

## Usage

```julia
using NextLA, CUDA, LinearAlgebra

A = rand(Float32, 100, 100)
S = CuArray(A * A' + 100I)   # move the matrix to the GPU once

potrf_recursive!(S)          # runs on the GPU
```

Keep all operands on the same device: NextLA does not move data between host and device for you.

## What runs where

"library" is a call into the GPU library, "recursive" is NextLA's recursion on top of it, and "kernels" is NextLA's
own code. A dash means there is no method.

| Routine | CPU | CUDA | AMDGPU | oneAPI |
|:--|:--|:--|:--|:--|
| [`gemm!`](@ref), [`gemmEx!`](@ref), [`gemm_recursive!`](@ref) | — | library | library | — |
| [`GEMM_ADD!`](@ref), [`GEMM_SUB!`](@ref) | — | library | library | library |
| [`trsm!`](@ref), [`trmm!`](@ref) | — | library | library | — |
| [`trxm_recursive!`](@ref) | — | recursive | recursive | — |
| [`syrk!`](@ref) | — | library | library | — |
| [`syrk_recursive!`](@ref) | — | recursive | — | — |
| [`potrf!`](@ref) | — | library | library | — |
| [`potrf_recursive!`](@ref) | — | recursive | recursive, not `Float16` | — |
| [`lu_recursive!`](@ref) | — | recursive | — | — |
| [`lu_recursive_nopiv!`](@ref) | recursive | — | — | — |
| [`getrf2!`](@ref), `lu!(::NextLAMatrix)` | recursive | — | — | — |
| [`tile_lu_factor!`](@ref) | — | kernels | kernels | kernels |
| `LeftLowerTRSM!`, `LeftLowerTRMM!`, ... | kernels | kernels | kernels | kernels |
| QR: `geqrt!`, `tsqrt!`, `ttqrt!`, `unmqr!`, `tsmqr!`, `ttmqr!`, ... | kernels | kernels | kernels | kernels |

Mixed precision:

| Routine | CPU | CUDA | AMDGPU | oneAPI |
|:--|:--|:--|:--|:--|
| building and reading the containers, `quantize`, `adaptive_precisions` | yes | yes | yes | yes |
| [`gemm_recursive_mxp!`](@ref MixedPrecision.gemm_recursive_mxp!), [`trxm_recursive_mxp!`](@ref MixedPrecision.trxm_recursive_mxp!) | — | recursive | recursive | — |
| [`syrk_recursive_mxp!`](@ref MixedPrecision.syrk_recursive_mxp!), [`potrf_recursive_mxp!`](@ref MixedPrecision.potrf_recursive_mxp!), [`lu_recursive_mxp!`](@ref MixedPrecision.lu_recursive_mxp!) | — | recursive | — | — |

The tests run on the CPU and on NVIDIA GPUs. The AMDGPU and oneAPI columns are what the code provides; they have not been
run on such GPUs.

Notes:

- cuBLAS has no `Float16` TRSM, TRMM or SYRK. [`trxm_recursive!`](@ref) and [`syrk_recursive!`](@ref) compute their
  `Float16` leaves in `Float32` copies and sum the updates between them in `Float32`.
- [`gemmEx!`](@ref) with only `Float16` matrices sums in `Float16`; with a `Float32` `C` it sums in `Float32`.
- On CUDA, a view whose rows are not consecutive is copied before the library call.
- On the CPU, use `LinearAlgebra` for matrix products, triangular solves and Cholesky.
- The QR kernels are not exported, except `parfb!`; call the others as `NextLA.geqrt!` and so on.

## Element types

| Type | Where |
|:--|:--|
| `Float32`, `Float64` | every routine |
| `ComplexF32`, `ComplexF64` | the dense routines, except `lu_recursive_nopiv!`; `potrf_recursive!` only when the matrix fits in one leaf (`n` ≤ `block_size`). Not in the mixed-precision matrices |
| `Float16` | everything except `trsm!`, `trmm!` and `syrk!`, which the GPU libraries do not have in `Float16`. `pamm!`, `tsmqr!` and the routines built on them have no `Float16` on a GPU |
| `BFloat16`, `Float8_E5M2` | storage types of the off-diagonal blocks in mixed precision; not covered by the tests |

A GPU without `Float64` support runs the routines in the other types.

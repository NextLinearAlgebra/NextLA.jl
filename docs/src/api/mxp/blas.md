```@meta
CurrentModule = NextLA.MixedPrecision
```

# Mixed-precision BLAS

The recursive GEMM, triangular solve/multiply and SYRK of `NextLA.MixedPrecision`,
in `src/mxp/blas`. Load them with `using NextLA.MixedPrecision`.

```@autodocs
Modules = [MixedPrecision]
Pages = [
    "gemm_recursive_mxp.jl",
    "trxm_recursive_mxp.jl",
    "syrk_recursive_mxp.jl",
]
Filter = x -> !(x isa Function && startswith(String(nameof(x)), "_"))
```

## Usage examples

The example stands on its own and ends with a check that prints `true`: the relative error of
the mixed-precision result against the same computation in `Float64`, with a tolerance that
matches the coarsest precision used. It needs an NVIDIA GPU, so it is not run when the documentation is built.

### GEMM and SYRK updates into mixed-precision containers

`gemm_recursive_mxp!` updates a `FullMixedPrec` and `syrk_recursive_mxp!` the stored triangle of a
`SymmMixedPrec`, from ordinary dense factors.

```julia
using NextLA.MixedPrecision, CUDA, LinearAlgebra

n, k = 2048, 512
A = CUDA.rand(Float64, n, k)
B = CUDA.rand(Float64, k, n)
C = CUDA.rand(Float64, n, n)

F = FullMixedPrec(C; precisions = DataType[Float32, Float64])
gemm_recursive_mxp!(-1.0, A, B, 1.0, F)            # F = C - A * B

S = SymmMixedPrec(C + C', 'L'; precisions = DataType[Float32, Float64])
syrk_recursive_mxp!(1.0, A, 0.5, S)                # S = A * A' + (C + C') / 2

relerr(X, Y) = norm(X - Y) / norm(Y)
relerr(reconstruct_matrix(F), C - A * B) < 1e-5 &&
    relerr(reconstruct_matrix(S), A * A' + (C + C') / 2) < 1e-5

# output

true
```

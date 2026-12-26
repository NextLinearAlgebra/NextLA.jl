```@meta
CurrentModule = NextLA
```

# Cholesky

Factorizations `A = L Lᵀ` or `A = Uᵀ U` of symmetric positive definite matrices on a GPU.

| Routine                    | Algorithm                                             |
|:---------------------------|:------------------------------------------------------|
| [`potrf_recursive!`](@ref) | recursive 2×2 blocking over `potrf!`, TRSM and SYRK   |
| [`potrf!`](@ref)           | one call to the GPU library                           |

The mixed-precision version, [`potrf_recursive_mxp!`](@ref MixedPrecision.potrf_recursive_mxp!), is under
[Mixed-precision LAPACK](@ref).

```@autodocs
Modules = [NextLA]
Pages = [joinpath("cholesky", "potrf_recursive.jl")]
Filter = x -> !(x isa Function && startswith(String(nameof(x)), "_"))
```

## Usage examples

These examples need an NVIDIA GPU, so they are not run when the documentation is built.

### Solve `S * X = B`

```julia
using NextLA, CUDA, LinearAlgebra

n = 4096
M = CUDA.rand(Float64, n, n)
S = M * M' + n * I
B = CUDA.rand(Float64, n, 256)

F = potrf_recursive!(copy(S), 1024)                # S = L * Lᵀ, blocks of at most 1024 rows
X = copy(B)
trxm_recursive!('L', 'L', 'N', 1.0, 'S', F, X)     # L * Y = B
trxm_recursive!('L', 'L', 'T', 1.0, 'S', F, X)     # Lᵀ * X = Y
S * X ≈ B

# output

true
```

### Upper factor

With `uplo = 'U'`, [`potrf_recursive!`](@ref) writes `U` with `S = Uᵀ * U` and leaves the strict lower triangle as
it was.

```julia
using NextLA, CUDA, LinearAlgebra

n = 2048
M = CUDA.rand(Float64, n, n)
S = M * M' + n * I

F = potrf_recursive!(copy(S), 512; uplo = 'U')
U = triu(F)
U' * U ≈ S && tril(F, -1) == tril(S, -1)

# output

true
```

### Matrices that are not positive definite

[`potrf!`](@ref) returns the order of the first leading minor that is not positive definite;
[`potrf_recursive!`](@ref) throws `PosDefException` with the same order.

```julia
using NextLA, CUDA, LinearAlgebra

n = 1024
M = rand(n, n)
S = M * M' + n * I
S[700, 700] = -1.0                                 # the leading minor of order 700 is not positive definite

info = potrf!(CuArray(S), 'L')
err = try
    potrf_recursive!(CuArray(S), 256)
catch e
    e
end
info == 700 && err == PosDefException(700)

# output

true
```

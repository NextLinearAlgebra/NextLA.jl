```@meta
CurrentModule = NextLA
```

# LU

| Routine                                | Pivoting  | Arrays | Notes                                            |
|:---------------------------------------|:----------|:-------|:-------------------------------------------------|
| `LinearAlgebra.lu!(::NextLAMatrix)`    | partial (default), complete, row-nonzero or none | CPU | [`getrf2!`](@ref) for the default; NextLA's generic loop for the others |
| [`getrf2!`](@ref)                      | partial   | CPU | recursive LAPACK `getrf2`                        |
| [`lu_recursive!`](@ref)                | none      | NVIDIA GPU | recursive, square matrices                |
| [`lu_recursive_nopiv!`](@ref)          | none      | CPU | recursive, any shape                             |
| [`tile_lu_factor!`](@ref)              | partial, within each tile | GPU | tiled                            |

!!! warning
    The unpivoted routines require a matrix that needs no pivoting, e.g. a diagonally dominant
    one. A zero pivot throws `ZeroPivotException`; small pivots are not checked.

The mixed-precision version, [`lu_recursive_mxp!`](@ref MixedPrecision.lu_recursive_mxp!), is under
[Mixed-precision LAPACK](@ref).

## Pivoted LU (LAPACK style)

```@autodocs
Modules = [NextLA]
Pages = [joinpath("lu", "lu_pivot.jl")]
Filter = x -> !(x isa Function && startswith(String(nameof(x)), "_"))
```

## Recursive and tiled LU

```@autodocs
Modules = [NextLA]
Pages = [joinpath("lu", "lu_recursive.jl"), joinpath("lu", "lu_tiled.jl")]
Filter = x -> !(x isa Function && startswith(String(nameof(x)), "_"))
```

## Usage examples

Each example stands on its own and ends with a check that prints `true`.

Pivoted LU of a `NextLAMatrix`, then a solve with several right-hand sides through the returned
`LinearAlgebra.LU` object:

```jldoctest
using NextLA, LinearAlgebra

A = rand(2048, 2048)
B = rand(2048, 16)

F = lu!(NextLAMatrix{Float64}(copy(A)))   # partial pivoting, computed by getrf2!
X = F \ B
A * X ≈ B

# output

true
```

[`getrf2!`](@ref) called directly returns LAPACK's pivot vector; [`laswp`](@ref) applies those row
interchanges to the right-hand side before the two triangular solves:

```jldoctest
using NextLA, LinearAlgebra

n = 2048
A = rand(n, n)
b = rand(n, 1)

F = copy(A)
ipiv = zeros(Int, n)
_, _, info = getrf2!(F, ipiv, 0)

x = copy(b)
laswp(x, 1, n, ipiv, 1)                  # x := P * b
ldiv!(UnitLowerTriangular(F), x)         # solve L y = P b
ldiv!(UpperTriangular(F), x)             # solve U x = y
info == 0 && A * x ≈ b

# output

true
```

[`lu_recursive_nopiv!`](@ref) factors a tall panel; `L` is unit lower trapezoidal and `U` square:

```jldoctest
using NextLA, LinearAlgebra

m, n = 4096, 1024
A = rand(m, n)
A[1:n, :] += m * I                # needs no pivoting

F = NextLA.lu_recursive_nopiv!(copy(A), 256)
L = tril(F, -1) + Matrix(I, m, n)
U = triu(F[1:n, :])
L * U ≈ A

# output

true
```

The next two need an NVIDIA GPU, so they are not run when the documentation is built. Unpivoted recursive LU of a
diagonally dominant matrix, used to solve a system:

```julia
using NextLA, CUDA, LinearAlgebra

n = 4096
A = CuArray(rand(n, n) + n * I)
B = CUDA.rand(Float64, n, 16)

F = lu_recursive!(copy(A), 1024)
X = copy(B)
trxm_recursive!('L', 'L', 'N', 'U', 1.0, 'S', F, X)   # solve L Y = B (unit diagonal)
trxm_recursive!('L', 'U', 'N', 'N', 1.0, 'S', F, X)   # solve U X = Y
A * X ≈ B

# output

true
```

[`tile_lu_factor!`](@ref) pivots within each 32×32 tile and returns the row permutation as a matrix:

```julia
using NextLA, CUDA, LinearAlgebra

n = 1024
A = rand(n, n) + n * I
F, P = tile_lu_factor!(CuArray(A), 32)
F = Array(F)
UnitLowerTriangular(F) * UpperTriangular(F) ≈ Array(P) * A

# output

true
```

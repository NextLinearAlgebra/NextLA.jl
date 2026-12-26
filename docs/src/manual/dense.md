```@meta
CurrentModule = NextLA
```

# Dense matrices

The dense part of NextLA, loaded with `using NextLA`, works on ordinary matrices that hold one
element type: `Matrix` on the CPU, or a GPU array such as `CuArray`. This page explains which
routine to choose and how they work; the [API reference](@ref "Dense core") documents each one.

## Choosing a routine

| Task | Routines | Arrays | Use it when |
|:--|:--|:--|:--|
| Multiply, `C = αAB + βC` | [`gemm_recursive!`](@ref) | GPU | inputs and output in one type or in different ones |
| Triangular solve or multiply | [`trxm_recursive!`](@ref) | GPU | solve (`'S'`) or multiply (`'M'`), in one call |
| Rank-k update, `C = αAAᵀ + βC` | [`syrk_recursive!`](@ref) | NVIDIA GPU | also for `Float16` |
| Cholesky, `A = LLᵀ` | [`potrf_recursive!`](@ref) | GPU | symmetric positive definite matrices |
| LU, `PA = LU` | [`getrf2!`](@ref) | CPU | general matrices, partial (row) pivoting |
| | [`lu_recursive!`](@ref) | NVIDIA GPU | square matrices that need no pivoting |
| | [`lu_recursive_nopiv!`](@ref) | CPU | matrices of any shape that need no pivoting |
| | [`tile_lu_factor!`](@ref) | GPU | pivoting within `n × n` tiles only |
| QR, `A = QR` | `NextLA.geqrt!`, `NextLA.unmqr!` | CPU and GPU | a QR of one tile, and applying `Q` |
| | `NextLA.tsqrt!`, `NextLA.ttqrt!` and their `*mqr!` partners | CPU and GPU | tile QR, one tile at a time (see below) |

[`gemm!`](@ref), [`gemmEx!`](@ref), [`syrk!`](@ref), [`trsm!`](@ref), [`trmm!`](@ref) and [`potrf!`](@ref) call the GPU
library directly. On the CPU, use `LinearAlgebra` for these.

In-place routines (names ending in `!`) overwrite their inputs and follow the BLAS/LAPACK argument
conventions: the character flags `side` (`'L'` or `'R'`), `uplo` (`'L'` or `'U'`), `trans`
(`'N'`, `'T'` or `'C'`) and `diag` (`'N'` or `'U'`). Which backend runs which routine, and
with which element types, is on [Backends and GPUs](@ref).

## How the recursive routines work

[`potrf_recursive!`](@ref), [`lu_recursive!`](@ref), [`trxm_recursive!`](@ref) and [`syrk_recursive!`](@ref)
all use the same idea. ([`gemm_recursive!`](@ref) is one GEMM call; its mixed-precision version recurses.) The matrix is
split into a 2 × 2 block partition,

```
┌─────┬─────┐
│ A11 │ A12 │
├─────┼─────┤
│ A21 │ A22 │
└─────┴─────┘
```

the routine calls itself on the diagonal blocks `A11` and `A22`, and the off-diagonal block is
handled by large matrix products (GEMM). For Cholesky, for example: factor `A11 = L11 L11ᵀ`, solve
for `L21` with a triangular solve, update `A22 -= L21 L21ᵀ`, then factor `A22`.

- **Where it splits.** At `n ÷ 2` when `n` is a power of two, otherwise at the largest power of
  two below `n`, so most blocks have power-of-two sizes.
- **Where it stops.** A block that is small enough goes to the GPU library: at most 4096 rows in
  `potrf_recursive!`, 2048 in `lu_recursive!`, 256 in `syrk_recursive!`, and 256 (solve) or 16 (multiply) in
  `trxm_recursive!`. All but the last can be changed.
- **Why.** Almost all the work ends up in large GEMMs, which run near peak speed on GPUs.

## Pivoting

| Routine | Pivoting | Matrices it suits |
|:--|:--|:--|
| [`getrf2!`](@ref), `lu!(NextLAMatrix(A))` | partial: rows | any square or rectangular matrix |
| `lu!(NextLAMatrix(A), CompletePivoting())` | rows and columns | small matrices |
| [`tile_lu_factor!`](@ref) | partial, within each `n × n` tile | diagonally dominant matrices, or ones that need only in-tile pivoting |
| [`lu_recursive!`](@ref), [`lu_recursive_nopiv!`](@ref) | none | matrices that need no pivoting, such as diagonally dominant ones |

Without pivoting, a zero pivot throws `ZeroPivotException`, and a small one is not checked, so use
the unpivoted routines only when the matrix is known to be safe.

## Tile QR

The QR routines follow the tile algorithms of PLASMA: the matrix is cut into square tiles, and
each step works on one or two tiles.

1. `NextLA.geqrt!` computes the QR factorization of a diagonal tile, storing `R` in its upper
   triangle and the Householder reflectors below it (compact WY form, with the factor `T`).
2. `NextLA.tsqrt!` (triangle on square) or `NextLA.ttqrt!` (triangle on triangle) eliminates a
   tile below the diagonal against the `R` above it.
3. `NextLA.unmqr!`, `NextLA.tsmqr!` and `NextLA.ttmqr!` apply the same transformations to the
   tiles to the right, or to a right-hand side.

These routines are not exported. A least-squares solve with `geqrt!` and `unmqr!`, and examples of
the tile kernels, are on the [QR](@ref "QR and Householder kernels") API page.

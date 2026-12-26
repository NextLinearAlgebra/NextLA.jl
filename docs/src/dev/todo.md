# Roadmap

What is in progress in NextLA.jl.

🟡 partly done · 🔄 on a branch

## BLAS

| | Routine | State | Branch |
|:-:|:--|:--|:--|
| 🟡 | axpy | `axpy!` needs the scalar and both vectors to have the same type | — |
| 🔄 | symm, syr2k | new routines, on the kernel backends below | `feature/cutile-linear-algebra` |
| 🔄 | kernel backends, with cuTile.jl for NVIDIA GPUs | gemm, syrk, trsm, trmm and Cholesky, also for mixed precision | `feature/cutile-linear-algebra` |

## Cholesky

| | Routine | State | Branch |
|:-:|:--|:--|:--|
| 🔄 | left-looking potrf kernel | GPU kernel, experimental | `xavier-benchmarking`, `vicki-development` |
| 🔄 | sparse recursive Cholesky | prototype and benchmarks | `vicki-development` |

## LU

| | Routine | State | Branch |
|:-:|:--|:--|:--|
| 🟡 | getrf, partial pivoting on a GPU | `lu_base!` up to n = 32; `tile_lu_factor!` pivots only within a tile | — |
| 🟡 | tile LU kernels (getrf_incpiv, gessm, ssssm) | used inside `tile_lu_factor!`; no pivoting across tiles | — |

## QR

| | Routine | State | Branch |
|:-:|:--|:--|:--|
| 🟡 | geqrf (blocked QR with τ) | `geqrt!` factors one tile; no routine for a whole matrix | — |
| 🔄 | 2.5D QR, CholeskyQR3 | `geqrf_2p5d!`, `scqr3!` | `fda/scqr3-schur` |
| 🔄 | CholeskyQR3 on several GPUs | scripts, NVIDIA only; not in the package yet | `fda/scqr3-schur` |
| 🔄 | recursive QR | experimental, NVIDIA only | `xavier-benchmarking`, `vicki-development` |

## Eigenvalues

| | Routine | State | Branch |
|:-:|:--|:--|:--|
| 🔄 | gehrd (Hessenberg), Schur form, QDWH | function names only, no code yet | `fda/scqr3-schur` |

## Singular values

| | Routine | State | Branch |
|:-:|:--|:--|:--|
| 🔄 | gebrd, gbbrd (bidiagonal reduction) | GPU only | `er/gbbrd`, `svd_ka` |
| 🔄 | bdsdc (bidiagonal SVD) | helper routines written; `sbdsdc!` itself not finished | `daka/sbdsdc` |
| 🔄 | gesvd (driver) | GPU, with the last step in LAPACK on the CPU | `er/gbbrd`, `svd_ka` |

## Mixed precision

| | Routine | State | Branch |
|:-:|:--|:--|:--|
| 🔄 | mixed-precision QR | experimental, NVIDIA only | `xavier-benchmarking`, `vicki-development` |
| 🔄 | mixed-precision solve / iterative refinement | benchmark scripts that call NVIDIA's solver; no NextLA routine yet | `el/mpir` |

# Benchmarks

Speed and accuracy of NextLA's recursive routines, dense and mixed precision, against the vendor
libraries on one GPU. All numbers are from the final runs of 2026-11-28/29 on the code of this version.

| | |
|:--|:--|
| GPU | NVIDIA GB10 (NVIDIA DGX Spark); CPU and GPU share LPDDR5X memory |
| CPU | 20-core Arm (10 × Cortex-X925, 10 × Cortex-A725); OpenBLAS with 10 threads |
| Software | NVIDIA driver 580.178.04 (CUDA 13.0); CUDA.jl 6.4.2, CUDA runtime 13.4.0 |
| Julia | 1.10.14, one thread |
| Timing | the fastest of at least 2 calls after an untimed warm-up; each size waits for an idle GPU, and runs pause until the GPU is at or below 60 °C (no thermal throttling was seen) |

To get the same numbers on your own machine, see [Run it on your machine](@ref bench-run).

How to read the charts:
- Runtime in milliseconds, on log scales (lower is better). Dashed lines are the vendor library
  or a fixed reference, solid lines NextLA. Click a legend entry to fade its line (click again to
  bring it back), or hover over an entry to highlight its line.
- Mixed-precision lines use the containers of `NextLA.MixedPrecision`. `F16/F32` means the
  off-diagonal blocks are stored in `Float16` and the diagonal leaves in `Float32`. The leaves are
  ``4096 \times 4096``, with ``\log_2(n/4096)`` levels, so at ``n = 4096``
  there is no split.
- The GB10 runs `Float64` at about 400 GFLOP/s on every library, so the speed is in the lower
  precisions.
- Under each chart, its numbers in GFLOP/s can be unfolded, computed from the runtime ``t`` and the
  routine's standard flop count:

  ```math
  \text{GFLOP/s} = \frac{\text{flops}(n)}{10^9\, t}
  ```

- Every size was run to the end, however long it took: the `Float64` lines at ``n = 32768`` take
  7–170 s per call on the GB10. A — in a table means that point was not measured.

## Speed

### GEMM: `recgemm!`, `gemmEx!`

``C \leftarrow C + AB``, square, ``2n^3`` flops.

```@raw html
<object class="nla-chart" type="image/svg+xml" data="../assets/benchmarks/gemm.svg" aria-label="GEMM: runtime against n" style="width:100%;max-width:900px;display:block;margin:0.5em 0"><img src="../assets/benchmarks/gemm.svg" alt="GEMM: runtime against n" style="width:100%"></object>
```

```@raw html
<details><summary>GEMM in GFLOP/s</summary>
```

| n | FP64 cuBLAS | FP64 NextLA | FP32 cuBLAS | FP32 NextLA | F32/F64 | F16/F64 | F16/F32 | F16 dense, F32 accum. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 420 | 424 | 19 117 | 19 527 | 417 | 417 | 19 161 | 58 637 |
| 8192 | 424 | 426 | 17 664 | 18 383 | 1 635 | 1 720 | 21 661 | 81 693 |
| 16384 | 425 | 425 | 15 774 | 15 625 | 1 752 | 2 181 | 17 663 | 75 521 |
| 32768 | 424 | 424 | 14 848 | 14 487 | 3 258 | 3 416 | 15 638 | 88 680 |

```@raw html
</details>
```

### SYRK: `recsyrk!`

``C \leftarrow C + AA^T``, lower triangle, ``n^3`` flops.

```@raw html
<object class="nla-chart" type="image/svg+xml" data="../assets/benchmarks/syrk.svg" aria-label="SYRK: runtime against n" style="width:100%;max-width:900px;display:block;margin:0.5em 0"><img src="../assets/benchmarks/syrk.svg" alt="SYRK: runtime against n" style="width:100%"></object>
```

```@raw html
<details><summary>SYRK in GFLOP/s</summary>
```

| n | FP64 cuBLAS | FP64 NextLA | FP32 cuBLAS | FP32 NextLA | F32/F64 | F16/F64 | F16/F32 | F16 dense, F32 accum. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 408 | 401 | 13 087 | 15 077 | 399 | 398 | 14 637 | 34 068 |
| 8192 | 409 | 433 | 8 394 | 18 515 | 767 | 769 | 16 286 | 55 116 |
| 16384 | 419 | 610 | 14 085 | 26 734 | 2 764 | 2 682 | 20 603 | 93 958 |
| 32768 | 420 | 613 | 13 998 | 26 323 | 4 842 | 3 382 | 18 931 | 107 914 |

```@raw html
</details>
```

### TRSM: `unified_rectrxm!` (solve)

``B \leftarrow L^{-1}B``, ``n`` right-hand sides, ``n^3`` flops.

```@raw html
<object class="nla-chart" type="image/svg+xml" data="../assets/benchmarks/trsm.svg" aria-label="TRSM: runtime against n" style="width:100%;max-width:900px;display:block;margin:0.5em 0"><img src="../assets/benchmarks/trsm.svg" alt="TRSM: runtime against n" style="width:100%"></object>
```

```@raw html
<details><summary>TRSM in GFLOP/s</summary>
```

| n | FP64 cuBLAS | FP64 NextLA | FP32 cuBLAS | FP32 NextLA | F32/F64 | F16/F64 | F16/F32 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 362 | 362 | 8 266 | 8 475 | 378 | 381 | 8 383 |
| 8192 | 392 | 392 | 12 304 | 12 576 | 703 | 719 | 15 040 |
| 16384 | 409 | 409 | 13 529 | 13 316 | 1 358 | 1 431 | 25 382 |
| 32768 | 414 | 414 | 14 293 | 13 831 | 2 527 | 2 791 | 34 356 |

```@raw html
</details>
```

### TRMM: `unified_rectrxm!` (multiply)

``B \leftarrow LB``, ``n`` columns, ``n^3`` flops.

```@raw html
<object class="nla-chart" type="image/svg+xml" data="../assets/benchmarks/trmm.svg" aria-label="TRMM: runtime against n" style="width:100%;max-width:900px;display:block;margin:0.5em 0"><img src="../assets/benchmarks/trmm.svg" alt="TRMM: runtime against n" style="width:100%"></object>
```

```@raw html
<details><summary>TRMM in GFLOP/s</summary>
```

| n | FP64 cuBLAS | FP64 NextLA | FP32 cuBLAS | FP32 NextLA | F32/F64 | F16/F64 | F16/F32 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 392 | 409 | 8 494 | 11 939 | 404 | 408 | 11 721 |
| 8192 | 414 | 418 | 6 573 | 14 707 | 793 | 812 | 19 272 |
| 16384 | 421 | 422 | 6 812 | 14 936 | 1 521 | 1 609 | 30 073 |
| 32768 | 420 | 420 | 6 870 | 14 560 | 2 763 | 3 147 | 37 737 |

```@raw html
</details>
```

### Cholesky: `potrf_recursive!`

``S = LL^T``, ``n^3/3`` flops.

```@raw html
<object class="nla-chart" type="image/svg+xml" data="../assets/benchmarks/cholesky.svg" aria-label="Cholesky: runtime against n" style="width:100%;max-width:900px;display:block;margin:0.5em 0"><img src="../assets/benchmarks/cholesky.svg" alt="Cholesky: runtime against n" style="width:100%"></object>
```

```@raw html
<details><summary>Cholesky in GFLOP/s</summary>
```

| n | FP64 cuSOLVER | FP64 NextLA | FP32 cuSOLVER | FP32 NextLA | F32/F64 | F16/F64 | F16/F32 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 393 | 389 | 7 221 | 6 871 | 393 | 393 | 6 783 |
| 8192 | 415 | 393 | 10 224 | 10 117 | 376 | 377 | 9 328 |
| 16384 | 421 | 404 | 10 565 | 10 643 | 596 | 601 | 18 550 |
| 32768 | 420 | 415 | 11 760 | 13 937 | 1 080 | 1 089 | 23 862 |

```@raw html
</details>
```

### LU: `lu_recursive_nopiv!`, `lu_recursive!`

``A = LU`` (cuSOLVER: ``PA = LU``), ``2n^3/3`` flops; NextLA does not pivot, cuSOLVER `getrf!` does.

```@raw html
<object class="nla-chart" type="image/svg+xml" data="../assets/benchmarks/lu.svg" aria-label="LU: runtime against n" style="width:100%;max-width:900px;display:block;margin:0.5em 0"><img src="../assets/benchmarks/lu.svg" alt="LU: runtime against n" style="width:100%"></object>
```

```@raw html
<details><summary>LU in GFLOP/s</summary>
```

| n | FP64 cuSOLVER | FP64 NextLA | FP32 cuSOLVER | FP32 NextLA | F32/F64 | F16/F64 | F16/F32 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 347 | 413 | 3 142 | 7 623 | 396 | 397 | 7 403 |
| 8192 | 392 | 440 | 6 528 | 10 244 | 390 | 394 | 9 944 |
| 16384 | 408 | 452 | 10 249 | 13 418 | 621 | 632 | 14 241 |
| 32768 | 412 | 451 | 12 484 | 14 438 | 1 116 | 1 151 | 27 192 |

```@raw html
</details>
```

## Accuracy

Error of the mixed-precision result against the same computation in `Float64`, at ``n = 8192``
(one split: off-diagonal blocks in the first type, leaves in the second). A hat marks the computed
result (``\hat C``, ``\hat X``, ``\hat x``), and the norms are Frobenius norms:\n
| Routine | Error |
|:--|:--|
| GEMM | ``\|\hat C - C\| / \|C\|``, against the product in `Float64` |
| TRSM | ``\|L\hat X - B\| / (\|L\|\,\|\hat X\|)``, the residual |
| TRMM | ``\|\hat B - LB\| / \|LB\|``, against the product in `Float64` |
| Cholesky, LU | ``\|A\hat x - b\| / (\|A\|\,\|\hat x\|)``, the residual of a solve with the factors |

How the error of Cholesky grows
with n, for many more configurations, is in [the Euro-Par experiments](@ref bench-europar) below.

| Routine | Measures | F32/F64 | F16/F64 | F16/F32 |
|:---|:---|---:|---:|---:|
| GEMM | relative error of ``C`` | 8.4e-07 | 1.6e-04 | 1.6e-04 |
| SYRK | not measured on the GPU | — | — | — |
| TRSM | residual of ``X`` | 1.6e-09 | 4.1e-08 | 4.1e-08 |
| TRMM | relative error of ``B`` | 1.1e-07 | 3.1e-06 | 3.1e-06 |
| Cholesky | solve residual | 5.6e-10 | 3.1e-08 | 2.7e-08 |
| LU | solve residual | 5.4e-10 | 1.9e-08 | 2.1e-08 |

## Choosing precisions automatically

[`adaptive_precisions`](@ref NextLA.MixedPrecision.adaptive_precisions) picks the storage type of each
level from a target error ``\varepsilon``: `P = adaptive_precisions(A, U, n_min, ε)`, then the container is
built with `precisions = P`. It was run on 8 test matrices of size ``n = 16384``: kernel
matrices, block-graded matrices and randsvd matrices with condition numbers ``10^2`` to ``10^{10}``. Each
point is the median over the matrices; the dashed lines are the vendor library in `Float64` and
`Float32`. The error charts show the largest error over the matrices (backward error for the
factorizations, relative error for GEMM), with the line ``\text{error} = \varepsilon``.\n
### Cholesky: `potrf_recursive!` on `SymmMixedPrec`

```@raw html
<object class="nla-chart" type="image/svg+xml" data="../assets/benchmarks/adaptive-potrf-time.svg" aria-label="Cholesky: runtime against ε" style="width:100%;max-width:900px;display:block;margin:0.5em 0"><img src="../assets/benchmarks/adaptive-potrf-time.svg" alt="Cholesky: runtime against ε" style="width:100%"></object>
```

```@raw html
<object class="nla-chart" type="image/svg+xml" data="../assets/benchmarks/adaptive-potrf-error.svg" aria-label="Cholesky: error against ε" style="width:100%;max-width:900px;display:block;margin:0.5em 0"><img src="../assets/benchmarks/adaptive-potrf-error.svg" alt="Cholesky: error against ε" style="width:100%"></object>
```

### LU: `lu_recursive!` on `FullMixedPrec`

```@raw html
<object class="nla-chart" type="image/svg+xml" data="../assets/benchmarks/adaptive-lu-time.svg" aria-label="LU: runtime against ε" style="width:100%;max-width:900px;display:block;margin:0.5em 0"><img src="../assets/benchmarks/adaptive-lu-time.svg" alt="LU: runtime against ε" style="width:100%"></object>
```

```@raw html
<object class="nla-chart" type="image/svg+xml" data="../assets/benchmarks/adaptive-lu-error.svg" aria-label="LU: error against ε" style="width:100%;max-width:900px;display:block;margin:0.5em 0"><img src="../assets/benchmarks/adaptive-lu-error.svg" alt="LU: error against ε" style="width:100%"></object>
```

### GEMM: `recgemm!` into `FullMixedPrec`

```@raw html
<object class="nla-chart" type="image/svg+xml" data="../assets/benchmarks/adaptive-recgemm-time.svg" aria-label="GEMM: runtime against ε" style="width:100%;max-width:900px;display:block;margin:0.5em 0"><img src="../assets/benchmarks/adaptive-recgemm-time.svg" alt="GEMM: runtime against ε" style="width:100%"></object>
```

```@raw html
<object class="nla-chart" type="image/svg+xml" data="../assets/benchmarks/adaptive-recgemm-error.svg" aria-label="GEMM: error against ε" style="width:100%;max-width:900px;display:block;margin:0.5em 0"><img src="../assets/benchmarks/adaptive-recgemm-error.svg" alt="GEMM: error against ε" style="width:100%"></object>
```

Cholesky can fail with `PosDefException` when `Float16` (or, for the worst-conditioned matrix,
`Float32`) off-diagonal blocks are chosen: `adaptive_precisions` bounds the storage error in norm,
but rounding can still make the matrix lose positive definiteness. These runs are left out of the
charts: ``\varepsilon = 10^{-8}``: 1 of 8 matrices; ``\varepsilon = 10^{-4}``: 3 of 8 matrices. LU and GEMM did not fail.

## [The Euro-Par 2026 experiments: `potrf_recursive!` on `SymmMixedPrec`](@id bench-europar)

The Cholesky experiments of Carrica, Alomairy, Ringoot and Edelman, *Hierarchical Recursive
Precision for Accelerating Symmetric Linear Solves on MXUs* (Euro-Par 2026, [Citing NextLA](../citing.md)
[3]), rerun with `potrf_recursive!(SymmMixedPrec(A, 'L'; precisions = P))` against cuSOLVER
`LAPACK.potrf!('L', A)`. A configuration lists the
storage types from the outermost off-diagonal level to the diagonal leaves: `[F16, F16, F32]` is
two levels of `Float16` off-diagonal blocks and `Float32` leaves of size ``n/4``. "Pure T" is
`potrf_recursive!(A)` on a dense `CuMatrix{T}`. The test matrices are random, symmetric, with ``n`` added to the
diagonal, as in the paper.

```@raw html
<object class="nla-chart" type="image/svg+xml" data="../assets/benchmarks/europar-cholesky-time.svg" aria-label="Cholesky: runtime against n" style="width:100%;max-width:900px;display:block;margin:0.5em 0"><img src="../assets/benchmarks/europar-cholesky-time.svg" alt="Cholesky: runtime against n" style="width:100%"></object>
```

```@raw html
<object class="nla-chart" type="image/svg+xml" data="../assets/benchmarks/europar-cholesky-error.svg" aria-label="Cholesky: error against n" style="width:100%;max-width:900px;display:block;margin:0.5em 0"><img src="../assets/benchmarks/europar-cholesky-error.svg" alt="Cholesky: error against n" style="width:100%"></object>
```

`Pure F16` stops at ``n = 32768``, where the matrix overflows `Float16`. The error is
``\|A - LL^T\|_F / \|A\|_F``, measured up to ``n = 16384``.\n
### Two real matrices

Cholesky of two symmetric positive definite matrices from the SuiteSparse collection, as in
Sec. 4.5 of the paper.

| Configuration | Pothen/bodyy5 (``n = 18589``): time, digits | Simon/raefsky4 (``n = 19779``): time, digits |
|:--|--:|--:|
| cuSOLVER F64 | 5.23 s, 16.1 | 6.25 s, 15.2 |
| cuSOLVER F32 | 0.36 s, 7.3 | not positive definite |
| Pure F64 | 5.47 s, 16.1 | 6.56 s, 15.0 |
| Pure F32 | 0.15 s, 7.3 | not positive definite |
| Pure F16 | 0.11 s, 3.4 | not positive definite |
| [F16, F32] | 0.20 s, 5.4 | not positive definite |
| [F16, F16, F32] | 0.15 s, 4.1 | not positive definite |
| [F16, F16, F16, F32] | 0.17 s, 4.1 | not positive definite |
| [F16, F32, F64] | 4.80 s, 5.4 | not positive definite |

*Digits* is ``-\log_{10}\left(\|A - LL^T\|_F / \|A\|_F\right)``. `Simon/raefsky4` (entries from about
``10^{-15}`` to ``10^{11}``) loses
positive definiteness in every type below `Float64`, for cuSOLVER too: it is beyond `Float32`
itself, not only beyond the mixed storage.

### Compared with the published results

Vicki Carrica's WHPC poster at ISC 2026 (on the [home page](../index.md)) gives the latest numbers
for these experiments, on an NVIDIA H200 and an AMD MI300X. Its speed-ups are against the vendor
routine in `Float64`; the ones here are computed the same way, on the GB10.
- **The trends match.** The gain from mixed precision grows with ``n``; `Pure F16` is the fastest and
  the least accurate (error about ``10^{-4}``; here ``3 \times 10^{-5}``); the mixed configurations keep an error
  of about ``10^{-6}`` (here ``8 \times 10^{-7}``); and recursive `Float64` matches cuSOLVER `Float64` (here 0.99×).
- **The speed-ups are much larger here,** because the GB10's `Float64` is slow: cuBLAS GEMM runs
  42× faster in `Float32` than in `Float64` on it, while the H200's `Float64` is much closer to
  its `Float32`. Against cuSOLVER `Float32`, the deep `Float16` configurations here are 2.3–2.9×
  faster at ``n = 65536``.
- `Pothen/bodyy5` factors in every configuration, and `Simon/raefsky4` only in `Float64`.

```@raw html
<object class="nla-chart" type="image/svg+xml" data="../assets/benchmarks/europar-speedups.svg" aria-label="Speed-ups over the vendor Float64 routine: poster (H200) against this GB10" style="width:100%;max-width:900px;display:block;margin:0.5em 0"><img src="../assets/benchmarks/europar-speedups.svg" alt="Speed-ups over the vendor Float64 routine: poster (H200) against this GB10" style="width:100%"></object>
```

| Result | Poster (H200) | Here (GB10) |
|:--|:--|:--|
| Cholesky, fastest mixed vs cuSOLVER F64, n = 32768 | 2.82× | 56.3× at ``n = 32768``, `[F16, F16, F16, F32]` |
| Cholesky, fastest mixed vs cuSOLVER F64, n = 65536 | 5.32× | 82.5× at ``n = 65536``, `[F16×5, F32]` |
| Cholesky, Pure F16 vs cuSOLVER F64 | 6.04× | 99.4× at ``n = 32768`` |
| SYRK, fastest mixed vs cuBLAS F64, n = 65536 | 27× | 174.0× at ``n = 32768``, `[F16, F16, F32]` |
| SYRK, Pure F16 vs cuBLAS F64, n = 65536 | 149× | 227.2× at ``n = 32768`` |
| TRSM, fastest mixed vs cuBLAS F64, n = 65536 | 5.3× | 85.8× at ``n = 32768``, `[F16×4, F32]` |
| TRSM, Pure F16 vs cuBLAS F64, n = 65536 | 6× | 141.9× at ``n = 32768`` |
| Cholesky, Pure F16 / mixed: error | about ``10^{-4}`` / ``10^{-6}`` | ``3 \times 10^{-5}`` / ``8 \times 10^{-7}`` (``n = 16384``) |
| Cholesky, recursive `Float64` vs cuSOLVER F64 | about 1× | 0.99× at ``n = 32768`` |
| Cholesky, fastest mixed vs rocSOLVER F64 on AMD MI300X, n = 32768 | 2.17× | not measured here (no AMD GPU) |

"Fastest mixed" is the fastest of the mixed configurations with `Float32` leaves at that size. Where
a size could not be run here, the largest size with both lines is used:
- SYRK and TRSM in `Float64` at ``n = 65536`` need about 103 GB (the matrix, the right-hand side and
  a copy to reset it) of the GB10's 110 GB, shared by the CPU and the GPU. They are still to be run,
  on an otherwise idle machine; until then those rows use ``n = 32768``.
- *Pure F16* stops at ``n = 32768``: the test matrix overflows `Float16` at 65536.

The poster's values are from its text and figures.

## [Run it on your machine](@id bench-run)

`benchmark/run.jl` in the repository times the six routines of [Speed](@ref) the same way, with
the same matrices, containers and timing rule. From the NextLA folder, set up the benchmark
environment once (add CUDA.jl for an NVIDIA GPU):

```bash
julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=benchmark -e 'using Pkg; Pkg.add("CUDA")'
```

Then run all six routines, or name some, as with the tests:

```bash
julia --project=benchmark benchmark/run.jl                              # all, on the GPU if CUDA works
julia --project=benchmark benchmark/run.jl gemm potrf --n=4096,8192     # some routines and sizes
julia --project=benchmark benchmark/run.jl --backends=CPU --leaf=1024   # on the CPU
```

It prints a GFLOP/s table per routine and writes every point to a results file. The options
and the timing rule are in
[Running the benchmarks](../dev/benchmarks.md) (`benchmark/README.md`).

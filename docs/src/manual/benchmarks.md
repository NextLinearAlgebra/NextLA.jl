# Benchmarks

NextLA's mixed-precision routines against the original code of paper [3] and against the vendor libraries, and the routines of papers [1] and [2] against the vendor libraries, all on one GPU, an NVIDIA GB10 (DGX Spark), with one method. The papers are listed on [Citing NextLA](@ref citing-citing-nextla). How it was measured is at [the end](@ref bench-method).

!!! note "Being updated"
    10 points (Cholesky Pure F64, SYRK Pure F64, TRSM Pure F64, TRSM [F16, F32, F64]) are from the source just before NextLA's latest container changes; they are being rerun.

## [Paper [3]: mixed-precision Cholesky, SYRK and TRSM](@id bench-paper3)

Paper [3] runs these routines on recursively split matrices whose blocks are stored in different precisions ([Mixed precision](@ref)). The table gives each code's speed over the vendor library at the leaf precision for the configurations the paper reports, at the paper's size, ``n = 65536``, wherever it fits in the GB10's memory. A configuration lists the off-diagonal precision at each level, then the leaf: `[F16, F16, F32]` has two levels of `Float16` off-diagonal blocks and `Float32` leaves.

| Configuration | Paper [3] (H200) | n | Paper code (GB10) | NextLA (GB10) | NextLA / paper code | Error: NextLA / paper code (n) | Share of the GB10 ceiling |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Cholesky [F16, F32, F64] | 1.21× | 64K | 1.76× | **2.69×** | 1.52× | 2.7e-08 / 4.7e-08 (32K) |  |
| Cholesky [F16, F16, F16, F32] | 3.29× | 64K | 2.48× | **2.32×** | 0.94× | 9.6e-08 / 1.1e-07 (32K) | 47% (paper: 22% of ~15×) |
| Cholesky [F16×6, F32] | 5.07× | 64K | 2.73× | **2.46×** | 0.90× | 9.7e-08 / 1.2e-07 (32K) | 50% (paper: 34% of ~15×) |
| Cholesky Pure F16 | 5.75× | 64K | 3.28× | **4.45×** | 1.36× | 6.0e-04 / 6.1e-04 (32K) |  |
| SYRK Pure F64 | 14.0× | 32K (64K does not fit in memory) | 0.99× | **1.10×** | 1.06× | 0.0e+00 / 7.6e-16 (16K) |  |
| SYRK [F16, F16, F32] | 9.00× | 64K | 1.81× | **1.21×** | 0.67× | 1.0e-04 / 2.4e-03 (16K) | 25% (paper: 60% of ~15×) |
| SYRK [F16×4, F32] | 12.5× | 64K | 3.32× | **1.21×** | 0.36× | 1.2e-04 / 2.6e-03 (16K) | 25% (paper: 83% of ~15×) |
| SYRK Pure F16 | 69.5× | 64K | 15.6× | **4.89×** | 0.89× | 2.2e-04 / 2.9e-03 (16K) |  |
| TRSM [F16×4, F32] | 4.90× | 64K | 2.25× | **2.74×** | 1.22× | 6.7e-04 / 5.2e-02 (16K) | 56% (paper: 33% of ~15×) |
| TRSM Pure F16 | 5.70× | 64K | 2.04× | **3.38×** | 1.66× | 7.0e-04 / 5.5e-02 (16K) |  |

The paper's speed-ups are out of reach on this GPU for any code: see [Why the speed-ups differ from the paper](@ref bench-ceiling). The last column compares each code with what the GPU allows.

NextLA is slower than the paper code on the deeper `Float16` Cholesky configurations and on SYRK, and as accurate or more accurate everywhere, because it keeps three things the paper code leaves out:

- it sums `Float16` products in `Float32` (the paper code in `Float16`);
- it solves off-diagonal blocks in a wider copy, rounded once;
- it checks every update for overflow and raises the block's scale instead of storing `Inf`.

One speed choice does cost accuracy: a `Float64` leaf updated from `Float16` or `Float32` rows sums that update in `Float32` (see [Mixed precision](@ref)). On the matrices the errors above are measured on, which add ``10nI``, the error changes by at most 3%. On less diagonally dominant matrices it grows: with `[F32, F64]` on ``AA^T + nI``, about 9×, and the README's example allows for it. The paper code rounds the whole leaf to `Float32` instead, so NextLA's error stays at or below the paper code's.

On Cholesky, timing NextLA without the overflow checks gains 0–8%, and summing in `Float16` gains another 0–6% while raising the error to the paper code's level; with both, NextLA runs at the paper code's speed (0.99–1.03× at 64K) with its error. The remaining gap is the price of the two safeguards. SYRK's gap is in the off-diagonal block products, which NextLA sums in `Float32`: about 20× lower error at 0.35–0.69× the speed.

### [Cholesky: `potrf_recursive!` on `SymmMixedPrec`](@id bench-potrf)

Speed over cuSOLVER `potrf` at the leaf precision, one panel per configuration (log scale; above 1× is faster than the vendor library). Each code is divided by the vendor routine run in its own environment.

![Cholesky: speed over cuSOLVER potrf, the paper's code and NextLA](../assets/benchmarks/v4-potrf.svg)

```@raw html
<details><summary>The numbers behind the Cholesky chart</summary>
```

| Configuration | n | Paper code | × vendor | NextLA | × vendor | NextLA / paper code | Build (s): paper / NextLA | Error: paper code | Error: NextLA |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure F32 | 16K | 0.14 s | 0.98× | 0.14 s | 0.99× | **1.00×** | – / – | 2.3e-08 | 2.3e-08 |
| Pure F32 | 32K | 0.855 s | 1.18× | 0.859 s | 1.18× | **1.00×** | – / – | 5.6e-08 | 5.6e-08 |
| Pure F32 | 64K | 6.9 s | 1.14× | 6.99 s | 1.12× | **0.99×** | – / – | – | – |
| Pure F16 | 16K | 0.122 s | 1.13× | 0.0585 s | 2.36× | **2.09×** | – / – | 6.0e-04 | 6.0e-04 |
| Pure F16 | 32K | 0.552 s | 1.83× | 0.286 s | 3.54× | **1.93×** | – / – | 6.1e-04 | 6.0e-04 |
| Pure F16 | 64K | 2.39 s | 3.28× | 1.76 s | 4.45× | **1.36×** | – / – | – | – |
| Pure F64 | 16K | 3.79 s | 0.96× | 3.66 s | 0.99× | **1.04×** | – / – | 3.3e-16 | 3.3e-16 |
| Pure F64 | 32K | 28.4 s | 1.03× | 28.3 s | 1.03× | **1.01×** | – / – | 3.3e-16 | 3.3e-16 |
| [F16, F32] | 16K | 0.138 s | 1.00× | 0.146 s | 0.95× | **0.95×** | 0.0375 / 0.0444 | 6.4e-08 | 6.4e-08 |
| [F16, F32] | 32K | 0.796 s | 1.27× | 0.827 s | 1.22× | **0.96×** | 0.134 / 0.152 | 9.2e-08 | 9.2e-08 |
| [F16, F32] | 64K | 4.97 s | 1.58× | 5.14 s | 1.52× | **0.97×** | 0.532 / 0.601 | – | – |
| [F16, F16, F32] | 16K | 0.122 s | 1.13× | 0.136 s | 1.01× | **0.89×** | 0.0315 / 0.0382 | 7.7e-08 | 7.1e-08 |
| [F16, F16, F32] | 32K | 0.614 s | 1.65× | 0.646 s | 1.57× | **0.95×** | 0.114 / 0.127 | 1.0e-07 | 9.4e-08 |
| [F16, F16, F32] | 64K | 3.89 s | 2.02× | 4.05 s | 1.93× | **0.96×** | 0.444 / 0.493 | – | – |
| [F16, F16, F16, F32] | 16K | 0.119 s | 1.16× | 0.137 s | 1.01× | **0.87×** | 0.0292 / 0.0324 | 8.4e-08 | 7.6e-08 |
| [F16, F16, F16, F32] | 32K | 0.538 s | 1.88× | 0.587 s | 1.72× | **0.92×** | 0.0977 / 0.118 | 1.1e-07 | 9.6e-08 |
| [F16, F16, F16, F32] | 64K | 3.16 s | 2.48× | 3.38 s | 2.32× | **0.94×** | 0.379 / 0.432 | – | – |
| [F16×5, F32] | 16K | 0.145 s | 0.96× | 0.163 s | 0.85× | **0.89×** | 0.0273 / 0.0304 | 9.0e-08 | 8.0e-08 |
| [F16×5, F32] | 32K | 0.583 s | 1.75× | 0.629 s | 1.61× | **0.93×** | 0.0984 / 0.106 | 1.1e-07 | 9.7e-08 |
| [F16×5, F32] | 64K | 3.08 s | 2.53× | 3.09 s | 2.53× | **1.00×** | 0.455 / 0.408 | – | – |
| [F16×6, F32] | 16K | 0.168 s | 0.82× | 0.196 s | 0.71× | **0.86×** | 0.0288 / 0.0303 | 9.3e-08 | 8.0e-08 |
| [F16×6, F32] | 32K | 0.647 s | 1.57× | 0.691 s | 1.47× | **0.94×** | 0.096 / 0.104 | 1.2e-07 | 9.7e-08 |
| [F16×6, F32] | 64K | 2.87 s | 2.73× | 3.18 s | 2.46× | **0.90×** | 0.395 / 0.37 | – | – |
| [F16×7, F32] | 16K | 0.196 s | 0.70× | 0.229 s | 0.60× | **0.86×** | 0.033 / 0.0413 | 9.7e-08 | 8.0e-08 |
| [F16×7, F32] | 32K | 0.76 s | 1.34× | 0.712 s | 1.42× | **1.07×** | 0.142 / 0.115 | 1.2e-07 | 9.7e-08 |
| [F16×7, F32] | 64K | 2.95 s | 2.65× | 3.28 s | 2.39× | **0.90×** | 0.38 / 0.379 | – | – |
| [F32, F32, F32, F64] | 16K | 1 s | 3.64× | 0.997 s | 3.65× | **1.00×** | 0.0328 / 0.05 | 2.6e-08 | 6.6e-12 |
| [F32, F32, F32, F64] | 32K | 7.08 s | 4.13× | 6.69 s | 4.37× | **1.06×** | 0.132 / 0.17 | 3.9e-08 | 3.5e-12 |
| [F32, F32, F32, F64] | 64K | 67.1 s | 3.46× | 51.2 s | 4.54× | **1.31×** | 0.526 / 1.01 | – | – |
| [F16, F32, F64] | 16K | 1.8 s | 2.02× | 1.53 s | 2.38× | **1.18×** | 0.0419 / 0.0499 | 5.4e-08 | 4.4e-08 |
| [F16, F32, F64] | 32K | 16.3 s | 1.79× | 11.2 s | 2.61× | **1.46×** | 0.156 / 0.182 | 4.7e-08 | 2.7e-08 |
| [F16, F32, F64] | 64K | 132 s | 1.76× | 86.5 s | 2.69× | **1.52×** | 0.617 / 1.38 | – | – |

```@raw html
</details>
```

Error: ``\|A - LL^T\|_F / \|A\|_F`` in `Float64`, on the paper's accuracy matrix ``(R/\sqrt{n})(R/\sqrt{n})^T + 10nI``, the same matrix for both codes. The build column is the container build alone; it is also inside every timed call.

### [SYRK: `recsyrk!` into `SymmMixedPrec`](@id bench-syrk)

Speed over cuBLAS `syrk` at the leaf precision, one panel per configuration (log scale; above 1× is faster than the vendor library). Each code is divided by the vendor routine run in its own environment.

![SYRK: speed over cuBLAS syrk, the paper's code and NextLA](../assets/benchmarks/v4-syrk.svg)

```@raw html
<details><summary>The numbers behind the SYRK chart</summary>
```

| Configuration | n | Paper code | × vendor | NextLA | × vendor | NextLA / paper code | Build (s): paper / NextLA | Error: paper code | Error: NextLA |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure F32 | 16K | 0.242 s | 1.28× | 0.241 s | 1.28× | **1.00×** | – / – | 1.0e-06 | 1.0e-06 |
| Pure F32 | 32K | 1.88 s | 1.62× | 1.91 s | 1.59× | **0.98×** | – / – | – | – |
| Pure F32 | 64K | 21.2 s | 1.29× | 21.3 s | 1.28× | **0.99×** | – / – | – | – |
| Pure F16 | 16K | 0.0545 s | 5.67× | 0.0884 s | 3.49× | **0.62×** | – / – | 2.9e-03 | 2.2e-04 |
| Pure F16 | 32K | 0.374 s | 6.65× | 0.413 s | 7.37× | **0.91×** | – / – | – | – |
| Pure F16 | 64K | 4.96 s | 15.6× | 5.57 s | 4.89× | **0.89×** | – / – | – | – |
| Pure F64 | 16K | 10.8 s | 0.96× | 10.1 s | 1.08× | **1.07×** | – / – | 7.6e-16 | 0.0e+00 |
| Pure F64 | 32K | 84.3 s | 0.99× | 79.4 s | 1.10× | **1.06×** | – / – | – | – |
| [F16, F16, F32] | 16K | 0.235 s | 1.31× | 0.323 s | 0.96× | **0.73×** | 0.0717 / 0.0807 | 2.4e-03 | 1.0e-04 |
| [F16, F16, F32] | 32K | 1.35 s | 2.26× | 2.26 s | 1.35× | **0.60×** | 0.293 / 0.281 | – | – |
| [F16, F16, F32] | 64K | 15 s | 1.81× | 22.6 s | 1.21× | **0.67×** | 1.09 / 1.1 | – | – |
| [F16×4, F32] | 16K | 0.208 s | 1.48× | 0.324 s | 0.95× | **0.64×** | 0.0718 / 0.0698 | 2.6e-03 | 1.2e-04 |
| [F16×4, F32] | 32K | 1.04 s | 2.92× | 2.28 s | 1.33× | **0.46×** | 0.271 / 0.264 | – | – |
| [F16×4, F32] | 64K | 8.19 s | 3.32× | 22.5 s | 1.21× | **0.36×** | 1.04 / 1.01 | – | – |

```@raw html
</details>
```

Error: Frobenius error of the lower triangle against a `Float64` reference. The build column is the container build alone; it is also inside every timed call.

### [TRSM: `unified_rectrxm!` with `TriMixedPrec`](@id bench-trsm)

Speed over cuBLAS `trsm` at the leaf precision, one panel per configuration (log scale; above 1× is faster than the vendor library). Each code is divided by the vendor routine run in its own environment.

![TRSM: speed over cuBLAS trsm, the paper's code and NextLA](../assets/benchmarks/v4-trsm.svg)

```@raw html
<details><summary>The numbers behind the TRSM chart</summary>
```

| Configuration | n | Paper code | × vendor | NextLA | × vendor | NextLA / paper code | Build (s): paper / NextLA | Error: paper code | Error: NextLA |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure F32 | 16K | 0.305 s | 0.95× | 0.32 s | 0.99× | **0.95×** | – / – | 2.2e-07 | 2.2e-07 |
| Pure F32 | 32K | 2.2 s | 0.93× | 2.51 s | 0.99× | **0.88×** | – / – | – | – |
| Pure F32 | 64K | 17.8 s | 0.96× | 18.3 s | 1.09× | **0.97×** | – / – | – | – |
| Pure F16 | 16K | 0.27 s | 1.17× | 0.122 s | 2.59× | **2.21×** | – / – | 5.5e-02 | 7.0e-04 |
| Pure F16 | 32K | 1.08 s | 2.31× | 0.67 s | 3.71× | **1.61×** | – / – | – | – |
| Pure F16 | 64K | 9.75 s | 2.04× | 5.87 s | 3.38× | **1.66×** | – / – | – | – |
| Pure F64 | 16K | 11.3 s | 1.00× | 11.3 s | 1.00× | **1.00×** | – / – | 0.0e+00 | 0.0e+00 |
| [F16, F16, F32] | 16K | 0.254 s | 1.25× | 0.224 s | 1.41× | **1.13×** | 0.0308 / 0.0366 | 4.3e-02 | 6.4e-04 |
| [F16, F16, F32] | 32K | 1.44 s | 1.73× | 1.26 s | 1.98× | **1.15×** | 0.11 / 0.125 | – | – |
| [F16, F16, F32] | 64K | 11 s | 1.81× | 10.2 s | 1.94× | **1.08×** | 0.425 / 0.471 | – | – |
| [F16×4, F32] | 16K | 0.263 s | 1.20× | 0.172 s | 1.84× | **1.53×** | 0.0279 / 0.032 | 5.2e-02 | 6.7e-04 |
| [F16×4, F32] | 32K | 1.32 s | 1.89× | 0.927 s | 2.68× | **1.42×** | 0.101 / 0.117 | – | – |
| [F16×4, F32] | 64K | 8.81 s | 2.25× | 7.23 s | 2.74× | **1.22×** | 0.371 / 0.409 | – | – |
| [F16, F32, F64] | 16K | 3.3 s | 3.41× | 3.31 s | 3.41× | **1.00×** | 0.0191 / 0.0926 | 3.0e-02 | 6.4e-04 |

```@raw html
</details>
```

Error: Frobenius error of ``X`` against a `Float64` reference solve. Left side, upper triangle, no transpose: the variant the paper code's script times. The build column is the container build alone; it is also inside every timed call.

## [GEMM and LU against the paper's code](@id bench-gemm-lu)

These are not among paper [3]'s experiments. LU follows the paper code's own `test/lu_time.jl` and `lu_acc.jl` (``A`` uniform random plus ``2nI``, its eight mixed configurations). GEMM has no script there and is set up the way its LU calls it: ``C \leftarrow C - AB`` into a `FullMixedPrec`, with ``A`` and ``B`` in the off-diagonal precision.

### [GEMM: `recgemm!` into `FullMixedPrec`](@id bench-gemm)

Speed over cuBLAS `gemm` at the leaf precision, one panel per configuration (log scale; above 1× is faster than the vendor library). Each code is divided by the vendor routine run in its own environment.

![GEMM: speed over cuBLAS gemm, the paper's code and NextLA](../assets/benchmarks/v4-gemm.svg)

```@raw html
<details><summary>The numbers behind the GEMM chart</summary>
```

| Configuration | n | Paper code | × vendor | NextLA | × vendor | NextLA / paper code | Build (s): paper / NextLA | Error: paper code | Error: NextLA |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [F16, F32] | 8K | 0.0328 s | 1.67× | 0.0421 s | 1.45× | **0.78×** | 0.0142 / 0.0168 | 1.7e-03 | 1.5e-04 |
| [F16, F32] | 16K | 0.156 s | 2.89× | 0.161 s | 3.44× | **0.97×** | 0.049 / 0.0598 | 2.4e-03 | 1.5e-04 |
| [F16, F32] | 32K | 0.935 s | 3.96× | 1.01 s | 4.90× | **0.93×** | 0.182 / 0.223 | – | – |
| [F16, F16, F32] | 8K | 0.035 s | 1.57× | 0.0431 s | 1.41× | **0.81×** | 0.0177 / 0.0178 | 1.9e-03 | 1.8e-04 |
| [F16, F16, F32] | 16K | 0.161 s | 2.80× | 0.175 s | 3.16× | **0.92×** | 0.0512 / 0.054 | 2.6e-03 | 1.8e-04 |
| [F16, F16, F32] | 32K | 0.934 s | 3.96× | 1.04 s | 4.74× | **0.90×** | 0.18 / 0.203 | – | – |
| [F16×4, F32] | 8K | 0.0416 s | 1.32× | 0.0475 s | 1.28× | **0.88×** | 0.0163 / 0.0191 | 1.9e-03 | 2.0e-04 |
| [F16×4, F32] | 16K | 0.177 s | 2.54× | 0.184 s | 3.01× | **0.96×** | 0.0565 / 0.0584 | 2.7e-03 | 2.0e-04 |
| [F16×4, F32] | 32K | 1.01 s | 3.68× | 1.15 s | 4.31× | **0.88×** | 0.198 / 0.202 | – | – |
| [F16, F32, F64] | 8K | 0.743 s | 3.67× | 0.76 s | 3.57× | **0.98×** | 0.018 / 0.0227 | 1.7e-03 | 1.5e-04 |
| [F16, F32, F64] | 16K | 5.64 s | 3.84× | 5.68 s | 3.82× | **0.99×** | 0.0593 / 0.0734 | 2.4e-03 | 1.5e-04 |

```@raw html
</details>
```

Error: ``\|C - C_{64}\|_F / \|C_{64}\|_F`` against `Float64` cuBLAS. NextLA sums the `Float16` blocks in `Float32` (about 15× lower error), the paper code in `Float16`. cuBLAS `Float32` GEMM itself runs 10–25% slower in NextLA's environment (CUDA.jl 6.4.2) than in the paper code's (6.2.0), which accounts for part of the gap at 32K.

### [LU: `lu_recursive!` on `FullMixedPrec`](@id bench-lu)

Speed over cuSOLVER `getrf` at the leaf precision, one panel per configuration (log scale; above 1× is faster than the vendor library). Each code is divided by the vendor routine run in its own environment.

![LU: speed over cuSOLVER getrf, the paper's code and NextLA](../assets/benchmarks/v4-lu.svg)

```@raw html
<details><summary>The numbers behind the LU chart</summary>
```

| Configuration | n | Paper code | × vendor | NextLA | × vendor | NextLA / paper code | Build (s): paper / NextLA | Error: paper code | Error: NextLA |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure F32 | 8K | 0.054 s | 1.00× | 0.0368 s | 1.57× | **1.47×** | – / – | 2.0e-07 | 7.8e-08 |
| Pure F32 | 16K | 0.25 s | 1.12× | 0.218 s | 1.32× | **1.15×** | – / – | 1.6e-07 | 7.4e-08 |
| Pure F32 | 32K | 1.53 s | 1.27× | 1.61 s | 1.18× | **0.95×** | – / – | – | – |
| Pure F16 | 8K | 0.0584 s | 0.93× | 0.0231 s | 2.51× | **2.53×** | – / – | 4.0e-05 | 3.2e-05 |
| Pure F16 | 16K | 0.238 s | 1.18× | 0.101 s | 2.85× | **2.35×** | – / – | 2.6e-05 | 1.6e-05 |
| Pure F16 | 32K | 0.81 s | 2.40× | 0.503 s | 3.79× | **1.61×** | – / – | – | – |
| [F16, F32] | 8K | 0.0715 s | 0.76× | 0.0547 s | 1.06× | **1.31×** | 0.0141 / 0.0178 | 9.5e-07 | 9.3e-07 |
| [F16, F32] | 16K | 0.279 s | 1.01× | 0.211 s | 1.37× | **1.33×** | 0.0479 / 0.0593 | 1.2e-06 | 1.2e-06 |
| [F16, F32] | 32K | 1.46 s | 1.34× | 1.11 s | 1.73× | **1.32×** | 0.178 / 0.214 | – | – |
| [F16, F16, F32] | 8K | 0.0756 s | 0.72× | 0.0771 s | 0.75× | **0.98×** | 0.0155 / 0.0209 | 8.2e-06 | 1.2e-06 |
| [F16, F16, F32] | 16K | 0.258 s | 1.09× | 0.222 s | 1.30× | **1.16×** | 0.0499 / 0.059 | 5.9e-06 | 1.4e-06 |
| [F16, F16, F32] | 32K | 1.23 s | 1.59× | 1.02 s | 1.88× | **1.21×** | 0.18 / 0.202 | – | – |
| [F16, F16, F16, F32] | 8K | 0.102 s | 0.53× | 0.122 s | 0.47× | **0.84×** | 0.0162 / 0.0154 | 1.8e-05 | 1.3e-06 |
| [F16, F16, F16, F32] | 16K | 0.262 s | 1.07× | 0.281 s | 1.03× | **0.93×** | 0.0532 / 0.0628 | 1.3e-05 | 1.5e-06 |
| [F16, F16, F16, F32] | 32K | 1.13 s | 1.73× | 1.03 s | 1.85× | **1.09×** | 0.178 / 0.195 | – | – |
| [F16×4, F32] | 8K | 0.163 s | 0.33× | 0.156 s | 0.37× | **1.04×** | 0.0166 / 0.0189 | 2.5e-05 | 1.3e-06 |
| [F16×4, F32] | 16K | 0.314 s | 0.90× | 0.312 s | 0.93× | **1.01×** | 0.0508 / 0.0568 | 1.8e-05 | 1.6e-06 |
| [F16×4, F32] | 32K | 1.14 s | 1.71× | 1.06 s | 1.80× | **1.07×** | 0.178 / 0.209 | – | – |
| [F32, F64] | 8K | 1.02 s | 0.95× | 1 s | 0.98× | **1.02×** | 0.0186 / 0.026 | 7.1e-11 | 7.1e-11 |
| [F32, F64] | 16K | 7.61 s | 0.98× | 7.52 s | 1.00× | **1.01×** | 0.0703 / 0.09 | 5.0e-11 | 5.0e-11 |
| [F16, F64] | 8K | 1.02 s | 0.95× | 0.998 s | 0.98× | **1.02×** | 0.0193 / 0.0219 | 9.3e-07 | 9.3e-07 |
| [F16, F64] | 16K | 7.6 s | 0.98× | 7.51 s | 1.00× | **1.01×** | 0.0695 / 0.0781 | 1.2e-06 | 1.2e-06 |
| [F16, F16, F32, F64] | 8K | 0.446 s | 2.17× | 0.471 s | 2.08× | **0.95×** | 0.0176 / 0.024 | 8.1e-06 | 1.2e-06 |
| [F16, F16, F32, F64] | 16K | 2.91 s | 2.57× | 2.93 s | 2.56× | **0.99×** | 0.0546 / 0.0723 | 5.9e-06 | 1.4e-06 |
| [F16, F16, F32, F64] | 32K | 21.5 s | 2.74× | 21.6 s | 2.73× | **1.00×** | 0.198 / 0.228 | – | – |
| [F16, F16, F16, F32, F64] | 8K | 0.342 s | 2.84× | 0.42 s | 2.33× | **0.81×** | 0.02 / 0.0189 | 1.8e-05 | 1.3e-06 |
| [F16, F16, F16, F32, F64] | 16K | 1.75 s | 4.26× | 1.83 s | 4.10× | **0.96×** | 0.0587 / 0.0626 | 1.3e-05 | 1.5e-06 |
| [F16, F16, F16, F32, F64] | 32K | 12.1 s | 4.85× | 12.2 s | 4.83× | **0.99×** | 0.189 / 0.202 | – | – |

```@raw html
</details>
```

Error: ``\|LU - A\|_F / \|A\|_F`` (cuSOLVER: against ``PA``), as in the paper code's own `lu_acc.jl`. The paper code's LU leaf calls a pivoting `getrf` and drops the pivots, which is correct on this diagonally dominant input only. A vendor point that one environment skipped is taken from the other, whose cuSOLVER times agree within 1%.

## [Paper [2]: recursive TRSM and TRMM against cuBLAS](@id bench-paper2)

[`unified_rectrxm!`](@ref) on dense matrices, as a percentage of cuBLAS's speed (100% is as fast as cuBLAS). ``B`` is ``n \times 256`` (a thin right-hand side) or ``n \times n``.

![Paper [2]: NextLA's recursive TRSM and TRMM as a percentage of cuBLAS's speed](../assets/benchmarks/v4-paper2.svg)

```@raw html
<details><summary>The numbers behind the paper [2] chart</summary>
```

| Op | Type | B | n | NextLA | cuBLAS | % of cuBLAS |
|:---|---:|---:|---:|---:|---:|---:|
| TRMM | Float32 | n × 256 | 256 | 4.592e-05 s | 4.587e-05 s | 100% |
| TRMM | Float32 | n × 256 | 512 | 9.954e-05 s | 9.376e-05 s | 94% |
| TRMM | Float32 | n × 256 | 1,024 | 0.0003146 s | 0.0002858 s | 91% |
| TRMM | Float32 | n × 256 | 2,048 | 0.000523 s | 0.000473 s | 90% |
| TRMM | Float32 | n × 256 | 4,096 | 0.001219 s | 0.001156 s | 95% |
| TRMM | Float32 | n × 256 | 8,192 | 0.002913 s | 0.002781 s | 95% |
| TRMM | Float32 | n × 256 | 16,384 | 0.007708 s | 0.007373 s | 96% |
| TRMM | Float32 | n × 256 | 32,768 | 0.02239 s | 0.0219 s | 98% |
| TRMM | Float32 | n × n | 256 | 4.643e-05 s | 4.625e-05 s | 100% |
| TRMM | Float32 | n × n | 512 | 0.0001032 s | 9.63e-05 s | 93% |
| TRMM | Float32 | n × n | 1,024 | 0.0002613 s | 0.0002903 s | 111% |
| TRMM | Float32 | n × n | 2,048 | 0.001125 s | 0.001124 s | 100% |
| TRMM | Float32 | n × n | 4,096 | 0.005832 s | 0.005895 s | 101% |
| TRMM | Float32 | n × n | 8,192 | 0.03773 s | 0.03769 s | 100% |
| TRMM | Float32 | n × n | 16,384 | 0.2945 s | 0.3048 s | 104% |
| TRMM | Float32 | n × n | 32,768 | 2.43 s | 2.449 s | 101% |
| TRSM | Float32 | n × 256 | 256 | 8.341e-05 s | 5.107e-05 s | 61% |
| TRSM | Float32 | n × 256 | 512 | 0.0001108 s | 0.0001051 s | 95% |
| TRSM | Float32 | n × 256 | 1,024 | 0.0002839 s | 0.0002569 s | 90% |
| TRSM | Float32 | n × 256 | 2,048 | 0.0005759 s | 0.0005525 s | 96% |
| TRSM | Float32 | n × 256 | 4,096 | 0.001377 s | 0.001303 s | 95% |
| TRSM | Float32 | n × 256 | 8,192 | 0.003239 s | 0.003092 s | 95% |
| TRSM | Float32 | n × 256 | 16,384 | 0.008335 s | 0.00812 s | 97% |
| TRSM | Float32 | n × 256 | 32,768 | 0.02455 s | 0.02282 s | 93% |
| TRSM | Float32 | n × n | 256 | 5.238e-05 s | 5.184e-05 s | 99% |
| TRSM | Float32 | n × n | 512 | 0.0002872 s | 0.0002655 s | 92% |
| TRSM | Float32 | n × n | 1,024 | 0.0004006 s | 0.0003918 s | 98% |
| TRSM | Float32 | n × n | 2,048 | 0.001678 s | 0.001664 s | 99% |
| TRSM | Float32 | n × n | 4,096 | 0.00814 s | 0.008103 s | 100% |
| TRSM | Float32 | n × n | 8,192 | 0.04487 s | 0.04476 s | 100% |
| TRSM | Float32 | n × n | 16,384 | 0.329 s | 0.328 s | 100% |
| TRSM | Float32 | n × n | 32,768 | 2.507 s | 2.562 s | 102% |
| TRMM | Float64 | n × 256 | 256 | 0.0001283 s | 0.0002562 s | 200% |
| TRMM | Float64 | n × 256 | 512 | 0.0003711 s | 0.0003644 s | 98% |
| TRMM | Float64 | n × 256 | 1,024 | 0.001204 s | 0.001187 s | 99% |
| TRMM | Float64 | n × 256 | 2,048 | 0.003952 s | 0.004392 s | 111% |
| TRMM | Float64 | n × 256 | 4,096 | 0.01471 s | 0.0146 s | 99% |
| TRMM | Float64 | n × 256 | 8,192 | 0.0491 s | 0.04896 s | 100% |
| TRMM | Float64 | n × 256 | 16,384 | 0.1821 s | 0.1821 s | 100% |
| TRMM | Float64 | n × 256 | 32,768 | 0.6916 s | 0.6904 s | 100% |
| TRMM | Float64 | n × n | 256 | 0.0002509 s | 0.0002339 s | 93% |
| TRMM | Float64 | n × n | 512 | 0.0005506 s | 0.0005454 s | 99% |
| TRMM | Float64 | n × n | 1,024 | 0.003348 s | 0.00334 s | 100% |
| TRMM | Float64 | n × n | 2,048 | 0.02191 s | 0.02185 s | 100% |
| TRMM | Float64 | n × n | 4,096 | 0.1683 s | 0.1682 s | 100% |
| TRMM | Float64 | n × n | 8,192 | 1.315 s | 1.314 s | 100% |
| TRMM | Float64 | n × n | 16,384 | 10.42 s | 10.42 s | 100% |
| TRSM | Float64 | n × 256 | 256 | 0.000694 s | 0.0002474 s | 36% |
| TRSM | Float64 | n × 256 | 512 | 0.001153 s | 0.0005983 s | 52% |
| TRSM | Float64 | n × 256 | 1,024 | 0.001676 s | 0.001653 s | 99% |
| TRSM | Float64 | n × 256 | 2,048 | 0.005336 s | 0.00502 s | 94% |
| TRSM | Float64 | n × 256 | 4,096 | 0.01689 s | 0.0158 s | 94% |
| TRSM | Float64 | n × 256 | 8,192 | 0.05318 s | 0.05191 s | 98% |
| TRSM | Float64 | n × 256 | 16,384 | 0.1898 s | 0.1864 s | 98% |
| TRSM | Float64 | n × 256 | 32,768 | 0.7058 s | 0.7001 s | 99% |
| TRSM | Float64 | n × n | 256 | 0.0002651 s | 0.0002482 s | 94% |
| TRSM | Float64 | n × n | 512 | 0.0007848 s | 0.0007775 s | 99% |
| TRSM | Float64 | n × n | 1,024 | 0.004179 s | 0.004873 s | 117% |
| TRSM | Float64 | n × n | 2,048 | 0.0251 s | 0.02823 s | 112% |
| TRSM | Float64 | n × n | 4,096 | 0.1803 s | 0.1897 s | 105% |
| TRSM | Float64 | n × n | 8,192 | 1.402 s | 1.402 s | 100% |
| TRSM | Float64 | n × n | 16,384 | 10.76 s | 10.76 s | 100% |

```@raw html
</details>
```

## [Paper [1]: applying ``Q`` from a QR factorization against cuSOLVER](@id bench-paper1)

`NextLA.unmqr!` on the GPU against cuSOLVER `ormqr`, as NextLA's speed over cuSOLVER's (log scale; above 1× is faster).

![Paper [1]: NextLA's unmqr! speed over cuSOLVER ormqr](../assets/benchmarks/v4-paper1.svg)

```@raw html
<details><summary>The numbers behind the paper [1] chart</summary>
```

| Type | trans | n | NextLA | cuSOLVER | × cuSOLVER |
|:---|---:|---:|---:|---:|---:|
| Float32 | C | 512 | 0.0005462 s | 0.0002741 s | 0.50× |
| Float32 | C | 1,024 | 0.001055 s | 0.0007363 s | 0.70× |
| Float32 | C | 2,048 | 0.003483 s | 0.005972 s | 1.71× |
| Float32 | C | 4,096 | 0.02556 s | 0.01676 s | 0.66× |
| Float32 | C | 8,192 | 0.1912 s | 0.1107 s | 0.58× |
| Float32 | C | 16,384 | 1.41 s | 0.8054 s | 0.57× |
| Float32 | N | 512 | 0.0007352 s | 0.0002283 s | 0.31× |
| Float32 | N | 1,024 | 0.001049 s | 0.0007221 s | 0.69× |
| Float32 | N | 2,048 | 0.003457 s | 0.002714 s | 0.79× |
| Float32 | N | 4,096 | 0.02483 s | 0.01698 s | 0.68× |
| Float32 | N | 8,192 | 0.1896 s | 0.111 s | 0.59× |
| Float32 | N | 16,384 | 1.41 s | 0.8033 s | 0.57× |
| Float64 | C | 512 | 0.001971 s | 0.002626 s | 1.33× |
| Float64 | C | 1,024 | 0.006238 s | 0.01157 s | 1.86× |
| Float64 | C | 2,048 | 0.04094 s | 0.06099 s | 1.49× |
| Float64 | C | 4,096 | 0.3099 s | 0.3956 s | 1.28× |
| Float64 | C | 8,192 | 2.409 s | 2.912 s | 1.21× |
| Float64 | C | 16,384 | 19.18 s | 22.26 s | 1.16× |
| Float64 | N | 512 | 0.001188 s | 0.003169 s | 2.67× |
| Float64 | N | 1,024 | 0.006436 s | 0.01219 s | 1.89× |
| Float64 | N | 2,048 | 0.04079 s | 0.06033 s | 1.48× |
| Float64 | N | 4,096 | 0.3098 s | 0.3923 s | 1.27× |
| Float64 | N | 8,192 | 2.413 s | 2.891 s | 1.20× |
| Float64 | N | 16,384 | 19.19 s | 22.2 s | 1.16× |

```@raw html
</details>
```

## [Why the speed-ups differ from the paper](@id bench-ceiling)

A mixed-precision routine can gain over a `Float32` routine at most what `Float16` GEMM gains over `Float32` GEMM. On the GB10 that is about 4.91×; on the H200 that paper [3] used it is about 15×. So the paper's largest speed-ups cannot be reached here by any code, and the share of this ceiling is the fair comparison. `Float64` runs at about 0.42 TFLOP/s on the GB10, so configurations with `Float64` leaves are bound by those leaves.

![cuBLAS GEMM rates on the GB10: Float32 and Float16 with Float32 sums](../assets/benchmarks/v4-ceiling.svg)

## [How it was measured](@id bench-method)

- **Machine:** an NVIDIA DGX Spark: a GB10 GPU (compute capability 12.1) with 121 GB of memory shared with the CPU.
- **Code:** NextLA as in this release, on Julia 1.10.14 and CUDA.jl 6.4.2. Paper [3]'s code: the `vicki-development` branch at commit `694d019`, unchanged and loaded the way its own scripts load it, on Julia 1.11.9 and CUDA.jl 6.2.0. Each code's speed-up is against the vendor routine in its own environment. The same vendor call can differ between the two environments (within 1% for Cholesky and LU, up to about 15% for TRSM and 25% for `Float32` GEMM), so a ratio between the two codes carries that uncertainty.
- **Timing:** one untimed warm-up call, then up to 5 timed calls (2 when a call takes over 10 s, 1 when it takes over 60 s); the fastest is kept. Each call ends with `CUDA.device_synchronize()`, so work started in `@async` tasks is inside the time. The mixed-precision container is built inside the timed call, as in the paper's scripts; its build is also timed on its own. The GPU is idle before each call, and the two codes were run back to back at the same GPU clock.
- **Inputs** (those of the paper code's scripts): Cholesky, uniform random plus ``nI`` (Pure `Float16`: scaled to the `Float16` range, plus ``100I``); SYRK, ``0.1\,\mathrm{randn}`` in the leaf type, ``C = 0``, ``\alpha = -1``, ``\beta = 1``; TRSM, left side, upper triangle, no transpose, ``\alpha = 1``; LU, uniform random plus ``2nI``. Flop counts as in the paper.
- **Sizes:** 16K, 32K and 64K; GEMM and LU 8K, 16K and 32K (the end of the paper code's LU range). `Float64` SYRK and TRSM at 64K are not measured: they need 120–137 GB. Errors are measured outside the timing, up to 16K (32K for Cholesky).
- **Not measured:** TRMM against the paper code, adaptive precision and real-world matrices.
- **Papers [1] and [2]:** NextLA's recursive TRSM and TRMM against cuBLAS and `unmqr` against cuSOLVER `ormqr`, measured on 2026-11-28 on Julia 1.10, the fastest of up to 5 calls. Later changes do not touch these routines on CUDA.

## [Run it on your machine](@id bench-run)

`benchmark/run.jl` in the repository times NextLA's routines, dense and mixed precision, against the vendor libraries on your machine, synchronized the same way (`CUDA.device_synchronize()`) and keeping the fastest of several calls. It does not run paper [3]'s code: the comparison above needs that code's own branch and Julia environment. From the NextLA folder, set up the benchmark environment once (add CUDA.jl for an NVIDIA GPU):

```bash
julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=benchmark -e 'using Pkg; Pkg.add("CUDA")'
```

Then run every routine, or name some:

```bash
julia --project=benchmark benchmark/run.jl                                 # every routine, on one device: the GPU if CUDA works, else the CPU
julia --project=benchmark benchmark/run.jl potrf trsm --mixed=F16/F32      # some routines, one mixed configuration
```

It prints a GFLOP/s table per routine and writes every point to a results file. The options and the timing rule are in [Running the benchmarks](../dev/benchmarks.md) (`benchmark/README.md`).

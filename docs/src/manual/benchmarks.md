# Benchmarks

NextLA's mixed-precision and dense routines against the vendor libraries on one GPU, an NVIDIA GB10 (DGX Spark). How it was measured is at [the end](@ref bench-method).

## [Mixed precision](@id bench-paper3)

The routines of paper [3] ([Citing NextLA](@ref citing-citing-nextla)) on recursively split matrices whose blocks are stored in different precisions ([Mixed precision](@ref)), as NextLA's speed over the vendor library at the leaf precision. A configuration lists each level's off-diagonal precision, then the leaf's: `[F16, F16, F32]` has two levels of `Float16` blocks and `Float32` leaves. The table gives each routine's fastest configuration with `Float32` leaves at its largest size, against the vendor routine in `Float32`.

| Routine | Fastest configuration | n | × vendor `Float32` | Error (n) |
|:---|---:|---:|---:|---:|
| Cholesky | `[F16×5, F32]` | 64K | **2.56×** | 9.7e-08 (32K) |
| SYRK | `[F16, F16, F32]` | 64K | **1.19×** | 1.0e-04 (16K) |
| TRSM | `[F16×4, F32]` | 64K | **2.43×** | 1.2e-03 (16K) |
| TRMM | `[F16×4, F32]` | 64K | **2.62×** | 3.5e-04 (16K) |
| GEMM | `[F16, F16, F32]` | 64K | **1.77×** | 3.1e-04 (16K) |
| LU | `[F16×4, F32]` | 64K | **5.17×** | 1.6e-06 (16K) |

### [Cholesky: `potrf_recursive!` on `SymmMixedPrec`](@id bench-potrf)

NextLA's speed over cuSOLVER `potrf` at the leaf precision, one panel per configuration (log scale; above 1× is faster than the vendor library).

![Cholesky: NextLA's speed over cuSOLVER potrf](../assets/benchmarks/v4-potrf.svg)

```@raw html
<details><summary>The numbers behind the Cholesky chart</summary>
```

| Configuration | n | NextLA | cuSOLVER `potrf` | × vendor | Build | Error |
|:---|---:|---:|---:|---:|---:|---:|
| `[F16, F32]` | 16K | 0.169 s | 0.139 s | **0.82×** | 0.0434 s | 6.4e-08 |
| `[F16, F32]` | 32K | 0.856 s | 1.02 s | **1.19×** | 0.156 s | 9.2e-08 |
| `[F16, F32]` | 64K | 5.19 s | 7.93 s | **1.53×** | 0.6 s | – |
| `[F16, F16, F32]` | 16K | 0.157 s | 0.139 s | **0.88×** | 0.0363 s | 7.2e-08 |
| `[F16, F16, F32]` | 32K | 0.734 s | 1.02 s | **1.38×** | 0.123 s | 9.4e-08 |
| `[F16, F16, F32]` | 64K | 4.21 s | 7.93 s | **1.88×** | 0.474 s | – |
| `[F16×3, F32]` | 16K | 0.156 s | 0.139 s | **0.89×** | 0.0361 s | 7.6e-08 |
| `[F16×3, F32]` | 32K | 0.622 s | 1.02 s | **1.63×** | 0.122 s | 9.6e-08 |
| `[F16×3, F32]` | 64K | 3.64 s | 7.93 s | **2.17×** | 0.436 s | – |
| `[F16×5, F32]` | 16K | 0.161 s | 0.139 s | **0.86×** | 0.0329 s | 8.0e-08 |
| `[F16×5, F32]` | 32K | 0.616 s | 1.02 s | **1.65×** | 0.107 s | 9.7e-08 |
| `[F16×5, F32]` | 64K | 3.09 s | 7.93 s | **2.56×** | 0.39 s | – |
| `[F16×6, F32]` | 16K | 0.18 s | 0.139 s | **0.77×** | 0.0361 s | 8.1e-08 |
| `[F16×6, F32]` | 32K | 0.68 s | 1.02 s | **1.49×** | 0.104 s | 9.7e-08 |
| `[F16×6, F32]` | 64K | 3.13 s | 7.93 s | **2.53×** | 0.385 s | – |
| `[F16×7, F32]` | 16K | 0.211 s | 0.139 s | **0.66×** | 0.043 s | 8.1e-08 |
| `[F16×7, F32]` | 32K | 0.777 s | 1.02 s | **1.31×** | 0.105 s | 9.7e-08 |
| `[F16×7, F32]` | 64K | 3.3 s | 7.93 s | **2.40×** | 0.382 s | – |
| `[F16, F32, F64]` | 16K | 1.48 s | 3.47 s | **2.35×** | 0.0547 s | 4.4e-08 |
| `[F16, F32, F64]` | 32K | 10.8 s | 27.8 s | **2.58×** | 0.177 s | 2.7e-08 |
| `[F16, F32, F64]` | 64K | 83 s | 223 s | **2.69×** | 0.674 s | – |
| `[F32, F32, F32, F64]` | 16K | 0.969 s | 3.47 s | **3.58×** | 0.057 s | 6.6e-12 |
| `[F32, F32, F32, F64]` | 32K | 6.48 s | 27.8 s | **4.30×** | 0.173 s | 3.5e-12 |
| `[F32, F32, F32, F64]` | 64K | 49.3 s | 223 s | **4.52×** | 0.667 s | – |

```@raw html
</details>
```

Error: ``\|A - LL^T\|_F / \|A\|_F`` in `Float64`, on ``(R/\sqrt{n})(R/\sqrt{n})^T + 10nI`` with ``R`` uniform random. Build is the container build alone; it is also inside every timed call.

### [SYRK: `recsyrk!` into `SymmMixedPrec`](@id bench-syrk)

NextLA's speed over cuBLAS `syrk` at the leaf precision, one panel per configuration (log scale; above 1× is faster than the vendor library).

![SYRK: NextLA's speed over cuBLAS syrk](../assets/benchmarks/v4-syrk.svg)

```@raw html
<details><summary>The numbers behind the SYRK chart</summary>
```

| Configuration | n | NextLA | cuBLAS `syrk` | × vendor | Build | Error |
|:---|---:|---:|---:|---:|---:|---:|
| `[F16, F16, F32]` | 16K | 0.344 s | 0.311 s | **0.90×** | 0.0822 s | 1.0e-04 |
| `[F16, F16, F32]` | 32K | 2.4 s | 2.52 s | **1.05×** | 0.287 s | – |
| `[F16, F16, F32]` | 64K | 22.9 s | 27.1 s | **1.19×** | 1.1 s | – |
| `[F16×4, F32]` | 16K | 0.33 s | 0.311 s | **0.94×** | 0.0724 s | 1.2e-04 |
| `[F16×4, F32]` | 32K | 2.29 s | 2.52 s | **1.10×** | 0.271 s | – |
| `[F16×4, F32]` | 64K | 23.1 s | 27.1 s | **1.17×** | 1.1 s | – |

```@raw html
</details>
```

Error: Frobenius error of the lower triangle against cuBLAS in `Float64`. Build is the container build alone; it is also inside every timed call.

### [TRSM: `unified_rectrxm!` with `TriMixedPrec`](@id bench-trsm)

NextLA's speed over cuBLAS `trsm` at the leaf precision, one panel per configuration (log scale; above 1× is faster than the vendor library).

![TRSM: NextLA's speed over cuBLAS trsm](../assets/benchmarks/v4-trsm.svg)

```@raw html
<details><summary>The numbers behind the TRSM chart</summary>
```

| Configuration | n | NextLA | cuBLAS `trsm` | × vendor | Build | Error |
|:---|---:|---:|---:|---:|---:|---:|
| `[F16, F16, F32]` | 16K | 0.215 s | 0.312 s | **1.45×** | 0.0403 s | 1.2e-03 |
| `[F16, F16, F32]` | 32K | 1.24 s | 2.43 s | **1.95×** | 0.129 s | – |
| `[F16, F16, F32]` | 64K | 10 s | 18.5 s | **1.84×** | 0.496 s | – |
| `[F16×4, F32]` | 16K | 0.173 s | 0.312 s | **1.81×** | 0.0332 s | 1.2e-03 |
| `[F16×4, F32]` | 32K | 0.9 s | 2.43 s | **2.70×** | 0.118 s | – |
| `[F16×4, F32]` | 64K | 7.6 s | 18.5 s | **2.43×** | 0.382 s | – |
| `[F16, F32, F64]` | 16K | 3.12 s | 10.8 s | **3.46×** | 0.052 s | 1.2e-03 |
| `[F16, F32, F64]` | 32K | 23 s | 84.7 s | **3.69×** | 0.183 s | – |
| `[F16, F32, F64]` | 64K | 179 s | – | – | 0.681 s | – |

```@raw html
</details>
```

Error: Frobenius error of ``X`` against cuBLAS `trsm` in `Float64`. ``B`` is stored in the first off-diagonal precision, so a `Float16` one sets the error. Build is the container build alone; it is also inside every timed call. – in × vendor: the vendor routine did not run at that size (`Float64` above 32K needs more memory).

### [TRMM: `unified_rectrxm!` with `TriMixedPrec`](@id bench-trmm)

NextLA's speed over cuBLAS `trmm` at the leaf precision, one panel per configuration (log scale; above 1× is faster than the vendor library).

![TRMM: NextLA's speed over cuBLAS trmm](../assets/benchmarks/v4-trmm.svg)

```@raw html
<details><summary>The numbers behind the TRMM chart</summary>
```

| Configuration | n | NextLA | cuBLAS `trmm` | × vendor | Build | Error |
|:---|---:|---:|---:|---:|---:|---:|
| `[F16, F16, F32]` | 16K | 0.218 s | 0.294 s | **1.35×** | 0.0362 s | 3.2e-04 |
| `[F16, F16, F32]` | 32K | 1.24 s | 2.29 s | **1.85×** | 0.119 s | – |
| `[F16, F16, F32]` | 64K | 10.2 s | 19.5 s | **1.91×** | 0.472 s | – |
| `[F16×4, F32]` | 16K | 0.17 s | 0.294 s | **1.73×** | 0.0292 s | 3.5e-04 |
| `[F16×4, F32]` | 32K | 0.895 s | 2.29 s | **2.56×** | 0.106 s | – |
| `[F16×4, F32]` | 64K | 7.43 s | 19.5 s | **2.62×** | 0.397 s | – |
| `[F16, F32, F64]` | 16K | 2.83 s | 10.4 s | **3.67×** | 0.0488 s | 3.2e-04 |
| `[F16, F32, F64]` | 32K | 21.8 s | 83.3 s | **3.82×** | 0.17 s | – |
| `[F16, F32, F64]` | 64K | 174 s | – | – | 0.713 s | – |

```@raw html
</details>
```

Error: Frobenius error of the product against cuBLAS `trmm` in `Float64`. Build is the container build alone; it is also inside every timed call. – in × vendor: the vendor routine did not run at that size (`Float64` above 32K needs more memory).

### [GEMM: `recgemm!` into `FullMixedPrec`](@id bench-gemm)

NextLA's speed over cuBLAS `gemm` at the leaf precision, one panel per configuration (log scale; above 1× is faster than the vendor library).

![GEMM: NextLA's speed over cuBLAS gemm](../assets/benchmarks/v4-gemm.svg)

```@raw html
<details><summary>The numbers behind the GEMM chart</summary>
```

| Configuration | n | NextLA | cuBLAS `gemm` | × vendor | Build | Error |
|:---|---:|---:|---:|---:|---:|---:|
| `[F16, F32]` | 16K | 0.452 s | 0.568 s | **1.26×** | 0.0924 s | 2.5e-04 |
| `[F16, F32]` | 32K | 3.36 s | 4.85 s | **1.44×** | 0.365 s | – |
| `[F16, F32]` | 64K | 30.2 s | 43 s | **1.42×** | 1.35 s | – |
| `[F16, F16, F32]` | 16K | 0.395 s | 0.568 s | **1.44×** | 0.0949 s | 3.1e-04 |
| `[F16, F16, F32]` | 32K | 2.51 s | 4.85 s | **1.93×** | 0.365 s | – |
| `[F16, F16, F32]` | 64K | 24.3 s | 43 s | **1.77×** | 1.32 s | – |
| `[F16×4, F32]` | 16K | 0.507 s | 0.568 s | **1.12×** | 0.0897 s | 3.5e-04 |
| `[F16×4, F32]` | 32K | 2.35 s | 4.85 s | **2.06×** | 0.337 s | – |
| `[F16, F32, F64]` | 16K | 5.67 s | 20.6 s | **3.64×** | 0.161 s | 2.5e-04 |
| `[F16, F32, F64]` | 32K | 44.3 s | 166 s | **3.75×** | 0.597 s | – |

```@raw html
</details>
```

Error: ``\|C - C_{64}\|_F / \|C_{64}\|_F`` against cuBLAS in `Float64`. Build is the container build alone; it is also inside every timed call.

### [LU: `lu_recursive!` on `FullMixedPrec`](@id bench-lu)

NextLA's speed over cuSOLVER `getrf` at the leaf precision, one panel per configuration (log scale; above 1× is faster than the vendor library).

![LU: NextLA's speed over cuSOLVER getrf](../assets/benchmarks/v4-lu.svg)

```@raw html
<details><summary>The numbers behind the LU chart</summary>
```

| Configuration | n | NextLA | cuSOLVER `getrf` | × vendor | Build | Error |
|:---|---:|---:|---:|---:|---:|---:|
| `[F16, F32]` | 16K | 0.201 s | 0.287 s | **1.42×** | 0.0598 s | 1.2e-06 |
| `[F16, F32]` | 32K | 1.01 s | 1.92 s | **1.90×** | 0.209 s | – |
| `[F16, F32]` | 64K | 9.33 s | 27.8 s | **2.98×** | 0.833 s | – |
| `[F16, F16, F32]` | 16K | 0.228 s | 0.287 s | **1.26×** | 0.056 s | 1.4e-06 |
| `[F16, F16, F32]` | 32K | 0.977 s | 1.92 s | **1.97×** | 0.2 s | – |
| `[F16, F16, F32]` | 64K | 6.23 s | 27.8 s | **4.46×** | 0.759 s | – |
| `[F16×3, F32]` | 16K | 0.285 s | 0.287 s | **1.01×** | 0.0562 s | 1.5e-06 |
| `[F16×3, F32]` | 32K | 1.02 s | 1.92 s | **1.88×** | 0.202 s | – |
| `[F16×3, F32]` | 64K | 5.49 s | 27.8 s | **5.06×** | 0.738 s | – |
| `[F16×4, F32]` | 16K | 0.331 s | 0.287 s | **0.87×** | 0.054 s | 1.6e-06 |
| `[F16×4, F32]` | 32K | 1.08 s | 1.92 s | **1.78×** | 0.217 s | – |
| `[F16×4, F32]` | 64K | 5.37 s | 27.8 s | **5.17×** | 0.73 s | – |
| `[F16, F64]` | 16K | 7.31 s | 7.21 s | **0.99×** | 0.0768 s | 1.2e-06 |
| `[F16, F64]` | 32K | 56.8 s | 56.7 s | **1.00×** | 0.286 s | – |
| `[F16, F64]` | 64K | 449 s | 457 s | **1.02×** | 1.17 s | – |
| `[F32, F64]` | 16K | 7.32 s | 7.21 s | **0.98×** | 0.0905 s | 5.0e-11 |
| `[F32, F64]` | 32K | 56.8 s | 56.7 s | **1.00×** | 0.343 s | – |
| `[F32, F64]` | 64K | 450 s | 457 s | **1.02×** | 1.33 s | – |
| `[F16, F16, F32, F64]` | 16K | 2.85 s | 7.21 s | **2.53×** | 0.0651 s | 1.4e-06 |
| `[F16, F16, F32, F64]` | 32K | 20.8 s | 56.7 s | **2.73×** | 0.225 s | – |
| `[F16, F16, F32, F64]` | 64K | 160 s | 457 s | **2.85×** | 0.841 s | – |
| `[F16×3, F32, F64]` | 16K | 1.78 s | 7.21 s | **4.04×** | 0.0607 s | 1.5e-06 |
| `[F16×3, F32, F64]` | 32K | 11.7 s | 56.7 s | **4.85×** | 0.236 s | – |
| `[F16×3, F32, F64]` | 64K | 87.9 s | 457 s | **5.20×** | 0.772 s | – |

```@raw html
</details>
```

Error: ``\|LU - A\|_F / \|A\|_F``. Build is the container build alone; it is also inside every timed call.

## [Dense matrices](@id bench-dense)

The same routines on plain matrices in one precision, at 4K to 32K: the sizes the mixed-precision routines hand to them. Each panel is NextLA's speed over the vendor routine in the same precision (log scale; above 1× is faster). `F16 to F32` is `Float16` inputs with a `Float32` result. LU is compared with cuSOLVER's LU without pivoting, as NextLA's does not pivot.

![Dense routines: NextLA's speed over the vendor library in the same precision](../assets/benchmarks/v4-dense.svg)

```@raw html
<details><summary>The numbers behind the dense chart</summary>
```

| Routine | n | NextLA | Vendor | × vendor | NextLA error | Vendor error |
|:---|---:|---:|---:|---:|---:|---:|
| GEMM F64 | 4K | 0.328 s | 0.325 s | **0.99×** | 0.0e+00 | 0.0e+00 |
| GEMM F64 | 8K | 2.6 s | 2.58 s | **0.99×** | 0.0e+00 | 0.0e+00 |
| GEMM F64 | 16K | 20.8 s | 20.6 s | **0.99×** | 0.0e+00 | 0.0e+00 |
| GEMM F64 | 32K | 166 s | 166 s | **1.00×** | 0.0e+00 | 0.0e+00 |
| GEMM F32 | 4K | 0.00723 s | 0.00723 s | **1.00×** | 1.1e-06 | 1.1e-06 |
| GEMM F32 | 8K | 0.0629 s | 0.0636 s | **1.01×** | 1.6e-06 | 1.6e-06 |
| GEMM F32 | 16K | 0.564 s | 0.569 s | **1.01×** | 2.3e-06 | 2.3e-06 |
| GEMM F32 | 32K | 4.73 s | 4.7 s | **0.99×** | 3.2e-06 | 3.2e-06 |
| GEMM F16 | 4K | 0.00215 s | 0.00193 s | **0.90×** | 2.1e-04 | 2.4e-03 |
| GEMM F16 | 8K | 0.0115 s | 0.0117 s | **1.02×** | 2.1e-04 | 3.3e-03 |
| GEMM F16 | 16K | 0.089 s | 0.0857 s | **0.96×** | 2.1e-04 | 4.7e-03 |
| GEMM F16 | 32K | 0.701 s | 0.69 s | **0.98×** | 2.1e-04 | 6.6e-03 |
| GEMM F16 to F32 | 4K | 0.002 s | 0.00222 s | **1.11×** | 4.9e-06 | 4.9e-06 |
| GEMM F16 to F32 | 8K | 0.0134 s | 0.0137 s | **1.02×** | 9.7e-06 | 9.7e-06 |
| GEMM F16 to F32 | 16K | 0.0965 s | 0.101 s | **1.04×** | 1.9e-05 | 1.9e-05 |
| GEMM F16 to F32 | 32K | 0.712 s | 0.711 s | **1.00×** | 3.8e-05 | 3.8e-05 |
| SYRK F64 | 4K | 0.193 s | 0.166 s | **0.86×** | 2.9e-16 | 0.0e+00 |
| SYRK F64 | 8K | 1.42 s | 1.33 s | **0.93×** | 5.1e-16 | 0.0e+00 |
| SYRK F64 | 16K | 10.8 s | 10.4 s | **0.96×** | 7.6e-16 | 0.0e+00 |
| SYRK F64 | 32K | 84.9 s | 83.4 s | **0.98×** | 3.3e-15 | 0.0e+00 |
| SYRK F32 | 4K | 0.00462 s | 0.00527 s | **1.14×** | 3.9e-07 | 1.1e-06 |
| SYRK F32 | 8K | 0.0306 s | 0.0647 s | **2.11×** | 4.5e-07 | 1.5e-06 |
| SYRK F32 | 16K | 0.238 s | 0.311 s | **1.31×** | 1.0e-06 | 2.3e-06 |
| SYRK F32 | 32K | 1.9 s | 2.51 s | **1.32×** | 1.7e-06 | 3.9e-06 |
| TRSM F64 | 4K | 0.182 s | 0.189 s | **1.04×** | 1.5e-16 | 0.0e+00 |
| TRSM F64 | 8K | 1.41 s | 1.4 s | **0.99×** | 0.0e+00 | 0.0e+00 |
| TRSM F64 | 16K | 10.8 s | 10.8 s | **1.00×** | 0.0e+00 | 0.0e+00 |
| TRSM F64 | 32K | 84.7 s | 84.7 s | **1.00×** | 0.0e+00 | 0.0e+00 |
| TRSM F32 | 4K | 0.00859 s | 0.008 s | **0.93×** | 8.9e-08 | 8.9e-08 |
| TRSM F32 | 8K | 0.0468 s | 0.0445 s | **0.95×** | 1.6e-07 | 1.6e-07 |
| TRSM F32 | 16K | 0.32 s | 0.314 s | **0.98×** | 2.2e-07 | 2.2e-07 |
| TRSM F32 | 32K | 2.45 s | 2.47 s | **1.01×** | 3.0e-07 | 3.0e-07 |
| TRMM F64 | 4K | 0.175 s | 0.168 s | **0.96×** | 2.7e-16 | 0.0e+00 |
| TRMM F64 | 8K | 1.34 s | 1.31 s | **0.98×** | 2.7e-16 | 0.0e+00 |
| TRMM F64 | 16K | 10.5 s | 10.4 s | **0.99×** | 2.7e-16 | 0.0e+00 |
| TRMM F64 | 32K | 83.5 s | 83.3 s | **1.00×** | 2.7e-16 | 0.0e+00 |
| TRMM F32 | 4K | 0.00951 s | 0.00603 s | **0.63×** | 9.4e-08 | 1.7e-07 |
| TRMM F32 | 8K | 0.0462 s | 0.0375 s | **0.81×** | 1.4e-07 | 2.0e-07 |
| TRMM F32 | 16K | 0.321 s | 0.29 s | **0.90×** | 1.8e-07 | 2.3e-07 |
| TRMM F32 | 32K | 2.37 s | 2.31 s | **0.98×** | 2.4e-07 | 2.8e-07 |
| Cholesky F64 | 4K | 0.0592 s | 0.0585 s | **0.99×** | 3.2e-16 | 3.2e-16 |
| Cholesky F64 | 8K | 0.472 s | 0.44 s | **0.93×** | 3.3e-16 | 3.3e-16 |
| Cholesky F64 | 16K | 3.64 s | 3.46 s | **0.95×** | 3.3e-16 | 3.2e-16 |
| Cholesky F64 | 32K | 28.4 s | 28 s | **0.99×** | 3.3e-16 | 3.5e-16 |
| Cholesky F32 | 4K | 0.00318 s | 0.0037 s | **1.16×** | 9.2e-08 | 9.2e-08 |
| Cholesky F32 | 8K | 0.019 s | 0.0178 s | **0.93×** | 6.5e-08 | 6.6e-08 |
| Cholesky F32 | 16K | 0.14 s | 0.141 s | **1.01×** | 2.3e-08 | 2.3e-08 |
| Cholesky F32 | 32K | 0.86 s | 1.01 s | **1.17×** | 5.6e-08 | 5.6e-08 |
| LU F64 | 4K | 0.121 s | 0.115 s | **0.95×** | 3.7e-16 | 3.6e-16 |
| LU F64 | 8K | 0.926 s | 0.891 s | **0.96×** | 3.7e-16 | 3.9e-16 |
| LU F64 | 16K | 7.14 s | 7.01 s | **0.98×** | 3.8e-16 | 4.2e-16 |
| LU F64 | 32K | 56.1 s | 56.1 s | **1.00×** | 4.1e-16 | 4.7e-16 |
| LU F32 | 4K | 0.00638 s | 0.0063 s | **0.99×** | 1.3e-07 | 1.3e-07 |
| LU F32 | 8K | 0.0349 s | 0.0303 s | **0.87×** | 7.8e-08 | 8.1e-08 |
| LU F32 | 16K | 0.222 s | 0.207 s | **0.93×** | 7.4e-08 | 1.6e-07 |
| LU F32 | 32K | 1.62 s | 1.57 s | **0.97×** | 9.1e-08 | 8.6e-07 |

```@raw html
</details>
```

NextLA's routines: `recgemm!`, `recsyrk!` (smallest block 256), `unified_rectrxm!`, `potrf_recursive!` (block 4096) and `lu_recursive!` (block 2048), on plain matrices. Errors as for the mixed-precision routines, at every size.

## [How it was measured](@id bench-method)

- **Machine:** an NVIDIA DGX Spark: a GB10 GPU (compute capability 12.1) with 121 GB of memory shared with the CPU.
- **Code:** NextLA as in this release, on Julia 1.10.14 and CUDA.jl 6.4.2. Each NextLA time is compared with the vendor routine timed on the same machine in the same set of runs.
- **Timing:** one untimed warm-up call, then 5 timed calls (3 when the first takes over 10 s); the fastest is kept. Each call ends with `CUDA.device_synchronize()`, so work started in `@async` tasks is inside the time. The mixed-precision container is built inside the timed call; its build is also timed on its own. The GPU is idle before each point.
- **Inputs:** Cholesky, uniform random plus ``nI`` (Pure `Float16`: scaled to the `Float16` range, plus ``100I``); SYRK, ``C \leftarrow C - AA^T`` with ``A = 0.1\,\mathrm{randn}`` in the leaf precision and ``C = 0``; TRSM and TRMM, left side, upper triangle, no transpose, ``\alpha = 0.5``, ``A`` uniform random plus ``nI``; GEMM, ``C \leftarrow C - AB`` with ``A`` and ``B`` ``0.1\,\mathrm{randn}`` in the leaf precision and ``C = 0``; LU, uniform random plus ``2nI``, unpivoted. Where a `Float16` copy could overflow, the input is multiplied by ½ or ¼. Standard flop counts.
- **Sizes:** mixed precision 16K, 32K and 64K; dense 4K to 32K. Not measured: `Float64` SYRK, TRSM and TRMM at 64K (more memory than the GB10 has), and GEMM at 64K in `Float64`, `[F16, F32, F64]` and `[F16×4, F32]` (out of memory).
- **Errors:** measured outside the timing, in `Float64`: mixed precision up to 16K (32K for Cholesky), dense at every size.
- **Not measured:** adaptive precision and real-world matrices.

## [Run it on your machine](@id bench-run)

`benchmark/run.jl` in the repository runs these benchmarks with the same inputs, configurations and timing. From the NextLA folder, set it up once, then run every routine:

```bash
julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=benchmark -e 'using Pkg; Pkg.add("CUDA")'
julia --project=benchmark benchmark/run.jl all out.jsonl         # mixed precision
julia --project=benchmark benchmark/run.jl dense all out.jsonl   # dense
```

The options and the results file are described in [Running the benchmarks](../dev/benchmarks.md) (`benchmark/README.md`).

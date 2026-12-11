# cuTile kernel backend (NVIDIA)

NextLA's recursive Cholesky is built from three level-3 kernels: a triangular
solve (TRSM), a symmetric rank-k update (SYRK), and the matrix product (GEMM)
both of those reduce to. By default they run on the vendor library of whatever
device holds the matrix. A *kernel backend* argument selects a different set of
kernels for the same algorithm:

```julia
using NextLA, CUDA, cuTile

A = CuArray(Float32.(spd))
potrf_recursive!(A)                                             # vendor path (cuSOLVER / cuBLAS)
potrf_recursive!(A; kernels = CuTileKernels(precision = :tf32)) # cuTile tile kernels
```

| Backend | Kernels |
|:--|:--|
| `DefaultKernels()` | What NextLA has always called: the vendor library for the array's device, or NextLA's portable kernels where there is none. The default; behaviour is unchanged. |
| `PortableKernels()` | NextLA's KernelAbstractions.jl kernels on every device. |
| `CuTileKernels(...)` | Tile kernels written with [cuTile.jl](https://github.com/JuliaGPU/cuTile.jl) and compiled to NVIDIA Tile IR. |
| `LevelKernels(k0, k1, ...)` | A different backend per recursion level of `potrf_recursive!`: `k0` for the top-level panel solve and trailing update, `k1` one level down, the last one for every deeper level. |

The same four kernels are callable on their own, with the backend as the first
argument: `gemm!(kb, transA, transB, alpha, A, B, beta, C)`,
`syrk!(kb, uplo, trans, alpha, A, beta, C)`,
`trsm!(kb, side, uplo, transa, diag, alpha, A, B)` and `potrf!(kb, uplo, A)`.

## Requirements

`CuTileKernels` is NVIDIA-only. It needs CUDA.jl and cuTile.jl loaded (the code
lives in the package extension `NextLAcuTileExt`), Julia 1.11 or newer, an NVIDIA
driver that ships CUDA 13 (580 or newer), and a GPU of compute capability 8.0 or
higher (Ampere, Ada, Blackwell). On any other array type, or without the
extension, every `CuTileKernels` call throws an `ArgumentError`; it never falls
back silently to another backend. AMD, Intel and Apple devices keep using
`DefaultKernels` and `PortableKernels`.

Supported: real element types `Float16`, `Float32`, `Float64`; dense
column-major `CuMatrix` and contiguous views of one (any offset, any leading
dimension); every `trans`, `uplo`, `side` and `diag` combination of the BLAS
routines; any dimensions, including ones that are not multiples of the tile
size. Not supported: complex element types (Tile IR has none), conjugate
transposes, views with a non-unit stride in the first dimension.

## Precision modes

`CuTileKernels(precision = ...)` selects the arithmetic of the tile product, the
operation that dominates all three kernels. The storage type of the matrices is
whatever the caller passes; the mode says how operands are presented to the
multiplier and what the sum is accumulated in.

| Mode | Storage | Operands of each product | Accumulator | Hardware path |
|:--|:--|:--|:--|:--|
| `:fp64` | `Float64` | `Float64` | `Float64` (IEEE) | CUDA cores |
| `:fp32` | `Float32` | `Float32` | `Float32` (IEEE) | CUDA cores |
| `:tf32` | `Float32` | TF32: `Float32` with the significand **truncated** to 11 bits (1 implicit + 10 stored) | `Float32` | tensor cores |
| `:tf32x3` | `Float32` | three TF32 products per term, see below | `Float32` | tensor cores |
| `:fp16` | `Float16` or `Float32` | `Float16`; `Float32` storage is rounded to nearest in the kernel | `Float32` | tensor cores |
| `:native` | any | `:fp64`, `:fp32` or `:fp16` according to the storage type | | |

A mode that does not apply to the storage types of a call (for instance `:tf32`
on `Float64` matrices) is an `ArgumentError`. Nothing is substituted.

**3×TF32** is the three-product error-compensated scheme of CUTLASS's
`3xTF32` kernels. Each `Float32` operand is split in the kernel into two TF32
numbers,

```
x_hi = TF32(x)            # the top 11 significant bits (truncation)
x_lo = TF32(x - x_hi)     # the next 11; the subtraction is exact in Float32
```

and each product `a*b` is replaced by `a_hi*b_hi + (a_hi*b_lo + a_lo*b_hi)`.
The fourth term `a_lo*b_lo`, of relative size 2⁻²², is omitted. The two small
products are accumulated apart from the large one and joined at the end. This
is not the same thing as `:tf32`, which performs the single product
`a_hi*b_hi`.

**Accumulation.** The tensor-core accumulator is `Float32` but does not round
like IEEE arithmetic, and its error grows with the length of the sum. So every
`flush` tiles along the contracted dimension the tensor-core partial sum is
added into an IEEE `Float32` running sum and restarted. `flush = 1` (the
default) is both the most accurate and the fastest setting measured; `flush = 0`
keeps one tensor-core accumulator for the whole sum.

**Triangular solves and leaves.** TRSM recurses down to `leaf × leaf` diagonal
blocks (64 by default). With `trsm_leaf = :invert` (default) those blocks are
inverted, each in one thread block, and applied with a tile product; with
`trsm_leaf = :substitute` they are solved by substitution. The Cholesky leaf is
an unblocked factorization of one tile. These leaf operations are always
carried out to `Float32` accuracy (`Float64` for `:fp64`) whatever the mode: the
mode governs the GEMM and SYRK updates, where the time goes.

## Options

```julia
CuTileKernels(; precision = :native,
                tile = (0, 0, 0),      # (tm, tn, tk); zeros pick the tuned default of the mode
                flush = -1,            # tk-tiles per tensor-core partial sum; -1 = default (1)
                leaf = 64,             # power of two, at most 128
                trsm_leaf = :invert,   # or :substitute
                potrf_leaf = :tile)    # or :vendor: cuSOLVER below `block_size`
```

With `potrf_leaf = :vendor` the recursion stops at the `block_size` argument of
`potrf_recursive!` and factors the diagonal blocks with cuSOLVER, while panel
solves and trailing updates stay on tile kernels.

Mixed precision across the recursion is a `LevelKernels`:

```julia
# TF32 for the two largest levels, 3×TF32 below
kb = LevelKernels(CuTileKernels(precision = :tf32),
                  CuTileKernels(precision = :tf32),
                  CuTileKernels(precision = :tf32x3))
potrf_recursive!(A; kernels = kb)
```

## Errors

A matrix that is not positive definite raises `LinearAlgebra.PosDefException`
with the same pivot index as the vendor path. The tile leaf records the first
non-positive pivot on the device and the driver reads all of them back once, at
the end, so there is no host round trip inside the factorization.

## Notes on performance

The tile sizes are fixed per mode and were tuned on one GPU (RTX 5090); cuTile
has no autotuner, and the measured spread between the best and worst tile of a
mode is large. The first call of each kernel for a new combination of mode,
tile and array layout compiles it (Julia inference, Tile IR generation and
NVIDIA's `tileiras`), which takes from a fraction of a second to several
seconds; compiled kernels are cached in the session and, as CUBIN files, on
disk. Measurements, including where the tile backend is slower than the vendor
path, are in the accompanying report in the TICL repository
(`nextla_cutile/paper`).

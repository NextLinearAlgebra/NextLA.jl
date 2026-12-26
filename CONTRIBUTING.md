# Contributing

Contributions are welcome through pull requests on
[GitHub](https://github.com/NextLinearAlgebra/NextLA.jl).

## Modules

- **`NextLA`**: folder `src/dense`, depends on nothing in the others, loaded with `using NextLA`.
- **`NextLA.MixedPrecision`**: folder `src/mxp`, depends on `NextLA`, loaded with
  `using NextLA.MixedPrecision`.

`MixedPrecision` is a submodule: it lives inside `NextLA`, can use anything from it through
`..NextLA`, and is not re-exported by it. The dependency runs one way only. Code in `src/dense`
never refers to the submodule.

## Repository layout

```
src/                    # the package source
├── NextLA.jl           # the module: its exports, and the include of every file
├── dense/              # module NextLA: dense matrices in one precision
│   ├── core/           # NextLAMatrix.jl, a wrapper type whose lu! runs NextLA's LU
│   ├── blas/           # BLAS-style routines
│   │   ├── gemm/       # GEMM: gemm_recursive.jl, and the kernels in matmul.jl
│   │   ├── trsm/       # TRSM/TRMM: trxm_recursive.jl, and the kernels
│   │   └── syrk/       # SYRK: syrk_recursive.jl
│   └── lapack/         # factorizations
│       ├── cholesky/   # potrf_recursive.jl
│       ├── lu/         # LU with pivoting, recursive and tiled LU
│       └── qr/         # Householder reflectors, tile QR kernels and their PLASMA
│                       #   helpers parfb and pamm (one per file)
└── mxp/                # submodule NextLA.MixedPrecision
    ├── core/           # mxp.jl (the module definition), the mixed-precision
    │                   #   containers, adaptive precision selection and quantization
    ├── blas/           # mixed-precision GEMM, TRSM and SYRK (gemm/, trsm/, syrk/)
    └── lapack/         # mixed-precision Cholesky and LU (cholesky/, lu/)

ext/                    # one extension per GPU package: an entry file and its folder
├── NextLACUDAExt.jl    # CUDA entry file, includes cuda/
├── cuda/               # cuBLAS / cuSOLVER methods for CuArray
├── NextLAAMDGPUExt.jl  # AMDGPU entry file, includes amdgpu/
├── amdgpu/             # rocBLAS / rocSOLVER methods for ROCArray
├── NextLAoneAPIExt.jl  # oneAPI entry file, includes oneapi/
└── oneapi/             # oneMKL methods for oneArray

benchmark/              # the scripts behind the Benchmarks page, in their own environment

test/                   # mirrors src/; shared helpers are in test/setup/

docs/                   # this documentation (Documenter.jl)

.github/                # workflows: CI (the tests on Julia 1.10, the current release
                        #   and nightly, and the docs build), CompatHelper and TagBot
```

Each of `dense/` and `mxp/` has the same three folders: `core/` for the types, data
structures and module definition the rest builds on, `blas/` for BLAS-style routines and `lapack/`
for factorizations and LAPACK-style routines. `src/NextLA.jl` includes the dense files one by one (the QR files
through `qr/qr.jl`) and the submodule as a whole through `mxp/core/mxp.jl`, which includes its own files.

A recursive routine is named `<routine>_recursive!` and its mixed-precision version `<routine>_recursive_mxp!`. The file
has the name of the routine, and so has its test.

How to run all or some of the tests, on the CPU or a GPU: [`test/README.md`](test/README.md).

How to run the benchmarks, on the CPU or a GPU: [`benchmark/README.md`](benchmark/README.md).

## Adding a routine to this repository structure

1. Put the code in the matching folder, for example `src/dense/blas/syrk/`, and include it from
   `src/NextLA.jl`. In `mxp/`, include it from `mxp/core/mxp.jl`.
2. Export the new name: a dense routine in `src/NextLA.jl`, a mixed-precision one in `src/mxp/core/mxp.jl`.
3. Add its test at the same path under `test/`, for example `test/dense/blas/syrk/<file>.jl`. The
   test runner finds it automatically.
4. Give it a docstring with a short `# Examples` block.
5. Add the file to the `Pages = [...]` list of its API page in `docs/src/api/`, for example
   `docs/src/api/dense/blas/syrk.md`. API pages show only the files they list, and the documentation
   build fails if an exported, documented name appears on no page.
6. For GPU support through the GPU's own library, add a method for that backend's array type
   (`CuArray`, `ROCArray` or `oneArray`) in `ext/<backend>/`, one file per routine group
   (`ext/cuda/syrk.jl`, `ext/cuda/potrf.jl`, ...), included from `ext/NextLA<Backend>Ext.jl`.

## Reporting a bug

Open an [issue](https://github.com/NextLinearAlgebra/NextLA.jl/issues) with a short example that
reproduces the problem and the output of `versioninfo()` and `Pkg.status()`. For a GPU problem, also
include the GPU package's version information, such as `CUDA.versioninfo()`.

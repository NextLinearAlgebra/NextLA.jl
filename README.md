# NextLA.jl

[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://nextlinearalgebra.github.io/NextLA.jl/dev/)
[![Build Status](https://github.com/NextLinearAlgebra/NextLA.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/NextLinearAlgebra/NextLA.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/NextLinearAlgebra/NextLA.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/NextLinearAlgebra/NextLA.jl)

**NextLA.jl** is a **dense linear algebra** library written in Julia. It has recursive BLAS and LAPACK routines for GPUs,
QR and LU routines for CPUs and GPUs, and **mixed-precision** matrices and factorizations that store each block in its own
precision.

## Features

- **Recursive routines.** GEMM, SYRK, TRSM, TRMM, Cholesky and LU split the matrix into blocks, so that most of the work is
  large matrix products of the GPU's own library.
- **Several GPUs.** The routines take a `CuArray` or a `ROCArray`; Intel GPUs have the matrix products. See
  [Backends and GPUs](docs/src/manual/backends.md) for what runs on each and on the CPU.
- **Several number types.** `Float64`, `Float32`, `Float16` and complex numbers.
- **Mixed precision.** The same routines on matrices that store each block in its own
  precision, from `Float64` down to `Float8_E5M2`. See [Mixed precision](docs/src/manual/mixed_precision.md).
- **Portable kernels.** The QR and tiled LU kernels are written once with
  [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl).

Speed against NVIDIA's libraries: [Benchmarks](docs/src/manual/benchmarks.md).

[![Hierarchical Recursive Precision for Accelerating Symmetric Linear Solves on MXUs, poster](docs/src/assets/whpc_isc_poster.png)](docs/src/assets/whpc_isc_poster.pdf)

## Why Julia for dense linear algebra?

Fortran and C libraries need one implementation per data type and per device. In Julia, one routine is written once, and
multiple dispatch and compilation generate the code for each combination.

## Installation

NextLA is registered in the Julia General registry and is tested on Julia 1.10, the latest release and nightly.

```julia
using Pkg
Pkg.add("NextLA")   # latest release

# development version
Pkg.add(url = "https://github.com/NextLinearAlgebra/NextLA.jl")
```

For GPU support, also add the backend package you want (`CUDA`, `AMDGPU` or `oneAPI`).

## Quick start

### Solve with a Cholesky factorization, on a GPU

```julia
# For AMD GPUs, load AMDGPU and use AMDGPU.rand instead.
using NextLA          # for potrf_recursive!, trxm_recursive!
using CUDA            # for CUDA.rand
using LinearAlgebra   # for I

A = CUDA.rand(Float32, 4096, 4096)     # on the GPU
S = A * A' + 4096f0 * I                # symmetric positive definite
B = CUDA.rand(Float32, 4096, 256)

F = copy(S)
potrf_recursive!(F)                    # Cholesky: S = L * Lᵀ, L stored in F

X = copy(B)
trxm_recursive!('L', 'L', 'N', 1f0, 'S', F, X)   # solve L * Y = B
trxm_recursive!('L', 'L', 'T', 1f0, 'S', F, X)   # solve Lᵀ * X = Y
S * X ≈ B

# output

true
```

### Mixed precision

```julia
using NextLA.MixedPrecision   # for the mixed-precision matrices and routines
using CUDA                    # for CUDA.rand
using LinearAlgebra           # for I

A = CUDA.rand(Float64, 2048, 2048)
S = A * A' + 2048I

# off-diagonal block stored in Float32, diagonal blocks in Float64
M = SymmMixedPrec(S, 'L'; precisions = DataType[Float32, Float64])
potrf_recursive_mxp!(M)                # Cholesky on the mixed-precision matrix

L = reconstruct_matrix(TriMixedPrec(M))   # the factor as a dense matrix
isapprox(L * L', S; rtol = 1e-6)

# output

true
```

### LU with pivoting, on the CPU

```julia
using NextLA          # for NextLAMatrix
using LinearAlgebra   # for lu!

A = rand(1024, 1024)
b = rand(1024)

F = lu!(NextLAMatrix{Float64}(copy(A)))   # P * A = L * U by NextLA's getrf2!
x = F \ b
A * x ≈ b

# output

true
```

### Names

Recursive routines are named `<routine>_recursive!`, their mixed-precision versions `<routine>_recursive_mxp!`:

| | Dense | Mixed precision |
|---|---|---|
| GEMM | `gemm_recursive!` | `gemm_recursive_mxp!` |
| SYRK | `syrk_recursive!` | `syrk_recursive_mxp!` |
| TRSM and TRMM | `trxm_recursive!` | `trxm_recursive_mxp!` |
| Cholesky | `potrf_recursive!` | `potrf_recursive_mxp!` |
| LU without pivoting | `lu_recursive!` | `lu_recursive_mxp!` |

See the [documentation](https://nextlinearalgebra.github.io/NextLA.jl/dev/) for the full guide and API reference.

## Documentation

The documentation is built with [Documenter.jl](https://documenter.juliadocs.org/). To build it locally:

```bash
julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd()))'
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Then open `docs/build/index.html`.

## Running the tests

```bash
julia --project -e 'using Pkg; Pkg.test()'
```

This runs the tests that need no GPU. How to test on a GPU, run only some tests, and the other options:
[test/README.md](test/README.md).

The benchmark scripts: [benchmark/README.md](benchmark/README.md).

## Getting help

Questions, bug reports and feature requests go to the
[GitHub issues](https://github.com/NextLinearAlgebra/NextLA.jl/issues).

## Citing

If you use NextLA.jl in your research, please cite the papers listed in [CITATION.md](CITATION.md).
GitHub's "Cite this repository" button uses [CITATION.cff](CITATION.cff).

## Contributing

Pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) describes the repository layout and the
modules, and [test/README.md](test/README.md) explains how to run all or some of the tests, on the CPU
or a GPU.

### Contributors

- Rabab Alomairy ([@Rabab53](https://github.com/Rabab53))
- Sophie Xuan ([@Azura-yuwi](https://github.com/Azura-yuwi))
- Evelyne Ringoot ([@evelyne-ringoot](https://github.com/evelyne-ringoot))
- Vicki Carrica ([@vickicarrica](https://github.com/vickicarrica))
- Maxwell Onyango ([@maxmlewa](https://github.com/maxmlewa))
- Julian Samaroo ([@jpsamaroo](https://github.com/jpsamaroo))
- Felipe Tome ([@fda-tome](https://github.com/fda-tome))
- Abdulmalik Alquwayfili ([@aalquwayfili](https://github.com/aalquwayfili))
- Akhil Akkapelli ([@AkhilAkkapelli](https://github.com/AkhilAkkapelli))
- Alessandro Carraro ([@alecarraro](https://github.com/alecarraro))
- Xavier Henry ([@silentPenguin07](https://github.com/silentPenguin07))
- Joseph Zhang ([@jz268](https://github.com/jz268))
- Eric Lin ([@cire694](https://github.com/cire694))
- Ruhundaka Ejilemele ([@r-ejilemele](https://github.com/r-ejilemele))

## License

NextLA.jl is released under the [MIT License](LICENSE) (copyright 2024 Rabab Alomairy).

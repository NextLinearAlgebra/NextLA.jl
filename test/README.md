# NextLA tests

`test/runtests.jl` runs the tests with
[ParallelTestRunner.jl](https://github.com/JuliaTesting/ParallelTestRunner.jl):
each test runs in its own Julia process, several at once, and a failure does
not stop the others. At the end, a summary gives each test's time and memory.

## Running

Run the tests from the NextLA folder with Julia 1.10 or newer. Everything
after `--` goes to the test runner. A shortcut keeps the commands short
(bash or zsh; ParallelTestRunner's docs suggest a similar one):

```bash
alias nlatest='julia --project -e "using Pkg; Pkg.test(test_args=ARGS)" --'
```

The first run takes longer: Pkg sets up and precompiles the test environment.

### Quick start

```bash
nlatest                     # everything
nlatest dense/lapack/qr     # every QR test
nlatest --backends=CUDA     # on the GPU
```

### Choosing tests

Every test is named by its path without `.jl`, e.g. `dense/lapack/qr/geqrt`.
A name selects every test that starts with it; `!` leaves tests out.

```bash
nlatest                                   # every test on every working backend
nlatest --list                            # lists the tests; × = failed last time
nlatest mxp                               # every mixed-precision test
nlatest dense/lapack/qr                   # every QR test
nlatest mxp/blas/trsm/trxm_recursive_mxp       # the mixed-precision TRSM test
nlatest dense/lapack/qr/geqrt mxp/core    # the geqrt test and the container tests
nlatest '!mxp'                            # everything except mxp
```

`--list` remembers the last run for each Julia version, each `--backends`
choice and each set of case options (`--types`, `--n`, ...), so after a failure
you can rerun just the tests it marks.

### GPU backends

Each test runs on the CPU and on each GPU backend that is installed in the
test environment and working (CUDA, AMDGPU, oneAPI), except where a routine
exists only for some backends: then its test runs only there. `gemm!`,
`gemmEx!`, `syrk!`, `trsm!`, `trmm!`, `potrf!` and the unpivoted leaf LU have no
CPU methods, so they and the routines that call them (`gemm_recursive!`, `syrk_recursive!`,
`trxm_recursive!`, `potrf_recursive!`, `lu_recursive!`, and their `_mxp!` forms) are
tested on GPUs only; `BLAS_ON_CPU` in `test/setup/gpu_backends.jl` turns the CPU
on for all of them. No GPU package is a test dependency, so a plain run installs
none and runs on the CPU. To test on a GPU, add its package to the test
environment once, using:

```bash
julia --project=test -e 'using Pkg; Pkg.add("CUDA")'    # or AMDGPU, oneAPI
```

To choose the backends, add `--backends` (comma-separated: `CPU`, `CUDA`,
`AMDGPU`, `oneAPI`):

```bash
nlatest --backends=CUDA          # every test, CUDA only
nlatest --backends=CUDA mxp      # the mixed-precision tests, CUDA only
nlatest --backends=CPU,CUDA      # both
```

Without `--backends`, every usable backend runs; `--backends=CPU` loads no GPU
package. A GPU that is missing or not working is skipped without an error (the
first lines of the run list the backends tested); one named in `--backends`
stops the run with an error.

### Choosing cases inside the tests

Most tests loop over sizes, types and flags. These options set what those loops
run; anything not given keeps the test's own values.

Types and flags work on any selection, and run only the values a test has:

```bash
nlatest --types=Float32,ComplexF32 mxp      # only these element types
nlatest --uplo=L --side=R dense/blas/trsm   # only these flag values
nlatest --trans=N,T --diag=U                # trans N, T or C; diag N or U
nlatest --precisions=Float16,Float32,Float64 mxp   # in place of the test's list
```

Sizes and block sizes are your own numbers, for one test at a time, since `n`
means something different in each test. `--params` lists what a test takes,
what each number means and its default values:

```bash
nlatest --params dense/blas/trsm/trsm                     # the test's options
nlatest --m=4,8 --n=300,1000 dense/blas/trsm/trsm         # every m, n combination
nlatest --m=500 --n=200 --ib=16 dense/lapack/qr/geqrt     # sizes, inner block size
```

Give a test all its sizes (`m` and `n` together); a value it cannot take is
skipped, and the output says why.
Checks written for one fixed case (an edge case, an error check, a fixed
size inside the check) keep their values. The first lines of the run list the
options in force; several values are separated by commas.

### Speed and output

```bash
nlatest --jobs=4                            # 4 tests at once
nlatest --jobs=1                            # one test at a time
nlatest --quickfail                         # stops the whole run at first failure
nlatest --failfast                          # stops a failing test at first failure
nlatest --verbose                           # more output (start and set-up times)
nlatest --gpu-debug                         # say why a GPU backend was skipped
nlatest --no-float64 --backends=CUDA        # as a GPU without Float64
```

With CUDA, the default number of tests at once is capped by the GPU's free
memory, about 2 GB per test; `--jobs` sets it yourself.

### Another Julia version

With [juliaup](https://github.com/JuliaLang/juliaup), define `nlatest` with the
version (`+1.10`, `+release`, `+nightly`, ...):

```bash
alias nlatest='julia +1.10 --project -e "using Pkg; Pkg.test(test_args=ARGS)" --'
nlatest --backends=CUDA mxp    # the mixed-precision tests on Julia 1.10, CUDA only
```

### From the Julia REPL

Start Julia with `julia --project` in the NextLA folder (with juliaup,
`julia +1.10 --project` for another version). `Pkg.test` takes the same
arguments as `nlatest`, written between backticks; this is also the way on
Windows:

```julia
using Pkg
Pkg.test("NextLA")                                                     # everything
Pkg.test("NextLA"; test_args=`--list`)                                 # test names
Pkg.test("NextLA"; test_args=`mxp`)                                    # one part
Pkg.test("NextLA"; test_args=`dense/lapack/qr/geqrt mxp/core`)         # several
Pkg.test("NextLA"; test_args=`'!mxp'`)                                 # all but mxp
Pkg.test("NextLA"; test_args=`--backends=CUDA mxp`)                    # mxp on CUDA
Pkg.test("NextLA"; test_args=`--jobs=4 mxp`)                           # 4 at once
Pkg.test("NextLA"; test_args=`--types=Float32 mxp`)                    # only Float32
Pkg.test("NextLA"; test_args=`--m=500 --n=200 dense/lapack/qr/geqrt`)  # own sizes
```

### Results

The summary lists every file with its time and memory, and the command ends
with an error if any test fails. Broken counts known NextLA bugs, marked so the
run still passes; when one is fixed, its test shows as an error until the mark
is removed.

Each run prints its random seed. `nlatest --seed=1234 mxp/core/blocks` gives
that test the same random inputs again, on the same Julia version, so a failure
can be repeated alone.

## What the tests check

- **Types.** Float32, Float64, ComplexF32 and ComplexF64 on every backend, and Float16
  where the routine supports it. Float8 and BFloat16 are not tested for now.
- **GPUs without Float64.** They run the Float16, Float32 and ComplexF32 tests.
  `--no-float64` makes every GPU backend run only those types.
- **Accuracy.** The allowed error depends on the precision: about 1e-3 for Float16,
  1e-7 for Float32, 1e-16 for Float64 (complex as its real type), growing with the matrix size.
- **Inputs.** Test matrices are randomly generated with values between 0 and 1
  (between -1 and 1 in the mixed-precision tests), or
  Gaussian where a routine needs both signs. For values too close to 0 to be stored
  exactly, the allowed error also includes half the smallest step the precision can store,
  the bound given by [Higham's rounding model](https://doi.org/10.1137/1.9780898718027).
- **Reference.** Results are compared with the exact answer, computed in higher
  precision, or checked the way LAPACK's own tests check them (for example, how well
  L·U rebuilds A).
- **Threads.** Each test runs with one thread. The mixed-precision `gemm_recursive_mxp!` and
  `syrk_recursive_mxp!`, which split work into concurrent tasks, are checked to give the same
  result with and without the tasks; the dense `syrk_recursive!` too once the CPU is on.
- **CI.** Every test runs on Julia 1.10, the latest release and nightly, on Linux, CPU only.

## Test files

### Dense (`test/dense`)

One test per file, at the same path as the source it tests in `src/dense`,
e.g. `dense/lapack/qr/geqrt` or `dense/blas/gemm/gemm_recursive`; `gemmEx`, `syrk` and
`potrf` test the calls into the GPU libraries in `ext`:

| Folder | Tests |
|---|---|
| `dense/core` | `NextLAMatrix` |
| `dense/blas/gemm` | `matmul`, `gemm_recursive`, `gemmEx` |
| `dense/blas/trsm` | `trsm`, `trmm`, `trxm_recursive`, `trxm_recursive_complex`, `trxm_recursive_float16` |
| `dense/blas/syrk` | `syrk`, `syrk_recursive` |
| `dense/lapack/lu` | `lu_pivot`, `lu_tiled`, `lu_recursive` |
| `dense/lapack/cholesky` | `potrf`, `potrf_recursive` |
| `dense/lapack/qr` | `geqr2`, `geqrt`, `larft`, `larfb`, `unmqr`, `tsqrt`, `tsmqr`, `ttqrt`, `ttmqr`, `parfb`, `pamm` |

The helpers every dense test shares (LAPACK references, tolerances, test
matrices, backend helpers) are in `test/setup/`, loaded by `test/setup/dense.jl`.

### Mixed precision (`test/mxp`)

One test per source file, at the same path as the source in `src/mxp`:

| Test name | Tests |
|---|---|
| `mxp/core/fullmixedprec` | `FullMixedPrec` |
| `mxp/core/symmmixedprec` | `SymmMixedPrec` |
| `mxp/core/trimixedprec` | `TriMixedPrec` |
| `mxp/core/tiledtrimixedprec` | `TiledTriMixedPrec` |
| `mxp/core/transposedmixedprec` | the lazy `transpose`/`adjoint` of a container |
| `mxp/core/blocks` | the argument checks all constructors share, and the block helpers |
| `mxp/core/adaptive` | `adaptive_precisions` |
| `mxp/core/quantize` | `quantize`, `dequantize` |
| `mxp/blas/gemm/gemm_recursive_mxp` | `gemm_recursive_mxp!` |
| `mxp/blas/trsm/trxm_recursive_mxp` | `trxm_recursive_mxp!` with mixed-precision containers |
| `mxp/blas/syrk/syrk_recursive_mxp` | `syrk_recursive_mxp!` |
| `mxp/lapack/lu/lu_recursive_mxp` | `lu_recursive_mxp!` |
| `mxp/lapack/cholesky/potrf_recursive_mxp` | `potrf_recursive_mxp!` |

`mxp/core` runs all the container tests, `mxp/blas` the BLAS routines, and so on.

The helpers shared by these tests are in `test/setup/mxp.jl`: the allowed error
(`mxp_tol(T, n) = 8√n·u`, with `u` the unit roundoff of the narrowest
precision), test matrices, backward-error checks and reference results.

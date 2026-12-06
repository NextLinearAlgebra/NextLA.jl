# NextLA benchmarks

`benchmark/run.jl` measures how fast and how accurate NextLA is against NVIDIA's cuBLAS and cuSOLVER,
on a CUDA GPU. It uses the inputs, configurations and timing rule of the Manual's
[Benchmarks](../docs/src/manual/benchmarks.md) page, so your numbers compare directly with it.

- **Mixed precision:** Cholesky, SYRK, TRSM, TRMM, GEMM and LU on mixed-precision containers.
- **Dense:** the same six routines on plain matrices, at the sizes the mixed-precision routines hand
  to them (4096 to 32768), against the vendor routine.

For each routine, configuration and size, the run records the time, the speed (GFLOP/s) and the
error, as one line of the results file (see [Results](#results)).

## Setup

Once, from the NextLA folder:

```bash
julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=benchmark -e 'using Pkg; Pkg.add("CUDA")'   # CUDA.jl, for the GPU
```

## Running

To check the setup first, run one routine at one size:

```bash
julia --project=benchmark benchmark/run.jl potrf test.jsonl --sizes=4096
```

Then:

```bash
julia --project=benchmark benchmark/run.jl all out.jsonl         # mixed, all six
julia --project=benchmark benchmark/run.jl potrf out.jsonl       # mixed, Cholesky
julia --project=benchmark benchmark/run.jl dense all out.jsonl   # dense, all six
julia --project=benchmark benchmark/run.jl dense lu out.jsonl    # dense, LU
```

The routines are `potrf`, `syrk`, `trsm`, `trmm`, `gemm` and `lu`, and the last argument is the
results file. An existing file of that name is replaced.

If a run stops, run the same command with `--resume=1`: it adds to the results file and skips the
configurations it already finished.

Settings are options, written `--name=value` anywhere after `run.jl`, for example:

```bash
julia --project=benchmark benchmark/run.jl trsm out.jsonl --sizes=8192,16384
```

| Option | Meaning | Default |
|---|---|---|
| `--sizes` | sizes, comma-separated | mixed: `16384,32768,65536`;<br>dense: `4096,8192,16384,32768` |
| `--set` | `paper`: the configurations below;<br>`full`: more configurations, and errors at every size | `paper` |
| `--configs` | only these configurations, by label, `;`-separated;<br>`--configs="vendor F64;[F16, F32]"` | all |
| `--tcall` | skip a size predicted to take longer than this per call (seconds) | 60 |
| `--memcap` | skip a size needing more GPU memory than this (bytes) | `110e9` |
| `--acc-max` | measure errors only up to this size (0: none) | no limit |

## Configurations

A configuration lists each level's off-diagonal precision, then the leaf's: `[F16, F16, F32]` has
two levels of `Float16` blocks and `Float32` leaves; `F16×3` is three `Float16` levels. "Pure T" is
NextLA's dense routine in `T`; "vendor T" is cuBLAS or cuSOLVER in `T`.

Mixed precision (default):

| Routine | Vendor | Pure | Mixed |
|---|---|---|---|
| Cholesky | F64, F32 | F64, F32, F16 | `[F16, F32]`, `[F16, F16, F32]`, `[F16, F32, F64]`, `[F32, F32, F32, F64]`, `[F16×3, F32]`, `[F16×5, F32]`, `[F16×6, F32]`, `[F16×7, F32]` |
| SYRK | F64, F32 | F64, F32, F16 | `[F16, F16, F32]`, `[F16×4, F32]` |
| TRSM, TRMM | F64, F32 | F64, F32, F16 | `[F16, F16, F32]`, `[F16×4, F32]`, `[F16, F32, F64]` |
| GEMM | F64, F32 | | `[F16, F32]`, `[F16, F16, F32]`, `[F16×4, F32]`, `[F16, F32, F64]` |
| LU | F64, F32 | F32, F16 | `[F16, F32]`, `[F32, F64]`, `[F16, F64]`, `[F16, F16, F32]`, `[F16×3, F32]`, `[F16×4, F32]`, `[F16, F16, F32, F64]`, `[F16×3, F32, F64]` |

Dense:

| Routine | Vendor | Pure |
|---|---|---|
| GEMM | F64, F32, F16 | F64, F32, F16 |
| SYRK | F64, F32 | F64, F32, F16 |
| TRSM, TRMM | F64, F32 | F64, F32, F16 |
| Cholesky | F64, F32 | F64, F32, F16 |
| LU | F64, F32, with and without pivoting | F64, F32, F16 |

## Inputs

The same for every configuration at a size:

| Routine | Operation | Input |
|---|---|---|
| Cholesky | lower triangle | `rand + nI` (Pure F16: scaled to the `Float16` range, plus `100I`) |
| SYRK | `C = -A*Aᵀ + C`, lower, `C = 0` | `0.1 randn` in the leaf type (vendor: `randn`) |
| TRSM, TRMM | left side, upper, no transpose, `alpha = 0.5` | `triu(rand) + nI` |
| GEMM | `C = -A*B + C`, `C = 0` | `0.1 randn` in the leaf type |
| LU | no pivoting (vendor: with pivoting) | `rand + 2nI` |

The TRSM, TRMM and LU inputs have a diagonal that grows with n. At the largest sizes it passes
65504, the largest `Float16` value, so there the input is multiplied by ½ or ¼ to keep a `Float16`
copy from overflowing. Multiplying by a power of 2 is exact, so the problem and the work stay the
same.

Cholesky, TRSM, TRMM and LU make their matrix in `Float64`, and a mixed configuration converts it
into its container, each block in its own precision. SYRK and GEMM make `A` and `B` in the leaf
precision; the container holds the result `C`, starting at 0.

## How each point is timed

- One untimed warm-up call, then 5 timed calls (3 when the first takes over 10 s); the fastest is
  kept.
- Each call ends with `CUDA.device_synchronize()`, so work started in `@async` tasks is inside the
  time.
- A mixed configuration's container is built inside the timer; its build is also timed once on its
  own (`build_s`).
- Before each point the run waits until no other process uses the GPU, and retakes the point if one
  appeared during it.
- A size is skipped when the previous size predicts more than `--tcall` seconds per call, when it
  needs more memory than `--memcap`, and for `Float64` above 32768 (except Cholesky).

## How the error is measured

After the timing, on inputs from a fixed seed per routine and size, in `Float64` on the GPU:

| Routine | Error |
|---|---|
| Cholesky | `‖A − LLᵀ‖_F / ‖A‖_F` on `A = (R/√n)(R/√n)ᵀ + 10nI`, `R = rand` |
| SYRK | `‖tril(C − C₆₄)‖_F / ‖tril(C₆₄)‖_F`, `C₆₄` from cuBLAS in `Float64` |
| TRSM, TRMM, GEMM | `‖X − X₆₄‖_F / ‖X₆₄‖_F`, `X₆₄` from cuBLAS in `Float64` |
| LU | `‖LU − A‖_F / ‖A‖_F` (vendor: against `PA`) |

The `Float64` references are computed once per size and kept on disk, so later runs reuse them.
Errors are measured up to 32768 for mixed-precision Cholesky, 16384 for the other mixed-precision
routines, and at every dense size.

## Results

The run prints each point as it goes and writes it to the results file, one JSON object per line:
- `exp` (`P-POTRF`, ... for mixed precision; `D-GEMM`, ... for dense), `config`, `kind` (`vendor`,
  `dense` for Pure, `mxp` for mixed), `T`, `precisions`, `levels`, `n`;
- `status` (`ok`, `skip`, `error`, or `notspd`: the matrix stopped being positive definite in that
  precision) and `msg`;
- `time_s`, `reps`, `build_s`, `gflops`, `err` and `errmsg`;
- `waited_s`, `loadavg` and `gpu_others`, from the GPU check;
- a first line, `"exp":"__env__"`, with the device, the Julia and CUDA.jl versions, the code and the
  settings;
- a `"exp":"__ladder_done__"` line after each configuration finishes (used by `--resume`).

## Notes

- CUDA only. The sizes up to 65536 assume a GPU with about 120 GB of memory; `--sizes` and
  `--memcap` fit a run to a smaller one.
- A point that fails is recorded with its error. From size 4096 up, that configuration's larger
  sizes are then skipped.

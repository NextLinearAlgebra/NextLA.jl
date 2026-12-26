# NextLA benchmarks

`benchmark/run.jl` times NextLA's GEMM, SYRK, TRSM, TRMM, Cholesky and LU against NVIDIA's cuBLAS and cuSOLVER.

> [!NOTE]
> The scripts still call the routine names from before `<routine>_recursive!` and `<routine>_recursive_mxp!`, so they do
> not run with this version of NextLA yet.

## Setup

Once, from the NextLA folder:

```bash
julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=benchmark -e 'using Pkg; Pkg.add("CUDA")'   # CUDA.jl, for the GPU
```

## Running

```bash
julia --project=benchmark benchmark/run.jl                          # all six routines
julia --project=benchmark benchmark/run.jl potrf --n=4096           # Cholesky at one size
julia --project=benchmark benchmark/run.jl gemm lu --out=out.jsonl  # GEMM and LU, own results file
julia --project=benchmark benchmark/run.jl --list                   # print what would run, and stop
```

The routines are `gemm`, `syrk`, `trsm`, `trmm`, `potrf` and `lu`. `'!lu'` leaves one out.

| Option | Meaning | Default |
|---|---|---|
| `--backends` | `CUDA` or `CPU` | `CUDA` if it works, else `CPU` |
| `--types` | element types of the dense lines | `Float64,Float32,Float16` |
| `--mixed` | mixed-precision lines, off-diagonal type / leaf type, or `none` | `F32/F64,F16/F64,F16/F32` |
| `--n` | sizes | CUDA: `4096,8192,16384,32768`;<br>CPU: `2048,4096,8192,16384` |
| `--leaf` | leaf size of the mixed-precision matrices | CUDA: 4096; CPU: 2048 |
| `--reps` | most timed calls per point | 5 |
| `--tmax` | skip a line's larger sizes after a call longer than this (seconds) | no limit |
| `--casemax` | skip a line's larger sizes once it has used this many seconds | no limit |
| `--cool` | wait until the GPU is at or below this many °C | no wait |
| `--no-vendor` | leave out the vendor library | |
| `--out` | results file | `benchmark-<backend>-<date>.jsonl` |

## How each point is timed

- The inputs come from a fixed seed. They are reset, and a mixed-precision matrix is built again, outside the timer.
- Each call ends with `CUDA.device_synchronize()`, so work started in `@async` tasks is inside the time.
- There are at least 2 timed calls and at most `--reps`; the fastest is kept.
- On CUDA the run first waits until no other process uses the GPU.
- `Float16` lines have `Float16` inputs and a `Float32` result (GEMM and SYRK only).

## Results

The run prints a table of GFLOP/s and writes one JSON object per line: the routine (`id`, `variant`), `setting`, `impl`,
`n`, `depth`, `precisions`, `time_s`, `gflops`, `reps` and `status`. The first line, `"id":"__env__"`, has the device, the
Julia and NextLA versions and the settings.

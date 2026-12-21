#!/bin/bash
#SBATCH -J symm_quick
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -o bench/results/%x_%j.log
# Quick FP32 SYMM check while tuning the kernel: n = 512, 1024, 2048 only, sides
# L and R, rectangle (k=256) and square B. symm_bench.jl times cuBLAS SYMM and
# cuBLAS GEMM in the same run; this draws NextLA against both. For the full
# range use symm_figure.sbatch.
# Submit from the NextLA.jl directory, naming the change being tested:
#   sbatch --export=ALL,QUICK_LABEL=fix2_something bench/symm_quick.sbatch
# Results land in bench/results/quick/NN_<label>/ (NN counts up):
#   data.csv  vs_cublas_symm.svg  vs_cublas_gemm.svg  job.log
set -e
module load julia/1.12.6
QUICK_ROOT=bench/results/quick
mkdir -p "$QUICK_ROOT"
NN=$(printf '%02d' $(( $(ls -d "$QUICK_ROOT"/[0-9][0-9]_* 2>/dev/null | wc -l) + 1 )))
OUT="$QUICK_ROOT/${NN}_${QUICK_LABEL:-job${SLURM_JOB_ID}}"
mkdir -p "$OUT"
export BENCH_SIZES=512,1024,2048
export BENCH_TYPES=Float32
export BENCH_SIDES=L,R
export BENCH_BCOLS=256,n
export BENCH_CSV="$OUT/data.csv"
command julia --project=bench -e 'using Pkg; Pkg.instantiate()'
command julia --project=bench bench/symm_bench.jl
GPU="NVIDIA $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
command julia --startup-file=no bench/symm_plot.jl "$BENCH_CSV" \
    "$OUT/vs_cublas_symm.svg" "$GPU"
PLOT_BASELINE="cuBLAS GEMM" command julia --startup-file=no bench/symm_plot.jl "$BENCH_CSV" \
    "$OUT/vs_cublas_gemm.svg" "$GPU"
mv "bench/results/symm_quick_${SLURM_JOB_ID}.log" "$OUT/job.log"

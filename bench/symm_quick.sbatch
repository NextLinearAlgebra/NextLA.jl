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
# Submit from the NextLA.jl directory:  sbatch bench/symm_quick.sbatch
set -e
module load julia/1.12.6
export BENCH_SIZES=512,1024,2048
export BENCH_TYPES=Float32
export BENCH_SIDES=L,R
export BENCH_BCOLS=256,n
export BENCH_CSV=bench/results/symm_quick_${SLURM_JOB_ID}.csv
command julia --project=bench -e 'using Pkg; Pkg.instantiate()'
command julia --project=bench bench/symm_bench.jl
GPU="NVIDIA $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
command julia --startup-file=no bench/symm_plot.jl "$BENCH_CSV" \
    bench/results/symm_quick_${SLURM_JOB_ID}.svg "$GPU"
PLOT_BASELINE="cuBLAS GEMM" command julia --startup-file=no bench/symm_plot.jl "$BENCH_CSV" \
    bench/results/symm_quick_vs_gemm_${SLURM_JOB_ID}.svg "$GPU"

#!/bin/bash
#SBATCH -J symm_figure
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o bench/results/%x_%j.log
# FP32 SYMM runtime-ratio figures, cuBLAS SYMM / NextLA and cuBLAS GEMM / NextLA,
# rectangle (k=256) and square B.
# Submit from the NextLA.jl directory:  sbatch bench/symm_figure.sbatch
set -e
module load julia/1.12.6
export BENCH_SIZES=256,512,1024,2048,4096,8192,16384,32768
export BENCH_TYPES=Float32
export BENCH_SIDES=L,R
export BENCH_BCOLS=256,n
export BENCH_CSV=bench/results/symm_figure_${SLURM_JOB_ID}.csv
command julia --project=bench -e 'using Pkg; Pkg.instantiate()'
command julia --project=bench bench/symm_bench.jl
command julia --startup-file=no bench/symm_plot.jl "$BENCH_CSV" \
    bench/results/symm_figure_${SLURM_JOB_ID}.svg \
    "NVIDIA $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
# The target: NextLA SYMM against cuBLAS GEMM, the speed SYMM should reach.
PLOT_BASELINE="cuBLAS GEMM" command julia --startup-file=no bench/symm_plot.jl "$BENCH_CSV" \
    bench/results/symm_figure_vs_gemm_${SLURM_JOB_ID}.svg \
    "NVIDIA $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

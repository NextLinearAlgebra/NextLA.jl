#!/bin/bash
#SBATCH -J gemm_figure
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -o bench/results/%x_%j.log
# FP32 GEMM runtime-ratio figure (cuBLAS / NextLA GEMM_ADD!), rectangle (k=256)
# and square B, like symm_figure.sbatch does for SYMM. FP32 only until NextLA
# SYMM matches cuBLAS GEMM; for other types set BENCH_TYPES (e.g. Float16,Float64:
# FP16 is divided by cuBLAS GEMM with FP32 accumulation).
# Submit from the NextLA.jl directory:  sbatch bench/gemm_figure.sbatch
set -e
module load julia/1.12.6
export BENCH_SIZES=256,512,1024,2048,4096,8192,16384,32768
export BENCH_TYPES=${BENCH_TYPES:-Float32}
export BENCH_BCOLS=256,n
export BENCH_CSV=bench/results/gemm_figure_${SLURM_JOB_ID}.csv
command julia --project=bench -e 'using Pkg; Pkg.instantiate()'
command julia --project=bench bench/gemm_bench.jl
GPU="NVIDIA $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
for T in ${BENCH_TYPES//,/ }; do
    PLOT_TYPE=$T command julia --startup-file=no bench/symm_plot.jl "$BENCH_CSV" \
        bench/results/gemm_figure_${T}_${SLURM_JOB_ID}.svg "$GPU"
done

#!/bin/bash
#SBATCH -J symm_figure_prec
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -o bench/results/%x_%j.log
# FP16 and FP64 SYMM runtime-ratio figures, rectangle (k=256) and square B, like
# symm_figure.sbatch does for FP32. FP16 is divided by cuBLAS GEMM with FP32
# accumulation (cuBLAS has no FP16 SYMM); FP64 by cuBLAS SYMM. Cases that do not
# fit in GPU memory (FP64, square B, n = 32768) are skipped and show as "–".
# Submit from the NextLA.jl directory:  sbatch bench/symm_figure_precisions.sbatch
set -e
module load julia/1.12.6
export BENCH_SIZES=256,512,1024,2048,4096,8192,16384,32768
export BENCH_TYPES=Float16,Float64
export BENCH_SIDES=L,R
export BENCH_BCOLS=256,n
export BENCH_CSV=bench/results/symm_figure_prec_${SLURM_JOB_ID}.csv
command julia --project=bench -e 'using Pkg; Pkg.instantiate()'
command julia --project=bench bench/symm_bench.jl
GPU="NVIDIA $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
for T in Float16 Float64; do
    PLOT_TYPE=$T command julia --startup-file=no bench/symm_plot.jl "$BENCH_CSV" \
        bench/results/symm_figure_${T}_${SLURM_JOB_ID}.svg "$GPU"
done

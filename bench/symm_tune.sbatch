#!/bin/bash
#SBATCH -J symm_quick
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o bench/results/%x_%j.log
# One step of tuning the SYMM kernel: correctness first (bench/symm_check.jl, CPU
# and GPU), then, only if it passes, the quick FP32 benchmark (symm_quick.sbatch:
# n = 512..2048, results in bench/results/quick/NN_<label>/). The check's output
# is kept as check.log next to the benchmark's results.
# Submit from the NextLA.jl directory:
#   sbatch --export=ALL,QUICK_LABEL=<change> bench/symm_tune.sbatch
set -eo pipefail
module load julia/1.12.6
command julia --project=bench -e 'using Pkg; Pkg.instantiate()'
CHECK=bench/results/symm_check_${SLURM_JOB_ID}.log
command julia --project=bench bench/symm_check.jl 2>&1 | tee "$CHECK"
bash bench/symm_quick.sbatch
OUT=$(ls -d bench/results/quick/[0-9][0-9]_* | tail -1)
mv "$CHECK" "$OUT/check.log"

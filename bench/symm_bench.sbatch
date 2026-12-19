#!/bin/bash
#SBATCH -J symm_bench
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o bench/results/%x_%j.log
# Submit from the NextLA.jl directory:  sbatch bench/symm_bench.sbatch
module load julia/1.12.6
julia --project=bench -e 'using Pkg; Pkg.instantiate()'
julia --project=bench bench/symm_bench.jl

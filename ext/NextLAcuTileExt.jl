# cuTile.jl kernel backend: GEMM, SYRK, TRSM and the Cholesky leaf as tile
# kernels compiled to NVIDIA Tile IR.
#
# Loaded only when CUDA.jl and cuTile.jl both are. cuTile needs Julia 1.11, an
# NVIDIA driver for CUDA 13 (580 or newer) and compute capability 8.0 or newer;
# there is no Tile IR for other vendors, so every method here is typed on
# CuArray and the AMDGPU, oneAPI, Metal and CPU paths are untouched.
#
# The configuration type, NextLA.CuTileKernels, and the recursive Cholesky that
# drives these kernels live in src/, with no dependence on cuTile.
module NextLAcuTileExt

using NextLA
using NextLA: CuTileKernels
using CUDA
using cuTile
import cuTile as ct
using LinearAlgebra

include("cutile/common.jl")
include("cutile/gemm.jl")
include("cutile/syrk.jl")
include("cutile/blas3.jl")
include("cutile/leaf.jl")
include("cutile/trsm.jl")
include("cutile/potrf.jl")

end

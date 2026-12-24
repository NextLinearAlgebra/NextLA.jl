"""
    MixedPrecision

Mixed-precision matrix containers and the routines that work over them.
Not re-exported by NextLA; opt in with `using NextLA.MixedPrecision`.
"""
module MixedPrecision

using LinearAlgebra: LinearAlgebra, norm, tril!, triu!, copytri!, checksquare

using ..NextLA: syrk_recursive!, potrf_recursive!, lu_recursive!

using ..NextLA: _trxm_recursive!, GEMM_ADD!, GEMM_SUB!, _syrk_dispatch!, _gemm_dispatch!, _rec_split, PARALLEL_THRESHOLD
using ..NextLA.KernelAbstractions: get_backend, allocate

abstract type AbstractMixedPrec{T} <: AbstractMatrix{T} end

include("transposedmixedprec.jl")
include("blocks.jl")
include("fullmixedprec.jl")
include("symmmixedprec.jl")
include("trimixedprec.jl")
include("tiledtrimixedprec.jl")
include("adaptive.jl")
include("quantize.jl")

include("../blas/gemm/gemm_recursive_mxp.jl")
include("../blas/trsm/trxm_recursive_mxp.jl")
include("../lapack/lu/lu_recursive_mxp.jl")
include("../blas/syrk/syrk_recursive_mxp.jl")
include("../lapack/cholesky/potrf_recursive_mxp.jl")

export FullMixedPrec, SymmMixedPrec, TriMixedPrec, TiledTriMixedPrec
export reconstruct_matrix, adaptive_precisions
export quantize, dequantize
export gemm_recursive_mxp!, syrk_recursive_mxp!, potrf_recursive_mxp!, lu_recursive_mxp!, trxm_recursive_mxp!

end

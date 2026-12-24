module NextLAoneAPIExt

using NextLA: NextLA
using oneAPI: oneAPI, oneMKL
using LinearAlgebra: Transpose

include("oneapi/gemm.jl")

end

module NextLAAMDGPUExt

using NextLA: NextLA
using AMDGPU: AMDGPU

include("amdgpu/potrf.jl")
include("amdgpu/trsm.jl")
include("amdgpu/syrk.jl")
include("amdgpu/gemm.jl")

end

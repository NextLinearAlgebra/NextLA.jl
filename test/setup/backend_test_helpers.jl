# Source file of the method a call dispatches to, with "/" separators, for dispatch-path checks.
_method_file(f, args...) =
    replace(String(first(Base.functionloc(which(f, Tuple{typeof.(args)...})))), "\\" => "/")

function _expected_potrf_file(name::String)
    name == "CUDA" && return "ext/cuda/potrf.jl"
    name == "AMDGPU" && return "ext/amdgpu/potrf.jl"
    error("Unknown backend `$name`")
end

function _expected_syrk_file(name::String)
    name == "CUDA" && return "ext/cuda/syrk.jl"
    name == "AMDGPU" && return "ext/amdgpu/syrk.jl"
    error("Unknown backend `$name`")
end

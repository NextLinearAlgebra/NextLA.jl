module NextLA

using LinearAlgebra: LinearAlgebra, Adjoint, Transpose, UnitLowerTriangular, UpperTriangular, BlasFloat, BlasInt
using LinearAlgebra: PivotingStrategy, NoPivot, RowMaximum, RowNonZero, lu!, lupivottype
using KernelAbstractions: KernelAbstractions, get_backend
using KernelAbstractions: @kernel, @index, @groupsize, @localmem, @private, @synchronize, @uniform
using GPUArrays: AnyGPUArray

"""
    lamch(::Type{T}, cmach) where {T<:Number}

Machine parameters of the real type `T`, as LAPACK's `lamch` defines them.

# Arguments
- `T`: the type, tested for `Float32` and `Float64`
- `cmach`: which value to return
    - 'E': the unit roundoff, `eps(T) / 2`
    - 'S': the safe minimum, the smallest number whose inverse does not overflow
    - anything else, usually 'P': `eps(T)`, the unit roundoff times the base 2
"""
function lamch(::Type{T}, cmach) where{T<: Number}
    ep = eps(T) 
    one = oneunit(T)
    rnd = one

    if one == rnd
        ep *= 0.5
    end

    if cmach == 'E'
        return ep
    elseif cmach == 'S'
        sfmin = floatmin(T)
        small = one / floatmax(T)

        if small >= sfmin
            sfmin = small*(one + ep)
        end
        return sfmin
    else # assume cmach = 'P'
        # assume base of machine is 2
        return ep*2
    end
end

@inline _rec_split(n::Integer) = ispow2(n) ? n ÷ 2 : prevpow(2, n)

export trxm_recursive!
export potrf_recursive!, syrk_recursive!
export CompletePivoting, RowMaximum, RowNonZero, NoPivot, lupivottype, lu!, getrf2!, laswp
export GEMM_ADD!, GEMM_SUB!
export gemm_recursive!
export LeftLowerTRMM!, LeftUpperTRMM!, RightLowerTRMM!, RightUpperTRMM!
export LeftLowerTRSM!, LeftUpperTRSM!, RightLowerTRSM!, RightUpperTRSM!
export tile_lu_factor!
export NextLAMatrix
export potrf!, trsm!, trmm!, syrk!, gemm!, gemmEx!
export lu_recursive!
export parfb!

include("dense/core/NextLAMatrix.jl")
include("dense/lapack/lu/lu_pivot.jl")
include("dense/blas/trsm/trmm.jl")
include("dense/blas/trsm/trsm_kernels.jl")
include("dense/blas/trsm/trxm_recursive.jl")
include("dense/blas/gemm/matmul.jl")
include("dense/blas/syrk/syrk_recursive.jl")
include("dense/lapack/lu/lu_tiled.jl")
include("dense/blas/gemm/gemm_recursive.jl")
include("dense/lapack/lu/lu_recursive.jl")
include("dense/lapack/cholesky/potrf_recursive.jl")
include("dense/lapack/qr/qr.jl")

include("mxp/core/mxp.jl")

end

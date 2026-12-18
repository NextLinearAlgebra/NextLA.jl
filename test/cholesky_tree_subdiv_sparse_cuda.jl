using CUDA
import .RecursiveSparseCholesky: factor_tile!, solve_tile!, update_tile!,
                                update_diagonal!, factor_work!

CUDA.functional() || error("CUDA is unavailable in this allocation")
CUDA.allowscalar(false)
println("CUDA device: ", CUDA.name(CUDA.device()),
        " | Timings synchronize CUDA and exclude host/device transfers")

factor_tile!(A::StridedCuMatrix{Float64}) = CUDA.CUSOLVER.potrf!('L', A)
solve_tile!(B::StridedCuMatrix{Float64}, L::StridedCuMatrix{Float64}) =
    CUDA.CUBLAS.trsm!('R', 'L', 'T', 'N', 1.0, L, B)
update_tile!(C::StridedCuMatrix{Float64}, X::StridedCuMatrix{Float64},
             Y::StridedCuMatrix{Float64}) =
    CUDA.CUBLAS.gemm!('N', 'T', -1.0, X, Y, 1.0, C)
update_diagonal!(C::StridedCuMatrix{Float64}, X::StridedCuMatrix{Float64}) =
    CUDA.CUBLAS.syrk!('L', 'N', -1.0, X, 1.0, C)

function prepare_factor(A::SparseMatrixCSC{Float64})
    input = CuArray(Matrix(A))
    CUDA.synchronize()
    return input
end

function run_factor(A::CuMatrix{Float64}, plan, skip_empty)
    result = factor_work!(A, plan, skip_empty)
    CUDA.synchronize()
    return result
end

host_factor(L::LowerTriangular{Float64,<:CuMatrix}) = LowerTriangular(Array(parent(L)))

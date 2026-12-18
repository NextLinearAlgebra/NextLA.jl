using LinearAlgebra, SparseArrays, Test

include(joinpath(@__DIR__, "..", "src", "cholesky_tree_subdiv_sparse.jl"))
using .RecursiveSparseCholesky

function sparse_spd(n)
    A = spdiagm(0 => fill(4.0, n),
                1 => fill(-1.0, n-1),
               -1 => fill(-1.0, n-1))
    sparse(A)
end

@testset "Sparse recursive Cholesky skips empty tiles" begin
    A = sparse_spd(11)
    for tile_width in (1, 2, 3, 4, 8)
        plan = analyze_sparse_cholesky(A; tile_width)
        result = cholesky_recursive_sparse(A, plan)
        dense_result = cholesky_recursive_sparse(A, plan; skip_empty=false)
        reference = cholesky(Hermitian(Matrix(A), :L)).L

        @test Matrix(result.L) ≈ Matrix(reference) rtol=1e-12 atol=1e-12
        @test Matrix(dense_result.L) ≈ Matrix(reference) rtol=1e-12 atol=1e-12
        @test sum(values(result.kernels)) <= sum(values(dense_result.kernels))
    end

    narrow_plan = analyze_sparse_cholesky(A; tile_width=2)
    narrow = cholesky_recursive_sparse(A, narrow_plan)
    dense = cholesky_recursive_sparse(A, narrow_plan; skip_empty=false)
    @test sum(values(narrow.kernels)) < sum(values(dense.kernels))
end

@testset "Sparse Cholesky plans validate and reuse CSC structure" begin
    A = sparse_spd(7)
    plan = analyze_sparse_cholesky(A; tile_width=3)
    rescaled = 2A
    result = cholesky_recursive_sparse(rescaled, plan)
    reference = cholesky(Hermitian(Matrix(rescaled), :L)).L
    @test Matrix(result.L) ≈ Matrix(reference) rtol=1e-12 atol=1e-12

    changed_pattern = copy(A)
    changed_pattern[1, 3] = 0.25
    @test_throws ArgumentError cholesky_recursive_sparse(changed_pattern, plan)

    nonsymmetric = copy(A)
    nonsymmetric[1, 3] = 0.25
    @test_throws ArgumentError analyze_sparse_cholesky(nonsymmetric)
end

@testset "Symbolic plan retains tiles created by fill" begin
    A = sparse([4.0 -1.0 -1.0; -1.0 4.0 0.0; -1.0 0.0 4.0])
    plan = analyze_sparse_cholesky(A; tile_width=1)
    result = cholesky_recursive_sparse(A, plan)

    @test iszero(A[3, 2])
    @test plan.active[3, 2]
    @test !iszero(result.L[3, 2])
    @test Matrix(result.L) ≈ Matrix(cholesky(Hermitian(Matrix(A), :L)).L)
end

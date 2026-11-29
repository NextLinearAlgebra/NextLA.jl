# GEMM_COMPUTE_TYPES and default_compute_type (src/dense/blas/gemm/gemm_types.jl).

cpu_wanted() && @testset "GEMM compute types" begin
    @test NextLA.GEMM_COMPUTE_TYPES == (Float16, Float32, Float64, ComplexF32, ComplexF64, Int32)
    @test NextLA.default_compute_type(Float16(1), Float16[1 2; 3 4], Float16[1 0; 0 1], Float16(0), Float16[0 0; 0 0]) == Float16
end

# Same-type storage computes in its own type, whatever the scalars.
cpu_wanted() && @testset "default compute type of $T storage" for T in test_types((TEST_TYPES..., Float16))
    A = zeros(T, 2, 2)
    @test NextLA.default_compute_type(1.0, A, A, 0.0, A) === T
end

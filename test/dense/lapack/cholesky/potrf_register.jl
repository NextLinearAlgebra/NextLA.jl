# chol_kernel_register! (src/dense/lapack/cholesky/potrf_register.jl), launched alone on one block; GPU only.

test_params(n = "order of A (at most 64)")   # the number options it takes (--params)

_cholr_spd(T, n) = (R = rand(T, n, n) .- T(0.5); S = R * R' + T(n) * I; (S + S') / 2)

for (backend_name, ArrayType, synchronize) in available_gpu_backends()
    # Factor within dpot01's ratio; the strict upper triangle unchanged.
    @testset "CHOL_KERNEL_REGISTER [$backend_name], $T, n=$n" for T in backend_types(ArrayType, (Float16, Float32, Float64)), n in test_values(:n, (1, 16, 33, 48, 64);
            valid = n -> n <= NextLA.CHOL_BLOCK || "the register kernel takes one block of at most $(NextLA.CHOL_BLOCK)")
        A0 = _cholr_spd(T, n)
        Ad = ArrayType(copy(A0))
        NextLA.chol_kernel_register!(KernelAbstractions.get_backend(Ad), NextLA.CHOL_REG_THREADS)(
            Ad, Val(n); ndrange=NextLA.CHOL_REG_THREADS)
        synchronize(Ad)
        @test chol_ratio(Ad, 'L', A0; eps=eps(T)) <= LAPACK_TEST_THRESHOLD
        @test triu(Array(Ad), 1) == triu(A0, 1)
    end
end

# trxm_recursive! on complex matrices (src/dense/blas/trsm/trxm_recursive.jl), past the solve's base case.

# Complex n = 300: recursion and offset views.
@testset "complex: recursion and views" begin
    for (name, AT, sync) in blas_backends()
        @testset "[$name] $T func=$func side=$side uplo=$uplo trans=$trans view=$useview" for
                T        in backend_types(AT, (ComplexF32, ComplexF64)),
                func     in ('S', 'M'),
                side     in test_flags(:side, ('L', 'R')),
                uplo     in test_flags(:uplo, ('L', 'U')),
                trans    in test_flags(:trans, ('N', 'T', 'C')),
                useview  in (false, true)

            n, m = 300, 5
            L = rand(T, n, n) ./ n
            A = (uplo == 'L' ? Matrix(LowerTriangular(L)) : Matrix(UpperTriangular(L))) +
                Diagonal(fill(T(2), n))
            B = side == 'L' ? rand(T, n, m) : rand(T, m, n)
            alpha = T(1.5 - 0.5im)

            if useview
                Abig = AT(zeros(T, n + 3, n + 2))
                Bbig = AT(zeros(T, size(B, 1) + 2, size(B, 2) + 2))
                Ag = view(Abig, 3:n+2, 2:n+1)
                Bg = view(Bbig, 2:size(B, 1)+1, 2:size(B, 2)+1)
                copyto!(Ag, AT(A)); copyto!(Bg, AT(B))
            else
                Ag, Bg = AT(A), AT(B)
            end
            trxm_recursive!(side, uplo, trans, 'N', alpha, func, Ag, Bg)
            sync(Bg)
            @test trxm_residual_ratio(Bg, func, side, uplo, trans, 'N', alpha, A, B) <= LAPACK_TEST_THRESHOLD
        end
    end
end


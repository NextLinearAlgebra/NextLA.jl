# unified_rectrxm! on complex matrices (src/dense/blas/trsm/rectrxm.jl), past the solve's base case.

# Complex n = 300: recursion, offset views and, on a GPU, the portable method forced with invoke.
@testset "complex: recursion, views and the portable path" begin
    GEN = Tuple{Char,Char,Char,Char,Number,Char,AbstractMatrix,AbstractMatrix}
    targets = [("CPU", Array, _ -> nothing, (false,));
               [(nm, AT, sy, (false, true)) for (nm, AT, sy) in available_gpu_backends()]]
    for (name, AT, sync, portables) in targets
        @testset "[$name] portable=$portable $T $fn side=$side uplo=$uplo trans=$trans view=$useview" for
                portable in portables,
                T        in backend_types(AT, (ComplexF32, ComplexF64)),
                fn       in (trsm!, trmm!),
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
            if portable
                invoke(unified_rectrxm!, GEN, side, uplo, trans, 'N', alpha,
                       fn === trsm! ? 'S' : 'M', Ag, Bg)
            else
                fn(side, uplo, trans, 'N', alpha, Ag, Bg)
            end
            sync(Bg)
            @test trxm_residual_ratio(Bg, fn === trsm! ? 'S' : 'M', side, uplo, trans, 'N', alpha, A, B) <= LAPACK_TEST_THRESHOLD
        end
    end
end


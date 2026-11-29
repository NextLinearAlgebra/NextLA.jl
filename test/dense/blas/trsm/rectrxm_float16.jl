# unified_rectrxm! on Float16 (src/dense/blas/trsm/rectrxm.jl): base case widened to Float32, views.

test_params(n = "order of the triangle A")   # the number options it takes (--params)

@testset "unified_rectrxm! Float16 base case" begin
    GEN = Tuple{Char,Char,Char,Char,Number,Char,AbstractMatrix,AbstractMatrix}
    # A Float16 base case equals the Float32 solve rounded once at the end, on every backend.
    @testset "Float16 accumulates wider than it stores [$name]" for (name, AT, sync) in available_backends()
        for n in test_values(:n, (16, 64, 128)), (side, uplo, func) in
                test_flags((:side, :uplo, nothing), (('L', 'L', 'S'), ('L', 'U', 'S'), ('R', 'L', 'M')))
            A0 = Matrix(LowerTriangular(rand(Float64, n, n) .+ 1.0))
            uplo == 'U' && (A0 = Matrix(UpperTriangular(rand(Float64, n, n) .+ 1.0)))
            B0 = rand(Float64, n, n)
            A16, B16 = Float16.(A0), Float16.(B0)

            gotd = AT(copy(B16))
            unified_rectrxm!(side, uplo, 'N', 'N', Float16(1), func, AT(copy(A16)), gotd)

            # The same in Float32 on the portable path, rounded once; equal where the call is one base case.
            want32d = AT(Float32.(B16))
            invoke(unified_rectrxm!, GEN, side, uplo, 'N', 'N', Float32(1), func, AT(Float32.(A16)), want32d)
            sync(gotd); sync(want32d)
            got, want32 = Array(gotd), Array(want32d)
            if n <= (func == 'S' ? 256 : 16)
                @test got == Float16.(want32)
            end

            # It is closer to the exact solve of the rounded inputs than accumulating in Float16.
            exact = func == 'S' ?
                (side == 'L' ? Float64.(A16) \ Float64.(B16) :
                               Float64.(B16) / Float64.(A16)) :
                (side == 'L' ? Float64.(A16) * Float64.(B16) :
                               Float64.(B16) * Float64.(A16))
            @test norm(Float64.(got) - exact) / norm(exact) < 1e-3
        end
    end

end

# Transposed Float16 operands and views, both sides of both thresholds, against the Float64 answer.
@testset "Float16 with transposes and views" begin
    targets = [("CPU", Array, _ -> nothing); available_gpu_backends()]
    for (name, AT, sync) in targets
        @testset "[$name] $fn n=$n side=$side uplo=$uplo trans=$trans view=$useview" for
                fn      in (trsm!, trmm!),
                n       in test_values(:n, (17, 300)),
                side    in test_flags(:side, ('L', 'R')),
                uplo    in test_flags(:uplo, ('L', 'U')),
                trans   in test_flags(:trans, ('N', 'T', 'C')),
                useview in (false, true)

            m = 5
            L = rand(n, n) ./ n
            A = Float16.((uplo == 'L' ? Matrix(LowerTriangular(L)) : Matrix(UpperTriangular(L))) +
                         Diagonal(fill(2.0, n)))
            B = Float16.(side == 'L' ? rand(n, m) .+ 1 : rand(m, n) .+ 1)

            ref = Float64.(B)
            blas = fn === trsm! ? LinearAlgebra.BLAS.trsm! : LinearAlgebra.BLAS.trmm!
            blas(side, uplo, trans, 'N', 1.0, Float64.(A), ref)

            if useview
                # offset blocks of larger arrays, so neither operand is a whole array
                Abig = AT(zeros(Float16, n + 3, n + 2))
                Bbig = AT(zeros(Float16, size(B, 1) + 2, size(B, 2) + 2))
                Ag = view(Abig, 3:n+2, 2:n+1)
                Bg = view(Bbig, 2:size(B, 1)+1, 2:size(B, 2)+1)
                copyto!(Ag, AT(A)); copyto!(Bg, AT(B))
            else
                Ag, Bg = AT(A), AT(B)
            end
            fn(side, uplo, trans, 'N', Float16(1), Ag, Bg)
            sync(Bg)
            @test norm(Float64.(Array(Bg)) - ref) / norm(ref) < 1e-2
        end
    end
end


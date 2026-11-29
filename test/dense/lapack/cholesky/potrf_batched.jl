# potrf_batched! (src/dense/lapack/cholesky/potrf_batched.jl): LAPACK loop on the CPU, batched solver on a GPU.

test_params(n = "order of A")   # the number options it takes (--params)

_potrfb_spd(T, n) = (R = rand(T, n, n) .- T(0.5); S = R * R' + T(n) * I; (S + S') / 2)

for (name, AT, sync) in backends
    @testset "POTRF_BATCHED [$name]" begin
        @testset "dispatches to its own backend" begin
            @test occursin(_expected_potrf_batched_file(name), _method_file(NextLA.potrf_batched!, 'U', AT(rand(Float32, 4, 4, 2))))
        end

        if name == "Metal"
            @testset "refused on Metal" begin
                @test_throws ArgumentError NextLA.potrf_batched!('U', AT(rand(Float32, 4, 4, 2)))
            end
            continue
        end

        # Each matrix within dpot01's ratio, status 0 (cuSOLVER's 'U' uses the lower triangle as workspace).
        @testset "$T, uplo=$uplo, n=$n" for T in backend_types(AT, TEST_TYPES), uplo in test_flags(:uplo, ('L', 'U')), n in test_values(:n, (1, 9, 33))
            A0 = cat((_potrfb_spd(T, n) for _ in 1:3)...; dims=3)
            Ad = AT(copy(A0))
            result = NextLA.potrf_batched!(uplo, Ad)
            sync(Ad)
            result isa Tuple && @test Array(result[2]) == zeros(Int32, 3)
            A = Array(Ad)
            for b in 1:3
                @test chol_ratio(A[:, :, b], uplo, A0[:, :, b]; eps=eps(real(T))) <= LAPACK_TEST_THRESHOLD
                (uplo == 'L' || name == "CPU") && @test other_triangle(uplo, A[:, :, b]) == other_triangle(uplo, A0[:, :, b])
            end
        end

        # The status of each matrix: 0, or the order of its failing minor.
        @testset "matrices that are not positive definite" begin
            T = supports_float64(AT) ? Float64 : Float32
            F = cat(Matrix{T}(2I, 8, 8), Matrix{T}(2I, 8, 8), Matrix{T}(2I, 8, 8); dims=3)
            F[5, 5, 2] = -1
            F[1, 1, 3] = -1
            result = NextLA.potrf_batched!('L', AT(F))
            result isa Tuple && @test Array(result[2]) == Int32[0, 5, 1]
        end

        @testset "Float16 is refused" begin
            @test_throws MethodError NextLA.potrf_batched!('L', AT(cat(Float16.(_potrfb_spd(Float32, 4)), Float16.(_potrfb_spd(Float32, 4)); dims=3)))
        end

        @testset "argument errors" begin
            T = supports_float64(AT) ? Float64 : Float32
            @test_throws DimensionMismatch NextLA.potrf_batched!('L', AT(rand(T, 4, 5, 2)))
            @test_throws ArgumentError NextLA.potrf_batched!('X', AT(cat(_potrfb_spd(T, 4), _potrfb_spd(T, 4); dims=3)))
        end

        name == "CUDA" && @testset "an empty vector batch" begin
            E = typeof(AT(zeros(Float32, 2, 2)))[]
            F, info = NextLA.potrf_batched!('L', E)
            @test F === E && isempty(info)
        end

        # A vector batch whose members differ in size: each member factored with its own size (B30).
        name == "CUDA" && @testset "members of different sizes" begin
            As = [_potrfb_spd(Float32, 4), _potrfb_spd(Float32, 7)]
            Av = [AT(A) for A in As]
            @test NextLA.potrf_batched!('L', Av)[2] == Cint[0, 0]
            for i in 1:2
                @test chol_ratio(Av[i], 'L', As[i]; eps=eps(Float32)) <= LAPACK_TEST_THRESHOLD
            end
        end

        # CUDA also takes a vector of matrices, views of a larger array included.
        name == "CUDA" && @testset "a vector of matrices and of views" begin
            T = supports_float64(AT) ? Float64 : Float32
            As = [_potrfb_spd(T, 6), _potrfb_spd(T, 6)]
            Av = [AT(A) for A in As]
            @test Array(NextLA.potrf_batched!('L', Av)[2]) == Int32[0, 0]
            W = AT(zeros(T, 8, 16))
            W[1:6, 1:6] .= AT(As[1]); W[1:6, 9:14] .= AT(As[2])
            NextLA.potrf_batched!('L', [view(W, 1:6, 1:6), view(W, 1:6, 9:14)])
            for (i, c) in ((1, 1:6), (2, 9:14))
                @test chol_ratio(Av[i], 'L', As[i]; eps=eps(T)) <= LAPACK_TEST_THRESHOLD
                @test chol_ratio(Array(W)[1:6, c], 'L', As[i]; eps=eps(T)) <= LAPACK_TEST_THRESHOLD
            end
        end
    end
end

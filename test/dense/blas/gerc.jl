# gerc! (src/dense/blas/gerc.jl): A = A + α x yᴴ for Float16 and the four types, checked per element.

test_params(m = "rows of A", n = "columns of A")   # the number options it takes (--params)

# Per-element error bound of A + α x yᴴ against a BigFloat reference.
_gerc_bound(::Type{T}) where {T} = (T <: Complex ? 8 : 4) * eps(real(T)) / 2

function _gerc_ok(A_computed, A0, α, x0, y0)
    exact = big.(A0) .+ big(α) .* big.(x0) .* big.(y0)'   # y' conjugates
    scale = abs.(big.(A0)) .+ abs(big(α)) .* abs.(big.(x0)) .* abs.(big.(y0))'
    return all(abs.(big.(A_computed) .- exact) .<= _gerc_bound(eltype(A0)) .* scale)
end

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "GERC [$backend_name]" begin
        # Mixed signs, so cancellation in A + α x yᴴ is part of what is checked.
        @testset "$T, m=$m, n=$n" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)),
                (m, n) in test_cases((:m, :n), ((0, 0), (0, 3), (3, 0), (1, 1), (2, 3), (5, 4), (10, 8), (50, 40)))
            α = T <: Complex ? T(-0.7, 0.3) : T(-0.7)
            x0, y0, A0 = rand(T, m) .- T(0.5), rand(T, n) .- T(0.5), rand(T, m, n) .- T(0.5)
            A = ArrayType(copy(A0))
            NextLA.gerc!(α, ArrayType(x0), ArrayType(y0), A)
            synchronize(A)
            if m == 0 || n == 0
                @test Array(A) == A0
            else
                @test _gerc_ok(Array(A), A0, α, x0, y0)
            end
        end

        # α = 0 leaves A untouched (and returns it), so NaN or Inf in x does not reach it.
        @testset "α = 0 leaves A unchanged even with NaN and Inf in x, $T" for T in backend_types(ArrayType, (Float16, TEST_TYPES...))
            A0 = rand(T, 3, 3)
            A = ArrayType(copy(A0))
            @test NextLA.gerc!(zero(T), ArrayType(T[NaN, Inf, 1]), ArrayType(rand(T, 3)), A) === A
            synchronize(A)
            @test Array(A) == A0
        end

        # Strided views of x, y and A, as larf! passes; the rest of the matrix is unchanged.
        @testset "views, $T" for T in backend_types(ArrayType, (Float16, TEST_TYPES...))
            M0, xs, ys = rand(T, 8, 6) .- T(0.5), rand(T, 10) .- T(0.5), rand(T, 6) .- T(0.5)
            M = ArrayType(copy(M0))
            α = T(0.5)
            NextLA.gerc!(α, view(ArrayType(xs), 1:2:7), view(ArrayType(ys), 2:4), view(M, 2:2:8, 3:5))
            synchronize(M)
            Mh = Array(M)
            @test _gerc_ok(Mh[2:2:8, 3:5], M0[2:2:8, 3:5], α, xs[1:2:7], ys[2:4])
            @test Mh[1:2:7, :] == M0[1:2:7, :] && Mh[:, [1, 2, 6]] == M0[:, [1, 2, 6]]
        end

        @testset "mismatched lengths throw ArgumentError" begin
            A = ArrayType(zeros(ComplexF32, 2, 2))
            @test_throws ArgumentError NextLA.gerc!(1.0f0 + 0im, ArrayType(ComplexF32[1]), ArrayType(ComplexF32[1, 2]), A)
            @test_throws ArgumentError NextLA.gerc!(1.0f0 + 0im, ArrayType(ComplexF32[1, 2]), ArrayType(ComplexF32[1]), A)
        end

        # α must have the element type of A.
        @testset "α of another type throws MethodError" begin
            @test_throws MethodError NextLA.gerc!(1.0f0, ArrayType(rand(ComplexF32, 2)), ArrayType(rand(ComplexF32, 2)),
                                                  ArrayType(rand(ComplexF32, 2, 2)))
        end
    end
end

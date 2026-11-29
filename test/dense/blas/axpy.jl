# axpy! (src/dense/blas/axpy.jl): y = y + a x, checked per element, Float16 included (B14, unchecked lengths, untested).

test_params(n = "length of x and y")   # the number options it takes (--params)

# Per-element error bound of y + a x against a BigFloat reference.
_axpy_bound(::Type{T}) where {T} = (T <: Complex ? 4 : 2) * eps(real(T)) / 2

function _axpy_ok(y_computed, y0, α, x0)
    exact = big.(y0) .+ big(α) .* big.(x0)
    scale = abs.(big.(y0)) .+ abs(big(α)) .* abs.(big.(x0))
    return all(abs.(big.(y_computed) .- exact) .<= _axpy_bound(eltype(y0)) .* scale)
end

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "AXPY [$backend_name]" begin
        # Mixed signs, so cancellation in y + a x is part of what is checked.
        @testset "$T, n=$n, α=$α" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)), n in test_values(:n, (0, 1, 10, 100, 1023)),
                α in (zero(T), one(T), T(0.7), T <: Complex ? T(-0.7 + 0.3im) : T(-0.7))
            x0, y0 = rand(T, n) .- T(0.5), rand(T, n) .- T(0.5)
            y = ArrayType(copy(y0))
            NextLA.axpy!(α, ArrayType(x0), y)
            synchronize(y)
            if n == 0 || iszero(α)
                @test Array(y) == y0
            else
                @test _axpy_ok(Array(y), y0, α, x0)
            end
        end

        # a = 0 does not read x, so NaN or Inf there does not reach y; every path returns y, empty vectors included.
        @testset "a = 0 leaves y unchanged even with NaN and Inf in x, $T" for T in backend_types(ArrayType, (Float16, TEST_TYPES...))
            y0 = rand(T, 4)
            y = ArrayType(copy(y0))
            @test NextLA.axpy!(zero(T), ArrayType(T[NaN, Inf, -Inf, 1]), y) === y   # y is returned on every path
            synchronize(y)
            @test Array(y) == y0
            e = ArrayType(T[])
            @test NextLA.axpy!(one(T), ArrayType(T[]), e) === e
        end

        @testset "NaN and Inf in x reach y, $T" for T in backend_types(ArrayType, (Float16, TEST_TYPES...))
            y = ArrayType(T[1, 1, 1])
            NextLA.axpy!(one(T), ArrayType(T[NaN, Inf, 1]), y)
            synchronize(y)
            yh = Array(y)
            @test isnan(yh[1]) && isinf(yh[2]) && yh[3] == 2
        end

        @testset "strided views of one vector, $T" for T in backend_types(ArrayType, (Float16, TEST_TYPES...))
            v0, α = rand(T, 20) .- T(0.5), T(0.7)
            v = ArrayType(copy(v0))
            NextLA.axpy!(α, view(v, 1:2:19), view(v, 2:2:20))
            synchronize(v)
            vh = Array(v)
            @test vh[1:2:19] == v0[1:2:19]
            @test _axpy_ok(vh[2:2:20], v0[2:2:20], α, v0[1:2:19])
        end

        @testset "x and y the same vector, $T" for T in backend_types(ArrayType, (Float16, TEST_TYPES...))
            z0, α = rand(T, 16) .- T(0.5), T(0.7)
            z = ArrayType(copy(z0))
            NextLA.axpy!(α, z, z)
            synchronize(z)
            @test _axpy_ok(Array(z), z0, α, z0)
        end

        # a must have the element type of x and y.
        @testset "a of another type throws MethodError" begin
            @test_throws MethodError NextLA.axpy!(2, ArrayType(rand(Float32, 3)), ArrayType(rand(Float32, 3)))
            @test_throws MethodError NextLA.axpy!(2.0, ArrayType(rand(Float32, 3)), ArrayType(rand(Float32, 3)))
            @test_throws MethodError NextLA.axpy!(Float16(2), ArrayType(rand(Float32, 3)), ArrayType(rand(Float32, 3)))
        end
    end
end

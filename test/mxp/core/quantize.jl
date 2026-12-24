# quantize and dequantize (src/mxp/core/quantize.jl). Helpers: test/setup/mxp.jl.

cpu_wanted() && @testset "quantize and dequantize [CPU]" begin
    @testset "$S to $T" for S in test_types((Float16, Float32, Float64)), T in test_types((Float16, Float32))
        A = mxp_rand(S, 32, 32) .* S(1000)
        A0 = copy(A)
        q, s = quantize(A, T)
        @test eltype(q) === T && s === 1f0
        back = dequantize(q, s, S)
        @test mxp_storage_ok(back, A, fill(T, size(A)))
        fill!(q, 0)   # the result is a new array: writing to it leaves A as it was
        @test A == A0
    end

    @testset "a Float64 target keeps Float64 input" begin
        A = mxp_rand(Float64, 4, 4)
        q, s = quantize(A, Float64)
        @test q == A && q !== A && s === 1f0
    end

    @testset "the default type is Float16" begin
        @test eltype(first(quantize(rand(Float32, 4, 4)))) === Float16
    end

    # Values past floatmax(T), mixed signs, are stored with the smallest Float32 scale that fits and come back within u(T).
    @testset "values past floatmax(T) come back scaled, $S to $T" for (S, T, c) in
            ((Float32, Float16, 1e7), (Float64, Float16, 1e7), (Float64, Float32, 1e39))
        A = mxp_rand(S, 32, 32) .* S(c)
        q, s = quantize(A, T)
        @test eltype(q) === T && s > 1 && all(isfinite, q)
        @test Float64(prevfloat(s)) * floatmax(T) < maximum(abs, Float64.(A))   # the next smaller scale would not fit
        @test mxp_storage_ok(dequantize(q, s, S), A, fill(T, size(A)))
    end

    # A scaled block with tiny, zero and middle values: a tiny value is subnormal in T after the division, so its error is up to s·η(T).
    @testset "a scaled block with tiny, zero and middle values, $S" for S in test_types((Float64,))
        A = mxp_rand(S, 8, 8) .* S(1e7)
        A[1, 1] = S(1e-3); A[2, 2] = 0; A[3, 3] = S(-2e-2)
        q, s = quantize(A, Float16)
        @test s > 1
        D = dequantize(q, s, S)
        @test D[2, 2] == 0
        @test all(abs.(Float64.(D) .- Float64.(A)) .<= mxp_u(Float16) .* abs.(Float64.(A)) .+ Float64(s) * mxp_eta(Float16))
    end

    # Scaling starts just past floatmax(Float16) = 65504.
    @testset "the scaling threshold of Float16, $x" for x in (65504.0, 65520.0)
        q, s = quantize(fill(x, 2, 2), Float16)
        @test (s == 1) == (x <= 65504)
        @test all(isfinite, q) && maximum(abs, q) <= floatmax(Float16)
        @test mxp_storage_ok(dequantize(q, s, Float64), fill(x, 2, 2), fill(Float16, 2, 2))
    end

    # B9: a block of tiny values is not scaled up (s = 1, as documented), so Float16 loses its digits.
    @testset "a tiny block keeps scale 1 (B9)" begin
        @test quantize(fill(3e-6, 2, 2), Float16)[2] === 1f0
    end

    @testset "a zero matrix and an empty matrix" begin
        z, sz = quantize(zeros(Float32, 4, 4))
        @test sz == 1f0 && all(iszero, z)
        qe, se = quantize(zeros(Float64, 0, 3), Float16)
        @test size(qe) == (0, 3) && eltype(qe) === Float16
        @test se === 1f0
    end

    @testset "a non-finite matrix, or one past what the scale can carry, throws" begin
        @test_throws ArgumentError quantize([1.0 NaN])
        @test_throws ArgumentError quantize([1.0 Inf])
        @test_throws ArgumentError quantize([1.0 -Inf])
        @test_throws ArgumentError quantize(Float32[1 NaN])
        @test_throws ArgumentError quantize(Float16[1 Inf])
        @test_throws ArgumentError quantize(fill(1.0e300, 2, 2), Float16)
    end

    # A view and a transpose as input (trxm_recursive_mxp! quantizes views of B).
    @testset "a view and a transpose as input, $S" for S in test_types((Float64,))
        A = mxp_rand(S, 8, 8) .* S(1e6)
        q, s = quantize(view(A, 2:5, 3:7))
        @test size(q) == (4, 5) && s > 1
        @test mxp_storage_ok(dequantize(q, s, S), A[2:5, 3:7], fill(Float16, 4, 5))
        q, s = quantize(transpose(A))
        @test mxp_storage_ok(dequantize(q, s, S), Matrix(transpose(A)), fill(Float16, 8, 8))
    end

    @testset "dequantize into a type that cannot hold the values gives Inf" begin
        q, s = quantize(fill(1e5, 2, 2))
        @test all(==(Inf), dequantize(q, s, Float16))
    end

    @testset "dequantize converts before multiplying" begin
        q3 = reshape(Float16[3], 1, 1)
        @test dequantize(q3, 1.1f0, Float64)[1] == 3.0 * Float64(1.1f0)
        @test (@inferred dequantize(q3, 1.1f0, Float64)) isa Matrix{Float64}
    end

    @testset "complex input is refused" begin
        @test_throws MethodError quantize(rand(ComplexF32, 2, 2))
        @test_throws MethodError quantize(rand(ComplexF64, 2, 2), Float32)
        @test_throws MethodError dequantize(Float16[1 2], 1f0, ComplexF64)
    end
end

# On each GPU backend: the result stays on the device and has the CPU's bits.
@testset "quantize and dequantize [$name]" for (name, AT, _) in filter(b -> b[1] != "CPU", MXP_BACKENDS)
    n = 13

    @testset "quantize and dequantize stay on the device, $S to $T" for S in backend_types(AT, (Float16, Float32, Float64)),
            T in test_types((Float16, Float32))
        A = mxp_rand(S, n, n)
        q, s = quantize(AT(A), T)
        @test q isa AT && eltype(q) === T
        qc, sc = quantize(A, T)
        @test s === sc && Array(q) == qc   # the same bits as the CPU
        back = dequantize(q, s, S)
        @test back isa AT
        @test mxp_storage_ok(Array(back), A, fill(T, n, n))
    end

    @testset "values past floatmax(T) come back scaled on the device, $S to $T" for (S, T, c) in
            filter(x -> x[1] in backend_types(AT, (x[1],)), ((Float32, Float16, 1e7), (Float64, Float16, 1e7), (Float64, Float32, 1e39)))
        A = mxp_rand(S, n, n) .* S(c)
        q, s = quantize(AT(A), T)
        @test q isa AT && eltype(q) === T && s > 1
        qc, sc = quantize(A, T)
        @test s === sc && Array(q) == qc
        @test mxp_storage_ok(Array(dequantize(q, s, S)), A, fill(T, n, n))
    end

    @testset "a view of a device matrix, $S" for S in backend_types(AT, (Float32,))
        A = mxp_rand(S, n, n) .* S(1e6)
        q, s = quantize(view(AT(A), 2:6, 3:9))
        @test q isa AT && s > 1
        @test mxp_storage_ok(Array(dequantize(q, s, S)), A[2:6, 3:9], fill(Float16, 5, 7))
    end

    @testset "NaN and Inf throw, and a zero and an empty matrix, $S" for S in backend_types(AT, (Float32,))
        @test_throws ArgumentError quantize(AT(S[1 NaN]))
        @test_throws ArgumentError quantize(AT(S[1 Inf]))
        @test_throws ArgumentError quantize(AT(S[1 -Inf]))
        z, sz = quantize(AT(zeros(S, 4, 4)))
        @test z isa AT && sz === 1f0 && all(iszero, Array(z))
        qe, se = quantize(AT(zeros(S, 0, 3)))
        @test qe isa AT && size(qe) == (0, 3) && se === 1f0
    end

    # A scaled block with tiny, zero and middle values on the device: the same bits as the CPU, within u(T)|a| + s·η(T).
    @testset "a scaled block with tiny, zero and middle values on the device, $S" for S in backend_types(AT, (Float32,))
        A = mxp_rand(S, 8, 8) .* S(1e7)
        A[1, 1] = S(1e-3); A[2, 2] = 0; A[3, 3] = S(-2e-2)
        q, s = quantize(AT(A), Float16)
        qc, sc = quantize(A, Float16)
        @test s === sc > 1 && Array(q) == qc
        D = Array(dequantize(q, s, S))
        @test D[2, 2] == 0
        @test all(abs.(Float64.(D) .- Float64.(A)) .<= mxp_u(Float16) .* abs.(Float64.(A)) .+ Float64(s) * mxp_eta(Float16))
    end

    @testset "the scaling threshold of Float16 on the device, $x" for x in (65504f0, 65520f0)
        q, s = quantize(AT(fill(x, 2, 2)), Float16)
        qc, sc = quantize(fill(x, 2, 2), Float16)
        @test (s == 1) == (x <= 65504)
        @test Array(q) == qc && s === sc
    end

    @testset "the result is a new device array" begin
        A = mxp_rand(Float32, n, n)
        Ad = AT(A)
        q, _ = quantize(Ad, Float32)
        fill!(q, 0)
        @test Array(Ad) == A
    end

    # A transpose of a device matrix works; an array wrapped twice falls back to scalar indexing, which GPUs refuse.
    @testset "wrapped device matrices" begin
        A = mxp_rand(Float32, n, n) .* 1f5
        q, s = quantize(transpose(AT(A)))
        @test q isa AT && Array(q) == first(quantize(Matrix(transpose(A))))
        @test_throws ErrorException quantize(view(transpose(AT(A)), 2:6, :))
        @test_throws ErrorException quantize(transpose(view(AT(A), 2:6, :)))
    end

    @testset "complex input is refused on the device" begin
        @test_throws MethodError quantize(AT(rand(ComplexF32, 2, 2)))
    end
end

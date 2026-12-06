# precision_gemm_grouped!, prepared grouped GEMM (src/dense/blas/gemm/gemm_grouped.jl); B19 untested.

using Test

# Small fixed tasks: the CPU loop and its prepared replay; on CUDA two groups, Float16 storage and a misaligned operand.
@testset "grouped GEMM" begin
    @test NextLA.supports_grouped_gemm(KernelAbstractions.CPU())
    A_cpu = Float32[1 2; 3 4]
    B_cpu = Float32[2 0 1; 1 3 4]
    C_cpu = fill(0.5f0, 2, 3)
    cpu_task = NextLA.GroupedGemmTask(
        'N', 'N', 2.0f0, A_cpu, B_cpu, 0.5f0, C_cpu)
    cpu_expected = 2f0 .* (A_cpu * B_cpu) .+ 0.5f0 .* fill(0.5f0, 2, 3)
    NextLA.precision_gemm_grouped!([cpu_task], NextLA.GEMMCompute{Float32}())
    @test C_cpu ≈ cpu_expected

    prepared_cpu = NextLA.prepare_precision_gemm_grouped(
        [cpu_task], NextLA.GEMMCompute{Float32}())
    @test prepared_cpu isa NextLA.CPUPreparedGroupedGemm
    fill!(C_cpu, 1f0)
    NextLA.precision_gemm_grouped_prepared!(prepared_cpu, 3f0, -0.25f0)
    @test C_cpu ≈ 3f0 .* (A_cpu * B_cpu) .- 0.25f0
    NextLA.destroy_prepared_grouped_gemm!(prepared_cpu)

    for (name, AT, sync) in backends
        name == "CUDA" || continue
        A1 = _to_backend(AT, Float32[1 2; 3 4])
        B1 = _to_backend(AT, Float32[2 0 1; 1 3 4])
        C1 = _to_backend(AT, fill(0.5f0, 2, 3))
        C3 = _to_backend(AT, fill(0.25f0, 2, 3))
        A2 = _to_backend(AT, Float32[1 2 3])
        B2 = _to_backend(AT, reshape(Float32[2, 4, 1], 3, 1))
        C2 = _to_backend(AT, reshape(Float32[3], 1, 1))
        expected1 = 2f0 .* (Float32[1 2; 3 4] * Float32[2 0 1; 1 3 4]) .+ 0.5f0 .* fill(0.5f0, 2, 3)
        expected3 = Float32[1 2; 3 4] * Float32[2 0 1; 1 3 4]
        expected2 = 3f0 .* (Float32[1 2 3] * Float32[2; 4; 1]) .+ 0.25f0 .* reshape(Float32[3], 1, 1)
        tasks = [
            NextLA.GroupedGemmTask('N', 'N', 2f0, A1, B1, 0.5f0, C1),
            NextLA.GroupedGemmTask('N', 'N', 3f0, A2, B2, 0.25f0, C2),
            # Same shape as the first task, other alpha/beta: a second cuBLAS group.
            NextLA.GroupedGemmTask('N', 'N', 1f0, A1, B1, 0f0, C3),
        ]
        NextLA.precision_gemm_grouped!(tasks, NextLA.GEMMCompute{Float32}())
        sync(C1)
        @test Array(C1) ≈ expected1
        @test Array(C2) ≈ expected2
        @test Array(C3) ≈ expected3

        Ah = _to_backend(AT, Float16[1 2; 3 4])
        Bh = _to_backend(AT, Float16[2 0 1; 1 3 4])
        Ch = _to_backend(AT, fill(Float16(0.5), 2, 3))
        mixed = [NextLA.GroupedGemmTask('N', 'N', 2f0, Ah, Bh, 0.5f0, Ch)]
        NextLA.precision_gemm_grouped!(mixed, NextLA.GEMMCompute{Float32}())
        sync(Ch)
        @test Float32.(Array(Ch)) ≈ 2f0 .* (Float32.(Float16[1 2; 3 4]) *
                                             Float32.(Float16[2 0 1; 1 3 4])) .+ 0.25f0

        # An operand offset by one Float32 element goes through ordinary GEMMEx, not grouped cuBLAS.
        Astore = _to_backend(AT, Float32[0 0; 1 2; 3 4])
        Aunsafe = view(Astore, 2:3, :)
        Cunsafe = _to_backend(AT, zeros(Float32, 2, 3))
        unsafe = [NextLA.GroupedGemmTask('N', 'N', 1f0, Aunsafe, B1, 0f0, Cunsafe)]
        NextLA.precision_gemm_grouped!(unsafe, NextLA.GEMMCompute{Float32}())
        sync(Cunsafe)
        @test Array(Cunsafe) ≈ Float32[1 2; 3 4] * Float32[2 0 1; 1 3 4]
        prepared_unsafe = NextLA.prepare_precision_gemm_grouped(
            unsafe, NextLA.GEMMCompute{Float32}())
        @test prepared_unsafe isa NextLA.PreparedGroupedGemmBundle
        fill!(Cunsafe, 0f0)
        NextLA.precision_gemm_grouped_prepared!(prepared_unsafe)
        sync(Cunsafe)
        @test Array(Cunsafe) ≈ Float32[1 2; 3 4] * Float32[2 0 1; 1 3 4]
        NextLA.destroy_prepared_grouped_gemm!(prepared_unsafe)
    end
end

# Random heterogeneous tasks: sizes 1 to 40, every transpose pair, mixed signs.
function _grouped_tasks(ArrayType, TA, TC, ntask)
    host, tasks = [], []
    for _ in 1:ntask
        ta, tb = rand(('N', 'T', 'C')), rand(('N', 'T', 'C'))
        m, n, k = rand(1:40), rand(1:40), rand(1:40)
        A = ta == 'N' ? rand(TA, m, k) .- TA(0.5) : rand(TA, k, m) .- TA(0.5)
        B = tb == 'N' ? rand(TA, k, n) .- TA(0.5) : rand(TA, n, k) .- TA(0.5)
        C = rand(TC, m, n) .- TC(0.5)
        push!(host, (ta, tb, A, B, copy(C)))
        push!(tasks, NextLA.GroupedGemmTask(ta, tb, 1.5f0, ArrayType(A), ArrayType(B), -0.5f0, ArrayType(C)))
    end
    return host, [t for t in tasks]
end

_grouped_ratio(host, tasks, α, β, e) =
    maximum(gemm_ratio(t.C, h[1], h[2], α, h[3], h[4], β, h[5]; eps=e) for (h, t) in zip(host, tasks))

# A backend without grouped GEMM refuses it by name.
for (backend_name, ArrayType, synchronize) in available_backends()
    NextLA.supports_grouped_gemm(NextLA.get_backend(ArrayType(zeros(Float32, 1, 1)))) && continue
    @testset "grouped GEMM is refused [$backend_name]" begin
        t = NextLA.GroupedGemmTask('N', 'N', 1f0, ArrayType(rand(Float32, 2, 2)), ArrayType(rand(Float32, 2, 2)),
                                   0f0, ArrayType(zeros(Float32, 2, 2)))
        @test_throws ArgumentError NextLA.precision_gemm_grouped!([t], NextLA.GEMMCompute{Float32}())
    end
end

for (backend_name, ArrayType, synchronize) in available_backends()
    NextLA.supports_grouped_gemm(NextLA.get_backend(ArrayType(zeros(Float32, 1, 1)))) || continue
    @testset "grouped GEMM accuracy and edge cases [$backend_name]" begin
        @testset "$T, GEMMCompute{$T}" for T in backend_types(ArrayType, (Float32, Float64))
            host, tasks = _grouped_tasks(ArrayType, T, T, 12)
            NextLA.precision_gemm_grouped!(tasks, NextLA.GEMMCompute{T}())
            synchronize(tasks[1].C)
            @test _grouped_ratio(host, tasks, 1.5, -0.5, gemm_eps(T, T)) <= BLAS_TEST_THRESHOLD
        end

        if backend_name == "CUDA"
            # TF32 rounds the operands to 10 fraction bits.
            @testset "Float32, TF32" begin
                host, tasks = _grouped_tasks(ArrayType, Float32, Float32, 12)
                NextLA.precision_gemm_grouped!(tasks, NextLA.TF32())
                synchronize(tasks[1].C)
                @test _grouped_ratio(host, tasks, 1.5, -0.5, 2.0^-10) <= BLAS_TEST_THRESHOLD
            end
            # Float16 storage accumulates in Float32.
            @testset "Float16 storage, Float32 compute" begin
                host, tasks = _grouped_tasks(ArrayType, Float16, Float16, 12)
                NextLA.precision_gemm_grouped!(tasks, NextLA.GEMMCompute{Float32}())
                synchronize(tasks[1].C)
                @test _grouped_ratio(host, tasks, 1.5, -0.5, gemm_eps(Float32, Float16)) <= BLAS_TEST_THRESHOLD
            end
            # Float16 compute is computed or refused by name; cuBLAS throws NOT_SUPPORTED instead (B47).
            @testset "Float16 storage, Float16 compute" begin
                host, tasks = _grouped_tasks(ArrayType, Float16, Float16, 4)
                outcome = try
                    NextLA.precision_gemm_grouped!(tasks, NextLA.GEMMCompute{Float16}())
                    synchronize(tasks[1].C)
                    _grouped_ratio(host, tasks, 1.5, -0.5, gemm_eps(Float16, Float16)) <= BLAS_TEST_THRESHOLD
                catch e
                    e isa ArgumentError
                end
                @test_broken outcome
            end
        end

        if backend_name == "CPU"
            @testset "Float16 tasks are refused, GEMMCompute{$W}" for W in (Float16, Float32)
                host, tasks = _grouped_tasks(ArrayType, Float16, Float16, 2)
                @test_throws ArgumentError NextLA.precision_gemm_grouped!(tasks, NextLA.GEMMCompute{W}())
            end
        end

        # The prepared group replays its tasks with new scalars (CUDA needs host pointer mode: B18).
        @testset "prepared replay with new α and β" begin
            host, tasks = _grouped_tasks(ArrayType, Float32, Float32, 10)
            P = NextLA.prepare_precision_gemm_grouped(tasks, NextLA.GEMMCompute{Float32}())
            NextLA.with_grouped_host_pointer_mode(NextLA.get_backend(tasks[1].C)) do
                NextLA.precision_gemm_grouped_prepared!(P, 2f0, 0.25f0)
            end
            synchronize(tasks[1].C)
            @test _grouped_ratio(host, tasks, 2.0, 0.25, gemm_eps(Float32, Float32)) <= BLAS_TEST_THRESHOLD
            NextLA.destroy_prepared_grouped_gemm!(P)
        end

        # The signature table refuses complex grouped GEMM on every backend.
        @testset "complex tasks are refused, $T" for T in backend_types(ArrayType, (ComplexF32, ComplexF64))
            t = NextLA.GroupedGemmTask('N', 'N', 1f0, ArrayType(rand(T, 2, 2)), ArrayType(rand(T, 2, 2)),
                                       0f0, ArrayType(zeros(T, 2, 2)))
            @test_throws ArgumentError NextLA.precision_gemm_grouped!([t], NextLA.GEMMCompute{T}())
        end

        @testset "no tasks, an empty task, k = 0" begin
            empty = NextLA.GroupedGemmTask[]
            @test NextLA.precision_gemm_grouped!(empty, NextLA.GEMMCompute{Float32}()) === empty
            t0 = NextLA.GroupedGemmTask('N', 'N', 1f0, ArrayType(zeros(Float32, 0, 3)), ArrayType(zeros(Float32, 3, 2)),
                                        0f0, ArrayType(zeros(Float32, 0, 2)))
            NextLA.precision_gemm_grouped!([t0], NextLA.GEMMCompute{Float32}())
            @test size(t0.C) == (0, 2)
            tk = NextLA.GroupedGemmTask('N', 'N', 1f0, ArrayType(zeros(Float32, 3, 0)), ArrayType(zeros(Float32, 0, 2)),
                                        0.5f0, ArrayType(ones(Float32, 3, 2)))
            NextLA.precision_gemm_grouped!([tk], NextLA.GEMMCompute{Float32}())
            synchronize(tk.C)
            @test all(Array(tk.C) .== 0.5f0)
        end

        if backend_name != "CPU"
            @testset "operands on two backends are refused" begin
                t = NextLA.GroupedGemmTask('N', 'N', 1f0, rand(Float32, 2, 2), ArrayType(rand(Float32, 2, 2)),
                                           0f0, ArrayType(zeros(Float32, 2, 2)))
                @test_throws ArgumentError NextLA.precision_gemm_grouped!([t], NextLA.GEMMCompute{Float32}())
            end
        end
    end
end

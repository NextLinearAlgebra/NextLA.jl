
test_params(batch = "matrices in a batch")   # the number options it takes (--params)

using Test
using LinearAlgebra
using Logging

# gemm_batched!, gemmEx_batched!, pointer batches (src/dense/blas/gemm/gemm_batched.jl).

cpu_wanted() && @testset "gemmEx_batched! is not exported" begin
    @test !(:gemmEx_batched! in names(NextLA))
end

_apply_transpose(A::AbstractMatrix, trans::Char) =
    trans == 'N' ? A : trans == 'T' ? transpose(A) : trans == 'C' ? adjoint(A) :
    throw(ArgumentError("Unsupported transpose flag `$trans`"))

@testset "batched gemm" begin
    # Tiny fixture, so every backend runs the same arithmetic path cheaply.
    transA_batch = 'N'
    transB_batch = 'N'
    alpha_batch = Float32(2)
    beta_batch = Float32(0.5)
    A_batch = [Float32[1 2; 3 4], Float32[1 0; 2 1]]
    B_batch = [Float32[0 1; 1 0], Float32[1 2; 0 1]]
    C_batch = [fill(Float32(1), 2, 2), fill(Float32(-2), 2, 2)]
    A_batch3 = cat(A_batch..., dims = 3)
    B_batch3 = cat(B_batch..., dims = 3)
    C_batch3 = cat(C_batch..., dims = 3)
    A_batch_mixed = [Float16[1 2; 3 4], Float16[1 0; 2 1]]
    B_batch_mixed = [Float16[0 1; 1 0], Float16[1 2; 0 1]]
    C_batch_mixed = [zeros(Float32, 2, 2), zeros(Float32, 2, 2)]
    C_batch_half = [zeros(Float16, 2, 2), zeros(Float16, 2, 2)]

    # Reference of the pointer batch, reused for the equivalent strided layout.
    expected_batch = [
        alpha_batch * _apply_transpose(A_batch[i], transA_batch) *
        _apply_transpose(B_batch[i], transB_batch) +
        beta_batch * C_batch[i]
        for i in eachindex(A_batch)
    ]

    expected_batch3 = cat(expected_batch..., dims = 3)
    expected_batch_mixed = [
        Float32(alpha_batch) .* Float32.(_apply_transpose(A_batch_mixed[i], transA_batch) * _apply_transpose(B_batch_mixed[i], transB_batch))
        for i in eachindex(A_batch_mixed)
    ]
    expected_batch3_mixed = cat(expected_batch_mixed..., dims = 3)
    expected_batch_half = [Float16.(Ci) for Ci in expected_batch_mixed]
    expected_batch3_half = cat(expected_batch_half..., dims = 3)

    A_single = Float32[1 2; 3 4]
    B_single = Float32[0 1; 1 0]
    C_single = fill(Float32(0.25), 2, 2)
    expected_single = alpha_batch * A_single * B_single + beta_batch * C_single

    for (name, AT, sync) in backends
        # A vector batch whose members differ in size gives each member's own product (B17).
        name in ("CPU", "CUDA") && @testset "$name members of different sizes" begin
            As = [rand(Float32, 2, 3), rand(Float32, 4, 5)]; Bs = [rand(Float32, 3, 2), rand(Float32, 5, 4)]
            C0 = [rand(Float32, 2, 2), rand(Float32, 4, 4)]
            Cd = [_to_backend(AT, copy(c)) for c in C0]
            NextLA.gemm_batched!('N', 'N', 1.5f0, [_to_backend(AT, a) for a in As], [_to_backend(AT, b) for b in Bs], 0.5f0, Cd)
            for i in 1:2
                @test Array(Cd[i]) ≈ 1.5f0 * As[i] * Bs[i] + 0.5f0 * C0[i]
            end
            # Same sizes, different leading dimensions: views of a 4-row and a 9-row parent.
            P1, P2, B = rand(Float32, 4, 3), rand(Float32, 9, 3), rand(Float32, 3, 2)
            Cs = [_to_backend(AT, zeros(Float32, 3, 2)) for _ in 1:2]
            NextLA.gemm_batched!('N', 'N', 1f0, [view(_to_backend(AT, P1), 1:3, :), view(_to_backend(AT, P2), 2:4, :)], [_to_backend(AT, B), _to_backend(AT, B)], 0f0, Cs)
            @test Array(Cs[1]) ≈ P1[1:3, :] * B && Array(Cs[2]) ≈ P2[2:4, :] * B
        end

        # gemmEx_batched! and TF32 batches with members of different sizes; an empty batch; lowercase flags.
        name in ("CPU", "CUDA") && @testset "$name gemmEx_batched!, TF32, empty and lowercase" begin
            As = [rand(Float32, 2, 3), rand(Float32, 4, 5)]; Bs = [rand(Float32, 3, 2), rand(Float32, 5, 4)]
            Cd = [_to_backend(AT, zeros(Float32, 2, 2)), _to_backend(AT, zeros(Float32, 4, 4))]
            NextLA.gemmEx_batched!('N', 'N', 1f0, [_to_backend(AT, a) for a in As], [_to_backend(AT, b) for b in Bs], 0f0, Cd)
            @test all(Array(Cd[i]) ≈ As[i] * Bs[i] for i in 1:2)
            if name == "CUDA"
                Ct = [_to_backend(AT, zeros(Float32, 2, 2)), _to_backend(AT, zeros(Float32, 4, 4))]
                NextLA.precision_gemm_batched!('N', 'N', 1f0, [_to_backend(AT, a) for a in As], [_to_backend(AT, b) for b in Bs], 0f0, Ct, NextLA.TF32())
                @test all(isapprox(Array(Ct[i]), As[i] * Bs[i]; rtol=1e-2) for i in 1:2)
            end
            E = typeof(_to_backend(AT, zeros(Float32, 2, 2)))[]
            @test NextLA.gemm_batched!('N', 'N', 1f0, copy(E), copy(E), 0f0, E) === E
            A, B = rand(Float32, 3, 4), rand(Float32, 5, 4)
            lo, up = [_to_backend(AT, zeros(Float32, 3, 5))], [_to_backend(AT, zeros(Float32, 3, 5))]
            NextLA.gemm_batched!('n', 't', 1f0, [_to_backend(AT, A)], [_to_backend(AT, B)], 0f0, lo)
            NextLA.gemm_batched!('N', 'T', 1f0, [_to_backend(AT, A)], [_to_backend(AT, B)], 0f0, up)
            @test Array(lo[1]) == Array(up[1])
            c1, c2 = _to_backend(AT, zeros(Float32, 3, 5)), _to_backend(AT, zeros(Float32, 3, 5))
            NextLA.gemm!('n', 't', 1f0, _to_backend(AT, A), _to_backend(AT, B), 0f0, c1)
            NextLA.gemm!('N', 'T', 1f0, _to_backend(AT, A), _to_backend(AT, B), 0f0, c2)
            @test Array(c1) == Array(c2)
        end

        @testset "$name dispatch" begin
            A_single_dev = _to_backend(AT, copy(A_single))
            B_single_dev = _to_backend(AT, copy(B_single))
            C_single_dev = _to_backend(AT, copy(C_single))

            if name in ("CPU", "CUDA", "AMDGPU")
                NextLA.gemmEx!(transA_batch, transB_batch, alpha_batch, A_single_dev, B_single_dev, beta_batch, C_single_dev)
                sync(C_single_dev)
                @test Array(C_single_dev) ≈ expected_single

                A_single_mixed = _to_backend(AT, Float16[1 2; 3 4])
                B_single_mixed = _to_backend(AT, Float16[0 1; 1 0])
                C_single_mixed = _to_backend(AT, zeros(Float32, 2, 2))
                expected_single_mixed = Float32(alpha_batch) .* Float32.(Float16[1 2; 3 4] * Float16[0 1; 1 0])
                NextLA.gemmEx!(transA_batch, transB_batch, alpha_batch, A_single_mixed, B_single_mixed, 0.0f0, C_single_mixed)
                sync(C_single_mixed)
                @test Array(C_single_mixed) ≈ expected_single_mixed

                C_single_half = _to_backend(AT, zeros(Float16, 2, 2))
                NextLA.gemmEx!(
                    transA_batch, transB_batch, alpha_batch,
                    A_single_mixed, B_single_mixed, 0.0f0, C_single_half;
                    compute_type=Float32,
                )
                sync(C_single_half)
                @test Array(C_single_half) ≈ Float16.(expected_single_mixed)
            else
                # Unsupported backends fail visibly.
                @test_throws ArgumentError NextLA.gemmEx!(
                    transA_batch, transB_batch, alpha_batch, A_single_dev, B_single_dev, beta_batch, C_single_dev
                )
            end

            A_batch_dev = _to_backend(AT, deepcopy(A_batch))
            B_batch_dev = _to_backend(AT, deepcopy(B_batch))
            C_batch_dev = _to_backend(AT, deepcopy(C_batch))

            # GPU backends do not fall back to the generic CPU loop.
            @test occursin(_expected_gemm_batched_file(name), _method_file(NextLA.gemm_batched!, transA_batch, transB_batch, alpha_batch, A_batch_dev, B_batch_dev, beta_batch, C_batch_dev))
            @test_logs min_level=Logging.Warn NextLA.gemm_batched!(
                transA_batch, transB_batch, alpha_batch, A_batch_dev, B_batch_dev, beta_batch, C_batch_dev
            )
            sync(first(C_batch_dev))

            for i in eachindex(expected_batch)
                @test Array(C_batch_dev[i]) ≈ expected_batch[i]
            end

            A_batch_ex_dev = _to_backend(AT, deepcopy(A_batch))
            B_batch_ex_dev = _to_backend(AT, deepcopy(B_batch))
            C_batch_ex_dev = _to_backend(AT, deepcopy(C_batch))

            NextLA.gemmEx_batched!(transA_batch, transB_batch, alpha_batch, A_batch_ex_dev, B_batch_ex_dev, beta_batch, C_batch_ex_dev)
            sync(first(C_batch_ex_dev))

            for i in eachindex(expected_batch)
                @test Array(C_batch_ex_dev[i]) ≈ expected_batch[i]
            end

            if name in ("CUDA", "AMDGPU")
                A_batch_mixed_dev = _to_backend(AT, deepcopy(A_batch_mixed))
                B_batch_mixed_dev = _to_backend(AT, deepcopy(B_batch_mixed))
                C_batch_mixed_dev = _to_backend(AT, deepcopy(C_batch_mixed))

                NextLA.gemmEx_batched!(
                    transA_batch, transB_batch, alpha_batch,
                    A_batch_mixed_dev, B_batch_mixed_dev, 0.0f0, C_batch_mixed_dev,
                )
                sync(first(C_batch_mixed_dev))

                for i in eachindex(expected_batch_mixed)
                    @test Array(C_batch_mixed_dev[i]) ≈ expected_batch_mixed[i]
                end
                C_batch_half_dev = _to_backend(AT, deepcopy(C_batch_half))
                NextLA.gemmEx_batched!(
                    transA_batch, transB_batch, alpha_batch,
                    A_batch_mixed_dev, B_batch_mixed_dev, 0.0f0, C_batch_half_dev;
                    compute_type=Float32,
                )
                sync(first(C_batch_half_dev))
                for i in eachindex(expected_batch_half)
                    @test Array(C_batch_half_dev[i]) ≈ expected_batch_half[i]
                end
            else
                @test_throws ArgumentError NextLA.gemmEx_batched!(
                    transA_batch, transB_batch, alpha_batch,
                    _to_backend(AT, deepcopy(A_batch_mixed)),
                    _to_backend(AT, deepcopy(B_batch_mixed)),
                    0.0f0,
                    _to_backend(AT, deepcopy(C_batch_mixed)),
                )
            end

            A_batch3_dev = _to_backend(AT, copy(A_batch3))
            B_batch3_dev = _to_backend(AT, copy(B_batch3))
            C_batch3_dev = _to_backend(AT, copy(C_batch3))

            # Strided 3-D batches resolve to the backend-specific method.
            @test occursin(_expected_gemm_batched_file(name), _method_file(NextLA.gemm_batched!, transA_batch, transB_batch, alpha_batch, A_batch3_dev, B_batch3_dev, beta_batch, C_batch3_dev))
            @test_logs min_level=Logging.Warn NextLA.gemm_batched!(
                transA_batch, transB_batch, alpha_batch, A_batch3_dev, B_batch3_dev, beta_batch, C_batch3_dev
            )
            sync(C_batch3_dev)
            @test Array(C_batch3_dev) ≈ expected_batch3

            A_batch3_ex_dev = _to_backend(AT, copy(A_batch3))
            B_batch3_ex_dev = _to_backend(AT, copy(B_batch3))
            C_batch3_ex_dev = _to_backend(AT, copy(C_batch3))

            NextLA.gemmEx_batched!(transA_batch, transB_batch, alpha_batch, A_batch3_ex_dev, B_batch3_ex_dev, beta_batch, C_batch3_ex_dev)
            sync(C_batch3_ex_dev)
            @test Array(C_batch3_ex_dev) ≈ expected_batch3

            if name in ("CUDA", "AMDGPU")
                A_batch3_mixed = cat(A_batch_mixed..., dims = 3)
                B_batch3_mixed = cat(B_batch_mixed..., dims = 3)
                C_batch3_mixed = zeros(Float32, 2, 2, 2)
                A_batch3_mixed_dev = _to_backend(AT, copy(A_batch3_mixed))
                B_batch3_mixed_dev = _to_backend(AT, copy(B_batch3_mixed))
                C_batch3_mixed_dev = _to_backend(AT, copy(C_batch3_mixed))

                NextLA.gemmEx_batched!(transA_batch, transB_batch, alpha_batch, A_batch3_mixed_dev, B_batch3_mixed_dev, 0.0f0, C_batch3_mixed_dev)
                sync(C_batch3_mixed_dev)
                @test Array(C_batch3_mixed_dev) ≈ expected_batch3_mixed

                C_batch3_half_dev = _to_backend(AT, zeros(Float16, size(C_batch3_mixed)))
                NextLA.gemmEx_batched!(
                    transA_batch, transB_batch, alpha_batch,
                    A_batch3_mixed_dev, B_batch3_mixed_dev, 0.0f0, C_batch3_half_dev;
                    compute_type=Float32,
                )
                sync(C_batch3_half_dev)
                @test Array(C_batch3_half_dev) ≈ expected_batch3_half
            else
                # Unsupported backends fail visibly.
                @test_throws ArgumentError NextLA.gemmEx_batched!(
                    transA_batch, transB_batch, alpha_batch,
                    _to_backend(AT, cat(A_batch_mixed..., dims = 3)),
                    _to_backend(AT, cat(B_batch_mixed..., dims = 3)),
                    0.0f0,
                    _to_backend(AT, zeros(Float32, 2, 2, 2)),
                )
            end

            if name in ("CUDA", "AMDGPU")
                Aptrs = _device_pointer_batch(name, A_batch_ex_dev)
                Bptrs = _device_pointer_batch(name, B_batch_ex_dev)
                C_ptr_batch_dev = _to_backend(AT, deepcopy(C_batch))
                Cptrs = _device_pointer_batch(name, C_ptr_batch_dev)

                NextLA.gemm_batched!(
                    transA_batch, transB_batch, alpha_batch,
                    Aptrs, A_batch_ex_dev[1], Bptrs, B_batch_ex_dev[1], beta_batch, Cptrs, C_ptr_batch_dev[1], length(C_ptr_batch_dev),
                )
                sync(first(C_ptr_batch_dev))
                for i in eachindex(expected_batch)
                    @test Array(C_ptr_batch_dev[i]) ≈ expected_batch[i]
                end

                C_ptr_ex_batch_dev = _to_backend(AT, deepcopy(C_batch))
                Cptrs_ex = _device_pointer_batch(name, C_ptr_ex_batch_dev)
                NextLA.gemmEx_batched!(
                    transA_batch, transB_batch, alpha_batch,
                    Aptrs, A_batch_ex_dev[1], Bptrs, B_batch_ex_dev[1], beta_batch, Cptrs_ex, C_ptr_ex_batch_dev[1], length(C_ptr_ex_batch_dev),
                )
                sync(first(C_ptr_ex_batch_dev))
                for i in eachindex(expected_batch)
                    @test Array(C_ptr_ex_batch_dev[i]) ≈ expected_batch[i]
                end

                A_batch_mixed_dev = _to_backend(AT, deepcopy(A_batch_mixed))
                B_batch_mixed_dev = _to_backend(AT, deepcopy(B_batch_mixed))
                Aptrs_mixed = _device_pointer_batch(name, A_batch_mixed_dev)
                Bptrs_mixed = _device_pointer_batch(name, B_batch_mixed_dev)
                C_ptr_mixed_dev = _to_backend(AT, deepcopy(C_batch_mixed))
                Cptrs_mixed = _device_pointer_batch(name, C_ptr_mixed_dev)

                NextLA.gemmEx_batched!(
                    transA_batch, transB_batch, alpha_batch,
                    Aptrs_mixed, A_batch_mixed_dev[1], Bptrs_mixed, B_batch_mixed_dev[1], 0.0f0, Cptrs_mixed, C_ptr_mixed_dev[1], length(C_ptr_mixed_dev),
                )
                sync(first(C_ptr_mixed_dev))
                for i in eachindex(expected_batch_mixed)
                    @test Array(C_ptr_mixed_dev[i]) ≈ expected_batch_mixed[i]
                end
                C_ptr_half_dev = _to_backend(AT, deepcopy(C_batch_half))
                Cptrs_half = _device_pointer_batch(name, C_ptr_half_dev)
                NextLA.gemmEx_batched!(
                    transA_batch, transB_batch, alpha_batch,
                    Aptrs_mixed, A_batch_mixed_dev[1], Bptrs_mixed, B_batch_mixed_dev[1],
                    0.0f0, Cptrs_half, C_ptr_half_dev[1], length(C_ptr_half_dev);
                    compute_type=Float32,
                )
                sync(first(C_ptr_half_dev))
                for i in eachindex(expected_batch_half)
                    @test Array(C_ptr_half_dev[i]) ≈ expected_batch_half[i]
                end
            end
        end
    end
end

@testset "persistent batch pointer descriptors" begin
    # BatchPtrDescriptor: same result as a pointer batch, slot and block swaps, refused on the CPU.
    transA_d, transB_d = 'N', 'N'
    alpha_d, beta_d = Float32(2), Float32(0.5)
    mode_d = NextLA.GEMMCompute{Float32}()
    A_batch_d = [Float32[1 2; 3 4], Float32[1 0; 2 1], Float32[2 1; 0 1]]
    B_batch_d = [Float32[0 1; 1 0], Float32[1 2; 0 1], Float32[1 1; 1 0]]
    C_batch_d = [fill(Float32(1), 2, 2), fill(Float32(-2), 2, 2), fill(Float32(0.5), 2, 2)]
    expected_d = [
        alpha_d * A_batch_d[i] * B_batch_d[i] + beta_d * C_batch_d[i]
        for i in eachindex(A_batch_d)
    ]

    for (name, AT, sync) in backends
        @testset "$name" begin
            A_dev = _to_backend(AT, deepcopy(A_batch_d))
            B_dev = _to_backend(AT, deepcopy(B_batch_d))

            if name in ("CUDA", "AMDGPU")
                Ad = BatchPtrDescriptor(A_dev)
                Bd = BatchPtrDescriptor(B_dev)
                @test length(Ad) == length(A_dev) == length(Bd)

                C_dev = _to_backend(AT, deepcopy(C_batch_d))
                Cd = BatchPtrDescriptor(C_dev)
                NextLA.precision_gemm_batched_ptrs!(
                    transA_d, transB_d, alpha_d, Ad, A_dev[1], Bd, B_dev[1],
                    beta_d, Cd, C_dev[1], length(C_dev), mode_d,
                )
                sync(first(C_dev))
                for i in eachindex(expected_d)
                    @test Array(C_dev[i]) ≈ expected_d[i]
                end

                # Single-slot swap of C slots 1 and 3: each slot writes its product into the other's C memory.
                C_dev2 = _to_backend(AT, deepcopy(C_batch_d))
                Cd2 = BatchPtrDescriptor(C_dev2)
                swap_batch_ptrs!(Cd2, 1, 3)
                NextLA.precision_gemm_batched_ptrs!(
                    transA_d, transB_d, alpha_d, Ad, A_dev[1], Bd, B_dev[1],
                    beta_d, Cd2, C_dev2[1], length(C_dev2), mode_d,
                )
                sync(first(C_dev2))
                mix(iAB, iC) = alpha_d * A_batch_d[iAB] * B_batch_d[iAB] +
                               beta_d * C_batch_d[iC]
                @test Array(C_dev2[3]) ≈ mix(1, 3)
                @test Array(C_dev2[2]) ≈ expected_d[2]
                @test Array(C_dev2[1]) ≈ mix(3, 1)

                # Block swap (blocklen = 2): slots holding D1, D2, D3, D4 hold D3, D4, D1, D2 afterwards.
                D_batch = [Float32[1 0; 0 1], Float32[2 0; 0 2],
                          Float32[0 1; 1 0], Float32[1 1; 0 1]]
                D_dev = _to_backend(AT, deepcopy(D_batch))
                Dd = BatchPtrDescriptor(D_dev)
                swap_batch_ptrs!(Dd, 1, 2, 2)
                I_dev = _to_backend(AT, [Float32[1 0; 0 1] for _ in 1:4])
                Id = BatchPtrDescriptor(I_dev)
                Out_dev = _to_backend(AT, [zeros(Float32, 2, 2) for _ in 1:4])
                Outd = BatchPtrDescriptor(Out_dev)
                NextLA.precision_gemm_batched_ptrs!(
                    'N', 'N', one(Float32), Dd, D_dev[1], Id, I_dev[1],
                    zero(Float32), Outd, Out_dev[1], 4, mode_d,
                )
                sync(first(Out_dev))
                @test Array(Out_dev[1]) ≈ D_batch[3]
                @test Array(Out_dev[2]) ≈ D_batch[4]
                @test Array(Out_dev[3]) ≈ D_batch[1]
                @test Array(Out_dev[4]) ≈ D_batch[2]
            else
                @test_throws ArgumentError BatchPtrDescriptor(A_dev)
            end
        end
    end
end

# The CPU refuses a batch member BLAS cannot take by name, not with a MethodError from BLAS.gemm!.
cpu_wanted() && @testset "CPU batch refuses members BLAS cannot take" begin
    @test_throws ArgumentError NextLA.gemm_batched!(
        'N', 'N', 1.0, rand(Float64, 6, 6, 2), rand(Float32, 6, 6, 2), 0.0,
        zeros(Float64, 6, 6, 2))
    @test_throws ArgumentError NextLA.gemm_batched!(
        'N', 'N', 1.0f0, [rand(Float16, 3, 3)], [rand(Float16, 3, 3)], 0.0f0,
        [zeros(Float16, 3, 3)])
end

# A swap of slots stays in place after a later set_batch_ptrs! of another slot.
@testset "a swap survives a later set" begin
    for (name, AT, sync) in backends
        name in ("CUDA", "AMDGPU") || continue
        @testset "$name" begin
            n = 2
            mats = [AT(fill(Float32(k), n, n)) for k in 1:3]
            d = NextLA.BatchPtrDescriptor(mats)
            before = Array(d.ptrs)

            NextLA.swap_batch_ptrs!(d, 1, 2)
            @test Array(d.ptrs)[1] == before[2]
            @test Array(d.ptrs)[2] == before[1]

            # Set an unrelated slot; slots 1 and 2 stay swapped.
            NextLA.set_batch_ptrs!(d, 3, [mats[3]])
            @test Array(d.ptrs)[1] == before[2]
            @test Array(d.ptrs)[2] == before[1]
            @test Array(d.ptrs)[3] == before[3]

            # The device and host pointer tables agree.
            @test Array(d.ptrs) == Array(d.host)
        end
    end
end

# The batched entry points run on each backend's own method, not the generic CPU fallback.
@testset "batched GEMM stays on its backend" begin
    for (name, AT, sync) in backends
        name == "CPU" && continue
        @testset "$name" begin
            nb, n = 3, 4
            Ah = [rand(Float32, n, n) for _ in 1:nb]
            Bh = [rand(Float32, n, n) for _ in 1:nb]
            Ad = [AT(a) for a in Ah]
            Bd = [AT(b) for b in Bh]
            Cd = [AT(zeros(Float32, n, n)) for _ in 1:nb]

            # The vector-of-matrices form is served by the backend's own method, not the generic loop.
            @test occursin(_expected_gemm_batched_file(name),
                           _method_file(NextLA.gemm_batched!, 'N', 'N', 1.0f0,
                                        Ad, Bd, 0.0f0, Cd))

            # The same shape through gemmEx_batched!, which reaches gemm_batched! for a same-type batch.
            Cd2 = [AT(zeros(Float32, n, n)) for _ in 1:nb]
            if name == "Metal"
                @test_throws ArgumentError NextLA.gemm_batched!('N', 'N', 1.0f0, Ad, Bd, 0.0f0, Cd)
                @test_throws ArgumentError NextLA.gemmEx_batched!('N', 'N', 1.0f0, Ad, Bd, 0.0f0, Cd2)
            else
                NextLA.gemm_batched!('N', 'N', 1.0f0, Ad, Bd, 0.0f0, Cd)
                sync(Cd[1])
                for i in 1:nb
                    @test Array(Cd[i]) ≈ Ah[i] * Bh[i] rtol=1e-5
                end

                NextLA.gemmEx_batched!('N', 'N', 1.0f0, Ad, Bd, 0.0f0, Cd2)
                sync(Cd2[1])
                for i in 1:nb
                    @test Array(Cd2[i]) ≈ Ah[i] * Bh[i] rtol=1e-5
                end
            end

            # An invalid compute type throws ArgumentError on every backend.
            @test_throws ArgumentError NextLA.gemmEx_batched!(
                'N', 'N', 1.0f0, Ad, Bd, 0.0f0, Cd2; compute_type=Int8)
        end
    end
end

# Accuracy of every member: both entry points, every layout and type, nine transpose pairs, batch 1 and 3.
for (backend_name, ArrayType, synchronize) in available_backends()
    backend_name in ("CPU", "CUDA", "AMDGPU") || continue
    # Float16 is refused on the CPU (tested below); pointer batches are GPU only.
    types = backend_name == "CPU" ? TEST_TYPES : (TEST_TYPES..., Float16)
    layouts = backend_name == "CPU" ? (:vector, :array3) : (:vector, :array3, :pointers)
    @testset "batched accuracy [$backend_name]" begin
        @testset "$(nameof(f)), $layout, $T, $ta$tb, batch $nb" for f in (NextLA.gemm_batched!, NextLA.gemmEx_batched!),
                layout in layouts, T in backend_types(ArrayType, types), ta in test_flags(:trans, ('N', 'T', 'C')), tb in test_flags(:trans, ('N', 'T', 'C')), nb in test_values(:batch, (1, 3))
            m, n, k = 17, 9, 5
            As = [ta == 'N' ? rand(T, m, k) .- T(0.5) : rand(T, k, m) .- T(0.5) for _ in 1:nb]
            Bs = [tb == 'N' ? rand(T, k, n) .- T(0.5) : rand(T, n, k) .- T(0.5) for _ in 1:nb]
            Cs = [rand(T, m, n) .- T(0.5) for _ in 1:nb]
            α, β = T(1.5), T(-0.5)
            if layout == :vector
                Cd = [ArrayType(copy(c)) for c in Cs]
                f(ta, tb, α, [ArrayType(a) for a in As], [ArrayType(b) for b in Bs], β, Cd)
                synchronize(Cd[1])
                res = [Array(c) for c in Cd]
            elseif layout == :pointers
                Ad, Bd, Cd = [ArrayType(a) for a in As], [ArrayType(b) for b in Bs], [ArrayType(copy(c)) for c in Cs]
                Ap, Bp, Cp = (_device_pointer_batch(backend_name, X) for X in (Ad, Bd, Cd))
                f(ta, tb, α, Ap, Ad[1], Bp, Bd[1], β, Cp, Cd[1], nb)
                synchronize(Cd[1])
                res = [Array(c) for c in Cd]
            else
                Cd = ArrayType(cat(Cs..., dims=3))
                f(ta, tb, α, ArrayType(cat(As..., dims=3)), ArrayType(cat(Bs..., dims=3)), β, Cd)
                synchronize(Cd)
                res = [Array(Cd)[:, :, i] for i in 1:nb]
            end
            @test maximum(gemm_ratio(res[i], ta, tb, α, As[i], Bs[i], β, Cs[i]; eps=gemm_eps(T, T)) for i in 1:nb) <= BLAS_TEST_THRESHOLD
        end

        # A 3-D batch of one A (or one B) against three C: the single member is reused for each C (batch stride 0).
        @testset "$(nameof(f)), one $single against three C, $T" for f in (NextLA.gemm_batched!, NextLA.gemmEx_batched!),
                single in (:A, :B), T in backend_types(ArrayType, filter(T -> !(T <: Complex), types))
            m, n, k = 17, 9, 5
            A = rand(T, m, k, single == :A ? 1 : 3) .- T(0.5)
            B = rand(T, k, n, single == :B ? 1 : 3) .- T(0.5)
            C0 = rand(T, m, n, 3) .- T(0.5)
            Cd = ArrayType(copy(C0))
            f('N', 'N', T(1.5), ArrayType(A), ArrayType(B), T(-0.5), Cd)
            synchronize(Cd)
            res = Array(Cd)
            @test maximum(gemm_ratio(res[:, :, i], 'N', 'N', 1.5, A[:, :, min(i, end)], B[:, :, min(i, end)], -0.5, C0[:, :, i];
                                     eps=gemm_eps(T, T)) for i in 1:3) <= BLAS_TEST_THRESHOLD
        end

        @testset "a 3-D batch with no members" begin
            C = ArrayType(zeros(Float32, 3, 3, 0))
            @test NextLA.gemm_batched!('N', 'N', 1f0, ArrayType(zeros(Float32, 3, 3, 0)), ArrayType(zeros(Float32, 3, 3, 0)), 0f0, C) === C
        end

        @testset "members with k = 0 leave beta C" begin
            C = ArrayType(ones(Float32, 3, 3, 2))
            NextLA.gemm_batched!('N', 'N', 1f0, ArrayType(zeros(Float32, 3, 0, 2)), ArrayType(zeros(Float32, 0, 3, 2)), 0.5f0, C)
            synchronize(C)
            @test all(Array(C) .== 0.5f0)
        end

        @testset "batches of different lengths throw DimensionMismatch" begin
            @test_throws DimensionMismatch NextLA.gemm_batched!('N', 'N', 1f0, [ArrayType(rand(Float32, 2, 2))],
                [ArrayType(rand(Float32, 2, 2)), ArrayType(rand(Float32, 2, 2))], 0f0, [ArrayType(zeros(Float32, 2, 2))])
        end
    end
end

# The batched and precision entry points refuse Float16 on the CPU; only single-matrix gemmEx! widens.
cpu_wanted() && @testset "batched and precision refuse Float16" begin
    n = 4
    A, B = rand(Float16, n, n), rand(Float16, n, n)
    mode = NextLA.GEMMCompute{Float32}()
    @test !NextLA.gemm_signature_supported(
        KernelAbstractions.CPU(), Float16, Float16, Float32, mode)
    @test_throws ArgumentError NextLA.precision_gemm!(
        'N', 'N', 1.0f0, A, B, 0.0f0, zeros(Float32, n, n), mode)
    @test_throws ArgumentError NextLA.gemmEx_batched!(
        'N', 'N', 1.0, rand(Float16, n, n, 2), rand(Float16, n, n, 2),
        0.0, zeros(Float32, n, n, 2))
    @test_throws ArgumentError NextLA.gemm_batched!(
        'N', 'N', 1.0f0, rand(Float16, n, n, 2), rand(Float16, n, n, 2),
        0.0f0, zeros(Float16, n, n, 2))
    @test_throws ArgumentError NextLA.gemmEx_batched!(
        'N', 'N', 1.0f0, rand(Float16, n, n, 2), rand(Float16, n, n, 2),
        0.0f0, zeros(Float16, n, n, 2))
    @test_throws ArgumentError NextLA.gemmEx_batched!(
        'N', 'N', 1.0f0, [rand(Float16, n, n)], [rand(Float16, n, n)], 0.0f0, [zeros(Float16, n, n)])
end

# The precision entry points take real Float32 and Float64 only; complex is refused by name on every backend.
@testset "precision GEMM refuses complex, $T [$backend_name]" for (backend_name, ArrayType, synchronize) in available_backends(),
        T in backend_types(ArrayType, (ComplexF32, ComplexF64))
    A, B, C = ArrayType(rand(T, 4, 4)), ArrayType(rand(T, 4, 4)), ArrayType(zeros(T, 4, 4))
    @test_throws ArgumentError NextLA.precision_gemm!('N', 'N', one(T), A, B, zero(T), C, NextLA.GEMMCompute{T}())
    @test_throws ArgumentError NextLA.precision_gemm_batched!('N', 'N', one(T), [A], [B], zero(T), [C], NextLA.GEMMCompute{T}())
end

# Pointer batches are refused on the CPU, as intended (no CPU _build_batch_ptrs).
cpu_wanted() && @testset "pointer batches remain unsupported" begin
    n = 4
    A, B = rand(Float32, n, n), rand(Float32, n, n)
    C = zeros(Float32, n, n)
    @test !NextLA.supports_pointer_batched(KernelAbstractions.CPU())
    @test_throws ArgumentError NextLA.gemm_batched_ptrs!(
        'N', 'N', 1.0f0, nothing, A, nothing, B, 0.0f0, nothing, C, 1)
end

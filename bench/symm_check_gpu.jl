# GPU half of symm_check.jl, included from it on a node where CUDA works. Kept
# apart because CUDA.@device_code_ptx needs CUDA loaded to be even parsed.
println("GPU: ", CUDA.name(CUDA.device()))
# First, before any check compiles these kernels: @device_code_ptx sees only
# what it compiles. Local-memory loads in the PTX of the FP32 kernels, per regs.
for R in (2, 4, 8)
    A = CUDA.rand(Float32, 512, 512); B = CUDA.rand(Float32, 512, 512); C = similar(B)
    io = IOBuffer()
    CUDA.@device_code_ptx io = io NextLA.SYMM_KERNEL!('L', 'L', 1f0, A, B, 0f0, C; regs = R, split = 1)
    ptx = String(take!(io))
    cnt(pat) = count(pat, ptx)
    println("  PTX regs=$R: ld.shared.f32 ", cnt(r"ld\.shared\.f32"),
            "  ld.shared.v2.f32 ", cnt(r"ld\.shared\.v2\.f32"),
            "  ld.shared.v4.f32 ", cnt(r"ld\.shared\.v4\.f32"),
            "  st.shared ", cnt(r"st\.shared"), "  fma.rn.f32 ", cnt(r"fma\.rn\.f32"),
            "  ld/st.local (spills) ", cnt(r"ld\.local"), "/", cnt(r"st\.local"),
            "  bytes ", length(ptx))
end
n0 = passed[]
tocu(x) = CuArray(x)
for T in (Float32, Float64, ComplexF32), side in ('L', 'R'), uplo in ('L', 'U')
    for (m, n) in ((37, 150), (300, 17), (700, 33), (1000, 1000), (2100, 256))
        sm, sn = side == 'L' ? (m, n) : (n, m)
        check(tocu, T, side, uplo, sm, sn)                       # default plan
    end
    for R in (2, 4, 8), P in (1, 3)
        R == 8 && sizeof(T) > 8 && continue
        check(tocu, T, side, uplo, 300, 129; regs = R, split = P)
    end
end
for side in ('L', 'R')
    check(tocu, Float32, side, 'L', 700, 300; beta0 = true)
    check(tocu, Float16, side, 'U', 700, 256)
end
println("  passed ", passed[] - n0)

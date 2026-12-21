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
    # Device functions left as calls (not inlined): their arguments go through
    # local memory.
    calls = unique(m.captures[1] for m in eachmatch(r"\.func\s+(?:\([^)]*\)\s*)?(\w+)\(", ptx))
    isempty(calls) || println("      calls: ", join(calls, ", "))
    # Registers, spills and local memory per kernel, from ptxas (as CUDA.jl's
    # own compile would see them); skipped if CUDA_Compiler_jll is not at hand.
    try
        jll = only(filter(m -> nameof(m) == :CUDA_Compiler_jll, Base.loaded_modules_array()))
        cap = CUDA.capability(CUDA.device())
        f = tempname() * ".ptx"
        write(f, ptx)
        cap8 = R == 8 ? ["--maxrregcount=128"] : String[]    # as _symm_maxregs
        info = read(pipeline(`$(jll.ptxas()) -arch=sm_$(cap.major)$(cap.minor) -c -v $cap8 $f -o /dev/null`;
                             stderr = stdout), String)
        rm(f; force = true)
        for l in split(info, '\n')
            occursin(r"registers|spill", l) && println("      ptxas: ", strip(l))
        end
    catch e
        println("      ptxas: unavailable (", sprint(showerror, e)[1:min(end, 80)], ")")
    end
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

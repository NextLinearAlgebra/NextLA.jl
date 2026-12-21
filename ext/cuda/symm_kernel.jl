# Device-side helpers for NextLA's KernelAbstractions SYMM kernel (src/symm.jl).
# Separate from cuda/symm.jl, which is not included: that file would send symm!
# to cuBLAS.

# One 128-bit load (ld.shared.v4.f32) for the four adjacent Float32 values the
# SYMM kernel reads from a local-memory tile; see NextLA._symm_ld4. The kernel
# guarantees 16-byte alignment: row - 1 is a multiple of 4, the tile columns are
# multiples of 4 elements, and CUDA.jl aligns shared memory to 32 bytes.
@inline function NextLA._symm_ld4(tile::CuDeviceMatrix{Float32, CUDA.AS.Shared}, row, k)
    off = (row - 1) + (k - 1) * size(tile, 1)
    p = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{Float32}}, CUDA.AS.Shared},
                    pointer(tile) + off * sizeof(Float32))
    v = unsafe_load(p, 1, Val(16))
    return (v[1].value, v[2].value, v[3].value, v[4].value)
end

# One 128-bit store (st.global.v4.f32) of four partial sums of split-K; see
# NextLA._symm_st4!. Aligned: W comes from the allocator (256-byte aligned), its
# leading dimension is a whole number of blocks, and I - 1 is a multiple of 4.
@inline function NextLA._symm_st4!(W::CuDeviceArray{Float32, 3, CUDA.AS.Global}, I, J, gk,
                                   v::NTuple{4, Float32})
    off = (I - 1) + (J - 1) * size(W, 1) + (gk - 1) * size(W, 1) * size(W, 2)
    p = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{Float32}}, CUDA.AS.Global},
                    pointer(W) + off * sizeof(Float32))
    unsafe_store!(p, (VecElement(v[1]), VecElement(v[2]), VecElement(v[3]), VecElement(v[4])), 1, Val(16))
    return nothing
end

# The launch of CUDA.jl's KernelAbstractions backend (CUDAKernels.jl), for a
# statically sized workgroup, with two additions: maxregs, which CUDA.jl's KA
# launch cannot pass, and always_inline, so the kernel's helpers do not stay
# calls that take their arguments through local memory.
function NextLA._symm_run!(obj::NextLA.KernelAbstractions.Kernel{CUDA.CUDABackend}, maxregs,
                           args...; ndrange)
    KA = NextLA.KernelAbstractions
    ndrange, workgroupsize, iterspace, dynamic = KA.launch_config(obj, ndrange, nothing)
    ctx = KA.mkcontext(obj, ndrange, iterspace)
    maxthreads = prod(KA.get(KA.workgroupsize(obj)))
    kernel = maxregs === nothing ?
        (@cuda launch=false always_inline=true maxthreads=maxthreads obj.f(ctx, args...)) :
        (@cuda launch=false always_inline=true maxthreads=maxthreads maxregs=maxregs obj.f(ctx, args...))
    blocks = length(KA.blocks(iterspace))
    threads = length(KA.workitems(iterspace))
    blocks == 0 && return nothing
    kernel(ctx, args...; threads, blocks)
    return nothing
end

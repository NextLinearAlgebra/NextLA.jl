using KernelAbstractions

Base.include(@__MODULE__, joinpath(@__DIR__, "options.jl"))   # --types, --n, --uplo, ... (test_types, test_values, ...)

"""
    supports_float64(ArrayType)

Whether `ArrayType`'s device can hold `Float64`, decided by trying it.

Double precision is a property of the part and its driver, not of the vendor
library: Intel's data-center GPUs support it, consumer integrated graphics
generally do not, and `oneArray(::Matrix{Float64})` throws rather than falling
back. So this asks the device instead of assuming anything about the backend.
"""
function supports_float64(ArrayType)
    # NEXTLA_TEST_NO_FLOAT64=1: every GPU backend behaves as one without Float64 (a check without such a GPU).
    ArrayType !== Array && get(ENV, "NEXTLA_TEST_NO_FLOAT64", "0") == "1" && return false
    try
        # invokelatest: the backend package is loaded dynamically, so a direct call hits a world-age error.
        Base.invokelatest(ArrayType, zeros(Float64, 1, 1))
        return true
    catch e
        get(ENV, "NEXTLA_GPU_DEBUG", "0") == "1" &&
            @warn "$ArrayType: no Float64 support — $(sprint(showerror, e))"
        return false
    end
end

"""
    backend_types(ArrayType, types)

The types of `types` a backend can hold: all of them, or without Float64 and ComplexF64 on a device
without Float64 (some integrated GPUs); then only those chosen with `--types` (test_types).
"""
backend_types(ArrayType, types) =
    test_types(supports_float64(ArrayType) ? Tuple(types) : Tuple(T for T in types if real(T) !== Float64))

# The one switch for the CPU: gemm!, gemmEx!, syrk!, _syrk_dispatch!, trsm!, trmm!, potrf!, getrf_nopiv! and
# GEMM_ADD!/GEMM_SUB! have no CPU methods, so they and the routines that call them are tested on GPUs only.
# Once the source has CPU methods for them, set this to true.
const BLAS_ON_CPU = false

"""
    blas_backends(names = ("CUDA", "AMDGPU"))

The available backends for a test of the routines above, or of a routine that calls them: those of
`names`, the GPUs whose extension has the methods it needs, and the CPU when `BLAS_ON_CPU` is true.
"""
blas_backends(names = ("CUDA", "AMDGPU")) =
    filter(b -> b[1] in names || (BLAS_ON_CPU && b[1] == "CPU"), available_backends())

"""
    blas_cpu_wanted()

Whether the CPU-only tests of those routines run: `BLAS_ON_CPU` is true and the CPU is wanted.
"""
blas_cpu_wanted() = BLAS_ON_CPU && cpu_wanted()

# Backends asked for with --backends, as lowercase names; empty means every available backend.
_wanted_backends() =
    isdefined(@__MODULE__, :TEST_BACKENDS_WANTED) && !isempty(strip(TEST_BACKENDS_WANTED)) ?
        lowercase.(strip.(split(TEST_BACKENDS_WANTED, ','))) : String[]

"""
    cpu_wanted()

Whether the CPU is one of the backends asked for: no --backends, or --backends
naming CPU. A testset written for the CPU alone runs only then
(`cpu_wanted() && @testset ...`), so that --backends=CUDA runs nothing on the CPU,
as test/README.md says.
"""
cpu_wanted() = (w = _wanted_backends(); isempty(w) || "cpu" in w)

"""
    with_threads(code; threads = test_threads()) -> String

Runs the Julia `code` in a child Julia with `threads` threads, in the same
environment as this test (Base.julia_cmd() and --project=Base.active_project(), as
ParallelTestRunner starts its workers), and returns what it prints. The suite runs
each test with one thread, so this is how a test runs a threaded path with several
threads at once, as Julia's own test/threads.jl does.
"""
function with_threads(code::AbstractString; threads::Integer=test_threads())
    cmd = `$(Base.julia_cmd()) --startup-file=no --threads=$threads --project=$(Base.active_project()) -e $code`
    return readchomp(addenv(cmd, "JULIA_NUM_THREADS" => string(threads)))
end

"""
    seed_backends!(seed)

Seeds the random number generators of the GPU backends that are loaded, as
test/runtests.jl seeds Random on the host before each test, so that --seed=N also
replays numbers drawn on a device. CUDA: randn!/rand! of a CuArray use cuRAND's own
generators, which otherwise seed themselves from the system; cuRAND.seed! seeds all
three (CUDA.jl, lib/curand/src/cuda_integration.jl). The other backends are not
seeded here yet: no test or routine draws on them.
"""
function seed_backends!(seed::Integer)
    id = Base.identify_package("CUDA")
    (id === nothing || !haskey(Base.loaded_modules, id)) && return nothing
    CUDA = Base.loaded_modules[id]
    Base.invokelatest(CUDA.functional) || return nothing
    s = UInt64(seed)
    if isdefined(CUDA, :cuRAND) && isdefined(CUDA.cuRAND, :seed!)
        Base.invokelatest(CUDA.cuRAND.seed!, s)
    else   # CUDA.jl before cuRAND moved to its own package
        Base.invokelatest(CUDA.seed!, s)
    end
    return nothing
end

"""
    available_gpu_backends()

Returns a vector of (name, ArrayType, synchronize_fn) for GPU backends that are
loadable and functional. Uses try/catch to skip backends that are not installed.

Synchronize_fn is a function that takes a GPU array and synchronizes its backend:
    sync(arr) = KernelAbstractions.synchronize(KernelAbstractions.get_backend(arr))
"""
function available_gpu_backends()
    backends = Tuple{String, Type, Function}[]
    backend_defs = [
        ("CUDA", :CUDA, :CuArray, :functional),
        ("AMDGPU", :AMDGPU, :ROCArray, :functional),
        ("oneAPI", :oneAPI, :oneArray, :functional),
    ]
    debug = get(ENV, "NEXTLA_GPU_DEBUG", "0") == "1"
    wanted = _wanted_backends()
    for (name, pkg_sym, array_sym, func_sym) in backend_defs
        # A backend not asked for is not loaded, so --backends=CPU loads no GPU package.
        isempty(wanted) || lowercase(name) in wanted || continue
        try
            # Load package - fails if not installed; require returns the module
            pkg = Base.require(Main, pkg_sym)
            # Check the backend is functional (invokelatest avoids world-age errors).
            if Base.invokelatest(getproperty(pkg, func_sym))
                AT = getproperty(pkg, array_sym)
                # A backend without Float64 is kept; its tests take their types from backend_types.
                # Under NEXTLA_TEST_NO_FLOAT64=1 a CUDA array refuses Float64 data, as such a device does.
                if name == "CUDA" && get(ENV, "NEXTLA_TEST_NO_FLOAT64", "0") == "1"
                    Core.eval(pkg, :((::Type{CuArray})(x::AbstractArray{<:Union{Float64, ComplexF64}}) =
                        throw(ArgumentError("no Float64 on this device (NEXTLA_TEST_NO_FLOAT64=1)"))))
                end
                sync_fn = function(arr)
                    KernelAbstractions.synchronize(KernelAbstractions.get_backend(arr))
                end
                push!(backends, (name, AT, sync_fn))
            elseif debug
                @warn "$name: functional() returned false (no GPU or driver issue)"
            end
        catch e
            debug && @warn "$name: $(sprint(showerror, e))"
            continue
        end
    end
    return backends
end

"""
    available_backends()

Returns a vector of (name, ArrayType, synchronize_fn) for all available backends,
including CPU first, then any functional GPU backends. Ensures tests always run
on at least CPU when no GPU is available.
"""
function available_backends()
    backends = Tuple{String, Type, Function}[]
    wanted = _wanted_backends()
    # CPU always available (unless --backends leaves it out)
    (isempty(wanted) || "cpu" in wanted) && push!(backends, ("CPU", Array, _ -> nothing))
    # Add GPU backends
    for (name, AT, sync) in available_gpu_backends()
        push!(backends, (name, AT, sync))
    end
    # A backend asked for but not usable is an error, so a GPU run cannot pass on the CPU alone.
    absent = setdiff(wanted, lowercase.(first.(backends)))
    isempty(absent) || error("--backends=$TEST_BACKENDS_WANTED: not usable here: ", join(absent, ", "),
        ". A GPU backend needs its package in the test environment (see test/README.md, ",
        "\"GPU backends\") and a working device; NEXTLA_GPU_DEBUG=1 prints why it was skipped.")
    return backends
end


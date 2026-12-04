# Helpers shared by the dense tests (test/dense/**), included at the start of each dense test.

using LinearAlgebra.LAPACK

include(joinpath(@__DIR__, "gpu_backends.jl"))            # backends and test options (shared with mxp)
include(joinpath(@__DIR__, "lapack_helpers.jl"))          # test types, tolerances, LAPACK references
include(joinpath(@__DIR__, "backend_test_helpers.jl"))    # moving inputs to a backend, dispatch checks
include(joinpath(@__DIR__, "matrices.jl"))                # shared test matrices (randsvd, spd, ...)
include(joinpath(@__DIR__, "accuracy.jl"))                # BLAS/LAPACK-style accuracy ratios

# The backends the dense tests run on (several files loop over this global).
backends = available_backends()

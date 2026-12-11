# The default block_size of potrf_recursive!, dense and mixed-precision: blocks
# of at most this many rows go to potrf!. vicki-development's leaf size; not tuned.
const POTRF_BLOCK_SIZE = 4096

export potrf_recursive!

"""
    potrf_recursive!(A, block_size=POTRF_BLOCK_SIZE; uplo='L', kernels=DefaultKernels())

Perform an in-place, nested recursive Cholesky factorization of the symmetric
positive definite matrix `A`: `A = L * Lᵀ` with `L` written into the lower triangle
for `uplo = 'L'`, or `A = Uᵀ * U` with `U` in the upper triangle for `'U'`.

The recursion splits `A` into a 2x2 block scheme and stops once a sub-block is
`block_size` or smaller, at which point it falls back to [`potrf!`](@ref).

The panel solve always goes through [`unified_rectrxm!`](@ref), main's portable
triangular solve. The branch called a vendor `trsm!` from `src/wrappers.jl` for
everything but `Float16`; that file is not merged, and `BLAS.trsm!` would pin
this routine to the CPU, so the recursive path is used throughout. The rank-k
update still splits: `syrk!` reaches BLAS or the vendor library, but has no
`Float16` method anywhere, so half precision takes [`recsyrk!`](@ref).

`kernels` names who executes the three kernels the recursion is made of -- the
leaf factorization, the panel solve and the trailing update -- and changes
nothing else: the splitting rule, the order of operations and the operands are
the same for every [`AbstractKernelBackend`](@ref). The default,
[`DefaultKernels`](@ref), is the path described above. [`CuTileKernels`](@ref)
runs them as cuTile.jl tile kernels on an NVIDIA GPU, and
[`LevelKernels`](@ref) picks a backend per recursion level, which is how a
precision is assigned to a level. A backend may lower `block_size` to the
largest leaf it can factor.

The other triangle is not referenced and is left as it was on entry. A matrix that is not
positive definite throws `PosDefException(k)`, `k` the order of the first leading minor that
is not, as `LinearAlgebra.cholesky!` does; `A` is then partly factored. The recursion splits
`n` at the largest power of two below it (at `n ÷ 2` when `n` is one). A backend whose
leaves run asynchronously on a device (`CuTileKernels`) reports a matrix that is not
positive definite once, after the last leaf; `k` is then the first failing pivot of the
first failing leaf.
"""
function potrf_recursive!(A::AbstractMatrix, block_size::Integer=POTRF_BLOCK_SIZE; uplo::Char='L',
                          kernels::AbstractKernelBackend=DefaultKernels())
    uplo in ('L', 'U') || throw(ArgumentError("uplo must be 'L' or 'U', got '$uplo'"))
    block_size >= 1 || throw(ArgumentError("block_size must be at least 1"))
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("potrf_recursive!: A must be square, got $(size(A))"))
    leafkb = _leaf_kernels(kernels)
    bs = _potrf_block_size(leafkb, block_size)
    ctx = _potrf_context(leafkb, A, bs)
    _potrf_recursive!(A, bs, uplo, 0, kernels, 0, ctx)
    _potrf_finish!(leafkb, ctx)
    return A
end

# offset is where A starts in the matrix the caller passed, so a leaf's info
# becomes the order of the leading minor in the whole matrix. level is the
# recursion depth, 0 at the top, which is what LevelKernels selects on.
function _potrf_recursive!(A, block_size, uplo::Char, offset::Int,
                           kernels::AbstractKernelBackend, level::Int, ctx)
    n = size(A, 1)

    if n <= block_size
        _potrf_leaf!(_leaf_kernels(kernels), uplo, A, offset, ctx)
        return A
    end

    n1 = _rec_split(n)
    kb = kernels_at(kernels, level)

    A11 = @view A[1:n1, 1:n1]
    A22 = @view A[(n1 + 1):end, (n1 + 1):end]

    _potrf_recursive!(A11, block_size, uplo, offset, kernels, level + 1, ctx)

    # L21 = A21 * L11⁻ᵀ, then A22 -= L21 * L21ᵀ; or
    # U12 = U11⁻ᵀ * A12, then A22 -= U12ᵀ * U12
    P = uplo == 'L' ? (@view A[(n1 + 1):end, 1:n1]) : (@view A[1:n1, (n1 + 1):end])
    _potrf_panel!(kb, uplo, A11, P, offset, ctx)
    _potrf_update!(kb, uplo, P, A22)

    _potrf_recursive!(A22, block_size, uplo, offset + n1, kernels, level + 1, ctx)
    return A
end

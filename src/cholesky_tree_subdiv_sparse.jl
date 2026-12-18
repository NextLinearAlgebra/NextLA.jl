module RecursiveSparseCholesky

using LinearAlgebra, SparseArrays

export analyze_sparse_cholesky, cholesky_recursive_sparse

struct SparseCholeskyPlan
    ranges::Vector{UnitRange{Int}}
    active::BitMatrix
    colptr::Vector{Int}
    rowval::Vector{Int}
end

# Elimination-tree reach, adapted from test/ordering/symbolic_tiles.jl.
# Every predecessor reached from row j is a possible entry L[j, i].
function factor_tiles(A, width, blocks)
    n = size(A, 1)
    parent, ancestor = zeros(Int, n), zeros(Int, n)
    rows = rowvals(A)
    for j in 1:n
        for k in nzrange(A, j)
            i = rows[k]
            i >= j && break
            while i != 0 && i < j
                next = ancestor[i]
                ancestor[i] = j
                next == 0 && (parent[i] = j)
                i = next
            end
        end
    end
    active = falses(blocks, blocks)
    for b in 1:blocks
        active[b, b] = true
    end
    seen = zeros(Int, n)
    for j in 1:n
        block_row = cld(j, width)
        for k in nzrange(A, j)
            i = rows[k]
            i >= j && break
            while i != 0 && i < j && seen[i] != j
                seen[i] = j
                active[block_row, cld(i, width)] = true
                i = parent[i]
            end
        end
    end
    active
end

"""
    analyze_sparse_cholesky(A; tile_width=512)

Find the active lower tiles of the symbolic Cholesky factor, including fill.
Pass a symmetric sparse matrix in the desired order. Explicit stored zeros
are treated conservatively as part of the pattern. The plan can be reused
for symmetric inputs with the same CSC structure.
"""
function analyze_sparse_cholesky(A::SparseMatrixCSC; tile_width::Int=512)
    n = LinearAlgebra.checksquare(A)
    tile_width > 0 || throw(ArgumentError("tile_width must be positive"))
    issymmetric(A) || throw(ArgumentError("expected a symmetric sparse input"))
    ranges = [i:i + min(tile_width, n-i+1)-1 for i in 1:tile_width:n]
    SparseCholeskyPlan(ranges, factor_tiles(A, tile_width, length(ranges)),
                       Int.(A.colptr), Int.(rowvals(A)))
end

function check_pattern(A, plan)
    size(A) == (length(plan.colptr)-1, length(plan.colptr)-1) &&
        A.colptr == plan.colptr && rowvals(A) == plan.rowval ||
        throw(ArgumentError("input CSC structure differs from the symbolic plan"))
    issymmetric(A) || throw(ArgumentError("expected a symmetric sparse input"))
end

mutable struct KernelCounts
    potrf::Int
    trsm::Int
    gemm::Int
    syrk::Int
end
KernelCounts() = KernelCounts(0, 0, 0, 0)

factor_tile!(A) = cholesky!(Hermitian(A, :L))
solve_tile!(B, L) = BLAS.trsm!('R', 'L', 'T', 'N', 1.0, L, B)
update_tile!(C, X, Y) = BLAS.gemm!('N', 'T', -1.0, X, Y, 1.0, C)
update_diagonal!(C, X) = BLAS.syrk!('L', 'N', -1.0, X, 1.0, C)

@inline active_tile(mask::BitMatrix, i, j) = mask[i, j]
@inline active_tile(::Nothing, i, j) = true
@inline tile(A, ranges, i, j) = view(A, ranges[i], ranges[j])

function factor_range!(A, ranges, mask, counts, lo, hi)
    lo > hi && return
    if lo == hi
        factor_tile!(tile(A, ranges, lo, lo))
        counts.potrf += 1
        return
    end
    cut = lo + prevpow(2, hi-lo+1) ÷ 2 - 1
    factor_range!(A, ranges, mask, counts, lo, cut)

    # Compute L21 = A21 / L11'. Within each row tile, solve from left to
    # right. Each solved tile contributes to the remaining panel columns.
    for j in lo:cut
        diagonal = tile(A, ranges, j, j)
        for i in cut+1:hi
            active_tile(mask, i, j) || continue
            X = tile(A, ranges, i, j)
            solve_tile!(X, diagonal)
            counts.trsm += 1
            for k in j+1:cut
                active_tile(mask, k, j) && active_tile(mask, i, k) || continue
                update_tile!(tile(A, ranges, i, k), X, tile(A, ranges, k, j))
                counts.gemm += 1
            end
        end
    end

    # Update A22 with L21*L21'. An absent source makes a product zero.
    # The symbolic mask also lets us omit structurally empty destinations.
    for k in lo:cut, j in cut+1:hi
        active_tile(mask, j, k) || continue
        Y = tile(A, ranges, j, k)
        update_diagonal!(tile(A, ranges, j, j), Y)
        counts.syrk += 1
        for i in j+1:hi
            active_tile(mask, i, k) && active_tile(mask, i, j) || continue
            update_tile!(tile(A, ranges, i, j), tile(A, ranges, i, k), Y)
            counts.gemm += 1
        end
    end
    factor_range!(A, ranges, mask, counts, cut+1, hi)
end

function factor_work!(work, plan, skip_empty)
    mask = skip_empty ? plan.active : nothing
    counts = KernelCounts()
    factor_range!(work, plan.ranges, mask, counts, 1, length(plan.ranges))
    (; L=LowerTriangular(work), kernels=(; counts.potrf, counts.trsm, counts.gemm, counts.syrk))
end

"""
    cholesky_recursive_sparse(A[, plan]; skip_empty=true)

Prototype FP64 recursive Cholesky with dense backing storage. A must be a
symmetric sparse Float64 matrix. Returns the lower factor and kernel counts.
Set `skip_empty=false` for the same tiled algorithm with every tile enabled.
Supply a reusable plan, or pass `tile_width` when building a new plan.
"""
function cholesky_recursive_sparse(A::SparseMatrixCSC{Float64},
                                   plan::SparseCholeskyPlan; skip_empty::Bool=true)
    check_pattern(A, plan)
    factor_work!(Matrix(A), plan, skip_empty)
end

function cholesky_recursive_sparse(A::SparseMatrixCSC{Float64};
                                   tile_width::Int=512, skip_empty::Bool=true)
    cholesky_recursive_sparse(A, analyze_sparse_cholesky(A; tile_width); skip_empty)
end

end

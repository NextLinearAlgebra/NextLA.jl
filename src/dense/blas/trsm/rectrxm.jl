"""
    unified_rectrxm!(side, uplo, trans, alpha, func, A, B)

Unified recursive function for triangular matrix solve (TRSM) and multiply (TRMM) operations.

This function supports both solving triangular systems of equations and performing triangular matrix multiplications
using recursive algorithms that are cache-friendly and numerically stable.

# Arguments
- `side::Char`: Specifies the side of the operation ('L' for left, 'R' for right)
    - 'L': Left multiplication (A * B or inv(A) * B)
    - 'R': Right multiplication (B * A or B * inv(A))
- `uplo::Char`: Specifies the triangular part of the matrix to reference
    - 'U': Use the upper triangle
    - 'L': Use the lower triangle
- `trans::Char`: Specifies the transposition operation
    - 'N': No transpose
    - 'T': Transpose
    - 'C': Conjugate transpose
- `alpha::Number`: Scalar multiplier applied to the operation
- `func::Char`: Specifies the function type
    - 'S': Solve (TRSM, A * X = alpha * B)
    - 'M': Multiply (TRMM, Update B = alpha * A * B or alpha * B * A)
- `A::AbstractMatrix`: The triangular matrix
- `B::AbstractMatrix`: The matrix to multiply or solve for (modified in-place)

# Returns
- Updated matrix `B` after performing the specified operation

# Algorithm
Uses recursive divide-and-conquer approach that:
1. Partitions matrices into 2x2 block structure
2. Applies operations recursively on subblocks
3. Handles base cases with optimized kernel functions
4. Maintains numerical stability through careful ordering

# Implementation Notes
- The function modifies `B` in place for efficiency
- Uses different thresholds for TRSM (256) vs TRMM (16) operations
- Automatically handles transpose operations by adjusting matrix views
- Recursive partitioning adapts to matrix size for optimal performance

# Examples
```jldoctest
julia> using LinearAlgebra

julia> n = 1024;

julia> A = rand(n, n) + n * I;

julia> B = rand(n, 256);

julia> C = unified_rectrxm!('L', 'U', 'N', 1.0, 'M', A, copy(B));

julia> unified_rectrxm!('L', 'U', 'N', 1.0, 'S', A, C) ≈ B
true
```
"""
function unified_rectrxm!(
        side::Char,
        uplo::Char,
        trans::Char,
        alpha::Number,
        func::Char,
        A::AbstractMatrix,
        B::AbstractMatrix
    )
    return unified_rectrxm!(side, uplo, trans, 'N', alpha, func, A, B)
end

# The flags in upper case, checked: BLAS reads flag letters regardless of case (Reference BLAS LSAME).
function _trxm_flags(side::Char, uplo::Char, trans::Char, diag::Char, func::Char)
    side, uplo, trans, diag, func = uppercase(side), uppercase(uplo), uppercase(trans), uppercase(diag), uppercase(func)
    side in ('L', 'R') || throw(ArgumentError("side must be 'L' or 'R', got '$side'"))
    uplo in ('L', 'U') || throw(ArgumentError("uplo must be 'L' or 'U', got '$uplo'"))
    trans in ('N', 'T', 'C') || throw(ArgumentError("trans must be 'N', 'T' or 'C', got '$trans'"))
    diag in ('N', 'U') || throw(ArgumentError("diag must be 'N' or 'U', got '$diag'"))
    func in ('S', 'M') || throw(ArgumentError("func must be 'S' or 'M', got '$func'"))
    return side, uplo, trans, diag, func
end

"""
    unified_rectrxm!(side, uplo, trans, diag, alpha, func, A, B)

As above, with `diag` selecting whether `A` has a unit diagonal.

- `diag::Char`: `'N'` reads the stored diagonal, `'U'` treats it as all ones and
  never reads it, matching the BLAS convention.

The seven-argument form delegates here with `'N'`, so existing callers are
unaffected.
"""
function unified_rectrxm!(
        side::Char,
        uplo::Char,
        trans::Char,
        diag::Char,
        alpha::Number,
        func::Char,
        A::AbstractMatrix,
        B::AbstractMatrix
    )
    side, uplo, trans, diag, func = _trxm_flags(side, uplo, trans, diag, func)
    unitdiag = diag == 'U'
    threshold = _rec_mult_leafmax(A, B)  # Default threshold for TRMM operations
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("A must be square, got $(size(A, 1))×$(size(A, 2))"))
    size(B, side == 'L' ? 1 : 2) == n ||
        throw(DimensionMismatch("B must have $n $(side == 'L' ? "rows" : "columns") for this A, got $(size(B, 1))×$(size(B, 2))"))
    isempty(B) && return B

    # Handle transpose operations by adjusting matrix view and uplo flag
    if trans == 'T' || trans == 'C'
        A = (trans == 'T') ? transpose(A) : adjoint(A)
        uplo = (uplo == 'L') ? 'U' : 'L'
    end    
    
    # TRSM operations require different handling and larger threshold
    if func == 'S'
        threshold = 256  # Larger threshold for solve operations
        isone(alpha) || (B .= alpha .* B)  # Apply scaling before solve (a full pass over B, skipped for alpha == 1)
    end
    
    # Call recursive kernel; its Float16 leaves widen into reused buffers (_with_workspace)
    _with_workspace(() -> unified_rec(func, side, uplo, A, n, B, threshold; unitdiag=unitdiag))
    
    # TRMM operations apply scaling after multiplication
    if func == 'M' && !isone(alpha)
        B .= alpha .* B
    end
    
    return B
end

# The base case, with the kernels called at the element type they are given.
function _trxm_base!(func::Char, side::Char, uplo::Char, A::AbstractMatrix,
                     B::AbstractMatrix, unitdiag::Bool)
    if func == 'S'  # Solve operations (TRSM)
        if side == 'L' && uplo == 'L'
            LeftLowerTRSM!(A, B, unitdiag)
        elseif side == 'L' && uplo == 'U'
            LeftUpperTRSM!(A, B, unitdiag)
        elseif side == 'R' && uplo == 'L'
            RightLowerTRSM!(A, B, unitdiag)
        else
            RightUpperTRSM!(A, B, unitdiag)
        end
    else  # Multiply operations (TRMM)
        if side == 'L' && uplo == 'L'
            LeftLowerTRMM!(A, B, unitdiag)
        elseif side == 'L' && uplo == 'U'
            LeftUpperTRMM!(A, B, unitdiag)
        elseif side == 'R' && uplo == 'L'
            RightLowerTRMM!(A, B, unitdiag)
        else
            RightUpperTRMM!(A, B, unitdiag)
        end
    end
    return B
end

# Half precision accumulates in Float32 and is rounded once, on store.
#
# The kernels substitute and multiply in their argument's own type, so a Float16
# base case sums Float16 terms into a Float16 running value. Measured on a
# 128-wide lower-triangular solve, that is 0.0052 relative error against 0.00021
# for the same inputs worked in Float32 -- and it grows with the block, where the
# Float32 figure is flat at the rounding of Float16 storage. The operands are
# exactly as accurate either way; only the accumulation changes.
#
# vicki-development reached the same conclusion in dispatch_trsm!/dispatch_trmm!
# (src/rectrxm.jl), which promoted to Float32 around a vendor BLAS call. Those
# two go through wrappers.jl, which this repo does not take, so the promotion is
# done here around the portable kernels instead. It is the same treatment
# GEMM_ADD!/GEMM_SUB! give a Float16 destination.
#
# This costs two temporaries, for Float16 only. Every other element type reaches
# the kernels unchanged, which is why the method below dispatches on the type
# rather than branching inside the hot path.
#
# A transposed operand is widened through its parent and the transpose put back
# on the copy. For 'T' and 'C', unified_rectrxm! wraps A in Transpose/Adjoint and
# the recursion then takes views of that wrapper; broadcasting over a view of a
# transposed GPU array has no device method and falls back to scalar indexing.
# The parent, or the matching block of it, is a plain device array or view.
_widen32(A::AbstractMatrix) = Float32.(A)
_widen32(A::Transpose) = transpose(_widen32(parent(A)))
_widen32(A::Adjoint) = adjoint(_widen32(parent(A)))
_widen32(A::SubArray{<:Any,2,<:Transpose}) =
    transpose(_widen32(view(parent(parent(A)), reverse(parentindices(A))...)))
_widen32(A::SubArray{<:Any,2,<:Adjoint}) =
    adjoint(_widen32(view(parent(parent(A)), reverse(parentindices(A))...)))

function _trxm_base!(func::Char, side::Char, uplo::Char, A::AbstractMatrix{Float16},
                     B::AbstractMatrix{Float16}, unitdiag::Bool)
    A32 = _widen32(A)
    B32 = Float32.(B)
    _trxm_base!(func, side, uplo, A32, B32, unitdiag)
    B .= Float16.(B32)      # broadcast, so the copy back stays on the device
    return B
end

# Working memory reused within one call. The mixed-precision TRSM and Cholesky allocate the same
# temporaries (widened leaves, the partial product of an off-diagonal update, the widened block
# of an off-diagonal solve) at every level of the recursion. Inside _with_workspace, _scratch hands
# back one buffer per (call site, type, size, backend) instead; the buffers belong to the calling
# task and are dropped when the outermost call returns, so memory is not held between calls and
# concurrent tasks never share one. Outside it, _scratch is a plain allocation. A call site may use
# its buffer again only after its previous contents are no longer needed.
function _with_workspace(f)
    tls = task_local_storage()
    haskey(tls, :nextla_workspace) && return f()
    ws = Dict{Any,Any}()
    try
        return task_local_storage(f, :nextla_workspace, ws)
    finally
        foreach(_release!, values(ws))     # back to the backend's memory pool now, not at the next GC
    end
end

# Frees a workspace buffer early where the backend can (the CUDA extension: CUDA.unsafe_free!, which is
# stream-ordered, so kernels already queued on the buffer finish first). Elsewhere the GC frees it.
_release!(x) = nothing

function _scratch(like::AbstractArray, ::Type{T}, dims::Dims, site::Symbol) where {T}
    ws = get(task_local_storage(), :nextla_workspace, nothing)
    ws === nothing && return similar(like, T, dims)
    key = (site, T, dims, typeof(KernelAbstractions.get_backend(like)))
    return get!(() -> similar(like, T, dims), ws, key)
end

# A copy of X converted to T, in the call site's reused buffer.
_widened(X::AbstractMatrix, ::Type{T}, site::Symbol) where {T} = (W = _scratch(X, T, size(X), site); W .= X; W)

# The leaf solve and the update step of the solve recursion. These portable methods run on every
# backend; the CUDA extension adds cuBLAS methods (ext/cuda/rectrxm.jl), as the code of the
# mixed-precision paper does (vicki-development: dispatch_trsm! at the leaf, GEMM_SUB! through
# gemmEx!).
_rec_solve_leaf!(side, uplo, A, B, unitdiag) = _trxm_base!('S', side, uplo, A, B, unitdiag)
_rec_solve_update!(C, X, Y) = GEMM_SUB!(C, X, Y)
# The same for the multiply recursion: the leaf multiply, the update C += X*Y (GEMM_ADD! argument
# order), and the widest leaf the leaf method can take. The portable multiply kernels index one
# 16-row tile; the CUDA extension's cuBLAS leaf takes any size, so it raises the leaf to 256.
_rec_mult_leaf!(side, uplo, A, B, unitdiag) = _trxm_base!('M', side, uplo, A, B, unitdiag)
_rec_mult_update!(X, Y, C) = GEMM_ADD!(X, Y, C)
_rec_mult_leafmax(A, B) = 16

"""
    unified_rec(func, side, uplo, A, n, B, threshold; unitdiag=false)

Recursive kernel for unified triangular matrix operations.

This function implements the divide-and-conquer recursive algorithm that partitions
matrices into 2x2 block structure and applies the appropriate sequence of operations.

# Arguments
- `func::Char`: Operation type ('S' for solve, 'M' for multiply)
- `side::Char`: Operation side ('L' for left, 'R' for right)  
- `uplo::Char`: Triangular part ('U' for upper, 'L' for lower)
- `A::AbstractMatrix{T}`: Triangular coefficient matrix
- `n::Int`: Matrix dimension to process
- `B::AbstractMatrix{T}`: Target matrix (modified in-place)
- `threshold::Int`: Recursion base case threshold (default: 256)

# Algorithm
The recursion follows different orderings based on the operation type:
1. For forward substitution: A11 → GEMM → A22
2. For backward substitution: A22 → GEMM → A11
This ensures numerical stability and correctness of the triangular solve.
"""
function unified_rec(func::Char, side::Char, uplo::Char, A::AbstractMatrix{T}, n, B::AbstractMatrix{T}, threshold::Int=256; unitdiag::Bool=false) where T <: Union{AbstractFloat, Complex{<:AbstractFloat}}
    # src/dense/blas/trsm/trmm.jl's kernels index one TILE_DIM = 16 tile, so a multiply's base
    # case is valid only up to 16 rows: a larger one reads the wrong elements and
    # returns a silently wrong result (0.52 relative error at n = 64). Clamping here
    # covers every caller, not only unified_rectrxm!. A backend with a vendor leaf multiply raises
    # the limit through _rec_mult_leafmax.
    func == 'M' && (threshold = min(threshold, _rec_mult_leafmax(A, B)))
    # Base case: use optimized kernel functions for small matrices
    if n <= threshold
        func == 'S' && return _rec_solve_leaf!(side, uplo, A, B, unitdiag)
        return _rec_mult_leaf!(side, uplo, A, B, unitdiag)
    end

    # Determine partition size for optimal cache performance
    if isinteger(log2(n))
        mid = div(n, 2)
    else
        mid = 2 ^ floor(Int, log2(n))
    end
    mid_remainder = n - mid

    # Create 2x2 block partition of matrix A
    A11 = view(A, 1:mid, 1:mid)                    # Upper-left block
    A22 = view(A, mid+1:n, mid+1:n)                # Lower-right block  
    A21 = view(A, mid+1:n, 1:mid)                  # Lower-left block
    A12 = view(A, 1:mid, mid+1:n)                  # Upper-right block

    # Partition matrix B based on operation side
    if side == 'L'
        B1 = view(B, 1:mid, :)        # Upper block rows
        B2 = view(B, mid+1:n, :)      # Lower block rows
    else
        B1 = view(B, :, 1:mid)        # Left block columns
        B2 = view(B, :, mid+1:n)      # Right block columns
    end

    # Apply recursive algorithm with correct ordering for numerical stability
    # Different operation types require different orderings to maintain correctness
    if (side == 'L' && uplo == 'L' && func == 'S') || 
        (side == 'R' && uplo == 'U' && func == 'S') || 
        (side == 'L' && uplo == 'U' && func == 'M') || 
        (side == 'R' && uplo == 'L' && func == 'M')
        
        # Forward substitution ordering: A11 → GEMM → A22
        unified_rec(func, side, uplo, A11, mid, B1, threshold; unitdiag=unitdiag)
        
        # Apply rank-k update between recursive calls
        if side == 'L'
            if func == 'S'
                _rec_solve_update!(B2, A21, B1)  # B2 := B2 - A21 * B1
            else
                _rec_mult_update!(A12, B2, B1)  # B1 := B1 + A12 * B2
            end
        else
            if func == 'S'
                _rec_solve_update!(B2, B1, A12)  # B2 := B2 - B1 * A12
            else
                _rec_mult_update!(B2, A21, B1)  # B2 := B2 + A21 * B1
            end
        end
        
        unified_rec(func, side, uplo, A22, mid_remainder, B2, threshold; unitdiag=unitdiag)
    else
        # Backward substitution ordering: A22 → GEMM → A11
        unified_rec(func, side, uplo, A22, mid_remainder, B2, threshold; unitdiag=unitdiag)
        
        # Apply rank-k update between recursive calls
        if side == 'L'
            if func == 'S'
                _rec_solve_update!(B1, A12, B2)  # B1 := B1 - A12 * B2
            else
                _rec_mult_update!(A21, B1, B2)  # B2 := B2 + A21 * B1
            end
        else
            if func == 'S'
                _rec_solve_update!(B1, B2, A21)  # B1 := B1 - B2 * A21
            else
                _rec_mult_update!(B1, A12, B2)  # B1 := B1 + A12 * B2
            end
        end
        
        unified_rec(func, side, uplo, A11, mid, B1, threshold; unitdiag=unitdiag)
    end
end

export unified_rectrxm!
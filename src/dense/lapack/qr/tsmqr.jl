

"""
    tsmqr!(side, trans, m1, n1, m2, n2, k, ib, A1, A2, V, T, work)

Apply the orthogonal matrix Q (or Q^H) of `tsqrt!`, stored in compact WY form in V and T,
to the pair [A1; A2] from the left or [A1 A2] from the right. A1 and A2 are general matrices.

# Arguments
- `side`: Character indicating side of multiplication
  - 'L': Apply Q from the left (Q*[A1; A2] or Q^H*[A1; A2])
  - 'R': Apply Q from the right ([A1 A2]*Q or [A1 A2]*Q^H)
- `trans`: Character indicating whether to transpose Q  
  - 'N': Apply Q (no transpose)
  - 'C': Apply Q^H (conjugate transpose)
  - 'T': Same as 'C', also for complex types
- `m1`, `n1`: Dimensions of A1
- `m2`, `n2`: Dimensions of A2; n2 = n1 for side = 'L', m2 = m1 for side = 'R'
- `k`: Number of elementary reflectors (columns of V)
- `ib`: Block size for compact WY representation
- `A1`, `A2`: The matrices to transform (modified in-place)
- `V`: The reflector vectors, A2 after `tsqrt!`
- `T`: Block reflector coefficients from `tsqrt!`
- `work`: Workspace vector, at least ib*n1 long for side = 'L' and m1*ib for side = 'R'

# Algorithm
Each block of reflectors is applied as I - [I; V] * T * [I; V]^H.

The algorithm processes the reflectors in blocks of size ib, applying
each block using efficient matrix operations (parfb! routine).

# Input Validation  
Dimensions that are negative or do not match throw `ArgumentError`. Returns `nothing`.

# Notes
This is a core computational routine for applying orthogonal transformations
in blocked QR algorithms. The compact WY form enables efficient block updates.
"""
function tsmqr!(side::Char, trans::Char, m1::Integer, n1::Integer, m2::Integer, n2::Integer, k::Integer, ib::Integer,
    A1::AbstractMatrix{T}, A2::AbstractMatrix{T}, V::AbstractMatrix{T}, T_mat::AbstractMatrix{T}, work::AbstractVector{T}) where {T}
    side, trans = uppercase(side), uppercase(trans)

    # Input validation with descriptive error messages
    LinearAlgebra.LAPACK.chkside(side)
    LinearAlgebra.LAPACK.chktrans(trans)

    if m1 < 0
        throw(ArgumentError("m1 must be non-negative, got $m1"))
    end

    if n1 < 0
        throw(ArgumentError("n1 must be non-negative, got $n1"))
    end

    if m2 < 0 || (m2 != m1 && side == 'R')
        if side == 'R'
            throw(ArgumentError("For side='R', m2 must equal m1. Got m1=$m1, m2=$m2"))
        else
            throw(ArgumentError("m2 must be non-negative, got $m2"))
        end
    end

    if n2 < 0 || (n2 != n1 && side == 'L')
        if side == 'L'
            throw(ArgumentError("For side='L', n2 must equal n1. Got n1=$n1, n2=$n2"))
        else
            throw(ArgumentError("n2 must be non-negative, got $n2"))
        end
    end

    if k < 0
        throw(ArgumentError("k must be non-negative, got $k"))
    end

    if ib < 0
        throw(ArgumentError("ib must be non-negative, got $ib"))
    end

    # Clamp the number of reflectors to the available triangular dimension and
    # the storage provided by V and T. This mirrors LAPACK's behaviour of using
    # min(k, m1) (or min(k, n1)) when applying compact WY blocks.
    kmax = side == 'L' ? m1 : n1
    stored_k = min(size(V, 2), size(T_mat, 2))
    k = min(k, kmax, stored_k)

    # Quick return for degenerate cases
    if m1 == 0 || n1 == 0 || m2 == 0 || n2 == 0 || k == 0 || ib == 0
        return 
    end

    # Determine the order of applying blocks based on side and trans
    if (side == 'L' && trans != 'N') || (side == 'R' && trans == 'N')
        # Apply blocks forward: 1, ib+1, 2*ib+1, ...
        i1 = 1
        i3 = ib
        istop = k
    else
        # Apply blocks backward: ..., 2*ib+1, ib+1, 1
        i1 = (div(k-1,ib))*ib + 1
        i3 = -ib
        istop = 1
    end
    
    # Initialize indices for submatrices
    ic = 1
    jc = 1
    mi = m1
    ni = n1

    # Apply blocks of reflectors
    for i in i1:i3:istop
        kb = min(ib, k - i + 1)  # Size of current block

        if side == 'L'
            # Q is applied from the left: Q * [A1; A2]
            mi = m1 - i + 1
            ic = i
            # Workspace for this block: kb x ni
            W = reshape(@view(work[1:kb*ni]), kb, ni)
            parfb!('L', trans, 'F', 'C', mi, ni, m2, n2, kb, 0,
                   (@view A1[ic:ic+mi-1, jc:jc+ni-1]), (@view A2[1:m2, 1:n2]),
                   (@view V[1:m2, i:i+kb-1]), (@view T_mat[1:kb, i:i+kb-1]), W)
        else
            # Q is applied from the right: [A1 A2] * Q  
            ni = n1 - i + 1
            jc = i
            # Workspace for this block: mi x kb
            W = reshape(@view(work[1:mi*kb]), mi, kb)
            parfb!('R', trans, 'F', 'C', mi, ni, m2, n2, kb, 0,
                   (@view A1[ic:ic+mi-1, jc:jc+ni-1]), (@view A2[1:m2, 1:n2]),
                   (@view V[1:n2, i:i+kb-1]), (@view T_mat[1:kb, i:i+kb-1]), W)
        end
    end
end

"""
    tsmqr!(side, trans, A1, A2, V, T)
    
Apply the orthogonal matrix Q of `tsqrt!` to the pair [A1; A2] or [A1 A2].

This is a high-level interface that automatically determines dimensions and
allocates workspace.

# Arguments
- `side`: Character indicating multiplication side
  - 'L': Apply Q from left (Q*[A1; A2] or Q^H*[A1; A2])
  - 'R': Apply Q from right ([A1 A2]*Q or [A1 A2]*Q^H)
- `trans`: Character indicating transpose operation
  - 'N': Apply Q (no transpose)
  - 'C': Apply Q^H (conjugate transpose); 'T' does the same, also for complex types
- `A1`, `A2`: The matrices to transform (modified in-place)
- `V`: The reflector vectors, A2 after `tsqrt!`
- `T`: Block reflector coefficients from `tsqrt!`. The block size is `ib = size(T, 1)`.

# Returns
- `nothing`. `A1` and `A2` are transformed in place.

# Input Validation
- For side='L': n2 must equal n1 (same number of columns)
- For side='R': m2 must equal m1 (same number of rows)
- Block size ib = size(T, 1) must be positive
- Otherwise throws `ArgumentError`

# Algorithm
Applies the reflectors in blocks of ib with matrix-matrix products (parfb! routine).

# Examples
```jldoctest
using NextLA, LinearAlgebra

A1 = triu(rand(256, 256))
A2 = rand(1024, 256)
M = [A1; A2]
T = zeros(32, 256)

NextLA.tsqrt!(A1, A2, T)
C1 = rand(256, 1024)
C2 = rand(1024, 1024)
C = [C1; C2]

NextLA.tsmqr!('L', 'C', C1, C2, A2, T)  # [C1; C2] := Qᴴ * [C1; C2]
[C1; C2] ≈ qr(M).Q' * C

# output

true
```
"""
function tsmqr!(side::Char, trans::Char, A1::AbstractMatrix{T}, A2::AbstractMatrix{T}, 
               V::AbstractMatrix{T}, T_matrix::AbstractMatrix{T}) where {T}
    side, trans = uppercase(side), uppercase(trans)
    m1, n1 = size(A1)
    m2, n2 = size(A2)
    ib, k = size(T_matrix)
    
    # Validate input dimensions
    if side == 'L' && n2 != n1
        throw(ArgumentError("For side='L', A1 and A2 must have same number of columns. Got n1=$n1, n2=$n2"))
    elseif side == 'R' && m2 != m1
        throw(ArgumentError("For side='R', A1 and A2 must have same number of rows. Got m1=$m1, m2=$m2"))
    end
    
    if ib <= 0
        throw(ArgumentError("Block size ib must be positive, got $ib"))
    end
    
    if k > size(T_matrix, 2)
        throw(ArgumentError("Number of reflectors k ($k) exceeds T matrix columns ($(size(T_matrix, 2)))"))
    end
    
    # Determine workspace requirements and allocate
    if side == 'L'
        work_size = ib * max(n1, n2)
    else
        work_size = m1 * ib
    end
    work = similar(A1, work_size)
    
    # Call the core computational routine
    tsmqr!(side, trans, m1, n1, m2, n2, k, ib, A1, A2, 
          V, T_matrix, work)
end

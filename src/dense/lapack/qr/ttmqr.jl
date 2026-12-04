function ttmqr!(side::Char, trans::Char, m1::Integer, n1::Integer, m2::Integer, n2::Integer, k::Integer, ib::Integer, A1::AbstractMatrix{T}, A2::AbstractMatrix{T}, V::AbstractMatrix{T}, T_mat::AbstractMatrix{T}, work::AbstractVector{T}) where {T}
    side, trans = uppercase(side), uppercase(trans)   # flags in either case, as BLAS and LAPACK take them
    # check input arguments
    if side != 'L' && side != 'R'
        throw(ArgumentError("illegal value of side"))
    end

    if trans != 'N' && trans != 'C' && trans != 'T'
        throw(ArgumentError("illegal value of trans"))
    end

    if m1 < 0 
        throw(ArgumentError("illegal value of m1"))
    end

    if n1 < 0
        throw(ArgumentError("illegal value of n1"))
    end

    if (m2 < 0) || (m2 != m1 && side == 'R')
        throw(ArgumentError("illegal value of m2"))
    end

    if (n2 < 0) || (n2 != n1 && side == 'L')
        throw(ArgumentError("illegal value of n2"))
    end

    if (k < 0)
        throw(ArgumentError("illegal value of k"))
    end
    # Clamp k to the applicable dimension for rectangular tiles
    kmax = side == 'L' ? m1 : n1
    k = min(k, kmax)

    if ib < 0
        throw(ArgumentError("illegal value of ib"))
    end

    # quick return
    if m1 == 0 || n1 == 0 || m2 == 0 || n2 == 0 || k == 0 || ib == 0
        return
    end

    if (side == 'L' && trans != 'N') || (side == 'R' && trans == 'N')
        i1 = 1  # Starting from 1 in Julia (0 in C)
        i3 = ib
    else
        i1 = div(k-1, ib) * ib + 1  # Convert from 0-based to 1-based indexing
        i3 = -ib
    end  

    # Main loop - replicate PLASMA's condition: i > -1 && i < k
    i = i1
    while i >= 1 && i <= k
        kb = min(ib, k-i+1)
        ic = 1
        jc = 1
        mi = m1
        ni = n1
        mi2 = m2
        ni2 = n2
        l = 0

        if side == 'L'
            # Apply from left on the current block rows
            mi = kb
            mi2 = min(i + kb - 1, m2)
            ic = i
            l = min(kb, max(0, m2 - i + 1))   # PLASMA core_zttmqr's min(kb, max(0, M2-i)) with i 0-based
            # Workspace as kb x ni
            W = reshape(@view(work[1:kb*ni]), kb, ni)
            parfb!('L', trans, 'F', 'C', mi, ni, mi2, ni2, kb, l,
            (@view A1[ic:ic+mi-1, jc:jc+ni-1]),
            (@view A2[1:mi2, 1:ni2]),
            (@view V[1:m2, i:i+kb-1]),
            (@view T_mat[1:kb, i:i+kb-1]),
            W)
        else
            # Apply from right on the current block columns
            ni = kb
            ni2 = min(i + kb - 1, n2)
            jc = i
            l = min(kb, max(0, n2 - i + 1))   # PLASMA core_zttmqr's min(kb, max(0, N2-i)) with i 0-based
            # Workspace as mi x kb
            W = reshape(@view(work[1:mi*kb]), mi, kb)
            parfb!('R', trans, 'F', 'C', mi, ni, mi2, ni2, kb, l,
                   (@view A1[ic:ic+mi-1, jc:jc+ni-1]),
                   (@view A2[1:mi2, 1:ni2]),
                   (@view V[1:n2, i:i+kb-1]),
                   (@view T_mat[1:kb, i:i+kb-1]),
                   W)
        end
        
        i += i3
    end
end

"""
    ttmqr!(side, trans, A1, A2, V, T)
    
Helper function for triangular-trapezoidal matrix transformation.

# Arguments
- `side`: 'L' (left) or 'R' (right)
- `trans`: 'N' (no transpose) or 'C' (conjugate transpose)  
- `A1`: Upper triangular matrix to be updated
- `A2`: Trapezoidal matrix to be updated
- `V`: Reflector vectors matrix
- `T`: Block reflector matrix. The block size is `ib = size(T, 1)`.

# Returns
- `nothing`. `A1` and `A2` are transformed in place.

# Examples
```jldoctest
julia> using LinearAlgebra

julia> A1 = triu(rand(256, 256)); A2 = triu(rand(256, 256)); M = [A1; A2];

julia> T = zeros(32, 256); NextLA.ttqrt!(A1, A2, T);

julia> C1 = rand(256, 1024); C2 = rand(256, 1024); C = [C1; C2];

julia> NextLA.ttmqr!('L', 'C', C1, C2, A2, T);   # [C1; C2] := Qᴴ * [C1; C2]

julia> [C1; C2] ≈ qr(M).Q' * C
true
```
"""
function ttmqr!(side::Char, trans::Char, A1::AbstractMatrix{T}, A2::AbstractMatrix{T},
         V::AbstractMatrix{T}, T_matrix::AbstractMatrix{T}) where T
    side, trans = uppercase(side), uppercase(trans)   # flags in either case, as BLAS and LAPACK take them
    m1, n1 = size(A1)
    m2, n2 = size(A2)
    ib = size(T_matrix, 1)
    # Number of reflectors = min of T columns, the applicable dimension,
    # and the actual reflector columns stored in V.
    # For rectangular tiles, ttqrt! produces min(m, n) reflectors, which may
    # be less than the T tile width.
    kmax = side == 'L' ? m1 : n1
    k = min(size(T_matrix, 2), kmax, size(V, 2))

    # Workspace size follows parfb!/TPMQRT requirements
    # - Left: W is (ib x n1) at most
    # - Right: W is (m1 x ib) at most
    work_size = side == 'L' ? ib * n1 : m1 * ib
    work = similar(A1, work_size)

    ttmqr!(side, trans, m1, n1, m2, n2, k, ib, A1, A2,
        V, T_matrix, work)
end

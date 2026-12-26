_larfb_vendor!(side, trans, m, n, k, V, T_mat, C, work) = false

"""
    larfb!(side, trans, direct, storev, m, n, k, v, ldv, t, c, work)

Apply the block reflector H or its conjugate transpose H^H to the m-by-n matrix C, from the left or the right.
Only forward, columnwise reflectors are implemented.

# Arguments
- `side`:
    - 'L': apply H or H^H from the left
    - 'R': apply H or H^H from the right
- `trans`:
    - 'N': apply H
    - 'C': apply H^H; 'T' does the same, also for complex types
- `direct`: how H is formed from the elementary reflectors
    - 'F': H = H(1) H(2) ... H(k) (Forward); the only value implemented
    - 'B': H = H(k) ... H(2) H(1) (Backward); not implemented, throws `ArgumentError`
- `storev`: how the vectors of the elementary reflectors are stored
    - 'C': columnwise; the only value implemented
    - 'R': rowwise; not implemented, throws `ArgumentError`
- `m`, `n`: the numbers of rows and columns of C
- `k`: the number of elementary reflectors
- `v`: the reflector vectors, m-by-k for side = 'L' and n-by-k for side = 'R'
- `ldv`: not used
- `t`: the upper triangular k-by-k factor of the block reflector
- `c`: the m-by-n matrix, overwritten by H*C, H^H*C, C*H or C*H^H
- `work`: workspace, at least n-by-k for side = 'L' and m-by-k for side = 'R'
"""
function larfb!(side::Char, trans::Char, direct::Char, storev::Char, m::Integer, n::Integer, k::Integer, V::AbstractMatrix{T}, ldv::Integer, T_mat::AbstractMatrix{T}, C::AbstractMatrix{T}, work::AbstractMatrix{T}) where {T}
    side, trans, direct, storev = uppercase(side), uppercase(trans), uppercase(direct), uppercase(storev)
    if m <= 0 || n <= 0 || k <= 0
        return
    end

    if storev != 'C' || direct != 'F'
        throw(ArgumentError("larfb! currently supports only forward, columnwise reflectors"))
    end

    LinearAlgebra.LAPACK.chkside(side)
    LinearAlgebra.LAPACK.chktrans(trans)

    _larfb_vendor!(side, trans, m, n, k, V, T_mat, C, work) && return

    Tzero = zero(T)
    one = oneunit(T)

    if side == 'L'
        W = @view work[1:n, 1:k]
        fill!(W, Tzero)

        C1 = @view C[1:k, :]

        V1 = UnitLowerTriangular(@view V[1:k, 1:k])
        Tblock = UpperTriangular(@view T_mat[1:k, 1:k])

        # W := C1^H  (conjugate transpose)
        W .= conj.(transpose(C1))

        # W := W * V1
        LinearAlgebra.rmul!(W, V1)

        if m > k
            C2 = @view C[k+1:m, :]
            V2 = @view V[k+1:m, 1:k]
            # W += C2' * V2
            LinearAlgebra.mul!(W, adjoint(C2), V2, one, one)
        end

        if trans == 'N'
            # W := W * T'
            LinearAlgebra.rmul!(W, adjoint(Tblock))
        else
            # W := W * T
            LinearAlgebra.rmul!(W, Tblock)
        end

        if m > k
            C2 = @view C[k+1:m, :]
            V2 = @view V[k+1:m, 1:k]
            # C2 -= V2 * W'
            LinearAlgebra.mul!(C2, Base.unalias(C2, V2), adjoint(W), -one, one)
        end

        # W := W * V1'
        LinearAlgebra.rmul!(W, adjoint(V1))

        # C1 -= W^H  (conjugate transpose)
        C1 .-= conj.(transpose(W))
    else
        W = @view work[1:m, 1:k]
        fill!(W, Tzero)

        C1 = @view C[:, 1:k]

        V1 = UnitLowerTriangular(@view V[1:k, 1:k])
        Tblock = UpperTriangular(@view T_mat[1:k, 1:k])

        # W := C1
        W .= C1

        # W := W * V1
        LinearAlgebra.rmul!(W, V1)

        if n > k
            C2 = @view C[:, k+1:n]
            V2 = @view V[k+1:n, 1:k]
            # W += C2 * V2
            LinearAlgebra.mul!(W, C2, V2, one, one)
        end

        if trans == 'N'
            # W := W * T
            LinearAlgebra.rmul!(W, Tblock)
        else
            # W := W * T'
            LinearAlgebra.rmul!(W, adjoint(Tblock))
        end

        if n > k
            C2 = @view C[:, k+1:n]
            V2 = @view V[k+1:n, 1:k]
            # C2 -= W * V2'
            LinearAlgebra.mul!(C2, W, adjoint(V2), -one, one)
        end

        # W := W * V1'
        LinearAlgebra.rmul!(W, adjoint(V1))

        # C1 -= W
        C1 .-= W
    end
end 

"""
    larfb!(side, trans, direct, storev, V, T, C)

Apply a block reflector H or its conjugate transpose H^H to a matrix C.

This is a high-level interface that automatically computes required dimensions
and allocates workspace for the block reflector application.

The block reflector H has the form:
H = I - V * T * V^H

where V contains k elementary reflector vectors and T is an upper triangular
block reflector coefficient matrix.

# Arguments
- `side`: Character specifying which side to apply the reflector
  - 'L': Apply H from the left (H*C or H^H*C)  
  - 'R': Apply H from the right (C*H or C*H^H)
- `trans`: Character specifying which form to apply
  - 'N': Apply H (no conjugate transpose)
  - 'C': Apply H^H (conjugate transpose); 'T' does the same, also for complex types
- `direct`: Character indicating how H is formed from elementary reflectors
  - 'F': H = H(1) H(2) ... H(k) (Forward); the only value implemented
  - 'B': H = H(k) ... H(2) H(1) (Backward); not implemented, throws `ArgumentError`
- `storev`: Character indicating how reflector vectors are stored in V
  - 'C': Reflector vectors stored columnwise in V; the only value implemented
  - 'R': Reflector vectors stored rowwise in V; not implemented, throws `ArgumentError`
- `V`: Matrix containing the elementary reflector vectors
- `T`: Upper triangular k×k matrix with block reflector coefficients
- `C`: m×n matrix to be transformed in-place

# Algorithm
Applies the block reflector efficiently by:
1. Computing W = C^H * V (or W = C * V for right multiplication)  
2. Multiplying by the triangular matrix T: W := W * T (or W * T^H)
3. Applying rank-k update: C := C - V * W^H (or C - W * V^H)

# Examples
```jldoctest
using NextLA, LinearAlgebra

A = rand(1024, 128)
V = copy(A)
T = zeros(128, 128)

NextLA.geqrt!(V, T)  # one block of 128 reflectors
C = rand(1024, 1024)
C0 = copy(C)

NextLA.larfb!('L', 'C', 'F', 'C', V, T, C)  # C := Qᴴ * C
C ≈ qr(A).Q' * C0

# output

true
```
"""
function larfb!(side::Char, trans::Char, direct::Char, storev::Char, V::AbstractMatrix{T}, T_mat::AbstractMatrix{T}, C::AbstractMatrix{T}) where {T}
    side, trans, direct, storev = uppercase(side), uppercase(trans), uppercase(direct), uppercase(storev)
    # Determine dimensions
    m, n = size(C)
    k = size(T_mat, 1)
    
    # Set leading dimensions
    ldv = size(V, 1) 
    
    # Allocate workspace: LAPACK convention is (ldwork, k) where ldwork=n (L) or m (R)
    if side == 'L'
        work = similar(C, n, k)
    else
        work = similar(C, m, k)
    end
    
    # Call the underlying kernel
    larfb!(side, trans, direct, storev, m, n, k, V, ldv, T_mat, C, work)
end
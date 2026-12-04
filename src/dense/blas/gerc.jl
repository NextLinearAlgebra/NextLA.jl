"""
    gerc!(alpha, x, y, A)

Perform the rank-1 update: A := A + alpha * x * y^H

This function computes a rank-1 update to the matrix A using the outer product
of vectors x and y, scaled by the scalar alpha. The operation performed is:
A[i,j] := A[i,j] + alpha * x[i] * conj(y[j])

This is the complex version of the rank-1 update (GER Complex), where the 
conjugate of y is used in the outer product.

# Arguments
- `alpha`: Scalar multiplier for the rank-1 update
- `x`: Vector of length m (first dimension)
- `y`: Vector of length n (second dimension)  
- `A`: m×n matrix to be updated in-place

# Algorithm
The update is one broadcast, so it runs on GPU arrays. It returns early when
`alpha == 0` or `A` is empty.

# Input Validation
- The lengths of `x` and `y` must match the rows and columns of `A`; otherwise
  it throws `ArgumentError`.
- `alpha`, `x`, `y` and `A` must share one element type.

# Examples
```jldoctest
julia> x = rand(ComplexF64, 1024); y = rand(ComplexF64, 1024);

julia> A = rand(ComplexF64, 1024, 1024); A0 = copy(A);

julia> NextLA.gerc!(2.0 + 1.0im, x, y, A);   # alpha must have the element type of A

julia> A ≈ A0 + (2.0 + 1.0im) * x * y'
true
```
"""
function gerc!(alpha::T, x::AbstractVector{T}, y::AbstractVector{T}, A::AbstractMatrix{T}) where {T}
    m, n = size(A)

    # Input validation with descriptive error messages
    if length(x) != m
        throw(ArgumentError("Vector x length ($(length(x))) must match matrix row dimension ($m)"))
    end
    
    if length(y) != n
        throw(ArgumentError("Vector y length ($(length(y))) must match matrix column dimension ($n)"))
    end

    # Early return for degenerate cases
    if m == 0 || n == 0 || alpha == zero(T)
        return A
    end

    # Rank-1 update: A := A + alpha * x * y^H (GPU-agnostic: broadcast instead of scalar indexing)
    # y' is adjoint (conjugate transpose), so y'[1,j] = conj(y[j])
    A .+= alpha .* (x .* y')
end

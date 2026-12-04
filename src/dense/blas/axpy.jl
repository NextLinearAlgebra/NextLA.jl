function axpy!(a::T, x::AbstractVector{T}, y::AbstractVector{T}) where {T}
    n = length(x)

    if n <= 0
        return y
    end

    if abs(real(a)) + abs(imag(a)) == zero(eltype(x))
        return y
    end

    # Broadcast is GPU-agnostic (no scalar indexing)
    y .= y .+ a .* x
    return y
end
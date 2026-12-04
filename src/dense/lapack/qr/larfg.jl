# Float16 squares leave Float16's range (entries below about 2e-4 underflow, column norms above 256
# overflow), so a Float16 reflector sums its squares in Float32 and rounds β once.
@inline _hh_acc(::Type{Float16}) = Float32
@inline _hh_acc(::Type{R}) where {R} = R

# β = -sign(αr) ‖[α; x]‖ from α's parts and ‖x‖² (in the type _hh_acc gives), rounded to αr's type.
@inline function _hh_beta(alphar::R, alphai::R, xnorm_sq) where {R}
    W = typeof(xnorm_sq)
    return R(-copysign(sqrt(W(alphar)^2 + W(alphai)^2 + xnorm_sq), W(alphar)))
end

# τ = (β - αr)/β and 1/(α - β) for a real reflector, in the type _hh_acc gives: in Float16, |α - β| can
# exceed floatmax or fall below 1/floatmax.
@inline _hh_tau(beta::R, alphar::R) where {R} = (W = _hh_acc(R); R((W(beta) - W(alphar)) / W(beta)))
@inline _hh_rcp(alpha::R, beta::R) where {R} = (W = _hh_acc(R); Base.one(W) / (W(alpha) - W(beta)))

"""
    larfg!(n, alpha, x, incx, tau)

Generate an elementary reflector H such that:
H * [alpha; x] = [beta; 0]

where H = I - tau * v * v^H, v = [1; x/scale], and beta = -sign(alpha) * ||[alpha; x]||

This routine generates a complex elementary Householder reflector H of order n,
such that when applied to the vector [alpha; x], it zeros out the x portion
and produces [beta; 0] where beta has the same magnitude as the original vector.

# Arguments  
- `n`: Order of the reflector (length of full vector [alpha; x])
- `alpha`: Scalar element, the first component of the vector
- `x`: Vector of length n-1, remaining components of the vector  
- `incx`: Ignored; all of `x` is used with unit stride (kept for the LAPACK calling sequence)
- `tau`: Output scalar factor for the reflector

# Returns
- `alpha`: Modified to contain beta (the new first component)
- `tau`: Scalar factor such that H = I - tau * v * v^H

# Algorithm
The algorithm handles potential under/overflow carefully by scaling when
necessary. The reflector is chosen so that the reflection introduces no
unnecessary amplification of round-off errors.

Special cases:
- If x = 0 and imag(alpha) = 0, then tau = 0 (no reflection needed)
- If n ≤ 1, then tau = 0 (trivial case)

# Mathematical Details
For the elementary reflector H = I - tau * v * v^H where v = [1; u]:
- tau = (beta - alpha) / beta for real case
- tau = (beta - Re(alpha))/beta - i*Im(alpha)/beta for complex case  
- The vector u replaces x on output

# Note
This is a low-level LAPACK-style computational routine. Input validation
should be performed by higher-level interfaces.

# Examples
```jldoctest
julia> alpha = rand(); x = rand(1023); y = [alpha; x];

julia> beta, tau = NextLA.larfg!(1024, alpha, x, 1, 0.0);   # x now holds v[2:end]

julia> v = [1; x];

julia> y - tau * v * (v' * y) ≈ [beta; zeros(1023)]   # H * y = [beta; 0]
true
```
"""
function larfg!(n::Integer, alpha::T, x::AbstractVector{T}, incx::Integer, tau::T) where {T}
    one = oneunit(eltype(alpha))
    zero0 = zero(eltype(alpha)) 
    
    if n <= 1
        tau = zero0
        return alpha, tau
    end

    xnorm = norm(x, 2)

    alphr = real(alpha)
    alphi = imag(alpha)


    if xnorm == zero0 && alphi == zero0
        tau = zero0
    else
        # Compute beta = -sign(alphr) * ||[alpha, x]||
        beta = _hh_beta(alphr, alphi, _hh_acc(typeof(alphr))(xnorm)^2)
        # Machine parameters for safe scaling
        safmin = lamch(eltype(alphr), 'S') / eltype(alphr)(lamch(eltype(alphr), 'E'))   # lamch 'E' is Float64 for Float16/Float32
        rsafmn = one / safmin
        knt = 0

        if abs(beta) < safmin
            # xnorm, beta may be inaccurate due to underflow; scale and recompute
            while abs(beta) < safmin
                knt += 1
                x .*= rsafmn
                beta *= rsafmn
                alphr *= rsafmn  
                alphi *= rsafmn
                alpha *= rsafmn
            end                

            # Recompute with scaled values
            xnorm = norm(x, 2)
            if T <: Complex
                alpha = alphr + im * alphi
            end
            beta = _hh_beta(alphr, alphi, _hh_acc(typeof(alphr))(xnorm)^2)
        end
        
        # Compute tau based on number type
        if T <: Complex
            tau = (beta - alphr) / beta - im * alphi / beta 
        else
            tau = _hh_tau(beta, alphr)
        end
        
        # Scale x to form the reflector vector
        x .*= (T <: Complex ? one / (alpha - beta) : _hh_rcp(alpha, beta))
        
        # Scale beta back if we scaled up
        for j in 1:knt
            beta *= safmin
        end

        alpha = beta
    end

    return alpha, tau
end

"""
    larfg!(alpha, x, incx, tau) -> (alpha, tau)

Generate an elementary reflector H such that H * [alpha; x] = [beta; 0].

This is a short form of `larfg!(n, alpha, x, incx, tau)` with `n = length(x) + 1`.
It computes a Householder reflector H = I - tau * v * v^H with v = [1; x_out].

# Arguments
- `alpha`: First component of the vector
- `x`: Remaining components; overwritten with v[2:end]
- `incx`: Ignored; all of `x` is used with unit stride
- `tau`: Input scalar; its value is not used

# Returns  
- `alpha`: The new first component (beta)
- `tau`: Scalar factor of the elementary reflector

If `x` is empty, `alpha` is returned unchanged and `tau` is zero.

# Examples
```jldoctest
julia> alpha = rand(); x = rand(1023); y = [alpha; x];

julia> beta, tau = NextLA.larfg!(alpha, x, 1, 0.0);   # x now holds v[2:end]

julia> v = [1; x];

julia> y - tau * v * (v' * y) ≈ [beta; zeros(1023)]   # H * y = [beta; 0]
true
```

# Mathematical Background
Creates H such that H * [alpha; x] = [beta; 0; 0; ...] with
beta = -sign(real(alpha)) * ||[alpha; x]||. The sign is chosen to avoid
cancellation. On return, `x` holds v[2:end].
"""
function larfg!(alpha::T, x::AbstractVector{T}, incx::Integer, tau::T) where {T}
    n = length(x) + 1
    
    alpha_out, tau_out = larfg!(n, alpha, x, incx, tau)

    return alpha_out, tau_out
end
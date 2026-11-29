# Kernel: single work item runs full sequential QR (larfg + larf inlined)
# unsafe_indices=true: no @index(Global) needed for single work-item
@kernel unsafe_indices=true function geqr2_kernel!(A, tau, work, m::Int, n::Int)
    @uniform k = min(m, n)
    @uniform T = eltype(A)
    # Avoid oneunit/zero - for Complex they can emit @_j_const_1 (im) which oneAPI SPIR-V rejects
    @uniform one = T <: Complex ? Complex(Base.one(real(T)), Base.zero(real(T))) : oneunit(T)
    @uniform zero0 = T <: Complex ? Complex(Base.zero(real(T)), Base.zero(real(T))) : zero(T)

    for i in 1:k
        len = m - i + 1  # length of column i
        if len <= 1
            @inbounds tau[i] = zero0
            continue
        end

        # --- larfg: generate reflector for column i ---
        alpha = @inbounds A[i, i]
        alphar = real(alpha)
        alphai = imag(alpha)
        xnorm_sq = zero(_hh_acc(real(T)))   # Float32 for Float16 (B37)
        for p in 1:len-1
            vp = @inbounds A[i+p, i]
            xnorm_sq += _hh_acc(real(T))(real(vp))^2 + _hh_acc(real(T))(imag(vp))^2
        end

        if iszero(xnorm_sq) && alphai == zero(real(T))
            @inbounds tau[i] = zero0
            continue
        end

        beta = _hh_beta(alphar, alphai, xnorm_sq)
        tau_val = if T <: Complex
            # Avoid global `im` - oneAPI SPIR-V rejects addrspacecast of @_j_const_1.
            # Use Base.Complex(re, im) to avoid T(...) which KA may treat as calling a value.
            re = (beta - alphar) / beta
            im_part = -alphai / beta
            Complex(re, im_part)
        else
            _hh_tau(beta, alphar)
        end
        # Avoid complex division - it can emit @_j_const_1. Use explicit 1/z = conj(z)/abs2(z)
        denom = alpha - beta
        dr, di = real(denom), imag(denom)
        abs2_d = dr * dr + di * di
        scale = T <: Complex ? Complex(dr / abs2_d, -di / abs2_d) : _hh_rcp(alpha, beta)

        for p in 1:len-1
            @inbounds A[i+p, i] *= scale
        end
        @inbounds A[i, i] = beta
        @inbounds tau[i] = tau_val

        # --- larf: apply H(i)^H to A(i:m, i+1:n) from the left ---
        if i < n
            alpha_saved = beta
            @inbounds A[i, i] = one

            nr, nc = len, n - i
            # w = C^H * v  (v = column i)
            # Use Complex(real(x),-imag(x)) instead of conj(x) to avoid @_j_const_1 for oneAPI
            for j in 1:nc
                wj = zero0
                for p in 1:nr
                    ap = @inbounds A[i+p-1, i+j]
                    ac = @inbounds A[i+p-1, i]
                    wj += Complex(real(ap), -imag(ap)) * ac
                end
                @inbounds work[j] = wj
            end
            # C := C - conj(tau) * v * w^H  (apply H^H from left)
            tau_conj = T <: Complex ? Complex(real(tau_val), -imag(tau_val)) : tau_val
            for j in 1:nc
                wj = @inbounds work[j]
                wc_conj = T <: Complex ? Complex(real(wj), -imag(wj)) : wj
                for p in 1:nr
                    @inbounds A[i+p-1, i+j] -= tau_conj * @inbounds A[i+p-1, i] * wc_conj
                end
            end

            @inbounds A[i, i] = alpha_saved
        end
    end
end

"""
    geqr2!(m, n, A, tau, work)

Compute unblocked QR factorization of an m-by-n matrix A using Householder reflectors.
The matrix A is overwritten with the Q and R factors.

# Arguments
- `m`: Number of rows in matrix A
- `n`: Number of columns in matrix A  
- `A`: Input matrix (m × n), modified in place to contain Q and R factors
- `tau`: Output vector of scalar factors (length min(m,n))
- `work`: Workspace vector (length n)

Returns `nothing`. Negative `m` or `n` throws `ArgumentError`.

# Algorithm
Uses Householder reflectors H(i) to zero out elements below the diagonal.
For each column i, generates H(i) and applies it to remaining columns.

Implemented as a KernelAbstractions kernel (single work item), runs on any KA backend
(CPU, CUDA, ROCm, oneAPI, Metal) without CPU copies.
"""
function geqr2!(m::Integer, n::Integer, A::AbstractMatrix{T}, tau::AbstractVector{T}, work::AbstractVector{T}) where {T}
    if m < 0
        throw(ArgumentError("illegal value of m: $m"))
    end
    if n < 0
        throw(ArgumentError("illegal value of n: $n"))
    end
    if m == 0 || n == 0
        return
    end

    backend = KernelAbstractions.get_backend(A)
    geqr2_kernel!(backend, 1)(A, tau, work, m, n, ndrange=1)
    KernelAbstractions.synchronize(backend)
end

"""
    geqr2!(A, tau)
    
Helper function for unblocked QR factorization using Householder reflectors.
Allocates the workspace and calls `geqr2!(m, n, A, tau, work)`.

# Arguments  
- `A`: Input matrix (m × n), modified in place to contain Q and R factors
- `tau`: Output vector of scalar factors (length min(m,n)), filled in place

# Returns
- `nothing`. The results are in `A` and `tau`.

# Examples
```jldoctest
julia> using LinearAlgebra

julia> A = rand(1024, 256); F = copy(A); tau = zeros(256);

julia> NextLA.geqr2!(F, tau);

julia> G = LinearAlgebra.QR(F, tau);   # same storage as LAPACK geqr2

julia> G.Q * G.R ≈ A
true
```
"""
function geqr2!(A::AbstractMatrix{T}, tau::AbstractVector{T}) where {T}
    m, n = size(A)
    work = similar(A, n)
    geqr2!(m, n, A, tau, work)
end

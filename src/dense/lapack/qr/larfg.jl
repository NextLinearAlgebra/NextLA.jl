@inline _hh_acc(::Type{Float16}) = Float32
@inline _hh_acc(::Type{R}) where {R} = R

@inline function _hh_beta(alphar::R, alphai::R, xnorm_sq) where {R}
    W = typeof(xnorm_sq)
    return R(-copysign(sqrt(W(alphar)^2 + W(alphai)^2 + xnorm_sq), W(alphar)))
end

@inline _hh_tau(beta::R, alphar::R) where {R} = (W = _hh_acc(R); R((W(beta) - W(alphar)) / W(beta)))
@inline _hh_rcp(alpha::R, beta::R) where {R} = (W = _hh_acc(R); Base.one(W) / (W(alpha) - W(beta)))

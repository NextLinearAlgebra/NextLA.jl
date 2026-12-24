struct TransposedMixedPrec{T, M <: AbstractMixedPrec{T}} <: AbstractMixedPrec{T}
    parent::M
end

Base.transpose(A::AbstractMixedPrec) = TransposedMixedPrec(A)
Base.transpose(A::TransposedMixedPrec) = parent(A)
Base.adjoint(A::AbstractMixedPrec) = transpose(A)

Base.parent(A::TransposedMixedPrec) = A.parent
Base.size(A::TransposedMixedPrec) = reverse(size(parent(A)))

Base.getindex(A::TransposedMixedPrec, i::Int, j::Int) = parent(A)[j, i]

reconstruct_matrix(A::TransposedMixedPrec) = transpose(reconstruct_matrix(parent(A)))

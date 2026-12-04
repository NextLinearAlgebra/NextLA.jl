struct TransposedMixedPrec{T, M <: AbstractMixedPrec{T}} <: AbstractMixedPrec{T}
    parent::M
end

Base.transpose(A::AbstractMixedPrec) = TransposedMixedPrec(A)
Base.transpose(A::TransposedMixedPrec) = parent(A)
Base.adjoint(A::AbstractMixedPrec) = transpose(A)

Base.parent(A::TransposedMixedPrec) = A.parent
Base.size(A::TransposedMixedPrec) = reverse(size(parent(A)))

Base.getindex(A::TransposedMixedPrec, i::Int, j::Int) = parent(A)[j, i]

# The dense transpose of the parent's matrix, on the parent's device (no element is read one by one).
reconstruct_matrix(A::TransposedMixedPrec) = copy(transpose(reconstruct_matrix(parent(A))))

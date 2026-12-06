
export NextLAMatrix

"""
    NextLAMatrix(data::Matrix{T})
    NextLAMatrix{T}(data::Matrix{T})

A wrapper around a dense `Matrix` that sends some LinearAlgebra calls to NextLA's own
routines. It is not an `AbstractMatrix`. `size`, `length`, and `getindex`/`setindex!` with
integer indices forward to the wrapped matrix.

# Fields
- `data::Matrix{T}`: the wrapped matrix. Calls on the wrapper change it in place.

# Methods
- `lu!(A::NextLAMatrix)` runs `getrf2!` for `Float32`, `Float64`, `ComplexF32` and
  `ComplexF64` with the default pivoting (`RowMaximum()`), and returns a `LinearAlgebra.LU`.
  Other element types, or other pivots (`NoPivot()`, `RowNonZero()`, `CompletePivoting()`),
  use NextLA's generic loop and return a `NextLA.LU`.
- `BLAS.axpy!(α, x::NextLAMatrix, y::NextLAMatrix)` runs NextLA's `axpy!` on the wrapped
  matrices, updating `y` in place.
- `BLAS.gemm!`, `BLAS.syrk!`, `BLAS.herk!`, `BLAS.syr2k!` and `BLAS.her2k!` on
  `NextLAMatrix` arguments pass the wrapped matrices through to the system BLAS.
"""
mutable struct NextLAMatrix{T} 
    data::Matrix{T}
    function NextLAMatrix{T}(data::Matrix{T}) where {T}
        new{T}(data)
    end
end

NextLAMatrix(data::Matrix{T}) where {T} = NextLAMatrix{T}(data)

Base.size(A::NextLAMatrix) = size(A.data)
Base.size(A::NextLAMatrix, i::Integer) = size(A.data, i)
Base.length(A::NextLAMatrix) = length(A.data)

Base.getindex(A::NextLAMatrix, i::Integer) = A.data[i]
Base.getindex(A::NextLAMatrix, i::Integer, j::Integer) = A.data[i,j]

Base.setindex!(A::NextLAMatrix, v, i::Integer) = A.data[i] = v
Base.setindex!(A::NextLAMatrix, v, i::Integer, j::Integer) = A.data[i,j] = v

#This temp
LinearAlgebra.BLAS.axpy!(α::Number, x::NextLAMatrix, y::NextLAMatrix) = axpy!(α, vec(x.data), vec(y.data))
LinearAlgebra.BLAS.gemm!(tA::Char, tB::Char, α::Number, A::NextLAMatrix, B::NextLAMatrix, β::Number, C::NextLAMatrix) = LinearAlgebra.BLAS.gemm!(tA, tB, α, A.data, B.data, β, C.data)
LinearAlgebra.BLAS.syrk!(tA::Char, tC::Char, α::Number, A::NextLAMatrix, β::Number, C::NextLAMatrix) = LinearAlgebra.BLAS.syrk!(tA, tC, α, A.data, β, C.data)
LinearAlgebra.BLAS.herk!(tA::Char, tC::Char, α::Number, A::NextLAMatrix, β::Number, C::NextLAMatrix) = LinearAlgebra.BLAS.herk!(tA, tC, α, A.data, β, C.data)
LinearAlgebra.BLAS.syr2k!(tA::Char, tC::Char, α::Number, A::NextLAMatrix, B::NextLAMatrix, β::Number, C::NextLAMatrix) = LinearAlgebra.BLAS.syr2k!(tA, tC, α, A.data, B.data, β, C.data)
LinearAlgebra.BLAS.her2k!(tA::Char, tC::Char, α::Number, A::NextLAMatrix, B::NextLAMatrix, β::Number, C::NextLAMatrix) = LinearAlgebra.BLAS.her2k!(tA, tC, α, A.data, B.data, β, C.data)

_contig(X) = stride(X, 1) == 1 ? X : copy(X)

function _with_contig(f, X)
    Xc = _contig(X)
    result = f(Xc)
    Xc === X && return result
    X .= Xc
    return X
end

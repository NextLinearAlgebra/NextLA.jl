# GEMM as a tile kernel: C := alpha * op(A) * op(B) + beta * C.
#
# One block per tm × tn tile of C. The block walks the contracted dimension in
# tiles of tk, accumulating in the mode's accumulator type, then applies alpha
# and beta and rounds once to C's element type on store.

function _gemm_kernel(C::ct.TileArray{TC,2}, A::ct.TileArray{TA,2}, B::ct.TileArray{TB,2},
                      alpha, beta, ::Val{tA}, ::Val{tB}, ::Val{ca}, ::Val{cb}, ::Val{x3},
                      ::Val{beta0}, ::Type{TACC}, tm::Int, tn::Int, tk::Int,
                      flush::Int) where {TC,TA,TB,tA,tB,ca,cb,x3,beta0,TACC}
    ct.@compiler_options occupancy=ct.ByTarget(v"12.0" => 2)
    i, j = ct.bid(1), ct.bid(2)
    acc = _tile_product(Val(ca), Val(cb), Val(x3), TACC, A, Val(tA), B, Val(tB), i, j,
                        tm, tn, tk, flush)
    if beta0
        # beta == 0: C is not read, so whatever it held (NaN included) is gone.
        ct.store(C; index=(i, j), tile=convert(ct.Tile{TC}, alpha .* acc))
    else
        c = ct.load(C; index=(i, j), shape=(tm, tn), padding_mode=ct.PaddingMode.Zero)
        r = alpha .* acc .+ beta .* convert(ct.Tile{TACC}, c)
        ct.store(C; index=(i, j), tile=convert(ct.Tile{TC}, r))
    end
    return
end

function NextLA.gemm!(kb::CuTileKernels, transA::Char, transB::Char, alpha::Number,
                      A::CuMat{TA}, B::CuMat{TB}, beta::Number,
                      C::CuMat{TC}) where {TA,TB,TC}
    _check_trans(transA); _check_trans(transB)
    m, n, k, _, _, _ = NextLA._gemm_dims(transA, transB, A, B, C)
    mode, ca, cb, TACC = _resolve(kb.precision, TA, TB, TC)
    (m == 0 || n == 0) && return C
    (k == 0 || iszero(alpha)) && return _scale!(C, beta)
    tm, tn, tk = _tile(kb, mode)
    @cuda backend=cuTile blocks=(cld(m, tm), cld(n, tn)) _gemm_kernel(
        _ta(C), _ta(A), _ta(B), TACC(alpha), TACC(beta), Val(transA != 'N'), Val(transB != 'N'),
        Val(ca), Val(cb), Val(mode === :tf32x3), Val(iszero(beta)), TACC,
        ct.Constant(tm), ct.Constant(tn), ct.Constant(tk), ct.Constant(_flush(kb, mode)))
    return C
end

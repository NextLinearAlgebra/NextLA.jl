# parfb! (src/dense/lapack/qr/parfb.jl): apply a pentagonal block reflector to [A1; A2] or [A1 A2] (LAPACK tprfb).

test_params(m = "rows of A2", n = "columns of A1 and A2", k = "number of reflectors")   # the number options it takes (--params)

# The exact result for side 'L', direct 'F', storev 'R' (LAPACK's tprfb is wrong there for l > 0, see below).
function _parfb_exact_lfr(trans, k, m, l, V, Tm, A1, A2)
    Vm = copy(V)
    for a in 1:k, b in 1:l
        b > a && (Vm[a, m-l+b] = 0)   # the last l columns of V are lower trapezoidal
    end
    Vf = big.([Matrix{eltype(V)}(I, k, k) Vm])
    H = I - Vf' * big.(Tm) * Vf
    return (trans == 'N' ? H : H') * big.([A1; A2])
end

# Largest |got - ref| relative to the largest |ref|, in eps of T.
_parfb_err(got, ref, T) = Float64(maximum(abs.(big.(got) .- big.(ref))) / maximum(abs.(big.(ref)))) / eps(real(T))

for (backend_name, ArrayType, synchronize) in available_backends()
    @testset "PARFB [$backend_name]" begin
        # Every side, trans, direction and storage, against LAPACK tprfb (Float16: tprfb in Float32).
        @testset "$T, $side$trans$direct$storev" for T in backend_types(ArrayType, (Float16, TEST_TYPES...)), side in test_flags(:side, ('L', 'R')), trans in test_flags(:trans, ('N', 'C')),
                direct in ('F', 'B'), storev in ('C', 'R')
            T === Float16 && backend_name != "CPU" && continue   # below
            R = T === Float16 ? Float32 : T
            for (k, m, n, l) in test_cases((:k, :m, :n, nothing), ((3, 5, 4, 0), (4, 6, 5, 2), (4, 6, 5, 4), (8, 20, 24, 4), (8, 20, 24, 8));
                                            valid = (k, m, n, l) -> l <= min(k, m) || "needs l = $l ≤ min(k, m)")
                V = randn(T, storev == 'C' ? (m, k) : (k, m))
                Tm = (direct == 'F' ? triu : tril)(randn(T, k, k))
                A1, A2 = side == 'L' ? (randn(T, k, n), randn(T, m, n)) : (randn(T, n, k), randn(T, n, m))
                a1, a2 = ArrayType(copy(A1)), ArrayType(copy(A2))
                NextLA.parfb!(side, trans, direct, storev, size(A1)..., size(A2)..., k, l, a1, a2, ArrayType(V), ArrayType(Tm),
                              ArrayType(zeros(T, side == 'L' ? (k, n) : (n, k))))
                synchronize(a1)
                if side == 'L' && direct == 'F' && storev == 'R' && l > 0
                    ref = _parfb_exact_lfr(trans, k, m, l, V, Tm, A1, A2)
                    got = [Array(a1); Array(a2)]
                else
                    L1, L2 = R.(A1), R.(A2)
                    lapack_tprfb!(R, side, (R <: Real && trans == 'C') ? 'T' : trans, direct, storev, l, R.(V), R.(Tm), L1, L2)
                    ref, got = [vec(L1); vec(L2)], [vec(Array(a1)); vec(Array(a2))]
                end
                @test _parfb_err(got, ref, T) <= 4 * (k + m)
            end
        end

        # Float16 on a GPU: the triangular multiply falls back to scalar indexing (source issue B40).
        backend_name == "CPU" || @testset "Float16" begin
            ok = try
                NextLA.parfb!('L', 'N', 'F', 'C', 4, 5, 6, 5, 4, 2, ArrayType(randn(Float16, 4, 5)), ArrayType(randn(Float16, 6, 5)),
                              ArrayType(randn(Float16, 6, 4)), ArrayType(triu(randn(Float16, 4, 4))), ArrayType(zeros(Float16, 4, 5)))
                true
            catch
                false
            end
            @test_broken ok
        end

        @testset "k = 0 leaves A1 and A2; bad flags are refused" begin
            T = supports_float64(ArrayType) ? Float64 : Float32
            A1, A2 = randn(T, 4, 4), randn(T, 4, 4)
            a1, a2 = ArrayType(copy(A1)), ArrayType(copy(A2))
            NextLA.parfb!('L', 'N', 'F', 'C', 4, 4, 4, 4, 0, 0, a1, a2, ArrayType(zeros(T, 4, 0)), ArrayType(zeros(T, 0, 0)), ArrayType(zeros(T, 0, 4)))
            @test Array(a1) == A1 && Array(a2) == A2
            Z, V, Tm, W = ArrayType(zeros(T, 4, 4)), ArrayType(zeros(T, 4, 2)), ArrayType(zeros(T, 2, 2)), ArrayType(zeros(T, 2, 4))
            for flags in (('X', 'N', 'F', 'C'), ('L', 'X', 'F', 'C'), ('L', 'N', 'X', 'C'), ('L', 'N', 'F', 'X'))
                @test_throws ArgumentError NextLA.parfb!(flags..., 4, 4, 4, 4, 2, 0, Z, Z, V, Tm, W)
            end
        end
    end
end

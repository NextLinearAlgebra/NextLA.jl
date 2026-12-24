# lu_recursive! and lu_recursive_nopiv! (src/dense/lapack/lu/lu_recursive.jl): recursive LU without pivoting.

test_params(m = "rows of A", n = "columns of A", block = "size where the recursion stops")   # the number options it takes (--params)

function _reclu_dominant(T, m, n)
    A = rand(T, m, n) .- T(0.5)
    k = min(m, n)
    A[1:k, 1:k] += T(2 * max(m, n)) * I
    return A
end

# SPD with random row and column signs, cut to m×n: needs no pivoting, and its trailing update is as large as A.
function _reclu_spd(T, m, n = m)
    d = rand((-1, 1), max(m, n))
    return (spd(T, max(m, n)) .* T.(d * d'))[1:m, 1:n]
end

# Normwise backward error ‖L U - A0‖ / ‖A0‖ in Float64 (as test/setup/mxp.jl's mxp_lu_backward_error).
_reclu_backward_error(L, U, A0) =
    (A = Float64.(Array(A0)); norm(Float64.(Array(L)) * Float64.(Array(U)) - A) / norm(A))

# Float16's bound on it, 8 sqrt(k) u (mxp_tol): lu_ratio's 30 n u passes any O(1) error in Float16 from n = 34 on.
_reclu_f16_tol(k) = 8 * sqrt(max(k, 1)) * eps(Float16) / 2

# The info of the ZeroPivotException that f(A, bs) throws: 0 if none, -1 for another exception.
_reclu_zero_pivot_info(f, A, bs) = try f(A, bs); 0 catch e; e isa ZeroPivotException ? e.info : -1 end

# L unit lower trapezoidal and U upper trapezoidal, both packed in A.
function _reclu_factors(A, m, n)
    k = min(m, n)
    L = m >= n ? [UnitLowerTriangular(A[1:k, 1:k]); A[(k + 1):m, 1:k]] : Matrix(UnitLowerTriangular(A[1:k, 1:k]))
    U = m >= n ? Matrix(UpperTriangular(A[1:k, 1:k])) : [UpperTriangular(A[1:k, 1:k]) A[1:k, (k + 1):n]]
    return L, U
end

# A signed SPD matrix of order n past the default block, factored by f.
function _reclu_default_block(f, ArrayType, synchronize, T, n)
    A0 = T.(_reclu_spd(Float32, n))   # signed SPD built in Float32: a Float16 R * R' of this size is slow
    A = ArrayType(copy(A0))
    @test f(A) === A
    synchronize(A)
    L, U = _reclu_factors(Array(A), n, n)
    @test lu_ratio(L, U, A0; eps=Float64(eps(T))) <= LAPACK_TEST_THRESHOLD
    T === Float16 && @test _reclu_backward_error(L, U, A0) <= _reclu_f16_tol(n)
end

# lu_recursive!: its leaves are cuSOLVER's getrf without pivoting, so NVIDIA GPUs only.
for (backend_name, ArrayType, synchronize) in blas_backends(("CUDA",))
    @testset "RECLU [$backend_name]" begin
        TF = supports_float64(ArrayType) ? Float64 : Float32   # Float64 data, Float32 on a device without it

        # On dominant input a missing trailing update stays below Float16's resolution; signed SPD input shows it.
        @testset "lu_recursive!, $T, n=$n, block=$bs, $kind" for T in backend_types(ArrayType, (TEST_TYPES..., Float16)),
                n in test_values(:n, (1, 2, 7, 32, 100, 128)), bs in test_values(:block, (1, 16, 32)), kind in (:dominant, :spd)
            A0 = kind == :dominant ? _reclu_dominant(T, n, n) : _reclu_spd(T, n)
            A = ArrayType(copy(A0))
            NextLA.lu_recursive!(A, bs)
            synchronize(A)
            F = Array(A)
            L, U = UnitLowerTriangular(F), UpperTriangular(F)
            @test lu_ratio(L, U, A0; eps=Float64(eps(real(T)))) <= LAPACK_TEST_THRESHOLD
            T === Float16 && @test _reclu_backward_error(L, U, A0) <= _reclu_f16_tol(n)
        end

        # The default block (2048): n = 2049 just past it, then trailing blocks of 1024 (n = 3072), 2048 (4096) and 4096 (8192).
        @testset "lu_recursive! with the default block, $T, n=$n" for T in backend_types(ArrayType, (Float16, Float32, Float64)),
                n in test_values(:n, (2049, 3072, 4096, 8192); valid = n -> n > NextLA.LU_BLOCK_SIZE || "the default block is $(NextLA.LU_BLOCK_SIZE)")
            _reclu_default_block(NextLA.lu_recursive!, ArrayType, synchronize, T, n)
        end

        @testset "empty, $T" for T in backend_types(ArrayType, (Float16, Float32, Float64))
            B = ArrayType(zeros(T, 0, 0))
            @test NextLA.lu_recursive!(B) === B && size(B) == (0, 0)
        end

        # The unpivoted LU exists, but column 1's largest entry is off the diagonal: a pivoting leaf of any type would swap.
        @testset "the leaf does not pivot, $T, block=$bs" for T in backend_types(ArrayType, (Float16, Float32, Float64)), bs in (1, 2, 4)
            A0 = T[1 2 3 4; 4 1 2 3; 3 4 1 2; 2 3 4 1]
            A = ArrayType(copy(A0))
            @test NextLA.lu_recursive!(A, bs) === A
            synchronize(A)
            F = Array(A)
            @test lu_ratio(UnitLowerTriangular(F), UpperTriangular(F), A0; eps=Float64(eps(T))) <= LAPACK_TEST_THRESHOLD
        end

        @testset "a zero pivot throws ZeroPivotException" begin
            @test_throws ZeroPivotException NextLA.lu_recursive!(ArrayType(TF[0 1; 1 0]), 2)
            @test_throws ZeroPivotException NextLA.lu_recursive!(ArrayType(zeros(Float32, 16, 16)), 32)
            Z = Matrix(1.0f0I, 16, 16); Z[13, 13] = 0   # a zero pivot in a nested trailing block (8 + 4 + 1): info counts in the whole matrix
            @test _reclu_zero_pivot_info(NextLA.lu_recursive!, ArrayType(copy(Z)), 4) == 13
        end
    end
end

# Refused before any work, so on every backend.
@testset "lu_recursive! argument errors [$backend_name]" for (backend_name, ArrayType, _) in available_backends()
    @test_throws ArgumentError NextLA.lu_recursive!(ArrayType(rand(Float32, 8, 8)), 0)
    @test_throws DimensionMismatch NextLA.lu_recursive!(ArrayType(rand(Float32, 8, 6)), 4)
end

# lu_recursive_nopiv!, the rectangular sibling, uses the CPU library: host matrices of Float32 or Float64 (Float16 in one block).
cpu_wanted() && @testset "RECLU_NOPIV [CPU]" begin
    # Square, tall and wide; the signed SPD input is cut to m×n.
    @testset "lu_recursive_nopiv!, $T, $(m)×$(n), block=$bs, $kind" for T in test_types((Float32, Float64)),
            (m, n) in test_cases((:m, :n), ((64, 64), (128, 64), (64, 128), (100, 60), (48, 200), (1, 5), (5, 1))), bs in test_values(:block, (16, 32)),
            kind in (:dominant, :spd)
        A0 = kind == :dominant ? _reclu_dominant(T, m, n) : _reclu_spd(T, m, n)
        A = copy(A0)
        NextLA.lu_recursive_nopiv!(A, bs)
        L, U = _reclu_factors(A, m, n)
        @test lu_ratio(L, U, A0; eps=Float64(eps(T))) <= LAPACK_TEST_THRESHOLD
    end

    # Deeper recursions: block 16 gives depth 3 at n = 128, 4 at 256, 5 at 512.
    @testset "lu_recursive_nopiv!, $T, n=$n, block=$bs, $kind" for T in test_types((Float32, Float64)),
            n in test_values(:n, (128, 256, 512)), bs in test_values(:block, (16,)), kind in (:dominant, :spd)
        A0 = kind == :dominant ? _reclu_dominant(T, n, n) : _reclu_spd(T, n)
        A = copy(A0)
        NextLA.lu_recursive_nopiv!(A, bs)
        L, U = _reclu_factors(A, n, n)
        @test lu_ratio(L, U, A0; eps=Float64(eps(T))) <= LAPACK_TEST_THRESHOLD
    end

    @testset "lu_recursive_nopiv! with the default block, $T, n=$n" for T in test_types((Float32, Float64)),
            n in test_values(:n, (2049, 3072, 4096, 8192); valid = n -> n > NextLA.LU_BLOCK_SIZE || "the default block is $(NextLA.LU_BLOCK_SIZE)")
        _reclu_default_block(NextLA.lu_recursive_nopiv!, Array, _ -> nothing, T, n)
    end

    # Empty matrices come back as they are.
    @testset "empty, $T, $(m)×$(n)" for T in test_types((Float16, Float32, Float64)), (m, n) in ((0, 0), (0, 5), (5, 0))
        A = zeros(T, m, n)
        @test NextLA.lu_recursive_nopiv!(A, 4) === A && size(A) == (m, n)
    end

    @testset "the leaf does not pivot, $T, block=$bs" for (T, bs) in ((Float16, 4), (Float32, 1), (Float32, 2), (Float32, 4), (Float64, 1), (Float64, 2), (Float64, 4))
        A0 = T[1 2 3 4; 4 1 2 3; 3 4 1 2; 2 3 4 1]
        G = copy(A0)
        NextLA.lu_recursive_nopiv!(G, bs)
        @test lu_ratio(UnitLowerTriangular(G), UpperTriangular(G), A0; eps=Float64(eps(T))) <= LAPACK_TEST_THRESHOLD
    end

    @testset "lu_recursive_nopiv!: a zero pivot names the column of the whole matrix" begin
        Z = Matrix(1.0f0I, 16, 16); Z[13, 13] = 0
        @test _reclu_zero_pivot_info(NextLA.lu_recursive_nopiv!, copy(Z), 4) == 13
        W = Matrix(1.0f0I, 20, 12); W[9, 9] = 0   # tall: the trailing block of the column split
        @test _reclu_zero_pivot_info(NextLA.lu_recursive_nopiv!, copy(W), 4) == 9
    end

    # A wide matrix does not overrun its rows in the split.
    @testset "a wide matrix does not overrun its rows" begin
        A = rand(48, 200)
        A[1:48, 1:48] += 400 * I
        @test NextLA.lu_recursive_nopiv!(A, 32) isa AbstractMatrix
    end

    @testset "argument errors" begin
        @test_throws ArgumentError NextLA.lu_recursive_nopiv!(rand(8, 8), 0)
    end
end

# A device view whose rows are not consecutive: only those rows are read and written (reclu G2).
@testset "a row-strided device view [$name]" for (name, AT, sync) in filter(b -> b[1] == "CUDA", available_backends())
    A = Float32.(rand(8, 8) + 16I)
    P = rand(Float32, 16, 8); P[1:2:16, :] .= A
    Pd = AT(copy(P))
    NextLA.lu_recursive!(view(Pd, 1:2:16, :), 4)
    R = Array(Pd)
    @test R[1:2:16, :] ≈ LinearAlgebra.lu(A, NoPivot()).factors && R[2:2:16, :] == P[2:2:16, :]
end

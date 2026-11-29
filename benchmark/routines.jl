# The six routines: their test matrices, and what each line calls.
#
# Every routine has up to four kinds of line (curves on the docs page):
#   vendor  the vendor library on a dense matrix (cuBLAS / cuSOLVER, or BLAS / LAPACK on the CPU)
#   dense   NextLA's routine on a dense matrix, in Float64 or Float32
#   mixed   NextLA's routine on a mixed-precision container ("F16/F32": Float16 off-diagonal blocks, Float32 leaves)
#   f16     Float16 inputs with Float32 accumulation (gemm and syrk only)
# Each make_* function returns a Point (harness.jl): its inputs are made when it is called, at one size n.

# ---------------------------------------------------------------------------- results-file names
const ROUTINE_ID = Dict("gemm" => "M2", "syrk" => "M3", "trsm" => "M4", "trmm" => "M4", "potrf" => "M5", "lu" => "M6")
const ROUTINE_VARIANT = Dict("syrk" => "uplo=L", "trsm" => "solve side=L uplo=L trans=N", "trmm" => "mult side=L uplo=L trans=N")
const ROUTINE_FLOPS = Dict("gemm" => n -> 2.0n^3, "syrk" => n -> 1.0n^3, "trsm" => n -> 1.0n^3, "trmm" => n -> 1.0n^3,
                           "potrf" => n -> n^3 / 3, "lu" => n -> 2n^3 / 3)
const SETTING = Dict("Float64" => "S0", "Float32" => "S4", "F32/F64" => "S2", "F16/F64" => "S3", "F16/F32" => "S5")

# ---------------------------------------------------------------------------- test matrices
# Random entries, made well conditioned, as in the docs page's runs.
random_matrix(T, n) = rnd(T, n, n)
symmetric_matrix(T, n) = (X = rnd(T, n, n); X + X')
spd_matrix(T, n) = (A = rnd(T, n, n); A + A' + T(2n) * I)          # Cholesky
diag_dominant(T, n) = rnd(T, n, n) + T(n) * I                       # LU without pivoting
function lower_triangular(T, n)                                     # TRSM / TRMM; built on the host
    L = tril(rand(T, n, n))
    @inbounds for i in 1:n
        L[i, i] += T(n)
    end
    return dev(L)
end

leaftype(m) = endswith(m, "F32") ? Float32 : Float64                # the leaf precision of a mixed line

# ---------------------------------------------------------------------------- GEMM: C = A*B + C
function make_gemm(T, n, how)
    A = random_matrix(T, n); B = random_matrix(T, n); C0 = random_matrix(T, n); C = similar(C0)
    call = how == :vendor ? () -> mul!(C, A, B, true, true) : () -> NextLA.recgemm!(one(T), A, B, one(T), C)
    return Point(reset = () -> copyto!(C, C0), run = call)
end
function make_gemm_mixed(T, n, P)
    A = random_matrix(T, n); B = random_matrix(T, n); C0 = random_matrix(T, n); C = Ref{Any}()
    build = () -> (C[] = FullMixedPrec(copy(C0); precisions = P))
    return Point(reset = build, run = () -> recgemm!(1.0, A, B, 1.0, C[]), build = build)
end
function make_gemm_f16(n)
    A = random_matrix(Float16, n); B = random_matrix(Float16, n); C0 = random_matrix(Float32, n); C = similar(C0)
    return Point(reset = () -> copyto!(C, C0), run = () -> NextLA.gemmEx!('N', 'N', 1f0, A, B, 1f0, C))
end

# ---------------------------------------------------------------------------- SYRK: C = A*A' + C (lower)
vendor_syrk!(A, C) = GPU ? CUBLAS.syrk!('L', 'N', one(eltype(A)), A, one(eltype(C)), C) :
                           BLAS.syrk!('L', 'N', one(eltype(A)), A, one(eltype(C)), C)
function make_syrk(T, n, how)
    A = random_matrix(T, n); C0 = symmetric_matrix(T, n); C = similar(C0)
    call = how == :vendor ? () -> vendor_syrk!(A, C) : () -> NextLA.recsyrk!(one(T), A, one(T), C, 256; uplo='L')
    return Point(reset = () -> copyto!(C, C0), run = call)
end
function make_syrk_mixed(T, n, P)
    A = random_matrix(T, n); C0 = symmetric_matrix(T, n); C = Ref{Any}()
    build = () -> (C[] = SymmMixedPrec(copy(C0), 'L'; precisions = P))
    return Point(reset = build, run = () -> recsyrk!(1.0, A, 1.0, C[]), build = build)
end
function make_syrk_f16(n)
    A = random_matrix(Float16, n); C0 = symmetric_matrix(Float32, n); C = similar(C0)
    return Point(reset = () -> copyto!(C, C0), run = () -> NextLA.recsyrk!(1f0, A, 1f0, C, 256; uplo='L'))
end

# ---------------------------------------------------------------------------- TRSM / TRMM: B = L \ B, B = L*B
vendor_trsm!(L, B) = GPU ? CUBLAS.trsm!('L', 'L', 'N', 'N', one(eltype(L)), L, B) : BLAS.trsm!('L', 'L', 'N', 'N', one(eltype(L)), L, B)
vendor_trmm!(L, B, C) = GPU ? CUBLAS.trmm!('L', 'L', 'N', 'N', one(eltype(L)), L, B, C) : BLAS.trmm!('L', 'L', 'N', 'N', one(eltype(L)), L, B)
function make_trxm(T, n, how, f)                 # f = 'S' (solve) or 'M' (multiply)
    L = lower_triangular(T, n); B0 = random_matrix(T, n); B = similar(B0); C = similar(B0)
    call = how == :vendor ? (f == 'S' ? () -> vendor_trsm!(L, B) : () -> vendor_trmm!(L, B, C)) :
                            () -> unified_rectrxm!('L', 'L', 'N', 'N', one(T), f, L, B)
    return Point(reset = () -> copyto!(B, B0), run = call)
end
function make_trxm_mixed(T, n, P, f)             # the container is built once (its build is timed separately)
    L0 = lower_triangular(T, n); Lc = TriMixedPrec(L0, 'L'; precisions = P); B0 = random_matrix(T, n); B = similar(B0)
    return Point(reset = () -> copyto!(B, B0), run = () -> unified_rectrxm!('L', 'L', 'N', 'N', 1.0, f, Lc, B),
                 build = () -> TriMixedPrec(L0, 'L'; precisions = P))
end

# ---------------------------------------------------------------------------- Cholesky: A = L*L'
function make_potrf(T, n, how)
    A0 = spd_matrix(T, n); A = similar(A0)
    call = how == :vendor ? () -> LAPACK.potrf!('L', A) : () -> NextLA.potrf_recursive!(A; uplo='L')   # cuSOLVER on a CuMatrix
    return Point(reset = () -> copyto!(A, A0), run = call)
end
function make_potrf_mixed(T, n, P)
    A0 = spd_matrix(T, n); S = Ref{Any}()
    build = () -> (S[] = SymmMixedPrec(copy(A0), 'L'; precisions = P))
    return Point(reset = build, run = () -> potrf_recursive!(S[]), build = build)
end

# ---------------------------------------------------------------------------- LU: A = L*U
function make_lu(T, n, how)
    A0 = diag_dominant(T, n); A = similar(A0)
    call = how == :vendor ? () -> LAPACK.getrf!(A) : () -> NextLA.lu_recursive_nopiv!(A)   # the vendor LU pivots
    return Point(reset = () -> copyto!(A, A0), run = call)
end
function make_lu_mixed(T, n, P)
    A0 = diag_dominant(T, n); F = Ref{Any}()
    build = () -> (F[] = FullMixedPrec(copy(A0); precisions = P))
    return Point(reset = build, run = () -> lu_recursive!(F[], NextLA.LU_BLOCK_SIZE), build = build)
end

# ---------------------------------------------------------------------------- which function makes which line
make_dense(r, T, n, how) =
    r == "gemm"  ? make_gemm(T, n, how)  : r == "syrk" ? make_syrk(T, n, how) :
    r == "trsm"  ? make_trxm(T, n, how, 'S') : r == "trmm" ? make_trxm(T, n, how, 'M') :
    r == "potrf" ? make_potrf(T, n, how) : make_lu(T, n, how)
make_mixed(r, T, n, P) =
    r == "gemm"  ? make_gemm_mixed(T, n, P)  : r == "syrk" ? make_syrk_mixed(T, n, P) :
    r == "trsm"  ? make_trxm_mixed(T, n, P, 'S') : r == "trmm" ? make_trxm_mixed(T, n, P, 'M') :
    r == "potrf" ? make_potrf_mixed(T, n, P) : make_lu_mixed(T, n, P)

# What each kind of line is called in the results file.
vendor_impl(r) = r == "gemm" ? "$VBLAS mul!" : r == "syrk" ? "$VBLAS syrk!" : r in ("trsm", "trmm") ? "$VBLAS $(r)!" :
                 r == "potrf" ? "$VLAPACK potrf!" : "$VLAPACK getrf! (pivoting)"
dense_impl(r) = r == "gemm" ? "NextLA dense recgemm!" : r == "syrk" ? "NextLA dense recsyrk!" :
                r in ("trsm", "trmm") ? "NextLA dense unified_rectrxm!" :
                r == "potrf" ? "NextLA dense potrf_recursive!" : "NextLA dense lu_recursive_nopiv!"

# The lines of one routine, in the order of the docs page: Float64 (vendor, NextLA), Float32 (vendor,
# NextLA), the mixed containers, then Float16 inputs.
function lines_for(r)
    out = Line[]
    for (t, T) in (("Float64", Float64), ("Float32", Float32))
        t in CFG.types || continue
        tag = T == Float64 ? "FP64" : "FP32"
        vlib = r in ("potrf", "lu") ? VLAPACK : VBLAS
        CFG.vendor && push!(out, Line(r, "$tag $vlib", SETTING[t], vendor_impl(r), nothing, (n, P) -> make_dense(r, T, n, :vendor)))
        push!(out, Line(r, "$tag NextLA", SETTING[t], dense_impl(r), nothing, (n, P) -> make_dense(r, T, n, :nextla)))
    end
    for m in CFG.mixed
        push!(out, Line(r, m, SETTING[m], "NextLA mxp", m, (n, P) -> make_mixed(r, leaftype(m), n, P)))
    end
    if "Float16" in CFG.types && r in ("gemm", "syrk")
        push!(out, Line(r, "F16 dense, F32 accum.", "S6",
                        r == "gemm" ? "NextLA dense gemmEx! F16xF16->F32" : "NextLA dense recsyrk! F16 A", nothing,
                        (n, P) -> r == "gemm" ? make_gemm_f16(n) : make_syrk_f16(n)))
    end
    return out
end

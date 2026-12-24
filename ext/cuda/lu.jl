for (bname, fname, elty) in ((:cusolverDnSgetrf_bufferSize, :cusolverDnSgetrf, :Float32),
                             (:cusolverDnDgetrf_bufferSize, :cusolverDnDgetrf, :Float64),
                             (:cusolverDnCgetrf_bufferSize, :cusolverDnCgetrf, :ComplexF32),
                             (:cusolverDnZgetrf_bufferSize, :cusolverDnZgetrf, :ComplexF64))
    @eval function NextLA.getrf_nopiv!(A::StridedCuMatrix{$elty})
        stride(A, 1) == 1 || return _with_contig(NextLA.getrf_nopiv!, A)
        m, n = size(A)
        lda = max(1, stride(A, 2))
        dh = CUSOLVER.dense_handle()
        function bufferSize()
            out = Ref{Cint}(0)
            CUSOLVER.$bname(dh, m, n, A, lda, out)
            return out[] * sizeof($elty)
        end
        CUSOLVER.with_workspace(dh.workspace_gpu, bufferSize) do buffer
            CUSOLVER.$fname(dh, m, n, A, lda, buffer, CuPtr{Cint}(0), dh.info)
        end
        info = CUDA.@allowscalar dh.info[1]
        info > 0 && throw(LinearAlgebra.ZeroPivotException(Int(info)))
        return A
    end
end

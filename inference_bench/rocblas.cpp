// Use the installed rocBLAS headers for types and enum values.
#include <rocblas/rocblas.h>

extern "C" int project(rocblas_handle handle, hipStream_t stream, int m, int n,
                       int k, int bf16, const void *x, const void *w, float *y) {
    auto status = rocblas_set_stream(handle, stream);
    if (status != rocblas_status_success)
        return status;
    constexpr auto fp32 = rocblas_datatype_f32_r;
    const auto dtype = bf16 ? rocblas_datatype_bf16_r : fp32;
    const float alpha = 1, beta = 0;
    // rocBLAS column-major view of the row-major result is W @ X.T.
    return rocblas_gemm_ex(handle, rocblas_operation_transpose, rocblas_operation_none,
                           n, m, k, &alpha, w, dtype, k, x, dtype, k, &beta,
                           y, fp32, n, y, fp32, n, fp32, rocblas_gemm_algo_standard, 0, 0);
}

// hipBLASLt benchmark wrapper using heuristic selection, a reusable device workspace,
// and fused epilogue descriptors (default, bias, relu+bias, gelu+bias).
// Compile with: hipcc -shared -fPIC inference_bench/hipblaslt.cpp -lhipblaslt -o hipblaslt.so
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

struct LtContext {
    hipblasLtHandle_t handle = nullptr;
    void *workspace = nullptr;
    size_t workspace_bytes = 32ull * 1024ull * 1024ull;
};

static hipblasLtEpilogue_t map_epilogue(int epilogue_id) {
    // 0 = none, 1 = bias, 2 = bias_relu, 3 = bias_gelu (tanh approx).
    // SiLU is not universally supported as a single hipBLASLt epilogue across ROCm versions;
    // callers should benchmark bias + standalone SiLU when comparing bias_silu.
    switch (epilogue_id) {
        case 1: return HIPBLASLT_EPILOGUE_BIAS;
        case 2: return HIPBLASLT_EPILOGUE_RELU_BIAS;
        case 3: return HIPBLASLT_EPILOGUE_GELU_BIAS;
        default: return HIPBLASLT_EPILOGUE_DEFAULT;
    }
}

extern "C" void *lt_create(size_t workspace_bytes) {
    auto *ctx = new LtContext();
    if (workspace_bytes > 0) {
        ctx->workspace_bytes = workspace_bytes;
    }
    if (hipblasLtCreate(&ctx->handle) != HIPBLAS_STATUS_SUCCESS) {
        delete ctx;
        return nullptr;
    }
    if (ctx->workspace_bytes > 0 && hipMalloc(&ctx->workspace, ctx->workspace_bytes) != hipSuccess) {
        hipblasLtDestroy(ctx->handle);
        delete ctx;
        return nullptr;
    }
    return ctx;
}

extern "C" void lt_destroy(void *raw) {
    if (!raw) return;
    auto *ctx = static_cast<LtContext *>(raw);
    if (ctx->workspace) hipFree(ctx->workspace);
    if (ctx->handle) hipblasLtDestroy(ctx->handle);
    delete ctx;
}

// Compute row-major Y[M, N] = act(X[M, K] @ W[N, K].T + bias[N]) via column-major W @ X.T.
// dtype_mode: 0 = fp32 in/out, 1 = bf16 in / fp32 out, 2 = bf16 in / bf16 out,
//             3 = fp8(e4m3_fnuz) in / fp32 out.
extern "C" int lt_project(
    void *raw,
    hipStream_t stream,
    int m,
    int n,
    int k,
    int dtype_mode,
    int epilogue_id,
    const void *x,
    const void *w,
    const void *bias,
    void *y
) {
    if (!raw) return -1;
    auto *ctx = static_cast<LtContext *>(raw);

    hipDataType in_type = HIP_R_16BF;
    hipDataType out_type = HIP_R_32F;
    if (dtype_mode == 0) {
        in_type = HIP_R_32F;
        out_type = HIP_R_32F;
    } else if (dtype_mode == 2) {
        in_type = HIP_R_16BF;
        out_type = HIP_R_16BF;
    } else if (dtype_mode == 3) {
#if defined(HIP_R_8F_E4M3_FNUZ)
        in_type = HIP_R_8F_E4M3_FNUZ;
        out_type = HIP_R_32F;
#else
        return -2;
#endif
    }

    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    hipblasLtMatmulPreference_t pref = nullptr;

    auto status = hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    if (status != HIPBLAS_STATUS_SUCCESS) return static_cast<int>(status);

    auto cleanup = [&]() {
        if (pref) hipblasLtMatmulPreferenceDestroy(pref);
        if (c_desc) hipblasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) hipblasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) hipblasLtMatrixLayoutDestroy(a_desc);
        if (desc) hipblasLtMatmulDescDestroy(desc);
    };

    const hipblasOperation_t op_t = HIPBLAS_OP_T;
    const hipblasOperation_t op_n = HIPBLAS_OP_N;
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));

    const hipblasLtEpilogue_t ep = map_epilogue(epilogue_id);
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
    if (epilogue_id != 0 && bias != nullptr) {
        hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
        const hipDataType bias_type = HIP_R_32F;
        hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(bias_type));
    }

    // Column-major view of row-major Y[m, n] is [n, m] = W[k, n]^T * X[k, m].
    status = hipblasLtMatrixLayoutCreate(&a_desc, in_type, k, n, k);
    if (status == HIPBLAS_STATUS_SUCCESS) {
        status = hipblasLtMatrixLayoutCreate(&b_desc, in_type, k, m, k);
    }
    if (status == HIPBLAS_STATUS_SUCCESS) {
        status = hipblasLtMatrixLayoutCreate(&c_desc, out_type, n, m, n);
    }
    if (status == HIPBLAS_STATUS_SUCCESS) {
        status = hipblasLtMatmulPreferenceCreate(&pref);
    }
    if (status == HIPBLAS_STATUS_SUCCESS) {
        status = hipblasLtMatmulPreferenceSetAttribute(
            pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &ctx->workspace_bytes, sizeof(ctx->workspace_bytes));
    }
    if (status != HIPBLAS_STATUS_SUCCESS) {
        cleanup();
        return static_cast<int>(status);
    }

    hipblasLtMatmulHeuristicResult_t heuristic{};
    int returned = 0;
    status = hipblasLtMatmulAlgoGetHeuristic(
        ctx->handle, desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heuristic, &returned);
    if (status != HIPBLAS_STATUS_SUCCESS || returned == 0) {
        cleanup();
        return status != HIPBLAS_STATUS_SUCCESS ? static_cast<int>(status) : -3;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    status = hipblasLtMatmul(
        ctx->handle, desc,
        &alpha, w, a_desc,
        x, b_desc,
        &beta, y, c_desc,
        y, c_desc,
        &heuristic.algo,
        ctx->workspace, ctx->workspace_bytes,
        stream);
    cleanup();
    return static_cast<int>(status);
}

// hipBLASLt benchmark wrapper using heuristic selection, a reusable device workspace,
// persistent matmul plans (so heuristic search stays outside timed loops), and fused
// epilogue descriptors (default, bias, relu+bias, gelu+bias).
// Compile with: hipcc -shared -fPIC inference_bench/hipblaslt.cpp -lhipblaslt -o hipblaslt.so
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

struct LtContext {
    hipblasLtHandle_t handle = nullptr;
    void *workspace = nullptr;
    size_t workspace_bytes = 0;
};

struct LtPlan {
    LtContext *ctx = nullptr;
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t a_desc = nullptr;
    hipblasLtMatrixLayout_t b_desc = nullptr;
    hipblasLtMatrixLayout_t c_desc = nullptr;
    hipblasLtMatmulPreference_t pref = nullptr;
    hipblasLtMatmulAlgo_t algo{};
};

static bool map_epilogue(int epilogue_id, hipblasLtEpilogue_t *out) {
    // 0 = none, 1 = bias, 2 = bias_relu, 3 = bias_gelu (tanh approx).
    switch (epilogue_id) {
        case 0: *out = HIPBLASLT_EPILOGUE_DEFAULT; return true;
        case 1: *out = HIPBLASLT_EPILOGUE_BIAS; return true;
        case 2: *out = HIPBLASLT_EPILOGUE_RELU_BIAS; return true;
        case 3: *out = HIPBLASLT_EPILOGUE_GELU_BIAS; return true;
        default: return false;
    }
}

static int map_dtypes(int dtype_mode, hipDataType *in_type, hipDataType *out_type) {
    // 0 = fp32 in/out, 1 = bf16 in / fp32 out, 2 = bf16 in / bf16 out,
    // 3 = fp8(e4m3_fnuz, gfx942) in / fp32 out, 4 = fp8(e4m3 ocp, gfx950) in / fp32 out.
    switch (dtype_mode) {
        case 0:
            *in_type = HIP_R_32F;
            *out_type = HIP_R_32F;
            return 0;
        case 1:
            *in_type = HIP_R_16BF;
            *out_type = HIP_R_32F;
            return 0;
        case 2:
            *in_type = HIP_R_16BF;
            *out_type = HIP_R_16BF;
            return 0;
        case 3:
#if defined(HIP_R_8F_E4M3_FNUZ)
            *in_type = HIP_R_8F_E4M3_FNUZ;
            *out_type = HIP_R_32F;
            return 0;
#else
            return -2;
#endif
        case 4:
#if defined(HIP_R_8F_E4M3)
            *in_type = HIP_R_8F_E4M3;
            *out_type = HIP_R_32F;
            return 0;
#else
            return -2;
#endif
        default:
            return -1;
    }
}

extern "C" void *lt_create(size_t workspace_bytes) {
    auto *ctx = new LtContext();
    ctx->workspace_bytes = workspace_bytes;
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

extern "C" void lt_plan_destroy(void *raw_plan) {
    if (!raw_plan) return;
    auto *plan = static_cast<LtPlan *>(raw_plan);
    if (plan->pref) hipblasLtMatmulPreferenceDestroy(plan->pref);
    if (plan->c_desc) hipblasLtMatrixLayoutDestroy(plan->c_desc);
    if (plan->b_desc) hipblasLtMatrixLayoutDestroy(plan->b_desc);
    if (plan->a_desc) hipblasLtMatrixLayoutDestroy(plan->a_desc);
    if (plan->desc) hipblasLtMatmulDescDestroy(plan->desc);
    delete plan;
}

// Create a reusable hipBLASLt matmul plan outside the timed GPU loop.
extern "C" int lt_plan_create(
    void *raw_ctx,
    int m,
    int n,
    int k,
    int dtype_mode,
    int epilogue_id,
    const void *bias,
    void **out_plan
) {
    if (!raw_ctx || !out_plan || m <= 0 || n <= 0 || k <= 0) return -1;
    *out_plan = nullptr;

    hipDataType in_type = HIP_R_16BF;
    hipDataType out_type = HIP_R_32F;
    const int dt_err = map_dtypes(dtype_mode, &in_type, &out_type);
    if (dt_err != 0) return dt_err;

    hipblasLtEpilogue_t ep = HIPBLASLT_EPILOGUE_DEFAULT;
    if (!map_epilogue(epilogue_id, &ep)) return -1;
    if (epilogue_id != 0 && bias == nullptr) return -1;

    auto *ctx = static_cast<LtContext *>(raw_ctx);
    auto *plan = new LtPlan();
    plan->ctx = ctx;

    auto fail = [&](int code) {
        lt_plan_destroy(plan);
        return code;
    };

    auto status = hipblasLtMatmulDescCreate(&plan->desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    if (status != HIPBLAS_STATUS_SUCCESS) return fail(static_cast<int>(status));

    const hipblasOperation_t op_t = HIPBLAS_OP_T;
    const hipblasOperation_t op_n = HIPBLAS_OP_N;
    status = hipblasLtMatmulDescSetAttribute(plan->desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    if (status == HIPBLAS_STATUS_SUCCESS) {
        status = hipblasLtMatmulDescSetAttribute(plan->desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    }
    if (status == HIPBLAS_STATUS_SUCCESS) {
        status = hipblasLtMatmulDescSetAttribute(plan->desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
    }
    if (status == HIPBLAS_STATUS_SUCCESS && epilogue_id != 0) {
        status = hipblasLtMatmulDescSetAttribute(
            plan->desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
        if (status == HIPBLAS_STATUS_SUCCESS) {
            const hipDataType bias_type = HIP_R_32F;
            status = hipblasLtMatmulDescSetAttribute(
                plan->desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(bias_type));
        }
    }

    // Column-major view of row-major Y[m, n] is [n, m] = W[k, n]^T * X[k, m].
    if (status == HIPBLAS_STATUS_SUCCESS) {
        status = hipblasLtMatrixLayoutCreate(&plan->a_desc, in_type, k, n, k);
    }
    if (status == HIPBLAS_STATUS_SUCCESS) {
        status = hipblasLtMatrixLayoutCreate(&plan->b_desc, in_type, k, m, k);
    }
    if (status == HIPBLAS_STATUS_SUCCESS) {
        status = hipblasLtMatrixLayoutCreate(&plan->c_desc, out_type, n, m, n);
    }
    if (status == HIPBLAS_STATUS_SUCCESS) {
        status = hipblasLtMatmulPreferenceCreate(&plan->pref);
    }
    if (status == HIPBLAS_STATUS_SUCCESS) {
        status = hipblasLtMatmulPreferenceSetAttribute(
            plan->pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &ctx->workspace_bytes, sizeof(ctx->workspace_bytes));
    }
    if (status != HIPBLAS_STATUS_SUCCESS) return fail(static_cast<int>(status));

    hipblasLtMatmulHeuristicResult_t heuristic{};
    int returned = 0;
    status = hipblasLtMatmulAlgoGetHeuristic(
        ctx->handle, plan->desc, plan->a_desc, plan->b_desc, plan->c_desc, plan->c_desc,
        plan->pref, 1, &heuristic, &returned);
    if (status != HIPBLAS_STATUS_SUCCESS) return fail(static_cast<int>(status));
    if (returned == 0) return fail(-3);

    plan->algo = heuristic.algo;
    *out_plan = plan;
    return 0;
}

extern "C" int lt_plan_run(
    void *raw_plan,
    hipStream_t stream,
    const void *x,
    const void *w,
    void *y
) {
    if (!raw_plan) return -1;
    auto *plan = static_cast<LtPlan *>(raw_plan);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const auto status = hipblasLtMatmul(
        plan->ctx->handle, plan->desc,
        &alpha, w, plan->a_desc,
        x, plan->b_desc,
        &beta, y, plan->c_desc,
        y, plan->c_desc,
        &plan->algo,
        plan->ctx->workspace, plan->ctx->workspace_bytes,
        stream);
    return static_cast<int>(status);
}

// Convenience one-shot wrapper for callers that do not cache a plan.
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
    void *plan = nullptr;
    const int create_st = lt_plan_create(raw, m, n, k, dtype_mode, epilogue_id, bias, &plan);
    if (create_st != 0) return create_st;
    const int run_st = lt_plan_run(plan, stream, x, w, y);
    lt_plan_destroy(plan);
    return run_st;
}

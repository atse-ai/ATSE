// Context lifecycle, memory, copies, events, cuBLAS GEMM.
#include <string>

#include "context.hpp"

using atse::cuda::dptr;
using atse::cuda::set_error;

static atse_cuda_status cublas_status(cublasStatus_t s, const char* what) {
    if (s == CUBLAS_STATUS_SUCCESS) return ATSE_CUDA_OK;
    set_error(std::string(what) + " failed: cuBLAS status " + std::to_string(static_cast<int>(s)));
    return ATSE_CUDA_ERR_CUBLAS;
}

extern "C" {

atse_cuda_status atse_cuda_ctx_create(int32_t device, atse_cuda_ctx** out) {
    if (!out) { set_error("null argument"); return ATSE_CUDA_ERR_INVALID_ARG; }
    *out = nullptr;
    atse::cuda::DeviceLock dl(atse::cuda::device_mutex());
    ATSE_CUDA_TRY(cudaSetDevice(device));
    auto* ctx = new atse_cuda_ctx();
    ctx->device = device;
    cudaError_t e = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) {
        delete ctx;
        set_error(std::string("cudaStreamCreate: ") + cudaGetErrorString(e));
        return ATSE_CUDA_ERR_RUNTIME;
    }
    cublasStatus_t cs = cublasCreate(&ctx->cublas);
    if (cs == CUBLAS_STATUS_SUCCESS) cs = cublasSetStream(ctx->cublas, ctx->stream);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        if (ctx->cublas) cublasDestroy(ctx->cublas);
        cudaStreamDestroy(ctx->stream);
        delete ctx;
        return cublas_status(cs, "cublasCreate");
    }
    ctx->pool = new atse::cuda::Pool(device);
    if (cudaMalloc(&ctx->cublas_ws, kCublasWorkspace) != cudaSuccess ||
        cublasSetWorkspace(ctx->cublas, ctx->cublas_ws, kCublasWorkspace) != CUBLAS_STATUS_SUCCESS) {
        atse_cuda_ctx_destroy(ctx);
        set_error("failed to allocate cuBLAS workspace");
        return ATSE_CUDA_ERR_OUT_OF_MEMORY;
    }
    *out = ctx;
    return ATSE_CUDA_OK;
}

void atse_cuda_ctx_destroy(atse_cuda_ctx* ctx) {
    if (!ctx) return;
    atse::cuda::DeviceLock dl(atse::cuda::device_mutex());
    cudaSetDevice(ctx->device);
    cudaStreamSynchronize(ctx->stream);
    if (ctx->side) {
        cudaStreamSynchronize(ctx->side);
        cudaEventDestroy(ctx->side_ev_main);
        cudaEventDestroy(ctx->side_ev_done);
        for (cudaEvent_t e : ctx->side_ev_half) if (e) cudaEventDestroy(e);
        cudaStreamDestroy(ctx->side);
    }
    delete ctx->pool;
    cublasDestroy(ctx->cublas);
    if (ctx->cublas_ws) cudaFree(ctx->cublas_ws);
    cudaStreamDestroy(ctx->stream);
    delete ctx;
}

atse_cuda_status atse_cuda_synchronize(atse_cuda_ctx* ctx) {
    ATSE_ENTER(ctx);
    ATSE_CUDA_TRY(cudaStreamSynchronize(ctx->stream));
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_malloc(atse_cuda_ctx* ctx, uint64_t bytes, uint64_t* out_ptr) {
    ATSE_ENTER(ctx);
    if (!out_ptr) { set_error("null argument"); return ATSE_CUDA_ERR_INVALID_ARG; }
    void* p = nullptr;
    cudaError_t e = ctx->pool->alloc(bytes ? bytes : 1, &p);
    if (e == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        set_error("out of device memory allocating " + std::to_string(bytes) + " bytes");
        return ATSE_CUDA_ERR_OUT_OF_MEMORY;
    }
    ATSE_CUDA_TRY(e);
    *out_ptr = reinterpret_cast<uint64_t>(p);
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_free(atse_cuda_ctx* ctx, uint64_t ptr) {
    if (!ctx) { set_error("null context"); return ATSE_CUDA_ERR_INVALID_ARG; }
    if (ptr == 0) return ATSE_CUDA_OK;
    if (!ctx->pool->free(dptr<void>(ptr))) { set_error("pointer not owned by this context"); return ATSE_CUDA_ERR_INVALID_ARG; }
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_pool_trim(atse_cuda_ctx* ctx) {
    ATSE_ENTER(ctx);
    ctx->pool->trim();
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_pool_reserve(atse_cuda_ctx* ctx, uint64_t bytes) {
    ATSE_ENTER(ctx);
    cudaError_t e = ctx->pool->reserve((size_t)bytes);
    if (e == cudaErrorInvalidValue) { set_error("pool arena already reserved"); return ATSE_CUDA_ERR_INVALID_ARG; }
    if (e != cudaSuccess) { set_error(std::string("pool_reserve: ") + cudaGetErrorString(e)); return ATSE_CUDA_ERR_OUT_OF_MEMORY; }
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_pool_stats_get(atse_cuda_ctx* ctx, atse_cuda_pool_stats* out) {
    if (!ctx || !out) { set_error("null argument"); return ATSE_CUDA_ERR_INVALID_ARG; }
    *out = ctx->pool->stats();
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_mem_info(atse_cuda_ctx* ctx, uint64_t* free_bytes, uint64_t* total_bytes) {
    ATSE_ENTER(ctx);
    size_t f = 0, t = 0;
    ATSE_CUDA_TRY(cudaMemGetInfo(&f, &t));
    *free_bytes = f;
    *total_bytes = t;
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_host_alloc_pinned(uint64_t bytes, void** out) {
    if (!out) { set_error("null argument"); return ATSE_CUDA_ERR_INVALID_ARG; }
    atse::cuda::DeviceLock dl(atse::cuda::device_mutex());
    ATSE_CUDA_TRY(cudaHostAlloc(out, bytes ? bytes : 1, cudaHostAllocPortable));
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_host_free_pinned(void* ptr) {
    atse::cuda::DeviceLock dl(atse::cuda::device_mutex());
    if (ptr) ATSE_CUDA_TRY(cudaFreeHost(ptr));
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_memcpy_h2d(atse_cuda_ctx* ctx, uint64_t dst, const void* src, uint64_t bytes) {
    ATSE_ENTER(ctx);
    ATSE_CUDA_TRY(cudaMemcpyAsync(dptr<void>(dst), src, bytes, cudaMemcpyHostToDevice, ctx->stream));
    return ATSE_CUDA_OK;
}

// X5c: copy on the side stream after the context stream's work enqueued so far (the destination may still be read by
// it); atse_cuda_side_join makes the context stream wait for the copies. `src` should be pinned (else no overlap).
atse_cuda_status atse_cuda_side_h2d(atse_cuda_ctx* ctx, uint64_t dst, const void* src, uint64_t bytes) {
    ATSE_ENTER(ctx);
    if (!ctx->side) {
        ATSE_CUDA_TRY(cudaStreamCreateWithFlags(&ctx->side, cudaStreamNonBlocking));
        ATSE_CUDA_TRY(cudaEventCreateWithFlags(&ctx->side_ev_main, cudaEventDisableTiming));
        ATSE_CUDA_TRY(cudaEventCreateWithFlags(&ctx->side_ev_done, cudaEventDisableTiming));
    }
    ATSE_CUDA_TRY(cudaEventRecord(ctx->side_ev_main, ctx->stream));
    ATSE_CUDA_TRY(cudaStreamWaitEvent(ctx->side, ctx->side_ev_main, 0));
    ATSE_CUDA_TRY(cudaMemcpyAsync(dptr<void>(dst), src, bytes, cudaMemcpyHostToDevice, ctx->side));
    ATSE_CUDA_TRY(cudaEventRecord(ctx->side_ev_done, ctx->side));
    return ATSE_CUDA_OK;
}

// 12-31: copies from a small page-locked ring beside work that is enqueued after side_mark: only the work before the mark has to
// be done first (it may still read the destination).
atse_cuda_status atse_cuda_side_mark(atse_cuda_ctx* ctx) {
    ATSE_ENTER(ctx);
    if (!ctx->side) {
        ATSE_CUDA_TRY(cudaStreamCreateWithFlags(&ctx->side, cudaStreamNonBlocking));
        ATSE_CUDA_TRY(cudaEventCreateWithFlags(&ctx->side_ev_main, cudaEventDisableTiming));
        ATSE_CUDA_TRY(cudaEventCreateWithFlags(&ctx->side_ev_done, cudaEventDisableTiming));
    }
    for (cudaEvent_t& e : ctx->side_ev_half) {
        if (!e) ATSE_CUDA_TRY(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    ATSE_CUDA_TRY(cudaEventRecord(ctx->side_ev_main, ctx->stream));
    ATSE_CUDA_TRY(cudaStreamWaitEvent(ctx->side, ctx->side_ev_main, 0));
    return ATSE_CUDA_OK;
}

// `half` 0 or 1: the part of the ring `src` lies in; side_wait(half) waits on the host until it may be written again.
atse_cuda_status atse_cuda_side_put(atse_cuda_ctx* ctx, uint64_t dst, const void* src, uint64_t bytes, int32_t half) {
    ATSE_ENTER(ctx);
    if (!ctx->side || !ctx->side_ev_half[half & 1]) { set_error("side_put without side_mark"); return ATSE_CUDA_ERR_INVALID_ARG; }
    ATSE_CUDA_TRY(cudaMemcpyAsync(dptr<void>(dst), src, bytes, cudaMemcpyHostToDevice, ctx->side));
    ATSE_CUDA_TRY(cudaEventRecord(ctx->side_ev_half[half & 1], ctx->side));
    ATSE_CUDA_TRY(cudaEventRecord(ctx->side_ev_done, ctx->side));
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_side_wait(atse_cuda_ctx* ctx, int32_t half) {
    ATSE_ENTER(ctx);
    if (ctx->side_ev_half[half & 1]) ATSE_CUDA_TRY(cudaEventSynchronize(ctx->side_ev_half[half & 1]));
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_side_join(atse_cuda_ctx* ctx) {
    ATSE_ENTER(ctx);
    if (ctx->side) ATSE_CUDA_TRY(cudaStreamWaitEvent(ctx->stream, ctx->side_ev_done, 0));
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_memcpy_d2h(atse_cuda_ctx* ctx, void* dst, uint64_t src, uint64_t bytes) {
    ATSE_ENTER(ctx);
    ATSE_CUDA_TRY(cudaMemcpyAsync(dst, dptr<void>(src), bytes, cudaMemcpyDeviceToHost, ctx->stream));
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_memcpy_d2d(atse_cuda_ctx* ctx, uint64_t dst, uint64_t src, uint64_t bytes) {
    ATSE_ENTER(ctx);
    ATSE_CUDA_TRY(cudaMemcpyAsync(dptr<void>(dst), dptr<void>(src), bytes, cudaMemcpyDeviceToDevice, ctx->stream));
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_memset(atse_cuda_ctx* ctx, uint64_t dst, int32_t value, uint64_t bytes) {
    ATSE_ENTER(ctx);
    ATSE_CUDA_TRY(cudaMemsetAsync(dptr<void>(dst), value, bytes, ctx->stream));
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_memcpy2d_d2d(atse_cuda_ctx* ctx, uint64_t dst, uint64_t dpitch, uint64_t src, uint64_t spitch,
                                        uint64_t width, uint64_t height) {
    ATSE_ENTER(ctx);
    ATSE_CUDA_TRY(cudaMemcpy2DAsync(dptr<void>(dst), dpitch, dptr<void>(src), spitch, width, height,
                                    cudaMemcpyDeviceToDevice, ctx->stream));
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_event_record(atse_cuda_ctx* ctx, uint64_t* out_event) {
    ATSE_ENTER(ctx);
    cudaEvent_t ev;
    ATSE_CUDA_TRY(cudaEventCreate(&ev));
    ATSE_CUDA_TRY(cudaEventRecord(ev, ctx->stream));
    *out_event = reinterpret_cast<uint64_t>(ev);
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_event_elapsed_ms(atse_cuda_ctx* ctx, uint64_t start, uint64_t end, float* out_ms) {
    ATSE_ENTER(ctx);
    auto s = reinterpret_cast<cudaEvent_t>(start);
    auto e = reinterpret_cast<cudaEvent_t>(end);
    ATSE_CUDA_TRY(cudaEventSynchronize(e));
    ATSE_CUDA_TRY(cudaEventElapsedTime(out_ms, s, e));
    cudaEventDestroy(s);
    cudaEventDestroy(e);
    return ATSE_CUDA_OK;
}

// The device lock is held from graph_begin until graph_end / graph_abort on
// the same thread, so no other thread can invalidate the capture.
atse_cuda_status atse_cuda_graph_begin(atse_cuda_ctx* ctx) {
    ATSE_ENTER(ctx);
    atse::cuda::device_mutex().lock();
    cudaError_t e = cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal);
    if (e != cudaSuccess) {
        atse::cuda::device_mutex().unlock();
        set_error(std::string("cudaStreamBeginCapture: ") + cudaGetErrorString(e));
        return ATSE_CUDA_ERR_RUNTIME;
    }
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_graph_end(atse_cuda_ctx* ctx, uint64_t* out_graph) {
    struct Unlock { ~Unlock() { atse::cuda::device_mutex().unlock(); } } unlock;
    ATSE_ENTER(ctx);
    cudaGraph_t g = nullptr;
    ATSE_CUDA_TRY(cudaStreamEndCapture(ctx->stream, &g));
    cudaGraphExec_t exec = nullptr;
    cudaError_t e = cudaGraphInstantiate(&exec, g, 0);
    cudaGraphDestroy(g);
    ATSE_CUDA_TRY(e);
    *out_graph = reinterpret_cast<uint64_t>(exec);
    return ATSE_CUDA_OK;
}

void atse_cuda_graph_abort(atse_cuda_ctx* ctx) {
    if (!ctx) return;
    cudaSetDevice(ctx->device);
    cudaGraph_t g = nullptr;
    if (cudaStreamEndCapture(ctx->stream, &g) == cudaSuccess && g) cudaGraphDestroy(g);
    (void)cudaGetLastError();
    atse::cuda::device_mutex().unlock();
}

atse_cuda_status atse_cuda_graph_launch(atse_cuda_ctx* ctx, uint64_t graph) {
    ATSE_ENTER(ctx);
    ATSE_CUDA_TRY(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(graph), ctx->stream));
    return ATSE_CUDA_OK;
}

void atse_cuda_graph_destroy(uint64_t graph) {
    if (graph) cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(graph));
}

atse_cuda_status atse_cuda_gemm_bf16(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t y, int32_t m, int32_t n,
                                     int32_t k, float beta) {
    ATSE_ENTER(ctx);
    if (m <= 0 || n <= 0 || k <= 0) { set_error("gemm: non-positive dimension"); return ATSE_CUDA_ERR_INVALID_ARG; }
    const float alpha = 1.0f;
    // Row-major Y[M,N] = X[M,K] W[N,K]^T  <=>  column-major Y^T[N,M] = W^T(op T) . X^T.
    return cublas_status(
        cublasGemmEx(ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, dptr<void>(w), CUDA_R_16BF, k,
                     dptr<void>(x), CUDA_R_16BF, k, &beta, dptr<void>(y), CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT),
        "cublasGemmEx");
}

atse_cuda_status atse_cuda_gemm_bf16_ldc(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t y, int32_t m,
                                         int32_t n, int32_t k, int32_t ldc, float beta) {
    ATSE_ENTER(ctx);
    if (m <= 0 || n <= 0 || k <= 0) { set_error("gemm: non-positive dimension"); return ATSE_CUDA_ERR_INVALID_ARG; }
    if (ldc < n) { set_error("gemm: ldc < n"); return ATSE_CUDA_ERR_INVALID_ARG; }
    const float alpha = 1.0f;
    return cublas_status(
        cublasGemmEx(ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, dptr<void>(w), CUDA_R_16BF, k,
                     dptr<void>(x), CUDA_R_16BF, k, &beta, dptr<void>(y), CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT),
        "cublasGemmEx");
}

}  // extern "C"

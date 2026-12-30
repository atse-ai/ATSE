// 12-29 (G3): a step with experts in system RAM as ONE launch graph. In every such layer the card writes the experts' input and the routing
// to page-locked memory and raises a flag (post); the processor, which polls the flag, writes its experts' sum and raises its own flag;
// the card, which went on with its own experts, waits for that flag and adds the sum (take). No driver call per layer: a round trip costs
// ~13 us instead of ~80 with one graph per layer on Windows.
#include <cstdint>

#include "../src/context.hpp"

using atse::cuda::dptr;
using atse::cuda::launch_status;
using atse::cuda::set_error;

namespace {

constexpr int SIG_THREADS = 1024;

__global__ void __launch_bounds__(SIG_THREADS) k_moe_post(const uint32_t* __restrict__ x, const uint32_t* __restrict__ w,
                                                          const uint32_t* __restrict__ idx, int nx, int ns, uint32_t* __restrict__ host,
                                                          volatile uint32_t* flag) {
    for (int i = threadIdx.x; i < nx; i += SIG_THREADS) host[i] = x[i];
    for (int i = threadIdx.x; i < ns; i += SIG_THREADS) {
        host[nx + i] = w[i];
        host[nx + ns + i] = idx[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *flag = 1;
        __threadfence_system();
    }
}

// flag 1: nothing to add; 2: add host [n]. Gives up after `limit` cycles (a stopped process must not hang the card) and says so.
__global__ void __launch_bounds__(SIG_THREADS) k_moe_take(float* __restrict__ o, const float* __restrict__ host, int n,
                                                          const volatile uint32_t* flag, volatile uint32_t* late, long long limit) {
    __shared__ uint32_t got;
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        uint32_t f;
        while ((f = *flag) == 0)
            if (clock64() - t0 > limit) {
                *late = 1;
                f = 1;
                break;
            }
        got = f;
    }
    __syncthreads();
    __threadfence_system();
    if (got != 2) return;
    for (int i = threadIdx.x; i < n; i += SIG_THREADS) o[i] += host[i];
}

}  // namespace

extern "C" {

// Branches: work enqueued between fork and unfork runs beside what the context stream gets after it, until atse_cuda_join.
atse_cuda_status atse_cuda_fork(atse_cuda_ctx* ctx, int32_t b) {
    ATSE_ENTER(ctx);
    if (b < 0 || b >= atse_cuda_ctx::kForks || ctx->fork_now >= 0) {
        set_error("fork: branch 0 or 1, not inside another");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (!ctx->fork_s[b]) {
        ATSE_CUDA_TRY(cudaStreamCreateWithFlags(&ctx->fork_s[b], cudaStreamNonBlocking));
        ATSE_CUDA_TRY(cudaEventCreateWithFlags(&ctx->fork_ev[b], cudaEventDisableTiming));
    }
    if (!ctx->fork_from) ATSE_CUDA_TRY(cudaEventCreateWithFlags(&ctx->fork_from, cudaEventDisableTiming));
    ATSE_CUDA_TRY(cudaEventRecord(ctx->fork_from, ctx->stream));
    ATSE_CUDA_TRY(cudaStreamWaitEvent(ctx->fork_s[b], ctx->fork_from, 0));
    ctx->fork_main = ctx->stream;
    ctx->stream = ctx->fork_s[b];
    ctx->fork_now = b;
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_unfork(atse_cuda_ctx* ctx) {
    ATSE_ENTER(ctx);
    if (ctx->fork_now < 0) return ATSE_CUDA_OK;
    const int b = ctx->fork_now;
    ctx->stream = ctx->fork_main;
    ctx->fork_now = -1;
    ATSE_CUDA_TRY(cudaEventRecord(ctx->fork_ev[b], ctx->fork_s[b]));
    ctx->fork_open[b] = true;
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_join(atse_cuda_ctx* ctx) {
    ATSE_ENTER(ctx);
    for (int b = 0; b < atse_cuda_ctx::kForks; ++b)
        if (ctx->fork_open[b]) {
            ctx->fork_open[b] = false;
            ATSE_CUDA_TRY(cudaStreamWaitEvent(ctx->stream, ctx->fork_ev[b], 0));
        }
    return ATSE_CUDA_OK;
}

// n copies on the side stream as atse_cuda_side_h2d, with one pair of events for all
atse_cuda_status atse_cuda_side_h2d_many(atse_cuda_ctx* ctx, int32_t n, const uint64_t* dst, const void* const* src, const uint64_t* bytes) {
    if (n <= 0) return ATSE_CUDA_OK;
    const atse_cuda_status r = atse_cuda_side_h2d(ctx, dst[0], src[0], bytes[0]);
    if (r != ATSE_CUDA_OK || n == 1) return r;
    ATSE_ENTER(ctx);
    for (int i = 1; i < n; ++i)
        ATSE_CUDA_TRY(cudaMemcpyAsync(dptr<void>(dst[i]), src[i], bytes[i], cudaMemcpyHostToDevice, ctx->side));
    ATSE_CUDA_TRY(cudaEventRecord(ctx->side_ev_done, ctx->side));
    return ATSE_CUDA_OK;
}

// Windows collects launches before it hands them to the card; asking for the stream's state sends them.
atse_cuda_status atse_cuda_flush(atse_cuda_ctx* ctx) {
    ATSE_ENTER(ctx);
    const cudaError_t e = cudaStreamQuery(ctx->stream);
    if (e != cudaSuccess && e != cudaErrorNotReady) {
        set_error(cudaGetErrorString(e));
        return ATSE_CUDA_ERR_RUNTIME;
    }
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_moe_post(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t idx, int32_t nx, int32_t ns, uint64_t host,
                                    uint64_t flag) {
    ATSE_ENTER(ctx);
    if (nx <= 0 || ns <= 0 || !host || (flag & 3)) {
        set_error("moe_post: sizes > 0, page-locked buffers");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_moe_post<<<1, SIG_THREADS, 0, ctx->stream>>>(dptr<uint32_t>(x), dptr<uint32_t>(w), dptr<uint32_t>(idx), nx, ns, dptr<uint32_t>(host),
                                                   dptr<uint32_t>(flag));
    return launch_status("moe_post");
}

atse_cuda_status atse_cuda_moe_take(atse_cuda_ctx* ctx, uint64_t o, uint64_t host, int32_t n, uint64_t flag, uint64_t late) {
    ATSE_ENTER(ctx);
    if (n <= 0 || !host || (flag & 3) || (late & 3)) {
        set_error("moe_take: n > 0, page-locked buffers");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    // ~1 s at 2.5-3 GHz: below the 2 s after which Windows resets a card
    k_moe_take<<<1, SIG_THREADS, 0, ctx->stream>>>(dptr<float>(o), dptr<float>(host), n, dptr<uint32_t>(flag), dptr<uint32_t>(late),
                                                   3000000000ll);
    return launch_status("moe_take");
}

}  // extern "C"

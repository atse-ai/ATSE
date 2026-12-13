// Mixture-of-experts and GLM-4.5 attention helpers (2026-12-12, docs/MOE_PLAN.md step 2).
//
//   add_bias              x [rows][cols] += b [cols]                 (q / k / v projection bias)
//   rope_partial          rotate-half RoPE on the first rot_dim dims of each head, the rest untouched
//                         (transformers apply_rotary_pos_emb with partial_rotary_factor; inv_freq over rot_dim)
//   gather_rows           dst [n][cols] = src [idx[i]][cols]           (the tokens routed to one expert)
//   scatter_add_scaled    dst [idx[i]][cols] += w[i] * src [i][cols]   (weighted expert output back to its tokens)
//
// All f32. idx / w are device arrays the engine uploads per expert call. Within one call a token appears at most once
// (top-k picks distinct experts), so the scatter needs no atomics.
#include <cstdint>

#include "../src/context.hpp"

using atse::cuda::dptr;
using atse::cuda::launch_status;
using atse::cuda::set_error;

namespace {

constexpr int kT = 256;

__global__ void k_add_bias(float* x, const float* b, uint64_t rows, int cols) {
    uint64_t n = rows * (uint64_t)cols;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        x[i] += b[i % cols];
}

// grid: tokens * heads, block: rot_dim / 2
template <bool SC>
__global__ void k_rope_partial(float* x, const int* pos, int heads, int head_dim, int rot_dim, float theta,
                               const float* tab, float ms) {
    int th = blockIdx.x, t = th / heads, d = threadIdx.x, half = rot_dim / 2;
    if (d >= half) return;
    float c, s;
    if constexpr (SC) {
        float ang = (float)pos[t] * tab[d];
        c = cosf(ang) * ms;
        s = sinf(ang) * ms;
    } else {
        float inv_freq = 1.0f / powf(theta, (2.0f * d) / rot_dim);
        float ang = (float)pos[t] * inv_freq;
        c = cosf(ang);
        s = sinf(ang);
    }
    float* v = x + (uint64_t)th * head_dim;
    float a = v[d], b = v[d + half];
    v[d] = a * c - b * s;
    v[d + half] = b * c + a * s;
}

// grid: n rows
__global__ void k_gather_rows(const float* src, const int* idx, float* dst, int cols) {
    const float* s = src + (uint64_t)idx[blockIdx.x] * cols;
    float* d = dst + (uint64_t)blockIdx.x * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) d[i] = s[i];
}

// grid: n rows
__global__ void k_scatter_add_scaled(const float* src, const int* idx, const float* w, float* dst, int cols) {
    float wi = w[blockIdx.x];
    const float* s = src + (uint64_t)blockIdx.x * cols;
    float* d = dst + (uint64_t)idx[blockIdx.x] * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) d[i] += wi * s[i];
}

unsigned blocks(uint64_t n) {
    uint64_t b = (n + kT - 1) / kT;
    return (unsigned)(b > 65535 ? 65535 : (b ? b : 1));
}

}  // namespace

extern "C" {

atse_cuda_status atse_cuda_add_bias(atse_cuda_ctx* ctx, uint64_t x, uint64_t b, int32_t rows, int32_t cols) {
    ATSE_ENTER(ctx);
    if (rows <= 0 || cols <= 0) { set_error("add_bias: bad shape"); return ATSE_CUDA_ERR_INVALID_ARG; }
    k_add_bias<<<blocks((uint64_t)rows * cols), kT, 0, ctx->stream>>>(dptr<float>(x), dptr<float>(b), (uint64_t)rows, cols);
    return launch_status("add_bias");
}

atse_cuda_status atse_cuda_rope_partial(atse_cuda_ctx* ctx, uint64_t x, uint64_t positions, int32_t tokens, int32_t heads,
                                        int32_t head_dim, int32_t rot_dim, float theta) {
    ATSE_ENTER(ctx);
    if (rot_dim % 2 || rot_dim <= 0 || rot_dim > head_dim || head_dim > 2048 || tokens <= 0 || heads <= 0) {
        set_error("rope_partial: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (ctx->rope_inv_freq && ctx->rope_half != rot_dim / 2) {
        set_error("rope_partial: scaled-RoPE table size != rot_dim / 2");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (ctx->rope_inv_freq)
        k_rope_partial<true><<<tokens * heads, rot_dim / 2, 0, ctx->stream>>>(
            dptr<float>(x), dptr<int>(positions), heads, head_dim, rot_dim, theta, ctx->rope_inv_freq, ctx->rope_mscale);
    else
        k_rope_partial<false><<<tokens * heads, rot_dim / 2, 0, ctx->stream>>>(
            dptr<float>(x), dptr<int>(positions), heads, head_dim, rot_dim, theta, nullptr, 1.0f);
    return launch_status("rope_partial");
}

atse_cuda_status atse_cuda_gather_rows(atse_cuda_ctx* ctx, uint64_t src, uint64_t idx, uint64_t dst, int32_t n,
                                       int32_t cols) {
    ATSE_ENTER(ctx);
    if (n <= 0 || cols <= 0) { set_error("gather_rows: bad shape"); return ATSE_CUDA_ERR_INVALID_ARG; }
    k_gather_rows<<<n, kT, 0, ctx->stream>>>(dptr<float>(src), dptr<int>(idx), dptr<float>(dst), cols);
    return launch_status("gather_rows");
}

atse_cuda_status atse_cuda_scatter_add_scaled(atse_cuda_ctx* ctx, uint64_t src, uint64_t idx, uint64_t w, uint64_t dst,
                                              int32_t n, int32_t cols) {
    ATSE_ENTER(ctx);
    if (n <= 0 || cols <= 0) { set_error("scatter_add_scaled: bad shape"); return ATSE_CUDA_ERR_INVALID_ARG; }
    k_scatter_add_scaled<<<n, kT, 0, ctx->stream>>>(dptr<float>(src), dptr<int>(idx), dptr<float>(w), dptr<float>(dst),
                                                    cols);
    return launch_status("scatter_add_scaled");
}

}  // extern "C"

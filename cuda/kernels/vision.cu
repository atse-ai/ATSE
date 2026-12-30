// Picture network of the hybrid models (12-24): a plain vision transformer over the 16 x 16 patches of one picture. The products
// are atse_cuda_gemm_bf16; these are the small steps between them. Reference: transformers models/qwen3_5 (Qwen3_5VisionModel).
// n = patches, c = width, heads of hd = c / heads. Weights bf16 as in the file, sums and norms f32.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "../src/context.hpp"

using atse::cuda::dptr;
using atse::cuda::launch_status;
using atse::cuda::set_error;

namespace {

__device__ __forceinline__ float bf(__nv_bfloat16 v) { return __bfloat162float(v); }

// sum of two values over a 256-thread block
__device__ __forceinline__ float2 vis_sum(float2 v, float2* sh) {
    for (int o = 16; o > 0; o >>= 1) {
        v.x += __shfl_xor_sync(0xffffffff, v.x, o);
        v.y += __shfl_xor_sync(0xffffffff, v.y, o);
    }
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    v = sh[0];
    for (int w = 1; w < 8; ++w) { v.x += sh[w].x; v.y += sh[w].y; }
    __syncthreads();
    return v;
}

// layer norm of a row. grid n, block 256
__global__ void k_vis_norm(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
                           __nv_bfloat16* __restrict__ y, int c, float eps) {
    __shared__ float2 sh[8];
    const float* r = x + (size_t)blockIdx.x * c;
    float2 s = make_float2(0.f, 0.f);
    for (int i = threadIdx.x; i < c; i += 256) s.x += r[i];
    const float mean = vis_sum(s, sh).x / c;
    s = make_float2(0.f, 0.f);
    for (int i = threadIdx.x; i < c; i += 256) { const float d = r[i] - mean; s.y += d * d; }
    const float inv = rsqrtf(vis_sum(s, sh).y / c + eps);
    for (int i = threadIdx.x; i < c; i += 256) y[(size_t)blockIdx.x * c + i] = __float2bfloat16((r[i] - mean) * inv * bf(w[i]) + bf(b[i]));
}

// out = act(y + bias): 0 none, 1 GELU (tanh form), 2 GELU (erf)
__global__ void k_vis_act(const float* __restrict__ y, const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ out, size_t n,
                          int c, int act) {
    const size_t e = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (e >= n) return;
    float v = y[e] + bf(b[e % c]);
    if (act == 1) v = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    if (act == 2) v = 0.5f * v * (1.f + erff(v * 0.7071067811865476f));
    out[e] = __float2bfloat16(v);
}

// x += y + bias
__global__ void k_vis_add(float* __restrict__ x, const float* __restrict__ y, const __nv_bfloat16* __restrict__ b, size_t n, int c) {
    const size_t e = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (e < n) x[e] += y[e] + bf(b[e % c]);
}

// Heads h0 .. h0 + nh of the projection, y [3][n][nh][hd] (queries, keys, values) + their bias -> queries f32 [n][nh][pad], keys and
// values f16 [nh][n][pad], zeros past hd; queries and keys with the two-axis rotary embedding (first half of the angles from the
// patch's row, second half from its column)
__global__ void k_vis_qkv(const float* __restrict__ y, const __nv_bfloat16* __restrict__ bias, const int* __restrict__ hw,
                          float* __restrict__ q, __half* __restrict__ k, __half* __restrict__ v, int n, int c, int h0, int nh, int hd,
                          int pad, float theta) {
    const size_t e = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (e >= (size_t)n * nh * pad) return;
    const int m = hd / 2, f = m / 2, t = e / (nh * pad), h = (e / pad) % nh, i = e % pad;
    const size_t d = ((size_t)h * n + t) * pad + i, part = (size_t)n * nh * hd;
    if (i >= hd) {
        q[e] = 0.f;
        k[d] = v[d] = __float2half(0.f);
        return;
    }
    const float* r = y + ((size_t)t * nh + h) * hd;
    const __nv_bfloat16* b = bias + (h0 + h) * hd;
    v[d] = __float2half(r[2 * part + i] + bf(b[2 * c + i]));
    const int j = i % m, o = i < m ? i + m : i - m;
    const float ang = (float)hw[t * 2 + (j >= f)] * powf(theta, -(float)(2 * (j % f)) / (float)m);
    const float cs = cosf(ang), sn = i < m ? -sinf(ang) : sinf(ang);
    q[e] = (r[i] + bf(b[i])) * cs + (r[o] + bf(b[o])) * sn;
    k[d] = __float2half((r[part + i] + bf(b[c + i])) * cs + (r[part + o] + bf(b[c + o])) * sn);
}

// outputs [n][nh][pad] of heads h0 .. into their columns of [n][c]
__global__ void k_vis_put(const float* __restrict__ y, __nv_bfloat16* __restrict__ out, int n, int c, int h0, int nh, int hd, int pad) {
    const size_t e = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (e >= (size_t)n * nh * hd) return;
    const size_t t = e / (nh * hd);
    const int a = e % (nh * hd);
    out[t * c + h0 * hd + a] = __float2bfloat16(y[(t * nh + a / hd) * pad + a % hd]);
}

unsigned blocks(size_t n) { return (unsigned)((n + 255) / 256); }

}  // namespace

extern "C" {

atse_cuda_status atse_cuda_vis_norm(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t b, uint64_t y, int32_t n, int32_t c, float eps) {
    ATSE_ENTER(ctx);
    if (n <= 0 || c <= 0) { set_error("vis_norm: bad shape"); return ATSE_CUDA_ERR_INVALID_ARG; }
    using B = __nv_bfloat16;
    k_vis_norm<<<(unsigned)n, 256, 0, ctx->stream>>>(dptr<float>(x), dptr<B>(w), dptr<B>(b), dptr<B>(y), c, eps);
    return launch_status("vis_norm");
}

atse_cuda_status atse_cuda_vis_act(atse_cuda_ctx* ctx, uint64_t y, uint64_t bias, uint64_t out, int32_t n, int32_t c, int32_t act) {
    ATSE_ENTER(ctx);
    if (n <= 0 || c <= 0 || act < 0 || act > 2) { set_error("vis_act: bad arguments"); return ATSE_CUDA_ERR_INVALID_ARG; }
    using B = __nv_bfloat16;
    k_vis_act<<<blocks((size_t)n * c), 256, 0, ctx->stream>>>(dptr<float>(y), dptr<B>(bias), dptr<B>(out), (size_t)n * c, c, act);
    return launch_status("vis_act");
}

atse_cuda_status atse_cuda_vis_add(atse_cuda_ctx* ctx, uint64_t x, uint64_t y, uint64_t bias, int32_t n, int32_t c) {
    ATSE_ENTER(ctx);
    if (n <= 0 || c <= 0) { set_error("vis_add: bad shape"); return ATSE_CUDA_ERR_INVALID_ARG; }
    k_vis_add<<<blocks((size_t)n * c), 256, 0, ctx->stream>>>(dptr<float>(x), dptr<float>(y), dptr<__nv_bfloat16>(bias), (size_t)n * c, c);
    return launch_status("vis_add");
}

atse_cuda_status atse_cuda_vis_qkv(atse_cuda_ctx* ctx, uint64_t y, uint64_t bias, uint64_t hw, uint64_t q, uint64_t k, uint64_t v,
                                   int32_t n, int32_t c, int32_t h0, int32_t nh, int32_t hd, int32_t pad, float theta) {
    ATSE_ENTER(ctx);
    if (n <= 0 || h0 < 0 || nh <= 0 || hd <= 0 || hd % 4 || pad < hd || (h0 + nh) * hd > c) {
        set_error("vis_qkv: bad shape"); return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_vis_qkv<<<blocks((size_t)n * nh * pad), 256, 0, ctx->stream>>>(dptr<float>(y), dptr<__nv_bfloat16>(bias), dptr<int>(hw), dptr<float>(q),
                                                                     dptr<__half>(k), dptr<__half>(v), n, c, h0, nh, hd, pad, theta);
    return launch_status("vis_qkv");
}

atse_cuda_status atse_cuda_vis_put(atse_cuda_ctx* ctx, uint64_t y, uint64_t out, int32_t n, int32_t c, int32_t h0, int32_t nh, int32_t hd,
                                   int32_t pad) {
    ATSE_ENTER(ctx);
    if (n <= 0 || h0 < 0 || nh <= 0 || hd <= 0 || pad < hd || (h0 + nh) * hd > c) {
        set_error("vis_put: bad shape"); return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_vis_put<<<blocks((size_t)n * nh * hd), 256, 0, ctx->stream>>>(dptr<float>(y), dptr<__nv_bfloat16>(out), n, c, h0, nh, hd, pad);
    return launch_status("vis_put");
}

// Three-axis rotary positions (time, row, column) for the rows whose slot numbers are at pos .. pos + rows: `rows3` [rows][3]. The
// attention of the hybrid models takes its angles from there while set (0 = off: angle position = slot). Angle j of a head uses the
// row for j % 3 == 1 below 3 * sh, the column for j % 3 == 2 below 3 * sw, else the time.
atse_cuda_status atse_cuda_hyb_rope_rows(atse_cuda_ctx* ctx, uint64_t pos, uint64_t rows3, int32_t sh, int32_t sw) {
    ATSE_ENTER(ctx);
    if ((rows3 && !pos) || sh < 0 || sw < 0) { set_error("hyb_rope_rows: bad arguments"); return ATSE_CUDA_ERR_INVALID_ARG; }
    ctx->rope_pos = rows3 ? dptr<int>(pos) : nullptr;
    ctx->rope_rows3 = rows3 ? dptr<int>(rows3) : nullptr;
    ctx->rope_sh = sh;
    ctx->rope_sw = sw;
    return ATSE_CUDA_OK;
}

}  // extern "C"

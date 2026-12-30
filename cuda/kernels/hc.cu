// Hyper-connection hybrid models (2026-12-24): several residual streams per token, a hashed n-gram memory (PLE) and
// block-selecting attention (QSA). Reference math: transformers models/qwen4_exp/modeling_qwen4_exp.py.
//
// Layouts (f32 unless noted), S = streams, h = hidden, C = S * h:
//   residual x        [tokens][S][h]
//   mix weights       norm [C] (already 1 + w); inj [S][C]
//   mixed             [tokens][h];   inject [tokens][S]
//   n-gram history    [HC_HIST][C]: the conv inputs of the last HC_HIST positions
//   index keys (half) [blocks][128]; raw ring [HC_RING][128] (row = position % HC_RING)
//   selection (i32)   [tokens][HC_SEL + 2]: block ids ascending, [HC_SEL] = how many, [HC_SEL + 1] = tail start
// Every kernel reads positions from the device, so a captured decode graph replays at any position.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "../src/context.hpp"
#include "rope_rows.cuh"

using atse::cuda::dptr;
using atse::cuda::launch_status;
using atse::cuda::set_error;

namespace {

constexpr int HC_HIST = 25;   // 9 rows the dilated conv needs + 16 that a rollback may drop
constexpr int HC_DIL = 3;
constexpr int HC_RING = 64;
constexpr int HC_SEL = 512;   // blocks kept per query
constexpr int HC_BLK = 4;     // tokens per block
constexpr int HC_IDX = 128;   // index head width
constexpr int HC_QH = 4;      // index query heads
constexpr int HC_HD = 256;    // attention head width

__device__ __forceinline__ float hc_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float hc_silu(float x) { return x / (1.f + expf(-x)); }

// sum of N values over a 256-thread block; every thread gets the result
template <int N>
__device__ __forceinline__ void hc_sum(float (&v)[N], float* sh) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int j = 0; j < N; ++j) {
        for (int o = 16; o > 0; o >>= 1) v[j] += __shfl_xor_sync(0xffffffff, v[j], o);
        if (lane == 0) sh[j * 8 + wid] = v[j];
    }
    __syncthreads();
    for (int j = 0; j < N; ++j) {
        float s = 0.f;
        for (int w = 0; w < 8; ++w) s += sh[j * 8 + w];
        v[j] = s;
    }
    __syncthreads();
}

// 12-29: prompt pieces may keep the normalized streams and the gates as half-size numbers (half the memory traffic)
__device__ __forceinline__ float hc_f(float v) { return v; }
__device__ __forceinline__ float hc_f(__half v) { return __half2float(v); }
__device__ __forceinline__ void hc_put(float* y, float v) { *y = v; }
__device__ __forceinline__ void hc_put(__half* y, float v) { *y = __float2half(v); }

// y_s = x_s * rsqrt(mean(x_s^2) + eps) * w_s. grid tokens * S, block 256
template <class T>
__global__ void k_hc_norm(const float* __restrict__ x, const float* __restrict__ w, T* __restrict__ y, int S, int h,
                          float eps) {
    __shared__ float sh[8];
    const int s = blockIdx.x % S;
    const size_t b = (size_t)blockIdx.x * h;
    float a[1] = {0.f};
    for (int i = threadIdx.x; i < h; i += 256) a[0] += x[b + i] * x[b + i];
    hc_sum<1>(a, sh);
    const float inv = rsqrtf(a[0] / h + eps);
    for (int i = threadIdx.x; i < h; i += 256) hc_put(y + b + i, x[b + i] * inv * w[s * h + i]);
}

// lo = silu(lo / S)
__global__ void k_hc_act(float* lo, size_t n, float inv) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) lo[i] = hc_silu(lo[i] * inv);
}

// mixed = mean over the streams of xn_s * sigmoid(u_s). grid tokens * ceil(h / 256)
template <class T>
__global__ void k_hc_mix(const T* __restrict__ xn, const T* __restrict__ u, float* __restrict__ out, int S, int h) {
    const int nb = (h + 255) / 256, t = blockIdx.x / nb, i = (blockIdx.x % nb) * 256 + threadIdx.x;
    if (i >= h) return;
    const size_t b = (size_t)t * S * h + i;
    float a = 0.f;
    for (int s = 0; s < S; ++s) a += hc_f(xn[b + (size_t)s * h]) * hc_sigmoid(hc_f(u[b + (size_t)s * h]));
    out[(size_t)t * h + i] = a / S;
}

// inject[t][s] = 2 sigmoid(inj_s . xn / S). grid tokens * S, block 256
template <class T>
__global__ void k_hc_inject(const T* __restrict__ xn, const float* __restrict__ inj, float* __restrict__ out, int S,
                            int h) {
    __shared__ float sh[8];
    const int s = blockIdx.x % S, t = blockIdx.x / S, C = S * h;
    float a[1] = {0.f};
    for (int i = threadIdx.x; i < C; i += 256) a[0] += hc_f(xn[(size_t)t * C + i]) * inj[(size_t)s * C + i];
    hc_sum<1>(a, sh);
    if (threadIdx.x == 0) out[blockIdx.x] = 2.f * hc_sigmoid(a[0] / S);
}

// 12-29: k_hc_inject for S = 4 with the streams read once: the same sums in the same order, so the same bits. Block 256: thread i sums
// columns i, i + 256, .. of the C = 4 h, as there. grid tokens
template <class T>
__global__ void k_hc_inject4(const T* __restrict__ xn, const float* __restrict__ inj, float* __restrict__ out, int C) {
    __shared__ float sh[32];
    const T* x = xn + (size_t)blockIdx.x * C;
    float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int i = threadIdx.x; i < C; i += 256) {
        const float v = hc_f(x[i]);
#pragma unroll
        for (int s = 0; s < 4; ++s) a[s] += v * inj[(size_t)s * C + i];
    }
    hc_sum<4>(a, sh);
    if (threadIdx.x < 4) out[(size_t)blockIdx.x * 4 + threadIdx.x] = 2.f * hc_sigmoid(a[threadIdx.x] / 4);
}
template <class T>
void hc_inject(atse_cuda_ctx* ctx, const T* xn, const float* inj, float* out, int tokens, int S, int h) {
    if (S == 4) k_hc_inject4<<<(unsigned)tokens, 256, 0, ctx->stream>>>(xn, inj, out, S * h);
    else k_hc_inject<<<(unsigned)(tokens * S), 256, 0, ctx->stream>>>(xn, inj, out, S, h);
}

// x_s += o * inject_s. grid tokens * ceil(h / 256)
__global__ void k_hc_add(float* __restrict__ x, const float* __restrict__ o, const float* __restrict__ inj, int S, int h) {
    const int nb = (h + 255) / 256, t = blockIdx.x / nb, i = (blockIdx.x % nb) * 256 + threadIdx.x;
    if (i >= h) return;
    const float v = o[(size_t)t * h + i];
    for (int s = 0; s < S; ++s) x[((size_t)t * S + s) * h + i] += v * inj[(size_t)t * S + s];
}

// 12-28: k_hc_add and k_hc_norm in one pass over the streams (prompt pieces): same operations in the same order, so the
// same bits, with x read once instead of three times. h a multiple of 256, at most 2048. grid tokens * S, block 256
__global__ void k_hc_add_norm(float* __restrict__ x, const float* __restrict__ o, const float* __restrict__ inject,
                              const float* __restrict__ w, float* __restrict__ y, int S, int h, float eps) {
    __shared__ float sh[8];
    const int t = blockIdx.x / S, s = blockIdx.x % S, n = h / 256;
    const size_t b = (size_t)blockIdx.x * h + threadIdx.x, ob = (size_t)t * h + threadIdx.x;
    const float g = inject[blockIdx.x];
    float r[8], a[1] = {0.f};
    for (int j = 0; j < n; ++j) {
        float e = x[b + j * 256];
        const float v = o[ob + j * 256];
        e += v * g;
        x[b + j * 256] = r[j] = e;
        a[0] += e * e;
    }
    hc_sum<1>(a, sh);
    const float inv = rsqrtf(a[0] / h + eps);
    for (int j = 0; j < n; ++j) y[b + j * 256] = r[j] * inv * w[s * h + j * 256 + threadIdx.x];
}

// 12-28: k_hc_mix and k_hc_inject in one pass (xn read once instead of S + 1 times), same bits. S = 4, h as above.
// grid tokens, block 256
__global__ void k_hc_mix_inject(const float* __restrict__ xn, const float* __restrict__ u, const float* __restrict__ inj,
                                float* __restrict__ out, float* __restrict__ inject, int h) {
    constexpr int S = 4;
    __shared__ float sh[S * 8];
    const int n = h / 256, C = S * h;
    const size_t b = (size_t)blockIdx.x * C + threadIdx.x;
    float m[8] = {0.f}, a[S] = {0.f};
    for (int s = 0; s < S; ++s)
        for (int j = 0; j < n; ++j) {
            const int i = s * h + j * 256;
            const float v = xn[b + i];
            m[j] += v * hc_sigmoid(u[b + i]);
            for (int q = 0; q < S; ++q) a[q] += v * inj[(size_t)q * C + i + threadIdx.x];
        }
    for (int j = 0; j < n; ++j) out[(size_t)blockIdx.x * h + j * 256 + threadIdx.x] = m[j] / S;
    hc_sum<S>(a, sh);
    if (threadIdx.x < S) inject[(size_t)blockIdx.x * S + threadIdx.x] = 2.f * hc_sigmoid(a[threadIdx.x] / S);
}

// S copies of the embedding row
__global__ void k_hc_spread(const float* __restrict__ e, float* __restrict__ x, int S, int h) {
    const int nb = (h + 255) / 256, t = blockIdx.x / nb, i = (blockIdx.x % nb) * 256 + threadIdx.x;
    if (i >= h) return;
    for (int s = 0; s < S; ++s) x[((size_t)t * S + s) * h + i] = e[(size_t)t * h + i];
}

// Rows of the 4-bit n-gram table as read from the file: d codes (two a byte, zero = 8), then one f16 scale per `group`
// values. grid rows, block 128
__global__ void k_hc_ngram_rows(const uint8_t* __restrict__ raw, float* __restrict__ e, int d, int group, int rb) {
    const uint8_t* r = raw + (size_t)blockIdx.x * rb;
    float* o = e + (size_t)blockIdx.x * d;
    for (int j = threadIdx.x; j < d; j += 128) {
        const float s = __half2float(reinterpret_cast<const __half*>(r + d / 2)[j / group]);
        o[j] = (float)((int)((r[j >> 1] >> ((j & 1) * 4)) & 15) - 8) * s;
    }
}

// n-gram memory gate of one (token, stream): both RMSNorms and their dot product in one pass over the row, then the
// gated value (kept in `kp`) and its normalized copy (the conv input `cn`). grid tokens * S, block 256
__global__ void k_hc_ple_gate(const float* __restrict__ x, float* __restrict__ kp, const float* __restrict__ val,
                              const float* __restrict__ wk, const float* __restrict__ wq, const float* __restrict__ wc,
                              float* __restrict__ cn, int S, int h, float eps) {
    __shared__ float sh[32];
    const int s = blockIdx.x % S, t = blockIdx.x / S;
    const size_t b = (size_t)blockIdx.x * h, g = (size_t)s * h, vb = (size_t)t * h;
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = threadIdx.x; i < h; i += 256) {
        const float k = kp[b + i], q = x[b + i], u = val[vb + i];
        a[0] += k * k;
        a[1] += q * q;
        a[2] += (k * wk[g + i]) * (q * wq[g + i]);
        a[3] += u * u;
    }
    hc_sum<4>(a, sh);
    const float d = a[2] * rsqrtf(a[0] / h + eps) * rsqrtf(a[1] / h + eps) / sqrtf((float)h);
    const float r = sqrtf(fmaxf(fabsf(d), 1e-6f));
    const float sg = hc_sigmoid(d > 0.f ? r : (d < 0.f ? -r : 0.f));
    const float inv = rsqrtf(a[3] * sg * sg / h + eps);
    for (int i = threadIdx.x; i < h; i += 256) {
        const float u = val[vb + i] * sg;
        kp[b + i] = u;
        cn[b + i] = u * inv * wc[g + i];
    }
}

// x += gated + silu(dilated causal conv), one thread per channel; then the history takes the chunk's last rows
__global__ void k_hc_ple_conv(float* __restrict__ x, const float* __restrict__ gated, const float* __restrict__ w,
                              const float* __restrict__ cn, float* __restrict__ hist, int tokens, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    auto at = [&](int t) { return t < 0 ? hist[(size_t)(HC_HIST + t) * C + c] : cn[(size_t)t * C + c]; };
    for (int t = 0; t < tokens; ++t) {
        const float v = w0 * at(t - 3 * HC_DIL) + w1 * at(t - 2 * HC_DIL) + w2 * at(t - HC_DIL) + w3 * at(t);
        x[(size_t)t * C + c] += gated[(size_t)t * C + c] + hc_silu(v);
    }
    // ascending: row j is read (as row j + tokens) before it is written
    for (int j = 0; j < HC_HIST; ++j) hist[(size_t)j * C + c] = at(j + tokens - HC_HIST);
}

// drop the last `n` positions of the history (rollback)
__global__ void k_hc_ple_back(float* hist, int n, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int j = HC_HIST - 1; j >= 0; --j) hist[(size_t)j * C + c] = j >= n ? hist[(size_t)(j - n) * C + c] : 0.f;
}

// gated RMSNorm per value head with a sigmoid gate (k_hyb_gated_norm has SiLU). grid tokens * nv, block 128
__global__ void k_hc_gated_norm(float* o, const float* z, const float* w, int nv, int stride, float eps) {
    __shared__ float sh[4];
    const int hv = blockIdx.x % nv, t = blockIdx.x / nv, i = threadIdx.x;
    const size_t b = (size_t)t * stride + hv * 128 + i;
    const float x = o[b];
    float a = x * x;
    for (int k = 16; k > 0; k >>= 1) a += __shfl_xor_sync(0xffffffff, a, k);
    if ((i & 31) == 0) sh[i >> 5] = a;
    __syncthreads();
    a = sh[0] + sh[1] + sh[2] + sh[3];
    o[b] = w[i] * (x * rsqrtf(a / 128.f + eps)) * hc_sigmoid(z[b]);
}

// rotate-half RoPE of element i of a row whose first `rot` elements rotate (pairs i, i + rot / 2)
__device__ __forceinline__ float hc_rope(const float* row, int i, int rot, int pos, float theta) {
    if (i >= rot) return row[i];
    const int m = rot / 2, j = i % m;
    const float ang = (float)pos * powf(theta, -(float)(2 * j) / (float)rot);
    float sn, cs;
    sincosf(ang, &sn, &cs);
    return i < m ? row[i] * cs - row[i + m] * sn : row[i] * cs + row[i - m] * sn;
}

__device__ __forceinline__ float hc_sum128(float v, float* sh) {
    for (int k = 16; k > 0; k >>= 1) v += __shfl_xor_sync(0xffffffff, v, k);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    v = sh[0] + sh[1] + sh[2] + sh[3];
    __syncthreads();
    return v;
}

// index queries: normalized and roped, in place in the first heads * 128 columns of qk. grid tokens * heads, block 128
__global__ void k_hc_qsa_query(float* qk, const float* w, const int* pos, int heads, int width, int rot, float theta,
                               float eps, RopeRows rr) {
    __shared__ float sh[4], row[HC_IDX];
    const int hh = blockIdx.x % heads, t = blockIdx.x / heads, i = threadIdx.x;
    float* r = qk + (size_t)t * width + hh * HC_IDX;
    const float v = r[i];
    const float inv = rsqrtf(hc_sum128(v * v, sh) / HC_IDX + eps);
    row[i] = v * inv * w[i];
    __syncthreads();
    r[i] = hc_rope(row, i, rot, rope_at(rr, pos, t, i % (rot / 2)), theta);
}

// index keys of the blocks this chunk completes (chunk = consecutive positions from pos[0]); raw rows before the chunk
// come from the ring. grid tokens / 4 + 1, block 128
__global__ void k_hc_qsa_keys(const float* __restrict__ qk, const float* __restrict__ ring, const float* __restrict__ w,
                              const int* __restrict__ pos, __half* __restrict__ keys, int tokens, int off, int width,
                              int rot, int max_blocks, float theta, float eps, RopeRows rr) {
    __shared__ float sh[4], row[HC_IDX];
    const int p0 = pos[0], b = p0 / HC_BLK + blockIdx.x, i = threadIdx.x, first = b * HC_BLK;
    if (first + HC_BLK > p0 + tokens || b >= max_blocks) return;
    float v = 0.f;
    for (int j = 0; j < HC_BLK; ++j) {
        const int p = first + j;
        v += p >= p0 ? qk[(size_t)(p - p0) * width + off + i] : ring[(size_t)(p % HC_RING) * HC_IDX + i];
    }
    v *= 1.f / HC_BLK;
    const float inv = rsqrtf(hc_sum128(v * v, sh) / HC_IDX + eps);
    row[i] = v * inv * w[i];
    __syncthreads();
    // a block takes the position of its first token, up to HC_BLK - 1 rows before the chunk (the engine puts those there too)
    const int at = rr.r ? rope_at(rr, pos, first - p0, i % (rot / 2)) : first;
    keys[(size_t)b * HC_IDX + i] = __float2half(hc_rope(row, i, rot, at, theta));
}

// raw index keys of the chunk's last rows into the ring. grid min(tokens, HC_RING), block 128
__global__ void k_hc_qsa_ring(const float* __restrict__ qk, float* __restrict__ ring, const int* __restrict__ pos, int r0,
                              int off, int width) {
    const int r = r0 + blockIdx.x;
    ring[(size_t)(pos[r] % HC_RING) * HC_IDX + threadIdx.x] = qk[(size_t)r * width + off + threadIdx.x];
}

// the HC_SEL best complete blocks of one query: scores into the scratch row, exact radix selection of the smallest kept
// value (scores are >= 0, so their bit patterns order as integers), ids written ascending; among equal scores the
// first blocks win. grid tokens, block 256
__global__ void k_hc_qsa_select(const float* __restrict__ qk, const __half* __restrict__ keys,
                                const int* __restrict__ pos, uint32_t* __restrict__ score, int* __restrict__ sel,
                                int width, int max_blocks) {
    __shared__ float q[HC_QH * HC_IDX];
    __shared__ uint32_t hist[256];
    __shared__ uint32_t sh_v[2];
    __shared__ int cnt[256];
    const int t = blockIdx.x, tid = threadIdx.x;
    int nb = (pos[t] + 1) / HC_BLK;
    if (nb > max_blocks) nb = max_blocks;
    int* out = sel + (size_t)t * (HC_SEL + 2);
    if (tid == 0) out[HC_SEL + 1] = nb * HC_BLK;
    if (nb <= HC_SEL) {
        for (int b = tid; b < nb; b += 256) out[b] = b;
        if (tid == 0) out[HC_SEL] = nb;
        return;
    }
    for (int i = tid; i < HC_QH * HC_IDX; i += 256) q[i] = qk[(size_t)t * width + i];
    __syncthreads();
    uint32_t* sc = score + (size_t)t * max_blocks;
    for (int b = tid; b < nb; b += 256) {
        const __half2* k = reinterpret_cast<const __half2*>(keys + (size_t)b * HC_IDX);
        float a[HC_QH] = {0.f};
        for (int i = 0; i < HC_IDX / 2; ++i) {
            const float2 kk = __half22float2(k[i]);
            for (int hh = 0; hh < HC_QH; ++hh) a[hh] += kk.x * q[hh * HC_IDX + 2 * i] + kk.y * q[hh * HC_IDX + 2 * i + 1];
        }
        float s = 0.f;
        for (int hh = 0; hh < HC_QH; ++hh) s += fmaxf(a[hh], 0.f);
        sc[b] = __float_as_uint(s);
    }
    __syncthreads();
    // need = how many of the values that share the prefix found so far are still to be kept
    uint32_t prefix = 0;
    int need = HC_SEL;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int b = tid; b < nb; b += 256)
            if ((sc[b] & mask) == prefix) atomicAdd(&hist[(sc[b] >> shift) & 255], 1u);
        __syncthreads();
        if (tid == 0) {
            int d = 255, left = need;
            while (d > 0 && (int)hist[d] < left) left -= hist[d--];
            sh_v[0] = prefix | ((uint32_t)d << shift);
            sh_v[1] = left;
        }
        __syncthreads();
        prefix = sh_v[0];
        need = sh_v[1];
        __syncthreads();
    }
    // above the threshold: all; equal: the first `need`. Each pass handles 256 consecutive blocks with a prefix sum.
    int base = 0, eq = 0;
    for (int b0 = 0; b0 < nb; b0 += 256) {
        const int b = b0 + tid;
        const uint32_t s = b < nb ? sc[b] : 0u;
        const bool gt = b < nb && s > prefix, same = b < nb && s == prefix;
        cnt[tid] = same ? 1 : 0;
        __syncthreads();
        if (tid == 0) for (int i = 1; i < 256; ++i) cnt[i] += cnt[i - 1];
        __syncthreads();
        const bool keep = gt || (same && eq + cnt[tid] <= need);
        const int eq_all = cnt[255];
        __syncthreads();
        cnt[tid] = keep ? 1 : 0;
        __syncthreads();
        if (tid == 0) for (int i = 1; i < 256; ++i) cnt[i] += cnt[i - 1];
        __syncthreads();
        if (keep) out[base + cnt[tid] - 1] = b;
        base += cnt[255];
        eq += eq_all;
        __syncthreads();
    }
    if (tid == 0) out[HC_SEL] = base;
}

// attention of one (query, head) over its selected blocks + the incomplete tail, half KV [kv_heads][stride][256].
// grid tokens * heads, block 256
__global__ void k_hc_qsa_attn(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
                              const int* __restrict__ pos, const int* __restrict__ sel, float* __restrict__ out, int heads,
                              int kv_heads, int stride) {
    constexpr int CAP = HC_SEL * HC_BLK + HC_BLK;
    __shared__ float p[CAP];
    __shared__ float qs[HC_HD];
    __shared__ float sh[8];
    const int hh = blockIdx.x % heads, t = blockIdx.x / heads, tid = threadIdx.x;
    const int* sl = sel + (size_t)t * (HC_SEL + 2);
    const int nsel = sl[HC_SEL] * HC_BLK, tail = sl[HC_SEL + 1], m = nsel + (pos[t] + 1 - tail);
    const int kv = hh / (heads / kv_heads);
    const __half* K = kc + (size_t)kv * stride * HC_HD;
    const __half* V = vc + (size_t)kv * stride * HC_HD;
    qs[tid] = q[((size_t)t * heads + hh) * HC_HD + tid];
    __syncthreads();
    float mx = -1e30f;
    for (int j = tid; j < m; j += 256) {
        const int row = j < nsel ? sl[j / HC_BLK] * HC_BLK + j % HC_BLK : tail + j - nsel;
        const uint4* k = reinterpret_cast<const uint4*>(K + (size_t)row * HC_HD);
        float a = 0.f;
        for (int i = 0; i < HC_HD / 8; ++i) {
            const uint4 u = k[i];
            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
            for (int e = 0; e < 4; ++e) {
                const float2 kk = __half22float2(*reinterpret_cast<const __half2*>(&w[e]));
                a += kk.x * qs[8 * i + 2 * e] + kk.y * qs[8 * i + 2 * e + 1];
            }
        }
        a *= 1.f / 16.f;   // 1 / sqrt(256)
        p[j] = a;
        mx = fmaxf(mx, a);
    }
    for (int k = 16; k > 0; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, k));
    if ((tid & 31) == 0) sh[tid >> 5] = mx;
    __syncthreads();
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, sh[w]);
    __syncthreads();
    float s[1] = {0.f};
    for (int j = tid; j < m; j += 256) {
        p[j] = expf(p[j] - mx);
        s[0] += p[j];
    }
    hc_sum<1>(s, sh);
    const float inv = 1.f / s[0];
    float a = 0.f;
    for (int j = 0; j < m; ++j) {
        const int row = j < nsel ? sl[j / HC_BLK] * HC_BLK + j % HC_BLK : tail + j - nsel;
        a += p[j] * __half2float(V[(size_t)row * HC_HD + tid]);
    }
    out[((size_t)t * heads + hh) * HC_HD + tid] = a * inv;
}

// the same on the 8-bit cache: closed groups from their codes (per-channel scales folded into q), the group still open for
// the query from the f16 ring. A prompt step (> 128 tokens, `end` = its last position + 1) has only its last group in the
// ring; shorter steps have all their rows there, so a verify step reads what one-token steps read.
// grid tokens * heads, block 256
#include "q8_layout.cuh"
__global__ void k_hc_qsa_attn8(const float* __restrict__ q, const void* kbuf, const void* vbuf, const int* __restrict__ pos,
                               const int* __restrict__ sel, float* __restrict__ out, int heads, int kv_heads, int stride,
                               int end) {
    constexpr int CAP = HC_SEL * HC_BLK + HC_BLK;
    __shared__ float p[CAP];
    __shared__ float qs[HC_HD];
    __shared__ float sh[16];
    const int hh = blockIdx.x % heads, t = blockIdx.x / heads, tid = threadIdx.x;
    const int* sl = sel + (size_t)t * (HC_SEL + 2);
    const int nsel = sl[HC_SEL] * HC_BLK, tail = sl[HC_SEL + 1], m = nsel + (pos[t] + 1 - tail);
    const int kv = hh / (heads / kv_heads);
    const int closed = (end > 0 ? end : pos[t] + 1) / Q8GT * Q8GT;
    const Q8KLayout L = q8_klayout(kbuf, kv_heads, stride);
    qs[tid] = q[((size_t)t * heads + hh) * HC_HD + tid];
    __syncthreads();
    float mx = -1e30f;
    for (int j = tid; j < m; j += 256) {
        const int row = j < nsel ? sl[j / HC_BLK] * HC_BLK + j % HC_BLK : tail + j - nsel;
        float a = 0.f;
        if (row < closed) {
            const uint4* k = reinterpret_cast<const uint4*>(L.codes + ((size_t)kv * stride + row) * HC_HD);
            const size_t g = ((size_t)kv * q8_groups(stride) + row / Q8GT) * HC_HD;
            const float4 *lo = reinterpret_cast<const float4*>(L.lo + g), *sc = reinterpret_cast<const float4*>(L.s + g);
            for (int i = 0; i < HC_HD / 16; ++i) {
                const uint4 u = k[i];
                const uint32_t w[4] = {u.x, u.y, u.z, u.w};
                for (int e = 0; e < 4; ++e) {
                    const float4 l = lo[4 * i + e], s = sc[4 * i + e];
                    const float* x = qs + 16 * i + 4 * e;
                    a += x[0] * (l.x + (float)(w[e] & 255) * s.x) + x[1] * (l.y + (float)((w[e] >> 8) & 255) * s.y)
                         + x[2] * (l.z + (float)((w[e] >> 16) & 255) * s.z) + x[3] * (l.w + (float)(w[e] >> 24) * s.w);
                }
            }
        } else {
            const uint4* k = reinterpret_cast<const uint4*>(q8_ring(L, kv, row));
            for (int i = 0; i < HC_HD / 8; ++i) {
                const uint4 u = k[i];
                const uint32_t w[4] = {u.x, u.y, u.z, u.w};
                for (int e = 0; e < 4; ++e) {
                    const float2 kk = __half22float2(*reinterpret_cast<const __half2*>(&w[e]));
                    a += kk.x * qs[8 * i + 2 * e] + kk.y * qs[8 * i + 2 * e + 1];
                }
            }
        }
        a *= 1.f / 16.f;   // 1 / sqrt(256)
        p[j] = a;
        mx = fmaxf(mx, a);
    }
    for (int k = 16; k > 0; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, k));
    if ((tid & 31) == 0) sh[tid >> 5] = mx;
    __syncthreads();
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, sh[w]);
    __syncthreads();
    // probabilities; the weighted row offsets of V add up to one number per head
    const uint8_t* vc = reinterpret_cast<const uint8_t*>(vbuf) + (size_t)kv * stride * HC_HD;
    const float* vlo = q8_vlo(vbuf, kv_heads, stride) + (size_t)kv * stride;
    const float* vs = vlo + (size_t)kv_heads * stride;
    float s[2] = {0.f, 0.f};
    for (int j = tid; j < m; j += 256) {
        const int row = j < nsel ? sl[j / HC_BLK] * HC_BLK + j % HC_BLK : tail + j - nsel;
        const float e = expf(p[j] - mx);
        s[0] += e;
        s[1] += e * vlo[row];
        p[j] = e * vs[row];
    }
    hc_sum<2>(s, sh);
    const float inv = 1.f / s[0];
    float a = 0.f;
    for (int j = 0; j < m; ++j) {
        const int row = j < nsel ? sl[j / HC_BLK] * HC_BLK + j % HC_BLK : tail + j - nsel;
        a += p[j] * (float)vc[(size_t)row * HC_HD + tid];
    }
    out[((size_t)t * heads + hh) * HC_HD + tid] = (a + s[1]) * inv;
}

// ---- single steps (12-24): the mixing block in two launches instead of eight, selected attention spread over the card

// One block per 128 columns of a stream: the inputs x * w are read once and serve every row of the low-rank gate. The stream's
// norm factor is known only after the sum over its columns, so the parts leave it out and k_hc_mix1_out puts it in.
// part [token][C / 128][rank + 1 + S]: products per row, the squares of x, the parts of the S inject weights.
// grid tokens * (C / 128), block 256 (first the 128 columns, then one row per thread)
__global__ void k_hc_mix1_in(const float* __restrict__ x, const float* __restrict__ w, const uint8_t* __restrict__ dq,
                             const __half* __restrict__ ds, const float* __restrict__ inj, float* __restrict__ part, int S,
                             int h, int rank, int group) {
    __shared__ float xs[128];
    __shared__ float sh[4 * 9];
    const int C = S * h, segs = C / 128, seg = blockIdx.x % segs, t = blockIdx.x / segs, tid = threadIdx.x, k0 = seg * 128;
    float* pt = part + (size_t)blockIdx.x * (rank + 1 + S);
    if (tid < 128) {
        const float xv = x[(size_t)t * C + k0 + tid], v = xv * w[k0 + tid];
        xs[tid] = v;
        for (int j = 0; j <= (inj ? S : 0); ++j) {
            float a = j == 0 ? xv * xv : v * inj[(size_t)(j - 1) * C + k0 + tid];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if ((tid & 31) == 0) sh[j * 4 + (tid >> 5)] = a;
        }
    }
    __syncthreads();
    if (tid <= (inj ? S : 0)) pt[rank + tid] = sh[tid * 4] + sh[tid * 4 + 1] + sh[tid * 4 + 2] + sh[tid * 4 + 3];
    if (tid >= rank) return;
    const uint4* row = reinterpret_cast<const uint4*>(dq + (size_t)tid * C + k0);
    const __half* sr = ds + (size_t)tid * (C / group);
    float r = 0.f;
    for (int i = 0; i < 8; ++i) {
        const uint4 u = row[i];
        const uint32_t q4[4] = {u.x, u.y, u.z, u.w};
        float a = 0.f;
        for (int e = 0; e < 4; ++e) {
            const uint32_t q = q4[e];
            const float* v = xs + 16 * i + 4 * e;
            a += (float)(int8_t)(q & 255) * v[0] + (float)(int8_t)((q >> 8) & 255) * v[1]
                 + (float)(int8_t)((q >> 16) & 255) * v[2] + (float)(int8_t)(q >> 24) * v[3];
        }
        r += a * __half2float(sr[(k0 + 16 * i) / group]);
    }
    pt[tid] = r;
}

// The gate's output side and the mean over the streams: 64 channels per block, one stream per 64 threads. The first block
// also writes the inject weights. grid tokens * (h / 64), block 64 * S (at least 128)
__global__ void k_hc_mix1_out(const float* __restrict__ x, const float* __restrict__ w, const uint8_t* __restrict__ uq,
                              const __half* __restrict__ us, const float* __restrict__ part, float* __restrict__ out,
                              float* __restrict__ inject, int S, int h, int rank, int group, float eps) {
    __shared__ float lo[256];
    __shared__ float inv[8];
    __shared__ float m[8 * 64];
    const int nb = h / 64, t = blockIdx.x / nb, b = blockIdx.x % nb, tid = threadIdx.x, C = S * h, per = h / 128, W = rank + 1 + S;
    const float* pt = part + (size_t)t * (C / 128) * W;
    if (tid < S) {
        float a = 0.f;
        for (int g = 0; g < per; ++g) a += pt[(size_t)(tid * per + g) * W + rank];
        inv[tid] = rsqrtf(a / h + eps);
    }
    __syncthreads();
    // column sums of the parts: the rank rows, then (first block) the inject weights
    for (int r = tid; r < rank + 1 + S; r += blockDim.x) {
        if (r == rank || (r > rank && (b || !inject))) continue;
        float a = 0.f;
        for (int s = 0; s < S; ++s) {
            float q = 0.f;
            for (int g = 0; g < per; ++g) q += pt[(size_t)(s * per + g) * W + r];
            a += q * inv[s];
        }
        if (r < rank) lo[r] = hc_silu(a / S);
        else inject[(size_t)t * S + r - rank - 1] = 2.f * hc_sigmoid(a / S);
    }
    __syncthreads();
    const int s = tid / 64, i = b * 64 + tid % 64;
    if (s < S) {
        const int n = s * h + i;
        const uint4* row = reinterpret_cast<const uint4*>(uq + (size_t)n * rank);
        const __half* sr = us + (size_t)n * (rank / group);
        float u = 0.f;
        for (int k = 0; k < rank / 16; ++k) {
            const uint4 c4 = row[k];
            const uint32_t q4[4] = {c4.x, c4.y, c4.z, c4.w};
            float a = 0.f;
            for (int e = 0; e < 4; ++e) {
                const uint32_t q = q4[e];
                const float* v = lo + 16 * k + 4 * e;
                a += (float)(int8_t)(q & 255) * v[0] + (float)(int8_t)((q >> 8) & 255) * v[1]
                     + (float)(int8_t)((q >> 16) & 255) * v[2] + (float)(int8_t)(q >> 24) * v[3];
            }
            u += a * __half2float(sr[16 * k / group]);
        }
        m[tid] = x[(size_t)t * C + n] * inv[s] * w[n] * hc_sigmoid(u);
    }
    __syncthreads();
    if (tid < 64) {
        float a = 0.f;
        for (int j = 0; j < S; ++j) a += m[j * 64 + tid];
        out[(size_t)t * h + i] = a / S;
    }
}

// The selection as bits for the tensor-core prompt kernel: bit b of byte i = block 8 i + b, the incomplete last block included.
// grid tokens, block 128
__global__ void k_hc_qsa_mask(const int* __restrict__ sel, uint8_t* __restrict__ mask, int stride) {
    __shared__ uint32_t w[2048];   // 65,536 blocks at a time
    const int* sl = sel + (size_t)blockIdx.x * (HC_SEL + 2);
    uint32_t* out = reinterpret_cast<uint32_t*>(mask + (size_t)blockIdx.x * stride);
    const int words = stride / 4, n = sl[HC_SEL], last = sl[HC_SEL + 1] / HC_BLK;
    for (int w0 = 0; w0 < words; w0 += 2048) {
        for (int i = threadIdx.x; i < 2048; i += 128) w[i] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += 128) {
            const int b = sl[i], k = b / 32 - w0;
            if (k >= 0 && k < 2048) atomicOr(&w[k], 1u << (b & 31));
        }
        if (threadIdx.x == 0 && last / 32 - w0 >= 0 && last / 32 - w0 < 2048) atomicOr(&w[last / 32 - w0], 1u << (last & 31));
        __syncthreads();
        for (int i = threadIdx.x; i < 2048 && w0 + i < words; i += 128) out[w0 + i] = w[i];
        __syncthreads();
    }
}

// Selected attention, one block per 128 selected rows of a (query, head): its softmax parts [2 + 256] (maximum, sum, the
// weighted values), joined by k_hc_qsa_join. Q8: the 8-bit cache, else f16. grid (HC_NSPL, tokens * heads), block 128
constexpr int HC_NSPL = HC_SEL * HC_BLK / 128 + 1, HC_PART = 2 + HC_HD;
template <bool Q8>
__global__ void k_hc_qsa_split(const float* __restrict__ q, const void* kbuf, const void* vbuf, const int* __restrict__ pos,
                               const int* __restrict__ sel, float* __restrict__ part, int heads, int kv_heads, int stride) {
    __shared__ float qs[HC_HD];
    __shared__ float p[128];
    __shared__ float sh[8];
    const int hh = blockIdx.y % heads, t = blockIdx.y / heads, sp = blockIdx.x, tid = threadIdx.x;
    const int* sl = sel + (size_t)t * (HC_SEL + 2);
    const int nsel = sl[HC_SEL] * HC_BLK, tail = sl[HC_SEL + 1], m = nsel + (pos[t] + 1 - tail), j = sp * 128 + tid;
    if (sp * 128 >= m) return;
    const int kv = hh / (heads / kv_heads), n = min(128, m - sp * 128);
    const float* qr = q + ((size_t)t * heads + hh) * HC_HD;
    qs[tid] = qr[tid];
    qs[tid + 128] = qr[tid + 128];
    __syncthreads();
    auto row_of = [&](int jj) { return jj < nsel ? sl[jj / HC_BLK] * HC_BLK + jj % HC_BLK : tail + jj - nsel; };
    float a = -1e30f, vlo = 0.f;
    if (j < m) {
        const int row = row_of(j);
        a = 0.f;
        const __half* kh = nullptr;
        if (Q8) {
            const Q8KLayout L = q8_klayout(kbuf, kv_heads, stride);
            if (row < (pos[t] + 1) / Q8GT * Q8GT) {
                const uint32_t* k = reinterpret_cast<const uint32_t*>(L.codes + ((size_t)kv * stride + row) * HC_HD);
                const size_t g = ((size_t)kv * q8_groups(stride) + row / Q8GT) * HC_HD;
                const float4 *lo = reinterpret_cast<const float4*>(L.lo + g), *sc = reinterpret_cast<const float4*>(L.s + g);
                for (int e = 0; e < HC_HD / 4; ++e) {
                    const uint32_t w = k[e];
                    const float4 l = lo[e], s = sc[e];
                    const float* x = qs + 4 * e;
                    a += x[0] * (l.x + (float)(w & 255) * s.x) + x[1] * (l.y + (float)((w >> 8) & 255) * s.y)
                         + x[2] * (l.z + (float)((w >> 16) & 255) * s.z) + x[3] * (l.w + (float)(w >> 24) * s.w);
                }
            } else {
                kh = q8_ring(L, kv, row);
            }
        } else {
            kh = reinterpret_cast<const __half*>(kbuf) + ((size_t)kv * stride + row) * HC_HD;
        }
        if (kh) {
            const __half2* k = reinterpret_cast<const __half2*>(kh);
            for (int e = 0; e < HC_HD / 2; ++e) {
                const float2 kk = __half22float2(k[e]);
                a += kk.x * qs[2 * e] + kk.y * qs[2 * e + 1];
            }
        }
        a *= 1.f / 16.f;   // 1 / sqrt(256)
    }
    float mx = a;
    for (int k = 16; k > 0; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, k));
    if ((tid & 31) == 0) sh[tid >> 5] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    __syncthreads();
    float e = j < m ? expf(a - mx) : 0.f, s0 = e, s1 = 0.f;
    if (Q8 && j < m) {
        const float* lo = q8_vlo(vbuf, kv_heads, stride) + (size_t)kv * stride + row_of(j);
        s1 = e * lo[0];
        e *= lo[(size_t)kv_heads * stride];
    }
    p[tid] = e;
    for (int k = 16; k > 0; k >>= 1) { s0 += __shfl_xor_sync(0xffffffff, s0, k); s1 += __shfl_xor_sync(0xffffffff, s1, k); }
    if ((tid & 31) == 0) { sh[tid >> 5] = s0; sh[4 + (tid >> 5)] = s1; }
    __syncthreads();
    s0 = sh[0] + sh[1] + sh[2] + sh[3];
    s1 = sh[4] + sh[5] + sh[6] + sh[7];
    float a0 = 0.f, a1 = 0.f;
    for (int i = 0; i < n; ++i) {
        const size_t o = ((size_t)kv * stride + row_of(sp * 128 + i)) * HC_HD + tid;
        if (Q8) {
            const uint8_t* vc = reinterpret_cast<const uint8_t*>(vbuf);
            a0 += p[i] * (float)vc[o];
            a1 += p[i] * (float)vc[o + 128];
        } else {
            const __half* vc = reinterpret_cast<const __half*>(vbuf);
            a0 += p[i] * __half2float(vc[o]);
            a1 += p[i] * __half2float(vc[o + 128]);
        }
    }
    float* o = part + ((size_t)blockIdx.y * HC_NSPL + sp) * HC_PART;
    if (tid == 0) { o[0] = mx; o[1] = s0; }
    o[2 + tid] = a0 + s1;
    o[2 + 128 + tid] = a1 + s1;
}

// grid tokens * heads, block 256
__global__ void k_hc_qsa_join(const float* __restrict__ part, const int* __restrict__ pos, const int* __restrict__ sel,
                              float* __restrict__ out, int heads) {
    const int t = blockIdx.x / heads;
    const int* sl = sel + (size_t)t * (HC_SEL + 2);
    const int ns = (sl[HC_SEL] * HC_BLK + pos[t] + 1 - sl[HC_SEL + 1] + 127) / 128;
    const float* pt = part + (size_t)blockIdx.x * HC_NSPL * HC_PART;
    float mx = -1e30f, l = 0.f, a = 0.f;
    for (int s = 0; s < ns; ++s) mx = fmaxf(mx, pt[(size_t)s * HC_PART]);
    for (int s = 0; s < ns; ++s) {
        const float* p = pt + (size_t)s * HC_PART;
        const float f = expf(p[0] - mx);
        l += p[1] * f;
        a += p[2 + threadIdx.x] * f;
    }
    out[(size_t)blockIdx.x * HC_HD + threadIdx.x] = a / l;
}

bool hc_bad(const char* what, bool bad) {
    if (bad) set_error(what);
    return bad;
}

}  // namespace

extern "C" {

atse_cuda_status atse_cuda_hc_spread(atse_cuda_ctx* ctx, uint64_t e, uint64_t x, int32_t tokens, int32_t streams,
                                     int32_t hidden) {
    ATSE_ENTER(ctx);
    if (hc_bad("hc_spread: bad shape", tokens <= 0 || streams <= 0 || hidden <= 0)) return ATSE_CUDA_ERR_INVALID_ARG;
    k_hc_spread<<<(unsigned)(tokens * ((hidden + 255) / 256)), 256, 0, ctx->stream>>>(dptr<float>(e), dptr<float>(x),
                                                                                       streams, hidden);
    return launch_status("hc_spread");
}

atse_cuda_status atse_cuda_hc_ngram_rows(atse_cuda_ctx* ctx, uint64_t raw, uint64_t e, int32_t rows, int32_t dim, int32_t group) {
    ATSE_ENTER(ctx);
    if (hc_bad("hc_ngram_rows: bad shape", rows <= 0 || dim <= 0 || dim % 4 || group <= 0 || dim % group)) return ATSE_CUDA_ERR_INVALID_ARG;
    k_hc_ngram_rows<<<(unsigned)rows, 128, 0, ctx->stream>>>(dptr<uint8_t>(raw), dptr<float>(e), dim, group,
                                                             dim / 2 + 2 * (dim / group));
    return launch_status("hc_ngram_rows");
}

atse_cuda_status atse_cuda_hc_norm(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t y, int32_t tokens, int32_t streams,
                                   int32_t hidden, float eps) {
    ATSE_ENTER(ctx);
    if (hc_bad("hc_norm: bad shape", tokens <= 0 || streams <= 0 || hidden <= 0)) return ATSE_CUDA_ERR_INVALID_ARG;
    k_hc_norm<<<(unsigned)(tokens * streams), 256, 0, ctx->stream>>>(dptr<float>(x), dptr<float>(w), dptr<float>(y), streams,
                                                                     hidden, eps);
    return launch_status("hc_norm");
}

atse_cuda_status atse_cuda_hc_norm_half(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t y, int32_t tokens, int32_t streams,
                                        int32_t hidden, float eps) {
    ATSE_ENTER(ctx);
    if (hc_bad("hc_norm_half: bad shape", tokens <= 0 || streams <= 0 || hidden <= 0)) return ATSE_CUDA_ERR_INVALID_ARG;
    k_hc_norm<<<(unsigned)(tokens * streams), 256, 0, ctx->stream>>>(dptr<float>(x), dptr<float>(w), dptr<__half>(y), streams, hidden, eps);
    return launch_status("hc_norm_half");
}

atse_cuda_status atse_cuda_hc_mix_half(atse_cuda_ctx* ctx, uint64_t xn, uint64_t up, uint64_t inj, uint64_t mixed,
                                       uint64_t inject, int32_t tokens, int32_t streams, int32_t hidden) {
    ATSE_ENTER(ctx);
    if (hc_bad("hc_mix_half: bad shape", tokens <= 0 || streams <= 0 || hidden <= 0)) return ATSE_CUDA_ERR_INVALID_ARG;
    k_hc_mix<<<(unsigned)(tokens * ((hidden + 255) / 256)), 256, 0, ctx->stream>>>(dptr<__half>(xn), dptr<__half>(up), dptr<float>(mixed),
                                                                                  streams, hidden);
    if (inj)
        hc_inject(ctx, dptr<__half>(xn), dptr<float>(inj), dptr<float>(inject), tokens, streams, hidden);
    return launch_status("hc_mix_half");
}

atse_cuda_status atse_cuda_hc_act(atse_cuda_ctx* ctx, uint64_t lo, int32_t tokens, int32_t rank, int32_t streams) {
    ATSE_ENTER(ctx);
    if (hc_bad("hc_act: bad shape", tokens <= 0 || rank <= 0 || streams <= 0)) return ATSE_CUDA_ERR_INVALID_ARG;
    const size_t n = (size_t)tokens * rank;
    k_hc_act<<<(unsigned)((n + 255) / 256), 256, 0, ctx->stream>>>(dptr<float>(lo), n, 1.f / streams);
    return launch_status("hc_act");
}

atse_cuda_status atse_cuda_hc_mix(atse_cuda_ctx* ctx, uint64_t xn, uint64_t up, uint64_t inj, uint64_t mixed,
                                  uint64_t inject, int32_t tokens, int32_t streams, int32_t hidden) {
    ATSE_ENTER(ctx);
    if (hc_bad("hc_mix: bad shape", tokens <= 0 || streams <= 0 || hidden <= 0)) return ATSE_CUDA_ERR_INVALID_ARG;
    k_hc_mix<<<(unsigned)(tokens * ((hidden + 255) / 256)), 256, 0, ctx->stream>>>(
        dptr<float>(xn), dptr<float>(up), dptr<float>(mixed), streams, hidden);
    atse_cuda_status s = launch_status("hc_mix");
    if (s != ATSE_CUDA_OK || !inj) return s;
    hc_inject(ctx, dptr<float>(xn), dptr<float>(inj), dptr<float>(inject), tokens, streams, hidden);
    return launch_status("hc_inject");
}

atse_cuda_status atse_cuda_hc_add(atse_cuda_ctx* ctx, uint64_t x, uint64_t o, uint64_t inject, int32_t tokens,
                                  int32_t streams, int32_t hidden) {
    ATSE_ENTER(ctx);
    if (hc_bad("hc_add: bad shape", tokens <= 0 || streams <= 0 || hidden <= 0)) return ATSE_CUDA_ERR_INVALID_ARG;
    k_hc_add<<<(unsigned)(tokens * ((hidden + 255) / 256)), 256, 0, ctx->stream>>>(
        dptr<float>(x), dptr<float>(o), dptr<float>(inject), streams, hidden);
    return launch_status("hc_add");
}

atse_cuda_status atse_cuda_hc_add_norm(atse_cuda_ctx* ctx, uint64_t x, uint64_t o, uint64_t inject, uint64_t w, uint64_t y,
                                       int32_t tokens, int32_t streams, int32_t hidden, float eps) {
    ATSE_ENTER(ctx);
    if (hc_bad("hc_add_norm: hidden a multiple of 256, at most 2048", tokens <= 0 || streams <= 0 || hidden <= 0 || hidden % 256 || hidden > 2048))
        return ATSE_CUDA_ERR_INVALID_ARG;
    k_hc_add_norm<<<(unsigned)(tokens * streams), 256, 0, ctx->stream>>>(dptr<float>(x), dptr<float>(o), dptr<float>(inject),
                                                                         dptr<float>(w), dptr<float>(y), streams, hidden, eps);
    return launch_status("hc_add_norm");
}

atse_cuda_status atse_cuda_hc_mix_inject(atse_cuda_ctx* ctx, uint64_t xn, uint64_t up, uint64_t inj, uint64_t mixed,
                                         uint64_t inject, int32_t tokens, int32_t streams, int32_t hidden) {
    ATSE_ENTER(ctx);
    if (hc_bad("hc_mix_inject: 4 streams, hidden a multiple of 256, at most 2048", tokens <= 0 || streams != 4 || hidden <= 0 || hidden % 256 || hidden > 2048))
        return ATSE_CUDA_ERR_INVALID_ARG;
    k_hc_mix_inject<<<(unsigned)tokens, 256, 0, ctx->stream>>>(dptr<float>(xn), dptr<float>(up), dptr<float>(inj),
                                                               dptr<float>(mixed), dptr<float>(inject), hidden);
    return launch_status("hc_mix_inject");
}

atse_cuda_status atse_cuda_hc_ple(atse_cuda_ctx* ctx, uint64_t x, uint64_t key, uint64_t val, uint64_t wk, uint64_t wq,
                                  uint64_t wc, uint64_t conv, uint64_t scratch, uint64_t hist, int32_t tokens, int32_t streams,
                                  int32_t hidden, float eps) {
    ATSE_ENTER(ctx);
    if (hc_bad("hc_ple: bad shape", tokens <= 0 || streams <= 0 || hidden <= 0)) return ATSE_CUDA_ERR_INVALID_ARG;
    k_hc_ple_gate<<<(unsigned)(tokens * streams), 256, 0, ctx->stream>>>(
        dptr<float>(x), dptr<float>(key), dptr<float>(val), dptr<float>(wk), dptr<float>(wq), dptr<float>(wc),
        dptr<float>(scratch), streams, hidden, eps);
    atse_cuda_status s = launch_status("hc_ple_gate");
    if (s != ATSE_CUDA_OK) return s;
    const int C = streams * hidden;
    k_hc_ple_conv<<<(unsigned)((C + 255) / 256), 256, 0, ctx->stream>>>(dptr<float>(x), dptr<float>(key), dptr<float>(conv),
                                                                        dptr<float>(scratch), dptr<float>(hist), tokens, C);
    return launch_status("hc_ple_conv");
}

atse_cuda_status atse_cuda_hc_ple_back(atse_cuda_ctx* ctx, uint64_t hist, int32_t tokens, int32_t channels) {
    ATSE_ENTER(ctx);
    if (hc_bad("hc_ple_back: 1 .. 16 tokens", tokens <= 0 || tokens > HC_HIST - 9 || channels <= 0))
        return ATSE_CUDA_ERR_INVALID_ARG;
    k_hc_ple_back<<<(unsigned)((channels + 255) / 256), 256, 0, ctx->stream>>>(dptr<float>(hist), tokens, channels);
    return launch_status("hc_ple_back");
}

atse_cuda_status atse_cuda_hc_gated_norm(atse_cuda_ctx* ctx, uint64_t o, uint64_t z, uint64_t w, int32_t tokens,
                                         int32_t v_heads, int32_t stride, float eps) {
    ATSE_ENTER(ctx);
    if (hc_bad("hc_gated_norm: bad shape", tokens <= 0 || v_heads <= 0)) return ATSE_CUDA_ERR_INVALID_ARG;
    k_hc_gated_norm<<<(unsigned)(tokens * v_heads), 128, 0, ctx->stream>>>(dptr<float>(o), dptr<float>(z), dptr<float>(w),
                                                                           v_heads, stride, eps);
    return launch_status("hc_gated_norm");
}

// index queries in place, this chunk's block keys, raw ring; qk = [tokens][(4 + 1) * 128]
atse_cuda_status atse_cuda_hc_qsa_index(atse_cuda_ctx* ctx, uint64_t qk, uint64_t wq, uint64_t wk, uint64_t positions,
                                        uint64_t keys, uint64_t ring, int32_t tokens, int32_t rot,
                                        int32_t max_blocks, float theta, float eps) {
    ATSE_ENTER(ctx);
    if (hc_bad("hc_qsa_index: bad shape", tokens <= 0 || rot <= 0 || rot > HC_IDX || rot % 2))
        return ATSE_CUDA_ERR_INVALID_ARG;
    const int width = (HC_QH + 1) * HC_IDX, off = HC_QH * HC_IDX;
    k_hc_qsa_query<<<(unsigned)(tokens * HC_QH), HC_IDX, 0, ctx->stream>>>(
        dptr<float>(qk), dptr<float>(wq), dptr<int>(positions), HC_QH, width, rot, theta, eps,
        hyb_rope_rows(ctx, positions));
    atse_cuda_status s = launch_status("hc_qsa_query");
    if (s != ATSE_CUDA_OK) return s;
    k_hc_qsa_keys<<<(unsigned)(tokens / HC_BLK + 1), HC_IDX, 0, ctx->stream>>>(
        dptr<float>(qk), dptr<float>(ring), dptr<float>(wk), dptr<int>(positions), dptr<__half>(keys), tokens, off, width,
        rot, max_blocks, theta, eps, hyb_rope_rows(ctx, positions));
    s = launch_status("hc_qsa_keys");
    if (s != ATSE_CUDA_OK) return s;
    const int n = tokens < HC_RING ? tokens : HC_RING;
    k_hc_qsa_ring<<<(unsigned)n, HC_IDX, 0, ctx->stream>>>(dptr<float>(qk), dptr<float>(ring), dptr<int>(positions),
                                                           tokens - n, off, width);
    return launch_status("hc_qsa_ring");
}

static atse_cuda_status hc_select(atse_cuda_ctx* ctx, uint64_t qk, uint64_t keys, uint64_t positions, uint64_t score,
                                  uint64_t sel, int32_t tokens, int32_t heads, int32_t kv_heads, int32_t max_blocks) {
    if (hc_bad("hc_qsa_attn: bad shape", tokens <= 0 || kv_heads <= 0 || heads % kv_heads || max_blocks <= 0))
        return ATSE_CUDA_ERR_INVALID_ARG;
    k_hc_qsa_select<<<(unsigned)tokens, 256, 0, ctx->stream>>>(
        dptr<float>(qk), dptr<__half>(keys), dptr<int>(positions), dptr<uint32_t>(score), dptr<int>(sel),
        (HC_QH + 1) * HC_IDX, max_blocks);
    return launch_status("hc_qsa_select");
}

atse_cuda_status atse_cuda_hc_qsa_attn(atse_cuda_ctx* ctx, uint64_t qk, uint64_t keys, uint64_t q, uint64_t kc, uint64_t vc,
                                       uint64_t positions, uint64_t score, uint64_t sel, uint64_t out, int32_t tokens,
                                       int32_t heads, int32_t kv_heads, int32_t stride,
                                       int32_t max_blocks) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = hc_select(ctx, qk, keys, positions, score, sel, tokens, heads, kv_heads, max_blocks);
    if (s != ATSE_CUDA_OK) return s;
    k_hc_qsa_attn<<<(unsigned)(tokens * heads), 256, 0, ctx->stream>>>(
        dptr<float>(q), dptr<__half>(kc), dptr<__half>(vc), dptr<int>(positions), dptr<int>(sel), dptr<float>(out), heads,
        kv_heads, stride);
    return launch_status("hc_qsa_attn");
}

atse_cuda_status atse_cuda_hc_qsa_attn8(atse_cuda_ctx* ctx, uint64_t qk, uint64_t keys, uint64_t q, uint64_t kc, uint64_t vc,
                                        uint64_t positions, uint64_t score, uint64_t sel, uint64_t out, int32_t tokens,
                                        int32_t heads, int32_t kv_heads, int32_t stride,
                                        int32_t max_blocks, int32_t end) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = hc_select(ctx, qk, keys, positions, score, sel, tokens, heads, kv_heads, max_blocks);
    if (s != ATSE_CUDA_OK) return s;
    k_hc_qsa_attn8<<<(unsigned)(tokens * heads), 256, 0, ctx->stream>>>(
        dptr<float>(q), dptr<void>(kc), dptr<void>(vc), dptr<int>(positions), dptr<int>(sel), dptr<float>(out), heads,
        kv_heads, stride, end);
    return launch_status("hc_qsa_attn8");
}

uint64_t atse_cuda_hc_step_bytes(int32_t which, int32_t tokens, int32_t a, int32_t b) {
    if (tokens <= 0 || a <= 0) return 0;
    // 0: mix1 parts (a = streams * hidden, b = rank + 1 + streams); 1: selected attention parts (a = heads)
    return which == 0 ? (uint64_t)tokens * (a / 128) * b * 4 : (uint64_t)tokens * a * HC_NSPL * HC_PART * 4;
}

atse_cuda_status atse_cuda_hc_mix1(atse_cuda_ctx* ctx, uint64_t x, uint64_t norm, uint64_t down, int32_t down_group, uint64_t up,
                                   int32_t up_group, uint64_t inj, uint64_t part, uint64_t mixed, uint64_t inject,
                                   int32_t tokens, int32_t streams, int32_t hidden, int32_t rank, float eps) {
    ATSE_ENTER(ctx);
    const int C = streams * hidden;
    if (hc_bad("hc_mix1: bad shape", tokens <= 0 || streams <= 0 || streams > 8 || hidden <= 0 || hidden % 128 || rank <= 0
               || rank > 256 || rank % 16 || down_group <= 0 || down_group % 16 || C % down_group || up_group <= 0
               || up_group % 16 || rank % up_group))
        return ATSE_CUDA_ERR_INVALID_ARG;
    const uint8_t *dq = dptr<uint8_t>(down), *uq = dptr<uint8_t>(up);
    k_hc_mix1_in<<<(unsigned)(tokens * (C / 128)), 256, 0, ctx->stream>>>(
        dptr<float>(x), dptr<float>(norm), dq, reinterpret_cast<const __half*>(dq + (size_t)rank * C),
        inj ? dptr<float>(inj) : nullptr, dptr<float>(part), streams, hidden, rank, down_group);
    atse_cuda_status s = launch_status("hc_mix1_in");
    if (s != ATSE_CUDA_OK) return s;
    k_hc_mix1_out<<<(unsigned)(tokens * (hidden / 64)), (unsigned)(streams < 2 ? 128 : 64 * streams), 0, ctx->stream>>>(
        dptr<float>(x), dptr<float>(norm), uq, reinterpret_cast<const __half*>(uq + (size_t)rank * C), dptr<float>(part),
        dptr<float>(mixed), inj ? dptr<float>(inject) : nullptr, streams, hidden, rank, up_group, eps);
    return launch_status("hc_mix1_out");
}

atse_cuda_status atse_cuda_hc_qsa_step(atse_cuda_ctx* ctx, uint64_t qk, uint64_t keys, uint64_t q, uint64_t kc, uint64_t vc,
                                       uint64_t positions, uint64_t score, uint64_t sel, uint64_t part, uint64_t out,
                                       int32_t tokens, int32_t heads, int32_t kv_heads, int32_t stride, int32_t max_blocks,
                                       int32_t kv8) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = hc_select(ctx, qk, keys, positions, score, sel, tokens, heads, kv_heads, max_blocks);
    if (s != ATSE_CUDA_OK) return s;
    const dim3 grid(HC_NSPL, (unsigned)(tokens * heads));
    if (kv8)
        k_hc_qsa_split<true><<<grid, 128, 0, ctx->stream>>>(dptr<float>(q), dptr<void>(kc), dptr<void>(vc), dptr<int>(positions),
                                                            dptr<int>(sel), dptr<float>(part), heads, kv_heads, stride);
    else
        k_hc_qsa_split<false><<<grid, 128, 0, ctx->stream>>>(dptr<float>(q), dptr<void>(kc), dptr<void>(vc),
                                                             dptr<int>(positions), dptr<int>(sel), dptr<float>(part), heads,
                                                             kv_heads, stride);
    s = launch_status("hc_qsa_split");
    if (s != ATSE_CUDA_OK) return s;
    k_hc_qsa_join<<<(unsigned)(tokens * heads), 256, 0, ctx->stream>>>(dptr<float>(part), dptr<int>(positions), dptr<int>(sel),
                                                                       dptr<float>(out), heads);
    return launch_status("hc_qsa_join");
}

atse_cuda_status atse_cuda_hc_qsa_mask(atse_cuda_ctx* ctx, uint64_t qk, uint64_t keys, uint64_t positions, uint64_t score,
                                       uint64_t sel, uint64_t mask, int32_t mask_stride, int32_t tokens, int32_t max_blocks) {
    ATSE_ENTER(ctx);
    if (hc_bad("hc_qsa_mask: bad stride", mask_stride % 4 || (int64_t)mask_stride * 8 < (int64_t)max_blocks + 1)) return ATSE_CUDA_ERR_INVALID_ARG;
    atse_cuda_status s = hc_select(ctx, qk, keys, positions, score, sel, tokens, 1, 1, max_blocks);
    if (s != ATSE_CUDA_OK) return s;
    k_hc_qsa_mask<<<(unsigned)tokens, 128, 0, ctx->stream>>>(dptr<int>(sel), dptr<uint8_t>(mask), mask_stride);
    return launch_status("hc_qsa_mask");
}

}  // extern "C"

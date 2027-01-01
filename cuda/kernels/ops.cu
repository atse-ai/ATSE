// Element-wise and normalization kernels for transformer inference.
// First implementations favour clarity and exact semantics; each is a
// candidate for optimization only once profiling shows it matters.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <cstdlib>
#include <string>

#include "../src/context.hpp"

using atse::cuda::dptr;
using atse::cuda::launch_status;
using atse::cuda::set_error;

namespace {

constexpr int kThreads = 256;
// Token count from which attention uses the cuBLAS GEMM path.
constexpr int kAttnGemmMinTokens = 16;
// Masked-score sentinel. (MSVC's INFINITY macro is not usable in device code.)
constexpr float kNegInf = -FLT_MAX;

inline unsigned blocks_for(uint64_t n, int threads = kThreads) {
    uint64_t b = (n + threads - 1) / threads;
    return static_cast<unsigned>(b > 65535 * 16 ? 65535 * 16 : (b == 0 ? 1 : b));
}

__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ inline float block_sum(float v) {
    __shared__ float s[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) s[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) / 32;
    v = (threadIdx.x < nw) ? s[threadIdx.x] : 0.f;
    if (wid == 0) v = warp_sum(v);
    if (threadIdx.x == 0) s[0] = v;
    __syncthreads();
    float r = s[0];
    __syncthreads();
    return r;
}

__global__ void k_f32_to_bf16(const float* src, __nv_bfloat16* dst, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        dst[i] = __float2bfloat16(src[i]);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* src, float* dst, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        dst[i] = __bfloat162float(src[i]);
}

template <bool OUT_BF16>
__global__ void k_rmsnorm(const float* x, const float* w, void* out, int cols, float eps) {
    const float* row = x + (uint64_t)blockIdx.x * cols;
    float ss = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) ss += row[i] * row[i];
    float inv = rsqrtf(block_sum(ss) / cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = row[i] * inv * w[i];
        if (OUT_BF16) static_cast<__nv_bfloat16*>(out)[(uint64_t)blockIdx.x * cols + i] = __float2bfloat16(v);
        else static_cast<float*>(out)[(uint64_t)blockIdx.x * cols + i] = v;
    }
}

// grid: tokens*heads, block: head_dim/2
// SC (scaled RoPE, ctx->rope_inv_freq): tab = per-pair inverse frequencies, ms = cos / sin factor. SC = false is the
// unscaled code exactly as before 2026-11-28 (a runtime branch on tab changed the sm_120 code generation of this path:
// the 8B decode-path ppl moved by +0.04%, 11-28 evening; a compile-time switch keeps the old instruction stream).
template <bool SC = false>
__global__ void k_rope(float* x, const int* pos, int heads, int head_dim, float theta, const float* tab, float ms) {
    int th = blockIdx.x, t = th / heads, d = threadIdx.x, half = head_dim / 2;
    if (d >= half) return;
    float c, s;
    if constexpr (SC) {
        float ang = (float)pos[t] * tab[d];
        c = cosf(ang) * ms;
        s = sinf(ang) * ms;
    } else {
        float inv_freq = 1.0f / powf(theta, (2.0f * d) / head_dim);
        float ang = (float)pos[t] * inv_freq;
        c = cosf(ang);
        s = sinf(ang);
    }
    float* v = x + (uint64_t)th * head_dim;
    float a = v[d], b = v[d + half];
    v[d] = a * c - b * s;
    v[d + half] = b * c + a * s;
}

// KV-cache element type: float or __half.
__device__ __forceinline__ float tof(float x) { return x; }
__device__ __forceinline__ float tof(__half x) { return __half2float(x); }
template <typename T> __device__ __forceinline__ T fromf(float x);
template <> __device__ __forceinline__ float fromf<float>(float x) { return x; }
template <> __device__ __forceinline__ __half fromf<__half>(float x) { return __float2half(x); }

// grid: tokens*kv_heads, block: head_dim
template <typename T>
__global__ void k_kv_store(const float* k, const float* v, T* kc, T* vc, const int* pos, int kv_heads,
                           int head_dim, int max_tokens) {
    int t = blockIdx.x / kv_heads, h = blockIdx.x % kv_heads, d = threadIdx.x;
    uint64_t src = ((uint64_t)t * kv_heads + h) * head_dim + d;
    uint64_t dst = ((uint64_t)h * max_tokens + pos[t]) * head_dim + d;
    kc[dst] = fromf<T>(k[src]);
    vc[dst] = fromf<T>(v[src]);
}

// ---- Gen 1 Track 1.3 (2026-11-27, UNTESTED; opt-in ATSE_KV8=1 with a "half" cache): 8-bit KV cache -------------
// With ATSE_KV8=1 the buffers the engine allocates for the f16 cache hold instead: int8 codes [kv_heads, max_tokens,
// head_dim], then f32 scales [kv_heads, max_tokens] (one per head and position: s = amax |row| / 127, code =
// rn(v / s)). Context::kv_cache_bytes sizes them (head_dim + 4 bytes per head and position). Written by the KV stores
// (kv_store, qk_norm_rope_kv), read by the split decode attention and the flash prefill attention; the other attention
// paths refuse the int8 cache.
bool kv8_choice() {
    static const bool v = [] { const char* s = getenv("ATSE_KV8"); return s && s[0] == '1'; }();
    return v;
}

__device__ __forceinline__ float block_max(float v) {
    __shared__ float s[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    if (lane == 0) s[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) / 32;
    v = threadIdx.x < nw ? s[threadIdx.x] : 0.f;
    if (wid == 0)
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    if (threadIdx.x == 0) s[0] = v;
    __syncthreads();
    const float r = s[0];
    __syncthreads();
    return r;
}

// one row (head_dim threads, one value each) -> int8 code + per-row scale
__device__ __forceinline__ void kv8_store_row(float val, int8_t* codes, float* scale) {
    const float a = block_max(fabsf(val));
    const float s = a / 127.f;
    codes[threadIdx.x] = (int8_t)__float2int_rn(s > 0.f ? val / s : 0.f);
    if (threadIdx.x == 0) *scale = s;
}

// grid: tokens * kv_heads, block: head_dim
__global__ void k_kv_store8(const float* k, const float* v, int8_t* kc, int8_t* vc, const int* pos, int kv_heads,
                            int head_dim, int max_tokens) {
    const int t = blockIdx.x / kv_heads, h = blockIdx.x % kv_heads, d = threadIdx.x;
    const uint64_t src = ((uint64_t)t * kv_heads + h) * head_dim + d;
    const uint64_t row = (uint64_t)h * max_tokens + pos[t];
    float* ks = reinterpret_cast<float*>(kc + (uint64_t)kv_heads * max_tokens * head_dim);
    float* vs = reinterpret_cast<float*>(vc + (uint64_t)kv_heads * max_tokens * head_dim);
    kv8_store_row(k[src], kc + row * head_dim, ks + row);
    kv8_store_row(v[src], vc + row * head_dim, vs + row);
}

// Gen 1 (2026-11-27, opt-in ATSE_DECODE_QKR=1 in the engine): Qwen3 q / k RMSNorm (per head) + RoPE + KV store in one
// launch instead of five (rmsnorm q, rmsnorm k, rope q, rope k, kv_store). grid: tokens * (heads + kv_heads), block:
// head_dim threads (one per element). Each block repeats the separate kernels' arithmetic: the head's sum of squares
// in block_sum order (k_rmsnorm's other 128 of its 256 threads add zeros only), v = x * inv * w, the same rotation
// formulas as k_rope, the same conversion as k_kv_store, so q / k / caches should be bit-identical (checked by
// tests/runtime and the ppl runs). q and k are written back (normed and rotated); k-head blocks also store v.
template <typename T, bool I8 = false, bool SC = false>
__global__ void k_qk_norm_rope_kv(float* q, float* k, const float* v, const float* qw, const float* kw, T* kc, T* vc,
                                  const int* pos, int heads, int kv_heads, int head_dim, int max_tokens, float eps,
                                  float theta, const float* tab, float ms) {
    __shared__ float sv[1024];
    const int per = heads + kv_heads, t = blockIdx.x / per, hh = blockIdx.x % per, d = threadIdx.x, half = head_dim / 2;
    const bool isq = hh < heads;
    const int h = isq ? hh : hh - heads;
    float* row = isq ? q + ((uint64_t)t * heads + h) * head_dim : k + ((uint64_t)t * kv_heads + h) * head_dim;
    const float* w = isq ? qw : kw;
    const float x = row[d];
    const float inv = rsqrtf(block_sum(x * x) / head_dim + eps);
    sv[d] = x * inv * w[d];
    __syncthreads();
    float outv = 0.f, partner = 0.f;
    if (d < half) {
        float c, s;
        if constexpr (SC) {
            float ang = (float)pos[t] * tab[d];
            c = cosf(ang) * ms;
            s = sinf(ang) * ms;
        } else {
            float inv_freq = 1.0f / powf(theta, (2.0f * d) / head_dim);
            float ang = (float)pos[t] * inv_freq;
            c = cosf(ang);
            s = sinf(ang);
        }
        float a = sv[d], b = sv[d + half];
        outv = a * c - b * s;
        partner = b * c + a * s;
    }
    __syncthreads();
    if (d < half) sv[d + half] = partner;
    __syncthreads();
    if (d >= half) outv = sv[d];
    row[d] = outv;
    if constexpr (I8) {   // Track 1.3: int8 cache (block-uniform branch: isq is per block)
        if (!isq) {
            int8_t* kc8 = reinterpret_cast<int8_t*>(kc);
            int8_t* vc8 = reinterpret_cast<int8_t*>(vc);
            const uint64_t src = ((uint64_t)t * kv_heads + h) * head_dim + d;
            const uint64_t rw = (uint64_t)h * max_tokens + pos[t];
            float* ks = reinterpret_cast<float*>(kc8 + (uint64_t)kv_heads * max_tokens * head_dim);
            float* vs = reinterpret_cast<float*>(vc8 + (uint64_t)kv_heads * max_tokens * head_dim);
            kv8_store_row(outv, kc8 + rw * head_dim, ks + rw);
            kv8_store_row(v[src], vc8 + rw * head_dim, vs + rw);
        }
    } else if (!isq) {
        uint64_t src = ((uint64_t)t * kv_heads + h) * head_dim + d;
        uint64_t dst = ((uint64_t)h * max_tokens + pos[t]) * head_dim + d;
        kc[dst] = fromf<T>(outv);
        vc[dst] = fromf<T>(v[src]);
    }
}

// Direct (small-token-count) attention. Row length for query t is pos[t]+1,
// read from device memory, so launch parameters do not depend on the
// sequence length (CUDA-graph friendly). Score rows have stride `stride`.
// scores[(t*heads+h)*stride + j] = q.k / sqrt(D), j <= pos[t].
// grid: (ceil(stride/256), tokens*heads)
template <typename T>
__global__ void k_attn_scores(const float* q, const T* kc, const int* pos, float* scores, int heads, int kv_heads,
                              int head_dim, int max_tokens, int stride, float scale) {
    extern __shared__ float qs[];
    int th = blockIdx.y, t = th / heads, h = th % heads, kvh = h / (heads / kv_heads);
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x * blockDim.x > pos[t]) return;  // whole block beyond the causal limit
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) qs[d] = q[(uint64_t)th * head_dim + d];
    __syncthreads();
    if (j > pos[t] || j >= stride) return;
    const T* kr = kc + ((uint64_t)kvh * max_tokens + j) * head_dim;
    float acc = 0.f;
    for (int d = 0; d < head_dim; ++d) acc += qs[d] * tof(kr[d]);
    scores[(uint64_t)th * stride + j] = acc * scale;
}

// Softmax over the first pos[t]+1 entries of each score row; entries in
// (pos[t], zero_to) are set to 0 (needed when a GEMM consumes whole rows).
// head_major: row r = h*tokens + t (cuBLAS layout); else r = t*heads + h.
// out_h != nullptr: probabilities are written there as half (same layout)
// instead of in place.
__global__ void k_softmax_causal(float* x, const int* pos, int heads, int tokens, int stride, int zero_to,
                                 int head_major, __half* out_h) {
    int r = blockIdx.x;
    int t = head_major ? r % tokens : r / heads;
    int cols = pos[t] + 1;
    float* row = x + (uint64_t)r * stride;
    __shared__ float smax;
    float m = kNegInf;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) m = fmaxf(m, row[i]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    __shared__ float wm[32];
    if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float mm = kNegInf;
        for (int i = 0; i < (blockDim.x + 31) / 32; ++i) mm = fmaxf(mm, wm[i]);
        smax = mm;
    }
    __syncthreads();
    m = smax;
    float sum = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float e = __expf(row[i] - m);
        row[i] = e;
        sum += e;
    }
    float inv = 1.0f / block_sum(sum);
    if (out_h) {
        __half* hr = out_h + (uint64_t)r * stride;
        for (int i = threadIdx.x; i < cols; i += blockDim.x) hr[i] = __float2half(row[i] * inv);
        for (int i = cols + threadIdx.x; i < zero_to; i += blockDim.x) hr[i] = __float2half(0.f);
    } else {
        for (int i = threadIdx.x; i < cols; i += blockDim.x) row[i] *= inv;
        for (int i = cols + threadIdx.x; i < zero_to; i += blockDim.x) row[i] = 0.f;
    }
}

// out[t,h,d] = sum_{j<=pos[t]} p[th, j] * v[kvh, j, d]; grid: tokens*heads, block: head_dim
template <typename T>
__global__ void k_attn_out(const float* p, const T* vc, const int* pos, float* out, int heads, int kv_heads,
                           int head_dim, int max_tokens, int stride) {
    int th = blockIdx.x, t = th / heads, h = th % heads, kvh = h / (heads / kv_heads), d = threadIdx.x;
    const float* pr = p + (uint64_t)th * stride;
    const T* vb = vc + (uint64_t)kvh * max_tokens * head_dim + d;
    float acc = 0.f;
    for (int j = 0; j <= pos[t]; ++j) acc += pr[j] * tof(vb[(uint64_t)j * head_dim]);
    out[(uint64_t)th * head_dim + d] = acc;
}

// ---- Gen 1 (opt-in ATSE_DECODE_ATTN=split): split-K single-token attention, f16 KV cache, head_dim 128 --------------
// The direct path above runs one CTA per query head and a serial loop over positions in k_attn_out (32 CTAs at
// Qwen3-8B; 1.9 ms per token at position ~576 on the 5070 Ti, ~15x its KV-cache bandwidth time). Here:
// 1) k_attn_split<G>: grid (splits of ATTN_SPLIT positions, kv heads), 4 warps; lane = one position, scored against all
//    G = heads / kv_heads query heads of its kv head (K and V are read once per GQA group); online softmax per warp,
//    then the 4 warps are merged in shared memory; partial (max, sum, acc[128]) per (query head, split) to scratch.
//    Splits past pos[0] return at once (the grid is fixed by the n_ctx bound, so the launch is graph friendly).
// 2) k_attn_merge: one CTA per query head merges the ceil((pos+1) / ATTN_SPLIT) partials.
// Same mathematics as the direct path (scores in f32 from f16 K, __expf softmax, f16 V); the summation order differs,
// so results agree within rounding, not bit for bit. Scratch: heads * splits * (2 + 128) floats, inside
// attention_scratch_bytes(1, heads, 128, n_ctx) = heads * (2 n_ctx + 256) floats.
constexpr int ATTN_SPLIT = 128, ATTN_HD = 128;

// FUSED (Gen 1, 2026-11-27, Track 1.1, opt-in ATSE_DECODE_ANQ=1): one launch instead of split + merge. Every active
// split CTA writes its partial, fences, and counts itself in cnt[kvh]; the last one of its kv head (count = the
// ceil((pos + 1) / ATTN_SPLIT) active splits, k_attn_merge's ns) runs k_attn_merge's loops for its G query heads
// (same arithmetic and order, partials read through L2) and, with xq, the q8 activations of the next linear
// (k_attn_merge_q8). It resets cnt[kvh] for the next launch (graph replays included). Bit-identical to split + merge.
template <int G, bool FUSED = false, bool I8 = false>
__global__ void __launch_bounds__(128) k_attn_split(const float* __restrict__ q, const __half* __restrict__ kc,
                                                   const __half* __restrict__ vc, const int* __restrict__ pos,
                                                   float* __restrict__ part, int kv_heads, int max_tokens, int nsplit,
                                                   float scale, int* cnt = nullptr, float* out = nullptr,
                                                   const float* c8 = nullptr, int8_t* xq = nullptr, int K = 0) {
    const int split = blockIdx.x, kvh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int p = pos[0];
    const int base = split * ATTN_SPLIT;
    if (base > p) return;
    __shared__ float qs[G][ATTN_HD];
    __shared__ float wm[4][G], wl[4][G];
    __shared__ float wacc[4][G][ATTN_HD];
    for (int e = threadIdx.x; e < G * ATTN_HD; e += 128)
        qs[e / ATTN_HD][e % ATTN_HD] = q[(size_t)(kvh * G) * ATTN_HD + e] * scale;
    __syncthreads();
    const int w0 = base + warp * 32;                          // first position of this warp
    const int nv = max(0, min(32, p + 1 - w0));               // valid positions of this warp
    const size_t head_off = (size_t)kvh * max_tokens * ATTN_HD;
    float s[G];
#pragma unroll
    for (int g = 0; g < G; ++g) s[g] = 0.f;
    if (I8 && lane < nv) {   // Track 1.3: int8 K row (128 codes = 8 x 16 bytes) times its scale
        const int8_t* kc8 = reinterpret_cast<const int8_t*>(kc);
        const float* ks = reinterpret_cast<const float*>(kc8 + (size_t)kv_heads * max_tokens * ATTN_HD);
        const float kscale = __ldg(ks + (size_t)kvh * max_tokens + w0 + lane);
        const int4* kr = reinterpret_cast<const int4*>(kc8 + head_off + (size_t)(w0 + lane) * ATTN_HD);
#pragma unroll 2
        for (int d16 = 0; d16 < ATTN_HD / 16; ++d16) {
            const int4 raw = __ldg(kr + d16);
            const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float part = 0.f;
#pragma unroll
                for (int e = 0; e < 16; ++e) part += qs[g][d16 * 16 + e] * (float)c[e];
                s[g] += part * kscale;
            }
        }
    } else if (lane < nv) {
        const uint4* kr = reinterpret_cast<const uint4*>(kc + head_off + (size_t)(w0 + lane) * ATTN_HD);
#pragma unroll 4
        for (int d8 = 0; d8 < ATTN_HD / 8; ++d8) {
            const uint4 raw = __ldg(kr + d8);
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            float kf[8];
#pragma unroll
            for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(h2[e]); kf[2 * e] = f.x; kf[2 * e + 1] = f.y; }
#pragma unroll
            for (int g = 0; g < G; ++g)
#pragma unroll
                for (int e = 0; e < 8; ++e) s[g] += qs[g][d8 * 8 + e] * kf[e];
        }
    }
    float pr[G], acc[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float m = lane < nv ? s[g] : kNegInf;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        pr[g] = lane < nv ? __expf(s[g] - m) : 0.f;
        const float l = warp_sum(pr[g]);
        if (lane == 0) { wm[warp][g] = nv > 0 ? m : kNegInf; wl[warp][g] = l; }
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[g][e] = 0.f;
    }
    // V: lane owns dims 4 lane .. 4 lane + 3; positions of the warp in turn (p broadcast by shuffle)
    for (int jj = 0; jj < nv; ++jj) {
        float2 a, b;
        if constexpr (I8) {   // Track 1.3: 4 int8 codes of this lane's dims times the row's scale
            const int8_t* vc8 = reinterpret_cast<const int8_t*>(vc);
            const float* vs = reinterpret_cast<const float*>(vc8 + (size_t)kv_heads * max_tokens * ATTN_HD);
            const float vscale = __ldg(vs + (size_t)kvh * max_tokens + w0 + jj);
            const char4 c = __ldg(reinterpret_cast<const char4*>(vc8 + head_off + (size_t)(w0 + jj) * ATTN_HD + 4 * lane));
            a = make_float2((float)c.x * vscale, (float)c.y * vscale);
            b = make_float2((float)c.z * vscale, (float)c.w * vscale);
        } else {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(vc + head_off + (size_t)(w0 + jj) * ATTN_HD + 4 * lane));
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            a = __half22float2(h2[0]);
            b = __half22float2(h2[1]);
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float pj = __shfl_sync(0xffffffff, pr[g], jj);
            acc[g][0] += pj * a.x; acc[g][1] += pj * a.y; acc[g][2] += pj * b.x; acc[g][3] += pj * b.y;
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 4; ++e) wacc[warp][g][4 * lane + e] = acc[g][e];
    __syncthreads();
    // merge the 4 warps; thread = one dim
    const int d = threadIdx.x;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float M = kNegInf;
        for (int w = 0; w < 4; ++w) M = fmaxf(M, wm[w][g]);
        float L = 0.f, A = 0.f;
        for (int w = 0; w < 4; ++w) {
            if (wm[w][g] == kNegInf) continue;
            const float f = __expf(wm[w][g] - M);
            L += wl[w][g] * f;
            A += wacc[w][g][d] * f;
        }
        float* o = part + ((size_t)(kvh * G + g) * nsplit + split) * (2 + ATTN_HD);
        if (d == 0) { o[0] = M; o[1] = L; }
        o[2 + d] = A;
    }
    if constexpr (FUSED) {
        __shared__ int is_last;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            const int ns = min(nsplit, (p + ATTN_SPLIT) / ATTN_SPLIT);
            is_last = atomicAdd(cnt + kvh, 1) == ns - 1;
        }
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        if (threadIdx.x == 0) cnt[kvh] = 0;
        const int ns = min(nsplit, (p + ATTN_SPLIT) / ATTN_SPLIT);
#pragma unroll 1
        for (int g = 0; g < G; ++g) {   // k_attn_merge for query head h, thread = dim d
            const int h = kvh * G + g;
            const float* ph = part + (size_t)h * nsplit * (2 + ATTN_HD);
            float M = kNegInf;
            for (int s = 0; s < ns; ++s) M = fmaxf(M, __ldcg(ph + (size_t)s * (2 + ATTN_HD)));
            float L = 0.f, A = 0.f;
            for (int s = 0; s < ns; ++s) {
                const float* ob = ph + (size_t)s * (2 + ATTN_HD);
                const float f = __expf(__ldcg(ob) - M);
                L += __ldcg(ob + 1) * f;
                A += __ldcg(ob + 2 + d) * f;
            }
            const int e = h * ATTN_HD + d;
            const float val = A / L;
            out[e] = val;
            if (xq) {   // k_attn_merge_q8's quantization
                const float v = val * __ldg(c8 + e);
                float a = fabsf(v);
                for (int sh = 16; sh > 0; sh >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, sh));
                const float sc = a / 127.f;
                xq[e] = (int8_t)__float2int_rn(sc > 0.f ? v / sc : 0.f);
                if ((d & 31) == 0) reinterpret_cast<float*>(xq + K)[e >> 5] = sc;
            }
        }
    }
}

// Per-device split counters for the fused form (allocated and zeroed outside graph capture; kept for the process).
int* attn_split_counters(int dev, cudaStream_t st) {
    static int* buf[64] = {};
    if (dev < 0 || dev >= 64) return nullptr;
    if (!buf[dev]) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return nullptr;
        int* p = nullptr;
        if (cudaMalloc(&p, 256 * sizeof(int)) != cudaSuccess) return nullptr;
        if (cudaMemset(p, 0, 256 * sizeof(int)) != cudaSuccess) { cudaFree(p); return nullptr; }
        buf[dev] = p;
    }
    return buf[dev];
}

bool attn_fused_choice() {
    static const bool v = [] { const char* s = getenv("ATSE_DECODE_ANQ"); return s && s[0] == '1'; }();
    return v;
}

__global__ void __launch_bounds__(128) k_attn_merge(const float* __restrict__ part, const int* __restrict__ pos,
                                                   float* __restrict__ out, int nsplit) {
    const int h = blockIdx.x, d = threadIdx.x;
    const int ns = min(nsplit, (pos[0] + ATTN_SPLIT) / ATTN_SPLIT);
    const float* ph = part + (size_t)h * nsplit * (2 + ATTN_HD);
    float M = kNegInf;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, ph[(size_t)s * (2 + ATTN_HD)]);
    float L = 0.f, A = 0.f;
    for (int s = 0; s < ns; ++s) {
        const float* o = ph + (size_t)s * (2 + ATTN_HD);
        const float f = __expf(o[0] - M);
        L += o[1] * f;
        A += o[2 + d] * f;
    }
    out[(size_t)h * ATTN_HD + d] = A / L;
}


// Gen 1 (2026-11-27, Track 1.1): k_attn_merge plus the int8 activations of the linear that reads the attention output
// (k_mmq_xq with m = 1: v = out * c per element, s = amax / 127 per 32-block; a warp = 32 consecutive dims of one
// head). out is still written; xq / s are bit-identical to merge + nra_mmq_quant.
__global__ void __launch_bounds__(128) k_attn_merge_q8(const float* __restrict__ part, const int* __restrict__ pos,
                                                      float* __restrict__ out, int nsplit, const float* __restrict__ c,
                                                      int8_t* __restrict__ xq, float* __restrict__ sx, int K) {
    const int h = blockIdx.x, d = threadIdx.x;
    const int ns = min(nsplit, (pos[0] + ATTN_SPLIT) / ATTN_SPLIT);
    const float* ph = part + (size_t)h * nsplit * (2 + ATTN_HD);
    float M = kNegInf;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, ph[(size_t)s * (2 + ATTN_HD)]);
    float L = 0.f, A = 0.f;
    for (int s = 0; s < ns; ++s) {
        const float* o = ph + (size_t)s * (2 + ATTN_HD);
        const float f = __expf(o[0] - M);
        L += o[1] * f;
        A += o[2 + d] * f;
    }
    const int e = h * ATTN_HD + d;
    const float val = A / L;
    out[e] = val;
    const float v = val * __ldg(c + e);
    float a = fabsf(v);
    for (int s = 16; s > 0; s >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, s));
    const float sc = a / 127.f;
    xq[e] = (int8_t)__float2int_rn(sc > 0.f ? v / sc : 0.f);
    if ((d & 31) == 0) sx[e >> 5] = sc;
}

// The fallback form (any other attention path): k_mmq_xq with m = 1 on the attention output.
__global__ void k_q8_from_f32(const float* __restrict__ x, const float* __restrict__ c, int8_t* __restrict__ xq,
                              float* __restrict__ sx, int K) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = e < K ? __ldg(x + e) * __ldg(c + e) : 0.f;
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    const float s = a / 127.f;
    if (e < K) {
        xq[e] = (int8_t)__float2int_rn(s > 0.f ? v / s : 0.f);
        if ((threadIdx.x & 31) == 0) sx[e >> 5] = s;
    }
}

// Host-side request (atse_cuda_attention_set_q8out): the next attention launches also write the q8 activations.
struct AttnQ8Out {
    const float* c = nullptr;
    int8_t* xq = nullptr;
};
AttnQ8Out g_attn_q8;

// ---- Gen 1 (opt-in ATSE_PREFILL_ATTN=flash): flash-style multi-token attention, f16 KV cache, head_dim 128 ----------
// The GEMM path below writes an f32 score matrix per layer (tokens x heads x n_ctx), runs a softmax pass and two
// cuBLAS GEMMs with transposes (18-20% of a 512-token prefill with MMQ). Here one block = FQ queries x one query head:
// K / V go through shared memory in tiles of FK positions (f16, rows padded by one word: conflict-free row reads),
// the softmax is online (running max / sum per query), and nothing but the output is written. Causal: query t sees
// positions 0 .. pos[t] (read from device memory). Same mathematics as the reference (f32 scores from f16 K, exp,
// f16 V); the summation order differs, so results agree within rounding.
constexpr int FQ = 16, FK = 64, FHD = 128, FPAD = FHD + 2;   // 4 warps x 4 queries; FPAD in halves (= 65 words)

template <bool I8 = false>
__global__ void __launch_bounds__(128) k_attn_flash(const float* __restrict__ q, const __half* __restrict__ kc,
                                                   const __half* __restrict__ vc, const int* __restrict__ pos,
                                                   float* __restrict__ out, int tokens, int heads, int kv_heads,
                                                   int max_tokens, float scale) {
    __shared__ __align__(16) __half sK[FK * FPAD];
    __shared__ __align__(16) __half sV[FK * FPAD];
    __shared__ float sQ[FQ][FHD];
    __shared__ int sPos[FQ];
    const int h = blockIdx.y, kvh = h / (heads / kv_heads);
    const int t0 = blockIdx.x * FQ;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int e = threadIdx.x; e < FQ * FHD; e += 128) {
        const int qi = e / FHD, d = e % FHD, t = t0 + qi;
        sQ[qi][d] = t < tokens ? q[((size_t)t * heads + h) * FHD + d] * scale : 0.f;
    }
    if (threadIdx.x < FQ) sPos[threadIdx.x] = t0 + threadIdx.x < tokens ? pos[t0 + threadIdx.x] : -1;
    __syncthreads();
    int pmax = -1;
    for (int i = 0; i < FQ; ++i) pmax = max(pmax, sPos[i]);
    // this warp's 4 queries: qi = 4 warp + j; lane owns output dims 4 lane .. 4 lane + 3
    int qp[4];
    float m[4], l[4], acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        qp[j] = sPos[4 * warp + j];
        m[j] = kNegInf; l[j] = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[j][d] = 0.f;
    }
    const size_t head_off = (size_t)kvh * max_tokens * FHD;
    for (int p0 = 0; p0 <= pmax; p0 += FK) {
        __syncthreads();   // previous tile consumed
        for (int e = threadIdx.x; e < FK * (FHD / 2); e += 128) {   // half2 copies
            const int r = e / (FHD / 2), c2 = e % (FHD / 2), pp = p0 + r;
            __half2 kv = __floats2half2_rn(0.f, 0.f), vv = kv;
            if (pp <= pmax) {
                if constexpr (I8) {   // Track 1.3: int8 codes x per-row scale -> f16 tile
                    const int8_t* kc8 = reinterpret_cast<const int8_t*>(kc);
                    const int8_t* vc8 = reinterpret_cast<const int8_t*>(vc);
                    const size_t cb = (size_t)kv_heads * max_tokens * FHD;
                    const float ksc = reinterpret_cast<const float*>(kc8 + cb)[(size_t)kvh * max_tokens + pp];
                    const float vsc = reinterpret_cast<const float*>(vc8 + cb)[(size_t)kvh * max_tokens + pp];
                    const char2 ck = reinterpret_cast<const char2*>(kc8 + head_off + (size_t)pp * FHD)[c2];
                    const char2 cv = reinterpret_cast<const char2*>(vc8 + head_off + (size_t)pp * FHD)[c2];
                    kv = __floats2half2_rn((float)ck.x * ksc, (float)ck.y * ksc);
                    vv = __floats2half2_rn((float)cv.x * vsc, (float)cv.y * vsc);
                } else {
                    kv = reinterpret_cast<const __half2*>(kc + head_off + (size_t)pp * FHD)[c2];
                    vv = reinterpret_cast<const __half2*>(vc + head_off + (size_t)pp * FHD)[c2];
                }
            }
            reinterpret_cast<__half2*>(sK + r * FPAD)[c2] = kv;
            reinterpret_cast<__half2*>(sV + r * FPAD)[c2] = vv;
        }
        __syncthreads();
        // scores: lane takes tile positions lane and lane + 32, for the warp's 4 queries
        float sc[2][4];
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            const __half2* kr = reinterpret_cast<const __half2*>(sK + (lane + 32 * a) * FPAD);
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll 8
            for (int c2 = 0; c2 < FHD / 2; ++c2) {
                const float2 kf = __half22float2(kr[c2]);
                d0 += sQ[4 * warp + 0][2 * c2] * kf.x + sQ[4 * warp + 0][2 * c2 + 1] * kf.y;
                d1 += sQ[4 * warp + 1][2 * c2] * kf.x + sQ[4 * warp + 1][2 * c2 + 1] * kf.y;
                d2 += sQ[4 * warp + 2][2 * c2] * kf.x + sQ[4 * warp + 2][2 * c2 + 1] * kf.y;
                d3 += sQ[4 * warp + 3][2 * c2] * kf.x + sQ[4 * warp + 3][2 * c2 + 1] * kf.y;
            }
            const int pp = p0 + lane + 32 * a;
            sc[a][0] = pp <= qp[0] ? d0 : kNegInf;
            sc[a][1] = pp <= qp[1] ? d1 : kNegInf;
            sc[a][2] = pp <= qp[2] ? d2 : kNegInf;
            sc[a][3] = pp <= qp[3] ? d3 : kNegInf;
        }
        // online softmax per query
        float pr[2][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float mt = fmaxf(sc[0][j], sc[1][j]);
            for (int o = 16; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffff, mt, o));
            const float mn = fmaxf(m[j], mt);
            const bool any = mn > kNegInf;
            pr[0][j] = any && sc[0][j] > kNegInf ? __expf(sc[0][j] - mn) : 0.f;
            pr[1][j] = any && sc[1][j] > kNegInf ? __expf(sc[1][j] - mn) : 0.f;
            float ls = pr[0][j] + pr[1][j];
            for (int o = 16; o > 0; o >>= 1) ls += __shfl_xor_sync(0xffffffff, ls, o);
            const float corr = any && m[j] > kNegInf ? __expf(m[j] - mn) : (any ? 0.f : 1.f);
            l[j] = l[j] * corr + ls;
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[j][d] *= corr;
            if (any) m[j] = mn;
        }
        // V: positions of the tile in turn; the owner lane of position pp broadcasts its probabilities
        const int nv = min(FK, pmax + 1 - p0);
        for (int pp = 0; pp < nv; ++pp) {
            const int a = pp >> 5, src = pp & 31;
            const __half2* vr = reinterpret_cast<const __half2*>(sV + pp * FPAD + 4 * lane);
            const float2 v01 = __half22float2(vr[0]), v23 = __half22float2(vr[1]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float pj = __shfl_sync(0xffffffff, a ? pr[1][j] : pr[0][j], src);
                acc[j][0] += pj * v01.x; acc[j][1] += pj * v01.y; acc[j][2] += pj * v23.x; acc[j][3] += pj * v23.y;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = t0 + 4 * warp + j;
        if (t < tokens) {
            const float inv = l[j] > 0.f ? 1.f / l[j] : 0.f;
            float4 o4 = make_float4(acc[j][0] * inv, acc[j][1] * inv, acc[j][2] * inv, acc[j][3] * inv);
            *reinterpret_cast<float4*>(out + ((size_t)t * heads + h) * FHD + 4 * lane) = o4;
        }
    }
}

bool prefill_flash_choice() {
    static const bool v = [] { const char* e = getenv("ATSE_PREFILL_ATTN"); return e && e[0] == 'f'; }();
    return v;
}

// ATSE_DECODE_ATTN = split selects the split-K kernels for one-token f16-KV attention with head_dim 128 (read once).
bool attn_split_choice() {
    static const bool v = [] {
        const char* s = getenv("ATSE_DECODE_ATTN");
        return s && s[0] == 's';
    }();
    return v;
}

// [A, B, D] -> [B, A, D] (swap the two leading dims), converting to Tout. grid: A*B, block: D
template <typename Tout>
__global__ void k_swap01(const float* src, Tout* dst, int a, int b, int d) {
    int i = blockIdx.x / b, j = blockIdx.x % b;
    for (int k = threadIdx.x; k < d; k += blockDim.x)
        dst[((uint64_t)j * a + i) * d + k] = fromf<Tout>(src[((uint64_t)i * b + j) * d + k]);
}

template <bool OUT_BF16>
__global__ void k_silu_mul(const float* g, const float* u, void* out, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        float a = g[i];
        float v = a / (1.0f + __expf(-a)) * u[i];
        if (OUT_BF16) static_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16(v);
        else static_cast<float*>(out)[i] = v;
    }
}

__global__ void k_add(float* x, const float* y, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        x[i] += y[i];
}

// Out-of-range ids produce a zero row (callers validate ids on the host).
__global__ void k_embedding(const __nv_bfloat16* table, const int* ids, float* out, int hidden, int vocab) {
    int t = blockIdx.x, id = ids[t];
    bool ok = id >= 0 && id < vocab;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        out[(uint64_t)t * hidden + i] = ok ? __bfloat162float(table[(uint64_t)id * hidden + i]) : 0.f;
}

__global__ void k_argmax(const float* x, int* out, int cols) {
    const float* row = x + (uint64_t)blockIdx.x * cols;
    float best = kNegInf;
    int bi = 0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
        if (row[i] > best) { best = row[i]; bi = i; }
    __shared__ float sv[kThreads];
    __shared__ int si[kThreads];
    sv[threadIdx.x] = best;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float ov = sv[threadIdx.x + s];
            int oi = si[threadIdx.x + s];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
                sv[threadIdx.x] = ov;
                si[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = si[0];
}

// ---- Gen 1 (opt-in ATSE_DECODE_SMALL=1): one-row RMSNorm and argmax for single-token decode ------------------------
// The kernels above run one 256-thread block per row with two passes over the row (RMSNorm 5.1 us for 1 x 4096 on the
// 5070 Ti, argmax 87 us for 151,936 values): latency-bound at decode. Here one 1024-thread block reads the row once
// with 16-byte loads; RMSNorm keeps the values in registers (cols % 4 == 0, cols <= 16,384). RMSNorm's sum of squares
// is reduced in another order (results agree within rounding); argmax gives the identical index (largest value,
// lowest index on ties, NaN never selected).
__global__ void __launch_bounds__(1024) k_rmsnorm_1x(const float* __restrict__ x, const float* __restrict__ w,
                                                    float* __restrict__ out, int cols, float eps) {
    const int n4 = cols / 4;
    float4 v[4];
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i = threadIdx.x + u * 1024;
        v[u] = i < n4 ? __ldg(reinterpret_cast<const float4*>(x) + i) : make_float4(0.f, 0.f, 0.f, 0.f);
        ss += v[u].x * v[u].x + v[u].y * v[u].y + v[u].z * v[u].z + v[u].w * v[u].w;
    }
    const float inv = rsqrtf(block_sum(ss) / cols + eps);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i = threadIdx.x + u * 1024;
        if (i < n4) {
            const float4 g = __ldg(reinterpret_cast<const float4*>(w) + i);
            reinterpret_cast<float4*>(out)[i] =
                make_float4(v[u].x * inv * g.x, v[u].y * inv * g.y, v[u].z * inv * g.z, v[u].w * inv * g.w);
        }
    }
}

__device__ __forceinline__ void argmax_merge(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

__global__ void __launch_bounds__(1024) k_argmax_1x(const float* __restrict__ x, int* __restrict__ out, int cols) {
    float bv = kNegInf;
    int bi = 0x7fffffff;
    const int n4 = cols / 4;
    for (int i = threadIdx.x; i < n4; i += 1024) {
        const float4 q = __ldg(reinterpret_cast<const float4*>(x) + i);
        if (q.x > bv) { bv = q.x; bi = 4 * i; }
        if (q.y > bv) { bv = q.y; bi = 4 * i + 1; }
        if (q.z > bv) { bv = q.z; bi = 4 * i + 2; }
        if (q.w > bv) { bv = q.w; bi = 4 * i + 3; }
    }
    for (int i = 4 * n4 + threadIdx.x; i < cols; i += 1024)
        if (x[i] > bv) { bv = x[i]; bi = i; }
    // a thread's candidates are increasing in index, so strict > keeps its lowest index among equal values
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, bv, o);
        const int oi = __shfl_xor_sync(0xffffffff, bi, o);
        argmax_merge(bv, bi, ov, oi);
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x < 32) {
        bv = sv[threadIdx.x]; bi = si[threadIdx.x];
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o);
            const int oi = __shfl_xor_sync(0xffffffff, bi, o);
            argmax_merge(bv, bi, ov, oi);
        }
        if (threadIdx.x == 0) out[0] = bi == 0x7fffffff ? 0 : bi;
    }
}

// 2026-12-24: a draft and how sure the drafter is: argmax (lowest index on ties) and its softmax probability. One
// 1024-thread block per row, two passes (the second reads the row from L2).
__global__ void __launch_bounds__(1024) k_draft_pick(const float* __restrict__ x, int* __restrict__ out, int cols) {
    const float* row = x + (size_t)blockIdx.x * cols;
    float bv = kNegInf;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < cols; i += 1024)
        if (row[i] > bv) { bv = row[i]; bi = i; }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, bv, o);
        const int oi = __shfl_xor_sync(0xffffffff, bi, o);
        argmax_merge(bv, bi, ov, oi);
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    bv = sv[threadIdx.x & 31]; bi = si[threadIdx.x & 31];
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, bv, o);
        const int oi = __shfl_xor_sync(0xffffffff, bi, o);
        argmax_merge(bv, bi, ov, oi);
    }
    float s = 0.f;
    for (int i = threadIdx.x; i < cols; i += 1024) s += expf(row[i] - bv);
    s = block_sum(s);
    if (threadIdx.x == 0) {
        out[2 * blockIdx.x] = bi == 0x7fffffff ? 0 : bi;
        reinterpret_cast<float*>(out)[2 * blockIdx.x + 1] = s > 0.f ? 1.f / s : 0.f;
    }
}

bool small_decode_choice() {
    static const bool v = [] { const char* s = getenv("ATSE_DECODE_SMALL"); return s && s[0] == '1'; }();
    return v;
}

// Online log-sum-exp over column tiles of logits (one block per row):
// state[r] = (running max M, running sum S of exp(x - M), target logit);
// a row's target column t is picked up when it falls in [col0, col0 + cols).
__global__ void k_lse_update(const float* x, int cols, int col0, const int* targets, float* state) {
    const float* row = x + (uint64_t)blockIdx.x * cols;
    __shared__ float red[kThreads];
    float m = kNegInf;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) m = fmaxf(m, row[i]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    const float tm = red[0];
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) sum += expf(row[i] - tm);
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float* st = state + 3 * (uint64_t)blockIdx.x;
        const float m0 = st[0], s0 = st[1];
        const float m1 = fmaxf(m0, tm);
        st[1] = (m0 == kNegInf ? 0.f : s0 * expf(m0 - m1)) + red[0] * expf(tm - m1);
        st[0] = m1;
        const int t = targets[blockIdx.x];
        if (t >= col0 && t < col0 + cols) st[2] = row[t - col0];
    }
}

// ---- Gen 1 (2026-11-27, Track 1.1, opt-in ATSE_DECODE_ANQ=1 in the engine): fused single-token decode prologues ------
// k_add_norm_q8: (x += o), xn = RMSNorm(x) * w, and the int8 activations of up to 3 linears that read xn
// (xq_p = rn(xn * c_p / s), s = amax / 127 per 32-block): what k_add + k_rmsnorm_1x + k_mmq_xq_parts do in three
// launches. One CTA of 1024 threads per linear; each CTA repeats k_rmsnorm_1x's arithmetic exactly (same per-thread
// float4 ownership, the same block_sum order), so x, xn and every xq / s are bit-identical to the separate kernels.
// A 32-block is 8 consecutive threads (4 values each); its amax is a max (order-free). CTA 0 writes x and xn.
// Scratch per linear: xq [K] int8, then s [K/32] f32, at stride K + K/8 (the q8 parts layout, residual off).
struct AnqParts {
    const float* c[3];
    int8_t* xq[3];
    int n;
};

__global__ void __launch_bounds__(1024) k_add_norm_q8(float* __restrict__ x, const float* __restrict__ o,
                                                     const float* __restrict__ w, float* __restrict__ xn, int cols,
                                                     float eps, AnqParts P) {
    const int n4 = cols / 4;
    float4 v[4];
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i = threadIdx.x + u * 1024;
        v[u] = i < n4 ? reinterpret_cast<const float4*>(x)[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        if (o && i < n4) {   // k_add: x[i] += y[i]
            const float4 a = __ldg(reinterpret_cast<const float4*>(o) + i);
            v[u].x += a.x; v[u].y += a.y; v[u].z += a.z; v[u].w += a.w;
        }
        ss += v[u].x * v[u].x + v[u].y * v[u].y + v[u].z * v[u].z + v[u].w * v[u].w;
    }
    const float inv = rsqrtf(block_sum(ss) / cols + eps);
    const int p = blockIdx.x;
    const float* c = P.c[p];
    int8_t* xq = P.xq[p];
    float* sx = reinterpret_cast<float*>(xq + cols);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i = threadIdx.x + u * 1024;
        if (u * 1024 >= n4) break;   // uniform across the CTA (cols <= 16,384)
        float4 xr = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < n4) {
            const float4 g = __ldg(reinterpret_cast<const float4*>(w) + i);
            xr = make_float4(v[u].x * inv * g.x, v[u].y * inv * g.y, v[u].z * inv * g.z, v[u].w * inv * g.w);
            if (p == 0) {
                if (o) reinterpret_cast<float4*>(x)[i] = v[u];
                reinterpret_cast<float4*>(xn)[i] = xr;
            }
        }
        float4 vc = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < n4) {
            const float4 cc = __ldg(reinterpret_cast<const float4*>(c) + i);
            vc = make_float4(xr.x * cc.x, xr.y * cc.y, xr.z * cc.z, xr.w * cc.w);
        }
        float a = fmaxf(fmaxf(fabsf(vc.x), fabsf(vc.y)), fmaxf(fabsf(vc.z), fabsf(vc.w)));
        for (int s = 1; s < 8; s <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, s));
        const float sc = a / 127.f;
        if (i < n4) {
            char4 q;
            q.x = (int8_t)__float2int_rn(sc > 0.f ? vc.x / sc : 0.f);
            q.y = (int8_t)__float2int_rn(sc > 0.f ? vc.y / sc : 0.f);
            q.z = (int8_t)__float2int_rn(sc > 0.f ? vc.z / sc : 0.f);
            q.w = (int8_t)__float2int_rn(sc > 0.f ? vc.w / sc : 0.f);
            reinterpret_cast<char4*>(xq)[i] = q;
            if ((threadIdx.x & 7) == 0) sx[i >> 3] = sc;
        }
    }
}

// k_silu_q8: a = silu(g) * u (k_silu_mul's formula), then the int8 activations of the linear that reads a
// (k_mmq_xq with m = 1: v = a * c per element, s = amax / 127 per 32-block): one launch instead of two, bit-identical.
// One thread per element, one warp per 32-block (as k_mmq_xq). a itself is not stored.
__global__ void k_silu_q8(const float* __restrict__ g, const float* __restrict__ up, const float* __restrict__ c,
                          int8_t* __restrict__ xq, float* __restrict__ sx, int K) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0.f;
    if (e < K) {
        const float a = g[e];
        const float act = a / (1.0f + __expf(-a)) * up[e];
        v = act * __ldg(c + e);
    }
    float am = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
    const float s = am / 127.f;
    if (e < K) {
        xq[e] = (int8_t)__float2int_rn(s > 0.f ? v / s : 0.f);
        if ((threadIdx.x & 31) == 0) sx[e >> 5] = s;
    }
}

}  // namespace

// 12-30: the k best logits of each row over the column tiles seen so far, kept sorted (largest first).
// One warp per row: each lane keeps the best k of its every-32nd column (only what beats the row's k-th so far), then
// lane 0 inserts the 32 short lists into the row's list.
#define ATSE_TOPK_MAX 64
#define ATSE_TOPK_LANES 32
__device__ __forceinline__ void topk_insert(float* v, int* id, int k, float a, int c) {
    int i = k - 1;
    for (; i > 0 && a > v[i - 1]; --i) { v[i] = v[i - 1]; id[i] = id[i - 1]; }
    v[i] = a;
    id[i] = c;
}

__global__ void k_topk_update(const float* __restrict__ x, int cols, int col0, int k, float* __restrict__ vals,
                              int* __restrict__ ids) {
    const int r = blockIdx.x, t = threadIdx.x;
    extern __shared__ float sv[];        // dynamic: [lanes, k] values, then [lanes, k] ids
    int* si = reinterpret_cast<int*>(sv + ATSE_TOPK_LANES * k);
    float v[ATSE_TOPK_MAX];
    int id[ATSE_TOPK_MAX];
    const float thr = vals[(size_t)r * k + k - 1];
    for (int i = 0; i < k; ++i) { v[i] = thr; id[i] = -1; }
    const float* row = x + (size_t)r * cols;
    for (int c = t; c < cols; c += ATSE_TOPK_LANES) {
        const float a = row[c];
        if (a > v[k - 1]) topk_insert(v, id, k, a, col0 + c);
    }
    for (int i = 0; i < k; ++i) { sv[t * k + i] = v[i]; si[t * k + i] = id[i]; }
    __syncthreads();
    if (t != 0) return;
    for (int i = 0; i < k; ++i) { v[i] = vals[(size_t)r * k + i]; id[i] = ids[(size_t)r * k + i]; }
    for (int l = 0; l < ATSE_TOPK_LANES; ++l)
        for (int i = 0; i < k; ++i) {
            if (si[l * k + i] < 0 || !(sv[l * k + i] > v[k - 1])) break;     // each list is sorted
            topk_insert(v, id, k, sv[l * k + i], si[l * k + i]);
        }
    for (int i = 0; i < k; ++i) { vals[(size_t)r * k + i] = v[i]; ids[(size_t)r * k + i] = id[i]; }
}

extern "C" {

atse_cuda_status atse_cuda_f32_to_bf16(atse_cuda_ctx* ctx, uint64_t src, uint64_t dst, uint64_t n) {
    ATSE_ENTER(ctx);
    k_f32_to_bf16<<<blocks_for(n), kThreads, 0, ctx->stream>>>(dptr<float>(src), dptr<__nv_bfloat16>(dst), n);
    return launch_status("f32_to_bf16");
}

atse_cuda_status atse_cuda_bf16_to_f32(atse_cuda_ctx* ctx, uint64_t src, uint64_t dst, uint64_t n) {
    ATSE_ENTER(ctx);
    k_bf16_to_f32<<<blocks_for(n), kThreads, 0, ctx->stream>>>(dptr<__nv_bfloat16>(src), dptr<float>(dst), n);
    return launch_status("bf16_to_f32");
}

atse_cuda_status atse_cuda_rmsnorm(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t out, int32_t rows, int32_t cols,
                                   float eps, int32_t out_bf16) {
    ATSE_ENTER(ctx);
    if (rows <= 0 || cols <= 0) { set_error("rmsnorm: bad shape"); return ATSE_CUDA_ERR_INVALID_ARG; }
    if (out_bf16)
        k_rmsnorm<true><<<rows, kThreads, 0, ctx->stream>>>(dptr<float>(x), dptr<float>(w), dptr<void>(out), cols, eps);
    else
    {
        if (rows == 1 && small_decode_choice() && cols % 4 == 0 && cols <= 16384 && ((x | w | out) & 15) == 0) {
            k_rmsnorm_1x<<<1, 1024, 0, ctx->stream>>>(dptr<float>(x), dptr<float>(w), dptr<float>(out), cols, eps);
            return launch_status("rmsnorm");
        }
        k_rmsnorm<false><<<rows, kThreads, 0, ctx->stream>>>(dptr<float>(x), dptr<float>(w), dptr<void>(out), cols, eps);
    }
    return launch_status("rmsnorm");
}

atse_cuda_status atse_cuda_rope(atse_cuda_ctx* ctx, uint64_t x, uint64_t positions, int32_t tokens, int32_t heads,
                                int32_t head_dim, float theta) {
    ATSE_ENTER(ctx);
    if (head_dim % 2 || head_dim > 2048 || tokens <= 0 || heads <= 0) { set_error("rope: bad shape"); return ATSE_CUDA_ERR_INVALID_ARG; }
    if (ctx->rope_inv_freq && ctx->rope_half != head_dim / 2) { set_error("rope: scaled-RoPE table size != head_dim / 2"); return ATSE_CUDA_ERR_INVALID_ARG; }
    if (ctx->rope_inv_freq)
        k_rope<true><<<tokens * heads, head_dim / 2, 0, ctx->stream>>>(dptr<float>(x), dptr<int>(positions), heads, head_dim,
                                                                       theta, ctx->rope_inv_freq, ctx->rope_mscale);
    else
        k_rope<false><<<tokens * heads, head_dim / 2, 0, ctx->stream>>>(dptr<float>(x), dptr<int>(positions), heads,
                                                                        head_dim, theta, nullptr, 1.0f);
    return launch_status("rope");
}

atse_cuda_status atse_cuda_kv_store(atse_cuda_ctx* ctx, uint64_t k, uint64_t v, uint64_t k_cache, uint64_t v_cache,
                                    uint64_t positions, int32_t tokens, int32_t kv_heads, int32_t head_dim,
                                    int32_t max_tokens, int32_t kv_half) {
    ATSE_ENTER(ctx);
    if (head_dim > 1024 || tokens <= 0) { set_error("kv_store: bad shape"); return ATSE_CUDA_ERR_INVALID_ARG; }
    if (kv_half && kv8_choice())
        k_kv_store8<<<tokens * kv_heads, head_dim, 0, ctx->stream>>>(dptr<float>(k), dptr<float>(v), dptr<int8_t>(k_cache),
                                                                       dptr<int8_t>(v_cache), dptr<int>(positions), kv_heads,
                                                                       head_dim, max_tokens);
    else if (kv_half)
        k_kv_store<__half><<<tokens * kv_heads, head_dim, 0, ctx->stream>>>(
            dptr<float>(k), dptr<float>(v), dptr<__half>(k_cache), dptr<__half>(v_cache), dptr<int>(positions), kv_heads,
            head_dim, max_tokens);
    else
        k_kv_store<float><<<tokens * kv_heads, head_dim, 0, ctx->stream>>>(
            dptr<float>(k), dptr<float>(v), dptr<float>(k_cache), dptr<float>(v_cache), dptr<int>(positions), kv_heads,
            head_dim, max_tokens);
    return launch_status("kv_store");
}

atse_cuda_status atse_cuda_set_rope_freqs(atse_cuda_ctx* ctx, uint64_t inv_freq, int32_t half, float mscale) {
    ATSE_ENTER(ctx);
    if (inv_freq && (half <= 0 || half > 1024 || !(mscale > 0.f))) { set_error("set_rope_freqs: bad table"); return ATSE_CUDA_ERR_INVALID_ARG; }
    ctx->rope_inv_freq = inv_freq ? dptr<float>(inv_freq) : nullptr;
    ctx->rope_half = inv_freq ? half : 0;
    ctx->rope_mscale = inv_freq ? mscale : 1.0f;
    return ATSE_CUDA_OK;
}

// Gen 1 (2026-11-27, optional symbol): see k_qk_norm_rope_kv. head_dim % 32 == 0 (whole warps for block_sum), <= 1024.
atse_cuda_status atse_cuda_qk_norm_rope_kv(atse_cuda_ctx* ctx, uint64_t q, uint64_t k, uint64_t v, uint64_t q_norm,
                                           uint64_t k_norm, uint64_t k_cache, uint64_t v_cache, uint64_t positions,
                                           int32_t tokens, int32_t heads, int32_t kv_heads, int32_t head_dim,
                                           int32_t max_tokens, float eps, float theta, int32_t kv_half) {
    ATSE_ENTER(ctx);
    if (head_dim % 32 || head_dim > 1024 || tokens <= 0 || heads <= 0 || kv_heads <= 0) {
        set_error("qk_norm_rope_kv: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (ctx->rope_inv_freq && ctx->rope_half != head_dim / 2) {
        set_error("qk_norm_rope_kv: scaled-RoPE table size != head_dim / 2");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const unsigned grid = (unsigned)(tokens * (heads + kv_heads));
    const float* tab = ctx->rope_inv_freq;
    const float ms = ctx->rope_mscale;
    // SC (scaled RoPE) is a template switch so the unscaled kernels compile exactly as before (see k_rope).
#define ATSE_QKR(T, I8, SC)                                                                                            \
    k_qk_norm_rope_kv<T, I8, SC><<<grid, head_dim, 0, ctx->stream>>>(                                                  \
        dptr<float>(q), dptr<float>(k), dptr<float>(v), dptr<float>(q_norm), dptr<float>(k_norm), dptr<T>(k_cache),    \
        dptr<T>(v_cache), dptr<int>(positions), heads, kv_heads, head_dim, max_tokens, eps, theta, tab, ms)
    if (kv_half && kv8_choice()) {
        if (tab) ATSE_QKR(__half, true, true); else ATSE_QKR(__half, true, false);
    } else if (kv_half) {
        if (tab) ATSE_QKR(__half, false, true); else ATSE_QKR(__half, false, false);
    } else {
        if (tab) ATSE_QKR(float, false, true); else ATSE_QKR(float, false, false);
    }
#undef ATSE_QKR
    return launch_status("qk_norm_rope_kv");
}

static atse_cuda_status cublas_ok(cublasStatus_t s, const char* what) {
    if (s == CUBLAS_STATUS_SUCCESS) return ATSE_CUDA_OK;
    set_error(std::string(what) + ": cuBLAS status " + std::to_string((int)s));
    return ATSE_CUDA_ERR_CUBLAS;
}

// Prefill path: per-head GEMMs with cuBLAS (strided batched over KV heads,
// one call per query head within a GQA group), masked softmax in between.
static bool attn_per_group() {
    static const bool v = [] { const char* e = getenv("ATSE_ATTN_PERGROUP"); return e && e[0] == '1'; }();
    return v;
}

static atse_cuda_status attention_gemm(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_cache, uint64_t v_cache,
                                       uint64_t positions, uint64_t out, uint64_t scratch, int T, int H, int KVH,
                                       int D, int max_tokens, int n_ctx, bool kv_half) {
    const int group = H / KVH;
    const int stride = n_ctx;
    // Scratch (f32 units): scores [H,T,S] | qt [H,T,D] | ot [H,T,D] | (half mode) P f16 [H,T,S]
    float* scores = dptr<float>(scratch);
    float* qt = scores + (uint64_t)H * T * stride;
    float* ot = qt + (uint64_t)H * T * D;
    __half* ph = reinterpret_cast<__half*>(ot + (uint64_t)H * T * D);
    const float scale = 1.0f / sqrtf((float)D), one = 1.0f, zero = 0.0f;
    const cudaDataType kv_t = kv_half ? CUDA_R_16F : CUDA_R_32F;
    if (kv_half) k_swap01<__half><<<T * H, D, 0, ctx->stream>>>(dptr<float>(q), reinterpret_cast<__half*>(qt), T, H, D);
    else k_swap01<float><<<T * H, D, 0, ctx->stream>>>(dptr<float>(q), qt, T, H, D);
    atse_cuda_status s = launch_status("attention transpose q");
    if (s != ATSE_CUDA_OK) return s;
    const size_t es = kv_half ? 2 : 4;  // element size of K/V/Q/P operands
    const char* kc = reinterpret_cast<const char*>(dptr<void>(k_cache));
    const char* vc = reinterpret_cast<const char*>(dptr<void>(v_cache));
    const char* qtc = reinterpret_cast<const char*>(qt);
    const char* pc = kv_half ? reinterpret_cast<const char*>(ph) : reinterpret_cast<const char*>(scores);
    // The `group` query heads of one KV head are contiguous in qt ([H,T,D], h = kvh * group + g), in scores
    // ([H,T,S]) and in ot, so each KV head is one GEMM with N = group * T (ATSE_ATTN_PERGROUP=1: the
    // previous one-GEMM-per-g loop, for A/B runs).
    const int ng = attn_per_group() ? 1 : group, gm = group / ng;
    for (int g = 0; g < gm; ++g) {
        // Row-major S_h[T, n_ctx] = Q_h[T, D] . K[n_ctx, D]^T  (column-major: S^T = K . Q^T)
        s = cublas_ok(cublasGemmStridedBatchedEx(
            ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N, n_ctx, ng * T, D, &scale,
            kc, kv_t, D, (long long)max_tokens * D,
            qtc + (uint64_t)g * T * D * es, kv_t, D, (long long)group * T * D, &zero,
            scores + (uint64_t)g * T * stride, CUDA_R_32F, stride, (long long)group * T * stride,
            KVH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "attention QK^T");
        if (s != ATSE_CUDA_OK) return s;
    }
    k_softmax_causal<<<H * T, kThreads, 0, ctx->stream>>>(scores, dptr<int>(positions), H, T, stride, n_ctx, 1,
                                                          kv_half ? ph : nullptr);
    s = launch_status("attention softmax");
    if (s != ATSE_CUDA_OK) return s;
    for (int g = 0; g < gm; ++g) {
        // Row-major O_h[T, D] = P_h[T, n_ctx] . V[n_ctx, D]  (column-major: O^T = V^T . P^T)
        s = cublas_ok(cublasGemmStridedBatchedEx(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N, D, ng * T, n_ctx, &one,
            vc, kv_t, D, (long long)max_tokens * D,
            pc + (uint64_t)g * T * stride * es, kv_t, stride, (long long)group * T * stride, &zero,
            ot + (uint64_t)g * T * D, CUDA_R_32F, D, (long long)group * T * D,
            KVH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "attention PV");
        if (s != ATSE_CUDA_OK) return s;
    }
    k_swap01<float><<<H * T, D, 0, ctx->stream>>>(ot, dptr<float>(out), H, T, D);
    return launch_status("attention transpose out");
}

static atse_cuda_status attention_impl(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_cache, uint64_t v_cache,
                                     uint64_t positions, uint64_t out, uint64_t scratch, int32_t tokens, int32_t heads,
                                     int32_t kv_heads, int32_t head_dim, int32_t max_tokens, int32_t n_ctx,
                                     int32_t kv_half) {
    ATSE_ENTER(ctx);
    if (kv_heads <= 0 || heads % kv_heads || head_dim > 1024 || n_ctx <= 0 || n_ctx > max_tokens || tokens <= 0) {
        set_error("attention: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (tokens >= 2 && kv_half && head_dim == FHD && prefill_flash_choice() && ((k_cache | v_cache | out) & 15) == 0) {
        // opt-in flash-style multi-token attention (k_attn_flash); no scratch
        const dim3 grid((unsigned)((tokens + FQ - 1) / FQ), (unsigned)heads);
        if (kv8_choice()) k_attn_flash<true><<<grid, 128, 0, ctx->stream>>>(dptr<float>(q), dptr<__half>(k_cache), dptr<__half>(v_cache),
                                                    dptr<int>(positions), dptr<float>(out), tokens, heads, kv_heads,
                                                    max_tokens, 1.0f / sqrtf((float)head_dim));
        else k_attn_flash<false><<<grid, 128, 0, ctx->stream>>>(dptr<float>(q), dptr<__half>(k_cache), dptr<__half>(v_cache),
                                                    dptr<int>(positions), dptr<float>(out), tokens, heads, kv_heads,
                                                    max_tokens, 1.0f / sqrtf((float)head_dim));
        return launch_status("attention flash");
    }
    if (kv_half && kv8_choice() && !(tokens == 1 && head_dim == ATTN_HD && attn_split_choice())) {
        set_error("attention: the int8 KV cache (ATSE_KV8=1) needs ATSE_PREFILL_ATTN=flash for multi-token steps and "
                  "ATSE_DECODE_ATTN=split for single-token steps (head_dim 128)");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (tokens >= kAttnGemmMinTokens)
        return attention_gemm(ctx, q, k_cache, v_cache, positions, out, scratch, tokens, heads, kv_heads, head_dim,
                              max_tokens, n_ctx, kv_half != 0);
    float scale = 1.0f / sqrtf((float)head_dim);
    const int gqa = heads / kv_heads;
    if (tokens == 1 && kv_half && head_dim == ATTN_HD && attn_split_choice() &&
        (gqa == 1 || gqa == 2 || gqa == 4 || gqa == 8) && ((k_cache | v_cache) & 15) == 0) {
        // opt-in split-K decode attention (see k_attn_split); partials in the scratch
        const int nsplit = (n_ctx + ATTN_SPLIT - 1) / ATTN_SPLIT;
        const dim3 gs(nsplit, kv_heads);
        float* part = dptr<float>(scratch);
        const __half* kc = dptr<__half>(k_cache);
        const __half* vc = dptr<__half>(v_cache);
        const int* pp = dptr<int>(positions);
        const float* qp = dptr<float>(q);
        int* cnt = attn_fused_choice() && kv_heads <= 256 ? attn_split_counters(ctx->device, ctx->stream) : nullptr;
        if (cnt) {   // Track 1.1: split + merge (+ q8 activations) in one launch
            const bool q8 = g_attn_q8.c != nullptr;
            const int K = heads * ATTN_HD;
            float* op = dptr<float>(out);
            const float* c8 = q8 ? g_attn_q8.c : nullptr;
            int8_t* xq = q8 ? g_attn_q8.xq : nullptr;
            if (gqa == 8) { if (kv8_choice()) k_attn_split<8, true, true><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale, cnt, op, c8, xq, K); else k_attn_split<8, true><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale, cnt, op, c8, xq, K); }
            else if (gqa == 4) { if (kv8_choice()) k_attn_split<4, true, true><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale, cnt, op, c8, xq, K); else k_attn_split<4, true><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale, cnt, op, c8, xq, K); }
            else if (gqa == 2) { if (kv8_choice()) k_attn_split<2, true, true><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale, cnt, op, c8, xq, K); else k_attn_split<2, true><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale, cnt, op, c8, xq, K); }
            else { if (kv8_choice()) k_attn_split<1, true, true><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale, cnt, op, c8, xq, K); else k_attn_split<1, true><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale, cnt, op, c8, xq, K); }
            if (q8) g_attn_q8.xq = nullptr;   // done: no fallback quantization
            return launch_status("attention split fused");
        }
        if (gqa == 8) { if (kv8_choice()) k_attn_split<8, false, true><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale); else k_attn_split<8><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale); }
        else if (gqa == 4) { if (kv8_choice()) k_attn_split<4, false, true><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale); else k_attn_split<4><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale); }
        else if (gqa == 2) { if (kv8_choice()) k_attn_split<2, false, true><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale); else k_attn_split<2><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale); }
        else { if (kv8_choice()) k_attn_split<1, false, true><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale); else k_attn_split<1><<<gs, 128, 0, ctx->stream>>>(qp, kc, vc, pp, part, kv_heads, max_tokens, nsplit, scale); }
        atse_cuda_status s = launch_status("attention split");
        if (s != ATSE_CUDA_OK) return s;
        if (g_attn_q8.c) {   // Track 1.1: merge + q8 activations of the next linear
            const int K = heads * ATTN_HD;
            k_attn_merge_q8<<<heads, ATTN_HD, 0, ctx->stream>>>(part, pp, dptr<float>(out), nsplit, g_attn_q8.c, g_attn_q8.xq,
                                                                reinterpret_cast<float*>(g_attn_q8.xq + K), K);
            g_attn_q8.xq = nullptr;   // done: the wrapper skips the fallback
            return launch_status("attention merge q8");
        }
        k_attn_merge<<<heads, ATTN_HD, 0, ctx->stream>>>(part, pp, dptr<float>(out), nsplit);
        return launch_status("attention merge");
    }
    dim3 g1((n_ctx + kThreads - 1) / kThreads, tokens * heads);
    if (kv_half)
        k_attn_scores<__half><<<g1, kThreads, head_dim * sizeof(float), ctx->stream>>>(
            dptr<float>(q), dptr<__half>(k_cache), dptr<int>(positions), dptr<float>(scratch), heads, kv_heads, head_dim,
            max_tokens, n_ctx, scale);
    else
        k_attn_scores<float><<<g1, kThreads, head_dim * sizeof(float), ctx->stream>>>(
            dptr<float>(q), dptr<float>(k_cache), dptr<int>(positions), dptr<float>(scratch), heads, kv_heads, head_dim,
            max_tokens, n_ctx, scale);
    atse_cuda_status s = launch_status("attention scores");
    if (s != ATSE_CUDA_OK) return s;
    k_softmax_causal<<<tokens * heads, kThreads, 0, ctx->stream>>>(dptr<float>(scratch), dptr<int>(positions), heads,
                                                                    tokens, n_ctx, 0, 0, nullptr);
    s = launch_status("attention softmax");
    if (s != ATSE_CUDA_OK) return s;
    if (kv_half)
        k_attn_out<__half><<<tokens * heads, head_dim, 0, ctx->stream>>>(
            dptr<float>(scratch), dptr<__half>(v_cache), dptr<int>(positions), dptr<float>(out), heads, kv_heads,
            head_dim, max_tokens, n_ctx);
    else
        k_attn_out<float><<<tokens * heads, head_dim, 0, ctx->stream>>>(
            dptr<float>(scratch), dptr<float>(v_cache), dptr<int>(positions), dptr<float>(out), heads, kv_heads,
            head_dim, max_tokens, n_ctx);
    return launch_status("attention output");
}
atse_cuda_status atse_cuda_attention(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_cache, uint64_t v_cache,
                                     uint64_t positions, uint64_t out, uint64_t scratch, int32_t tokens, int32_t heads,
                                     int32_t kv_heads, int32_t head_dim, int32_t max_tokens, int32_t n_ctx,
                                     int32_t kv_half) {
    // Gen 1 (Track 1.1): with a pending q8-output request, the split path writes the activations itself (and clears
    // xq); any other path gets them from k_q8_from_f32 afterwards (same arithmetic). The request is one-shot.
    const AttnQ8Out req = g_attn_q8;
    atse_cuda_status s = attention_impl(ctx, q, k_cache, v_cache, positions, out, scratch, tokens, heads, kv_heads, head_dim, max_tokens, n_ctx, kv_half);
    if (req.c) {
        if (s == ATSE_CUDA_OK && g_attn_q8.xq) {
            const int K = heads * head_dim;
            k_q8_from_f32<<<(unsigned)((K + 255) / 256), 256, 0, ctx->stream>>>(dptr<float>(out), req.c, req.xq,
                                                                                reinterpret_cast<float*>(req.xq + K), K);
            s = launch_status("attention q8 fallback");
        }
        g_attn_q8 = AttnQ8Out{};
    }
    return s;
}

// Gen 1 (2026-11-27, optional symbol, Track 1.1): request that the next atse_cuda_attention launch (one token) also
// writes the int8 activations of the linear that reads its output (aux: that linear's NRA aux, n rows; qbuf: k + k/8
// bytes, k = heads * head_dim). aux == 0 cancels. Bit-identical to attention + nra_mmq_quant (m = 1).
atse_cuda_status atse_cuda_attention_set_q8out(uint64_t aux, int32_t n, uint64_t qbuf) {
    if (!aux) { g_attn_q8 = AttnQ8Out{}; return ATSE_CUDA_OK; }
    if (n <= 0 || !qbuf) { set_error("attention_set_q8out: n > 0 and qbuf required"); return ATSE_CUDA_ERR_INVALID_ARG; }
    g_attn_q8.c = dptr<float>(aux) + n;
    g_attn_q8.xq = dptr<int8_t>(qbuf);
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_silu_mul(atse_cuda_ctx* ctx, uint64_t gate, uint64_t up, uint64_t out, uint64_t n,
                                    int32_t out_bf16) {
    ATSE_ENTER(ctx);
    if (out_bf16)
        k_silu_mul<true><<<blocks_for(n), kThreads, 0, ctx->stream>>>(dptr<float>(gate), dptr<float>(up), dptr<void>(out), n);
    else
        k_silu_mul<false><<<blocks_for(n), kThreads, 0, ctx->stream>>>(dptr<float>(gate), dptr<float>(up), dptr<void>(out), n);
    return launch_status("silu_mul");
}

// Gen 1 (2026-11-27, optional symbols, Track 1.1): see k_add_norm_q8 / k_silu_q8.
// add_norm_q8: o == 0 skips the add. aux[p] / n[p]: the linear's NRA aux (r[n], c[k], ...) and row count; qbuf holds
// nparts * (k + k/8) bytes. Requires k % 128 == 0, k <= 16,384, 16-byte aligned x / o / w / xn / qbuf / every c.
atse_cuda_status atse_cuda_add_norm_q8(atse_cuda_ctx* ctx, uint64_t x, uint64_t o, uint64_t w, uint64_t xn, float eps,
                                       int32_t k, uint64_t qbuf, int32_t nparts, const uint64_t* aux, const int32_t* n) {
    ATSE_ENTER(ctx);
    if (k <= 0 || k % 128 || k > 16384 || nparts < 1 || nparts > 3 || ((x | o | w | xn | qbuf) & 15)) {
        set_error("add_norm_q8: k % 128 == 0, k <= 16384, 1..3 parts, 16-byte aligned buffers");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    AnqParts P{};
    P.n = nparts;
    const size_t stride = (size_t)k + k / 8;
    for (int p = 0; p < nparts; ++p) {
        P.c[p] = dptr<float>(aux[p]) + n[p];
        P.xq[p] = dptr<int8_t>(qbuf) + p * stride;
        if (reinterpret_cast<uintptr_t>(P.c[p]) & 15) { set_error("add_norm_q8: column scales not 16-byte aligned"); return ATSE_CUDA_ERR_INVALID_ARG; }
    }
    k_add_norm_q8<<<(unsigned)nparts, 1024, 0, ctx->stream>>>(dptr<float>(x), o ? dptr<float>(o) : nullptr, dptr<float>(w),
                                                               dptr<float>(xn), k, eps, P);
    return launch_status("add_norm_q8");
}

// silu_q8: qbuf (k + k/8 bytes) <- int8 activations of silu(g) * up for the linear with aux / n rows (k % 32 == 0).
atse_cuda_status atse_cuda_silu_q8(atse_cuda_ctx* ctx, uint64_t g, uint64_t up, uint64_t aux, int32_t n, int32_t k,
                                   uint64_t qbuf) {
    ATSE_ENTER(ctx);
    if (k <= 0 || k % 32 || n <= 0) { set_error("silu_q8: k % 32 == 0 required"); return ATSE_CUDA_ERR_INVALID_ARG; }
    int8_t* xq = dptr<int8_t>(qbuf);
    k_silu_q8<<<(unsigned)((k + 255) / 256), 256, 0, ctx->stream>>>(dptr<float>(g), dptr<float>(up), dptr<float>(aux) + n,
                                                                    xq, reinterpret_cast<float*>(xq + k), k);
    return launch_status("silu_q8");
}

atse_cuda_status atse_cuda_add(atse_cuda_ctx* ctx, uint64_t x, uint64_t y, uint64_t n) {
    ATSE_ENTER(ctx);
    k_add<<<blocks_for(n), kThreads, 0, ctx->stream>>>(dptr<float>(x), dptr<float>(y), n);
    return launch_status("add");
}

atse_cuda_status atse_cuda_embedding(atse_cuda_ctx* ctx, uint64_t table, uint64_t ids, uint64_t out, int32_t tokens,
                                     int32_t hidden, int32_t vocab) {
    ATSE_ENTER(ctx);
    if (tokens <= 0) { set_error("embedding: no tokens"); return ATSE_CUDA_ERR_INVALID_ARG; }
    k_embedding<<<tokens, kThreads, 0, ctx->stream>>>(dptr<__nv_bfloat16>(table), dptr<int>(ids), dptr<float>(out), hidden,
                                                       vocab);
    return launch_status("embedding");
}

atse_cuda_status atse_cuda_argmax(atse_cuda_ctx* ctx, uint64_t x, uint64_t out, int32_t rows, int32_t cols) {
    ATSE_ENTER(ctx);
    if (rows == 1 && small_decode_choice() && (x & 15) == 0)
        k_argmax_1x<<<1, 1024, 0, ctx->stream>>>(dptr<float>(x), dptr<int>(out), cols);
    else
        k_argmax<<<rows, kThreads, 0, ctx->stream>>>(dptr<float>(x), dptr<int>(out), cols);
    return launch_status("argmax");
}

atse_cuda_status atse_cuda_draft_pick(atse_cuda_ctx* ctx, uint64_t x, uint64_t out, int32_t rows, int32_t cols) {
    ATSE_ENTER(ctx);
    if (rows <= 0 || cols <= 0) { set_error("draft_pick: empty"); return ATSE_CUDA_ERR_INVALID_ARG; }
    k_draft_pick<<<rows, 1024, 0, ctx->stream>>>(dptr<float>(x), dptr<int>(out), cols);
    return launch_status("draft_pick");
}

atse_cuda_status atse_cuda_topk_update(atse_cuda_ctx* ctx, uint64_t x, int32_t rows, int32_t cols, int32_t col0,
                                       int32_t k, uint64_t vals, uint64_t ids) {
    ATSE_ENTER(ctx);
    if (rows <= 0 || cols <= 0 || col0 < 0 || k < 1 || k > ATSE_TOPK_MAX) {
        set_error("topk_update: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_topk_update<<<rows, ATSE_TOPK_LANES, ATSE_TOPK_LANES * k * 8, ctx->stream>>>(dptr<float>(x), cols, col0, k, dptr<float>(vals), dptr<int>(ids));
    return launch_status("topk_update");
}

atse_cuda_status atse_cuda_lse_update(atse_cuda_ctx* ctx, uint64_t x, int32_t rows, int32_t cols, int32_t col0,
                                      uint64_t targets, uint64_t state) {
    ATSE_ENTER(ctx);
    if (rows <= 0 || cols <= 0 || col0 < 0) { set_error("lse_update: bad shape"); return ATSE_CUDA_ERR_INVALID_ARG; }
    k_lse_update<<<rows, kThreads, 0, ctx->stream>>>(dptr<float>(x), cols, col0, dptr<int>(targets), dptr<float>(state));
    return launch_status("lse_update");
}

}  // extern "C"

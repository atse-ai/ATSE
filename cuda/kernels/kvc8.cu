// 8-bit KV cache with per-channel K (2026-11-29, Track 1.3 retry; optional symbols atse_cuda_kvc8_*; engine switch
// ATSE_KVC8=1). Own translation unit: ops.cu compiles unchanged.
//
// The scheme is the emulated arm kc8 of data_1129 (ATSE_KV_FQ "k=chan:8:128,v=8,asym=1"):
//   K: per channel over groups of 128 positions (KIVI), 8-bit asymmetric: lo = min, s = (max - min) / 255, code =
//      clamp(rint((x - lo) / s), 0, 255), x' = lo + code * s. A group is quantized when its last position is stored;
//      until then its rows stay f16 in a 128-row ring (the open group).
//   V: per row (head and position), 8-bit asymmetric with the same formulas over the row's 128 values.
//   Inputs are rounded to f16 first (as the f16 cache the emulator quantized).
// Layout of the K buffer of a layer (G = ceil(max_tokens / 128)):
//   uint8 codes [kv_heads][max_tokens][128], f32 lo [kv_heads][G][128], f32 s [kv_heads][G][128],
//   f16 ring [kv_heads][128][128] (row p % 128).
// V buffer: uint8 codes [kv_heads][max_tokens][128], f32 lo [kv_heads][max_tokens], f32 s [kv_heads][max_tokens].
// Both buffers are allocated with atse_cuda_kvc8_bytes (the K size, the larger).
// Positions of one store must be consecutive (pos[t] = pos[0] + t), as the engine's steps are.
//
// VRAM plan step 2 (2026-11-30, opt-in: atse_cuda_kvc8_v_bits(4), set by the engine with ATSE_KVC8_V=4): 4-bit V.
// V buffer: uint8 codes [kv_heads][max_tokens][64] (two 4-bit codes per byte: dim 2j in the low nibble, 2j + 1 in the
// high one), then f16 (lo, s) pairs [kv_heads][max_tokens][4] (one per 32-dim group = one warp of the store block).
// Per group: lo16 = f16(min), s16 = f16((max - lo16) / 15), code = clamp(rint((x - lo16) / s16), 0, 15),
// x' = lo16 + code * s16 (f32 math on the f16 parameters, the same expression in every kernel). 80 bytes per row
// instead of 136 (8-bit codes + f32 lo / s). K is unchanged. The 8-bit V kernels are the same instantiations as before.
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>

#include "../src/context.hpp"
#include "kvc8_layout.cuh"

using atse::cuda::dptr;
using atse::cuda::launch_status;
using atse::cuda::set_error;

// 4 or 8: the V format of the following kvc8 launches (atse_cuda_kvc8_v_bits). Process-wide, host side; launches
// captured into a graph keep the format they were captured with.
int atse_kvc8_vbits = 8;

namespace {

using kvc8::GT;
using kvc8::HD;
using kvc8::KLayout;
using kvc8::groups_of;
using kvc8::k_layout;
constexpr int SPLIT = 128;
#define kNegInf __int_as_float(0xff800000)

__device__ __forceinline__ float h16(float x) { return __half2float(__float2half(x)); }

__device__ __forceinline__ uint8_t q8(float x, float lo, float s) {
    if (!(s > 0.f)) return 0;
    return (uint8_t)fminf(fmaxf(rintf((x - lo) / s), 0.f), 255.f);
}

// ---- 4-bit V (V4) helpers. Row = h * max_tokens + p; thread d = dim d; a 32-dim group is one warp.
__device__ __forceinline__ uint8_t* v4_codes(void* vbuf) { return reinterpret_cast<uint8_t*>(vbuf); }
__device__ __forceinline__ __half2* v4_par(void* vbuf, int kv_heads, int max_tokens) {
    return reinterpret_cast<__half2*>(reinterpret_cast<uint8_t*>(vbuf) + (uint64_t)kv_heads * max_tokens * (HD / 2));
}
__device__ __forceinline__ const __half2* v4_par(const void* vbuf, int kv_heads, int max_tokens) {
    return reinterpret_cast<const __half2*>(reinterpret_cast<const uint8_t*>(vbuf) + (uint64_t)kv_heads * max_tokens * (HD / 2));
}
// all 32 lanes of the warp call it (x = this thread's value, already f16-rounded)
__device__ __forceinline__ void v4_store_row(void* vbuf, int kv_heads, int max_tokens, uint64_t row, int d, float x) {
    float lo = x, hi = x;
    for (int o = 16; o > 0; o >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffff, lo, o));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffff, hi, o));
    }
    const __half lo16 = __float2half(lo);
    const float lof = __half2float(lo16);
    const __half s16 = __float2half((hi - lof) / 15.f);
    const float sf = __half2float(s16);
    const uint32_t c = sf > 0.f ? (uint32_t)fminf(fmaxf(rintf((x - lof) / sf), 0.f), 15.f) : 0u;
    const uint32_t cn = __shfl_xor_sync(0xffffffff, c, 1);
    if ((d & 1) == 0) v4_codes(vbuf)[row * (HD / 2) + d / 2] = (uint8_t)(c | (cn << 4));
    if ((d & 31) == 0) v4_par(vbuf, kv_heads, max_tokens)[row * (HD / 32) + d / 32] = __halves2half2(lo16, s16);
}
__device__ __forceinline__ float v4_deq(const void* vbuf, int kv_heads, int max_tokens, uint64_t row, int d) {
    const __half2 ps = v4_par(vbuf, kv_heads, max_tokens)[row * (HD / 32) + d / 32];
    const uint8_t b = reinterpret_cast<const uint8_t*>(vbuf)[row * (HD / 2) + d / 2];
    const uint32_t c = (d & 1) ? (uint32_t)(b >> 4) : (uint32_t)(b & 15u);
    return __low2float(ps) + (float)c * __high2float(ps);
}
// dims 4 lane .. 4 lane + 3 of a row (the attention V loops): group lane / 8, codes bytes 2 lane, 2 lane + 1
__device__ __forceinline__ void v4_deq4(const void* vbuf, int kv_heads, int max_tokens, uint64_t row, int lane,
                                        float& a0, float& a1, float& a2, float& a3) {
    const __half2 ps = __ldg(v4_par(vbuf, kv_heads, max_tokens) + row * (HD / 32) + (lane >> 3));
    const uint32_t b = __ldg(reinterpret_cast<const unsigned short*>(reinterpret_cast<const uint8_t*>(vbuf) + row * (HD / 2) + 2 * lane));
    const float lo = __low2float(ps), s = __high2float(ps);
    a0 = lo + (float)(b & 15u) * s;
    a1 = lo + (float)((b >> 4) & 15u) * s;
    a2 = lo + (float)((b >> 8) & 15u) * s;
    a3 = lo + (float)((b >> 12) & 15u) * s;
}

__device__ __forceinline__ float block_minmax(float v, bool is_max) {
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        const float u = __shfl_xor_sync(0xffffffff, v, o);
        v = is_max ? fmaxf(v, u) : fminf(v, u);
    }
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    v = sh[0];
    for (int i = 1; i < nw; ++i) v = is_max ? fmaxf(v, sh[i]) : fminf(v, sh[i]);
    __syncthreads();
    return v;
}

// 1) Groups closed by this store: block = one channel of one (token, head) whose position ends a group. Rows stored
//    by earlier steps come from the ring, rows of this step from the f32 input. Runs before k_kvc8_store (which may
//    reuse ring rows of a group closed here). grid: tokens * kv_heads, block: 128.
__global__ void k_kvc8_close(const float* __restrict__ k, void* kbuf, const int* __restrict__ pos, int kv_heads,
                             int max_tokens) {
    const int t = blockIdx.x / kv_heads, h = blockIdx.x % kv_heads, d = threadIdx.x;
    const int p = pos[t];
    if ((p + 1) % GT) return;   // block-uniform
    const KLayout L = k_layout(kbuf, kv_heads, max_tokens);
    const int p0 = pos[0], start = p + 1 - GT;
    auto val = [&](int pp) -> float {
        return pp >= p0 ? h16(k[((uint64_t)(pp - p0) * kv_heads + h) * HD + d])
                        : __half2float(L.ring[((uint64_t)h * GT + pp % GT) * HD + d]);
    };
    float lo = val(start), hi = lo;
    for (int i = 1; i < GT; ++i) {
        const float x = val(start + i);
        lo = fminf(lo, x);
        hi = fmaxf(hi, x);
    }
    const float s = (hi - lo) / 255.f;
    const uint64_t gi = (uint64_t)h * groups_of(max_tokens) + p / GT;
    L.lo[gi * HD + d] = lo;
    L.s[gi * HD + d] = s;
    for (int i = 0; i < GT; ++i) L.codes[((uint64_t)h * max_tokens + start + i) * HD + d] = q8(val(start + i), lo, s);
}

// 2) V rows (all tokens) and the K rows of the group still open after this step (into the ring).
//    grid: tokens * kv_heads, block: 128.
template <bool V4>
__global__ void k_kvc8_store(const float* __restrict__ k, const float* __restrict__ v, void* kbuf, void* vbuf,
                             const int* __restrict__ pos, int tokens, int kv_heads, int max_tokens) {
    const int t = blockIdx.x / kv_heads, h = blockIdx.x % kv_heads, d = threadIdx.x;
    const int p = pos[t];
    const uint64_t src = ((uint64_t)t * kv_heads + h) * HD + d;
    const int open0 = (pos[tokens - 1] + 1) / GT * GT;   // first position of the group open after this step
    if (p >= open0) {
        const KLayout L = k_layout(kbuf, kv_heads, max_tokens);
        L.ring[((uint64_t)h * GT + p % GT) * HD + d] = __float2half(k[src]);
    }
    if constexpr (V4) {
        v4_store_row(vbuf, kv_heads, max_tokens, (uint64_t)h * max_tokens + p, d, h16(v[src]));
        return;
    }
    uint8_t* vc = reinterpret_cast<uint8_t*>(vbuf);
    float* vlo = reinterpret_cast<float*>(vc + (uint64_t)kv_heads * max_tokens * HD);
    float* vs = vlo + (uint64_t)kv_heads * max_tokens;
    const float x = h16(v[src]);
    const float lo = block_minmax(x, false), hi = block_minmax(x, true);
    const float s = (hi - lo) / 255.f;
    const uint64_t row = (uint64_t)h * max_tokens + p;
    vc[row * HD + d] = q8(x, lo, s);
    if (d == 0) { vlo[row] = lo; vs[row] = s; }
}

// ops.cu's warp_sum / block_sum, same order (the fused kernel below repeats k_qk_norm_rope_kv's arithmetic).
__device__ __forceinline__ float warp_sum_(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ inline float block_sum_(float v) {
    __shared__ float s[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum_(v);
    if (lane == 0) s[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) / 32;
    v = (threadIdx.x < nw) ? s[threadIdx.x] : 0.f;
    if (wid == 0) v = warp_sum_(v);
    if (threadIdx.x == 0) s[0] = v;
    __syncthreads();
    float r = s[0];
    __syncthreads();
    return r;
}

// 2b) Single-token steps (with ATSE_DECODE_QKR=1): k_qk_norm_rope_kv's q / k per-head RMSNorm + RoPE (q and k written
//     back, same arithmetic), k_kvc8_store's V row and ring row, and (when the position ends a group) k_kvc8_close, all
//     in one launch. grid: heads + kv_heads, block: 128.
template <bool SC, bool V4>
__global__ void k_kvc8_qkr(float* q, float* k, const float* v, const float* qw, const float* kw, void* kbuf, void* vbuf,
                           const int* pos, int heads, int kv_heads, int max_tokens, float eps, float theta,
                           const float* tab, float ms) {
    __shared__ float sv[HD];
    const int hh = blockIdx.x, d = threadIdx.x, half = HD / 2;
    const bool isq = hh < heads;
    const int h = isq ? hh : hh - heads;
    float* row = isq ? q + (uint64_t)h * HD : k + (uint64_t)h * HD;
    const float* w = isq ? qw : kw;
    const float x = row[d];
    const float inv = rsqrtf(block_sum_(x * x) / HD + eps);
    sv[d] = x * inv * w[d];
    __syncthreads();
    float outv = 0.f, partner = 0.f;
    if (d < half) {
        float c, s;
        if constexpr (SC) {
            float ang = (float)pos[0] * tab[d];
            c = cosf(ang) * ms;
            s = sinf(ang) * ms;
        } else {
            float inv_freq = 1.0f / powf(theta, (2.0f * d) / HD);
            float ang = (float)pos[0] * inv_freq;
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
    if (isq) return;   // block-uniform
    const int p = pos[0];
    if (p >= (p + 1) / GT * GT) {   // p stays in the open group
        const KLayout L = k_layout(kbuf, kv_heads, max_tokens);
        L.ring[((uint64_t)h * GT + p % GT) * HD + d] = __float2half(outv);
    }
    const float xv = h16(v[(uint64_t)h * HD + d]);
    const uint64_t r = (uint64_t)h * max_tokens + p;
    if constexpr (V4) {
        v4_store_row(vbuf, kv_heads, max_tokens, r, d, xv);
    } else {
        uint8_t* vc = reinterpret_cast<uint8_t*>(vbuf);
        float* vlo = reinterpret_cast<float*>(vc + (uint64_t)kv_heads * max_tokens * HD);
        float* vs = vlo + (uint64_t)kv_heads * max_tokens;
        const float lo = block_minmax(xv, false), hi = block_minmax(xv, true);
        const float s = (hi - lo) / 255.f;
        vc[r * HD + d] = q8(xv, lo, s);
        if (d == 0) { vlo[r] = lo; vs[r] = s; }
    }
    // 2026-11-29 pm: k_kvc8_close for this head in the same launch (p ends a group: rows p - 127 .. p - 1 from the
    // ring, row p from outv; thread d = channel d; same arithmetic and order as k_kvc8_close)
    if ((p + 1) % GT == 0) {   // block-uniform
        const KLayout L = k_layout(kbuf, kv_heads, max_tokens);
        const int start = p + 1 - GT;
        auto val = [&](int pp) -> float {
            return pp == p ? h16(outv) : __half2float(L.ring[((uint64_t)h * GT + pp % GT) * HD + d]);
        };
        float klo = val(start), khi = klo;
        for (int i = 1; i < GT; ++i) {
            const float x = val(start + i);
            klo = fminf(klo, x);
            khi = fmaxf(khi, x);
        }
        const float ks = (khi - klo) / 255.f;
        const uint64_t gi = (uint64_t)h * groups_of(max_tokens) + p / GT;
        L.lo[gi * HD + d] = klo;
        L.s[gi * HD + d] = ks;
        for (int i = 0; i < GT; ++i) L.codes[((uint64_t)h * max_tokens + start + i) * HD + d] = q8(val(start + i), klo, ks);
    }
}

__device__ __forceinline__ float kdeq(const KLayout& L, int h, int max_tokens, int pp, int d) {
    const uint64_t gi = ((uint64_t)h * groups_of(max_tokens) + pp / GT) * HD + d;
    return L.lo[gi] + (float)L.codes[((uint64_t)h * max_tokens + pp) * HD + d] * L.s[gi];
}

// 3) Re-open group g (after a truncation into it): its dequantized rows back into the ring. grid: kv_heads, block 128.
__global__ void k_kvc8_reopen(void* kbuf, int kv_heads, int max_tokens, int g) {
    const int h = blockIdx.x, d = threadIdx.x;
    const KLayout L = k_layout(kbuf, kv_heads, max_tokens);
    for (int i = 0; i < GT; ++i)
        L.ring[((uint64_t)h * GT + i) * HD + d] = __float2half(kdeq(L, h, max_tokens, g * GT + i, d));
}

// 4) Dequantize positions 0 .. n_ctx - 1 into f16 caches [kv_heads][out_tokens][128] (for the prefill attention).
//    grid: (n_ctx, kv_heads), block: 128.
template <bool V4>
__global__ void k_kvc8_dequant(const void* kbuf, const void* vbuf, __half* __restrict__ ko, __half* __restrict__ vo,
                               int kv_heads, int max_tokens, int out_tokens, int n_ctx) {
    const int pp = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const KLayout L = k_layout(const_cast<void*>(kbuf), kv_heads, max_tokens);
    const int closed = n_ctx / GT * GT;
    const float kx = pp < closed ? kdeq(L, h, max_tokens, pp, d) : __half2float(L.ring[((uint64_t)h * GT + pp % GT) * HD + d]);
    const uint64_t row = (uint64_t)h * max_tokens + pp;
    float vx;
    if constexpr (V4) {
        vx = v4_deq(vbuf, kv_heads, max_tokens, row, d);
    } else {
        const uint8_t* vc = reinterpret_cast<const uint8_t*>(vbuf);
        const float* vlo = reinterpret_cast<const float*>(vc + (uint64_t)kv_heads * max_tokens * HD);
        const float* vs = vlo + (uint64_t)kv_heads * max_tokens;
        vx = vlo[row] + (float)vc[row * HD + d] * vs[row];
    }
    const uint64_t o = ((uint64_t)h * out_tokens + pp) * HD + d;
    ko[o] = __float2half(kx);
    vo[o] = __float2half(vx);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// 5) Single-token attention on the packed cache (as ops.cu k_attn_split<G>: grid (splits of 128 positions, kv heads),
//    4 warps, lane = one position; split s = K group s). Closed groups: score = sum_d (q_d s_d) code_d + sum_d q_d lo_d
//    (the scales fold into q per split); the open group reads the ring. V: lo + code * s per row. Partials as
//    k_attn_split (max, sum, acc[128]) per (query head, split); merged by k_kvc8_merge.
template <int G, bool V4>
__global__ void __launch_bounds__(128) k_kvc8_attn_split(const float* __restrict__ q, const void* kbuf,
                                                        const void* vbuf, const int* __restrict__ pos,
                                                        float* __restrict__ part, int kv_heads, int max_tokens,
                                                        int nsplit, float scale) {
    const int split = blockIdx.x, kvh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int p = pos[0];
    const int base = split * SPLIT;
    if (base > p) return;
    __shared__ float qs[G][HD];
    __shared__ float qb[G][4];
    __shared__ float wm[4][G], wl[4][G];
    __shared__ float wacc[4][G][HD];
    const KLayout L = k_layout(const_cast<void*>(kbuf), kv_heads, max_tokens);
    const bool closed = base + SPLIT <= p + 1;   // block-uniform
    {
        const int d = threadIdx.x;
        const uint64_t gi = ((uint64_t)kvh * groups_of(max_tokens) + split) * HD + d;
        const float lo = closed ? L.lo[gi] : 0.f, sc = closed ? L.s[gi] : 1.f;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float x = q[(size_t)(kvh * G + g) * HD + d] * scale;
            qs[g][d] = x * sc;
            const float b = warp_sum(x * lo);
            if (lane == 0) qb[g][warp] = b;
        }
    }
    __syncthreads();
    const int w0 = base + warp * 32;
    const int nv = max(0, min(32, p + 1 - w0));
    float s[G];
#pragma unroll
    for (int g = 0; g < G; ++g) s[g] = closed ? qb[g][0] + qb[g][1] + qb[g][2] + qb[g][3] : 0.f;
    if (lane < nv) {
        if (closed) {
            const uint4* kr = reinterpret_cast<const uint4*>(L.codes + ((size_t)kvh * max_tokens + w0 + lane) * HD);
#pragma unroll 2
            for (int d16 = 0; d16 < HD / 16; ++d16) {
                const uint4 raw = __ldg(kr + d16);
                const uint8_t* c = reinterpret_cast<const uint8_t*>(&raw);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    float a = 0.f;
#pragma unroll
                    for (int e = 0; e < 16; ++e) a += qs[g][d16 * 16 + e] * (float)c[e];
                    s[g] += a;
                }
            }
        } else {
            const uint4* kr = reinterpret_cast<const uint4*>(L.ring + ((size_t)kvh * GT + (w0 + lane) % GT) * HD);
#pragma unroll 4
            for (int d8 = 0; d8 < HD / 8; ++d8) {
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
    const uint8_t* vc = reinterpret_cast<const uint8_t*>(vbuf);
    const float* vlo = reinterpret_cast<const float*>(vc + (uint64_t)kv_heads * max_tokens * HD);
    const float* vsc = vlo + (uint64_t)kv_heads * max_tokens;
    for (int jj = 0; jj < nv; ++jj) {
        const uint64_t row = (uint64_t)kvh * max_tokens + w0 + jj;
        float a0, a1, a2, a3;
        if constexpr (V4) {
            v4_deq4(vbuf, kv_heads, max_tokens, row, lane, a0, a1, a2, a3);
        } else {
            const float lo = __ldg(vlo + row), sc = __ldg(vsc + row);
            const uchar4 c = __ldg(reinterpret_cast<const uchar4*>(vc + row * HD + 4 * lane));
            a0 = lo + (float)c.x * sc; a1 = lo + (float)c.y * sc; a2 = lo + (float)c.z * sc; a3 = lo + (float)c.w * sc;
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float pj = __shfl_sync(0xffffffff, pr[g], jj);
            acc[g][0] += pj * a0; acc[g][1] += pj * a1; acc[g][2] += pj * a2; acc[g][3] += pj * a3;
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 4; ++e) wacc[warp][g][4 * lane + e] = acc[g][e];
    __syncthreads();
    const int d = threadIdx.x;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float M = kNegInf;
        for (int w = 0; w < 4; ++w) M = fmaxf(M, wm[w][g]);
        float Lsum = 0.f, A = 0.f;
        for (int w = 0; w < 4; ++w) {
            if (wm[w][g] == kNegInf) continue;
            const float f = __expf(wm[w][g] - M);
            Lsum += wl[w][g] * f;
            A += wacc[w][g][d] * f;
        }
        float* o = part + ((size_t)(kvh * G + g) * nsplit + split) * (2 + HD);
        if (d == 0) { o[0] = M; o[1] = Lsum; }
        o[2 + d] = A;
    }
}

// 5b) Single-token attention, v2 (2026-11-29 pm; default; ATSE_KVC8_ATTN=1 = the v1 kernel above). Block = 4 warps;
//     warp = PPW consecutive positions inside one K group (its scales fold into the warp's own copy of q). K pass:
//     4 lanes per position, 32 dims each (a warp reads 8 consecutive rows = 1 KB per step, coalesced), dot products
//     reduced over the 4 lanes; scores to shared memory. Softmax per warp, V pass (lane = 4 dims, probabilities from
//     shared memory), the 4 warps merged in shared memory; one partial per (query head, block).
//     PPW is chosen on the device from the position (kvc8_span): 32 below `coarse` positions (kvc8_coarse) (128 per block: as
//     many blocks as v1), 128 from there on (512 per block: 4x fewer partials). The grid is sized for the fine split
//     (fixed by the n_ctx bound: graph friendly); blocks past the position return at once. Bench (8B shape, 5070 Ti,
//     us per layer, v1 -> v2): 1K in a 32K bound 20.4 -> 17.7, 4K 21.0 -> 20.6, 16K 42.1 -> 35.9, 32K 137 -> 108,
//     64K 262 -> 198.
__device__ __forceinline__ int kvc8_span(int p, int coarse) { return p + 1 >= coarse ? 4 * GT : 128; }

// positions from which the coarse shape is used: ATSE_KVC8_COARSE (A/B; default below)
int kvc8_coarse() {
    static const int v = [] { const char* s = getenv("ATSE_KVC8_COARSE"); return s ? atoi(s) : 20480; }();
    return v;
}

template <int G, int PPW, bool V4>
__device__ __forceinline__ void kvc8_attn_body(const float* __restrict__ q, const KLayout& L, const void* vbuf,
                                               float* __restrict__ part, int kv_heads, int max_tokens, int nstride,
                                               float scale, int p, int blk, int kvh, float (*qf)[G][4][36],
                                               float (*sc)[G][GT], float (*wm)[G], float (*wl)[G]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = blk * 4 * PPW;
    const int g0 = base + warp * PPW;                  // first position of this warp (inside one K group)
    const int nv = max(0, min(PPW, p + 1 - g0));
    const bool closed = g0 - g0 % GT + GT <= p + 1;   // the warp's K group is closed (warp-uniform)
    float bias[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float b = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dd = lane + 32 * i;
            const float x = q[(size_t)(kvh * G + g) * HD + dd] * scale;
            float lo = 0.f, s = 1.f;
            if (closed) {
                const uint64_t gi = ((uint64_t)kvh * groups_of(max_tokens) + g0 / GT) * HD + dd;
                lo = L.lo[gi];
                s = L.s[gi];
            }
            qf[warp][g][i][lane] = x * s;
            b += x * lo;
        }
        bias[g] = warp_sum(b);
    }
    __syncwarp();
    const int sub = lane >> 2, qtr = lane & 3;
#pragma unroll 2
    for (int st = 0; st < PPW / 8; ++st) {
        const int pi = st * 8 + sub;
        float a[G];
#pragma unroll
        for (int g = 0; g < G; ++g) a[g] = 0.f;
        if (pi < nv) {
            float kf[32];
            if (closed) {
                const uint4* kr = reinterpret_cast<const uint4*>(L.codes + ((size_t)kvh * max_tokens + g0 + pi) * HD + qtr * 32);
                const uint4 r0 = __ldg(kr), r1 = __ldg(kr + 1);
                const uint32_t w[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
                for (int e = 0; e < 32; ++e) kf[e] = (float)((w[e >> 2] >> (8 * (e & 3))) & 0xffu);
            } else {
                const uint4* kr = reinterpret_cast<const uint4*>(L.ring + ((size_t)kvh * GT + (g0 + pi) % GT) * HD + qtr * 32);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 raw = __ldg(kr + j);
                    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 f = __half22float2(h2[e]);
                        kf[8 * j + 2 * e] = f.x;
                        kf[8 * j + 2 * e + 1] = f.y;
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float4* qv = reinterpret_cast<const float4*>(&qf[warp][g][qtr][0]);
#pragma unroll
                for (int e4 = 0; e4 < 8; ++e4) {
                    const float4 qq = qv[e4];
                    a[g] += qq.x * kf[4 * e4] + qq.y * kf[4 * e4 + 1] + qq.z * kf[4 * e4 + 2] + qq.w * kf[4 * e4 + 3];
                }
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            a[g] += __shfl_xor_sync(0xffffffff, a[g], 1);
            a[g] += __shfl_xor_sync(0xffffffff, a[g], 2);
            if (qtr == 0) sc[warp][g][pi] = pi < nv ? a[g] + (closed ? bias[g] : 0.f) : kNegInf;
        }
    }
    __syncwarp();
    // softmax over the warp's PPW positions (lane: positions lane + 32 i)
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float m = kNegInf;
#pragma unroll
        for (int i = 0; i < PPW / 32; ++i) m = fmaxf(m, sc[warp][g][lane + 32 * i]);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        float l = 0.f;
#pragma unroll
        for (int i = 0; i < PPW / 32; ++i) {
            const int j = lane + 32 * i;
            const float e = j < nv ? __expf(sc[warp][g][j] - m) : 0.f;
            sc[warp][g][j] = e;
            l += e;
        }
        l = warp_sum(l);
        if (lane == 0) { wm[warp][g] = nv > 0 ? m : kNegInf; wl[warp][g] = l; }
    }
    __syncwarp();
    // V: lane owns dims 4 lane .. 4 lane + 3
    float acc[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.f;
    const uint8_t* vc = reinterpret_cast<const uint8_t*>(vbuf);
    const float* vlo = reinterpret_cast<const float*>(vc + (uint64_t)kv_heads * max_tokens * HD);
    const float* vsc = vlo + (uint64_t)kv_heads * max_tokens;
    const uint64_t row0 = (uint64_t)kvh * max_tokens + g0;
#pragma unroll 4
    for (int jj = 0; jj < nv; ++jj) {
        float a0, a1, a2, a3;
        if constexpr (V4) {
            v4_deq4(vbuf, kv_heads, max_tokens, row0 + jj, lane, a0, a1, a2, a3);
        } else {
            const float lo = __ldg(vlo + row0 + jj), s = __ldg(vsc + row0 + jj);
            const uchar4 c = __ldg(reinterpret_cast<const uchar4*>(vc + (row0 + jj) * HD + 4 * lane));
            a0 = lo + (float)c.x * s; a1 = lo + (float)c.y * s; a2 = lo + (float)c.z * s; a3 = lo + (float)c.w * s;
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float pj = sc[warp][g][jj];
            acc[g][0] += pj * a0; acc[g][1] += pj * a1; acc[g][2] += pj * a2; acc[g][3] += pj * a3;
        }
    }
    __syncthreads();   // all warps are done with their probabilities: sc becomes the accumulators [warp][g][dim]
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 4; ++e) sc[warp][g][4 * lane + e] = acc[g][e];
    __syncthreads();
    const int d = threadIdx.x;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float M = kNegInf;
        for (int w = 0; w < 4; ++w) M = fmaxf(M, wm[w][g]);
        float Lsum = 0.f, A = 0.f;
        for (int w = 0; w < 4; ++w) {
            if (wm[w][g] == kNegInf) continue;
            const float f = __expf(wm[w][g] - M);
            Lsum += wl[w][g] * f;
            A += sc[w][g][d] * f;
        }
        float* o = part + ((size_t)(kvh * G + g) * nstride + blk) * (2 + HD);
        if (d == 0) { o[0] = M; o[1] = Lsum; }
        o[2 + d] = A;
    }
}

// grid: (ceil(n_ctx / 128), kv_heads), block 128.
template <int G, bool V4>
__global__ void __launch_bounds__(128) k_kvc8_attn_v2(const float* __restrict__ q, const void* kbuf, const void* vbuf,
                                                     const int* __restrict__ pos, float* __restrict__ part,
                                                     int kv_heads, int max_tokens, float scale, int coarse) {
    const int blk = blockIdx.x, kvh = blockIdx.y, p = pos[0];
    const int span = kvc8_span(p, coarse);
    if (blk * span > p) return;   // block-uniform
    __shared__ __align__(16) float qf[4][G][4][36];   // folded q per warp: [quarter][32 dims + pad]
    __shared__ float sc[4][G][GT];                     // scores -> probabilities -> (after V) the warps' accumulators
    __shared__ float wm[4][G], wl[4][G];
    const KLayout L = k_layout(const_cast<void*>(kbuf), kv_heads, max_tokens);
    if (span == 4 * GT)
        kvc8_attn_body<G, 128, V4>(q, L, vbuf, part, kv_heads, max_tokens, gridDim.x, scale, p, blk, kvh, qf, sc, wm, wl);
    else
        kvc8_attn_body<G, 32, V4>(q, L, vbuf, part, kv_heads, max_tokens, gridDim.x, scale, p, blk, kvh, qf, sc, wm, wl);
}

__global__ void __launch_bounds__(128) k_kvc8_merge_v2(const float* __restrict__ part, const int* __restrict__ pos,
                                                      float* __restrict__ out, int nstride, int coarse) {
    const int h = blockIdx.x, d = threadIdx.x;
    const int span = kvc8_span(pos[0], coarse);
    const int ns = min(nstride, (pos[0] + span) / span);
    const float* ph = part + (size_t)h * nstride * (2 + HD);
    float M = kNegInf;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, ph[(size_t)s * (2 + HD)]);
    float Lsum = 0.f, A = 0.f;
    for (int s = 0; s < ns; ++s) {
        const float* o = ph + (size_t)s * (2 + HD);
        const float f = __expf(o[0] - M);
        Lsum += o[1] * f;
        A += o[2 + d] * f;
    }
    out[(size_t)h * HD + d] = A / Lsum;
}

bool kvc8_attn_v1() {
    static const bool v = [] { const char* s = getenv("ATSE_KVC8_ATTN"); return s && s[0] == '1'; }();
    return v;
}

__global__ void __launch_bounds__(128) k_kvc8_merge(const float* __restrict__ part, const int* __restrict__ pos,
                                                   float* __restrict__ out, int nsplit) {
    const int h = blockIdx.x, d = threadIdx.x;
    const int ns = min(nsplit, (pos[0] + SPLIT) / SPLIT);
    const float* ph = part + (size_t)h * nsplit * (2 + HD);
    float M = kNegInf;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, ph[(size_t)s * (2 + HD)]);
    float Lsum = 0.f, A = 0.f;
    for (int s = 0; s < ns; ++s) {
        const float* o = ph + (size_t)s * (2 + HD);
        const float f = __expf(o[0] - M);
        Lsum += o[1] * f;
        A += o[2 + d] * f;
    }
    out[(size_t)h * HD + d] = A / Lsum;
}

}  // namespace

extern "C" {

// Bytes of each of the two buffers (K and V) of one layer.
uint64_t atse_cuda_kvc8_bytes(int32_t kv_heads, int32_t max_tokens, int32_t head_dim) {
    if (kv_heads <= 0 || max_tokens <= 0 || head_dim != HD) return 0;
    const uint64_t kh = (uint64_t)kv_heads;
    return kh * max_tokens * HD + 2 * kh * groups_of(max_tokens) * HD * 4 + kh * GT * HD * 2;
}

// VRAM plan step 2 (2026-11-30, optional symbols): the V format of the following launches (4 or 8) and the bytes of
// a V buffer in a given format (8: the K size, as atse_cuda_kvc8_bytes; 4: 64 code bytes + 4 f16 pairs per row).
atse_cuda_status atse_cuda_kvc8_v_bits(int32_t bits) {
    if (bits != 4 && bits != 8) { set_error("kvc8_v_bits: 4 or 8"); return ATSE_CUDA_ERR_INVALID_ARG; }
    atse_kvc8_vbits = bits;
    return ATSE_CUDA_OK;
}
uint64_t atse_cuda_kvc8_v_bytes(int32_t kv_heads, int32_t max_tokens, int32_t head_dim, int32_t bits) {
    if (bits == 8) return atse_cuda_kvc8_bytes(kv_heads, max_tokens, head_dim);
    if (bits != 4 || kv_heads <= 0 || max_tokens <= 0 || head_dim != HD) return 0;
    return (uint64_t)kv_heads * max_tokens * (HD / 2 + (HD / 32) * 4);
}

// Store `tokens` rows (positions pos[0] .. pos[0] + tokens - 1, consecutive) of f32 k (normed and RoPE'd) and v.
atse_cuda_status atse_cuda_kvc8_store(atse_cuda_ctx* ctx, uint64_t k, uint64_t v, uint64_t k_buf, uint64_t v_buf,
                                      uint64_t positions, int32_t tokens, int32_t kv_heads, int32_t head_dim,
                                      int32_t max_tokens) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || kv_heads <= 0 || head_dim != HD || max_tokens <= 0) {
        set_error("kvc8_store: bad shape (head_dim 128)");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const unsigned grid = (unsigned)(tokens * kv_heads);
    k_kvc8_close<<<grid, HD, 0, ctx->stream>>>(dptr<float>(k), dptr<void>(k_buf), dptr<int>(positions), kv_heads,
                                               max_tokens);
    if (atse_kvc8_vbits == 4)
        k_kvc8_store<true><<<grid, HD, 0, ctx->stream>>>(dptr<float>(k), dptr<float>(v), dptr<void>(k_buf), dptr<void>(v_buf),
                                                         dptr<int>(positions), tokens, kv_heads, max_tokens);
    else
        k_kvc8_store<false><<<grid, HD, 0, ctx->stream>>>(dptr<float>(k), dptr<float>(v), dptr<void>(k_buf), dptr<void>(v_buf),
                                                          dptr<int>(positions), tokens, kv_heads, max_tokens);
    return launch_status("kvc8_store");
}

// One token (decode): q / k RMSNorm + RoPE (written back, as atse_cuda_qk_norm_rope_kv) and the kvc8 store.
atse_cuda_status atse_cuda_kvc8_qkr(atse_cuda_ctx* ctx, uint64_t q, uint64_t k, uint64_t v, uint64_t q_norm,
                                    uint64_t k_norm, uint64_t k_buf, uint64_t v_buf, uint64_t positions, int32_t heads,
                                    int32_t kv_heads, int32_t head_dim, int32_t max_tokens, float eps, float theta) {
    ATSE_ENTER(ctx);
    if (heads <= 0 || kv_heads <= 0 || head_dim != HD || max_tokens <= 0) {
        set_error("kvc8_qkr: bad shape (one token, head_dim 128)");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (ctx->rope_inv_freq && ctx->rope_half != HD / 2) {
        set_error("kvc8_qkr: scaled-RoPE table size != head_dim / 2");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const unsigned grid = (unsigned)(heads + kv_heads);
    auto run = [&](auto kern, const float* tab, float ms) {
        kern<<<grid, HD, 0, ctx->stream>>>(dptr<float>(q), dptr<float>(k), dptr<float>(v), dptr<float>(q_norm),
                                           dptr<float>(k_norm), dptr<void>(k_buf), dptr<void>(v_buf), dptr<int>(positions),
                                           heads, kv_heads, max_tokens, eps, theta, tab, ms);
    };
    const bool v4 = atse_kvc8_vbits == 4;
    if (ctx->rope_inv_freq) {
        if (v4) run(k_kvc8_qkr<true, true>, ctx->rope_inv_freq, ctx->rope_mscale);
        else run(k_kvc8_qkr<true, false>, ctx->rope_inv_freq, ctx->rope_mscale);
    } else {
        if (v4) run(k_kvc8_qkr<false, true>, nullptr, 1.0f);
        else run(k_kvc8_qkr<false, false>, nullptr, 1.0f);
    }
    return launch_status("kvc8_qkr");   // the group close is inside k_kvc8_qkr (2026-11-29 pm)
}

// After a truncation to a length inside closed group g: put its dequantized rows back into the ring.
atse_cuda_status atse_cuda_kvc8_reopen(atse_cuda_ctx* ctx, uint64_t k_buf, int32_t kv_heads, int32_t max_tokens,
                                       int32_t group) {
    ATSE_ENTER(ctx);
    if (kv_heads <= 0 || max_tokens <= 0 || group < 0 || (uint64_t)group >= groups_of(max_tokens)) {
        set_error("kvc8_reopen: bad arguments");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_kvc8_reopen<<<kv_heads, HD, 0, ctx->stream>>>(dptr<void>(k_buf), kv_heads, max_tokens, group);
    return launch_status("kvc8_reopen");
}

// f16 copies of positions 0 .. n_ctx - 1 into k_out / v_out [kv_heads][out_tokens][128] (out_tokens >= n_ctx).
atse_cuda_status atse_cuda_kvc8_dequant(atse_cuda_ctx* ctx, uint64_t k_buf, uint64_t v_buf, uint64_t k_out,
                                        uint64_t v_out, int32_t kv_heads, int32_t max_tokens, int32_t out_tokens,
                                        int32_t n_ctx) {
    ATSE_ENTER(ctx);
    if (kv_heads <= 0 || max_tokens <= 0 || n_ctx <= 0 || n_ctx > max_tokens || out_tokens < n_ctx) {
        set_error("kvc8_dequant: bad arguments");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const dim3 dg((unsigned)n_ctx, (unsigned)kv_heads);
    if (atse_kvc8_vbits == 4)
        k_kvc8_dequant<true><<<dg, HD, 0, ctx->stream>>>(dptr<void>(k_buf), dptr<void>(v_buf), dptr<__half>(k_out),
                                                         dptr<__half>(v_out), kv_heads, max_tokens, out_tokens, n_ctx);
    else
        k_kvc8_dequant<false><<<dg, HD, 0, ctx->stream>>>(dptr<void>(k_buf), dptr<void>(v_buf), dptr<__half>(k_out),
                                                          dptr<__half>(v_out), kv_heads, max_tokens, out_tokens, n_ctx);
    return launch_status("kvc8_dequant");
}

// Single-token attention on the packed cache; scratch: heads * nsplit * 130 floats, nsplit = ceil(n_ctx_bound / 128).
atse_cuda_status atse_cuda_kvc8_attention(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_buf, uint64_t v_buf,
                                          uint64_t positions, uint64_t out, uint64_t scratch, int32_t heads,
                                          int32_t kv_heads, int32_t head_dim, int32_t max_tokens, int32_t n_ctx) {
    ATSE_ENTER(ctx);
    if (heads <= 0 || kv_heads <= 0 || heads % kv_heads || head_dim != HD || n_ctx <= 0 || n_ctx > max_tokens) {
        set_error("kvc8_attention: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int G = heads / kv_heads, nsplit = (n_ctx + SPLIT - 1) / SPLIT;
    const dim3 gs((unsigned)nsplit, (unsigned)kv_heads);
    const float scale = 1.0f / sqrtf((float)head_dim);
    float* part = dptr<float>(scratch);
    const float* qp = dptr<float>(q);
    const int* pp = dptr<int>(positions);
    const void* kb = dptr<void>(k_buf);
    const void* vb = dptr<void>(v_buf);
    const bool v4 = atse_kvc8_vbits == 4;
    if (!kvc8_attn_v1()) {
        const dim3 g2((unsigned)nsplit, (unsigned)kv_heads);   // the fine split; kvc8_span picks the shape per token
        const int coarse = kvc8_coarse();
        switch (G) {
            case 1: if (v4) k_kvc8_attn_v2<1, true><<<g2, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, scale, coarse);
                    else k_kvc8_attn_v2<1, false><<<g2, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, scale, coarse);
                    break;
            case 2: if (v4) k_kvc8_attn_v2<2, true><<<g2, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, scale, coarse);
                    else k_kvc8_attn_v2<2, false><<<g2, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, scale, coarse);
                    break;
            case 4: if (v4) k_kvc8_attn_v2<4, true><<<g2, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, scale, coarse);
                    else k_kvc8_attn_v2<4, false><<<g2, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, scale, coarse);
                    break;
            case 8: if (v4) k_kvc8_attn_v2<8, true><<<g2, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, scale, coarse);
                    else k_kvc8_attn_v2<8, false><<<g2, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, scale, coarse);
                    break;
            default: set_error("kvc8_attention: GQA ratio must be 1, 2, 4 or 8"); return ATSE_CUDA_ERR_INVALID_ARG;
        }
        k_kvc8_merge_v2<<<heads, 128, 0, ctx->stream>>>(part, pp, dptr<float>(out), nsplit, coarse);
        return launch_status("kvc8_attention");
    }
    switch (G) {
        case 1: if (v4) k_kvc8_attn_split<1, true><<<gs, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, nsplit, scale);
                  else k_kvc8_attn_split<1, false><<<gs, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, nsplit, scale);
                  break;
        case 2: if (v4) k_kvc8_attn_split<2, true><<<gs, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, nsplit, scale);
                  else k_kvc8_attn_split<2, false><<<gs, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, nsplit, scale);
                  break;
        case 4: if (v4) k_kvc8_attn_split<4, true><<<gs, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, nsplit, scale);
                  else k_kvc8_attn_split<4, false><<<gs, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, nsplit, scale);
                  break;
        case 8: if (v4) k_kvc8_attn_split<8, true><<<gs, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, nsplit, scale);
                  else k_kvc8_attn_split<8, false><<<gs, 128, 0, ctx->stream>>>(qp, kb, vb, pp, part, kv_heads, max_tokens, nsplit, scale);
                  break;
        default: set_error("kvc8_attention: GQA ratio must be 1, 2, 4 or 8"); return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_kvc8_merge<<<heads, 128, 0, ctx->stream>>>(part, pp, dptr<float>(out), nsplit);
    return launch_status("kvc8_attention");
}

}  // extern "C"

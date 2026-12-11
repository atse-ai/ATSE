// Long-context KV cache for hybrid models full-attention layers (head_dim 256), 2026-12-09 ("kvq").
//
// Goal: a 4B hybrid model to 1M tokens on a 16 GB card. The 12-05 8-bit cache (hybrid.cu, k_q8_*) needs an f16 copy of a
// whole layer for every prompt step and the generic prompt attention materializes [64 queries][heads][2 n_ctx] f32
// scores: at 1M that is ~4 GiB + ~8 GiB of scratch. This file keeps the cache packed at 8, 4 or 2 bits for K and V
// and reads it directly in both attention kernels (no f16 copy, no score buffer).
//
// Format (KB, VB in {8, 4, 2}; asymmetric codes, dequantized value lo + code * s, lo / s in f16):
//   K: per channel over groups of GT = 128 positions (KIVI-style; channel outliers stay in their own scale), codes
//      written when the group's last position is stored; until then its rows stay f16 in a 128-row ring.
//      buffer = codes [kvh][max_tokens][256 KB / 8] | pad16 | (lo, s) half2 [kvh][groups][256] | ring f16 [kvh][128][256]
//   V: per row over groups of VG = 32 dims.
//      buffer = codes [kvh][max_tokens][256 VB / 8] | pad16 | (lo, s) half2 [kvh][max_tokens][8]
//   Packing: channel d of a row at byte d / (8 / bits), bit offset (d % (8 / bits)) * bits.
//   Inputs are rounded to f16 first (what an f16 cache would hold); lo is rounded down and s up to f16, so the
//   quantization grid covers [min, max].
// Bytes per position and KV head: K 4-bit 128 + 8, V 4-bit 128 + 32 (4B hybrid: 8 layers x 4 KV heads: 9,472 B / token);
// K 8 / V 8: 264 + 288; K 2 / V 2: 72 + 96.
//
// Kernels:
//   kvq_store    roped k (f32, written by k_hyb_qk_rope_kv<true>) and v into the cache (close groups, ring, V rows)
//   kvq_decode   one query position: split-K over the 128-position groups (nsplit blocks per KV head, each looping
//                over groups split, split + nsplit, ...), partials merged by kvq_merge. Reads pos from the device
//                (graph-safe); cost follows the context present.
//   kvq_prefill  tensor-core flash attention for a chunk of queries (consecutive positions), causal, reading the packed
//                cache through an f16 shared-memory tile (dequantized on load). One block = 64 rows = (64 / G) query
//                positions x the G query heads of one KV head (the tile is dequantized once for G heads).
//                Precision as flash_tc.cu without the Q split: Q f16 (times scale * log2 e), S f32, P f16, O f32.
//   kvq_dequant  f16 copies of positions 0 .. n_ctx - 1 (tests: the reference path dequantizes and runs f16 math).
//   kvq_reopen   a closed group back into the ring (rewind into it).
#include <cuda_fp16.h>

#include <cfloat>
#include <cstdint>
#include <cstdlib>

#include "../src/context.hpp"

using atse::cuda::dptr;
using atse::cuda::launch_status;
using atse::cuda::set_error;

namespace {

constexpr int HD = 256, GT = 128, VG = 32, NVG = HD / VG;
constexpr int APART = HD + 2;   // decode partial: max, sum, 256 weighted V

__host__ __device__ inline uint64_t kq_groups(int mt) { return ((uint64_t)mt + GT - 1) / GT; }
__host__ __device__ inline uint64_t kq_pad16(uint64_t x) { return (x + 15) & ~(uint64_t)15; }

struct KL {
    uint8_t* codes;   // [kvh][mt][HD * KB / 8]
    __half2* par;     // [kvh][groups][HD]
    __half* ring;     // [kvh][GT][HD]
};
__host__ __device__ inline KL kq_kl(const void* base, int kvh, int mt, int kb) {
    uint8_t* b = reinterpret_cast<uint8_t*>(const_cast<void*>(base));
    const uint64_t nc = kq_pad16((uint64_t)kvh * mt * (HD * kb / 8));
    const uint64_t np = (uint64_t)kvh * kq_groups(mt) * HD * 4;
    KL L;
    L.codes = b;
    L.par = reinterpret_cast<__half2*>(b + nc);
    L.ring = reinterpret_cast<__half*>(b + nc + np);
    return L;
}
__host__ __device__ inline uint64_t kq_kbytes(int kvh, int mt, int kb) {
    return kq_pad16((uint64_t)kvh * mt * (HD * kb / 8)) + (uint64_t)kvh * kq_groups(mt) * HD * 4 + (uint64_t)kvh * GT * HD * 2;
}
__host__ __device__ inline const __half2* kq_vpar(const void* base, int kvh, int mt, int vb) {
    return reinterpret_cast<const __half2*>(reinterpret_cast<const uint8_t*>(base) + kq_pad16((uint64_t)kvh * mt * (HD * vb / 8)));
}
__host__ __device__ inline uint64_t kq_vbytes(int kvh, int mt, int vb) {
    return kq_pad16((uint64_t)kvh * mt * (HD * vb / 8)) + (uint64_t)kvh * mt * NVG * 4;
}

__device__ __forceinline__ float h16(float x) { return __half2float(__float2half(x)); }

template <int B>
__device__ __forceinline__ uint32_t kq_code(float x, float lo, float s) {
    constexpr float QM = (float)((1 << B) - 1);
    if (!(s > 0.f)) return 0u;
    return (uint32_t)fminf(fmaxf(rintf((x - lo) / s), 0.f), QM);
}

// lo rounded down, s rounded up (f16), so lo + QM * s >= max
template <int B>
__device__ __forceinline__ __half2 kq_params(float lo, float hi) {
    constexpr float QM = (float)((1 << B) - 1);
    const __half l16 = __float2half_rd(lo);
    const float range = hi - __half2float(l16);
    const __half s16 = range > 0.f ? __float2half_ru(range / QM) : __float2half(0.f);
    return __halves2half2(l16, s16);
}

// write the code of channel d (one per lane, all 32 lanes active) into its packed row: B = 8 / 4 / 2 pack 8 / B
// lanes into one byte; B = 3 packs 8 lanes into 3 bytes (channel d at bit 3 (d % 8) of the 24-bit word d / 8)
template <int B>
__device__ __forceinline__ void kq_put(uint8_t* row, uint32_t c, int d) {
    if constexpr (B == 8) {
        row[d] = (uint8_t)c;
    } else if constexpr (B == 3) {
        c <<= 3 * (d & 7);
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) c |= __shfl_xor_sync(0xffffffff, c, o);
        if ((d & 7) == 0) {
            uint8_t* w = row + 3 * (d >> 3);
            w[0] = (uint8_t)c; w[1] = (uint8_t)(c >> 8); w[2] = (uint8_t)(c >> 16);
        }
    } else {
        constexpr int PER = 8 / B;
        c <<= (d % PER) * B;
#pragma unroll
        for (int o = 1; o < PER; o <<= 1) c |= __shfl_xor_sync(0xffffffff, c, o);
        if (d % PER == 0) row[d / PER] = (uint8_t)c;
    }
}
// code of channel d of a packed row
template <int B>
__device__ __forceinline__ uint32_t kq_get(const uint8_t* row, int d) {
    if constexpr (B == 3) {
        const uint8_t* w = row + 3 * (d >> 3);
        const uint32_t x = (uint32_t)w[0] | ((uint32_t)w[1] << 8) | ((uint32_t)w[2] << 16);
        return (x >> (3 * (d & 7))) & 7u;
    } else {
        constexpr int PER = 8 / B;
        return (row[d / PER] >> ((d % PER) * B)) & ((1u << B) - 1);
    }
}

// 8 consecutive codes (channels 8 i .. 8 i + 7 of a row) as floats
template <int B>
__device__ __forceinline__ void kq_load8(const uint8_t* row, int i, float* out) {
    if constexpr (B == 8) {
        const uint2 w = *reinterpret_cast<const uint2*>(row + 8 * i);
#pragma unroll
        for (int e = 0; e < 4; ++e) { out[e] = (float)((w.x >> (8 * e)) & 0xffu); out[4 + e] = (float)((w.y >> (8 * e)) & 0xffu); }
    } else if constexpr (B == 4) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(row + 4 * i);
#pragma unroll
        for (int e = 0; e < 8; ++e) out[e] = (float)((w >> (4 * e)) & 0xfu);
    } else if constexpr (B == 3) {
        const uint8_t* p = row + 3 * i;
        const uint32_t w = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
#pragma unroll
        for (int e = 0; e < 8; ++e) out[e] = (float)((w >> (3 * e)) & 0x7u);
    } else {
        const uint32_t w = *reinterpret_cast<const uint16_t*>(row + 2 * i);
#pragma unroll
        for (int e = 0; e < 8; ++e) out[e] = (float)((w >> (2 * e)) & 0x3u);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ __forceinline__ float warp_min(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

// ---- V rotation (ATSE_KVQ_VROT=1, 2026-12-09): V rows are stored as T(v) = H (s * v) / 16 (H the 256-point
// Walsh-Hadamard matrix, s fixed random signs; orthonormal), which spreads channel outliers over the row before the
// per-32-dim quantization. Attention is linear in V, so the output is T^-1(o) = s * (H o) / 16, applied after the
// attention kernels (k_kvq_vrot_inv); scores and probabilities are unchanged.
__device__ __forceinline__ float kq_sign(int d) {
    uint32_t x = (uint32_t)d * 2654435761u + 0x9e3779b9u;
    x ^= x >> 15; x *= 0x2c1b3c6du; x ^= x >> 12;
    return (x & 1u) ? -1.f : 1.f;
}
// in-place 256-point FWHT of sh[] by a 256-thread block, scaled by 1/16; returns element d
__device__ __forceinline__ float kq_fwht256(float* sh, float x, int d) {
    sh[d] = x;
    __syncthreads();
#pragma unroll
    for (int h = 1; h < HD; h <<= 1) {
        const float a = sh[d], b = sh[d ^ h];
        __syncthreads();
        sh[d] = (d & h) ? b - a : a + b;
        __syncthreads();
    }
    const float r = sh[d] * 0.0625f;
    __syncthreads();
    return r;
}
// rows [n][256] in place: x <- s * (H x) / 16. grid n, block 256.
__global__ void k_kvq_vrot_inv(float* __restrict__ x) {
    __shared__ float sh[HD];
    const int d = threadIdx.x;
    float* row = x + (size_t)blockIdx.x * HD;
    row[d] = kq_sign(d) * kq_fwht256(sh, row[d], d);
}

// forward rotation of rows [n][256] in place: x <- H (s * x) / 16 (ATSE_KVQ_KROT=1: k before the store, q before the
// attention; scores unchanged). grid n, block 256.
__global__ void k_kvq_rot_fwd(float* __restrict__ x) {
    __shared__ float sh[HD];
    const int d = threadIdx.x;
    float* row = x + (size_t)blockIdx.x * HD;
    row[d] = kq_fwht256(sh, kq_sign(d) * row[d], d);
}

// ------------------------------------------------------------------------------------------------ store

// 1) K groups closed by this step: block = (token, head) whose position ends a group, thread = channel. Rows of earlier
//    steps from the ring, rows of this step from k (f32, roped). Runs before kvq_store_rows. grid tokens * kvh, block 256.
template <int KB>
__global__ void k_kvq_close(const float* __restrict__ k, void* kbuf, const int* __restrict__ pos, int kvh, int mt) {
    const int t = blockIdx.x / kvh, h = blockIdx.x % kvh, d = threadIdx.x;
    const int p = pos[t];
    if ((p + 1) % GT) return;   // block-uniform
    const KL L = kq_kl(kbuf, kvh, mt, KB);
    const int p0 = pos[0], start = p + 1 - GT;
    auto val = [&](int pp) -> float {
        return pp >= p0 ? h16(k[((uint64_t)(pp - p0) * kvh + h) * HD + d])
                        : __half2float(L.ring[((uint64_t)h * GT + pp % GT) * HD + d]);
    };
    float lo = val(start), hi = lo;
    for (int i = 1; i < GT; ++i) {
        const float x = val(start + i);
        lo = fminf(lo, x);
        hi = fmaxf(hi, x);
    }
    const __half2 ps = kq_params<KB>(lo, hi);
    const float lf = __low2float(ps), sf = __high2float(ps);
    L.par[((uint64_t)h * kq_groups(mt) + p / GT) * HD + d] = ps;
    for (int i = 0; i < GT; ++i)
        kq_put<KB>(L.codes + ((uint64_t)h * mt + start + i) * (HD * KB / 8), kq_code<KB>(val(start + i), lf, sf), d);
}

// 2) V rows (all tokens) and the K rows of the group still open after this step (ring). grid tokens * kvh, block 256.
template <int VB>
__global__ void k_kvq_store_rows(const float* __restrict__ k, const float* __restrict__ v, void* kbuf, void* vbuf,
                                 const int* __restrict__ pos, int tokens, int kvh, int mt, int kb, int vrot) {
    __shared__ float sh[HD];
    const int t = blockIdx.x / kvh, h = blockIdx.x % kvh, d = threadIdx.x;
    const int p = pos[t];
    const uint64_t src = ((uint64_t)t * kvh + h) * HD + d;
    // first position of the group open after this step. Steps of <= GT tokens write every K row into the ring too:
    // their positions map to distinct ring rows, and a per-token decode inside the step (verify) reads the group of
    // its own position from the ring even when a later token of the step closed it.
    const int open0 = (pos[tokens - 1] + 1) / GT * GT;
    if (p >= open0 || tokens <= GT) {
        const KL L = kq_kl(kbuf, kvh, mt, kb);
        L.ring[((uint64_t)h * GT + p % GT) * HD + d] = __float2half(k[src]);
    }
    float x = h16(v[src]);
    if (vrot) x = kq_fwht256(sh, kq_sign(d) * x, d);   // block-uniform
    const float lo = warp_min(x), hi = warp_max(x);   // a warp = one 32-dim V group
    const __half2 ps = kq_params<VB>(lo, hi);
    const uint64_t row = (uint64_t)h * mt + p;
    kq_put<VB>(reinterpret_cast<uint8_t*>(vbuf) + row * (HD * VB / 8), kq_code<VB>(x, __low2float(ps), __high2float(ps)), d);
    if ((d & 31) == 0) const_cast<__half2*>(kq_vpar(vbuf, kvh, mt, VB))[row * NVG + d / VG] = ps;
}

// 3) re-open group g after a rewind into it. grid kvh, block 256.
template <int KB>
__global__ void k_kvq_reopen(void* kbuf, int kvh, int mt, int g) {
    const int h = blockIdx.x, d = threadIdx.x;
    const KL L = kq_kl(kbuf, kvh, mt, KB);
    const __half2 ps = L.par[((uint64_t)h * kq_groups(mt) + g) * HD + d];
    const float lo = __low2float(ps), s = __high2float(ps);
    for (int i = 0; i < GT; ++i) {
        const float c = (float)kq_get<KB>(L.codes + ((uint64_t)h * mt + g * GT + i) * (HD * KB / 8), d);
        L.ring[((uint64_t)h * GT + i) * HD + d] = __float2half(lo + c * s);
    }
}

// dequantized K / V of position pp, channel d (closed groups below `closed`, else the ring)
template <int KB>
__device__ __forceinline__ float kq_kval(const KL& L, int h, int mt, int closed, int pp, int d) {
    if (pp >= closed) return __half2float(L.ring[((uint64_t)h * GT + pp % GT) * HD + d]);
    const __half2 ps = L.par[((uint64_t)h * kq_groups(mt) + pp / GT) * HD + d];
    return __low2float(ps) + (float)kq_get<KB>(L.codes + ((uint64_t)h * mt + pp) * (HD * KB / 8), d) * __high2float(ps);
}
template <int VB>
__device__ __forceinline__ float kq_vval(const void* vbuf, int h, int mt, int kvh, int pp, int d) {
    const uint64_t row = (uint64_t)h * mt + pp;
    const __half2 ps = kq_vpar(vbuf, kvh, mt, VB)[row * NVG + d / VG];
    return __low2float(ps) + (float)kq_get<VB>(reinterpret_cast<const uint8_t*>(vbuf) + row * (HD * VB / 8), d) * __high2float(ps);
}

// 4) f16 copies [kvh][out_tokens][256] of positions 0 .. n_ctx - 1. grid (n_ctx, kvh), block 256.
template <int KB, int VB>
__global__ void k_kvq_dequant(const void* kbuf, const void* vbuf, __half* __restrict__ ko, __half* __restrict__ vo,
                              int kvh, int mt, int out_tokens, int n_ctx, int vrot) {
    __shared__ float sh[HD];
    const int pp = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const KL L = kq_kl(kbuf, kvh, mt, KB);
    const int closed = n_ctx / GT * GT;
    const uint64_t o = ((uint64_t)h * out_tokens + pp) * HD + d;
    ko[o] = __float2half(kq_kval<KB>(L, h, mt, closed, pp, d));
    float vx = kq_vval<VB>(vbuf, h, mt, kvh, pp, d);
    if (vrot) vx = kq_sign(d) * kq_fwht256(sh, vx, d);
    vo[o] = __float2half(vx);
}

// ------------------------------------------------------------------------------------------------ decode

// One query position. grid (nsplit, kvh), block 128 (4 warps; lane = position within a warp's 32 of the group).
// Closed group: the per-channel scales fold into q (score = sum_d (q_d s_d) code_d + sum_d q_d lo_d); open group: the
// f16 ring. V: lo + code * s of the row's 32-dim group, lane = 8 dims. Running softmax per warp across the block's
// groups, warps merged at the end -> part [split][head][2 + 256].
template <int G, int KB, int VB>
__global__ void __launch_bounds__(128) k_kvq_decode(const float* __restrict__ q, const void* kbuf, const void* vbuf,
                                                   const int* __restrict__ pos, float* __restrict__ part, int heads,
                                                   int kvh_n, int mt, int nsplit, float scale) {
    const int split = blockIdx.x, kvh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int p = pos[0];
    const int ngr = p / GT + 1;
    if (split >= ngr) return;
    __shared__ float qraw[G][HD];
    __shared__ float qs[G][HD];
    __shared__ float qb[G][4];
    __shared__ float wm[4][G], wl[4][G];
    __shared__ float wacc[4][G][HD];
    for (int e = threadIdx.x; e < G * HD; e += 128) qraw[e / HD][e % HD] = q[(size_t)(kvh * G) * HD + e] * scale;
    const KL L = kq_kl(kbuf, kvh_n, mt, KB);
    const __half2* vpar = kq_vpar(vbuf, kvh_n, mt, VB);
    const uint8_t* vcodes = reinterpret_cast<const uint8_t*>(vbuf);
    const size_t head_rows = (size_t)kvh * mt;
    float m[G], l[G], acc[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -FLT_MAX;
        l[g] = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[g][e] = 0.f;
    }
    for (int gi = split; gi < ngr; gi += nsplit) {
        const int base = gi * GT;
        const bool closed = base + GT <= p + 1;   // block-uniform
        __syncthreads();   // qraw written / previous qs consumed
        {
            const int d0 = threadIdx.x, d1 = threadIdx.x + 128;
            float lo0 = 0.f, s0 = 1.f, lo1 = 0.f, s1 = 1.f;
            if (closed) {
                const __half2 a = L.par[((uint64_t)kvh * kq_groups(mt) + gi) * HD + d0];
                const __half2 b = L.par[((uint64_t)kvh * kq_groups(mt) + gi) * HD + d1];
                lo0 = __low2float(a); s0 = __high2float(a);
                lo1 = __low2float(b); s1 = __high2float(b);
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float x0 = qraw[g][d0], x1 = qraw[g][d1];
                qs[g][d0] = x0 * s0;
                qs[g][d1] = x1 * s1;
                const float b = warp_sum(x0 * lo0 + x1 * lo1);
                if (lane == 0) qb[g][warp] = b;
            }
        }
        __syncthreads();
        const int w0 = base + warp * 32;
        const int nv = max(0, min(32, p + 1 - w0));
        if (nv == 0) continue;   // warp-uniform; no block-level sync until the next iteration's top
        float s[G];
#pragma unroll
        for (int g = 0; g < G; ++g) s[g] = closed ? qb[g][0] + qb[g][1] + qb[g][2] + qb[g][3] : 0.f;
        if (lane < nv) {
            if (closed) {
                const uint8_t* kr = L.codes + (head_rows + w0 + lane) * (HD * KB / 8);
#pragma unroll 4
                for (int i = 0; i < HD / 8; ++i) {
                    float c[8];
                    kq_load8<KB>(kr, i, c);
#pragma unroll
                    for (int g = 0; g < G; ++g)
#pragma unroll
                        for (int e = 0; e < 8; ++e) s[g] += qs[g][8 * i + e] * c[e];
                }
            } else {
                const uint4* kr = reinterpret_cast<const uint4*>(L.ring + ((size_t)kvh * GT + (w0 + lane) % GT) * HD);
#pragma unroll 4
                for (int i = 0; i < HD / 8; ++i) {
                    const uint4 raw = __ldg(kr + i);
                    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
                    float kf[8];
#pragma unroll
                    for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(h2[e]); kf[2 * e] = f.x; kf[2 * e + 1] = f.y; }
#pragma unroll
                    for (int g = 0; g < G; ++g)
#pragma unroll
                        for (int e = 0; e < 8; ++e) s[g] += qs[g][8 * i + e] * kf[e];
                }
            }
        }
        float pr[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float mx = warp_max(lane < nv ? s[g] : -FLT_MAX);
            const float mn = fmaxf(m[g], mx);
            const float f = __expf(m[g] - mn);   // m = -FLT_MAX at first: 0
            pr[g] = lane < nv ? __expf(s[g] - mn) : 0.f;
            l[g] = l[g] * f + warp_sum(pr[g]);
            m[g] = mn;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[g][e] *= f;
        }
        for (int jj = 0; jj < nv; ++jj) {   // lane owns dims 8 lane .. 8 lane + 7 (V group lane / 4)
            const size_t row = head_rows + w0 + jj;
            const __half2 ps = vpar[row * NVG + lane / 4];
            const float lo = __low2float(ps), sc = __high2float(ps);
            float c[8];
            kq_load8<VB>(vcodes + row * (HD * VB / 8), lane, c);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float pj = __shfl_sync(0xffffffff, pr[g], jj);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[g][e] += pj * (lo + c[e] * sc);
            }
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (lane == 0) { wm[warp][g] = m[g]; wl[warp][g] = l[g]; }
#pragma unroll
        for (int e = 0; e < 8; ++e) wacc[warp][g][8 * lane + e] = acc[g][e];
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float M = -FLT_MAX;
        for (int w = 0; w < 4; ++w) M = fmaxf(M, wm[w][g]);
        float Ls = 0.f, a0 = 0.f, a1 = 0.f;
        for (int w = 0; w < 4; ++w) {
            const float f = wm[w][g] == -FLT_MAX ? 0.f : __expf(wm[w][g] - M);
            Ls += wl[w][g] * f;
            a0 += wacc[w][g][threadIdx.x] * f;
            a1 += wacc[w][g][threadIdx.x + 128] * f;
        }
        float* pp = part + ((size_t)split * heads + kvh * G + g) * APART;
        if (threadIdx.x == 0) { pp[0] = M; pp[1] = Ls; }
        pp[2 + threadIdx.x] = a0;
        pp[2 + threadIdx.x + 128] = a1;
    }
}

// out[h][d] = sum_s acc_s[d] exp(m_s - M) / sum_s l_s exp(m_s - M) over the active splits. grid heads, block 256.
__global__ void k_kvq_merge(const float* __restrict__ part, const int* __restrict__ pos, float* __restrict__ out,
                            int heads, int nsplit) {
    const int h = blockIdx.x, d = threadIdx.x;
    const int ns = min(nsplit, pos[0] / GT + 1);
    float M = -FLT_MAX;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, part[((size_t)s * heads + h) * APART]);
    float Ls = 0.f, a = 0.f;
    for (int s = 0; s < ns; ++s) {
        const float* pp = part + ((size_t)s * heads + h) * APART;
        const float f = __expf(pp[0] - M);
        Ls += pp[1] * f;
        a += pp[2 + d] * f;
    }
    out[(size_t)h * HD + d] = a / Ls;
}

// ------------------------------------------------------------------------------------------------ prefill

constexpr int TK = 32, PAD = HD + 8;   // positions per tile; smem row stride in halves (528 B: 16-byte aligned rows)
#define kNegInf __int_as_float(0xff800000)

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const void* smem) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t* r, const void* smem) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

// grid (ceil(tokens / (16 WARPS / G)), kvh), block 32 WARPS. Rows r = 0 .. 16 WARPS - 1 of the block: query
// t0 + r / G, head kvh * G + r % G (rows past QB * G unused). Q fragments in registers (f16, scaled); shared memory
// holds only the K / V tile (33.8 KB: two 4-warp blocks or one 8-warp block per SM).
template <int G, int KB, int VB, int WARPS>
__global__ void __launch_bounds__(32 * WARPS, 8 / WARPS) k_kvq_prefill(const float* __restrict__ q, const void* __restrict__ kbuf,
                                                                    const void* __restrict__ vbuf, const int* __restrict__ pos,
                                                                    float* __restrict__ out, int tokens, int heads, int kvh_n,
                                                                    int mt, float qscale) {
    constexpr int ROWS = 16 * WARPS, QB = ROWS / G, NT = 32 * WARPS;
    __shared__ __align__(16) __half sK[TK * PAD];
    __shared__ __align__(16) __half sV[TK * PAD];
    __shared__ int sPos[ROWS];
    const int kvh = blockIdx.y, t0 = blockIdx.x * QB;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tq = lane & 3;
    if (threadIdx.x < ROWS) {
        const int r = threadIdx.x, qi = r / G;
        sPos[r] = (qi < QB && t0 + qi < tokens) ? pos[t0 + qi] : -1;
    }
    __syncthreads();
    int pmax = -1;
    for (int i = 0; i < ROWS; ++i) pmax = max(pmax, sPos[i]);
    const int r0 = 16 * warp + gq, r1 = r0 + 8;
    const int qp0 = sPos[r0], qp1 = sPos[r1];
    int wmax = -1;
    for (int i = 0; i < 16; ++i) wmax = max(wmax, sPos[16 * warp + i]);
    const int qi0 = r0 / G, qi1 = r1 / G;
    const bool ok0 = qi0 < QB && t0 + qi0 < tokens, ok1 = qi1 < QB && t0 + qi1 < tokens;
    uint32_t qa[16][4];   // A fragments: a0 (r0, c), a1 (r1, c), a2 (r0, c + 8), a3 (r1, c + 8)
    {
        const float* q0 = q + ((size_t)(t0 + qi0) * heads + kvh * G + r0 % G) * HD;
        const float* q1 = q + ((size_t)(t0 + qi1) * heads + kvh * G + r1 % G) * HD;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
#pragma unroll
            for (int part = 0; part < 4; ++part) {
                const int c = 16 * kk + 2 * tq + ((part & 2) ? 8 : 0);
                const bool ok = (part & 1) ? ok1 : ok0;
                const float2 x = ok ? *reinterpret_cast<const float2*>(((part & 1) ? q1 : q0) + c) : make_float2(0.f, 0.f);
                const __half2 h2 = __floats2half2_rn(x.x * qscale, x.y * qscale);
                qa[kk][part] = *reinterpret_cast<const uint32_t*>(&h2);
            }
        }
    }
    float o[32][4];
#pragma unroll
    for (int j = 0; j < 32; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = kNegInf, m1 = kNegInf, l0 = 0.f, l1 = 0.f;
    const KL L = kq_kl(kbuf, kvh_n, mt, KB);
    const __half2* vpar = kq_vpar(vbuf, kvh_n, mt, VB);
    const uint8_t* vcodes = reinterpret_cast<const uint8_t*>(vbuf);
    const int closed = (pos[tokens - 1] + 1) / GT * GT;
    const uint64_t ngroups = kq_groups(mt);
    for (int p0 = 0; p0 <= pmax; p0 += TK) {
        __syncthreads();   // previous tile consumed
        for (int e = threadIdx.x; e < TK * (HD / 8); e += NT) {   // one unit = 8 channels of one row
            const int r = e / (HD / 8), c8 = e % (HD / 8), pp = p0 + r;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
            if (pp <= pmax) {
                if (pp < closed) {
                    const __half2* pr = L.par + ((uint64_t)kvh * ngroups + pp / GT) * HD + 8 * c8;
                    const uint4 pa = *reinterpret_cast<const uint4*>(pr), pb = *reinterpret_cast<const uint4*>(pr + 4);
                    const __half2* p2a = reinterpret_cast<const __half2*>(&pa);
                    const __half2* p2b = reinterpret_cast<const __half2*>(&pb);
                    float c[8];
                    kq_load8<KB>(L.codes + ((uint64_t)kvh * mt + pp) * (HD * KB / 8), c8, c);
                    __half kh[8];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        kh[i] = __float2half(__low2float(p2a[i]) + c[i] * __high2float(p2a[i]));
                        kh[4 + i] = __float2half(__low2float(p2b[i]) + c[4 + i] * __high2float(p2b[i]));
                    }
                    kv = *reinterpret_cast<const uint4*>(kh);
                } else {
                    kv = reinterpret_cast<const uint4*>(L.ring + ((size_t)kvh * GT + pp % GT) * HD)[c8];
                }
                const uint64_t row = (uint64_t)kvh * mt + pp;
                const __half2 ps = vpar[row * NVG + c8 / 4];
                const float lo = __low2float(ps), sc = __high2float(ps);
                float c[8];
                kq_load8<VB>(vcodes + row * (HD * VB / 8), c8, c);
                __half vh[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) vh[i] = __float2half(lo + c[i] * sc);
                vv = *reinterpret_cast<const uint4*>(vh);
            }
            reinterpret_cast<uint4*>(sK + r * PAD)[c8] = kv;
            reinterpret_cast<uint4*>(sV + r * PAD)[c8] = vv;
        }
        __syncthreads();
        if (p0 > wmax) continue;   // warp-uniform
        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {   // B fragments of n-tiles 2 jp, 2 jp + 1 by one ldmatrix.x4
                const int mtx = lane >> 3, row = lane & 7;
                uint32_t b[4];
                ldmatrix_x4(b, sK + (16 * jp + 8 * (mtx >> 1) + row) * PAD + 16 * kk + 8 * (mtx & 1));
                mma16816(s[2 * jp], qa[kk], b[0], b[1]);
                mma16816(s[2 * jp + 1], qa[kk], b[2], b[3]);
            }
        }
        float mx0 = kNegInf, mx1 = kNegInf;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pc = p0 + 8 * j + 2 * tq;
            if (pc > qp0) s[j][0] = kNegInf;
            if (pc + 1 > qp0) s[j][1] = kNegInf;
            if (pc > qp1) s[j][2] = kNegInf;
            if (pc + 1 > qp1) s[j][3] = kNegInf;
            mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
            mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        // lazy rescale (base-2 domain): the reference max moves only when a row's tile max exceeds it by more than 8,
        // so P = exp2(s - m) <= 256 (exact in f16 range); the O / l rescale runs only then (warp-uniform)
        if (__any_sync(0xffffffff, mx0 > m0 + 8.f || mx1 > m1 + 8.f)) {
            const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
            const float c0 = mn0 == kNegInf ? 1.f : exp2f(m0 - mn0), c1 = mn1 == kNegInf ? 1.f : exp2f(m1 - mn1);
            m0 = mn0;
            m1 = mn1;
            l0 *= c0;
            l1 *= c1;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                o[j][0] *= c0; o[j][1] *= c0;
                o[j][2] *= c1; o[j][3] *= c1;
            }
        }
        const float b0 = m0 == kNegInf ? 0.f : m0, b1 = m1 == kNegInf ? 0.f : m1;
        uint32_t pa[2][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float e0 = exp2f(s[j][0] - b0), e1 = exp2f(s[j][1] - b0);
            const float e2 = exp2f(s[j][2] - b1), e3 = exp2f(s[j][3] - b1);
            const __half2 h01 = __floats2half2_rn(e0, e1), h23 = __floats2half2_rn(e2, e3);
            const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
            l0 += f01.x + f01.y;
            l1 += f23.x + f23.y;
            pa[j >> 1][(j & 1) ? 2 : 0] = *reinterpret_cast<const uint32_t*>(&h01);
            pa[j >> 1][(j & 1) ? 3 : 1] = *reinterpret_cast<const uint32_t*>(&h23);
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
            for (int jj = 0; jj < 16; ++jj) {
                const int mtx = lane >> 3, row = lane & 7;
                uint32_t b[4];
                ldmatrix_x4_trans(b, sV + (16 * kk + row + 8 * (mtx & 1)) * PAD + 16 * jj + 8 * (mtx >> 1));
                mma16816(o[2 * jj], pa[kk], b[0], b[1]);
                mma16816(o[2 * jj + 1], pa[kk], b[2], b[3]);
            }
        }
    }
    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    float* o0 = out + ((size_t)(t0 + qi0) * heads + kvh * G + r0 % G) * HD;
    float* o1 = out + ((size_t)(t0 + qi1) * heads + kvh * G + r1 % G) * HD;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int c = 8 * j + 2 * tq;
        if (ok0) *reinterpret_cast<float2*>(o0 + c) = make_float2(o[j][0] * i0, o[j][1] * i0);
        if (ok1) *reinterpret_cast<float2*>(o1 + c) = make_float2(o[j][2] * i1, o[j][3] * i1);
    }
}

// ---- pipelined prompt attention (sm_80+, 8 warps): the packed bytes of tile i + 1 (K codes, the K group's lo / s,
// V codes, V lo / s; all contiguous in the cache) go into a shared-memory stage with cp.async while tile i is computed;
// each tile is then dequantized shared -> shared into the f16 tile. The open K group's rows come from the f16 ring.
// Dynamic shared memory: f16 K / V tiles + 2 stages of 1024 (KB + VB) + 2048 bytes.
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(gmem));
#else
    *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

template <int KB, int VB>
__host__ __device__ constexpr int kq_stage_bytes() { return 1024 * (KB + VB) + 2048; }
template <int KB, int VB>
constexpr size_t kq_pipe_smem() { return (size_t)2 * TK * PAD * sizeof(__half) + 2 * (size_t)kq_stage_bytes<KB, VB>(); }

template <int G, int KB, int VB>
__global__ void __launch_bounds__(256, 1) k_kvq_prefill_pipe(const float* __restrict__ q, const void* __restrict__ kbuf,
                                                            const void* __restrict__ vbuf, const int* __restrict__ pos,
                                                            float* __restrict__ out, int tokens, int heads, int kvh_n,
                                                            int mt, float qscale) {
    constexpr int WARPS = 8, ROWS = 16 * WARPS, QB = ROWS / G, NT = 32 * WARPS;
    constexpr int KCB = 32 * KB, VCB = 32 * VB;              // code bytes per row
    constexpr int SKC = 0, SKP = TK * KCB, SVC = SKP + 1024, SVP = SVC + TK * VCB, SB = SVP + 1024;
    static_assert(SB == kq_stage_bytes<KB, VB>(), "stage layout");
    extern __shared__ __align__(16) uint8_t dsm[];
    __half* sK = reinterpret_cast<__half*>(dsm);
    __half* sV = sK + TK * PAD;
    uint8_t* stg = dsm + 2 * TK * PAD * sizeof(__half);
    __shared__ int sPos[ROWS];
    const int kvh = blockIdx.y, t0 = blockIdx.x * QB;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tq = lane & 3;
    if (threadIdx.x < ROWS) {
        const int r = threadIdx.x, qi = r / G;
        sPos[r] = (qi < QB && t0 + qi < tokens) ? pos[t0 + qi] : -1;
    }
    __syncthreads();
    int pmax = -1;
    for (int i = 0; i < ROWS; ++i) pmax = max(pmax, sPos[i]);
    const int r0 = 16 * warp + gq, r1 = r0 + 8;
    const int qp0 = sPos[r0], qp1 = sPos[r1];
    int wmax = -1;
    for (int i = 0; i < 16; ++i) wmax = max(wmax, sPos[16 * warp + i]);
    const int qi0 = r0 / G, qi1 = r1 / G;
    const bool ok0 = qi0 < QB && t0 + qi0 < tokens, ok1 = qi1 < QB && t0 + qi1 < tokens;
    const KL L = kq_kl(kbuf, kvh_n, mt, KB);
    const __half2* vpar = kq_vpar(vbuf, kvh_n, mt, VB);
    const uint8_t* vcodes = reinterpret_cast<const uint8_t*>(vbuf);
    const int closed = (pos[tokens - 1] + 1) / GT * GT;
    const uint64_t ngroups = kq_groups(mt);
    const uint64_t hrow = (uint64_t)kvh * mt;
    // copy the packed bytes of the tile at p0 (rows p0 .. min(p0 + TK - 1, pmax)) into stage st
    auto issue = [&](int p0, int st) {
        if (p0 > pmax) return;
        uint8_t* b = stg + st * SB;
        const int nr = min(TK, pmax - p0 + 1);
        const bool kc = p0 < closed;   // whole tile in one 128-group: closed or the open one
        if (kc) {
            const uint8_t* src = L.codes + (hrow + p0) * KCB;
            for (int e = threadIdx.x; e < nr * KCB / 16; e += NT) cp_async16(b + SKC + 16 * e, src + 16 * e);
            const uint8_t* ps = reinterpret_cast<const uint8_t*>(L.par + ((uint64_t)kvh * ngroups + p0 / GT) * HD);
            for (int e = threadIdx.x; e < 64; e += NT) cp_async16(b + SKP + 16 * e, ps + 16 * e);
        }
        const uint8_t* vs = vcodes + (hrow + p0) * VCB;
        for (int e = threadIdx.x; e < nr * VCB / 16; e += NT) cp_async16(b + SVC + 16 * e, vs + 16 * e);
        const uint8_t* vp = reinterpret_cast<const uint8_t*>(vpar + (hrow + p0) * NVG);
        for (int e = threadIdx.x; e < nr * 2; e += NT) cp_async16(b + SVP + 16 * e, vp + 16 * e);
    };
    uint32_t qa[16][4];
    {
        const float* q0 = q + ((size_t)(t0 + qi0) * heads + kvh * G + r0 % G) * HD;
        const float* q1 = q + ((size_t)(t0 + qi1) * heads + kvh * G + r1 % G) * HD;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
#pragma unroll
            for (int part = 0; part < 4; ++part) {
                const int c = 16 * kk + 2 * tq + ((part & 2) ? 8 : 0);
                const bool ok = (part & 1) ? ok1 : ok0;
                const float2 x = ok ? *reinterpret_cast<const float2*>(((part & 1) ? q1 : q0) + c) : make_float2(0.f, 0.f);
                const __half2 h2 = __floats2half2_rn(x.x * qscale, x.y * qscale);
                qa[kk][part] = *reinterpret_cast<const uint32_t*>(&h2);
            }
        }
    }
    float o[32][4];
#pragma unroll
    for (int j = 0; j < 32; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = kNegInf, m1 = kNegInf, l0 = 0.f, l1 = 0.f;
    issue(0, 0);
    cp_async_commit();
    int st = 0;
    for (int p0 = 0; p0 <= pmax; p0 += TK, st ^= 1) {
        issue(p0 + TK, st ^ 1);   // the stage of tile i - 1, consumed before the previous iteration's second sync
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();   // tile i's bytes visible; previous f16 tile consumed
        {
            const uint8_t* b = stg + st * SB;
            const bool kc = p0 < closed;
            for (int e = threadIdx.x; e < TK * (HD / 8); e += NT) {
                const int r = e / (HD / 8), c8 = e % (HD / 8), pp = p0 + r;
                uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
                if (pp <= pmax) {
                    if (kc) {
                        const __half2* pr = reinterpret_cast<const __half2*>(b + SKP) + 8 * c8;
                        const uint4 pa = *reinterpret_cast<const uint4*>(pr), pb = *reinterpret_cast<const uint4*>(pr + 4);
                        const __half2* p2a = reinterpret_cast<const __half2*>(&pa);
                        const __half2* p2b = reinterpret_cast<const __half2*>(&pb);
                        float c[8];
                        kq_load8<KB>(b + SKC + r * KCB, c8, c);
                        __half kh[8];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            kh[i] = __float2half(__low2float(p2a[i]) + c[i] * __high2float(p2a[i]));
                            kh[4 + i] = __float2half(__low2float(p2b[i]) + c[4 + i] * __high2float(p2b[i]));
                        }
                        kv = *reinterpret_cast<const uint4*>(kh);
                    } else {
                        kv = reinterpret_cast<const uint4*>(L.ring + ((size_t)kvh * GT + pp % GT) * HD)[c8];
                    }
                    const __half2 ps = reinterpret_cast<const __half2*>(b + SVP)[r * NVG + c8 / 4];
                    const float lo = __low2float(ps), sc = __high2float(ps);
                    float c[8];
                    kq_load8<VB>(b + SVC + r * VCB, c8, c);
                    __half vh[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) vh[i] = __float2half(lo + c[i] * sc);
                    vv = *reinterpret_cast<const uint4*>(vh);
                }
                reinterpret_cast<uint4*>(sK + r * PAD)[c8] = kv;
                reinterpret_cast<uint4*>(sV + r * PAD)[c8] = vv;
            }
        }
        __syncthreads();
        if (p0 > wmax) continue;   // warp-uniform
        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                const int mtx = lane >> 3, row = lane & 7;
                uint32_t b[4];
                ldmatrix_x4(b, sK + (16 * jp + 8 * (mtx >> 1) + row) * PAD + 16 * kk + 8 * (mtx & 1));
                mma16816(s[2 * jp], qa[kk], b[0], b[1]);
                mma16816(s[2 * jp + 1], qa[kk], b[2], b[3]);
            }
        }
        float mx0 = kNegInf, mx1 = kNegInf;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pc = p0 + 8 * j + 2 * tq;
            if (pc > qp0) s[j][0] = kNegInf;
            if (pc + 1 > qp0) s[j][1] = kNegInf;
            if (pc > qp1) s[j][2] = kNegInf;
            if (pc + 1 > qp1) s[j][3] = kNegInf;
            mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
            mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        if (__any_sync(0xffffffff, mx0 > m0 + 8.f || mx1 > m1 + 8.f)) {
            const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
            const float c0 = mn0 == kNegInf ? 1.f : exp2f(m0 - mn0), c1 = mn1 == kNegInf ? 1.f : exp2f(m1 - mn1);
            m0 = mn0;
            m1 = mn1;
            l0 *= c0;
            l1 *= c1;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                o[j][0] *= c0; o[j][1] *= c0;
                o[j][2] *= c1; o[j][3] *= c1;
            }
        }
        const float b0 = m0 == kNegInf ? 0.f : m0, b1 = m1 == kNegInf ? 0.f : m1;
        uint32_t pa[2][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float e0 = exp2f(s[j][0] - b0), e1 = exp2f(s[j][1] - b0);
            const float e2 = exp2f(s[j][2] - b1), e3 = exp2f(s[j][3] - b1);
            const __half2 h01 = __floats2half2_rn(e0, e1), h23 = __floats2half2_rn(e2, e3);
            const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
            l0 += f01.x + f01.y;
            l1 += f23.x + f23.y;
            pa[j >> 1][(j & 1) ? 2 : 0] = *reinterpret_cast<const uint32_t*>(&h01);
            pa[j >> 1][(j & 1) ? 3 : 1] = *reinterpret_cast<const uint32_t*>(&h23);
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
            for (int jj = 0; jj < 16; ++jj) {
                const int mtx = lane >> 3, row = lane & 7;
                uint32_t b[4];
                ldmatrix_x4_trans(b, sV + (16 * kk + row + 8 * (mtx & 1)) * PAD + 16 * jj + 8 * (mtx >> 1));
                mma16816(o[2 * jj], pa[kk], b[0], b[1]);
                mma16816(o[2 * jj + 1], pa[kk], b[2], b[3]);
            }
        }
    }
    cp_async_wait<0>();
    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    float* o0 = out + ((size_t)(t0 + qi0) * heads + kvh * G + r0 % G) * HD;
    float* o1 = out + ((size_t)(t0 + qi1) * heads + kvh * G + r1 % G) * HD;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int c = 8 * j + 2 * tq;
        if (ok0) *reinterpret_cast<float2*>(o0 + c) = make_float2(o[j][0] * i0, o[j][1] * i0);
        if (ok1) *reinterpret_cast<float2*>(o1 + c) = make_float2(o[j][2] * i1, o[j][3] * i1);
    }
}

// V rotation, default on since 2026-12-09 (4B hybrid model, 8K wikitext: k8v4 -0.0066 -> -0.0042, k4v2 -0.081 -> -0.046 mean
// log-prob vs f16); ATSE_KVQ_VROT=0 off. Read once: the store and the attention launches of a process agree.
int kq_vrot() {
    static const int v = [] {
        const char* s = getenv("ATSE_KVQ_VROT");
        return (s && s[0] == '0') ? 0 : 1;
    }();
    return v;
}

// ATSE_KVQ_KROT=1: K rotation (q rotated alike before attention; read once)
int kq_krot() {
    static const int v = [] {
        const char* s = getenv("ATSE_KVQ_KROT");
        return (s && s[0] == '1') ? 1 : 0;
    }();
    return v;
}

// ATSE_KVQ_PIPE=0 turns the pipelined prompt kernel off (read once; default on where the device allows its shared
// memory, sm_80+)
bool kq_pipe_env() {
    static const bool v = [] {
        const char* s = getenv("ATSE_KVQ_PIPE");
        return !(s && s[0] == '0');
    }();
    return v;
}

// ATSE_KVQ_WARPS = 4 | 8: warps per prompt-attention block (read once; default 8)
int kq_warps() {
    static const int v = [] {
        const char* s = getenv("ATSE_KVQ_WARPS");
        return (s && s[0] == '4') ? 4 : 8;
    }();
    return v;
}


bool kq_bits_ok(int kb, int vb) {
    // instantiated combinations
    return (kb == 8 && vb == 8) || (kb == 8 && vb == 4) || (kb == 4 && vb == 4) || (kb == 4 && vb == 3) ||
           (kb == 3 && vb == 3) || (kb == 4 && vb == 2) || (kb == 2 && vb == 2);
}
bool kq_g_ok(int g) { return g == 1 || g == 2 || g == 4 || g == 6; }
inline int kq_key(int g, int kb, int vb) { return g * 100 + kb * 10 + vb; }

// instantiated (G, KB, VB): G in 1 / 2 / 4 / 6 (4B hybrid 4, 27B hybrid 6), bits as kq_bits_ok
#define KQ_G(F, GG) F(GG, 8, 8) F(GG, 8, 4) F(GG, 4, 4) F(GG, 4, 3) F(GG, 3, 3) F(GG, 4, 2) F(GG, 2, 2)
#define KQ_ALL(F) KQ_G(F, 1) KQ_G(F, 2) KQ_G(F, 4) KQ_G(F, 6)

}  // namespace

extern "C" {

// Bytes of one layer's K (which 0) or V (which 1) buffer; 0 for an unsupported combination.
uint64_t atse_cuda_hyb_kvq_bytes(int32_t kv_heads, int32_t max_tokens, int32_t which, int32_t kbits,
                                               int32_t vbits) {
    if (kv_heads <= 0 || max_tokens <= 0 || !kq_bits_ok(kbits, vbits)) return 0;
    if (which == 0) return kq_kbytes(kv_heads, max_tokens, kbits);
    if (which == 1) return kq_vbytes(kv_heads, max_tokens, vbits);
    return 0;
}

// Scratch bytes of atse_cuda_hyb_kvq_attn_decode for nsplit splits.
uint64_t atse_cuda_hyb_kvq_decode_scratch_bytes(int32_t heads, int32_t nsplit) {
    if (heads <= 0 || nsplit <= 0) return 0;
    return (uint64_t)nsplit * heads * APART * sizeof(float);
}

// k: roped k (f32 [tokens][kv_heads][256], from atse_cuda_hyb_qk_rope_kv8's rope pass), v f32; consecutive positions.
atse_cuda_status atse_cuda_hyb_kvq_store(atse_cuda_ctx* ctx, uint64_t k, uint64_t v, uint64_t k_buf,
                                                       uint64_t v_buf, uint64_t positions, int32_t tokens,
                                                       int32_t kv_heads, int32_t max_tokens, int32_t kbits,
                                                       int32_t vbits) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || kv_heads <= 0 || max_tokens <= 0 || !kq_bits_ok(kbits, vbits) || ((k_buf | v_buf) & 15)) {
        set_error("hyb_kvq_store: bad arguments");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const unsigned grid = (unsigned)(tokens * kv_heads);
    if (kq_krot()) k_kvq_rot_fwd<<<grid, HD, 0, ctx->stream>>>(dptr<float>(k));
    switch (kbits) {
        case 8: k_kvq_close<8><<<grid, HD, 0, ctx->stream>>>(dptr<float>(k), dptr<void>(k_buf), dptr<int>(positions), kv_heads, max_tokens); break;
        case 4: k_kvq_close<4><<<grid, HD, 0, ctx->stream>>>(dptr<float>(k), dptr<void>(k_buf), dptr<int>(positions), kv_heads, max_tokens); break;
        case 3: k_kvq_close<3><<<grid, HD, 0, ctx->stream>>>(dptr<float>(k), dptr<void>(k_buf), dptr<int>(positions), kv_heads, max_tokens); break;
        default: k_kvq_close<2><<<grid, HD, 0, ctx->stream>>>(dptr<float>(k), dptr<void>(k_buf), dptr<int>(positions), kv_heads, max_tokens); break;
    }
    atse_cuda_status st = launch_status("hyb_kvq_store close");
    if (st != ATSE_CUDA_OK) return st;
    switch (vbits) {
        case 8: k_kvq_store_rows<8><<<grid, HD, 0, ctx->stream>>>(dptr<float>(k), dptr<float>(v), dptr<void>(k_buf), dptr<void>(v_buf), dptr<int>(positions), tokens, kv_heads, max_tokens, kbits, kq_vrot()); break;
        case 4: k_kvq_store_rows<4><<<grid, HD, 0, ctx->stream>>>(dptr<float>(k), dptr<float>(v), dptr<void>(k_buf), dptr<void>(v_buf), dptr<int>(positions), tokens, kv_heads, max_tokens, kbits, kq_vrot()); break;
        case 3: k_kvq_store_rows<3><<<grid, HD, 0, ctx->stream>>>(dptr<float>(k), dptr<float>(v), dptr<void>(k_buf), dptr<void>(v_buf), dptr<int>(positions), tokens, kv_heads, max_tokens, kbits, kq_vrot()); break;
        default: k_kvq_store_rows<2><<<grid, HD, 0, ctx->stream>>>(dptr<float>(k), dptr<float>(v), dptr<void>(k_buf), dptr<void>(v_buf), dptr<int>(positions), tokens, kv_heads, max_tokens, kbits, kq_vrot()); break;
    }
    return launch_status("hyb_kvq_store rows");
}

atse_cuda_status atse_cuda_hyb_kvq_attn_decode(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_buf,
                                                             uint64_t v_buf, uint64_t positions, uint64_t out,
                                                             uint64_t scratch, int32_t heads, int32_t kv_heads,
                                                             int32_t max_tokens, int32_t nsplit, int32_t kbits,
                                                             int32_t vbits) {
    ATSE_ENTER(ctx);
    if (kv_heads <= 0 || heads % kv_heads || nsplit <= 0 || max_tokens <= 0 || !kq_bits_ok(kbits, vbits) ||
        !kq_g_ok(heads / kv_heads)) {
        set_error("hyb_kvq_attn_decode: bad arguments (GQA ratio 1/2/4/6, bits k8v8 k8v4 k4v4 k4v2 k2v2)");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const dim3 gs((unsigned)nsplit, (unsigned)kv_heads);
    const float scale = 1.0f / sqrtf((float)HD);
    if (kq_krot()) k_kvq_rot_fwd<<<(unsigned)heads, HD, 0, ctx->stream>>>(dptr<float>(q));
#define KQ_DEC(GG, KB, VB) \
    case GG * 100 + KB * 10 + VB: \
        k_kvq_decode<GG, KB, VB><<<gs, 128, 0, ctx->stream>>>(dptr<float>(q), dptr<void>(k_buf), dptr<void>(v_buf), \
            dptr<int>(positions), dptr<float>(scratch), heads, kv_heads, max_tokens, nsplit, scale); \
        break;
    switch (kq_key(heads / kv_heads, kbits, vbits)) {
        KQ_ALL(KQ_DEC)
        default: set_error("hyb_kvq_attn_decode: combination not built"); return ATSE_CUDA_ERR_INVALID_ARG;
    }
#undef KQ_DEC
    atse_cuda_status s = launch_status("hyb_kvq_decode");
    if (s != ATSE_CUDA_OK) return s;
    k_kvq_merge<<<(unsigned)heads, HD, 0, ctx->stream>>>(dptr<float>(scratch), dptr<int>(positions), dptr<float>(out),
                                                         heads, nsplit);
    if (kq_vrot()) {
        s = launch_status("hyb_kvq_merge");
        if (s != ATSE_CUDA_OK) return s;
        k_kvq_vrot_inv<<<(unsigned)heads, HD, 0, ctx->stream>>>(dptr<float>(out));
    }
    return launch_status("hyb_kvq_merge");
}

// q f32 [tokens][heads][256] (roped), consecutive positions, already stored in the cache; out f32 [tokens][heads][256].
atse_cuda_status atse_cuda_hyb_kvq_attn_prefill(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_buf,
                                                              uint64_t v_buf, uint64_t positions, uint64_t out,
                                                              int32_t tokens, int32_t heads, int32_t kv_heads,
                                                              int32_t max_tokens, int32_t kbits, int32_t vbits) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || kv_heads <= 0 || heads % kv_heads || max_tokens <= 0 || !kq_bits_ok(kbits, vbits) ||
        !kq_g_ok(heads / kv_heads) || ((q | out | k_buf | v_buf) & 15)) {
        set_error("hyb_kvq_attn_prefill: bad arguments");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int G = heads / kv_heads, W = kq_warps(), QB = 16 * W / G;
    const dim3 grid((unsigned)((tokens + QB - 1) / QB), (unsigned)kv_heads);
    const float qscale = 1.4426950408889634f / sqrtf((float)HD);
    if (kq_krot()) k_kvq_rot_fwd<<<(unsigned)(tokens * heads), HD, 0, ctx->stream>>>(dptr<float>(q));
    int dev = 0, cc = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    const bool pipe = kq_pipe_env() && cc >= 8;
    const dim3 gridp((unsigned)((tokens + 128 / G - 1) / (128 / G)), (unsigned)kv_heads);
#define KQ_PRE(GG, KB, VB) \
    case GG * 100 + KB * 10 + VB: \
        if (pipe && (size_t)optin >= kq_pipe_smem<KB, VB>()) { \
            static bool attr = false; \
            if (!attr) { \
                cudaFuncSetAttribute(k_kvq_prefill_pipe<GG, KB, VB>, cudaFuncAttributeMaxDynamicSharedMemorySize, \
                                     (int)kq_pipe_smem<KB, VB>()); \
                attr = true; \
            } \
            k_kvq_prefill_pipe<GG, KB, VB><<<gridp, 256, kq_pipe_smem<KB, VB>(), ctx->stream>>>(dptr<float>(q), \
                dptr<void>(k_buf), dptr<void>(v_buf), dptr<int>(positions), dptr<float>(out), tokens, heads, kv_heads, \
                max_tokens, qscale); \
        } else if (W == 8) \
            k_kvq_prefill<GG, KB, VB, 8><<<grid, 256, 0, ctx->stream>>>(dptr<float>(q), dptr<void>(k_buf), \
                dptr<void>(v_buf), dptr<int>(positions), dptr<float>(out), tokens, heads, kv_heads, max_tokens, qscale); \
        else \
            k_kvq_prefill<GG, KB, VB, 4><<<grid, 128, 0, ctx->stream>>>(dptr<float>(q), dptr<void>(k_buf), \
                dptr<void>(v_buf), dptr<int>(positions), dptr<float>(out), tokens, heads, kv_heads, max_tokens, qscale); \
        break;
    switch (kq_key(G, kbits, vbits)) {
        KQ_ALL(KQ_PRE)
        default: set_error("hyb_kvq_attn_prefill: combination not built"); return ATSE_CUDA_ERR_INVALID_ARG;
    }
#undef KQ_PRE
    if (kq_vrot()) {
        const atse_cuda_status s = launch_status("hyb_kvq_prefill");
        if (s != ATSE_CUDA_OK) return s;
        k_kvq_vrot_inv<<<(unsigned)(tokens * heads), HD, 0, ctx->stream>>>(dptr<float>(out));
    }
    return launch_status("hyb_kvq_prefill");
}

atse_cuda_status atse_cuda_hyb_kvq_dequant(atse_cuda_ctx* ctx, uint64_t k_buf, uint64_t v_buf,
                                                         uint64_t k_out, uint64_t v_out, int32_t kv_heads,
                                                         int32_t max_tokens, int32_t out_tokens, int32_t n_ctx,
                                                         int32_t kbits, int32_t vbits) {
    ATSE_ENTER(ctx);
    if (kv_heads <= 0 || max_tokens <= 0 || n_ctx <= 0 || n_ctx > max_tokens || out_tokens < n_ctx ||
        !kq_bits_ok(kbits, vbits)) {
        set_error("hyb_kvq_dequant: bad arguments");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const dim3 grid((unsigned)n_ctx, (unsigned)kv_heads);
#define KQ_DQ(GG, KB, VB) \
    case GG * 100 + KB * 10 + VB: \
        k_kvq_dequant<KB, VB><<<grid, HD, 0, ctx->stream>>>(dptr<void>(k_buf), dptr<void>(v_buf), dptr<__half>(k_out), \
            dptr<__half>(v_out), kv_heads, max_tokens, out_tokens, n_ctx, kq_vrot()); \
        break;
    switch (kq_key(1, kbits, vbits)) {
        KQ_G(KQ_DQ, 1)
        default: set_error("hyb_kvq_dequant: combination not built"); return ATSE_CUDA_ERR_INVALID_ARG;
    }
#undef KQ_DQ
    return launch_status("hyb_kvq_dequant");
}

atse_cuda_status atse_cuda_hyb_kvq_reopen(atse_cuda_ctx* ctx, uint64_t k_buf, int32_t kv_heads,
                                                        int32_t max_tokens, int32_t group, int32_t kbits) {
    ATSE_ENTER(ctx);
    if (kv_heads <= 0 || max_tokens <= 0 || group < 0 || (uint64_t)group >= kq_groups(max_tokens) ||
        (kbits != 8 && kbits != 4 && kbits != 3 && kbits != 2)) {
        set_error("hyb_kvq_reopen: bad arguments");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    switch (kbits) {
        case 8: k_kvq_reopen<8><<<kv_heads, HD, 0, ctx->stream>>>(dptr<void>(k_buf), kv_heads, max_tokens, group); break;
        case 4: k_kvq_reopen<4><<<kv_heads, HD, 0, ctx->stream>>>(dptr<void>(k_buf), kv_heads, max_tokens, group); break;
        case 3: k_kvq_reopen<3><<<kv_heads, HD, 0, ctx->stream>>>(dptr<void>(k_buf), kv_heads, max_tokens, group); break;
        default: k_kvq_reopen<2><<<kv_heads, HD, 0, ctx->stream>>>(dptr<void>(k_buf), kv_heads, max_tokens, group); break;
    }
    return launch_status("hyb_kvq_reopen");
}

}  // extern "C"

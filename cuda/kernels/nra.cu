// ATSE-NRA weight kernels (ABI v6, Phase 3 vectorized SSF/SSFG kernels; docs/formats/NRA_EXECUTION.md, BINARY_FORMAT.md v0.1).
//
// Device data of one NRA linear:
//   words : the stored bit fields, exactly as in the payload
//           SSF/SSFG: codes rows x wpr u32 (wpr = ceil(cols*bits/32)), then SSFG modifiers rows x mpr u32
//           SBE     : planes K x rows x cols/32 u32
//   aux   : f32 fields decoded from LS16 by the loader (exact: LS16 -> f64 -> f32, as the reference)
//           SSF/SSFG: r[rows], c[cols], table[L], (SSFG) modifier table[16]
//           SBE     : c[cols], alpha[rows*K]
// The GEMV evaluates every weight in registers in the canonical order of
// MATHEMATICAL_SPEC §3 (s = r_i*c_j [*m]; w = s*phi[q]  |  w = c_j * sum_t(+-alpha_t))
// and multiplies it with x; no reconstructed matrix is written to memory.
// The dequant kernel writes bf16 rows for the prefill tiles (an explicit conversion).
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "../src/context.hpp"

using atse::cuda::dptr;
using atse::cuda::launch_status;
using atse::cuda::set_error;

namespace {

enum { NRA_SSF = 1, NRA_SSFG = 2, NRA_SBE = 3, NRA_ECSQ = 4 };

struct NraView {
    const uint32_t* words;
    const float* aux;
    int rows, cols, kind, bits, group;
    int wpr;   // code words per row (SSF/SSFG) or cols/32 (SBE)
    int mpr;   // modifier words per row (SSFG)
    int planar;   // Gen 1 (opt-in ATSE_B5_PLANAR=1, engine relayout at load): b5 rows stored as a 4-bit plane
                  // (cols/8 words, b4 layout) then a bit-4 plane (cols/32 words); same wpr. GPU-only kinds 9 / 10.
    int dot;      // 12-25 dot trellis (GPU-only kind 18, table 5 of the file): the b4 / group 32 layout, codes read as 12-bit windows
};

// ---- Dot trellis (12-25): 4 stored bits per weight in blocks of 32 that wrap around. Weight e of a block reads nibbles
// e, e + 1, e + 2 (mod 32) as a 12-bit window; its value is the sum of the four signed bytes of window * DOT_A (mod 2^32),
// over 128, times the scales of SSFG b4 group 32. The tensor-core kernels read it rounded to 8 bits, (sum + 2) >> 2.
// 5 bits (kind 18 with bits = 5): the nibbles as above, then a plane of fifth bits (cols / 32 words, as planar b5); the weight's own fifth bit
// is bit 12 of its window and the multiplier is DOT5_A. F5 in the kernels below.
constexpr int KIND_DOT = 18;   // 16 + NRA_SSFG
constexpr uint32_t DOT_A = 0x8fee93ddu, DOT5_A = 0xde8fd157u;
constexpr float DOT_S = 1.f / 128.f;
// product of weight e of a block (q: its 4 words, f: its fifth bits with F5); e is a constant after unrolling
template <bool F5 = false>
__device__ __forceinline__ uint32_t dot_p(const uint32_t (&q)[4], int e, uint32_t f = 0) {
    const int w = e >> 3, s = 4 * (e & 7);
    const uint32_t x = s <= 20 ? q[w] >> s : __funnelshift_r(q[w], q[(w + 1) & 3], s), win = s == 20 ? x : x & 0xFFFu;
    if constexpr (F5) return (((e <= 12 ? f << (12 - e) : f >> (e - 12)) & 0x1000u) | win) * DOT5_A;
    else return win * DOT_A;
}
// weights 8 w .. 8 w + 7 as int8 (a: word w, n: word (w + 1) & 3, f: their fifth bits in bits 0 .. 7). dot4 with 64 puts sum / 4, rounded, in the second byte
template <bool F5>
__device__ __forceinline__ uint32_t dot_8(uint32_t win, uint32_t f, int e) {
    if constexpr (F5) return (uint32_t)__dp4a((int)((((f << (12 - e)) & 0x1000u) | win) * DOT5_A), 0x40404040, 128);
    else return (uint32_t)__dp4a((int)(win * DOT_A), 0x40404040, 128);
}
template <bool F5 = false>
__device__ __forceinline__ void dot_pair(uint32_t a, uint32_t n, uint32_t& lo, uint32_t& hi, uint32_t f = 0) {
    lo = __byte_perm(__byte_perm(dot_8<F5>(a & 0xFFFu, f, 0), dot_8<F5>((a >> 4) & 0xFFFu, f, 1), 0x0051u),
                     __byte_perm(dot_8<F5>((a >> 8) & 0xFFFu, f, 2), dot_8<F5>((a >> 12) & 0xFFFu, f, 3), 0x0051u), 0x5410u);
    hi = __byte_perm(__byte_perm(dot_8<F5>((a >> 16) & 0xFFFu, f, 4), dot_8<F5>(a >> 20, f, 5), 0x0051u),
                     __byte_perm(dot_8<F5>(__funnelshift_r(a, n, 24) & 0xFFFu, f, 6), dot_8<F5>(__funnelshift_r(a, n, 28) & 0xFFFu, f, 7), 0x0051u),
                     0x5410u);
}

__host__ NraView make_nra(uint64_t words, uint64_t aux, int rows, int cols, int kind, int bits, int group) {
    NraView v{};
    v.words = dptr<uint32_t>(words);
    v.aux = dptr<float>(aux);
    v.dot = kind == KIND_DOT;
    if (v.dot) kind = NRA_SSFG;
    v.planar = kind >= 8;
    if (kind >= 8) kind -= 8;   // 9 / 10 = planar SSF / SSFG
    v.rows = rows; v.cols = cols; v.kind = kind; v.bits = bits; v.group = group;
    if (kind == NRA_SBE) {
        v.wpr = cols / 32;
    } else {
        v.wpr = (int)(((int64_t)cols * bits + 31) / 32);
        v.mpr = kind == NRA_SSFG ? ((cols / group) * 4 + 31) / 32 : 0;
    }
    return v;
}

__device__ __forceinline__ uint32_t getbits(const uint32_t* row, int j, int b) {
    int p = j * b, w = p >> 5, o = p & 31;
    uint32_t x = row[w] >> o;
    if (o + b > 32) x |= row[w + 1] << (32 - o);
    return x & ((1u << b) - 1u);
}

// Canonical value of element (i, j).
__device__ __forceinline__ float nra_value(const NraView& v, int i, int j) {
    if (v.kind == NRA_SBE) {
        const float* c = v.aux;
        const float* alpha = v.aux + v.cols + (size_t)i * v.bits;
        float lv = 0.f;
        for (int t = 0; t < v.bits; ++t) {
            uint32_t w = v.words[((size_t)t * v.rows + i) * v.wpr + (j >> 5)];
            lv += ((w >> (j & 31)) & 1u) ? alpha[t] : -alpha[t];
        }
        return c[j] * lv;
    }
    const float* r = v.aux;
    const float* c = r + v.rows;
    const float* tbl = c + v.cols;
    const uint32_t* rowp = v.words + (size_t)i * v.wpr;
    uint32_t q = v.planar ? getbits(rowp, j, 4) | (((rowp[v.cols / 8 + (j >> 5)] >> (j & 31)) & 1u) << 4)
                          : getbits(rowp, j, v.bits);
    float s = r[i] * c[j];
    if (v.kind == NRA_SSFG) {
        const float* mt = tbl + (1 << v.bits);
        const uint32_t* mods = v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr;
        s *= mt[getbits(mods, j / v.group, 4)];
    }
    if (v.dot) {
        const uint4 qv = *reinterpret_cast<const uint4*>(rowp + (j >> 5) * 4);
        const uint32_t w[4] = {qv.x, qv.y, qv.z, qv.w};
        const uint32_t p = v.bits == 5 ? dot_p<true>(w, j & 31, rowp[v.cols / 8 + (j >> 5)]) : dot_p(w, j & 31);
        return s * (DOT_S * (float)__dp4a((int)p, 0x01010101, 0));
    }
    return s * tbl[q];
}

__global__ void k_nra_dequant(NraView v, __nv_bfloat16* out, int row0, int nrows) {
    uint64_t n = (uint64_t)nrows * v.cols;
    for (uint64_t e = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; e < n; e += (uint64_t)gridDim.x * blockDim.x) {
        int i = row0 + (int)(e / v.cols), j = (int)(e % v.cols);
        out[e] = __float2bfloat16(nra_value(v, i, j));
    }
}

// One warp per output row; lanes stride over columns; MT tokens per pass.
template <int MT>
__global__ void k_nra_gemv(NraView v, const float* __restrict__ x, float* __restrict__ y, int m_total) {
    const int warps = blockDim.x / 32;
    const int i = blockIdx.x * warps + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (i >= v.rows) return;
    const int K = v.cols;
    for (int m0 = 0; m0 < m_total; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.f;
        for (int j = lane; j < K; j += 32) {
            const float w = nra_value(v, i, j);
#pragma unroll
            for (int t = 0; t < MT; ++t)
                if (m0 + t < m_total) acc[t] += w * x[(uint64_t)(m0 + t) * K + j];
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            float a = acc[t];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0 && m0 + t < m_total) y[(uint64_t)(m0 + t) * v.rows + i] = a;
        }
    }
}

// Fast path (Phase 1, v2): SSF / SSFG with B in {2, 3, 4}. Lanes stay column-strided
// (j = g0 + lane + 32 t), so x, c and the code words are read coalesced, as in the generic
// kernel; what moves out of the inner loop: the state table (shared memory), the SSFG
// modifier and the row scale (once per group per lane / once per row), and the bit
// extraction (compile-time B; no straddle branch when B divides 32).
//   y_i = r_i * sum_groups m_g * sum_{j in g} phi[q_ij] * c_j * x_j
// (v1 of this kernel gave each lane 32 consecutive weights: 2.8x slower, uncoalesced x/c loads.)
template <int B>
__device__ __forceinline__ uint32_t getbits_t(const uint32_t* row, int j) {
    const int p = j * B, w = p >> 5, o = p & 31;
    uint32_t x = row[w] >> o;
    if ((32 % B) != 0 && o + B > 32) x |= row[w + 1] << (32 - o);
    return x & ((1u << B) - 1u);
}

template <int B, int MT>
__global__ void k_nra_gemv_fast(NraView v, const float* __restrict__ x, float* __restrict__ y, int m_total) {
    __shared__ float tbl[1 << B];
    __shared__ float mt[16];
    const float* r = v.aux;
    const float* c = r + v.rows;
    const float* atbl = c + v.cols;
    if (threadIdx.x < (1 << B)) tbl[threadIdx.x] = atbl[threadIdx.x];
    if (v.kind == NRA_SSFG && threadIdx.x < 16) mt[threadIdx.x] = atbl[(1 << B) + threadIdx.x];
    __syncthreads();
    const int warps = blockDim.x / 32;
    const int i = blockIdx.x * warps + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (i >= v.rows) return;
    const int K = v.cols;
    const int G = v.kind == NRA_SSFG ? v.group : K;
    const uint32_t* row = v.words + (size_t)i * v.wpr;
    const uint32_t* mods = v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr;
    for (int m0 = 0; m0 < m_total; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.f;
        for (int g0 = 0; g0 < K; g0 += G) {
            float part[MT];
#pragma unroll
            for (int t = 0; t < MT; ++t) part[t] = 0.f;
            for (int j = g0 + lane; j < g0 + G; j += 32) {
                const float cw = tbl[getbits_t<B>(row, j)] * c[j];
#pragma unroll
                for (int t = 0; t < MT; ++t)
                    if (m0 + t < m_total) part[t] += cw * x[(uint64_t)(m0 + t) * K + j];
            }
            const float mm = v.kind == NRA_SSFG ? mt[getbits(mods, g0 / G, 4)] : 1.f;
#pragma unroll
            for (int t = 0; t < MT; ++t) acc[t] += mm * part[t];
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            float a = acc[t];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0 && m0 + t < m_total) y[(uint64_t)(m0 + t) * v.rows + i] = r[i] * a;
        }
    }
}

template <int MT>
void launch_nra_gemv(const NraView& v, dim3 grid, int threads, cudaStream_t st, const float* x, float* y, int m) {
    const bool fast = (v.kind == NRA_SSF || v.kind == NRA_SSFG) && v.bits >= 2 && v.bits <= 4;
    if (fast && v.bits == 2) k_nra_gemv_fast<2, MT><<<grid, threads, 0, st>>>(v, x, y, m);
    else if (fast && v.bits == 3) k_nra_gemv_fast<3, MT><<<grid, threads, 0, st>>>(v, x, y, m);
    else if (fast && v.bits == 4) k_nra_gemv_fast<4, MT><<<grid, threads, 0, st>>>(v, x, y, m);
    else k_nra_gemv<MT><<<grid, threads, 0, st>>>(v, x, y, m);
}

// ---- Phase 3 (ABI v9, same entry points): word-vectorized SSF / SSFG kernels -----------
// The v2 fast GEMV gives lane l columns l, l+32, ... and so issues one 32-bit code-word load,
// one c load and one x load per weight. Here (as in the int4 qgemv) each lane takes 8
// consecutive columns: their 8*B code bits come from one or two 32-bit loads, c and x from
// two 16-byte loads each. 8 | group (group % 32 == 0), so a lane's 8 columns share one SSFG
// modifier. Per row:
//   y_i = r_i * sum_lanes m_g(lane) * sum_{e<8} (phi[q_ij] * c_j) * x_j      (j = 8 lane' + e)
// Only the floating-point summation order differs from v2 (the weights are the same).
// Requirements (checked by the launcher, else v2 runs): cols % 8 == 0 (implied by
// cols % 32 == 0), 16-byte aligned x and c.
// 8 codes need 8*B bits: a u32 for B <= 4, a u64 for B = 5 (Phase 4). With c0 % 8 == 0 the bit
// offset o is a multiple of 8*B mod 32, so o + 8*B <= 64 and two 32-bit loads always suffice.
template <int B>
using Codes8T = typename std::conditional<(8 * B > 32), uint64_t, uint32_t>::type;

template <int B>
__device__ __forceinline__ Codes8T<B> codes8(const uint32_t* __restrict__ row, int c0) {
    static_assert(B >= 1 && B <= 5, "codes8: B in 1..5");
    const int p = c0 * B, w = p >> 5, o = p & 31;
    uint64_t bits = __ldg(row + w);
    if (o + 8 * B > 32) bits |= (uint64_t)__ldg(row + w + 1) << 32;
    return (Codes8T<B>)(bits >> o);    // the low 8*B bits are the 8 codes, code e at bits [B e, B e + B)
}

template <int B, int MT>
__global__ void k_nra_gemv_vec(NraView v, const float* __restrict__ x, float* __restrict__ y, int m_total) {
    __shared__ float tbl[1 << B];
    __shared__ float mt[16];
    const float* r = v.aux;
    const float* c = r + v.rows;
    const float* atbl = c + v.cols;
    if (threadIdx.x < (1 << B)) tbl[threadIdx.x] = atbl[threadIdx.x];
    if (v.kind == NRA_SSFG && threadIdx.x < 16) mt[threadIdx.x] = atbl[(1 << B) + threadIdx.x];
    __syncthreads();
    const int warps = blockDim.x / 32;
    const int i = blockIdx.x * warps + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (i >= v.rows) return;
    const int K = v.cols;
    const bool ssfg = v.kind == NRA_SSFG;
    const uint32_t* row = v.words + (size_t)i * v.wpr;
    const uint32_t* mods = v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr;
    for (int m0 = 0; m0 < m_total; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.f;
        for (int c0 = lane * 8; c0 < K; c0 += 256) {
            const auto q = codes8<B>(row, c0);
            const float4 ca = __ldg(reinterpret_cast<const float4*>(c + c0));
            const float4 cb = __ldg(reinterpret_cast<const float4*>(c + c0 + 4));
            constexpr uint32_t M = (1u << B) - 1u;
            float cw[8];
            cw[0] = tbl[q & M] * ca.x;
            cw[1] = tbl[(q >> B) & M] * ca.y;
            cw[2] = tbl[(q >> (2 * B)) & M] * ca.z;
            cw[3] = tbl[(q >> (3 * B)) & M] * ca.w;
            cw[4] = tbl[(q >> (4 * B)) & M] * cb.x;
            cw[5] = tbl[(q >> (5 * B)) & M] * cb.y;
            cw[6] = tbl[(q >> (6 * B)) & M] * cb.z;
            cw[7] = tbl[(q >> (7 * B)) & M] * cb.w;
            const float mm = ssfg ? mt[getbits(mods, c0 / v.group, 4)] : 1.f;
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (MT == 1 || m0 + t < m_total) {
                    const float* xr = x + (uint64_t)(m0 + t) * K + c0;
                    const float4 xa = *reinterpret_cast<const float4*>(xr);
                    const float4 xb = *reinterpret_cast<const float4*>(xr + 4);
                    const float part = cw[0] * xa.x + cw[1] * xa.y + cw[2] * xa.z + cw[3] * xa.w + cw[4] * xb.x +
                                       cw[5] * xb.y + cw[6] * xb.z + cw[7] * xb.w;
                    acc[t] += mm * part;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            float a = acc[t];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0 && m0 + t < m_total) y[(uint64_t)(m0 + t) * v.rows + i] = r[i] * a;
        }
    }
}

// bf16 prefill tiles, 8 consecutive elements per thread (one or two code-word loads, one
// 16-byte store). Each value is computed exactly as nra_value (s = r_i * c_j [* m]; s * phi[q]),
// so the output is bit-identical to k_nra_dequant.
template <int B>
__global__ void k_nra_dequant_vec(NraView v, __nv_bfloat16* __restrict__ out, int row0, int nrows) {
    __shared__ float tbl[1 << B];
    __shared__ float mt[16];
    const float* r = v.aux;
    const float* c = r + v.rows;
    const float* atbl = c + v.cols;
    if (threadIdx.x < (1 << B)) tbl[threadIdx.x] = atbl[threadIdx.x];
    if (v.kind == NRA_SSFG && threadIdx.x < 16) mt[threadIdx.x] = atbl[(1 << B) + threadIdx.x];
    __syncthreads();
    const int per_row = v.cols / 8;
    const uint64_t n = (uint64_t)nrows * per_row;
    constexpr uint32_t M = (1u << B) - 1u;
    for (uint64_t e = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; e < n; e += (uint64_t)gridDim.x * blockDim.x) {
        const int li = (int)(e / per_row), c0 = (int)(e % per_row) * 8;
        const int i = row0 + li;
        const auto q = codes8<B>(v.words + (size_t)i * v.wpr, c0);
        float mm = 1.f;
        if (v.kind == NRA_SSFG) mm = mt[getbits(v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr, c0 / v.group, 4)];
        const float ri = r[i];
        __align__(16) __nv_bfloat16 o[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            float s = ri * c[c0 + t];
            if (v.kind == NRA_SSFG) s *= mm;
            o[t] = __float2bfloat16(s * tbl[(q >> (B * t)) & M]);
        }
        *reinterpret_cast<uint4*>(out + (uint64_t)li * v.cols + c0) = *reinterpret_cast<const uint4*>(o);
    }
}

// Planar b5 (NraView::planar) bf16 rows, 8 consecutive elements per thread: one nibble word and one bit-4 word;
// each value computed exactly as nra_value (canonical order), so the output equals the packed-b5 dequant bit for bit.
__global__ void k_nra_dequant_p5(NraView v, __nv_bfloat16* __restrict__ out, int row0, int nrows) {
    __shared__ float tbl[32];
    __shared__ float mt[16];
    const float* r = v.aux;
    const float* c = r + v.rows;
    const float* atbl = c + v.cols;
    if (threadIdx.x < 32) tbl[threadIdx.x] = atbl[threadIdx.x];
    if (v.kind == NRA_SSFG && threadIdx.x < 16) mt[threadIdx.x] = atbl[32 + threadIdx.x];
    __syncthreads();
    const int per_row = v.cols / 8;
    const uint64_t n = (uint64_t)nrows * per_row;
    for (uint64_t e = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; e < n; e += (uint64_t)gridDim.x * blockDim.x) {
        const int li = (int)(e / per_row), c0 = (int)(e % per_row) * 8;
        const int i = row0 + li;
        const uint32_t* rowp = v.words + (size_t)i * v.wpr;
        const uint32_t nib = rowp[c0 >> 3];
        const uint32_t hb = rowp[v.cols / 8 + (c0 >> 5)] >> (c0 & 31);
        float mm = 1.f;
        if (v.kind == NRA_SSFG) mm = mt[getbits(v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr, c0 / v.group, 4)];
        const float ri = r[i];
        __align__(16) __nv_bfloat16 o[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            float s = ri * c[c0 + t];
            if (v.kind == NRA_SSFG) s *= mm;
            o[t] = __float2bfloat16(s * tbl[((nib >> (4 * t)) & 15u) | (((hb >> t) & 1u) << 4)]);
        }
        *reinterpret_cast<uint4*>(out + (uint64_t)li * v.cols + c0) = *reinterpret_cast<const uint4*>(o);
    }
}

// Which SSF/SSFG kernels run: ATSE_NRA_KERNEL = generic | v2 | v3 (default v3); the older
// ATSE_NRA_GENERIC=1 still forces generic. Read once per process (A/B measurements).
int nra_kernel_choice() {
    static const int k = [] {
        if (getenv("ATSE_NRA_GENERIC")) return 0;
        const char* s = getenv("ATSE_NRA_KERNEL");
        if (!s) return 6;   // default (Phase 4B): v6 for single-token SSF/SSFG, v3 for everything else
        if (s[0] == 'g') return 0;
        if (s[0] == 'v' && s[1] == '2') return 2;
        if (s[0] == 'v' && s[1] == '4') return 4;
        if (s[0] == 'v' && s[1] == '5') return 5;
        if (s[0] == 'v' && s[1] == '6') return 6;
        if (s[0] == 'v' && s[1] == '7') return 7;   // opt-in int8 dp4a b4 single-token GEMV (approximate)
        return 3;
    }();
    return k;
}

bool vec_ok(const NraView& v, const void* x) {
    const uintptr_t cx = reinterpret_cast<uintptr_t>(v.aux + v.rows);
    return (v.kind == NRA_SSF || v.kind == NRA_SSFG) && v.bits >= 2 && v.bits <= 5 && v.cols % 8 == 0 &&
           (cx & 15) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0;
}

template <int MT>
void launch_nra_gemv_vec(const NraView& v, dim3 grid, int threads, cudaStream_t st, const float* x, float* y, int m) {
    if (v.bits == 2) k_nra_gemv_vec<2, MT><<<grid, threads, 0, st>>>(v, x, y, m);
    else if (v.bits == 3) k_nra_gemv_vec<3, MT><<<grid, threads, 0, st>>>(v, x, y, m);
    else if (v.bits == 4) k_nra_gemv_vec<4, MT><<<grid, threads, 0, st>>>(v, x, y, m);
    else k_nra_gemv_vec<5, MT><<<grid, threads, 0, st>>>(v, x, y, m);
}

// ---- Phase 4 (v4): SSF / SSFG single-token GEMV with x*c in shared memory and 4 rows / warp ----
// v3 reads both c_j and x_j for every weight of every row (2 x 4 bytes of activation traffic per
// weight, twice int4's). v4 computes xc_j = x_j * c_j once per CTA into shared memory, and each
// warp evaluates ROWS rows from one shared read of xc:
//   y_i = r_i * sum_g m_ig * sum_{j in g} phi[q_ij] * xc_j
// The weights and fields are the same as v3; the product order (phi*(c*x) instead of (phi*c)*x)
// differs, so results agree with the CPU product within the floating-point bound, not bit for bit.
// CTA = 4 warps x ROWS rows; dynamic shared memory = cols floats (opt-in above 48 KiB).
template <int B, int ROWS>
__global__ void __launch_bounds__(128) k_nra_gemv_v4(NraView v, const float* __restrict__ x, float* __restrict__ y) {
    extern __shared__ float4 xc4[];
    float* xc = reinterpret_cast<float*>(xc4);
    __shared__ float tbl[1 << B];
    __shared__ float mt[16];
    const float* r = v.aux;
    const float* c = r + v.rows;
    const float* atbl = c + v.cols;
    const int K = v.cols;
    if (threadIdx.x < (1 << B)) tbl[threadIdx.x] = atbl[threadIdx.x];
    if (v.kind == NRA_SSFG && threadIdx.x < 16) mt[threadIdx.x] = atbl[(1 << B) + threadIdx.x];
    for (int j = threadIdx.x * 4; j < K; j += blockDim.x * 4) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(x + j));
        const float4 b = __ldg(reinterpret_cast<const float4*>(c + j));
        xc4[j / 4] = make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
    }
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int i0 = (blockIdx.x * (blockDim.x / 32) + warp) * ROWS;
    if (i0 >= v.rows) return;
    const bool ssfg = v.kind == NRA_SSFG;
    constexpr uint32_t M = (1u << B) - 1u;
    float acc[ROWS];
#pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.f;
    for (int c0 = lane * 8; c0 < K; c0 += 256) {
        const float4 xa = reinterpret_cast<const float4*>(xc)[c0 / 4];
        const float4 xb = reinterpret_cast<const float4*>(xc)[c0 / 4 + 1];
#pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            const int i = i0 + t;
            if (i < v.rows) {
                const auto q = codes8<B>(v.words + (size_t)i * v.wpr, c0);
                const float part = tbl[q & M] * xa.x + tbl[(q >> B) & M] * xa.y + tbl[(q >> (2 * B)) & M] * xa.z +
                                   tbl[(q >> (3 * B)) & M] * xa.w + tbl[(q >> (4 * B)) & M] * xb.x +
                                   tbl[(q >> (5 * B)) & M] * xb.y + tbl[(q >> (6 * B)) & M] * xb.z +
                                   tbl[(q >> (7 * B)) & M] * xb.w;
                const float mm =
                    ssfg ? mt[getbits(v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr, c0 / v.group, 4)] : 1.f;
                acc[t] += mm * part;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        float a = acc[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0 && i0 + t < v.rows) y[i0 + t] = r[i0 + t] * a;
    }
}

constexpr int NRA_V4_ROWS = 4;

// true if launched (m == 1, vectorizable, xc fits in shared memory on this device)
bool launch_nra_gemv_v4(const NraView& v, int device, cudaStream_t st, const float* x, float* y) {
    static std::atomic<int> optin_cache[64];
    static std::atomic<int> attr_done[64];
    const int dev = device >= 0 && device < 64 ? device : 0;
    int optin = optin_cache[dev].load(std::memory_order_relaxed);
    if (optin == 0) {
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        optin_cache[dev].store(optin, std::memory_order_relaxed);
    }
    const size_t bytes = (size_t)v.cols * 4;
    if ((int)bytes + 256 > optin) return false;
    if (bytes > 40 * 1024 && attr_done[dev].load(std::memory_order_relaxed) == 0) {
        cudaFuncSetAttribute(k_nra_gemv_v4<2, NRA_V4_ROWS>, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - 256);
        cudaFuncSetAttribute(k_nra_gemv_v4<3, NRA_V4_ROWS>, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - 256);
        cudaFuncSetAttribute(k_nra_gemv_v4<4, NRA_V4_ROWS>, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - 256);
        attr_done[dev].store(1, std::memory_order_relaxed);
    }
    const int per_cta = 4 * NRA_V4_ROWS;
    const dim3 grid((v.rows + per_cta - 1) / per_cta);
    if (v.bits == 2) k_nra_gemv_v4<2, NRA_V4_ROWS><<<grid, 128, bytes, st>>>(v, x, y);
    else if (v.bits == 3) k_nra_gemv_v4<3, NRA_V4_ROWS><<<grid, 128, bytes, st>>>(v, x, y);
    else k_nra_gemv_v4<4, NRA_V4_ROWS><<<grid, 128, bytes, st>>>(v, x, y);
    return true;
}

// ---- Phase 4 (v5): v3 with multi-state table entries --------------------------------------
// v3 performs one shared-memory table lookup per weight. v5 looks up several states at once:
//   B = 4: 256-entry float2 table indexed by a code byte (2 states per load)
//   B = 3: 64-entry float2 table indexed by 6 bits (2 states per load)
//   B = 2: 256-entry float4 table indexed by a code byte (4 states per load)
// Same weights, same lane mapping and the same arithmetic order as v3 ((phi * c) * x summed
// in the same order), so results are bit-identical to v3.
template <int B>
__device__ __forceinline__ void phi8(const void* tab, uint32_t q, float (&f)[8]) {
    if constexpr (B == 2) {
        const float4* t = reinterpret_cast<const float4*>(tab);
        const float4 a = t[q & 255u], b = t[(q >> 8) & 255u];
        f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
    } else if constexpr (B == 3) {
        const float2* t = reinterpret_cast<const float2*>(tab);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 a = t[(q >> (6 * p)) & 63u];
            f[2 * p] = a.x;
            f[2 * p + 1] = a.y;
        }
    } else {
        const float2* t = reinterpret_cast<const float2*>(tab);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 a = t[(q >> (8 * p)) & 255u];
            f[2 * p] = a.x;
            f[2 * p + 1] = a.y;
        }
    }
}

template <int B, int MT>
__global__ void k_nra_gemv_v5(NraView v, const float* __restrict__ x, float* __restrict__ y, int m_total) {
    // B=2: 256 x float4 (4 KiB); B=3: 64 x float2; B=4: 256 x float2 (2 KiB)
    __shared__ __align__(16) float tabmem[1024];
    __shared__ float mt[16];
    const float* r = v.aux;
    const float* c = r + v.rows;
    const float* atbl = c + v.cols;
    constexpr int L = 1 << B;
    constexpr int PER = B == 2 ? 4 : 2;                   // states per entry
    constexpr int BITS = PER * B;                         // index bits per entry
    constexpr int ENTRIES = 1 << BITS;
    for (int e = threadIdx.x; e < ENTRIES; e += blockDim.x)
        for (int t = 0; t < PER; ++t) tabmem[e * PER + t] = atbl[(e >> (B * t)) & (L - 1)];
    if (v.kind == NRA_SSFG && threadIdx.x < 16) mt[threadIdx.x] = atbl[L + threadIdx.x];
    __syncthreads();
    const int warps = blockDim.x / 32;
    const int i = blockIdx.x * warps + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (i >= v.rows) return;
    const int K = v.cols;
    const bool ssfg = v.kind == NRA_SSFG;
    const uint32_t* row = v.words + (size_t)i * v.wpr;
    const uint32_t* mods = v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr;
    for (int m0 = 0; m0 < m_total; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.f;
        for (int c0 = lane * 8; c0 < K; c0 += 256) {
            const auto q = codes8<B>(row, c0);
            const float4 ca = __ldg(reinterpret_cast<const float4*>(c + c0));
            const float4 cb = __ldg(reinterpret_cast<const float4*>(c + c0 + 4));
            float f[8];
            phi8<B>(tabmem, q, f);
            float cw[8];
            cw[0] = f[0] * ca.x; cw[1] = f[1] * ca.y; cw[2] = f[2] * ca.z; cw[3] = f[3] * ca.w;
            cw[4] = f[4] * cb.x; cw[5] = f[5] * cb.y; cw[6] = f[6] * cb.z; cw[7] = f[7] * cb.w;
            const float mm = ssfg ? mt[getbits(mods, c0 / v.group, 4)] : 1.f;
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (MT == 1 || m0 + t < m_total) {
                    const float* xr = x + (uint64_t)(m0 + t) * K + c0;
                    const float4 xa = *reinterpret_cast<const float4*>(xr);
                    const float4 xb = *reinterpret_cast<const float4*>(xr + 4);
                    const float part = cw[0] * xa.x + cw[1] * xa.y + cw[2] * xa.z + cw[3] * xa.w + cw[4] * xb.x +
                                       cw[5] * xb.y + cw[6] * xb.z + cw[7] * xb.w;
                    acc[t] += mm * part;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            float a = acc[t];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0 && m0 + t < m_total) y[(uint64_t)(m0 + t) * v.rows + i] = r[i] * a;
        }
    }
}

template <int MT>
void launch_nra_gemv_v5(const NraView& v, dim3 grid, int threads, cudaStream_t st, const float* x, float* y, int m) {
    if (v.bits == 2) k_nra_gemv_v5<2, MT><<<grid, threads, 0, st>>>(v, x, y, m);
    else if (v.bits == 3) k_nra_gemv_v5<3, MT><<<grid, threads, 0, st>>>(v, x, y, m);
    else k_nra_gemv_v5<4, MT><<<grid, threads, 0, st>>>(v, x, y, m);
}

// ---- Phase 4 (v6, ABI v11): single-token SSF / SSFG GEMV on a precomputed xc = x * c --------
// v3 makes every row reload the whole c vector next to x (twice int4's activation traffic per
// weight; at Qwen3-8B, 4,096 rows x 16 KiB of c ~ 64 MB of L1/L2 traffic per GEMV, against 8 MB
// of weights). v6 runs a tiny kernel that writes xc_j = x_j * c_j once into a caller-provided
// buffer; the GEMV then reads xc exactly as int4's GEMV reads x:
//   y_i = r_i * sum_g m_ig * sum_{j in g} phi[q_ij] * xc_j
// Same weights; the product order differs from v3 (phi * (c * x)), so results agree with the CPU
// product within the floating-point bound, not bit for bit.
__global__ void k_nra_xc(const float* __restrict__ x, const float* __restrict__ c, float* __restrict__ xc, int K) {
    const int j = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (j < K) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(x + j));
        const float4 b = __ldg(reinterpret_cast<const float4*>(c + j));
        *reinterpret_cast<float4*>(xc + j) = make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
    }
}

template <int B>
__global__ void k_nra_gemv_xc(NraView v, const float* __restrict__ xc, float* __restrict__ y) {
    __shared__ float tbl[1 << B];
    __shared__ float mt[16];
    const float* r = v.aux;
    const float* atbl = r + v.rows + v.cols;
    if (threadIdx.x < (1 << B)) tbl[threadIdx.x] = atbl[threadIdx.x];
    if (v.kind == NRA_SSFG && threadIdx.x < 16) mt[threadIdx.x] = atbl[(1 << B) + threadIdx.x];
    __syncthreads();
    const int warps = blockDim.x / 32;
    const int i = blockIdx.x * warps + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (i >= v.rows) return;
    const int K = v.cols;
    const bool ssfg = v.kind == NRA_SSFG;
    const uint32_t* row = v.words + (size_t)i * v.wpr;
    const uint32_t* mods = v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr;
    constexpr uint32_t M = (1u << B) - 1u;
    float acc = 0.f;
    for (int c0 = lane * 8; c0 < K; c0 += 256) {
        const auto q = codes8<B>(row, c0);
        const float4 xa = __ldg(reinterpret_cast<const float4*>(xc + c0));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(xc + c0 + 4));
        const float part = tbl[q & M] * xa.x + tbl[(q >> B) & M] * xa.y + tbl[(q >> (2 * B)) & M] * xa.z +
                           tbl[(q >> (3 * B)) & M] * xa.w + tbl[(q >> (4 * B)) & M] * xb.x +
                           tbl[(q >> (5 * B)) & M] * xb.y + tbl[(q >> (6 * B)) & M] * xb.z +
                           tbl[(q >> (7 * B)) & M] * xb.w;
        const float mm = ssfg ? mt[getbits(mods, c0 / v.group, 4)] : 1.f;
        acc += mm * part;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) y[i] = r[i] * acc;
}

// ---- Gen 1 Track 1.3 (v7, opt-in ATSE_NRA_KERNEL=v7): IQ4_NL-style int8 single-token SSF/SSFG b4 GEMV ----
// llama.cpp's IQ4_NL decode (a fixed non-uniform 16-level table) quantizes x to int8 once per token (q8_1: one
// scale per 32 values), expands 4-bit codes to int8 through a 16-entry table held in registers (byte-permute),
// and multiplies with dp4a (4 int8 MACs per instruction). SSF/SSFG b4 has the same structure:
//   w_ij = r_i * c_j * m_ig * phi[q_ij]  =>  y_i = r_i * t_phi * sum_b m_ig(b) * s_b * sum_{j in b} phi8[q_ij] * xq_j
// with xc = x * c (c folded into the activation, as v6), xq = round(xc / s_b) per 32-block b (s_b = amax_b / 127),
// phi8 = round(phi / t_phi), t_phi = max|phi| / 127. APPROXIMATE: both roundings add error relative to v6
// (int8 activations and an int8 level table); it must be measured (log-prob drift, perplexity) before any use.
// Scratch: the caller's xc buffer (K floats = 4K bytes) holds xq (K int8) then the K/32 block scales (f32).
__global__ void k_nra_xq(const float* __restrict__ x, const float* __restrict__ c, int8_t* __restrict__ xq,
                         float* __restrict__ sx, int K) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;       // one warp = one 32-block
    const float v = j < K ? __ldg(x + j) * __ldg(c + j) : 0.f;
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    const float s = a / 127.f;
    if (j < K) {
        xq[j] = (int8_t)__float2int_rn(s > 0.f ? v / s : 0.f);
        if ((threadIdx.x & 31) == 0) sx[j >> 5] = s;
    }
}

// 4 codes (low 16 bits of q, code k at bits [4k, 4k+4)) -> 4 int8 table entries packed in one int.
// t0..t3 hold table entries 0-3, 4-7, 8-11, 12-15. __byte_perm selector nibbles use 3 bits (bit 3 = sign mode, kept 0).
__device__ __forceinline__ int lut16(uint32_t q, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t s = q & 0x7777u;
    const uint32_t lo = __byte_perm(t0, t1, s);                // entries 0..7
    const uint32_t hi = __byte_perm(t2, t3, s);                // entries 8..15
    const uint32_t s2 = 0x3210u | (((q >> 3) & 0x1111u) << 2);  // byte k from lo (k) or hi (k + 4)
    return (int)__byte_perm(lo, hi, s2);
}

__global__ void k_nra_gemv_dp4a(NraView v, const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                float* __restrict__ y) {
    const float* r = v.aux;
    const float* atbl = r + v.rows + v.cols;
    // int8 level table in registers (every thread computes it from the 16 f32 levels; L1-cached)
    float tmax = 0.f;
    for (int e = 0; e < 16; ++e) tmax = fmaxf(tmax, fabsf(__ldg(atbl + e)));
    const float tphi = tmax / 127.f;
    uint32_t t[4];
    for (int w = 0; w < 4; ++w) {
        uint32_t p = 0;
        for (int b = 0; b < 4; ++b) {
            const int e = w * 4 + b;
            const int q8 = tphi > 0.f ? __float2int_rn(__ldg(atbl + e) / tphi) : 0;
            p |= (uint32_t)(uint8_t)(int8_t)q8 << (8 * b);
        }
        t[w] = p;
    }
    __shared__ float mt[16];
    if (v.kind == NRA_SSFG && threadIdx.x < 16) mt[threadIdx.x] = atbl[16 + threadIdx.x];
    __syncthreads();
    const int warps = blockDim.x / 32;
    const int i = blockIdx.x * warps + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (i >= v.rows) return;
    const int K = v.cols;
    const bool ssfg = v.kind == NRA_SSFG;
    const uint32_t* row = v.words + (size_t)i * v.wpr;
    const uint32_t* mods = v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr;
    float acc = 0.f;
    for (int c0 = lane * 8; c0 < K; c0 += 256) {
        const uint32_t q = __ldg(row + (c0 >> 3));            // b4: 8 codes per word, column c0 at bits 0..3
        const int2 xv = __ldg(reinterpret_cast<const int2*>(xq + c0));
        int isum = __dp4a(lut16(q, t[0], t[1], t[2], t[3]), xv.x, 0);
        isum = __dp4a(lut16(q >> 16, t[0], t[1], t[2], t[3]), xv.y, isum);
        const float mm = ssfg ? mt[getbits(mods, c0 / v.group, 4)] : 1.f;
        acc += mm * __ldg(sx + (c0 >> 5)) * (float)isum;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) y[i] = r[i] * tphi * acc;
}

// ---- Gen 1 D2 (opt-in ATSE_DECODE=q8): int8 single-token SSF / SSFG b4 GEMV, after llama.cpp's mmvq ---------------
// Same scheme as v7 / MMQ (approximate; the activations come from k_mmq_xq, i.e. nra_mmq_quant with m = 1):
//   y_i = r_i * t_phi * sum_b m_ig(b) * s_b * sum_{j in b} phi8[q_ij] * xq_j
// What differs from v7 is the memory access: each lane owns whole 32-blocks. Per block and row it issues ONE 128-bit
// code load (4 words = 32 b4 codes), two 128-bit int8 activation loads and one block scale (shared by the R rows of
// the warp), 8 dp4a through lut16, and one f32 FMA; v7 issued one 32-bit code load and one 8-byte activation load per
// 8 weights, plus a modifier lookup and a block-scale load per 8 weights. R rows per warp reuse the activation registers.
// Rows: y[il] = row (row0 + il), il < nrows (a row range, as the fused-projection parts use it).
// Requirements (checked by the entry point): bits 4, SSF / SSFG, k % 32 == 0, SSFG group % 32 == 0, 16-byte aligned
// words / xq. The int32 sum never spans more than one 32-block (as llama.cpp and MMQ).
// Per-warp residual level table (lane e < NT owns level e): t2 and the packed int8 words of phir8.
template <int NT>
__device__ __forceinline__ float table_residual(float lv, float tphi, int q8l, uint32_t (&tr)[NT / 4]) {
    const int tl = threadIdx.x & 31;
    const float err = tl < NT ? lv - tphi * (float)q8l : 0.f;
    float em = fabsf(err);
    for (int o = 16; o > 0; o >>= 1) em = fmaxf(em, __shfl_xor_sync(0xffffffff, em, o));
    const float t2 = em / 127.f;
    const int qr = tl < NT && t2 > 0.f ? __float2int_rn(err / t2) : 0;
    uint32_t pk = (uint32_t)(uint8_t)(int8_t)qr << (8 * (tl & 3));
    pk |= __shfl_xor_sync(0xffffffff, pk, 1);
    pk |= __shfl_xor_sync(0xffffffff, pk, 2);
#pragma unroll
    for (int w = 0; w < NT / 4; ++w) tr[w] = __shfl_sync(0xffffffff, pk, 4 * w);
    return t2;
}

template <int R>
__device__ __forceinline__ void q8_body_b4(const NraView& v, const int8_t* __restrict__ xq,
                                           const float* __restrict__ sx, float* __restrict__ y, int row0, int nrows,
                                           int gshift, int blk, const int8_t* __restrict__ xq2 = nullptr,
                                           const float* __restrict__ sx2 = nullptr, bool tres = false) {
    const float* r = v.aux;
    const float* atbl = r + v.rows + v.cols;
    // int8 level table, built per warp: lane e < 16 converts entry e (same values as v7 / MMQ: t_phi = max|phi| / 127,
    // phi8 = rn(phi / t_phi)), then the 4 packed words are gathered by shuffles. (A per-thread loop of 16 loads and 16
    // divisions made this prologue a visible cost in the small 0.6B GEMVs.)
    const int tl = threadIdx.x & 31;
    const float lv = tl < 16 ? __ldg(atbl + tl) : 0.f;
    float tmax = fabsf(lv);
    for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, o));
    const float tphi = tmax / 127.f;
    const int q8l = tl < 16 && tphi > 0.f ? __float2int_rn(lv / tphi) : 0;
    uint32_t pk = (uint32_t)(uint8_t)(int8_t)q8l << (8 * (tl & 3));
    pk |= __shfl_xor_sync(0xffffffff, pk, 1);
    pk |= __shfl_xor_sync(0xffffffff, pk, 2);
    uint32_t t[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) t[w] = __shfl_sync(0xffffffff, pk, 4 * w);
    uint32_t tr[4] = {0, 0, 0, 0};
    const float t2 = tres ? table_residual<16>(lv, tphi, q8l, tr) : 0.f;
    const bool ssfg = v.kind == NRA_SSFG;
    __shared__ float mt[16];
    if (threadIdx.x < 16) mt[threadIdx.x] = ssfg ? atbl[16 + threadIdx.x] : 1.f;
    __syncthreads();
    const int warp = blk * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    const int il0 = warp * R;
    if (il0 >= nrows) return;
    const int KB = v.cols / 32;
    const uint32_t* rowp[R];
    const uint32_t* modp[R];
#pragma unroll
    for (int e = 0; e < R; ++e) {
        const int i = row0 + min(il0 + e, nrows - 1);   // rows past the range repeat the last one (not written)
        rowp[e] = v.words + (size_t)i * v.wpr;
        modp[e] = v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr;
    }
    float acc[R], accr[R];
#pragma unroll
    for (int e = 0; e < R; ++e) { acc[e] = 0.f; accr[e] = 0.f; }
#pragma unroll 4
    for (int b = lane; b < KB; b += 32) {
        const int4 xa = __ldg(reinterpret_cast<const int4*>(xq + (size_t)b * 32));
        const int4 xb = __ldg(reinterpret_cast<const int4*>(xq + (size_t)b * 32 + 16));
        const float s = __ldg(sx + b);
        int4 ya = make_int4(0, 0, 0, 0), yb = make_int4(0, 0, 0, 0);
        float s2 = 0.f;
        if (xq2) {   // residual activations (ATSE_DECODE_Q8_RES=1)
            ya = __ldg(reinterpret_cast<const int4*>(xq2 + (size_t)b * 32));
            yb = __ldg(reinterpret_cast<const int4*>(xq2 + (size_t)b * 32 + 16));
            s2 = __ldg(sx2 + b);
        }
#pragma unroll
        for (int e = 0; e < R; ++e) {
            const uint4 q = __ldg(reinterpret_cast<const uint4*>(rowp[e] + b * 4));
            const int l[8] = {lut16(q.x, t[0], t[1], t[2], t[3]), lut16(q.x >> 16, t[0], t[1], t[2], t[3]),
                              lut16(q.y, t[0], t[1], t[2], t[3]), lut16(q.y >> 16, t[0], t[1], t[2], t[3]),
                              lut16(q.z, t[0], t[1], t[2], t[3]), lut16(q.z >> 16, t[0], t[1], t[2], t[3]),
                              lut16(q.w, t[0], t[1], t[2], t[3]), lut16(q.w >> 16, t[0], t[1], t[2], t[3])};
            int isum = __dp4a(l[0], xa.x, 0);
            isum = __dp4a(l[1], xa.y, isum);
            isum = __dp4a(l[2], xa.z, isum);
            isum = __dp4a(l[3], xa.w, isum);
            isum = __dp4a(l[4], xb.x, isum);
            isum = __dp4a(l[5], xb.y, isum);
            isum = __dp4a(l[6], xb.z, isum);
            isum = __dp4a(l[7], xb.w, isum);
            // group of block b: b >> gshift when group / 32 is a power of two (no integer division in the loop)
            const int gi = gshift >= 0 ? (b >> gshift) : (b * 32) / v.group;
            const float mm = ssfg ? mt[getbits(modp[e], gi, 4)] : 1.f;
            if (xq2) {
                int i2 = __dp4a(l[0], ya.x, 0);
                i2 = __dp4a(l[1], ya.y, i2);
                i2 = __dp4a(l[2], ya.z, i2);
                i2 = __dp4a(l[3], ya.w, i2);
                i2 = __dp4a(l[4], yb.x, i2);
                i2 = __dp4a(l[5], yb.y, i2);
                i2 = __dp4a(l[6], yb.z, i2);
                i2 = __dp4a(l[7], yb.w, i2);
                acc[e] += mm * (s * (float)isum + s2 * (float)i2);
                if (tres) {   // residual level table: phir8 * xq1
                    const int lr[8] = {lut16(q.x, tr[0], tr[1], tr[2], tr[3]), lut16(q.x >> 16, tr[0], tr[1], tr[2], tr[3]),
                                       lut16(q.y, tr[0], tr[1], tr[2], tr[3]), lut16(q.y >> 16, tr[0], tr[1], tr[2], tr[3]),
                                       lut16(q.z, tr[0], tr[1], tr[2], tr[3]), lut16(q.z >> 16, tr[0], tr[1], tr[2], tr[3]),
                                       lut16(q.w, tr[0], tr[1], tr[2], tr[3]), lut16(q.w >> 16, tr[0], tr[1], tr[2], tr[3])};
                    int ir = __dp4a(lr[0], xa.x, 0);
                    ir = __dp4a(lr[1], xa.y, ir);
                    ir = __dp4a(lr[2], xa.z, ir);
                    ir = __dp4a(lr[3], xa.w, ir);
                    ir = __dp4a(lr[4], xb.x, ir);
                    ir = __dp4a(lr[5], xb.y, ir);
                    ir = __dp4a(lr[6], xb.z, ir);
                    ir = __dp4a(lr[7], xb.w, ir);
                    accr[e] += mm * s * (float)ir;
                }
            } else {
                acc[e] += (mm * s) * (float)isum;
            }
        }
    }
#pragma unroll
    for (int e = 0; e < R; ++e) {
        float a = acc[e], ar = accr[e];
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_xor_sync(0xffffffff, a, o);
            ar += __shfl_xor_sync(0xffffffff, ar, o);
        }
        if (lane == 0 && il0 + e < nrows) y[il0 + e] = r[row0 + il0 + e] * (tphi * a + t2 * ar);
    }
}

// b5 variant (same scheme, 32-entry int8 table). A b5 32-block is 20 bytes (not 16-byte aligned), so each lane owns
// 4 consecutive blocks (128 columns = 80 bytes = five aligned 128-bit loads); codes are unpacked 8 at a time from a
// 64-bit window, and the 32-entry table lookup is two lut16 (entries 0-15 / 16-31) plus a byte select on bit 4.
// One row per warp. Requirements: bits 5, SSF / SSFG, k % 128 == 0, SSFG group % 32 == 0, 16-byte aligned words.
__device__ __forceinline__ int lut32(uint32_t nib, uint32_t hi_spread, const uint32_t (&t)[8]) {
    const uint32_t lo = (uint32_t)lut16(nib, t[0], t[1], t[2], t[3]);
    const uint32_t hi = (uint32_t)lut16(nib, t[4], t[5], t[6], t[7]);
    return (int)__byte_perm(lo, hi, 0x3210u | (hi_spread << 2));   // byte k from hi when bit 4 of code k is set
}

template <int R>
__device__ __forceinline__ void q8_body_b5(const NraView& v, const int8_t* __restrict__ xq,
                                           const float* __restrict__ sx, float* __restrict__ y, int row0, int nrows,
                                           int gshift, int blk, const int8_t* __restrict__ xq2 = nullptr,
                                           const float* __restrict__ sx2 = nullptr) {
    const float* r = v.aux;
    const float* atbl = r + v.rows + v.cols;
    const int tl = threadIdx.x & 31;
    const float lv = __ldg(atbl + tl);                         // 32 levels: one per lane
    float tmax = fabsf(lv);
    for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, o));
    const float tphi = tmax / 127.f;
    const int q8l = tphi > 0.f ? __float2int_rn(lv / tphi) : 0;
    uint32_t pk = (uint32_t)(uint8_t)(int8_t)q8l << (8 * (tl & 3));
    pk |= __shfl_xor_sync(0xffffffff, pk, 1);
    pk |= __shfl_xor_sync(0xffffffff, pk, 2);
    uint32_t t[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) t[w] = __shfl_sync(0xffffffff, pk, 4 * w);
    const bool ssfg = v.kind == NRA_SSFG;
    __shared__ float mt[16];
    if (threadIdx.x < 16) mt[threadIdx.x] = ssfg ? atbl[32 + threadIdx.x] : 1.f;
    __syncthreads();
    const int il0 = (blk * (blockDim.x / 32) + threadIdx.x / 32) * R, lane = tl;
    if (il0 >= nrows) return;
    const uint32_t* row[R];
    const uint32_t* mods[R];
#pragma unroll
    for (int e = 0; e < R; ++e) {
        const int i = row0 + min(il0 + e, nrows - 1);   // rows past the range repeat the last one (not written)
        row[e] = v.words + (size_t)i * v.wpr;
        mods[e] = v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr;
    }
    const int NU = v.cols / 128;                               // 4-block units per row
    float acc[R];
#pragma unroll
    for (int e = 0; e < R; ++e) acc[e] = 0.f;
    for (int u = lane; u < NU; u += 32) {
        uint32_t w[R][20];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {                       // all R rows' loads issued before any decoding
            const uint4* wp = reinterpret_cast<const uint4*>(row[rr] + (size_t)u * 20);
#pragma unroll
            for (int e = 0; e < 5; ++e) {
                const uint4 q = __ldg(wp + e);
                w[rr][4 * e] = q.x; w[rr][4 * e + 1] = q.y; w[rr][4 * e + 2] = q.z; w[rr][4 * e + 3] = q.w;
            }
        }
        const int4* xp = reinterpret_cast<const int4*>(xq + (size_t)u * 128);
#pragma unroll
        for (int bb = 0; bb < 4; ++bb) {
            const int4 xa = __ldg(xp + 2 * bb), xb = __ldg(xp + 2 * bb + 1);
            const int xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const int b = 4 * u + bb;
            const float s = __ldg(sx + b);
            int ys[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float s2 = 0.f;
            if (xq2) {   // residual activations (ATSE_DECODE_Q8_RES=1)
                const int4* yp = reinterpret_cast<const int4*>(xq2 + (size_t)u * 128);
                const int4 ya = __ldg(yp + 2 * bb), yb = __ldg(yp + 2 * bb + 1);
                ys[0] = ya.x; ys[1] = ya.y; ys[2] = ya.z; ys[3] = ya.w;
                ys[4] = yb.x; ys[5] = yb.y; ys[6] = yb.z; ys[7] = yb.w;
                s2 = __ldg(sx2 + b);
            }
            const int gi = gshift >= 0 ? (b >> gshift) : (b * 32) / v.group;
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                int isum = 0, i2 = 0;
#pragma unroll
                for (int e = 0; e < 4; ++e) {                  // 8 codes = 40 bits at bit 160 bb + 40 e
                    const int bit = 160 * bb + 40 * e, wi = bit >> 5, off = bit & 31;
                    const uint64_t win = ((uint64_t)w[rr][wi] | ((uint64_t)w[rr][wi + 1] << 32)) >> off;
                    uint32_t n0 = 0, n1 = 0, h0 = 0, h1 = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t c0 = (uint32_t)(win >> (5 * k)) & 31u, c1 = (uint32_t)(win >> (5 * k + 20)) & 31u;
                        n0 |= (c0 & 15u) << (4 * k); h0 |= (c0 >> 4) << (4 * k);
                        n1 |= (c1 & 15u) << (4 * k); h1 |= (c1 >> 4) << (4 * k);
                    }
                    const int la = lut32(n0, h0, t), lb = lut32(n1, h1, t);
                    isum = __dp4a(la, xs[2 * e], isum);
                    isum = __dp4a(lb, xs[2 * e + 1], isum);
                    if (xq2) {
                        i2 = __dp4a(la, ys[2 * e], i2);
                        i2 = __dp4a(lb, ys[2 * e + 1], i2);
                    }
                }
                const float mm = ssfg ? mt[getbits(mods[rr], gi, 4)] : 1.f;
                if (xq2) acc[rr] += mm * (s * (float)isum + s2 * (float)i2);
                else acc[rr] += (mm * s) * (float)isum;
            }
        }
    }
#pragma unroll
    for (int e = 0; e < R; ++e) {
        float a = acc[e];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0 && il0 + e < nrows) y[il0 + e] = r[row0 + il0 + e] * tphi * a;
    }
}

// Planar b5 (NraView::planar): the b4 body plus one bit-4 word per 32-block and row. Per 4 codes: two lut16 (entries
// 0-15 / 16-31 of the 32-entry int8 table) and a byte select on the codes' bit 4 (lut32). The per-block integer sums
// equal the packed-b5 kernel's; lanes own blocks b, b + 32, ... (as b4) instead of 4 consecutive blocks, so the f32
// summation order differs (checked against the same exact emulation as every q8 kernel).
__device__ __forceinline__ uint32_t spread4(uint32_t x) {   // bits 0..3 -> bits 0, 4, 8, 12
    return (x & 1u) | ((x & 2u) << 3) | ((x & 4u) << 6) | ((x & 8u) << 9);
}

__device__ __forceinline__ void q8_body_p5(const NraView& v, const int8_t* __restrict__ xq,
                                           const float* __restrict__ sx, float* __restrict__ y, int row0, int nrows,
                                           int gshift, int blk, const int8_t* __restrict__ xq2 = nullptr,
                                           const float* __restrict__ sx2 = nullptr, bool tres = false) {
    const float* r = v.aux;
    const float* atbl = r + v.rows + v.cols;
    const int tl = threadIdx.x & 31;
    const float lv = __ldg(atbl + tl);
    float tmax = fabsf(lv);
    for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, o));
    const float tphi = tmax / 127.f;
    const int q8l = tphi > 0.f ? __float2int_rn(lv / tphi) : 0;
    uint32_t pk = (uint32_t)(uint8_t)(int8_t)q8l << (8 * (tl & 3));
    pk |= __shfl_xor_sync(0xffffffff, pk, 1);
    pk |= __shfl_xor_sync(0xffffffff, pk, 2);
    uint32_t t[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) t[w] = __shfl_sync(0xffffffff, pk, 4 * w);
    uint32_t tr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const float t2 = tres ? table_residual<32>(lv, tphi, q8l, tr) : 0.f;
    const bool ssfg = v.kind == NRA_SSFG;
    __shared__ float mt[16];
    if (threadIdx.x < 16) mt[threadIdx.x] = ssfg ? atbl[32 + threadIdx.x] : 1.f;
    __syncthreads();
    const int il = blk * (blockDim.x / 32) + threadIdx.x / 32, lane = tl;
    if (il >= nrows) return;
    const int i = row0 + il;
    const uint32_t* rowp = v.words + (size_t)i * v.wpr;
    const uint32_t* hip = rowp + v.cols / 8;
    const uint32_t* mods = v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr;
    const int KB = v.cols / 32;
    float acc = 0.f, accr = 0.f;
#pragma unroll 4
    for (int b = lane; b < KB; b += 32) {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(rowp + b * 4));
        const uint32_t hb = __ldg(hip + b);
        const int4 xa = __ldg(reinterpret_cast<const int4*>(xq + (size_t)b * 32));
        const int4 xb = __ldg(reinterpret_cast<const int4*>(xq + (size_t)b * 32 + 16));
        const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
        const int xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        int l[8];
        int isum = 0;
#pragma unroll
        for (int g = 0; g < 8; ++g) {   // codes 4g .. 4g + 3 of the block
            const uint32_t nib = g & 1 ? qw[g >> 1] >> 16 : qw[g >> 1];
            l[g] = lut32(nib, spread4((hb >> (4 * g)) & 15u), t);
            isum = __dp4a(l[g], xs[g], isum);
        }
        const int gi = gshift >= 0 ? (b >> gshift) : (b * 32) / v.group;
        const float mm = ssfg ? mt[getbits(mods, gi, 4)] : 1.f;
        if (xq2) {   // residual activations (ATSE_DECODE_Q8_RES=1)
            const int4 ya = __ldg(reinterpret_cast<const int4*>(xq2 + (size_t)b * 32));
            const int4 yb = __ldg(reinterpret_cast<const int4*>(xq2 + (size_t)b * 32 + 16));
            const int ys[8] = {ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w};
            int i2 = 0;
#pragma unroll
            for (int g = 0; g < 8; ++g) i2 = __dp4a(l[g], ys[g], i2);
            acc += mm * (__ldg(sx + b) * (float)isum + __ldg(sx2 + b) * (float)i2);
            if (tres) {   // residual level table: phir8 * xq1
                int ir = 0;
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const uint32_t nib = g & 1 ? qw[g >> 1] >> 16 : qw[g >> 1];
                    ir = __dp4a(lut32(nib, spread4((hb >> (4 * g)) & 15u), tr), xs[g], ir);
                }
                accr += mm * __ldg(sx + b) * (float)ir;
            }
        } else {
            acc += (mm * __ldg(sx + b)) * (float)isum;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, o);
        accr += __shfl_xor_sync(0xffffffff, accr, o);
    }
    if (lane == 0) y[il] = r[i] * (tphi * acc + t2 * accr);
}

__global__ void __launch_bounds__(128) k_nra_q8_gemv_p5(NraView v, const int8_t* __restrict__ xq,
                                                       const float* __restrict__ sx, float* __restrict__ y, int row0,
                                                       int nrows, int gshift, const int8_t* xq2 = nullptr,
                                                       const float* sx2 = nullptr, bool tres = false) {
    q8_body_p5(v, xq, sx, y, row0, nrows, gshift, blockIdx.x, xq2, sx2, tres);
}

template <int R>
__global__ void __launch_bounds__(128) k_nra_q8_gemv(NraView v, const int8_t* __restrict__ xq,
                                                    const float* __restrict__ sx, float* __restrict__ y, int row0,
                                                    int nrows, int gshift, const int8_t* xq2 = nullptr,
                                                    const float* sx2 = nullptr, bool tres = false) {
    q8_body_b4<R>(v, xq, sx, y, row0, nrows, gshift, blockIdx.x, xq2, sx2, tres);
}

template <int R>
__global__ void __launch_bounds__(128) k_nra_q8_gemv_b5(NraView v, const int8_t* __restrict__ xq,
                                                       const float* __restrict__ sx, float* __restrict__ y, int row0,
                                                       int nrows, int gshift, const int8_t* xq2 = nullptr,
                                                       const float* sx2 = nullptr) {
    q8_body_b5<R>(v, xq, sx, y, row0, nrows, gshift, blockIdx.x, xq2, sx2);
}

// ---- Gen 1 (opt-in ATSE_DECODE_Q8_RES=1): residual int8 activations for the q8 decode GEMVs ------------------------
// v = x * c per 32-block: xq1 = rn(v / s1), s1 = amax|v| / 127 (as k_mmq_xq), then the remainder r = v - s1 * xq1 is
// quantized the same way (xq2, s2 = amax|r| / 127, about s1 / 254). The GEMVs add s2 * sum phi8 * xq2 to each block's
// s1 * sum phi8 * xq1 (two dp4a per expanded weight word; weights read once), so the activation error drops ~127x and
// what remains is the int8 level table. Scratch per linear (16-byte aligned, k % 128 == 0):
//   xq1 [k] int8 | s1 [k/32] f32 | xq2 [k] int8 | s2 [k/32] f32   (the first half is the plain q8 layout)
// ATSE_DECODE_Q8_RES=2 also splits the int8 level table: phi ~= t1 * phi8 + t2 * phir8 (phir8 = rn((phi - t1 * phi8)
// / t2), t2 = max|phi - t1 * phi8| / 127); the b4 and planar-b5 bodies add t2 * sum phir8 * xq1 (third dp4a; the
// phir8 * xq2 term, ~1/127^2, is dropped). Packed b5 and the int8 head use the activation residual only.
// 2026-11-30: acc + p * q exactly as the m = 1 q8 GEMVs compile it, so the multi-token kernels stay bit-identical per
// token: two roundings (multiply, then add) on sm_80+ (sm_120 SASS: FMUL, FMUL, FADD), one fused multiply-add on sm_75.
__device__ __forceinline__ float q8_mt_acc(float acc, float p, float q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __fadd_rn(acc, __fmul_rn(p, q));
#else
    return __fmaf_rn(p, q, acc);
#endif
}
// ---- Gen 1 Track 2.1 (2026-11-27, speculative-decoding verify step): multi-token q8 GEMV, M = 2..8 tokens ---------
// UNTESTED (written for the 11-28 session). One row per warp; each weight block is loaded and expanded once and used
// for all M tokens. Per token the arithmetic and order are exactly those of the m = 1 kernels (q8_body_b4<1> /
// q8_body_p5 without residuals): the same table prologue, lane-owned blocks b = lane, lane + 32, ..., the same dp4a
// sequence, acc += (mm * s) * isum, the same xor-shuffle reduction and y = r * (tphi * a + 0 * 0). So token t's
// output is bit-identical to an m = 1 launch on token t's activations (the property the verify step relies on).
// Activations: the MMQ layout of nra_mmq_quant with m rows: xq [M, K] int8, then s [M, K/32] f32.
// y: [M, nrows] (row range row0 .. row0 + nrows).
template <int M, bool P5>
__global__ void __launch_bounds__(128) k_nra_q8_gemv_mt(NraView v, const int8_t* __restrict__ xq,
                                                       const float* __restrict__ sx, float* __restrict__ y, int row0,
                                                       int nrows, int gshift, int m) {
    constexpr int NT = P5 ? 32 : 16;
    const float* r = v.aux;
    const float* atbl = r + v.rows + v.cols;
    const int tl = threadIdx.x & 31;
    const float lv = tl < NT ? __ldg(atbl + tl) : 0.f;
    float tmax = fabsf(lv);
    for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, o));
    const float tphi = tmax / 127.f;
    const int q8l = tl < NT && tphi > 0.f ? __float2int_rn(lv / tphi) : 0;
    uint32_t pk = (uint32_t)(uint8_t)(int8_t)q8l << (8 * (tl & 3));
    pk |= __shfl_xor_sync(0xffffffff, pk, 1);
    pk |= __shfl_xor_sync(0xffffffff, pk, 2);
    uint32_t t[8];
#pragma unroll
    for (int w = 0; w < NT / 4; ++w) t[w] = __shfl_sync(0xffffffff, pk, 4 * w);
    const bool ssfg = v.kind == NRA_SSFG;
    __shared__ float mt[16];
    if (threadIdx.x < 16) mt[threadIdx.x] = ssfg ? atbl[NT + threadIdx.x] : 1.f;
    __syncthreads();
    const int il = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = tl;
    if (il >= nrows) return;
    const int i = row0 + il;
    const int K = v.cols, KB = K / 32;
    const uint32_t* rowp = v.words + (size_t)i * v.wpr;
    const uint32_t* hip = rowp + K / 8;   // P5: the bit-4 plane
    const uint32_t* mods = v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr;
    float acc[M];
#pragma unroll
    for (int e = 0; e < M; ++e) acc[e] = 0.f;
#pragma unroll 4
    for (int b = lane; b < KB; b += 32) {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(rowp + b * 4));
        int l[8];
        if constexpr (P5) {
            const uint32_t hb = __ldg(hip + b);
            const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const uint32_t nib = g & 1 ? qw[g >> 1] >> 16 : qw[g >> 1];
                l[g] = lut32(nib, spread4((hb >> (4 * g)) & 15u), t);
            }
        } else {
            l[0] = lut16(q.x, t[0], t[1], t[2], t[3]); l[1] = lut16(q.x >> 16, t[0], t[1], t[2], t[3]);
            l[2] = lut16(q.y, t[0], t[1], t[2], t[3]); l[3] = lut16(q.y >> 16, t[0], t[1], t[2], t[3]);
            l[4] = lut16(q.z, t[0], t[1], t[2], t[3]); l[5] = lut16(q.z >> 16, t[0], t[1], t[2], t[3]);
            l[6] = lut16(q.w, t[0], t[1], t[2], t[3]); l[7] = lut16(q.w >> 16, t[0], t[1], t[2], t[3]);
        }
        const int gi = gshift >= 0 ? (b >> gshift) : (b * 32) / v.group;
        const float mm = ssfg ? mt[getbits(mods, gi, 4)] : 1.f;
#pragma unroll
        for (int e = 0; e < M; ++e) {
            if (e >= m) break;
            const int8_t* xt = xq + (size_t)e * K;
            const int4 xa = __ldg(reinterpret_cast<const int4*>(xt + (size_t)b * 32));
            const int4 xb = __ldg(reinterpret_cast<const int4*>(xt + (size_t)b * 32 + 16));
            const float s = __ldg(sx + (size_t)e * KB + b);
            int isum = __dp4a(l[0], xa.x, 0);
            isum = __dp4a(l[1], xa.y, isum);
            isum = __dp4a(l[2], xa.z, isum);
            isum = __dp4a(l[3], xa.w, isum);
            isum = __dp4a(l[4], xb.x, isum);
            isum = __dp4a(l[5], xb.y, isum);
            isum = __dp4a(l[6], xb.z, isum);
            isum = __dp4a(l[7], xb.w, isum);
            // the m = 1 kernel's rounding per architecture (q8_mt_acc; 2026-11-30 fix)
            acc[e] = q8_mt_acc(acc[e], __fmul_rn(mm, s), (float)isum);
        }
    }
#pragma unroll
    for (int e = 0; e < M; ++e) {
        if (e >= m) break;
        float a = acc[e], ar = 0.f;
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_xor_sync(0xffffffff, a, o);
            ar += __shfl_xor_sync(0xffffffff, ar, o);
        }
        const float t2 = 0.f;
        if (lane == 0) y[(size_t)e * nrows + il] = r[i] * (tphi * a + t2 * ar);
    }
}

// 12-25 dot trellis: one row per warp, M inputs (xt[e], st[e]) of which m are used. Exact weights (int16) and int32 block sums, so a token's output does
// not depend on M. ONE: a single input multiplied inside the product (dot4 with the input byte repeated), the shape that is fastest for one token.
template <int M, bool ONE, bool F5 = false>
__device__ __forceinline__ void q8_body_dot(const NraView& v, const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                            float* __restrict__ y, int row0, int nrows, int blk, int m) {
    const float* r = v.aux;
    const float* atbl = r + v.rows + v.cols;
    __shared__ float mt[16];
    if (threadIdx.x < 16) mt[threadIdx.x] = atbl[(F5 ? 32 : 16) + threadIdx.x];
    __syncthreads();
    const int il = blk * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (il >= nrows) return;
    const int i = row0 + il, K = v.cols, KB = K / 32;
    const uint32_t* rowp = v.words + (size_t)i * v.wpr;
    const uint32_t* mods = v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr;
    float acc[M];
#pragma unroll
    for (int e = 0; e < M; ++e) acc[e] = 0.f;
#pragma unroll 4
    for (int b = lane; b < KB; b += 32) {
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(rowp + b * 4));
        const uint32_t q[4] = {qv.x, qv.y, qv.z, qv.w}, f = F5 ? __ldg(rowp + K / 8 + b) : 0u;
        const float mm = mt[getbits(mods, b, 4)];
        int pr[ONE ? 1 : 16];
        if constexpr (!ONE) {
#pragma unroll
            for (int g = 0; g < 16; ++g)
                pr[g] = (int)__byte_perm((uint32_t)__dp4a((int)dot_p<F5>(q, 2 * g, f), 0x01010101, 0),
                                         (uint32_t)__dp4a((int)dot_p<F5>(q, 2 * g + 1, f), 0x01010101, 0), 0x5410u);
        }
#pragma unroll
        for (int e = 0; e < M; ++e) {
            if (e >= m) break;
            const int8_t* xt = xq + (size_t)e * K + (size_t)b * 32;
            const int4 xa = __ldg(reinterpret_cast<const int4*>(xt)), xb = __ldg(reinterpret_cast<const int4*>(xt + 16));
            const int x[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const float s = __ldg(sx + (size_t)e * KB + b);
            int isum = 0;
            if constexpr (ONE) {
#pragma unroll
                for (int j = 0; j < 32; ++j)
                    isum = __dp4a((int)dot_p<F5>(q, j, f), (int)__byte_perm((uint32_t)x[j >> 2], 0u, 0x1111u * (j & 3)), isum);
            } else {
#pragma unroll
                for (int g = 0; g < 16; ++g)
                    isum = g & 1 ? __dp2a_hi(pr[g], x[g >> 1], isum) : __dp2a_lo(pr[g], x[g >> 1], isum);
            }
            acc[e] = q8_mt_acc(acc[e], __fmul_rn(mm, s), (float)isum);
        }
    }
#pragma unroll
    for (int e = 0; e < M; ++e) {
        if (e >= m) break;
        float a = acc[e];
        for (int o = 16; o > 0; o >>= 1) a = __fadd_rn(a, __shfl_xor_sync(0xffffffff, a, o));
        if (lane == 0) y[(size_t)e * nrows + il] = __fmul_rn(r[i], __fmul_rn(DOT_S, a));
    }
}
template <int M, bool ONE, bool F5 = false>
__global__ void __launch_bounds__(128) k_nra_q8_gemv_dot(NraView v, const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                                         float* __restrict__ y, int row0, int nrows, int m) {
    q8_body_dot<M, ONE, F5>(v, xq, sx, y, row0, nrows, blockIdx.x, m);
}

}  // namespace
// Per-call override of ATSE_DECODE_Q8_RES (atse_cuda_q8_res_override; -1 = use the variable). Host-side state read
// when a q8 kernel is launched (or captured), so the engine can enable the residual for some linear roles only.
int atse_q8_res_override_level = -1;
int atse_mmq_res_override_on = -1;   // Gen 1 (2026-11-26): per-call MMQ residual-table override, see mmq_res_table
int atse_mmq_actres_override_on = -1;   // Gen 1 (2026-11-27): per-call MMQ residual-activation override
int atse_mmq_kernel_override = -1;   // 2026-11-30 (MMQ rewrite step 1): per-call mmq_wm_choice override, tests only
namespace {
int q8_res_choice() {
    static const int r = [] {
        const char* e = getenv("ATSE_DECODE_Q8_RES");
        return e && e[0] == '2' ? 2 : (e && e[0] == '1' ? 1 : 0);
    }();
    return atse_q8_res_override_level >= 0 ? atse_q8_res_override_level : r;
}


__device__ __forceinline__ void xq_res_one(float v, bool ok, int8_t* xq, float* sx, int8_t* xq2, float* sx2, int e) {
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    const float s1 = a / 127.f;
    const int q1 = s1 > 0.f ? __float2int_rn(v / s1) : 0;
    const float rres = v - s1 * (float)q1;
    float a2 = fabsf(rres);
    for (int o = 16; o > 0; o >>= 1) a2 = fmaxf(a2, __shfl_xor_sync(0xffffffff, a2, o));
    const float s2 = a2 / 127.f;
    if (ok) {
        xq[e] = (int8_t)q1;
        xq2[e] = (int8_t)(s2 > 0.f ? __float2int_rn(rres / s2) : 0);
        if ((threadIdx.x & 31) == 0) { sx[e >> 5] = s1; sx2[e >> 5] = s2; }
    }
}

__global__ void k_xq_res(const float* __restrict__ x, const float* __restrict__ c, int8_t* __restrict__ base, int K) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;   // one warp = one 32-block
    const bool ok = e < K;
    const float v = ok ? __ldg(x + e) * __ldg(c + e) : 0.f;
    int8_t* xq = base;
    float* sx = reinterpret_cast<float*>(base + K);
    int8_t* xq2 = base + K + K / 8;
    float* sx2 = reinterpret_cast<float*>(xq2 + K);
    xq_res_one(v, ok, xq, sx, xq2, sx2, e);
}

// ---- Gen 1 D3 (opt-in ATSE_DECODE_FUSE=1 with ATSE_DECODE=q8): projections sharing x in two launches -------------
// q/k/v (or gate/up) of one layer are separate NRA tensors, each with its own column scales c, so they cannot be
// one matrix. Here one launch quantizes x * c_p for every part (grid.y = part; same arithmetic as k_mmq_xq), and one
// GEMV launch covers the rows of all parts: CTA b belongs to the part whose block range contains b (every part's
// row count is a multiple of the 4 rows per CTA, checked by the entry point), and runs the unchanged single-part body,
// so each output is bit-identical to the separate launches. Removes 2 * (parts - 1) launches and the tails of the
// small k / v GEMVs.
constexpr int Q8_MAX_PARTS = 3;
struct Q8Parts {
    NraView v[Q8_MAX_PARTS];
    const int8_t* xq[Q8_MAX_PARTS];
    float* y[Q8_MAX_PARTS];
    int blk0[Q8_MAX_PARTS + 1];   // first CTA of each part
    int gshift[Q8_MAX_PARTS];
    int n;
};

__global__ void k_mmq_xq_parts(const float* __restrict__ x, Q8Parts P, int K, int res) {
    const int p = blockIdx.y;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const float* c = P.v[p].aux + P.v[p].rows;
    int8_t* xq = const_cast<int8_t*>(P.xq[p]);
    float* sx = reinterpret_cast<float*>(xq + K);
    if (res) {   // residual layout (see q8_res_choice)
        const float vr = e < K ? __ldg(x + e) * __ldg(c + e) : 0.f;
        int8_t* xq2 = xq + K + K / 8;
        xq_res_one(vr, e < K, xq, sx, xq2, reinterpret_cast<float*>(xq2 + K), e);
        return;
    }
    const float v = e < K ? __ldg(x + e) * __ldg(c + e) : 0.f;
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    const float s = a / 127.f;
    if (e < K) {
        xq[e] = (int8_t)__float2int_rn(s > 0.f ? v / s : 0.f);
        if ((threadIdx.x & 31) == 0) sx[e >> 5] = s;
    }
}

template <int B, int R>
__global__ void __launch_bounds__(128) k_nra_q8_gemv_parts(Q8Parts P, int K, int res) {
    int p = 0;
    while (p + 1 < P.n && (int)blockIdx.x >= P.blk0[p + 1]) ++p;
    const int8_t* xq = P.xq[p];
    const float* sx = reinterpret_cast<const float*>(xq + K);
    const int8_t* xq2 = res ? xq + K + K / 8 : nullptr;
    const float* sx2 = res ? reinterpret_cast<const float*>(xq2 + K) : nullptr;
    if (B == 8 || (B == 9 && P.v[p].dot && P.v[p].bits == 4))   // dot trellis (8; 10 with 5 bits), any mix with b4 and planar b5 (9); no residual activations
        q8_body_dot<1, true>(P.v[p], xq, sx, P.y[p], 0, P.v[p].rows, blockIdx.x - P.blk0[p], 1);
    else if (B == 10 || (B == 9 && P.v[p].dot))
        q8_body_dot<1, true, true>(P.v[p], xq, sx, P.y[p], 0, P.v[p].rows, blockIdx.x - P.blk0[p], 1);
    else if (B == 6 || ((B == 7 || B == 9) && P.v[p].planar))   // B = 7 (mixed specs): the body is chosen per part (uniform per CTA)
        q8_body_p5(P.v[p], xq, sx, P.y[p], 0, P.v[p].rows, P.gshift[p], blockIdx.x - P.blk0[p], xq2, sx2, res == 2);
    else if (B == 5) q8_body_b5<R>(P.v[p], xq, sx, P.y[p], 0, P.v[p].rows, P.gshift[p], blockIdx.x - P.blk0[p], xq2, sx2);
    else q8_body_b4<1>(P.v[p], xq, sx, P.y[p], 0, P.v[p].rows, P.gshift[p], blockIdx.x - P.blk0[p], xq2, sx2, res == 2);
}

// Rows per warp of k_nra_q8_gemv: ATSE_DECODE_Q8_R = 1 | 2 | 4 (default 1). Read once per process (A/B runs).
int q8_rows_choice() {
    static const int r = [] {
        const char* s = getenv("ATSE_DECODE_Q8_R");
        if (s && s[0] == '2') return 2;
        if (s && s[0] == '4') return 4;
        return 1;
    }();
    return r;
}

// ---- Gen 1 (after Phase 4): vectorized SBE kernels -------------------------------------------
// SBE: w_ij = c_j * sum_t alpha_it * s_ijt, s in {-1, +1} (bit 1 = +1), planes K x rows x cols/32.
//   y_i = sum_t alpha_it * sum_j s_ijt * (c_j * x_j)
// Lanes take the 32 consecutive columns of one plane word (coalesced c / x loads). Each lane
// first loads 32 consecutive words of every plane (coalesced, 128 bytes per plane), then the
// warp walks them with __shfl_sync, so the plane words are read once per row with full
// coalescing. Per weight and plane: one shift / and, one sign xor, one add; the alpha
// multiplies happen once per row and plane (lane-local, before the single warp reduction).
// The summation order differs from the canonical per-element order (c_j * sum_t(+-alpha_t)),
// so results agree with the CPU product within the floating-point bound, not bit for bit.
// The dequant kernel keeps the canonical order exactly (bit-identical bf16, as v3 dequant).
// ATSE_NRA_KERNEL=generic restores the per-element generic SBE kernels for A/B runs.
__device__ __forceinline__ float sbe_signed(float val, uint32_t word, int lane) {
    // bit 1 -> +val, bit 0 -> -val
    return __int_as_float(__float_as_int(val) ^ static_cast<int>(((~word >> lane) & 1u) << 31));
}

// XC = true: x already holds c_j * x_j (single token, k_nra_xc scratch); otherwise c is applied here.
template <int KP, int MT, bool XC>
__global__ void k_sbe_gemv(NraView v, const float* __restrict__ x, float* __restrict__ y, int m_total) {
    const int warps = blockDim.x / 32;
    const int i = blockIdx.x * warps + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (i >= v.rows) return;
    const int K = v.cols, W = v.wpr;
    const float* c = v.aux;
    const float* alpha = v.aux + K + (size_t)i * KP;
    for (int m0 = 0; m0 < m_total; m0 += MT) {
        float acc[MT][KP];
#pragma unroll
        for (int tk = 0; tk < MT; ++tk)
#pragma unroll
            for (int t = 0; t < KP; ++t) acc[tk][t] = 0.f;
        for (int wb = 0; wb < W; wb += 32) {
            const int nw = W - wb < 32 ? W - wb : 32;   // warp-uniform
            uint32_t pw[KP];
#pragma unroll
            for (int t = 0; t < KP; ++t)
                pw[t] = lane < nw ? __ldg(v.words + ((size_t)t * v.rows + i) * W + wb + lane) : 0u;
            for (int ww = 0; ww < nw; ++ww) {
                const int j = (wb + ww) * 32 + lane;
                uint32_t word[KP];
#pragma unroll
                for (int t = 0; t < KP; ++t) word[t] = __shfl_sync(0xffffffff, pw[t], ww);
                const float cj = XC ? 1.f : __ldg(c + j);
#pragma unroll
                for (int tk = 0; tk < MT; ++tk) {
                    if (m0 + tk < m_total) {
                        const float xv = __ldg(x + (uint64_t)(m0 + tk) * K + j);
                        const float xcj = XC ? xv : cj * xv;
#pragma unroll
                        for (int t = 0; t < KP; ++t) acc[tk][t] += sbe_signed(xcj, word[t], lane);
                    }
                }
            }
        }
#pragma unroll
        for (int tk = 0; tk < MT; ++tk) {
            float a = 0.f;
#pragma unroll
            for (int t = 0; t < KP; ++t) a += alpha[t] * acc[tk][t];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0 && m0 + tk < m_total) y[(uint64_t)(m0 + tk) * v.rows + i] = a;
        }
    }
}

// 8 consecutive columns per thread; canonical order (lv = sum_t +-alpha_t from 0, then c_j * lv).
template <int KP>
__global__ void k_sbe_dequant_vec(NraView v, __nv_bfloat16* __restrict__ out, int row0, int nrows) {
    const int c8 = v.cols / 8;
    const uint64_t n8 = (uint64_t)nrows * c8;
    const float* c = v.aux;
    for (uint64_t e = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; e < n8; e += (uint64_t)gridDim.x * blockDim.x) {
        const int li = (int)(e / c8), c0 = (int)(e % c8) * 8, i = row0 + li;
        const float* alpha = v.aux + v.cols + (size_t)i * KP;
        uint32_t bits8[KP];
        float al[KP];
#pragma unroll
        for (int t = 0; t < KP; ++t) {
            bits8[t] = v.words[((size_t)t * v.rows + i) * v.wpr + (c0 >> 5)] >> (c0 & 31);
            al[t] = alpha[t];
        }
        __align__(16) __nv_bfloat16 o[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            float lv = 0.f;
#pragma unroll
            for (int t = 0; t < KP; ++t) lv += ((bits8[t] >> u) & 1u) ? al[t] : -al[t];
            o[u] = __float2bfloat16(c[c0 + u] * lv);
        }
        *reinterpret_cast<uint4*>(out + (uint64_t)li * v.cols + c0) = *reinterpret_cast<const uint4*>(o);
    }
}

bool sbe_fast_ok(const NraView& v) { return v.kind == NRA_SBE && v.bits >= 1 && v.bits <= 4 && nra_kernel_choice() != 0; }

template <int MT, bool XC>
void launch_sbe_gemv(const NraView& v, cudaStream_t st, const float* x, float* y, int m) {
    const int warps = 4;
    const dim3 grid((v.rows + warps - 1) / warps);
    if (v.bits == 1) k_sbe_gemv<1, MT, XC><<<grid, warps * 32, 0, st>>>(v, x, y, m);
    else if (v.bits == 2) k_sbe_gemv<2, MT, XC><<<grid, warps * 32, 0, st>>>(v, x, y, m);
    else if (v.bits == 3) k_sbe_gemv<3, MT, XC><<<grid, warps * 32, 0, st>>>(v, x, y, m);
    else k_sbe_gemv<4, MT, XC><<<grid, warps * 32, 0, st>>>(v, x, y, m);
}

void launch_sbe_dequant(const NraView& v, cudaStream_t st, __nv_bfloat16* o, int row0, int nrows) {
    const uint64_t n8 = (uint64_t)nrows * (v.cols / 8);
    const unsigned g8 = (unsigned)((n8 + 255) / 256 < 65535 * 8 ? (n8 + 255) / 256 : 65535 * 8);
    if (v.bits == 1) k_sbe_dequant_vec<1><<<g8, 256, 0, st>>>(v, o, row0, nrows);
    else if (v.bits == 2) k_sbe_dequant_vec<2><<<g8, 256, 0, st>>>(v, o, row0, nrows);
    else if (v.bits == 3) k_sbe_dequant_vec<3><<<g8, 256, 0, st>>>(v, o, row0, nrows);
    else k_sbe_dequant_vec<4><<<g8, 256, 0, st>>>(v, o, row0, nrows);
}

// ---- Gen 1 prefill (opt-in ATSE_PREFILL=mmq): MMQ-style int8 tensor-core GEMM for SSF / SSFG b4 ---------------
// Design: docs/nra/PREFILL_MMQ_DESIGN.md (after llama.cpp ggml-cuda/mmq.cuh). APPROXIMATE, like v7 (same scheme):
//   y[t, i] = r_i * t_phi * sum_b m_ig(b) * s[t, b] * sum_{j in b} phi8[q_ij] * xq[t, j]
// with xq / s the int8 quantization of xc = x * c per 32-block of each token (s = amax / 127, round to nearest
// even), phi8 = round(phi / t_phi), t_phi = max|phi| / 127, m_ig the SSFG modifier of the block's group (1 for SSF).
// 1) k_mmq_xq: x [M, K] f32 -> xq [M, K] int8 + s [M, K/32] f32 (once per linear: c is per weight matrix).
// 2) k_nra_mmq_b4: block tile MMQ_BM weight rows x MMQ_BN tokens, 4 warps (16 rows x MMQ_BN tokens each), K in
//    stages of 128. Per stage the 4-bit codes are expanded to int8 in shared memory through the 16-entry int8 table
//    (__byte_perm, lut16: llama.cpp's get_int_from_table_16), the activation tile is copied as is, and each 32-block
//    is one int8 MMA m16n8k32 per 8 tokens (sm_80+), or the same products with dp4a in the same fragment layout
//    (sm_75 and older). The int32 result of each 32-block is scaled at once by m_ig(b) * s[t, b] and accumulated in
//    f32 (llama.cpp: int32 never spans more than one 32-block); r_i * t_phi is applied when y is written.
// Requirements (checked by the entry point): bits 4, kind SSF / SSFG, K % 128 == 0, SSFG group % 32 == 0.
// Shared-memory rows are 36 words (144 bytes, = 4 mod 32 words) so the fragment loads are bank-conflict free.
// NOT YET RUN OR TESTED (written 2026-11-24 on request, without testing).
constexpr int MMQ_BM = 64, MMQ_BN = 64, MMQ_KS = 128, MMQ_LDS = MMQ_KS / 4 + 4, MMQ_THREADS = 128;

__global__ void k_mmq_xq(const float* __restrict__ x, const float* __restrict__ c, int8_t* __restrict__ xq,
                         float* __restrict__ sx, int64_t total, int K) {
    const int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;   // one warp = one 32-block (K % 32 == 0)
    const float v = e < total ? __ldg(x + e) * __ldg(c + (int)(e % K)) : 0.f;
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    const float s = a / 127.f;
    if (e < total) {
        xq[e] = (int8_t)__float2int_rn(s > 0.f ? v / s : 0.f);
        if ((threadIdx.x & 31) == 0) sx[e >> 5] = s;
    }
}

// 2026-11-29 (ATSE_MMQ_A128=1): one int8 scale per 128-K block (one warp, 4 values per lane), written into the four
// 32-block slots so the layout [M, K / 32] stays (every MMQ kernel reads it unchanged).
__global__ void k_mmq_xq128(const float* __restrict__ x, const float* __restrict__ c, int8_t* __restrict__ xq,
                            float* __restrict__ sx, int64_t total, int K) {
    const int64_t blk = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;   // 128-block index
    const int lane = threadIdx.x & 31;
    const int64_t e0 = blk * 128 + lane * 4;
    float v[4];
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t e = e0 + j;
        v[j] = e < total ? __ldg(x + e) * __ldg(c + (int)(e % K)) : 0.f;
        a = fmaxf(a, fabsf(v[j]));
    }
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    const float s = a / 127.f;
    if (e0 < total) {
        char4 q;
        q.x = (signed char)__float2int_rn(s > 0.f ? v[0] / s : 0.f);
        q.y = (signed char)__float2int_rn(s > 0.f ? v[1] / s : 0.f);
        q.z = (signed char)__float2int_rn(s > 0.f ? v[2] / s : 0.f);
        q.w = (signed char)__float2int_rn(s > 0.f ? v[3] / s : 0.f);
        *reinterpret_cast<char4*>(xq + e0) = q;
        if (lane < 4) sx[blk * 4 + lane] = s;
    }
}

static bool mmq_a128() {
    static const bool on = [] { const char* e = getenv("ATSE_MMQ_A128"); return e && e[0] == '1'; }();
    return on;
}

__device__ __forceinline__ void mmq_mma_or_dp4a(const uint32_t* __restrict__ sa, const uint32_t* __restrict__ sb,
                                                int g, int tid, int kb, int (&cv)[4]) {
    // sa: this warp's 16 weight rows, sb: this n-tile's 8 tokens (both row-major int8, MMQ_LDS words per row).
    // Fragment layout of mma.m16n8k32 (s8): a0 (row g, k 4tid..), a1 (row g+8), a2 / a3 (k + 16); b0 (token g, k 4tid..),
    // b1 (k + 16); c0 / c1 (row g, tokens 2tid, 2tid+1), c2 / c3 (row g+8).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int w = kb * 8 + tid;
    const uint32_t a0 = sa[g * MMQ_LDS + w], a1 = sa[(g + 8) * MMQ_LDS + w];
    const uint32_t a2 = sa[g * MMQ_LDS + w + 4], a3 = sa[(g + 8) * MMQ_LDS + w + 4];
    const uint32_t b0 = sb[g * MMQ_LDS + w], b1 = sb[g * MMQ_LDS + w + 4];
    const int z = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%10,%11,%12,%13};\n"
                 : "=r"(cv[0]), "=r"(cv[1]), "=r"(cv[2]), "=r"(cv[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
#else
    const int base = kb * 8;
    for (int e = 0; e < 4; ++e) {
        const int row = g + (e >> 1) * 8, tok = tid * 2 + (e & 1);
        int s = 0;
        for (int u = 0; u < 8; ++u)
            s = __dp4a((int)sa[row * MMQ_LDS + base + u], (int)sb[tok * MMQ_LDS + base + u], s);
        cv[e] = s;
    }
#endif
}

__global__ void __launch_bounds__(MMQ_THREADS)
k_nra_mmq_b4(NraView v, const int8_t* __restrict__ xq, const float* __restrict__ sx, float* __restrict__ y,
             int M, int row0, int nrows) {
    __shared__ uint32_t sA[MMQ_BM * MMQ_LDS];
    __shared__ uint32_t sB[MMQ_BN * MMQ_LDS];
    __shared__ float sWs[MMQ_BM][MMQ_KS / 32];
    __shared__ float sSx[MMQ_BN][MMQ_KS / 32];
    __shared__ float mt[16];
    const float* r = v.aux;
    const float* atbl = r + v.rows + v.cols;
    const bool ssfg = v.kind == NRA_SSFG;
    // int8 level table in registers, as v7
    float tmax = 0.f;
    for (int e = 0; e < 16; ++e) tmax = fmaxf(tmax, fabsf(__ldg(atbl + e)));
    const float tphi = tmax / 127.f;
    uint32_t t[4];
    for (int w4 = 0; w4 < 4; ++w4) {
        uint32_t p = 0;
        for (int b = 0; b < 4; ++b) {
            const int q8 = tphi > 0.f ? __float2int_rn(__ldg(atbl + w4 * 4 + b) / tphi) : 0;
            p |= (uint32_t)(uint8_t)(int8_t)q8 << (8 * b);
        }
        t[w4] = p;
    }
    if (threadIdx.x < 16) mt[threadIdx.x] = ssfg ? atbl[16 + threadIdx.x] : 1.f;

    const int K = v.cols, KB = K / 32;
    const int i0 = row0 + blockIdx.x * MMQ_BM;          // first weight row of this tile
    const int iend = row0 + nrows;
    const int t0 = blockIdx.y * MMQ_BN;                  // first token of this tile
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tid = lane & 3;
    float acc[MMQ_BN / 8][4];
#pragma unroll
    for (int nt = 0; nt < MMQ_BN / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[nt][e] = 0.f;

    for (int k0 = 0; k0 < K; k0 += MMQ_KS) {
        __syncthreads();   // previous stage consumed (and mt written before the first stage reads it)
        // weights: MMQ_BM rows x 16 code words (8 codes each) -> 2 int8 words each
        for (int idx = threadIdx.x; idx < MMQ_BM * (MMQ_KS / 8); idx += MMQ_THREADS) {
            const int rl = idx / (MMQ_KS / 8), wcol = idx % (MMQ_KS / 8), i = i0 + rl;
            uint32_t lo = 0, hi = 0;
            if (i < iend) {
                const uint32_t q = __ldg(v.words + (size_t)i * v.wpr + (k0 >> 3) + wcol);
                lo = (uint32_t)lut16(q, t[0], t[1], t[2], t[3]);
                hi = (uint32_t)lut16(q >> 16, t[0], t[1], t[2], t[3]);
            }
            sA[rl * MMQ_LDS + wcol * 2] = lo;
            sA[rl * MMQ_LDS + wcol * 2 + 1] = hi;
        }
        // per-row block scales (the modifier of each 32-block's group; 1 for SSF)
        for (int idx = threadIdx.x; idx < MMQ_BM * (MMQ_KS / 32); idx += MMQ_THREADS) {
            const int rl = idx / (MMQ_KS / 32), b = idx % (MMQ_KS / 32), i = i0 + rl;
            float s = 0.f;
            if (i < iend) {
                if (ssfg) {
                    const uint32_t* mods = v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr;
                    s = mt[getbits(mods, (k0 + b * 32) / v.group, 4)];
                } else {
                    s = 1.f;
                }
            }
            sWs[rl][b] = s;
        }
        // activations: MMQ_BN tokens x 32 words, and their block scales
        for (int idx = threadIdx.x; idx < MMQ_BN * (MMQ_KS / 4); idx += MMQ_THREADS) {
            const int tl = idx / (MMQ_KS / 4), wcol = idx % (MMQ_KS / 4), tk = t0 + tl;
            sB[tl * MMQ_LDS + wcol] =
                tk < M ? __ldg(reinterpret_cast<const uint32_t*>(xq + (size_t)tk * K + k0) + wcol) : 0u;
        }
        for (int idx = threadIdx.x; idx < MMQ_BN * (MMQ_KS / 32); idx += MMQ_THREADS) {
            const int tl = idx / (MMQ_KS / 32), b = idx % (MMQ_KS / 32), tk = t0 + tl;
            sSx[tl][b] = tk < M ? __ldg(sx + (size_t)tk * KB + (k0 >> 5) + b) : 0.f;
        }
        __syncthreads();
        const uint32_t* sa = sA + warp * 16 * MMQ_LDS;
#pragma unroll
        for (int kb = 0; kb < MMQ_KS / 32; ++kb) {
            const float wlo = sWs[warp * 16 + g][kb], whi = sWs[warp * 16 + g + 8][kb];
#pragma unroll
            for (int nt = 0; nt < MMQ_BN / 8; ++nt) {
                int cv[4];
                mmq_mma_or_dp4a(sa, sB + nt * 8 * MMQ_LDS, g, tid, kb, cv);
                const float s0 = sSx[nt * 8 + tid * 2][kb], s1 = sSx[nt * 8 + tid * 2 + 1][kb];
                acc[nt][0] += (float)cv[0] * wlo * s0;
                acc[nt][1] += (float)cv[1] * wlo * s1;
                acc[nt][2] += (float)cv[2] * whi * s0;
                acc[nt][3] += (float)cv[3] * whi * s1;
            }
        }
    }
    // y is [M, nrows] row-major (the caller's part / row range)
#pragma unroll
    for (int nt = 0; nt < MMQ_BN / 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int i = i0 + warp * 16 + g + (e >> 1) * 8;
            const int tk = t0 + nt * 8 + tid * 2 + (e & 1);
            if (i < iend && tk < M) y[(size_t)tk * nrows + (i - row0)] = r[i] * tphi * acc[nt][e];
        }
    }
}

// MMQ variant (opt-in ATSE_MMQ_WM=2, A/B against the tested kernel above): each warp computes WM x 16 weight rows,
// so every B (token) fragment loaded from shared memory feeds WM MMAs instead of one. 4 warps, tile 64*WM rows x
// MMQ_BN tokens. Same arithmetic per output as k_nra_mmq_b4 (same int32 block sums, same scale order), so results
// are bit-identical to it. Written 2026-11-24; tested on GPU 1 (dp4a branch) only until GPU 0 is free.
// FOLD (ATSE_MMQ_WM=2f; only when every 128-K stage lies in one modifier group: SSF, or SSFG with group % 128 == 0):
// the group modifier is constant over the stage's 4 blocks, so the int32 block sums are first accumulated with the
// activation scale only (accs += cv * s_tb), and multiplied by the modifier once per stage. Not bit-identical to
// FOLD = false (a different f32 rounding order); within the same emulation bound.
template <int WM, bool FOLD>
__global__ void __launch_bounds__(MMQ_THREADS)
k_nra_mmq_b4w(NraView v, const int8_t* __restrict__ xq, const float* __restrict__ sx, float* __restrict__ y,
              int M, int row0, int nrows) {
    constexpr int BM = 4 * 16 * WM;
    __shared__ uint32_t sA[BM * MMQ_LDS];
    __shared__ uint32_t sB[MMQ_BN * MMQ_LDS];
    __shared__ float sWs[BM][MMQ_KS / 32];
    __shared__ float sSx[MMQ_BN][MMQ_KS / 32];
    __shared__ float mt[16];
    const float* r = v.aux;
    const float* atbl = r + v.rows + v.cols;
    const bool ssfg = v.kind == NRA_SSFG;
    float tmax = 0.f;
    for (int e = 0; e < 16; ++e) tmax = fmaxf(tmax, fabsf(__ldg(atbl + e)));
    const float tphi = tmax / 127.f;
    uint32_t t[4];
    for (int w4 = 0; w4 < 4; ++w4) {
        uint32_t p = 0;
        for (int b = 0; b < 4; ++b) {
            const int q8 = tphi > 0.f ? __float2int_rn(__ldg(atbl + w4 * 4 + b) / tphi) : 0;
            p |= (uint32_t)(uint8_t)(int8_t)q8 << (8 * b);
        }
        t[w4] = p;
    }
    if (threadIdx.x < 16) mt[threadIdx.x] = ssfg ? atbl[16 + threadIdx.x] : 1.f;

    const int K = v.cols, KB = K / 32;
    const int i0 = row0 + blockIdx.x * BM;
    const int iend = row0 + nrows;
    const int t0 = blockIdx.y * MMQ_BN;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tid = lane & 3;
    float acc[WM][MMQ_BN / 8][4];
#pragma unroll
    for (int a = 0; a < WM; ++a)
#pragma unroll
        for (int nt = 0; nt < MMQ_BN / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[a][nt][e] = 0.f;

    for (int k0 = 0; k0 < K; k0 += MMQ_KS) {
        __syncthreads();
        for (int idx = threadIdx.x; idx < BM * (MMQ_KS / 8); idx += MMQ_THREADS) {
            const int rl = idx / (MMQ_KS / 8), wcol = idx % (MMQ_KS / 8), i = i0 + rl;
            uint32_t lo = 0, hi = 0;
            if (i < iend) {
                const uint32_t q = __ldg(v.words + (size_t)i * v.wpr + (k0 >> 3) + wcol);
                lo = (uint32_t)lut16(q, t[0], t[1], t[2], t[3]);
                hi = (uint32_t)lut16(q >> 16, t[0], t[1], t[2], t[3]);
            }
            sA[rl * MMQ_LDS + wcol * 2] = lo;
            sA[rl * MMQ_LDS + wcol * 2 + 1] = hi;
        }
        for (int idx = threadIdx.x; idx < BM * (MMQ_KS / 32); idx += MMQ_THREADS) {
            const int rl = idx / (MMQ_KS / 32), b = idx % (MMQ_KS / 32), i = i0 + rl;
            float s = 0.f;
            if (i < iend) {
                if (ssfg) {
                    const uint32_t* mods = v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr;
                    s = mt[getbits(mods, (k0 + b * 32) / v.group, 4)];
                } else {
                    s = 1.f;
                }
            }
            sWs[rl][b] = s;
        }
        for (int idx = threadIdx.x; idx < MMQ_BN * (MMQ_KS / 4); idx += MMQ_THREADS) {
            const int tl = idx / (MMQ_KS / 4), wcol = idx % (MMQ_KS / 4), tk = t0 + tl;
            sB[tl * MMQ_LDS + wcol] =
                tk < M ? __ldg(reinterpret_cast<const uint32_t*>(xq + (size_t)tk * K + k0) + wcol) : 0u;
        }
        for (int idx = threadIdx.x; idx < MMQ_BN * (MMQ_KS / 32); idx += MMQ_THREADS) {
            const int tl = idx / (MMQ_KS / 32), b = idx % (MMQ_KS / 32), tk = t0 + tl;
            sSx[tl][b] = tk < M ? __ldg(sx + (size_t)tk * KB + (k0 >> 5) + b) : 0.f;
        }
        __syncthreads();
        const int wr0 = warp * 16 * WM;   // this warp's first row in the tile
        float accs[FOLD ? WM : 1][FOLD ? MMQ_BN / 8 : 1][4];
        (void)accs;
        if constexpr (FOLD) {
#pragma unroll
            for (int a = 0; a < WM; ++a)
#pragma unroll
                for (int nt = 0; nt < MMQ_BN / 8; ++nt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) accs[a][nt][e] = 0.f;
        }
#pragma unroll
        for (int kb = 0; kb < MMQ_KS / 32; ++kb) {
            [[maybe_unused]] float wlo[WM], whi[WM];
            if constexpr (!FOLD) {
#pragma unroll
                for (int a = 0; a < WM; ++a) {
                    wlo[a] = sWs[wr0 + a * 16 + g][kb];
                    whi[a] = sWs[wr0 + a * 16 + g + 8][kb];
                }
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const int w = kb * 8 + tid;
            uint32_t af[WM][4];
#pragma unroll
            for (int a = 0; a < WM; ++a) {
                const uint32_t* sa = sA + (wr0 + a * 16) * MMQ_LDS;
                af[a][0] = sa[g * MMQ_LDS + w];
                af[a][1] = sa[(g + 8) * MMQ_LDS + w];
                af[a][2] = sa[g * MMQ_LDS + w + 4];
                af[a][3] = sa[(g + 8) * MMQ_LDS + w + 4];
            }
#endif
#pragma unroll
            for (int nt = 0; nt < MMQ_BN / 8; ++nt) {
                const float s0 = sSx[nt * 8 + tid * 2][kb], s1 = sSx[nt * 8 + tid * 2 + 1][kb];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const uint32_t* sb = sB + nt * 8 * MMQ_LDS;
                const uint32_t b0 = sb[g * MMQ_LDS + w], b1 = sb[g * MMQ_LDS + w + 4];
                const int z = 0;
#endif
#pragma unroll
                for (int a = 0; a < WM; ++a) {
                    int cv[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                 "{%8,%9}, {%10,%11,%12,%13};\n"
                                 : "=r"(cv[0]), "=r"(cv[1]), "=r"(cv[2]), "=r"(cv[3])
                                 : "r"(af[a][0]), "r"(af[a][1]), "r"(af[a][2]), "r"(af[a][3]), "r"(b0), "r"(b1),
                                   "r"(z), "r"(z), "r"(z), "r"(z));
#else
                    mmq_mma_or_dp4a(sA + (wr0 + a * 16) * MMQ_LDS, sB + nt * 8 * MMQ_LDS, g, tid, kb, cv);
#endif
                    if constexpr (FOLD) {
                        accs[a][nt][0] += (float)cv[0] * s0;
                        accs[a][nt][1] += (float)cv[1] * s1;
                        accs[a][nt][2] += (float)cv[2] * s0;
                        accs[a][nt][3] += (float)cv[3] * s1;
                    } else {
                        acc[a][nt][0] += (float)cv[0] * wlo[a] * s0;
                        acc[a][nt][1] += (float)cv[1] * wlo[a] * s1;
                        acc[a][nt][2] += (float)cv[2] * whi[a] * s0;
                        acc[a][nt][3] += (float)cv[3] * whi[a] * s1;
                    }
                }
            }
        }
        if constexpr (FOLD) {   // the stage's modifier (block 0's; equal for all 4 blocks by the FOLD condition)
#pragma unroll
            for (int a = 0; a < WM; ++a) {
                const float wl = sWs[wr0 + a * 16 + g][0], wh = sWs[wr0 + a * 16 + g + 8][0];
#pragma unroll
                for (int nt = 0; nt < MMQ_BN / 8; ++nt) {
                    acc[a][nt][0] += accs[a][nt][0] * wl;
                    acc[a][nt][1] += accs[a][nt][1] * wl;
                    acc[a][nt][2] += accs[a][nt][2] * wh;
                    acc[a][nt][3] += accs[a][nt][3] * wh;
                }
            }
        }
    }
#pragma unroll
    for (int a = 0; a < WM; ++a) {
#pragma unroll
        for (int nt = 0; nt < MMQ_BN / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = i0 + warp * 16 * WM + a * 16 + g + (e >> 1) * 8;
                const int tk = t0 + nt * 8 + tid * 2 + (e & 1);
                if (i < iend && tk < M) y[(size_t)tk * nrows + (i - row0)] = r[i] * tphi * acc[a][nt][e];
            }
        }
    }
}

// Register-prefetch copy of k_nra_mmq_b4w (ATSE_MMQ_WM=2p / 2fp): the same arithmetic in the same order, so the
// same results; only the global loads of stage k+1 are issued before stage k's MMAs. Written 2026-11-24; tested on
// GPU 1 (dp4a) only until GPU 0 is free.
template <int WM, bool FOLD>
__global__ void __launch_bounds__(MMQ_THREADS)
k_nra_mmq_b4p(NraView v, const int8_t* __restrict__ xq, const float* __restrict__ sx, float* __restrict__ y,
              int M, int row0, int nrows) {
    constexpr int BM = 4 * 16 * WM;
    __shared__ uint32_t sA[BM * MMQ_LDS];
    __shared__ uint32_t sB[MMQ_BN * MMQ_LDS];
    __shared__ float sWs[BM][MMQ_KS / 32];
    __shared__ float sSx[MMQ_BN][MMQ_KS / 32];
    __shared__ float mt[16];
    const float* r = v.aux;
    const float* atbl = r + v.rows + v.cols;
    const bool ssfg = v.kind == NRA_SSFG;
    float tmax = 0.f;
    for (int e = 0; e < 16; ++e) tmax = fmaxf(tmax, fabsf(__ldg(atbl + e)));
    const float tphi = tmax / 127.f;
    uint32_t t[4];
    for (int w4 = 0; w4 < 4; ++w4) {
        uint32_t p = 0;
        for (int b = 0; b < 4; ++b) {
            const int q8 = tphi > 0.f ? __float2int_rn(__ldg(atbl + w4 * 4 + b) / tphi) : 0;
            p |= (uint32_t)(uint8_t)(int8_t)q8 << (8 * b);
        }
        t[w4] = p;
    }
    if (threadIdx.x < 16) mt[threadIdx.x] = ssfg ? atbl[16 + threadIdx.x] : 1.f;

    const int K = v.cols, KB = K / 32;
    const int i0 = row0 + blockIdx.x * BM;
    const int iend = row0 + nrows;
    const int t0 = blockIdx.y * MMQ_BN;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tid = lane & 3;
    float acc[WM][MMQ_BN / 8][4];
#pragma unroll
    for (int a = 0; a < WM; ++a)
#pragma unroll
        for (int nt = 0; nt < MMQ_BN / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[a][nt][e] = 0.f;

    // Register prefetch: the next stage's global data (raw code words, modifier indices, activation words and
    // scales) is loaded into registers before the current stage is computed, so its latency overlaps the MMAs.
    // Shared memory stays single-buffered; codes are expanded through lut16 when stored.
    constexpr int NA = BM * (MMQ_KS / 8) / MMQ_THREADS;      // code words per thread
    constexpr int NW = BM * (MMQ_KS / 32) / MMQ_THREADS;     // row block scales per thread
    constexpr int NB = MMQ_BN * (MMQ_KS / 4) / MMQ_THREADS;  // activation words per thread
    constexpr int NS = MMQ_BN * (MMQ_KS / 32) / MMQ_THREADS; // activation block scales per thread
    static_assert(NA * MMQ_THREADS == BM * (MMQ_KS / 8) && NW * MMQ_THREADS == BM * (MMQ_KS / 32) &&
                  NB * MMQ_THREADS == MMQ_BN * (MMQ_KS / 4) && NS * MMQ_THREADS == MMQ_BN * (MMQ_KS / 32),
                  "tile sizes must divide evenly among the threads");
    uint32_t rq[NA], rb[NB];
    int rm[NW];
    float rs[NS];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int u = 0; u < NA; ++u) {
            const int idx = threadIdx.x + u * MMQ_THREADS;
            const int rl = idx / (MMQ_KS / 8), wcol = idx % (MMQ_KS / 8), i = i0 + rl;
            rq[u] = i < iend ? __ldg(v.words + (size_t)i * v.wpr + (k0 >> 3) + wcol) : 0u;
        }
#pragma unroll
        for (int u = 0; u < NW; ++u) {
            const int idx = threadIdx.x + u * MMQ_THREADS;
            const int rl = idx / (MMQ_KS / 32), b = idx % (MMQ_KS / 32), i = i0 + rl;
            if (i >= iend) {
                rm[u] = -1;                                   // scale 0 (row outside the range)
            } else if (ssfg) {
                const uint32_t* mods = v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr;
                rm[u] = (int)getbits(mods, (k0 + b * 32) / v.group, 4);
            } else {
                rm[u] = 16;                                   // scale 1 (SSF)
            }
        }
#pragma unroll
        for (int u = 0; u < NB; ++u) {
            const int idx = threadIdx.x + u * MMQ_THREADS;
            const int tl = idx / (MMQ_KS / 4), wcol = idx % (MMQ_KS / 4), tk = t0 + tl;
            rb[u] = tk < M ? __ldg(reinterpret_cast<const uint32_t*>(xq + (size_t)tk * K + k0) + wcol) : 0u;
        }
#pragma unroll
        for (int u = 0; u < NS; ++u) {
            const int idx = threadIdx.x + u * MMQ_THREADS;
            const int tl = idx / (MMQ_KS / 32), b = idx % (MMQ_KS / 32), tk = t0 + tl;
            rs[u] = tk < M ? __ldg(sx + (size_t)tk * KB + (k0 >> 5) + b) : 0.f;
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int u = 0; u < NA; ++u) {
            const int idx = threadIdx.x + u * MMQ_THREADS;
            const int rl = idx / (MMQ_KS / 8), wcol = idx % (MMQ_KS / 8);
            sA[rl * MMQ_LDS + wcol * 2] = (uint32_t)lut16(rq[u], t[0], t[1], t[2], t[3]);
            sA[rl * MMQ_LDS + wcol * 2 + 1] = (uint32_t)lut16(rq[u] >> 16, t[0], t[1], t[2], t[3]);
        }
#pragma unroll
        for (int u = 0; u < NW; ++u) {
            const int idx = threadIdx.x + u * MMQ_THREADS;
            sWs[idx / (MMQ_KS / 32)][idx % (MMQ_KS / 32)] = rm[u] < 0 ? 0.f : (rm[u] == 16 ? 1.f : mt[rm[u]]);
        }
#pragma unroll
        for (int u = 0; u < NB; ++u) {
            const int idx = threadIdx.x + u * MMQ_THREADS;
            sB[(idx / (MMQ_KS / 4)) * MMQ_LDS + idx % (MMQ_KS / 4)] = rb[u];
        }
#pragma unroll
        for (int u = 0; u < NS; ++u) {
            const int idx = threadIdx.x + u * MMQ_THREADS;
            sSx[idx / (MMQ_KS / 32)][idx % (MMQ_KS / 32)] = rs[u];
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < K; k0 += MMQ_KS) {
        __syncthreads();   // previous stage consumed; mt visible
        store();
        if (k0 + MMQ_KS < K) fetch(k0 + MMQ_KS);   // in flight during this stage's MMAs
        __syncthreads();
        const int wr0 = warp * 16 * WM;   // this warp's first row in the tile
        float accs[FOLD ? WM : 1][FOLD ? MMQ_BN / 8 : 1][4];
        (void)accs;
        if constexpr (FOLD) {
#pragma unroll
            for (int a = 0; a < WM; ++a)
#pragma unroll
                for (int nt = 0; nt < MMQ_BN / 8; ++nt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) accs[a][nt][e] = 0.f;
        }
#pragma unroll
        for (int kb = 0; kb < MMQ_KS / 32; ++kb) {
            [[maybe_unused]] float wlo[WM], whi[WM];
            if constexpr (!FOLD) {
#pragma unroll
                for (int a = 0; a < WM; ++a) {
                    wlo[a] = sWs[wr0 + a * 16 + g][kb];
                    whi[a] = sWs[wr0 + a * 16 + g + 8][kb];
                }
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const int w = kb * 8 + tid;
            uint32_t af[WM][4];
#pragma unroll
            for (int a = 0; a < WM; ++a) {
                const uint32_t* sa = sA + (wr0 + a * 16) * MMQ_LDS;
                af[a][0] = sa[g * MMQ_LDS + w];
                af[a][1] = sa[(g + 8) * MMQ_LDS + w];
                af[a][2] = sa[g * MMQ_LDS + w + 4];
                af[a][3] = sa[(g + 8) * MMQ_LDS + w + 4];
            }
#endif
#pragma unroll
            for (int nt = 0; nt < MMQ_BN / 8; ++nt) {
                const float s0 = sSx[nt * 8 + tid * 2][kb], s1 = sSx[nt * 8 + tid * 2 + 1][kb];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const uint32_t* sb = sB + nt * 8 * MMQ_LDS;
                const uint32_t b0 = sb[g * MMQ_LDS + w], b1 = sb[g * MMQ_LDS + w + 4];
                const int z = 0;
#endif
#pragma unroll
                for (int a = 0; a < WM; ++a) {
                    int cv[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                 "{%8,%9}, {%10,%11,%12,%13};\n"
                                 : "=r"(cv[0]), "=r"(cv[1]), "=r"(cv[2]), "=r"(cv[3])
                                 : "r"(af[a][0]), "r"(af[a][1]), "r"(af[a][2]), "r"(af[a][3]), "r"(b0), "r"(b1),
                                   "r"(z), "r"(z), "r"(z), "r"(z));
#else
                    mmq_mma_or_dp4a(sA + (wr0 + a * 16) * MMQ_LDS, sB + nt * 8 * MMQ_LDS, g, tid, kb, cv);
#endif
                    if constexpr (FOLD) {
                        accs[a][nt][0] += (float)cv[0] * s0;
                        accs[a][nt][1] += (float)cv[1] * s1;
                        accs[a][nt][2] += (float)cv[2] * s0;
                        accs[a][nt][3] += (float)cv[3] * s1;
                    } else {
                        acc[a][nt][0] += (float)cv[0] * wlo[a] * s0;
                        acc[a][nt][1] += (float)cv[1] * wlo[a] * s1;
                        acc[a][nt][2] += (float)cv[2] * whi[a] * s0;
                        acc[a][nt][3] += (float)cv[3] * whi[a] * s1;
                    }
                }
            }
        }
        if constexpr (FOLD) {   // the stage's modifier (block 0's; equal for all 4 blocks by the FOLD condition)
#pragma unroll
            for (int a = 0; a < WM; ++a) {
                const float wl = sWs[wr0 + a * 16 + g][0], wh = sWs[wr0 + a * 16 + g + 8][0];
#pragma unroll
                for (int nt = 0; nt < MMQ_BN / 8; ++nt) {
                    acc[a][nt][0] += accs[a][nt][0] * wl;
                    acc[a][nt][1] += accs[a][nt][1] * wl;
                    acc[a][nt][2] += accs[a][nt][2] * wh;
                    acc[a][nt][3] += accs[a][nt][3] * wh;
                }
            }
        }
    }
#pragma unroll
    for (int a = 0; a < WM; ++a) {
#pragma unroll
        for (int nt = 0; nt < MMQ_BN / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = i0 + warp * 16 * WM + a * 16 + g + (e >> 1) * 8;
                const int tk = t0 + nt * 8 + tid * 2 + (e & 1);
                if (i < iend && tk < M) y[(size_t)tk * nrows + (i - row0)] = r[i] * tphi * acc[a][nt][e];
            }
        }
    }
}

// ---- Gen 1 (opt-in ATSE_MMQ_WM=2c): cp.async double-buffered MMQ, raw 4-bit codes in shared memory -------------------
// As llama.cpp's mmq: each 128-column stage of the weight tile is copied RAW (4-bit codes, 64 bytes per row) and the
// int8 activation tile is copied as is, both with 16-byte cp.async into one of two shared-memory stages; stage s + 1
// is in flight while stage s is computed. The codes are expanded to int8 (lut16) only when the MMA A fragments are
// loaded, so there is no expand-and-store pass. Per-row block scales (the SSFG modifier) come from global memory per
// stage. Same per-element arithmetic and the same accumulation order as k_nra_mmq_b4w<WM, false> (non-folded).
// Requires (entry point): bits 4, SSF / SSFG, K % 128 == 0, 16-byte aligned words / activations (K % 32 == 0).
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    const int n = valid ? 16 : 0;   // src-size 0: zero fill
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(n));
#else
    *reinterpret_cast<uint4*>(smem) = valid ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0, 0, 0, 0);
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

constexpr int MMQC_LQ = MMQ_KS / 8 + 4;   // raw code words per shared row (16 + 4 pad)

// P5 = true: planar b5 (NraView::planar; GPU kinds 9 / 10): the 4-bit plane has the b4 code layout, so the same raw
// copy applies; each row's stage also copies its 4 bit-4 words (one 16-byte chunk), and the A fragments use the
// 32-entry int8 table (lut32). Same per-element arithmetic as the scheme's emulation (b5 table).
// SA = true (Gen 1, 2026-11-26, opt-in ATSE_MMQ_WM=2d): when the row scale is constant over the 128-K stage (SSF, or
// SSFG with group % 128 == 0), each 32-K block adds cv * s_x into a stage accumulator and the row scale is applied
// once per stage (cvt + FFMA per block instead of cvt + FMUL + FFMA). Same products; float summation order differs.
// DG (Gen 1, 2026-11-26, timing diagnostic for examples/mmq_bench only, ATSE_MMQ_DIAG; results are WRONG):
//   1 = no global loads after the first two stages (compute on stale tiles): the time without memory traffic;
//   2 = the float epilogue replaced by an integer add per element: the time without the per-32 scaling;
//   3 = both.
// TR (Gen 1, 2026-11-26, opt-in ATSE_MMQ_RES=1): residual int8 level table. Each level phi_e = tphi * (q8_e + qr_e / 128)
// with qr_e = rn(128 * (phi_e - tphi * q8_e) / tphi) (|qr| <= 64), i.e. the table step drops from tphi to tphi / 128.
// A second IMMA with the residual fragments gives cvr; cv * 128 + cvr is the exact int32 dot product with the combined
// table (|.| <= 66 M), so the float epilogue is unchanged and the output scale becomes tphi / 128.
// TRL (with TR, opt-in ATSE_MMQ_RES_LOOP=a, sm_80+): row sub-tile outer, token tiles inner, so only one sub-tile's
// main + residual fragments (8 registers) are live instead of all WM (16); the activation fragments are re-read per
// sub-tile. Same products and the same per-element accumulation order.
// TRL = 2 (ATSE_MMQ_RES_LOOP=s): as 1, and the main / residual int8 tables live in shared memory and are loaded into
// registers only around their own fragment lookups, so one table is live at a time (b5: 8 instead of 16 registers).
// A1 (2026-11-29, opt-in ATSE_MMQ_A128=1; needs a row scale constant over the stage): the activations carry one
// scale per 128-K stage (k_mmq_xq128 writes it into the four 32-block slots), so the four MMAs of a stage add up in
// int32 and the float epilogue runs once per stage instead of once per 32-block (MMQ_OPT_PHASE2: the per-32 epilogue
// is ~25% of the kernel time). The activation rounding differs (128-wide blocks): a quality-checked mode.
template <int WM, bool P5, bool SA = false, bool TF = false, int DG = 0, bool TR = false, int TRL = 0, bool AR = false,
          bool A1 = false, int BNO = 0, bool DOT = false>
__global__ void __launch_bounds__(MMQ_THREADS)
k_nra_mmq_b4c(NraView v, const int8_t* __restrict__ xq, const float* __restrict__ sx, float* __restrict__ y,
              int M, int row0, int nrows) {
    constexpr int BM = 4 * 16 * WM;
    constexpr int NT = P5 ? 32 : 16;   // table entries
    constexpr int BNK = BNO ? BNO : (AR || A1) ? 32 : MMQ_BN;   // BNO (M1.5): token tile sized to the batch   // token tile (AR: 32, so both activation sets fit; A1: 32, so the int32
                                                   // stage accumulators fit the registers without spills)
    __shared__ __align__(16) uint32_t sQ[2][BM * MMQC_LQ];
    __shared__ __align__(16) uint32_t sH[2][P5 ? BM * 4 : 4];
    __shared__ __align__(16) uint32_t sB[2][BNK * MMQ_LDS];
    __shared__ __align__(16) uint32_t sB2[AR ? 2 : 1][AR ? BNK * MMQ_LDS : 4];   // AR: residual activations q2
    __shared__ __align__(16) float sSx[2][BNK][MMQ_KS / 32];
    __shared__ float mt[16];
    __shared__ uint32_t sTab[2][NT / 4];   // TRL == 2: main and residual int8 tables, re-read around their lookups
    const float* r = v.aux;
    const float* atbl = r + v.rows + v.cols;
    const bool ssfg = v.kind == NRA_SSFG;
    float tmax = 0.f;
    if constexpr (!DOT)
        for (int e = 0; e < NT; ++e) tmax = fmaxf(tmax, fabsf(__ldg(atbl + e)));
    const float tphi = DOT ? 4.f * DOT_S : tmax / 127.f;   // DOT: weights rounded to 8 bits, one unit = 4 of the sum
    uint32_t t[NT / 4];
    for (int w4 = 0; w4 < (DOT ? 0 : NT / 4); ++w4) {
        uint32_t p = 0;
        for (int b = 0; b < 4; ++b) {
            const int q8 = tphi > 0.f ? __float2int_rn(__ldg(atbl + w4 * 4 + b) / tphi) : 0;
            p |= (uint32_t)(uint8_t)(int8_t)q8 << (8 * b);
        }
        t[w4] = p;
    }
    uint32_t tr[NT / 4];   // used only with TR (dead otherwise)
    if constexpr (TR) {
        for (int w4 = 0; w4 < NT / 4; ++w4) {
            uint32_t p = 0;
            for (int b = 0; b < 4; ++b) {
                const float lv = __ldg(atbl + w4 * 4 + b);
                const int q8 = tphi > 0.f ? __float2int_rn(lv / tphi) : 0;
                const float err = lv - tphi * (float)q8;
                int qr = tphi > 0.f ? __float2int_rn(err / (tphi * (1.f / 128.f))) : 0;
                qr = max(-127, min(127, qr));
                p |= (uint32_t)(uint8_t)(int8_t)qr << (8 * b);
            }
            tr[w4] = p;
        }
    }
    if (threadIdx.x < 16) mt[threadIdx.x] = ssfg ? atbl[NT + threadIdx.x] : 1.f;
    if constexpr (TR && TRL == 2) {
        if (threadIdx.x < NT / 4) {
            sTab[0][threadIdx.x] = t[threadIdx.x];
            sTab[1][threadIdx.x] = tr[threadIdx.x];
        }
    }

    const int K = v.cols, KB = K / 32;
    // TF (opt-in ATSE_MMQ_ORDER=tok): token tiles on blockIdx.x (fastest), so consecutive blocks share the same
    // weight rows and each weight tile is read from DRAM about once, then from L2 (the order llama.cpp's mmq uses)
    const int i0 = row0 + (TF ? blockIdx.y : blockIdx.x) * BM;
    const int iend = row0 + nrows;
    const int t0 = (TF ? blockIdx.x : blockIdx.y) * BNK;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tid = lane & 3;
    const int wr0 = warp * 16 * WM;
    float acc[WM][BNK / 8][4];
#pragma unroll
    for (int a = 0; a < WM; ++a)
#pragma unroll
        for (int nt = 0; nt < BNK / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[a][nt][e] = 0.f;

    int buf = 0;   // current stage buffer (read by afrag)
    auto issue = [&](int k0, int ib) {
        // weights: BM rows x 4 chunks of 16 bytes (128 codes)
        for (int idx = threadIdx.x; idx < BM * 4; idx += MMQ_THREADS) {
            const int rl = idx >> 2, ch = idx & 3, i = i0 + rl;
            const uint32_t* src = v.words + (size_t)(i < iend ? i : row0) * v.wpr + (k0 >> 3) + ch * 4;
            cp_async16(&sQ[ib][rl * MMQC_LQ + ch * 4], src, i < iend);
        }
        if constexpr (P5) {   // bit-4 plane: 4 words (128 codes) per row and stage
            for (int rl = threadIdx.x; rl < BM; rl += MMQ_THREADS) {
                const int i = i0 + rl;
                const uint32_t* src = v.words + (size_t)(i < iend ? i : row0) * v.wpr + K / 8 + (k0 >> 5);
                cp_async16(&sH[ib][rl * 4], src, i < iend);
            }
        }
        // activations: BNK tokens x 8 chunks (128 int8); block scales: one chunk (4 floats) per token
        for (int idx = threadIdx.x; idx < BNK * 8; idx += MMQ_THREADS) {
            const int tl = idx >> 3, ch = idx & 7, tk = t0 + tl;
            const int8_t* src = xq + (size_t)(tk < M ? tk : 0) * K + k0 + ch * 16;
            cp_async16(&sB[ib][tl * MMQ_LDS + ch * 4], src, tk < M);
        }
        if constexpr (AR) {   // residual activations: after the plain layout (xq1 [M, K], s1 [M, K/32])
            const int8_t* xq2 = xq + (size_t)M * K + (size_t)M * KB * 4;
            for (int idx = threadIdx.x; idx < BNK * 8; idx += MMQ_THREADS) {
                const int tl = idx >> 3, ch = idx & 7, tk = t0 + tl;
                cp_async16(&sB2[AR ? ib : 0][tl * MMQ_LDS + ch * 4], xq2 + (size_t)(tk < M ? tk : 0) * K + k0 + ch * 16, tk < M);
            }
        }
        for (int idx = threadIdx.x; idx < BNK; idx += MMQ_THREADS) {
            const int tk = t0 + idx;
            cp_async16(&sSx[ib][idx][0], sx + (size_t)(tk < M ? tk : 0) * KB + (k0 >> 5), tk < M);
        }
        cp_async_commit();
    };
    // A-fragment int8 word u (within the stage row) of shared row rr, expanded from the raw codes
    auto afrag = [&](const uint32_t* q, int rr, int u) -> uint32_t {
        const uint32_t raw = q[rr * MMQC_LQ + (u >> 1)] >> (16 * (u & 1));
        if constexpr (P5) {
            const uint32_t hw = sH[buf][rr * 4 + (u >> 3)];   // codes 4u .. 4u + 3 of the stage
            return (uint32_t)lut32(raw, spread4((hw >> (4 * (u & 7))) & 15u), t);
        } else {
            return (uint32_t)lut16(raw, t[0], t[1], t[2], t[3]);
        }
    };
    // the same fragment word through the residual table (TR only)
    auto afragr = [&](const uint32_t* q, int rr, int u) -> uint32_t {
        const uint32_t raw = q[rr * MMQC_LQ + (u >> 1)] >> (16 * (u & 1));
        if constexpr (P5) {
            const uint32_t hw = sH[buf][rr * 4 + (u >> 3)];
            return (uint32_t)lut32(raw, spread4((hw >> (4 * (u & 7))) & 15u), tr);
        } else {
            return (uint32_t)lut16(raw, tr[0], tr[1], tr[2], tr[3]);
        }
    };
    // M1 split-K (2026-12-12): gridDim.z > 1 splits the K stages over blocks; block z writes its partial sum to
    // y + z * M * nrows (the caller reduces the partials in a fixed order). gridDim.z == 1: the whole K, as before.
    const int nks = K / MMQ_KS, kspl = (nks + (int)gridDim.z - 1) / (int)gridDim.z;
    const int kbeg = (int)blockIdx.z * kspl * MMQ_KS, kend = min(K, kbeg + kspl * MMQ_KS);
    if (gridDim.z > 1) y += (size_t)blockIdx.z * (size_t)M * (size_t)nrows;
    // 12-24: modifiers of 32 weights (v.group == 32): the four codes of a row and stage are one 16-bit read, issued one
    // stage ahead (before: four reads per row inside the compute loop, each waited for)
    const bool g32 = ssfg && v.group == 32;
    uint32_t mc[WM][2], mn[WM][2];
    auto codes = [&](int k0) {
#pragma unroll
        for (int a = 0; a < WM; ++a)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int i = i0 + wr0 + a * 16 + g + 8 * h;
                mn[a][h] = i < iend ? __ldg((const uint16_t*)(v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr) + (k0 >> 7)) : 0u;
            }
    };
    __syncthreads();   // mt
    if (kbeg < kend) issue(kbeg, 0);
    if (g32 && kbeg < kend) codes(kbeg);
    for (int k0 = kbeg; k0 < kend; k0 += MMQ_KS, buf ^= 1) {
        if (k0 + MMQ_KS < kend && ((DG & 1) == 0 || k0 == kbeg)) {
            issue(k0 + MMQ_KS, buf ^ 1);   // buffer buf ^ 1 was consumed in the previous iteration (synced below)
            if (g32) {
#pragma unroll
                for (int a = 0; a < WM; ++a) { mc[a][0] = mn[a][0]; mc[a][1] = mn[a][1]; }
                codes(k0 + MMQ_KS);
            }
            cp_async_wait<1>();
        } else {
            if (g32) {
#pragma unroll
                for (int a = 0; a < WM; ++a) { mc[a][0] = mn[a][0]; mc[a][1] = mn[a][1]; }
            }
            cp_async_wait<0>();
        }
        __syncthreads();
        const uint32_t* q = sQ[buf];
        // row scales (SSFG modifier, 1 for SSF, 0 outside the range): once per stage when the group spans the stage
        // (group % 128 == 0), else per 32-block; the same values either way
        const bool stage_const = !ssfg || v.group % MMQ_KS == 0;
        float wlo[WM], whi[WM];
        auto row_scales = [&](int kb) {
#pragma unroll
            for (int a = 0; a < WM; ++a) {
                const int il = i0 + wr0 + a * 16 + g, ih = il + 8;
                if (g32) {
                    wlo[a] = il >= iend ? 0.f : mt[(mc[a][0] >> (4 * kb)) & 15u];
                    whi[a] = ih >= iend ? 0.f : mt[(mc[a][1] >> (4 * kb)) & 15u];
                    continue;
                }
                const int grp = (k0 + kb * 32) / (ssfg ? v.group : 32);
                wlo[a] = il >= iend ? 0.f
                                    : (ssfg ? mt[getbits(v.words + (size_t)v.rows * v.wpr + (size_t)il * v.mpr, grp, 4)] : 1.f);
                whi[a] = ih >= iend ? 0.f
                                    : (ssfg ? mt[getbits(v.words + (size_t)v.rows * v.wpr + (size_t)ih * v.mpr, grp, 4)] : 1.f);
            }
        };
        if (stage_const) row_scales(0);
        const bool sa = SA && stage_const;
        float sacc[SA ? WM : 1][SA ? BNK / 8 : 1][4];
        if constexpr (SA) {
#pragma unroll
            for (int a = 0; a < WM; ++a)
#pragma unroll
                for (int nt = 0; nt < BNK / 8; ++nt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) sacc[a][nt][e] = 0.f;
        }
        int ic[A1 ? WM : 1][A1 ? BNK / 8 : 1][4];
        if constexpr (A1) {
#pragma unroll
            for (int a = 0; a < WM; ++a)
#pragma unroll
                for (int nt = 0; nt < BNK / 8; ++nt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) ic[a][nt][e] = 0;
        }
#pragma unroll
        for (int kb = 0; kb < MMQ_KS / 32; ++kb) {
            if (!stage_const) row_scales(kb);
            // DOT: thread tid owns word tid of each block (weights 8 tid .. 8 tid + 7) in both fragments, w1 = w + 1
            const int w = DOT ? kb * 8 + 2 * tid : kb * 8 + tid, w1 = DOT ? w + 1 : w + 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (TR && TRL == 2) {
                // one table live at a time: load it from shared memory (broadcast), expand 4 fragment words, drop it
                auto frag_tab = [&](const uint32_t (&tb)[NT / 4], int rr, int u) -> uint32_t {
                    const uint32_t raw = q[rr * MMQC_LQ + (u >> 1)] >> (16 * (u & 1));
                    if constexpr (P5) {
                        const uint32_t hw = sH[buf][rr * 4 + (u >> 3)];
                        return (uint32_t)lut32(raw, spread4((hw >> (4 * (u & 7))) & 15u), tb);
                    } else {
                        return (uint32_t)lut16(raw, tb[0], tb[1], tb[2], tb[3]);
                    }
                };
#pragma unroll
                for (int a = 0; a < WM; ++a) {
                    const int ra = wr0 + a * 16 + g;
                    uint32_t f0, f1, f2, f3, g0, g1, g2, g3;
                    {
                        uint32_t tb[NT / 4];
#pragma unroll
                        for (int i = 0; i < NT / 4; ++i) tb[i] = sTab[0][i];
                        f0 = frag_tab(tb, ra, w); f1 = frag_tab(tb, ra + 8, w); f2 = frag_tab(tb, ra, w + 4);
                        f3 = frag_tab(tb, ra + 8, w + 4);
                    }
                    {
                        uint32_t tb[NT / 4];
#pragma unroll
                        for (int i = 0; i < NT / 4; ++i) tb[i] = sTab[1][i];
                        g0 = frag_tab(tb, ra, w); g1 = frag_tab(tb, ra + 8, w); g2 = frag_tab(tb, ra, w + 4);
                        g3 = frag_tab(tb, ra + 8, w + 4);
                    }
#pragma unroll
                    for (int nt = 0; nt < BNK / 8; ++nt) {
                        const float s0 = sSx[buf][nt * 8 + tid * 2][kb], s1 = sSx[buf][nt * 8 + tid * 2 + 1][kb];
                        const uint32_t* sb = sB[buf] + nt * 8 * MMQ_LDS;
                        const uint32_t b0 = sb[g * MMQ_LDS + w], b1 = sb[g * MMQ_LDS + w + 4];
                        const int z = 0;
                        int cv[4], cr[4];
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                     "{%8,%9}, {%10,%11,%12,%13};\n"
                                     : "=r"(cv[0]), "=r"(cv[1]), "=r"(cv[2]), "=r"(cv[3])
                                     : "r"(f0), "r"(f1), "r"(f2), "r"(f3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                     "{%8,%9}, {%10,%11,%12,%13};\n"
                                     : "=r"(cr[0]), "=r"(cr[1]), "=r"(cr[2]), "=r"(cr[3])
                                     : "r"(g0), "r"(g1), "r"(g2), "r"(g3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
                        if constexpr (AR) {   // + main table x residual activations (same 1/128 scale)
                            const uint32_t* sb2 = sB2[AR ? buf : 0] + nt * 8 * MMQ_LDS;
                            const uint32_t d0 = sb2[g * MMQ_LDS + w], d1 = sb2[g * MMQ_LDS + w + 4];
                            int cq[4];
                            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                         "{%8,%9}, {%10,%11,%12,%13};\n"
                                         : "=r"(cq[0]), "=r"(cq[1]), "=r"(cq[2]), "=r"(cq[3])
                                         : "r"(f0), "r"(f1), "r"(f2), "r"(f3), "r"(d0), "r"(d1), "r"(z), "r"(z), "r"(z), "r"(z));
#pragma unroll
                            for (int e = 0; e < 4; ++e) cr[e] += cq[e];
                        }
                        acc[a][nt][0] += (float)(cv[0] * 128 + cr[0]) * wlo[a] * s0;
                        acc[a][nt][1] += (float)(cv[1] * 128 + cr[1]) * wlo[a] * s1;
                        acc[a][nt][2] += (float)(cv[2] * 128 + cr[2]) * whi[a] * s0;
                        acc[a][nt][3] += (float)(cv[3] * 128 + cr[3]) * whi[a] * s1;
                    }
                }
                continue;
            }
            if constexpr (TR && TRL == 1) {
#pragma unroll
                for (int a = 0; a < WM; ++a) {
                    const int ra = wr0 + a * 16 + g;
                    const uint32_t f0 = afrag(q, ra, w), f1 = afrag(q, ra + 8, w), f2 = afrag(q, ra, w + 4),
                                   f3 = afrag(q, ra + 8, w + 4);
                    const uint32_t g0 = afragr(q, ra, w), g1 = afragr(q, ra + 8, w), g2 = afragr(q, ra, w + 4),
                                   g3 = afragr(q, ra + 8, w + 4);
#pragma unroll
                    for (int nt = 0; nt < BNK / 8; ++nt) {
                        const float s0 = sSx[buf][nt * 8 + tid * 2][kb], s1 = sSx[buf][nt * 8 + tid * 2 + 1][kb];
                        const uint32_t* sb = sB[buf] + nt * 8 * MMQ_LDS;
                        const uint32_t b0 = sb[g * MMQ_LDS + w], b1 = sb[g * MMQ_LDS + w + 4];
                        const int z = 0;
                        int cv[4], cr[4];
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                     "{%8,%9}, {%10,%11,%12,%13};\n"
                                     : "=r"(cv[0]), "=r"(cv[1]), "=r"(cv[2]), "=r"(cv[3])
                                     : "r"(f0), "r"(f1), "r"(f2), "r"(f3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                     "{%8,%9}, {%10,%11,%12,%13};\n"
                                     : "=r"(cr[0]), "=r"(cr[1]), "=r"(cr[2]), "=r"(cr[3])
                                     : "r"(g0), "r"(g1), "r"(g2), "r"(g3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
                        acc[a][nt][0] += (float)(cv[0] * 128 + cr[0]) * wlo[a] * s0;
                        acc[a][nt][1] += (float)(cv[1] * 128 + cr[1]) * wlo[a] * s1;
                        acc[a][nt][2] += (float)(cv[2] * 128 + cr[2]) * whi[a] * s0;
                        acc[a][nt][3] += (float)(cv[3] * 128 + cr[3]) * whi[a] * s1;
                    }
                }
                continue;
            }
#endif
            uint32_t af[WM][4];
#pragma unroll
            for (int a = 0; a < WM; ++a) {
                if constexpr (DOT) {
                    const uint32_t* qa = q + (wr0 + a * 16 + g) * MMQC_LQ + kb * 4;
                    const uint32_t* qb = qa + 8 * MMQC_LQ;
                    const uint32_t* fa = sH[P5 ? buf : 0] + (P5 ? (wr0 + a * 16 + g) * 4 + kb : 0);   // P5: the fifth bits of the block
                    dot_pair<P5>(qa[tid], qa[(tid + 1) & 3], af[a][0], af[a][2], P5 ? fa[0] >> (8 * tid) : 0u);
                    dot_pair<P5>(qb[tid], qb[(tid + 1) & 3], af[a][1], af[a][3], P5 ? fa[P5 ? 32 : 0] >> (8 * tid) : 0u);
                } else {
                    af[a][0] = afrag(q, wr0 + a * 16 + g, w);
                    af[a][1] = afrag(q, wr0 + a * 16 + g + 8, w);
                    af[a][2] = afrag(q, wr0 + a * 16 + g, w + 4);
                    af[a][3] = afrag(q, wr0 + a * 16 + g + 8, w + 4);
                }
            }
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
            // dp4a path: both rows of this thread unpacked once per block (the token loop below would repeat it)
            uint32_t dw[DOT ? WM : 1][2][8];
            if constexpr (DOT) {
#pragma unroll
                for (int a = 0; a < WM; ++a)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t* qa = q + (wr0 + a * 16 + g + 8 * h) * MMQC_LQ + kb * 4;
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                            dot_pair<P5>(qa[u], qa[(u + 1) & 3], dw[a][h][2 * u], dw[a][h][2 * u + 1],
                                         P5 ? sH[P5 ? buf : 0][P5 ? (wr0 + a * 16 + g + 8 * h) * 4 + kb : 0] >> (8 * u) : 0u);
                    }
            }
            auto word = [&](int a, int h, int rr, int u) -> int { return DOT ? (int)dw[DOT ? a : 0][h][u] : (int)afrag(q, rr, kb * 8 + u); };
#endif
            uint32_t ar[TR ? WM : 1][4];
            if constexpr (TR) {
#pragma unroll
                for (int a = 0; a < WM; ++a) {
                    ar[a][0] = afragr(q, wr0 + a * 16 + g, w);
                    ar[a][1] = afragr(q, wr0 + a * 16 + g + 8, w);
                    ar[a][2] = afragr(q, wr0 + a * 16 + g, w + 4);
                    ar[a][3] = afragr(q, wr0 + a * 16 + g + 8, w + 4);
                }
            }
#pragma unroll
            for (int nt = 0; nt < BNK / 8; ++nt) {
                const float s0 = sSx[buf][nt * 8 + tid * 2][kb], s1 = sSx[buf][nt * 8 + tid * 2 + 1][kb];
                const uint32_t* sb = sB[buf] + nt * 8 * MMQ_LDS;
#pragma unroll
                for (int a = 0; a < WM; ++a) {
                    int cv[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    const uint32_t b0 = sb[g * MMQ_LDS + w], b1 = sb[g * MMQ_LDS + w1];
                    const int z = 0;
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                 "{%8,%9}, {%10,%11,%12,%13};\n"
                                 : "=r"(cv[0]), "=r"(cv[1]), "=r"(cv[2]), "=r"(cv[3])
                                 : "r"(af[a][0]), "r"(af[a][1]), "r"(af[a][2]), "r"(af[a][3]), "r"(b0), "r"(b1),
                                   "r"(z), "r"(z), "r"(z), "r"(z));
                    if constexpr (TR) {
                        int cr[4];
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                     "{%8,%9}, {%10,%11,%12,%13};\n"
                                     : "=r"(cr[0]), "=r"(cr[1]), "=r"(cr[2]), "=r"(cr[3])
                                     : "r"(ar[TR ? a : 0][0]), "r"(ar[TR ? a : 0][1]), "r"(ar[TR ? a : 0][2]),
                                       "r"(ar[TR ? a : 0][3]), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
#pragma unroll
                        for (int e = 0; e < 4; ++e) cv[e] = cv[e] * 128 + cr[e];
                    }
                    if constexpr (AR) {   // + main table x residual activations: 128 cv (+ cr) + cq
                        const uint32_t* sb2 = sB2[AR ? buf : 0] + nt * 8 * MMQ_LDS;
                        const uint32_t d0 = sb2[g * MMQ_LDS + w], d1 = sb2[g * MMQ_LDS + w1];
                        int cq[4];
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                     "{%8,%9}, {%10,%11,%12,%13};\n"
                                     : "=r"(cq[0]), "=r"(cq[1]), "=r"(cq[2]), "=r"(cq[3])
                                     : "r"(af[a][0]), "r"(af[a][1]), "r"(af[a][2]), "r"(af[a][3]), "r"(d0), "r"(d1),
                                       "r"(z), "r"(z), "r"(z), "r"(z));
#pragma unroll
                        for (int e = 0; e < 4; ++e) cv[e] = (TR ? cv[e] : cv[e] * 128) + cq[e];
                    }
#else
                    // the same products with dp4a in the m16n8k32 fragment layout (sm_75): rows g / g + 8, tokens 2tid / 2tid + 1
                    for (int e = 0; e < 4; ++e) {
                        const int rr = wr0 + a * 16 + g + (e >> 1) * 8, tok = tid * 2 + (e & 1);
                        int sacc = 0;
                        for (int u = 0; u < 8; ++u)
                            sacc = __dp4a(word(a, e >> 1, rr, u), (int)sb[tok * MMQ_LDS + kb * 8 + u], sacc);
                        if constexpr (TR) {
                            int sr = 0;
                            for (int u = 0; u < 8; ++u)
                                sr = __dp4a((int)afragr(q, rr, kb * 8 + u), (int)sb[tok * MMQ_LDS + kb * 8 + u], sr);
                            sacc = sacc * 128 + sr;
                        }
                        if constexpr (AR) {
                            const uint32_t* sb2 = sB2[AR ? buf : 0] + nt * 8 * MMQ_LDS;
                            int sq = 0;
                            for (int u = 0; u < 8; ++u)
                                sq = __dp4a(word(a, e >> 1, rr, u), (int)sb2[tok * MMQ_LDS + kb * 8 + u], sq);
                            sacc = (TR ? sacc : sacc * 128) + sq;
                        }
                        cv[e] = sacc;
                    }
#endif
                    if constexpr (A1) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) ic[A1 ? a : 0][A1 ? nt : 0][e] += cv[e];
                    } else if (SA && sa) {
                        sacc[SA ? a : 0][SA ? nt : 0][0] += (float)cv[0] * s0;
                        sacc[SA ? a : 0][SA ? nt : 0][1] += (float)cv[1] * s1;
                        sacc[SA ? a : 0][SA ? nt : 0][2] += (float)cv[2] * s0;
                        sacc[SA ? a : 0][SA ? nt : 0][3] += (float)cv[3] * s1;
                    } else if constexpr (DG >= 2) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) acc[a][nt][e] = __int_as_float(__float_as_int(acc[a][nt][e]) + cv[e]);
                    } else if constexpr (DOT) {
                        acc[a][nt][0] = fmaf((float)cv[0], wlo[a] * s0, acc[a][nt][0]);
                        acc[a][nt][1] = fmaf((float)cv[1], wlo[a] * s1, acc[a][nt][1]);
                        acc[a][nt][2] = fmaf((float)cv[2], whi[a] * s0, acc[a][nt][2]);
                        acc[a][nt][3] = fmaf((float)cv[3], whi[a] * s1, acc[a][nt][3]);
                    } else {
                        acc[a][nt][0] += (float)cv[0] * wlo[a] * s0;
                        acc[a][nt][1] += (float)cv[1] * wlo[a] * s1;
                        acc[a][nt][2] += (float)cv[2] * whi[a] * s0;
                        acc[a][nt][3] += (float)cv[3] * whi[a] * s1;
                    }
                }
            }
        }
        if constexpr (A1) {   // once per stage: the stage's activation scale (slot 0 of the four) and row scale
#pragma unroll
            for (int nt = 0; nt < BNK / 8; ++nt) {
                const float s0 = sSx[buf][nt * 8 + tid * 2][0], s1 = sSx[buf][nt * 8 + tid * 2 + 1][0];
#pragma unroll
                for (int a = 0; a < WM; ++a) {
                    acc[a][nt][0] += (float)ic[A1 ? a : 0][A1 ? nt : 0][0] * wlo[a] * s0;
                    acc[a][nt][1] += (float)ic[A1 ? a : 0][A1 ? nt : 0][1] * wlo[a] * s1;
                    acc[a][nt][2] += (float)ic[A1 ? a : 0][A1 ? nt : 0][2] * whi[a] * s0;
                    acc[a][nt][3] += (float)ic[A1 ? a : 0][A1 ? nt : 0][3] * whi[a] * s1;
                }
            }
        }
        if constexpr (SA) {
            if (sa) {
#pragma unroll
                for (int a = 0; a < WM; ++a)
#pragma unroll
                    for (int nt = 0; nt < BNK / 8; ++nt) {
                        acc[a][nt][0] += sacc[a][nt][0] * wlo[a];
                        acc[a][nt][1] += sacc[a][nt][1] * wlo[a];
                        acc[a][nt][2] += sacc[a][nt][2] * whi[a];
                        acc[a][nt][3] += sacc[a][nt][3] * whi[a];
                    }
            }
        }
        __syncthreads();   // this buffer is refilled by the next iteration's issue
    }
#pragma unroll
    for (int a = 0; a < WM; ++a) {
#pragma unroll
        for (int nt = 0; nt < BNK / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = i0 + wr0 + a * 16 + g + (e >> 1) * 8;
                const int tk = t0 + nt * 8 + tid * 2 + (e & 1);
                if (i < iend && tk < M) y[(size_t)tk * nrows + (i - row0)] = r[i] * ((TR || AR) ? tphi * (1.f / 128.f) : tphi) * acc[a][nt][e];
            }
        }
    }
}

// MMQ rewrite (2026-11-30, opt-in ATSE_MMQ_WM=3 / 3b): k_nra_mmq_v3 (verbatim 2c copy) and k_nra_mmq_pc
#include "nra_mmq_v3.cuh"

// ---- Gen 1 (opt-in ATSE_MMQ_WM=2c8): the cp.async kernel with llama.cpp's tile shape on this GPU (mmq.cuh, Ampere /
// Blackwell config for 4-bit types: 8 warps, 128 weight rows x 128 tokens). Each warp owns 16 rows x 128 tokens, so
// every expanded A fragment feeds 16 MMAs instead of 8. Generated from k_nra_mmq_b4c (same arithmetic, same order);
// dynamic shared memory (~65 KiB double-buffered at BN = 128, opt-in above 48 KiB).
template <int WM, bool P5, int NW, int BN>
__global__ void __launch_bounds__(NW * 32)
k_nra_mmq_cx(NraView v, const int8_t* __restrict__ xq, const float* __restrict__ sx, float* __restrict__ y,
              int M, int row0, int nrows) {
    constexpr int BM = NW * 16 * WM;
    constexpr int NT = P5 ? 32 : 16;   // table entries
    // dynamic shared memory (> 48 KiB at BN = 128): two stages of raw codes, bit-4 words (P5), activations, scales
    extern __shared__ __align__(16) uint32_t mmq_smem[];
    uint32_t* const sQ_base = mmq_smem;
    uint32_t* const sB_base = sQ_base + 2 * BM * MMQC_LQ;
    float* const sSx_base = reinterpret_cast<float*>(sB_base + 2 * BN * MMQ_LDS);
    uint32_t* const sH_base = reinterpret_cast<uint32_t*>(sSx_base + 2 * BN * (MMQ_KS / 32));
#define SQ(b) (sQ_base + (b) * BM * MMQC_LQ)
#define SB(b) (sB_base + (b) * BN * MMQ_LDS)
#define SSX(b, t, kb) (sSx_base[((b) * BN + (t)) * (MMQ_KS / 32) + (kb)])
#define SH(b) (sH_base + (b) * BM * 4)
    __shared__ float mt[16];
    const float* r = v.aux;
    const float* atbl = r + v.rows + v.cols;
    const bool ssfg = v.kind == NRA_SSFG;
    float tmax = 0.f;
    for (int e = 0; e < NT; ++e) tmax = fmaxf(tmax, fabsf(__ldg(atbl + e)));
    const float tphi = tmax / 127.f;
    uint32_t t[NT / 4];
    for (int w4 = 0; w4 < NT / 4; ++w4) {
        uint32_t p = 0;
        for (int b = 0; b < 4; ++b) {
            const int q8 = tphi > 0.f ? __float2int_rn(__ldg(atbl + w4 * 4 + b) / tphi) : 0;
            p |= (uint32_t)(uint8_t)(int8_t)q8 << (8 * b);
        }
        t[w4] = p;
    }
    if (threadIdx.x < 16) mt[threadIdx.x] = ssfg ? atbl[NT + threadIdx.x] : 1.f;

    const int K = v.cols, KB = K / 32;
    const int i0 = row0 + blockIdx.x * BM;
    const int iend = row0 + nrows;
    const int t0 = blockIdx.y * BN;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tid = lane & 3;
    const int wr0 = warp * 16 * WM;
    float acc[WM][BN / 8][4];
#pragma unroll
    for (int a = 0; a < WM; ++a)
#pragma unroll
        for (int nt = 0; nt < BN / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[a][nt][e] = 0.f;

    int buf = 0;   // current stage buffer (read by afrag)
    auto issue = [&](int k0, int ib) {
        // weights: BM rows x 4 chunks of 16 bytes (128 codes)
        for (int idx = threadIdx.x; idx < BM * 4; idx += (NW * 32)) {
            const int rl = idx >> 2, ch = idx & 3, i = i0 + rl;
            const uint32_t* src = v.words + (size_t)(i < iend ? i : row0) * v.wpr + (k0 >> 3) + ch * 4;
            cp_async16(&SQ(ib)[rl * MMQC_LQ + ch * 4], src, i < iend);
        }
        if constexpr (P5) {   // bit-4 plane: 4 words (128 codes) per row and stage
            for (int rl = threadIdx.x; rl < BM; rl += (NW * 32)) {
                const int i = i0 + rl;
                const uint32_t* src = v.words + (size_t)(i < iend ? i : row0) * v.wpr + K / 8 + (k0 >> 5);
                cp_async16(&SH(ib)[rl * 4], src, i < iend);
            }
        }
        // activations: BN tokens x 8 chunks (128 int8); block scales: one chunk (4 floats) per token
        for (int idx = threadIdx.x; idx < BN * 8; idx += (NW * 32)) {
            const int tl = idx >> 3, ch = idx & 7, tk = t0 + tl;
            const int8_t* src = xq + (size_t)(tk < M ? tk : 0) * K + k0 + ch * 16;
            cp_async16(&SB(ib)[tl * MMQ_LDS + ch * 4], src, tk < M);
        }
        for (int idx = threadIdx.x; idx < BN; idx += (NW * 32)) {
            const int tk = t0 + idx;
            cp_async16(&SSX(ib, idx, 0), sx + (size_t)(tk < M ? tk : 0) * KB + (k0 >> 5), tk < M);
        }
        cp_async_commit();
    };
    // A-fragment int8 word u (within the stage row) of shared row rr, expanded from the raw codes
    auto afrag = [&](const uint32_t* q, int rr, int u) -> uint32_t {
        const uint32_t raw = q[rr * MMQC_LQ + (u >> 1)] >> (16 * (u & 1));
        if constexpr (P5) {
            const uint32_t hw = SH(buf)[rr * 4 + (u >> 3)];   // codes 4u .. 4u + 3 of the stage
            return (uint32_t)lut32(raw, spread4((hw >> (4 * (u & 7))) & 15u), t);
        } else {
            return (uint32_t)lut16(raw, t[0], t[1], t[2], t[3]);
        }
    };
    __syncthreads();   // mt
    issue(0, 0);
    for (int k0 = 0; k0 < K; k0 += MMQ_KS, buf ^= 1) {
        if (k0 + MMQ_KS < K) {
            issue(k0 + MMQ_KS, buf ^ 1);   // buffer buf ^ 1 was consumed in the previous iteration (synced below)
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        const uint32_t* q = SQ(buf);
        // row scales (SSFG modifier, 1 for SSF, 0 outside the range): once per stage when the group spans the stage
        // (group % 128 == 0), else per 32-block; the same values either way
        const bool stage_const = !ssfg || v.group % MMQ_KS == 0;
        float wlo[WM], whi[WM];
        auto row_scales = [&](int kb) {
#pragma unroll
            for (int a = 0; a < WM; ++a) {
                const int il = i0 + wr0 + a * 16 + g, ih = il + 8;
                const int grp = (k0 + kb * 32) / (ssfg ? v.group : 32);
                wlo[a] = il >= iend ? 0.f
                                    : (ssfg ? mt[getbits(v.words + (size_t)v.rows * v.wpr + (size_t)il * v.mpr, grp, 4)] : 1.f);
                whi[a] = ih >= iend ? 0.f
                                    : (ssfg ? mt[getbits(v.words + (size_t)v.rows * v.wpr + (size_t)ih * v.mpr, grp, 4)] : 1.f);
            }
        };
        if (stage_const) row_scales(0);
#pragma unroll
        for (int kb = 0; kb < MMQ_KS / 32; ++kb) {
            if (!stage_const) row_scales(kb);
            const int w = kb * 8 + tid;
            uint32_t af[WM][4];
#pragma unroll
            for (int a = 0; a < WM; ++a) {
                af[a][0] = afrag(q, wr0 + a * 16 + g, w);
                af[a][1] = afrag(q, wr0 + a * 16 + g + 8, w);
                af[a][2] = afrag(q, wr0 + a * 16 + g, w + 4);
                af[a][3] = afrag(q, wr0 + a * 16 + g + 8, w + 4);
            }
#pragma unroll
            for (int nt = 0; nt < BN / 8; ++nt) {
                const float s0 = SSX(buf, nt * 8 + tid * 2, kb), s1 = SSX(buf, nt * 8 + tid * 2 + 1, kb);
                const uint32_t* sb = SB(buf) + nt * 8 * MMQ_LDS;
#pragma unroll
                for (int a = 0; a < WM; ++a) {
                    int cv[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    const uint32_t b0 = sb[g * MMQ_LDS + w], b1 = sb[g * MMQ_LDS + w + 4];
                    const int z = 0;
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                 "{%8,%9}, {%10,%11,%12,%13};\n"
                                 : "=r"(cv[0]), "=r"(cv[1]), "=r"(cv[2]), "=r"(cv[3])
                                 : "r"(af[a][0]), "r"(af[a][1]), "r"(af[a][2]), "r"(af[a][3]), "r"(b0), "r"(b1),
                                   "r"(z), "r"(z), "r"(z), "r"(z));
#else
                    // the same products with dp4a in the m16n8k32 fragment layout (sm_75): rows g / g + 8, tokens 2tid / 2tid + 1
                    for (int e = 0; e < 4; ++e) {
                        const int rr = wr0 + a * 16 + g + (e >> 1) * 8, tok = tid * 2 + (e & 1);
                        int sacc = 0;
                        for (int u = 0; u < 8; ++u)
                            sacc = __dp4a((int)afrag(q, rr, kb * 8 + u), (int)sb[tok * MMQ_LDS + kb * 8 + u], sacc);
                        cv[e] = sacc;
                    }
#endif
                    acc[a][nt][0] += (float)cv[0] * wlo[a] * s0;
                    acc[a][nt][1] += (float)cv[1] * wlo[a] * s1;
                    acc[a][nt][2] += (float)cv[2] * whi[a] * s0;
                    acc[a][nt][3] += (float)cv[3] * whi[a] * s1;
                }
            }
        }
        __syncthreads();   // this buffer is refilled by the next iteration's issue
    }
#pragma unroll
    for (int a = 0; a < WM; ++a) {
#pragma unroll
        for (int nt = 0; nt < BN / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = i0 + wr0 + a * 16 + g + (e >> 1) * 8;
                const int tk = t0 + nt * 8 + tid * 2 + (e & 1);
                if (i < iend && tk < M) y[(size_t)tk * nrows + (i - row0)] = r[i] * tphi * acc[a][nt][e];
            }
        }
    }
}
#undef SQ
#undef SB
#undef SSX
#undef SH


// ATSE_MMQ_WM = 1 (default: k_nra_mmq_b4) | 2 (k_nra_mmq_b4w<2, false>) | 2f (k_nra_mmq_b4w<2, true> where the FOLD
// condition holds, else <2, false>) | 2p / 2fp (the same with register prefetch, k_nra_mmq_b4p). Read once per
// process (A/B). Returns 1, 2, 3 (= 2f), 4 (= 2p), 5 (= 2fp), 6 (= 2c: cp.async, k_nra_mmq_b4c), 7 (= 2c8) or
// 8 (= 2d: 2c with the row scale applied once per stage).
// 2026-11-30 (MMQ rewrite): ATSE_MMQ_WM=3b = 9 (k_nra_mmq_v3, the verbatim 2c copy); ATSE_MMQ_WM=3 = 10 .. 15
// (k_nra_mmq_pc): 10 + 2 c + (ldmatrix off), c from ATSE_MMQ_V3CFG = 22 (c = 0, default: 64 rows x 128 tokens),
// 41 (c = 1: 128 x 64) or 21 (c = 2: 64 x 64); ATSE_MMQ_V3LDM=0 = 32-bit LDS fragments (step 3) instead of ldmatrix.
// atse_cuda_mmq_kernel_override (>= 0) replaces the variable for the following launches (tests).
int mmq_wm_choice() {
    if (atse_mmq_kernel_override >= 0) return atse_mmq_kernel_override;
    static const int k = [] {
        const char* s = getenv("ATSE_MMQ_WM");
        if (s && s[0] == '3') {
            if (s[1] == 'b') return 9;
            const char* c = getenv("ATSE_MMQ_V3CFG");
            const char* l = getenv("ATSE_MMQ_V3LDM");
            const int ci = (c && c[0] == '4') ? 1 : (c && c[0] == '2' && c[1] == '1') ? 2 : 0;
            return 10 + 2 * ci + ((l && l[0] == '0') ? 1 : 0);
        }
        if (!s || s[0] != '2') return 1;
        if (s[1] == 'c' && s[2] == '8') return 7;   // cp.async, 8 warps, 128 x 128 tiles (k_nra_mmq_cx<1, P5, 8, 128>)
        if (s[1] == 'c') return 6;   // cp.async double-buffered, raw codes (k_nra_mmq_b4c<2>)
        if (s[1] == 'd') return 8;   // 2c with per-stage row-scale application (k_nra_mmq_b4c<2, P5, true>)
        const bool f = s[1] == 'f', p = s[1] == 'p' || (f && s[2] == 'p');
        return p ? (f ? 5 : 4) : (f ? 3 : 2);
    }();
    return k;
}


template <bool P5>
atse_cuda_status launch_mmq_cx8(atse_cuda_ctx* ctx, const NraView& v, const int8_t* xq, const float* sx, float* y, int m,
                                int row0, int nrows) {
    constexpr int NW = 8, BN = 128, WM = 1, BM = NW * 16 * WM;
    const size_t smem = (size_t)(2 * BM * MMQC_LQ + 2 * BN * MMQ_LDS) * 4 + (size_t)2 * BN * (MMQ_KS / 32) * 4 +
                        (P5 ? (size_t)2 * BM * 4 * 4 : 0);
    static signed char attr_ok[64] = {};   // per device: 0 unknown, 1 ok, -1 not available (attribute per function, device)
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 64 && attr_ok[dev] == 0) {
        attr_ok[dev] = cudaFuncSetAttribute(k_nra_mmq_cx<WM, P5, NW, BN>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            (int)smem) == cudaSuccess ? 1 : -1;
        cudaGetLastError();   // clear the error of a refused attribute
    }
    if (dev >= 64 || attr_ok[dev] < 0) {   // not enough shared memory on this GPU: the 128 x 64 cp.async kernel
        const dim3 g2((unsigned)((nrows + 127) / 128), (unsigned)((m + MMQ_BN - 1) / MMQ_BN));
        k_nra_mmq_b4c<2, P5><<<g2, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
        return launch_status("nra_mmq_gemm");
    }
    const dim3 grid((unsigned)((nrows + BM - 1) / BM), (unsigned)((m + BN - 1) / BN));
    k_nra_mmq_cx<WM, P5, NW, BN><<<grid, NW * 32, smem, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
    return launch_status("nra_mmq_gemm");
}

// Gen 1 (2026-11-26, opt-in ATSE_MMQ_SMALL=1 with ATSE_MMQ_WM=2c / 2d, and for planar b5): when the 128-row tiles
// give fewer than 2 blocks per SM (e.g. the 1,024-row k / v projections at 512 tokens: 64 blocks on 70 SMs), launch
// the same cp.async kernel with 64-row tiles (WM = 1), doubling the number of blocks. Same arithmetic per element.
static bool mmq_small_rows(int nrows, int m) {
    // ATSE_MMQ_SMALL=1: 64-row tiles only for launches under 2 blocks per SM; =a (2026-11-26 occupancy test): always
    // (167 registers: 3 blocks / 12 warps per SM instead of 2 / 8 for the 128-row tiles)
    static const int on = [] { const char* e = getenv("ATSE_MMQ_SMALL"); return e ? (e[0] == '1' ? 1 : e[0] == 'a' ? 2 : 0) : 0; }();
    if (on == 2) return true;
    if (!on) return false;
    static int sms[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    int n = dev < 64 ? sms[dev] : 0;
    if (n == 0) {
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        if (dev < 64) sms[dev] = n;
    }
    const long blocks = (long)((nrows + 127) / 128) * ((m + MMQ_BN - 1) / MMQ_BN);
    return blocks < 2L * n;
}

// Gen 1 (2026-11-26, opt-in): residual int8 level table in the cp.async MMQ (see TR in k_nra_mmq_b4c).
// ATSE_MMQ_RES=1: every b4 / planar-b5 MMQ tensor; =5: planar b5 tensors only (the b4 table gains ~nothing at 8B).
static int mmq_res_mode() {
    static const int m = [] { const char* e = getenv("ATSE_MMQ_RES"); return e ? (e[0] == '1' ? 1 : e[0] == '5' ? 5 : 0) : 0; }();
    return m;
}
// Per-call override (atse_cuda_mmq_res_override: -1 = the variable only, 0 = off, 1 = the variable's mode), so the
// engine can give the residual table to some linear roles only (ATSE_MMQ_RES_ROLES).
template <bool P5>
static bool mmq_res_table() {
    const int m = mmq_res_mode();
    if (atse_mmq_res_override_on == 0) return false;
    return m == 1 || (m == 5 && P5);
}

// Timing diagnostic only (examples/mmq_bench; see DG in k_nra_mmq_b4c): ATSE_MMQ_DIAG = 1 | 2 | 3. Results are WRONG.
static int mmq_diag() {
    static const int d = [] { const char* e = getenv("ATSE_MMQ_DIAG"); return e ? atoi(e) : 0; }();
    return d;
}

// Gen 1 (2026-11-26, opt-in ATSE_MMQ_ORDER=tok): launch order with token tiles fastest (see k_nra_mmq_b4c).
static bool mmq_tok_fast() {
    static const bool on = [] { const char* e = getenv("ATSE_MMQ_ORDER"); return e && e[0] == 't'; }();
    return on;
}

static int mmq_actres_mode();
static bool mmq_actres_on();

// M1 split-K (2026-12-12): number of K splits for a launch of `blocks` blocks with `nks` 128-K stages, and the
// partial-sum scratch (per device, sized once, never grown during graph capture). ATSE_MMQ_SPLITK=0 turns it off;
// =N forces N splits (tests). Default: splits until the launch has >= 2 blocks per SM, at least 8 stages per split.
__global__ void k_splitk_sum(float* __restrict__ y, const float* __restrict__ part, size_t n, int sp) {
    const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    float a = part[e];
    for (int z = 1; z < sp; ++z) a += part[(size_t)z * n + e];   // fixed order: deterministic
    y[e] = a;
}
static int mmq_splits(atse_cuda_ctx* ctx, int blocks, int nks, size_t ny, float** part) {
    static const int env = [] { const char* e = getenv("ATSE_MMQ_SPLITK"); return e ? atoi(e) : -1; }();
    if (env == 0 || env == 1) return 1;
    static int sms[64] = {};
    const int dev = ctx->device;
    if (dev < 0 || dev >= 64) return 1;
    if (!sms[dev]) cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
    int sp = env > 1 ? env : 1;
    if (env < 0) {
        const int want = 2 * sms[dev];
        while (blocks * sp < want && nks / (sp * 2) >= 8 && sp < 8) sp *= 2;
    }
    sp = std::min(sp, std::max(1, nks));
    if (sp <= 1) return 1;
    static float* buf[64] = {};
    static size_t cap[64] = {};
    const size_t need = (size_t)sp * ny;
    if (cap[dev] < need) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(ctx->stream, &cs);
        if (cs != cudaStreamCaptureStatusNone) return 1;   // no allocation inside a graph capture
        const size_t want_n = std::max(need, (size_t)8 * 64 * 8192);   // 16 MiB covers 8 splits x 64 rows x 8192
        if (buf[dev]) { cudaStreamSynchronize(ctx->stream); cudaFree(buf[dev]); }
        buf[dev] = nullptr; cap[dev] = 0;
        if (cudaMalloc(&buf[dev], want_n * sizeof(float)) != cudaSuccess) { cudaGetLastError(); return 1; }
        cap[dev] = want_n;
    }
    *part = buf[dev];
    return sp;
}

template <bool P5, bool SA>
static void launch_mmq_b4c(atse_cuda_ctx* ctx, const NraView& v, const int8_t* xq, const float* sx, float* y, int m,
                           int row0, int nrows) {
    const bool tf = mmq_tok_fast();
    const unsigned nt = (unsigned)((m + MMQ_BN - 1) / MMQ_BN);
    if (m > 1 && mmq_actres_mode() == 1 && mmq_actres_on()) {   // fused residual activations (AR), 32-token tiles
        const bool tr = mmq_res_table<P5>();
        const unsigned nt2 = (unsigned)((m + 31) / 32);
        if (mmq_small_rows(nrows, m)) {
            const dim3 g1((unsigned)((nrows + 63) / 64), nt2);
            if (tr) k_nra_mmq_b4c<1, P5, false, false, 0, true, 0, true><<<g1, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
            else k_nra_mmq_b4c<1, P5, false, false, 0, false, 0, true><<<g1, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
        } else {
            const dim3 g2((unsigned)((nrows + 127) / 128), nt2);
            if (tr) k_nra_mmq_b4c<2, P5, false, false, 0, true, 2, true><<<g2, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
            else k_nra_mmq_b4c<2, P5, false, false, 0, false, 0, true><<<g2, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
        }
        return;
    }
    if (mmq_res_table<P5>() && !SA) {   // opt-in residual level table (TR); default order, no diagnostics
        if (mmq_small_rows(nrows, m))
            k_nra_mmq_b4c<1, P5, false, false, 0, true><<<dim3((unsigned)((nrows + 63) / 64), nt), MMQ_THREADS, 0, ctx->stream>>>(
                v, xq, sx, y, m, row0, nrows);
        else
        {
            static const int ao = [] { const char* e = getenv("ATSE_MMQ_RES_LOOP"); return e ? (e[0] == 'a' ? 1 : e[0] == 's' ? 2 : 0) : 0; }();
            const dim3 g2((unsigned)((nrows + 127) / 128), nt);
            if (ao == 2) k_nra_mmq_b4c<2, P5, false, false, 0, true, 2><<<g2, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
            else if (ao == 1) k_nra_mmq_b4c<2, P5, false, false, 0, true, 1><<<g2, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
            else k_nra_mmq_b4c<2, P5, false, false, 0, true><<<g2, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
        }
        return;
    }
    if (!SA && m > 1 && mmq_a128() && mmq_diag() == 0 && (v.kind != NRA_SSFG || v.group % MMQ_KS == 0)) {
        // 2026-11-29 (ATSE_MMQ_A128=1): int32 accumulation over the stage, epilogue once per stage
        const unsigned nt2 = (unsigned)((m + 31) / 32);   // A1 kernels use 32-token tiles
        if (mmq_small_rows(nrows, m))
            k_nra_mmq_b4c<1, P5, false, false, 0, false, 0, false, true>
                <<<dim3((unsigned)((nrows + 63) / 64), nt2), MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
        else
            k_nra_mmq_b4c<2, P5, false, false, 0, false, 0, false, true>
                <<<dim3((unsigned)((nrows + 127) / 128), nt2), MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
        return;
    }
    if (!SA && !tf && mmq_diag() == 0 && m > 1) {
        // M1 (2026-12-12): batched decode sizes. M1.5: the token tile follows the batch (16 / 32 / 64 / 96 tokens:
        // a 64-token tile at 16 rows spends 3/4 of its MMA and epilogue work on padding); split-K when the launch has
        // under 2 blocks per SM (M1 step 3b). ATSE_MMQ_BN=0: the 64-token tile of before.
        static const int bn_on = [] { const char* e = getenv("ATSE_MMQ_BN"); return e ? atoi(e) : 1; }();
        const int bn = !bn_on ? 64 : m <= 16 ? 16 : m <= 32 ? 32 : m <= 64 ? 64 : m <= 96 ? 96 : 64;
        const bool sm = bn == 96 || mmq_small_rows(nrows, m);   // 96-token tiles: 64-row tiles (registers, shared memory)
        const unsigned nr = (unsigned)((nrows + (sm ? 63 : 127)) / (sm ? 64 : 128));
        const unsigned ntb = (unsigned)((m + bn - 1) / bn);
        float* part = nullptr;
        const int sp = mmq_splits(ctx, (int)(nr * ntb), v.cols / MMQ_KS, (size_t)m * nrows, &part);
        if (sp > 1 || bn != 64) {
            float* yo = sp > 1 ? part : y;
            const dim3 gs(nr, ntb, (unsigned)sp);
#define MMQ_BN_LAUNCH(WMV, BNV) k_nra_mmq_b4c<WMV, P5, false, false, 0, false, 0, false, false, BNV><<<gs, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, yo, m, row0, nrows)
            if (bn == 16) { if (sm) MMQ_BN_LAUNCH(1, 16); else MMQ_BN_LAUNCH(2, 16); }
            else if (bn == 32) { if (sm) MMQ_BN_LAUNCH(1, 32); else MMQ_BN_LAUNCH(2, 32); }
            else if (bn == 96) MMQ_BN_LAUNCH(1, 96);
            else { if (sm) MMQ_BN_LAUNCH(1, 64); else MMQ_BN_LAUNCH(2, 64); }
#undef MMQ_BN_LAUNCH
            if (sp > 1) {
                const size_t ny = (size_t)m * nrows;
                k_splitk_sum<<<(unsigned)((ny + 255) / 256), 256, 0, ctx->stream>>>(y, part, ny, sp);
            }
            return;
        }
    }
    if (mmq_small_rows(nrows, m)) {
        const unsigned nr = (unsigned)((nrows + 63) / 64);
        if (tf) k_nra_mmq_b4c<1, P5, SA, true><<<dim3(nt, nr), MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
        else k_nra_mmq_b4c<1, P5, SA><<<dim3(nr, nt), MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
    } else {
        const unsigned nr = (unsigned)((nrows + 127) / 128);
        const int dg = mmq_diag();
        if (dg == 1 && !SA) k_nra_mmq_b4c<2, P5, false, false, 1><<<dim3(nr, nt), MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
        else if (dg == 2 && !SA) k_nra_mmq_b4c<2, P5, false, false, 2><<<dim3(nr, nt), MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
        else if (dg == 3 && !SA) k_nra_mmq_b4c<2, P5, false, false, 3><<<dim3(nr, nt), MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
        else if (tf) k_nra_mmq_b4c<2, P5, SA, true><<<dim3(nt, nr), MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
        else k_nra_mmq_b4c<2, P5, SA><<<dim3(nr, nt), MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
    }
}

// 12-25 dot trellis: the launches of launch_mmq_b4c's default path (token tiles sized to the batch, split K for few blocks, residual activations fused).
// The weights have no level table, so the residual-table switches do not apply.
template <bool F5>
static void launch_mmq_dot(atse_cuda_ctx* ctx, const NraView& v, const int8_t* xq, const float* sx, float* y, int m, int row0, int nrows) {
    const bool ar = m > 1 && mmq_actres_mode() == 1 && mmq_actres_on();
    const int bn = ar ? 32 : m <= 16 ? 16 : m <= 32 ? 32 : m <= 64 ? 64 : m <= 96 ? 96 : 64;
    const bool sm = bn == 96 || mmq_small_rows(nrows, m);
    const unsigned nr = (unsigned)((nrows + (sm ? 63 : 127)) / (sm ? 64 : 128)), nt = (unsigned)((m + bn - 1) / bn);
    if (ar) {
        const dim3 g(nr, nt);
        if (sm) k_nra_mmq_b4c<1, F5, false, false, 0, false, 0, true, false, 0, true><<<g, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
        else k_nra_mmq_b4c<2, F5, false, false, 0, false, 0, true, false, 0, true><<<g, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
        return;
    }
    float* part = nullptr;
    const int sp = m > 1 ? mmq_splits(ctx, (int)(nr * nt), v.cols / MMQ_KS, (size_t)m * nrows, &part) : 1;
    float* yo = sp > 1 ? part : y;
    const dim3 g(nr, nt, (unsigned)sp);
#define DOT_LAUNCH(WMV, BNV) k_nra_mmq_b4c<WMV, F5, false, false, 0, false, 0, false, false, BNV, true><<<g, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, yo, m, row0, nrows)
    if (bn == 16) { if (sm) DOT_LAUNCH(1, 16); else DOT_LAUNCH(2, 16); }
    else if (bn == 32) { if (sm) DOT_LAUNCH(1, 32); else DOT_LAUNCH(2, 32); }
    else if (bn == 96) DOT_LAUNCH(1, 96);
    else { if (sm) DOT_LAUNCH(1, 64); else DOT_LAUNCH(2, 64); }
#undef DOT_LAUNCH
    if (sp > 1) {
        const size_t ny = (size_t)m * nrows;
        k_splitk_sum<<<(unsigned)((ny + 255) / 256), 256, 0, ctx->stream>>>(y, part, ny, sp);
    }
}

// 2026-11-30 (MMQ rewrite, opt-in ATSE_MMQ_WM=3 / 3b; mmq_wm_choice 9 .. 15). Plain mode only: with the residual
// table (TR) it launches the 2c TR kernel; residual activations reach it as the two-pass form (see the entry point);
// A128 scales need no special form here (k_mmq_xq128 writes the same scale into the four 32-block slots).
template <bool P5, int CR, int CC, bool LDM>
static bool launch_mmq_pc_cfg(atse_cuda_ctx* ctx, const NraView& v, const int8_t* xq, const float* sx, float* y, int m,
                              int row0, int nrows) {
    constexpr size_t smem = mmq3_smem_bytes<P5, CR, CC>();
    constexpr int BM = CR * 32, BN = CC * 64;
    static signed char attr_ok[64] = {};   // per device: 0 unknown, 1 ok, -1 refused (too much shared memory)
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 64) return false;
    if (attr_ok[dev] == 0) {
        attr_ok[dev] = cudaFuncSetAttribute(k_nra_mmq_pc<P5, CR, CC, LDM>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            (int)smem) == cudaSuccess ? 1 : -1;
        cudaGetLastError();   // clear the error of a refused attribute
    }
    if (attr_ok[dev] < 0) return false;
    const dim3 grid((unsigned)((nrows + BM - 1) / BM), (unsigned)((m + BN - 1) / BN));
    k_nra_mmq_pc<P5, CR, CC, LDM><<<grid, (MMQ3_PW + CR * CC) * 32, smem, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
    return true;
}

template <bool P5>
static void launch_mmq_v3(atse_cuda_ctx* ctx, const NraView& v, const int8_t* xq, const float* sx, float* y, int m,
                          int row0, int nrows, int wm) {
    if (mmq_res_table<P5>()) {   // TR: not in v3; the 2c TR kernel (default loop order)
        k_nra_mmq_b4c<2, P5, false, false, 0, true><<<dim3((unsigned)((nrows + 127) / 128), (unsigned)((m + MMQ_BN - 1) / MMQ_BN)),
                                                      MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
        return;
    }
    if (wm == 9) {   // step 1: the verbatim copy, launched as 2c
        k_nra_mmq_v3<2, P5><<<dim3((unsigned)((nrows + 127) / 128), (unsigned)((m + MMQ_BN - 1) / MMQ_BN)), MMQ_THREADS, 0,
                              ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
        return;
    }
    const int c = (wm - 10) >> 1;
    const bool ldm = ((wm - 10) & 1) == 0;
    bool done;
    if (c == 1) done = ldm ? launch_mmq_pc_cfg<P5, 4, 1, true>(ctx, v, xq, sx, y, m, row0, nrows)
                           : launch_mmq_pc_cfg<P5, 4, 1, false>(ctx, v, xq, sx, y, m, row0, nrows);
    else if (c == 2) done = false;   // 64 x 64: below
    else done = ldm ? launch_mmq_pc_cfg<P5, 2, 2, true>(ctx, v, xq, sx, y, m, row0, nrows)
                    : launch_mmq_pc_cfg<P5, 2, 2, false>(ctx, v, xq, sx, y, m, row0, nrows);
    // 64 x 64 (60 KiB: also fits sm_75's 64 KiB), then the 2c kernel if even that is refused
    if (!done) done = ldm ? launch_mmq_pc_cfg<P5, 2, 1, true>(ctx, v, xq, sx, y, m, row0, nrows)
                          : launch_mmq_pc_cfg<P5, 2, 1, false>(ctx, v, xq, sx, y, m, row0, nrows);
    if (!done)
        k_nra_mmq_b4c<2, P5><<<dim3((unsigned)((nrows + 127) / 128), (unsigned)((m + MMQ_BN - 1) / MMQ_BN)), MMQ_THREADS, 0,
                               ctx->stream>>>(v, xq, sx, y, m, row0, nrows);
}

atse_cuda_status check_nra(int rows, int cols, int kind, int bits, int group) {
    if (kind == KIND_DOT) {
        if ((bits != 4 && bits != 5) || group != 32) { set_error("nra: the dot trellis (kind 18) has 4 or 5 bits and groups of 32"); return ATSE_CUDA_ERR_INVALID_ARG; }
        kind = NRA_SSFG;
    }
    if (kind == 9 || kind == 10) {   // planar SSF / SSFG b5 (see NraView::planar)
        if (bits != 5) { set_error("nra: planar kinds 9 / 10 are b5 only"); return ATSE_CUDA_ERR_INVALID_ARG; }
        kind -= 8;
    }
    bool ok = rows > 0 && cols > 0 && cols % 32 == 0 && bits >= 1 && bits <= 8;
    if (kind == NRA_SSFG) ok = ok && group > 0 && group % 32 == 0 && cols % group == 0;
    else if (kind == NRA_SSF || kind == NRA_SBE) ok = ok && group == 0;
    else ok = false;   // ECSQ: entropy-coded states are not executed on the GPU in v0.1
    if (!ok) {
        set_error("nra: bad shape / params (kinds 1-3, cols % 32 == 0, bits 1..8, SSFG group % 32 == 0)");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    return ATSE_CUDA_OK;
}

// ---- Gen 1 (2026-11-27, opt-in ATSE_MMQ_ACTRES): residual int8 activations in the MMQ prompt path ----------------
// v = x * c per 32-block: s1 = amax|v| / 127, q1 = rn(v / s1) (exactly as k_mmq_xq), then q2 = rn(128 (v / s1 - q1)),
// |q2| <= 64, so v ~= s1 (q1 + q2 / 128): the residual scale is fixed at s1 / 128 (a power of two of the main one),
// and a fused kernel can combine the two int8 products exactly in int32 (128 cv1 + cv2), as the residual level table.
// Scratch per linear: xq1 [m, k] | s1 [m, k/32] f32 | xq2 [m, k] | s2 = s1 / 128 [m, k/32] f32 (the first half is the
// plain layout), i.e. twice atse_cuda_nra_mmq_quant's plain size.
// ATSE_MMQ_ACTRES=1: fused (k_nra_mmq_b4c AR, 32-token tiles; with the residual table TR as well:
// 128 cv(t8, q1) + cv(tr, q1) + cv(t8, q2), the tr * q2 term (2^-14) dropped, |.| <= 66.6 M), for the cp.async
// kernels (ATSE_MMQ_WM=2c / 2d and planar b5); other MMQ variants use the reference form.
// ATSE_MMQ_ACTRES=2: reference form: the plain MMQ GEMM runs twice, on (xq1, s1) and (xq2, s2), and the outputs are
// added (the product is linear in the activations, so this equals the fused form up to float summation order).
// Per-call override (atse_cuda_mmq_actres_override: -1 = the variable only, 0 = off, 1 = the variable's mode).
static int mmq_actres_mode() {
    static const int m = [] { const char* e = getenv("ATSE_MMQ_ACTRES"); return e ? (e[0] == '1' ? 1 : e[0] == '2' ? 2 : 0) : 0; }();
    return m;
}
static bool mmq_actres_on() { return atse_mmq_actres_override_on != 0 && mmq_actres_mode() != 0; }

// Output scratch of the reference form (grown on demand, per device, kept for the process).
static float* mmq_actres_tmp(int dev, size_t n) {
    static float* buf[64] = {};
    static size_t cap[64] = {};
    if (dev < 0 || dev >= 64) return nullptr;
    if (cap[dev] < n) {
        if (buf[dev]) cudaFree(buf[dev]);
        buf[dev] = nullptr;
        cap[dev] = 0;
        if (cudaMalloc(&buf[dev], n * sizeof(float)) != cudaSuccess) return nullptr;
        cap[dev] = n;
    }
    return buf[dev];
}

__global__ void k_mmq_xq_res(const float* __restrict__ x, const float* __restrict__ c, int8_t* __restrict__ xq,
                             float* __restrict__ sx, int8_t* __restrict__ xq2, float* __restrict__ sx2, int64_t total,
                             int K) {
    const int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;   // one warp = one 32-block (K % 32 == 0)
    const float v = e < total ? __ldg(x + e) * __ldg(c + (int)(e % K)) : 0.f;
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    const float s = a / 127.f;
    if (e < total) {
        const float u = s > 0.f ? v / s : 0.f;
        const int q1 = __float2int_rn(u);
        xq[e] = (int8_t)q1;
        xq2[e] = (int8_t)__float2int_rn((u - (float)q1) * 128.f);
        if ((threadIdx.x & 31) == 0) {
            sx[e >> 5] = s;
            sx2[e >> 5] = s * (1.f / 128.f);
        }
    }
}

__global__ void k_add_f32(float* __restrict__ y, const float* __restrict__ t, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += t[i];
}

atse_cuda_status mmq_gemm_one(atse_cuda_ctx* ctx, const NraView& v, const int8_t* xq, const float* sx, float* yout,
                              int m, int kind, int group, int row0, int nrows);

}  // namespace

extern "C" {

atse_cuda_status atse_cuda_nra_dequant_bf16(atse_cuda_ctx* ctx, uint64_t words, uint64_t aux, uint64_t out,
                                           int32_t rows, int32_t cols, int32_t kind, int32_t bits, int32_t group,
                                           int32_t row0, int32_t nrows) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_nra(rows, cols, kind, bits, group);
    if (s != ATSE_CUDA_OK) return s;
    if (row0 < 0 || nrows <= 0 || row0 + nrows > rows) {
        set_error("nra_dequant: row range out of bounds");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    NraView v = make_nra(words, aux, rows, cols, kind, bits, group);
    __nv_bfloat16* o = dptr<__nv_bfloat16>(out);
    if (sbe_fast_ok(v) && (reinterpret_cast<uintptr_t>(o) & 15) == 0) {   // canonical order, bit-identical
        launch_sbe_dequant(v, ctx->stream, o, row0, nrows);
        return launch_status("nra_dequant");
    }
    if (v.planar && v.cols % 32 == 0 && (reinterpret_cast<uintptr_t>(o) & 15) == 0) {   // planar b5 (bit-identical)
        const uint64_t n8 = (uint64_t)nrows * (cols / 8);
        const unsigned g8 = (unsigned)((n8 + 255) / 256 < 65535 * 8 ? (n8 + 255) / 256 : 65535 * 8);
        k_nra_dequant_p5<<<g8, 256, 0, ctx->stream>>>(v, o, row0, nrows);
        return launch_status("nra_dequant");
    }
    if (nra_kernel_choice() >= 3 && !v.planar && !v.dot && vec_ok(v, o)) {   // 8 elements per thread (bit-identical values)
        const uint64_t n8 = (uint64_t)nrows * (cols / 8);
        const unsigned g8 = (unsigned)((n8 + 255) / 256 < 65535 * 8 ? (n8 + 255) / 256 : 65535 * 8);
        if (bits == 2) k_nra_dequant_vec<2><<<g8, 256, 0, ctx->stream>>>(v, o, row0, nrows);
        else if (bits == 3) k_nra_dequant_vec<3><<<g8, 256, 0, ctx->stream>>>(v, o, row0, nrows);
        else if (bits == 4) k_nra_dequant_vec<4><<<g8, 256, 0, ctx->stream>>>(v, o, row0, nrows);
        else k_nra_dequant_vec<5><<<g8, 256, 0, ctx->stream>>>(v, o, row0, nrows);
        return launch_status("nra_dequant");
    }
    uint64_t n = (uint64_t)nrows * cols;
    unsigned grid = (unsigned)((n + 255) / 256 < 65535 * 8 ? (n + 255) / 256 : 65535 * 8);
    k_nra_dequant<<<grid, 256, 0, ctx->stream>>>(v, o, row0, nrows);
    return launch_status("nra_dequant");
}

atse_cuda_status atse_cuda_nra_gemv(atse_cuda_ctx* ctx, uint64_t x, uint64_t words, uint64_t aux, uint64_t y,
                                   int32_t m, int32_t n, int32_t k, int32_t kind, int32_t bits, int32_t group) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_nra(n, k, kind, bits, group);
    if (s != ATSE_CUDA_OK) return s;
    if (kind >= 8) { set_error("nra_gemv: planar b5 runs only through nra_q8_gemv / dequant"); return ATSE_CUDA_ERR_INVALID_ARG; }
    if (m <= 0) {
        set_error("nra_gemv: m must be positive");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    NraView v = make_nra(words, aux, n, k, kind, bits, group);
    const int warps = 4;
    dim3 grid((n + warps - 1) / warps);
    // ATSE_NRA_KERNEL=generic|v2|v3 (or ATSE_NRA_GENERIC=1) selects the kernel, for A/B measurements.
    const int choice = nra_kernel_choice();
    if (sbe_fast_ok(v)) {   // vectorized SBE (any m); ATSE_NRA_KERNEL=generic selects the generic kernel
        if (m == 1) launch_sbe_gemv<1, false>(v, ctx->stream, dptr<float>(x), dptr<float>(y), m);
        else launch_sbe_gemv<4, false>(v, ctx->stream, dptr<float>(x), dptr<float>(y), m);
        return launch_status("nra_gemv");
    }
    if (choice == 4 && m == 1 && v.bits <= 4 && vec_ok(v, dptr<float>(x)) &&
        launch_nra_gemv_v4(v, ctx->device, ctx->stream, dptr<float>(x), dptr<float>(y))) {
        // v4 (Phase 4): x*c in shared memory, 4 rows per warp (single-token decode)
    } else if (choice == 5 && v.bits <= 4 && vec_ok(v, dptr<float>(x))) {
        if (m == 1) launch_nra_gemv_v5<1>(v, grid, warps * 32, ctx->stream, dptr<float>(x), dptr<float>(y), m);
        else launch_nra_gemv_v5<4>(v, grid, warps * 32, ctx->stream, dptr<float>(x), dptr<float>(y), m);
    } else if ((choice == 3 || choice == 6 || choice == 7) && vec_ok(v, dptr<float>(x))) {
        if (m == 1) launch_nra_gemv_vec<1>(v, grid, warps * 32, ctx->stream, dptr<float>(x), dptr<float>(y), m);
        else launch_nra_gemv_vec<4>(v, grid, warps * 32, ctx->stream, dptr<float>(x), dptr<float>(y), m);
    } else if (choice == 0) {
        if (m == 1) k_nra_gemv<1><<<grid, warps * 32, 0, ctx->stream>>>(v, dptr<float>(x), dptr<float>(y), m);
        else k_nra_gemv<4><<<grid, warps * 32, 0, ctx->stream>>>(v, dptr<float>(x), dptr<float>(y), m);
    } else if (m == 1) {
        launch_nra_gemv<1>(v, grid, warps * 32, ctx->stream, dptr<float>(x), dptr<float>(y), m);
    } else {
        launch_nra_gemv<4>(v, grid, warps * 32, ctx->stream, dptr<float>(x), dptr<float>(y), m);
    }
    return launch_status("nra_gemv");
}

atse_cuda_status atse_cuda_nra_gemv_xc(atse_cuda_ctx* ctx, uint64_t x, uint64_t xc, uint64_t words, uint64_t aux,
                                      uint64_t y, int32_t n, int32_t k, int32_t kind, int32_t bits, int32_t group) {
    ATSE_ENTER(ctx);
    if (kind >= 8) { set_error("nra_gemv_xc: planar b5 runs only through nra_q8_gemv / dequant"); return ATSE_CUDA_ERR_INVALID_ARG; }
    atse_cuda_status s = check_nra(n, k, kind, bits, group);
    if (s != ATSE_CUDA_OK) return s;
    NraView v = make_nra(words, aux, n, k, kind, bits, group);
    const int choice = nra_kernel_choice();
    if (sbe_fast_ok(v) && (reinterpret_cast<uintptr_t>(dptr<float>(x)) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(v.aux) & 15) == 0 && (reinterpret_cast<uintptr_t>(dptr<float>(xc)) & 15) == 0) {
        // SBE single token: xc = x * c once (c is the first aux field of SBE), then sign sums on xc
        k_nra_xc<<<(k / 4 + 255) / 256, 256, 0, ctx->stream>>>(dptr<float>(x), v.aux, dptr<float>(xc), k);
        launch_sbe_gemv<1, true>(v, ctx->stream, dptr<float>(xc), dptr<float>(y), 1);
        return launch_status("nra_gemv_xc");
    }
    // v7 (opt-in): int8 activations + int8 level table + dp4a, b4 SSF/SSFG only; anything else falls through to v6
    if (choice == 7 && bits == 4 && (kind == NRA_SSF || kind == NRA_SSFG) && k % 32 == 0 &&
        (reinterpret_cast<uintptr_t>(dptr<float>(xc)) & 15) == 0) {
        int8_t* xq = dptr<int8_t>(xc);
        float* sx = reinterpret_cast<float*>(xq + k);          // k % 32 == 0: 4-byte aligned, inside the 4k-byte buffer
        k_nra_xq<<<(k + 255) / 256, 256, 0, ctx->stream>>>(dptr<float>(x), v.aux + v.rows, xq, sx, k);
        const int warps = 4;
        k_nra_gemv_dp4a<<<(n + warps - 1) / warps, warps * 32, 0, ctx->stream>>>(v, xq, sx, dptr<float>(y));
        return launch_status("nra_gemv_xc");
    }
    // v6 is the default single-token path (Phase 4B: +3% at 0.6B to +28% at 8B over v3, 3 repeats,
    // same window); ATSE_NRA_KERNEL=v3|v2|v4|v5|generic selects another kernel through atse_cuda_nra_gemv
    if ((choice != 6 && choice != 7) || bits > 4 || !vec_ok(v, dptr<float>(x)) ||
        (reinterpret_cast<uintptr_t>(dptr<float>(xc)) & 15) != 0) {
        return atse_cuda_nra_gemv(ctx, x, words, aux, y, 1, n, k, kind, bits, group);
    }
    k_nra_xc<<<(k / 4 + 255) / 256, 256, 0, ctx->stream>>>(dptr<float>(x), v.aux + v.rows, dptr<float>(xc), k);
    const int warps = 4;
    const dim3 grid((n + warps - 1) / warps);
    if (bits == 2) k_nra_gemv_xc<2><<<grid, warps * 32, 0, ctx->stream>>>(v, dptr<float>(xc), dptr<float>(y));
    else if (bits == 3) k_nra_gemv_xc<3><<<grid, warps * 32, 0, ctx->stream>>>(v, dptr<float>(xc), dptr<float>(y));
    else k_nra_gemv_xc<4><<<grid, warps * 32, 0, ctx->stream>>>(v, dptr<float>(xc), dptr<float>(y));
    return launch_status("nra_gemv_xc");
}

// ---- Prefill MMQ (opt-in ATSE_PREFILL=mmq). Additive symbols; the Rust bindings load them as optional, so an
// older DLL keeps working and the engine simply keeps the bf16-dequant + cuBLAS path. Not yet run or tested. ----
atse_cuda_status atse_cuda_nra_mmq_supported(int32_t k, int32_t kind, int32_t bits, int32_t group) {
    if (kind == KIND_DOT && group == 32) { kind = NRA_SSFG; if (bits == 5) bits = 4; }   // the same checks for both widths
    if ((kind == 9 || kind == 10) && bits == 5) { kind -= 8; bits = 4; }   // planar b5: cp.async kernel (same checks)
    return (bits == 4 && (kind == NRA_SSF || kind == NRA_SSFG) && k > 0 && k % MMQ_KS == 0 &&
            (kind != NRA_SSFG || (group > 0 && group % 32 == 0 && k % group == 0)))
               ? ATSE_CUDA_OK : ATSE_CUDA_ERR_INVALID_ARG;
}

atse_cuda_status atse_cuda_nra_mmq_quant(atse_cuda_ctx* ctx, uint64_t x, uint64_t aux, uint64_t q, int32_t m,
                                        int32_t n, int32_t k) {
    ATSE_ENTER(ctx);
    if (m <= 0 || n <= 0 || k <= 0 || k % MMQ_KS != 0) {
        set_error("nra_mmq_quant: m, n > 0 and k % 128 == 0 required");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int64_t total = (int64_t)m * k;
    int8_t* xq = dptr<int8_t>(q);
    float* sx = reinterpret_cast<float*>(xq + total);     // k % 128 == 0: 4-byte aligned
    const float* c = dptr<float>(aux) + n;                // SSF / SSFG aux: r[n], c[k], ...
    if (m == 1 && q8_res_choice()) {   // one token with residual activations (the caller provides 2k + k/4 bytes)
        k_xq_res<<<(unsigned)((k + 255) / 256), 256, 0, ctx->stream>>>(dptr<float>(x), c, xq, k);
        return launch_status("nra_mmq_quant");
    }
    if (m > 1 && mmq_actres_on()) {   // residual activations (ATSE_MMQ_ACTRES, m > 1 only): the caller provides twice the plain scratch
        int8_t* xq2 = xq + total + total / 32 * 4;
        k_mmq_xq_res<<<(unsigned)((total + 255) / 256), 256, 0, ctx->stream>>>(
            dptr<float>(x), c, xq, sx, xq2, reinterpret_cast<float*>(xq2 + total), total, k);
        return launch_status("nra_mmq_quant");
    }
    if (m > 1 && mmq_a128()) {   // 2026-11-29: one scale per 128-K block (k % 128 == 0 checked above)
        const int64_t warps = total / 128;
        k_mmq_xq128<<<(unsigned)((warps * 32 + 255) / 256), 256, 0, ctx->stream>>>(dptr<float>(x), c, xq, sx, total, k);
        return launch_status("nra_mmq_quant");
    }
    k_mmq_xq<<<(unsigned)((total + 255) / 256), 256, 0, ctx->stream>>>(dptr<float>(x), c, xq, sx, total, k);
    return launch_status("nra_mmq_quant");
}

atse_cuda_status atse_cuda_nra_mmq_gemm(atse_cuda_ctx* ctx, uint64_t q, uint64_t words, uint64_t aux, uint64_t y,
                                       int32_t m, int32_t n, int32_t k, int32_t kind, int32_t bits, int32_t group,
                                       int32_t row0, int32_t nrows) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_nra(n, k, kind, bits, group);
    if (s != ATSE_CUDA_OK) return s;
    if (atse_cuda_nra_mmq_supported(k, kind, bits, group) != ATSE_CUDA_OK) {
        set_error("nra_mmq_gemm: only SSF / SSFG b4 with k % 128 == 0 (SSFG group % 32 == 0)");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (m <= 0 || row0 < 0 || nrows <= 0 || row0 + nrows > n) {
        set_error("nra_mmq_gemm: bad m or row range");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    NraView v = make_nra(words, aux, n, k, kind, bits, group);
    const int8_t* xq = dptr<int8_t>(q);
    const float* sx = reinterpret_cast<const float*>(xq + (int64_t)m * k);
    const int wmc = mmq_wm_choice();
    if (m > 1 && mmq_actres_on() &&
        (mmq_actres_mode() == 2 || (!v.planar && !v.dot && wmc != 6 && wmc != 8) || (v.planar && (wmc == 7 || wmc >= 9)))) {
        // Gen 1 (opt-in ATSE_MMQ_ACTRES=2, m > 1; or =1 with a kernel variant that has no fused form): residual activations, reference two-pass form
        float* yp = dptr<float>(y);
        const size_t ny = (size_t)m * nrows;
        float* tmp = mmq_actres_tmp(ctx->device, ny);
        if (!tmp) { set_error("nra_mmq_gemm: residual-activation scratch allocation failed"); return ATSE_CUDA_ERR_OUT_OF_MEMORY; }
        const int8_t* xq2 = xq + (int64_t)m * k + (int64_t)m * (k / 32) * 4;
        const float* sx2 = reinterpret_cast<const float*>(xq2 + (int64_t)m * k);
        atse_cuda_status s1 = mmq_gemm_one(ctx, v, xq, sx, yp, m, kind, group, row0, nrows);
        if (s1 != ATSE_CUDA_OK) return s1;
        s1 = mmq_gemm_one(ctx, v, xq2, sx2, tmp, m, kind, group, row0, nrows);
        if (s1 != ATSE_CUDA_OK) return s1;
        k_add_f32<<<(unsigned)((ny + 255) / 256), 256, 0, ctx->stream>>>(yp, tmp, ny);
        return launch_status("nra_mmq_gemm");
    }
    return mmq_gemm_one(ctx, v, xq, sx, dptr<float>(y), m, kind, group, row0, nrows);
}

}  // extern "C"
namespace {
atse_cuda_status mmq_gemm_one(atse_cuda_ctx* ctx, const NraView& v, const int8_t* xq, const float* sx, float* yout,
                              int m, int kind, int group, int row0, int nrows) {
    const uint64_t y = reinterpret_cast<uint64_t>(yout);
    if (v.dot) {
        if (v.bits == 5) launch_mmq_dot<true>(ctx, v, xq, sx, yout, m, row0, nrows);
        else launch_mmq_dot<false>(ctx, v, xq, sx, yout, m, row0, nrows);
        return launch_status("nra_mmq_gemm");
    }
    if (const int w3 = mmq_wm_choice(); w3 >= 9) {   // 2026-11-30 MMQ rewrite (ATSE_MMQ_WM=3 / 3b)
        if (v.planar) launch_mmq_v3<true>(ctx, v, xq, sx, dptr<float>(y), m, row0, nrows, w3);
        else launch_mmq_v3<false>(ctx, v, xq, sx, dptr<float>(y), m, row0, nrows, w3);
        return launch_status("nra_mmq_gemm");
    }
    if (v.planar && mmq_wm_choice() == 7) return launch_mmq_cx8<true>(ctx, v, xq, sx, dptr<float>(y), m, row0, nrows);
    if (v.planar) {   // planar b5: only the cp.async kernels read this layout
        const dim3 grid((unsigned)((nrows + 127) / 128), (unsigned)((m + MMQ_BN - 1) / MMQ_BN));
        (void)grid;
        if (mmq_wm_choice() == 8) launch_mmq_b4c<true, true>(ctx, v, xq, sx, dptr<float>(y), m, row0, nrows);
        else launch_mmq_b4c<true, false>(ctx, v, xq, sx, dptr<float>(y), m, row0, nrows);
        return launch_status("nra_mmq_gemm");
    }
    if (const int wm = mmq_wm_choice(); wm >= 2) {   // opt-in variants: 32 rows per warp, 128 rows per block
        const dim3 grid((unsigned)((nrows + 127) / 128), (unsigned)((m + MMQ_BN - 1) / MMQ_BN));
        const bool fold = (wm == 3 || wm == 5) && (kind == NRA_SSF || group % MMQ_KS == 0);
        float* yp = dptr<float>(y);
        if (wm == 7) return launch_mmq_cx8<false>(ctx, v, xq, sx, yp, m, row0, nrows);
        if (wm == 6 || wm == 8) {
            if (wm == 8) launch_mmq_b4c<false, true>(ctx, v, xq, sx, yp, m, row0, nrows);
            else launch_mmq_b4c<false, false>(ctx, v, xq, sx, yp, m, row0, nrows);
            return launch_status("nra_mmq_gemm");
        }
        if (wm >= 4) {
            if (fold) k_nra_mmq_b4p<2, true><<<grid, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, yp, m, row0, nrows);
            else k_nra_mmq_b4p<2, false><<<grid, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, yp, m, row0, nrows);
        } else if (fold) {
            k_nra_mmq_b4w<2, true><<<grid, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, yp, m, row0, nrows);
        } else {
            k_nra_mmq_b4w<2, false><<<grid, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, yp, m, row0, nrows);
        }
        return launch_status("nra_mmq_gemm");
    }
    const dim3 grid((unsigned)((nrows + MMQ_BM - 1) / MMQ_BM), (unsigned)((m + MMQ_BN - 1) / MMQ_BN));
    k_nra_mmq_b4<<<grid, MMQ_THREADS, 0, ctx->stream>>>(v, xq, sx, dptr<float>(y), m, row0, nrows);
    return launch_status("nra_mmq_gemm");
}
}  // namespace
extern "C" {

// Gen 1 (optional symbol): override the residual level of the q8 decode kernels for the following launches
// (0 / 1 / 2; -1 = ATSE_DECODE_Q8_RES). The caller's scratch must fit the larger layout when the level is > 0.
atse_cuda_status atse_cuda_mmq_res_override(int32_t on) {
    if (on < -1 || on > 1) { set_error("mmq_res_override: -1, 0 or 1"); return ATSE_CUDA_ERR_INVALID_ARG; }
    atse_mmq_res_override_on = on;
    return ATSE_CUDA_OK;
}

// Gen 1 (optional symbol, 2026-11-27): residual int8 activations for the following MMQ quant / GEMM launches
// (-1 = ATSE_MMQ_ACTRES only, 0 = off, 1 = the variable's mode). With it on, the quant scratch must be twice the plain size.
atse_cuda_status atse_cuda_mmq_actres_override(int32_t on) {
    if (on < -1 || on > 1) { set_error("mmq_actres_override: -1, 0 or 1"); return ATSE_CUDA_ERR_INVALID_ARG; }
    atse_mmq_actres_override_on = on;
    return ATSE_CUDA_OK;
}

// 2026-11-30 (optional symbol, MMQ rewrite tests): the MMQ kernel for the following launches, as mmq_wm_choice
// returns it (-1 = ATSE_MMQ_WM; 1 = b4, 6 = 2c, 9 = v3 copy, 10 .. 15 = k_nra_mmq_pc variants).
atse_cuda_status atse_cuda_mmq_kernel_override(int32_t k) {
    if (k < -1 || k > 15) { set_error("mmq_kernel_override: -1 .. 15"); return ATSE_CUDA_ERR_INVALID_ARG; }
    atse_mmq_kernel_override = k;
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_q8_res_override(int32_t level) {
    if (level < -1 || level > 2) { set_error("q8_res_override: level -1..2"); return ATSE_CUDA_ERR_INVALID_ARG; }
    atse_q8_res_override_level = level;
    return ATSE_CUDA_OK;
}

// ---- Gen 1 D2 decode (opt-in ATSE_DECODE=q8, chosen by the engine). Additive optional symbols, as MMQ. ----
atse_cuda_status atse_cuda_nra_q8_supported(int32_t k, int32_t kind, int32_t bits, int32_t group) {
    if (kind == KIND_DOT && group == 32 && (bits == 4 || bits == 5)) kind = NRA_SSFG;
    if ((kind == 9 || kind == 10) && bits == 5) kind -= 8;   // planar b5 (k % 128 == 0 below)
    return ((bits == 4 || (bits == 5 && k % 128 == 0)) && (kind == NRA_SSF || kind == NRA_SSFG) && k > 0 &&
            k % 32 == 0 && (kind != NRA_SSFG || (group > 0 && group % 32 == 0 && k % group == 0)))
               ? ATSE_CUDA_OK : ATSE_CUDA_ERR_INVALID_ARG;
}

// y[nrows] = rows [row0, row0 + nrows) of the NRA weight applied to ONE token quantized by atse_cuda_nra_mmq_quant
// (m = 1: q = int8 xq[k] then f32 s[k/32]). k % 128 == 0 is NOT required here, but nra_mmq_quant requires it.
atse_cuda_status atse_cuda_nra_q8_gemv(atse_cuda_ctx* ctx, uint64_t q, uint64_t words, uint64_t aux, uint64_t y,
                                      int32_t n, int32_t k, int32_t kind, int32_t bits, int32_t group, int32_t row0,
                                      int32_t nrows) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_nra(n, k, kind, bits, group);
    if (s != ATSE_CUDA_OK) return s;
    if (atse_cuda_nra_q8_supported(k, kind, bits, group) != ATSE_CUDA_OK) {
        set_error("nra_q8_gemv: only SSF / SSFG b4 (k % 32 == 0) or b5 (k % 128 == 0), SSFG group % 32 == 0");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (row0 < 0 || nrows <= 0 || row0 + nrows > n) {
        set_error("nra_q8_gemv: bad row range");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (((words | q) & 15) != 0) {
        set_error("nra_q8_gemv: words and activations must be 16-byte aligned");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    NraView v = make_nra(words, aux, n, k, kind, bits, group);
    const int8_t* xq = dptr<int8_t>(q);
    const float* sx = reinterpret_cast<const float*>(xq + k);
    const int R = q8_rows_choice(), rows_per_cta = 4 * R;
    int gshift = -1;   // log2(group / 32) when it is a power of two (SSFG), else the kernel divides
    if ((kind & 7) == NRA_SSFG && ((group / 32) & (group / 32 - 1)) == 0)
        for (gshift = 0; (32 << gshift) < group; ++gshift) {}
    const unsigned grid = (unsigned)((nrows + rows_per_cta - 1) / rows_per_cta);
    float* yp = dptr<float>(y);
    if (v.dot) {
        if (q8_res_choice()) { set_error("nra_q8_gemv: no residual activations with the dot trellis"); return ATSE_CUDA_ERR_INVALID_ARG; }
        if (bits == 5) k_nra_q8_gemv_dot<1, true, true><<<(unsigned)((nrows + 3) / 4), 128, 0, ctx->stream>>>(v, xq, sx, yp, row0, nrows, 1);
        else k_nra_q8_gemv_dot<1, true><<<(unsigned)((nrows + 3) / 4), 128, 0, ctx->stream>>>(v, xq, sx, yp, row0, nrows, 1);
        return launch_status("nra_q8_gemv");
    }
    // residual activations (ATSE_DECODE_Q8_RES=1): second int8 set after the first (see q8_res_choice)
    const int8_t* xq2 = q8_res_choice() ? xq + k + k / 8 : nullptr;
    const float* sx2 = xq2 ? reinterpret_cast<const float*>(xq2 + k) : nullptr;
    if (v.planar) {   // planar b5: one row per warp
        k_nra_q8_gemv_p5<<<(unsigned)((nrows + 3) / 4), 128, 0, ctx->stream>>>(v, xq, sx, yp, row0, nrows, gshift, xq2, sx2,
                                                                               q8_res_choice() == 2);
        return launch_status("nra_q8_gemv");
    }
    if (bits == 5) {   // k_nra_q8_gemv_b5<R>: ATSE_DECODE_Q8_R = 1 (default) | 2; 4 runs as 2
        if (R >= 2) k_nra_q8_gemv_b5<2><<<(unsigned)((nrows + 7) / 8), 128, 0, ctx->stream>>>(v, xq, sx, yp, row0, nrows, gshift, xq2, sx2);
        else k_nra_q8_gemv_b5<1><<<(unsigned)((nrows + 3) / 4), 128, 0, ctx->stream>>>(v, xq, sx, yp, row0, nrows, gshift, xq2, sx2);
        return launch_status("nra_q8_gemv");
    }
    const bool tres = q8_res_choice() == 2;
    if (R == 4) k_nra_q8_gemv<4><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, yp, row0, nrows, gshift, xq2, sx2, tres);
    else if (R == 2) k_nra_q8_gemv<2><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, yp, row0, nrows, gshift, xq2, sx2, tres);
    else k_nra_q8_gemv<1><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, yp, row0, nrows, gshift, xq2, sx2, tres);
    return launch_status("nra_q8_gemv");
}

// Gen 1 Track 2.1 (optional symbol, 2026-11-27, UNTESTED): y [m, nrows] = rows [row0, row0 + nrows) of the NRA weight
// applied to m (2..8) tokens quantized by atse_cuda_nra_mmq_quant(m) (xq [m, k], then s [m, k/32]); b4 (kinds 1 / 2)
// or planar b5 (9 / 10). Per token bit-identical to atse_cuda_nra_q8_gemv (m = 1, ATSE_DECODE_Q8_R = 1, no residuals).
atse_cuda_status atse_cuda_nra_q8_gemv_mt(atse_cuda_ctx* ctx, uint64_t q, uint64_t words, uint64_t aux, uint64_t y,
                                         int32_t n, int32_t k, int32_t kind, int32_t bits, int32_t group, int32_t row0,
                                         int32_t nrows, int32_t m) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_nra(n, k, kind, bits, group);
    if (s != ATSE_CUDA_OK) return s;
    const bool p5 = kind >= 8 && bits == 5, b4 = kind < 8 && bits == 4, dot = kind == KIND_DOT;
    if (!(p5 || b4 || dot) || m < 1 || m > 32 || k % 128 || atse_cuda_nra_q8_supported(k, kind, bits, group) != ATSE_CUDA_OK ||
        row0 < 0 || nrows <= 0 || row0 + nrows > n || ((words | q) & 15)) {
        set_error("nra_q8_gemv_mt: b4 or planar b5, 1 <= m <= 32, k % 128 == 0, valid row range, 16-byte aligned");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (q8_res_choice()) { set_error("nra_q8_gemv_mt: residual activations not supported"); return ATSE_CUDA_ERR_INVALID_ARG; }
    NraView v = make_nra(words, aux, n, k, kind, bits, group);
    const int8_t* xq = dptr<int8_t>(q);
    const float* sx = reinterpret_cast<const float*>(xq + (size_t)m * k);
    int gshift = -1;
    if ((kind & 7) == NRA_SSFG && ((group / 32) & (group / 32 - 1)) == 0)
        for (gshift = 0; (32 << gshift) < group; ++gshift) {}
    const unsigned grid = (unsigned)((nrows + 3) / 4);
    float* yp = dptr<float>(y);
#define MT_LAUNCH(MM)                                                                                                  \
    if (dot && bits == 5) k_nra_q8_gemv_dot<MM, false, true><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, yp, row0, nrows, m); \
    else if (dot) k_nra_q8_gemv_dot<MM, false><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, yp, row0, nrows, m);         \
    else if (p5) k_nra_q8_gemv_mt<MM, true><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, yp, row0, nrows, gshift, m);        \
    else k_nra_q8_gemv_mt<MM, false><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, yp, row0, nrows, gshift, m);
    // M1 (2026-12-12): 16 / 32 rows for multi-user batched decode (each weight block still read once)
    if (m <= 2) { MT_LAUNCH(2) }
    else if (m <= 4) { MT_LAUNCH(4) }
    else if (m <= 8) { MT_LAUNCH(8) }
    else if (m <= 16) { MT_LAUNCH(16) }
    else { MT_LAUNCH(32) }
#undef MT_LAUNCH
    return launch_status("nra_q8_gemv_mt");
}

// P2 (2026-12-13, UNTESTED: written without the GPU): tensor-core multi-token GEMM for batched decode of 2..16 users,
// NRA b4 (SSF / SSFG, non-planar), after the idea of vLLM's Marlin kernel: at a few tokens the work must stay bound by
// the weight reads, not by the arithmetic. k_nra_q8_gemv_mt spends ~150 instructions per lane for every 16 weight bytes
// at 8 tokens (one row per warp, every token's activations reloaded per row, 8 dp4a per token), so an 8-user step cost
// as much as a 16-user MMQ step (13.9 vs 14.1 ms on a 9B hybrid model). Here one warp owns 16 rows and one int8 MMA m16n8k32 does
// 16 rows x 8 tokens x one 32-block:
//   * thread (g = lane / 4, t = lane % 4) loads, per 128-column stage and row (g, g + 8), the 32-bit code word t of
//     each 32-block j (word 4 j + t of the stage = columns 8 t .. 8 t + 7 of block j); the 4 threads of a group read a
//     row's 16 contiguous bytes per block, so every 32-byte sector is used whole (through L1);
//   * lut16 turns the low / high 4 codes into the int8 levels a0 / a2 (row g) and a1 / a3 (row g + 8): the k-slots
//     4 t .. 4 t + 3 of the MMA hold columns 8 t .. 8 t + 3 of the block and slots 16 + 4 t .. hold 8 t + 4 .. 8 t + 7.
//     The B fragment uses the same column order (b0 / b1 = token g's int8 activations at 8 t .. 8 t + 7: one 8-byte
//     load), so the int32 dot product is exact whatever the slot order;
//   * per block the int32 results are scaled by m_ig (SSFG modifier) * s_tb (the token's block scale) into f32
//     accumulators; y = r_i * t_phi * acc, as the q8 GEMVs.
// Split-K (mmq_splits) keeps >= 2 blocks per SM; the partial sums are added in a fixed order (deterministic).
// Not bit-identical to the m = 1 GEMV (another f32 order): the verify step keeps k_nra_q8_gemv_mt.
}  // extern "C" (the kernel template needs C++ linkage)
namespace {
template <int NTILE, bool DOT = false>
__global__ void __launch_bounds__(128) k_nra_tc_small(NraView v, const int8_t* __restrict__ xq,
                                                     const float* __restrict__ sx, float* __restrict__ y, int row0,
                                                     int nrows, int gshift, int m, int kpb, size_t split_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float* r = v.aux;
    const float* atbl = r + v.rows + v.cols;
    const int lane = threadIdx.x & 31;
    // int8 level table (as k_nra_q8_gemv_mt, 16 levels)
    const float lv = lane < 16 ? __ldg(atbl + lane) : 0.f;
    float tmax = fabsf(lv);
    for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, o));
    const float tphi = DOT ? 4.f * DOT_S : tmax / 127.f;
    const int q8l = lane < 16 && tphi > 0.f ? __float2int_rn(lv / tphi) : 0;
    uint32_t pk = (uint32_t)(uint8_t)(int8_t)q8l << (8 * (lane & 3));
    pk |= __shfl_xor_sync(0xffffffff, pk, 1);
    pk |= __shfl_xor_sync(0xffffffff, pk, 2);
    const uint32_t t0 = __shfl_sync(0xffffffff, pk, 0), t1 = __shfl_sync(0xffffffff, pk, 4);
    const uint32_t t2 = __shfl_sync(0xffffffff, pk, 8), t3 = __shfl_sync(0xffffffff, pk, 12);
    const bool ssfg = v.kind == NRA_SSFG;
    __shared__ float mt[16];
    if (threadIdx.x < 16) mt[threadIdx.x] = ssfg ? atbl[16 + threadIdx.x] : 1.f;
    __syncthreads();
    const int warp = threadIdx.x >> 5, g = lane >> 2, tg = lane & 3;
    const int wrow = blockIdx.x * 64 + warp * 16;
    if (wrow >= nrows) return;
    const int ilA = wrow + g, ilB = wrow + g + 8;
    const int iA = row0 + min(ilA, nrows - 1), iB = row0 + min(ilB, nrows - 1);   // rows past the range: not written
    const int K = v.cols, KB = K / 32, NK = K / 128;
    const uint32_t* rowA = v.words + (size_t)iA * v.wpr + tg;
    const uint32_t* rowB = v.words + (size_t)iB * v.wpr + tg;
    const uint32_t* modA = v.words + (size_t)v.rows * v.wpr + (size_t)iA * v.mpr;
    const uint32_t* modB = v.words + (size_t)v.rows * v.wpr + (size_t)iB * v.mpr;
    const int kk0 = blockIdx.y * kpb, kk1 = min(NK, kk0 + kpb);
    float acc[NTILE][4];
#pragma unroll
    for (int nt = 0; nt < NTILE; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll 2
    for (int kk = kk0; kk < kk1; ++kk) {
        uint32_t wa[4], wb[4], na[DOT ? 4 : 1], nb[DOT ? 4 : 1];   // DOT: also the next word of the block (wraps around)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wa[j] = __ldg(rowA + kk * 16 + 4 * j);
            wb[j] = __ldg(rowB + kk * 16 + 4 * j);
            if constexpr (DOT) {
                na[j] = __ldg(rowA + kk * 16 + 4 * j + (tg == 3 ? -3 : 1));
                nb[j] = __ldg(rowB + kk * 16 + 4 * j + (tg == 3 ? -3 : 1));
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int blk = kk * 4 + j;
            uint32_t a0, a1, a2, a3;
            if constexpr (DOT) {
                dot_pair(wa[j], na[j], a0, a2);
                dot_pair(wb[j], nb[j], a1, a3);
            } else {
                a0 = (uint32_t)lut16(wa[j], t0, t1, t2, t3), a2 = (uint32_t)lut16(wa[j] >> 16, t0, t1, t2, t3);
                a1 = (uint32_t)lut16(wb[j], t0, t1, t2, t3), a3 = (uint32_t)lut16(wb[j] >> 16, t0, t1, t2, t3);
            }
            float mA = 1.f, mB = 1.f;
            if (ssfg) {
                const int gi = gshift >= 0 ? (blk >> gshift) : (blk * 32) / v.group;
                mA = mt[getbits(modA, gi, 4)];
                mB = mt[getbits(modB, gi, 4)];
            }
#pragma unroll
            for (int nt = 0; nt < NTILE; ++nt) {
                const int tb = nt * 8 + g;          // this thread's B-fragment token
                uint2 bx = make_uint2(0u, 0u);
                if (tb < m) bx = __ldg(reinterpret_cast<const uint2*>(xq + (size_t)tb * K + (size_t)blk * 32 + 8 * tg));
                int c0, c1, c2, c3;
                const int z = 0;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                             "{%10,%11,%12,%13};\n"
                             : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx.x), "r"(bx.y), "r"(z), "r"(z), "r"(z), "r"(z));
                const int tc = nt * 8 + 2 * tg;     // this thread's C-fragment tokens tc, tc + 1
                const float s0 = tc < m ? __ldg(sx + (size_t)tc * KB + blk) : 0.f;
                const float s1 = tc + 1 < m ? __ldg(sx + (size_t)(tc + 1) * KB + blk) : 0.f;
                acc[nt][0] = fmaf(mA * s0, (float)c0, acc[nt][0]);
                acc[nt][1] = fmaf(mA * s1, (float)c1, acc[nt][1]);
                acc[nt][2] = fmaf(mB * s0, (float)c2, acc[nt][2]);
                acc[nt][3] = fmaf(mB * s1, (float)c3, acc[nt][3]);
            }
        }
    }
    float* yo = y + (size_t)blockIdx.y * split_stride;
    const float rA = r[iA] * tphi, rB = r[iB] * tphi;
#pragma unroll
    for (int nt = 0; nt < NTILE; ++nt) {
        const int tc = nt * 8 + 2 * tg;
        if (ilA < nrows) {
            if (tc < m) yo[(size_t)tc * nrows + ilA] = rA * acc[nt][0];
            if (tc + 1 < m) yo[(size_t)(tc + 1) * nrows + ilA] = rA * acc[nt][1];
        }
        if (ilB < nrows) {
            if (tc < m) yo[(size_t)tc * nrows + ilB] = rB * acc[nt][2];
            if (tc + 1 < m) yo[(size_t)(tc + 1) * nrows + ilB] = rB * acc[nt][3];
        }
    }
#else
    __trap();   // the entry point refuses devices below sm_80
#endif
}
}  // namespace
extern "C" {

// P2 (optional symbol, 2026-12-13, UNTESTED): y [m, nrows] = rows [row0, row0 + nrows) of an NRA b4 weight (SSF /
// SSFG) applied to m (1..16) tokens quantized by atse_cuda_nra_mmq_quant(m) (xq [m, k], then s [m, k/32]), through
// the tensor cores (sm_80+). Same arithmetic scheme as atse_cuda_nra_q8_gemv_mt, another f32 summation order.
atse_cuda_status atse_cuda_nra_tc_small(atse_cuda_ctx* ctx, uint64_t q, uint64_t words, uint64_t aux, uint64_t y,
                                       int32_t n, int32_t k, int32_t kind, int32_t bits, int32_t group, int32_t row0,
                                       int32_t nrows, int32_t m) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_nra(n, k, kind, bits, group);
    if (s != ATSE_CUDA_OK) return s;
    if (!((kind < 8 && bits == 4) || (kind == KIND_DOT && bits == 4)) || m < 1 || m > 16 || k % 128 ||
        atse_cuda_nra_q8_supported(k, kind, bits, group) != ATSE_CUDA_OK || row0 < 0 || nrows <= 0 || row0 + nrows > n ||
        ((words | q) & 15)) {
        set_error("nra_tc_small: b4 (SSF / SSFG), 1 <= m <= 16, k % 128 == 0, valid row range, 16-byte aligned");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (q8_res_choice()) { set_error("nra_tc_small: residual activations not supported"); return ATSE_CUDA_ERR_INVALID_ARG; }
    static int major[64] = {};
    const int dev = ctx->device;
    if (dev >= 0 && dev < 64 && !major[dev]) cudaDeviceGetAttribute(&major[dev], cudaDevAttrComputeCapabilityMajor, dev);
    if (dev < 0 || dev >= 64 || major[dev] < 8) {
        set_error("nra_tc_small: needs sm_80 or newer");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    NraView v = make_nra(words, aux, n, k, kind, bits, group);
    const int8_t* xq = dptr<int8_t>(q);
    const float* sx = reinterpret_cast<const float*>(xq + (size_t)m * k);
    int gshift = -1;
    if ((kind & 7) == NRA_SSFG && ((group / 32) & (group / 32 - 1)) == 0)
        for (gshift = 0; (32 << gshift) < group; ++gshift) {}
    const int nr = (nrows + 63) / 64, nk = k / 128;
    const size_t ny = (size_t)m * nrows;
    float* part = nullptr;
    const int sp = mmq_splits(ctx, nr, nk, ny, &part);
    const int kpb = (nk + sp - 1) / sp;
    float* yp = dptr<float>(y);
    float* yo = sp > 1 ? part : yp;
    const dim3 grid((unsigned)nr, (unsigned)sp);
    if (v.dot && m <= 8) k_nra_tc_small<1, true><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, yo, row0, nrows, gshift, m, kpb, ny);
    else if (v.dot) k_nra_tc_small<2, true><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, yo, row0, nrows, gshift, m, kpb, ny);
    else if (m <= 8) k_nra_tc_small<1><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, yo, row0, nrows, gshift, m, kpb, ny);
    else k_nra_tc_small<2><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, yo, row0, nrows, gshift, m, kpb, ny);
    if (sp > 1) k_splitk_sum<<<(unsigned)((ny + 255) / 256), 256, 0, ctx->stream>>>(yp, part, ny, sp);
    return launch_status("nra_tc_small");
}

// Gen 1 D3 (optional symbol): `nparts` (1..3) NRA linears sharing x (same k, kind, bits, group), each y_p = W_p x,
// in two launches. qbuf: nparts * (k + k/8) bytes (per part: int8 x * c_p, then f32 block scales); every part's row
// count must be a multiple of 4 (else ATSE_CUDA_ERR_INVALID_ARG and the caller runs the parts separately).
atse_cuda_status atse_cuda_nra_q8_gemv_parts(atse_cuda_ctx* ctx, uint64_t x, uint64_t qbuf, int32_t nparts,
                                            const uint64_t* words, const uint64_t* aux, const uint64_t* y,
                                            const int32_t* n, int32_t k, int32_t kind, int32_t bits, int32_t group) {
    ATSE_ENTER(ctx);
    if (nparts < 1 || nparts > Q8_MAX_PARTS || k % 128 != 0 || ((qbuf | x) & 15) != 0 ||
        atse_cuda_nra_q8_supported(k, kind, bits, group) != ATSE_CUDA_OK) {
        set_error("nra_q8_gemv_parts: 1..3 parts, k % 128 == 0, q8-supported spec, 16-byte aligned x and qbuf");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    Q8Parts P{};
    P.n = nparts;
    const int res = q8_res_choice();
    if (res && kind == KIND_DOT) { set_error("nra_q8_gemv_parts: no residual activations with the dot trellis"); return ATSE_CUDA_ERR_INVALID_ARG; }
    const size_t stride = res ? (size_t)2 * k + k / 4 : (size_t)k + k / 8;   // per part (residual: two int8 sets)
    int R = bits == 5 && kind < 8 && q8_rows_choice() >= 2 ? 2 : 1;   // rows per warp (packed b5 honours ATSE_DECODE_Q8_R = 2)
    for (int p = 0; p < nparts; ++p)
        if (n[p] % (4 * R) != 0) R = 1;                    // then 1 row per warp (rows % 4 is checked below)
    int blk = 0;
    for (int p = 0; p < nparts; ++p) {
        atse_cuda_status s = check_nra(n[p], k, kind, bits, group);
        if (s != ATSE_CUDA_OK) return s;
        if (n[p] % (4 * R) != 0 || (words[p] & 15) != 0) {
            set_error("nra_q8_gemv_parts: part rows % 4 == 0 and 16-byte aligned words required");
            return ATSE_CUDA_ERR_INVALID_ARG;
        }
        P.v[p] = make_nra(words[p], aux[p], n[p], k, kind, bits, group);
        P.xq[p] = dptr<int8_t>(qbuf) + p * stride;
        P.y[p] = dptr<float>(y[p]);
        P.blk0[p] = blk;
        blk += n[p] / (4 * R);
        int gs = -1;
        if ((kind & 7) == NRA_SSFG && ((group / 32) & (group / 32 - 1)) == 0)
            for (gs = 0; (32 << gs) < group; ++gs) {}
        P.gshift[p] = gs;
    }
    P.blk0[nparts] = blk;
    k_mmq_xq_parts<<<dim3((unsigned)((k + 255) / 256), (unsigned)nparts), 256, 0, ctx->stream>>>(dptr<float>(x), P, k, res);
    atse_cuda_status s = launch_status("nra_q8_gemv_parts quant");
    if (s != ATSE_CUDA_OK) return s;
    if (kind == KIND_DOT && bits == 5) k_nra_q8_gemv_parts<10, 1><<<(unsigned)blk, 128, 0, ctx->stream>>>(P, k, res);
    else if (kind == KIND_DOT) k_nra_q8_gemv_parts<8, 1><<<(unsigned)blk, 128, 0, ctx->stream>>>(P, k, res);
    else if (kind >= 8) k_nra_q8_gemv_parts<6, 1><<<(unsigned)blk, 128, 0, ctx->stream>>>(P, k, res);
    else if (bits == 5 && R == 2) k_nra_q8_gemv_parts<5, 2><<<(unsigned)blk, 128, 0, ctx->stream>>>(P, k, res);
    else if (bits == 5) k_nra_q8_gemv_parts<5, 1><<<(unsigned)blk, 128, 0, ctx->stream>>>(P, k, res);
    else k_nra_q8_gemv_parts<4, 1><<<(unsigned)blk, 128, 0, ctx->stream>>>(P, k, res);
    return launch_status("nra_q8_gemv_parts");
}

// Gen 1 (2026-11-27, optional symbol; engine opt-in ATSE_DECODE_FUSE_MIXED=1): as nra_q8_gemv_parts, but each part
// has its own kind / bits: b4 SSF / SSFG (kinds 1 / 2) or planar b5 (kinds 9 / 10), same k and group. The mixed
// b4 / b5 models give q, k, v different widths in half the layers, which the single-spec entry cannot fuse. Each
// CTA runs the unchanged single-part body of its part (b4: q8_body_b4<1>, planar b5: q8_body_p5), so every output
// is bit-identical to the separate launches (one row per warp, as their defaults).
static atse_cuda_status q8_parts_mixed(atse_cuda_ctx* ctx, uint64_t x, uint64_t qbuf, int32_t nparts,
                                       const uint64_t* words, const uint64_t* aux, const uint64_t* y, const int32_t* n,
                                       const int32_t* kinds, const int32_t* bits, int32_t k, int32_t group, bool quant);

atse_cuda_status atse_cuda_nra_q8_gemv_parts_mixed(atse_cuda_ctx* ctx, uint64_t x, uint64_t qbuf, int32_t nparts,
                                                  const uint64_t* words, const uint64_t* aux, const uint64_t* y,
                                                  const int32_t* n, const int32_t* kinds, const int32_t* bits, int32_t k,
                                                  int32_t group) {
    return q8_parts_mixed(ctx, x, qbuf, nparts, words, aux, y, n, kinds, bits, k, group, true);
}

// Gen 1 (2026-11-27, optional symbol, Track 1.1): as nra_q8_gemv_parts_mixed, with qbuf already holding every part's
// int8 activations (atse_cuda_add_norm_q8); x is unused. Residual activations (ATSE_DECODE_Q8_RES) are not supported.
atse_cuda_status atse_cuda_nra_q8_gemv_parts_mixed_nq(atse_cuda_ctx* ctx, uint64_t qbuf, int32_t nparts,
                                                     const uint64_t* words, const uint64_t* aux, const uint64_t* y,
                                                     const int32_t* n, const int32_t* kinds, const int32_t* bits,
                                                     int32_t k, int32_t group) {
    return q8_parts_mixed(ctx, qbuf, qbuf, nparts, words, aux, y, n, kinds, bits, k, group, false);
}

static atse_cuda_status q8_parts_mixed(atse_cuda_ctx* ctx, uint64_t x, uint64_t qbuf, int32_t nparts,
                                       const uint64_t* words, const uint64_t* aux, const uint64_t* y, const int32_t* n,
                                       const int32_t* kinds, const int32_t* bits, int32_t k, int32_t group, bool quant) {
    ATSE_ENTER(ctx);
    if (nparts < 1 || nparts > Q8_MAX_PARTS || k % 128 != 0 || ((qbuf | x) & 15) != 0) {
        set_error("nra_q8_gemv_parts_mixed: 1..3 parts, k % 128 == 0, 16-byte aligned x and qbuf");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    Q8Parts P{};
    P.n = nparts;
    const int res = q8_res_choice();
    const size_t stride = res ? (size_t)2 * k + k / 4 : (size_t)k + k / 8;
    int blk = 0;
    bool any_dot = false;
    for (int p = 0; p < nparts; ++p) {
        const bool b4 = bits[p] == 4 && kinds[p] < 8, p5 = bits[p] == 5 && kinds[p] >= 8, dot = kinds[p] == KIND_DOT && !res;
        any_dot |= dot;
        if (!(b4 || p5 || dot) || atse_cuda_nra_q8_supported(k, kinds[p], bits[p], group) != ATSE_CUDA_OK) {
            set_error("nra_q8_gemv_parts_mixed: every part b4 (kind 1 / 2) or planar b5 (kind 9 / 10)");
            return ATSE_CUDA_ERR_INVALID_ARG;
        }
        atse_cuda_status s = check_nra(n[p], k, kinds[p], bits[p], group);
        if (s != ATSE_CUDA_OK) return s;
        if (n[p] % 4 != 0 || (words[p] & 15) != 0) {
            set_error("nra_q8_gemv_parts_mixed: part rows % 4 == 0 and 16-byte aligned words required");
            return ATSE_CUDA_ERR_INVALID_ARG;
        }
        P.v[p] = make_nra(words[p], aux[p], n[p], k, kinds[p], bits[p], group);
        P.xq[p] = dptr<int8_t>(qbuf) + p * stride;
        P.y[p] = dptr<float>(y[p]);
        P.blk0[p] = blk;
        blk += n[p] / 4;
        int gs = -1;
        if ((kinds[p] & 7) == NRA_SSFG && ((group / 32) & (group / 32 - 1)) == 0)
            for (gs = 0; (32 << gs) < group; ++gs) {}
        P.gshift[p] = gs;
    }
    P.blk0[nparts] = blk;
    if (!quant && res) { set_error("nra_q8_gemv_parts_mixed_nq: residual activations not supported"); return ATSE_CUDA_ERR_INVALID_ARG; }
    if (quant) {
        k_mmq_xq_parts<<<dim3((unsigned)((k + 255) / 256), (unsigned)nparts), 256, 0, ctx->stream>>>(dptr<float>(x), P, k, res);
        atse_cuda_status s = launch_status("nra_q8_gemv_parts_mixed quant");
        if (s != ATSE_CUDA_OK) return s;
    }
    if (any_dot) k_nra_q8_gemv_parts<9, 1><<<(unsigned)blk, 128, 0, ctx->stream>>>(P, k, res);
    else k_nra_q8_gemv_parts<7, 1><<<(unsigned)blk, 128, 0, ctx->stream>>>(P, k, res);
    return launch_status("nra_q8_gemv_parts_mixed");
}

}  // extern "C"

// ---- MoE step X2 (2026-12-13): device-routed MoE for decode steps -------------------------------------------------
// UNTESTED (written without a GPU run). A routed MoE layer of a few tokens (decode, batched decode of <= 16 users,
// verify steps) in five launches with no host round trip, so a decode step stays inside one CUDA graph:
//   k_moe_route  softmax over the router logits, top-k (ties: lower index), renormalized weights; sigmoid shared gate
//   k_moe_xq     per (token, slot): int8 x * c of the chosen expert's gate and up matrices (32-blocks, f32 scales)
//   k_moe_gu     gate / up GEMVs of every slot (the b4 q8 body; expert chosen through a device table)
//   k_moe_act    h = silu(g) * u * routing weight * c_down, int8 per 32-block
//   k_moe_down   per token and output row: the k experts' down rows as one dot product over k * I columns, plus the
//                gated shared expert's output; written to out (no atomics, no scatter)
// Expert table: per expert 6 device addresses {gate words, gate aux, up words, up aux, down words, down aux}; every
// expert of a layer has the same NRA spec (b4, SSF / SSFG, one group; X4: b3 or b4 per expert, MoeExp.bits), H % 128 == 0, I % 128 == 0, k <= 16.
namespace {

// X4 (2026-12-13): + bits (3 or 4) of the expert's three matrices (hot experts b4, cold b3)
// Q6d (2026-12-14): bits bits 0-7 = gate / up format, bits 8-15 = the down matrix's format when it differs;
// 6 = symmetric 6-bit quant, groups of 128 (FORMAT_SPEC 4.5.1: codes q + 32, 4 per 3 bytes, then f16 scales
// [rows][cols / 128]); w = codes, a = scales. R (12-18): 16 = dense bf16 rows (w = a = the rows; no scales)
struct MoeExp { uint64_t gw, ga, uw, ua, dw, da, bits; };

__device__ __forceinline__ int moe_gu_bits(uint64_t b) { return (int)(b & 0xFF); }
__device__ __forceinline__ int moe_down_bits(uint64_t b) { return (b >> 8) & 0xFF ? (int)((b >> 8) & 0xFF) : (int)(b & 0xFF); }
// 12-18: 5- / 6-bit scale groups: bits 16-17 (gate / up) and 24-25 (down) hold 2 - log2(group / 32), so 0 = groups of
// 128 (every file before 12-18), 1 = 64, 2 = 32; the scale of 32-block b of row i is sc[i * (K >> (5 + gsh)) + (b >> gsh)]
__device__ __forceinline__ int moe_gu_gsh(uint64_t b) { return 2 - (int)((b >> 16) & 3); }
__device__ __forceinline__ int moe_down_gsh(uint64_t b) { return 2 - (int)((b >> 24) & 3); }

// 12-19: scale of 32-block b of row i of a 5- / 6-bit matrix [rows][K]. gsh >= 0: one f16 per group (above). gsh = -1 (code
// 3): groups of 32 with two-level scales as stored in the file (FORMAT_SPEC 4.5.2): a 6-bit code per group (4 in 3 bytes),
// then one f16 per row and 256 columns; the scale is f16(code * super), the value the expanded layout holds, so both
// layouts give the same bits. 5.25 instead of 5.5 bits per 5-bit weight in GPU memory.
__device__ __forceinline__ float moe_scale(const __half* __restrict__ sc, int rows, int K, int gsh, int i, int b) {
    if (gsh >= 0) return __half2float(sc[(size_t)i * (K >> (5 + gsh)) + (b >> gsh)]);
    const uint32_t* cw = reinterpret_cast<const uint32_t*>(sc);
    const size_t g = (size_t)i * (K / 32) + b, bit = 6 * g;
    // the word after the last code word is the first super scale: in bounds
    const uint32_t c = __funnelshift_r(__ldg(cw + (bit >> 5)), __ldg(cw + (bit >> 5) + 1), (unsigned)(bit & 31)) & 63u;
    const __half* sup = sc + (size_t)rows * (K / 32) / 8 * 3;     // rows * K / 32 codes * 3/4 bytes, in halves
    return __half2float(__float2half_rn((float)c * __half2float(sup[(size_t)i * (K / 256) + (b >> 3)])));
}

// 4 six-bit codes in the low 24 bits of v -> 4 int8 (code - 32), byte e = code e
__device__ __forceinline__ int q6_four(uint32_t v) {
    const uint32_t b = (v & 63u) | (((v >> 6) & 63u) << 8) | (((v >> 12) & 63u) << 16) | (((v >> 18) & 63u) << 24);
    return (int)__vsub4(b, 0x20202020u);
}

// 32 six-bit codes (24 bytes at c6, 4-byte aligned) dot 32 int8 (xa, xb)
__device__ __forceinline__ int q6_dot32(const uint32_t* __restrict__ c6, int4 xa, int4 xb) {
    const uint32_t a0 = __ldg(c6), a1 = __ldg(c6 + 1), a2 = __ldg(c6 + 2);
    const uint32_t b0 = __ldg(c6 + 3), b1 = __ldg(c6 + 4), b2 = __ldg(c6 + 5);
    int isum = __dp4a(q6_four(a0), xa.x, 0);
    isum = __dp4a(q6_four((a0 >> 24) | (a1 << 8)), xa.y, isum);
    isum = __dp4a(q6_four((a1 >> 16) | (a2 << 16)), xa.z, isum);
    isum = __dp4a(q6_four(a2 >> 8), xa.w, isum);
    isum = __dp4a(q6_four(b0), xb.x, isum);
    isum = __dp4a(q6_four((b0 >> 24) | (b1 << 8)), xb.y, isum);
    isum = __dp4a(q6_four((b1 >> 16) | (b2 << 16)), xb.z, isum);
    return __dp4a(q6_four(b2 >> 8), xb.w, isum);
}

// Q3 (2026-12-15): 5-bit codes (FORMAT_SPEC 4.5.2): per 32-block 5 words, words 0-3 low nibbles (byte j of the 16:
// codes j and j + 16), word 4 the high bits (bit j = code j's). 4 codes as int8 (code - 16): nibbles | high bit << 4
__device__ __forceinline__ int q5_four(uint32_t nib, uint32_t h4) {
    const uint32_t hb = ((h4 & 1u) << 4) | ((h4 & 2u) << 11) | ((h4 & 4u) << 18) | ((h4 & 8u) << 25);
    return (int)__vsub4((nib & 0x0F0F0F0Fu) | hb, 0x10101010u);
}

// 12-21: 5-bit codes with uneven levels (expert table format 21; atse_format::UNEVEN5): words 0-3 hold the 4-bit level
// indices in order, word 4 the signs. 4 weights from the low 16 bits of `idx` and the low 4 of `h4`: magnitudes >= 1, so the
// bytewise two's complement of the negative ones carries nothing over
__device__ __forceinline__ bool moe_is5(int bits) { return (bits & 15) == 5; }
// 12-27: 36 = the 4-bit dot trellis (KIND_DOT): stored as b4 SSFG of groups of 32, codes read as 12-bit windows, no level table
constexpr int MOE_DOT4 = 36;
__device__ __forceinline__ bool moe_plain(int bits) { return bits >= 5 && bits < 32; }   // no column scales, no level table

__device__ __forceinline__ int dot_dot32(uint4 qv, int4 xa, int4 xb) {   // exact values, as q8_body_dot with one input
    const uint32_t q[4] = {qv.x, qv.y, qv.z, qv.w};
    const int x[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    int isum = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j)
        isum = __dp4a((int)dot_p(q, j), (int)__byte_perm((uint32_t)x[j >> 2], 0u, 0x1111u * (j & 3)), isum);
    return isum;
}

__device__ __forceinline__ int q5u_four(uint32_t idx, uint32_t h4) {
    const uint32_t m = (uint32_t)lut16(idx, 0x120D0803u, 0x2B241E18u, 0x4D443B33u, 0x7F716458u);
    const uint32_t s = (h4 & 1u) | ((h4 & 2u) << 7) | ((h4 & 4u) << 14) | ((h4 & 8u) << 21);
    return (int)((m ^ (s * 255u)) + s);
}

__device__ __forceinline__ void q5u_w32(const uint32_t* __restrict__ c5, int w[8]) {
    const uint32_t h = __ldg(c5 + 4);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint32_t a = __ldg(c5 + e);
        w[2 * e] = q5u_four(a, h >> (8 * e)); w[2 * e + 1] = q5u_four(a >> 16, h >> (8 * e + 4));
    }
}

// the 8 int8x4 words of one 5-bit 32-block (codes 0-15 in w[0..3], 16-31 in w[4..7])
__device__ __forceinline__ void q5_w32(const uint32_t* __restrict__ c5, int w[8]) {
    const uint32_t a0 = __ldg(c5), a1 = __ldg(c5 + 1), a2 = __ldg(c5 + 2), a3 = __ldg(c5 + 3), h = __ldg(c5 + 4);
    w[0] = q5_four(a0, h); w[1] = q5_four(a1, h >> 4); w[2] = q5_four(a2, h >> 8); w[3] = q5_four(a3, h >> 12);
    w[4] = q5_four(a0 >> 4, h >> 16); w[5] = q5_four(a1 >> 4, h >> 20); w[6] = q5_four(a2 >> 4, h >> 24);
    w[7] = q5_four(a3 >> 4, h >> 28);
}

__device__ __forceinline__ int q5_dot32(const uint32_t* __restrict__ c5, int4 xa, int4 xb, bool uneven = false) {
    int w[8];
    if (uneven) q5u_w32(c5, w); else q5_w32(c5, w);
    int isum = __dp4a(w[0], xa.x, 0);
    isum = __dp4a(w[1], xa.y, isum); isum = __dp4a(w[2], xa.z, isum); isum = __dp4a(w[3], xa.w, isum);
    isum = __dp4a(w[4], xb.x, isum); isum = __dp4a(w[5], xb.y, isum); isum = __dp4a(w[6], xb.z, isum);
    return __dp4a(w[7], xb.w, isum);
}

// R (2026-12-18): bf16 experts (table format 16, the lossless files): 32 weights = 16 words (2 bf16 each, low half
// first) dot 32 int8 activations (the same quantized input as the 5- / 6-bit path); f32 sum, no weight scale
__device__ __forceinline__ float bf16_dot32(const uint32_t* __restrict__ w, int4 xa, int4 xb) {
    const int xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    float acc = 0.f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const uint2 p = __ldg(reinterpret_cast<const uint2*>(w) + q);
        const int x = xs[q];
        acc += __uint_as_float(p.x << 16) * (float)(int8_t)(x & 0xff)
             + __uint_as_float(p.x & 0xffff0000u) * (float)(int8_t)((x >> 8) & 0xff)
             + __uint_as_float(p.y << 16) * (float)(int8_t)((x >> 16) & 0xff)
             + __uint_as_float(p.y & 0xffff0000u) * (float)(int8_t)((x >> 24) & 0xff);
    }
    return acc;
}

// rows [0, rows) of a bf16 matrix [rows][K] times the int8 input (xq, sx per 32-block); one warp per row
__device__ __forceinline__ void bf16_rows_body(const uint32_t* __restrict__ w, int rows, int K,
                                               const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                               float* __restrict__ y, int blk) {
    const int lane = threadIdx.x & 31, i = blk * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= rows) return;
    float acc = 0.f;
    for (int b = lane; b < K / 32; b += 32) {
        const int4 xa = __ldg(reinterpret_cast<const int4*>(xq + (size_t)b * 32));
        const int4 xb = __ldg(reinterpret_cast<const int4*>(xq + (size_t)b * 32 + 16));
        acc += __ldg(sx + b) * bf16_dot32(w + ((size_t)i * K + b * 32) / 2, xa, xb);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) y[i] = acc;
}

// rows [0, rows) of a 6-bit g128 matrix [rows][K] times the int8 input (xq, sx per 32-block); one warp per row
__device__ __forceinline__ void q6_rows_body(const uint32_t* __restrict__ codes, const __half* __restrict__ sc,
                                             int rows, int K, const int8_t* __restrict__ xq,
                                             const float* __restrict__ sx, float* __restrict__ y, int blk,
                                             bool five = false, int gsh = 2, bool uneven = false) {
    const int lane = threadIdx.x & 31, i = blk * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= rows) return;
    float acc = 0.f;
    for (int b = lane; b < K / 32; b += 32) {
        const int4 xa = __ldg(reinterpret_cast<const int4*>(xq + (size_t)b * 32));
        const int4 xb = __ldg(reinterpret_cast<const int4*>(xq + (size_t)b * 32 + 16));
        const int isum = five ? q5_dot32(codes + ((size_t)i * K + b * 32) * 5 / 32, xa, xb, uneven)
                              : q6_dot32(codes + ((size_t)i * K + b * 32) * 3 / 16, xa, xb);
        acc += moe_scale(sc, rows, K, gsh, i, b) * __ldg(sx + b) * (float)isum;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) y[i] = acc;
}

// b3 (X4): codes 4 at a time (12 bits) spread to the nibbles __byte_perm reads; 8-entry int8 table in t0 / t1
__device__ __forceinline__ uint32_t b3_spread(uint32_t x) {
    return (x & 7u) | ((x << 1) & 0x70u) | ((x << 2) & 0x700u) | ((x << 3) & 0x7000u);
}

// int32 dot product of one b3 32-block (3 words, codes LSB-first) with 32 int8 activations
__device__ __forceinline__ int b3_dot32(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t t0, uint32_t t1, int4 xa,
                                        int4 xb) {
    const uint32_t w[3] = {w0, w1, w2};
    const int xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    int isum = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {                          // 8 codes = 24 bits at bit 24 e
        const int bit = 24 * e, wi = bit >> 5, off = bit & 31;
        const uint64_t win = ((uint64_t)w[wi] | (wi + 1 < 3 ? (uint64_t)w[wi + 1 < 3 ? wi + 1 : 2] << 32 : 0ull)) >> off;
        const uint32_t c = (uint32_t)win;
        isum = __dp4a((int)__byte_perm(t0, t1, b3_spread(c & 0xFFFu)), xs[2 * e], isum);
        isum = __dp4a((int)__byte_perm(t0, t1, b3_spread((c >> 12) & 0xFFFu)), xs[2 * e + 1], isum);
    }
    return isum;
}

// b3 single-token q8 GEMV body (one row per warp, one 32-block per lane; same scheme as q8_body_b4<1>)
__device__ __forceinline__ void q8_body_b3(const NraView& v, const int8_t* __restrict__ xq,
                                           const float* __restrict__ sx, float* __restrict__ y, int row0, int nrows,
                                           int gshift, int blk) {
    const float* r = v.aux;
    const float* atbl = r + v.rows + v.cols;
    const int tl = threadIdx.x & 31;
    const float lv = tl < 8 ? __ldg(atbl + tl) : 0.f;
    float tmax = fabsf(lv);
    for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, o));
    const float tphi = tmax / 127.f;
    const int q8l = tl < 8 && tphi > 0.f ? __float2int_rn(lv / tphi) : 0;
    uint32_t pk = (uint32_t)(uint8_t)(int8_t)q8l << (8 * (tl & 3));
    pk |= __shfl_xor_sync(0xffffffff, pk, 1);
    pk |= __shfl_xor_sync(0xffffffff, pk, 2);
    const uint32_t t0 = __shfl_sync(0xffffffff, pk, 0), t1 = __shfl_sync(0xffffffff, pk, 4);
    const bool ssfg = v.kind == NRA_SSFG;
    __shared__ float mt[16];
    if (threadIdx.x < 16) mt[threadIdx.x] = ssfg ? atbl[8 + threadIdx.x] : 1.f;
    __syncthreads();
    const int il = blk * (blockDim.x / 32) + threadIdx.x / 32;
    if (il >= nrows) return;
    const int i = row0 + il, KB = v.cols / 32;
    const uint32_t* rowp = v.words + (size_t)i * v.wpr;
    const uint32_t* modp = v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr;
    float acc = 0.f;
    for (int b = tl; b < KB; b += 32) {
        const int4 xa = __ldg(reinterpret_cast<const int4*>(xq + (size_t)b * 32));
        const int4 xb = __ldg(reinterpret_cast<const int4*>(xq + (size_t)b * 32 + 16));
        const int isum = b3_dot32(__ldg(rowp + 3 * b), __ldg(rowp + 3 * b + 1), __ldg(rowp + 3 * b + 2), t0, t1, xa, xb);
        const int gi = gshift >= 0 ? (b >> gshift) : (b * 32) / v.group;
        const float mm = ssfg ? mt[getbits(modp, gi, 4)] : 1.f;
        acc += (mm * __ldg(sx + b)) * (float)isum;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (tl == 0) y[il] = r[i] * tphi * acc;
}

__device__ __forceinline__ NraView nra_view_d(uint64_t w, uint64_t a, int rows, int cols, int kind, int bits,
                                              int group) {
    NraView v{};
    v.words = reinterpret_cast<const uint32_t*>(w);
    v.aux = reinterpret_cast<const float*>(a);
    v.planar = 0;
    v.rows = rows; v.cols = cols; v.kind = kind; v.bits = bits; v.group = group;
    v.wpr = (int)(((int64_t)cols * bits + 31) / 32);
    v.mpr = kind == NRA_SSFG ? ((cols / group) * 4 + 31) / 32 : 0;
    return v;
}

// block-wide (value, index) maximum, larger value first, then the lower index; 256 threads
__device__ __forceinline__ void moe_argmax(float& bv, int& bi, float* sv, int* si) {
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, bv, o);
        const int oi = __shfl_xor_sync(0xffffffff, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    bv = sv[0]; bi = si[0];
    for (int q = 1; q < (int)(blockDim.x >> 5); ++q)
        if (sv[q] > bv || (sv[q] == bv && si[q] < bi)) { bv = sv[q]; bi = si[q]; }
}

__global__ void __launch_bounds__(256) k_moe_route(const float* __restrict__ logits, const float* __restrict__ glog,
                                                   int E, int k, int norm, int* __restrict__ idx,
                                                   float* __restrict__ w, float* __restrict__ sg) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int tok = blockIdx.x, tid = threadIdx.x;
    const float* lg = logits + (size_t)tok * E;
    float v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int e = tid + 256 * q;
        v[q] = e < E ? __ldg(lg + e) : -INFINITY;
    }
    // max and sum of exp (softmax denominator)
    float m = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
    int dummy = 0;
    moe_argmax(m, dummy, sv, si);
    float z = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) z += tid + 256 * q < E ? __expf(v[q] - m) : 0.f;
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffff, z, o);
    __syncthreads();
    if ((tid & 31) == 0) sv[tid >> 5] = z;
    __syncthreads();
    z = 0.f;
    for (int q = 0; q < (int)(blockDim.x >> 5); ++q) z += sv[q];
    float sum = 0.f;
    for (int j = 0; j < k; ++j) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int e = tid + 256 * q;
            if (e < E && (v[q] > bv || (v[q] == bv && e < bi))) { bv = v[q]; bi = e; }
        }
        moe_argmax(bv, bi, sv, si);
        if (bi % 256 == tid) v[bi / 256] = -INFINITY;
        if (tid == 0) {
            const float p = __expf(bv - m) / z;
            idx[tok * k + j] = bi;
            w[tok * k + j] = p;
            sum += p;
        }
    }
    if (tid == 0) {
        if (norm)
            for (int j = 0; j < k; ++j) w[tok * k + j] /= sum;
        if (glog && sg) sg[tok] = 1.f / (1.f + __expf(-__ldg(glog + tok)));
    }
}

// xq per slot: [gate: H int8 | H/32 f32][up: H int8 | H/32 f32]
__global__ void __launch_bounds__(128) k_moe_xq(const float* __restrict__ x, const MoeExp* __restrict__ tab,
                                                const int* __restrict__ idx, int k, int H, int I,
                                                int8_t* __restrict__ xq, int once) {
    const int slot = blockIdx.x, tok = slot / k;
    const MoeExp ex = tab[idx[slot]];
    if (ex.bits == 0) return;                               // X5: cold expert (system RAM, run by the CPU)
    const float* cg = reinterpret_cast<const float*>(ex.ga) + I;   // aux = r[rows = I], c[cols = H], ...
    const float* cu = reinterpret_cast<const float*>(ex.ua) + I;
    const bool q6 = moe_plain(moe_gu_bits(ex.bits));              // Q6d / Q3: 6- or 5-bit, no column scale
    const float* xr = x + (size_t)tok * H;
    const size_t P = (size_t)H + H / 8;
    int8_t* base = xq + (size_t)slot * 2 * P;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, KB = H / 32;
    // once (12-24, tensor-core prompt kernels): 5-bit gate and up take the same inputs, written once
    for (int b = warp; b < (once && moe_is5(moe_gu_bits(ex.bits)) ? KB : 2 * KB); b += 4) {
        const int part = b >= KB, bb = b - part * KB, col = bb * 32 + lane;
        const float val = __ldg(xr + col) * (q6 ? 1.f : __ldg((part ? cu : cg) + col));
        float a = fabsf(val);
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
        const float s = a / 127.f;
        int8_t* q = base + part * P;
        q[col] = (int8_t)__float2int_rn(s > 0.f ? val / s : 0.f);
        if (lane == 0) reinterpret_cast<float*>(q + H)[bb] = s;
    }
}

__global__ void __launch_bounds__(128) k_moe_gu(const MoeExp* __restrict__ tab, const int* __restrict__ idx,
                                                const int8_t* __restrict__ xq, float* __restrict__ gu, int H, int I,
                                                int kind, int group, int gshift) {
    const int slot = blockIdx.y, nb = (I + 3) / 4;
    const int part = (int)blockIdx.x >= nb, blk = blockIdx.x - part * nb;
    const MoeExp ex = tab[idx[slot]];
    const int bits = moe_gu_bits(ex.bits);
    if (bits == 0) return;                                  // X5: cold expert
    const size_t P = (size_t)H + H / 8;
    const int8_t* q = xq + (size_t)slot * 2 * P + part * P;
    float* yo = gu + (size_t)slot * 2 * I + part * I;
    if (bits == 16) {                                       // R: bf16 gate / up
        bf16_rows_body(reinterpret_cast<const uint32_t*>(part ? ex.uw : ex.gw), I, H, q,
                       reinterpret_cast<const float*>(q + H), yo, blk);
        return;
    }
    if (moe_plain(bits)) {                                  // Q6d / Q3: 6- or 5-bit gate / up
        q6_rows_body(reinterpret_cast<const uint32_t*>(part ? ex.uw : ex.gw),
                     reinterpret_cast<const __half*>(part ? ex.ua : ex.ga), I, H, q,
                     reinterpret_cast<const float*>(q + H), yo, blk, moe_is5(bits), moe_gu_gsh(ex.bits), bits > 16);
        return;
    }
    const NraView v = nra_view_d(part ? ex.uw : ex.gw, part ? ex.ua : ex.ga, I, H, kind, bits & 15, group);
    if (bits == MOE_DOT4) { q8_body_dot<1, true>(v, q, reinterpret_cast<const float*>(q + H), yo, 0, I, blk, 1); return; }
    if (bits == 3) q8_body_b3(v, q, reinterpret_cast<const float*>(q + H), yo, 0, I, gshift, blk);
    else q8_body_b4<1>(v, q, reinterpret_cast<const float*>(q + H), yo, 0, I, gshift, blk);
}

// hq per slot: [I int8 | I/32 f32]
__global__ void __launch_bounds__(128) k_moe_act(const float* __restrict__ gu, const MoeExp* __restrict__ tab,
                                                 const int* __restrict__ idx, const float* __restrict__ w, int H,
                                                 int I, int8_t* __restrict__ hq) {
    const int slot = blockIdx.x;
    if (tab[idx[slot]].bits == 0) return;                   // X5: cold expert
    // down aux: r[H], c[I], ... (NRA); a 6-bit down matrix has no column scale
    const bool q6 = moe_plain(moe_down_bits(tab[idx[slot]].bits));
    const float* cd = reinterpret_cast<const float*>(tab[idx[slot]].da) + H;
    const float wt = __ldg(w + slot);
    const float* g = gu + (size_t)slot * 2 * I;
    int8_t* q = hq + (size_t)slot * ((size_t)I + I / 8);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int b = warp; b < I / 32; b += 4) {
        const int col = b * 32 + lane;
        const float gv = g[col], uv = g[I + col];
        const float val = gv / (1.f + __expf(-gv)) * uv * wt * (q6 ? 1.f : __ldg(cd + col));
        float a = fabsf(val);
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
        const float s = a / 127.f;
        q[col] = (int8_t)__float2int_rn(s > 0.f ? val / s : 0.f);
        if (lane == 0) reinterpret_cast<float*>(q + I)[b] = s;
    }
}

constexpr int MOE_MAX_K = 16;

__global__ void __launch_bounds__(128) k_moe_down(const MoeExp* __restrict__ tab, const int* __restrict__ idx,
                                                  const int8_t* __restrict__ hq, int k, int H, int I, int kind,
                                                  int group, int gshift, const float* __restrict__ shared,
                                                  const float* __restrict__ sg, float* __restrict__ out) {
    __shared__ uint32_t s_t[MOE_MAX_K][4];
    __shared__ float s_tphi[MOE_MAX_K];
    __shared__ float s_mt[MOE_MAX_K][16];
    __shared__ uint64_t s_dw[MOE_MAX_K], s_da[MOE_MAX_K];
    __shared__ int s_bits[MOE_MAX_K];
    __shared__ int s_gsh[MOE_MAX_K];   // 12-18: 5- / 6-bit down scale group shift per pick
    const int tok = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool ssfg = kind == NRA_SSFG;
    // per chosen expert: int8 level table (as q8_body_b4: t_phi = max|phi| / 127, phi8 = rn(phi / t_phi)), mod table
    for (int j = warp; j < k; j += 4) {
        const MoeExp ex = tab[idx[tok * k + j]];
        if (ex.bits == 0) {                                 // X5: cold expert, skipped below
            if (lane == 0) s_bits[j] = 0;
            continue;
        }
        const int dbits = moe_down_bits(ex.bits);
        if (moe_plain(dbits)) {                             // Q6d / Q3: no level / mod tables
            if (lane == 0) { s_dw[j] = ex.dw; s_da[j] = ex.da; s_bits[j] = dbits; s_gsh[j] = moe_down_gsh(ex.bits); }
            continue;
        }
        const float* atbl = reinterpret_cast<const float*>(ex.da) + H + I;
        const int nlev = 1 << (dbits & 15);                 // 8 (b3) or 16 (b4) levels, then the mod table
        const float lv = lane < nlev ? __ldg(atbl + lane) : 0.f;
        float tmax = fabsf(lv);
        for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, o));
        const float tphi = tmax / 127.f;
        const int q8l = lane < nlev && tphi > 0.f ? __float2int_rn(lv / tphi) : 0;
        uint32_t pk = (uint32_t)(uint8_t)(int8_t)q8l << (8 * (lane & 3));
        pk |= __shfl_xor_sync(0xffffffff, pk, 1);
        pk |= __shfl_xor_sync(0xffffffff, pk, 2);
        if (lane < 16 && (lane & 3) == 0) s_t[j][lane >> 2] = pk;
        if (lane < 16) s_mt[j][lane] = ssfg ? __ldg(atbl + nlev + lane) : 1.f;
        if (lane == 0) { s_tphi[j] = dbits == MOE_DOT4 ? DOT_S : tphi; s_dw[j] = ex.dw; s_da[j] = ex.da; s_bits[j] = dbits; }
    }
    __syncthreads();
    const int i = blockIdx.x * 4 + warp;
    if (i >= H) return;
    const int KBe = I / 32, wpr4 = I / 8, wpr3 = I * 3 / 32, mpr = ssfg ? ((I / group) * 4 + 31) / 32 : 0;
    const size_t PI = (size_t)I + I / 8;
    float acc = 0.f;
    for (int b = lane; b < k * KBe; b += 32) {
        const int j = b / KBe, bb = b - j * KBe;
        if (s_bits[j] == 0) continue;
        const uint32_t* dw = reinterpret_cast<const uint32_t*>(s_dw[j]);
        const float* da = reinterpret_cast<const float*>(s_da[j]);
        const int8_t* hb = hq + (size_t)(tok * k + j) * PI;
        const int4 xa = __ldg(reinterpret_cast<const int4*>(hb + bb * 32));
        const int4 xb = __ldg(reinterpret_cast<const int4*>(hb + bb * 32 + 16));
        const float s = __ldg(reinterpret_cast<const float*>(hb + I) + bb);
        if (s_bits[j] == 16) {                              // R: bf16 down rows (64 bytes per 32-block)
            acc += s * bf16_dot32(reinterpret_cast<const uint32_t*>(s_dw[j]) + ((size_t)i * I + bb * 32) / 2, xa, xb);
            continue;
        }
        if (moe_plain(s_bits[j])) {                         // Q6d / Q3: 6-bit (24 bytes) or 5-bit (20) per 32-block
            const uint32_t* cw = reinterpret_cast<const uint32_t*>(s_dw[j]);
            const int isum = moe_is5(s_bits[j]) ? q5_dot32(cw + ((size_t)i * I + bb * 32) * 5 / 32, xa, xb, s_bits[j] > 16)
                                            : q6_dot32(cw + ((size_t)i * I + bb * 32) * 3 / 16, xa, xb);
            const __half* sc6 = reinterpret_cast<const __half*>(s_da[j]);
            acc += moe_scale(sc6, H, I, s_gsh[j], i, bb) * s * (float)isum;
            continue;
        }
        const uint32_t t0 = s_t[j][0], t1 = s_t[j][1], t2 = s_t[j][2], t3 = s_t[j][3];
        const int wpr = s_bits[j] == 3 ? wpr3 : wpr4;
        if (s_bits[j] == 3) {                               // X4: cold expert, b3 (3 words per 32-block)
            const uint32_t* r3 = dw + (size_t)i * wpr3 + bb * 3;
            const int isum = b3_dot32(__ldg(r3), __ldg(r3 + 1), __ldg(r3 + 2), t0, t1, xa, xb);
            float mm = 1.f;
            if (ssfg) {
                const uint32_t* mods = dw + (size_t)H * wpr + (size_t)i * mpr;
                const int gi = gshift >= 0 ? (bb >> gshift) : (bb * 32) / group;
                mm = s_mt[j][getbits(mods, gi, 4)];
            }
            acc += (__ldg(da + i) * s_tphi[j]) * mm * s * (float)isum;
            continue;
        }
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(dw + (size_t)i * wpr + bb * 4));
        int isum;
        if (s_bits[j] == MOE_DOT4) isum = dot_dot32(q, xa, xb);
        else {
            isum = __dp4a(lut16(q.x, t0, t1, t2, t3), xa.x, 0);
            isum = __dp4a(lut16(q.x >> 16, t0, t1, t2, t3), xa.y, isum);
            isum = __dp4a(lut16(q.y, t0, t1, t2, t3), xa.z, isum);
            isum = __dp4a(lut16(q.y >> 16, t0, t1, t2, t3), xa.w, isum);
            isum = __dp4a(lut16(q.z, t0, t1, t2, t3), xb.x, isum);
            isum = __dp4a(lut16(q.z >> 16, t0, t1, t2, t3), xb.y, isum);
            isum = __dp4a(lut16(q.w, t0, t1, t2, t3), xb.z, isum);
            isum = __dp4a(lut16(q.w >> 16, t0, t1, t2, t3), xb.w, isum);
        }
        float mm = 1.f;
        if (ssfg) {
            const uint32_t* mods = dw + (size_t)H * wpr + (size_t)i * mpr;
            const int gi = gshift >= 0 ? (bb >> gshift) : (bb * 32) / group;
            mm = s_mt[j][getbits(mods, gi, 4)];
        }
        acc += (__ldg(da + i) * s_tphi[j]) * mm * s * (float)isum;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) {
        const size_t oi = (size_t)tok * H + i;
        if (shared) acc += (sg ? __ldg(sg + tok) : 1.f) * __ldg(shared + oi);
        out[oi] = acc;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// X3 (2026-12-14): prompt chunks. Slots (token x top-k pick) are grouped by expert (counting sort) into tiles of up
// to MOE_TILE slots of one expert; the tiled kernels decode each 32-weight block once per tile and use it for every
// slot of the tile (the per-slot kernels above re-read the expert's weights for every slot). Down outputs go per slot
// to ys (the xq / gu scratch, free by then) and are summed per token in slot order: deterministic.
constexpr int MOE_TILE = 8;
// X6: steps of at least this many tokens take the tiled kernels (ATSE_MOE_TILED_MIN_T, default 17: prompt chunks)
static int moe_tiled_min_t() {
    static const int v = [] { const char* e = getenv("ATSE_MOE_TILED_MIN_T"); int x = e ? atoi(e) : 0; return x > 0 ? x : 17; }();
    return v;
}
constexpr int MOE_SORT_MAX_E = 1024;   // expert ids < 1024 (as k_moe_route)

// ATSE_MOE_TILED=0: prompt chunks take the per-slot kernels (A/B checks)
static bool moe_tiled_off() {
    static const bool off = [] { const char* e = getenv("ATSE_MOE_TILED"); return e && e[0] == '0'; }();
    return off;
}

// tiles[q] = (expert, first index into perm, slots); cold experts (bits 0) are left out
__global__ void __launch_bounds__(1024) k_moe_sort(const int* __restrict__ idx, const MoeExp* __restrict__ tab,
                                                   int s, int E, int* __restrict__ perm, int4* __restrict__ tiles,
                                                   int* __restrict__ ntiles, int tile) {
    __shared__ int cnt[MOE_SORT_MAX_E], off[MOE_SORT_MAX_E], toff[MOE_SORT_MAX_E];
    for (int e = threadIdx.x; e < E; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < s; i += blockDim.x) {
        const int e = idx[i];
        if (tab[e].bits != 0) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int o = 0, q = 0;
        for (int e = 0; e < E; ++e) {
            off[e] = o; toff[e] = q;
            o += cnt[e];
            q += (cnt[e] + tile - 1) / tile;
        }
        *ntiles = q;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const int n = cnt[e];
        for (int q = 0; q * tile < n; ++q)
            tiles[toff[e] + q] = make_int4(e, off[e] + q * tile, min(tile, n - q * tile), 0);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < s; i += blockDim.x) {
        const int e = idx[i];
        if (tab[e].bits != 0) perm[off[e] + atomicAdd(&cnt[e], 1)] = i;
    }
}

// The level table of an NRA matrix (aux = r[rows], c[cols], levels, modifiers), as in q8_body_b4 / q8_body_b3:
// int8 levels packed in t[0..3] (b3: t[0..1]), t_phi, the 16 group modifiers in mt (shared).
__device__ __forceinline__ void moe_tables(const float* atbl, int bits, bool ssfg, uint32_t t[4], float& tphi,
                                           float* mt) {
    const int tl = threadIdx.x & 31, nlev = 1 << bits;
    const float lv = tl < nlev ? __ldg(atbl + tl) : 0.f;
    float tmax = fabsf(lv);
    for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, o));
    tphi = tmax / 127.f;
    const int q8l = tl < nlev && tphi > 0.f ? __float2int_rn(lv / tphi) : 0;
    uint32_t pk = (uint32_t)(uint8_t)(int8_t)q8l << (8 * (tl & 3));
    pk |= __shfl_xor_sync(0xffffffff, pk, 1);
    pk |= __shfl_xor_sync(0xffffffff, pk, 2);
#pragma unroll
    for (int w = 0; w < 4; ++w) t[w] = __shfl_sync(0xffffffff, pk, 4 * w);
    if (threadIdx.x < 16) mt[threadIdx.x] = ssfg ? __ldg(atbl + nlev + threadIdx.x) : 1.f;
}

// the trellis has no level table; its prompt weights are the sum over 4, rounded to 8 bits
__device__ __forceinline__ void moe_dot_tables(const float* atbl, float& tphi, float* mt) {
    tphi = 4.f * DOT_S;
    if (threadIdx.x < 16) mt[threadIdx.x] = __ldg(atbl + 16 + threadIdx.x);
}

// 32 weights of block b of a row as 8 int8x4 words: NRA b4 / b3 through the level table, or 6-bit codes
__device__ __forceinline__ void moe_w32(int bits, const uint32_t* __restrict__ row, int b, const uint32_t t[4],
                                        int w[8]) {
    if (bits == MOE_DOT4) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(row + b * 4));
        const uint32_t q[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            uint32_t lo, hi;
            dot_pair(q[e], q[(e + 1) & 3], lo, hi);
            w[2 * e] = (int)lo; w[2 * e + 1] = (int)hi;
        }
    } else if (bits == 4) {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(row + b * 4));
        w[0] = lut16(q.x, t[0], t[1], t[2], t[3]); w[1] = lut16(q.x >> 16, t[0], t[1], t[2], t[3]);
        w[2] = lut16(q.y, t[0], t[1], t[2], t[3]); w[3] = lut16(q.y >> 16, t[0], t[1], t[2], t[3]);
        w[4] = lut16(q.z, t[0], t[1], t[2], t[3]); w[5] = lut16(q.z >> 16, t[0], t[1], t[2], t[3]);
        w[6] = lut16(q.w, t[0], t[1], t[2], t[3]); w[7] = lut16(q.w >> 16, t[0], t[1], t[2], t[3]);
    } else if (bits == 3) {
        const uint32_t ww[3] = {__ldg(row + 3 * b), __ldg(row + 3 * b + 1), __ldg(row + 3 * b + 2)};
#pragma unroll
        for (int e = 0; e < 4; ++e) {                      // as b3_dot32: 8 codes = 24 bits at bit 24 e
            const int bit = 24 * e, wi = bit >> 5, off = bit & 31;
            const uint64_t win = ((uint64_t)ww[wi] | (wi + 1 < 3 ? (uint64_t)ww[wi + 1 < 3 ? wi + 1 : 2] << 32 : 0ull)) >> off;
            const uint32_t c = (uint32_t)win;
            w[2 * e] = (int)__byte_perm(t[0], t[1], b3_spread(c & 0xFFFu));
            w[2 * e + 1] = (int)__byte_perm(t[0], t[1], b3_spread((c >> 12) & 0xFFFu));
        }
    } else if (bits == 5) {                                // Q3: 5-bit, 5 words per 32-block
        q5_w32(row + b * 5, w);
    } else if (bits == 21) {                               // 12-21: 5-bit, uneven levels
        q5u_w32(row + b * 5, w);
    } else {                                               // 6-bit: 6 words per 32-block
        const uint32_t* c6 = row + b * 6;
        const uint32_t a0 = __ldg(c6), a1 = __ldg(c6 + 1), a2 = __ldg(c6 + 2);
        const uint32_t b0 = __ldg(c6 + 3), b1 = __ldg(c6 + 4), b2 = __ldg(c6 + 5);
        w[0] = q6_four(a0); w[1] = q6_four((a0 >> 24) | (a1 << 8)); w[2] = q6_four((a1 >> 16) | (a2 << 16));
        w[3] = q6_four(a2 >> 8);
        w[4] = q6_four(b0); w[5] = q6_four((b0 >> 24) | (b1 << 8)); w[6] = q6_four((b1 >> 16) | (b2 << 16));
        w[7] = q6_four(b2 >> 8);
    }
}

__device__ __forceinline__ int moe_dot32(const int w[8], int4 xa, int4 xb) {
    int i = __dp4a(w[0], xa.x, 0);
    i = __dp4a(w[1], xa.y, i); i = __dp4a(w[2], xa.z, i); i = __dp4a(w[3], xa.w, i);
    i = __dp4a(w[4], xb.x, i); i = __dp4a(w[5], xb.y, i); i = __dp4a(w[6], xb.z, i);
    return __dp4a(w[7], xb.w, i);
}

// rows [blk * 4, +4) (one per warp) of one matrix [rows][K] of expert tile `td` times its slots' int8 inputs
// (xin + slot * xstride: K int8 | K/32 f32 scales) -> y[slot * ystride + row]
__device__ __forceinline__ void moe_tile_rows(int bits, int sgsh, uint64_t wptr, uint64_t aptr, int rows, int K, int kind,
                                              int group, int gshift, const int* __restrict__ perm, int4 td,
                                              const int8_t* __restrict__ xin, size_t xstride,
                                              float* __restrict__ y, size_t ystride, int blk) {
    __shared__ float mt[16];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool q6 = moe_plain(bits), ssfg = kind == NRA_SSFG;    // q6: 6- or 5-bit codes + f16 scales (or bf16, 16)
    const bool bf = bits == 16;
    uint32_t t[4] = {0, 0, 0, 0};
    float tphi = 1.f;
    const float* aux = reinterpret_cast<const float*>(aptr);
    if (bits == MOE_DOT4) moe_dot_tables(aux + rows + K, tphi, mt);
    else if (!q6) moe_tables(aux + rows + K, bits, ssfg, t, tphi, mt);
    __syncthreads();
    const int i = blk * 4 + warp;
    if (i >= rows) return;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(wptr);
    const int wpr = bf ? K / 2 : bits == 6 ? K * 3 / 16 : moe_is5(bits) ? K * 5 / 32 : ((bits & 15) == 4 ? K / 8 : K * 3 / 32);
    const uint32_t* row = words + (size_t)i * wpr;
    const int mpr = ssfg ? ((K / group) * 4 + 31) / 32 : 0;
    const uint32_t* modp = words + (size_t)rows * wpr + (size_t)i * mpr;
    const __half* sc6 = reinterpret_cast<const __half*>(aptr);
    const int n = td.z;
    int sl[MOE_TILE];
#pragma unroll
    for (int j = 0; j < MOE_TILE; ++j) sl[j] = j < n ? __ldg(perm + td.y + j) : 0;
    float acc[MOE_TILE];
#pragma unroll
    for (int j = 0; j < MOE_TILE; ++j) acc[j] = 0.f;
    for (int b = lane; b < K / 32; b += 32) {
        if (bf) {                                           // R: bf16 rows, float dot per slot
#pragma unroll
            for (int j = 0; j < MOE_TILE; ++j) {
                if (j < n) {
                    const int8_t* xq = xin + (size_t)sl[j] * xstride;
                    const int4 xa = __ldg(reinterpret_cast<const int4*>(xq + b * 32));
                    const int4 xb = __ldg(reinterpret_cast<const int4*>(xq + b * 32 + 16));
                    acc[j] += __ldg(reinterpret_cast<const float*>(xq + K) + b) * bf16_dot32(row + b * 16, xa, xb);
                }
            }
            continue;
        }
        int w[8];
        moe_w32(bits, row, b, t, w);
        float f;
        if (q6) f = moe_scale(sc6, rows, K, sgsh, i, b);
        else f = ssfg ? mt[getbits(modp, gshift >= 0 ? (b >> gshift) : (b * 32) / group, 4)] : 1.f;
#pragma unroll
        for (int j = 0; j < MOE_TILE; ++j) {
            if (j < n) {
                const int8_t* xq = xin + (size_t)sl[j] * xstride;
                const int4 xa = __ldg(reinterpret_cast<const int4*>(xq + b * 32));
                const int4 xb = __ldg(reinterpret_cast<const int4*>(xq + b * 32 + 16));
                acc[j] += f * __ldg(reinterpret_cast<const float*>(xq + K) + b) * (float)moe_dot32(w, xa, xb);
            }
        }
    }
    const float rf = q6 ? 1.f : __ldg(aux + i) * tphi;
#pragma unroll
    for (int j = 0; j < MOE_TILE; ++j) {
        float a = acc[j];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0 && j < n) y[(size_t)sl[j] * ystride + i] = rf * a;
    }
}

__global__ void __launch_bounds__(128) k_moe_gu_tiled(const MoeExp* __restrict__ tab, const int* __restrict__ perm,
                                                      const int4* __restrict__ tiles, const int* __restrict__ ntiles,
                                                      const int8_t* __restrict__ xq, float* __restrict__ gu, int H,
                                                      int I, int kind, int group, int gshift) {
    if ((int)blockIdx.y >= *ntiles) return;
    const int4 td = tiles[blockIdx.y];
    const int nb = (I + 3) / 4, part = (int)blockIdx.x >= nb, blk = blockIdx.x - part * nb;
    const MoeExp ex = tab[td.x];
    const size_t P = (size_t)H + H / 8;
    // xq per slot: [gate input | up input], each P bytes; gu per slot: [gate I | up I]
    moe_tile_rows(moe_gu_bits(ex.bits), moe_gu_gsh(ex.bits), part ? ex.uw : ex.gw, part ? ex.ua : ex.ga, I, H, kind, group, gshift, perm,
                  td, xq + part * P, 2 * P, gu + part * I, 2 * (size_t)I, blk);
}

__global__ void __launch_bounds__(128) k_moe_down_tiled(const MoeExp* __restrict__ tab, const int* __restrict__ perm,
                                                        const int4* __restrict__ tiles, const int* __restrict__ ntiles,
                                                        const int8_t* __restrict__ hq, float* __restrict__ ys, int H,
                                                        int I, int kind, int group, int gshift) {
    if ((int)blockIdx.y >= *ntiles) return;
    const int4 td = tiles[blockIdx.y];
    const MoeExp ex = tab[td.x];
    moe_tile_rows(moe_down_bits(ex.bits), moe_down_gsh(ex.bits), ex.dw, ex.da, H, I, kind, group, gshift, perm, td, hq,
                  (size_t)I + I / 8, ys, (size_t)H, blockIdx.x);
}

// 12-19: long prompt chunks on the tensor cores (sm_80+). A block multiplies 64 rows by 32 slots of one expert, one warp per 8
// slots. Per 32-weight step the threads decode the rows' 64 x 8 words into shared memory, every warp loads its slots' 32 int8
// inputs as MMA fragments straight from global memory, and 4 int8 MMA m16n8k32 give the int32 dot products, scaled at once by
// the row's and the slot's scale of that step. Same integers and scales as the tiled path; the f32 sum runs over the
// 32-blocks in order.
// 12-20: 64 slots: every warp multiplies the unpacked weights with two groups of 8 slots (h * 32 + warp * 8 + g), so a tile
// of up to 32 slots runs as before and a full one unpacks each weight once for 64 inputs.
constexpr int MOE_GT = 64, MOE_GR = 64, MOE_GH = MOE_GT / 32;
#include "moe_tc.cuh"

static int moe_gemm_min_t() {                              // ATSE_MOE_GEMM_MIN_T (default 128); ATSE_MOE_GEMM=0: off
    static const int v = [] {
        const char* off = getenv("ATSE_MOE_GEMM");
        if (off && off[0] == '0') return 1 << 30;
        const char* e = getenv("ATSE_MOE_GEMM_MIN_T"); const int x = e ? atoi(e) : 0;
        return x > 0 ? x : 128;
    }();
    return v;
}

static bool moe_gemm_arch() {                              // the context's device (current) has the int8 MMA m16n8k32
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8;
}

// word c (weights 4 c .. 4 c + 3 as int8) of 32-block b of a row: moe_w32, one word
__device__ __forceinline__ uint32_t moe_w4(int bits, const uint32_t* __restrict__ row, int b, int c, const uint32_t t[4]) {
    if (bits == 5) {
        const uint32_t* q = row + b * 5;
        return (uint32_t)q5_four(__ldg(q + (c & 3)) >> (c & 4), __ldg(q + 4) >> (4 * c));
    }
    if (bits == 21) return (uint32_t)q5u_four(__ldg(row + b * 5 + (c >> 1)) >> (16 * (c & 1)), __ldg(row + b * 5 + 4) >> (4 * c));
    if (bits == 4) return (uint32_t)lut16(__ldg(row + b * 4 + (c >> 1)) >> (16 * (c & 1)), t[0], t[1], t[2], t[3]);
    const int bit = (bits == 6 ? 24 : 12) * c, wi = bit >> 5, off = bit & 31, last = bits == 6 ? 5 : 2;
    const uint32_t* q = row + b * (bits == 6 ? 6 : 3);
    const uint32_t v = __funnelshift_r(__ldg(q + wi), wi < last ? __ldg(q + wi + 1) : 0u, (unsigned)off);
    return bits == 6 ? (uint32_t)q6_four(v) : __byte_perm(t[0], t[1], b3_spread(v & 0xFFFu));
}

__device__ __forceinline__ void moe_gemm_rows(int bits, int sgsh, uint64_t wptr, uint64_t aptr, int rows, int K, int kind,
                                              int group, int gshift, const int* __restrict__ perm, int4 td,
                                              const int8_t* __restrict__ xin, size_t xstride,
                                              float* __restrict__ y, size_t ystride, int blk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float mt[16];
    __shared__ uint32_t sw[2][MOE_GR][8];
    __shared__ float sf[2][MOE_GR];
    const bool q6 = bits >= 5, ssfg = kind == NRA_SSFG, bf = bits == 16;
    const float* aux = reinterpret_cast<const float*>(aptr);
    uint32_t t[4] = {0, 0, 0, 0};
    float tphi = 1.f;
    if (!q6) moe_tables(aux + rows + K, bits, ssfg, t, tphi, mt);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3, c = tid & 7, KB = K / 32;
    const int n = td.z, i0 = blk * MOE_GR;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(wptr);
    const int wpr = bf ? K / 2 : bits == 6 ? K * 3 / 16 : moe_is5(bits) ? K * 5 / 32 : (bits == 4 ? K / 8 : K * 3 / 32);
    const int mpr = ssfg ? ((K / group) * 4 + 31) / 32 : 0;
    const uint32_t* mods = words + (size_t)rows * wpr;
    const __half* sc = reinterpret_cast<const __half*>(aptr);
    // slots of this thread: g for its B fragment, 2 q and 2 q + 1 for its results
    auto slot = [&](int j) { j += warp * 8; return j < n ? __ldg(perm + td.y + j) : -1; };
    int sb[MOE_GH], s0[MOE_GH], s1[MOE_GH];
    const int8_t* xb[MOE_GH];
    const float *ss0[MOE_GH], *ss1[MOE_GH];
    bool live[MOE_GH];
#pragma unroll
    for (int h = 0; h < MOE_GH; ++h) {
        sb[h] = slot(h * 32 + g); s0[h] = slot(h * 32 + 2 * q); s1[h] = slot(h * 32 + 2 * q + 1);
        xb[h] = xin + (size_t)(sb[h] < 0 ? 0 : sb[h]) * xstride;
        ss0[h] = reinterpret_cast<const float*>(xin + (size_t)(s0[h] < 0 ? 0 : s0[h]) * xstride + K);
        ss1[h] = reinterpret_cast<const float*>(xin + (size_t)(s1[h] < 0 ? 0 : s1[h]) * xstride + K);
        live[h] = h * 32 + warp * 8 < n;
    }
    float acc[MOE_GH][4][4] = {};                          // [half][16 rows m][(g, 2q) (g, 2q+1) (g+8, 2q) (g+8, 2q+1)]
    __syncthreads();
    if (bf) {                                              // R: bf16 experts: float dot, straight from global memory
        for (int b = 0; live[0] && b < KB; ++b) {
#pragma unroll
            for (int jj = 0; jj < 2 * MOE_GH; ++jj) {
                const int j = jj & 1, h = jj >> 1, sl = j ? s1[h] : s0[h];
                if (sl < 0) continue;
                const int8_t* xq = xin + (size_t)sl * xstride;
                const int4 xa = __ldg(reinterpret_cast<const int4*>(xq + b * 32));
                const int4 xc = __ldg(reinterpret_cast<const int4*>(xq + b * 32 + 16));
                const float ss = __ldg(reinterpret_cast<const float*>(xq + K) + b);
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int i = i0 + 8 * m + g;
                    if (i < rows) acc[h][m >> 1][(m & 1) * 2 + j] += ss * bf16_dot32(words + (size_t)i * wpr + b * 16, xa, xc);
                }
            }
        }
    } else {
        uint32_t wv[4] = {}, b0[MOE_GH] = {}, b1[MOE_GH] = {};
        float fv[4] = {}, f0[MOE_GH] = {}, f1[MOE_GH] = {};
        auto load = [&](int b) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = i0 + 16 * e + (tid >> 3);
                if (i >= rows) continue;
                wv[e] = moe_w4(bits, words + (size_t)i * wpr, b, c, t);
                if (c == 0) fv[e] = q6 ? moe_scale(sc, rows, K, sgsh, i, b)
                                       : ssfg ? mt[getbits(mods + (size_t)i * mpr, gshift >= 0 ? (b >> gshift) : (b * 32) / group, 4)] : 1.f;
            }
#pragma unroll
            for (int h = 0; h < MOE_GH; ++h) {
                if (!live[h]) continue;
                if (sb[h] >= 0) {
                    const uint32_t* x = reinterpret_cast<const uint32_t*>(xb[h] + b * 32) + q;
                    b0[h] = __ldg(x); b1[h] = __ldg(x + 4);
                }
                f0[h] = s0[h] < 0 ? 0.f : __ldg(ss0[h] + b);
                f1[h] = s1[h] < 0 ? 0.f : __ldg(ss1[h] + b);
            }
        };
        auto store = [&](int u) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                sw[u][16 * e + (tid >> 3)][c] = wv[e];
                if (c == 0) sf[u][16 * e + (tid >> 3)] = fv[e];
            }
        };
        load(0); store(0);
        __syncthreads();
        for (int b = 0; b < KB; ++b) {
            const int u = b & 1;
            uint32_t x0[MOE_GH], x1[MOE_GH];
            float g0[MOE_GH], g1[MOE_GH];
#pragma unroll
            for (int h = 0; h < MOE_GH; ++h) { x0[h] = b0[h]; x1[h] = b1[h]; g0[h] = f0[h]; g1[h] = f1[h]; }
            const bool more = b + 1 < KB;
            if (more) load(b + 1);                         // in flight while step b is computed
            if (live[0]) {
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int r = 16 * m + g;
                    const uint32_t a0 = sw[u][r][q], a1 = sw[u][r + 8][q], a2 = sw[u][r][q + 4], a3 = sw[u][r + 8][q + 4];
                    const float w0 = sf[u][r], w1 = sf[u][r + 8];
#pragma unroll
                    for (int h = 0; h < MOE_GH; ++h) {
                        if (!live[h]) continue;
                        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                                     "{%0,%1,%2,%3};\n"
                                     : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x0[h]), "r"(x1[h]));
                        acc[h][m][0] += w0 * g0[h] * (float)d0; acc[h][m][1] += w0 * g1[h] * (float)d1;
                        acc[h][m][2] += w1 * g0[h] * (float)d2; acc[h][m][3] += w1 * g1[h] * (float)d3;
                    }
                }
            }
            if (more) store(u ^ 1);                        // last read in step b - 1, before its barrier
            __syncthreads();
        }
    }
    if (!live[0]) return;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int i = i0 + 8 * m + g;
        if (i >= rows) continue;
        const float rf = q6 ? 1.f : __ldg(aux + i) * tphi;
#pragma unroll
        for (int h = 0; h < MOE_GH; ++h) {
            if (s0[h] >= 0) y[(size_t)s0[h] * ystride + i] = rf * acc[h][m >> 1][(m & 1) * 2];
            if (s1[h] >= 0) y[(size_t)s1[h] * ystride + i] = rf * acc[h][m >> 1][(m & 1) * 2 + 1];
        }
    }
#endif
}

__global__ void __launch_bounds__(128) k_moe_gu_gemm(const MoeExp* __restrict__ tab, const int* __restrict__ perm,
                                                     const int4* __restrict__ tiles, const int* __restrict__ ntiles,
                                                     const int8_t* __restrict__ xq, float* __restrict__ gu, int H, int I,
                                                     int kind, int group, int gshift) {
    if ((int)blockIdx.y >= *ntiles) return;
    const int4 td = tiles[blockIdx.y];
    const int nb = (I + MOE_GR - 1) / MOE_GR, part = (int)blockIdx.x >= nb, blk = blockIdx.x - part * nb;
    const MoeExp ex = tab[td.x];
    if (mtc_takes(moe_gu_bits(ex.bits))) return;            // k_moe_gu_tc
    const size_t P = (size_t)H + H / 8;
    moe_gemm_rows(moe_gu_bits(ex.bits), moe_gu_gsh(ex.bits), part ? ex.uw : ex.gw, part ? ex.ua : ex.ga, I, H, kind, group,
                  gshift, perm, td, xq + part * P, 2 * P, gu + part * I, 2 * (size_t)I, blk);
}

__global__ void __launch_bounds__(128) k_moe_down_gemm(const MoeExp* __restrict__ tab, const int* __restrict__ perm,
                                                       const int4* __restrict__ tiles, const int* __restrict__ ntiles,
                                                       const int8_t* __restrict__ hq, float* __restrict__ ys, int H, int I,
                                                       int kind, int group, int gshift) {
    if ((int)blockIdx.y >= *ntiles) return;
    const int4 td = tiles[blockIdx.y];
    const MoeExp ex = tab[td.x];
    if (mtc_takes(moe_down_bits(ex.bits))) return;          // k_moe_down_tc
    moe_gemm_rows(moe_down_bits(ex.bits), moe_down_gsh(ex.bits), ex.dw, ex.da, H, I, kind, group, gshift, perm, td, hq,
                  (size_t)I + I / 8, ys, (size_t)H, blockIdx.x);
}

// out[tok] = shared (x gate) + the token's expert outputs in pick order; cold picks (CPU) are left out
__global__ void __launch_bounds__(256) k_moe_sum(const MoeExp* __restrict__ tab, const int* __restrict__ idx,
                                                 const float* __restrict__ ys, int k, int H,
                                                 const float* __restrict__ shared, const float* __restrict__ sg,
                                                 float* __restrict__ out) {
    const int tok = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float acc = 0.f;
    for (int j = 0; j < k; ++j) {
        const int sl = tok * k + j;
        if (tab[idx[sl]].bits != 0) acc += ys[(size_t)sl * H + i];
    }
    const size_t oi = (size_t)tok * H + i;
    if (shared) acc += (sg ? __ldg(sg + tok) : 1.f) * __ldg(shared + oi);
    out[oi] = acc;
}

size_t moe_al16(size_t x) { return (x + 15) & ~(size_t)15; }

}  // namespace

extern "C" {

int32_t atse_cuda_moe_tab_words(void) { return 7; }

/* X5 (2026-12-14): table entries with bits == 0 (cold experts, run on the CPU) are skipped. */
int32_t atse_cuda_moe_cold_skip(void) { return 1; }

/* 12-19: scale-group code 3 in the expert table = two-level scales (groups of 32) read as stored. */
int32_t atse_cuda_moe_sub6(void) { return 1; }

/* 12-21: table format 21 = 5-bit codes with uneven levels. */
int32_t atse_cuda_moe_uneven5(void) { return 1; }

/* 12-27: table format 36 = the 4-bit dot trellis (groups of 32). */
int32_t atse_cuda_moe_dot4(void) { return 1; }

/* 12-19: smallest prompt piece the tensor-core expert kernels take on this context's GPU; 0: not available (sm_75) or off. */
int32_t atse_cuda_moe_gemm(atse_cuda_ctx* ctx) {
    if (!ctx || ::atse::cuda::enter(ctx) != ATSE_CUDA_OK) return 0;
    return moe_gemm_arch() && moe_gemm_min_t() < (1 << 30) ? moe_gemm_min_t() : 0;
}

int64_t atse_cuda_moe_b4_scratch(int32_t t, int32_t k, int32_t H, int32_t I) {
    if (t <= 0 || k <= 0 || H <= 0 || I <= 0) return -1;
    const size_t s = (size_t)t * k;
    const size_t base = moe_al16(s * 2 * ((size_t)H + H / 8)) + moe_al16(s * 2 * I * 4) + moe_al16(s * ((size_t)I + I / 8));
    // X3: prompt chunks also need the sort (perm, tiles, tile count)
    const size_t sort = t >= moe_tiled_min_t() ? moe_al16(s * 4) + moe_al16((s / MOE_TILE + MOE_SORT_MAX_E) * 16) + 16 : 0;
    return (int64_t)(base + sort);
}

atse_cuda_status atse_cuda_moe_route(atse_cuda_ctx* ctx, uint64_t logits, uint64_t glog, int32_t t, int32_t E,
                                     int32_t k, int32_t norm, uint64_t idx, uint64_t w, uint64_t sg) {
    ATSE_ENTER(ctx);
    if (t <= 0 || E <= 0 || E > 1024 || k <= 0 || k > E || k > MOE_MAX_K) {
        set_error("moe_route: 1 <= k <= min(E, 16), E <= 1024, t > 0");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_moe_route<<<(unsigned)t, 256, 0, ctx->stream>>>(dptr<float>(logits), glog ? dptr<float>(glog) : nullptr, E, k,
                                                      norm, dptr<int>(idx), dptr<float>(w),
                                                      sg ? dptr<float>(sg) : nullptr);
    return launch_status("moe_route");
}

atse_cuda_status atse_cuda_moe_b4_decode(atse_cuda_ctx* ctx, uint64_t x, uint64_t tab, uint64_t idx, uint64_t w,
                                         int32_t t, int32_t k, int32_t H, int32_t I, int32_t kind, int32_t group,
                                         uint64_t scratch, uint64_t shared, uint64_t sg, uint64_t out) {
    ATSE_ENTER(ctx);
    if (t <= 0 || k <= 0 || k > MOE_MAX_K || H % 128 || I % 128 || (kind != NRA_SSF && kind != NRA_SSFG) ||
        atse_cuda_nra_q8_supported(H, kind, 4, group) != ATSE_CUDA_OK ||
        atse_cuda_nra_q8_supported(I, kind, 4, group) != ATSE_CUDA_OK || (scratch & 15) || (x & 3)) {
        set_error("moe_b4_decode: b4 SSF / SSFG experts, H % 128 == 0, I % 128 == 0, k <= 16, aligned scratch");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    int gshift = -1;
    if (kind == NRA_SSFG && ((group / 32) & (group / 32 - 1)) == 0)
        for (gshift = 0; (32 << gshift) < group; ++gshift) {}
    const size_t s = (size_t)t * k;
    int8_t* xq = dptr<int8_t>(scratch);
    float* gu = reinterpret_cast<float*>(xq + moe_al16(s * 2 * ((size_t)H + H / 8)));
    int8_t* hq = reinterpret_cast<int8_t*>(gu) + moe_al16(s * 2 * I * 4);
    const MoeExp* tb = dptr<MoeExp>(tab);
    const int* ix = dptr<int>(idx);
    const size_t xg = moe_al16(s * 2 * ((size_t)H + H / 8)) + moe_al16(s * 2 * I * 4);
    if (t >= moe_tiled_min_t() && s * H * 4 <= xg && !moe_tiled_off()) {
        // X3: prompt chunk: slots grouped by expert, tiled kernels, per-token sum
        if (const atse_cuda_status j = atse_cuda_join(ctx); j != ATSE_CUDA_OK) return j;
        int* perm = reinterpret_cast<int*>(hq + moe_al16(s * ((size_t)I + I / 8)));
        int4* tiles = reinterpret_cast<int4*>(reinterpret_cast<int8_t*>(perm) + moe_al16(s * 4));
        int* ntiles = reinterpret_cast<int*>(reinterpret_cast<int8_t*>(tiles) + moe_al16((s / MOE_TILE + MOE_SORT_MAX_E) * 16));
        const bool gemm = t >= moe_gemm_min_t() && moe_gemm_arch();
        const int tile = gemm ? MOE_GT : MOE_TILE;
        const unsigned maxt = (unsigned)std::min(s, s / tile + MOE_SORT_MAX_E);   // every tile holds >= 1 slot
        float* ys = reinterpret_cast<float*>(xq);          // xq / gu are free once hq is made
        k_moe_xq<<<(unsigned)s, 128, 0, ctx->stream>>>(dptr<float>(x), tb, ix, k, H, I, xq, gemm);
        k_moe_sort<<<1, 1024, 0, ctx->stream>>>(ix, tb, (int)s, MOE_SORT_MAX_E, perm, tiles, ntiles, tile);
        if (gemm) {   // 6-bit and bf16 experts: the older kernel; each skips the other's formats
            k_moe_gu_tc<<<dim3((unsigned)(2 * (I / MTC_R)), maxt), MTC_NT, 0, ctx->stream>>>(tb, perm, tiles, ntiles, xq, gu, H, I,
                                                                                            kind, group, gshift);
            k_moe_gu_gemm<<<dim3((unsigned)(2 * ((I + MOE_GR - 1) / MOE_GR)), maxt), 128, 0, ctx->stream>>>(
                tb, perm, tiles, ntiles, xq, gu, H, I, kind, group, gshift);
        } else
            k_moe_gu_tiled<<<dim3((unsigned)(2 * ((I + 3) / 4)), maxt), 128, 0, ctx->stream>>>(tb, perm, tiles, ntiles, xq,
                                                                                                gu, H, I, kind, group, gshift);
        k_moe_act<<<(unsigned)s, 128, 0, ctx->stream>>>(gu, tb, ix, dptr<float>(w), H, I, hq);
        if (gemm) {
            k_moe_down_tc<<<dim3((unsigned)(H / MTC_R), maxt), MTC_NT, 0, ctx->stream>>>(tb, perm, tiles, ntiles, hq, ys, H, I,
                                                                                        kind, group, gshift);
            k_moe_down_gemm<<<dim3((unsigned)((H + MOE_GR - 1) / MOE_GR), maxt), 128, 0, ctx->stream>>>(
                tb, perm, tiles, ntiles, hq, ys, H, I, kind, group, gshift);
        } else
            k_moe_down_tiled<<<dim3((unsigned)((H + 3) / 4), maxt), 128, 0, ctx->stream>>>(tb, perm, tiles, ntiles, hq, ys,
                                                                                           H, I, kind, group, gshift);
        k_moe_sum<<<dim3((unsigned)((H + 255) / 256), (unsigned)t), 256, 0, ctx->stream>>>(
            tb, ix, ys, k, H, shared ? dptr<float>(shared) : nullptr, sg ? dptr<float>(sg) : nullptr, dptr<float>(out));
        return launch_status("moe_b4_decode (tiled)");
    }
    k_moe_xq<<<(unsigned)s, 128, 0, ctx->stream>>>(dptr<float>(x), tb, ix, k, H, I, xq, 0);
    k_moe_gu<<<dim3((unsigned)(2 * ((I + 3) / 4)), (unsigned)s), 128, 0, ctx->stream>>>(tb, ix, xq, gu, H, I, kind,
                                                                                         group, gshift);
    k_moe_act<<<(unsigned)s, 128, 0, ctx->stream>>>(gu, tb, ix, dptr<float>(w), H, I, hq);
    // 12-29: the shared expert may run on a branch beside the kernels above
    if (const atse_cuda_status j = atse_cuda_join(ctx); j != ATSE_CUDA_OK) return j;
    k_moe_down<<<dim3((unsigned)((H + 3) / 4), (unsigned)t), 128, 0, ctx->stream>>>(
        tb, ix, hq, k, H, I, kind, group, gshift, shared ? dptr<float>(shared) : nullptr,
        sg ? dptr<float>(sg) : nullptr, dptr<float>(out));
    return launch_status("moe_b4_decode");
}

}  // extern "C"

// Quantized-weight kernels over the ATSE `Quant` payload (FORMAT_SPEC §4.5):
//   codes [rows, cols] (8-bit: 1 B/elem; 4-bit: 2 elem/B, low nibble first)
//   scales f16 [rows, G], mins f16 [rows, G] (asymmetric only), G = cols / group.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <type_traits>

#include "../src/context.hpp"

using atse::cuda::dptr;
using atse::cuda::launch_status;
using atse::cuda::set_error;

namespace {

struct QView {
    const uint8_t* q;
    const __half* scales;
    const __half* mins;
    int rows, cols, group, groups;
    int bits;
    bool sym;
};

__host__ QView make_view(uint64_t payload, int rows, int cols, int group, int bits, int sym) {
    QView v{};
    v.rows = rows;
    v.cols = cols;
    v.group = group ? group : cols;
    v.groups = cols / v.group;
    v.bits = bits;
    v.sym = sym != 0;
    uint64_t q_bytes = bits == 8 ? (uint64_t)rows * cols : bits == 6 ? (uint64_t)rows * cols / 4 * 3 : (uint64_t)rows * cols / 2;
    v.q = dptr<uint8_t>(payload);
    v.scales = reinterpret_cast<const __half*>(v.q + q_bytes);
    v.mins = v.scales + (uint64_t)rows * v.groups;
    return v;
}

__device__ __forceinline__ float deq(int c, float s, float m, int bits, bool sym) {
    if (sym) return bits == 8 ? (float)(int8_t)c * s : bits == 6 ? (float)(c - 32) * s : (float)(c - 8) * s;
    return (float)c * s + m;
}

// Rows [row0, row0 + nrows) of the matrix -> out [nrows, cols].
__global__ void k_dequant(QView v, __nv_bfloat16* out, int row0, int nrows) {
    uint64_t base = (uint64_t)row0 * v.cols;
    uint64_t n = (uint64_t)nrows * v.cols;
    for (uint64_t j = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; j < n; j += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t i = base + j;
        uint64_t r = i / v.cols;
        int c = (int)(i % v.cols);
        int code;
        if (v.bits == 8) code = v.q[i];
        else if (v.bits == 6) {
            const uint8_t* b = v.q + (i / 4) * 3;
            code = (int)((((uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16)) >> (6 * (i & 3))) & 63u);
        } else code = (v.q[i / 2] >> ((i & 1) * 4)) & 0xF;
        uint64_t gi = r * v.groups + c / v.group;
        float s = __half2float(v.scales[gi]);
        float m = v.sym ? 0.f : __half2float(v.mins[gi]);
        out[j] = __float2bfloat16(deq(code, s, m, v.bits, v.sym));
    }
}

// Q4b (2026-12-14): 6-bit symmetric codes, 16 per 3 words (rows start on a word: cols % 16 == 0). Code e of a unit at
// bit 6e (LSB-first), value (c - 32) * scale.
__device__ __forceinline__ void q6_unpack16(uint32_t w0, uint32_t w1, uint32_t w2, int* c) {
    const uint64_t lo = (uint64_t)w0 | ((uint64_t)w1 << 32), hi = (uint64_t)w1 | ((uint64_t)w2 << 32);
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        const int bit = 6 * e;
        c[e] = bit + 6 <= 64 ? (int)((lo >> bit) & 63u) : (int)((hi >> (bit - 32)) & 63u);
    }
}

// rows [row0, row0 + nrows) -> bf16; one thread per 16 codes (groups are multiples of 16)
__global__ void k_dequant6(QView v, __nv_bfloat16* out, int row0, int nrows) {
    const int upr = v.cols / 16;
    const uint64_t units = (uint64_t)nrows * upr;
    const uint32_t* q = reinterpret_cast<const uint32_t*>(v.q);
    for (uint64_t t = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; t < units; t += (uint64_t)gridDim.x * blockDim.x) {
        const int r = row0 + (int)(t / upr), u = (int)(t % upr);
        const uint32_t* w = q + ((uint64_t)r * upr + u) * 3;
        int c[16];
        q6_unpack16(w[0], w[1], w[2], c);
        const float s = __half2float(v.scales[(uint64_t)r * v.groups + (u * 16) / v.group]);
        __nv_bfloat16* o = out + (uint64_t)(r - row0) * v.cols + u * 16;
#pragma unroll
        for (int e = 0; e < 16; e += 2) {
            __nv_bfloat162 pr;
            pr.x = __float2bfloat16((float)(c[e] - 32) * s);
            pr.y = __float2bfloat16((float)(c[e + 1] - 32) * s);
            *reinterpret_cast<__nv_bfloat162*>(o + e) = pr;
        }
    }
}

// GEMV of MT tokens at a time, one warp per row, each lane 16 codes (3 words) per step
template <int MT>
__global__ void k_q6gemv(QView v, const float* __restrict__ x, float* __restrict__ y, int m_total) {
    const int warps = blockDim.x / 32;
    const int n = blockIdx.x * warps + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (n >= v.rows) return;
    const int K = v.cols, units = K / 16;
    const uint32_t* row = reinterpret_cast<const uint32_t*>(v.q) + (uint64_t)n * units * 3;
    const __half* srow = v.scales + (uint64_t)n * v.groups;
    for (int m0 = 0; m0 < m_total; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int j = 0; j < MT; ++j) acc[j] = 0.f;
        for (int u = lane; u < units; u += 32) {
            const uint32_t* w = row + u * 3;
            int c[16];
            q6_unpack16(__ldg(w), __ldg(w + 1), __ldg(w + 2), c);
            const float s = __half2float(srow[(u * 16) / v.group]);
            const int k0 = u * 16;
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                if (m0 + j < m_total) {
                    const float* xr = x + (uint64_t)(m0 + j) * K + k0;
                    float a = 0.f;
#pragma unroll
                    for (int e = 0; e < 16; e += 4) {
                        const float4 xv = *reinterpret_cast<const float4*>(xr + e);
                        a += (float)(c[e] - 32) * xv.x + (float)(c[e + 1] - 32) * xv.y + (float)(c[e + 2] - 32) * xv.z
                             + (float)(c[e + 3] - 32) * xv.w;
                    }
                    acc[j] += a * s;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            float a = acc[j];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0 && m0 + j < m_total) y[(uint64_t)(m0 + j) * v.rows + n] = a;
        }
    }
}

// 12-26: the same product with R rows per warp: fewer, longer thread blocks (a small model's word table: 248,320 rows of 1,024).
// M inputs give the bits of M runs with one input.
template <int R, int M>
__global__ void k_q6_rows(QView v, const float* __restrict__ x, float* __restrict__ y) {
    const int lane = threadIdx.x & 31, i0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R, K = v.cols, units = K / 16;
    if (i0 >= v.rows) return;
    float acc[R][M];
#pragma unroll
    for (int e = 0; e < R; ++e)
#pragma unroll
        for (int t = 0; t < M; ++t) acc[e][t] = 0.f;
    for (int u = lane; u < units; u += 32) {
        float4 xv[M][4];
#pragma unroll
        for (int t = 0; t < M; ++t)
#pragma unroll
            for (int j = 0; j < 4; ++j) xv[t][j] = __ldg(reinterpret_cast<const float4*>(x + (size_t)t * K + u * 16) + j);
#pragma unroll
        for (int e = 0; e < R; ++e) {
            const int i = min(i0 + e, v.rows - 1); const uint32_t* w = reinterpret_cast<const uint32_t*>(v.q) + ((uint64_t)i * units + u) * 3; int c[16];
            q6_unpack16(__ldg(w), __ldg(w + 1), __ldg(w + 2), c); const float s = __half2float(__ldg(v.scales + (uint64_t)i * v.groups + (u * 16) / v.group));
            float a[M];
#pragma unroll
            for (int t = 0; t < M; ++t) a[t] = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float f0 = (float)(c[4 * j] - 32), f1 = (float)(c[4 * j + 1] - 32), f2 = (float)(c[4 * j + 2] - 32), f3 = (float)(c[4 * j + 3] - 32);
#pragma unroll
                for (int t = 0; t < M; ++t) a[t] += f0 * xv[t][j].x + f1 * xv[t][j].y + f2 * xv[t][j].z + f3 * xv[t][j].w;
            }
#pragma unroll
            for (int t = 0; t < M; ++t) acc[e][t] += a[t] * s;
        }
    }
#pragma unroll
    for (int e = 0; e < R; ++e)
#pragma unroll
        for (int t = 0; t < M; ++t) {
            float a = acc[e][t];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0 && i0 + e < v.rows) y[(uint64_t)t * v.rows + i0 + e] = a;
        }
}

// Fast path: one 32-bit code word per thread (8 codes at 4 bits, 4 at 8 bits),
// requiring the word to lie in one group; vectorized bf16 stores. Same values
// as k_dequant (same `deq`).
template <int BITS>
__global__ void k_dequant_words(QView v, __nv_bfloat16* out, int row0, int nrows) {
    constexpr int PER = BITS == 8 ? 4 : 8;
    const int wpr = v.cols / PER;
    const uint64_t words = (uint64_t)nrows * wpr;
    const uint32_t* q = reinterpret_cast<const uint32_t*>(v.q);
    for (uint64_t t = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; t < words; t += (uint64_t)gridDim.x * blockDim.x) {
        const int r = row0 + (int)(t / wpr);
        const int wc = (int)(t % wpr);
        const uint32_t word = q[(uint64_t)r * wpr + wc];
        const uint64_t gi = (uint64_t)r * v.groups + (wc * PER) / v.group;
        const float sc = __half2float(v.scales[gi]);
        const float mn = v.sym ? 0.f : __half2float(v.mins[gi]);
        __align__(16) __nv_bfloat16 o[PER];
#pragma unroll
        for (int e = 0; e < PER; ++e) o[e] = __float2bfloat16(deq((word >> (BITS * e)) & ((1u << BITS) - 1), sc, mn, BITS, v.sym));
        if (BITS == 4) reinterpret_cast<uint4*>(out)[t] = *reinterpret_cast<const uint4*>(o);
        else reinterpret_cast<uint2*>(out)[t] = *reinterpret_cast<const uint2*>(o);
    }
}

unsigned grid_for(uint64_t items, unsigned threads) {
    uint64_t b = (items + threads - 1) / threads;
    return (unsigned)(b > 4096 ? 4096 : (b ? b : 1));
}

// One warp per output row n; MT rows of x processed per pass so each weight
// word is read from memory once per MT activations.
template <int BITS, int MT>
__global__ void k_qgemv(QView v, const float* __restrict__ x, float* __restrict__ y, int m_total) {
    const int warps = blockDim.x / 32;
    const int n = blockIdx.x * warps + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (n >= v.rows) return;
    constexpr int PER_WORD = BITS == 8 ? 4 : 8;  // codes per 32-bit word
    const int K = v.cols;
    const uint32_t* row = reinterpret_cast<const uint32_t*>(v.q + (uint64_t)n * K * BITS / 8);
    const __half* srow = v.scales + (uint64_t)n * v.groups;
    const __half* mrow = v.mins + (uint64_t)n * v.groups;
    const int words = K / PER_WORD;

    for (int m0 = 0; m0 < m_total; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int j = 0; j < MT; ++j) acc[j] = 0.f;
        for (int w = lane; w < words; w += 32) {
            uint32_t word = row[w];
            int k0 = w * PER_WORD;
            int g = k0 / v.group;
            float s = __half2float(srow[g]);
            float mn = v.sym ? 0.f : __half2float(mrow[g]);
            float wv[PER_WORD];
#pragma unroll
            for (int e = 0; e < PER_WORD; ++e) {
                int c = BITS == 8 ? (word >> (8 * e)) & 0xFF : (word >> (4 * e)) & 0xF;
                wv[e] = deq(c, s, mn, BITS, v.sym);
            }
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                if (m0 + j < m_total) {
                    const float* xr = x + (uint64_t)(m0 + j) * K + k0;
                    float a = 0.f;
#pragma unroll
                    for (int e = 0; e < PER_WORD; e += 4) {
                        float4 xv = *reinterpret_cast<const float4*>(xr + e);
                        a += wv[e] * xv.x + wv[e + 1] * xv.y + wv[e + 2] * xv.z + wv[e + 3] * xv.w;
                    }
                    acc[j] += a;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            float a = acc[j];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0 && m0 + j < m_total) y[(uint64_t)(m0 + j) * v.rows + n] = a;
        }
    }
}

// y[m, n] = x[m, k] (f32) . W[n, k]^T (bf16); one warp per output row, 16-byte
// weight loads (8 bf16), MT activation rows per pass.
template <int MT>
__global__ void k_gemv_bf16(const __nv_bfloat16* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                            int n_rows, int K, int m_total) {
    const int warps = blockDim.x / 32;
    const int n = blockIdx.x * warps + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (n >= n_rows) return;
    const uint4* row = reinterpret_cast<const uint4*>(w + (uint64_t)n * K);
    const int vecs = K / 8;
    for (int m0 = 0; m0 < m_total; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int j = 0; j < MT; ++j) acc[j] = 0.f;
        for (int i = lane; i < vecs; i += 32) {
            uint4 raw = row[i];
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float wv[8];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float2 f = __bfloat1622float2(h2[e]);
                wv[2 * e] = f.x;
                wv[2 * e + 1] = f.y;
            }
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                if (m0 + j < m_total) {
                    const float4* xr = reinterpret_cast<const float4*>(x + (uint64_t)(m0 + j) * K + i * 8);
                    float4 a = xr[0], b = xr[1];
                    acc[j] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w +
                              wv[4] * b.x + wv[5] * b.y + wv[6] * b.z + wv[7] * b.w;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            float a = acc[j];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0 && m0 + j < m_total) y[(uint64_t)(m0 + j) * n_rows + n] = a;
        }
    }
}

atse_cuda_status check_q(int rows, int cols, int group, int bits) {
    int g = group ? group : cols;
    if (rows <= 0 || cols <= 0 || (bits != 4 && bits != 6 && bits != 8) || g <= 0 || cols % g) {
        set_error("quant: bad shape / params");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (bits == 4 && g % 2) {
        set_error("quant: 4-bit groups must be even");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (bits == 6 && g % 16) {
        set_error("quant: 6-bit groups must be a multiple of 16");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    return ATSE_CUDA_OK;
}


// ---- Gen 1 (opt-in ATSE_DECODE=q8, chosen by the engine): single-token int8 x int8 GEMV for symmetric 8-bit quant
// tensors (the int8 output layer of atse_nra.rehead), after llama.cpp's mmvq q8_0 path. x is quantized once to int8
// per 32-block (s = amax / 127, round to nearest even, as k_mmq_xq without column scales); each lane owns whole
// 32-blocks of a row: two 128-bit weight loads, two 128-bit activation loads, 8 dp4a, one FMA with the weight scale
// (f16, per group or per row) times the block scale. APPROXIMATE (int8 activations): measure before use.
__global__ void k_q8_plain_xq_res(const float* __restrict__ x, int8_t* __restrict__ base, int K) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;   // one warp = one 32-block; residual layout as nra.cu
    const bool ok = j < K;
    const float v = ok ? __ldg(x + j) : 0.f;
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    const float s1 = a / 127.f;
    const int q1 = s1 > 0.f ? __float2int_rn(v / s1) : 0;
    const float r = v - s1 * (float)q1;
    float a2 = fabsf(r);
    for (int o = 16; o > 0; o >>= 1) a2 = fmaxf(a2, __shfl_xor_sync(0xffffffff, a2, o));
    const float s2 = a2 / 127.f;
    int8_t* xq2 = base + K + K / 8;
    if (ok) {
        base[j] = (int8_t)q1;
        xq2[j] = (int8_t)(s2 > 0.f ? __float2int_rn(r / s2) : 0);
        if ((threadIdx.x & 31) == 0) {
            reinterpret_cast<float*>(base + K)[j >> 5] = s1;
            reinterpret_cast<float*>(xq2 + K)[j >> 5] = s2;
        }
    }
}

}  // namespace
extern int atse_q8_res_override_level;   // nra.cu (atse_cuda_q8_res_override)
namespace {
int q8_res_on() {
    static const int r = [] { const char* e = getenv("ATSE_DECODE_Q8_RES"); return e && (e[0] == '1' || e[0] == '2') ? 1 : 0; }();
    return atse_q8_res_override_level >= 0 ? (atse_q8_res_override_level > 0 ? 1 : 0) : r;
}

__global__ void k_q8_plain_xq(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ sx, int K) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;       // one warp = one 32-block (K % 32 == 0)
    const float v = j < K ? __ldg(x + j) : 0.f;
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    const float s = a / 127.f;
    if (j < K) {
        xq[j] = (int8_t)__float2int_rn(s > 0.f ? v / s : 0.f);
        if ((threadIdx.x & 31) == 0) sx[j >> 5] = s;
    }
}

__global__ void __launch_bounds__(128) k_q8_i8_gemv(QView v, const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                                   float* __restrict__ y, int gshift, const int8_t* __restrict__ xq2,
                                                   const float* __restrict__ sx2) {
    const int i = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (i >= v.rows) return;
    const int KB = v.cols / 32;
    const int8_t* row = reinterpret_cast<const int8_t*>(v.q) + (size_t)i * v.cols;
    const __half* sc = v.scales + (size_t)i * v.groups;
    float acc = 0.f;
#pragma unroll 4
    for (int b = lane; b < KB; b += 32) {
        const int4 w0 = __ldg(reinterpret_cast<const int4*>(row + (size_t)b * 32));
        const int4 w1 = __ldg(reinterpret_cast<const int4*>(row + (size_t)b * 32 + 16));
        const int4 a0 = __ldg(reinterpret_cast<const int4*>(xq + (size_t)b * 32));
        const int4 a1 = __ldg(reinterpret_cast<const int4*>(xq + (size_t)b * 32 + 16));
        int isum = __dp4a(w0.x, a0.x, 0);
        isum = __dp4a(w0.y, a0.y, isum); isum = __dp4a(w0.z, a0.z, isum); isum = __dp4a(w0.w, a0.w, isum);
        isum = __dp4a(w1.x, a1.x, isum); isum = __dp4a(w1.y, a1.y, isum); isum = __dp4a(w1.z, a1.z, isum);
        isum = __dp4a(w1.w, a1.w, isum);
        const int g = gshift >= 0 ? (b >> gshift) : (b * 32) / v.group;
        if (xq2) {   // residual activations (ATSE_DECODE_Q8_RES=1)
            const int4 c0 = __ldg(reinterpret_cast<const int4*>(xq2 + (size_t)b * 32));
            const int4 c1 = __ldg(reinterpret_cast<const int4*>(xq2 + (size_t)b * 32 + 16));
            int i2 = __dp4a(w0.x, c0.x, 0);
            i2 = __dp4a(w0.y, c0.y, i2); i2 = __dp4a(w0.z, c0.z, i2); i2 = __dp4a(w0.w, c0.w, i2);
            i2 = __dp4a(w1.x, c1.x, i2); i2 = __dp4a(w1.y, c1.y, i2); i2 = __dp4a(w1.z, c1.z, i2);
            i2 = __dp4a(w1.w, c1.w, i2);
            acc += __half2float(sc[g]) * (__ldg(sx + b) * (float)isum + __ldg(sx2 + b) * (float)i2);
        } else {
            acc += (__half2float(sc[g]) * __ldg(sx + b)) * (float)isum;
        }
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) y[i] = acc;
}
// ---- 2026-12-02 (ATSE_DECODE=q8): single-token int8-activation x int4-weight GEMV for RTN int4 tensors (symmetric or
// asymmetric, groups multiple of 32), after the mmvq kernels of llama.cpp: x quantized once per 32-block
// (s = amax / 127, as k_q8_plain_xq) plus the exact f32 sum of each block for the group minimum / the -8 offset; each
// lane owns whole 32-blocks of a row (one 128-bit weight load, two 128-bit activation loads, 8 dp4a). ATSE packs
// element 2i in the low and 2i+1 in the high nibble of byte i, so even / odd activation bytes are paired with
// __byte_perm. sum_j w_j x_j = s_g * sx_b * sum_j c_j q_j + m_eff * sum_j x_j, m_eff = min (asymmetric) or -8 s_g
// (symmetric). APPROXIMATE (int8 activations): measured by perplexity before use.
__global__ void k_q8_plain_xq_sum(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ sx,
                                  float* __restrict__ xs, int K) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;       // one warp = one 32-block (K % 32 == 0)
    const float v = j < K ? __ldg(x + j) : 0.f;
    float a = fabsf(v), sum = v;
    for (int o = 16; o > 0; o >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
        sum += __shfl_xor_sync(0xffffffff, sum, o);
    }
    const float s = a / 127.f;
    if (j < K) {
        xq[j] = (int8_t)__float2int_rn(s > 0.f ? v / s : 0.f);
        if ((threadIdx.x & 31) == 0) {
            sx[j >> 5] = s;
            xs[j >> 5] = sum;
        }
    }
}

// S3.4 (2026-12-12): one 32-block's contribution with explicit roundings (no contraction), shared by k_q8_i4_gemv and
// k_q8_i4_gemv_mt so the multi-token kernel is bit-identical per token (the speculative verify step's requirement).
__device__ __forceinline__ float q4_blk_acc(float acc, float s, float sxb, int isum, float m, float xsb) {
    return __fadd_rn(acc, __fadd_rn(__fmul_rn(__fmul_rn(s, sxb), (float)isum), __fmul_rn(m, xsb)));
}

__global__ void __launch_bounds__(128) k_q8_i4_gemv(QView v, const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                                   const float* __restrict__ xs, float* __restrict__ y, int gshift) {
    const int i = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (i >= v.rows) return;
    const int KB = v.cols / 32;
    const uint8_t* row = v.q + (size_t)i * (v.cols / 2);
    const __half* sc = v.scales + (size_t)i * v.groups;
    const __half* mn = v.sym ? nullptr : v.mins + (size_t)i * v.groups;
    float acc = 0.f;
#pragma unroll 4
    for (int b = lane; b < KB; b += 32) {
        const int4 w = __ldg(reinterpret_cast<const int4*>(row + (size_t)b * 16));
        const int4 a0 = __ldg(reinterpret_cast<const int4*>(xq + (size_t)b * 32));
        const int4 a1 = __ldg(reinterpret_cast<const int4*>(xq + (size_t)b * 32 + 16));
        // weight word k holds elements 8k .. 8k+7: low nibbles = even, high nibbles = odd elements
        const int ws[4] = {w.x, w.y, w.z, w.w};
        const int as[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int lo = ws[k] & 0x0F0F0F0F, hi = (ws[k] >> 4) & 0x0F0F0F0F;
            const int ev = (int)__byte_perm((unsigned)as[2 * k], (unsigned)as[2 * k + 1], 0x6420);
            const int od = (int)__byte_perm((unsigned)as[2 * k], (unsigned)as[2 * k + 1], 0x7531);
            isum = __dp4a(lo, ev, isum);
            isum = __dp4a(hi, od, isum);
        }
        const int g = gshift >= 0 ? (b >> gshift) : (b * 32) / v.group;
        const float s = __half2float(sc[g]);
        const float m = v.sym ? -8.f * s : __half2float(mn[g]);
        acc = q4_blk_acc(acc, s, __ldg(sx + b), isum, m, __ldg(xs + b));
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) y[i] = acc;
}

// S3.4: k_q8_plain_xq_sum for M rows (blockIdx.y = row; per row the same arithmetic). xq [M, K], sx / xs [M, K/32].
__global__ void k_q8_plain_xq_sum_mt(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ sx,
                                     float* __restrict__ xs, int K) {
    const int row = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = j < K ? __ldg(x + (size_t)row * K + j) : 0.f;
    float a = fabsf(v), sum = v;
    for (int o = 16; o > 0; o >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
        sum += __shfl_xor_sync(0xffffffff, sum, o);
    }
    const float s = a / 127.f;
    if (j < K) {
        xq[(size_t)row * K + j] = (int8_t)__float2int_rn(s > 0.f ? v / s : 0.f);
        if ((threadIdx.x & 31) == 0) {
            sx[(size_t)row * (K / 32) + (j >> 5)] = s;
            xs[(size_t)row * (K / 32) + (j >> 5)] = sum;
        }
    }
}

// S3.4: k_q8_i4_gemv for M tokens (verify step / small batches): weights read once, per token the m = 1 arithmetic.
template <int M>
__global__ void __launch_bounds__(128) k_q8_i4_gemv_mt(QView v, const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                                      const float* __restrict__ xs, float* __restrict__ y, int gshift, int m) {
    const int i = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (i >= v.rows) return;
    const int KB = v.cols / 32;
    const uint8_t* row = v.q + (size_t)i * (v.cols / 2);
    const __half* sc = v.scales + (size_t)i * v.groups;
    const __half* mn = v.sym ? nullptr : v.mins + (size_t)i * v.groups;
    float acc[M];
#pragma unroll
    for (int e = 0; e < M; ++e) acc[e] = 0.f;
#pragma unroll 4
    for (int b = lane; b < KB; b += 32) {
        const int4 w = __ldg(reinterpret_cast<const int4*>(row + (size_t)b * 16));
        const int ws[4] = {w.x, w.y, w.z, w.w};
        int lo[4], hi[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo[k] = ws[k] & 0x0F0F0F0F;
            hi[k] = (ws[k] >> 4) & 0x0F0F0F0F;
        }
        const int g = gshift >= 0 ? (b >> gshift) : (b * 32) / v.group;
        const float s = __half2float(sc[g]);
        const float mm = v.sym ? -8.f * s : __half2float(mn[g]);
#pragma unroll
        for (int e = 0; e < M; ++e) {
            if (e >= m) break;
            const int8_t* xt = xq + (size_t)e * v.cols;
            const int4 a0 = __ldg(reinterpret_cast<const int4*>(xt + (size_t)b * 32));
            const int4 a1 = __ldg(reinterpret_cast<const int4*>(xt + (size_t)b * 32 + 16));
            const int as[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            int isum = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int ev = (int)__byte_perm((unsigned)as[2 * k], (unsigned)as[2 * k + 1], 0x6420);
                const int od = (int)__byte_perm((unsigned)as[2 * k], (unsigned)as[2 * k + 1], 0x7531);
                isum = __dp4a(lo[k], ev, isum);
                isum = __dp4a(hi[k], od, isum);
            }
            acc[e] = q4_blk_acc(acc[e], s, __ldg(sx + (size_t)e * KB + b), isum, mm, __ldg(xs + (size_t)e * KB + b));
        }
    }
#pragma unroll
    for (int e = 0; e < M; ++e) {
        if (e >= m) break;
        float a = acc[e];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0) y[(size_t)e * v.rows + i] = a;
    }
}

}  // namespace

extern "C" {

/* Scratch bytes of atse_cuda_q8_i4_gemv for input width k: int8 x, block scales, block sums. */
uint64_t atse_cuda_q8_i4_scratch_bytes(int32_t k) { return (uint64_t)k + 2ull * (uint64_t)(k / 32) * 4ull + 16ull; }

atse_cuda_status atse_cuda_q8_i4_gemv(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload, uint64_t y,
                                     int32_t n, int32_t k, int32_t group, int32_t symmetric) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_q(n, k, group, 4);
    if (s != ATSE_CUDA_OK) return s;
    if (k % 32 || group % 32 || ((payload | scratch) & 15) != 0) {
        set_error("q8_i4_gemv: k % 32 == 0, group % 32 == 0, 16-byte aligned payload and scratch required");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    QView v = make_view(payload, n, k, group, 4, symmetric);
    int8_t* xq = dptr<int8_t>(scratch);
    float* sx = reinterpret_cast<float*>(xq + k);
    float* xs = sx + k / 32;
    k_q8_plain_xq_sum<<<(k + 255) / 256, 256, 0, ctx->stream>>>(dptr<float>(x), xq, sx, xs, k);
    int gshift = -1;
    const int gb = v.group / 32;
    if ((gb & (gb - 1)) == 0)
        for (gshift = 0; (1 << gshift) < gb; ++gshift) {}
    k_q8_i4_gemv<<<(unsigned)((n + 3) / 4), 128, 0, ctx->stream>>>(v, xq, sx, xs, dptr<float>(y), gshift);
    return launch_status("q8_i4_gemv");
}

/* S3.4: q8_i4_gemv for m (1..32) rows of x [m, k]; scratch >= m * atse_cuda_q8_i4_scratch_bytes(k); y [m, n]. Per row
 * bit-identical to atse_cuda_q8_i4_gemv. */
atse_cuda_status atse_cuda_q8_i4_gemv_mt(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload, uint64_t y,
                                        int32_t n, int32_t k, int32_t group, int32_t symmetric, int32_t m) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_q(n, k, group, 4);
    if (s != ATSE_CUDA_OK) return s;
    if (m < 1 || m > 32 || k % 32 || group % 32 || ((payload | scratch) & 15) != 0) {
        set_error("q8_i4_gemv_mt: 1 <= m <= 32, k % 32 == 0, group % 32 == 0, 16-byte aligned payload and scratch");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    QView v = make_view(payload, n, k, group, 4, symmetric);
    int8_t* xq = dptr<int8_t>(scratch);
    float* sx = reinterpret_cast<float*>(xq + (size_t)m * k);
    float* xs = sx + (size_t)m * (k / 32);
    k_q8_plain_xq_sum_mt<<<dim3((unsigned)((k + 255) / 256), (unsigned)m), 256, 0, ctx->stream>>>(dptr<float>(x), xq, sx,
                                                                                                xs, k);
    int gshift = -1;
    const int gb = v.group / 32;
    if ((gb & (gb - 1)) == 0)
        for (gshift = 0; (1 << gshift) < gb; ++gshift) {}
    const unsigned grid = (unsigned)((n + 3) / 4);
    float* yy = dptr<float>(y);
    if (m <= 2) k_q8_i4_gemv_mt<2><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, xs, yy, gshift, m);
    else if (m <= 4) k_q8_i4_gemv_mt<4><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, xs, yy, gshift, m);
    else if (m <= 8) k_q8_i4_gemv_mt<8><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, xs, yy, gshift, m);
    else if (m <= 16) k_q8_i4_gemv_mt<16><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, xs, yy, gshift, m);
    else k_q8_i4_gemv_mt<32><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, xs, yy, gshift, m);
    return launch_status("q8_i4_gemv_mt");
}

atse_cuda_status atse_cuda_gemv_bf16(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t y, int32_t m, int32_t n,
                                     int32_t k) {
    ATSE_ENTER(ctx);
    if (m <= 0 || n <= 0 || k <= 0 || k % 8 || (x % 16) || (w % 16)) {
        set_error("gemv_bf16: requires k % 8 == 0 and 16-byte aligned x / w");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int warps = 4;
    dim3 grid((n + warps - 1) / warps);
    if (m == 1) k_gemv_bf16<1><<<grid, warps * 32, 0, ctx->stream>>>(dptr<__nv_bfloat16>(w), dptr<float>(x), dptr<float>(y), n, k, m);
    else k_gemv_bf16<4><<<grid, warps * 32, 0, ctx->stream>>>(dptr<__nv_bfloat16>(w), dptr<float>(x), dptr<float>(y), n, k, m);
    return launch_status("gemv_bf16");
}

atse_cuda_status atse_cuda_dequant_bf16(atse_cuda_ctx* ctx, uint64_t payload, uint64_t out, int32_t rows, int32_t cols,
                                        int32_t group, int32_t bits, int32_t symmetric, int32_t row0, int32_t nrows) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_q(rows, cols, group, bits);
    if (s != ATSE_CUDA_OK) return s;
    if (row0 < 0 || nrows <= 0 || row0 + nrows > rows) { set_error("dequant: bad row range"); return ATSE_CUDA_ERR_INVALID_ARG; }
    QView v = make_view(payload, rows, cols, group, bits, symmetric);
    if (bits == 6) {
        uint64_t units = (uint64_t)nrows * (cols / 16);
        k_dequant6<<<grid_for(units, 256), 256, 0, ctx->stream>>>(v, dptr<__nv_bfloat16>(out), row0, nrows);
        return launch_status("dequant_bf16 (6-bit)");
    }
    const int per = bits == 8 ? 4 : 8;
    if (cols % per == 0 && v.group % per == 0 && out % 16 == 0 && payload % 4 == 0) {
        uint64_t words = (uint64_t)nrows * (cols / per);
        if (bits == 4) k_dequant_words<4><<<grid_for(words, 256), 256, 0, ctx->stream>>>(v, dptr<__nv_bfloat16>(out), row0, nrows);
        else k_dequant_words<8><<<grid_for(words, 256), 256, 0, ctx->stream>>>(v, dptr<__nv_bfloat16>(out), row0, nrows);
        return launch_status("dequant_bf16");
    }
    uint64_t n = (uint64_t)nrows * cols;
    unsigned blocks = (unsigned)((n + 255) / 256 > 65535u * 16 ? 65535u * 16 : (n + 255) / 256);
    k_dequant<<<blocks, 256, 0, ctx->stream>>>(v, dptr<__nv_bfloat16>(out), row0, nrows);
    return launch_status("dequant_bf16");
}

atse_cuda_status atse_cuda_qgemv(atse_cuda_ctx* ctx, uint64_t x, uint64_t payload, uint64_t y, int32_t m, int32_t n,
                                 int32_t k, int32_t group, int32_t bits, int32_t symmetric) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_q(n, k, group, bits);
    if (s != ATSE_CUDA_OK) return s;
    int g = group ? group : k;
    int per_word = bits == 8 ? 4 : 8;
    // Vectorized path: whole words per group and 16-byte aligned activation rows.
    if (m <= 0 || k % 8 || g % per_word || (x % 16)) {
        set_error("qgemv: requires k % 8 == 0, group % (codes per word) == 0, 16-byte aligned x");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    QView v = make_view(payload, n, k, group, bits, symmetric);
    const int warps = 4;
    dim3 grid((n + warps - 1) / warps);
    float* xp = dptr<float>(x);
    float* yp = dptr<float>(y);
    if (bits == 6) {
        if (k % 16 || g % 16) { set_error("qgemv 6-bit: k and group multiples of 16"); return ATSE_CUDA_ERR_INVALID_ARG; }
        static const int rpw = [] { const char* e = getenv("ATSE_Q6_ROWS"); return e ? atoi(e) : 4; }();   // rows per warp: 1 (k_q6gemv), 2, 4 (12-26: one input as fast, four inputs 2.6 times)
        if ((rpw == 2 || rpw == 4) && (uint64_t)n * k >= (1u << 24)) {
            const dim3 gr((n + rpw * warps - 1) / (rpw * warps));
            for (int t = 0; t < m;) {
                const int mm = m - t >= 4 ? 4 : m - t >= 2 ? 2 : 1;
                const float* xt = xp + (uint64_t)t * k;
                float* yt = yp + (uint64_t)t * n;
#define ATSE_Q6R(R, M) k_q6_rows<R, M><<<gr, warps * 32, 0, ctx->stream>>>(v, xt, yt)
                if (rpw == 2) { if (mm == 4) ATSE_Q6R(2, 4); else if (mm == 2) ATSE_Q6R(2, 2); else ATSE_Q6R(2, 1); }
                else { if (mm == 4) ATSE_Q6R(4, 4); else if (mm == 2) ATSE_Q6R(4, 2); else ATSE_Q6R(4, 1); }
#undef ATSE_Q6R
                t += mm;
            }
            return launch_status("qgemv (6-bit, rows)");
        }
        if (m == 1) k_q6gemv<1><<<grid, warps * 32, 0, ctx->stream>>>(v, xp, yp, m);
        else k_q6gemv<4><<<grid, warps * 32, 0, ctx->stream>>>(v, xp, yp, m);
        return launch_status("qgemv (6-bit)");
    }
    if (bits == 8) {
        if (m == 1) k_qgemv<8, 1><<<grid, warps * 32, 0, ctx->stream>>>(v, xp, yp, m);
        else k_qgemv<8, 4><<<grid, warps * 32, 0, ctx->stream>>>(v, xp, yp, m);
    } else {
        if (m == 1) k_qgemv<4, 1><<<grid, warps * 32, 0, ctx->stream>>>(v, xp, yp, m);
        else k_qgemv<4, 4><<<grid, warps * 32, 0, ctx->stream>>>(v, xp, yp, m);
    }
    return launch_status("qgemv");
}

// Gen 1 (optional symbols): q8 single-token GEMV of a symmetric 8-bit quant tensor; `scratch` >= k + k/8 bytes
// (int8 activations, then f32 block scales), 16-byte aligned. Requires k % 32 == 0 and group % 32 == 0 (or 0).
atse_cuda_status atse_cuda_q8_i8_supported(int32_t k, int32_t group, int32_t bits, int32_t symmetric) {
    const int g = group ? group : k;
    return (bits == 8 && symmetric && k > 0 && k % 32 == 0 && g % 32 == 0 && k % g == 0) ? ATSE_CUDA_OK
                                                                                          : ATSE_CUDA_ERR_INVALID_ARG;
}

}  // extern "C"
namespace {
// 2026-11-30: acc + p * q exactly as k_q8_i8_gemv compiles it, so k_q8_i8_gemv_mt stays bit-identical per token:
// two roundings (multiply, then add) on both sm_120 and sm_75 (tests/nra_gpu_q8_mt.rs at k = 512 / 4,096 / 12,288).
__device__ __forceinline__ float q8_mt_acc(float acc, float p, float q) { return __fadd_rn(acc, __fmul_rn(p, q)); }
// Gen 1 Track 2.1 (2026-11-27, UNTESTED): k_q8_i8_gemv for M tokens (verify step of speculative decoding). Weights read
// once; per token the arithmetic and order are k_q8_i8_gemv's (no residuals), so token t's output is bit-identical to an
// m = 1 call. xq: [M, K] int8 then s [M, K/32] f32 (k_q8_plain_xq per row). y: [M, rows].
__device__ __forceinline__ float q8_f(float v) { return v; }
__device__ __forceinline__ float q8_f(__half v) { return __half2float(v); }
__device__ __forceinline__ void q8_put(float* y, float v) { *y = v; }
__device__ __forceinline__ void q8_put(__half* y, float v) { *y = __float2half(v); }
// 12-29: 8 threads per 32 columns, 4 numbers each (one thread per number before): same bits, up to 3 times as fast. k % 32 == 0
template <class XT>
__global__ void k_q8_plain_xq_mt(const XT* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ sx, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, w = i >> 3;
    if (w >= n) return;
    using V = std::conditional_t<sizeof(XT) == 4, float4, ushort4>;
    const V p = reinterpret_cast<const V*>(x)[i];
    const XT* h = reinterpret_cast<const XT*>(&p);
    float v[4], a = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] = q8_f(h[j]); a = fmaxf(a, fabsf(v[j])); }
    for (int o = 4; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    const float s = a / 127.f;
    auto q = [&](float u) { return (signed char)__float2int_rn(s > 0.f ? u / s : 0.f); };
    reinterpret_cast<char4*>(xq)[i] = make_char4(q(v[0]), q(v[1]), q(v[2]), q(v[3]));
    if ((i & 7) == 0) sx[w] = s;
}
template <class XT>
void q8_plain_xq(atse_cuda_ctx* ctx, const XT* x, int8_t* xq, float* sx, int k, int m) {
    const size_t n = (size_t)k / 32 * m;
    k_q8_plain_xq_mt<<<(unsigned)((n * 8 + 255) / 256), 256, 0, ctx->stream>>>(x, xq, sx, n);
}

template <int M>
__global__ void __launch_bounds__(128) k_q8_i8_gemv_mt(QView v, const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                                      float* __restrict__ y, int gshift, int m) {
    const int i = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (i >= v.rows) return;
    const int KB = v.cols / 32;
    const int8_t* row = reinterpret_cast<const int8_t*>(v.q) + (size_t)i * v.cols;
    const __half* sc = v.scales + (size_t)i * v.groups;
    float acc[M];
#pragma unroll
    for (int e = 0; e < M; ++e) acc[e] = 0.f;
#pragma unroll 4
    for (int b = lane; b < KB; b += 32) {
        const int4 w0 = __ldg(reinterpret_cast<const int4*>(row + (size_t)b * 32));
        const int4 w1 = __ldg(reinterpret_cast<const int4*>(row + (size_t)b * 32 + 16));
        const int g = gshift >= 0 ? (b >> gshift) : (b * 32) / v.group;
#pragma unroll
        for (int e = 0; e < M; ++e) {
            if (e >= m) break;
            const int8_t* xt = xq + (size_t)e * v.cols;
            const int4 a0 = __ldg(reinterpret_cast<const int4*>(xt + (size_t)b * 32));
            const int4 a1 = __ldg(reinterpret_cast<const int4*>(xt + (size_t)b * 32 + 16));
            int isum = __dp4a(w0.x, a0.x, 0);
            isum = __dp4a(w0.y, a0.y, isum); isum = __dp4a(w0.z, a0.z, isum); isum = __dp4a(w0.w, a0.w, isum);
            isum = __dp4a(w1.x, a1.x, isum); isum = __dp4a(w1.y, a1.y, isum); isum = __dp4a(w1.z, a1.z, isum);
            isum = __dp4a(w1.w, a1.w, isum);
            // the m = 1 kernel's rounding per architecture (q8_mt_acc; 2026-11-30 fix)
            acc[e] = q8_mt_acc(acc[e], __fmul_rn(__half2float(sc[g]), __ldg(sx + (size_t)e * KB + b)), (float)isum);
        }
    }
#pragma unroll
    for (int e = 0; e < M; ++e) {
        if (e >= m) break;
        float a = acc[e];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0) y[(size_t)e * v.rows + i] = a;
    }
}
}  // namespace
extern "C" {

// Gen 1 Track 2.1 (optional symbol, 2026-11-27, UNTESTED): q8_i8_gemv for m (1..8) rows of x [m, k]; scratch >= m (k + k/8)
// bytes; y [m, n]. Per row bit-identical to atse_cuda_q8_i8_gemv (no residual activations).
static atse_cuda_status q8_i8_mt_rows(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload, uint64_t y,
                                     int32_t n, int32_t rows, int32_t k, int32_t group, int32_t m) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_q(n, k, group, 8);
    if (s != ATSE_CUDA_OK) return s;
    if (m < 1 || m > 32 || atse_cuda_q8_i8_supported(k, group, 8, 1) != ATSE_CUDA_OK || ((payload | scratch) & 15) != 0 ||
        q8_res_on()) {
        set_error("q8_i8_gemv_mt: 1 <= m <= 32, k % 32 == 0, group % 32 == 0, aligned, no residual activations");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    QView v = make_view(payload, n, k, group, 8, 1);
    v.rows = rows;   // the first rows only (scales stay where n rows put them)
    int8_t* xq = dptr<int8_t>(scratch);
    float* sx = reinterpret_cast<float*>(xq + (size_t)m * k);
    q8_plain_xq(ctx, dptr<float>(x), xq, sx, k, m);
    int gshift = -1;
    const int gb = v.group / 32;
    if ((gb & (gb - 1)) == 0)
        for (gshift = 0; (1 << gshift) < gb; ++gshift) {}
    const unsigned grid = (unsigned)((rows + 3) / 4);
    if (m <= 2) k_q8_i8_gemv_mt<2><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, dptr<float>(y), gshift, m);
    else if (m <= 4) k_q8_i8_gemv_mt<4><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, dptr<float>(y), gshift, m);
    else if (m <= 8) k_q8_i8_gemv_mt<8><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, dptr<float>(y), gshift, m);
    else if (m <= 16) k_q8_i8_gemv_mt<16><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, dptr<float>(y), gshift, m);
    else k_q8_i8_gemv_mt<32><<<grid, 128, 0, ctx->stream>>>(v, xq, sx, dptr<float>(y), gshift, m);
    return launch_status("q8_i8_gemv_mt");
}
atse_cuda_status atse_cuda_q8_i8_gemv_mt(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload, uint64_t y,
                                        int32_t n, int32_t k, int32_t group, int32_t m) {
    return q8_i8_mt_rows(ctx, x, scratch, payload, y, n, n, k, group, m);
}
// 2026-12-24 (optional symbol): the drafter's head over the first `rows` token ids (BPE ids run roughly by frequency).
atse_cuda_status atse_cuda_q8_i8_gemv_first(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload, uint64_t y,
                                           int32_t n, int32_t rows, int32_t k, int32_t group, int32_t m) {
    if (rows < 1 || rows > n) { set_error("q8_i8_gemv_first: 1 <= rows <= n"); return ATSE_CUDA_ERR_INVALID_ARG; }
    return q8_i8_mt_rows(ctx, x, scratch, payload, y, n, rows, k, group, m);
}

}  // extern "C"

// M1 step (2026-12-12): tensor-core int8 GEMM for the int8 (symmetric, per-group fp16 scales) linears of batched
// decode (the output head): y [m, n] = sum over 32-blocks b of sc[i][g(b)] * sx[t][b] * (w_i . xq_t)_b, with
// xq / sx from k_q8_plain_xq_mt (the decode step's activation rounding). IMMA m16n8k32 per 32-block, float epilogue
// per block. Block = 4 warps; tile 128 weight rows (32 per warp) x 64 tokens; 64-K stages, cp.async double buffer.
// Not bit-identical to q8_i8_gemv_mt (other summation order): batched decode only, never the verify step.
namespace {
constexpr int QTC_BM = 128, QTC_BN = 64, QTC_KS = 64, QTC_LDS = QTC_KS / 4 + 4;   // words per shared row (+4 pad)
__device__ __forceinline__ void qtc_cp16(void* smem, const void* gmem, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#else
    *reinterpret_cast<uint4*>(smem) = valid ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void qtc_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void qtc_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}
__device__ __forceinline__ void qtc_mma(int* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
// 12-29: same bits as before, 1.2 times as fast: WT = 2: 128 tokens per block share the weights read; a weight group's
// scales are read once, not in every 32-column tile; a tile's integer sums start at the bits of 1.5 * 2^23, so they are read as floats without a
// conversion (|sum| <= 32 * 128 * 127 < 2^22: exact).
template <int WT, class YT>
__global__ void __launch_bounds__(128 * WT) k_q8_i8_gemm_tc(QView v, const int8_t* __restrict__ xq,
                                                      const float* __restrict__ sx, YT* __restrict__ y, int M,
                                                      int gshift) {
    __shared__ __align__(16) uint32_t sW[2][QTC_BM * QTC_LDS];
    __shared__ __align__(16) uint32_t sX[2][WT * QTC_BN * QTC_LDS];
    __shared__ __align__(16) float sS[2][WT * QTC_BN][QTC_KS / 32];
    const int K = v.cols, KB = K / 32, N = v.rows;
    const int i0 = blockIdx.x * QTC_BM, t0 = blockIdx.y * QTC_BN * WT;
    const int wt = threadIdx.x >> 7, tw = wt * QTC_BN, warp = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31, g = lane >> 2, tid = lane & 3;
    const int8_t* W = reinterpret_cast<const int8_t*>(v.q);
    // 12-27: gridDim.z > 1: block z sums its share of the columns into y + z * M * N, k_qtc_join adds the shares in order
    const int per = (K / QTC_KS + (int)gridDim.z - 1) / (int)gridDim.z * QTC_KS, kb0 = (int)blockIdx.z * per, k1 = min(K, kb0 + per);
    if (gridDim.z > 1) y += (size_t)blockIdx.z * M * N;
    float acc[2][QTC_BN / 8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int nt = 0; nt < QTC_BN / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[a][nt][e] = 0.f;
    // weight rows of this thread's fragments (fixed over K)
    int rows[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a) { rows[a][0] = i0 + warp * 32 + a * 16 + g; rows[a][1] = rows[a][0] + 8; }
    auto issue = [&](int k0, int ib) {
        for (int idx = threadIdx.x; idx < QTC_BM * (QTC_KS / 16); idx += 128 * WT) {
            const int rl = idx / (QTC_KS / 16), ch = idx % (QTC_KS / 16), i = i0 + rl;
            qtc_cp16(&sW[ib][rl * QTC_LDS + ch * 4], W + (size_t)(i < N ? i : 0) * K + k0 + ch * 16, i < N);
        }
        for (int idx = threadIdx.x; idx < WT * QTC_BN * (QTC_KS / 16); idx += 128 * WT) {
            const int tl = idx / (QTC_KS / 16), ch = idx % (QTC_KS / 16), tk = t0 + tl;
            qtc_cp16(&sX[ib][tl * QTC_LDS + ch * 4], xq + (size_t)(tk < M ? tk : 0) * K + k0 + ch * 16, tk < M);
        }
        for (int idx = threadIdx.x; idx < WT * QTC_BN * (QTC_KS / 32); idx += 128 * WT) {
            const int tl = idx / (QTC_KS / 32), j = idx % (QTC_KS / 32), tk = t0 + tl;
            sS[ib][tl][j] = tk < M ? __ldg(sx + (size_t)tk * KB + (k0 >> 5) + j) : 0.f;
        }
        qtc_commit();
    };
    float ws[2][2];
    int gl = -1;
    if (kb0 < k1) issue(kb0, 0);
    int buf = 0;
    for (int k0 = kb0; k0 < k1; k0 += QTC_KS, buf ^= 1) {
        if (k0 + QTC_KS < k1) { issue(k0 + QTC_KS, buf ^ 1); qtc_wait<1>(); } else { qtc_wait<0>(); }
        __syncthreads();
        const uint32_t* sw = sW[buf];
        const uint32_t* sb = sX[buf];
#pragma unroll
        for (int kb = 0; kb < QTC_KS / 32; ++kb) {
            const int b = (k0 >> 5) + kb;
            const int gi = gshift >= 0 ? (b >> gshift) : (b * 32) / v.group;
            if (gi != gl) {
                gl = gi;
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    ws[a][h] = rows[a][h] < N ? __half2float(v.scales[(size_t)rows[a][h] * v.groups + gi]) : 0.f;
            }
            const int w = kb * 8 + tid;
            uint32_t af[2][4];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const int rl = warp * 32 + a * 16 + g;
                af[a][0] = sw[rl * QTC_LDS + w];
                af[a][1] = sw[(rl + 8) * QTC_LDS + w];
                af[a][2] = sw[rl * QTC_LDS + w + 4];
                af[a][3] = sw[(rl + 8) * QTC_LDS + w + 4];
            }
#pragma unroll
            for (int nt = 0; nt < QTC_BN / 8; ++nt) {
                const int tl = tw + nt * 8 + g;
                const uint32_t b0 = sb[tl * QTC_LDS + w], b1 = sb[tl * QTC_LDS + w + 4];
                const float s0 = sS[buf][tw + nt * 8 + tid * 2][kb], s1 = sS[buf][tw + nt * 8 + tid * 2 + 1][kb];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    constexpr int C0 = 0x4B400000;
                    int c[4] = {C0, C0, C0, C0};
                    qtc_mma(c, af[a][0], af[a][1], af[a][2], af[a][3], b0, b1);
                    auto f = [&](int j) { return __int_as_float(c[j]) - 12582912.f; };
                    acc[a][nt][0] += ws[a][0] * s0 * f(0);
                    acc[a][nt][1] += ws[a][0] * s1 * f(1);
                    acc[a][nt][2] += ws[a][1] * s0 * f(2);
                    acc[a][nt][3] += ws[a][1] * s1 * f(3);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int nt = 0; nt < QTC_BN / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = rows[a][e >> 1], tk = t0 + tw + nt * 8 + tid * 2 + (e & 1);
                if (i < N && tk < M) q8_put(y + (size_t)tk * N + i, acc[a][nt][e]);
            }
}
template <class YT>
__global__ void k_qtc_join(const float* __restrict__ part, YT* __restrict__ y, size_t n, int sp) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = part[i];
    for (int z = 1; z < sp; ++z) a += part[(size_t)z * n + i];
    q8_put(y + i, a);
}
// Shares of the columns for a launch of `blocks` blocks: enough for two blocks per SM, at least 8 steps each (ATSE_Q8TC_SPLIT=0: one).
// `part` holds the shares' sums: a small buffer per device, kept.
int qtc_shares(atse_cuda_ctx* ctx, unsigned blocks, int K, size_t ny, float** part) {
    static const bool on = [] { const char* e = getenv("ATSE_Q8TC_SPLIT"); return !(e && e[0] == '0'); }();
    static float* buf[64] = {};
    static size_t cap[64] = {};
    const int d = ctx->device;
    int sms = 0;
    if (!on || d >= 64 || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, d) != cudaSuccess) return 1;
    if ((int)blocks * 2 > sms) return 1;   // measured: 128 blocks on 70 SMs lose a third with two shares, 16 blocks gain 2.7 times with nine
    const int sp = std::min({(int)((2 * sms + blocks - 1) / blocks), K / QTC_KS / 8, 16});
    if (sp < 2 || (size_t)sp * ny * 4 > ((size_t)32 << 20)) return 1;
    if (cap[d] < (size_t)sp * ny) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(ctx->stream, &cs);
        if (cs != cudaStreamCaptureStatusNone) return 1;
        if (buf[d]) { cudaStreamSynchronize(ctx->stream); cudaFree(buf[d]); }
        buf[d] = nullptr; cap[d] = 0;
        if (cudaMalloc(&buf[d], (size_t)sp * ny * 4) != cudaSuccess) { cudaGetLastError(); return 1; }
        cap[d] = (size_t)sp * ny;
    }
    *part = buf[d];
    return sp;
}
}  // namespace
extern "C" {

// M1 (optional symbol, 2026-12-12): tensor-core int8 GEMM for batched decode: x [m, k] f32 (any m >= 1), scratch
// >= m (k + k/8) bytes, int8 symmetric payload [n, k] (groups multiple of 32), y [m, n]. sm_80+, k % 128 == 0.
// Approximate w.r.t. q8_i8_gemv_mt (summation order); not for the verify step.
atse_cuda_status atse_cuda_q8_i8_gemm_tc(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload, uint64_t y,
                                        int32_t n, int32_t k, int32_t group, int32_t m) {
    return atse_cuda_q8_i8_gemm_tc_half(ctx, x, scratch, payload, y, n, k, group, m, 0);
}
// 12-29: as above with half-size numbers for x (half & 1) and / or y (half & 2).
atse_cuda_status atse_cuda_q8_i8_gemm_tc_half(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload, uint64_t y,
                                             int32_t n, int32_t k, int32_t group, int32_t m, int32_t half) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_q(n, k, group, 8);
    if (s != ATSE_CUDA_OK) return s;
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, ctx->device);
    if (m < 1 || m > 65535 * QTC_BN || k % QTC_KS || (group ? group : k) % 32 || ((payload | scratch) & 15) != 0 ||
        major < 8) {
        set_error("q8_i8_gemm_tc: m >= 1, k % 64 == 0, group % 32 == 0, 16-byte aligned, sm_80+");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    QView v = make_view(payload, n, k, group, 8, 1);
    int8_t* xq = dptr<int8_t>(scratch);
    float* sx = reinterpret_cast<float*>(xq + (size_t)m * k);
    if (half & 1) q8_plain_xq(ctx, dptr<__half>(x), xq, sx, k, m);
    else q8_plain_xq(ctx, dptr<float>(x), xq, sx, k, m);
    int gshift = -1;
    const int gb = v.group / 32;
    if ((gb & (gb - 1)) == 0)
        for (gshift = 0; (1 << gshift) < gb; ++gshift) {}
    const unsigned gx = (unsigned)((n + QTC_BM - 1) / QTC_BM), gy = (unsigned)((m + QTC_BN - 1) / QTC_BN);
    const size_t ny = (size_t)m * n;
    float* part = nullptr;
    const int sp = m > 16 ? qtc_shares(ctx, gx * gy, k, ny, &part) : 1;   // small batches (decode) keep their sums as they were
    const dim3 g(gx, gy, (unsigned)sp);
    const bool wide = sp == 1 && gx * (gy / 2) >= 128;   // enough blocks left for every SM
    auto run = [&](auto* out) {
        using YT = std::remove_pointer_t<decltype(out)>;
        const dim3 g2(gx, (gy + 1) / 2, (unsigned)sp);
        if (wide) k_q8_i8_gemm_tc<2, YT><<<g2, 256, 0, ctx->stream>>>(v, xq, sx, out, m, gshift);
        else k_q8_i8_gemm_tc<1, YT><<<g, 128, 0, ctx->stream>>>(v, xq, sx, out, m, gshift);
    };
    const unsigned jg = (unsigned)((ny + 255) / 256);
    if (sp > 1) {
        run(part);
        if (half & 2) k_qtc_join<<<jg, 256, 0, ctx->stream>>>(part, dptr<__half>(y), ny, sp);
        else k_qtc_join<<<jg, 256, 0, ctx->stream>>>(part, dptr<float>(y), ny, sp);
    } else if (half & 2) {
        run(dptr<__half>(y));
    } else {
        run(dptr<float>(y));
    }
    return launch_status("q8_i8_gemm_tc");
}

}  // extern "C"
namespace {
// S3.4 (2026-12-12): k_q8_i4_gemm_tc, the tensor-core GEMM of k_q8_i8_gemm_tc for int4 RTN payloads (codes [n, k/2],
// low nibble = even column; scales f16; mins f16 when asymmetric): w = (c - 8) s + m_eff, m_eff = min + 8 s
// (asymmetric) or 0 (symmetric); IMMA on (c - 8) as int8, epilogue per 32-block sc * sx * dot + m_eff * xs (xs = the
// block's exact activation sum, k_q8_plain_xq_sum_mt). Packed weights staged by cp.async (32 bytes per row per stage),
// unpacked into the A fragments. Batched decode only (not bit-identical to q8_i4_gemv_mt).
constexpr int Q4TC_LDS = QTC_KS / 8 + 4;   // packed words per shared row (+4 pad)
__device__ __forceinline__ uint32_t q4_unpack4(uint32_t w16) {
    // 4 nibbles (elements e, e+1, e+2, e+3 in nibble order) -> 4 signed bytes c - 8
    const uint32_t b = (w16 & 0xFu) | ((w16 & 0xF0u) << 4) | ((w16 & 0xF00u) << 8) | ((w16 & 0xF000u) << 12);
    return __vsub4(b, 0x08080808u);
}
__global__ void __launch_bounds__(128) k_q8_i4_gemm_tc(QView v, const int8_t* __restrict__ xq,
                                                      const float* __restrict__ sx, const float* __restrict__ xsum,
                                                      float* __restrict__ y, int M, int gshift) {
    __shared__ __align__(16) uint32_t sW[2][QTC_BM * Q4TC_LDS];
    __shared__ __align__(16) uint32_t sX[2][QTC_BN * QTC_LDS];
    __shared__ __align__(16) float sS[2][QTC_BN][QTC_KS / 32];
    __shared__ __align__(16) float sZ[2][QTC_BN][QTC_KS / 32];
    const int K = v.cols, KB = K / 32, N = v.rows;
    const int i0 = blockIdx.x * QTC_BM, t0 = blockIdx.y * QTC_BN;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tid = lane & 3;
    const uint8_t* W = v.q;
    float acc[2][QTC_BN / 8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int nt = 0; nt < QTC_BN / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[a][nt][e] = 0.f;
    int rows[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a) { rows[a][0] = i0 + warp * 32 + a * 16 + g; rows[a][1] = rows[a][0] + 8; }
    auto issue = [&](int k0, int ib) {
        for (int idx = threadIdx.x; idx < QTC_BM * (QTC_KS / 32); idx += 128) {   // 16-byte chunks = 32 columns
            const int rl = idx / (QTC_KS / 32), ch = idx % (QTC_KS / 32), i = i0 + rl;
            qtc_cp16(&sW[ib][rl * Q4TC_LDS + ch * 4], W + (size_t)(i < N ? i : 0) * (K / 2) + (k0 + ch * 32) / 2, i < N);
        }
        for (int idx = threadIdx.x; idx < QTC_BN * (QTC_KS / 16); idx += 128) {
            const int tl = idx / (QTC_KS / 16), ch = idx % (QTC_KS / 16), tk = t0 + tl;
            qtc_cp16(&sX[ib][tl * QTC_LDS + ch * 4], xq + (size_t)(tk < M ? tk : 0) * K + k0 + ch * 16, tk < M);
        }
        for (int idx = threadIdx.x; idx < QTC_BN * (QTC_KS / 32); idx += 128) {
            const int tl = idx / (QTC_KS / 32), j = idx % (QTC_KS / 32), tk = t0 + tl;
            sS[ib][tl][j] = tk < M ? __ldg(sx + (size_t)tk * KB + (k0 >> 5) + j) : 0.f;
            sZ[ib][tl][j] = tk < M ? __ldg(xsum + (size_t)tk * KB + (k0 >> 5) + j) : 0.f;
        }
        qtc_commit();
    };
    issue(0, 0);
    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += QTC_KS, buf ^= 1) {
        if (k0 + QTC_KS < K) { issue(k0 + QTC_KS, buf ^ 1); qtc_wait<1>(); } else { qtc_wait<0>(); }
        __syncthreads();
        const uint32_t* sw = sW[buf];
        const uint32_t* sb = sX[buf];
#pragma unroll
        for (int kb = 0; kb < QTC_KS / 32; ++kb) {
            const int b = (k0 >> 5) + kb;
            const int gi = gshift >= 0 ? (b >> gshift) : (b * 32) / v.group;
            float ws[2][2], wm[2][2];
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = rows[a][h];
                    const float sc = r < N ? __half2float(v.scales[(size_t)r * v.groups + gi]) : 0.f;
                    ws[a][h] = sc;
                    wm[a][h] = (r < N && !v.sym) ? __half2float(v.mins[(size_t)r * v.groups + gi]) + 8.f * sc : 0.f;
                }
            // int8 layout word w = columns 4w .. 4w+3 of the 32-block -> packed word kb*4 + w/2, half w & 1
            const int w = kb * 8 + tid;
            uint32_t af[2][4];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const int rl = warp * 32 + a * 16 + g;
                const int pw0 = kb * 4 + (tid >> 1), pw1 = kb * 4 + ((tid + 4) >> 1), sh0 = (tid & 1) * 16,
                          sh1 = ((tid + 4) & 1) * 16;
                af[a][0] = q4_unpack4(sw[rl * Q4TC_LDS + pw0] >> sh0);
                af[a][1] = q4_unpack4(sw[(rl + 8) * Q4TC_LDS + pw0] >> sh0);
                af[a][2] = q4_unpack4(sw[rl * Q4TC_LDS + pw1] >> sh1);
                af[a][3] = q4_unpack4(sw[(rl + 8) * Q4TC_LDS + pw1] >> sh1);
            }
#pragma unroll
            for (int nt = 0; nt < QTC_BN / 8; ++nt) {
                const int tl = nt * 8 + g;
                const uint32_t b0 = sb[tl * QTC_LDS + w], b1 = sb[tl * QTC_LDS + w + 4];
                const int t0l = nt * 8 + tid * 2;
                const float s0 = sS[buf][t0l][kb], s1 = sS[buf][t0l + 1][kb];
                const float z0 = sZ[buf][t0l][kb], z1 = sZ[buf][t0l + 1][kb];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    int c[4] = {0, 0, 0, 0};
                    qtc_mma(c, af[a][0], af[a][1], af[a][2], af[a][3], b0, b1);
                    acc[a][nt][0] += ws[a][0] * s0 * (float)c[0] + wm[a][0] * z0;
                    acc[a][nt][1] += ws[a][0] * s1 * (float)c[1] + wm[a][0] * z1;
                    acc[a][nt][2] += ws[a][1] * s0 * (float)c[2] + wm[a][1] * z0;
                    acc[a][nt][3] += ws[a][1] * s1 * (float)c[3] + wm[a][1] * z1;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int nt = 0; nt < QTC_BN / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = rows[a][e >> 1], tk = t0 + nt * 8 + tid * 2 + (e & 1);
                if (i < N && tk < M) y[(size_t)tk * N + i] = acc[a][nt][e];
            }
}
}  // namespace

extern "C" {
// S3.4 (optional symbol): tensor-core int4 GEMM for batched decode: x [m, k] f32, scratch >= m (k + k/4) bytes, int4
// RTN payload [n, k] (groups multiple of 32), y [m, n]. sm_80+, k % 64 == 0. Not for the verify step.
atse_cuda_status atse_cuda_q8_i4_gemm_tc(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload, uint64_t y,
                                        int32_t n, int32_t k, int32_t group, int32_t symmetric, int32_t m) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_q(n, k, group, 4);
    if (s != ATSE_CUDA_OK) return s;
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, ctx->device);
    if (m < 1 || m > 65535 * QTC_BN || k % QTC_KS || (group ? group : k) % 32 || ((payload | scratch) & 15) != 0 ||
        major < 8) {
        set_error("q8_i4_gemm_tc: m >= 1, k % 64 == 0, group % 32 == 0, 16-byte aligned, sm_80+");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    QView v = make_view(payload, n, k, group, 4, symmetric);
    int8_t* xq = dptr<int8_t>(scratch);
    float* sx = reinterpret_cast<float*>(xq + (size_t)m * k);
    float* xs = sx + (size_t)m * (k / 32);
    k_q8_plain_xq_sum_mt<<<dim3((unsigned)((k + 255) / 256), (unsigned)m), 256, 0, ctx->stream>>>(dptr<float>(x), xq, sx,
                                                                                                xs, k);
    int gshift = -1;
    const int gb = v.group / 32;
    if ((gb & (gb - 1)) == 0)
        for (gshift = 0; (1 << gshift) < gb; ++gshift) {}
    k_q8_i4_gemm_tc<<<dim3((unsigned)((n + QTC_BM - 1) / QTC_BM), (unsigned)((m + QTC_BN - 1) / QTC_BN)), 128, 0,
                      ctx->stream>>>(v, xq, sx, xs, dptr<float>(y), m, gshift);
    return launch_status("q8_i4_gemm_tc");
}

// M1 (optional symbol, 2026-12-12): rows the multi-token q8 GEMVs (nra_q8_gemv_mt, q8_i8_gemv_mt) take per launch.
int32_t atse_cuda_q8_mt_max_rows(void) { return 32; }

atse_cuda_status atse_cuda_q8_i8_gemv(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload, uint64_t y,
                                     int32_t n, int32_t k, int32_t group) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_q(n, k, group, 8);
    if (s != ATSE_CUDA_OK) return s;
    if (atse_cuda_q8_i8_supported(k, group, 8, 1) != ATSE_CUDA_OK || ((payload | scratch) & 15) != 0) {
        set_error("q8_i8_gemv: k % 32 == 0, group % 32 == 0, 16-byte aligned payload and scratch required");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    QView v = make_view(payload, n, k, group, 8, 1);
    int8_t* xq = dptr<int8_t>(scratch);
    float* sx = reinterpret_cast<float*>(xq + k);
    const int res = q8_res_on();   // residual activations: scratch >= 2k + k/4 bytes (the caller's responsibility)
    if (res) k_q8_plain_xq_res<<<(k + 255) / 256, 256, 0, ctx->stream>>>(dptr<float>(x), xq, k);
    else k_q8_plain_xq<<<(k + 255) / 256, 256, 0, ctx->stream>>>(dptr<float>(x), xq, sx, k);
    const int8_t* xq2 = res ? xq + k + k / 8 : nullptr;
    const float* sx2 = res ? reinterpret_cast<const float*>(xq2 + k) : nullptr;
    int gshift = -1;
    const int gb = v.group / 32;
    if ((gb & (gb - 1)) == 0)
        for (gshift = 0; (1 << gshift) < gb; ++gshift) {}
    k_q8_i8_gemv<<<(unsigned)((n + 3) / 4), 128, 0, ctx->stream>>>(v, xq, sx, dptr<float>(y), gshift, xq2, sx2);
    return launch_status("q8_i8_gemv");
}

}  // extern "C"

// ---------------------------------------------------------------------------
// Vector-codebook (VQ) weights, FORMAT_SPEC §4.5.3:
//   idx: S stages x [rows, cols/dim] (u8 if index_bits <= 8 else u16), scales f16 [rows, cols/group],
//   codebooks: S x f16 [2^index_bits, dim];
//   w[r, v*dim + j] = (sum_s cb_s[idx_s[r, v]][j]) * scale[r, (v*dim)/group]   (stages summed in order, f32)
namespace {

struct VqView {
    const uint8_t* idx;
    const __half* scales;
    const __half* cb;
    int rows, cols, dim, group, wide, stages, ksize;
    uint64_t stage_vecs;  // rows * cols / dim
};

VqView make_vq(uint64_t payload, int rows, int cols, int dim, int index_bits, int group, int stages) {
    VqView v{};
    v.rows = rows; v.cols = cols; v.dim = dim; v.group = group; v.wide = index_bits > 8;
    v.stages = stages; v.ksize = 1 << index_bits;
    v.stage_vecs = (uint64_t)rows * (cols / dim);
    uint64_t idx_bytes = (uint64_t)stages * v.stage_vecs * (v.wide ? 2 : 1);
    v.idx = dptr<uint8_t>(payload);
    v.scales = reinterpret_cast<const __half*>(v.idx + idx_bytes);
    v.cb = v.scales + (uint64_t)rows * (cols / group);
    return v;
}

// Generic (any dim / index width / stages); used when the fast path does not apply.
__global__ void k_vq_dequant(VqView v, __nv_bfloat16* out, int row0, int nrows) {
    uint64_t base = (uint64_t)row0 * v.cols;
    uint64_t n = (uint64_t)nrows * v.cols;
    for (uint64_t j = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; j < n; j += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t i = base + j;
        uint64_t r = i / v.cols;
        int c = (int)(i % v.cols);
        uint64_t vi = r * (v.cols / v.dim) + c / v.dim;
        float acc = 0.f;
        for (int st = 0; st < v.stages; ++st) {
            uint64_t k = st * v.stage_vecs + vi;
            int code = v.wide ? reinterpret_cast<const uint16_t*>(v.idx)[k] : v.idx[k];
            acc += __half2float(v.cb[((uint64_t)st * v.ksize + code) * v.dim + c % v.dim]);
        }
        float s = __half2float(v.scales[r * (v.cols / v.group) + c / v.group]);
        out[j] = __float2bfloat16(acc * s);
    }
}

// Codebooks of all stages -> shared memory as f32 [S][256][DIM].
template <int DIM, int S>
__device__ __forceinline__ void load_cb(const VqView& v, float* scb) {
    for (int i = threadIdx.x; i < S * 256 * DIM; i += blockDim.x) scb[i] = __half2float(v.cb[i]);
    __syncthreads();
}

// c = sum_s cb_s[code_s] for vector e (0..3) of a 4-vector index word.
template <int DIM, int S>
__device__ __forceinline__ void decode_vec(const float* scb, const uint32_t (&codes)[S], int e, float (&c)[DIM]) {
#pragma unroll
    for (int st = 0; st < S; ++st) {
        const float4* src = reinterpret_cast<const float4*>(scb + (st * 256 + ((codes[st] >> (8 * e)) & 0xFF)) * DIM);
#pragma unroll
        for (int q = 0; q < DIM / 4; ++q) {
            float4 f = src[q];
            if (st == 0) { c[4 * q] = f.x; c[4 * q + 1] = f.y; c[4 * q + 2] = f.z; c[4 * q + 3] = f.w; }
            else { c[4 * q] += f.x; c[4 * q + 1] += f.y; c[4 * q + 2] += f.z; c[4 * q + 3] += f.w; }
        }
    }
}

// Fast dequant for 8-bit indices, DIM in {4, 8}: one 32-bit word (4 vectors =
// 4*DIM weights) of every stage per thread, vectorized bf16 stores.
template <int DIM, int S>
__global__ void k_vq8_dequant(VqView v, __nv_bfloat16* out, int row0, int nrows) {
    extern __shared__ float scb[];
    load_cb<DIM, S>(v, scb);
    const int wpr = v.cols / (4 * DIM);
    const uint64_t words = (uint64_t)nrows * wpr;
    const uint64_t stage_words = v.stage_vecs / 4;
    const uint32_t* idx = reinterpret_cast<const uint32_t*>(v.idx);
    const int gpr = v.cols / v.group;
    for (uint64_t t = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; t < words; t += (uint64_t)gridDim.x * blockDim.x) {
        const int r = row0 + (int)(t / wpr);
        const int wc = (int)(t % wpr);
        const uint64_t wi = (uint64_t)r * wpr + wc;
        uint32_t codes[S];
#pragma unroll
        for (int st = 0; st < S; ++st) codes[st] = idx[st * stage_words + wi];
        const float s = __half2float(v.scales[(uint64_t)r * gpr + (wc * 4 * DIM) / v.group]);
        __align__(16) __nv_bfloat16 o[4 * DIM];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float c[DIM];
            decode_vec<DIM, S>(scb, codes, e, c);
#pragma unroll
            for (int j = 0; j < DIM; ++j) o[e * DIM + j] = __float2bfloat16(c[j] * s);
        }
        uint4* dst = reinterpret_cast<uint4*>(out) + t * (DIM / 2);
#pragma unroll
        for (int q = 0; q < DIM / 2; ++q) dst[q] = reinterpret_cast<const uint4*>(o)[q];
    }
}

// GEMV for 8-bit indices, DIM in {4, 8}, S stages: one warp per output row;
// each lane reads one index word per stage (4 vectors) per step.
template <int DIM, int S, int MT>
__global__ void k_vq8_gemv(VqView v, const float* __restrict__ x, float* __restrict__ y, int m_total) {
    extern __shared__ float scb[];
    load_cb<DIM, S>(v, scb);
    const int warps = blockDim.x / 32;
    const int n = blockIdx.x * warps + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (n >= v.rows) return;
    const int K = v.cols;
    const int wpr = K / (4 * DIM);
    const uint64_t stage_words = v.stage_vecs / 4;
    const uint32_t* idx = reinterpret_cast<const uint32_t*>(v.idx) + (uint64_t)n * wpr;
    const __half* srow = v.scales + (uint64_t)n * (K / v.group);
    for (int m0 = 0; m0 < m_total; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int j = 0; j < MT; ++j) acc[j] = 0.f;
        for (int w = lane; w < wpr; w += 32) {
            uint32_t codes[S];
#pragma unroll
            for (int st = 0; st < S; ++st) codes[st] = idx[st * stage_words + w];
            const int k0 = w * 4 * DIM;
            const float s = __half2float(srow[k0 / v.group]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float c[DIM];
                decode_vec<DIM, S>(scb, codes, e, c);
#pragma unroll
                for (int j = 0; j < MT; ++j) {
                    if (m0 + j < m_total) {
                        const float4* xr = reinterpret_cast<const float4*>(x + (uint64_t)(m0 + j) * K + k0 + e * DIM);
                        float d = 0.f;
#pragma unroll
                        for (int q = 0; q < DIM / 4; ++q) {
                            float4 xv = xr[q];
                            d += c[4 * q] * xv.x + c[4 * q + 1] * xv.y + c[4 * q + 2] * xv.z + c[4 * q + 3] * xv.w;
                        }
                        acc[j] += s * d;
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            float a = acc[j];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0 && m0 + j < m_total) y[(uint64_t)(m0 + j) * v.rows + n] = a;
        }
    }
}

atse_cuda_status check_vq(int rows, int cols, int dim, int index_bits, int group, int stages) {
    if (rows <= 0 || cols <= 0 || dim < 1 || dim > 16 || index_bits < 1 || index_bits > 16 || group <= 0 ||
        group % dim || cols % group || stages < 1 || stages > 4) {
        set_error("vq: bad shape / params");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    return ATSE_CUDA_OK;
}

bool vq_fast(int cols, int dim, int index_bits, int group, uint64_t payload) {
    return index_bits == 8 && (dim == 4 || dim == 8) && cols % (4 * dim) == 0 && group % (4 * dim) == 0 && payload % 4 == 0;
}

template <int DIM>
void launch_vq_dequant(const VqView& v, int S, unsigned grid, cudaStream_t st, __nv_bfloat16* out, int row0, int nrows) {
    size_t sh = (size_t)S * 256 * DIM * sizeof(float);
    switch (S) {
        case 1: k_vq8_dequant<DIM, 1><<<grid, 256, sh, st>>>(v, out, row0, nrows); break;
        case 2: k_vq8_dequant<DIM, 2><<<grid, 256, sh, st>>>(v, out, row0, nrows); break;
        case 3: k_vq8_dequant<DIM, 3><<<grid, 256, sh, st>>>(v, out, row0, nrows); break;
        default: k_vq8_dequant<DIM, 4><<<grid, 256, sh, st>>>(v, out, row0, nrows); break;
    }
}

template <int DIM, int MT>
void launch_vq_gemv(const VqView& v, int S, dim3 grid, int threads, cudaStream_t st, const float* x, float* y, int m) {
    size_t sh = (size_t)S * 256 * DIM * sizeof(float);
    switch (S) {
        case 1: k_vq8_gemv<DIM, 1, MT><<<grid, threads, sh, st>>>(v, x, y, m); break;
        case 2: k_vq8_gemv<DIM, 2, MT><<<grid, threads, sh, st>>>(v, x, y, m); break;
        case 3: k_vq8_gemv<DIM, 3, MT><<<grid, threads, sh, st>>>(v, x, y, m); break;
        default: k_vq8_gemv<DIM, 4, MT><<<grid, threads, sh, st>>>(v, x, y, m); break;
    }
}

}  // namespace

extern "C" {

atse_cuda_status atse_cuda_vq_dequant_bf16(atse_cuda_ctx* ctx, uint64_t payload, uint64_t out, int32_t rows,
                                           int32_t cols, int32_t dim, int32_t index_bits, int32_t group, int32_t stages,
                                           int32_t row0, int32_t nrows) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_vq(rows, cols, dim, index_bits, group, stages);
    if (s != ATSE_CUDA_OK) return s;
    if (row0 < 0 || nrows <= 0 || row0 + nrows > rows) { set_error("vq dequant: bad row range"); return ATSE_CUDA_ERR_INVALID_ARG; }
    VqView v = make_vq(payload, rows, cols, dim, index_bits, group, stages);
    if (vq_fast(cols, dim, index_bits, group, payload) && out % 16 == 0) {
        uint64_t words = (uint64_t)nrows * (cols / (4 * dim));
        unsigned grid = grid_for(words, 256);
        if (dim == 4) launch_vq_dequant<4>(v, stages, grid, ctx->stream, dptr<__nv_bfloat16>(out), row0, nrows);
        else launch_vq_dequant<8>(v, stages, grid, ctx->stream, dptr<__nv_bfloat16>(out), row0, nrows);
        return launch_status("vq_dequant_bf16");
    }
    uint64_t n = (uint64_t)nrows * cols;
    unsigned blocks = (unsigned)((n + 255) / 256 > 65535u * 16 ? 65535u * 16 : (n + 255) / 256);
    k_vq_dequant<<<blocks, 256, 0, ctx->stream>>>(v, dptr<__nv_bfloat16>(out), row0, nrows);
    return launch_status("vq_dequant_bf16");
}

atse_cuda_status atse_cuda_vq_gemv(atse_cuda_ctx* ctx, uint64_t x, uint64_t payload, uint64_t y, int32_t m, int32_t n,
                                   int32_t k, int32_t dim, int32_t index_bits, int32_t group, int32_t stages) {
    ATSE_ENTER(ctx);
    atse_cuda_status s = check_vq(n, k, dim, index_bits, group, stages);
    if (s != ATSE_CUDA_OK) return s;
    if (!vq_fast(k, dim, index_bits, group, payload) || m <= 0 || (x % 16)) {
        set_error("vq_gemv: fused kernel supports dim 4 / 8 with 8-bit indices, k and group multiples of 4*dim, 16-byte aligned x");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    VqView v = make_vq(payload, n, k, dim, index_bits, group, stages);
    const int warps = 4;
    dim3 grid((n + warps - 1) / warps);
    const float* xp = dptr<float>(x);
    float* yp = dptr<float>(y);
    if (dim == 4) {
        if (m == 1) launch_vq_gemv<4, 1>(v, stages, grid, warps * 32, ctx->stream, xp, yp, m);
        else launch_vq_gemv<4, 4>(v, stages, grid, warps * 32, ctx->stream, xp, yp, m);
    } else {
        if (m == 1) launch_vq_gemv<8, 1>(v, stages, grid, warps * 32, ctx->stream, xp, yp, m);
        else launch_vq_gemv<8, 4>(v, stages, grid, warps * 32, ctx->stream, xp, yp, m);
    }
    return launch_status("vq_gemv");
}

}  // extern "C"

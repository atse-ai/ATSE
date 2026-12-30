// 12-20: tensor-core prompt attention of the hybrid models (head_dim 256) over f16 K / V [kv_heads][mt][256]: the f16 cache, or the
// f16 copy of one layer of the 8-bit cache. Replaces the cuBLAS path of atse_cuda_attention (32 queries per call: Q K^T, softmax,
// P V and two transposes) for chunks of consecutive positions. One block = 128 rows = (128 / G) queries x the G query heads of one KV
// head, 8 warps of 16 rows. K / V tiles of 32 positions, double buffered: tile i + 1 is copied (cp.async) while tile i is computed.
// Precision as that path: Q f16 (times scale * log2 e), S f32, P f16, O f32. Lazy rescale as k_kvq_prefill (hybrid_long.cu).
// sm_80+ only (cp.async, 67.6 KB of shared memory): atse_cuda_hyb_attn_prefill_ok tells.
#include <cuda_fp16.h>

#include <cstdint>
#include <cstdlib>

#include "../src/context.hpp"

using atse::cuda::dptr;
using atse::cuda::launch_status;
using atse::cuda::set_error;

namespace {

constexpr int HD = 256, TK = 32, PAD = HD + 8, ROWS = 128, NT = 256;   // PAD in halves: 528 B rows, 16-byte aligned
constexpr size_t SMEM = (size_t)4 * TK * PAD * sizeof(__half);         // 2 stages of K and V
#define kNegInf __int_as_float(0xff800000)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// GeForce cards run the f16 accumulator at twice the rate of the f32 one: short sums there, the totals stay f32
__device__ __forceinline__ void mma16816h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void add_h(float* c, const uint32_t* h) {
    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(h)), y = __half22float2(*reinterpret_cast<const __half2*>(h + 1));
    c[0] += x.x; c[1] += x.y; c[2] += y.x; c[3] += y.y;
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const void* smem) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t* r, const void* smem) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void cp16(void* smem, const void* gmem) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(gmem));
}
#endif

// MASK (12-24, block-selecting attention): mask [tokens][mstride] bytes, bit b of byte i = the query attends to positions
// 32 i + 4 b .. + 3; tiles no query of the block (warp) needs are not copied (computed).
// ACC: 0 = f32 sums (12-20), 1 = P V of one tile in f16, 2 = also S, 32 channels at a time
template <int G, int ACC, bool MASK>
__global__ void __launch_bounds__(NT, 1) k_hyb_attn_prefill(const float* __restrict__ q, const __half* __restrict__ kc,
                                                            const __half* __restrict__ vc, const int* __restrict__ pos,
                                                            float* __restrict__ out, int tokens, int heads, int mt, float qscale,
                                                            const uint8_t* __restrict__ mask, int mstride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int QB = ROWS / G;
    extern __shared__ __align__(16) __half smem[];
    const int kvh = blockIdx.y, t0 = blockIdx.x * QB;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tq = lane & 3;
    // positions are consecutive (checked by the caller): -1 for rows past the chunk
    const int p00 = pos[t0];
    auto rpos = [&](int r) { const int qi = r / G; return t0 + qi < tokens ? p00 + qi : -1; };
    const int pmax = p00 + min(QB, tokens - t0) - 1;
    const int r0 = 16 * warp + gq, r1 = r0 + 8;
    const int qp0 = rpos(r0), qp1 = rpos(r1);
    int wmax = -1;
#pragma unroll
    for (int i = 0; i < 16; ++i) wmax = max(wmax, rpos(16 * warp + i));
    const int qi0 = r0 / G, qi1 = r1 / G;
    const bool ok0 = qp0 >= 0, ok1 = qp1 >= 0;
    uint32_t qa[16][4];   // A fragments: a0 (r0, c), a1 (r1, c), a2 (r0, c + 8), a3 (r1, c + 8)
    {
        const float* q0 = q + ((size_t)(t0 + qi0) * heads + kvh * G + r0 % G) * HD;
        const float* q1 = q + ((size_t)(t0 + qi1) * heads + kvh * G + r1 % G) * HD;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
#pragma unroll
            for (int part = 0; part < 4; ++part) {
                const int c = 16 * kk + 2 * tq + ((part & 2) ? 8 : 0);
                const float2 x = ((part & 1) ? ok1 : ok0) ? *reinterpret_cast<const float2*>(((part & 1) ? q1 : q0) + c)
                                                          : make_float2(0.f, 0.f);
                const __half2 h2 = __floats2half2_rn(x.x * qscale, x.y * qscale);
                qa[kk][part] = *reinterpret_cast<const uint32_t*>(&h2);
            }
        }
    }
    float o[32][4];
#pragma unroll
    for (int j = 0; j < 32; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = kNegInf, m1 = kNegInf, l0 = 0.f, l1 = 0.f;
    const __half* kh = kc + (size_t)kvh * mt * HD;
    const __half* vh = vc + (size_t)kvh * mt * HD;
    // rows past pmax are zero (the cache there may hold anything; their probabilities are 0)
    auto load = [&](int u, int p) {
        __half* sK = smem + (size_t)u * 2 * TK * PAD;
        __half* sV = sK + TK * PAD;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = threadIdx.x + NT * i, r = e >> 5, c8 = e & 31;   // 16 bytes = 8 channels of one row
            void* dk = sK + r * PAD + 8 * c8;
            void* dv = sV + r * PAD + 8 * c8;
            if (p + r <= pmax) {
                cp16(dk, kh + (size_t)(p + r) * HD + 8 * c8);
                cp16(dv, vh + (size_t)(p + r) * HD + 8 * c8);
            } else {
                *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
            }
        }
    };
    const uint8_t *mb0 = nullptr, *mb1 = nullptr;
    if (MASK) {
        mb0 = mask + (size_t)min(t0 + qi0, tokens - 1) * mstride;
        mb1 = mask + (size_t)min(t0 + qi1, tokens - 1) * mstride;
    }
    // tile p needed by a query of this block (block-uniform)
    auto needed = [&](int p) {
        if (!MASK) return true;
        const int n = min(QB, tokens - t0);
        const uint8_t* m = mask + (size_t)t0 * mstride + p / TK;
        uint32_t any = 0;
        for (int i = 0; i < n; ++i) any |= m[(size_t)i * mstride];
        return any != 0;
    };
    bool have = needed(0), next = false;
    if (have) load(0, 0);
    int u = 0;
    for (int p0 = 0; p0 <= pmax; p0 += TK, u ^= 1, have = next) {
        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();   // stage u is complete, and every thread is done with stage u ^ 1
        next = p0 + TK <= pmax && needed(p0 + TK);
        if (next) load(u ^ 1, p0 + TK);
        if (p0 > wmax || !have) continue;   // warp-uniform
        uint32_t k0 = 255, k1 = 255;
        if (MASK) {
            k0 = mb0[p0 / TK];
            k1 = mb1[p0 / TK];
            if (!__any_sync(0xffffffff, (k0 | k1) != 0)) continue;
        }
        const __half* sK = smem + (size_t)u * 2 * TK * PAD;
        const __half* sV = sK + TK * PAD;
        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        const int mtx = lane >> 3, row = lane & 7;
        uint32_t sh[4][2];
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (ACC == 2 && !(kk & 1))
#pragma unroll
                for (int j = 0; j < 4; ++j) sh[j][0] = sh[j][1] = 0;
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {   // B fragments of n-tiles 2 jp, 2 jp + 1 by one ldmatrix.x4
                uint32_t b[4];
                ldmatrix_x4(b, sK + (16 * jp + 8 * (mtx >> 1) + row) * PAD + 16 * kk + 8 * (mtx & 1));
                if (ACC == 2) {
                    mma16816h(sh[2 * jp], qa[kk], b[0], b[1]);
                    mma16816h(sh[2 * jp + 1], qa[kk], b[2], b[3]);
                } else {
                    mma16816(s[2 * jp], qa[kk], b[0], b[1]);
                    mma16816(s[2 * jp + 1], qa[kk], b[2], b[3]);
                }
            }
            if (ACC == 2 && (kk & 1))
#pragma unroll
                for (int j = 0; j < 4; ++j) add_h(s[j], sh[j]);
        }
        float mx0 = kNegInf, mx1 = kNegInf;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pc = p0 + 8 * j + 2 * tq;
            if (pc > qp0) s[j][0] = kNegInf;
            if (pc + 1 > qp0) s[j][1] = kNegInf;
            if (pc > qp1) s[j][2] = kNegInf;
            if (pc + 1 > qp1) s[j][3] = kNegInf;
            if (MASK) {
                const int bit = 2 * j + (tq >> 1);
                if (!((k0 >> bit) & 1)) s[j][0] = s[j][1] = kNegInf;
                if (!((k1 >> bit) & 1)) s[j][2] = s[j][3] = kNegInf;
            }
            mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
            mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        // the reference max moves only when a tile's max exceeds it by more than 8: P = exp2(s - m) <= 256 (f16 range); by more than 3
        // with f16 sums: 32 positions x 8 x |V| stays in range up to |V| = 255
        constexpr float MOVE = ACC ? 3.f : 8.f;
        if (__any_sync(0xffffffff, mx0 > m0 + MOVE || mx1 > m1 + MOVE)) {
            const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
            const float c0 = mn0 == kNegInf ? 1.f : exp2f(m0 - mn0), c1 = mn1 == kNegInf ? 1.f : exp2f(m1 - mn1);
            m0 = mn0; m1 = mn1;
            l0 *= c0; l1 *= c1;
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
            const __half2 h01 = __floats2half2_rn(exp2f(s[j][0] - b0), exp2f(s[j][1] - b0));
            const __half2 h23 = __floats2half2_rn(exp2f(s[j][2] - b1), exp2f(s[j][3] - b1));
            const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
            l0 += f01.x + f01.y;
            l1 += f23.x + f23.y;
            pa[j >> 1][(j & 1) ? 2 : 0] = *reinterpret_cast<const uint32_t*>(&h01);
            pa[j >> 1][(j & 1) ? 3 : 1] = *reinterpret_cast<const uint32_t*>(&h23);
        }
        if (ACC) {
#pragma unroll
            for (int jj = 0; jj < 16; ++jj) {
                uint32_t h[2][2] = {{0, 0}, {0, 0}};
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    uint32_t b[4];
                    ldmatrix_x4_trans(b, sV + (16 * kk + row + 8 * (mtx & 1)) * PAD + 16 * jj + 8 * (mtx >> 1));
                    mma16816h(h[0], pa[kk], b[0], b[1]);
                    mma16816h(h[1], pa[kk], b[2], b[3]);
                }
                add_h(o[2 * jj], h[0]);
                add_h(o[2 * jj + 1], h[1]);
            }
            continue;
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
            for (int jj = 0; jj < 16; ++jj) {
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
#endif
}

// ATSE_HYB_ATTN_ACC=0 / 1 / 2
int acc_mode() {
    static const int m = [] { const char* e = std::getenv("ATSE_HYB_ATTN_ACC"); return e ? std::atoi(e) : 2; }();
    return m;
}

struct Mask {
    uint64_t p = 0;   // 0: every earlier position
    int stride = 0;
};

template <int G, int ACC, bool MASK>
atse_cuda_status launch_acc(atse_cuda_ctx* ctx, uint64_t q, uint64_t k, uint64_t v, uint64_t pos, uint64_t out, int tokens, int heads,
                            int kv_heads, int mt, Mask m) {
    if (cudaFuncSetAttribute(k_hyb_attn_prefill<G, ACC, MASK>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess)
        return launch_status("hyb_attn_prefill shared memory");
    const dim3 grid((unsigned)((tokens + ROWS / G - 1) / (ROWS / G)), (unsigned)kv_heads);
    k_hyb_attn_prefill<G, ACC, MASK><<<grid, NT, SMEM, ctx->stream>>>(dptr<float>(q), dptr<__half>(k), dptr<__half>(v), dptr<int>(pos),
                                                                     dptr<float>(out), tokens, heads, mt,
                                                                     1.4426950408889634f / sqrtf((float)HD),
                                                                     MASK ? dptr<uint8_t>(m.p) : nullptr, m.stride);
    return launch_status("hyb_attn_prefill");
}

template <int G>
atse_cuda_status launch(atse_cuda_ctx* ctx, uint64_t q, uint64_t k, uint64_t v, uint64_t pos, uint64_t out, int tokens, int heads,
                        int kv_heads, int mt, Mask m = {}) {
    if (m.p) return launch_acc<G, 2, true>(ctx, q, k, v, pos, out, tokens, heads, kv_heads, mt, m);
    switch (acc_mode()) {
        case 0: return launch_acc<G, 0, false>(ctx, q, k, v, pos, out, tokens, heads, kv_heads, mt, m);
        case 1: return launch_acc<G, 1, false>(ctx, q, k, v, pos, out, tokens, heads, kv_heads, mt, m);
        default: return launch_acc<G, 2, false>(ctx, q, k, v, pos, out, tokens, heads, kv_heads, mt, m);
    }
}

}  // namespace

extern "C" {

// 1: this device runs atse_cuda_hyb_attn_prefill for that GQA ratio.
int32_t atse_cuda_hyb_attn_prefill_ok(atse_cuda_ctx* ctx, int32_t heads, int32_t kv_heads) {
    if (!ctx || kv_heads <= 0 || heads % kv_heads) return 0;
    const int g = heads / kv_heads;
    int cc = 0, optin = 0;
    if (cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, ctx->device) != cudaSuccess ||
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, ctx->device) != cudaSuccess) return 0;
    return cc >= 8 && (size_t)optin >= SMEM && (g == 1 || g == 2 || g == 4 || g == 8);
}

// Causal attention of `tokens` queries at consecutive positions (already stored): q / out f32 [tokens][heads][256], no scratch.
atse_cuda_status atse_cuda_hyb_attn_prefill(atse_cuda_ctx* ctx, uint64_t q, uint64_t k, uint64_t v, uint64_t positions, uint64_t out,
                                            int32_t tokens, int32_t heads, int32_t kv_heads, int32_t max_tokens) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || max_tokens <= 0 || ((q | out | k | v) & 15) || !atse_cuda_hyb_attn_prefill_ok(ctx, heads, kv_heads)) {
        set_error("hyb_attn_prefill: bad arguments, or a device without it");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    switch (heads / kv_heads) {
        case 1: return launch<1>(ctx, q, k, v, positions, out, tokens, heads, kv_heads, max_tokens);
        case 2: return launch<2>(ctx, q, k, v, positions, out, tokens, heads, kv_heads, max_tokens);
        case 4: return launch<4>(ctx, q, k, v, positions, out, tokens, heads, kv_heads, max_tokens);
        default: return launch<8>(ctx, q, k, v, positions, out, tokens, heads, kv_heads, max_tokens);
    }
}

// The same where each query attends only to the positions of its mask row (see k_hyb_attn_prefill).
atse_cuda_status atse_cuda_hyb_attn_prefill_mask(atse_cuda_ctx* ctx, uint64_t q, uint64_t k, uint64_t v, uint64_t positions,
                                                 uint64_t out, uint64_t mask, int32_t mask_stride, int32_t tokens, int32_t heads,
                                                 int32_t kv_heads, int32_t max_tokens) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || max_tokens <= 0 || !mask || mask_stride <= 0 || ((q | out | k | v) & 15)
        || !atse_cuda_hyb_attn_prefill_ok(ctx, heads, kv_heads)) {
        set_error("hyb_attn_prefill_mask: bad arguments, or a device without it");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const Mask m{mask, mask_stride};
    switch (heads / kv_heads) {
        case 1: return launch<1>(ctx, q, k, v, positions, out, tokens, heads, kv_heads, max_tokens, m);
        case 2: return launch<2>(ctx, q, k, v, positions, out, tokens, heads, kv_heads, max_tokens, m);
        case 4: return launch<4>(ctx, q, k, v, positions, out, tokens, heads, kv_heads, max_tokens, m);
        default: return launch<8>(ctx, q, k, v, positions, out, tokens, heads, kv_heads, max_tokens, m);
    }
}

}  // extern "C"

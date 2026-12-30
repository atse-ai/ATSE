// Tensor-core flash prefill attention (2026-11-29, step 5 / rule C.7; optional symbol atse_cuda_attention_flash_tc;
// engine switch ATSE_PREFILL_ATTN=tc). Own translation unit, so ops.cu compiles unchanged.
//
// Same contract as k_attn_flash<false> (ops.cu): f32 q [tokens, heads, 128], f16 caches [kv_heads, max_tokens, 128],
// causal by pos[t] (query t sees positions 0 .. pos[t]), f32 out [tokens, heads, 128]. One block = 64 queries x one
// query head, 4 warps x 16 query rows; K / V tiles of 64 positions in shared memory (rows padded to 136 halves:
// conflict-free fragment reads and ldmatrix); online softmax in the base-2 domain.
// Precision (fixed before any C.7 measurement, 2026-11-29): S = Q K^T with mma f16 x f16 -> f32, where Q (f32, times
// scale * log2 e) is split into f16 hi + lo parts (S = Qhi K + Qlo K: scores to ~f32 precision; K is f16 already);
// P = exp2(S - m) rounded to f16 for P V (mma f16 -> f32; V is f16 already); f32 accumulation and normalization.
// sm_80+: mma.m16n8k16; sm_75: two mma.m16n8k8 per k16 step (for the kernel tests on GPU 1).
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>

#include "../src/context.hpp"
#include "kvc8_layout.cuh"

using atse::cuda::dptr;
using atse::cuda::launch_status;
using atse::cuda::set_error;

namespace {

constexpr int TQ = 64, TK = 64;
#define kNegInf __int_as_float(0xff800000)

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

// D += A (16x16, row) x B (16x8, col); f16 inputs, f32 accumulators.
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

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t* r, const void* smem) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

// KC8 (2026-11-30): kc / vc are the kvc8 buffers (kvc8_layout.cuh). The tile loader dequantizes K (codes x the lo / s
// of the channel's 128-position group; the open group from the f16 ring) and V (codes x the row's lo / s) to f16 with
// the dequant kernel's formula, so the result is bit-identical to kvc8_dequant + the f16 kernel. Groups closed by the
// time of this launch: positions below (pos[tokens - 1] + 1) / 128 * 128 (consecutive positions, as the engine's).
// HD (12-24): head width, a multiple of 16 (128; 80 for the picture network, whose heads of 72 are padded with zeros).
template <bool KC8, bool QSPLIT = true, int HD = 128>
__global__ void __launch_bounds__(128) k_attn_flash_tc(const float* __restrict__ q, const void* __restrict__ kbuf,
                                                      const void* __restrict__ vbuf, const int* __restrict__ pos,
                                                      float* __restrict__ out, int tokens, int heads, int kv_heads,
                                                      int max_tokens, float qscale) {
    const __half* kc = reinterpret_cast<const __half*>(kbuf);
    const __half* vc = reinterpret_cast<const __half*>(vbuf);
    constexpr int PAD = HD + 8;   // in halves (HD 128: 272 bytes = 68 words per row)
    __shared__ __align__(16) __half sK[TK * PAD];
    __shared__ __align__(16) __half sV[TK * PAD];
    __shared__ int sPos[TQ];
    const int h = blockIdx.y, kvh = h / (heads / kv_heads);
    const int t0 = blockIdx.x * TQ;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
    if (threadIdx.x < TQ) sPos[threadIdx.x] = t0 + (int)threadIdx.x < tokens ? pos[t0 + threadIdx.x] : -1;
    __syncthreads();
    int pmax = -1;
    for (int i = 0; i < TQ; ++i) pmax = max(pmax, sPos[i]);
    const int r0 = 16 * warp + g, r1 = r0 + 8;   // this thread's two query rows within the block
    const int qp0 = sPos[r0], qp1 = sPos[r1];
    int wmax = -1;
    for (int i = 0; i < 16; ++i) wmax = max(wmax, sPos[16 * warp + i]);
    // Q fragments (A, row-major 16 x 128 per warp): 8 k16 steps x 4 registers, hi and lo parts
    uint32_t qh[HD / 16][4], ql[HD / 16][4];
    {
        const float* q0 = q + ((size_t)(t0 + r0) * heads + h) * HD;
        const float* q1 = q + ((size_t)(t0 + r1) * heads + h) * HD;
        const bool ok0 = t0 + r0 < tokens, ok1 = t0 + r1 < tokens;
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) {
#pragma unroll
            for (int part = 0; part < 4; ++part) {   // a0: (r0, c), a1: (r1, c), a2: (r0, c + 8), a3: (r1, c + 8)
                const int c = 16 * kk + 2 * tq + ((part & 2) ? 8 : 0);
                const bool ok = (part & 1) ? ok1 : ok0;
                const float* src = (part & 1) ? q1 : q0;
                float2 x = ok ? *reinterpret_cast<const float2*>(src + c) : make_float2(0.f, 0.f);
                x.x *= qscale;
                x.y *= qscale;
                const __half2 hi = __floats2half2_rn(x.x, x.y);
                const float2 hf = __half22float2(hi);
                qh[kk][part] = *reinterpret_cast<const uint32_t*>(&hi);
                if constexpr (QSPLIT) ql[kk][part] = pack_h2(x.x - hf.x, x.y - hf.y);
            }
        }
    }
    float o[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = kNegInf, m1 = kNegInf, l0 = 0.f, l1 = 0.f;   // running max / partial sums of rows r0, r1
    const size_t head_off = (size_t)kvh * max_tokens * HD;
    int closed = 0;
    if constexpr (KC8) closed = (pos[tokens - 1] + 1) / kvc8::GT * kvc8::GT;
    for (int p0 = 0; p0 <= pmax; p0 += TK) {
        __syncthreads();   // previous tile consumed
        for (int e = threadIdx.x; e < TK * (HD / 8); e += 128) {   // 16-byte copies
            const int r = e / (HD / 8), c8 = e % (HD / 8), pp = p0 + r;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
            if (pp <= pmax) {
                if constexpr (KC8) {
                    const kvc8::KLayout L = kvc8::k_layout(const_cast<void*>(kbuf), kv_heads, max_tokens);
                    __half kh[8], vh[8];
                    if (pp < closed) {
                        const uint64_t gi = ((uint64_t)kvh * kvc8::groups_of(max_tokens) + pp / kvc8::GT) * HD + 8 * c8;
                        const uint2 cw = *reinterpret_cast<const uint2*>(L.codes + head_off + (size_t)pp * HD + 8 * c8);
                        const uint32_t w[2] = {cw.x, cw.y};
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            kh[i] = __float2half(L.lo[gi + i] + (float)((w[i >> 2] >> (8 * (i & 3))) & 0xffu) * L.s[gi + i]);
                        kv = *reinterpret_cast<const uint4*>(kh);
                    } else {
                        kv = reinterpret_cast<const uint4*>(L.ring + ((size_t)kvh * kvc8::GT + pp % kvc8::GT) * HD)[c8];
                    }
                    const uint8_t* vcodes = reinterpret_cast<const uint8_t*>(vbuf);
                    const float* vlo = kvc8::v_lo(vbuf, kv_heads, max_tokens);
                    const float* vs = vlo + (uint64_t)kv_heads * max_tokens;
                    const uint64_t row = (uint64_t)kvh * max_tokens + pp;
                    const float lo = vlo[row], sc = vs[row];
                    const uint2 cv = *reinterpret_cast<const uint2*>(vcodes + row * HD + 8 * c8);
                    const uint32_t wv[2] = {cv.x, cv.y};
#pragma unroll
                    for (int i = 0; i < 8; ++i) vh[i] = __float2half(lo + (float)((wv[i >> 2] >> (8 * (i & 3))) & 0xffu) * sc);
                    vv = *reinterpret_cast<const uint4*>(vh);
                } else {
                    kv = reinterpret_cast<const uint4*>(kc + head_off + (size_t)pp * HD)[c8];
                    vv = reinterpret_cast<const uint4*>(vc + head_off + (size_t)pp * HD)[c8];
                }
            }
            reinterpret_cast<uint4*>(sK + r * PAD)[c8] = kv;
            reinterpret_cast<uint4*>(sV + r * PAD)[c8] = vv;
        }
        __syncthreads();
        if (p0 > wmax) continue;   // warp-uniform: every row of this warp is past the tile (or empty)
        // S = Q K^T: 8 n-tiles of 8 positions
        float s[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
            const uint32_t* kr = reinterpret_cast<const uint32_t*>(sK + (8 * j + g) * PAD);
#pragma unroll
            for (int kk = 0; kk < HD / 16; ++kk) {
                const uint32_t b0 = kr[8 * kk + tq], b1 = kr[8 * kk + 4 + tq];
                mma16816(s[j], qh[kk], b0, b1);
                if constexpr (QSPLIT) mma16816(s[j], ql[kk], b0, b1);
            }
        }
        // causal mask and online softmax (rows r0: s[j][0..1], r1: s[j][2..3]; columns p0 + 8 j + 2 tq + {0, 1})
        float mx0 = kNegInf, mx1 = kNegInf;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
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
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        // rows with nothing visible yet keep m = -inf; their probabilities are 0
        const float c0 = mn0 == kNegInf ? 1.f : exp2f(m0 - mn0), c1 = mn1 == kNegInf ? 1.f : exp2f(m1 - mn1);
        const float b0 = mn0 == kNegInf ? 0.f : mn0, b1 = mn1 == kNegInf ? 0.f : mn1;
        m0 = mn0;
        m1 = mn1;
        l0 *= c0;
        l1 *= c1;
#pragma unroll
        for (int j = 0; j < HD / 8; ++j) {
            o[j][0] *= c0; o[j][1] *= c0;
            o[j][2] *= c1; o[j][3] *= c1;
        }
        uint32_t pa[4][4];   // P as A fragments: 4 k16 steps over the tile's 64 positions
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float e0 = exp2f(s[j][0] - b0), e1 = exp2f(s[j][1] - b0);
            const float e2 = exp2f(s[j][2] - b1), e3 = exp2f(s[j][3] - b1);
            // the sums use the f16-rounded probabilities, as P V does
            const __half2 h01 = __floats2half2_rn(e0, e1), h23 = __floats2half2_rn(e2, e3);
            const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
            l0 += f01.x + f01.y;
            l1 += f23.x + f23.y;
            pa[j >> 1][(j & 1) ? 2 : 0] = *reinterpret_cast<const uint32_t*>(&h01);
            pa[j >> 1][(j & 1) ? 3 : 1] = *reinterpret_cast<const uint32_t*>(&h23);
        }
        // O += P V: 16 n-tiles of 8 dims; B fragments by ldmatrix.trans (two n-tiles per x4)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int jj = 0; jj < HD / 16; ++jj) {
                const int mtx = lane >> 3, row = lane & 7;
                const __half* src = sV + (16 * kk + row + 8 * (mtx & 1)) * PAD + 16 * jj + 8 * (mtx >> 1);
                uint32_t b[4];
                ldmatrix_x4_trans(b, src);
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
    float* o0 = out + ((size_t)(t0 + r0) * heads + h) * HD;
    float* o1 = out + ((size_t)(t0 + r1) * heads + h) * HD;
#pragma unroll
    for (int j = 0; j < HD / 8; ++j) {
        const int c = 8 * j + 2 * tq;
        if (t0 + r0 < tokens) *reinterpret_cast<float2*>(o0 + c) = make_float2(o[j][0] * i0, o[j][1] * i0);
        if (t0 + r1 < tokens) *reinterpret_cast<float2*>(o1 + c) = make_float2(o[j][2] * i1, o[j][3] * i1);
    }
}

__global__ void k_vis_ends(int* p, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) p[i] = n - 1;
}

// Q hi / lo split (the precision fixed before C.7): ATSE_TC_QSPLIT=0 drops the lo part (one mma per step for Q K^T,
// Q rounded to f16; rule P.2's separate arm, 2026-11-30, opt-in). Read once.
bool tc_qsplit() {
    // 2026-11-29 (user decision): default off = Q in f16, one mma per Q K^T step (P.2 quality passed, -13% 32K
    // prefill); ATSE_TC_QSPLIT=1 restores the hi / lo split.
    static const bool v = [] { const char* s = getenv("ATSE_TC_QSPLIT"); return s && s[0] == '1'; }();
    return v;
}

}  // namespace

extern int atse_kvc8_vbits;   // kvc8.cu: V format of the kvc8 launches (4 or 8)

extern "C" {

// Attention of the picture network (12-24): every row sees all `tokens` rows. q, out f32 [tokens][heads][80], k, v f16
// [heads][tokens][80]; ends: int32 [tokens], filled here; hd: the real head width (the rest is padding).
atse_cuda_status atse_cuda_vis_attn(atse_cuda_ctx* ctx, uint64_t q, uint64_t k, uint64_t v, uint64_t ends, uint64_t out, int32_t tokens,
                                    int32_t heads, int32_t hd) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || heads <= 0 || hd <= 0 || hd > 80 || ((q | k | v | out) & 15)) {
        set_error("vis_attn: bad shape (heads of up to 80, 16-byte aligned buffers)");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_vis_ends<<<(unsigned)((tokens + 255) / 256), 256, 0, ctx->stream>>>(dptr<int>(ends), tokens);
    const dim3 grid((unsigned)((tokens + TQ - 1) / TQ), (unsigned)heads);
    k_attn_flash_tc<false, false, 80><<<grid, 128, 0, ctx->stream>>>(dptr<float>(q), dptr<void>(k), dptr<void>(v), dptr<int>(ends),
                                                                     dptr<float>(out), tokens, heads, heads, tokens,
                                                                     1.4426950408889634f / sqrtf((float)hd));
    return launch_status("vis_attn");
}

// See k_attn_flash_tc. head_dim 128, f16 caches, 16-byte aligned caches / q / out, tokens >= 1, positions < max_tokens.
atse_cuda_status atse_cuda_attention_flash_tc(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_cache, uint64_t v_cache,
                                              uint64_t positions, uint64_t out, int32_t tokens, int32_t heads,
                                              int32_t kv_heads, int32_t head_dim, int32_t max_tokens) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads || head_dim != 128 || max_tokens <= 0 ||
        ((q | k_cache | v_cache | out) & 15)) {
        set_error("attention_flash_tc: bad shape (head_dim 128, f16 cache, 16-byte aligned buffers)");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const dim3 grid((unsigned)((tokens + TQ - 1) / TQ), (unsigned)heads);
    if (tc_qsplit())
        k_attn_flash_tc<false><<<grid, 128, 0, ctx->stream>>>(dptr<float>(q), dptr<__half>(k_cache), dptr<__half>(v_cache),
                                                              dptr<int>(positions), dptr<float>(out), tokens, heads, kv_heads,
                                                              max_tokens, 1.4426950408889634f / sqrtf((float)head_dim));
    else
        k_attn_flash_tc<false, false><<<grid, 128, 0, ctx->stream>>>(dptr<float>(q), dptr<__half>(k_cache), dptr<__half>(v_cache),
                                                                     dptr<int>(positions), dptr<float>(out), tokens, heads, kv_heads,
                                                                     max_tokens, 1.4426950408889634f / sqrtf((float)head_dim));
    return launch_status("attention_flash_tc");
}

// 2026-11-30: as atse_cuda_attention_flash_tc, reading the kvc8 buffers (kvc8_layout.cuh) directly; positions
// consecutive (the engine's steps). Bit-identical to atse_cuda_kvc8_dequant + atse_cuda_attention_flash_tc.
atse_cuda_status atse_cuda_attention_flash_tc_kvc8(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_buf, uint64_t v_buf,
                                                   uint64_t positions, uint64_t out, int32_t tokens, int32_t heads,
                                                   int32_t kv_heads, int32_t head_dim, int32_t max_tokens) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads || head_dim != 128 || max_tokens <= 0 ||
        ((q | k_buf | v_buf | out) & 15)) {
        set_error("attention_flash_tc_kvc8: bad shape (head_dim 128, 16-byte aligned buffers)");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (atse_kvc8_vbits != 8) {   // 2026-11-30: the direct tile loader reads the 8-bit V layout only
        set_error("attention_flash_tc_kvc8: 4-bit V (atse_cuda_kvc8_v_bits(4)) is not supported here; use kvc8_dequant");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const dim3 grid((unsigned)((tokens + TQ - 1) / TQ), (unsigned)heads);
    if (tc_qsplit())
        k_attn_flash_tc<true><<<grid, 128, 0, ctx->stream>>>(dptr<float>(q), dptr<void>(k_buf), dptr<void>(v_buf),
                                                             dptr<int>(positions), dptr<float>(out), tokens, heads, kv_heads,
                                                             max_tokens, 1.4426950408889634f / sqrtf((float)head_dim));
    else
        k_attn_flash_tc<true, false><<<grid, 128, 0, ctx->stream>>>(dptr<float>(q), dptr<void>(k_buf), dptr<void>(v_buf),
                                                                    dptr<int>(positions), dptr<float>(out), tokens, heads, kv_heads,
                                                                    max_tokens, 1.4426950408889634f / sqrtf((float)head_dim));
    return launch_status("attention_flash_tc_kvc8");
}

}  // extern "C"

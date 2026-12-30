// Hybrid-model kernels (Gated DeltaNet linear attention + gated full attention), 2026-12-02.
// Reference math: transformers models/qwen3_5/modeling_qwen3_5.py (text model). The recurrent delta-rule kernel
// follows the thread layout of llama.cpp's gated_delta_net.cu (ggml-org/llama.cpp, MIT License, Copyright (c) 2023-2026
// The ggml authors): the state is stored transposed (one contiguous column of dk values per value channel), each warp
// owns 4 columns with 8 lanes per column, each lane keeps dk / 8 state values in registers, reductions are warp
// shuffles within the 8-lane segment.
//
// Layouts (f32 unless noted):
//   conv input / output  [tokens][C], C = 2 * key_dim + value_dim (q | k | v), key_dim = nk * 128
//   conv weight          [C][4];      conv state [3][C] (inputs of the 3 previous positions)
//   b, a                 [tokens][nv] each;   gb [tokens][2 * nv] (g | beta)
//   delta state          [nv][dv][128]   (transposed: column c of head h is contiguous)
//   delta output, z      [tokens][value_dim]
//   gated q projection   [tokens][heads][2 * d] (q | gate per head);   compact q [tokens][heads][d]
//   KV caches (half)     [kv_heads][max_tokens][d] (the engine's half cache layout)
#include <atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cfloat>

#include <cstdlib>

#include "../src/context.hpp"
#include "rope_rows.cuh"

using atse::cuda::dptr;
using atse::cuda::launch_status;
using atse::cuda::set_error;

namespace {

__device__ __forceinline__ float hyb_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// sum over the block (blockDim.x a multiple of 32, <= 1024)
__device__ float hyb_block_sum(float v) {
    __shared__ float s[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = hyb_warp_sum(v);
    if (lane == 0) s[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) / 32;
    v = (threadIdx.x < nw) ? s[threadIdx.x] : 0.f;
    if (wid == 0) v = hyb_warp_sum(v);
    if (threadIdx.x == 0) s[0] = v;
    __syncthreads();
    const float r = s[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float hyb_silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float hyb_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

// ---- full attention: per-head q / k RMSNorm (weights already 1 + w), partial rotate-half RoPE on the first `rot`
// dims, q written compact, k / v stored into the half caches. grid tokens * (heads + kv_heads), block d.
// KOUT (2026-12-05, the 8-bit cache): the roped k is written back into k (f32, in place) instead of the caches.
template <bool KOUT>
__global__ void k_hyb_qk_rope_kv(const float* qg, float* k, const float* v, const float* qn, const float* kn,
                                 float* qc, __half* kc, __half* vc, const int* pos, int heads, int kv_heads, int d,
                                 int rot, int max_tokens, float eps, float theta, const float* __restrict__ yarn_inv,
                                 float yarn_msc, RopeRows rr) {
    extern __shared__ float hv[];
    const int hh = blockIdx.x % (heads + kv_heads), t = blockIdx.x / (heads + kv_heads), i = threadIdx.x;
    const bool is_q = hh < heads;
    const int kh = hh - heads;
    const float* src = is_q ? qg + ((size_t)t * heads + hh) * 2 * d : k + ((size_t)t * kv_heads + kh) * d;
    const float x = src[i];
    const float ss = hyb_block_sum(x * x);
    const float inv = rsqrtf(ss / d + eps);
    hv[i] = x * inv * (is_q ? qn[i] : kn[i]);
    __syncthreads();
    float out = hv[i];
    const int half = rot / 2;
    if (i < rot) {
        const int pi = i < half ? i : i - half;
        // 2026-12-09: YaRN (atse_cuda_set_rope_freqs table of rot / 2 inverse frequencies and its cos / sin factor);
        // without a table the unscaled arithmetic is unchanged
        const float inv_freq = yarn_inv ? yarn_inv[pi] : 1.0f / powf(theta, (2.0f * pi) / rot);
        const float ang = (float)rope_at(rr, pos, t, pi) * inv_freq;
        const float c = yarn_inv ? cosf(ang) * yarn_msc : cosf(ang), s = yarn_inv ? sinf(ang) * yarn_msc : sinf(ang);
        out = i < half ? hv[i] * c - hv[i + half] * s : hv[i] * c + hv[i - half] * s;
    }
    if (is_q) {
        qc[((size_t)t * heads + hh) * d + i] = out;
    } else if constexpr (KOUT) {
        k[((size_t)t * kv_heads + kh) * d + i] = out;
    } else {
        const size_t dst = ((size_t)kh * max_tokens + pos[t]) * d + i;
        kc[dst] = __float2half(out);
        vc[dst] = __float2half(v[((size_t)t * kv_heads + kh) * d + i]);
    }
}

// Multi-user decode (A3, 2026-12-12): as k_hyb_qk_rope_kv<false> with row t = user t, whose caches are at kct[t] /
// vct[t]. grid users * (heads + kv_heads), block d.
__global__ void k_hyb_qk_rope_kv_batch(const float* qg, const float* k, const float* v, const float* qn, const float* kn,
                                       float* qc, const unsigned long long* kct, const unsigned long long* vct,
                                       const int* pos, const int* __restrict__ caps, int heads, int kv_heads, int d,
                                       int rot, int max_tokens, float eps, float theta, const float* __restrict__ yarn_inv,
                                       float yarn_msc, RopeRows rr) {
    extern __shared__ float hv[];
    const int hh = blockIdx.x % (heads + kv_heads), t = blockIdx.x / (heads + kv_heads), i = threadIdx.x;
    const bool is_q = hh < heads;
    const int kh = hh - heads;
    const float* src = is_q ? qg + ((size_t)t * heads + hh) * 2 * d : k + ((size_t)t * kv_heads + kh) * d;
    const float x = src[i];
    const float ss = hyb_block_sum(x * x);
    const float inv = rsqrtf(ss / d + eps);
    hv[i] = x * inv * (is_q ? qn[i] : kn[i]);
    __syncthreads();
    float out = hv[i];
    const int half = rot / 2;
    if (i < rot) {
        const int pi = i < half ? i : i - half;
        const float inv_freq = yarn_inv ? yarn_inv[pi] : 1.0f / powf(theta, (2.0f * pi) / rot);
        const float ang = (float)rope_at(rr, pos, t, pi) * inv_freq;
        const float c = yarn_inv ? cosf(ang) * yarn_msc : cosf(ang), s = yarn_inv ? sinf(ang) * yarn_msc : sinf(ang);
        out = i < half ? hv[i] * c - hv[i + half] * s : hv[i] * c + hv[i - half] * s;
    }
    if (is_q) {
        qc[((size_t)t * heads + hh) * d + i] = out;
    } else {
        __half* kc = reinterpret_cast<__half*>(kct[t]);
        __half* vc = reinterpret_cast<__half*>(vct[t]);
        const size_t dst = ((size_t)kh * (caps ? caps[t] : max_tokens) + pos[t]) * d + i;
        kc[dst] = __float2half(out);
        vc[dst] = __float2half(v[((size_t)t * kv_heads + kh) * d + i]);
    }
}

// attn[t, h * d + i] *= sigmoid(gate), gate = qg[t][h][d + i]. grid tokens * heads, block d.
__global__ void k_hyb_attn_gate(float* attn, const float* qg, int heads, int d) {
    const int h = blockIdx.x % heads, t = blockIdx.x / heads, i = threadIdx.x;
    const float g = qg[((size_t)t * heads + h) * 2 * d + d + i];
    float* o = attn + ((size_t)t * heads + h) * d + i;
    *o = *o * hyb_sigmoid(g);
}

// ---- linear attention
// causal depthwise conv (kernel 4) + SiLU over the chunk, continuing from / advancing the 3-input state.
// one thread per channel.
// snap (S2, optional): the state after token t (t < tokens - 1) at snap + t * 3C, for a verify step's rollback.
__global__ void k_hyb_conv_silu(const float* x, const float* w, float* st, float* out, int tokens, int C,
                                float* snap = nullptr) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float p0 = st[c], p1 = st[C + c], p2 = st[2 * C + c];  // inputs at t-3, t-2, t-1
    for (int t = 0; t < tokens; ++t) {
        const float xt = x[(size_t)t * C + c];
        const float s = w0 * p0 + w1 * p1 + w2 * p2 + w3 * xt;
        out[(size_t)t * C + c] = hyb_silu(s);
        p0 = p1;
        p1 = p2;
        p2 = xt;
        if (snap && t + 1 < tokens) {
            float* sn = snap + (size_t)t * 3 * C;
            sn[c] = p0;
            sn[C + c] = p1;
            sn[2 * C + c] = p2;
        }
    }
    st[c] = p0;
    st[C + c] = p1;
    st[2 * C + c] = p2;
}

// L2-normalize q and k heads (dk = 128) in place; q also divided by sqrt(dk). grid tokens * 2nk, block 128.
__global__ void k_hyb_l2norm_qk(float* x, int nk, int C) {
    const int hh = blockIdx.x % (2 * nk), t = blockIdx.x / (2 * nk), i = threadIdx.x;
    float* row = x + (size_t)t * C + hh * 128;
    const float v = row[i];
    const float inv = rsqrtf(hyb_block_sum(v * v) + 1e-6f);
    float y = v * inv;
    if (hh < nk) y = y / sqrtf(128.f);
    row[i] = y;
}

// g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b). one thread per (token, value head).
__global__ void k_hyb_gbeta(const float* bb, const float* aa, const float* alog, const float* dtb, float* gb, int tokens,
                            int nv) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tokens * nv) return;
    const int t = idx / nv, h = idx % nv;
    const float b = bb[idx];
    const float a = aa[idx] + dtb[h];
    const float sp = a > 20.f ? a : log1pf(expf(a));
    gb[(size_t)t * 2 * nv + h] = -expf(alog[h]) * sp;
    gb[(size_t)t * 2 * nv + nv + h] = hyb_sigmoid(b);
}

// gated delta rule, recurrent over the chunk: per value head, S <- exp(g) S; delta = (v - S^T k) beta;
// S <- S + k delta^T; out = S^T q. block = 4 warps x 4 columns = 16 columns of one head; grid (nv, dv / 16).
constexpr int HYB_DK = 128;
// M1 (2026-12-12): element type of the recurrent state in memory (ATSE_HYB_STATE16: 0 = f32, unset / b = bf16,
// h = fp16). The arithmetic stays f32; only the stored state is rounded, once per kernel call.
__device__ __forceinline__ float st_ld(const float* p) { return *p; }
__device__ __forceinline__ float st_ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float st_ld(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ void st_st(float* p, float v) { *p = v; }
__device__ __forceinline__ void st_st(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
__device__ __forceinline__ void st_st(__half* p, float v) { *p = __float2half_rn(v); }
// the value a store + load of the state gives (identity for f32)
__device__ __forceinline__ float st_rt(float v, const float*) { return v; }
__device__ __forceinline__ float st_rt(float v, const __nv_bfloat16*) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float st_rt(float v, const __half*) { return __half2float(__float2half_rn(v)); }
constexpr int HYB_LANES = 8;                      // lanes per column
constexpr int HYB_ROWS = HYB_DK / HYB_LANES;      // state values per lane
template <typename ST>
__device__ __forceinline__ void hyb_delta_rule_body(const float* x, const float* gb, ST* state, float* out,
                                                    int tokens, int nv, int ratio, int C, int key_dim, int voff,
                                                    int ostride, int dv, ST* snap = nullptr) {
    const int hv = blockIdx.x;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int col = blockIdx.y * 16 + warp * 4 + lane / HYB_LANES;
    const int li = lane % HYB_LANES;
    const int kh = hv / ratio;
    ST* sc = state + ((size_t)hv * dv + col) * HYB_DK;
    float s[HYB_ROWS];
#pragma unroll
    for (int r = 0; r < HYB_ROWS; ++r) s[r] = st_ld(sc + r * HYB_LANES + li);
    for (int t = 0; t < tokens; ++t) {
        const float* row = x + (size_t)t * C;
        const float* qr = row + kh * HYB_DK;
        const float* kr = row + key_dim + kh * HYB_DK;
        const float dec = expf(gb[(size_t)t * 2 * nv + hv]);
        const float beta = gb[(size_t)t * 2 * nv + nv + hv];
        const float vcol = row[voff + hv * dv + col];
        float kreg[HYB_ROWS];
        float kv = 0.f;
#pragma unroll
        for (int r = 0; r < HYB_ROWS; ++r) {
            kreg[r] = kr[r * HYB_LANES + li];
            s[r] *= dec;
            kv += s[r] * kreg[r];
        }
#pragma unroll
        for (int o = HYB_LANES / 2; o > 0; o >>= 1) kv += __shfl_xor_sync(0xffffffff, kv, o);
        const float delta = (vcol - kv) * beta;
        float op = 0.f;
#pragma unroll
        for (int r = 0; r < HYB_ROWS; ++r) {
            s[r] += kreg[r] * delta;
            op += s[r] * qr[r * HYB_LANES + li];
        }
#pragma unroll
        for (int o = HYB_LANES / 2; o > 0; o >>= 1) op += __shfl_xor_sync(0xffffffff, op, o);
        if (li == 0) out[(size_t)t * ostride + hv * dv + col] = op;
        // 16-bit state: round after every token as a store between single-token calls would, so a multi-token call
        // (the verify step of speculative decoding) gives the decode step's states and outputs exactly
        if (t + 1 < tokens) {
#pragma unroll
            for (int r = 0; r < HYB_ROWS; ++r) s[r] = st_rt(s[r], sc);
            if (snap) {   // S2: the state after token t for a verify step's rollback (same layout as the state)
                ST* sn = snap + (size_t)t * nv * dv * HYB_DK + (sc - state);
#pragma unroll
                for (int r = 0; r < HYB_ROWS; ++r) st_st(sn + r * HYB_LANES + li, s[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < HYB_ROWS; ++r) st_st(sc + r * HYB_LANES + li, s[r]);
}

template <typename ST>
__global__ void __launch_bounds__(128) k_hyb_delta_rule(const float* x, const float* gb, ST* state, float* out,
                                                        int tokens, int nv, int ratio, int C, int key_dim, int voff,
                                                        int ostride, int dv, ST* snap = nullptr) {
    hyb_delta_rule_body(x, gb, state, out, tokens, nv, ratio, C, key_dim, voff, ostride, dv, snap);
}

// Multi-user decode (A3, 2026-12-12): one token for each of gridDim.z users, user z's recurrent state at states[z];
// rows of x / gb / out are the users' rows. Same arithmetic per user as k_hyb_delta_rule with tokens = 1.
template <typename ST>
__global__ void __launch_bounds__(128) k_hyb_delta_rule_batch(const float* x, const float* gb,
                                                              const unsigned long long* states, float* out, int nv,
                                                              int ratio, int C, int key_dim, int voff, int ostride,
                                                              int dv) {
    const int r = blockIdx.z;
    hyb_delta_rule_body(x + (size_t)r * C, gb + (size_t)r * 2 * nv, reinterpret_cast<ST*>(states[r]),
                        out + (size_t)r * ostride, 1, nv, ratio, C, key_dim, voff, ostride, dv);
}

// Multi-user decode: causal conv + SiLU of one token for each of gridDim.y users, user y's conv state at states[y].
__global__ void k_hyb_conv_silu_batch(const float* x, const float* w, const unsigned long long* states, float* out,
                                      int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int r = blockIdx.y;
    float* st = reinterpret_cast<float*>(states[r]);
    const float xt = x[(size_t)r * C + c];
    const float s = w[c * 4] * st[c] + w[c * 4 + 1] * st[C + c] + w[c * 4 + 2] * st[2 * C + c] + w[c * 4 + 3] * xt;
    out[(size_t)r * C + c] = hyb_silu(s);
    st[c] = st[C + c];
    st[C + c] = st[2 * C + c];
    st[2 * C + c] = xt;
}

// Chunked gated delta rule for multi-token steps (prompt), 2026-12-02. Same recurrence as k_hyb_delta_rule, evaluated
// 16 tokens at a time (the chunk form of Gated DeltaNet, as llama.cpp's gated-delta-net-mma.cu computes it, here in
// fp32 on CUDA cores): with G_t the cumulative log-decay in the chunk, S0 the state before it,
//   A[t][s] = beta_t (k_t . k_s) exp(G_t - G_s)  (s < t),   T = (I + A)^-1  (forward substitution),
//   u = T (beta * (V - exp(G) * K S0)),   o_t = exp(G_t) S0^T q_t + sum_{s<=t} (q_t . k_s) exp(G_t - G_s) u_s,
//   S_C = exp(G_C) S0 + sum_s exp(G_C - G_s) k_s u_s^T.
// Every exp argument is <= 0 (G is non-increasing). Block = one value head x 32 state columns, 256 threads.
constexpr int HYB_GC = 16;
template <typename ST>
__global__ void __launch_bounds__(256) k_hyb_delta_chunk(const float* x, const float* gb, ST* state, float* out,
                                                         int tokens, int nv, int ratio, int C, int key_dim, int voff,
                                                         int ostride, int dv) {
    const int hv = blockIdx.x, cb = blockIdx.y, tid = threadIdx.x;
    const int kh = hv / ratio;
    __shared__ float S[HYB_DK][33];
    __shared__ float Ks[HYB_GC][HYB_DK], Qs[HYB_GC][HYB_DK];
    __shared__ float A[HYB_GC][HYB_GC], P[HYB_GC][HYB_GC], T[HYB_GC][HYB_GC];
    __shared__ float R[HYB_GC][32], U[HYB_GC][32];
    __shared__ float Gc[HYB_GC], Bc[HYB_GC];
    ST* sg = state + (size_t)hv * dv * HYB_DK;   // transposed: element (row i, column c) at c * 128 + i
    for (int e = tid; e < HYB_DK * 32; e += 256) {
        const int i = e % HYB_DK, c = e / HYB_DK;
        S[i][c] = st_ld(sg + (size_t)(cb * 32 + c) * HYB_DK + i);
    }
    for (int t0 = 0; t0 < tokens; t0 += HYB_GC) {
        const int nc = min(HYB_GC, tokens - t0);
        __syncthreads();
        for (int e = tid; e < HYB_GC * HYB_DK; e += 256) {
            const int r = e / HYB_DK, i = e % HYB_DK;
            float q = 0.f, k = 0.f;
            if (r < nc) {
                const float* row = x + (size_t)(t0 + r) * C;
                q = row[kh * HYB_DK + i];
                k = row[key_dim + kh * HYB_DK + i];
            }
            Qs[r][i] = q;
            Ks[r][i] = k;
        }
        if (tid < HYB_GC) {
            float g = 0.f, b = 0.f;   // padded rows: no decay, no write
            if (tid < nc) {
                g = gb[(size_t)(t0 + tid) * 2 * nv + hv];
                b = gb[(size_t)(t0 + tid) * 2 * nv + nv + hv];
            }
            Gc[tid] = g;
            Bc[tid] = b;
        }
        __syncthreads();
        if (tid == 0) {
            float acc = 0.f;
            for (int r = 0; r < HYB_GC; ++r) { acc += Gc[r]; Gc[r] = acc; }
        }
        __syncthreads();
        {   // A (strictly lower), P (lower, diagonal included): one entry per thread
            const int t = tid / HYB_GC, s = tid % HYB_GC;
            float kk = 0.f, qk = 0.f;
            for (int i = 0; i < HYB_DK; ++i) {
                kk += Ks[t][i] * Ks[s][i];
                qk += Qs[t][i] * Ks[s][i];
            }
            const float dec = s <= t ? expf(Gc[t] - Gc[s]) : 0.f;
            A[t][s] = s < t ? Bc[t] * kk * dec : 0.f;
            P[t][s] = s <= t ? qk * dec : 0.f;
        }
        __syncthreads();
        for (int e = tid; e < HYB_GC * 32; e += 256) {   // R = beta (v - exp(G) K S0); U = exp(G) Q S0
            const int t = e / 32, c = e % 32;
            float ks = 0.f, qs = 0.f;
            for (int i = 0; i < HYB_DK; ++i) {
                ks += Ks[t][i] * S[i][c];
                qs += Qs[t][i] * S[i][c];
            }
            const float v = t < nc ? x[(size_t)(t0 + t) * C + voff + hv * dv + cb * 32 + c] : 0.f;
            const float gam = expf(Gc[t]);
            R[t][c] = Bc[t] * (v - gam * ks);
            U[t][c] = gam * qs;
        }
        if (tid < HYB_GC) {   // T = (I + A)^-1, column j by thread j
            const int j = tid;
            for (int i = 0; i < HYB_GC; ++i) {
                float v = i == j ? 1.f : 0.f;
                if (i > j)
                    for (int m = j; m < i; ++m) v -= A[i][m] * T[m][j];
                T[i][j] = i >= j ? v : 0.f;
            }
        }
        __syncthreads();
        float uv[2];
        for (int k2 = 0; k2 < 2; ++k2) {   // u = T R (16 x 32 = 512 values, 2 per thread)
            const int e = tid + k2 * 256, t = e / 32, c = e % 32;
            float acc = 0.f;
            for (int m = 0; m <= t; ++m) acc += T[t][m] * R[m][c];
            uv[k2] = acc;
        }
        __syncthreads();
        for (int k2 = 0; k2 < 2; ++k2) {
            const int e = tid + k2 * 256;
            R[e / 32][e % 32] = uv[k2];   // R holds u from here on
        }
        __syncthreads();
        for (int k2 = 0; k2 < 2; ++k2) {   // outputs
            const int e = tid + k2 * 256, t = e / 32, c = e % 32;
            if (t < nc) {
                float acc = U[t][c];
                for (int s = 0; s <= t; ++s) acc += P[t][s] * R[s][c];
                out[(size_t)(t0 + t) * ostride + hv * dv + cb * 32 + c] = acc;
            }
        }
        const float gC = Gc[HYB_GC - 1];   // = G of the last real token (padded rows add 0)
        for (int e = tid; e < HYB_DK * 32; e += 256) {   // state at the end of the chunk
            const int i = e % HYB_DK, c = e / HYB_DK;
            float acc = expf(gC) * S[i][c];
            for (int s = 0; s < nc; ++s) acc += Ks[s][i] * expf(gC - Gc[s]) * R[s][c];
            S[i][c] = acc;
        }
    }
    __syncthreads();
    for (int e = tid; e < HYB_DK * 32; e += 256) {
        const int i = e % HYB_DK, c = e / HYB_DK;
        st_st(sg + (size_t)(cb * 32 + c) * HYB_DK + i, S[i][c]);
    }
}

// 12-20: the chunk form above for prompts, arranged for shared-memory bandwidth (the limit of both older fp32 kernels):
// block = one value head x 64 state columns; q / k are stored by channel ([128][16]: the 16 tokens of a channel are 16
// different banks), the state as [128][16] float4, and every thread computes 4 columns of one token (K S0 and Q S0 from the
// same loads) or 8 channels x 4 columns of the state. Same formulas and accumulation order as k_hyb_delta_chunk.
constexpr size_t HYB_D64_BYTES = 128 * 64 * 4 + 2 * 128 * 16 * 4 + 3 * 16 * 16 * 4 + 16 * 64 * 4 + 3 * 16 * 4;
__device__ __forceinline__ float4 f4_mad(float a, float4 x, float4 y) {
    return make_float4(a * x.x + y.x, a * x.y + y.y, a * x.z + y.z, a * x.w + y.w);
}
template <typename ST>
__global__ void __launch_bounds__(256) k_hyb_delta_c64(const float* __restrict__ x, const float* __restrict__ gb,
                                                       ST* __restrict__ state, float* __restrict__ out, int tokens, int nv,
                                                       int ratio, int C, int key_dim, int voff, int ostride, int dv) {
    extern __shared__ float4 dyn[];
    const int hv = blockIdx.x, cb = blockIdx.y, tid = threadIdx.x, kh = hv / ratio, hi = tid >> 4, lo = tid & 15;
    float4* S = dyn;                                       // [128][16] x 4 columns
    float* Kt = reinterpret_cast<float*>(S + 128 * 16);    // [128][16 tokens]
    float* Qt = Kt + 128 * 16;
    float *A = Qt + 128 * 16, *P = A + 256, *T = P + 256;  // [16][16]
    float4* R = reinterpret_cast<float4*>(T + 256);        // [16][16] x 4 columns
    float *Gc = reinterpret_cast<float*>(R + 256), *Bc = Gc + 16, *Ec = Bc + 16;
    ST* sg = state + ((size_t)hv * dv + cb * 64) * HYB_DK;
    for (int e = tid; e < HYB_DK * 64; e += 256) reinterpret_cast<float*>(S)[(e % HYB_DK) * 64 + e / HYB_DK] = st_ld(sg + e);
    for (int t0 = 0; t0 < tokens; t0 += HYB_GC) {
        const int nc = min(HYB_GC, tokens - t0);
        const float* row = x + (size_t)(t0 + lo) * C;      // token lo, channels 4 hi .. and 64 + 4 hi ..
        float4 q[2] = {}, k[2] = {};
        if (lo < nc) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                q[p] = __ldg(reinterpret_cast<const float4*>(row + kh * HYB_DK + p * 64 + hi * 4));
                k[p] = __ldg(reinterpret_cast<const float4*>(row + key_dim + kh * HYB_DK + p * 64 + hi * 4));
            }
        }
        float4 v = {};
        if (hi < nc) v = __ldg(reinterpret_cast<const float4*>(x + (size_t)(t0 + hi) * C + voff + hv * dv + cb * 64 + lo * 4));
        float g = 0.f, b = 0.f;                            // padded rows: no decay, no write
        if (tid < nc) {
            g = gb[(size_t)(t0 + tid) * 2 * nv + hv];
            b = gb[(size_t)(t0 + tid) * 2 * nv + nv + hv];
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i = (p * 64 + hi * 4) * 16 + lo;
            Qt[i] = q[p].x; Qt[i + 16] = q[p].y; Qt[i + 32] = q[p].z; Qt[i + 48] = q[p].w;
            Kt[i] = k[p].x; Kt[i + 16] = k[p].y; Kt[i + 32] = k[p].z; Kt[i + 48] = k[p].w;
        }
        if (tid < HYB_GC) { Gc[tid] = g; Bc[tid] = b; }
        __syncthreads();
        if (tid == 0) {
            float acc = 0.f;
            for (int r = 0; r < HYB_GC; ++r) { acc += Gc[r]; Gc[r] = acc; }
        }
        __syncthreads();
        const float gC = Gc[HYB_GC - 1], bt = Bc[hi], gam = expf(Gc[hi]);
        if (tid < HYB_GC) Ec[tid] = expf(gC - Gc[tid]);
        float4 uq;
        {   // R = beta (v - exp(G) K S0); U = exp(G) Q S0: token hi, columns 4 lo ..
            float4 ks = {}, qs = {};
            for (int i = 0; i < HYB_DK; ++i) {
                const float4 s4 = S[i * 16 + lo];
                ks = f4_mad(Kt[i * 16 + hi], s4, ks);
                qs = f4_mad(Qt[i * 16 + hi], s4, qs);
            }
            R[hi * 16 + lo] = make_float4(bt * (v.x - gam * ks.x), bt * (v.y - gam * ks.y), bt * (v.z - gam * ks.z),
                                          bt * (v.w - gam * ks.w));
            uq = make_float4(gam * qs.x, gam * qs.y, gam * qs.z, gam * qs.w);
        }
        {   // A (strictly lower), P (lower, diagonal included): tokens hi, lo
            float a = 0.f, p = 0.f;
            if (lo <= hi) {
                float kk = 0.f, qk = 0.f;
                for (int i = 0; i < HYB_DK; ++i) {
                    const float ksv = Kt[i * 16 + lo];
                    kk += Kt[i * 16 + hi] * ksv;
                    qk += Qt[i * 16 + hi] * ksv;
                }
                const float dec = expf(Gc[hi] - Gc[lo]);
                a = lo < hi ? bt * kk * dec : 0.f;
                p = qk * dec;
            }
            A[tid] = a; P[tid] = p;
        }
        __syncthreads();
        if (tid < HYB_GC) {                                // T = (I + A)^-1, column j by thread j
            const int j = tid;
            for (int i = 0; i < HYB_GC; ++i) {
                float w = i == j ? 1.f : 0.f;
                if (i > j)
                    for (int m = j; m < i; ++m) w -= A[i * 16 + m] * T[m * 16 + j];
                T[i * 16 + j] = i >= j ? w : 0.f;
            }
        }
        __syncthreads();
        float4 u = {};
        for (int m = 0; m <= hi; ++m) u = f4_mad(T[hi * 16 + m], R[m * 16 + lo], u);
        __syncthreads();
        R[hi * 16 + lo] = u;                               // R holds u from here on
        __syncthreads();
        if (hi < nc) {
            for (int s = 0; s <= hi; ++s) uq = f4_mad(P[hi * 16 + s], R[s * 16 + lo], uq);
            *reinterpret_cast<float4*>(out + (size_t)(t0 + hi) * ostride + hv * dv + cb * 64 + lo * 4) = uq;
        }
        const float eC = expf(gC);                         // state: channels 8 hi .. 8 hi + 7, columns 4 lo ..
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i0 = hi * 8 + p * 4;
            float4 acc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 s4 = S[(i0 + j) * 16 + lo];
                acc[j] = make_float4(eC * s4.x, eC * s4.y, eC * s4.z, eC * s4.w);
            }
            for (int s = 0; s < nc; ++s) {
                const float4 r4 = R[s * 16 + lo];
                const float ec = Ec[s];
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[j] = f4_mad(Kt[(i0 + j) * 16 + s] * ec, r4, acc[j]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) S[(i0 + j) * 16 + lo] = acc[j];
        }
        __syncthreads();
    }
    for (int e = tid; e < HYB_DK * 64; e += 256) st_st(sg + e, reinterpret_cast<float*>(S)[(e % HYB_DK) * 64 + e / HYB_DK]);
}

template <typename ST>
bool hyb_d64_ready() {                                     // its shared memory is over the 48 KB default
    static std::atomic<int> ok[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    int v = ok[dev].load();
    if (!v) {
        v = cudaFuncSetAttribute(k_hyb_delta_c64<ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)HYB_D64_BYTES) == cudaSuccess ? 1 : 2;
        if (v == 2) (void)cudaGetLastError();
        ok[dev].store(v);
    }
    return v == 1;
}

// Tensor-core chunked gated delta rule (2026-12-05, UNTESTED; opt-in ATSE_HYB_DELTA=tc). The chunk form of
// k_hyb_delta_chunk with 32-token chunks, the matrix products on TF32 MMA (wmma m16n16k8, f32 accumulate; sm_80+):
//   KK = K K^T, QK = Q K^T (32 x 32, k = 128);   A = beta * KK * exp(G_t - G_s) (s < t),   P = QK * exp(G_t - G_s) (s <= t)
//   T = (I + A)^-1 (forward substitution, one lane per column)
//   KS = K S0, QS = Q S0 (32 x 32 columns, k = 128);   R = beta (V - exp(G) KS),   U = exp(G) QS
//   u = T R;   out = U + P u;   S = exp(G_C) S0 + (exp(G_C - G_s) K)^T u
// Block = one value head x 32 state columns, 8 warps; S stays in shared memory (f32) across the chunks; the state
// recursion accumulates in f32 (the TF32 rounding applies to the products' inputs). Dynamic shared memory: 86,272 bytes.
constexpr int TC_C = 32, TC_LDK = 136, TC_LD = 40;
constexpr int TC_SMEM_FLOATS = 2 * TC_C * TC_LDK + HYB_DK * TC_LD + 6 * TC_C * TC_LD + 2 * TC_C;
constexpr int TC_SMEM_BYTES = TC_SMEM_FLOATS * 4;
template <typename ST>
__global__ void __launch_bounds__(256) k_hyb_delta_tc(const float* __restrict__ x, const float* __restrict__ gb,
                                                      ST* state, float* out, int tokens, int nv, int ratio, int C,
                                                      int key_dim, int voff, int ostride, int dv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    using FA = wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major>;
    using FAc = wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::col_major>;
    using FBr = wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major>;
    using FBc = wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major>;
    using FC = wmma::fragment<wmma::accumulator, 16, 16, 8, float>;
    extern __shared__ __align__(128) float tsm[];
    float* Ks = tsm;                      // [32][136]  k rows of the chunk (later exp(G_C - G_s) k_s)
    float* Qs = Ks + TC_C * TC_LDK;       // [32][136]  q rows
    float* S = Qs + TC_C * TC_LDK;        // [128][40]  state rows i, this block's 32 columns
    float* KK = S + HYB_DK * TC_LD;       // [32][40]   K K^T -> A
    float* P = KK + TC_C * TC_LD;         // [32][40]   Q K^T -> P
    float* T = P + TC_C * TC_LD;          // [32][40]   (I + A)^-1
    float* R = T + TC_C * TC_LD;          // [32][40]   K S0 -> R
    float* U = R + TC_C * TC_LD;          // [32][40]   Q S0 -> U -> out
    float* X = U + TC_C * TC_LD;          // [32][40]   u = T R
    float* Gc = X + TC_C * TC_LD;         // [32]       cumulative log decay
    float* Bc = Gc + TC_C;                // [32]       beta
    const int hv = blockIdx.x, cb = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kh = hv / ratio;
    ST* sg = state + (size_t)hv * dv * HYB_DK;   // transposed: (row i, column c) at c * 128 + i
    auto tf32 = [](auto& f) {
#pragma unroll
        for (int e = 0; e < f.num_elements; ++e) f.x[e] = wmma::__float_to_tf32(f.x[e]);
    };
    for (int e = tid; e < HYB_DK * 32; e += 256) {
        const int i = e % HYB_DK, c = e / HYB_DK;
        S[i * TC_LD + c] = st_ld(sg + (size_t)(cb * 32 + c) * HYB_DK + i);
    }
    for (int t0 = 0; t0 < tokens; t0 += TC_C) {
        const int nc = min(TC_C, tokens - t0);
        __syncthreads();
        for (int e = tid; e < TC_C * HYB_DK; e += 256) {
            const int r = e / HYB_DK, i = e % HYB_DK;
            float q = 0.f, k = 0.f;
            if (r < nc) {
                const float* row = x + (size_t)(t0 + r) * C;
                q = row[kh * HYB_DK + i];
                k = row[key_dim + kh * HYB_DK + i];
            }
            Qs[r * TC_LDK + i] = q;
            Ks[r * TC_LDK + i] = k;
        }
        if (warp == 0) {   // padded rows: no decay, no write; G = inclusive prefix sum of g
            float g = 0.f, b = 0.f;
            if (lane < nc) {
                g = gb[(size_t)(t0 + lane) * 2 * nv + hv];
                b = gb[(size_t)(t0 + lane) * 2 * nv + nv + hv];
            }
            for (int o = 1; o < 32; o <<= 1) {
                const float n = __shfl_up_sync(0xffffffff, g, o);
                if (lane >= o) g += n;
            }
            Gc[lane] = g;
            Bc[lane] = b;
        }
        __syncthreads();
        {   // KK = K K^T (warps 0-3), QK = Q K^T (warps 4-7); one 16 x 16 tile per warp
            const int mat = warp >> 2, tm = (warp >> 1) & 1, tn = warp & 1;
            const float* Am = mat ? Qs : Ks;
            FC acc;
            wmma::fill_fragment(acc, 0.f);
            for (int kk = 0; kk < HYB_DK; kk += 8) {
                FA a;
                FBc b;
                wmma::load_matrix_sync(a, Am + tm * 16 * TC_LDK + kk, TC_LDK);
                wmma::load_matrix_sync(b, Ks + tn * 16 * TC_LDK + kk, TC_LDK);
                tf32(a);
                tf32(b);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync((mat ? P : KK) + tm * 16 * TC_LD + tn * 16, acc, TC_LD, wmma::mem_row_major);
        }
        {   // KS = K S0 (warps 0-3) -> R, QS = Q S0 (warps 4-7) -> U
            const int mat = warp >> 2, tm = (warp >> 1) & 1, tn = warp & 1;
            const float* Am = mat ? Qs : Ks;
            FC acc;
            wmma::fill_fragment(acc, 0.f);
            for (int kk = 0; kk < HYB_DK; kk += 8) {
                FA a;
                FBr b;
                wmma::load_matrix_sync(a, Am + tm * 16 * TC_LDK + kk, TC_LDK);
                wmma::load_matrix_sync(b, S + kk * TC_LD + tn * 16, TC_LD);
                tf32(a);
                tf32(b);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync((mat ? U : R) + tm * 16 * TC_LD + tn * 16, acc, TC_LD, wmma::mem_row_major);
        }
        __syncthreads();
        for (int e = tid; e < TC_C * TC_C; e += 256) {   // A (strictly lower), P (lower with the diagonal); R, U
            const int t = e / TC_C, c = e % TC_C;
            const float dec = c <= t ? expf(Gc[t] - Gc[c]) : 0.f;
            KK[t * TC_LD + c] = c < t ? Bc[t] * KK[t * TC_LD + c] * dec : 0.f;
            P[t * TC_LD + c] = c <= t ? P[t * TC_LD + c] * dec : 0.f;
            const float v = t < nc ? x[(size_t)(t0 + t) * C + voff + hv * dv + cb * 32 + c] : 0.f;
            const float gam = expf(Gc[t]);
            R[t * TC_LD + c] = Bc[t] * (v - gam * R[t * TC_LD + c]);
            U[t * TC_LD + c] = gam * U[t * TC_LD + c];
        }
        __syncthreads();
        if (warp == 0) {   // T = (I + A)^-1, column j by lane j (rows below the diagonal by forward substitution)
            const int j = lane;
            for (int i = 0; i < TC_C; ++i) {
                float v = i == j ? 1.f : 0.f;
                if (i > j)
                    for (int m = j; m < i; ++m) v -= KK[i * TC_LD + m] * T[m * TC_LD + j];
                T[i * TC_LD + j] = i >= j ? v : 0.f;
            }
        }
        __syncthreads();
        if (warp < 4) {   // X = u = T R (k = 32)
            const int tm = warp >> 1, tn = warp & 1;
            FC acc;
            wmma::fill_fragment(acc, 0.f);
#pragma unroll
            for (int kk = 0; kk < TC_C; kk += 8) {
                FA a;
                FBr b;
                wmma::load_matrix_sync(a, T + tm * 16 * TC_LD + kk, TC_LD);
                wmma::load_matrix_sync(b, R + kk * TC_LD + tn * 16, TC_LD);
                tf32(a);
                tf32(b);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(X + tm * 16 * TC_LD + tn * 16, acc, TC_LD, wmma::mem_row_major);
        }
        __syncthreads();
        if (warp < 4) {   // out = U + P u (in place on U)
            const int tm = warp >> 1, tn = warp & 1;
            FC acc;
            wmma::load_matrix_sync(acc, U + tm * 16 * TC_LD + tn * 16, TC_LD, wmma::mem_row_major);
#pragma unroll
            for (int kk = 0; kk < TC_C; kk += 8) {
                FA a;
                FBr b;
                wmma::load_matrix_sync(a, P + tm * 16 * TC_LD + kk, TC_LD);
                wmma::load_matrix_sync(b, X + kk * TC_LD + tn * 16, TC_LD);
                tf32(a);
                tf32(b);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(U + tm * 16 * TC_LD + tn * 16, acc, TC_LD, wmma::mem_row_major);
        }
        const float gC = Gc[TC_C - 1];   // = G of the last real token (padded rows add 0)
        for (int e = tid; e < TC_C * HYB_DK; e += 256) {   // K rows -> exp(G_C - G_s) k_s (Ks is not read above)
            const int r = e / HYB_DK, i = e % HYB_DK;
            Ks[r * TC_LDK + i] *= expf(gC - Gc[r]);
        }
        __syncthreads();
        for (int e = tid; e < TC_C * 32; e += 256) {
            const int t = e / 32, c = e % 32;
            if (t < nc) out[(size_t)(t0 + t) * ostride + hv * dv + cb * 32 + c] = U[t * TC_LD + c];
        }
        {   // S = exp(G_C) S0 + Kd^T u: rows 16 warp .. 16 warp + 15, both column tiles
            const float eg = expf(gC);
            for (int tn = 0; tn < 2; ++tn) {
                FC acc;
                wmma::load_matrix_sync(acc, S + warp * 16 * TC_LD + tn * 16, TC_LD, wmma::mem_row_major);
#pragma unroll
                for (int e = 0; e < acc.num_elements; ++e) acc.x[e] *= eg;
#pragma unroll
                for (int kk = 0; kk < TC_C; kk += 8) {
                    FAc a;   // A[i][s] = Kd[s][i]
                    FBr b;
                    wmma::load_matrix_sync(a, Ks + kk * TC_LDK + warp * 16, TC_LDK);
                    wmma::load_matrix_sync(b, X + kk * TC_LD + tn * 16, TC_LD);
                    tf32(a);
                    tf32(b);
                    wmma::mma_sync(acc, a, b, acc);
                }
                wmma::store_matrix_sync(S + warp * 16 * TC_LD + tn * 16, acc, TC_LD, wmma::mem_row_major);
            }
        }
    }
    __syncthreads();
    for (int e = tid; e < HYB_DK * 32; e += 256) {
        const int i = e % HYB_DK, c = e / HYB_DK;
        st_st(sg + (size_t)(cb * 32 + c) * HYB_DK + i, S[i * TC_LD + c]);
    }
#endif
}

#include "hyb_linear_tc.cuh"
template <typename ST>
bool hyb_t64_ready() {
    static std::atomic<int> ok[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    int v = ok[dev].load();
    if (!v) {
        int major = 0, most = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        v = major >= 8 && most >= (int)HYB_T64_BYTES &&
                    cudaFuncSetAttribute(k_hyb_delta_t64<ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)HYB_T64_BYTES) == cudaSuccess ? 1 : 2;
        if (v == 2) (void)cudaGetLastError();
        ok[dev].store(v);
    }
    return v == 1;
}

// ---- single-token decode attention for head_dim 256 (2026-12-04), split-K as k_attn_split (ops.cu, head_dim 128):
// block = 128 positions of one KV head and its G query heads; each lane scores one position over all 256 dims, warps
// keep a softmax partial, lanes own 8 dims of V; 4 warps merged in the block -> part [split][head][2 + 256]
// (max, sum, weighted V). Splits past the current position return at once, so the cost follows the context actually
// present even when the launch is sized for max_tokens (CUDA-graph decode). k_hyb_attn_merge combines the splits.
constexpr int HYB_AHD = 256, HYB_ASPLIT = 128, HYB_APART = HYB_AHD + 2;
template <int G>
__device__ __forceinline__ void hyb_attn_split_body(const float* __restrict__ q, const __half* __restrict__ kc,
                                                    const __half* __restrict__ vc, const int p,
                                                    float* __restrict__ part, int heads, int max_tokens, float scale) {
    const int split = blockIdx.x, kvh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = split * HYB_ASPLIT;
    if (base > p) return;
    __shared__ float qs[G][HYB_AHD];
    __shared__ float wm[4][G], wl[4][G];
    __shared__ float wacc[4][G][HYB_AHD];
    for (int e = threadIdx.x; e < G * HYB_AHD; e += 128)
        qs[e / HYB_AHD][e % HYB_AHD] = q[(size_t)(kvh * G) * HYB_AHD + e] * scale;
    __syncthreads();
    const int w0 = base + warp * 32;
    const int nv = max(0, min(32, p + 1 - w0));
    const size_t head_off = (size_t)kvh * max_tokens * HYB_AHD;
    float s[G];
#pragma unroll
    for (int g = 0; g < G; ++g) s[g] = 0.f;
    if (lane < nv) {
        const uint4* kr = reinterpret_cast<const uint4*>(kc + head_off + (size_t)(w0 + lane) * HYB_AHD);
#pragma unroll 4
        for (int d8 = 0; d8 < HYB_AHD / 8; ++d8) {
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
    float pr[G], acc[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float m = lane < nv ? s[g] : -FLT_MAX;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        pr[g] = lane < nv ? __expf(s[g] - m) : 0.f;
        float l = pr[g];
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffff, l, o);
        if (lane == 0) { wm[warp][g] = nv > 0 ? m : -FLT_MAX; wl[warp][g] = l; }
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[g][e] = 0.f;
    }
    for (int jj = 0; jj < nv; ++jj) {   // lane owns dims 8 lane .. 8 lane + 7
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(vc + head_off + (size_t)(w0 + jj) * HYB_AHD + 8 * lane));
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        float vf[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(h2[e]); vf[2 * e] = f.x; vf[2 * e + 1] = f.y; }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float pj = __shfl_sync(0xffffffff, pr[g], jj);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[g][e] += pj * vf[e];
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) wacc[warp][g][8 * lane + e] = acc[g][e];
    __syncthreads();
    // merge the 4 warps; thread t handles dims t and t + 128
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float M = -FLT_MAX;
        for (int w = 0; w < 4; ++w) M = fmaxf(M, wm[w][g]);
        float L = 0.f, a0 = 0.f, a1 = 0.f;
        for (int w = 0; w < 4; ++w) {
            const float f = wm[w][g] == -FLT_MAX ? 0.f : __expf(wm[w][g] - M);
            L += wl[w][g] * f;
            a0 += wacc[w][g][threadIdx.x] * f;
            a1 += wacc[w][g][threadIdx.x + 128] * f;
        }
        float* pp = part + ((size_t)split * heads + kvh * G + g) * HYB_APART;
        if (threadIdx.x == 0) { pp[0] = M; pp[1] = L; }
        pp[2 + threadIdx.x] = a0;
        pp[2 + threadIdx.x + 128] = a1;
    }
}

template <int G>
__global__ void __launch_bounds__(128) k_hyb_attn_split(const float* __restrict__ q, const __half* __restrict__ kc,
                                                        const __half* __restrict__ vc, const int* __restrict__ pos,
                                                        float* __restrict__ part, int heads, int max_tokens, float scale) {
    hyb_attn_split_body<G>(q, kc, vc, pos[0], part, heads, max_tokens, scale);
}

// Multi-user decode (A3, 2026-12-12): one query row per user (gridDim.z users); user r's caches at kct[r] / vct[r],
// its position pos[r], its partials at part + r * part_stride floats. Same arithmetic per user as k_hyb_attn_split.
template <int G>
__global__ void __launch_bounds__(128) k_hyb_attn_split_batch(const float* __restrict__ q,
                                                              const unsigned long long* __restrict__ kct,
                                                              const unsigned long long* __restrict__ vct,
                                                              const int* __restrict__ pos,
                                                              const int* __restrict__ caps, float* __restrict__ part,
                                                              size_t part_stride, int heads, int max_tokens,
                                                              float scale) {
    const int r = blockIdx.z;
    hyb_attn_split_body<G>(q + (size_t)r * heads * HYB_AHD, reinterpret_cast<const __half*>(kct[r]),
                           reinterpret_cast<const __half*>(vct[r]), pos[r], part + r * part_stride, heads,
                           caps ? caps[r] : max_tokens, scale);
}

// out[h * 256 + d] = sum_s acc_s[d] exp(m_s - M) / sum_s l_s exp(m_s - M) over the splits up to the current position.
__device__ __forceinline__ void hyb_attn_merge_body(const float* __restrict__ part, const int p, float* __restrict__ out,
                                                    int heads) {
    const int h = blockIdx.x, d = threadIdx.x;
    const int ns = p / HYB_ASPLIT + 1;
    float M = -FLT_MAX;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, part[((size_t)s * heads + h) * HYB_APART]);
    float L = 0.f, a = 0.f;
    for (int s = 0; s < ns; ++s) {
        const float* pp = part + ((size_t)s * heads + h) * HYB_APART;
        const float f = __expf(pp[0] - M);
        L += pp[1] * f;
        a += pp[2 + d] * f;
    }
    out[(size_t)h * HYB_AHD + d] = a / L;
}

__global__ void k_hyb_attn_merge(const float* __restrict__ part, const int* __restrict__ pos, float* __restrict__ out,
                                 int heads) {
    hyb_attn_merge_body(part, pos[0], out, heads);
}

// Multi-user: grid (heads, users).
__global__ void k_hyb_attn_merge_batch(const float* __restrict__ part, size_t part_stride, const int* __restrict__ pos,
                                       float* __restrict__ out, int heads) {
    const int r = blockIdx.y;
    hyb_attn_merge_body(part + r * part_stride, pos[r], out + (size_t)r * heads * HYB_AHD, heads);
}

// gated RMSNorm per value head, in place: o = w * (o * rsqrt(mean(o^2) + eps)) * silu(z). grid tokens * nv, block dv.
__global__ void k_hyb_gated_norm(float* o, const float* z, const float* w, int nv, int dv, int stride, float eps) {
    const int hv = blockIdx.x % nv, t = blockIdx.x / nv, i = threadIdx.x;
    const size_t b = (size_t)t * stride + hv * dv + i;
    const float x = o[b];
    const float inv = rsqrtf(hyb_block_sum(x * x) / dv + eps);
    o[b] = w[i] * (x * inv) * hyb_silu(z[b]);
}

// ---- embedding rows from an RTN-quantized table (FORMAT_SPEC Quant layout: codes [vocab][k*bits/8], f16 scales
// [vocab][k/group], f16 mins (asymmetric) after them), reconstructed as atse-compression dequantize_f32:
// sym int8 (int8)c * s, sym int4 (c - 8) * s, asym c * s + m. ids are device-side (graph-safe). grid (k / 256, tokens).
__global__ void k_embed_quant(const uint8_t* codes, const __half* scales, const __half* mins, const int* ids, float* out,
                              int k, int bits, int group, int sym) {
    const int t = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k) return;
    const size_t row = (size_t)ids[t];
    const int gpr = k / group;
    const float s = __half2float(scales[row * gpr + j / group]);
    float v;
    if (bits == 8) {
        const uint8_t c = codes[row * k + j];
        v = sym ? (float)(int8_t)c * s : (float)c * s + __half2float(mins[row * gpr + j / group]);
    } else {
        const uint8_t c = (codes[row * (k / 2) + j / 2] >> ((j & 1) * 4)) & 0x0F;
        v = sym ? (float)((int)c - 8) * s : (float)c * s + __half2float(mins[row * gpr + j / group]);
    }
    out[(size_t)t * k + j] = v;
}

// 12-26: rows of a 6-bit symmetric table: code e of a row at bit 6e of its words, value (c - 32) * scale (as k_dequant6
// before the rounding to bf16). grid (k / 256, tokens).
__global__ void k_embed_quant6(const uint8_t* codes, const __half* scales, const int* ids, float* out, int k, int group) {
    const int t = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k) return;
    const size_t row = (size_t)ids[t];
    const uint8_t* b = codes + row * (size_t)(k / 4 * 3) + j / 4 * 3;
    const int c = (int)((((uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16)) >> (6 * (j & 3))) & 63u);
    out[(size_t)t * k + j] = (float)(c - 32) * __half2float(scales[row * (k / group) + j / group]);
}

#include "q8_layout.cuh"
// min or max over the block (blockDim.x a multiple of 32)
__device__ float q8_block_minmax(float v, bool is_max) {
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

// 1) groups closed by this store: block = (token, head) whose position ends a group, thread = channel. Rows of earlier
//    steps come from the ring, rows of this step from the f32 k. Runs before k_q8_store. grid tokens * kv_heads, block 256.
__device__ __forceinline__ void q8_close_body(const float* __restrict__ k, void* kbuf, const int p, const int p0,
                                              int kv_heads, int max_tokens) {
    const int h = blockIdx.x % kv_heads, d = threadIdx.x;
    if ((p + 1) % Q8GT) return;   // block-uniform
    const Q8KLayout L = q8_klayout(kbuf, kv_heads, max_tokens);
    const int start = p + 1 - Q8GT;
    auto val = [&](int pp) -> float {
        return pp >= p0 ? q8_h16(k[((uint64_t)(pp - p0) * kv_heads + h) * Q8HD + d])
                        : __half2float(q8_ring(L, h, pp)[d]);
    };
    float lo = val(start), hi = lo;
    for (int i = 1; i < Q8GT; ++i) {
        const float x = val(start + i);
        lo = fminf(lo, x);
        hi = fmaxf(hi, x);
    }
    const float s = (hi - lo) / 255.f;
    const uint64_t gi = (uint64_t)h * q8_groups(max_tokens) + p / Q8GT;
    L.lo[gi * Q8HD + d] = lo;
    L.s[gi * Q8HD + d] = s;
    for (int i = 0; i < Q8GT; ++i) L.codes[((uint64_t)h * max_tokens + start + i) * Q8HD + d] = q8_code(val(start + i), lo, s);
}

__global__ void k_q8_close(const float* __restrict__ k, void* kbuf, const int* __restrict__ pos, int kv_heads,
                           int max_tokens) {
    q8_close_body(k, kbuf, pos[blockIdx.x / kv_heads], pos[0], kv_heads, max_tokens);
}

// Multi-user decode (A3, 2026-12-12): one token per user; user r = blockIdx.x / kv_heads, its K row r of k, its cache
// at ktab[r]. Same arithmetic per user as a one-token k_q8_close / k_q8_store step.
__global__ void k_q8_close_batch(const float* __restrict__ k, const unsigned long long* ktab, const int* __restrict__ pos,
                                 const int* __restrict__ caps, int kv_heads, int max_tokens) {
    const int r = blockIdx.x / kv_heads;
    const int p = pos[r];
    q8_close_body(k + (size_t)r * kv_heads * Q8HD, reinterpret_cast<void*>(ktab[r]), p, p, kv_heads,
                  caps ? caps[r] : max_tokens);
}

__global__ void k_q8_store_batch(const float* __restrict__ k, const float* __restrict__ v, const unsigned long long* ktab,
                                 const unsigned long long* vtab, const int* __restrict__ pos,
                                 const int* __restrict__ caps, int kv_heads, int max_tokens_all) {
    const int r = blockIdx.x / kv_heads, h = blockIdx.x % kv_heads, d = threadIdx.x;
    const int p = pos[r];
    const int max_tokens = caps ? caps[r] : max_tokens_all;
    const uint64_t src = ((uint64_t)r * kv_heads + h) * Q8HD + d;
    const Q8KLayout L = q8_klayout(reinterpret_cast<void*>(ktab[r]), kv_heads, max_tokens);
    q8_ring(L, h, p)[d] = __float2half(k[src]);   // one token: always into the ring
    void* vbuf = reinterpret_cast<void*>(vtab[r]);
    uint8_t* vc = reinterpret_cast<uint8_t*>(vbuf);
    float* vlo = q8_vlo(vbuf, kv_heads, max_tokens);
    float* vs = vlo + (uint64_t)kv_heads * max_tokens;
    const float x = q8_h16(v[src]);
    const float lo = q8_block_minmax(x, false), hi = q8_block_minmax(x, true);
    const float sc = (hi - lo) / 255.f;
    const uint64_t row = (uint64_t)h * max_tokens + p;
    vc[row * Q8HD + d] = q8_code(x, lo, sc);
    if (d == 0) { vlo[row] = lo; vs[row] = sc; }
}

// 2) V rows (all tokens) and the K rows of the group still open after this step (ring). grid tokens * kv_heads, block 256.
__global__ void k_q8_store(const float* __restrict__ k, const float* __restrict__ v, void* kbuf, void* vbuf,
                           const int* __restrict__ pos, int tokens, int kv_heads, int max_tokens) {
    const int t = blockIdx.x / kv_heads, h = blockIdx.x % kv_heads, d = threadIdx.x;
    const int p = pos[t];
    const uint64_t src = ((uint64_t)t * kv_heads + h) * Q8HD + d;
    const int open0 = (pos[tokens - 1] + 1) / Q8GT * Q8GT;   // first position of the group open after this step
    // 2026-12-09: steps of <= 128 tokens write every K row into the ring (distinct rows), so a per-token decode inside
    // a verify step finds the rows of its own group even when a later token of the step closed it
    if (p >= open0 || tokens <= Q8GT) {
        const Q8KLayout L = q8_klayout(kbuf, kv_heads, max_tokens);
        q8_ring(L, h, p)[d] = __float2half(k[src]);
    }
    uint8_t* vc = reinterpret_cast<uint8_t*>(vbuf);
    float* vlo = q8_vlo(vbuf, kv_heads, max_tokens);
    float* vs = vlo + (uint64_t)kv_heads * max_tokens;
    const float x = q8_h16(v[src]);
    const float lo = q8_block_minmax(x, false), hi = q8_block_minmax(x, true);
    const float sc = (hi - lo) / 255.f;
    const uint64_t row = (uint64_t)h * max_tokens + p;
    vc[row * Q8HD + d] = q8_code(x, lo, sc);
    if (d == 0) { vlo[row] = lo; vs[row] = sc; }
}

__device__ __forceinline__ float q8_kdeq(const Q8KLayout& L, int h, int max_tokens, int pp, int d) {
    const uint64_t gi = ((uint64_t)h * q8_groups(max_tokens) + pp / Q8GT) * Q8HD + d;
    return L.lo[gi] + (float)L.codes[((uint64_t)h * max_tokens + pp) * Q8HD + d] * L.s[gi];
}

// 3) re-open group g after a rewind into it: its dequantized rows back into the ring. grid kv_heads, block 256.
__global__ void k_q8_reopen(void* kbuf, int kv_heads, int max_tokens, int g) {
    const int h = blockIdx.x, d = threadIdx.x;
    const Q8KLayout L = q8_klayout(kbuf, kv_heads, max_tokens);
    for (int i = 0; i < Q8GT; ++i)
        q8_ring(L, h, g * Q8GT + i)[d] = __float2half(q8_kdeq(L, h, max_tokens, g * Q8GT + i, d));
}

// 4) f16 copies [kv_heads][out_tokens][256] of positions 0 .. n_ctx - 1 (prompt steps). grid (n_ctx, kv_heads), block 256.
__global__ void k_q8_dequant(const void* kbuf, const void* vbuf, __half* __restrict__ ko, __half* __restrict__ vo,
                             int kv_heads, int max_tokens, int out_tokens, int n_ctx) {
    const int pp = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const Q8KLayout L = q8_klayout(kbuf, kv_heads, max_tokens);
    const int closed = n_ctx / Q8GT * Q8GT;
    const float kx = pp < closed ? q8_kdeq(L, h, max_tokens, pp, d)
                                 : __half2float(q8_ring(L, h, pp)[d]);
    const uint64_t row = (uint64_t)h * max_tokens + pp;
    const uint8_t* vc = reinterpret_cast<const uint8_t*>(vbuf);
    const float* vlo = q8_vlo(vbuf, kv_heads, max_tokens);
    const float* vs = vlo + (uint64_t)kv_heads * max_tokens;
    const float vx = vlo[row] + (float)vc[row * Q8HD + d] * vs[row];
    const uint64_t o = ((uint64_t)h * out_tokens + pp) * Q8HD + d;
    ko[o] = __float2half(kx);
    vo[o] = __float2half(vx);
}

// 5) single-token attention on the packed cache, split-K as k_hyb_attn_split (block = 128 positions = one K group,
//    lane = position, 4 warps; partials [split][head][2 + 256], merged by k_hyb_attn_merge). Closed group: the
//    per-channel scales fold into q (score = sum_d (q_d s_d) code_d + sum_d q_d lo_d); open group: the f16 ring.
//    V: lo + code * s per row, lane = 8 dims.
template <int G>
__device__ __forceinline__ void q8_attn_split_body(const float* __restrict__ q, const void* kbuf, const void* vbuf,
                                                   const int p, float* __restrict__ part, int heads, int kv_heads,
                                                   int max_tokens, float scale) {
    const int split = blockIdx.x, kvh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = split * HYB_ASPLIT;
    if (base > p) return;
    __shared__ float qs[G][Q8HD];
    __shared__ float qb[G][4];
    __shared__ float wm[4][G], wl[4][G];
    __shared__ float wacc[4][G][Q8HD];
    const Q8KLayout L = q8_klayout(kbuf, kv_heads, max_tokens);
    const bool closed = base + HYB_ASPLIT <= p + 1;   // block-uniform
    {
        const int d0 = threadIdx.x, d1 = threadIdx.x + 128;
        const uint64_t gi = ((uint64_t)kvh * q8_groups(max_tokens) + split) * Q8HD;
        const float lo0 = closed ? L.lo[gi + d0] : 0.f, s0 = closed ? L.s[gi + d0] : 1.f;
        const float lo1 = closed ? L.lo[gi + d1] : 0.f, s1 = closed ? L.s[gi + d1] : 1.f;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float x0 = q[(size_t)(kvh * G + g) * Q8HD + d0] * scale;
            const float x1 = q[(size_t)(kvh * G + g) * Q8HD + d1] * scale;
            qs[g][d0] = x0 * s0;
            qs[g][d1] = x1 * s1;
            const float b = hyb_warp_sum(x0 * lo0 + x1 * lo1);
            if (lane == 0) qb[g][warp] = b;
        }
    }
    __syncthreads();
    const int w0 = base + warp * 32;
    const int nv = max(0, min(32, p + 1 - w0));
    const size_t head_rows = (size_t)kvh * max_tokens;
    float s[G];
#pragma unroll
    for (int g = 0; g < G; ++g) s[g] = closed ? qb[g][0] + qb[g][1] + qb[g][2] + qb[g][3] : 0.f;
    if (lane < nv) {
        if (closed) {
            const uint4* kr = reinterpret_cast<const uint4*>(L.codes + (head_rows + w0 + lane) * Q8HD);
#pragma unroll 2
            for (int d16 = 0; d16 < Q8HD / 16; ++d16) {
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
            const uint4* kr = reinterpret_cast<const uint4*>(q8_ring(L, kvh, w0 + lane));
#pragma unroll 4
            for (int d8 = 0; d8 < Q8HD / 8; ++d8) {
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
    float pr[G], acc[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float m = lane < nv ? s[g] : -FLT_MAX;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        pr[g] = lane < nv ? __expf(s[g] - m) : 0.f;
        const float l = hyb_warp_sum(pr[g]);
        if (lane == 0) { wm[warp][g] = nv > 0 ? m : -FLT_MAX; wl[warp][g] = l; }
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[g][e] = 0.f;
    }
    const uint8_t* vc = reinterpret_cast<const uint8_t*>(vbuf);
    const float* vlo = q8_vlo(vbuf, kv_heads, max_tokens);
    const float* vsc = vlo + (uint64_t)kv_heads * max_tokens;
    for (int jj = 0; jj < nv; ++jj) {   // lane owns dims 8 lane .. 8 lane + 7
        const size_t row = head_rows + w0 + jj;
        const float lo = __ldg(vlo + row), sc = __ldg(vsc + row);
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(vc + row * Q8HD + 8 * lane));
        const uint8_t* c = reinterpret_cast<const uint8_t*>(&raw);
        float vf[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) vf[e] = lo + (float)c[e] * sc;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float pj = __shfl_sync(0xffffffff, pr[g], jj);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[g][e] += pj * vf[e];
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) wacc[warp][g][8 * lane + e] = acc[g][e];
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
        float* pp = part + ((size_t)split * heads + kvh * G + g) * HYB_APART;
        if (threadIdx.x == 0) { pp[0] = M; pp[1] = Ls; }
        pp[2 + threadIdx.x] = a0;
        pp[2 + threadIdx.x + 128] = a1;
    }
}

template <int G>
__global__ void __launch_bounds__(128) k_q8_attn_split(const float* __restrict__ q, const void* kbuf,
                                                      const void* vbuf, const int* __restrict__ pos,
                                                      float* __restrict__ part, int heads, int kv_heads, int max_tokens,
                                                      float scale) {
    q8_attn_split_body<G>(q, kbuf, vbuf, pos[0], part, heads, kv_heads, max_tokens, scale);
}

// Multi-user decode (A3, 2026-12-12): one query row per user (gridDim.z users), user r's packed caches at ktab[r] /
// vtab[r], position pos[r], partials at part + r * part_stride floats.
template <int G>
__global__ void __launch_bounds__(128) k_q8_attn_split_batch(const float* __restrict__ q,
                                                            const unsigned long long* __restrict__ ktab,
                                                            const unsigned long long* __restrict__ vtab,
                                                            const int* __restrict__ pos,
                                                            const int* __restrict__ caps, float* __restrict__ part,
                                                            size_t part_stride, int heads, int kv_heads, int max_tokens,
                                                            float scale) {
    const int r = blockIdx.z;
    q8_attn_split_body<G>(q + (size_t)r * heads * Q8HD, reinterpret_cast<const void*>(ktab[r]),
                          reinterpret_cast<const void*>(vtab[r]), pos[r], part + r * part_stride, heads, kv_heads,
                          caps ? caps[r] : max_tokens, scale);
}

}  // namespace

// ------------------------------------------------------------------------------------------------ C ABI (optional)

// YaRN table for the rotated dims (set with half = rot / 2), else none
static const float* hyb_yarn_tab(const atse_cuda_ctx* ctx, int rot) {
    return (ctx->rope_inv_freq && ctx->rope_half == rot / 2) ? ctx->rope_inv_freq : nullptr;
}

atse_cuda_status atse_cuda_embed_quant(atse_cuda_ctx* ctx, uint64_t payload, uint64_t ids, uint64_t out, int32_t tokens,
                                       int32_t vocab, int32_t hidden, int32_t bits, int32_t group, int32_t symmetric) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || vocab <= 0 || hidden <= 0 || (bits != 4 && bits != 8) || group <= 0 || hidden % group ||
        (bits == 4 && group % 2)) {
        set_error("embed_quant: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const uint64_t q_bytes = (uint64_t)vocab * hidden * bits / 8;
    const uint64_t s_bytes = (uint64_t)vocab * (hidden / group) * 2;
    k_embed_quant<<<dim3((unsigned)((hidden + 255) / 256), (unsigned)tokens), 256, 0, ctx->stream>>>(
        dptr<uint8_t>(payload), dptr<__half>(payload + q_bytes), dptr<__half>(payload + q_bytes + s_bytes), dptr<int>(ids),
        dptr<float>(out), hidden, bits, group, symmetric);
    return launch_status("embed_quant");
}

atse_cuda_status atse_cuda_embed_quant6(atse_cuda_ctx* ctx, uint64_t payload, uint64_t ids, uint64_t out, int32_t tokens,
                                        int32_t vocab, int32_t hidden, int32_t group) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || tokens > 65535 || vocab <= 0 || hidden <= 0 || hidden % 16 || group <= 0 || hidden % group) {
        set_error("embed_quant6: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_embed_quant6<<<dim3((unsigned)((hidden + 255) / 256), (unsigned)tokens), 256, 0, ctx->stream>>>(
        dptr<uint8_t>(payload), dptr<__half>(payload + (uint64_t)vocab * hidden / 4 * 3), dptr<int>(ids), dptr<float>(out),
        hidden, group);
    return launch_status("embed_quant6");
}

atse_cuda_status atse_cuda_hyb_qk_rope_kv(atse_cuda_ctx* ctx, uint64_t qg, uint64_t k, uint64_t v, uint64_t q_norm,
                                          uint64_t k_norm, uint64_t q_out, uint64_t k_cache, uint64_t v_cache,
                                          uint64_t positions, int32_t tokens, int32_t heads, int32_t kv_heads,
                                          int32_t head_dim, int32_t rot_dim, int32_t max_tokens, float eps, float theta) {
    ATSE_ENTER(ctx);
    if (head_dim % 32 || head_dim > 1024 || rot_dim % 2 || rot_dim > head_dim || tokens <= 0 || heads <= 0 ||
        kv_heads <= 0) {
        set_error("hyb_qk_rope_kv: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_hyb_qk_rope_kv<false><<<(unsigned)(tokens * (heads + kv_heads)), head_dim, head_dim * sizeof(float), ctx->stream>>>(
        dptr<float>(qg), dptr<float>(k), dptr<float>(v), dptr<float>(q_norm), dptr<float>(k_norm), dptr<float>(q_out),
        dptr<__half>(k_cache), dptr<__half>(v_cache), dptr<int>(positions), heads, kv_heads, head_dim, rot_dim,
        max_tokens, eps, theta, hyb_yarn_tab(ctx, rot_dim), ctx->rope_mscale, hyb_rope_rows(ctx, positions));
    return launch_status("hyb_qk_rope_kv");
}

atse_cuda_status atse_cuda_hyb_attn_gate(atse_cuda_ctx* ctx, uint64_t attn, uint64_t qg, int32_t tokens, int32_t heads,
                                         int32_t head_dim) {
    ATSE_ENTER(ctx);
    if (head_dim > 1024 || tokens <= 0 || heads <= 0) {
        set_error("hyb_attn_gate: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_hyb_attn_gate<<<(unsigned)(tokens * heads), head_dim, 0, ctx->stream>>>(dptr<float>(attn), dptr<float>(qg), heads,
                                                                             head_dim);
    return launch_status("hyb_attn_gate");
}

atse_cuda_status atse_cuda_hyb_conv_silu(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t state, uint64_t out,
                                         int32_t tokens, int32_t channels) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || channels <= 0) {
        set_error("hyb_conv_silu: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const unsigned nc = (unsigned)((channels + 255) / 256);
    if (tokens >= 16 && !(w & 15) && x != out) {
        k_hyb_conv_piece<<<dim3(nc, (unsigned)((tokens + HYB_CT - 1) / HYB_CT)), 256, 0, ctx->stream>>>(
            dptr<float>(x), dptr<float>(w), dptr<float>(state), dptr<float>(out), tokens, channels);
        k_hyb_conv_tail<<<nc, 256, 0, ctx->stream>>>(dptr<float>(x), dptr<float>(state), tokens, channels);
        return launch_status("hyb_conv_piece");
    }
    k_hyb_conv_silu<<<nc, 256, 0, ctx->stream>>>(
        dptr<float>(x), dptr<float>(w), dptr<float>(state), dptr<float>(out), tokens, channels);
    return launch_status("hyb_conv_silu");
}

// S2 (optional symbols, 2026-12-12): the verify step's conv / recurrent delta rule, also writing the state after each
// token but the last (conv: [tokens - 1][3][channels] f32; delta: [tokens - 1][state elements] in the state's type),
// so a rejected draft rolls back by a copy instead of a re-run. Same outputs and final state as the plain calls.
atse_cuda_status atse_cuda_hyb_conv_silu_snap(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t state, uint64_t out,
                                              int32_t tokens, int32_t channels, uint64_t snap) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || channels <= 0) {
        set_error("hyb_conv_silu_snap: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_hyb_conv_silu<<<(unsigned)((channels + 255) / 256), 256, 0, ctx->stream>>>(
        dptr<float>(x), dptr<float>(w), dptr<float>(state), dptr<float>(out), tokens, channels, dptr<float>(snap));
    return launch_status("hyb_conv_silu_snap");
}

atse_cuda_status atse_cuda_hyb_l2norm_qk(atse_cuda_ctx* ctx, uint64_t x, int32_t tokens, int32_t k_heads,
                                         int32_t channels) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || k_heads <= 0 || channels < 2 * k_heads * 128) {
        set_error("hyb_l2norm_qk: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_hyb_l2norm_qk<<<(unsigned)(tokens * 2 * k_heads), 128, 0, ctx->stream>>>(dptr<float>(x), k_heads, channels);
    return launch_status("hyb_l2norm_qk");
}

atse_cuda_status atse_cuda_hyb_gbeta(atse_cuda_ctx* ctx, uint64_t b, uint64_t a, uint64_t a_log, uint64_t dt_bias,
                                     uint64_t gb, int32_t tokens, int32_t v_heads) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || v_heads <= 0) {
        set_error("hyb_gbeta: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int n = tokens * v_heads;
    k_hyb_gbeta<<<(unsigned)((n + 255) / 256), 256, 0, ctx->stream>>>(dptr<float>(b), dptr<float>(a), dptr<float>(a_log),
                                                                     dptr<float>(dt_bias), dptr<float>(gb), tokens, v_heads);
    return launch_status("hyb_gbeta");
}

// The tensor-core kernel can run on this device (sm_80+, enough opt-in shared memory); sets its shared-memory limit
// once per device.
// M1 (2026-12-12): 0 = f32, 1 = bf16, 2 = fp16 recurrent state (ATSE_HYB_STATE16; the runtime sizes the buffers from
// atse_cuda_hyb_state_bytes_per_elem).
static int hyb_state_kind() {
    static const int k = [] {
        const char* e = getenv("ATSE_HYB_STATE16");
        // default bf16 since 2026-12-12 (decode-path ppl over 3 x 2,048 tokens 8.7052 vs f32 8.7043; fp16 8.6872)
        return !e ? 1 : (e[0] == '0' || e[0] == 0) ? 0 : (e[0] == 'h') ? 2 : 1;
    }();
    return k;
}
template <typename F>
static void hyb_st_dispatch(F&& f) {
    const int sk = hyb_state_kind();
    if (sk == 1) f(__nv_bfloat16{});
    else if (sk == 2) f(__half{});
    else f(0.f);
}
static bool hyb_tc_ready() {
    static int ok[64];   // 0 = unknown, 1 = yes, 2 = no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        int major = 0, optin = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        bool y = major >= 8 && optin >= TC_SMEM_BYTES &&
                 cudaFuncSetAttribute(k_hyb_delta_tc<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, TC_SMEM_BYTES) ==
                     cudaSuccess &&
                 cudaFuncSetAttribute(k_hyb_delta_tc<__nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      TC_SMEM_BYTES) == cudaSuccess &&
                 cudaFuncSetAttribute(k_hyb_delta_tc<__half>, cudaFuncAttributeMaxDynamicSharedMemorySize, TC_SMEM_BYTES) ==
                     cudaSuccess;
        (void)cudaGetLastError();
        ok[dev] = y ? 1 : 2;
    }
    return ok[dev] == 1;
}

atse_cuda_status atse_cuda_hyb_delta_rule_mode(atse_cuda_ctx* ctx, uint64_t x, uint64_t gb, uint64_t state,
                                               uint64_t out, int32_t tokens, int32_t v_heads, int32_t k_heads,
                                               int32_t channels, int32_t v_dim, int32_t out_stride, int32_t mode) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || v_heads <= 0 || k_heads <= 0 || v_heads % k_heads || v_dim % 16 ||
        channels != 2 * k_heads * HYB_DK + v_heads * v_dim || mode < 0 || mode > 5) {
        set_error("hyb_delta_rule: bad shape (dk must be 128, dv a multiple of 16) or mode");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int key_dim = k_heads * HYB_DK;
    // The recurrent kernel for every token count by default: measured 2026-12-04 (4B hybrid model, b4, RTX 5070 Ti, 512-token
    // prompt) the fp32 chunked form (ATSE_HYB_DELTA=chunk) is slower, 5,308 vs 5,944 tok/s; its gain needs the
    // tensor-core version of the chunk products (ATSE_HYB_DELTA=tc, 2026-12-05, to be measured).
    static const int env_mode = [] {
        const char* e = getenv("ATSE_HYB_DELTA");
        return !e ? 5 : e[0] == '6' ? 4 : e[0] == 't' ? 3 : e[0] == 'c' ? 2 : 1;
    }();
    // 12-20: prompt pieces take the rearranged chunk kernel (mode 4; ATSE_HYB_DELTA=r: the recurrent one for all)
    // 12-24: its tensor-core form (mode 5, 2.3x faster; ATSE_HYB_DELTA=64: mode 4) where the card has it
    if (mode == 0) mode = env_mode >= 4 && tokens < 32 ? 1 : env_mode;
    if (tokens < 2) mode = 1;
    if (mode == 5) {
        bool done = false;
        if (v_dim % 64 == 0 && out_stride % 4 == 0 && !((x | out) & 15)) {
            hyb_st_dispatch([&](auto tag) {
                using ST = decltype(tag);
                if (!hyb_t64_ready<ST>()) return;
                k_hyb_delta_t64<ST><<<dim3((unsigned)v_heads, (unsigned)(v_dim / 64)), 256, HYB_T64_BYTES, ctx->stream>>>(
                    dptr<float>(x), dptr<float>(gb), dptr<ST>(state), dptr<float>(out), tokens, v_heads, v_heads / k_heads,
                    channels, key_dim, 2 * key_dim, out_stride, v_dim);
                done = true;
            });
        }
        if (done) return launch_status("hyb_delta_t64");
        mode = 4;
    }
    if (mode == 4) {
        bool done = false;
        if (v_dim % 64 == 0 && out_stride % 4 == 0 && !((x | out) & 15)) {
            hyb_st_dispatch([&](auto tag) {
                using ST = decltype(tag);
                if (!hyb_d64_ready<ST>()) return;
                k_hyb_delta_c64<ST><<<dim3((unsigned)v_heads, (unsigned)(v_dim / 64)), 256, HYB_D64_BYTES, ctx->stream>>>(
                    dptr<float>(x), dptr<float>(gb), dptr<ST>(state), dptr<float>(out), tokens, v_heads, v_heads / k_heads,
                    channels, key_dim, 2 * key_dim, out_stride, v_dim);
                done = true;
            });
        }
        if (done) return launch_status("hyb_delta_c64");
        mode = 1;
    }
    if (mode == 3) {
        if (v_dim % 32 == 0 && hyb_tc_ready()) {
            hyb_st_dispatch([&](auto tag) {
                using ST = decltype(tag);
                k_hyb_delta_tc<ST><<<dim3((unsigned)v_heads, (unsigned)(v_dim / 32)), 256, TC_SMEM_BYTES, ctx->stream>>>(
                    dptr<float>(x), dptr<float>(gb), dptr<ST>(state), dptr<float>(out), tokens, v_heads,
                    v_heads / k_heads, channels, key_dim, 2 * key_dim, out_stride, v_dim);
            });
            return launch_status("hyb_delta_tc");
        }
        mode = 2;
    }
    if (mode == 2 && v_dim % 32 == 0) {
        hyb_st_dispatch([&](auto tag) {
            using ST = decltype(tag);
            k_hyb_delta_chunk<ST><<<dim3((unsigned)v_heads, (unsigned)(v_dim / 32)), 256, 0, ctx->stream>>>(
                dptr<float>(x), dptr<float>(gb), dptr<ST>(state), dptr<float>(out), tokens, v_heads, v_heads / k_heads,
                channels, key_dim, 2 * key_dim, out_stride, v_dim);
        });
        return launch_status("hyb_delta_chunk");
    }
    hyb_st_dispatch([&](auto tag) {
        using ST = decltype(tag);
        k_hyb_delta_rule<ST><<<dim3((unsigned)v_heads, (unsigned)(v_dim / 16)), 128, 0, ctx->stream>>>(
            dptr<float>(x), dptr<float>(gb), dptr<ST>(state), dptr<float>(out), tokens, v_heads, v_heads / k_heads,
            channels, key_dim, 2 * key_dim, out_stride, v_dim);
    });
    return launch_status("hyb_delta_rule");
}

atse_cuda_status atse_cuda_hyb_conv_silu_batch(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t states, uint64_t out,
                                               int32_t rows, int32_t channels) {
    ATSE_ENTER(ctx);
    if (rows <= 0 || rows > 65535 || channels <= 0) {
        set_error("hyb_conv_silu_batch: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_hyb_conv_silu_batch<<<dim3((unsigned)((channels + 255) / 256), (unsigned)rows), 256, 0, ctx->stream>>>(
        dptr<float>(x), dptr<float>(w), dptr<unsigned long long>(states), dptr<float>(out), channels);
    return launch_status("hyb_conv_silu_batch");
}

atse_cuda_status atse_cuda_hyb_delta_rule_snap(atse_cuda_ctx* ctx, uint64_t x, uint64_t gb, uint64_t state, uint64_t out,
                                               int32_t tokens, int32_t v_heads, int32_t k_heads, int32_t channels,
                                               int32_t v_dim, int32_t out_stride, uint64_t snap) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || v_heads <= 0 || k_heads <= 0 || v_heads % k_heads || v_dim % 16 ||
        channels != 2 * k_heads * HYB_DK + v_heads * v_dim) {
        set_error("hyb_delta_rule_snap: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int key_dim = k_heads * HYB_DK;
    hyb_st_dispatch([&](auto tag) {
        using ST = decltype(tag);
        k_hyb_delta_rule<ST><<<dim3((unsigned)v_heads, (unsigned)(v_dim / 16)), 128, 0, ctx->stream>>>(
            dptr<float>(x), dptr<float>(gb), dptr<ST>(state), dptr<float>(out), tokens, v_heads, v_heads / k_heads,
            channels, key_dim, 2 * key_dim, out_stride, v_dim, dptr<ST>(snap));
    });
    return launch_status("hyb_delta_rule_snap");
}

// M1 (optional symbol, 2026-12-12): bytes per element of the recurrent state (4 f32; 2 with ATSE_HYB_STATE16).
int32_t atse_cuda_hyb_state_elem_bytes(void) { return hyb_state_kind() ? 2 : 4; }

atse_cuda_status atse_cuda_hyb_delta_rule_batch(atse_cuda_ctx* ctx, uint64_t x, uint64_t gb, uint64_t states,
                                                uint64_t out, int32_t rows, int32_t v_heads, int32_t k_heads,
                                                int32_t channels, int32_t v_dim, int32_t out_stride) {
    ATSE_ENTER(ctx);
    if (rows <= 0 || rows > 65535 || v_heads <= 0 || k_heads <= 0 || v_heads % k_heads || v_dim % 16 ||
        channels != 2 * k_heads * HYB_DK + v_heads * v_dim || out_stride < v_heads * v_dim) {
        set_error("hyb_delta_rule_batch: bad shape (dk must be 128, dv a multiple of 16)");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int key_dim = k_heads * HYB_DK;
    hyb_st_dispatch([&](auto tag) {
        using ST = decltype(tag);
        k_hyb_delta_rule_batch<ST><<<dim3((unsigned)v_heads, (unsigned)(v_dim / 16), (unsigned)rows), 128, 0, ctx->stream>>>(
            dptr<float>(x), dptr<float>(gb), dptr<unsigned long long>(states), dptr<float>(out), v_heads, v_heads / k_heads,
            channels, key_dim, 2 * key_dim, out_stride, v_dim);
    });
    return launch_status("hyb_delta_rule_batch");
}

atse_cuda_status atse_cuda_hyb_delta_rule(atse_cuda_ctx* ctx, uint64_t x, uint64_t gb, uint64_t state, uint64_t out,
                                          int32_t tokens, int32_t v_heads, int32_t k_heads, int32_t channels,
                                          int32_t v_dim, int32_t out_stride) {
    return atse_cuda_hyb_delta_rule_mode(ctx, x, gb, state, out, tokens, v_heads, k_heads, channels, v_dim, out_stride, 0);
}

uint64_t atse_cuda_hyb_attn_decode_scratch_bytes(int32_t heads, int32_t max_tokens) {
    return (uint64_t)((max_tokens + HYB_ASPLIT - 1) / HYB_ASPLIT) * (uint64_t)heads * HYB_APART * sizeof(float);
}

atse_cuda_status atse_cuda_hyb_attn_decode(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_cache, uint64_t v_cache,
                                           uint64_t positions, uint64_t out, uint64_t scratch, int32_t heads,
                                           int32_t kv_heads, int32_t head_dim, int32_t max_tokens, int32_t n_ctx) {
    ATSE_ENTER(ctx);
    if (head_dim != HYB_AHD || kv_heads <= 0 || heads % kv_heads || n_ctx <= 0 || n_ctx > max_tokens ||
        ((k_cache | v_cache) & 15) != 0) {
        set_error("hyb_attn_decode: head_dim 256, heads % kv_heads == 0, 16-byte aligned caches required");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int G = heads / kv_heads;
    const dim3 gs((unsigned)((n_ctx + HYB_ASPLIT - 1) / HYB_ASPLIT), (unsigned)kv_heads);
    const float scale = 1.0f / sqrtf((float)head_dim);
#define HYB_ATT(GG) k_hyb_attn_split<GG><<<gs, 128, 0, ctx->stream>>>(dptr<float>(q), dptr<__half>(k_cache),             \
        dptr<__half>(v_cache), dptr<int>(positions), dptr<float>(scratch), heads, max_tokens, scale)
    switch (G) {
        case 1: HYB_ATT(1); break;
        case 2: HYB_ATT(2); break;
        case 3: HYB_ATT(3); break;
        case 4: HYB_ATT(4); break;
        case 6: HYB_ATT(6); break;
        case 8: HYB_ATT(8); break;
        default: set_error("hyb_attn_decode: query heads per KV head must be 1, 2, 3, 4, 6 or 8");
                 return ATSE_CUDA_ERR_INVALID_ARG;
    }
#undef HYB_ATT
    atse_cuda_status s = launch_status("hyb_attn_split");
    if (s != ATSE_CUDA_OK) return s;
    k_hyb_attn_merge<<<(unsigned)heads, HYB_AHD, 0, ctx->stream>>>(dptr<float>(scratch), dptr<int>(positions),
                                                                  dptr<float>(out), heads);
    return launch_status("hyb_attn_merge");
}

atse_cuda_status atse_cuda_hyb_qk_rope_kv_batch(atse_cuda_ctx* ctx, uint64_t qg, uint64_t k, uint64_t v, uint64_t q_norm,
                                                uint64_t k_norm, uint64_t q_out, uint64_t k_tab, uint64_t v_tab,
                                                uint64_t positions, uint64_t caps, int32_t rows, int32_t heads, int32_t kv_heads,
                                                int32_t head_dim, int32_t rot_dim, int32_t max_tokens, float eps,
                                                float theta) {
    ATSE_ENTER(ctx);
    if (head_dim % 32 || head_dim > 1024 || rot_dim % 2 || rot_dim > head_dim || rows <= 0 || heads <= 0 ||
        kv_heads <= 0) {
        set_error("hyb_qk_rope_kv_batch: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_hyb_qk_rope_kv_batch<<<(unsigned)(rows * (heads + kv_heads)), head_dim, head_dim * sizeof(float), ctx->stream>>>(
        dptr<float>(qg), dptr<float>(k), dptr<float>(v), dptr<float>(q_norm), dptr<float>(k_norm), dptr<float>(q_out),
        dptr<unsigned long long>(k_tab), dptr<unsigned long long>(v_tab), dptr<int>(positions), dptr<int>(caps), heads,
        kv_heads, head_dim, rot_dim, max_tokens, eps, theta, hyb_yarn_tab(ctx, rot_dim), ctx->rope_mscale, hyb_rope_rows(ctx, positions));
    return launch_status("hyb_qk_rope_kv_batch");
}

atse_cuda_status atse_cuda_hyb_attn_decode_batch(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_tab, uint64_t v_tab,
                                                 uint64_t positions, uint64_t caps, uint64_t out, uint64_t scratch, int32_t rows,
                                                 int32_t heads, int32_t kv_heads, int32_t head_dim, int32_t max_tokens,
                                                 int32_t n_ctx) {
    ATSE_ENTER(ctx);
    if (head_dim != HYB_AHD || kv_heads <= 0 || heads % kv_heads || n_ctx <= 0 || n_ctx > max_tokens || rows <= 0 ||
        rows > 65535) {
        set_error("hyb_attn_decode_batch: head_dim 256, heads % kv_heads == 0, 1 <= n_ctx <= max_tokens");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int G = heads / kv_heads;
    const unsigned splits = (unsigned)((n_ctx + HYB_ASPLIT - 1) / HYB_ASPLIT);
    const size_t stride = (size_t)splits * heads * HYB_APART;
    const dim3 gs(splits, (unsigned)kv_heads, (unsigned)rows);
    const float scale = 1.0f / sqrtf((float)head_dim);
#define HYB_ATTB(GG) k_hyb_attn_split_batch<GG><<<gs, 128, 0, ctx->stream>>>(dptr<float>(q),                                   dptr<unsigned long long>(k_tab), dptr<unsigned long long>(v_tab), dptr<int>(positions), dptr<int>(caps), dptr<float>(scratch), stride, heads, max_tokens, scale)
    switch (G) {
        case 1: HYB_ATTB(1); break;
        case 2: HYB_ATTB(2); break;
        case 3: HYB_ATTB(3); break;
        case 4: HYB_ATTB(4); break;
        case 6: HYB_ATTB(6); break;
        case 8: HYB_ATTB(8); break;
        default: set_error("hyb_attn_decode_batch: query heads per KV head must be 1, 2, 3, 4, 6 or 8");
                 return ATSE_CUDA_ERR_INVALID_ARG;
    }
#undef HYB_ATTB
    atse_cuda_status s = launch_status("hyb_attn_split_batch");
    if (s != ATSE_CUDA_OK) return s;
    k_hyb_attn_merge_batch<<<dim3((unsigned)heads, (unsigned)rows), HYB_AHD, 0, ctx->stream>>>(
        dptr<float>(scratch), stride, dptr<int>(positions), dptr<float>(out), heads);
    return launch_status("hyb_attn_merge_batch");
}

atse_cuda_status atse_cuda_hyb_gated_norm(atse_cuda_ctx* ctx, uint64_t o, uint64_t z, uint64_t w, int32_t tokens,
                                          int32_t v_heads, int32_t v_dim, int32_t stride, float eps) {
    ATSE_ENTER(ctx);
    if (tokens <= 0 || v_heads <= 0 || v_dim % 32 || v_dim > 1024) {
        set_error("hyb_gated_norm: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_hyb_gated_norm<<<(unsigned)(tokens * v_heads), v_dim, 0, ctx->stream>>>(dptr<float>(o), dptr<float>(z),
                                                                              dptr<float>(w), v_heads, v_dim, stride, eps);
    return launch_status("hyb_gated_norm");
}

// ---- 8-bit KV cache for head_dim 256 (2026-12-05)

uint64_t atse_cuda_hyb_kv8_bytes(int32_t kv_heads, int32_t max_tokens, int32_t which) {
    if (kv_heads <= 0 || max_tokens <= 0) return 0;
    const uint64_t kh = (uint64_t)kv_heads, mt = (uint64_t)max_tokens;
    if (which == 0) return kh * mt * Q8HD + 2 * kh * q8_groups(max_tokens) * Q8HD * 4 + kh * Q8RG * Q8HD * 2;
    if (which == 1) return kh * mt * Q8HD + 2 * kh * mt * 4;
    return 0;
}

atse_cuda_status atse_cuda_hyb_qk_rope_kv8(atse_cuda_ctx* ctx, uint64_t qg, uint64_t k, uint64_t v, uint64_t q_norm,
                                           uint64_t k_norm, uint64_t q_out, uint64_t k_buf, uint64_t v_buf,
                                           uint64_t positions, int32_t tokens, int32_t heads, int32_t kv_heads,
                                           int32_t head_dim, int32_t rot_dim, int32_t max_tokens, float eps,
                                           float theta) {
    ATSE_ENTER(ctx);
    if (head_dim != Q8HD || rot_dim % 2 || rot_dim > head_dim || tokens <= 0 || heads <= 0 || kv_heads <= 0 ||
        max_tokens <= 0) {
        set_error("hyb_qk_rope_kv8: bad shape (head_dim 256)");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_hyb_qk_rope_kv<true><<<(unsigned)(tokens * (heads + kv_heads)), head_dim, head_dim * sizeof(float), ctx->stream>>>(
        dptr<float>(qg), dptr<float>(k), dptr<float>(v), dptr<float>(q_norm), dptr<float>(k_norm), dptr<float>(q_out),
        nullptr, nullptr, dptr<int>(positions), heads, kv_heads, head_dim, rot_dim, max_tokens, eps, theta,
        hyb_yarn_tab(ctx, rot_dim), ctx->rope_mscale, hyb_rope_rows(ctx, positions));
    atse_cuda_status st = launch_status("hyb_qk_rope_kv8 rope");
    if (st != ATSE_CUDA_OK) return st;
    const unsigned grid = (unsigned)(tokens * kv_heads);
    k_q8_close<<<grid, Q8HD, 0, ctx->stream>>>(dptr<float>(k), dptr<void>(k_buf), dptr<int>(positions), kv_heads,
                                                max_tokens);
    st = launch_status("hyb_qk_rope_kv8 close");
    if (st != ATSE_CUDA_OK) return st;
    k_q8_store<<<grid, Q8HD, 0, ctx->stream>>>(dptr<float>(k), dptr<float>(v), dptr<void>(k_buf), dptr<void>(v_buf),
                                                dptr<int>(positions), tokens, kv_heads, max_tokens);
    return launch_status("hyb_qk_rope_kv8 store");
}

// 2026-12-09 (hybrid_long.cu cache): q / k norm + partial RoPE only; q compact into q_out, the roped k written back into k
// (f32, in place) for atse_cuda_hyb_kvq_store. Same rope arithmetic as atse_cuda_hyb_qk_rope_kv8.
atse_cuda_status atse_cuda_hyb_qk_rope_kout(atse_cuda_ctx* ctx, uint64_t qg, uint64_t k, uint64_t q_norm,
                                            uint64_t k_norm, uint64_t q_out, uint64_t positions, int32_t tokens,
                                            int32_t heads, int32_t kv_heads, int32_t head_dim, int32_t rot_dim,
                                            float eps, float theta) {
    ATSE_ENTER(ctx);
    if (head_dim % 32 || head_dim > 1024 || rot_dim % 2 || rot_dim > head_dim || tokens <= 0 || heads <= 0 ||
        kv_heads <= 0) {
        set_error("hyb_qk_rope_kout: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_hyb_qk_rope_kv<true><<<(unsigned)(tokens * (heads + kv_heads)), head_dim, head_dim * sizeof(float), ctx->stream>>>(
        dptr<float>(qg), dptr<float>(k), nullptr, dptr<float>(q_norm), dptr<float>(k_norm), dptr<float>(q_out),
        nullptr, nullptr, dptr<int>(positions), heads, kv_heads, head_dim, rot_dim, 0, eps, theta,
        hyb_yarn_tab(ctx, rot_dim), ctx->rope_mscale, hyb_rope_rows(ctx, positions));
    return launch_status("hyb_qk_rope_kout");
}

atse_cuda_status atse_cuda_hyb_kv8_attn_decode(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_buf, uint64_t v_buf,
                                               uint64_t positions, uint64_t out, uint64_t scratch, int32_t heads,
                                               int32_t kv_heads, int32_t max_tokens, int32_t n_ctx) {
    ATSE_ENTER(ctx);
    if (kv_heads <= 0 || heads % kv_heads || n_ctx <= 0 || n_ctx > max_tokens) {
        set_error("hyb_kv8_attn_decode: heads % kv_heads == 0, 0 < n_ctx <= max_tokens required");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int G = heads / kv_heads;
    const dim3 gs((unsigned)((n_ctx + HYB_ASPLIT - 1) / HYB_ASPLIT), (unsigned)kv_heads);
    const float scale = 1.0f / sqrtf((float)Q8HD);
#define Q8_ATT(GG) k_q8_attn_split<GG><<<gs, 128, 0, ctx->stream>>>(dptr<float>(q), dptr<void>(k_buf),                  \
        dptr<void>(v_buf), dptr<int>(positions), dptr<float>(scratch), heads, kv_heads, max_tokens, scale)
    switch (G) {
        case 1: Q8_ATT(1); break;
        case 2: Q8_ATT(2); break;
        case 3: Q8_ATT(3); break;
        case 4: Q8_ATT(4); break;
        case 6: Q8_ATT(6); break;
        case 8: Q8_ATT(8); break;
        default: set_error("hyb_kv8_attn_decode: query heads per KV head must be 1, 2, 3, 4, 6 or 8");
                 return ATSE_CUDA_ERR_INVALID_ARG;
    }
#undef Q8_ATT
    atse_cuda_status s = launch_status("hyb_kv8_attn_split");
    if (s != ATSE_CUDA_OK) return s;
    k_hyb_attn_merge<<<(unsigned)heads, HYB_AHD, 0, ctx->stream>>>(dptr<float>(scratch), dptr<int>(positions),
                                                                  dptr<float>(out), heads);
    return launch_status("hyb_kv8_attn_merge");
}

atse_cuda_status atse_cuda_hyb_kv8_store_batch(atse_cuda_ctx* ctx, uint64_t k, uint64_t v, uint64_t k_tab, uint64_t v_tab,
                                               uint64_t positions, uint64_t caps, int32_t rows, int32_t kv_heads, int32_t max_tokens) {
    ATSE_ENTER(ctx);
    if (rows <= 0 || kv_heads <= 0 || max_tokens <= 0) {
        set_error("hyb_kv8_store_batch: bad shape");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const unsigned grid = (unsigned)(rows * kv_heads);
    k_q8_close_batch<<<grid, Q8HD, 0, ctx->stream>>>(dptr<float>(k), dptr<unsigned long long>(k_tab), dptr<int>(positions),
                                                      dptr<int>(caps), kv_heads, max_tokens);
    atse_cuda_status st = launch_status("hyb_kv8_store_batch close");
    if (st != ATSE_CUDA_OK) return st;
    k_q8_store_batch<<<grid, Q8HD, 0, ctx->stream>>>(dptr<float>(k), dptr<float>(v), dptr<unsigned long long>(k_tab),
                                                      dptr<unsigned long long>(v_tab), dptr<int>(positions),
                                                      dptr<int>(caps), kv_heads, max_tokens);
    return launch_status("hyb_kv8_store_batch store");
}

atse_cuda_status atse_cuda_hyb_kv8_attn_decode_batch(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_tab, uint64_t v_tab,
                                                     uint64_t positions, uint64_t caps, uint64_t out, uint64_t scratch, int32_t rows,
                                                     int32_t heads, int32_t kv_heads, int32_t max_tokens, int32_t n_ctx) {
    ATSE_ENTER(ctx);
    if (kv_heads <= 0 || heads % kv_heads || n_ctx <= 0 || n_ctx > max_tokens || rows <= 0 || rows > 65535) {
        set_error("hyb_kv8_attn_decode_batch: heads % kv_heads == 0, 0 < n_ctx <= max_tokens required");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int G = heads / kv_heads;
    const unsigned splits = (unsigned)((n_ctx + HYB_ASPLIT - 1) / HYB_ASPLIT);
    const size_t stride = (size_t)splits * heads * HYB_APART;
    const dim3 gs(splits, (unsigned)kv_heads, (unsigned)rows);
    const float scale = 1.0f / sqrtf((float)Q8HD);
#define Q8_ATTB(GG) k_q8_attn_split_batch<GG><<<gs, 128, 0, ctx->stream>>>(dptr<float>(q),                                      dptr<unsigned long long>(k_tab), dptr<unsigned long long>(v_tab), dptr<int>(positions), dptr<int>(caps), dptr<float>(scratch), stride, heads, kv_heads, max_tokens, scale)
    switch (G) {
        case 1: Q8_ATTB(1); break;
        case 2: Q8_ATTB(2); break;
        case 3: Q8_ATTB(3); break;
        case 4: Q8_ATTB(4); break;
        case 6: Q8_ATTB(6); break;
        case 8: Q8_ATTB(8); break;
        default: set_error("hyb_kv8_attn_decode_batch: query heads per KV head must be 1, 2, 3, 4, 6 or 8");
                 return ATSE_CUDA_ERR_INVALID_ARG;
    }
#undef Q8_ATTB
    atse_cuda_status s = launch_status("hyb_kv8_attn_split_batch");
    if (s != ATSE_CUDA_OK) return s;
    k_hyb_attn_merge_batch<<<dim3((unsigned)heads, (unsigned)rows), HYB_AHD, 0, ctx->stream>>>(
        dptr<float>(scratch), stride, dptr<int>(positions), dptr<float>(out), heads);
    return launch_status("hyb_kv8_attn_merge_batch");
}

atse_cuda_status atse_cuda_hyb_kv8_dequant(atse_cuda_ctx* ctx, uint64_t k_buf, uint64_t v_buf, uint64_t k_out,
                                           uint64_t v_out, int32_t kv_heads, int32_t max_tokens, int32_t out_tokens,
                                           int32_t n_ctx) {
    ATSE_ENTER(ctx);
    if (kv_heads <= 0 || max_tokens <= 0 || n_ctx <= 0 || n_ctx > max_tokens || out_tokens < n_ctx) {
        set_error("hyb_kv8_dequant: bad arguments");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_q8_dequant<<<dim3((unsigned)n_ctx, (unsigned)kv_heads), Q8HD, 0, ctx->stream>>>(
        dptr<void>(k_buf), dptr<void>(v_buf), dptr<__half>(k_out), dptr<__half>(v_out), kv_heads, max_tokens, out_tokens,
        n_ctx);
    return launch_status("hyb_kv8_dequant");
}

atse_cuda_status atse_cuda_hyb_kv8_reopen(atse_cuda_ctx* ctx, uint64_t k_buf, int32_t kv_heads, int32_t max_tokens,
                                          int32_t group) {
    ATSE_ENTER(ctx);
    if (kv_heads <= 0 || max_tokens <= 0 || group < 0 || (uint64_t)group >= q8_groups(max_tokens)) {
        set_error("hyb_kv8_reopen: bad arguments");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_q8_reopen<<<kv_heads, Q8HD, 0, ctx->stream>>>(dptr<void>(k_buf), kv_heads, max_tokens, group);
    return launch_status("hyb_kv8_reopen");
}

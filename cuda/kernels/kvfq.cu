// KV compression emulation (2026-11-28 evening; optional symbol atse_cuda_kv_fakequant; engine switch ATSE_KV_FQ).
// Quantize-dequantize in place in the f16 cache, right after the KV store of a layer: the attention then reads exactly
// the values a compressed cache would give back, so the quality of a scheme is measured on the real engine before its
// packed storage exists. Kept in its own translation unit so ops.cu compiles exactly as before: added to ops.cu, it
// changed the sm_120 code of the untouched k_attn_flash (11-28, cuobjdump).
// Shared formulas (also the reference for the packed kernels to come):
//   sym : s = amax / qmax (qmax = 2^(b-1) - 1), x' = clamp(rn(x / s), -qmax, qmax) * s
//   asym: s = (hi - lo) / (2^b - 1), x' = lo + clamp(rn((x - lo) / s), 0, 2^b - 1) * s
// (sym with b = 8 and one group per row is the ATSE_KV8 row scheme of k_kv_store8, for calibration.)
#include <cuda_fp16.h>
#include <cstdlib>
#include <string>

#include "../src/context.hpp"

using atse::cuda::dptr;
using atse::cuda::launch_status;
using atse::cuda::set_error;

namespace {

bool kv8_env() {
    static const bool v = [] { const char* s = getenv("ATSE_KV8"); return s && s[0] == '1'; }();
    return v;
}

__device__ __forceinline__ float fq_value(float x, float lo, float hi, int bits, bool asym) {
    if (asym) {
        const float qm = (float)((1 << bits) - 1), s = (hi - lo) / qm;
        if (!(s > 0.f)) return lo;
        return lo + fminf(fmaxf(rintf((x - lo) / s), 0.f), qm) * s;
    }
    const float qm = (float)((1 << (bits - 1)) - 1), a = fmaxf(fabsf(lo), fabsf(hi)), s = a / qm;
    if (!(s > 0.f)) return 0.f;
    return fminf(fmaxf(rintf(x / s), -qm), qm) * s;
}

// Non-uniform levels (2026-11-29, flag FQ_NUQ): the Lloyd-Max levels of a unit Gaussian (positive half; symmetric),
// scaled per group by sigma around mu (sym: mu = 0, sigma = rms; asym: mu = mean, sigma = std). 2..4 bits.
__constant__ float c_lm2[2] = {0.4528f, 1.5104f};
__constant__ float c_lm3[4] = {0.2451f, 0.7560f, 1.3439f, 2.1520f};
__constant__ float c_lm4[8] = {0.1284f, 0.3881f, 0.6568f, 0.9424f, 1.2562f, 1.6180f, 2.0690f, 2.7326f};

__device__ __forceinline__ float nuq_value(float x, float mu, float sigma, int bits) {
    if (!(sigma > 0.f)) return mu;
    const float* lv = bits == 2 ? c_lm2 : bits == 3 ? c_lm3 : c_lm4;
    const int n = 1 << (bits - 1);
    const float z = fabsf(x - mu) / sigma;
    int k = 0;
    for (int i = 1; i < n; i++)
        if (z > 0.5f * (lv[i - 1] + lv[i])) k = i;
    return mu + copysignf(lv[k] * sigma, x - mu);
}

// Flags (2026-11-29): FQ_ROT_K / FQ_ROT_V = randomized Hadamard rotation of each row over head_dim before quantizing
// (x -> H D x / sqrt(d), D = fixed +-1 signs), un-rotated after: the cache then holds what a rotated cache returns once
// q is rotated the same way (q.k is invariant) and V is un-rotated after attention. FQ_NUQ = nuq_value levels instead
// of uniform steps (rows only). FQ_PRE = K per channel quantized before RoPE (un-RoPE, quantize, re-RoPE; unscaled
// RoPE only).
constexpr int FQ_ROT_K = 1, FQ_ROT_V = 2, FQ_NUQ = 4, FQ_PRE = 8;
#define kNegInf __int_as_float(0xff800000)
#define kPosInf __int_as_float(0x7f800000)

__device__ __forceinline__ float rot_sign(int d) { return (__popc((unsigned)d * 0x2545F491u) & 1) ? -1.f : 1.f; }

// In-place normalized Walsh-Hadamard transform of sv[0..n) (n = blockDim.x, a power of 2; all threads call it).
// Self-inverse.
__device__ void fwht(float* sv, int n, int d) {
    for (int len = 1; len < n; len <<= 1) {
        if (!(d & len)) {
            const float a = sv[d], b = sv[d + len];
            sv[d] = a + b;
            sv[d + len] = a - b;
        }
        __syncthreads();
    }
    sv[d] *= rsqrtf((float)n);
    __syncthreads();
}

// Rows: the row of position pos[t] - resid of every head, groups of `group` consecutive values (group divides head_dim).
// grid: tokens * kv_heads, block: head_dim. Called for V, and for K in row mode.
__global__ void k_kv_fq_rows(__half* c, const int* pos, int kv_heads, int head_dim, int max_tokens, int bits, int group,
                             int resid, int asym, int rot, int nuq) {
    __shared__ float sv[1024];
    __shared__ float slo[1024], shi[1024];
    const int t = blockIdx.x / kv_heads, h = blockIdx.x % kv_heads, d = threadIdx.x;
    const int p = pos[t] - resid;
    if (p < 0) return;   // block-uniform
    __half* row = c + ((uint64_t)h * max_tokens + p) * head_dim;
    sv[d] = __half2float(row[d]) * (rot ? rot_sign(d) : 1.f);
    __syncthreads();
    if (rot) fwht(sv, head_dim, d);
    if (d % group == 0) {
        if (nuq) {   // slo = mu, shi = sigma
            float s1 = 0.f, s2 = 0.f;
            for (int i = 0; i < group; i++) { s1 += sv[d + i]; s2 += sv[d + i] * sv[d + i]; }
            const float mu = asym ? s1 / group : 0.f;
            slo[d / group] = mu;
            shi[d / group] = sqrtf(fmaxf(s2 / group - mu * mu, 0.f));
        } else {
            float lo = sv[d], hi = sv[d];
            for (int i = 1; i < group; i++) { lo = fminf(lo, sv[d + i]); hi = fmaxf(hi, sv[d + i]); }
            slo[d / group] = lo;
            shi[d / group] = hi;
        }
    }
    __syncthreads();
    const float x = nuq ? nuq_value(sv[d], slo[d / group], shi[d / group], bits)
                        : fq_value(sv[d], slo[d / group], shi[d / group], bits, asym != 0);
    if (!rot) { row[d] = __float2half(x); return; }   // block-uniform
    __syncthreads();
    sv[d] = x;
    __syncthreads();
    fwht(sv, head_dim, d);
    row[d] = __float2half(sv[d] * rot_sign(d));
}

// K per channel over token groups: when position e = pos[t] - resid closes a group ((e + 1) % group == 0), each
// channel of positions e - group + 1 .. e is quantized with its own range. grid: tokens * kv_heads, block: head_dim
// (one channel per thread; consecutive threads read consecutive halves).
__global__ void k_kv_fq_kchan(__half* c, const int* pos, int kv_heads, int head_dim, int max_tokens, int bits, int group,
                              int resid, int asym) {
    const int t = blockIdx.x / kv_heads, h = blockIdx.x % kv_heads, d = threadIdx.x;
    const int e = pos[t] - resid;
    if (e < 0 || (e + 1) % group != 0) return;   // block-uniform
    __half* base = c + ((uint64_t)h * max_tokens + (e - group + 1)) * head_dim + d;
    float lo = __half2float(base[0]), hi = lo;
    for (int i = 1; i < group; i++) {
        const float x = __half2float(base[(uint64_t)i * head_dim]);
        lo = fminf(lo, x);
        hi = fmaxf(hi, x);
    }
    for (int i = 0; i < group; i++) {
        __half* a = base + (uint64_t)i * head_dim;
        *a = __float2half(fq_value(__half2float(*a), lo, hi, bits, asym != 0));
    }
}

// K per channel before RoPE (flag FQ_PRE): as k_kv_fq_kchan, on the un-RoPE'd values (the inverse of k_rope's unscaled
// rotation, same angle formula), re-RoPE'd after. Thread d < head_dim / 2 writes channels d and d + head_dim / 2.
__global__ void k_kv_fq_kchan_pre(__half* c, const int* pos, int kv_heads, int head_dim, int max_tokens, int bits,
                                  int group, int resid, int asym, float theta) {
    __shared__ float slo[1024], shi[1024];
    const int t = blockIdx.x / kv_heads, h = blockIdx.x % kv_heads, d = threadIdx.x, half = head_dim / 2;
    const int e = pos[t] - resid;
    if (e < 0 || (e + 1) % group != 0) return;   // block-uniform
    const int p0 = e - group + 1, j = d < half ? d : d - half;
    const float inv_freq = 1.0f / powf(theta, (2.0f * j) / head_dim);
    __half* base = c + ((uint64_t)h * max_tokens + p0) * head_dim;
    float lo = kPosInf, hi = kNegInf;
    for (int i = 0; i < group; i++) {
        const float ang = (float)(p0 + i) * inv_freq, cs = cosf(ang), sn = sinf(ang);
        const float a = __half2float(base[(uint64_t)i * head_dim + j]);
        const float b = __half2float(base[(uint64_t)i * head_dim + j + half]);
        const float u = d < half ? a * cs + b * sn : b * cs - a * sn;
        lo = fminf(lo, u);
        hi = fmaxf(hi, u);
    }
    slo[d] = lo;
    shi[d] = hi;
    __syncthreads();
    if (d >= half) return;
    for (int i = 0; i < group; i++) {
        const float ang = (float)(p0 + i) * inv_freq, cs = cosf(ang), sn = sinf(ang);
        __half* r = base + (uint64_t)i * head_dim;
        const float a = __half2float(r[d]), b = __half2float(r[d + half]);
        const float ua = fq_value(a * cs + b * sn, slo[d], shi[d], bits, asym != 0);
        const float ub = fq_value(b * cs - a * sn, slo[d + half], shi[d + half], bits, asym != 0);
        r[d] = __float2half(ua * cs - ub * sn);
        r[d + half] = __float2half(ub * cs + ua * sn);
    }
}

}  // namespace

extern "C" {

// See k_kv_fq_rows / k_kv_fq_kchan. f16 cache only (not with ATSE_KV8). k_mode 0 = K untouched, 1 = rows (k_group values
// per group), 2 = per channel over k_group tokens; v_bits 0 = V untouched. resid: the newest `resid` positions stay
// f16 (they are quantized when position + resid is stored). Positions are expected to be stored once each in
// increasing order (a fresh or extended sequence); a position stored again after a truncate is quantized again, which
// is idempotent up to f16 rounding for the symmetric scheme. flags (2026-11-29): FQ_* above; rope_theta for FQ_PRE.
atse_cuda_status atse_cuda_kv_fakequant(atse_cuda_ctx* ctx, uint64_t k_cache, uint64_t v_cache, uint64_t positions,
                                        int32_t tokens, int32_t kv_heads, int32_t head_dim, int32_t max_tokens,
                                        int32_t k_mode, int32_t k_bits, int32_t k_group, int32_t v_bits, int32_t v_group,
                                        int32_t resid, int32_t asym, int32_t flags, float rope_theta) {
    ATSE_ENTER(ctx);
    auto okb = [](int b) { return b >= 2 && b <= 8; };
    const bool nuq = (flags & FQ_NUQ) != 0;
    if (tokens <= 0 || kv_heads <= 0 || head_dim <= 0 || head_dim > 1024 || max_tokens <= 0 || resid < 0 ||
        k_mode < 0 || k_mode > 2 || (k_mode && !okb(k_bits)) || (v_bits && !okb(v_bits)) ||
        (k_mode == 1 && (k_group <= 0 || head_dim % k_group)) || (k_mode == 2 && (k_group <= 0 || k_group > max_tokens)) ||
        (v_bits && (v_group <= 0 || head_dim % v_group)) || (flags & ~15) ||
        ((flags & (FQ_ROT_K | FQ_ROT_V)) && (head_dim & (head_dim - 1))) || ((flags & FQ_ROT_K) && k_mode != 1) ||
        ((flags & FQ_ROT_V) && !v_bits) || (nuq && (k_mode == 2 || (k_mode && k_bits > 4) || v_bits > 4)) ||
        ((flags & FQ_PRE) && (k_mode != 2 || head_dim % 2 || !(rope_theta > 0.f)))) {
        set_error("kv_fakequant: bad arguments");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (kv8_env()) { set_error("kv_fakequant: needs the f16 cache (not ATSE_KV8)"); return ATSE_CUDA_ERR_INVALID_ARG; }
    if ((flags & FQ_PRE) && ctx->rope_inv_freq) {
        set_error("kv_fakequant: pre-RoPE K needs unscaled RoPE");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const unsigned grid = (unsigned)(tokens * kv_heads);
    if (k_mode == 1)
        k_kv_fq_rows<<<grid, head_dim, 0, ctx->stream>>>(dptr<__half>(k_cache), dptr<int>(positions), kv_heads, head_dim,
                                                         max_tokens, k_bits, k_group, resid, asym,
                                                         (flags & FQ_ROT_K) ? 1 : 0, nuq ? 1 : 0);
    else if (k_mode == 2 && (flags & FQ_PRE))
        k_kv_fq_kchan_pre<<<grid, head_dim, 0, ctx->stream>>>(dptr<__half>(k_cache), dptr<int>(positions), kv_heads,
                                                              head_dim, max_tokens, k_bits, k_group, resid, asym,
                                                              rope_theta);
    else if (k_mode == 2)
        k_kv_fq_kchan<<<grid, head_dim, 0, ctx->stream>>>(dptr<__half>(k_cache), dptr<int>(positions), kv_heads, head_dim,
                                                          max_tokens, k_bits, k_group, resid, asym);
    if (v_bits)
        k_kv_fq_rows<<<grid, head_dim, 0, ctx->stream>>>(dptr<__half>(v_cache), dptr<int>(positions), kv_heads, head_dim,
                                                         max_tokens, v_bits, v_group, resid, asym,
                                                         (flags & FQ_ROT_V) ? 1 : 0, nuq ? 1 : 0);
    return launch_status("kv_fakequant");
}

}  // extern "C"

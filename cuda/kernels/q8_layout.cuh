// Layout of the 8-bit KV cache for head_dim 256, shared by hybrid.cu and hc.cu (include inside a namespace).
#pragma once
// ---- 8-bit KV cache for head_dim 256 (2026-12-05; the scheme of kvc8.cu for head_dim 128, which stays
// unchanged): K 8-bit asymmetric per channel over groups of 128 positions (lo = min, s = (max - min) / 255), quantized
// when the group's last position is stored, its rows f16 in a ring until then (12-24: 256 rows,
// two groups, so a step that crosses into the next group leaves the rows of the older one alone); V 8-bit asymmetric per row over
// its 256 values. Inputs are rounded to f16 first, as the f16 cache would hold them. Dequantized value: lo + code * s.
constexpr int Q8HD = 256, Q8GT = 128, Q8RG = 2 * Q8GT;
struct Q8KLayout {
    uint8_t* codes;   // [kv_heads][max_tokens][256]
    float* lo;        // [kv_heads][groups][256]
    float* s;         // [kv_heads][groups][256]
    __half* ring;     // [kv_heads][Q8RG][256]: row = position % Q8RG
};
__host__ __device__ inline uint64_t q8_groups(int max_tokens) { return (uint64_t)(max_tokens + Q8GT - 1) / Q8GT; }
__device__ inline Q8KLayout q8_klayout(const void* base, int kv_heads, int max_tokens) {
    uint8_t* b = reinterpret_cast<uint8_t*>(const_cast<void*>(base));
    const uint64_t nc = (uint64_t)kv_heads * max_tokens * Q8HD, np = (uint64_t)kv_heads * q8_groups(max_tokens) * Q8HD;
    Q8KLayout L;
    L.codes = b;
    L.lo = reinterpret_cast<float*>(b + nc);
    L.s = L.lo + np;
    L.ring = reinterpret_cast<__half*>(L.s + np);
    return L;
}
// V: per-row lo / s after the codes
__device__ inline float* q8_vlo(const void* vbuf, int kv_heads, int max_tokens) {
    return reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(const_cast<void*>(vbuf)) + (uint64_t)kv_heads * max_tokens * Q8HD);
}
__device__ __forceinline__ float q8_h16(float x) { return __half2float(__float2half(x)); }
__device__ __forceinline__ uint8_t q8_code(float x, float lo, float s) {
    if (!(s > 0.f)) return 0;
    return (uint8_t)fminf(fmaxf(rintf((x - lo) / s), 0.f), 255.f);
}
// f16 ring row of head h and position pp
__device__ __forceinline__ __half* q8_ring(const Q8KLayout& L, int h, int pp) {
    return L.ring + ((uint64_t)h * Q8RG + pp % Q8RG) * Q8HD;
}

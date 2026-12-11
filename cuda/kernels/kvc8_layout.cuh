// Layout of the 8-bit per-channel-K KV cache (ATSE_KVC8; 2026-11-29), shared by kvc8.cu (store, decode attention,
// dequant) and flash_tc.cu (tensor-core prefill reading the cache directly, 2026-11-30).
// K buffer of a layer (G = ceil(max_tokens / 128)): u8 codes [kv_heads][max_tokens][128], f32 lo [kv_heads][G][128],
// f32 s [kv_heads][G][128], f16 ring [kv_heads][128][128] (row p % 128: the open group).
// V buffer: u8 codes [kv_heads][max_tokens][128], f32 lo [kv_heads][max_tokens], f32 s [kv_heads][max_tokens].
// Dequantized value: lo + code * s (written exactly so in every kernel: same rounding everywhere).
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

namespace kvc8 {

constexpr int HD = 128, GT = 128;

struct KLayout {
    uint8_t* codes;
    float* lo;
    float* s;
    __half* ring;
};

__host__ __device__ inline uint64_t groups_of(int max_tokens) { return (uint64_t)(max_tokens + GT - 1) / GT; }

__device__ inline KLayout k_layout(void* base, int kv_heads, int max_tokens) {
    uint8_t* b = reinterpret_cast<uint8_t*>(base);
    const uint64_t nc = (uint64_t)kv_heads * max_tokens * HD, np = (uint64_t)kv_heads * groups_of(max_tokens) * HD;
    KLayout L;
    L.codes = b;
    L.lo = reinterpret_cast<float*>(b + nc);
    L.s = L.lo + np;
    L.ring = reinterpret_cast<__half*>(L.s + np);
    return L;
}

// V rows' parameters: lo and s of row (h, p) = vlo[row], vs[row], row = h * max_tokens + p.
__device__ inline const float* v_lo(const void* vbuf, int kv_heads, int max_tokens) {
    return reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(vbuf) + (uint64_t)kv_heads * max_tokens * HD);
}

}  // namespace kvc8

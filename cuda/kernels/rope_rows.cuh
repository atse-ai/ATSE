// 12-24 (atse_cuda_hyb_rope_rows): rotary position of angle j of row t: the slot, or one of the row's three positions (time, row
// and column of a picture; text has the same number three times).
#pragma once
#include "../src/context.hpp"

struct RopeRows { const int* r; int sh, sw; };
__device__ __forceinline__ int rope_at(const RopeRows& m, const int* pos, int t, int j) {
    if (!m.r) return pos[t];
    const int a = j % 3;
    return m.r[t * 3 + (a == 1 && j < 3 * m.sh ? 1 : a == 2 && j < 3 * m.sw ? 2 : 0)];
}
static inline RopeRows hyb_rope_rows(const atse_cuda_ctx* ctx, uint64_t positions) {
    const int* r = ctx->rope_rows3;
    return {r ? r + 3 * (atse::cuda::dptr<int>(positions) - ctx->rope_pos) : nullptr, ctx->rope_sh, ctx->rope_sw};
}

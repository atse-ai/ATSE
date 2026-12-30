// 12-24: gate / up / down of a prompt piece's routed experts (included by nra.cu after the expert kernels). k_moe_gu_gemm read
// weights and activations from global memory 32 columns at a time and waited for them at every step: ~10 % of what the tensor
// cores can do. Here a block of 128 rows x 64 slots takes 128 columns per step through shared memory (cp.async, the next
// step's data in flight while this one is computed). Same int8 values and scales; the float sums group differently.
// Expert formats: NRA b3 / b4, 5-bit (even and uneven levels), 12-27: the 4-bit dot trellis (rounded to 8 bits). 6-bit and bf16 experts stay with moe_gemm_rows.
#pragma once

static_assert(MOE_GT == 64, "the sort's tiles are this kernel's");
constexpr int MTC_R = 128, MTC_N = 64, MTC_NT = 256;   // rows, slots, threads (a warp: 16 rows x 64 slots)
constexpr int MTC_XS = 36, MTC_WS = 20;                // words per slot (128 int8, 4 scales) and per row (80 bytes) in shared memory

__device__ __forceinline__ bool mtc_takes(int bits) { return bits == 3 || (bits & 15) == 4 || moe_is5(bits); }

__device__ __forceinline__ void mtc_cp16(void* s, const void* g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t)__cvta_generic_to_shared(s)), "l"(g));
#endif
}

// weights 4 c .. 4 c + 3 of 32-block b of a row's step, from shared memory (moe_w4)
__device__ __forceinline__ uint32_t mtc_w4(int bits, const uint32_t* r, int b, int c, const uint32_t t[4]) {
    if (bits == MOE_DOT4) {                                // 12-bit windows, two words at the ends of a pair
        const uint32_t *q = r + b * 4, a = q[c >> 1], v = c & 1 ? __funnelshift_r(a, q[((c >> 1) + 1) & 3], 16) : a;
        return __byte_perm(__byte_perm(dot_8<false>(v & 0xFFFu, 0u, 0), dot_8<false>((v >> 4) & 0xFFFu, 0u, 1), 0x0051u),
                           __byte_perm(dot_8<false>((v >> 8) & 0xFFFu, 0u, 2), dot_8<false>((v >> 12) & 0xFFFu, 0u, 3), 0x0051u), 0x5410u);
    }
    if (bits == 5) {
        const uint32_t* q = r + b * 5;
        return (uint32_t)q5_four(q[c & 3] >> (c & 4), q[4] >> (4 * c));
    }
    if (bits == 21) return (uint32_t)q5u_four(r[b * 5 + (c >> 1)] >> (16 * (c & 1)), r[b * 5 + 4] >> (4 * c));
    if (bits == 4) return (uint32_t)lut16(r[b * 4 + (c >> 1)] >> (16 * (c & 1)), t[0], t[1], t[2], t[3]);
    const int bit = 12 * c, wi = bit >> 5;
    const uint32_t* q = r + b * 3;
    return __byte_perm(t[0], t[1], b3_spread(__funnelshift_r(q[wi], wi < 2 ? q[wi + 1] : 0u, (unsigned)(bit & 31)) & 0xFFFu));
}

__device__ __forceinline__ void mtc_rows(int bits, int sgsh, uint64_t wptr, uint64_t aptr, int rows, int K, int kind, int group,
                                         int gshift, const int* __restrict__ perm, int4 td, const int8_t* __restrict__ xin,
                                         size_t xstride, float* __restrict__ y, size_t ystride, int blk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint32_t sx[2][MTC_N * MTC_XS];
    __shared__ __align__(16) uint32_t sw[2][MTC_R * MTC_WS];
    __shared__ float ws[2][MTC_R][4];
    __shared__ float mt[16];
    __shared__ int sl[MTC_N];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    const bool q5 = moe_plain(bits), ssfg = kind == NRA_SSFG;
    const int n = td.z, i0 = blk * MTC_R, nr = min(MTC_R, rows - i0), steps = K / 128;
    const float* aux = reinterpret_cast<const float*>(aptr);
    uint32_t t[4] = {0, 0, 0, 0};
    float tphi = 1.f;
    if (bits == MOE_DOT4) moe_dot_tables(aux + rows + K, tphi, mt);
    else if (!q5) moe_tables(aux + rows + K, bits, ssfg, t, tphi, mt);
    if (tid < n) sl[tid] = perm[td.y + tid];
    __syncthreads();
    const int rb = moe_is5(bits) ? 80 : (bits & 15) * 16;                                   // bytes of a row per step
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(wptr) + (size_t)i0 * (K / 128) * rb;
    const uint32_t* mods = reinterpret_cast<const uint32_t*>(wptr) + (size_t)rows * (K / 128) * (rb / 4);
    const int mpr = ssfg ? ((K / group) * 4 + 31) / 32 : 0;
    // 16-byte pieces: 8 + 1 per slot, rb / 16 per row
    const int nx = n * 9, nw = nr * (rb / 16);
    float wn[2] = {0.f, 0.f};
    auto load = [&](int u, int p) {
        for (int c = tid; c < nx; c += MTC_NT) {
            const int j = c / 9, o = c - j * 9;
            const int8_t* x = xin + (size_t)sl[j] * xstride;
            mtc_cp16(&sx[u][j * MTC_XS + o * 4], o < 8 ? x + p * 128 + o * 16 : x + K + p * 16);
        }
        for (int c = tid; c < nw; c += MTC_NT) {
            const int j = c / (rb / 16), o = c - j * (rb / 16);
            mtc_cp16(&sw[u][j * MTC_WS + o * 4], wp + ((size_t)j * (K / 128) + p) * rb + o * 16);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    // scale of (row, 32-block) pair e of this thread for step p
    auto scale = [&](int p, int e) {
        const int c = tid + e * MTC_NT, r = c >> 2, b = p * 4 + (c & 3), i = i0 + r;
        if (r >= nr) return 0.f;
        const __half* sc = reinterpret_cast<const __half*>(aptr);
        if (q5) return moe_scale(sc, rows, K, sgsh, i, b);
        const float m = ssfg ? mt[getbits(mods + (size_t)i * mpr, gshift >= 0 ? (b >> gshift) : (b * 32) / group, 4)] : 1.f;
        return m * tphi * __ldg(aux + i);
    };
    auto put = [&](int u) {
#pragma unroll
        for (int e = 0; e < 2; ++e) { const int c = tid + e * MTC_NT; ws[u][c >> 2][c & 3] = wn[e]; }
    };
    float acc[MTC_N / 8][4] = {};
    load(0, 0);
    wn[0] = scale(0, 0); wn[1] = scale(0, 1);
    put(0);
    const int mr = warp * 16;                                                        // the warp's first row
    for (int p = 0; p < steps; ++p) {
        const int u = p & 1;
        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();                                                             // step p complete; nobody reads u ^ 1
        const bool more = p + 1 < steps;
        if (more) load(u ^ 1, p + 1);
        if (mr < nr) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t *r0 = &sw[u][(mr + g) * MTC_WS], *r1 = &sw[u][(mr + g + 8) * MTC_WS];
                const uint32_t a0 = mtc_w4(bits, r0, b, q, t), a1 = mtc_w4(bits, r1, b, q, t),
                               a2 = mtc_w4(bits, r0, b, q + 4, t), a3 = mtc_w4(bits, r1, b, q + 4, t);
                const float w0 = ws[u][mr + g][b], w1 = ws[u][mr + g + 8][b];
#pragma unroll
                for (int h = 0; h < MTC_N / 8; ++h) {
                    if (h * 8 >= n) break;
                    const uint32_t* x = &sx[u][(h * 8 + g) * MTC_XS + b * 8 + q];
                    const float x0 = __uint_as_float(sx[u][(h * 8 + 2 * q) * MTC_XS + 32 + b]),
                                x1 = __uint_as_float(sx[u][(h * 8 + 2 * q + 1) * MTC_XS + 32 + b]);
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                                 "{%0,%1,%2,%3};\n"
                                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x[0]), "r"(x[4]));
                    acc[h][0] += w0 * x0 * (float)d0; acc[h][1] += w0 * x1 * (float)d1;
                    acc[h][2] += w1 * x0 * (float)d2; acc[h][3] += w1 * x1 * (float)d3;
                }
            }
        }
        if (more) { wn[0] = scale(p + 1, 0); wn[1] = scale(p + 1, 1); }
        __syncthreads();                                                             // everyone has read step p's scales of u ^ 1's slot
        if (more) put(u ^ 1);
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int r = mr + g + 8 * e;
        if (r >= nr) continue;
#pragma unroll
        for (int h = 0; h < MTC_N / 8; ++h) {
            const int s0 = h * 8 + 2 * q;
            if (s0 < n) y[(size_t)sl[s0] * ystride + i0 + r] = acc[h][2 * e];
            if (s0 + 1 < n) y[(size_t)sl[s0 + 1] * ystride + i0 + r] = acc[h][2 * e + 1];
        }
    }
#endif
}

// grid (2 * I / 128, tiles)
__global__ void __launch_bounds__(MTC_NT) k_moe_gu_tc(const MoeExp* __restrict__ tab, const int* __restrict__ perm,
                                                      const int4* __restrict__ tiles, const int* __restrict__ ntiles,
                                                      const int8_t* __restrict__ xq, float* __restrict__ gu, int H, int I, int kind,
                                                      int group, int gshift) {
    if ((int)blockIdx.y >= *ntiles) return;
    const int4 td = tiles[blockIdx.y];
    const MoeExp ex = tab[td.x];
    const int bits = moe_gu_bits(ex.bits), nb = I / MTC_R, part = (int)blockIdx.x >= nb;
    if (!mtc_takes(bits)) return;
    const size_t P = (size_t)H + H / 8;
    mtc_rows(bits, moe_gu_gsh(ex.bits), part ? ex.uw : ex.gw, part ? ex.ua : ex.ga, I, H, kind, group, gshift, perm, td,
             xq + (moe_is5(bits) ? 0 : part) * P, 2 * P, gu + part * I, 2 * (size_t)I, blockIdx.x - part * nb);
}

// grid (H / 128, tiles)
__global__ void __launch_bounds__(MTC_NT) k_moe_down_tc(const MoeExp* __restrict__ tab, const int* __restrict__ perm,
                                                        const int4* __restrict__ tiles, const int* __restrict__ ntiles,
                                                        const int8_t* __restrict__ hq, float* __restrict__ ys, int H, int I, int kind,
                                                        int group, int gshift) {
    if ((int)blockIdx.y >= *ntiles) return;
    const int4 td = tiles[blockIdx.y];
    const MoeExp ex = tab[td.x];
    const int bits = moe_down_bits(ex.bits);
    if (!mtc_takes(bits)) return;
    mtc_rows(bits, moe_down_gsh(ex.bits), ex.dw, ex.da, H, I, kind, group, gshift, perm, td, hq, (size_t)I + I / 8, ys, (size_t)H,
             blockIdx.x);
}

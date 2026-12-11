// MMQ rewrite working copy (made 2026-11-30; opt-in, not the default path).
//
// Included from nra.cu right after k_nra_mmq_b4c (uses NraView, lut16 / lut32, spread4, getbits, cp_async16, MMQ_*
// and MMQC_LQ from there). Opt-in only: ATSE_MMQ_WM=3b launches k_nra_mmq_v3, ATSE_MMQ_WM=3 k_nra_mmq_pc (below);
// the original kernel in nra.cu is untouched, so the default path does not change.
// Written 2026-11-30 late WITHOUT compiling (the user's GPU / CPU were in use): first build = step 1 of
// MMQ_REWRITE_STEPS.md / NEXT_SESSION_1201.md.
//
// k_nra_mmq_v3: verbatim copy of k_nra_mmq_b4c (commit b4eda62), renamed.
//
template <int WM, bool P5, bool SA = false, bool TF = false, int DG = 0, bool TR = false, int TRL = 0, bool AR = false,
          bool A1 = false>
__global__ void __launch_bounds__(MMQ_THREADS)
k_nra_mmq_v3(NraView v, const int8_t* __restrict__ xq, const float* __restrict__ sx, float* __restrict__ y,
              int M, int row0, int nrows) {
    constexpr int BM = 4 * 16 * WM;
    constexpr int NT = P5 ? 32 : 16;   // table entries
    constexpr int BNK = (AR || A1) ? 32 : MMQ_BN;   // token tile (AR: 32, so both activation sets fit; A1: 32, so the int32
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
    __syncthreads();   // mt
    issue(0, 0);
    for (int k0 = 0; k0 < K; k0 += MMQ_KS, buf ^= 1) {
        if (k0 + MMQ_KS < K && ((DG & 1) == 0 || k0 == 0)) {
            issue(k0 + MMQ_KS, buf ^ 1);   // buffer buf ^ 1 was consumed in the previous iteration (synced below)
            cp_async_wait<1>();
        } else {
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
            const int w = kb * 8 + tid;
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
                af[a][0] = afrag(q, wr0 + a * 16 + g, w);
                af[a][1] = afrag(q, wr0 + a * 16 + g + 8, w);
                af[a][2] = afrag(q, wr0 + a * 16 + g, w + 4);
                af[a][3] = afrag(q, wr0 + a * 16 + g + 8, w + 4);
            }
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
                    const uint32_t b0 = sb[g * MMQ_LDS + w], b1 = sb[g * MMQ_LDS + w + 4];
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
                        const uint32_t d0 = sb2[g * MMQ_LDS + w], d1 = sb2[g * MMQ_LDS + w + 4];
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
                            sacc = __dp4a((int)afrag(q, rr, kb * 8 + u), (int)sb[tok * MMQ_LDS + kb * 8 + u], sacc);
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
                                sq = __dp4a((int)afrag(q, rr, kb * 8 + u), (int)sb2[tok * MMQ_LDS + kb * 8 + u], sq);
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

// =====================================================================================================================
// Steps 3-5 (written 2026-11-30 late, not compiled or run yet): k_nra_mmq_pc, producer / consumer MMQ.
// Ideas taken from vLLM: one stage of prefetch beyond the stage
// being expanded (Marlin keeps `stages - 2` fetches in flight), fragments through ldmatrix (Marlin's ldsm for A),
// scales kept out of the MMA loop where possible (row scales precomputed once per stage), and larger tiles per block
// (CUTLASS sm120 FP8: 128 x 128 x 128).
//
// Block: PW = 2 producer warps + CR x CC consumer warps. Producers copy the raw codes (2 buffers) and the int8
// activations + their per-32 scales (3 buffers) with cp.async, expand the codes ONCE per stage into an int8 tile
// (2 buffers, the same 36-word rows as the activations) and write the per-(row, 32-block) row scales (SSFG modifier).
// Consumers (each 32 rows x 64 tokens = 2 x 8 m16n8k32 tiles) only load fragments, run the IMMA and the per-32 float
// epilogue. Tile: BM = 32 CR rows x BN = 64 CC tokens.
//
// Pipeline, iteration s (one block barrier per iteration):
//   producers: wait for stage s + 1 (the only cp.async group in flight), expand it into int8 buffer (s + 1) & 1, then
//              issue stage s + 2 (codes into raw buffer s & 1, activations into buffer (s + 2) % 3);
//   consumers: compute stage s from int8 buffer s & 1 and activation buffer s % 3.
// Every buffer written in iteration s was last read in iteration s - 1 (before the barrier) or is not read in s.
//
// Arithmetic: per output element the same int32 block sums (same int8 table, same lut16 / lut32 expansion), the same
// per-32 update acc += (float)cv * w * s in the same kb order, the same final r * tphi * acc as k_nra_mmq_b4c<WM, P5>
// with SA, TF, DG, TR, AR, A1 off, so the outputs should be bit-identical (the step-2 test checks it).
// LDM = true: A and B fragments with ldmatrix.x4 (4 registers per instruction); false: 32-bit LDS as in 2c (step 3).
// sm_75 (GPU 1): dp4a over the same int8 tiles in the same order as the 2c fallback; ldmatrix not used.
constexpr int MMQ3_PW = 2;   // producer warps

template <bool P5, int CR, int CC>
constexpr size_t mmq3_smem_bytes() {
    return (size_t)4 * ((size_t)2 * (CR * 32) * MMQ_LDS          // int8 weight tiles
                        + (size_t)2 * (CR * 32) * 16             // raw 4-bit codes
                        + (P5 ? (size_t)2 * (CR * 32) * 4 : 0)   // planar b5 bit-4 plane
                        + (size_t)3 * (CC * 64) * MMQ_LDS        // int8 activations
                        + (size_t)3 * (CC * 64) * 4              // activation scales (4 per stage and token)
                        + (size_t)2 * (CR * 32) * 4);            // row scales (4 per stage and row)
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#else
    r[0] = r[1] = r[2] = r[3] = 0u;   // not used below sm_75
#endif
}

__device__ __forceinline__ void mmq3_producer_bar(int nthreads) {
    asm volatile("bar.sync 1, %0;\n" ::"r"(nthreads));   // named barrier 1: the producer warps only
}

template <bool P5, int CR, int CC, bool LDM>
__global__ void __launch_bounds__((MMQ3_PW + CR * CC) * 32)
k_nra_mmq_pc(NraView v, const int8_t* __restrict__ xq, const float* __restrict__ sx, float* __restrict__ y,
             int M, int row0, int nrows) {
    constexpr int PW = MMQ3_PW, PT = PW * 32, BM = CR * 32, BN = CC * 64;
    constexpr int NT = P5 ? 32 : 16;   // table entries
    extern __shared__ __align__(16) uint32_t mmq3_smem[];
    uint32_t* sA = mmq3_smem;                          // [2][BM * MMQ_LDS] int8 weights
    uint32_t* sQ = sA + 2 * BM * MMQ_LDS;              // [2][BM * 16] raw codes
    uint32_t* sH = sQ + 2 * BM * 16;                   // [2][BM * 4] bit-4 plane (P5)
    uint32_t* sB = sH + (P5 ? 2 * BM * 4 : 0);         // [3][BN * MMQ_LDS] int8 activations
    float* sSx = reinterpret_cast<float*>(sB + 3 * BN * MMQ_LDS);   // [3][BN * 4]
    float* sRS = sSx + 3 * BN * 4;                     // [2][BM * 4]
    __shared__ float mt[16];

    const float* r = v.aux;
    const float* atbl = r + v.rows + v.cols;
    const bool ssfg = v.kind == NRA_SSFG;
    float tmax = 0.f;
    for (int e = 0; e < NT; ++e) tmax = fmaxf(tmax, fabsf(__ldg(atbl + e)));
    const float tphi = tmax / 127.f;
    if (threadIdx.x < 16) mt[threadIdx.x] = ssfg ? atbl[NT + threadIdx.x] : 1.f;

    const int K = v.cols, KB = K / 32, ns = K / MMQ_KS;
    const int i0 = row0 + blockIdx.x * BM, iend = row0 + nrows, t0 = blockIdx.y * BN;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tid = lane & 3;
    __syncthreads();   // mt

    if (warp < PW) {   // ---- producers
        uint32_t t[NT / 4];   // the int8 table, as in k_nra_mmq_b4c
        for (int w4 = 0; w4 < NT / 4; ++w4) {
            uint32_t p = 0;
            for (int b = 0; b < 4; ++b) {
                const int q8 = tphi > 0.f ? __float2int_rn(__ldg(atbl + w4 * 4 + b) / tphi) : 0;
                p |= (uint32_t)(uint8_t)(int8_t)q8 << (8 * b);
            }
            t[w4] = p;
        }
        const int pt = threadIdx.x;   // 0 .. PT - 1
        auto issue = [&](int s) {
            const int k0 = s * MMQ_KS, qb = s & 1, ab = s % 3;
            for (int idx = pt; idx < BM * 4; idx += PT) {
                const int rl = idx >> 2, ch = idx & 3, i = i0 + rl;
                const uint32_t* src = v.words + (size_t)(i < iend ? i : row0) * v.wpr + (k0 >> 3) + ch * 4;
                cp_async16(sQ + qb * BM * 16 + rl * 16 + ch * 4, src, i < iend);
            }
            if constexpr (P5) {
                for (int rl = pt; rl < BM; rl += PT) {
                    const int i = i0 + rl;
                    const uint32_t* src = v.words + (size_t)(i < iend ? i : row0) * v.wpr + K / 8 + (k0 >> 5);
                    cp_async16(sH + qb * BM * 4 + rl * 4, src, i < iend);
                }
            }
            for (int idx = pt; idx < BN * 8; idx += PT) {
                const int tl = idx >> 3, ch = idx & 7, tk = t0 + tl;
                const int8_t* src = xq + (size_t)(tk < M ? tk : 0) * K + k0 + ch * 16;
                cp_async16(sB + ab * BN * MMQ_LDS + tl * MMQ_LDS + ch * 4, src, tk < M);
            }
            for (int idx = pt; idx < BN; idx += PT) {
                const int tk = t0 + idx;
                cp_async16(sSx + ab * BN * 4 + idx * 4, sx + (size_t)(tk < M ? tk : 0) * KB + (k0 >> 5), tk < M);
            }
            cp_async_commit();
        };
        auto expand = [&](int s) {
            const int k0 = s * MMQ_KS, qb = s & 1;
            const uint32_t* q = sQ + qb * BM * 16;
            uint32_t* a8 = sA + qb * BM * MMQ_LDS;
            // int8 word u = 4c + j of a row: raw word 2c + (j >> 1), half j & 1 (as afrag in k_nra_mmq_b4c)
            for (int idx = pt; idx < BM * 8; idx += PT) {
                const int rl = idx >> 3, c = idx & 7;
                const uint2 rw = *reinterpret_cast<const uint2*>(q + rl * 16 + 2 * c);
                uint4 o;
                if constexpr (P5) {
                    // bit-4 word u >> 3 = c >> 1, nibble u & 7 = 4 (c & 1) + j
                    const uint32_t hw = sH[qb * BM * 4 + rl * 4 + (c >> 1)] >> (16 * (c & 1));
                    o.x = (uint32_t)lut32(rw.x, spread4(hw & 15u), t);
                    o.y = (uint32_t)lut32(rw.x >> 16, spread4((hw >> 4) & 15u), t);
                    o.z = (uint32_t)lut32(rw.y, spread4((hw >> 8) & 15u), t);
                    o.w = (uint32_t)lut32(rw.y >> 16, spread4((hw >> 12) & 15u), t);
                } else {
                    o.x = (uint32_t)lut16(rw.x, t[0], t[1], t[2], t[3]);
                    o.y = (uint32_t)lut16(rw.x >> 16, t[0], t[1], t[2], t[3]);
                    o.z = (uint32_t)lut16(rw.y, t[0], t[1], t[2], t[3]);
                    o.w = (uint32_t)lut16(rw.y >> 16, t[0], t[1], t[2], t[3]);
                }
                *reinterpret_cast<uint4*>(a8 + rl * MMQ_LDS + 4 * c) = o;
            }
            // row scales per 32-block: the values row_scales gives in k_nra_mmq_b4c (stage-constant or not)
            const int gsz = ssfg ? v.group : 32;
            for (int idx = pt; idx < BM * 4; idx += PT) {
                const int rl = idx >> 2, kb = idx & 3, i = i0 + rl;
                const int grp = (k0 + kb * 32) / gsz;
                sRS[qb * BM * 4 + rl * 4 + kb] =
                    i >= iend ? 0.f : (ssfg ? mt[getbits(v.words + (size_t)v.rows * v.wpr + (size_t)i * v.mpr, grp, 4)] : 1.f);
            }
        };
        issue(0);
        if (ns > 1) { issue(1); cp_async_wait<1>(); } else { cp_async_wait<0>(); }
        mmq3_producer_bar(PT);
        expand(0);
        __syncthreads();   // barrier A: stage 0 ready
        for (int s = 0; s < ns; ++s) {
            if (s + 1 < ns) {
                cp_async_wait<0>();   // stage s + 1: the only group in flight
                mmq3_producer_bar(PT);
                expand(s + 1);
            }
            if (s + 2 < ns) issue(s + 2);
            __syncthreads();   // barrier B(s)
        }
        return;   // producers write no output
    }

    // ---- consumers
    const int cw = warp - PW, wr0 = (cw % CR) * 32, tb0 = (cw / CR) * 64;
    float acc[2][8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[a][nt][e] = 0.f;
    __syncthreads();   // barrier A
    for (int s = 0; s < ns; ++s) {
        const int qb = s & 1, ab = s % 3;
        const uint32_t* a8 = sA + qb * BM * MMQ_LDS;
        const uint32_t* b8 = sB + ab * BN * MMQ_LDS + tb0 * MMQ_LDS;
        const float* rs = sRS + qb * BM * 4;
        const float* sxs = sSx + ab * BN * 4 + tb0 * 4;
#pragma unroll
        for (int kb = 0; kb < MMQ_KS / 32; ++kb) {
            float wlo[2], whi[2];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                wlo[a] = rs[(wr0 + a * 16 + g) * 4 + kb];
                whi[a] = rs[(wr0 + a * 16 + g + 8) * 4 + kb];
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const int w = kb * 8 + tid;
            uint32_t af[2][4];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                if constexpr (LDM) {
                    // lanes 8j .. 8j + 7 address matrix j: rows (lane & 7) + 8 (j & 1), bytes 16 (j >> 1) of the 32-block
                    ldsm_x4(af[a], a8 + (wr0 + a * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * MMQ_LDS + kb * 8 + (lane >> 4) * 4);
                } else {
                    af[a][0] = a8[(wr0 + a * 16 + g) * MMQ_LDS + w];
                    af[a][1] = a8[(wr0 + a * 16 + g + 8) * MMQ_LDS + w];
                    af[a][2] = a8[(wr0 + a * 16 + g) * MMQ_LDS + w + 4];
                    af[a][3] = a8[(wr0 + a * 16 + g + 8) * MMQ_LDS + w + 4];
                }
            }
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t bq[4];   // (n-tile 2np: b0, b1), (n-tile 2np + 1: b0, b1)
                if constexpr (LDM) {
                    // matrix j: tokens 16 np + 8 (j >> 1) + (lane & 7), bytes 16 (j & 1)
                    ldsm_x4(bq, b8 + (np * 16 + (lane >> 4) * 8 + (lane & 7)) * MMQ_LDS + kb * 8 + ((lane >> 3) & 1) * 4);
                } else {
                    bq[0] = b8[(np * 16 + g) * MMQ_LDS + w];
                    bq[1] = b8[(np * 16 + g) * MMQ_LDS + w + 4];
                    bq[2] = b8[(np * 16 + 8 + g) * MMQ_LDS + w];
                    bq[3] = b8[(np * 16 + 8 + g) * MMQ_LDS + w + 4];
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int nt = np * 2 + h;
                    const float s0 = sxs[(nt * 8 + tid * 2) * 4 + kb], s1 = sxs[(nt * 8 + tid * 2 + 1) * 4 + kb];
#pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        int cv[4];
                        const int z = 0;
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                     "{%8,%9}, {%10,%11,%12,%13};\n"
                                     : "=r"(cv[0]), "=r"(cv[1]), "=r"(cv[2]), "=r"(cv[3])
                                     : "r"(af[a][0]), "r"(af[a][1]), "r"(af[a][2]), "r"(af[a][3]), "r"(bq[2 * h]),
                                       "r"(bq[2 * h + 1]), "r"(z), "r"(z), "r"(z), "r"(z));
                        acc[a][nt][0] += (float)cv[0] * wlo[a] * s0;
                        acc[a][nt][1] += (float)cv[1] * wlo[a] * s1;
                        acc[a][nt][2] += (float)cv[2] * whi[a] * s0;
                        acc[a][nt][3] += (float)cv[3] * whi[a] * s1;
                    }
                }
            }
#else
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const float s0 = sxs[(nt * 8 + tid * 2) * 4 + kb], s1 = sxs[(nt * 8 + tid * 2 + 1) * 4 + kb];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    int cv[4];
                    for (int e = 0; e < 4; ++e) {   // the 2c fallback's order: u = 0 .. 7
                        const int rr = wr0 + a * 16 + g + (e >> 1) * 8, tok = nt * 8 + tid * 2 + (e & 1);
                        int sacc = 0;
                        for (int u = 0; u < 8; ++u)
                            sacc = __dp4a((int)a8[rr * MMQ_LDS + kb * 8 + u], (int)b8[tok * MMQ_LDS + kb * 8 + u], sacc);
                        cv[e] = sacc;
                    }
                    acc[a][nt][0] += (float)cv[0] * wlo[a] * s0;
                    acc[a][nt][1] += (float)cv[1] * wlo[a] * s1;
                    acc[a][nt][2] += (float)cv[2] * whi[a] * s0;
                    acc[a][nt][3] += (float)cv[3] * whi[a] * s1;
                }
            }
#endif
        }
        __syncthreads();   // barrier B(s)
    }
#pragma unroll
    for (int a = 0; a < 2; ++a) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = i0 + wr0 + a * 16 + g + (e >> 1) * 8;
                const int tk = t0 + tb0 + nt * 8 + tid * 2 + (e & 1);
                if (i < iend && tk < M) y[(size_t)tk * nrows + (i - row0)] = r[i] * tphi * acc[a][nt][e];
            }
        }
    }
}

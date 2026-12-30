// 12-24: linear attention of prompt pieces (included by hybrid.cu, inside its namespace).
#pragma once

// The causal convolution of k_hyb_conv_silu, 64 tokens x 256 channels per block instead of one block per 256 channels walking all
// tokens; the state is written by k_hyb_conv_tail afterwards. Same arithmetic: bit-identical.
constexpr int HYB_CT = 64;
__global__ void k_hyb_conv_piece(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ st,
                                 float* __restrict__ out, int tokens, int C) {
    const int c = blockIdx.x * 256 + threadIdx.x, t0 = blockIdx.y * HYB_CT, t1 = min(tokens, t0 + HYB_CT);
    if (c >= C) return;
    const float4 k = __ldg(reinterpret_cast<const float4*>(w) + c);
    auto in = [&](int t) { return t < 0 ? st[(size_t)(t + 3) * C + c] : __ldg(x + (size_t)t * C + c); };
    float p0 = in(t0 - 3), p1 = in(t0 - 2), p2 = in(t0 - 1);
#pragma unroll 4
    for (int t = t0; t < t1; ++t) {
        const float xt = __ldg(x + (size_t)t * C + c);
        out[(size_t)t * C + c] = hyb_silu(k.x * p0 + k.y * p1 + k.z * p2 + k.w * xt);
        p0 = p1; p1 = p2; p2 = xt;
    }
}
// tokens >= 3
__global__ void k_hyb_conv_tail(const float* x, float* st, int tokens, int C) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) st[(size_t)j * C + c] = x[(size_t)(tokens - 3 + j) * C + c];
}

// The chunk form of k_hyb_delta_c64 (same formulas, 16 tokens per chunk, one value head x 64 state columns per block) with every
// product on the tensor cores: TF32 inputs, f32 sums. 8 warps: K S0 and Q S0 are 8 tiles of 16 x 16.
constexpr int HT_C = 16, HT_LK = 136, HT_LS = 72, HT_L = 24;
constexpr size_t HYB_T64_BYTES = 4 * (2 * HT_C * HT_LK + 128 * HT_LS + 3 * HT_C * HT_L + 3 * HT_C * HT_LS + 2 * HT_C);
template <typename ST>
__global__ void __launch_bounds__(256, 1) k_hyb_delta_t64(const float* __restrict__ x, const float* __restrict__ gb,
                                                          ST* __restrict__ state, float* __restrict__ out, int tokens, int nv,
                                                          int ratio, int C, int key_dim, int voff, int ostride, int dv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    using FA = wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major>;
    using FAc = wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::col_major>;
    using FBr = wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major>;
    using FBc = wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major>;
    using FC = wmma::fragment<wmma::accumulator, 16, 16, 8, float>;
    extern __shared__ __align__(16) float dsm[];
    float *Ks = dsm, *Qs = Ks + HT_C * HT_LK, *S = Qs + HT_C * HT_LK;      // [16][136], [16][136], [128][72]
    float *A = S + 128 * HT_LS, *P = A + HT_C * HT_L, *T = P + HT_C * HT_L;  // [16][24]
    float *R = T + HT_C * HT_L, *U = R + HT_C * HT_LS, *X = U + HT_C * HT_LS;  // [16][72]
    float *Gc = X + HT_C * HT_LS, *Bc = Gc + HT_C;
    const int hv = blockIdx.x, cb = blockIdx.y, tid = threadIdx.x, kh = hv / ratio, hi = tid >> 4, lo = tid & 15;
    const int warp = tid >> 5, lane = tid & 31;
    ST* sg = state + ((size_t)hv * dv + cb * 64) * HYB_DK;
    auto prod = [&](FC& acc, auto& a, auto& b, const float* pa, int la, const float* pb, int lb) {
        wmma::load_matrix_sync(a, pa, la);
        wmma::load_matrix_sync(b, pb, lb);
#pragma unroll
        for (int e = 0; e < a.num_elements; ++e) a.x[e] = wmma::__float_to_tf32(a.x[e]);
#pragma unroll
        for (int e = 0; e < b.num_elements; ++e) b.x[e] = wmma::__float_to_tf32(b.x[e]);
        wmma::mma_sync(acc, a, b, acc);
    };
#pragma unroll
    for (int e = tid; e < HYB_DK * 64; e += 256) S[(e % HYB_DK) * HT_LS + e / HYB_DK] = st_ld(sg + e);
    float4 q[2], k[2], v;
    float g, b;
    auto fetch = [&](int t0) {                             // thread: token hi, q / k channels 4 lo .. and 64 + 4 lo .., v columns 4 lo ..
        q[0] = q[1] = k[0] = k[1] = v = make_float4(0.f, 0.f, 0.f, 0.f);
        g = b = 0.f;                                       // padded rows: no decay, no write
        if (t0 + hi < tokens) {
            const float* row = x + (size_t)(t0 + hi) * C;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                q[p] = __ldg(reinterpret_cast<const float4*>(row + kh * HYB_DK + p * 64 + lo * 4));
                k[p] = __ldg(reinterpret_cast<const float4*>(row + key_dim + kh * HYB_DK + p * 64 + lo * 4));
            }
            v = __ldg(reinterpret_cast<const float4*>(row + voff + hv * dv + cb * 64 + lo * 4));
        }
        if (tid < HT_C && t0 + tid < tokens) {
            g = __ldg(gb + (size_t)(t0 + tid) * 2 * nv + hv);
            b = __ldg(gb + (size_t)(t0 + tid) * 2 * nv + nv + hv);
        }
    };
    fetch(0);
    for (int t0 = 0; t0 < tokens; t0 += HT_C) {
        const float4 vt = v;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            *reinterpret_cast<float4*>(Qs + hi * HT_LK + p * 64 + lo * 4) = q[p];
            *reinterpret_cast<float4*>(Ks + hi * HT_LK + p * 64 + lo * 4) = k[p];
        }
        if (tid < HT_C) { Gc[tid] = g; Bc[tid] = b; }
        if (t0 + HT_C < tokens) fetch(t0 + HT_C);          // arrives while this chunk is computed
        __syncthreads();
        if (tid == 0) {
            float acc = 0.f;
#pragma unroll
            for (int r = 0; r < HT_C; ++r) { acc += Gc[r]; Gc[r] = acc; }
        }
        {   // R = K S0 (warps 0-3), U = Q S0 (warps 4-7)
            const int m = warp >> 2, tn = warp & 3;
            FC acc;
            wmma::fill_fragment(acc, 0.f);
#pragma unroll 4
            for (int c = 0; c < HYB_DK; c += 8) {
                FA a; FBr bb;
                prod(acc, a, bb, (m ? Qs : Ks) + c, HT_LK, S + c * HT_LS + tn * 16, HT_LS);
            }
            wmma::store_matrix_sync((m ? U : R) + tn * 16, acc, HT_LS, wmma::mem_row_major);
        }
        if (warp >= 6) {   // A = K K^T, P = Q K^T
            FC acc;
            wmma::fill_fragment(acc, 0.f);
#pragma unroll 4
            for (int c = 0; c < HYB_DK; c += 8) {
                FA a; FBc bb;
                prod(acc, a, bb, (warp & 1 ? Qs : Ks) + c, HT_LK, Ks + c, HT_LK);
            }
            wmma::store_matrix_sync(warp & 1 ? P : A, acc, HT_L, wmma::mem_row_major);
        }
        __syncthreads();
        const float gC = Gc[HT_C - 1], bt = Bc[hi], gam = expf(Gc[hi]), ec = expf(gC - Gc[hi]), dec = expf(Gc[hi] - Gc[lo]);
        {
            float4 *r4 = reinterpret_cast<float4*>(R + hi * HT_LS) + lo, *u4 = reinterpret_cast<float4*>(U + hi * HT_LS) + lo;
            const float4 r = *r4, u = *u4;
            *r4 = make_float4(bt * (vt.x - gam * r.x), bt * (vt.y - gam * r.y), bt * (vt.z - gam * r.z), bt * (vt.w - gam * r.w));
            *u4 = make_float4(gam * u.x, gam * u.y, gam * u.z, gam * u.w);
            A[hi * HT_L + lo] = lo < hi ? bt * A[hi * HT_L + lo] * dec : 0.f;
            P[hi * HT_L + lo] = lo <= hi ? P[hi * HT_L + lo] * dec : 0.f;
#pragma unroll
            for (int p = 0; p < 2; ++p) {                  // k -> exp(G_C - G) k
                float4* k4 = reinterpret_cast<float4*>(Ks + hi * HT_LK + p * 64) + lo;
                const float4 z = *k4;
                *k4 = make_float4(z.x * ec, z.y * ec, z.z * ec, z.w * ec);
            }
        }
        __syncthreads();
        if (tid < HT_C) {                                  // T = (I + A)^-1, column j by thread j, kept in registers
            float w[HT_C];
#pragma unroll
            for (int i = 0; i < HT_C; ++i) w[i] = i == tid ? 1.f : 0.f;
#pragma unroll
            for (int m = 0; m < HT_C; ++m)
#pragma unroll
                for (int i = m + 1; i < HT_C; ++i) w[i] -= A[i * HT_L + m] * w[m];
#pragma unroll
            for (int i = 0; i < HT_C; ++i) T[i * HT_L + tid] = w[i];
        }
        __syncthreads();
        if (warp < 4) {                                    // X = u = T R
            FC acc;
            wmma::fill_fragment(acc, 0.f);
#pragma unroll
            for (int c = 0; c < HT_C; c += 8) {
                FA a; FBr bb;
                prod(acc, a, bb, T + c, HT_L, R + c * HT_LS + warp * 16, HT_LS);
            }
            wmma::store_matrix_sync(X + warp * 16, acc, HT_LS, wmma::mem_row_major);
        }
        __syncthreads();
        if (warp < 4) {                                    // out = U + P u
            FC acc;
            wmma::load_matrix_sync(acc, U + warp * 16, HT_LS, wmma::mem_row_major);
#pragma unroll
            for (int c = 0; c < HT_C; c += 8) {
                FA a; FBr bb;
                prod(acc, a, bb, P + c, HT_L, X + c * HT_LS + warp * 16, HT_LS);
            }
            wmma::store_matrix_sync(U + warp * 16, acc, HT_LS, wmma::mem_row_major);
        }
        {                                                  // S = exp(G_C) S0 + (exp(G_C - G) K)^T u: 16 rows per warp
            const float eC = expf(gC);
#pragma unroll
            for (int tn = 0; tn < 4; ++tn) {
                FC acc;
                float* st = S + warp * 16 * HT_LS + tn * 16;
                wmma::load_matrix_sync(acc, st, HT_LS, wmma::mem_row_major);
#pragma unroll
                for (int e = 0; e < acc.num_elements; ++e) acc.x[e] *= eC;
#pragma unroll
                for (int c = 0; c < HT_C; c += 8) {
                    FAc a; FBr bb;
                    prod(acc, a, bb, Ks + c * HT_LK + warp * 16, HT_LK, X + c * HT_LS + tn * 16, HT_LS);
                }
                wmma::store_matrix_sync(st, acc, HT_LS, wmma::mem_row_major);
            }
        }
        __syncthreads();
        if (t0 + hi < tokens)
            *reinterpret_cast<float4*>(out + (size_t)(t0 + hi) * ostride + hv * dv + cb * 64 + lo * 4) =
                reinterpret_cast<const float4*>(U + hi * HT_LS)[lo];
    }
#pragma unroll
    for (int e = tid; e < HYB_DK * 64; e += 256) st_st(sg + e, S[(e % HYB_DK) * HT_LS + e / HYB_DK]);
#endif
}

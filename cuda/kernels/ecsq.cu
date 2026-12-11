// ATSE-NRA ECSQ on the GPU (ABI v7-v9; docs/formats/ECSQ_GPU.md, ECSQ_IL.md).
//
// Device data of one ECSQ linear (BINARY_FORMAT v0.1, unchanged):
//   streams : the concatenated per-row-block static-rANS streams, exactly as stored
//   offsets : u64 [n_blocks + 1], offsets of each stream in `streams`
//   aux     : f32 r[rows], c[cols], delta (decoded from LS16 by the loader)
// 1. atse_cuda_ecsq_decode_i8 decodes whole row blocks into int8 states (a reusable
//    scratch tile; the model is never expanded): one CUDA block per stream, the
//    4096-entry slot table built cooperatively in shared memory, then one thread
//    decodes the stream sequentially (rANS is sequential within a stream).
// 2. atse_cuda_ecsq_gemv_i8: y = r_i * delta * sum_j q_ij * (c_j * x_j) from the int8 tile.
// 3. atse_cuda_ecsq_i8_to_bf16: canonical values (q * (r_i * c_j)) * delta as bf16 rows (prefill tiles).
// Invalid streams (bad table, truncation, symbol 0, wrong final state) set *err = 1.
#include <cuda_bf16.h>

#include <atomic>

#include "../src/context.hpp"

using atse::cuda::dptr;
using atse::cuda::launch_status;
using atse::cuda::set_error;

namespace {

constexpr uint32_t PROB_BITS = 12, PROB_SCALE = 1u << 12, RANS_L = 1u << 23;

__device__ void fail(int* err) {
    if (err) atomicExch(err, 1);
}

__global__ void k_ecsq_decode(const uint8_t* __restrict__ streams, const uint64_t* __restrict__ offs,
                              int8_t* __restrict__ out, int rows, int cols, int rb, int b0, int nb, int* err) {
    const int b = b0 + blockIdx.x;
    if (blockIdx.x >= nb) return;
    __shared__ uint32_t freq[256];
    __shared__ uint32_t cum[257];
    __shared__ uint8_t slot[PROB_SCALE];
    __shared__ int nsyms, bad;
    const uint8_t* s = streams + offs[b];
    const uint64_t len = offs[b + 1] - offs[b];
    const int r0 = b * rb, r1 = min(rows, r0 + rb);
    const int64_t n = (int64_t)(r1 - r0) * cols;
    if (threadIdx.x == 0) {
        bad = 0;
        for (int i = 0; i < 256; ++i) freq[i] = 0;
        if (len < 6) {
            bad = 1;
        } else {
            nsyms = s[0] | (s[1] << 8);
            if (nsyms < 1 || nsyms > 256 || (uint64_t)(2 + 3 * nsyms + 4) > len) {
                bad = 1;
            } else {
                for (int i = 0; i < nsyms; ++i) freq[s[2 + 3 * i]] = s[3 + 3 * i] | (s[4 + 3 * i] << 8);
                cum[0] = 0;
                for (int i = 0; i < 256; ++i) cum[i + 1] = cum[i] + freq[i];
                if (cum[256] != PROB_SCALE || freq[0] != 0) bad = 1;   // symbol 0 (state -128) is invalid
            }
        }
    }
    __syncthreads();
    if (bad) {
        if (threadIdx.x == 0) fail(err);
        return;
    }
    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        for (uint32_t x = cum[i]; x < cum[i + 1]; ++x) slot[x] = (uint8_t)i;
    __syncthreads();
    if (threadIdx.x != 0) return;
    uint64_t p = 2 + 3 * (uint64_t)nsyms;
    uint32_t st = s[p] | (s[p + 1] << 8) | (s[p + 2] << 16) | ((uint32_t)s[p + 3] << 24);
    p += 4;
    int8_t* o = out + (int64_t)(r0 - b0 * rb) * cols;
    for (int64_t e = 0; e < n; ++e) {
        const uint32_t x = st & (PROB_SCALE - 1);
        const uint32_t sy = slot[x];
        o[e] = (int8_t)((int)sy - 128);
        st = freq[sy] * (st >> PROB_BITS) + x - cum[sy];
        while (st < RANS_L) {
            if (p >= len) {
                fail(err);
                return;
            }
            st = (st << 8) | s[p++];
        }
    }
    if (st != RANS_L || p != len) fail(err);
}

// One warp per output row of the tile; lanes stride over columns.
template <int MT>
__global__ void k_ecsq_gemv(const int8_t* __restrict__ q, const float* __restrict__ aux, const float* __restrict__ x,
                            float* __restrict__ y, int m, int n, int k, int row0, int nrows) {
    const int warps = blockDim.x / 32;
    const int i = blockIdx.x * warps + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (i >= nrows) return;
    const float* r = aux;
    const float* c = aux + n;
    const float delta = aux[n + k];
    const int8_t* qr = q + (int64_t)i * k;
    for (int m0 = 0; m0 < m; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.f;
        for (int j = lane; j < k; j += 32) {
            const float qc = (float)qr[j] * c[j];
#pragma unroll
            for (int t = 0; t < MT; ++t)
                if (m0 + t < m) acc[t] += qc * x[(int64_t)(m0 + t) * k + j];
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            float a = acc[t];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0 && m0 + t < m) y[(int64_t)(m0 + t) * n + row0 + i] = r[row0 + i] * delta * a;
        }
    }
}

__global__ void k_ecsq_bf16(const int8_t* __restrict__ q, const float* __restrict__ aux, __nv_bfloat16* __restrict__ out,
                            int n, int k, int q_row0, int row0, int nrows) {
    const float* r = aux;
    const float* c = aux + n;
    const float delta = aux[n + k];
    const uint64_t total = (uint64_t)nrows * k;
    for (uint64_t e = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; e < total; e += (uint64_t)gridDim.x * blockDim.x) {
        const int i = row0 + (int)(e / k), j = (int)(e % k);
        const float v = ((float)q[(int64_t)(i - q_row0) * k + j] * (r[i] * c[j])) * delta;   // canonical order
        out[e] = __float2bfloat16(v);
    }
}


// ---- ECSQ-IL (params version 2): 32 interleaved lanes per row block ----------------
// tbl (device): freq u32[256], cum u32[256], slot u8[4096] (the shared per-tensor model).
// One warp per row block; lane l decodes elements l, l+32, ... of the block (coalesced
// int8 writes). Block layout: [state u32 x32][len u32 x32][lane bytes...], may be unaligned.
__device__ __forceinline__ uint32_t rd32(const uint8_t* p) {
    return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24);
}

__global__ void k_ecsq_il_decode(const uint8_t* __restrict__ streams, const uint64_t* __restrict__ offs,
                                 const uint32_t* __restrict__ tbl, int8_t* __restrict__ out, int rows, int cols,
                                 int rb, int b0, int nb, int* err) {
    __shared__ uint32_t freq[256], cum[256];
    __shared__ uint8_t slot[PROB_SCALE];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) { freq[i] = tbl[i]; cum[i] = tbl[256 + i]; }
    const uint8_t* st8 = reinterpret_cast<const uint8_t*>(tbl + 512);
    for (int i = threadIdx.x; i < (int)PROB_SCALE; i += blockDim.x) slot[i] = st8[i];
    __syncthreads();
    const int warps = blockDim.x / 32;
    const int wb = blockIdx.x * warps + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (wb >= nb) return;
    const int b = b0 + wb;
    const uint8_t* blk = streams + offs[b];
    const uint64_t blen = offs[b + 1] - offs[b];
    const int r0 = b * rb, r1 = min(rows, r0 + rb);
    const int64_t n = (int64_t)(r1 - r0) * cols;
    if (blen < 256) { if (lane == 0) fail(err); return; }
    uint32_t state = rd32(blk + 4 * lane);
    const uint32_t len = rd32(blk + 128 + 4 * lane);
    uint32_t inc = len;                                   // inclusive prefix sum of lane lengths
    for (int o = 1; o < 32; o <<= 1) {
        uint32_t v = __shfl_up_sync(0xffffffff, inc, o);
        if (lane >= o) inc += v;
    }
    const uint64_t start = 256 + (uint64_t)(inc - len);
    const uint32_t total = __shfl_sync(0xffffffff, inc, 31);
    if ((uint64_t)256 + total != blen || start + len > blen) { if (lane == 0) fail(err); return; }
    const uint8_t* p = blk + start;
    uint32_t used = 0;
    int8_t* o = out + (int64_t)(r0 - b0 * rb) * cols;
    for (int64_t e = lane; e < n; e += 32) {
        const uint32_t x = state & (PROB_SCALE - 1);
        const uint32_t sy = slot[x];
        o[e] = (int8_t)((int)sy - 128);
        state = freq[sy] * (state >> PROB_BITS) + x - cum[sy];
        while (state < RANS_L) {
            if (used >= len) { fail(err); return; }
            state = (state << 8) | p[used++];
        }
    }
    if (state != RANS_L || used != len) fail(err);
}

// ---- ECSQ-IL fused execution (ABI v9; Phase 3) ---------------------------------------
// Same stream format and same decoded states as k_ecsq_il_decode. The per-symbol
// dependency chain is shortened in two ways:
//  * a packed table, one u32 per slot: sym | (freq-1) << 8 | (x - cum[sym]) << 20, so a
//    symbol costs one shared load instead of slot -> freq/cum (two dependent loads). It is
//    built on the host (ecsq_il_packed_table) and appended to the table buffer:
//    tbl = u32 freq[256], u32 cum[256], u8 slot[4096], u32 packed[4096] (22,528 bytes);
//  * a lane reads its bytes as aligned 32-bit words into a 64-bit window, with the next
//    word loaded one word (about 9 symbols at 3.5 bits) before it is needed. The Phase 2
//    decoder issues a dependent single-byte global load inside the chain, and its measured
//    step latency (hundreds of cycles) matches L1 misses on those loads.
// A valid lane needs at most two renormalization bytes per symbol (state >= 2^23 before a
// step => freq * (state >> 12) >= 2^11 after it); a third, or consuming more than `len`
// bytes, sets the error flag. Word loads only touch words that contain at least one byte of
// the lane, so they stay inside `streams` rounded up to a multiple of 4 bytes: callers pad
// the stream buffer to a multiple of 4 (the engine pads 4 zero bytes).
constexpr int IL_PACKED_OFFSET_WORDS = (256 + 256 + 4096 / 4);   // u32 index of packed[0]

__device__ __forceinline__ void load_packed_table(const uint32_t* __restrict__ tbl, uint32_t* tab) {
    const uint4* src = reinterpret_cast<const uint4*>(tbl + IL_PACKED_OFFSET_WORDS);
    uint4* dst = reinterpret_cast<uint4*>(tab);
    for (int i = threadIdx.x; i < (int)PROB_SCALE / 4; i += blockDim.x) dst[i] = __ldg(src + i);
}

struct IlLane {
    const uint32_t* w;      // aligned word pointer (next word to load into the window)
    const uint32_t* wend;   // one past the lane's last word
    uint64_t win;           // upcoming bytes, little-endian (next byte = win & 255)
    uint32_t nxt;           // prefetched word (valid if w <= wend, see refill)
    int avail;              // valid bits in win
    uint32_t state, len, used;
    bool bad;
};

__device__ __forceinline__ uint32_t ld_word(const uint32_t* p, const uint32_t* end) {
    return p < end ? __ldg(p) : 0u;
}

// Warp-collective: locate lane `lane`'s bytes in block b. Returns false (warp-uniform) if the
// block header is inconsistent with the offsets.
__device__ __forceinline__ bool il_lane_init(const uint8_t* __restrict__ streams, const uint64_t* __restrict__ offs,
                                             int b, int lane, IlLane& L) {
    const uint8_t* blk = streams + offs[b];
    const uint64_t blen = offs[b + 1] - offs[b];
    if (blen < 256) return false;
    L.state = rd32(blk + 4 * lane);
    L.len = rd32(blk + 128 + 4 * lane);
    uint32_t inc = L.len;
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up_sync(0xffffffff, inc, o);
        if (lane >= o) inc += v;
    }
    const uint64_t start = 256 + (uint64_t)(inc - L.len);
    const uint32_t total = __shfl_sync(0xffffffff, inc, 31);
    const bool ok = (uint64_t)256 + total == blen && start + L.len <= blen;
    const uintptr_t p = reinterpret_cast<uintptr_t>(blk + start);
    const uintptr_t pe = p + (ok ? L.len : 0);
    L.w = reinterpret_cast<const uint32_t*>(p & ~(uintptr_t)3);
    L.wend = reinterpret_cast<const uint32_t*>((pe + 3) & ~(uintptr_t)3);
    const int skip = (int)(p & 3) * 8;
    const uint32_t w0 = ld_word(L.w, L.wend);
    L.win = (uint64_t)(w0 >> skip);
    L.avail = 32 - skip;
    ++L.w;
    L.win |= (uint64_t)ld_word(L.w, L.wend) << L.avail;
    L.avail += 32;
    ++L.w;
    L.nxt = ld_word(L.w, L.wend);
    ++L.w;
    L.used = 0;
    L.bad = false;
    return __all_sync(0xffffffff, ok);
}

// One symbol. Branch-free renormalization: after the decode step st >= 2^11, so the number
// of bytes needed is (st < 2^23) + (st < 2^15) (0, 1 or 2). Both candidates (one byte, two
// bytes) are formed in parallel from the window and selected, so the state chain is
// LDS -> IMAD -> compare -> select; the window bookkeeping is off that chain.
__device__ __forceinline__ int il_step(IlLane& L, const uint32_t* tab) {
    if (L.avail <= 32) {                     // keep >= 33 bits: a step consumes at most 16
        L.win |= (uint64_t)L.nxt << L.avail;
        L.avail += 32;
        L.nxt = ld_word(L.w, L.wend);        // needed only ~4 bytes later
        ++L.w;
    }
    const uint32_t e = tab[L.state & (PROB_SCALE - 1)];
    const uint32_t st = (((e >> 8) & 4095u) + 1u) * (L.state >> PROB_BITS) + (e >> 20);
    const uint32_t lo = (uint32_t)L.win;
    const uint32_t s1 = (st << 8) | (lo & 255u);                       // one byte: b0
    const uint32_t s2 = (st << 16) | __byte_perm(lo, 0u, 0x4401u);     // two bytes: b0 << 8 | b1
    const bool one = st < RANS_L, two = st < (1u << 15);
    const uint32_t ns = two ? s2 : (one ? s1 : st);
    const uint32_t sh = two ? 16u : (one ? 8u : 0u);
    L.win >>= sh;
    L.avail -= (int)sh;
    L.used += sh >> 3;
    L.bad |= ns < RANS_L;                    // would need a third byte: corrupt stream
    L.state = ns;
    return (int)(e & 255u) - 128;
}

__device__ __forceinline__ void il_finish(const IlLane& L, int* err) {
    if (L.bad || L.state != RANS_L || L.used != L.len) fail(err);
}

// Fast IL decode into int8 states (decode-to-tile with the packed table; same output as
// k_ecsq_il_decode).
__global__ void k_ecsq_il_decode_fast(const uint8_t* __restrict__ streams, const uint64_t* __restrict__ offs,
                                      const uint32_t* __restrict__ tbl, int8_t* __restrict__ out, int rows, int cols,
                                      int rb, int b0, int nb, int* err) {
    __shared__ uint32_t tab[PROB_SCALE];
    load_packed_table(tbl, tab);
    __syncthreads();
    const int wb = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (wb >= nb) return;
    const int b = b0 + wb;
    IlLane L;
    if (!il_lane_init(streams, offs, b, lane, L)) { if (lane == 0) fail(err); return; }
    const int r0 = b * rb, r1 = min(rows, r0 + rb);
    const int n = (r1 - r0) * cols;          // < 2^31: row_block * cols of one block
    int8_t* o = out + (int64_t)(r0 - b0 * rb) * cols;
    for (int e = lane; e < n; e += 32) o[e] = (int8_t)il_step(L, tab);
    il_finish(L, err);
}

// Fused decode + GEMV: y[t, i] = r_i * delta * sum_j (q_ij * c_j) * x[t, j], t < m <= MT.
// One warp per row block, whole matrix in one launch, no int8 tile. Requires cols % 32 == 0
// (the NRA layout rule), so the 32 symbols of one step lie in one row: lane l handles
// columns l, l+32, ... of each row in order, then the row is reduced with the butterfly of
// k_ecsq_gemv. Same operations in the same order as decode_i8 + k_ecsq_gemv, so y is
// bit-identical to the decode-to-tile path. Deterministic.
// One warp: block b of one ECSQ-IL matrix, fused with the GEMV (the body of k_ecsq_il_gemv).
template <int MT>
__device__ __forceinline__ void il_gemv_block(const uint8_t* __restrict__ streams, const uint64_t* __restrict__ offs,
                                              const uint32_t* tab, const float* __restrict__ aux,
                                              const float* __restrict__ x, float* __restrict__ y, int m, int rows,
                                              int cols, int rb, int b, int lane, int* err) {
    IlLane L;
    if (!il_lane_init(streams, offs, b, lane, L)) { if (lane == 0) fail(err); return; }
    const float* r = aux;
    const float* c = aux + rows;
    const float delta = aux[rows + cols];
    const int r0 = b * rb, R = min(rows, r0 + rb) - r0;
    for (int i = 0; i < R; ++i) {
        float acc[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.f;
        // c and x are loaded one step ahead so their latency overlaps the decode chain
        float cn = __ldg(c + lane), xn[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) xn[t] = (MT == 1 || t < m) ? __ldg(x + (int64_t)t * cols + lane) : 0.f;
        for (int j = lane; j < cols; j += 32) {
            const float cj = cn;
            float xj[MT];
#pragma unroll
            for (int t = 0; t < MT; ++t) xj[t] = xn[t];
            const int jn = j + 32 < cols ? j + 32 : j;
            cn = __ldg(c + jn);
#pragma unroll
            for (int t = 0; t < MT; ++t)
                if (MT == 1 || t < m) xn[t] = __ldg(x + (int64_t)t * cols + jn);
            const float qc = (float)il_step(L, tab) * cj;
#pragma unroll
            for (int t = 0; t < MT; ++t)
                if (MT == 1 || t < m) acc[t] = __fmaf_rn(qc, xj[t], acc[t]);   // = k_ecsq_gemv's fma
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            float v = acc[t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0 && t < m) y[(int64_t)t * rows + r0 + i] = r[r0 + i] * delta * v;
        }
    }
    il_finish(L, err);
}

// Fused decode + GEMV: y[t, i] = r_i * delta * sum_j (q_ij * c_j) * x[t, j], t < m <= MT.
// One warp per row block, whole matrix in one launch, no int8 tile. Requires cols % 32 == 0
// (the NRA layout rule), so the 32 symbols of one step lie in one row: lane l handles
// columns l, l+32, ... of each row in order, then the row is reduced with the butterfly of
// k_ecsq_gemv. Same operations in the same order as decode_i8 + k_ecsq_gemv, so y is
// bit-identical to the decode-to-tile path. Deterministic.
template <int MT>
__global__ void __launch_bounds__(128) k_ecsq_il_gemv(const uint8_t* __restrict__ streams,
                                                      const uint64_t* __restrict__ offs,
                                                      const uint32_t* __restrict__ tbl, const float* __restrict__ aux,
                                                      const float* __restrict__ x, float* __restrict__ y, int m, int rows,
                                                      int cols, int rb, int* err) {
    __shared__ uint32_t tab[PROB_SCALE];
    load_packed_table(tbl, tab);
    __syncthreads();
    const int nb = (rows + rb - 1) / rb;
    const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= nb) return;
    il_gemv_block<MT>(streams, offs, tab, aux, x, y, m, rows, cols, rb, b, threadIdx.x & 31, err);
}

// Grouped fused GEMV (ABI v10): up to 4 ECSQ-IL matrices that share x (q / k / v, gate / up) in
// one launch, so the serial rANS chains of all of them are in flight together. CTA ranges are
// assigned to the parts in order; each CTA loads its part's table. Per part, the result is
// bit-identical to k_ecsq_il_gemv.
struct IlPart {
    const uint8_t* streams;
    const uint64_t* offs;
    const uint32_t* tbl;
    const float* aux;
    float* y;
    int rows, rb, cta0;
};
struct IlGroup {
    IlPart p[4];
    int count;
};

template <int MT>
__global__ void __launch_bounds__(128) k_ecsq_il_gemv_group(IlGroup g, const float* __restrict__ x, int m, int cols,
                                                            int* err) {
    int pi = 0;
    while (pi + 1 < g.count && (int)blockIdx.x >= g.p[pi + 1].cta0) ++pi;
    const IlPart P = g.p[pi];
    __shared__ uint32_t tab[PROB_SCALE];
    load_packed_table(P.tbl, tab);
    __syncthreads();
    const int nb = (P.rows + P.rb - 1) / P.rb;
    const int b = ((int)blockIdx.x - P.cta0) * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= nb) return;
    il_gemv_block<MT>(P.streams, P.offs, tab, P.aux, x, P.y, m, P.rows, cols, P.rb, b, threadIdx.x & 31, err);
}

// Strategy C (fused, on-chip row tile): as k_ecsq_il_gemv, but each row is first decoded
// into shared memory (one byte store per symbol, as in the decode-only kernel) and then
// consumed by a dot-product loop with no dependency on the rANS chain. Lane l writes and
// later reads only its own bytes (columns l, l+32, ...), so no synchronization is needed,
// and the dot product visits the same columns in the same order as k_ecsq_gemv:
// bit-identical results. Dynamic shared memory: packed table (16 KiB) + warps * cols bytes.
template <int MT>
__global__ void __launch_bounds__(128) k_ecsq_il_gemv_rows(const uint8_t* __restrict__ streams,
                                                           const uint64_t* __restrict__ offs,
                                                           const uint32_t* __restrict__ tbl,
                                                           const float* __restrict__ aux, const float* __restrict__ x,
                                                           float* __restrict__ y, int m, int rows, int cols, int rb,
                                                           int* err) {
    extern __shared__ uint32_t smem[];
    uint32_t* tab = smem;
    load_packed_table(tbl, tab);
    __syncthreads();
    const int nb = (rows + rb - 1) / rb;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int b = blockIdx.x * (blockDim.x / 32) + warp;
    if (b >= nb) return;
    int8_t* row = reinterpret_cast<int8_t*>(smem + PROB_SCALE) + (int64_t)warp * cols;
    IlLane L;
    if (!il_lane_init(streams, offs, b, lane, L)) { if (lane == 0) fail(err); return; }
    const float* r = aux;
    const float* c = aux + rows;
    const float delta = aux[rows + cols];
    const int r0 = b * rb, R = min(rows, r0 + rb) - r0;
    for (int i = 0; i < R; ++i) {
        for (int j = lane; j < cols; j += 32) row[j] = (int8_t)il_step(L, tab);
        float acc[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.f;
#pragma unroll 4
        for (int j = lane; j < cols; j += 32) {
            const float qc = (float)row[j] * __ldg(c + j);
#pragma unroll
            for (int t = 0; t < MT; ++t)
                if (MT == 1 || t < m) acc[t] = __fmaf_rn(qc, __ldg(x + (int64_t)t * cols + j), acc[t]);
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            float v = acc[t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0 && t < m) y[(int64_t)t * rows + r0 + i] = r[r0 + i] * delta * v;
        }
    }
    il_finish(L, err);
}

// Fused decode -> canonical bf16 rows [row0, row0 + nrows) (prefill tiles), no int8 tile.
// Requires cols % 32 == 0. Values are bit-identical to k_ecsq_bf16 of the decoded states.
__global__ void k_ecsq_il_bf16(const uint8_t* __restrict__ streams, const uint64_t* __restrict__ offs,
                               const uint32_t* __restrict__ tbl, const float* __restrict__ aux,
                               __nv_bfloat16* __restrict__ out, int rows, int cols, int rb, int b0, int nb, int row0,
                               int nrows, int* err) {
    __shared__ uint32_t tab[PROB_SCALE];
    load_packed_table(tbl, tab);
    __syncthreads();
    const int wb = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (wb >= nb) return;
    const int b = b0 + wb;
    IlLane L;
    if (!il_lane_init(streams, offs, b, lane, L)) { if (lane == 0) fail(err); return; }
    const float* r = aux;
    const float* c = aux + rows;
    const float delta = aux[rows + cols];
    const int r0 = b * rb, r1 = min(rows, r0 + rb);
    for (int i = r0; i < r1; ++i) {
        const bool keep = i >= row0 && i < row0 + nrows;   // warp-uniform
        const float ri = r[i];
        __nv_bfloat16* o = out + (int64_t)(i - row0) * cols;
        for (int j = lane; j < cols; j += 32) {
            const int q = il_step(L, tab);
            if (keep) o[j] = __float2bfloat16(((float)q * (ri * __ldg(c + j))) * delta);
        }
    }
    il_finish(L, err);
}

}  // namespace

extern "C" {

atse_cuda_status atse_cuda_ecsq_decode_i8(atse_cuda_ctx* ctx, uint64_t streams, uint64_t offsets, uint64_t out,
                                         int32_t rows, int32_t cols, int32_t row_block, int32_t block0,
                                         int32_t nblocks, uint64_t err) {
    ATSE_ENTER(ctx);
    const int total = (rows + row_block - 1) / (row_block > 0 ? row_block : 1);
    if (rows <= 0 || cols <= 0 || row_block <= 0 || block0 < 0 || nblocks <= 0 || block0 + nblocks > total) {
        set_error("ecsq_decode: bad shape / block range");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    k_ecsq_decode<<<nblocks, 128, 0, ctx->stream>>>(dptr<uint8_t>(streams), dptr<uint64_t>(offsets), dptr<int8_t>(out),
                                                    rows, cols, row_block, block0, nblocks, err ? dptr<int>(err) : nullptr);
    return launch_status("ecsq_decode");
}

atse_cuda_status atse_cuda_ecsq_gemv_i8(atse_cuda_ctx* ctx, uint64_t x, uint64_t q, uint64_t aux, uint64_t y,
                                       int32_t m, int32_t n, int32_t k, int32_t row0, int32_t nrows) {
    ATSE_ENTER(ctx);
    if (m <= 0 || n <= 0 || k <= 0 || row0 < 0 || nrows <= 0 || row0 + nrows > n) {
        set_error("ecsq_gemv: bad shape / row range");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int warps = 4;
    dim3 grid((nrows + warps - 1) / warps);
    if (m == 1) k_ecsq_gemv<1><<<grid, warps * 32, 0, ctx->stream>>>(dptr<int8_t>(q), dptr<float>(aux), dptr<float>(x), dptr<float>(y), m, n, k, row0, nrows);
    else k_ecsq_gemv<4><<<grid, warps * 32, 0, ctx->stream>>>(dptr<int8_t>(q), dptr<float>(aux), dptr<float>(x), dptr<float>(y), m, n, k, row0, nrows);
    return launch_status("ecsq_gemv");
}

atse_cuda_status atse_cuda_ecsq_i8_to_bf16(atse_cuda_ctx* ctx, uint64_t q, uint64_t aux, uint64_t out, int32_t n,
                                          int32_t k, int32_t q_row0, int32_t row0, int32_t nrows) {
    ATSE_ENTER(ctx);
    if (n <= 0 || k <= 0 || row0 < q_row0 || nrows <= 0 || row0 + nrows > n) {
        set_error("ecsq_i8_to_bf16: bad shape / row range");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    uint64_t total = (uint64_t)nrows * k;
    unsigned grid = (unsigned)((total + 255) / 256 < 65535 * 8 ? (total + 255) / 256 : 65535 * 8);
    k_ecsq_bf16<<<grid, 256, 0, ctx->stream>>>(dptr<int8_t>(q), dptr<float>(aux), dptr<__nv_bfloat16>(out), n, k, q_row0,
                                               row0, nrows);
    return launch_status("ecsq_i8_to_bf16");
}

atse_cuda_status atse_cuda_ecsq_il_decode_i8(atse_cuda_ctx* ctx, uint64_t streams, uint64_t offsets, uint64_t tbl,
                                            uint64_t out, int32_t rows, int32_t cols, int32_t row_block,
                                            int32_t block0, int32_t nblocks, uint64_t err) {
    ATSE_ENTER(ctx);
    const int total = (rows + row_block - 1) / (row_block > 0 ? row_block : 1);
    if (rows <= 0 || cols <= 0 || row_block <= 0 || block0 < 0 || nblocks <= 0 || block0 + nblocks > total) {
        set_error("ecsq_il_decode: bad shape / block range");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int warps = 4;
    k_ecsq_il_decode<<<(nblocks + warps - 1) / warps, warps * 32, 0, ctx->stream>>>(
        dptr<uint8_t>(streams), dptr<uint64_t>(offsets), dptr<uint32_t>(tbl), dptr<int8_t>(out), rows, cols, row_block,
        block0, nblocks, err ? dptr<int>(err) : nullptr);
    return launch_status("ecsq_il_decode");
}

// ---- v9: ECSQ-IL fused execution ----------------------------------------------------
static bool il_args_ok(int32_t rows, int32_t cols, int32_t row_block, int32_t block0, int32_t nblocks) {
    const int total = (rows + row_block - 1) / (row_block > 0 ? row_block : 1);
    return rows > 0 && cols > 0 && row_block > 0 && block0 >= 0 && nblocks > 0 && block0 + nblocks <= total;
}

atse_cuda_status atse_cuda_ecsq_il_decode_i8_fast(atse_cuda_ctx* ctx, uint64_t streams, uint64_t offsets, uint64_t tbl,
                                                 uint64_t out, int32_t rows, int32_t cols, int32_t row_block,
                                                 int32_t block0, int32_t nblocks, uint64_t err) {
    ATSE_ENTER(ctx);
    if (!il_args_ok(rows, cols, row_block, block0, nblocks)) {
        set_error("ecsq_il_decode_i8_fast: bad shape / block range");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int warps = 4;
    k_ecsq_il_decode_fast<<<(nblocks + warps - 1) / warps, warps * 32, 0, ctx->stream>>>(
        dptr<uint8_t>(streams), dptr<uint64_t>(offsets), dptr<uint32_t>(tbl), dptr<int8_t>(out), rows, cols, row_block,
        block0, nblocks, err ? dptr<int>(err) : nullptr);
    return launch_status("ecsq_il_decode_i8_fast");
}

static atse_cuda_status ecsq_il_gemv_rows(atse_cuda_ctx* ctx, uint64_t streams, uint64_t offsets, uint64_t tbl,
                                          uint64_t aux, uint64_t x, uint64_t y, int32_t m, int32_t rows, int32_t cols,
                                          int32_t row_block, uint64_t err) {
    if (m < 1 || m > 4 || cols % 32 != 0 || !il_args_ok(rows, cols, row_block, 0, 1)) {
        set_error("ecsq_il_gemv: needs 1 <= m <= 4, cols % 32 == 0, rows > 0, row_block > 0");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    // per-device opt-in shared memory limit and one-time function attributes (host calls per
    // launch would otherwise add microseconds of idle GPU time to every non-graph launch)
    static std::atomic<int> optin_cache[64];
    static std::atomic<int> attr_set[64][2];
    const int dev = ctx->device >= 0 && ctx->device < 64 ? ctx->device : 0;
    int optin = optin_cache[dev].load(std::memory_order_relaxed);
    if (optin == 0) {
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, ctx->device);
        optin_cache[dev].store(optin, std::memory_order_relaxed);
    }
    const int table = (int)PROB_SCALE * 4;
    int warps = 4;
    while (warps > 1 && table + warps * cols > optin) --warps;
    const size_t bytes = (size_t)table + (size_t)warps * cols;
    if ((int)bytes > optin) {
        set_error("ecsq_il_gemv: row tile does not fit in shared memory");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int nb = (rows + row_block - 1) / row_block;
    const dim3 grid((nb + warps - 1) / warps);
    int* e = err ? dptr<int>(err) : nullptr;
    if (m == 1) {
        if (bytes > 48 * 1024 && attr_set[dev][0].load(std::memory_order_relaxed) < (int)bytes) {
            cudaFuncSetAttribute(k_ecsq_il_gemv_rows<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, optin);
            attr_set[dev][0].store(optin, std::memory_order_relaxed);
        }
        k_ecsq_il_gemv_rows<1><<<grid, warps * 32, bytes, ctx->stream>>>(
            dptr<uint8_t>(streams), dptr<uint64_t>(offsets), dptr<uint32_t>(tbl), dptr<float>(aux), dptr<float>(x),
            dptr<float>(y), m, rows, cols, row_block, e);
    } else {
        if (bytes > 48 * 1024 && attr_set[dev][1].load(std::memory_order_relaxed) < (int)bytes) {
            cudaFuncSetAttribute(k_ecsq_il_gemv_rows<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, optin);
            attr_set[dev][1].store(optin, std::memory_order_relaxed);
        }
        k_ecsq_il_gemv_rows<4><<<grid, warps * 32, bytes, ctx->stream>>>(
            dptr<uint8_t>(streams), dptr<uint64_t>(offsets), dptr<uint32_t>(tbl), dptr<float>(aux), dptr<float>(x),
            dptr<float>(y), m, rows, cols, row_block, e);
    }
    return launch_status("ecsq_il_gemv(rows)");
}

atse_cuda_status atse_cuda_ecsq_il_gemv(atse_cuda_ctx* ctx, uint64_t streams, uint64_t offsets, uint64_t tbl,
                                       uint64_t aux, uint64_t x, uint64_t y, int32_t m, int32_t rows, int32_t cols,
                                       int32_t row_block, int32_t variant, uint64_t err) {
    ATSE_ENTER(ctx);
    if (variant == 1) return ecsq_il_gemv_rows(ctx, streams, offsets, tbl, aux, x, y, m, rows, cols, row_block, err);
    if (variant != 0) {
        set_error("ecsq_il_gemv: variant must be 0 (register-fused) or 1 (shared-memory row tile)");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    if (m < 1 || m > 4 || cols % 32 != 0 || !il_args_ok(rows, cols, row_block, 0, 1)) {
        set_error("ecsq_il_gemv: needs 1 <= m <= 4, cols % 32 == 0, rows > 0, row_block > 0");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int nb = (rows + row_block - 1) / row_block;
    const int warps = 4;
    const dim3 grid((nb + warps - 1) / warps);
    int* e = err ? dptr<int>(err) : nullptr;
    if (m == 1)
        k_ecsq_il_gemv<1><<<grid, warps * 32, 0, ctx->stream>>>(dptr<uint8_t>(streams), dptr<uint64_t>(offsets),
                                                               dptr<uint32_t>(tbl), dptr<float>(aux), dptr<float>(x),
                                                               dptr<float>(y), m, rows, cols, row_block, e);
    else
        k_ecsq_il_gemv<4><<<grid, warps * 32, 0, ctx->stream>>>(dptr<uint8_t>(streams), dptr<uint64_t>(offsets),
                                                               dptr<uint32_t>(tbl), dptr<float>(aux), dptr<float>(x),
                                                               dptr<float>(y), m, rows, cols, row_block, e);
    return launch_status("ecsq_il_gemv");
}

atse_cuda_status atse_cuda_ecsq_il_decode_bf16(atse_cuda_ctx* ctx, uint64_t streams, uint64_t offsets, uint64_t tbl,
                                              uint64_t aux, uint64_t out, int32_t rows, int32_t cols,
                                              int32_t row_block, int32_t row0, int32_t nrows, uint64_t err) {
    ATSE_ENTER(ctx);
    if (rows <= 0 || cols <= 0 || cols % 32 != 0 || row_block <= 0 || row0 < 0 || nrows <= 0 || row0 + nrows > rows) {
        set_error("ecsq_il_decode_bf16: bad shape (cols % 32 != 0) / row range");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int b0 = row0 / row_block, b1 = (row0 + nrows + row_block - 1) / row_block;
    const int warps = 4;
    k_ecsq_il_bf16<<<(b1 - b0 + warps - 1) / warps, warps * 32, 0, ctx->stream>>>(
        dptr<uint8_t>(streams), dptr<uint64_t>(offsets), dptr<uint32_t>(tbl), dptr<float>(aux),
        dptr<__nv_bfloat16>(out), rows, cols, row_block, b0, b1 - b0, row0, nrows, err ? dptr<int>(err) : nullptr);
    return launch_status("ecsq_il_decode_bf16");
}

atse_cuda_status atse_cuda_ecsq_il_gemv_group(atse_cuda_ctx* ctx, const atse_cuda_ecsq_il_part* parts, int32_t count,
                                             uint64_t x, int32_t m, int32_t cols, uint64_t err) {
    ATSE_ENTER(ctx);
    if (!parts || count < 1 || count > 4 || m < 1 || m > 4 || cols <= 0 || cols % 32 != 0) {
        set_error("ecsq_il_gemv_group: needs 1..4 parts, 1 <= m <= 4, cols % 32 == 0");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    const int warps = 4;
    IlGroup g{};
    g.count = count;
    int ctas = 0;
    for (int i = 0; i < count; ++i) {
        const atse_cuda_ecsq_il_part& q = parts[i];
        if (q.rows <= 0 || q.row_block <= 0) {
            set_error("ecsq_il_gemv_group: bad part shape");
            return ATSE_CUDA_ERR_INVALID_ARG;
        }
        g.p[i] = IlPart{dptr<uint8_t>(q.streams), dptr<uint64_t>(q.offsets), dptr<uint32_t>(q.tbl), dptr<float>(q.aux),
                        dptr<float>(q.y), q.rows, q.row_block, ctas};
        ctas += ((q.rows + q.row_block - 1) / q.row_block + warps - 1) / warps;
    }
    int* e = err ? dptr<int>(err) : nullptr;
    if (m == 1) k_ecsq_il_gemv_group<1><<<ctas, warps * 32, 0, ctx->stream>>>(g, dptr<float>(x), m, cols, e);
    else k_ecsq_il_gemv_group<4><<<ctas, warps * 32, 0, ctx->stream>>>(g, dptr<float>(x), m, cols, e);
    return launch_status("ecsq_il_gemv_group");
}

}  // extern "C"

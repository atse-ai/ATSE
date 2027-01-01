/*
 * ATSE CUDA backend: stable C ABI (see docs/design/cuda-abi.md).
 *
 * Rules:
 *  - Plain C types only; no C++ types cross this boundary.
 *  - Every fallible function returns atse_cuda_status; details are available
 *    from atse_cuda_last_error() (thread-local, valid until the next call on
 *    the same thread).
 *  - All work on a context is enqueued on that context's single stream and is
 *    asynchronous. Only functions documented as "synchronizes" block.
 *  - Device pointers are opaque `uint64_t` handles on the Rust side.
 *  - Bump ATSE_CUDA_ABI_VERSION on any incompatible change.
 *
 * Data conventions for tensor ops: row-major; activations f32 unless named
 * *_bf16; weights bf16 [out, in]; quantized weights follow FORMAT_SPEC §4.5
 * (q codes, then f16 scales, then f16 mins for asymmetric schemes).
 */
#ifndef ATSE_CUDA_H
#define ATSE_CUDA_H

#include <stdint.h>

#if defined(_WIN32)
#  if defined(ATSE_CUDA_BUILDING)
#    define ATSE_CUDA_API __declspec(dllexport)
#  else
#    define ATSE_CUDA_API __declspec(dllimport)
#  endif
#else
#  define ATSE_CUDA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ATSE_CUDA_ABI_VERSION 11u

typedef enum atse_cuda_status {
    ATSE_CUDA_OK = 0,
    ATSE_CUDA_ERR_NO_DEVICE = 1,
    ATSE_CUDA_ERR_INVALID_ARG = 2,
    ATSE_CUDA_ERR_RUNTIME = 3,
    ATSE_CUDA_ERR_SELFTEST_MISMATCH = 4,
    ATSE_CUDA_ERR_OUT_OF_MEMORY = 5,
    ATSE_CUDA_ERR_CUBLAS = 6
} atse_cuda_status;

typedef struct atse_cuda_device_info {
    char name[256];
    int32_t cc_major;
    int32_t cc_minor;
    uint64_t total_mem_bytes;
    uint64_t free_mem_bytes;
    int32_t multiprocessors;
    int32_t pci_bus_id;
    int32_t pci_device_id;
    int32_t reserved;
} atse_cuda_device_info;

typedef struct atse_cuda_pool_stats {
    uint64_t in_use_bytes;      /* handed out to callers */
    uint64_t cached_bytes;      /* freed by callers, kept for reuse */
    uint64_t peak_in_use_bytes;
    uint64_t device_allocs;     /* cudaMalloc calls */
    uint64_t pool_hits;         /* allocations served from the cache */
    uint64_t arena_bytes;       /* (v5) size of the reserved arena (0 = none) */
    uint64_t arena_used_bytes;  /* (v5) bytes of the arena handed out so far */
} atse_cuda_pool_stats;

typedef struct atse_cuda_ctx atse_cuda_ctx;

/* ---- discovery (v1) ---------------------------------------------------- */
ATSE_CUDA_API uint32_t atse_cuda_abi_version(void);
ATSE_CUDA_API const char* atse_cuda_last_error(void);
ATSE_CUDA_API atse_cuda_status atse_cuda_versions(int32_t* driver_version, int32_t* runtime_version);
ATSE_CUDA_API atse_cuda_status atse_cuda_device_count(int32_t* out_count);
ATSE_CUDA_API atse_cuda_status atse_cuda_device_info_get(int32_t device, atse_cuda_device_info* out);
/* Synchronizes. Proves that device code in this build runs on `device`. */
ATSE_CUDA_API atse_cuda_status atse_cuda_selftest(int32_t device, uint64_t n_elements);

/* ---- context: device + stream + cuBLAS + memory pool -------------------- */
ATSE_CUDA_API atse_cuda_status atse_cuda_ctx_create(int32_t device, atse_cuda_ctx** out);
/* Synchronizes, frees all pool memory. */
ATSE_CUDA_API void atse_cuda_ctx_destroy(atse_cuda_ctx* ctx);
ATSE_CUDA_API atse_cuda_status atse_cuda_synchronize(atse_cuda_ctx* ctx);

/* ---- memory ------------------------------------------------------------ */
/* Pool allocation (256-byte aligned). Freed blocks are cached per size class. */
ATSE_CUDA_API atse_cuda_status atse_cuda_malloc(atse_cuda_ctx* ctx, uint64_t bytes, uint64_t* out_ptr);
/* Returns the block to the pool; safe w.r.t. work already enqueued on the context stream. */
ATSE_CUDA_API atse_cuda_status atse_cuda_free(atse_cuda_ctx* ctx, uint64_t ptr);
/* Synchronizes; releases cached (unused) pool memory to the driver. */
ATSE_CUDA_API atse_cuda_status atse_cuda_pool_trim(atse_cuda_ctx* ctx);
/* (v5) Reserve one device allocation of `bytes`; later requests >= 1 MiB are carved
 * from it (64 KiB granularity) until it is exhausted, then fall back to cudaMalloc.
 * Avoids the driver's per-allocation rounding of large blocks. At most once per context. */
ATSE_CUDA_API atse_cuda_status atse_cuda_pool_reserve(atse_cuda_ctx* ctx, uint64_t bytes);
ATSE_CUDA_API atse_cuda_status atse_cuda_pool_stats_get(atse_cuda_ctx* ctx, atse_cuda_pool_stats* out);
ATSE_CUDA_API atse_cuda_status atse_cuda_mem_info(atse_cuda_ctx* ctx, uint64_t* free_bytes, uint64_t* total_bytes);
ATSE_CUDA_API atse_cuda_status atse_cuda_host_alloc_pinned(uint64_t bytes, void** out);
ATSE_CUDA_API atse_cuda_status atse_cuda_host_free_pinned(void* ptr);
/* X5c: host-to-device copy on the context's side stream, ordered after the context stream's work enqueued so far;
 * atse_cuda_side_join: the context stream waits for the side stream's copies. */
ATSE_CUDA_API atse_cuda_status atse_cuda_side_h2d(atse_cuda_ctx* ctx, uint64_t dst, const void* src, uint64_t bytes);
ATSE_CUDA_API atse_cuda_status atse_cuda_side_join(atse_cuda_ctx* ctx);
/* 12-31: copies on the side stream that wait only for the work enqueued before side_mark; `half` (0 / 1): the part of a small
 * page-locked ring the bytes come from, free again after side_wait. */
ATSE_CUDA_API atse_cuda_status atse_cuda_side_mark(atse_cuda_ctx* ctx);
ATSE_CUDA_API atse_cuda_status atse_cuda_side_put(atse_cuda_ctx* ctx, uint64_t dst, const void* src, uint64_t bytes, int32_t half);
ATSE_CUDA_API atse_cuda_status atse_cuda_side_wait(atse_cuda_ctx* ctx, int32_t half);

/* 12-29: a layer's exchange with the processor inside a launch graph (kernels/moe_signal.cu). post: x [nx], w [ns], idx [ns] (32-bit words)
 * to page-locked `host`, then *flag = 1. take: waits until *flag != 0 (about 1 s, then *late = 1); 2: o [n] += host [n], 1: nothing. */
ATSE_CUDA_API atse_cuda_status atse_cuda_moe_post(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t idx, int32_t nx, int32_t ns, uint64_t host,
                                                  uint64_t flag);
ATSE_CUDA_API atse_cuda_status atse_cuda_flush(atse_cuda_ctx* ctx);
ATSE_CUDA_API atse_cuda_status atse_cuda_fork(atse_cuda_ctx* ctx, int32_t b);
ATSE_CUDA_API atse_cuda_status atse_cuda_unfork(atse_cuda_ctx* ctx);
ATSE_CUDA_API atse_cuda_status atse_cuda_join(atse_cuda_ctx* ctx);
ATSE_CUDA_API atse_cuda_status atse_cuda_side_h2d_many(atse_cuda_ctx* ctx, int32_t n, const uint64_t* dst, const void* const* src,
                                                       const uint64_t* bytes);
ATSE_CUDA_API atse_cuda_status atse_cuda_moe_take(atse_cuda_ctx* ctx, uint64_t o, uint64_t host, int32_t n, uint64_t flag, uint64_t late);

ATSE_CUDA_API atse_cuda_status atse_cuda_memcpy_h2d(atse_cuda_ctx* ctx, uint64_t dst, const void* src, uint64_t bytes);
ATSE_CUDA_API atse_cuda_status atse_cuda_memcpy_d2h(atse_cuda_ctx* ctx, void* dst, uint64_t src, uint64_t bytes);
ATSE_CUDA_API atse_cuda_status atse_cuda_memcpy_d2d(atse_cuda_ctx* ctx, uint64_t dst, uint64_t src, uint64_t bytes);
ATSE_CUDA_API atse_cuda_status atse_cuda_memset(atse_cuda_ctx* ctx, uint64_t dst, int32_t value, uint64_t bytes);
/* Strided device copy: `height` rows of `width` bytes, row pitches in bytes (v4). */
ATSE_CUDA_API atse_cuda_status atse_cuda_memcpy2d_d2d(atse_cuda_ctx* ctx, uint64_t dst, uint64_t dpitch, uint64_t src,
                                                      uint64_t spitch, uint64_t width, uint64_t height);

/* ---- timing ------------------------------------------------------------ */
/* Records an event on the context stream; returns an opaque event id. */
ATSE_CUDA_API atse_cuda_status atse_cuda_event_record(atse_cuda_ctx* ctx, uint64_t* out_event);
/* Synchronizes on `end`; milliseconds between two recorded events. Destroys both. */
ATSE_CUDA_API atse_cuda_status atse_cuda_event_elapsed_ms(atse_cuda_ctx* ctx, uint64_t start, uint64_t end, float* out_ms);

/* ---- dense ops ----------------------------------------------------------- */
/* y[M,N] (f32) = x[M,K] (bf16) · W[N,K]^T (bf16) (+ beta·y). cuBLAS, f32 accumulate. */
ATSE_CUDA_API atse_cuda_status atse_cuda_gemm_bf16(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t y,
                                                   int32_t m, int32_t n, int32_t k, float beta);
/* As atse_cuda_gemm_bf16, with row stride `ldc` >= n (elements) for y: writes a column block of a wider
 * row-major y in place (row tiles of a weight without a staging copy). Additive in ABI v11. */
ATSE_CUDA_API atse_cuda_status atse_cuda_gemm_bf16_ldc(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t y,
                                                       int32_t m, int32_t n, int32_t k, int32_t ldc, float beta);
/* y[M,N] (f32) = x[M,K] (f32) . W[N,K]^T (bf16) for small M (decode), without
 * converting x. Requires K % 8 == 0 and 16-byte aligned x and W. */
ATSE_CUDA_API atse_cuda_status atse_cuda_gemv_bf16(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t y,
                                                   int32_t m, int32_t n, int32_t k);
ATSE_CUDA_API atse_cuda_status atse_cuda_f32_to_bf16(atse_cuda_ctx* ctx, uint64_t src, uint64_t dst, uint64_t n);
ATSE_CUDA_API atse_cuda_status atse_cuda_bf16_to_f32(atse_cuda_ctx* ctx, uint64_t src, uint64_t dst, uint64_t n);
/* out[r,:] = x[r,:] / rms(x[r,:]) * w; x f32 [rows, cols], w f32 [cols].
 * out_bf16 != 0 -> out is bf16, else f32. In-place allowed when out is f32. */
ATSE_CUDA_API atse_cuda_status atse_cuda_rmsnorm(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t out,
                                                 int32_t rows, int32_t cols, float eps, int32_t out_bf16);
/* In-place rotary embedding (rotate-half / NeoX layout) on x f32 [tokens, heads, head_dim];
 * positions i32 [tokens] (device). */
ATSE_CUDA_API atse_cuda_status atse_cuda_rope(atse_cuda_ctx* ctx, uint64_t x, uint64_t positions,
                                              int32_t tokens, int32_t heads, int32_t head_dim, float theta);
/* Write k,v f32 [tokens, kv_heads, head_dim] into caches [kv_heads, max_tokens, head_dim] at positions.
 * kv_half != 0: caches hold f16 (half the memory), else f32. (v4) */
ATSE_CUDA_API atse_cuda_status atse_cuda_kv_store(atse_cuda_ctx* ctx, uint64_t k, uint64_t v, uint64_t k_cache,
                                                  uint64_t v_cache, uint64_t positions, int32_t tokens,
                                                  int32_t kv_heads, int32_t head_dim, int32_t max_tokens,
                                                  int32_t kv_half);
/* Causal attention. q f32 [tokens, heads, head_dim]; caches as above; query t attends to
 * cache rows 0..positions[t] inclusive (read from device memory). out f32 [tokens, heads, head_dim].
 * n_ctx: upper bound on positions[t]+1 (<= max_tokens); a fixed n_ctx (e.g. max_tokens) makes
 * the launch independent of the sequence length, so it can be captured in a CUDA graph.
 * scratch: >= heads * tokens * (2*n_ctx + 2*head_dim) f32. GQA: heads % kv_heads == 0.
 * kv_half: caches are f16 (as written by kv_store with kv_half); math accumulates in f32. (v4)
 * tokens >= 16 uses cuBLAS strided-batched GEMMs; fewer tokens use direct kernels. */
ATSE_CUDA_API atse_cuda_status atse_cuda_attention(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_cache, uint64_t v_cache,
                                                   uint64_t positions, uint64_t out, uint64_t scratch,
                                                   int32_t tokens, int32_t heads, int32_t kv_heads, int32_t head_dim,
                                                   int32_t max_tokens, int32_t n_ctx, int32_t kv_half);
/* out (bf16 or f32) [rows, cols] = silu(gate) * up; gate/up f32 [rows, cols]. */
ATSE_CUDA_API atse_cuda_status atse_cuda_silu_mul(atse_cuda_ctx* ctx, uint64_t gate, uint64_t up, uint64_t out,
                                                  uint64_t n, int32_t out_bf16);
/* x[i] += y[i] (f32). */
ATSE_CUDA_API atse_cuda_status atse_cuda_add(atse_cuda_ctx* ctx, uint64_t x, uint64_t y, uint64_t n);
/* out f32 [tokens, hidden] = table bf16 [vocab, hidden][ids[t]]; ids i32 device.
 * Callers must validate ids (< vocab) on the host; out-of-range ids yield zero rows. */
ATSE_CUDA_API atse_cuda_status atse_cuda_embedding(atse_cuda_ctx* ctx, uint64_t table, uint64_t ids, uint64_t out,
                                                   int32_t tokens, int32_t hidden, int32_t vocab);
/* out i32 [rows] = argmax over cols of x f32 [rows, cols]. */
ATSE_CUDA_API atse_cuda_status atse_cuda_argmax(atse_cuda_ctx* ctx, uint64_t x, uint64_t out, int32_t rows, int32_t cols);
/* 2026-12-24 (optional): out [rows][2] = { i32 argmax, f32 softmax probability of it } of x f32 [rows, cols]. */
ATSE_CUDA_API atse_cuda_status atse_cuda_draft_pick(atse_cuda_ctx* ctx, uint64_t x, uint64_t out, int32_t rows, int32_t cols);
/* 2026-12-24 (optional): q8_i8_gemv / _mt over the first `rows` of the n rows only; y [m, rows], same values. */
ATSE_CUDA_API atse_cuda_status atse_cuda_q8_i8_gemv_first(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload,
                                                         uint64_t y, int32_t n, int32_t rows, int32_t k, int32_t group, int32_t m);
/* (v5) Online log-sum-exp over a column tile: x f32 [rows, cols] holds logits of columns
 * [col0, col0+cols); state f32 [rows, 3] = (running max, running sum of exp(x - max),
 * logit of the row's target column, written when targets[r] falls in this tile).
 * Initialize state to (-inf, 0, nan). log p(target) = state[2] - (state[0] + log(state[1])). */
ATSE_CUDA_API atse_cuda_status atse_cuda_lse_update(atse_cuda_ctx* ctx, uint64_t x, int32_t rows, int32_t cols,
                                                    int32_t col0, uint64_t targets, uint64_t state);
/* (12-30) Running top-k over the same column tiles: vals f32 [rows, k] / ids i32 [rows, k], sorted largest first,
 * updated with x [rows, cols] of columns [col0, col0+cols). Initialize vals to -inf, ids to -1. k <= 64. */
ATSE_CUDA_API atse_cuda_status atse_cuda_topk_update(atse_cuda_ctx* ctx, uint64_t x, int32_t rows, int32_t cols,
                                                     int32_t col0, int32_t k, uint64_t vals, uint64_t ids);

/* ---- quantized ops (FORMAT_SPEC §4.5 payload) --------------------------- */
/* Reconstruct rows [row0, row0+nrows) of W [rows, cols] as bf16 [nrows, cols] from a quantized
 * payload on the device (row ranges since v4, for bounded-memory tiling). */
ATSE_CUDA_API atse_cuda_status atse_cuda_dequant_bf16(atse_cuda_ctx* ctx, uint64_t payload, uint64_t out,
                                                      int32_t rows, int32_t cols, int32_t group, int32_t bits,
                                                      int32_t symmetric, int32_t row0, int32_t nrows);
/* y[M,N] f32 = x[M,K] f32 · dequant(W)[N,K]^T, without materializing W.
 * Optimized for small M (decode); correct for any M. */
ATSE_CUDA_API atse_cuda_status atse_cuda_qgemv(atse_cuda_ctx* ctx, uint64_t x, uint64_t payload, uint64_t y,
                                               int32_t m, int32_t n, int32_t k, int32_t group, int32_t bits,
                                               int32_t symmetric);

/* ---- vector-codebook weights (v4; residual stages since v5; FORMAT_SPEC §4.5.3 payload) ---- */
/* Reconstruct rows [row0, row0+nrows) of a VQ-encoded W as bf16 [nrows, cols]
 * (any dim <= 16, index_bits <= 16, 1..4 residual stages). */
ATSE_CUDA_API atse_cuda_status atse_cuda_vq_dequant_bf16(atse_cuda_ctx* ctx, uint64_t payload, uint64_t out,
                                                         int32_t rows, int32_t cols, int32_t dim,
                                                         int32_t index_bits, int32_t group, int32_t stages,
                                                         int32_t row0, int32_t nrows);
/* y[M,N] f32 = x[M,K] f32 . W^T, W VQ-encoded, without materializing W.
 * Fused kernel: dim 4 or 8, index_bits == 8, 1..4 stages, K and group multiples of 4*dim. */
ATSE_CUDA_API atse_cuda_status atse_cuda_vq_gemv(atse_cuda_ctx* ctx, uint64_t x, uint64_t payload, uint64_t y,
                                                 int32_t m, int32_t n, int32_t k, int32_t dim, int32_t index_bits,
                                                 int32_t group, int32_t stages);

/* ---- ATSE-NRA weights (v6; docs/formats/NRA_BINARY_FORMAT.md v0.1, docs/formats/NRA_EXECUTION.md) ----
 * kind 1 SSF, 2 SSFG, 3 SBE (4 ECSQ is not executed on the GPU in v0.1).
 * words: the stored bit fields (SSF/SSFG codes then SSFG modifiers; SBE planes), as in the payload.
 * aux:   f32 fields decoded from LS16 by the caller: SSF/SSFG r[n], c[k], table[2^bits],
 *        SSFG modifier table[16]; SBE c[k], alpha[n*bits]. cols % 32 == 0. */
/* Reconstruct rows [row0, row0+nrows) as bf16 [nrows, cols]. */
ATSE_CUDA_API atse_cuda_status atse_cuda_nra_dequant_bf16(atse_cuda_ctx* ctx, uint64_t words, uint64_t aux,
                                                          uint64_t out, int32_t rows, int32_t cols, int32_t kind,
                                                          int32_t bits, int32_t group, int32_t row0, int32_t nrows);
/* y[M,N] f32 = x[M,K] f32 . W^T, each weight evaluated in registers from its stored state. */
ATSE_CUDA_API atse_cuda_status atse_cuda_nra_gemv(atse_cuda_ctx* ctx, uint64_t x, uint64_t words, uint64_t aux,
                                                  uint64_t y, int32_t m, int32_t n, int32_t k, int32_t kind,
                                                  int32_t bits, int32_t group);

/* ---- ATSE-NRA ECSQ (v7; docs/formats/ECSQ_GPU.md) ----
 * streams/offsets: the stored rANS streams and their u64 offsets [n_blocks+1];
 * aux: f32 r[rows], c[cols], delta. err: optional device int set to 1 on an invalid stream. */
/* Decode row blocks [block0, block0+nblocks) into int8 states out[(rows of those blocks), cols]. */
ATSE_CUDA_API atse_cuda_status atse_cuda_ecsq_decode_i8(atse_cuda_ctx* ctx, uint64_t streams, uint64_t offsets,
                                                        uint64_t out, int32_t rows, int32_t cols, int32_t row_block,
                                                        int32_t block0, int32_t nblocks, uint64_t err);
/* y[t, row0+i] = r * delta * sum_j q[i, j] c_j x[t, j] for the int8 tile q of rows [row0, row0+nrows). */
ATSE_CUDA_API atse_cuda_status atse_cuda_ecsq_gemv_i8(atse_cuda_ctx* ctx, uint64_t x, uint64_t q, uint64_t aux,
                                                      uint64_t y, int32_t m, int32_t n, int32_t k, int32_t row0,
                                                      int32_t nrows);
/* bf16 rows [row0, row0+nrows) from an int8 tile whose first row is q_row0 (canonical values). */
ATSE_CUDA_API atse_cuda_status atse_cuda_ecsq_i8_to_bf16(atse_cuda_ctx* ctx, uint64_t q, uint64_t aux, uint64_t out,
                                                         int32_t n, int32_t k, int32_t q_row0, int32_t row0,
                                                         int32_t nrows);

/* ECSQ-IL (v8; params version 2): one warp per row block, 32 parallel lanes.
 * tbl: u32 freq[256], u32 cum[256], u8 slot[4096] of the shared per-tensor model. */
ATSE_CUDA_API atse_cuda_status atse_cuda_ecsq_il_decode_i8(atse_cuda_ctx* ctx, uint64_t streams, uint64_t offsets,
                                                           uint64_t tbl, uint64_t out, int32_t rows, int32_t cols,
                                                           int32_t row_block, int32_t block0, int32_t nblocks,
                                                           uint64_t err);

/* ---- ECSQ-IL fused execution (v9; docs/formats/ECSQ_IL.md, Phase 3) ----
 * Same streams and aux as atse_cuda_ecsq_il_decode_i8; same decoded states.
 * tbl here = the v8 table followed by u32 packed[4096] (packed[x] = sym | (freq-1) << 8 | (x - cum[sym]) << 20),
 * 22,528 bytes. The stream buffer must be readable up to its length rounded up to a multiple of 4. */
/* Decode to an int8 tile with a packed one-load-per-symbol table (output identical to ecsq_il_decode_i8). */
ATSE_CUDA_API atse_cuda_status atse_cuda_ecsq_il_decode_i8_fast(atse_cuda_ctx* ctx, uint64_t streams, uint64_t offsets,
                                                                uint64_t tbl, uint64_t out, int32_t rows, int32_t cols,
                                                                int32_t row_block, int32_t block0, int32_t nblocks,
                                                                uint64_t err);
/* Fused decode + GEMV over the whole matrix, no int8 tile: y[t, i] = r_i delta sum_j q_ij c_j x[t, j]
 * for t < m (1 <= m <= 4, cols % 32 == 0, the NRA layout rule). Bit-identical to decode_i8 + gemv_i8. */
/* variant 0: register-fused (each decoded symbol is consumed inside the decode loop);
 * variant 1: on-chip row tile (each row decoded into shared memory, then a separate dot-product loop). */
ATSE_CUDA_API atse_cuda_status atse_cuda_ecsq_il_gemv(atse_cuda_ctx* ctx, uint64_t streams, uint64_t offsets,
                                                      uint64_t tbl, uint64_t aux, uint64_t x, uint64_t y, int32_t m,
                                                      int32_t rows, int32_t cols, int32_t row_block, int32_t variant,
                                                      uint64_t err);
/* Fused decode -> canonical bf16 rows [row0, row0+nrows) (out is [nrows, cols], cols % 32 == 0); identical to i8_to_bf16. */
ATSE_CUDA_API atse_cuda_status atse_cuda_ecsq_il_decode_bf16(atse_cuda_ctx* ctx, uint64_t streams, uint64_t offsets,
                                                             uint64_t tbl, uint64_t aux, uint64_t out, int32_t rows,
                                                             int32_t cols, int32_t row_block, int32_t row0,
                                                             int32_t nrows, uint64_t err);

/* Grouped fused GEMV (v10): up to 4 ECSQ-IL matrices sharing x [m, cols] (e.g. q / k / v) in one
 * launch; part i writes y_i [m, rows_i]. Per part identical to atse_cuda_ecsq_il_gemv variant 0. */
typedef struct atse_cuda_ecsq_il_part {
    uint64_t streams, offsets, tbl, aux, y;
    int32_t rows, row_block;
} atse_cuda_ecsq_il_part;
ATSE_CUDA_API atse_cuda_status atse_cuda_ecsq_il_gemv_group(atse_cuda_ctx* ctx, const atse_cuda_ecsq_il_part* parts,
                                                            int32_t count, uint64_t x, int32_t m, int32_t cols,
                                                            uint64_t err);

/* Single-token SSF / SSFG GEMV (v11): xc (k floats, 16-byte aligned scratch) receives x * c, then
 * the GEMV reads only xc. Default; ATSE_NRA_KERNEL=v3|v2|v4|v5|generic (and inapplicable shapes, b5) run
 * atse_cuda_nra_gemv (m = 1) instead. */
ATSE_CUDA_API atse_cuda_status atse_cuda_nra_gemv_xc(atse_cuda_ctx* ctx, uint64_t x, uint64_t xc, uint64_t words,
                                                     uint64_t aux, uint64_t y, int32_t n, int32_t k, int32_t kind,
                                                     int32_t bits, int32_t group);

/* ---- Prefill MMQ for SSF / SSFG b4 (opt-in; additive in ABI v11, optional for callers) ----
 * APPROXIMATE (int8 activations per 32-block of x * c, int8 level table; docs/nra/PREFILL_MMQ_DESIGN.md).
 * supported: ATSE_CUDA_OK if bits == 4, kind SSF / SSFG, k % 128 == 0 (SSFG: group % 32 == 0).
 * quant: q (m*k + m*k/32*4 bytes) <- int8 xq [m, k] then f32 block scales [m, k/32] of x [m, k] * c, where c is
 *        the column-scale field of the linear's aux (aux + n).
 * gemm:  y [m, nrows] f32 = rows [row0, row0 + nrows) of W applied to the quantized activations in q
 *        (int8 tensor-core MMA on sm_80+, dp4a otherwise). */
ATSE_CUDA_API atse_cuda_status atse_cuda_nra_mmq_supported(int32_t k, int32_t kind, int32_t bits, int32_t group);
ATSE_CUDA_API atse_cuda_status atse_cuda_nra_mmq_quant(atse_cuda_ctx* ctx, uint64_t x, uint64_t aux, uint64_t q,
                                                       int32_t m, int32_t n, int32_t k);
ATSE_CUDA_API atse_cuda_status atse_cuda_nra_mmq_gemm(atse_cuda_ctx* ctx, uint64_t q, uint64_t words, uint64_t aux,
                                                      uint64_t y, int32_t m, int32_t n, int32_t k, int32_t kind,
                                                      int32_t bits, int32_t group, int32_t row0, int32_t nrows);

/* ---- Single-token int8 GEMV for SSF / SSFG b4 (Gen 1 D2, opt-in ATSE_DECODE=q8; additive in ABI v11, optional) ----
 * supported: bits 4, SSF / SSFG, k % 32 == 0, SSFG group % 32 == 0.
 * gemv: y [nrows] f32 = rows [row0, row0 + nrows) of W applied to ONE token quantized by atse_cuda_nra_mmq_quant
 *       (m = 1; q = int8 xq [k] then f32 block scales [k/32]); words and q 16-byte aligned. Approximate, as MMQ. */
/* Gen 1 (optional): q8 single-token GEMV of a symmetric 8-bit quant tensor (x quantized to int8 per 32-block inside;
 * scratch >= k + k/8 bytes, 16-byte aligned; k % 32 == 0, group % 32 == 0 or 0). Approximate. */
ATSE_CUDA_API atse_cuda_status atse_cuda_q8_i8_supported(int32_t k, int32_t group, int32_t bits, int32_t symmetric);
ATSE_CUDA_API atse_cuda_status atse_cuda_q8_i8_gemv(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload,
                                                    uint64_t y, int32_t n, int32_t k, int32_t group);
/* Gen 1 D3 (optional): 1..3 NRA linears sharing x (same k / kind / bits / group, rows % 4 == 0) in two launches;
 * qbuf >= nparts * (k + k/8) bytes; words / aux / y / n are host arrays of nparts entries. */
ATSE_CUDA_API atse_cuda_status atse_cuda_nra_q8_gemv_parts(atse_cuda_ctx* ctx, uint64_t x, uint64_t qbuf, int32_t nparts,
                                                           const uint64_t* words, const uint64_t* aux, const uint64_t* y,
                                                           const int32_t* n, int32_t k, int32_t kind, int32_t bits,
                                                           int32_t group);
/* Gen 1 (optional, 2026-11-27, Track 1.1): fused single-token decode prologues, bit-identical to the separate kernels.
 * add_norm_q8: (x += o if o), xn = RMSNorm(x) * w, and the q8 activations (xq [k] int8, s [k/32] f32, stride k + k/8)
 *              of 1..3 linears with NRA aux[p] (n[p] rows) that read xn; k % 128 == 0, k <= 16384, 16-byte aligned.
 * silu_q8:     qbuf <- q8 activations of silu(g) * up for one linear (aux, n rows); silu(g) * up itself not stored.
 * nra_q8_gemv_parts_mixed_nq: nra_q8_gemv_parts_mixed with qbuf already quantized (no quant launch). */
/* Gen 1 (optional, 2026-11-27, Track 3.2, UNTESTED): FP8 prefill path for an NRA linear: x [m, k] f32 -> E4M3 per
 * token, weight row tiles -> bf16 (nra_dequant_bf16) -> E4M3 per row, cuBLASLt FP8 GEMM (TN, f32 out), rescale.
 * y [m, nrows] receives rows row0 .. row0 + nrows; scratch: fp8_scratch_bytes(m, k, tile_rows), 256-byte aligned. */
ATSE_CUDA_API uint64_t atse_cuda_fp8_scratch_bytes(int32_t m, int32_t k, int32_t tile_rows);
ATSE_CUDA_API atse_cuda_status atse_cuda_nra_fp8_linear(atse_cuda_ctx* ctx, uint64_t x, uint64_t words, uint64_t aux,
                                                        uint64_t y, int32_t m, int32_t n, int32_t k, int32_t kind,
                                                        int32_t bits, int32_t group, int32_t row0, int32_t nrows,
                                                        uint64_t scratch, uint64_t scratch_bytes, int32_t tile_rows);
/* Gen 1 (optional, 2026-11-27, Track 2.1, UNTESTED): multi-token (m = 1..8) q8 GEMVs for the speculative-decoding
 * verify step; per token bit-identical to the m = 1 kernels (nra_q8_gemv with ATSE_DECODE_Q8_R = 1, q8_i8_gemv).
 * nra_q8_gemv_mt: q = nra_mmq_quant(m) output (xq [m, k] then s [m, k/32]); b4 or planar b5; y [m, nrows].
 * q8_i8_gemv_mt:  x [m, k] f32, scratch >= m (k + k/8) bytes, y [m, n]. */
/* M1 (2026-12-12): rows per launch of the multi-token q8 GEMVs (32; older builds: 8, without this symbol). */
ATSE_CUDA_API int32_t atse_cuda_q8_mt_max_rows(void);
/* M1 (2026-12-12): tensor-core int8 GEMM for batched decode (any m; sm_80+, k % 64 == 0); x [m, k] f32,
 * scratch >= m (k + k/8) bytes, y [m, n]. Not bit-identical to q8_i8_gemv_mt. */
ATSE_CUDA_API atse_cuda_status atse_cuda_q8_i8_gemm_tc(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload,
                                                      uint64_t y, int32_t n, int32_t k, int32_t group, int32_t m);
/* 12-29: the same with half-size numbers for x (half & 1) and / or y (half & 2). */
ATSE_CUDA_API atse_cuda_status atse_cuda_q8_i8_gemm_tc_half(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload,
                                                           uint64_t y, int32_t n, int32_t k, int32_t group, int32_t m, int32_t half);
ATSE_CUDA_API atse_cuda_status atse_cuda_nra_q8_gemv_mt(atse_cuda_ctx* ctx, uint64_t q, uint64_t words, uint64_t aux,
                                                        uint64_t y, int32_t n, int32_t k, int32_t kind, int32_t bits,
                                                        int32_t group, int32_t row0, int32_t nrows, int32_t m);
/* P2 (optional, 2026-12-13, UNTESTED): tensor-core multi-token GEMM for batched decode of 1..16 tokens, NRA b4 (SSF /
 * SSFG); q = nra_mmq_quant(m) output; y [m, nrows]; sm_80+. Not bit-identical to nra_q8_gemv_mt (f32 order). */
ATSE_CUDA_API atse_cuda_status atse_cuda_nra_tc_small(atse_cuda_ctx* ctx, uint64_t q, uint64_t words, uint64_t aux,
                                                      uint64_t y, int32_t n, int32_t k, int32_t kind, int32_t bits,
                                                      int32_t group, int32_t row0, int32_t nrows, int32_t m);
/* MoE step X2 (optional, 2026-12-13, UNTESTED): device-routed MoE for decode steps (kernels/nra.cu).
 * moe_route: per token, softmax over E (<= 1024) router logits, top-k (<= 16; ties: lower index), weights renormalized
 * when norm; idx [t][k] int32, w [t][k] f32; sg [t] = sigmoid(glog) when glog and sg are non-zero.
 * moe_b4_decode: out [t][H] = sum_j w[t][j] * expert_{idx[t][j]}(x[t]) (+ sg[t] * shared[t] when shared != 0; sg = 0
 * means weight 1). tab = device array of experts, 6 uint64 each: gate words, gate aux, up words, up aux, down words,
 * down aux (NRA b4 SSF / SSFG, one spec for all); H, I multiples of 128; scratch = moe_b4_scratch(t, k, H, I) bytes. */
ATSE_CUDA_API int64_t atse_cuda_moe_b4_scratch(int32_t t, int32_t k, int32_t H, int32_t I);
/* X4 (2026-12-13): u64 words per expert in the moe_b4_decode table: 7 (6 addresses, then the expert's bits, 3 or 4). */
ATSE_CUDA_API int32_t atse_cuda_moe_tab_words(void);
/* X5 (2026-12-14): 1 when moe_b4_decode skips table entries with bits == 0 (cold experts in system RAM). */
ATSE_CUDA_API int32_t atse_cuda_moe_cold_skip(void);
/* 12-19: 1 = the MoE kernels read two-level scales (FORMAT_SPEC 4.5.2, groups of 32) as stored; table group code 3. */
ATSE_CUDA_API int32_t atse_cuda_moe_sub6(void);
/* 12-21: 1 = the MoE kernels read 5-bit codes with uneven levels (expert table format 21 = 5 + 16). */
ATSE_CUDA_API int32_t atse_cuda_moe_uneven5(void);
/* 12-27: 1 when the expert table takes format 36 (4-bit dot trellis). */
ATSE_CUDA_API int32_t atse_cuda_moe_dot4(void);
/* 12-19: smallest prompt piece (tokens) the tensor-core expert kernels take on this context's GPU; 0: not available. */
ATSE_CUDA_API int32_t atse_cuda_moe_gemm(atse_cuda_ctx* ctx);
ATSE_CUDA_API atse_cuda_status atse_cuda_moe_route(atse_cuda_ctx* ctx, uint64_t logits, uint64_t glog, int32_t t,
                                                   int32_t E, int32_t k, int32_t norm, uint64_t idx, uint64_t w,
                                                   uint64_t sg);
ATSE_CUDA_API atse_cuda_status atse_cuda_moe_b4_decode(atse_cuda_ctx* ctx, uint64_t x, uint64_t tab, uint64_t idx,
                                                       uint64_t w, int32_t t, int32_t k, int32_t H, int32_t I,
                                                       int32_t kind, int32_t group, uint64_t scratch, uint64_t shared,
                                                       uint64_t sg, uint64_t out);
ATSE_CUDA_API atse_cuda_status atse_cuda_q8_i8_gemv_mt(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch,
                                                       uint64_t payload, uint64_t y, int32_t n, int32_t k,
                                                       int32_t group, int32_t m);
/* Gen 1 (optional, Track 1.1): the next attention launch also writes the q8 activations of the linear reading its
 * output (aux, n rows of that linear; qbuf k + k/8 bytes); aux == 0 cancels. One-shot. */
ATSE_CUDA_API atse_cuda_status atse_cuda_attention_set_q8out(uint64_t aux, int32_t n, uint64_t qbuf);
ATSE_CUDA_API atse_cuda_status atse_cuda_add_norm_q8(atse_cuda_ctx* ctx, uint64_t x, uint64_t o, uint64_t w,
                                                     uint64_t xn, float eps, int32_t k, uint64_t qbuf, int32_t nparts,
                                                     const uint64_t* aux, const int32_t* n);
ATSE_CUDA_API atse_cuda_status atse_cuda_silu_q8(atse_cuda_ctx* ctx, uint64_t g, uint64_t up, uint64_t aux, int32_t n,
                                                 int32_t k, uint64_t qbuf);
ATSE_CUDA_API atse_cuda_status atse_cuda_nra_q8_gemv_parts_mixed_nq(atse_cuda_ctx* ctx, uint64_t qbuf, int32_t nparts,
                                                                    const uint64_t* words, const uint64_t* aux,
                                                                    const uint64_t* y, const int32_t* n,
                                                                    const int32_t* kinds, const int32_t* bits, int32_t k,
                                                                    int32_t group);
/* Gen 1 (optional, 2026-11-27): Qwen3 q / k per-head RMSNorm + RoPE + KV store in one launch, bit-identical to
 * rmsnorm (q, k) + rope (q, k) + kv_store; q and k are updated in place. */
ATSE_CUDA_API atse_cuda_status atse_cuda_qk_norm_rope_kv(atse_cuda_ctx* ctx, uint64_t q, uint64_t k, uint64_t v,
                                                         uint64_t q_norm, uint64_t k_norm, uint64_t k_cache,
                                                         uint64_t v_cache, uint64_t positions, int32_t tokens,
                                                         int32_t heads, int32_t kv_heads, int32_t head_dim,
                                                         int32_t max_tokens, float eps, float theta, int32_t kv_half);
/* Optional (2026-11-28): scaled RoPE (YaRN and similar) for every later rope / qk_norm_rope_kv launch on `ctx`.
 * `inv_freq`: device pointer to `half` f32 inverse frequencies (half = head_dim / 2; must stay alive), `mscale`
 * multiplies cos and sin. inv_freq = 0 restores unscaled RoPE from theta. Set it before capturing CUDA graphs. */
ATSE_CUDA_API atse_cuda_status atse_cuda_set_rope_freqs(atse_cuda_ctx* ctx, uint64_t inv_freq, int32_t half,
                                                        float mscale);
/* Optional (2026-11-28): KV compression emulation. Quantize-dequantize, in place in the f16 cache, the rows just stored
 * for `positions` (call right after kv_store / qk_norm_rope_kv of the same tokens). k_mode: 0 = K untouched, 1 = per
 * row in groups of k_group values, 2 = per channel over groups of k_group tokens (quantized when a group closes);
 * v_bits 0 = V untouched, else per row in groups of v_group values. bits 2..8; asym = 1: min/max range with offset,
 * 0: symmetric amax. resid: the newest `resid` positions stay f16. Not with the int8 cache (ATSE_KV8). */
ATSE_CUDA_API atse_cuda_status atse_cuda_kv_fakequant(atse_cuda_ctx* ctx, uint64_t k_cache, uint64_t v_cache,
                                                      uint64_t positions, int32_t tokens, int32_t kv_heads,
                                                      int32_t head_dim, int32_t max_tokens, int32_t k_mode,
                                                      int32_t k_bits, int32_t k_group, int32_t v_bits, int32_t v_group,
                                                      int32_t resid, int32_t asym, int32_t flags, float rope_theta);
/* Optional (2026-11-29): tensor-core flash prefill attention (f16 mma, f32 accumulate; not bit-identical to
 * atse_cuda_attention). Causal by positions; f32 q / out [tokens, heads, 128], f16 caches [kv_heads, max_tokens, 128];
 * buffers 16-byte aligned. */
ATSE_CUDA_API atse_cuda_status atse_cuda_attention_flash_tc(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_cache,
                                                            uint64_t v_cache, uint64_t positions, uint64_t out,
                                                            int32_t tokens, int32_t heads, int32_t kv_heads,
                                                            int32_t head_dim, int32_t max_tokens);
/* Optional (2026-11-29): 8-bit KV cache with per-channel K (cuda/kernels/kvc8.cu for the layout). head_dim 128.
 * kvc8_bytes: bytes of each of the two buffers of a layer. kvc8_store: consecutive positions; f32 k (normed, RoPE'd)
 * and v. kvc8_reopen: after a truncation into closed K group `group`. kvc8_dequant: f16 copies of positions
 * 0 .. n_ctx - 1 into [kv_heads][out_tokens][128]. kvc8_attention: single-token attention on the packed cache
 * (scratch: heads * ceil(n_ctx / 128) * 130 floats). */
/* 2026-11-30: tensor-core prefill attention reading the kvc8 buffers directly (bit-identical to kvc8_dequant +
 * attention_flash_tc); consecutive positions. */
ATSE_CUDA_API atse_cuda_status atse_cuda_attention_flash_tc_kvc8(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_buf,
                                                                 uint64_t v_buf, uint64_t positions, uint64_t out,
                                                                 int32_t tokens, int32_t heads, int32_t kv_heads,
                                                                 int32_t head_dim, int32_t max_tokens);
ATSE_CUDA_API uint64_t atse_cuda_kvc8_bytes(int32_t kv_heads, int32_t max_tokens, int32_t head_dim);
/* VRAM plan step 2 (2026-11-30, optional): V format of the following kvc8 launches (4 or 8; default 8) and the
 * bytes of one layer's V buffer in that format (8: = atse_cuda_kvc8_bytes; 4: kv_heads x max_tokens x 80). */
ATSE_CUDA_API atse_cuda_status atse_cuda_kvc8_v_bits(int32_t bits);
ATSE_CUDA_API uint64_t atse_cuda_kvc8_v_bytes(int32_t kv_heads, int32_t max_tokens, int32_t head_dim, int32_t bits);
ATSE_CUDA_API atse_cuda_status atse_cuda_kvc8_store(atse_cuda_ctx* ctx, uint64_t k, uint64_t v, uint64_t k_buf,
                                                    uint64_t v_buf, uint64_t positions, int32_t tokens,
                                                    int32_t kv_heads, int32_t head_dim, int32_t max_tokens);
/* One token (decode, with QKR): q / k RMSNorm + RoPE written back (as atse_cuda_qk_norm_rope_kv), then the kvc8 store. */
ATSE_CUDA_API atse_cuda_status atse_cuda_kvc8_qkr(atse_cuda_ctx* ctx, uint64_t q, uint64_t k, uint64_t v,
                                                  uint64_t q_norm, uint64_t k_norm, uint64_t k_buf, uint64_t v_buf,
                                                  uint64_t positions, int32_t heads, int32_t kv_heads,
                                                  int32_t head_dim, int32_t max_tokens, float eps, float theta);
ATSE_CUDA_API atse_cuda_status atse_cuda_kvc8_reopen(atse_cuda_ctx* ctx, uint64_t k_buf, int32_t kv_heads,
                                                     int32_t max_tokens, int32_t group);
ATSE_CUDA_API atse_cuda_status atse_cuda_kvc8_dequant(atse_cuda_ctx* ctx, uint64_t k_buf, uint64_t v_buf,
                                                      uint64_t k_out, uint64_t v_out, int32_t kv_heads,
                                                      int32_t max_tokens, int32_t out_tokens, int32_t n_ctx);
ATSE_CUDA_API atse_cuda_status atse_cuda_kvc8_attention(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_buf,
                                                        uint64_t v_buf, uint64_t positions, uint64_t out,
                                                        uint64_t scratch, int32_t heads, int32_t kv_heads,
                                                        int32_t head_dim, int32_t max_tokens, int32_t n_ctx);
/* Gen 1 (optional, 2026-11-27): as nra_q8_gemv_parts with one kind / bits per part (b4 kinds 1 / 2 or planar b5
 * kinds 9 / 10; same k and group); outputs bit-identical to the separate launches. */
ATSE_CUDA_API atse_cuda_status atse_cuda_nra_q8_gemv_parts_mixed(atse_cuda_ctx* ctx, uint64_t x, uint64_t qbuf,
                                                                 int32_t nparts, const uint64_t* words,
                                                                 const uint64_t* aux, const uint64_t* y,
                                                                 const int32_t* n, const int32_t* kinds,
                                                                 const int32_t* bits, int32_t k, int32_t group);
/* Gen 1 (optional): residual level override for the q8 decode kernels (-1 = ATSE_DECODE_Q8_RES, 0 / 1 / 2). */
ATSE_CUDA_API atse_cuda_status atse_cuda_q8_res_override(int32_t level);
/* Gen 1 (optional): MMQ residual level table override for the following MMQ launches (-1 = ATSE_MMQ_RES only, 0 = off,
 * 1 = ATSE_MMQ_RES's mode). */
ATSE_CUDA_API atse_cuda_status atse_cuda_mmq_res_override(int32_t on);
/* Gen 1 (optional, 2026-11-27): residual int8 activations in the MMQ prompt path for the following quant / GEMM
 * launches with m > 1 (ATSE_MMQ_ACTRES; -1 = the variable only, 0 = off, 1 = on). On, the quant scratch is twice the
 * plain size: xq1 [m, k] | s1 [m, k/32] f32 | xq2 [m, k] | s1/128 [m, k/32] f32. */
ATSE_CUDA_API atse_cuda_status atse_cuda_mmq_actres_override(int32_t on);
/* 2026-11-30 (optional, tests): MMQ kernel override for the following launches (-1 = ATSE_MMQ_WM; 6 = 2c,
 * 9 = the v3 copy of 2c, 10 .. 15 = producer / consumer variants; see mmq_wm_choice in nra.cu). */
ATSE_CUDA_API atse_cuda_status atse_cuda_mmq_kernel_override(int32_t k);
ATSE_CUDA_API atse_cuda_status atse_cuda_nra_q8_supported(int32_t k, int32_t kind, int32_t bits, int32_t group);
ATSE_CUDA_API atse_cuda_status atse_cuda_nra_q8_gemv(atse_cuda_ctx* ctx, uint64_t q, uint64_t words, uint64_t aux,
                                                     uint64_t y, int32_t n, int32_t k, int32_t kind, int32_t bits,
                                                     int32_t group, int32_t row0, int32_t nrows);

/* ---- CUDA graphs (v3) ---------------------------------------------------- */
/* Start capturing all work enqueued on the context stream (nothing executes).
 * Until graph_end / graph_abort is called on the same thread, device-wide
 * operations of this library on other threads (allocation, free, context
 * creation) wait, so they cannot invalidate the capture. */
ATSE_CUDA_API atse_cuda_status atse_cuda_graph_begin(atse_cuda_ctx* ctx);
/* Finish the capture and instantiate it; returns an opaque executable graph id. */
ATSE_CUDA_API atse_cuda_status atse_cuda_graph_end(atse_cuda_ctx* ctx, uint64_t* out_graph);
/* Abandon a capture started with graph_begin (e.g. after an error). */
ATSE_CUDA_API void atse_cuda_graph_abort(atse_cuda_ctx* ctx);
/* Enqueue one replay of a graph on the context stream. */
ATSE_CUDA_API atse_cuda_status atse_cuda_graph_launch(atse_cuda_ctx* ctx, uint64_t graph);
ATSE_CUDA_API void atse_cuda_graph_destroy(uint64_t graph);

/* ---- hybrid models (optional symbols, 2026-12-02; kernels/hybrid.cu). f32 device buffers unless noted.
 * qk_rope_kv: q projection [tokens][heads][2 * head_dim] (q | gate), k / v [tokens][kv_heads][head_dim]; per-head RMSNorm
 *   (weights already 1 + w), rotate-half RoPE on the first rot_dim dims; q written compact [tokens][heads][head_dim],
 *   k / v stored into the half caches [kv_heads][max_tokens][head_dim].
 * attn_gate: attn [tokens][heads * head_dim] *= sigmoid(gate half of the q projection).
 * conv_silu: depthwise causal conv (kernel 4) + SiLU, state [3][channels] continued and advanced.
 * l2norm_qk: L2-normalize the q and k heads (dk 128) of the conv output in place; q / sqrt(128).
 * gbeta: b, a [tokens][v_heads] -> gb [tokens][g | beta].
 * delta_rule: recurrent gated delta rule; state [v_heads][v_dim][128] (transposed); out [tokens][out_stride].
 * gated_norm: per value head o = w * rmsnorm(o) * silu(z), in place. */
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_qk_rope_kv(atse_cuda_ctx* ctx, uint64_t qg, uint64_t k, uint64_t v,
                                                        uint64_t q_norm, uint64_t k_norm, uint64_t q_out,
                                                        uint64_t k_cache, uint64_t v_cache, uint64_t positions,
                                                        int32_t tokens, int32_t heads, int32_t kv_heads,
                                                        int32_t head_dim, int32_t rot_dim, int32_t max_tokens,
                                                        float eps, float theta);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_attn_gate(atse_cuda_ctx* ctx, uint64_t attn, uint64_t qg, int32_t tokens,
                                                       int32_t heads, int32_t head_dim);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_conv_silu(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t state,
                                                       uint64_t out, int32_t tokens, int32_t channels);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_l2norm_qk(atse_cuda_ctx* ctx, uint64_t x, int32_t tokens, int32_t k_heads,
                                                       int32_t channels);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_gbeta(atse_cuda_ctx* ctx, uint64_t b, uint64_t a, uint64_t a_log,
                                                   uint64_t dt_bias, uint64_t gb, int32_t tokens, int32_t v_heads);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_delta_rule(atse_cuda_ctx* ctx, uint64_t x, uint64_t gb, uint64_t state,
                                                        uint64_t out, int32_t tokens, int32_t v_heads, int32_t k_heads,
                                                        int32_t channels, int32_t v_dim, int32_t out_stride);
/* Single-token int8-activation x int4-weight GEMV for RTN int4 (2026-12-02, ATSE_DECODE=q8; approximate: int8
 * activations per 32-block). scratch >= atse_cuda_q8_i4_scratch_bytes(k), 16-byte aligned. */
ATSE_CUDA_API uint64_t atse_cuda_q8_i4_scratch_bytes(int32_t k);
ATSE_CUDA_API atse_cuda_status atse_cuda_q8_i4_gemv(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload,
                                                   uint64_t y, int32_t n, int32_t k, int32_t group, int32_t symmetric);
/* S3.4 (2026-12-12): q8_i4_gemv for m (1..32) rows of x [m, k]; scratch >= m * atse_cuda_q8_i4_scratch_bytes(k);
 * y [m, n]. Per row bit-identical to atse_cuda_q8_i4_gemv (verify step of speculative decoding, small batches). */
ATSE_CUDA_API atse_cuda_status atse_cuda_q8_i4_gemv_mt(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload,
                                                      uint64_t y, int32_t n, int32_t k, int32_t group, int32_t symmetric,
                                                      int32_t m);
/* S3.4: tensor-core int4 GEMM for batched decode (any m; sm_80+, k % 64 == 0); scratch >= m (k + k/4) bytes.
 * Not bit-identical to q8_i4_gemv_mt. */
ATSE_CUDA_API atse_cuda_status atse_cuda_q8_i4_gemm_tc(atse_cuda_ctx* ctx, uint64_t x, uint64_t scratch, uint64_t payload,
                                                      uint64_t y, int32_t n, int32_t k, int32_t group, int32_t symmetric,
                                                      int32_t m);
/* Embedding rows from an RTN-quantized table (the stored payload: codes, f16 scales, f16 mins when asymmetric);
 * ids [tokens] on the device; out [tokens][hidden] f32, as atse-compression dequantize_f32. */
/* 12-26: the same for a 6-bit symmetric table (16 codes in 3 words, scales after the codes). Graph-safe. */
ATSE_CUDA_API atse_cuda_status atse_cuda_embed_quant6(atse_cuda_ctx* ctx, uint64_t payload, uint64_t ids, uint64_t out,
                                                      int32_t tokens, int32_t vocab, int32_t hidden, int32_t group);
ATSE_CUDA_API atse_cuda_status atse_cuda_embed_quant(atse_cuda_ctx* ctx, uint64_t payload, uint64_t ids, uint64_t out,
                                                     int32_t tokens, int32_t vocab, int32_t hidden, int32_t bits,
                                                     int32_t group, int32_t symmetric);
/* Single-token decode attention for head_dim 256 (split-K over 128-position blocks + merge); q [heads][256] f32,
 * half caches [kv_heads][max_tokens][256]; the work follows positions[0], so a launch sized for max_tokens (CUDA graph)
 * costs only the context present. scratch >= atse_cuda_hyb_attn_decode_scratch_bytes(heads, n_ctx). */
ATSE_CUDA_API uint64_t atse_cuda_hyb_attn_decode_scratch_bytes(int32_t heads, int32_t max_tokens);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_attn_decode(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_cache,
                                                         uint64_t v_cache, uint64_t positions, uint64_t out,
                                                         uint64_t scratch, int32_t heads, int32_t kv_heads,
                                                         int32_t head_dim, int32_t max_tokens, int32_t n_ctx);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_gated_norm(atse_cuda_ctx* ctx, uint64_t o, uint64_t z, uint64_t w,
                                                        int32_t tokens, int32_t v_heads, int32_t v_dim, int32_t stride,
                                                        float eps);
/* 2026-12-05 (UNTESTED). delta_rule_mode: atse_cuda_hyb_delta_rule with an explicit kernel: mode 0 = the default choice
 * (ATSE_HYB_DELTA: unset = recurrent, "chunk" = fp32 chunked, "tc" = tensor-core chunked), 1 = recurrent (the decode
 * step's arithmetic per token; speculative verify steps), 2 = fp32 chunked, 3 = tensor-core chunked (TF32 MMA, sm_80+,
 * falls back to 2 on older GPUs). */
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_delta_rule_mode(atse_cuda_ctx* ctx, uint64_t x, uint64_t gb,
                                                             uint64_t state, uint64_t out, int32_t tokens,
                                                             int32_t v_heads, int32_t k_heads, int32_t channels,
                                                             int32_t v_dim, int32_t out_stride, int32_t mode);
/* 8-bit KV cache for head_dim 256 (hybrid full attention; the scheme of kvc8.cu: K 8-bit per channel over groups of 128
 * positions with an f16 ring for the open group, V 8-bit per row). K buffer: u8 codes [kv_heads][max_tokens][256],
 * f32 lo [kv_heads][groups][256], f32 scale [kv_heads][groups][256], f16 ring [kv_heads][128][256]. V buffer: u8 codes
 * [kv_heads][max_tokens][256], f32 lo [kv_heads][max_tokens], f32 scale [kv_heads][max_tokens].
 * kv8_bytes: which 0 = K buffer, 1 = V buffer. qk_rope_kv8: as qk_rope_kv; the roped k is written back into k (f32),
 * then stored (positions consecutive). kv8_attn_decode: as hyb_attn_decode on the packed cache (same scratch size).
 * kv8_dequant: f16 [kv_heads][out_tokens][256] copies of positions 0 .. n_ctx - 1. kv8_reopen: after a rewind into closed
 * group `group`, its rows back into the ring. */
ATSE_CUDA_API uint64_t atse_cuda_hyb_kv8_bytes(int32_t kv_heads, int32_t max_tokens, int32_t which);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_qk_rope_kv8(atse_cuda_ctx* ctx, uint64_t qg, uint64_t k, uint64_t v,
                                                         uint64_t q_norm, uint64_t k_norm, uint64_t q_out,
                                                         uint64_t k_buf, uint64_t v_buf, uint64_t positions,
                                                         int32_t tokens, int32_t heads, int32_t kv_heads,
                                                         int32_t head_dim, int32_t rot_dim, int32_t max_tokens,
                                                         float eps, float theta);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_kv8_attn_decode(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_buf,
                                                             uint64_t v_buf, uint64_t positions, uint64_t out,
                                                             uint64_t scratch, int32_t heads, int32_t kv_heads,
                                                             int32_t max_tokens, int32_t n_ctx);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_kv8_dequant(atse_cuda_ctx* ctx, uint64_t k_buf, uint64_t v_buf,
                                                         uint64_t k_out, uint64_t v_out, int32_t kv_heads,
                                                         int32_t max_tokens, int32_t out_tokens, int32_t n_ctx);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_kv8_reopen(atse_cuda_ctx* ctx, uint64_t k_buf, int32_t kv_heads,
                                                        int32_t max_tokens, int32_t group);

/* ---- long-context packed KV cache for hybrid models (kernels/hybrid_long.cu, 2026-12-09; optional symbols): K per channel
 * over 128-position groups, V per row over 32-dim groups, kbits / vbits in {8, 4, 2} (combinations k8v8 k8v4 k4v4
 * k4v2 k2v2); prompt attention reads the packed cache directly (no f16 copy, no score scratch). ---- */
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_qk_rope_kout(atse_cuda_ctx* ctx, uint64_t qg, uint64_t k, uint64_t q_norm,
                                                          uint64_t k_norm, uint64_t q_out, uint64_t positions,
                                                          int32_t tokens, int32_t heads, int32_t kv_heads,
                                                          int32_t head_dim, int32_t rot_dim, float eps, float theta);
ATSE_CUDA_API uint64_t atse_cuda_hyb_kvq_bytes(int32_t kv_heads, int32_t max_tokens, int32_t which, int32_t kbits,
                                               int32_t vbits);
ATSE_CUDA_API uint64_t atse_cuda_hyb_kvq_decode_scratch_bytes(int32_t heads, int32_t nsplit);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_kvq_store(atse_cuda_ctx* ctx, uint64_t k, uint64_t v, uint64_t k_buf,
                                                       uint64_t v_buf, uint64_t positions, int32_t tokens,
                                                       int32_t kv_heads, int32_t max_tokens, int32_t kbits,
                                                       int32_t vbits);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_kvq_attn_decode(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_buf,
                                                             uint64_t v_buf, uint64_t positions, uint64_t out,
                                                             uint64_t scratch, int32_t heads, int32_t kv_heads,
                                                             int32_t max_tokens, int32_t nsplit, int32_t kbits,
                                                             int32_t vbits);
/* 12-20 (optional): tensor-core prompt attention over f16 K / V [kv_heads][max_tokens][256] (kernels/hyb_prefill.cu). */
ATSE_CUDA_API int32_t atse_cuda_hyb_attn_prefill_ok(atse_cuda_ctx* ctx, int32_t heads, int32_t kv_heads);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_attn_prefill(atse_cuda_ctx* ctx, uint64_t q, uint64_t k, uint64_t v,
                                                          uint64_t positions, uint64_t out, int32_t tokens, int32_t heads,
                                                          int32_t kv_heads, int32_t max_tokens);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_kvq_attn_prefill(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_buf,
                                                              uint64_t v_buf, uint64_t positions, uint64_t out,
                                                              int32_t tokens, int32_t heads, int32_t kv_heads,
                                                              int32_t max_tokens, int32_t kbits, int32_t vbits);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_kvq_dequant(atse_cuda_ctx* ctx, uint64_t k_buf, uint64_t v_buf,
                                                         uint64_t k_out, uint64_t v_out, int32_t kv_heads,
                                                         int32_t max_tokens, int32_t out_tokens, int32_t n_ctx,
                                                         int32_t kbits, int32_t vbits);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_kvq_reopen(atse_cuda_ctx* ctx, uint64_t k_buf, int32_t kv_heads,
                                                        int32_t max_tokens, int32_t group, int32_t kbits);

/* MoE / GLM-4.5 helpers (kernels/moe.cu, 2026-12-12): q/k/v bias, partial rotate-half RoPE, expert row gather and
 * weighted scatter-add (f32; idx int32, w f32 device arrays of n entries). */
ATSE_CUDA_API atse_cuda_status atse_cuda_add_bias(atse_cuda_ctx* ctx, uint64_t x, uint64_t b, int32_t rows, int32_t cols);
ATSE_CUDA_API atse_cuda_status atse_cuda_rope_partial(atse_cuda_ctx* ctx, uint64_t x, uint64_t positions, int32_t tokens,
                                                      int32_t heads, int32_t head_dim, int32_t rot_dim, float theta);
ATSE_CUDA_API atse_cuda_status atse_cuda_gather_rows(atse_cuda_ctx* ctx, uint64_t src, uint64_t idx, uint64_t dst,
                                                     int32_t n, int32_t cols);
ATSE_CUDA_API atse_cuda_status atse_cuda_scatter_add_scaled(atse_cuda_ctx* ctx, uint64_t src, uint64_t idx, uint64_t w,
                                                            uint64_t dst, int32_t n, int32_t cols);

/* Multi-user decode (2026-12-12): one token per user; `states` = device array of `rows` uint64 pointers to each user's
 * conv state [3][channels] / recurrent state; rows of x / gb / out are the users' rows. */
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_conv_silu_batch(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t states,
                                                             uint64_t out, int32_t rows, int32_t channels);
/* M1 (2026-12-12): bytes per recurrent-state element: 4 (f32), 2 with ATSE_HYB_STATE16=b (bf16) / h (fp16). */
ATSE_CUDA_API int32_t atse_cuda_hyb_state_elem_bytes(void);
/* S2 (2026-12-12): conv / recurrent delta rule of a verify step that also write the state after each token but the
 * last (conv: [tokens - 1][3][channels] f32; delta: [tokens - 1][state elements], the state's element type). */
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_conv_silu_snap(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t state,
                                                          uint64_t out, int32_t tokens, int32_t channels, uint64_t snap);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_delta_rule_snap(atse_cuda_ctx* ctx, uint64_t x, uint64_t gb, uint64_t state,
                                                           uint64_t out, int32_t tokens, int32_t v_heads, int32_t k_heads,
                                                           int32_t channels, int32_t v_dim, int32_t out_stride,
                                                           uint64_t snap);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_delta_rule_batch(atse_cuda_ctx* ctx, uint64_t x, uint64_t gb, uint64_t states,
                                                              uint64_t out, int32_t rows, int32_t v_heads, int32_t k_heads,
                                                              int32_t channels, int32_t v_dim, int32_t out_stride);

/* Multi-user decode, full attention (2026-12-12): row r = user r; k_tab / v_tab = device arrays of `rows` uint64 cache
 * pointers. attn_decode_batch: head_dim 256; scratch >= rows * atse_cuda_hyb_attn_decode_scratch_bytes(heads, n_ctx),
 * n_ctx = the largest position + 1 in the batch. */
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_qk_rope_kv_batch(atse_cuda_ctx* ctx, uint64_t qg, uint64_t k, uint64_t v,
    uint64_t q_norm, uint64_t k_norm, uint64_t q_out, uint64_t k_tab, uint64_t v_tab, uint64_t positions, uint64_t caps, int32_t rows,
    int32_t heads, int32_t kv_heads, int32_t head_dim, int32_t rot_dim, int32_t max_tokens, float eps, float theta);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_attn_decode_batch(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_tab, uint64_t v_tab,
    uint64_t positions, uint64_t caps, uint64_t out, uint64_t scratch, int32_t rows, int32_t heads, int32_t kv_heads, int32_t head_dim,
    int32_t max_tokens, int32_t n_ctx);

/* Multi-user decode, 8-bit cache (head_dim 256, 2026-12-12): k = the roped K rows (atse_cuda_hyb_qk_rope_kout), one per
 * user; k_tab / v_tab = device arrays of `rows` uint64 pointers to each user's packed K / V buffers. */
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_kv8_store_batch(atse_cuda_ctx* ctx, uint64_t k, uint64_t v, uint64_t k_tab,
    uint64_t v_tab, uint64_t positions, uint64_t caps, int32_t rows, int32_t kv_heads, int32_t max_tokens);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_kv8_attn_decode_batch(atse_cuda_ctx* ctx, uint64_t q, uint64_t k_tab,
    uint64_t v_tab, uint64_t positions, uint64_t caps, uint64_t out, uint64_t scratch, int32_t rows, int32_t heads, int32_t kv_heads,
    int32_t max_tokens, int32_t n_ctx);

/* Hyper-connection hybrid models (kernels/hc.cu, 2026-12-24): residual streams, n-gram memory, block-selecting
 * attention. Shapes and layouts at the top of hc.cu. */
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_spread(atse_cuda_ctx* ctx, uint64_t e, uint64_t x, int32_t tokens, int32_t streams,
    int32_t hidden);
/* raw [rows][dim / 2 + 2 * dim / group] bytes (4-bit codes, zero = 8, then f16 scales) -> e [rows][dim] f32 */
// Picture network (12-24, kernels/vision.cu); n patches of width c
ATSE_CUDA_API atse_cuda_status atse_cuda_vis_norm(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t b, uint64_t y, int32_t n,
                                                  int32_t c, float eps);
ATSE_CUDA_API atse_cuda_status atse_cuda_vis_act(atse_cuda_ctx* ctx, uint64_t y, uint64_t bias, uint64_t out, int32_t n, int32_t c,
                                                 int32_t act);
ATSE_CUDA_API atse_cuda_status atse_cuda_vis_add(atse_cuda_ctx* ctx, uint64_t x, uint64_t y, uint64_t bias, int32_t n, int32_t c);
ATSE_CUDA_API atse_cuda_status atse_cuda_vis_qkv(atse_cuda_ctx* ctx, uint64_t y, uint64_t bias, uint64_t hw, uint64_t q, uint64_t k,
                                                 uint64_t v, int32_t n, int32_t c, int32_t h0, int32_t nh, int32_t hd, int32_t pad, float theta);
ATSE_CUDA_API atse_cuda_status atse_cuda_vis_attn(atse_cuda_ctx* ctx, uint64_t q, uint64_t k, uint64_t v, uint64_t ends, uint64_t out,
                                                  int32_t tokens, int32_t heads, int32_t hd);
ATSE_CUDA_API atse_cuda_status atse_cuda_vis_put(atse_cuda_ctx* ctx, uint64_t y, uint64_t out, int32_t n, int32_t c, int32_t h0, int32_t nh,
                                                 int32_t hd, int32_t pad);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_rope_rows(atse_cuda_ctx* ctx, uint64_t pos, uint64_t rows3, int32_t sh, int32_t sw);

ATSE_CUDA_API atse_cuda_status atse_cuda_hc_ngram_rows(atse_cuda_ctx* ctx, uint64_t raw, uint64_t e, int32_t rows, int32_t dim,
    int32_t group);
/* 12-29: hc_norm with y, hc_mix with xn and up as half-size numbers. */
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_norm_half(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t y, int32_t tokens,
                                                      int32_t streams, int32_t hidden, float eps);
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_mix_half(atse_cuda_ctx* ctx, uint64_t xn, uint64_t up, uint64_t inj, uint64_t mixed,
                                                     uint64_t inject, int32_t tokens, int32_t streams, int32_t hidden);
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_norm(atse_cuda_ctx* ctx, uint64_t x, uint64_t w, uint64_t y, int32_t tokens, int32_t streams,
    int32_t hidden, float eps);
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_act(atse_cuda_ctx* ctx, uint64_t lo, int32_t tokens, int32_t rank, int32_t streams);
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_mix(atse_cuda_ctx* ctx, uint64_t xn, uint64_t up, uint64_t inj, uint64_t mixed,
    uint64_t inject, int32_t tokens, int32_t streams, int32_t hidden);
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_add(atse_cuda_ctx* ctx, uint64_t x, uint64_t o, uint64_t inject, int32_t tokens,
    int32_t streams, int32_t hidden);
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_ple(atse_cuda_ctx* ctx, uint64_t x, uint64_t key, uint64_t val, uint64_t wk, uint64_t wq,
    uint64_t wc, uint64_t conv, uint64_t scratch, uint64_t hist, int32_t tokens, int32_t streams,
    int32_t hidden, float eps);
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_ple_back(atse_cuda_ctx* ctx, uint64_t hist, int32_t tokens, int32_t channels);
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_gated_norm(atse_cuda_ctx* ctx, uint64_t o, uint64_t z, uint64_t w, int32_t tokens,
    int32_t v_heads, int32_t stride, float eps);
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_qsa_index(atse_cuda_ctx* ctx, uint64_t qk, uint64_t wq, uint64_t wk, uint64_t positions,
    uint64_t keys, uint64_t ring, int32_t tokens, int32_t rot,
    int32_t max_blocks, float theta, float eps);
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_qsa_attn(atse_cuda_ctx* ctx, uint64_t qk, uint64_t keys, uint64_t q, uint64_t kc, uint64_t vc,
    uint64_t positions, uint64_t score, uint64_t sel, uint64_t out, int32_t tokens,
    int32_t heads, int32_t kv_heads, int32_t stride,
    int32_t max_blocks);
/* The same on the hybrid 8-bit cache (buffers of atse_cuda_hyb_kv8_bytes). end: last position + 1 of a step of more than
   128 tokens, 0 for shorter steps (their rows are all in the f16 ring). */
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_qsa_attn8(atse_cuda_ctx* ctx, uint64_t qk, uint64_t keys, uint64_t q, uint64_t kc, uint64_t vc,
    uint64_t positions, uint64_t score, uint64_t sel, uint64_t out, int32_t tokens,
    int32_t heads, int32_t kv_heads, int32_t stride,
    int32_t max_blocks, int32_t end);
/* Prompt pieces: the block selection of atse_cuda_hc_qsa_attn as bits (mask [tokens][mask_stride] bytes, bit b of byte i =
   block 8 i + b; mask_stride a multiple of 4, >= (max_blocks + 1) / 8), and the tensor-core prompt attention that reads them. */
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_qsa_mask(atse_cuda_ctx* ctx, uint64_t qk, uint64_t keys, uint64_t positions,
    uint64_t score, uint64_t sel, uint64_t mask, int32_t mask_stride, int32_t tokens, int32_t max_blocks);
ATSE_CUDA_API atse_cuda_status atse_cuda_hyb_attn_prefill_mask(atse_cuda_ctx* ctx, uint64_t q, uint64_t k, uint64_t v,
    uint64_t positions, uint64_t out, uint64_t mask, int32_t mask_stride, int32_t tokens, int32_t heads, int32_t kv_heads,
    int32_t max_tokens);
/* Single steps and verify steps (12-24). Scratch bytes: which 0 = hc_mix1 `part` (a = streams * hidden, b = rank + 1 + streams), 1 = hc_qsa_step
   `part` (a = heads). hc_mix1 = hc_norm, both low-rank products (int8 symmetric quant tensors), hc_act and hc_mix in two
   launches (inj 0: no inject weights); hc_qsa_step = hc_qsa_attn / attn8 (kv8) with every head split into 128-row blocks. */
ATSE_CUDA_API uint64_t atse_cuda_hc_step_bytes(int32_t which, int32_t tokens, int32_t a, int32_t b);
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_mix1(atse_cuda_ctx* ctx, uint64_t x, uint64_t norm, uint64_t down, int32_t down_group,
    uint64_t up, int32_t up_group, uint64_t inj, uint64_t part, uint64_t mixed, uint64_t inject, int32_t tokens,
    int32_t streams, int32_t hidden, int32_t rank, float eps);
ATSE_CUDA_API atse_cuda_status atse_cuda_hc_qsa_step(atse_cuda_ctx* ctx, uint64_t qk, uint64_t keys, uint64_t q, uint64_t kc,
    uint64_t vc, uint64_t positions, uint64_t score, uint64_t sel, uint64_t part, uint64_t out, int32_t tokens, int32_t heads,
    int32_t kv_heads, int32_t stride, int32_t max_blocks, int32_t kv8);

#ifdef __cplusplus
}
#endif

#endif /* ATSE_CUDA_H */

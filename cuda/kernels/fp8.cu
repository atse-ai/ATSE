// Gen 1 Track 3.2 (2026-11-27, UNTESTED; for the 11-28 session): FP8 prefill path (opt-in ATSE_PREFILL=fp8 in the
// engine). The FP8 engines measured on 11-27 (vLLM / TensorRT-LLM) run the prompt at ~10k tok/s through FP8 tensor-core
// GEMMs; here an NRA linear is run the same way for multi-token steps, with ATSE's weights:
//   1) x [m, k] f32 -> E4M3 with one scale per token (sx = amax / 448);
//   2) per row tile of the weight: NRA -> bf16 (atse_cuda_nra_dequant_bf16, the bit-exact dequant), then bf16 -> E4M3
//      with one scale per output row (sw = amax / 448);
//   3) cuBLASLt FP8 GEMM, TN layout (FP8 requires it), f32 output written straight into y [m, n] (columns row0 ..);
//   4) epilogue: y[t, i] *= sx[t] * sw[i].
// Quality: weights and activations both rounded to E4M3 (experiments/nra/act_scale_emul.py arms fp8 / fp8w / fp8a
// emulate exactly this rounding; the plan's rule is <= +0.10% mean or stop). Scratch (caller): x8 m*k bytes + 4m bytes,
// then the tile buffers (bf16 + E4M3 + scales); atse_cuda_fp8_scratch_bytes gives the size for a tile height.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>

#include <string>

#include "../src/context.hpp"

using atse::cuda::dptr;
using atse::cuda::launch_status;
using atse::cuda::set_error;

namespace {

constexpr float E4M3_MAX = 448.f;

// one block per row: values -> E4M3 with the row's absmax scale
template <typename T>
__global__ void k_rows_to_e4m3(const T* __restrict__ src, __nv_fp8_e4m3* __restrict__ dst, float* __restrict__ scale,
                               int cols) {
    const size_t row = blockIdx.x;
    const T* s = src + row * cols;
    float a = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) a = fmaxf(a, fabsf((float)s[i]));
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x < 32) {
        a = threadIdx.x < (blockDim.x + 31) / 32 ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
        if (threadIdx.x == 0) red[0] = a;
    }
    __syncthreads();
    const float sc = red[0] > 0.f ? red[0] / E4M3_MAX : 1.f;
    const float inv = 1.f / sc;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) dst[row * cols + i] = __nv_fp8_e4m3((float)s[i] * inv);
    if (threadIdx.x == 0) scale[row] = sc;
}

__device__ __forceinline__ float bf(const __nv_bfloat16 v) { return __bfloat162float(v); }

template <>
__global__ void k_rows_to_e4m3<__nv_bfloat16>(const __nv_bfloat16* __restrict__ src, __nv_fp8_e4m3* __restrict__ dst,
                                              float* __restrict__ scale, int cols) {
    const size_t row = blockIdx.x;
    const __nv_bfloat16* s = src + row * cols;
    float a = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) a = fmaxf(a, fabsf(bf(s[i])));
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x < 32) {
        a = threadIdx.x < (blockDim.x + 31) / 32 ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
        if (threadIdx.x == 0) red[0] = a;
    }
    __syncthreads();
    const float sc = red[0] > 0.f ? red[0] / E4M3_MAX : 1.f;
    const float inv = 1.f / sc;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) dst[row * cols + i] = __nv_fp8_e4m3(bf(s[i]) * inv);
    if (threadIdx.x == 0) scale[row] = sc;
}

// y[t, row0 + i] *= sx[t] * sw[i] for i < rows
__global__ void k_fp8_rescale(float* __restrict__ y, const float* __restrict__ sx, const float* __restrict__ sw, int m,
                              int n, int row0, int rows) {
    const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (size_t)m * rows) return;
    const int t = (int)(e / rows), i = (int)(e % rows);
    y[(size_t)t * n + row0 + i] *= sx[t] * sw[i];
}

cublasLtHandle_t lt_handle(int dev) {
    static cublasLtHandle_t h[64] = {};
    if (dev < 0 || dev >= 64) return nullptr;
    if (!h[dev] && cublasLtCreate(&h[dev]) != CUBLAS_STATUS_SUCCESS) h[dev] = nullptr;
    return h[dev];
}

void* lt_workspace(int dev, size_t* bytes) {
    static void* w[64] = {};
    const size_t sz = 8u << 20;
    if (dev < 0 || dev >= 64) return nullptr;
    if (!w[dev] && cudaMalloc(&w[dev], sz) != cudaSuccess) w[dev] = nullptr;
    *bytes = w[dev] ? sz : 0;
    return w[dev];
}

// D [rows, m] col-major (ld n) = W8 [rows, k] (row-major = col-major [k, rows], op T) x X8 [m, k] (col-major [k, m])
atse_cuda_status fp8_gemm_tn(atse_cuda_ctx* ctx, const __nv_fp8_e4m3* w8, const __nv_fp8_e4m3* x8, float* d, int rows,
                             int m, int k, int ld_d) {
    cublasLtHandle_t h = lt_handle(ctx->device);
    if (!h) { set_error("fp8: cublasLtCreate failed"); return ATSE_CUDA_ERR_CUBLAS; }
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasStatus_t st = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, k, rows, k);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, k, m, k);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, rows, m, ld_d);
    const float alpha = 1.f, beta = 0.f;
    size_t wsb = 0;
    void* ws = lt_workspace(ctx->device, &wsb);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmul(h, op, &alpha, w8, la, x8, lb, &beta, d, lc, d, lc, nullptr, ws, wsb, ctx->stream);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (op) cublasLtMatmulDescDestroy(op);
    if (st != CUBLAS_STATUS_SUCCESS) {
        set_error(std::string("fp8: cublasLtMatmul status ") + std::to_string((int)st));
        return ATSE_CUDA_ERR_CUBLAS;
    }
    return ATSE_CUDA_OK;
}

}  // namespace

extern "C" {

atse_cuda_status atse_cuda_nra_dequant_bf16(atse_cuda_ctx* ctx, uint64_t words, uint64_t aux, uint64_t out,
                                           int32_t rows, int32_t cols, int32_t kind, int32_t bits, int32_t group,
                                           int32_t row0, int32_t nrows);

// Scratch bytes of atse_cuda_nra_fp8_linear for m tokens, k columns and `tile_rows` weight rows per tile.
uint64_t atse_cuda_fp8_scratch_bytes(int32_t m, int32_t k, int32_t tile_rows) {
    auto al = [](uint64_t b) { return (b + 255) & ~(uint64_t)255; };
    return al((uint64_t)m * k) + al((uint64_t)m * 4) + al((uint64_t)tile_rows * k * 2) + al((uint64_t)tile_rows * k) +
           al((uint64_t)tile_rows * 4);
}

// y [m, nrows] (row stride n... here y has n columns and receives columns row0 .. row0 + nrows) = rows [row0, row0 +
// nrows) of the NRA weight applied to x [m, k] f32 through FP8 (see the file comment). k % 16 == 0, m <= 2^31.
atse_cuda_status atse_cuda_nra_fp8_linear(atse_cuda_ctx* ctx, uint64_t x, uint64_t words, uint64_t aux, uint64_t y,
                                         int32_t m, int32_t n, int32_t k, int32_t kind, int32_t bits, int32_t group,
                                         int32_t row0, int32_t nrows, uint64_t scratch, uint64_t scratch_bytes,
                                         int32_t tile_rows) {
    ATSE_ENTER(ctx);
    if (m <= 0 || k % 16 || tile_rows <= 0 || row0 < 0 || nrows <= 0 || row0 + nrows > n ||
        scratch_bytes < atse_cuda_fp8_scratch_bytes(m, k, tile_rows) || (scratch & 255)) {
        set_error("nra_fp8_linear: k % 16 == 0, valid rows, 256-byte aligned scratch of fp8_scratch_bytes");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    auto al = [](uint64_t b) { return (b + 255) & ~(uint64_t)255; };
    uint8_t* base = dptr<uint8_t>(scratch);
    __nv_fp8_e4m3* x8 = reinterpret_cast<__nv_fp8_e4m3*>(base);
    float* sx = reinterpret_cast<float*>(base + al((uint64_t)m * k));
    __nv_bfloat16* wb = reinterpret_cast<__nv_bfloat16*>(base + al((uint64_t)m * k) + al((uint64_t)m * 4));
    __nv_fp8_e4m3* w8 = reinterpret_cast<__nv_fp8_e4m3*>(reinterpret_cast<uint8_t*>(wb) + al((uint64_t)tile_rows * k * 2));
    float* sw = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(w8) + al((uint64_t)tile_rows * k));
    k_rows_to_e4m3<float><<<(unsigned)m, 256, 0, ctx->stream>>>(dptr<float>(x), x8, sx, k);
    atse_cuda_status s = launch_status("nra_fp8_linear x");
    if (s != ATSE_CUDA_OK) return s;
    float* yp = dptr<float>(y);
    for (int r0 = 0; r0 < nrows; r0 += tile_rows) {
        const int rows = nrows - r0 < tile_rows ? nrows - r0 : tile_rows;
        s = atse_cuda_nra_dequant_bf16(ctx, words, aux, reinterpret_cast<uint64_t>(wb), n, k, kind, bits, group, row0 + r0,
                                       rows);
        if (s != ATSE_CUDA_OK) return s;
        k_rows_to_e4m3<__nv_bfloat16><<<(unsigned)rows, 256, 0, ctx->stream>>>(wb, w8, sw, k);
        s = launch_status("nra_fp8_linear w");
        if (s != ATSE_CUDA_OK) return s;
        // columns r0 .. r0 + rows of y (which has nrows columns)
        s = fp8_gemm_tn(ctx, w8, x8, yp + r0, rows, m, k, nrows);
        if (s != ATSE_CUDA_OK) return s;
        const size_t ne = (size_t)m * rows;
        k_fp8_rescale<<<(unsigned)((ne + 255) / 256), 256, 0, ctx->stream>>>(yp, sx, sw, m, nrows, r0, rows);
        s = launch_status("nra_fp8_linear rescale");
        if (s != ATSE_CUDA_OK) return s;
    }
    return ATSE_CUDA_OK;
}

}  // extern "C"

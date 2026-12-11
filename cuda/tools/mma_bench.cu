// Phase 2.1: peak tensor-core throughput by input type on this GPU (raw WMMA, not cuBLAS).
//
//   atse_mma_bench [device] [repeats]
//
// Decides whether an MMQ-style int8 prefill kernel (llama.cpp's approach) can beat the current bf16 cuBLAS path.
// Phase 4 found cuBLASLt int8 GEMMs no faster than bf16 on sm_120. That is a library result, so this measures
// the hardware rate directly.
// Each warp keeps its A / B fragments in registers and issues mma_sync into 4 independent accumulators, ITERS
// times: no memory traffic, so this is the tensor-core issue rate, an upper bound for any real GEMM kernel.
// Types:
//   fp16 x fp16 -> fp32  (sm_70+)
//   bf16 x bf16 -> fp32  (sm_80+)
//   int8 x int8 -> int32 (sm_72+)
// Shape 16x16x16; 2*16*16*16 = 8192 ops per mma. Output: one JSON line per type and repeat (median of 5 launches).
#include <mma.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace nvcuda;

constexpr int kAcc = 4;
constexpr int kThreads = 256;

template <typename T, typename Acc>
__device__ void mma_loop(Acc* out, int iters, T one) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, Acc> c[kAcc];
    wmma::fill_fragment(a, one);
    wmma::fill_fragment(b, one);
    for (int u = 0; u < kAcc; ++u) wmma::fill_fragment(c[u], Acc(0));
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int u = 0; u < kAcc; ++u) wmma::mma_sync(c[u], a, b, c[u]);
    }
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    for (int u = 0; u < kAcc; ++u)
        wmma::store_matrix_sync(out + ((size_t)warp * kAcc + u) * 256, c[u], 16, wmma::mem_row_major);
}

__global__ void k_fp16(float* out, int iters) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    mma_loop<half, float>(out, iters, __float2half(1.0f));
#endif
}

__global__ void k_bf16(float* out, int iters) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    mma_loop<__nv_bfloat16, float>(out, iters, __float2bfloat16(1.0f));
#endif
}

__global__ void k_int8(int* out, int iters) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 720
    mma_loop<signed char, int>(out, iters, (signed char)1);
#endif
}

#define CK(x)                                                                          \
    do {                                                                               \
        cudaError_t e_ = (x);                                                          \
        if (e_ != cudaSuccess) {                                                       \
            std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_));              \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

template <typename K, typename P>
float time_ms(K kernel, P* out, int blocks, int iters) {
    cudaEvent_t s, e;
    CK(cudaEventCreate(&s));
    CK(cudaEventCreate(&e));
    kernel<<<blocks, kThreads>>>(out, iters);   // warm-up
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> ts;
    for (int r = 0; r < 5; ++r) {
        CK(cudaEventRecord(s));
        kernel<<<blocks, kThreads>>>(out, iters);
        CK(cudaEventRecord(e));
        CK(cudaEventSynchronize(e));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, s, e));
        ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    cudaEventDestroy(s);
    cudaEventDestroy(e);
    return ts[ts.size() / 2];
}

int main(int argc, char** argv) {
    const int dev = argc > 1 ? std::atoi(argv[1]) : 0;
    const int repeats = argc > 2 ? std::atoi(argv[2]) : 3;
    CK(cudaSetDevice(dev));
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, dev));
    const int cc = p.major * 10 + p.minor;
    const int blocks = p.multiProcessorCount * 8;
    const int iters = 4096;
    const size_t warps = (size_t)blocks * kThreads / 32;
    float* of = nullptr;
    int* oi = nullptr;
    CK(cudaMalloc(&of, warps * kAcc * 256 * sizeof(float)));
    CK(cudaMalloc(&oi, warps * kAcc * 256 * sizeof(int)));
    const double ops = (double)warps * kAcc * iters * 8192.0;
    std::fprintf(stderr, "device %d: %s sm_%d, %d SMs\n", dev, p.name, cc, p.multiProcessorCount);
    for (int rep = 0; rep < repeats; ++rep) {
        struct R { const char* name; int min_cc; float ms; };
        std::vector<R> rs;
        if (cc >= 70) rs.push_back({"fp16_f32acc", 70, time_ms(k_fp16, of, blocks, iters)});
        if (cc >= 80) rs.push_back({"bf16_f32acc", 80, time_ms(k_bf16, of, blocks, iters)});
        if (cc >= 72) rs.push_back({"int8_i32acc", 72, time_ms(k_int8, oi, blocks, iters)});
        for (const R& r : rs)
            std::printf("{\"device\":\"%s\",\"cc\":%d,\"rep\":%d,\"type\":\"%s\",\"ms\":%.4f,\"tops\":%.2f}\n",
                        p.name, cc, rep, r.name, r.ms, ops / (r.ms * 1e-3) / 1e12);
    }
    cudaFree(of);
    cudaFree(oi);
    return 0;
}

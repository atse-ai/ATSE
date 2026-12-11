// Gen 1 D1 benchmark tool (not part of the library; not run by ctest): attainable DRAM read bandwidth of
// single-token GEMV memory-access patterns, without any arithmetic beyond a checksum.
//
//   atse_bw_bench <device> [MiB=1024]
//
// "stream": grid-stride 16-byte loads over the whole buffer (the read ceiling).
// "rows W=<bytes> R=<rows/warp> A=<act bytes/weight>": the buffer is a weight matrix of b4 rows (rb bytes per row,
// rb = K/2); one warp takes R rows; each lane loads W bytes (4 = one u32, the v6 / v7 pattern; 16 = one uint4) per
// row and step; A = 4 / 1 / 0 also reads the activation vector (f32 xc as v6, int8 xq as an int8 GEMV, none), K
// elements, L1/L2-resident. GB/s counts weight bytes only (what a GEMV must stream from DRAM).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

__global__ void k_stream(const uint4* __restrict__ p, size_t n, uint32_t* out) {
    uint32_t acc = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n; i += 4 * stride) {
        const uint4 a = __ldg(p + i), b = __ldg(p + i + stride), c = __ldg(p + i + 2 * stride), d = __ldg(p + i + 3 * stride);
        acc += a.x ^ b.y ^ c.z ^ d.w ^ a.w ^ b.x ^ c.y ^ d.z;
    }
    for (; i < n; i += stride) { const uint4 a = __ldg(p + i); acc += a.x ^ a.w; }
    if (acc == 0x12345678u) out[0] = acc;   // never true in practice; keeps the loads alive
}

// W = bytes per lane-load (4 or 16), R = rows per warp, A = activation bytes per weight (0, 1, 4).
template <int W, int R, int A>
__global__ void __launch_bounds__(128) k_rows(const uint8_t* __restrict__ wts, int rows, int rb,
                                             const uint8_t* __restrict__ act, uint32_t* __restrict__ y) {
    const int warp = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    const int r0 = warp * R;
    if (r0 >= rows) return;
    uint32_t acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0;
    // per step the warp covers 32 * W code bytes = 64 * W weights of each row
    for (int o = lane * W; o < rb; o += 32 * W) {
        uint32_t a = 0;
        if (A > 0) {
            // 2 weights per code byte; activation bytes for this lane's W code bytes = 2 * W * A
            const uint4* ap = reinterpret_cast<const uint4*>(act + (size_t)o * 2 * A);
#pragma unroll
            for (int t = 0; t < (2 * W * A) / 16; ++t) { const uint4 v = __ldg(ap + t); a ^= v.x ^ v.y ^ v.z ^ v.w; }
            if ((2 * W * A) == 8) { const uint2 v = __ldg(reinterpret_cast<const uint2*>(act + (size_t)o * 2 * A)); a ^= v.x ^ v.y; }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* rp = wts + (size_t)(r0 + r) * rb + o;
            if (W == 16) { const uint4 v = __ldg(reinterpret_cast<const uint4*>(rp)); acc[r] += (v.x ^ v.y ^ v.z ^ v.w) + a; }
            else if (W == 8) { const uint2 v = __ldg(reinterpret_cast<const uint2*>(rp)); acc[r] += (v.x ^ v.y) + a; }
            else { acc[r] += __ldg(reinterpret_cast<const uint32_t*>(rp)) + a; }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        uint32_t s = acc[r];
        for (int m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
        if (lane == 0 && r0 + r < rows) y[r0 + r] = s;
    }
}

template <typename F>
static float time_ms(F f, int iters) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> v;
    f();
    CK(cudaDeviceSynchronize());
    for (int rep = 0; rep < 5; ++rep) {
        CK(cudaEventRecord(a));
        for (int i = 0; i < iters; ++i) f();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        v.push_back(ms / iters);
    }
    std::sort(v.begin(), v.end());
    return v[2];
}

template <int W, int R, int A>
static void rows_case(const char* shape, const uint8_t* buf, size_t bytes, int rows, int k, const uint8_t* act,
                      uint32_t* y) {
    const int rb = k / 2;   // b4 codes
    // tile the matrix over the buffer so consecutive launches do not hit L2 (buffer >> L2)
    const size_t mat = (size_t)rows * rb;
    const int copies = (int)std::max<size_t>(1, bytes / mat);
    int c = 0;
    const int warps = (rows + R - 1) / R;
    const float ms = time_ms([&] {
        k_rows<W, R, A><<<(warps + 3) / 4, 128>>>(buf + (size_t)(c++ % copies) * mat, rows, rb, act, y);
    }, 200);
    CK(cudaGetLastError());
    std::printf("{\"case\": \"rows\", \"shape\": \"%s\", \"rows\": %d, \"k\": %d, \"W\": %d, \"R\": %d, \"A\": %d, "
                "\"us\": %.2f, \"GBps\": %.1f}\n", shape, rows, k, W, R, A, ms * 1e3, mat / (ms * 1e-3) / 1e9);
}

int main(int argc, char** argv) {
    const int dev = argc > 1 ? std::atoi(argv[1]) : 0;
    const size_t mib = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1024;
    CK(cudaSetDevice(dev));
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, dev));
    int memclk = 0, buswidth = 0;
    cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&buswidth, cudaDevAttrGlobalMemoryBusWidth, dev);
    std::printf("{\"device\": \"%s\", \"sm\": %d%d, \"sms\": %d, \"l2_MiB\": %.1f, \"mem_clock_khz\": %d, "
                "\"bus_bits\": %d}\n", p.name, p.major, p.minor, p.multiProcessorCount, p.l2CacheSize / 1048576.0,
                memclk, buswidth);
    const size_t bytes = mib << 20;
    uint8_t* buf = nullptr;
    uint8_t* act = nullptr;
    uint32_t* y = nullptr;
    CK(cudaMalloc(&buf, bytes));
    CK(cudaMemset(buf, 0x5a, bytes));
    CK(cudaMalloc(&act, 12288 * 4 + 64));
    CK(cudaMemset(act, 1, 12288 * 4 + 64));
    CK(cudaMalloc(&y, 16384 * 4 * 4));
    const int sms = p.multiProcessorCount;
    for (int mult : {4, 8, 16}) {
        const float ms = time_ms([&] { k_stream<<<sms * mult, 256>>>(reinterpret_cast<const uint4*>(buf), bytes / 16, y); }, 20);
        CK(cudaGetLastError());
        std::printf("{\"case\": \"stream\", \"ctas_per_sm\": %d, \"GBps\": %.1f}\n", mult, bytes / (ms * 1e-3) / 1e9);
    }
    // Qwen3-8B decode shapes (b4): q/o 4096x4096, k/v 1024x4096, gate/up 12288x4096, down 4096x12288,
    // fused qkv 6144x4096, fused gate+up 24576x4096
    struct S { const char* name; int rows, k; };
    for (S s : {S{"8B.q_o", 4096, 4096}, S{"8B.k_v", 1024, 4096}, S{"8B.gate_up", 12288, 4096},
                S{"8B.down", 4096, 12288}, S{"8B.qkv", 6144, 4096}, S{"8B.gu2", 24576, 4096}}) {
        rows_case<4, 1, 4>(s.name, buf, bytes, s.rows, s.k, act, y);    // v6: u32 codes, f32 xc
        rows_case<4, 1, 1>(s.name, buf, bytes, s.rows, s.k, act, y);    // v7: u32 codes, int8 xq
        rows_case<4, 1, 0>(s.name, buf, bytes, s.rows, s.k, act, y);
        rows_case<16, 1, 0>(s.name, buf, bytes, s.rows, s.k, act, y);
        rows_case<16, 1, 1>(s.name, buf, bytes, s.rows, s.k, act, y);   // uint4 codes, int8 xq
        rows_case<16, 2, 1>(s.name, buf, bytes, s.rows, s.k, act, y);
        rows_case<16, 4, 1>(s.name, buf, bytes, s.rows, s.k, act, y);
        rows_case<16, 2, 4>(s.name, buf, bytes, s.rows, s.k, act, y);   // uint4 codes, f32 xc
        rows_case<8, 2, 1>(s.name, buf, bytes, s.rows, s.k, act, y);
    }
    CK(cudaFree(buf)); CK(cudaFree(act)); CK(cudaFree(y));
    return 0;
}

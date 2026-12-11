// Trivial element-wise kernel used only to prove that device code compiled
// for this build actually executes on the target GPU.
#include "../src/check.hpp"

namespace atse::cuda {

__global__ void affine_kernel(float* data, uint64_t n, float a, float b) {
    uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) data[i] = data[i] * a + b;
}

cudaError_t launch_affine(float* data, uint64_t n, float a, float b, cudaStream_t stream) {
    const unsigned threads = 256;
    uint64_t blocks = (n + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    if (blocks == 0) blocks = 1;
    affine_kernel<<<static_cast<unsigned>(blocks), threads, 0, stream>>>(data, n, a, b);
    return cudaGetLastError();
}

}  // namespace atse::cuda

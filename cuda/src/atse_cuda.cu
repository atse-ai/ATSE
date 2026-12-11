#include <cstring>
#include <vector>
#include "check.hpp"

namespace atse::cuda {
namespace {
thread_local std::string g_last_error;
}
void set_error(std::string msg) { g_last_error = std::move(msg); }
const char* last_error() { return g_last_error.c_str(); }
}  // namespace atse::cuda

using atse::cuda::set_error;

extern "C" {

uint32_t atse_cuda_abi_version(void) { return ATSE_CUDA_ABI_VERSION; }

const char* atse_cuda_last_error(void) { return atse::cuda::last_error(); }

atse_cuda_status atse_cuda_versions(int32_t* driver_version, int32_t* runtime_version) {
    if (!driver_version || !runtime_version) { set_error("null argument"); return ATSE_CUDA_ERR_INVALID_ARG; }
    int d = 0, r = 0;
    ATSE_CUDA_TRY(cudaDriverGetVersion(&d));
    ATSE_CUDA_TRY(cudaRuntimeGetVersion(&r));
    *driver_version = d;
    *runtime_version = r;
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_device_count(int32_t* out_count) {
    if (!out_count) { set_error("null argument"); return ATSE_CUDA_ERR_INVALID_ARG; }
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e == cudaErrorNoDevice || e == cudaErrorInsufficientDriver) {
        *out_count = 0;
        set_error(cudaGetErrorString(e));
        return ATSE_CUDA_ERR_NO_DEVICE;
    }
    ATSE_CUDA_TRY(e);
    *out_count = n;
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_device_info_get(int32_t device, atse_cuda_device_info* out) {
    if (!out) { set_error("null argument"); return ATSE_CUDA_ERR_INVALID_ARG; }
    std::memset(out, 0, sizeof(*out));
    cudaDeviceProp p{};
    ATSE_CUDA_TRY(cudaGetDeviceProperties(&p, device));
    std::strncpy(out->name, p.name, sizeof(out->name) - 1);
    out->cc_major = p.major;
    out->cc_minor = p.minor;
    out->multiprocessors = p.multiProcessorCount;
    out->pci_bus_id = p.pciBusID;
    out->pci_device_id = p.pciDeviceID;
    ATSE_CUDA_TRY(cudaSetDevice(device));
    size_t free_b = 0, total_b = 0;
    ATSE_CUDA_TRY(cudaMemGetInfo(&free_b, &total_b));
    out->free_mem_bytes = free_b;
    out->total_mem_bytes = total_b;
    return ATSE_CUDA_OK;
}

atse_cuda_status atse_cuda_selftest(int32_t device, uint64_t n) {
    if (n == 0) { set_error("n_elements must be > 0"); return ATSE_CUDA_ERR_INVALID_ARG; }
    ATSE_CUDA_TRY(cudaSetDevice(device));
    std::vector<float> host(n), back(n);
    for (uint64_t i = 0; i < n; ++i) host[i] = static_cast<float>(i % 1024);
    atse::cuda::Stream stream;
    ATSE_CUDA_TRY(stream.create());
    atse::cuda::DeviceBuffer buf;
    ATSE_CUDA_TRY(buf.alloc(n * sizeof(float)));
    float* d = static_cast<float*>(buf.get());
    ATSE_CUDA_TRY(cudaMemcpyAsync(d, host.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream.get()));
    ATSE_CUDA_TRY(atse::cuda::launch_affine(d, n, 2.0f, 1.0f, stream.get()));
    ATSE_CUDA_TRY(cudaMemcpyAsync(back.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
    ATSE_CUDA_TRY(cudaStreamSynchronize(stream.get()));
    for (uint64_t i = 0; i < n; ++i) {
        const float expect = host[i] * 2.0f + 1.0f;
        if (back[i] != expect) {
            set_error("selftest mismatch at element " + std::to_string(i) + ": got " +
                      std::to_string(back[i]) + ", expected " + std::to_string(expect));
            return ATSE_CUDA_ERR_SELFTEST_MISMATCH;
        }
    }
    return ATSE_CUDA_OK;
}

}  // extern "C"

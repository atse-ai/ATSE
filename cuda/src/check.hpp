#pragma once
// Internal helpers: error recording and RAII wrappers. Never exposed via the C ABI.
#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>
#include <string>
#include "atse_cuda.h"

namespace atse::cuda {

void set_error(std::string msg);

// Process-wide lock serializing CUDA-graph capture against device-wide
// operations (cudaMalloc/cudaFree, device synchronization, stream and handle
// creation). Such operations on another thread invalidate an in-progress
// capture even in thread-local capture mode. Recursive, so a capturing thread
// can still call functions that take it (they then fail inside CUDA instead
// of deadlocking).
inline std::recursive_mutex& device_mutex() {
    static std::recursive_mutex m;
    return m;
}
using DeviceLock = std::lock_guard<std::recursive_mutex>;

// Records the CUDA error and returns ATSE_CUDA_ERR_RUNTIME from the enclosing function.
#define ATSE_CUDA_TRY(expr)                                                     \
    do {                                                                        \
        cudaError_t atse_err_ = (expr);                                         \
        if (atse_err_ != cudaSuccess) {                                         \
            ::atse::cuda::set_error(std::string(#expr) + " failed: " +          \
                                    cudaGetErrorName(atse_err_) + ": " +        \
                                    cudaGetErrorString(atse_err_));             \
            return ATSE_CUDA_ERR_RUNTIME;                                       \
        }                                                                       \
    } while (0)

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (ptr_) { DeviceLock l(device_mutex()); cudaFree(ptr_); } }
    cudaError_t alloc(size_t bytes) { DeviceLock l(device_mutex()); return cudaMalloc(&ptr_, bytes); }
    void* get() const { return ptr_; }
private:
    void* ptr_ = nullptr;
};

class Stream {
public:
    Stream() = default;
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() { if (s_) { DeviceLock l(device_mutex()); cudaStreamDestroy(s_); } }
    cudaError_t create() { DeviceLock l(device_mutex()); return cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking); }
    cudaStream_t get() const { return s_; }
private:
    cudaStream_t s_ = nullptr;
};

// Implemented in kernels/selftest.cu.
cudaError_t launch_affine(float* data, uint64_t n, float a, float b, cudaStream_t stream);

}  // namespace atse::cuda

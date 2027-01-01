#pragma once
// Internal: the context object behind the opaque `atse_cuda_ctx*`.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "check.hpp"

namespace atse::cuda {

// Caching device allocator. All work of a context runs on one stream, so a
// block freed by the caller can be handed out again immediately: any later
// use is ordered after the earlier work on the same stream.
class Pool {
public:
    explicit Pool(int device) : device_(device) {}
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;
    ~Pool() { release_all(); }

    // Size classes: multiples of max(512 B, 1/8 of the next power of two) => <= 12.5% waste,
    // except requests >= 1 MiB (weights, KV cache, scratch), which are rounded to 64 KiB:
    // those are long-lived or requested repeatedly with identical sizes, and a 12.5%
    // class step cost ~250 MiB of real device memory on an 8B model (Phase 10 profiling).
    // 2026-12-13 (MoE): 256 KiB - 1 MiB requests are rounded to 4 KiB and taken from the arena too: a 35B MoE
    // has 30,720 expert matrices of ~400 KB, which the 12.5% classes (and separate cudaMallocs) grew by > 2 GB.
    static constexpr size_t kArenaMin = size_t(256) << 10;
    static size_t round_size(size_t n) {
        if (n <= 512) return 512;
        if (n >= (size_t(1) << 20)) return (n + 65535) / 65536 * 65536;
        if (n >= kArenaMin) return (n + 4095) / 4096 * 4096;
        size_t p = 1;
        while (p < n) p <<= 1;
        size_t step = p / 8 > 512 ? p / 8 : 512;
        return (n + step - 1) / step * step;
    }

    // One device allocation of `bytes` from which later large (>= 1 MiB)
    // requests are bump-allocated. cudaMalloc rounds large allocations to
    // 2 MiB on the drivers measured in Phase 10, which cost ~1 MiB per weight
    // tensor; an exact up-front reservation avoids that. Arena blocks are
    // recycled through the free lists like any other block and released only
    // with the pool.
    cudaError_t reserve(size_t bytes) {
        std::lock_guard<std::mutex> lock(mu_);
        if (arena_) return cudaErrorInvalidValue;
        DeviceLock dl(device_mutex());
        cudaError_t e = cudaMalloc(&arena_, bytes);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            arena_ = nullptr;
            return e;
        }
        arena_size_ = bytes;
        arena_off_ = 0;
        device_allocs_++;
        return cudaSuccess;
    }

    cudaError_t alloc(size_t bytes, void** out) {
        std::lock_guard<std::mutex> lock(mu_);
        size_t sz = round_size(bytes);
        auto it = free_.find(sz);
        if (it != free_.end() && !it->second.empty()) {
            *out = it->second.back();
            it->second.pop_back();
            cached_ -= sz;
            hits_++;
        } else if (arena_ && sz >= kArenaMin && arena_off_ + sz <= arena_size_) {
            *out = static_cast<char*>(arena_) + arena_off_;
            arena_off_ += sz;
            arena_ptrs_.insert(*out);
        } else {
            DeviceLock dl(device_mutex());
            cudaError_t e = cudaMalloc(out, sz);
            if (e == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();  // clear sticky-free error state
                trim_locked();
                e = cudaMalloc(out, sz);
            }
            if (e != cudaSuccess) return e;
            device_allocs_++;
        }
        sizes_[*out] = sz;
        in_use_ += sz;
        if (in_use_ > peak_) peak_ = in_use_;
        return cudaSuccess;
    }

    bool free(void* p) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = sizes_.find(p);
        if (it == sizes_.end()) return false;
        free_[it->second].push_back(p);
        in_use_ -= it->second;
        cached_ += it->second;
        sizes_.erase(it);
        return true;
    }

    void trim() {
        std::lock_guard<std::mutex> lock(mu_);
        trim_locked();
    }

    atse_cuda_pool_stats stats() {
        std::lock_guard<std::mutex> lock(mu_);
        return atse_cuda_pool_stats{in_use_, cached_, peak_, device_allocs_, hits_, arena_size_, arena_off_};
    }

private:
    void trim_locked() {
        DeviceLock dl(device_mutex());
        cudaDeviceSynchronize();
        for (auto it = free_.begin(); it != free_.end();) {
            auto& v = it->second;
            size_t kept = 0;
            for (void* p : v) {
                if (arena_ptrs_.count(p)) v[kept++] = p;  // arena blocks stay cached
                else { cudaFree(p); cached_ -= it->first; }
            }
            v.resize(kept);
            it = v.empty() ? free_.erase(it) : std::next(it);
        }
    }
    void release_all() {
        DeviceLock dl(device_mutex());
        trim_locked();
        for (auto& kv : sizes_)
            if (!arena_ptrs_.count(kv.first)) cudaFree(kv.first);
        sizes_.clear();
        free_.clear();
        if (arena_) cudaFree(arena_);
        arena_ = nullptr;
        arena_ptrs_.clear();
    }

    int device_;
    std::mutex mu_;
    std::map<size_t, std::vector<void*>> free_;
    std::unordered_map<void*, size_t> sizes_;
    std::unordered_set<void*> arena_ptrs_;
    void* arena_ = nullptr;
    uint64_t arena_size_ = 0, arena_off_ = 0;
    uint64_t in_use_ = 0, cached_ = 0, peak_ = 0, device_allocs_ = 0, hits_ = 0;
};

}  // namespace atse::cuda

struct atse_cuda_ctx {
    int device = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    atse::cuda::Pool* pool = nullptr;
    // Fixed cuBLAS workspace: cuBLAS must not allocate during graph capture.
    void* cublas_ws = nullptr;
    // Scaled RoPE (2026-11-28, atse_cuda_set_rope_freqs): device table of head_dim / 2 inverse frequencies and the
    // attention factor multiplying cos / sin (YaRN). Null = unscaled RoPE computed from theta (unchanged arithmetic).
    const float* rope_inv_freq = nullptr;
    int rope_half = 0;
    float rope_mscale = 1.0f;
    // Pictures (12-24, atse_cuda_hyb_rope_rows): three rotary positions per row of the position buffer
    const int* rope_pos = nullptr;
    const int* rope_rows3 = nullptr;
    int rope_sh = 0, rope_sw = 0;
    // X5c (2026-12-14): side stream for host-to-device copies that overlap the context stream's work, and its
    // events (created on first use by atse_cuda_side_h2d)
    cudaStream_t side = nullptr;
    cudaEvent_t side_ev_main = nullptr;
    cudaEvent_t side_ev_done = nullptr;
    cudaEvent_t side_ev_half[2] = {nullptr, nullptr};   // side_put: the last copy from each half of a ring
    // 12-29: branches of a launch graph (atse_cuda_fork): their streams, the main stream while launches go to one, and their ends
    static constexpr int kForks = 2;
    cudaStream_t fork_s[kForks] = {};
    cudaEvent_t fork_ev[kForks] = {}, fork_from = nullptr;
    cudaStream_t fork_main = nullptr;
    int fork_now = -1;
    bool fork_open[kForks] = {};
};

// Bytes of the per-context cuBLAS workspace.
constexpr size_t kCublasWorkspace = 32u << 20;

namespace atse::cuda {

// Make `ctx`'s device current on this thread (cheap when already current).
inline atse_cuda_status enter(atse_cuda_ctx* ctx) {
    if (!ctx) {
        set_error("null context");
        return ATSE_CUDA_ERR_INVALID_ARG;
    }
    cudaError_t e = cudaSetDevice(ctx->device);
    if (e != cudaSuccess) {
        set_error(std::string("cudaSetDevice: ") + cudaGetErrorString(e));
        return ATSE_CUDA_ERR_RUNTIME;
    }
    return ATSE_CUDA_OK;
}

inline atse_cuda_status launch_status(const char* what) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        set_error(std::string(what) + " launch failed: " + cudaGetErrorName(e) + ": " + cudaGetErrorString(e));
        return ATSE_CUDA_ERR_RUNTIME;
    }
    return ATSE_CUDA_OK;
}

template <typename T>
inline T* dptr(uint64_t p) { return reinterpret_cast<T*>(static_cast<uintptr_t>(p)); }

}  // namespace atse::cuda

#define ATSE_ENTER(ctx)                                        \
    do {                                                       \
        atse_cuda_status s_ = ::atse::cuda::enter(ctx);        \
        if (s_ != ATSE_CUDA_OK) return s_;                     \
    } while (0)

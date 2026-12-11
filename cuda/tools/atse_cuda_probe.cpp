// Prints CUDA driver/runtime versions and every device's capabilities via the
// ATSE C ABI. With --selftest, runs a kernel on every device and exits
// non-zero if any device fails.
#include <cstdio>
#include <cstring>
#include "atse_cuda.h"

int main(int argc, char** argv) {
    const bool selftest = argc > 1 && std::strcmp(argv[1], "--selftest") == 0;
    std::printf("atse_cuda ABI version %u\n", atse_cuda_abi_version());

    int32_t drv = 0, rt = 0;
    if (atse_cuda_versions(&drv, &rt) != ATSE_CUDA_OK) {
        std::printf("versions: %s\n", atse_cuda_last_error());
        return 2;
    }
    std::printf("driver API %d.%d, runtime %d.%d\n", drv / 1000, (drv % 1000) / 10, rt / 1000, (rt % 1000) / 10);

    int32_t n = 0;
    atse_cuda_status s = atse_cuda_device_count(&n);
    if (s != ATSE_CUDA_OK) {
        std::printf("no CUDA devices: %s\n", atse_cuda_last_error());
        return s == ATSE_CUDA_ERR_NO_DEVICE ? 0 : 2;
    }
    int failures = 0;
    for (int32_t d = 0; d < n; ++d) {
        atse_cuda_device_info info{};
        if (atse_cuda_device_info_get(d, &info) != ATSE_CUDA_OK) {
            std::printf("device %d: %s\n", d, atse_cuda_last_error());
            ++failures;
            continue;
        }
        std::printf("device %d: %s, sm_%d%d, %d SMs, %.2f GiB total / %.2f GiB free, PCI %02x:%02x\n",
                    d, info.name, info.cc_major, info.cc_minor, info.multiprocessors,
                    info.total_mem_bytes / 1073741824.0, info.free_mem_bytes / 1073741824.0,
                    info.pci_bus_id, info.pci_device_id);
        if (selftest) {
            const atse_cuda_status st = atse_cuda_selftest(d, 1u << 24);
            std::printf("  selftest (64 MiB H2D, kernel, D2H, compare): %s%s\n",
                        st == ATSE_CUDA_OK ? "PASS" : "FAIL: ",
                        st == ATSE_CUDA_OK ? "" : atse_cuda_last_error());
            if (st != ATSE_CUDA_OK) ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}

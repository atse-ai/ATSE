# ATSE CUDA backend (optional). Built separately from the Rust workspace.
#
#   scripts\build_cuda.ps1            (sets up MSVC + Ninja, configures, builds, tests)
#
# or manually from a "x64 Native Tools" prompt:
#   cmake -S cuda -B cuda/build -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build cuda/build && ctest --test-dir cuda/build --output-on-failure
#
# Requires a CUDA toolkit that supports every architecture in ATSE_CUDA_ARCHS.
# Blackwell consumer GPUs (sm_120) need CUDA >= 12.8; CUDA 13 dropped sm_50..sm_72.
cmake_minimum_required(VERSION 3.24)

set(ATSE_CUDA_ARCHS "75-real;86-real;89-real;120" CACHE STRING
    "CUDA architectures (an entry without -real also embeds PTX for forward compatibility)")
set(CMAKE_CUDA_ARCHITECTURES ${ATSE_CUDA_ARCHS})

project(atse_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_library(atse_cuda SHARED
    src/atse_cuda.cu
    src/context.cu
    kernels/selftest.cu
    kernels/ops.cu
    kernels/quant.cu
    kernels/nra.cu
    kernels/ecsq.cu
    kernels/fp8.cu
    kernels/kvfq.cu
    kernels/flash_tc.cu
    kernels/kvc8.cu
    kernels/hybrid.cu
    kernels/hybrid_long.cu
    kernels/hyb_prefill.cu
    kernels/moe.cu
    kernels/moe_signal.cu
    kernels/hc.cu
    kernels/vision.cu
)
target_include_directories(atse_cuda PUBLIC include)
target_compile_definitions(atse_cuda PRIVATE ATSE_CUDA_BUILDING)
target_compile_options(atse_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
# cudart is linked statically; cuBLAS is a shared library (no static cuBLAS on Windows).
target_link_libraries(atse_cuda PRIVATE CUDA::cudart_static CUDA::cublas CUDA::cublasLt)

# Ship the cuBLAS DLLs next to atse_cuda.dll so it loads without CUDA on PATH.
if(WIN32)
    file(GLOB ATSE_CUBLAS_DLLS "${CUDAToolkit_BIN_DIR}/cublas64_*.dll" "${CUDAToolkit_BIN_DIR}/cublasLt64_*.dll"
                               "${CUDAToolkit_BIN_DIR}/x64/cublas64_*.dll" "${CUDAToolkit_BIN_DIR}/x64/cublasLt64_*.dll")
    foreach(dll ${ATSE_CUBLAS_DLLS})
        add_custom_command(TARGET atse_cuda POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${dll}" "$<TARGET_FILE_DIR:atse_cuda>")
    endforeach()
else()
    # Linux: same idea. Copy the cuBLAS shared libraries (resolving symlinks) next to libatse_cuda.so and look
    # there first (RPATH $ORIGIN), so the backend loads without LD_LIBRARY_PATH or a system-wide cuBLAS.
    set_target_properties(atse_cuda PROPERTIES BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
    file(GLOB ATSE_CUBLAS_SOS "${CUDAToolkit_LIBRARY_DIR}/libcublas.so.*" "${CUDAToolkit_LIBRARY_DIR}/libcublasLt.so.*")
    foreach(so ${ATSE_CUBLAS_SOS})
        get_filename_component(so_name "${so}" NAME)
        get_filename_component(so_real "${so}" REALPATH)
        add_custom_command(TARGET atse_cuda POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${so_real}" "$<TARGET_FILE_DIR:atse_cuda>/${so_name}")
    endforeach()
endif()

add_executable(atse_cuda_probe tools/atse_cuda_probe.cpp)
target_link_libraries(atse_cuda_probe PRIVATE atse_cuda)

# Phase 2.1 benchmark tool (not part of the library; not run by ctest): peak tensor-core rate by type.
add_executable(atse_mma_bench tools/mma_bench.cu)
target_link_libraries(atse_mma_bench PRIVATE CUDA::cudart_static)

# Gen 1 D1 benchmark tool (not part of the library; not run by ctest): DRAM read bandwidth of GEMV access patterns.
add_executable(atse_bw_bench tools/bw_bench.cu)
target_link_libraries(atse_bw_bench PRIVATE CUDA::cudart_static)

enable_testing()
add_test(NAME probe_and_selftest COMMAND atse_cuda_probe --selftest)

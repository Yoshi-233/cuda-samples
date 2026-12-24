# 从仓库根目录单独构建。这里的 75 是 T400 的计算能力 7.5，换卡时按设备选架构。
# cmake -S cpp/3_CUDA_Features/cudaTensorCoreGemm -B build/cudaTensorCoreGemm -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
# cmake --build build/cudaTensorCoreGemm --parallel 2
# ./build/cudaTensorCoreGemm/cudaTensorCoreGemm
cmake_minimum_required(VERSION 3.20)


# 这里先筛选编译架构。运行时 main 还会检查设备并根据共享内存容量选择核函数。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(cudaTensorCoreGemm LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# Common 目录提供 findCudaDevice 和 checkCudaErrors 等辅助函数。WMMA 的 mma.h 由 CUDA 工具包提供。
include_directories(../../../Common)

# 简版和分块版都在这一个 .cu 中。核对日志里的核函数名，默认 CPU_DEBUG 为 0，程序不会逐项校验。
# 同目录 cudaTensorCoreGemm.html 是离线讲解图。其中的小矩阵由单独实验传给简版，原程序固定使用 4096 方阵。
add_executable(cudaTensorCoreGemm cudaTensorCoreGemm.cu)

target_compile_options(cudaTensorCoreGemm PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

# 主机代码和设备代码都按 C++17 构建。CPU_DEBUG 与 SHARED_MEMORY_LIMIT_64K 是源码中的编译期开关。
target_compile_features(cudaTensorCoreGemm PRIVATE cxx_std_17 cuda_std_17)

include(InstallSamples)
setup_samples_install()

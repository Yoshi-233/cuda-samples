# 在仓库根目录单独构建本例。75 对应计算能力 7.5 的 T400，使用其他设备时根据实际架构选择。
# cmake -S cpp/3_CUDA_Features/warpAggregatedAtomicsCG -B build/warpAggregatedAtomicsCG -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
# cmake --build build/warpAggregatedAtomicsCG --parallel 2
# ./build/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG
cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(warpAggregatedAtomicsCG LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# Common 提供选卡与错误检查辅助函数。Cooperative Groups 和归约头文件由 CUDA 工具包提供。
include_directories(../../../Common)

# 主机程序和三个核函数都在这一个 .cu 文件中。离线演示 warpAggregatedAtomicsCG.html 直接用浏览器打开。
add_executable(warpAggregatedAtomicsCG warpAggregatedAtomicsCG.cu)

# 仅为 CUDA 编译启用扩展 lambda 选项。标签分组是否可用还要看编译目标架构和运行时设备能力。
target_compile_options(warpAggregatedAtomicsCG PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(warpAggregatedAtomicsCG PRIVATE cxx_std_17 cuda_std_17)

include(InstallSamples)
setup_samples_install()

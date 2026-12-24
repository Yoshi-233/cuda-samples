cmake_minimum_required(VERSION 3.20)


# 在仓库根目录单独配置本例。75 对应计算能力 7.5 的 T400，其他设备按实际架构选择。
# cmake -S cpp/3_CUDA_Features/binaryPartitionCG -B build/binaryPartitionCG -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
# cmake --build build/binaryPartitionCG --parallel 2
# ./build/binaryPartitionCG/binaryPartitionCG
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(binaryPartitionCG LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# 单个 .cu 文件同时包含主机代码和设备核函数。Cooperative Groups 头文件由 CUDA 工具包提供。
# 上面的 Common 目录提供选卡与错误检查辅助函数。同目录的离线 HTML 用浏览器打开，无需加入构建。
add_executable(binaryPartitionCG binaryPartitionCG.cu)

target_compile_options(binaryPartitionCG PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(binaryPartitionCG PRIVATE cxx_std_17 cuda_std_17)

include(InstallSamples)
setup_samples_install()

cmake_minimum_required(VERSION 3.20)


# 单独构建此目录时由调用方给出目标架构。例如 T400 对应 -DCMAKE_CUDA_ARCHITECTURES=75。
# 此处先检查目标是否适用，再决定是否继续配置。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(reduction LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# Common 提供选卡、命令行解析、错误检查和主机计时器。
include_directories(../../../Common)

# reduction.cpp 组织主机测试，reduction_kernel.cu 同时实现核函数和主机侧的 reduce<T> 分发。
# 十种算法共用同一个可执行文件，运行时用 -kernel=0 到 -kernel=9 选择。reduction.html 可独立离线打开。
add_executable(reduction reduction.cpp reduction_kernel.cu)

target_compile_options(reduction PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(reduction PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(reduction PUBLIC
    ${CUDAToolkit_INCLUDE_DIRS}
)

include(InstallSamples)
setup_samples_install()

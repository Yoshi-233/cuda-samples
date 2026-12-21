cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(scalarProd LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# scalarProd.cu 从 Common 引入选卡、错误检查和主机端计时所用的辅助函数。
include_directories(../../../Common)

# 两个编译单元链接成同一个程序。scalarProd_cpu.cpp 定义 CPU 参考算法，
# scalarProd.cu 提供 main，并通过 #include 引入 scalarProd_kernel.cuh 中的 GPU 核函数。
add_executable(scalarProd scalarProd_cpu.cpp scalarProd.cu)

target_compile_options(scalarProd PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(scalarProd PRIVATE cxx_std_17 cuda_std_17)

include(InstallSamples)
setup_samples_install()

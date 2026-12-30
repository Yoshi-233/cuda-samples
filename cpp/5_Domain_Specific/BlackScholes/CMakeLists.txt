cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(BlackScholes LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# .cu 同时包含主程序和设备侧头文件 BlackScholes_kernel.cuh，BlackScholes_gold.cpp 提供独立的 CPU 标量对照。
add_executable(BlackScholes BlackScholes.cu BlackScholes_gold.cpp)

target_compile_options(BlackScholes PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(BlackScholes PRIVATE cxx_std_17 cuda_std_17)

include(InstallSamples)
setup_samples_install()

cmake_minimum_required(VERSION 3.20)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(localityDomains LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Source file
# Add target for localityDomains
# 这里用 Runtime API 读取设备资源并创建流与池。需要提供局部域定义的工具包头文件，运行时还要核对驱动支持。
add_executable(localityDomains localityDomains.cu)

target_compile_options(localityDomains PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(localityDomains PRIVATE cxx_std_17 cuda_std_17)

set_target_properties(localityDomains PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

# Include installation configuration
include(InstallSamples)
setup_samples_install()

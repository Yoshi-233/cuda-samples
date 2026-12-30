cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(conjugateGradientMultiDeviceCG LANGUAGES CUDA CXX)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# This sample is not supported on QNX
if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
    message(STATUS "Will not build sample ${PROJECT_NAME} - not supported on QNX")
    return()
endif()

add_executable(conjugateGradientMultiDeviceCG conjugateGradientMultiDeviceCG.cu)

target_compile_options(conjugateGradientMultiDeviceCG PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(conjugateGradientMultiDeviceCG PRIVATE cxx_std_17 cuda_std_17)

# 原目标列出了 cuBLAS 和 cuSPARSE。这个求解器在设备代码中直接调用自己的 gpuSpMV、gpuDotProduct 等函数。
# 单独阅读 .cu 时从 multiGpuConjugateGradient 看起。运行完整示例需要两张满足筛选条件的 GPU。
target_link_libraries(conjugateGradientMultiDeviceCG PRIVATE
    CUDA::cublas
    CUDA::cusparse
)

include(InstallSamples)
setup_samples_install()

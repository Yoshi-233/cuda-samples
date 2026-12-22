cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(inlinePTX LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# 内联 PTX 在 .cu 的设备函数中随核函数编译。这里直接构建可执行文件，运行时无需另行读取 .ptx 文件。
add_executable(inlinePTX inlinePTX.cu)

target_compile_options(inlinePTX PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(inlinePTX PRIVATE cxx_std_17 cuda_std_17)

include(InstallSamples)
setup_samples_install()

cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(threadFenceReduction LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# 只编译一个 .cu 文件。它通过 #include 把 .cuh 中的主机启动函数和设备端模板编进同一编译单元。
# 同目录的 threadFenceReduction.html 可单独用浏览器打开，不参与构建。
add_executable(threadFenceReduction threadFenceReduction.cu)

target_compile_options(threadFenceReduction PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(threadFenceReduction PRIVATE cxx_std_17 cuda_std_17)

include(InstallSamples)
setup_samples_install()

cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(topologyQuery LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# 当前示例按目标 CPU 架构决定是否创建可执行文件。若跳过构建，还没有进入 main 查询连接属性。
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
    message(STATUS "Will not build sample topologyQuery - not supported on aarch64")
else()
    # .cu 文件走 CUDA 编译流程。本例只在主机端调用 Runtime API，没有设备端核函数。
    add_executable(topologyQuery topologyQuery.cu)

    target_compile_options(topologyQuery PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

    target_compile_features(topologyQuery PRIVATE cxx_std_17 cuda_std_17)

endif()

include(InstallSamples)
setup_samples_install()

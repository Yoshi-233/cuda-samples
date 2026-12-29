cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(cudaCompressibleMemory LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# 入口 main、初始化和向量计算在 saxpy.cu，申请和释放虚拟内存的封装在 compMalloc.cpp。
# 二者链接为一个可执行程序。能编译只说明接口可用，通用显存压缩能力需要在运行时另查。
add_executable(cudaCompressibleMemory compMalloc.cpp saxpy.cu)

target_compile_options(cudaCompressibleMemory PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(cudaCompressibleMemory PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(cudaCompressibleMemory PRIVATE
    ${CUDAToolkit_INCLUDE_DIRS}
)

# 显式链接 Driver API 供 cuMemCreate、cuMemMap 等调用。含 CUDA 源码的目标还会使用 CUDA Runtime。
target_link_libraries(cudaCompressibleMemory PRIVATE
    CUDA::cuda_driver
)

include(InstallSamples)
setup_samples_install()

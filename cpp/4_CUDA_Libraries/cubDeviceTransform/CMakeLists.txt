cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(cubDeviceTransform LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

# Disable response file for libraries on QNX as qcc does not support lib paths with double quotes
if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
    set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_LIBRARIES OFF)
endif()

find_package(CUDAToolkit REQUIRED)

# Fetch CCCL via CPM.
# Override with -DCCCL_SOURCE_DIR=/path/to/cccl to use a local checkout
# 多输入、多输出的重载由 CCCL 头文件提供。单独构建时默认使用 v3.3.3。
set(CCCL_SAMPLES_CCCL_TAG "v3.3.3" CACHE STRING
    "Tag/branch of NVIDIA/cccl to fetch for the CCCL samples")

# 若已有同版本源码，可用 -DCCCL_SOURCE_DIR=<源码根目录> 跳过下载。上级已定义目标时直接复用。
if(NOT TARGET CCCL::CCCL)
    include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CPM.cmake")
    if(DEFINED CCCL_SOURCE_DIR AND NOT CCCL_SOURCE_DIR STREQUAL "")
        CPMAddPackage(NAME CCCL SOURCE_DIR "${CCCL_SOURCE_DIR}")
    else()
        CPMAddPackage(
            NAME CCCL
            GIT_REPOSITORY "https://github.com/NVIDIA/cccl"
            GIT_TAG "${CCCL_SAMPLES_CCCL_TAG}"
        )
    endif()
endif()

include_directories(../../../Common)

add_executable(cubDeviceTransform cubDeviceTransform.cu)

# 两个 op 都带 __host__ __device__ 标注，扩展 lambda 选项允许将它们传给设备算法。
target_compile_options(cubDeviceTransform PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(cubDeviceTransform PRIVATE cxx_std_17 cuda_std_17)

# CUDA::cudart 用于同步和错误处理。CCCL::CCCL 统一引入 CUB、Thrust、libcu++。
target_link_libraries(cubDeviceTransform PRIVATE
    CUDA::cudart
    CCCL::CCCL
)

include(InstallSamples)
setup_samples_install()

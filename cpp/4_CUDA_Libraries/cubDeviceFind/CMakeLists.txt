cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(cubDeviceFind LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

# Disable response file for libraries on QNX as qcc does not support lib paths with double quotes
if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
    set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_LIBRARIES OFF)
endif()

find_package(CUDAToolkit REQUIRED)

# Fetch CCCL via CPM.
# Override with -DCCCL_SOURCE_DIR=/path/to/cccl to use a local checkout
# cub/device/device_find.cuh 从 CCCL 3.3 开始提供。工具包内置的 CUB 若版本较早，
# 可以通过下方的 CPM 引入本例选定的版本，无须替换整个 CUDA Toolkit。
set(CCCL_SAMPLES_CCCL_TAG "v3.3.3" CACHE STRING
    "Tag/branch of NVIDIA/cccl to fetch for the CCCL samples")

# 父工程已有 CCCL::CCCL 时复用它。单独构建时，可把 CCCL_SOURCE_DIR 设为本地
# CCCL 源码根目录（含 cub、thrust 和 libcudacxx），留空则按上面的标签获取。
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

add_executable(cubDeviceFind cubDeviceFind.cu)

target_compile_options(cubDeviceFind PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(cubDeviceFind PRIVATE cxx_std_17 cuda_std_17)

# CUDA::cudart 提供运行时接口。CCCL::CCCL 把 CUB、Thrust 和 libcu++ 的头文件
# 搜索路径等编译要求传给当前目标，算法模板在编译 .cu 时实例化。
target_link_libraries(cubDeviceFind PRIVATE
    CUDA::cudart
    CCCL::CCCL
)

include(InstallSamples)
setup_samples_install()

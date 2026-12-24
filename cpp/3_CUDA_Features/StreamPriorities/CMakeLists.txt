cmake_minimum_required(VERSION 3.20)


# 从仓库根目录单独构建。以下 75 对应 T400 的计算能力 7.5，其他 GPU 按实际架构选择。
# cmake -S cpp/3_CUDA_Features/StreamPriorities -B build/StreamPriorities -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
# cmake --build build/StreamPriorities --parallel 2
# ./build/StreamPriorities/StreamPriorities
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(StreamPriorities LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# 本例的构建脚本在 Linux 下继续判断目标处理器，遇到 aarch64 会跳过可执行文件。
# 这条规则只决定该示例是否生成构建目标。具体设备的优先级范围由运行时查询。
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
        message(STATUS "Will not build sample streamPriorities - not supported on aarch64")
    else()
        add_executable(StreamPriorities StreamPriorities.cu)
        target_compile_options(StreamPriorities PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
        target_compile_features(StreamPriorities PRIVATE cxx_std_17 cuda_std_17)
        include(InstallSamples)
        setup_samples_install()
    endif()
else()
    message(STATUS "Will not build sample StreamPriorities - requires Linux OS")
endif()

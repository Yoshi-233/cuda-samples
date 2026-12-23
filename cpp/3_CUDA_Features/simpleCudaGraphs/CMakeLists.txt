cmake_minimum_required(VERSION 3.20)

# 和仓库其他示例一样，先判断当前环境能否构建此例。单独构建时可显式指定目标架构，如 T400 用 75。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(simpleCudaGraphs LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# 这里生成两个独立程序，各有一个 main。先运行 capture 看自动记录，再运行 explicit 对照手动加节点。
# 两者都包含 simpleCudaGraphs.cuh，复用同一套输入生成、两级归约和回调代码，无需单独编译头文件。
add_executable(simpleCudaGraphs_explicit simpleCudaGraphs_explicit.cu)
add_executable(simpleCudaGraphs_capture  simpleCudaGraphs_capture.cu)

# 两个目标都使用 C++17 和 CUDA C++17，并启用设备代码的分离编译。区别集中在各自的建图函数。
foreach(target simpleCudaGraphs_explicit simpleCudaGraphs_capture)
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
    target_compile_features(${target} PRIVATE cxx_std_17 cuda_std_17)
    set_target_properties(${target} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    # 共享头文件包含 cub/cub.cuh。通过工具包的 CCCL 头文件找到 cub::BlockReduce。
    target_include_directories(${target} PRIVATE ${CUDAToolkit_INCLUDE_DIRS}/cccl)
endforeach()

include(InstallSamples)
setup_samples_install()

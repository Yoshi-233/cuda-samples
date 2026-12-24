cmake_minimum_required(VERSION 3.20)


# 与仓库其他示例共用架构检查。单独配置本目录时应传入 CMAKE_CUDA_ARCHITECTURES，T400 的计算能力 7.5 对应 75。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

# 请求的架构与本例支持范围没有交集时会跳过构建。程序运行后对 CUDA 版本和内存池的检查另在 main 中进行。
if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(graphMemoryNodes LANGUAGES C CXX CUDA)

# 使用仓库统一的编译配置，再查找 CUDA Toolkit。目录内的 .cu 同时包含主机调用和设备端核函数。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# 引入仓库的 Common 目录，供源码查找 helper_cuda.h 等工具头文件。
include_directories(../../../Common)

# 一个可执行程序按顺序演示双流、捕获、手动建图和三种图外释放。graphMemoryNodes.html 可以直接离线打开。
add_executable(graphMemoryNodes graphMemoryNodes.cu)

# 只在编译 CUDA 代码时传递扩展 lambda 选项，下面分别要求主机 C++ 与 CUDA 支持 C++17。
target_compile_options(graphMemoryNodes PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(graphMemoryNodes PRIVATE cxx_std_17 cuda_std_17)

include(InstallSamples)
setup_samples_install()

cmake_minimum_required(VERSION 3.20)


# 与其他示例共用目标架构检测。这里决定编译哪些架构，main 里还要单独检查驱动支持的 CUDA 版本。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

# 若检测脚本要求跳过，当前目录直接返回，不会创建下面的可执行目标。
if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(graphConditionalNodes LANGUAGES C CXX CUDA)

# 载入 Samples 公共构建配置，随后查找本机 CUDA Toolkit。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# 让源文件能找到仓库 Common 目录里的 helper_cuda.h 和 helper_functions.h。
include_directories(../../../Common)

# 五个场景都在同一个 .cu 文件中。构建一个程序，运行时由 main 依次调用。
add_executable(graphConditionalNodes graphConditionalNodes.cu)

# 生成表达式只给 CUDA 编译步骤传递扩展 lambda 选项，条件节点的类型和依赖由源码中的 API 设置。
target_compile_options(graphConditionalNodes PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

# 主机端 C++ 和 CUDA 编译都要求支持 C++17。
target_compile_features(graphConditionalNodes PRIVATE cxx_std_17 cuda_std_17)

include(InstallSamples)
setup_samples_install()

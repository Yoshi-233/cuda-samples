cmake_minimum_required(VERSION 3.20)


# 单独构建本例时指定目标架构。例如 T400 的计算能力为 7.5，传 -DCMAKE_CUDA_ARCHITECTURES=75。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(histogram LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# Common 提供选卡、CUDA 错误检查、命令行参数解析和主机端计时器。
include_directories(../../../Common)

# 四个编译单元链接成同一个 histogram。main.cpp 生成一份输入，依次调用两个 .cu 的主机入口，
# 再用 histogram_gold.cpp 的 CPU 结果逐桶校验。接口和常量统一声明在 histogram_common.h。
# 同目录的 histogram.html 是离线图解，直接用浏览器打开，无需加入构建。
add_executable(histogram histogram256.cu histogram64.cu histogram_gold.cpp main.cpp)

target_compile_options(histogram PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(histogram PRIVATE cxx_std_17 cuda_std_17)

# 由 C++ 编译器处理的 main.cpp 也包含 cuda_runtime.h，需要 CUDA Toolkit 的头文件路径。
target_include_directories(histogram PUBLIC
    ${CUDAToolkit_INCLUDE_DIRS}
)

include(InstallSamples)
setup_samples_install()

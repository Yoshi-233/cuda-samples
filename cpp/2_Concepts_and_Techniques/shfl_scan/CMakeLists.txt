cmake_minimum_required(VERSION 3.20)


# 单独构建时也检查目标架构。以 T400 为例，计算能力 7.5 对应 -DCMAKE_CUDA_ARCHITECTURES=75。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(shfl_scan LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# helper_cuda.h 提供选卡、错误检查等工具，helper_functions.h 引入 CPU 计时接口。
include_directories(../../../Common)

# 唯一的编译单元是 shfl_scan.cu。它直接包含 shfl_integral_image.cuh 中的行、列核函数。
# 同目录的 shfl_scan.html 用浏览器离线打开，不参与编译。
add_executable(shfl_scan shfl_scan.cu)

# 生成器表达式只给 CUDA 编译步骤传递扩展 lambda 选项。行核函数中的 idxToElem 按引用捕获 result。
target_compile_options(shfl_scan PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(shfl_scan PRIVATE cxx_std_17 cuda_std_17)

include(InstallSamples)
setup_samples_install()

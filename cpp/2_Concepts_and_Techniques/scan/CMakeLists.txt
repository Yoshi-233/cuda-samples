cmake_minimum_required(VERSION 3.20)


# 单独构建本例时先检查目标架构。例如 T400 的计算能力是 7.5，对应 CMake 参数 -DCMAKE_CUDA_ARCHITECTURES=75。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(scan LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# Common 中的辅助头文件提供选卡、错误检查和 CPU 端的 SDK 计时器。
include_directories(../../../Common)

# 三个编译单元链接成一个 scan。main.cpp 负责批量测试，scan_gold.cpp 给出 CPU 参考值，
# scan.cu 提供主机侧的启动函数与 GPU 代码。它们通过 scan_common.h 中的声明互相调用。
# 同目录的 scan.html 是离线推导页，可以直接用浏览器打开。
add_executable(scan main.cpp scan_gold.cpp scan.cu)

target_compile_options(scan PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(scan PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(scan PUBLIC
    ${CUDAToolkit_INCLUDE_DIRS}
)

include(InstallSamples)
setup_samples_install()

cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(reductionMultiBlockCG LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# Common 提供主机侧的设备选择、命令行解析、错误检查和计时辅助函数。
include_directories(../../../Common)

# 主机入口、协作启动封装和核函数在同一份 .cu 中。实际设备能力由程序运行时检查。
# reductionMultiBlockCG.html 是可直接打开的离线图解，不参与编译。
add_executable(reductionMultiBlockCG reductionMultiBlockCG.cu)

target_compile_options(reductionMultiBlockCG PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(reductionMultiBlockCG PRIVATE cxx_std_17 cuda_std_17)

include(InstallSamples)
setup_samples_install()

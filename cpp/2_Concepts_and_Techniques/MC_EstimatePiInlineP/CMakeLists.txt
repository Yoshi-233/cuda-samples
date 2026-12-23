cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(MC_EstimatePiInlineP LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# main.cpp 解析参数，test.cpp 计时和校验，piestimator.cu 提供核函数与估计器的模板实例。
add_executable(MC_EstimatePiInlineP src/main.cpp src/piestimator.cu src/test.cpp)

target_compile_options(MC_EstimatePiInlineP PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(MC_EstimatePiInlineP PRIVATE cxx_std_17 cuda_std_17)

# 本例用 curand_kernel.h 中的设备接口，在 GPU 线程里生成伪随机点。构建时需要可用的
# cuRAND 头文件。对照批量生成版 MC_EstimatePiP，后者还会调用主机接口并链接 CUDA::curand。
target_include_directories(MC_EstimatePiInlineP PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/inc
    ${CUDAToolkit_INCLUDE_DIRS}
)

include(InstallSamples)
setup_samples_install()

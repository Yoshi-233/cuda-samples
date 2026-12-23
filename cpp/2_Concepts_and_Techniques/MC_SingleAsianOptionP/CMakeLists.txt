cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(MC_SingleAsianOptionP LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# main.cpp 解析参数，test.cpp 构造合约并校验结果，pricingengine.cu 生成路径和汇总收益。
add_executable(MC_SingleAsianOptionP src/main.cpp src/pricingengine.cu src/test.cpp)

target_compile_options(MC_SingleAsianOptionP PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(MC_SingleAsianOptionP PRIVATE cxx_std_17 cuda_std_17)

# 设备代码通过 curand_kernel.h 调用 curand_init 和 curand_normal。这里只需要设备端接口，目标没有另调 cuRAND 主机 API。
target_include_directories(MC_SingleAsianOptionP PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/inc
    ${CUDAToolkit_INCLUDE_DIRS}
)

include(InstallSamples)
setup_samples_install()

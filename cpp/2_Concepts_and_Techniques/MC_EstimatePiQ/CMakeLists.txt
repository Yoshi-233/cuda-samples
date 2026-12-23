cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(MC_EstimatePiQ LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# main.cpp 解析参数，test.cpp 构造估计器并校验，piestimator.cu 负责采样和求和。
add_executable(MC_EstimatePiQ src/main.cpp src/piestimator.cu src/test.cpp)

target_compile_options(MC_EstimatePiQ PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(MC_EstimatePiQ PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(MC_EstimatePiQ PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/inc
    ${CUDAToolkit_INCLUDE_DIRS}
)

# 用于指定 Sobol 维度、输出排列和批量生成的主机接口由 CUDA::curand 提供。
target_link_libraries(MC_EstimatePiQ PUBLIC
    CUDA::curand
)

include(InstallSamples)
setup_samples_install()

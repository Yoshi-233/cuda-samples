cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(MonteCarloMultiGPU LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# 主机调度和线程封装在两个 .cpp 中。GPU 核用设备端随机状态，CPU 对照还调用下面链接的 cuRAND 主机接口。
add_executable(MonteCarloMultiGPU MonteCarlo_gold.cpp MonteCarlo_kernel.cu multithreading.cpp MonteCarloMultiGPU.cpp)

target_compile_options(MonteCarloMultiGPU PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(MonteCarloMultiGPU PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(MonteCarloMultiGPU PRIVATE
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(MonteCarloMultiGPU PRIVATE
    CUDA::curand
)

include(InstallSamples)
setup_samples_install()

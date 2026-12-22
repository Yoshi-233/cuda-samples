cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(sortingNetworks LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# 从这里看清默认程序的调用路径。main.cpp 在 CPU 上调用 bitonicSort，
# bitonicSort.cu 负责启动双调排序的核函数，sortingNetworks_validate.cpp 在 CPU 上验收结果。
# 同目录的 oddEvenMergeSort.cu 用来对照另一种配对方式，下面的目标没有编译它。
# 单独做对比实验时要把它加入构建并调用 oddEvenMergeSort，还要保留提供 factorRadix2 的 bitonicSort.cu。
add_executable(sortingNetworks main.cpp bitonicSort.cu sortingNetworks_validate.cpp)

target_compile_options(sortingNetworks PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(sortingNetworks PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(sortingNetworks PUBLIC
    ${CUDAToolkit_INCLUDE_DIRS}
)

include(InstallSamples)
setup_samples_install()

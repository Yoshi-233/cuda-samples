cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(deviceQuery LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# 本例在 CPU 上调用 CUDA Runtime 查询设备，没有需要编译成 GPU 指令的核函数。
# deviceQuery.cpp 由 C++ 编译器处理，下面的 COMPILE_LANGUAGE:CUDA 选项只对 CUDA 源文件生效。
add_executable(deviceQuery deviceQuery.cpp)

target_compile_options(deviceQuery PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(deviceQuery PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(deviceQuery PRIVATE
    ${CUDAToolkit_INCLUDE_DIRS}
)

# CUDA::cudart 选择运行时动态库。源码启动提示里的 static linking 是固定文字。
# 在 Linux 上可用 readelf -d build/deviceQuery/deviceQuery 检查 NEEDED 项，本次包含 libcudart.so.13。
target_link_libraries(deviceQuery PUBLIC
    CUDA::cudart
)

include(InstallSamples)
setup_samples_install()

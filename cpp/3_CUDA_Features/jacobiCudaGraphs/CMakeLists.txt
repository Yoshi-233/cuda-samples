cmake_minimum_required(VERSION 3.20)


# 从仓库根目录单独配置本例，下面的 75 对应计算能力 7.5 的 T400。
# cmake -S cpp/3_CUDA_Features/jacobiCudaGraphs -B build/jacobiCudaGraphs -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
# cmake --build build/jacobiCudaGraphs --parallel 2
# 先运行 ./build/jacobiCudaGraphs/jacobiCudaGraphs -gpumethod=2，再把 2 换成 0 和 1。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(jacobiCudaGraphs LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# main.cpp 由 C++ 编译器处理，负责构造输入、CPU 参考解和方法选择。
# jacobi.cu 由 CUDA 编译器处理，包含三个主机入口和两个核函数，最后链接成同一可执行文件。
add_executable(jacobiCudaGraphs jacobi.cu main.cpp)

target_compile_options(jacobiCudaGraphs PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(jacobiCudaGraphs PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(jacobiCudaGraphs PRIVATE
    ${CUDAToolkit_INCLUDE_DIRS}
)

include(InstallSamples)
setup_samples_install()

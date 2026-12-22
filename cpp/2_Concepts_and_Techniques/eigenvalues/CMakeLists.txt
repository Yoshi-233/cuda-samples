cmake_minimum_required(VERSION 3.20)


# 从仓库根目录单独构建要指定设备架构。下面的 75 对应这次实测的 T400。
# cmake -S cpp/2_Concepts_and_Techniques/eigenvalues -B build/eigenvalues -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
# cmake --build build/eigenvalues --parallel
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(eigenvalues LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# main.cu 选择计算路径。bisect_small.cu 和 bisect_large.cu 通过各自包含的 .cuh 启动核函数。
# 内核头文件中还会包含 bisect_util.cu，里面的模板和内联设备函数负责计数、二分与前缀和。
# gerschgorin.cpp 在 CPU 上估计上下界，matlab.cpp 负责把自定义输入的结果写成文本。
add_executable(eigenvalues bisect_large.cu bisect_small.cu bisect_util.cu gerschgorin.cpp main.cu matlab.cpp)

target_compile_options(eigenvalues PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(eigenvalues PRIVATE cxx_std_17 cuda_std_17)

# 独立构建后的运行目录为 build/eigenvalues。默认输入需要两个对角线文件和一个参考结果文件。
# 只传 -iters-timing=1 仍然读这些文件，另传 -matrix-size=4 则用固定种子生成小矩阵。
# Copy data files to output directory
add_custom_command(TARGET eigenvalues POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/data/diagonal.dat
    ${CMAKE_CURRENT_BINARY_DIR}/
)

# Copy data files to output directory
add_custom_command(TARGET eigenvalues POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/data/superdiagonal.dat
    ${CMAKE_CURRENT_BINARY_DIR}/
)

# Copy data files to output directory
add_custom_command(TARGET eigenvalues POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/data/reference.dat
    ${CMAKE_CURRENT_BINARY_DIR}/
)

include(InstallSamples)
setup_samples_install()

cmake_minimum_required(VERSION 3.20)


# 单独学习本例时可在仓库根目录配置独立的构建目录。
# cmake -S cpp/2_Concepts_and_Techniques/dct8x8 -B build/dct8x8 -DCMAKE_BUILD_TYPE=Release
# cmake --build build/dct8x8 --parallel
# (cd build/dct8x8 && ./dct8x8)
# 程序会在工作目录写出五张 BMP，放在构建目录运行可避免覆盖源码目录中的参考文件。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(dct8x8 LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# dct8x8.cu 包含 main、五个 Wrapper 和四个 .cuh，后者随 .cu 一起编译。
# BmpUtil.cpp 负责图像读写与 PSNR，DCT8x8_Gold.cpp 提供两套 CPU 对照算法。
add_executable(dct8x8 dct8x8.cu BmpUtil.cpp DCT8x8_Gold.cpp)

target_compile_options(dct8x8 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(dct8x8 PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(dct8x8 PUBLIC
    ${CUDAToolkit_INCLUDE_DIRS}
)

# 源码目录下匹配 teapot512* 的文件是随附的结果图。运行后同名文件会被本次输出覆盖。
# 程序在内存中比较 CPU 和 GPU 各自算出的图，判断通过时没有重新读这些参考图。
file(GLOB REF_DATA "teapot512*")
add_custom_command(TARGET dct8x8 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${REF_DATA}
    ${CMAKE_CURRENT_BINARY_DIR}
)

# 原始输入放在 data 子目录。main 实际寻找 teapot512.bmp，下面也会复制同名的 PPM。
# dct8x8.html 是可直接用浏览器打开的离线学习图，不参与编译。
# Copy data files to output directory
add_custom_command(TARGET dct8x8 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/data/teapot512.ppm
    ${CMAKE_CURRENT_BINARY_DIR}/
)

# Copy data files to output directory
add_custom_command(TARGET dct8x8 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/data/teapot512.bmp
    ${CMAKE_CURRENT_BINARY_DIR}/
)

include(InstallSamples)
setup_samples_install()

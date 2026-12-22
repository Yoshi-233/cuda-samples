cmake_minimum_required(VERSION 3.20)


# 在仓库根目录用以下命令单独编译并运行。75 对应示例实测的 T400，可按实际设备调整。
# cmake -S cpp/2_Concepts_and_Techniques/convolutionTexture -B build/convolutionTexture -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
# cmake --build build/convolutionTexture --target convolutionTexture
# ./build/convolutionTexture/convolutionTexture
# 若找不到构建目标，先看架构检测的提示以及下方的 SAMPLE_SKIP_BUILD。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(convolutionTexture LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# Common 提供选卡、错误检查和主机计时的辅助函数。纹理对象和 CUDA 数组的 API 则来自 Toolkit。
include_directories(../../../Common)

# main.cpp 管理纹理、数组和计时。convolutionTexture.cu 实现 GPU 入口，_gold.cpp 提供 CPU 对照。
# 三个源文件链接到同一个程序，输入由 main 生成。这里用 CUDA 的纹理对象，无需创建 OpenGL 上下文。
# 同目录的 convolutionTexture.html 是离线复习图，浏览器可直接打开。
add_executable(convolutionTexture convolutionTexture.cu convolutionTexture_gold.cpp main.cpp)

# --extended-lambda 只传给 CUDA 编译器。下面的 cxx_std_17 和 cuda_std_17 分别约束两种编译路径。
target_compile_options(convolutionTexture PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(convolutionTexture PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(convolutionTexture PUBLIC
    ${CUDAToolkit_INCLUDE_DIRS}
)

include(InstallSamples)
setup_samples_install()

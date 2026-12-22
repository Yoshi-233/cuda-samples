cmake_minimum_required(VERSION 3.20)


# 从仓库根目录单独构建本例时，可用以下命令。75 对应课堂使用的 T400，其他设备按实际架构设置。
# cmake -S cpp/2_Concepts_and_Techniques/convolutionSeparable -B build/convolutionSeparable -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
# cmake --build build/convolutionSeparable --target convolutionSeparable
# ./build/convolutionSeparable/convolutionSeparable
# 如果没有生成这个目标，先看架构检测的提示和下方 SAMPLE_SKIP_BUILD 分支。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(convolutionSeparable LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# 这里引入示例仓库的 helper_cuda.h 和 helper_functions.h。下面的 Toolkit 路径提供 CUDA 运行时头文件。
include_directories(../../../Common)

# main.cpp 在主机上准备输入和计时。convolutionSeparable_gold.cpp 编译成 CPU 对照实现。
# convolutionSeparable.cu 同时提供主机可调用的启动函数与 GPU 核函数。三个文件链接成同一程序。
# 输入由程序生成，无需图像文件或 OpenGL 窗口。同目录的 convolutionSeparable.html 可离线打开。
add_executable(convolutionSeparable convolutionSeparable.cu convolutionSeparable_gold.cpp main.cpp)

# 生成表达式把 --extended-lambda 限定到 CUDA 编译步骤。下一行分别指定 C++ 和 CUDA C++ 的标准。
target_compile_options(convolutionSeparable PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(convolutionSeparable PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(convolutionSeparable PUBLIC
    ${CUDAToolkit_INCLUDE_DIRS}
)

include(InstallSamples)
setup_samples_install()

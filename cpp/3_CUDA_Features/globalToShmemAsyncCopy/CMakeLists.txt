# 在仓库根目录构建并对比常规拷贝和单阶段异步拷贝。75 对应本例实验设备 T400。
# cmake -S cpp/3_CUDA_Features/globalToShmemAsyncCopy -B build/globalToShmemAsyncCopy -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
# cmake --build build/globalToShmemAsyncCopy --parallel 2
# ./build/globalToShmemAsyncCopy/globalToShmemAsyncCopy -kernel=6
# ./build/globalToShmemAsyncCopy/globalToShmemAsyncCopy -kernel=5
cmake_minimum_required(VERSION 3.20)


# 单独构建时在这里先检查目标架构。生成 compute_80 的 PTX 可用来对比指令，T400 上实际执行的是 7.5 路径。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(globalToShmemAsyncCopy LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# 仓库 Common 目录提供选卡、解析参数、检查错误的辅助函数。cuda/pipeline 和 cuda/barrier 来自工具包。
include_directories(../../../Common)

# This sample is not supported on QNX
if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
    message(STATUS "Will not build sample ${PROJECT_NAME} - not supported on QNX")
    return()
endif()

# 八个核函数编进同一个程序。运行时用 -kernel=0～7 选择，省略时执行 0 号。
# 同目录 globalToShmemAsyncCopy.html 用浏览器打开即可，内含额外的非均匀输入实验。
add_executable(globalToShmemAsyncCopy globalToShmemAsyncCopy.cu)

target_compile_options(globalToShmemAsyncCopy PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

# 本例的 .cu 使用 C++17。是否用到硬件异步拷贝还取决于编译目标和拷贝的地址、大小及对齐。
target_compile_features(globalToShmemAsyncCopy PRIVATE cxx_std_17 cuda_std_17)

include(InstallSamples)
setup_samples_install()

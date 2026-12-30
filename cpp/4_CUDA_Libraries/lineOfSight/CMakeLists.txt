cmake_minimum_required(VERSION 3.20)


# 单独配置样例时按显卡指定目标架构。T400 的计算能力为 7.5，对应 -DCMAKE_CUDA_ARCHITECTURES=75。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(lineOfSight LANGUAGES CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# Common 提供向量运算、CPU 计时器和逐项校验。Thrust 的头文件来自 CUDA 工具链。
include_directories(../../../Common)

# CPU 参考实现和两个 CUDA 核函数都在这个 .cu 文件内。Thrust 根据设备迭代器实例化并行前缀扫描。
# 图中的 8 点演示和实测轨迹保存在同目录 lineOfSight.html，阅读时可直接用浏览器打开。
add_executable(lineOfSight lineOfSight.cu)

target_compile_options(lineOfSight PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(lineOfSight PRIVATE cxx_std_17 cuda_std_17)

include(InstallSamples)
setup_samples_install()

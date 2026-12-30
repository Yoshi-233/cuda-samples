cmake_minimum_required(VERSION 3.20)


# 单独构建示例时，仓库的公共检查要求显式传入 CMAKE_CUDA_ARCHITECTURES，例如 T400 填 75。
# jitLto.cpp 里的目标 sm_75 由程序运行时另查设备并拼出，两个步骤分别发生在配置阶段和运行阶段。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

# 这个目标只有主机 C++ 源文件。两段 CUDA C++ 保存在字符串里，要等执行程序时再交给 NVRTC。
project(jitLto LANGUAGES CXX)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# This sample is not supported on QNX
if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
    message(STATUS "Will not build sample ${PROJECT_NAME} - not supported on QNX")
    return()
endif()

# lto_saxpy.cu 和 lto_compute.cu 是 nvrtcCreateProgram 使用的名字，构建目录里无须准备这两个文件。
add_executable(jitLto jitLto.cpp)

# 生成表达式只为 CUDA 编译步骤添加选项。本目标的字符串使用 getLTOIR 中另行传给 NVRTC 的 opts。
target_compile_options(jitLto PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(jitLto PRIVATE cxx_std_17 cuda_std_17)

# 查找的是主机调用的 nvJitLink 库，运行时它将两份设备 IR 合成 cubin。
find_library(NVJITLINK_LIB
             NAME nvJitLink
             PATHS "${CUDAToolkit_LIBRARY_DIR}" "${CMAKE_LIBRARY_PATH}")

target_include_directories(jitLto PRIVATE
    ${CUDAToolkit_INCLUDE_DIRS}
)

# 这里做主机链接。Driver API 提供加载和发射，NVRTC 负责编译两份源码，nvJitLink 负责设备链接和优化。
# 即使这里能成功构建，运行时少传一份设备 IR，仍会在 nvJitLinkComplete 遇到未解析的设备函数。
target_link_libraries(jitLto PRIVATE
    CUDA::cuda_driver
    CUDA::nvrtc
    ${NVJITLINK_LIB}
)

include(InstallSamples)
setup_samples_install()

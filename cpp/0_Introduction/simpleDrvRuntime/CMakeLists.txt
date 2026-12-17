cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(simpleDrvRuntime LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# 一次构建得到两个文件。先看这里的 CPU 主程序，再看下面 NVCC 生成的 GPU 代码。
# 主程序只编译 simpleDrvRuntime.cpp。运行到 cuModuleLoadData 时才加载向量加法的设备代码。
add_executable(simpleDrvRuntime simpleDrvRuntime.cpp)

target_compile_options(simpleDrvRuntime PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(simpleDrvRuntime PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(simpleDrvRuntime PRIVATE
    ${CUDAToolkit_INCLUDE_DIRS}
)

# Linux 下，CUDA::cudart 对应 Runtime 库 libcudart.so，负责本例的内存和流操作。
# CUDA::cuda_driver 对应用户态驱动库 libcuda.so，提供 cuCtxCreate、cuLaunchKernel 等接口。
# 这两项让 CPU 程序能调用 CUDA API。要执行的 VecAdd_kernel 另外保存在下方的 fatbin 中。
target_link_libraries(simpleDrvRuntime PUBLIC
    CUDA::cudart
    CUDA::cuda_driver
)

# Generate accompanying fatbin
# 文件名要与 simpleDrvRuntime.cpp 中的 FATBIN_FILE 一致。输出在构建目录，输入在源码目录。
set(CUDA_FATBIN_FILE "${CMAKE_CURRENT_BINARY_DIR}/vectorAdd_kernel64.fatbin")
set(CUDA_KERNEL_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/vectorAdd_kernel.cu")

# Construct GENCODE_FLAGS explicitly from CUDA architectures
# 例如 T400 的计算能力是 7.5，单独构建本例时传 -DCMAKE_CUDA_ARCHITECTURES=75。
# 展开为 -gencode=arch=compute_75,code=sm_75。前者指定虚拟架构，后者要求输出 sm_75 机器码。
# 这里逐项拼接数字架构，直接填 native 会拼出 compute_native。若有多个数字，则逐项生成目标代码。
# fatbin 可以容纳多份 CUBIN 和 PTX。本例只指定 code=sm_...，没有额外打包备用 PTX。
set(GENCODE_FLAGS "")
foreach(arch ${CMAKE_CUDA_ARCHITECTURES})
    list(APPEND GENCODE_FLAGS "-gencode=arch=compute_${arch},code=sm_${arch}")
endforeach()

# This custom command does not inherit CMAKE_CUDA_FLAGS (e.g. --target-directory), so pass the
# toolkit include dirs explicitly. On aarch64 (Tegra/QNX/SBSA) the toolkit may keep its headers
# in a chip-suffixed targets/ dir that nvcc does not search by default.
set(INCLUDES)
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
    foreach(dir ${CUDAToolkit_INCLUDE_DIRS})
        list(APPEND INCLUDES "-I${dir}")
    endforeach()
endif()

# -fatbin 让 NVCC 单独输出设备代码包。DEPENDS 让构建工具在 .cu 源文件更新后重新生成它。
add_custom_command(
    OUTPUT ${CUDA_FATBIN_FILE}
    COMMAND ${CMAKE_CUDA_COMPILER} ${INCLUDES} -Wno-deprecated-gpu-targets ${GENCODE_FLAGS} -o ${CUDA_FATBIN_FILE} -fatbin ${CUDA_KERNEL_SOURCE}
    DEPENDS ${CUDA_KERNEL_SOURCE}
    COMMENT "Building CUDA fatbin: ${CUDA_FATBIN_FILE}"
)

# Create a dummy target for fatbin generation
add_custom_target(generate_fatbin_simpleDrv ALL DEPENDS ${CUDA_FATBIN_FILE})

# Ensure simpleDrvRuntime depends on the fatbin
# 这条依赖保证构建主程序时也会生成 fatbin。运行时仍须找到该文件。
# 若从仓库根目录构建到 build/simpleDrvRuntime，可用下面的命令让程序从当前目录找到它。
# (cd build/simpleDrvRuntime && ./simpleDrvRuntime)
add_dependencies(simpleDrvRuntime generate_fatbin_simpleDrv)

include(InstallSamples)
setup_samples_install()

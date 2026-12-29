cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(ptxjit LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# 【2】构建时有两份产物。主机程序 ptxjit 由 ptxjit.cpp 编译，负责读文件、调用驱动、检查结果。
# 下方的自定义命令把 ptxjit_kernel.cu 单独编成 PTX。主机程序运行前，二者还没有链接成一个文件。
add_executable(ptxjit ptxjit.cpp)

target_compile_options(ptxjit PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(ptxjit PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(ptxjit PRIVATE
    ${CUDAToolkit_INCLUDE_DIRS}
)

# CUDA::cuda_driver 提供 cuLink*、cuModule* 和 cuLaunchKernel 等驱动接口。
# CUDA::cudart 提供 cudaMalloc、cudaMemcpy 和 cudaFree 等运行时接口。这里链接的是主机程序。
target_link_libraries(ptxjit PUBLIC
    CUDA::cuda_driver
    CUDA::cudart
)

# PTX 路径在构建目录，名字要与 ptxjit.cpp 的 PTX_FILE 对上。64 对应主机的 64 位分支。
# 运行时还要能找到这份文件。只复制可执行程序，可能在 findModulePath 阶段就报错。
set(CUDA_PTX_FILE "${CMAKE_CURRENT_BINARY_DIR}/ptxjit_kernel64.ptx")
set(CUDA_KERNEL_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/ptxjit_kernel.cu")

# This custom command does not inherit CMAKE_CUDA_FLAGS (e.g. --target-directory), so pass the
# toolkit include dirs explicitly. On aarch64 (Tegra/QNX/SBSA) the toolkit may keep its headers
# in a chip-suffixed targets/ dir that nvcc does not search by default.
# aarch64 交叉构建时逐项构造 -I 路径，传给下面直接调用的 CUDA 编译器。
set(INCLUDES)
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
    foreach(dir ${CUDAToolkit_INCLUDE_DIRS})
        list(APPEND INCLUDES "-I${dir}")
    endforeach()
endif()

# 读命令时先看 -ptx。nvcc 把 .cu 翻译为可读的 PTX 文本，运行时才交给驱动生成目标 GPU 的机器码。
# 这里没有显式传 -arch，也不能从其他目标的 CMAKE_CUDA_ARCHITECTURES 推断这条命令的目标。
# 要核对实际输入，直接看生成文件开头的 .version、.target、.address_size。
# OUTPUT 与 DEPENDS 让构建系统在缺少 PTX 或 .cu 更新后重新生成文件。
add_custom_command(
    OUTPUT ${CUDA_PTX_FILE}
    COMMAND ${CMAKE_CUDA_COMPILER} ${INCLUDES} -Wno-deprecated-gpu-targets -o ${CUDA_PTX_FILE} -ptx ${CUDA_KERNEL_SOURCE}
    DEPENDS ${CUDA_KERNEL_SOURCE}
    COMMENT "Building CUDA PTX: ${CUDA_PTX_FILE}"
)

# Create a dummy target for fatbin generation
# 这里两处英文提到 fatbin。以实际命令为准，依赖项是外置的 .ptx 文本。ALL 将它纳入默认构建。
add_custom_target(generate_ptxjit_ptx ALL DEPENDS ${CUDA_PTX_FILE})

# Ensure ptxjit depends on the fatbin
# 单独构建 ptxjit 也会先生成 PTX。这里约束构建顺序，不会把 PTX 嵌入可执行文件。
add_dependencies(ptxjit generate_ptxjit_ptx)

include(InstallSamples)
setup_samples_install()

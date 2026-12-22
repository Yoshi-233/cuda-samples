cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(threadMigration LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# 主机程序由 .cpp 构建，运行时通过 Driver API 加载下面单独生成的设备代码。
add_executable(threadMigration threadMigration.cpp)

target_compile_options(threadMigration PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(threadMigration PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(threadMigration PUBLIC
    ${CUDAToolkit_INCLUDE_DIRS}
)

# cuCtxCreate、cuModuleLoadData、cuLaunchKernel 等来自 CUDA 驱动库，Linux 的工作线程由 pthread 创建。
target_link_libraries(threadMigration PUBLIC
    CUDA::cuda_driver
)

if(UNIX AND NOT ${CMAKE_SYSTEM_NAME} STREQUAL "QNX")
    target_link_libraries(threadMigration PUBLIC pthread)
endif()

# 输出文件名与 threadMigration.cpp 中的 FATBIN_FILE 对应。在构建目录中启动程序时，可从当前目录读到这个文件。
set(CUDA_FATBIN_FILE "${CMAKE_CURRENT_BINARY_DIR}/threadMigration_kernel64.fatbin")
set(CUDA_KERNEL_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/threadMigration_kernel.cu")

# Construct GENCODE_FLAGS explicitly from CUDA architectures
# 例如 T400 的架构参数为 75，下面生成 -gencode=arch=compute_75,code=sm_75。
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

# nvcc -fatbin 将 .cu 编译成独立的二进制文件。主线程读入文件后，会在每张卡的上下文内加载模块。
add_custom_command(
    OUTPUT ${CUDA_FATBIN_FILE}
    COMMAND ${CMAKE_CUDA_COMPILER} ${INCLUDES} -Wno-deprecated-gpu-targets ${GENCODE_FLAGS} -o ${CUDA_FATBIN_FILE} -fatbin ${CUDA_KERNEL_SOURCE}
    DEPENDS ${CUDA_KERNEL_SOURCE}
    COMMENT "Building CUDA fatbin: ${CUDA_FATBIN_FILE}"
)

# Create a dummy target for fatbin generation
add_custom_target(generate_fatbin_threadMigration ALL DEPENDS ${CUDA_FATBIN_FILE})

# Ensure matrixMulDrv depends on the fatbin
# 实际依赖关系见下一行，构建 threadMigration 目标会先触发其对应的 fatbin 生成任务。
add_dependencies(threadMigration generate_fatbin_threadMigration)

include(InstallSamples)
setup_samples_install()

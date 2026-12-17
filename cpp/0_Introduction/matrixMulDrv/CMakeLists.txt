cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(matrixMulDrv LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# 这里编译主机上的 C++ 程序。设备代码由下面的自定义命令单独编译，两者通过核函数名称和参数约定衔接。
add_executable(matrixMulDrv matrixMulDrv.cpp)

target_compile_options(matrixMulDrv PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(matrixMulDrv PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(matrixMulDrv PRIVATE
    ${CUDAToolkit_INCLUDE_DIRS}
)

# 主程序调用 cuModuleLoadData、cuLaunchKernel 等 Driver API，运行时读取已经生成的 fatbin。
target_link_libraries(matrixMulDrv PUBLIC
    CUDA::cuda_driver
)

set(CUDA_FATBIN_FILE "${CMAKE_CURRENT_BINARY_DIR}/matrixMul_kernel64.fatbin")
set(CUDA_KERNEL_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/matrixMul_kernel.cu")

# Construct GENCODE_FLAGS explicitly from CUDA architectures
# 本次为 T400 指定数字架构 75，得到 -gencode=arch=compute_75,code=sm_75。
# compute_75 决定编译时的虚拟架构，code=sm_75 选择保留目标机器码。这里没有另加 code=compute_75。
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

# 同一个 .cu 文件定义了边长 8、16、32 的三个核函数入口。nvcc -fatbin 把它们放入同一个设备代码包。
# 生成的文件名与 matrixMulDrv.cpp 中的 FATBIN_FILE 对应。修改核函数后要重新生成 fatbin。
add_custom_command(
    OUTPUT ${CUDA_FATBIN_FILE}
    COMMAND ${CMAKE_CUDA_COMPILER} ${INCLUDES} -Wno-deprecated-gpu-targets ${GENCODE_FLAGS} -o ${CUDA_FATBIN_FILE} -fatbin ${CUDA_KERNEL_SOURCE}
    DEPENDS ${CUDA_KERNEL_SOURCE}
    COMMENT "Building CUDA fatbin: ${CUDA_FATBIN_FILE}"
)

# Create a dummy target for fatbin generation
add_custom_target(generate_fatbin_matmulDrv ALL DEPENDS ${CUDA_FATBIN_FILE})

# Ensure matrixMulDrv depends on the fatbin
# 构建 matrixMulDrv 时先准备好配套文件。进入构建目录运行，findFatbinPath 就能从当前目录找到它。
add_dependencies(matrixMulDrv generate_fatbin_matmulDrv)

include(InstallSamples)
setup_samples_install()

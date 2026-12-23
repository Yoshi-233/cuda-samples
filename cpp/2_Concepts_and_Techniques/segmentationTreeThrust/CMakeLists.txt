cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(segmentationTreeThrust LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# 入口和 CPU 建图逻辑在 segmentationTree.cu。它直接包含 kernels.cuh 中的设备代码，
# 因此核函数随同一个 CUDA 翻译单元编译。分段扫描、排序和筛选使用 Thrust 模板。
add_executable(segmentationTreeThrust segmentationTree.cu)

target_compile_options(segmentationTreeThrust PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(segmentationTreeThrust PRIVATE cxx_std_17 cuda_std_17)

# 构建完成后把默认图片和首尾两张参考图复制到构建目录。进入该目录运行可以把输出留在这里。
# 程序按当前工作目录写 level_*.ppm，末尾只对照 ref_00.ppm 和 ref_09.ppm。
# Copy data files to output directory
add_custom_command(TARGET segmentationTreeThrust POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/data/test.ppm
    ${CMAKE_CURRENT_BINARY_DIR}/
)

# Copy data files to output directory
add_custom_command(TARGET segmentationTreeThrust POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/data/ref_00.ppm
    ${CMAKE_CURRENT_BINARY_DIR}/
)

# Copy data files to output directory
add_custom_command(TARGET segmentationTreeThrust POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/data/ref_09.ppm
    ${CMAKE_CURRENT_BINARY_DIR}/
)

include(InstallSamples)
setup_samples_install()

cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(vectorAdd_nvrtc LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# Add sample target executable
# 先构建在 CPU 上运行的主程序。目标的源文件只有 vectorAdd.cpp，核函数源码留到程序启动后再编译。
# 对照 vectorAddMMAP，那里用 nvcc -fatbin 提前生成了设备代码，这里由 main 调用 NVRTC 生成 CUBIN。
add_executable(vectorAdd_nvrtc vectorAdd.cpp)

target_compile_options(vectorAdd_nvrtc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(vectorAdd_nvrtc PRIVATE cxx_std_17 cuda_std_17)

# CUDA::nvrtc 提供 nvrtcCompileProgram 等编译接口，CUDA::cuda_driver 提供模块加载和核函数启动接口。
# 若配置阶段找不到 CUDA::nvrtc，先检查 Toolkit 中的 NVRTC 库和 nvrtc.h。此时还没有执行 main。
target_link_libraries(vectorAdd_nvrtc PRIVATE
    CUDA::nvrtc
    CUDA::cuda_driver
)

# Copy vectorAdd_kernel.cu to the output directory
# POST_BUILD 在主程序构建完成后复制 .cu。进入构建目录启动时，sdkFindFilePath 会先找到这份副本。
# 单独编辑源目录的 .cu 未必会触发主程序重新构建。实验前看 kernel_file，确认改的是实际读到的文件。
add_custom_command(TARGET vectorAdd_nvrtc POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/vectorAdd_kernel.cu ${CMAKE_CURRENT_BINARY_DIR}
)

include(InstallSamples)
setup_samples_install()

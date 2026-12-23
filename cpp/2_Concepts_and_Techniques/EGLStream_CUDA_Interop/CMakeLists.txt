cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(EGLStream_CUDA_Interop LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# Linux 上需能找到 EGL 头文件和库。编译时能链接 EGL，运行时还要检查显卡及其 EGL 扩展。
find_package(EGL)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    if(${EGL_FOUND})
        # 四个文件分别负责收帧、送帧、创建 EGLStream 和串起测试。本例只交接和校验图像，没有自定义核函数。
        add_executable(EGLStream_CUDA_Interop cuda_consumer.cpp cuda_producer.cpp eglstrm_common.cpp main.cpp)
        target_compile_options(EGLStream_CUDA_Interop PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
        target_compile_features(EGLStream_CUDA_Interop PRIVATE cxx_std_17 cuda_std_17)
        target_include_directories(EGLStream_CUDA_Interop PUBLIC
            ${EGL_INCLUDE_DIR}
            ${CUDAToolkit_INCLUDE_DIRS}
        )
        # egl* 负责设备和帧通道，cu* 走 CUDA Driver API。两端都是 CUDA，不需要创建 GL 窗口或绘制三角形。
        target_link_libraries(EGLStream_CUDA_Interop
            ${EGL_LIBRARY}
            CUDA::cuda_driver
        )
        include(InstallSamples)
        setup_samples_install()
    else()
        message(STATUS "EGL not found - will not build sample 'EGLStream_CUDA_Interop'")
    endif()
else()
    message(STATUS "Will not build sample EGLStream_CUDA_Interop - requires Linux OS")
endif()

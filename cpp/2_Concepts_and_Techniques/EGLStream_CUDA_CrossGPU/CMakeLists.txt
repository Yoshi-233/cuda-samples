cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(EGLStream_CUDA_CrossGPU LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# Linux 上用 Unix 域 socket 传递 EGLStream 的文件描述符。构建需要 EGL，运行时还要有支持相应扩展的驱动。
find_package(EGL)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    if(${EGL_FOUND})
        # 只生成一个可执行文件。默认进程扮演消费者，helper.h 里的 launchProducer 再从当前目录启动同名程序。
        # main.cpp 选择角色，eglstrm_common.cpp 建立通道，两端的 .cpp 负责交接，kernel.cu 负责检查和改写像素。
        add_executable(EGLStream_CUDA_CrossGPU cuda_consumer.cpp cuda_producer.cpp eglstrm_common.cpp kernel.cu main.cpp)
        target_compile_options(EGLStream_CUDA_CrossGPU PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
        target_compile_features(EGLStream_CUDA_CrossGPU PRIVATE cxx_std_17 cuda_std_17)
        target_include_directories(EGLStream_CUDA_CrossGPU PUBLIC
            ${EGL_INCLUDE_DIR}
            ${CUDAToolkit_INCLUDE_DIRS}
        )
        # EGL 库提供设备与图像通道接口，CUDA Driver API 管上下文和帧交接。核函数启动还使用 CUDA Runtime。
        target_link_libraries(EGLStream_CUDA_CrossGPU
            ${EGL_LIBRARY}
            CUDA::cuda_driver
        )
        include(InstallSamples)
        setup_samples_install()
    else()
        message(STATUS "EGL not found - will not build sample 'EGLStream_CUDA_CrossGPU'")
    endif()
else()
    message(STATUS "Will not build sample EGLStream_CUDA_CrossGPU - requires Linux OS")
endif()

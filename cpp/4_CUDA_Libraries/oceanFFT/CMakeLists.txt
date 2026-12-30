cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

# oceanFFT.cpp 负责 CPU 初始化、cuFFT 调用和 OpenGL 绘制，oceanFFT_kernel.cu 提供三个可从主机调用的包装函数。
project(oceanFFT LANGUAGES CUDA CXX)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

if(WIN32)
    set(PC_GLUT_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/../../../Common")
    set(PC_GLUT_LIBRARY_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/../../../Common/lib/x64")
    # The GLEW library built on Windows on Arm system is named as glew32.lib/glew32.dll by default.
    if(EXISTS "${PC_GLUT_LIBRARY_DIRS}/glew32.lib")
        set(GLEW_LIB_NAME "glew32")
    else()
        set(GLEW_LIB_NAME "glew64")
    endif()
endif()

# -qatest 在运行时跳过窗口。构建时两个分支仍在同一可执行文件中，需要同时找到 OpenGL 和 GLUT。
find_package(OpenGL)
find_package(GLUT)

if(${OpenGL_FOUND})
    if (${GLUT_FOUND})
        add_executable(oceanFFT oceanFFT.cpp oceanFFT_kernel.cu)
        target_compile_options(oceanFFT PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
        target_compile_features(oceanFFT PRIVATE cxx_std_17 cuda_std_17)
        target_include_directories(oceanFFT PUBLIC
            ${OPENGL_INCLUDE_DIR}
            ${CUDAToolkit_INCLUDE_DIRS}
            ${GLUT_INCLUDE_DIRS}
        )
        # cuFFT 由 CUDA::cufft 提供。逆变换接收前一个 CUDA 核函数写的显存地址，结果留在 GPU 上继续处理。
        target_link_libraries(oceanFFT
            ${OPENGL_LIBRARIES}
            ${GLUT_LIBRARIES}
            CUDA::cufft
        )
        # Copy data files to the output directory
        # 构建后将 data 复制到构建目录。图形路径在运行时读两个 GLSL 源文件，测试路径则找两个参考二进制文件。
        # 只改着色器时留意实际运行目录中的副本。它们在 GL 上下文创建后由驱动编译，不参与 nvcc 编译。
        add_custom_command(TARGET oceanFFT POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/data
            ${CMAKE_CURRENT_BINARY_DIR}/data
        )
        if(WIN32)
            target_link_libraries(oceanFFT
                ${PC_GLUT_LIBRARY_DIRS}/freeglut.lib
                ${PC_GLUT_LIBRARY_DIRS}/${GLEW_LIB_NAME}.lib
            )
            add_custom_command(TARGET oceanFFT
                POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../bin/win64/$<CONFIGURATION>/freeglut.dll
                ${CMAKE_CURRENT_BINARY_DIR}/$<CONFIGURATION>
            )
            add_custom_command(TARGET oceanFFT
                POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../bin/win64/$<CONFIGURATION>/${GLEW_LIB_NAME}.dll
                ${CMAKE_CURRENT_BINARY_DIR}/$<CONFIGURATION>
            )
        endif()
        include(InstallSamples)
        setup_samples_install()
    else()
        message(STATUS "GLUT not found - will not build sample 'oceanFFT'")
    endif()
else()
    message(STATUS "OpenGL not found - will not build sample 'oceanFFT'")
endif()

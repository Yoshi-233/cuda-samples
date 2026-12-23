cmake_minimum_required(VERSION 3.20)


# 探测 CUDA 架构。若公共脚本判定此目标不适用于当前配置，就在创建项目之前返回。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(imageDenoising LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# Common 提供示例共用的命令行解析、CUDA 错误检查、查找图片及保存 PPM 等辅助函数。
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

# -file 在运行时才决定是否打开窗口。两个入口都编进同一个程序，
# 所以即便只想导出 PPM，这份构建规则仍要求找到 OpenGL 和 GLUT。
# 若配置完成却没有 imageDenoising 目标，先看文件底部两条跳过构建的提示。
find_package(OpenGL)
find_package(GLUT)

if(${OpenGL_FOUND})
    if (${GLUT_FOUND})
        # bmploader.cpp 在 CPU 端读 BMP，imageDenoisingGL.cpp 包含 main 和 GLUT 回调。
        # imageDenoising.cu 包含四份 *_kernel.cuh，核函数及其启动函数都由这一份 .cu 编译。
        add_executable(imageDenoising bmploader.cpp imageDenoising.cu imageDenoisingGL.cpp)
        target_compile_options(imageDenoising PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
        target_compile_features(imageDenoising PRIVATE cxx_std_17 cuda_std_17)
        target_include_directories(imageDenoising PUBLIC
            ${OPENGL_INCLUDE_DIR}
            ${CUDAToolkit_INCLUDE_DIRS}
            ${GLUT_INCLUDE_DIRS}
        )
        target_link_libraries(imageDenoising
            ${OPENGL_LIBRARIES}
            ${GLUT_LIBRARIES}
        )
        # Copy data files to the output directory
        # 把原图和四张参考图复制到构建目录的 data 子目录。程序查找 portrait_noise.bmp。
        # 在构建目录试 ./imageDenoising -kernel=3 -file=out_nlm2.ppm，生成的文件需另行对照。
        add_custom_command(TARGET imageDenoising POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/data
            ${CMAKE_CURRENT_BINARY_DIR}/data
        )
        if(WIN32)
            # Windows 除了链接所需的导入库，还要把运行时 DLL 复制到对应配置的程序目录。
            target_link_libraries(imageDenoising
                ${PC_GLUT_LIBRARY_DIRS}/freeglut.lib
                ${PC_GLUT_LIBRARY_DIRS}/${GLEW_LIB_NAME}.lib
            )
            add_custom_command(TARGET imageDenoising
                POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../bin/win64/$<CONFIGURATION>/freeglut.dll
                ${CMAKE_CURRENT_BINARY_DIR}/$<CONFIGURATION>
            )
            add_custom_command(TARGET imageDenoising
                POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../bin/win64/$<CONFIGURATION>/${GLEW_LIB_NAME}.dll
                ${CMAKE_CURRENT_BINARY_DIR}/$<CONFIGURATION>
            )
        endif()
        include(InstallSamples)
        setup_samples_install()
    else()
        message(STATUS "GLUT not found - will not build sample 'imageDenoising'")
    endif()
else()
    message(STATUS "OpenGL not found - will not build sample 'imageDenoising'")
endif()

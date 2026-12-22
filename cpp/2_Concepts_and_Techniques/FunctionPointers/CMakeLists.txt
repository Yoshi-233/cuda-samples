cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(FunctionPointers LANGUAGES C CXX CUDA)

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

# 运行时可以用 -file 做无窗口测试。构建时同一个程序里仍有 GLUT 回调和 OpenGL 绘制代码，
# 因此缺少任一开发包都会跳过这个目标。找不到可执行文件时，先看配置日志末尾的提示。
find_package(OpenGL)
find_package(GLUT)

if(${OpenGL_FOUND})
    if (${GLUT_FOUND})
        # 从 FunctionPointers.cpp 的 main 进入，经 FunctionPointers_kernels.h 调用 .cu 中的主机函数。
        # 设备函数、保存设备函数地址的符号和调用它们的核函数都定义在同一个 .cu 文件里。
        add_executable(FunctionPointers FunctionPointers.cpp FunctionPointers_kernels.cu)
        target_compile_options(FunctionPointers PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
        target_compile_features(FunctionPointers PRIVATE cxx_std_17 cuda_std_17)
        target_include_directories(FunctionPointers PUBLIC
            ${OPENGL_INCLUDE_DIR}
            ${CUDAToolkit_INCLUDE_DIRS}
            ${GLUT_INCLUDE_DIRS}
        )
        target_link_libraries(FunctionPointers
            ${OPENGL_LIBRARIES}
            ${GLUT_LIBRARIES}
        )
        # Copy data files to output directory
        # 把 teapot512.pgm 和 ref_orig / ref_tex / ref_shared 三张参考图复制到构建目录的 data 下。
        # 在可执行文件所在目录运行 ./FunctionPointers -mode=1 -file=ref_tex.pgm 可验证纹理路径。
        add_custom_command(TARGET FunctionPointers POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/data
            ${CMAKE_CURRENT_BINARY_DIR}/data
        )
        if(WIN32)
            target_link_libraries(FunctionPointers
                ${PC_GLUT_LIBRARY_DIRS}/freeglut.lib
                ${PC_GLUT_LIBRARY_DIRS}/${GLEW_LIB_NAME}.lib
            )
            add_custom_command(TARGET FunctionPointers
                POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../bin/win64/$<CONFIGURATION>/freeglut.dll
                ${CMAKE_CURRENT_BINARY_DIR}/$<CONFIGURATION>
            )
            add_custom_command(TARGET FunctionPointers
                POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../bin/win64/$<CONFIGURATION>/${GLEW_LIB_NAME}.dll
                ${CMAKE_CURRENT_BINARY_DIR}/$<CONFIGURATION>
            )
        endif()
        include(InstallSamples)
        setup_samples_install()
    else()
        message(STATUS "GLUT not found - will not build sample 'FunctionPointers'")
    endif()
else()
    message(STATUS "OpenGL not found - will not build sample 'FunctionPointers'")
endif()

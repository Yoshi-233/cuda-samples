cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(MC_EstimatePiP LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# main.cpp 解析参数，test.cpp 构造估计器并校验，piestimator.cu 负责采样和求和。
add_executable(MC_EstimatePiP src/main.cpp src/piestimator.cu src/test.cpp)

target_compile_options(MC_EstimatePiP PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(MC_EstimatePiP PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(MC_EstimatePiP PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/inc
    ${CUDAToolkit_INCLUDE_DIRS}
)

# curand.h 声明主机接口。创建生成器和批量填充 d_points 的实现来自 CUDA::curand，构建时要链接这个库。
target_link_libraries(MC_EstimatePiP PUBLIC
    CUDA::curand
)

include(InstallSamples)
setup_samples_install()

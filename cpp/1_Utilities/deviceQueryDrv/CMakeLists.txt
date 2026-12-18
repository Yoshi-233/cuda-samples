cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(deviceQueryDrv LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# 本例的查询与打印都在 CPU 上执行。deviceQueryDrv.cpp 由 C++ 编译器处理，没有核函数或 fatbin。
add_executable(deviceQueryDrv deviceQueryDrv.cpp)

target_compile_options(deviceQueryDrv PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(deviceQueryDrv PRIVATE cxx_std_17 cuda_std_17)

target_include_directories(deviceQueryDrv PRIVATE
    ${CUDAToolkit_INCLUDE_DIRS}
)

# deviceQuery 链接 CUDA::cudart，本例直接链接 CUDA::cuda_driver，调用 cuda.h 声明的 cu 系列接口。
# 在 Linux 上从仓库根目录运行 readelf -d build/deviceQueryDrv/deviceQueryDrv，
# 本次生成的 ELF 在 NEEDED 中有 libcuda.so.1，可据此核对源码中写死的静态链接提示。
target_link_libraries(deviceQueryDrv PUBLIC
    CUDA::cuda_driver
)

include(InstallSamples)
setup_samples_install()

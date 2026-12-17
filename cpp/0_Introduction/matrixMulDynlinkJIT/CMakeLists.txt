cmake_minimum_required(VERSION 3.20)


include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

# 阅读这个目标时要区分项目启用的语言和实际参与构建的文件。下面的列表里没有待编译的 .cu。
project(matrixMulDynlinkJIT LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(../../../Common)

# matrixMulDynlinkJIT.cpp 负责主流程，cuda_drvapi_dynlink.c 装载驱动，matrixMul_gold.cpp 在 CPU 上做对照。
# 两个 *_ptxdump.c 给出内嵌的 PTX 字节数组，都会进主机目标。initCUDA 按主机指针位宽选择其中一份。
# 这里没有让 CMake 运行 extras/ptx2c.py。仅编辑 extras/*.ptx 不会改变可执行文件中原有的 PTX。
add_executable(matrixMulDynlinkJIT cuda_drvapi_dynlink.c matrixMulDynlinkJIT.cpp matrixMul_gold.cpp matrixMul_kernel_32_ptxdump.c matrixMul_kernel_64_ptxdump.c)

target_compile_options(matrixMulDynlinkJIT PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(matrixMulDynlinkJIT PRIVATE cxx_std_17 cuda_std_17)

set_target_properties(matrixMulDynlinkJIT PROPERTIES
    POSITION_INDEPENDENT_CODE OFF
)

# Only add -no-pie for GCC or Clang
if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -no-pie")
endif()

# 本目标声明了对两个 CUDA 库的链接依赖。源码中实际如何得到 cu* 函数地址，要看 cuda_drvapi_dynlink.c。
# 链接器还可能省去未用到的动态依赖。可在 Linux 上用 readelf -d 查看最终可执行文件的 NEEDED 项。
target_link_libraries(matrixMulDynlinkJIT PUBLIC
    CUDA::cudart
    CUDA::cuda_driver
)

if(${CMAKE_SYSTEM_NAME} STREQUAL "Linux")
    # Linux 这条路径用 dlopen 和 dlsym 打开 libcuda.so.1 并取得主机函数指针。GPU 代码由驱动加载。
    target_link_libraries(matrixMulDynlinkJIT PUBLIC dl)
endif()

include(InstallSamples)
setup_samples_install()

cmake_minimum_required(VERSION 3.20)


# 先通过仓库公共脚本选择要编译的 GPU 架构。若当前配置要求跳过示例，下面会在创建目标之前返回。
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(interval LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

# 仓库的 Common 目录提供设备选择、命令行参数等辅助接口。
include_directories(../../../Common)

# 这里只需编译 interval.cu。它包含主机入口、CPU 参考头文件及 CUDA 头文件。
# 设备求解器、区间运算和定向舍入都用模板或内联函数写在头文件中，随这个翻译单元编译。
add_executable(interval interval.cu)

target_compile_options(interval PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(interval PRIVATE cxx_std_17 cuda_std_17)

# 把当前示例目录加入头文件搜索路径。cpu_interval.h 的 <boost/numeric/interval.hpp>
# 可从随例附带的 boost 子目录取得。CPU 对照计算与三种 GPU 算法最终在同一程序内运行。
target_include_directories(interval PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

include(InstallSamples)
setup_samples_install()

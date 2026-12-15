# CUDA C++ 示例学习指南

**[继续上次的学习](progress.md)** · [知识笔记](knowledge.md) · [问题与自测](questions.md) · [全部示例](#按目录查找)

这份索引覆盖本仓库 `cpp/` 下的 11 个分类、178 个示例目录。NVIDIA 把《CUDA Programming Guide》第 1～3 部分作为学习主线，第 4～5 部分供按专题查阅。Samples 的目录编号表示主题；下面的四步是为单卡 CUDA C++ 入门安排的实践顺序。[官方手册及阅读说明](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html)

## 建议学习顺序

| 顺序 | 手册 | 打开源码 | 先看哪里 | 学完试一次 |
| --- | --- | --- | --- | --- |
| 1 · 让线程各算一个元素 | [§1.2](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)、[§2.1](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html) | [vectorAdd](../cpp/0_Introduction/vectorAdd/vectorAdd.cu) | 从 `main` 的 `<<<blocks, threads>>>` 跳到 `vecAdd`，把线程坐标对应到数组下标；再找 CPU 读取结果前的同步。 | 设 1000 个元素、每块 128 个线程。先算最后一块有多少线程会跳过读写，再动手改。 |
| 2 · 让一个块共同完成计算 | [§2.3](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) | [matrixMul](../cpp/0_Introduction/matrixMul/matrixMul.cu) | 从 `MatrixMulCUDA` 的两个共享数组开始，画出每个线程负责加载的元素，以及它最后写出的 C 元素。 | 标出循环里的两次 `__syncthreads()`，分别解释哪次是在等数据装完，哪次是在等大家用完。 |
| 3 · 把很多结果合成一个 | [§2.3](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) | [reduction](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu) | 先跟 `reduce0` 里相邻元素怎样配对，再对照 `reduce2` 的寻址方式。 | 手画 8 个数如何经过 3 轮加法得到一个和，再找出多个块的局部和存在哪里。 |
| 4 · 让传输与计算有机会重叠 | [§2.5](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html) | [simpleStreams](../cpp/0_Introduction/simpleStreams/simpleStreams.cu) | 对同一批数据，比较单流处理与分块多流处理，找到每次拷入、核函数、拷出使用的流。 | 画出两个流的时间线，说明哪些操作必须先后执行、哪些可能重叠，再比较实际耗时。 |

四步之后按目标选。要优化自己写的核函数，读 [transpose](../cpp/6_Performance/transpose/transpose.cu)，对比相邻线程的访存地址与有效带宽。要把多次 GPU 操作封装起来，读 [simpleCudaGraphs](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu)。要处理相机图像，先读 [SobelFilter](../cpp/5_Domain_Specific/SobelFilter/SobelFilter_kernels.cu) 的像素邻域，再读 [NV12toBGRandResize](../cpp/5_Domain_Specific/NV12toBGRandResize/resize_convert_main.cpp) 的颜色转换和缩放顺序。多 GPU、Tegra、编译器和 CUDA Safe 可以等项目需要时再进入。[CUDA C++ 性能优化指南](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)

## 在本机运行这四个例子

以下命令在仓库根目录执行。本机是 NVIDIA T400，计算能力 7.5，使用 CUDA 13.2 的 `nvcc`。在其他机器上，把架构和编译器路径换成本机环境的值。

```bash
for sample in cpp/0_Introduction/{vectorAdd,matrixMul,simpleStreams} cpp/2_Concepts_and_Techniques/reduction; do
    out="build/${sample##*/}"
    cmake -S "$sample" -B "$out" -DCMAKE_CUDA_ARCHITECTURES=75 \
        -DCMAKE_CUDA_COMPILER="$HOME/.local/opt/cuda-13.2/bin/nvcc" &&
        cmake --build "$out" -j2 || break
done
```

| 示例 | 从仓库根目录运行 | T400 上观察到的结果 |
| --- | --- | --- |
| 向量加法 | `./build/vectorAdd/vectorAdd 1000` | CPU 与 GPU 结果一致。 |
| 矩阵乘法 | `./build/matrixMul/matrixMul -wA=64 -hA=64 -wB=64 -hB=64` | 两个 64×64 矩阵相乘，输出 `Result = PASS`。 |
| 并行归约 | `./build/reduction/reduction -n=65536 -kernel=0` | 65,536 个整数的 CPU 和 GPU 求和结果一致。 |
| 多流 | `./build/simpleStreams/simpleStreams` | 一次运行测得单流 12.555 ms、多流 9.589 ms。耗时随设备负载变化。 |

## 按目录查找

点击分类跳到示例表，点击表中的文件可直接读核心实现。数量按带独立 CMake 配置的最内层示例目录统计。部分目录含多个可执行程序。多卡、图形 API、Tegra 和 CUDA Safe 示例各有平台条件；这份仓库里的 9 个 CUDA Tile 示例均在其 CMake 配置中排除了 T400 的 `sm_75`。[Tile 示例构建配置](../cpp/9_CUDA_Tile/helloTile/CMakeLists.txt)

| 分类 | 示例数 | 主要内容 |
| --- | ---: | --- |
| [0_Introduction](#0_introduction) | 37 | **入门与 Runtime API**。从线程坐标、内存到核函数启动，再按需看纹理、多 GPU 和 Driver API。 |
| [1_Utilities](#1_utilities) | 3 | **设备查询**。查 GPU 的计算能力、执行资源及多卡之间的连接。 |
| [2_Concepts_and_Techniques](#2_concepts_and_techniques) | 31 | **并行算法与编程技巧**。把求和、前缀和、排序、卷积等任务拆成许多可以合作的线程。 |
| [3_CUDA_Features](#3_cuda_features) | 28 | **CUDA 高级特性**。用 CUDA Graph、Tensor Core、协作组、虚拟内存或动态并行解决特定问题。 |
| [4_CUDA_Libraries](#4_cuda_libraries) | 13 | **调用 CUDA 库**。用 CUB、Thrust、cuFFT 等现成库组合出算法。 |
| [5_Domain_Specific](#5_domain_specific) | 32 | **应用实例**。看图像、视频、数值模拟、金融计算和图形互操作怎样使用 CUDA。 |
| [6_Performance](#6_performance) | 5 | **性能实验**。用同一计算比较不同内存布局、传输策略和启动方式。 |
| [7_libNVVM](#7_libnvvm) | 7 | **GPU 编译工具链**。从 NVVM IR 生成 PTX，并追踪设备代码的链接和加载。 |
| [8_Platform_Specific](#8_platform_specific) | 12 | **Tegra 平台**。学习 Jetson/DRIVE 等环境下的 EGL、NvSci、NvMedia 和 DLA 互操作。 |
| [9_CUDA_Tile](#9_cuda_tile) | 9 | **CUDA Tile C++**。以整块数组为单位编写向量、矩阵或神经网络算子。 |
| [10_Safety](#10_safety) | 1 | **CUDA Safe**。学习专用环境下跨进程共享 GPU 调度资源。 |

## 0_Introduction

| 示例目录 | 这个例子教什么 | 先读文件 |
| --- | --- | --- |
| [vectorAdd](../cpp/0_Introduction/vectorAdd) | 一维线程下标决定每个线程加哪两个数。比较统一内存中的 GPU 结果与 CPU 参考值。 | [vectorAdd.cu](../cpp/0_Introduction/vectorAdd/vectorAdd.cu) |
| [simplePrintf](../cpp/0_Introduction/simplePrintf) | 在核函数中打印块号和线程号，观察二维网格、三维线程块的坐标。 | [simplePrintf.cu](../cpp/0_Introduction/simplePrintf/simplePrintf.cu) |
| [simpleAssert](../cpp/0_Introduction/simpleAssert) | 故意触发设备端断言，观察主机在哪个同步调用收到 cudaErrorAssert。 | [simpleAssert.cu](../cpp/0_Introduction/simpleAssert/simpleAssert.cu) |
| [matrixMul](../cpp/0_Introduction/matrixMul) | 多个线程把 A、B 的子矩阵搬进共享内存，分块相乘并累加。找出每轮两次块内同步的作用。 | [matrixMul.cu](../cpp/0_Introduction/matrixMul/matrixMul.cu) |
| [simpleStreams](../cpp/0_Introduction/simpleStreams) | 把同一批数组分段，用多个流提交拷入、计算、拷出，通过事件比较单流与多流耗时。 | [simpleStreams.cu](../cpp/0_Introduction/simpleStreams/simpleStreams.cu) |
| [asyncAPI](../cpp/0_Introduction/asyncAPI) | 往流里插入事件，CPU 边做自己的工作边查询 GPU 是否完成，也可用事件计时。 | [asyncAPI.cu](../cpp/0_Introduction/asyncAPI/asyncAPI.cu) |
| [simpleMultiCopy](../cpp/0_Introduction/simpleMultiCopy) | 安排多个流中的双向拷贝和核函数，观察复制引擎与计算如何重叠。 | [simpleMultiCopy.cu](../cpp/0_Introduction/simpleMultiCopy/simpleMultiCopy.cu) |
| [simpleCallback](../cpp/0_Introduction/simpleCallback) | 用 cudaLaunchHostFunc 把 CPU 收尾工作排在同一流的 GPU 工作之后。 | [simpleCallback.cu](../cpp/0_Introduction/simpleCallback/simpleCallback.cu) |
| [simpleZeroCopy](../cpp/0_Introduction/simpleZeroCopy) | 将锁页主机内存映射给 GPU，让核函数直接读写主机缓冲区。 | [simpleZeroCopy.cu](../cpp/0_Introduction/simpleZeroCopy/simpleZeroCopy.cu) |
| [UnifiedMemoryStreams](../cpp/0_Introduction/UnifiedMemoryStreams) | 在单 GPU 上配合 OpenMP、CUDA 流和统一内存，为多个主机任务安排计算。 | [UnifiedMemoryStreams.cu](../cpp/0_Introduction/UnifiedMemoryStreams/UnifiedMemoryStreams.cu) |
| [simpleAtomicIntrinsics](../cpp/0_Introduction/simpleAtomicIntrinsics) | 让大量线程争用同一计数器，对比普通读写、原子加和比较交换的结果。 | [simpleAtomicIntrinsics.cu](../cpp/0_Introduction/simpleAtomicIntrinsics/simpleAtomicIntrinsics.cu) |
| [systemWideAtomics](../cpp/0_Introduction/systemWideAtomics) | CPU 与 GPU 共同更新共享数据，观察系统作用域原子操作如何协调两端。 | [systemWideAtomics.cu](../cpp/0_Introduction/systemWideAtomics/systemWideAtomics.cu) |
| [simpleCooperativeGroups](../cpp/0_Introduction/simpleCooperativeGroups) | 把线程块划成小组，由组内线程协作归约，并在组内同步。 | [simpleCooperativeGroups.cu](../cpp/0_Introduction/simpleCooperativeGroups/simpleCooperativeGroups.cu) |
| [simpleVoteIntrinsics](../cpp/0_Introduction/simpleVoteIntrinsics) | 用 `__any_sync` 和 `__all_sync` 在 warp 内投票。[数值推导与四个应用场景](simpleVoteIntrinsics.md) | [main 和校验](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L274) · [三个核函数](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh#L60) |
| [simpleAWBarrier](../cpp/0_Introduction/simpleAWBarrier) | 把屏障同步拆成到达和等待两个阶段，观察线程何时可以继续计算。 | [simpleAWBarrier.cu](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu) |
| [simpleAttributes](../cpp/0_Introduction/simpleAttributes) | 在流上设置 L2 访问策略窗口，区分 `hitRatio` 和缓存命中率。[图像查表等应用](knowledge.md#哪些数据值得优先保留) | [runTest 设置窗口](../cpp/0_Introduction/simpleAttributes/simpleAttributes.cu#L165) · [核函数计算下标](../cpp/0_Introduction/simpleAttributes/simpleAttributes.cu#L82) |
| [clock](../cpp/0_Introduction/clock) | 用 CUB 在块内求最小值，再用 `clock()` 计算[每块平均经过的周期数](knowledge.md#块内归约和时钟计数)。 | [初始化和启动](../cpp/0_Introduction/clock/clock.cu#L179) · [timedReduction](../cpp/0_Introduction/clock/clock.cu#L63) · [配对计时读数](../cpp/0_Introduction/clock/clock.cu#L205) |
| [fp16ScalarProduct](../cpp/0_Introduction/fp16ScalarProduct) | 用 `half2` 分两路累加点积，通过[共享内存](knowledge.md#静态和动态共享内存)归约。看 [FP16 的加速条件和精度取舍](knowledge.md#fp16-什么时候能加速)。 | [main](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L271) · [两路乘加](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L182) · [七轮归约](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L54) |
| [simpleTexture](../cpp/0_Introduction/simpleTexture) | 通过纹理对象读取二维图像，观察采样坐标和过滤方式对结果的影响。 | [simpleTexture.cu](../cpp/0_Introduction/simpleTexture/simpleTexture.cu) |
| [simpleLayeredTexture](../cpp/0_Introduction/simpleLayeredTexture) | 在同一个分层纹理中按层选择二维图像并采样。 | [simpleLayeredTexture.cu](../cpp/0_Introduction/simpleLayeredTexture/simpleLayeredTexture.cu) |
| [simpleCubemapTexture](../cpp/0_Introduction/simpleCubemapTexture) | 用三维方向向量从立方体贴图选择面和采样位置。 | [simpleCubemapTexture.cu](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.cu) |
| [simplePitchLinearTexture](../cpp/0_Introduction/simplePitchLinearTexture) | 把带行间距的二维线性内存绑定到纹理，区分图像宽度与每行占用的字节数。 | [simplePitchLinearTexture.cu](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu) |
| [simpleSurfaceWrite](../cpp/0_Introduction/simpleSurfaceWrite) | 通过二维 surface 写入 CUDA 数组，再读取结果验证。 | [simpleSurfaceWrite.cu](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu) |
| [simpleTexture3D](../cpp/0_Introduction/simpleTexture3D) | 用三维坐标采样体纹理，显示体数据的切片。 | [simpleTexture3D_kernel.cu](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D_kernel.cu) |
| [simpleCUDA2GL](../cpp/0_Introduction/simpleCUDA2GL) | 把 CUDA 生成的图像交给 OpenGL 显示，比较两端交换图像的路径。 | [simpleCUDA2GL.cu](../cpp/0_Introduction/simpleCUDA2GL/simpleCUDA2GL.cu) |
| [simpleDrvRuntime](../cpp/0_Introduction/simpleDrvRuntime) | 用向量加法说明 Runtime API 和 Driver API 如何在同一程序中配合加载和启动核函数。 | [simpleDrvRuntime.cpp](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp) |
| [vectorAddDrv](../cpp/0_Introduction/vectorAddDrv) | 用 Driver API 完成模块加载、函数查找和核函数启动，与 vectorAdd 的启动语法对照。 | [vectorAddDrv.cpp](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp) |
| [vectorAddMMAP](../cpp/0_Introduction/vectorAddMMAP) | 用虚拟内存映射把物理分配组成连续地址空间，再交给向量加法使用。 | [multidevicealloc_memmap.cpp](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp) |
| [vectorAdd_nvrtc](../cpp/0_Introduction/vectorAdd_nvrtc) | 用 NVRTC 在运行时编译向量加法核函数，再由 Driver API 加载执行。 | [vectorAdd.cpp](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp) |
| [matrixMulDrv](../cpp/0_Introduction/matrixMulDrv) | 用 Driver API 组织分块矩阵乘法的参数、模块和启动配置。 | [matrixMulDrv.cpp](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp) |
| [matrixMulDynlinkJIT](../cpp/0_Introduction/matrixMulDynlinkJIT) | 动态加载驱动 API，将 PTX 即时编译后执行矩阵乘法。 | [matrixMulDynlinkJIT.cpp](../cpp/0_Introduction/matrixMulDynlinkJIT/matrixMulDynlinkJIT.cpp) |
| [simpleTextureDrv](../cpp/0_Introduction/simpleTextureDrv) | 用 Driver API 创建纹理资源、配置采样并启动图像核函数。 | [simpleTextureDrv.cpp](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp) |
| [simpleMultiGPU](../cpp/0_Introduction/simpleMultiGPU) | 将向量分给多块 GPU，各自求局部和，最后由 CPU 合并。 | [simpleMultiGPU.cu](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.cu) |
| [simpleP2P](../cpp/0_Introduction/simpleP2P) | 查看两块 GPU 能否互访，尝试跨卡拷贝和直接访问另一块卡的显存。 | [simpleP2P.cu](../cpp/0_Introduction/simpleP2P/simpleP2P.cu) |
| [simpleIPC](../cpp/0_Introduction/simpleIPC) | 进程间传递 CUDA 内存和事件句柄，访问另一进程创建的缓冲区。 | [simpleIPC.cu](../cpp/0_Introduction/simpleIPC/simpleIPC.cu) |
| [cudaOpenMP](../cpp/0_Introduction/cudaOpenMP) | 用 OpenMP 启动多个主机线程，分别选择 GPU 并分配工作。 | [cudaOpenMP.cu](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu) |
| [simpleMPI](../cpp/0_Introduction/simpleMPI) | 用 MPI 在进程间通信，各进程调用 CUDA 完成本地计算。 | [simpleMPI.cpp](../cpp/0_Introduction/simpleMPI/simpleMPI.cpp) |

## 1_Utilities

| 示例目录 | 这个例子教什么 | 先读文件 |
| --- | --- | --- |
| [deviceQuery](../cpp/1_Utilities/deviceQuery) | 通过 Runtime API 枚举设备，读取计算能力、SM 数、warp 大小和线程块限制。 | [deviceQuery.cpp](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp) |
| [deviceQueryDrv](../cpp/1_Utilities/deviceQueryDrv) | 通过 Driver API 查询设备属性，对照 Runtime API 的查询方式。 | [deviceQueryDrv.cpp](../cpp/1_Utilities/deviceQueryDrv/deviceQueryDrv.cpp) |
| [topologyQuery](../cpp/1_Utilities/topologyQuery) | 逐对查询多块 GPU 之间的连接和 P2P 访问属性。 | [topologyQuery.cu](../cpp/1_Utilities/topologyQuery/topologyQuery.cu) |

## 2_Concepts_and_Techniques

| 示例目录 | 这个例子教什么 | 先读文件 |
| --- | --- | --- |
| [reduction](../cpp/2_Concepts_and_Techniques/reduction) | 把一组数并行求和。按版本读核函数，跟踪块内归约、共享内存和 warp shuffle 如何逐步减少开销。 | [reduction_kernel.cu](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu) |
| [scan](../cpp/2_Concepts_and_Techniques/scan) | 实现排他前缀和，让每个输出等于它之前所有输入的和。 | [scan.cu](../cpp/2_Concepts_and_Techniques/scan/scan.cu) |
| [shfl_scan](../cpp/2_Concepts_and_Techniques/shfl_scan) | 用 warp shuffle 在寄存器间交换部分和，再组合成块级前缀和。 | [shfl_scan.cu](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu) |
| [histogram](../cpp/2_Concepts_and_Techniques/histogram) | 先做局部直方图，再合并分桶计数。对照 64 桶和 256 桶的实现。 | [histogram256.cu](../cpp/2_Concepts_and_Techniques/histogram/histogram256.cu) |
| [scalarProd](../cpp/2_Concepts_and_Techniques/scalarProd) | 对多对向量分别做逐元素乘法，再并行求和得到各自的点积。 | [scalarProd_kernel.cuh](../cpp/2_Concepts_and_Techniques/scalarProd/scalarProd_kernel.cuh) |
| [reductionMultiBlockCG](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG) | 用协作启动与跨块同步，把多个线程块的局部和合成最终结果。 | [reductionMultiBlockCG.cu](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu) |
| [threadFenceReduction](../cpp/2_Concepts_and_Techniques/threadFenceReduction) | 用内存栅栏发布局部和，再用原子计数确定哪个块负责最终归约。 | [threadFenceReduction_kernel.cuh](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh) |
| [radixSortThrust](../cpp/2_Concepts_and_Techniques/radixSortThrust) | 使用 Thrust 对键或键值对做基数排序，跟踪排序后值与键的对应关系。 | [radixSortThrust.cu](../cpp/2_Concepts_and_Techniques/radixSortThrust/radixSortThrust.cu) |
| [sortingNetworks](../cpp/2_Concepts_and_Techniques/sortingNetworks) | 对比双调排序与奇偶归并排序，理解多轮并行比较交换怎样得到有序序列。 | [bitonicSort.cu](../cpp/2_Concepts_and_Techniques/sortingNetworks/bitonicSort.cu) |
| [streamOrderedAllocation](../cpp/2_Concepts_and_Techniques/streamOrderedAllocation) | 把分配和释放排进 CUDA 流，用 cudaMallocAsync 和内存池复用显存。 | [streamOrderedAllocation.cu](../cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu) |
| [streamOrderedAllocationIPC](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC) | 在进程间导出和导入内存池及其分配，协调共享缓冲区的生命周期。 | [streamOrderedAllocationIPC.cu](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu) |
| [streamOrderedAllocationP2P](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P) | 配置内存池的访问权限，让另一块 GPU 读写流有序分配的内存。 | [streamOrderedAllocationP2P.cu](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/streamOrderedAllocationP2P.cu) |
| [threadMigration](../cpp/2_Concepts_and_Techniques/threadMigration) | 在不同 CPU 线程间切换 CUDA 上下文，观察上下文与主机线程的关系。 | [threadMigration.cpp](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.cpp) |
| [inlinePTX](../cpp/2_Concepts_and_Techniques/inlinePTX) | 在 CUDA C++ 核函数中内联 PTX，直接读取线程的 warp 内编号。 | [inlinePTX.cu](../cpp/2_Concepts_and_Techniques/inlinePTX/inlinePTX.cu) |
| [FunctionPointers](../cpp/2_Concepts_and_Techniques/FunctionPointers) | 用设备函数指针在图像滤波过程中选择不同运算，示例包含 Sobel 边缘检测。 | [FunctionPointers_kernels.cu](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.cu) |
| [boxFilter](../cpp/2_Concepts_and_Techniques/boxFilter) | 用滑动窗口做方框滤波，沿行和列累加邻域像素。 | [boxFilter_kernel.cu](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu) |
| [convolutionSeparable](../cpp/2_Concepts_and_Techniques/convolutionSeparable) | 把二维高斯卷积拆成行卷积和列卷积，用共享内存复用邻域数据。 | [convolutionSeparable.cu](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu) |
| [convolutionTexture](../cpp/2_Concepts_and_Techniques/convolutionTexture) | 为可分离卷积改用纹理采样，与 convolutionSeparable 的访存方式对照。 | [convolutionTexture.cu](../cpp/2_Concepts_and_Techniques/convolutionTexture/convolutionTexture.cu) |
| [dct8x8](../cpp/2_Concepts_and_Techniques/dct8x8) | 按 8×8 像素块做离散余弦变换，对照不同核函数处理同一图像的方式。 | [dct8x8.cu](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.cu) |
| [eigenvalues](../cpp/2_Concepts_and_Techniques/eigenvalues) | 用并行二分法求对称三对角矩阵的特征值。 | [bisect_small.cu](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_small.cu) |
| [imageDenoising](../cpp/2_Concepts_and_Techniques/imageDenoising) | 比较基于近邻和非局部均值的图像去噪，观察像素相似度如何决定加权结果。 | [imageDenoising_nlm_kernel.cuh](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm_kernel.cuh) |
| [interval](../cpp/2_Concepts_and_Techniques/interval) | 在 GPU 上做区间运算和求根，用上下界表示结果的不确定范围。 | [interval.cu](../cpp/2_Concepts_and_Techniques/interval/interval.cu) |
| [particles](../cpp/2_Concepts_and_Techniques/particles) | 用空间网格给粒子分区，在邻近网格内寻找碰撞对象。 | [particles_kernel_impl.cuh](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh) |
| [segmentationTreeThrust](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust) | 用 Thrust 和 Borůvka 最小生成树算法，从相邻像素构造分割层次。 | [segmentationTree.cu](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu) |
| [MC_EstimatePiInlineP](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP) | 在核函数内生成伪随机点，按落入圆内的比例估算 π。 | [src/piestimator.cu](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/piestimator.cu) |
| [MC_EstimatePiInlineQ](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineQ) | 在核函数内生成准随机点，观察低差异序列如何用于估算 π。 | [src/piestimator.cu](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineQ/src/piestimator.cu) |
| [MC_EstimatePiP](../cpp/2_Concepts_and_Techniques/MC_EstimatePiP) | 批量生成伪随机数后再估算 π，对照 InlineP 的生成位置。 | [src/piestimator.cu](../cpp/2_Concepts_and_Techniques/MC_EstimatePiP/src/piestimator.cu) |
| [MC_EstimatePiQ](../cpp/2_Concepts_and_Techniques/MC_EstimatePiQ) | 批量生成准随机数后再估算 π，对照 InlineQ 的生成位置。 | [src/piestimator.cu](../cpp/2_Concepts_and_Techniques/MC_EstimatePiQ/src/piestimator.cu) |
| [MC_SingleAsianOptionP](../cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP) | 用 cuRAND 模拟资产价格路径，按路径平均价格计算亚式期权收益。 | [src/pricingengine.cu](../cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP/src/pricingengine.cu) |
| [EGLStream_CUDA_Interop](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop) | 用 EGLStream 在生产者和消费者之间传递帧，追踪 CUDA 如何取得和释放每帧。 | [cuda_consumer.cpp](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_consumer.cpp) |
| [EGLStream_CUDA_CrossGPU](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU) | 在不同进程间传递 EGLStream，支持让生产者和消费者分别使用不同 GPU。 | [main.cpp](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/main.cpp) |

## 3_CUDA_Features

| 示例目录 | 这个例子教什么 | 先读文件 |
| --- | --- | --- |
| [simpleCudaGraphs](../cpp/3_CUDA_Features/simpleCudaGraphs) | 把一串操作录成图并重复提交。与同目录的 simpleCudaGraphs_explicit.cu 对照，比较捕获流和手工建图。 | [simpleCudaGraphs_capture.cu](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu) |
| [graphConditionalNodes](../cpp/3_CUDA_Features/graphConditionalNodes) | 把条件判断和循环放进 CUDA Graph，让图根据设备端条件选择后续工作。 | [graphConditionalNodes.cu](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu) |
| [graphMemoryNodes](../cpp/3_CUDA_Features/graphMemoryNodes) | 在图中安排显存分配和释放，比较显式建图与流捕获的写法。 | [graphMemoryNodes.cu](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu) |
| [graphMemoryFootprint](../cpp/3_CUDA_Features/graphMemoryFootprint) | 查看图内存节点何时复用虚拟地址和物理内存，以及如何观察占用量。 | [graphMemoryFootprint.cu](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu) |
| [jacobiCudaGraphs](../cpp/3_CUDA_Features/jacobiCudaGraphs) | 用 Jacobi 迭代求解线性方程，逐轮更新已实例化图的核函数参数。 | [jacobi.cu](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu) |
| [StreamPriorities](../cpp/3_CUDA_Features/StreamPriorities) | 给流设置不同优先级，观察不同队列中待执行计算的调度。 | [StreamPriorities.cu](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.cu) |
| [binaryPartitionCG](../cpp/3_CUDA_Features/binaryPartitionCG) | 按一个真假条件把参与线程分成两个子组，在各组内分别归约。 | [binaryPartitionCG.cu](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.cu) |
| [warpAggregatedAtomicsCG](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG) | 让同一 warp 的线程先合并更新，再由代表线程做原子加，以减少计数器竞争。 | [warpAggregatedAtomicsCG.cu](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu) |
| [globalToShmemAsyncCopy](../cpp/3_CUDA_Features/globalToShmemAsyncCopy) | 在分块矩阵乘法中把全局内存的数据异步搬到共享内存，并在使用前等待。 | [globalToShmemAsyncCopy.cu](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu) |
| [cudaTensorCoreGemm](../cpp/3_CUDA_Features/cudaTensorCoreGemm) | 用 WMMA 把矩阵块装入寄存器，执行半精度输入、单精度累加的矩阵乘加。 | [cudaTensorCoreGemm.cu](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu) |
| [bf16TensorCoreGemm](../cpp/3_CUDA_Features/bf16TensorCoreGemm) | 用 BF16 输入做 Tensor Core 矩阵乘加，结合流水线搬运矩阵块。 | [bf16TensorCoreGemm.cu](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu) |
| [dmmaTensorCoreGemm](../cpp/3_CUDA_Features/dmmaTensorCoreGemm) | 用双精度 Tensor Core 指令做矩阵乘加，观察每个 warp 处理的分块形状。 | [dmmaTensorCoreGemm.cu](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu) |
| [immaTensorCoreGemm](../cpp/3_CUDA_Features/immaTensorCoreGemm) | 使用整数矩阵块做 Tensor Core 矩阵乘加，区分输入与累加类型。 | [immaTensorCoreGemm.cu](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu) |
| [tf32TensorCoreGemm](../cpp/3_CUDA_Features/tf32TensorCoreGemm) | 用 TF32 格式参与 Tensor Core 乘法，以单精度累加结果。 | [tf32TensorCoreGemm.cu](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu) |
| [newdelete](../cpp/3_CUDA_Features/newdelete) | 在设备端通过 C++ new 和 delete 创建、销毁对象，并调用虚函数。 | [newdelete.cu](../cpp/3_CUDA_Features/newdelete/newdelete.cu) |
| [ptxjit](../cpp/3_CUDA_Features/ptxjit) | 在运行时用驱动链接器把 PTX 编译、链接为可执行模块。 | [ptxjit.cpp](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp) |
| [bindlessTexture](../cpp/3_CUDA_Features/bindlessTexture) | 用纹理对象、surface 对象和多级纹理管理可动态选择的图像资源。 | [bindlessTexture.cpp](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp) |
| [cudaCompressibleMemory](../cpp/3_CUDA_Features/cudaCompressibleMemory) | 通过虚拟内存管理接口申请可压缩内存，用 SAXPY 访问这类缓冲区。 | [compMalloc.cpp](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp) |
| [dmabufInterop](../cpp/3_CUDA_Features/dmabufInterop) | 将锁页主机内存导出为 Linux dma-buf 文件描述符，再导入为 CUDA 可访问的缓冲区。 | [dmabufInterop.cu](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu) |
| [memMapIPCDrv](../cpp/3_CUDA_Features/memMapIPCDrv) | 把物理分配句柄交给另一个进程，在各自的虚拟地址空间建立映射。 | [memMapIpc.cpp](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp) |
| [localityDomains](../cpp/3_CUDA_Features/localityDomains) | 通过 Runtime API 划分 SM、建立 green context，并从对应局部内存池分配数据。 | [localityDomains.cu](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu) |
| [localityDomainsDrv](../cpp/3_CUDA_Features/localityDomainsDrv) | 通过 Driver API 在局部域中划分计算资源、创建和映射物理内存。 | [localityDomainsDrv.cpp](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp) |
| [cftUnicastPut](../cpp/3_CUDA_Features/cftUnicastPut) | 用 Compute Fabric Transport 建立逻辑端点，让 GPU 代码向对端显存写入数据。 | [cft_unicast_put.cu](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu) |
| [cdpSimplePrint](../cpp/3_CUDA_Features/cdpSimplePrint) | 从父核函数启动子核函数，用打印输出观察动态并行的启动层次。 | [cdpSimplePrint.cu](../cpp/3_CUDA_Features/cdpSimplePrint/cdpSimplePrint.cu) |
| [cdpSimpleQuicksort](../cpp/3_CUDA_Features/cdpSimpleQuicksort) | 在 GPU 上递归启动子核函数，对快排分区分别排序。 | [cdpSimpleQuicksort.cu](../cpp/3_CUDA_Features/cdpSimpleQuicksort/cdpSimpleQuicksort.cu) |
| [cdpAdvancedQuicksort](../cpp/3_CUDA_Features/cdpAdvancedQuicksort) | 观察较完整的动态并行快排如何处理分区、启动子任务及收尾。 | [cdpAdvancedQuicksort.cu](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu) |
| [cdpBezierTessellation](../cpp/3_CUDA_Features/cdpBezierTessellation) | 根据曲线需要的细分程度，由 GPU 动态启动子任务生成贝塞尔曲线顶点。 | [BezierLineCDP.cu](../cpp/3_CUDA_Features/cdpBezierTessellation/BezierLineCDP.cu) |
| [cdpQuadtree](../cpp/3_CUDA_Features/cdpQuadtree) | 在 GPU 上递归划分二维点集，按象限生成四叉树子节点。 | [cdpQuadtree.cu](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu) |

## 4_CUDA_Libraries

| 示例目录 | 这个例子教什么 | 先读文件 |
| --- | --- | --- |
| [cubDeviceFind](../cpp/4_CUDA_Libraries/cubDeviceFind) | 使用 CUB 查找首个满足条件的元素，以及有序数组中值的上下界。 | [cubDeviceFind.cu](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.cu) |
| [cubDeviceSegmentedScan](../cpp/4_CUDA_Libraries/cubDeviceSegmentedScan) | 一次提交多个独立区段的前缀运算，比较排他求和与包含当前元素的前缀最大值。 | [cubDeviceSegmentedScan.cu](../cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/cubDeviceSegmentedScan.cu) |
| [cubDeviceTransform](../cpp/4_CUDA_Libraries/cubDeviceTransform) | 用一个自定义运算把多组输入转换成一组或多组输出。 | [cubDeviceTransform.cu](../cpp/4_CUDA_Libraries/cubDeviceTransform/cubDeviceTransform.cu) |
| [libcuxxMdspan](../cpp/4_CUDA_Libraries/libcuxxMdspan) | 把 DLPack 张量描述转换为多维视图，再用 mdspan 访问共享内存中的数据块。 | [libcuxxMdspan.cu](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu) |
| [libcuxxRandom](../cpp/4_CUDA_Libraries/libcuxxRandom) | 在 GPU 上组合随机数引擎与概率分布，生成不同分布的样本。 | [libcuxxRandom.cu](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.cu) |
| [conjugateGradientCudaGraphs](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs) | 把 cuBLAS 和 cuSPARSE 的共轭梯度迭代操作捕获为图，再重复提交。 | [conjugateGradientCudaGraphs.cu](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu) |
| [conjugateGradientMultiBlockCG](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG) | 协作启动多个线程块，在核函数内部同步并迭代求解线性方程。 | [conjugateGradientMultiBlockCG.cu](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu) |
| [conjugateGradientMultiDeviceCG](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG) | 把共轭梯度求解分布到多块 GPU，配合统一内存、预取和访问提示。 | [conjugateGradientMultiDeviceCG.cu](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu) |
| [cudaNvSci](../cpp/4_CUDA_Libraries/cudaNvSci) | 通过 NvSciBuf 共享图像、NvSciSync 协调顺序，让两段图像处理依次访问同一数据。 | [cudaNvSci.cpp](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp) |
| [jitLto](../cpp/4_CUDA_Libraries/jitLto) | 用 NVRTC 和 nvJitLink 对分开的设备代码做运行时链接优化，以 SAXPY 验证结果。 | [jitLto.cpp](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp) |
| [lineOfSight](../cpp/4_CUDA_Libraries/lineOfSight) | 给定高度图和观察点，用并行前缀运算判断沿视线哪些位置可见。 | [lineOfSight.cu](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu) |
| [oceanFFT](../cpp/4_CUDA_Libraries/oceanFFT) | 用 cuFFT 从频域生成海面高度场，再交给 OpenGL 绘制。 | [oceanFFT.cpp](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp) |
| [randomFog](../cpp/4_CUDA_Libraries/randomFog) | 对比 cuRAND 的伪随机和准随机序列，通过图形显示样本分布。 | [rng.cpp](../cpp/4_CUDA_Libraries/randomFog/rng.cpp) |

## 5_Domain_Specific

| 示例目录 | 这个例子教什么 | 先读文件 |
| --- | --- | --- |
| [SobelFilter](../cpp/5_Domain_Specific/SobelFilter) | 读取灰度像素邻域，用 Sobel 算子计算边缘强度。 | [SobelFilter_kernels.cu](../cpp/5_Domain_Specific/SobelFilter/SobelFilter_kernels.cu) |
| [NV12toBGRandResize](../cpp/5_Domain_Specific/NV12toBGRandResize) | 比较先转换颜色再缩放、先缩放再转换两条路径，理解 NV12 和三平面 BGR 的内存布局。 | [resize_convert_main.cpp](../cpp/5_Domain_Specific/NV12toBGRandResize/resize_convert_main.cpp) |
| [HSOpticalFlow](../cpp/5_Domain_Specific/HSOpticalFlow) | 从相邻帧估计稠密光流，观察图像金字塔、变形和迭代求解如何配合。 | [flowCUDA.cu](../cpp/5_Domain_Specific/HSOpticalFlow/flowCUDA.cu) |
| [stereoDisparity](../cpp/5_Domain_Specific/stereoDisparity) | 比较双目图像对应窗口，用像素绝对差之和寻找视差。 | [stereoDisparity_kernel.cuh](../cpp/5_Domain_Specific/stereoDisparity/stereoDisparity_kernel.cuh) |
| [bicubicTexture](../cpp/5_Domain_Specific/bicubicTexture) | 利用纹理采样实现双三次 B 样条插值，比较图像放大时的重建效果。 | [bicubicTexture_kernel.cuh](../cpp/5_Domain_Specific/bicubicTexture/bicubicTexture_kernel.cuh) |
| [bilateralFilter](../cpp/5_Domain_Specific/bilateralFilter) | 按像素之间的空间距离和颜色差加权，在平滑噪声的同时保留边缘。 | [bilateral_kernel.cu](../cpp/5_Domain_Specific/bilateralFilter/bilateral_kernel.cu) |
| [recursiveGaussian](../cpp/5_Domain_Specific/recursiveGaussian) | 用递归滤波实现高斯模糊，沿图像方向累计滤波状态。 | [recursiveGaussian_kernel.cuh](../cpp/5_Domain_Specific/recursiveGaussian/recursiveGaussian_kernel.cuh) |
| [convolutionFFT2D](../cpp/5_Domain_Specific/convolutionFFT2D) | 将图像和大卷积核变换到频域，相乘后逆变换得到二维卷积。 | [main.cpp](../cpp/5_Domain_Specific/convolutionFFT2D/main.cpp) |
| [dwtHaar1D](../cpp/5_Domain_Specific/dwtHaar1D) | 对一维信号成对求和与求差，逐层得到 Haar 小波系数。 | [dwtHaar1D_kernel.cuh](../cpp/5_Domain_Specific/dwtHaar1D/dwtHaar1D_kernel.cuh) |
| [fastWalshTransform](../cpp/5_Domain_Specific/fastWalshTransform) | 按蝶形结构实现快速 Walsh–Hadamard 变换，批量处理向量。 | [fastWalshTransform_kernel.cuh](../cpp/5_Domain_Specific/fastWalshTransform/fastWalshTransform_kernel.cuh) |
| [dxtc](../cpp/5_Domain_Specific/dxtc) | 把图像分成小块，在 GPU 上并行完成 DXT 纹理压缩。 | [dxtc.cu](../cpp/5_Domain_Specific/dxtc/dxtc.cu) |
| [marchingCubes](../cpp/5_Domain_Specific/marchingCubes) | 从体数据提取等值面，用前缀和为输出三角形分配位置。 | [marchingCubes_kernel.cu](../cpp/5_Domain_Specific/marchingCubes/marchingCubes_kernel.cu) |
| [volumeFiltering](../cpp/5_Domain_Specific/volumeFiltering) | 从三维纹理读取体素，滤波后通过 surface 写回体数据。 | [volumeFilter_kernel.cu](../cpp/5_Domain_Specific/volumeFiltering/volumeFilter_kernel.cu) |
| [volumeRender](../cpp/5_Domain_Specific/volumeRender) | 沿视线对三维纹理采样并合成像素，生成体绘制图像。 | [volumeRender_kernel.cu](../cpp/5_Domain_Specific/volumeRender/volumeRender_kernel.cu) |
| [nbody](../cpp/5_Domain_Specific/nbody) | 计算粒子间的万有引力，用共享内存分块复用粒子数据。 | [bodysystemcuda.cu](../cpp/5_Domain_Specific/nbody/bodysystemcuda.cu) |
| [FDTD3d](../cpp/5_Domain_Specific/FDTD3d) | 用三维模板更新相邻网格点，推进有限差分时域模拟。 | [src/FDTD3dGPU.cu](../cpp/5_Domain_Specific/FDTD3d/src/FDTD3dGPU.cu) |
| [Mandelbrot](../cpp/5_Domain_Specific/Mandelbrot) | 逐像素迭代计算 Mandelbrot 或 Julia 集，观察放大后数值精度的影响。 | [Mandelbrot_cuda.cu](../cpp/5_Domain_Specific/Mandelbrot/Mandelbrot_cuda.cu) |
| [fluidsGL](../cpp/5_Domain_Specific/fluidsGL) | 用 CUDA 与 cuFFT 推进二维流体模拟，再用 OpenGL 显示。 | [fluidsGL_kernels.cu](../cpp/5_Domain_Specific/fluidsGL/fluidsGL_kernels.cu) |
| [smokeParticles](../cpp/5_Domain_Specific/smokeParticles) | 用 CUDA 更新粒子，用 Thrust 排序，再绘制带体积阴影的烟雾。 | [ParticleSystem_cuda.cu](../cpp/5_Domain_Specific/smokeParticles/ParticleSystem_cuda.cu) |
| [BlackScholes](../cpp/5_Domain_Specific/BlackScholes) | 将不同期权分给并行线程，用 Black–Scholes 公式计算欧式看涨和看跌期权价格。 | [BlackScholes_kernel.cuh](../cpp/5_Domain_Specific/BlackScholes/BlackScholes_kernel.cuh) |
| [binomialOptions](../cpp/5_Domain_Specific/binomialOptions) | 沿二叉树向后递推期权价格，观察多个线程如何分摊节点计算。 | [binomialOptions_kernel.cu](../cpp/5_Domain_Specific/binomialOptions/binomialOptions_kernel.cu) |
| [MonteCarloMultiGPU](../cpp/5_Domain_Specific/MonteCarloMultiGPU) | 将蒙特卡洛期权估值工作分配给多块 GPU，再汇总结果。 | [MonteCarloMultiGPU.cpp](../cpp/5_Domain_Specific/MonteCarloMultiGPU/MonteCarloMultiGPU.cpp) |
| [SobolQRNG](../cpp/5_Domain_Specific/SobolQRNG) | 生成多维 Sobol 准随机序列，理解方向数的作用。 | [sobol_gpu.cu](../cpp/5_Domain_Specific/SobolQRNG/sobol_gpu.cu) |
| [quasirandomGenerator](../cpp/5_Domain_Specific/quasirandomGenerator) | 生成 Niederreiter 准随机序列，并用逆累积分布变换得到正态样本。 | [quasirandomGenerator_kernel.cu](../cpp/5_Domain_Specific/quasirandomGenerator/quasirandomGenerator_kernel.cu) |
| [simpleGL](../cpp/5_Domain_Specific/simpleGL) | 用 CUDA 修改顶点缓冲区，让 OpenGL 直接绘制更新后的几何体。 | [simpleGL.cu](../cpp/5_Domain_Specific/simpleGL/simpleGL.cu) |
| [postProcessGL](../cpp/5_Domain_Specific/postProcessGL) | 把 OpenGL 已渲染的图像交给 CUDA 做后处理，再显示结果。 | [postProcessGL.cu](../cpp/5_Domain_Specific/postProcessGL/postProcessGL.cu) |
| [simpleD3D11](../cpp/5_Domain_Specific/simpleD3D11) | CUDA 更新 D3D11 缓冲区，两端用 keyed mutex 协调访问。 | [simpleD3D11.cpp](../cpp/5_Domain_Specific/simpleD3D11/simpleD3D11.cpp) |
| [simpleD3D11Texture](../cpp/5_Domain_Specific/simpleD3D11Texture) | 让 CUDA 写入 D3D11 的二维、三维及立方体纹理，再由 Direct3D 绘制。 | [simpleD3D11Texture.cpp](../cpp/5_Domain_Specific/simpleD3D11Texture/simpleD3D11Texture.cpp) |
| [simpleD3D12](../cpp/5_Domain_Specific/simpleD3D12) | 在共享顶点缓冲区生成正弦曲面，用 D3D12 fence 协调 CUDA 和渲染。 | [simpleD3D12.cpp](../cpp/5_Domain_Specific/simpleD3D12/simpleD3D12.cpp) |
| [simpleVulkan](../cpp/5_Domain_Specific/simpleVulkan) | 把 Vulkan 顶点缓冲区导入 CUDA，计算波面后用外部信号量交还渲染。 | [SineWaveSimulation.cu](../cpp/5_Domain_Specific/simpleVulkan/SineWaveSimulation.cu) |
| [simpleVulkanMMAP](../cpp/5_Domain_Specific/simpleVulkanMMAP) | 由 CUDA 虚拟内存接口导出分配，让 Vulkan 导入同一块内存作为顶点缓冲区。 | [MonteCarloPi.cu](../cpp/5_Domain_Specific/simpleVulkanMMAP/MonteCarloPi.cu) |
| [vulkanImageCUDA](../cpp/5_Domain_Specific/vulkanImageCUDA) | 把 Vulkan 图像导入 CUDA 做方框滤波，用外部信号量协调两端。 | [vulkanImageCUDA.cu](../cpp/5_Domain_Specific/vulkanImageCUDA/vulkanImageCUDA.cu) |

## 6_Performance

| 示例目录 | 这个例子教什么 | 先读文件 |
| --- | --- | --- |
| [transpose](../cpp/6_Performance/transpose) | 对照朴素转置、共享内存分块和加填充的版本，区分全局内存合并访问与共享内存 bank 冲突。 | [transpose.cu](../cpp/6_Performance/transpose/transpose.cu) |
| [alignedTypes](../cpp/6_Performance/alignedTypes) | 改变结构体的大小与对齐方式，测量批量复制的有效带宽。 | [alignedTypes.cu](../cpp/6_Performance/alignedTypes/alignedTypes.cu) |
| [UnifiedMemoryPerf](../cpp/6_Performance/UnifiedMemoryPerf) | 对同一矩阵乘法比较统一内存、预取或访问提示、锁页内存与显式拷贝。 | [matrixMultiplyPerf.cu](../cpp/6_Performance/UnifiedMemoryPerf/matrixMultiplyPerf.cu) |
| [LargeKernelParameter](../cpp/6_Performance/LargeKernelParameter) | 把较大的参数结构传给核函数，比较不同传参方式的成本。 | [LargeKernelParameter.cu](../cpp/6_Performance/LargeKernelParameter/LargeKernelParameter.cu) |
| [cudaGraphsPerfScaling](../cpp/6_Performance/cudaGraphsPerfScaling) | 改变图的结构和规模，测量图构建、实例化及启动的成本。 | [cudaGraphPerfScaling.cu](../cpp/6_Performance/cudaGraphsPerfScaling/cudaGraphPerfScaling.cu) |

## 7_libNVVM

| 示例目录 | 这个例子教什么 | 先读文件 |
| --- | --- | --- |
| [simple](../cpp/7_libNVVM/simple) | 从 C 调用 libNVVM，把 NVVM IR 编译成 PTX，再通过 CUDA 驱动运行。 | [simple.c](../cpp/7_libNVVM/simple/simple.c) |
| [ptxgen](../cpp/7_libNVVM/ptxgen) | 将一个或多个 NVVM IR 模块与 libdevice 链接并编译，输出 PTX。 | [ptxgen.c](../cpp/7_libNVVM/ptxgen/ptxgen.c) |
| [cuda-c-linking](../cpp/7_libNVVM/cuda-c-linking) | 生成会调用外部设备函数的 IR，再把编译结果与 CUDA C 设备代码链接。 | [cuda-c-linking.cpp](../cpp/7_libNVVM/cuda-c-linking/cuda-c-linking.cpp) |
| [cuda-shared-memory](../cpp/7_libNVVM/cuda-shared-memory) | 从 IR 层看共享内存的地址空间与声明，同目录另有动态共享内存示例。 | [shared_memory.ll](../cpp/7_libNVVM/cuda-shared-memory/shared_memory.ll) |
| [device-side-launch](../cpp/7_libNVVM/device-side-launch) | 从 IR 看父核函数如何准备参数并发起设备端子核函数启动。 | [dsl-gpu64.ll](../cpp/7_libNVVM/device-side-launch/dsl-gpu64.ll) |
| [syscalls](../cpp/7_libNVVM/syscalls) | 查看设备端 malloc、free 和 vprintf 在 IR 中的声明与调用。 | [malloc-free.ll](../cpp/7_libNVVM/syscalls/malloc-free.ll) |
| [uvmlite](../cpp/7_libNVVM/uvmlite) | 跟踪 NVVM IR 中的托管全局变量，以及主机如何访问这类变量。 | [uvmlite64.ll](../cpp/7_libNVVM/uvmlite/uvmlite64.ll) |

## 8_Platform_Specific

| 示例目录 | 这个例子教什么 | 先读文件 |
| --- | --- | --- |
| [EGLSync_CUDAEvent_Interop](../cpp/8_Platform_Specific/Tegra/EGLSync_CUDAEvent_Interop) | 在 EGL Sync 与 CUDA event 之间传递同步依赖，协调图形与计算工作。 | [EGLSync_CUDAEvent_Interop.cu](../cpp/8_Platform_Specific/Tegra/EGLSync_CUDAEvent_Interop/EGLSync_CUDAEvent_Interop.cu) |
| [cuDLAHybridMode](../cpp/8_Platform_Specific/Tegra/cuDLAHybridMode) | 通过 CUDA 流向深度学习加速器 DLA 提交推理任务，串联 GPU 与 DLA 的资源。 | [main.cu](../cpp/8_Platform_Specific/Tegra/cuDLAHybridMode/main.cu) |
| [cuDLAStandaloneMode](../cpp/8_Platform_Specific/Tegra/cuDLAStandaloneMode) | 通过 cuDLA 独立模式准备缓冲区、同步对象并提交推理任务。 | [main.cpp](../cpp/8_Platform_Specific/Tegra/cuDLAStandaloneMode/main.cpp) |
| [cuDLAErrorReporting](../cpp/8_Platform_Specific/Tegra/cuDLAErrorReporting) | 观察 DLA 任务失败时，应用如何经 CUDA 和 cuDLA 接口取得错误。 | [main.cu](../cpp/8_Platform_Specific/Tegra/cuDLAErrorReporting/main.cu) |
| [cuDLALayerwiseStatsHybrid](../cpp/8_Platform_Specific/Tegra/cuDLALayerwiseStatsHybrid) | 在 CUDA 与 DLA 混合模式下读取逐层执行统计。 | [main.cu](../cpp/8_Platform_Specific/Tegra/cuDLALayerwiseStatsHybrid/main.cu) |
| [cuDLALayerwiseStatsStandalone](../cpp/8_Platform_Specific/Tegra/cuDLALayerwiseStatsStandalone) | 在 cuDLA 独立模式下读取逐层执行统计。 | [main.cpp](../cpp/8_Platform_Specific/Tegra/cuDLALayerwiseStatsStandalone/main.cpp) |
| [cudaNvSciBufMultiplanar](../cpp/8_Platform_Specific/Tegra/cudaNvSciBufMultiplanar) | 分配多平面 YUV 420 图像，将 NvSciBuf 映射为 CUDA 数组并用 surface 操作图像。 | [cudaNvSciBufMultiplanar.cpp](../cpp/8_Platform_Specific/Tegra/cudaNvSciBufMultiplanar/cudaNvSciBufMultiplanar.cpp) |
| [cudaNvSciNvMedia](../cpp/8_Platform_Specific/Tegra/cudaNvSciNvMedia) | NvMedia 生产图像、CUDA 消费图像，用 NvSciBuf 共享数据、NvSciSync 传递就绪信号。 | [cuda_consumer.cu](../cpp/8_Platform_Specific/Tegra/cudaNvSciNvMedia/cuda_consumer.cu) |
| [simpleGLES](../cpp/8_Platform_Specific/Tegra/simpleGLES) | 用 CUDA 更新几何顶点，由 OpenGL ES 绘制。 | [simpleGLES.cu](../cpp/8_Platform_Specific/Tegra/simpleGLES/simpleGLES.cu) |
| [simpleGLES_EGLOutput](../cpp/8_Platform_Specific/Tegra/simpleGLES_EGLOutput) | 在 CUDA 与 OpenGL ES 共享顶点的基础上，通过 EGL 输出接口送到显示设备。 | [simpleGLES_EGLOutput.cu](../cpp/8_Platform_Specific/Tegra/simpleGLES_EGLOutput/simpleGLES_EGLOutput.cu) |
| [fluidsGLES](../cpp/8_Platform_Specific/Tegra/fluidsGLES) | 用 CUDA 和 cuFFT 模拟流体，把结果交给 OpenGL ES 显示。 | [fluidsGLES_kernels.cu](../cpp/8_Platform_Specific/Tegra/fluidsGLES/fluidsGLES_kernels.cu) |
| [nbody_opengles](../cpp/8_Platform_Specific/Tegra/nbody_opengles) | 在 CUDA 上计算多体引力，用 OpenGL ES 绘制粒子。 | [bodysystemcuda.cu](../cpp/8_Platform_Specific/Tegra/nbody_opengles/bodysystemcuda.cu) |

## 9_CUDA_Tile

| 示例目录 | 这个例子教什么 | 先读文件 |
| --- | --- | --- |
| [helloTile](../cpp/9_CUDA_Tile/helloTile) | 启动第一个 Tile 核函数，通过全局内存与常规 CUDA 线程代码交换数据。 | [helloTile.cu](../cpp/9_CUDA_Tile/helloTile/helloTile.cu) |
| [tileVectorAdd](../cpp/9_CUDA_Tile/tileVectorAdd) | 把向量切成 tile，以整块的加载、加法和存储完成向量加法。 | [tileVectorAdd.cu](../cpp/9_CUDA_Tile/tileVectorAdd/tileVectorAdd.cu) |
| [tileTranspose](../cpp/9_CUDA_Tile/tileTranspose) | 将矩阵划分为 tile，在 tile 内转置，再把数据写到输出矩阵的对应区域。 | [tileTranspose.cu](../cpp/9_CUDA_Tile/tileTranspose/tileTranspose.cu) |
| [tileMatmul](../cpp/9_CUDA_Tile/tileMatmul) | 用 FP16 输入、FP32 累加执行分块矩阵乘法，比较直接实现与优化实现。 | [tileMatmul.cu](../cpp/9_CUDA_Tile/tileMatmul/tileMatmul.cu) |
| [tileMatmulAutotuner](../cpp/9_CUDA_Tile/tileMatmulAutotuner) | 编译并测量不同分块尺寸和优化提示的组合，找出当前问题规模下更快的矩阵乘法配置。 | [matmul_autotuner.cpp](../cpp/9_CUDA_Tile/tileMatmulAutotuner/matmul_autotuner.cpp) |
| [tileBmm](../cpp/9_CUDA_Tile/tileBmm) | 用常驻线程块遍历多批矩阵的不同 tile，完成批量矩阵乘法。 | [tileBmm.cu](../cpp/9_CUDA_Tile/tileBmm/tileBmm.cu) |
| [tileLayerNorm](../cpp/9_CUDA_Tile/tileLayerNorm) | 按行分块计算均值、方差和归一化结果，实现 LayerNorm 前向计算。 | [tileLayerNorm.cu](../cpp/9_CUDA_Tile/tileLayerNorm/tileLayerNorm.cu) |
| [tileRope](../cpp/9_CUDA_Tile/tileRope) | 成对旋转特征分量，以分块方式实现注意力模型里的旋转位置编码。 | [tileRope.cu](../cpp/9_CUDA_Tile/tileRope/tileRope.cu) |
| [tileSpMV](../cpp/9_CUDA_Tile/tileSpMV) | 把稀疏矩阵组织为 SELL 格式，用分块操作完成稀疏矩阵与向量相乘。 | [tileSpMV.cu](../cpp/9_CUDA_Tile/tileSpMV/tileSpMV.cu) |

## 10_Safety

| 示例目录 | 这个例子教什么 | 先读文件 |
| --- | --- | --- |
| [sharedCtx](../cpp/10_Safety/sharedCtx) | 在 CUDA Safe 环境下，让两个进程各自的主上下文共享 GPU 调度资源，观察跨进程的核函数执行。 | [sharedCtx.cu](../cpp/10_Safety/sharedCtx/sharedCtx.cu) |

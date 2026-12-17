# CUDA 学习进度

[示例索引](README.md) · [知识笔记](knowledge.md) · [问题与自测](questions.md) · [给 AI 的说明](../AGENTS.md)

## 下次从这里开始

**2026-12-17 · 已讨论并注释 [vectorAddDrv](knowledge.md#vectoradddrv-的两种传参方式)。** 对照上一例的混合调用，读了 [Driver API 分配和拷贝](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L151)、[实际执行的 cuLaunchKernel](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L191) 和 [cuMemcpyDtoH](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L289)。最后逐项推算了 [else 中的 offset](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L193)。原分支被 `if (1)` 跳过，字节偏移和 `extra` 格式问题仍保留在原代码中，[参考写法](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L247) 仅写在注释里。本次未编译或运行。没有明确遗留问题，可用[自测](questions.md#参数数组和字节偏移)复习。

按[示例索引](README.md#0_introduction)，下一例是 `vectorAddMMAP`。先看 [vectorAddMMAP.cpp 中给 d_A 分配显存的位置](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.cpp#L190)，再跳到 [multidevicealloc_memmap.cpp 的 simpleMallocMultiDeviceMmap](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L32)。跟着 `d_A` 看 [cuMemAddressReserve](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L99)、[cuMemCreate](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L115)、[cuMemMap](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L125) 和 [cuMemSetAccess](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L160) 怎样一起完成分配。重点区分保留地址、分配物理内存、建立映射和设置访问权限。

**讲解习惯**　优先回答指定的代码片段。读完整示例时按最容易理解的顺序选入口，多数可以从 `main()` 开始。涉及多个文件或回调时，可以先看数据流和关键对象，再沿一次调用走完，标明从哪里进入、返回到哪里。已讲过的语句简述作用即可。写注释遇到空间关系时，可以在对应代码旁附上离线 HTML 图的相对路径。

## 已有记录

| 进度依据 | 示例和内容 |
| --- | --- |
| 已逐步讨论并加注释 | [vectorAdd](../cpp/0_Introduction/vectorAdd/vectorAdd.cu) 的线程下标、统一内存和 CPU 校验。[matrixMul](../cpp/0_Introduction/matrixMul/matrixMul.cu) 的分块点积、两次同步、流、事件和吞吐量。 |
| 已有异步执行注释 | [asyncAPI](../cpp/0_Introduction/asyncAPI/asyncAPI.cu) 的事件轮询、[simpleMultiCopy](../cpp/0_Introduction/simpleMultiCopy/simpleMultiCopy.cu) 的多流轮换、[simpleCallback](../cpp/0_Introduction/simpleCallback/simpleCallback.cu) 的主机回调。 |
| 已有内存注释 | [simpleZeroCopy](../cpp/0_Introduction/simpleZeroCopy/simpleZeroCopy.cu) 的主机内存映射、[UnifiedMemoryStreams](../cpp/0_Introduction/UnifiedMemoryStreams/UnifiedMemoryStreams.cu) 的统一内存和多线程任务分配。 |
| 已有并发与协作注释 | [simpleAtomicIntrinsics](../cpp/0_Introduction/simpleAtomicIntrinsics/simpleAtomicIntrinsics.cu) 的原子操作和 CAS、[systemWideAtomics](../cpp/0_Introduction/systemWideAtomics/systemWideAtomics.cu) 的 CPU/GPU 并发更新、[simpleCooperativeGroups](../cpp/0_Introduction/simpleCooperativeGroups/simpleCooperativeGroups.cu) 的分组归约。 |
| 已讨论并加注释 | [simpleVoteIntrinsics](simpleVoteIntrinsics.md) 的掩码、组内投票、`tx * 3` 和 `i % 3`、四组输入及三次 CPU 校验。学习者已确认理解 `.cuh` 中的三个核函数。[问题与自测](questions.md#warp-投票) 有折叠答案。 |
| 已讨论并加注释 | [simpleAWBarrier](knowledge.md#块内归约和网格同步) 的线程编号、两层归约、`arrive` 和 `wait`、[每块的共享内存用量](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L405) 和 [协作式启动参数](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L449)。 |
| 已讨论并加注释 | [simpleAttributes](knowledge.md#l2-缓存访问策略) 的 L2 预留空间、伪随机下标和[实际应用](knowledge.md#哪些数据值得优先保留)。学习者已确认理解 `hitRatio`、`hitProp` 和 `missProp` 的分工。 |
| 已讨论并加注释 | [clock](knowledge.md#块内归约和时钟计数) 用 `cub::BlockReduce` 从 512 个数中找最小值，用 `clock()` 分块计时。[自测](questions.md#块内最小值和计时) 跟踪最小值来自 100 号线程的情况。 |
| 已讨论并加注释 | [fp16ScalarProduct](knowledge.md#half2-点积) 的两路乘加、共享内存归约、转为 `float` 的位置和两种写法的一致性。[自测](questions.md#每块的共享内存) 区分静态数组与启动时额外申请的字节数。 |
| 已讨论并加注释 | [simpleTexture](knowledge.md#纹理坐标和双线性插值) 的纹理对象、围绕中心旋转、越界回绕和双线性插值。[两个像素的推导](../cpp/0_Introduction/simpleTexture/simpleTexture.cu#L133) 分别跟踪输出位置 `(300, 256)` 和 `(256, 256)`。 |
| 已讨论并加注释 | [simpleLayeredTexture](knowledge.md#分层二维纹理) 的分层数组、行跨度、半像素偏移和逐层启动。对照[同一位置的五层结果](knowledge.md#同一位置换一层会变什么)，区分层内下标与输出数组下标。 |
| 已讨论并加注释 | [simpleCubemapTexture](knowledge.md#立方体贴图) 的六面顺序、面内坐标和方向向量。[交互图](diagrams/simpleCubemapTexture.html)可切换面、拖动采样点并对照读写结果。 |
| 已确认理解并加注释 | [simplePitchLinearTexture](knowledge.md#行跨度和纹理回绕) 比较二维线性显存与 CUDA 数组的纹理读取。用[交互图](diagrams/simplePitchLinearTexture.html)切换行跨度，跟踪跨过右边界和下边界的线程。[自测](questions.md#行跨度和回绕寻址) |
| 已讨论并加注释 | [simpleSurfaceWrite](knowledge.md#surface-和-texture-共用一个数组) 通过 Surface 写入 CUDA 数组，再通过 Texture 旋转采样。[交互图](diagrams/simpleSurfaceWrite.html)可改变四个线程写入的灰度，观察输出像素 `(300, 256)` 的变化。 |
| 已确认理解并加注释 | [simpleTexture3D](knowledge.md#三维纹理切片与-opengl-显示) 的三线性插值、跨文件调用、PBO 映射与 GL 双缓冲显示。[交互图](diagrams/simpleTexture3D.html)可切换深度和过滤方式，查看输出字节。[自测](questions.md#三维采样和像素缓冲区) |
| 已讨论并加注释 | [simpleCUDA2GL](knowledge.md#cuda-生成图像与-opengl-纹理) 从像素 `(37, 10)` 追踪两条纹理更新路径、裁剪坐标到 NDC 的变换和 UV 插值。已确认理解默认投影下左下角的顶点坐标。按公式推算的 262144 个像素与参考 PPM 的 RGB 一致。[交互图](diagrams/simpleCUDA2GL.html)可切换路径或翻转 V，反查对应的 CUDA 线程。[自测](questions.md#从窗口反查纹素和线程) |
| 已讨论、加注释并运行 | [simpleDrvRuntime](knowledge.md#runtime-与-driver-混用) 用 Driver API 加载模块，用 Runtime 分配数组和流。对照[参数布局与最后一个有效线程](knowledge.md#从主机参数到最后一个线程)，区分[设备代码和 Linux 共享库](knowledge.md#设备代码与-linux-共享库)。 |
| 已讨论并加注释 | [vectorAddDrv](knowledge.md#vectoradddrv-的两种传参方式) 用 Driver API 完成向量加法。对照 [32 字节的指针数组与 28 字节的参数值](knowledge.md#offset-在数什么)，区分默认流中的执行顺序和主机等待。[自测](questions.md#参数数组和字节偏移) |
| 可穿插复习 | [reduction](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L104) 和 [simpleStreams](../cpp/0_Introduction/simpleStreams/simpleStreams.cu) 已在 T400 运行过。可对照组内归约和流间依赖再读。 |

## 最近的运行验证

在 NVIDIA T400（计算能力 7.5）上使用 CUDA 13.2 编译。下面的命令从仓库根目录运行。后续示例的运行结果仅用于确认本机可以执行。

| 命令 | 实际输出 |
| --- | --- |
| `./build/simpleCooperativeGroups/simpleCooperativeGroups` | 整块求和得到 2016，四个小组分别得到 120。 |
| `./build/simpleVoteIntrinsics/simpleVoteIntrinsics` | 三项投票测试均输出 `OK`。 |
| `./build/simpleAWBarrier/simpleAWBarrier` | `Result = PASSED`。原有的 [pragma](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L189) 仍有编译警告。另用临时程序核对了每轮归约和两个数组各 1000 万个输出值，均符合预期。 |
| `./build/simpleAttributes/simpleAttributes` | T400 的 `persistingL2CacheMaxSize` 为 0，在[设备检查](../cpp/0_Introduction/simpleAttributes/simpleAttributes.cu#L201)处返回 `EXIT_WAIVED`（2）。核函数未运行，没有实测性能数据。 |
| `./build/cdpQuadtree/cdpQuadtree` | `Results: OK`。可对照 [35 个点的例子](simpleVoteIntrinsics.md#让一个-warp-分批处理-35-个点)。 |
| `./build/reduction/reduction -n=65536 -threads=128 -kernel=7` | CPU 和 GPU 结果相同，输出 `Test passed`。 |
| `(cd build/simpleDrvRuntime && ./simpleDrvRuntime)` | 找到 `./vectorAdd_kernel64.fatbin`，输出 `Result = PASS`。另用临时副本核对了上下文和四个参数的偏移，复用主上下文也通过校验。 |

`simpleDrvRuntime` 的自定义构建命令需要数字架构，T400 使用 [单独的构建和运行命令](knowledge.md#构建和运行-simpledrvruntime)。下面的 `native` 循环适用于其余列出的示例。

首次在一台机器上运行时，先构建示例。只想编译其中一个示例时，循环里可以只保留对应路径。下面的 Bash 命令使用 CMake 3.24 或更高版本，在有可见 GPU 的机器上用 `native` 选择当前架构。先让 `cmake` 和 `nvcc` 在命令行可用。

```bash
for src in cpp/0_Introduction/{simpleCooperativeGroups,simpleVoteIntrinsics,simpleAWBarrier,simpleAttributes} \
           cpp/3_CUDA_Features/cdpQuadtree cpp/2_Concepts_and_Techniques/reduction; do
    out="build/${src##*/}"
    cmake -S "$src" -B "$out" -DCMAKE_CUDA_ARCHITECTURES=native || break
    cmake --build "$out" --parallel 2 || break
done
```

## 换电脑时怎么接上

1. 在已克隆的仓库里运行 `git status --short --branch`。保存好本地工作后，执行 `git switch notes-zh`，再执行 `git pull --ff-only origin notes-zh`。首次克隆可直接用 `git clone -b notes-zh https://github.com/Yoshi-233/cuda-samples.git`。
2. 在仓库根目录打开 AI。可以直接说“读 AGENTS.md 和 notes/progress.md，从上次的位置继续，一次讲一个问题”。这句话也适用于需要手动指定上下文的工具。
3. 学完时说“记录今天的进度、知识点和未解决的问题，把本次笔记和注释推到 notes-zh”。下一台机器拉取后就能接上。

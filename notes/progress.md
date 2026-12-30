# CUDA 学习进度

[示例索引](README.md) · [知识笔记](knowledge.md) · [问题与自测](questions.md) · [给 AI 的说明](../AGENTS.md)

## 下次从这里开始

**每个新示例先报学习预期。** 给出重要程度、预计讲几次和当前是第几次，点明哪里值得精读、哪里可以略读。以 `reduction` 的精读投入为 100% 参照，结合已经学过的内容、知识的通用性和学习目标给出建议，简述理由。追问单独答，不计入预计次数。保持原有的具体线程和数值推演方式。

**接续位置**　2026-12-30 · 第 5 章按[第五章选读顺序](#第五章选读顺序)讲 10 例。下次从第 1/10 讲 [NV12toBGRandResize](../cpp/5_Domain_Specific/NV12toBGRandResize/resize_convert_main.cpp#L437) 开始，建议投入 90%，预计一讲。对照[先缩放](../cpp/5_Domain_Specific/NV12toBGRandResize/resize_convert_main.cpp#L465)和[先转三平面 BGR](../cpp/5_Domain_Specific/NV12toBGRandResize/resize_convert_main.cpp#L469)的中间缓冲，再跟[转换核](../cpp/5_Domain_Specific/NV12toBGRandResize/nv12_to_bgr_planar.cu#L44)中的一个线程，看 4×2 个像素如何共用两对 UV，分清 pitch 的单位与三个输出平面的起点。

**本次整理**　其余 [22 个示例](knowledge.md#第五章按问题查源码)已补注释，按需回查。未逐例讲解或编译运行，不计为已掌握。D3D 专门安排一讲 [simpleD3D12](../cpp/5_Domain_Specific/simpleD3D12/simpleD3D12.cpp)，与 OpenGL、Vulkan 的波面示例对照。

**上一讲 · 2026-12-30 · 第 4 章 randomFog，第 1/1 讲。** 建议投入 65%。本章最后一个示例。已从 [createCube](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L105) 追到 [getNextU01](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L188)、[按批生成与回拷](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L156)、[Sobol 按维度取数](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L206)、[球内采样](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L170)和 [GL_POINTS](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L279)。T400 原例通过 `-qatest`，另在 Xvfb 软件 GL 窗口验证按键。待确认为何三维 Sobol 第 2 号点要读 2、33335、66668，以及 20 万个点为何多用一批。[点云对照](../cpp/4_CUDA_Libraries/randomFog/randomFog.html#cloud) · [逐项查表](../cpp/4_CUDA_Libraries/randomFog/randomFog.html#memory) · [球内样本统计](../cpp/4_CUDA_Libraries/randomFog/randomFog.html#sphere) · [笔记](knowledge.md#从一批随机数到一片点云) · [自测](questions.md#连取三个数就是三维点吗)。

**前几例复习**　[从频谱到海面像素](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.html#trace) · [仰角与前缀最大值](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.html#trace) · [运行时链接和内联](../cpp/4_CUDA_Libraries/jitLto/jitLto.html#link) · [共享缓冲与两次等待](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.html#wait) · [多卡分工与握手](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.html#sync) · [单卡多块协作](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.html#sync) · [共轭梯度首轮](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.html#csr) · [图的捕获和回放](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.html#replay) · [随机采样中的线程 2](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.html#thread) · [mdspan 的转置和步长](knowledge.md#libcuxxmdspan-从一维显存到二维视图) · [Transform 的多路输入输出](knowledge.md#cubdevicetransform-同一位置的输入和输出) · [移动 Scan 的分段边界](knowledge.md#cubdevicesegmentedscan-从哪里重新开始) · [CUB 的查找与上下界](knowledge.md#cubdevicefind-返回哪个下标) · [四叉树从父节点到叶子](knowledge.md#cdpquadtree-从父节点到叶子) · [根节点分区](knowledge.md#cdpquadtree-一个点写到哪里) · [贝塞尔曲线的父线程和子顶点](knowledge.md#cdpbeziertessellation-一条曲线如何分给一个-warp) · [高级快排的环形记录与双调排序](knowledge.md#cdpadvancedquicksort-怎样收尾) · [递归的缓冲区交换](knowledge.md#cdpadvancedquicksort-谁启动下一轮) · [单线程分区与递归树](knowledge.md#cdpsimplequicksort-如何确定子区间) · [父线程怎样启动子网格](knowledge.md#cdpsimpleprint-谁启动了子网格) · [CFT 收发和标志](knowledge.md#cftunicastput-的发送与接收) · [CFT 计数模式](knowledge.md#cftunicastput-的两处计数) · [局部域和连续虚拟地址](knowledge.md#localitydomainsdrv-的连续虚拟地址) · [计算与显存的配对](knowledge.md#localitydomains-如何配对计算与显存) · [PRIME 与 DMA-BUF](knowledge.md#从-drm-prime-到-cuda-外部内存) · [多进程轮换写入](knowledge.md#哪个进程最后写入) · [cudaCompressibleMemory 分配与回收](../cpp/3_CUDA_Features/cudaCompressibleMemory/cudaCompressibleMemory.html#vmm) · [SAXPY 下标](../cpp/3_CUDA_Features/cudaCompressibleMemory/cudaCompressibleMemory.html#stride) · [bindlessTexture 两次采样](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.html#sample) · [ptxjit 的 PTX 与 SASS](../cpp/3_CUDA_Features/ptxjit/ptxjit.html#thread) · [newdelete 对象和存储](knowledge.md#newdelete-的对象和存储) · [五个 GEMM 的乘加位置](knowledge.md#前四个-gemm-也用-tensor-core-吗) · [TF32 输入舍入](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.html#precision) · [IMMA 的整数系数与零点](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.html#math) · [DMMA 逐线程与整组复制](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.html) · [两个 double 怎样交给 warp 2](knowledge.md#谁把两个-double-交给-warp-2) · [BF16 从复制到乘加](knowledge.md#提交后为什么可以推进指针) · [换步和换批的区别](knowledge.md#换步和换批的区别) · [BF16 简版的 B 起点](knowledge.md#简版-b-的小块起点) · [FP16 三讲](knowledge.md#按注释分段读矩阵乘法) · [大块 33 的九步 WebGL](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html#copy) · [实际项目如何选库](knowledge.md#实际项目如何选择矩阵乘法实现)。

**学习目标**　沿一次真实调用把应用、编译器、用户态驱动、内核驱动、固件和 SoC 硬件联系起来。遇到新接口，简要说明这一层接收什么、交给谁、出错先查哪个文件。合适时对照 OpenGL、Vulkan、Direct3D 或 Mesa。只讲当前代码能证明的步骤，需要平台源码、日志或寄存器手册才能确认的细节留到对应章节。遇到具体产品时，先指出涉及的模块、接口和分工，再选一条关键路径深入到能核对实现和结果的程度。这样用 AI 协助开发时，可以先定位范围，再核对代码证据。

**讲解习惯**　优先回答指定的代码片段。读完整示例时按最容易理解的顺序选入口，多数可以从 `main()` 开始。涉及多个文件或回调时，可以先看数据流和关键对象，再沿一次调用走完，标明从哪里进入、返回到哪里。已讲过的语句简述作用即可。按内容决定是否画图，代码和数值能讲清时就省略。需要离线交互图时，放在对应用例的源码目录，按“示例名.html”命名。源码注释写同目录文件名，笔记用相对链接。

**后续示例**　遇到多版本、跨线程传值等需要反复推演的例子，配同目录的离线 HTML，把课堂算例和源码对应起来。学习者说“继续”时，先整理上一讲的详细中文注释、笔记和配套图，提交并推送到 `origin/notes-zh`，核对远端后直接讲下一讲。追问先回答问题，按本次明确要求调整。上游 PR 只考虑能复现的 bug 或影响明显的重要改进，普通注释、格式调整和零散小优化留在学习分支。确有必要时先查已有 issue 和 PR，再从干净的上游分支单独提英文 PR。

**注释范围**　源码注释要便于日后单独复习。围绕关键语句写清调用关系、参数单位、数据归属和这么写的原因，保留课堂中具体线程的读写下标与中间数值。讲解时跟进了哪些仓库源码，写注释时就一起覆盖对应段落。包括主程序、核函数、实际读过的公共头文件和构建规则。例如从 `vectorAdd.cpp` 进入 `Common/nvrtc_helper.h` 后，调用处写清输入和返回值，辅助函数内解释实现、资源归属和回到主程序的位置。保留原逻辑，按需校正笔记的源码行号，保持示例索引不变。

## 第五章选读顺序

从 [32 个示例](README.md#5_domain_specific)里选 10 个，每例暂排 1 讲。百分比以 `reduction` 的精读投入为 100%。已经熟悉的接口点到为止，复杂的共享与等待按一帧追踪。其余 [22 个示例](knowledge.md#第五章按问题查源码)只留源码注释，按需查阅。

| 讲次 | 源码入口 | 建议投入 | 读完要能回答的问题 |
| --- | --- | --- | --- |
| 1 | [NV12toBGRandResize](../cpp/5_Domain_Specific/NV12toBGRandResize/resize_convert_main.cpp) | 90% | 1920×1080 缩到 640×480，先缩放和先转 BGR 分别读写多大的中间缓冲？ |
| 2 | [HSOpticalFlow](../cpp/5_Domain_Specific/HSOpticalFlow/flowCUDA.cu) | 75% | 两帧图像如何逐层对齐？粗层估出的位移放大到细层时怎样换算？ |
| 3 | [marchingCubes](../cpp/5_Domain_Specific/marchingCubes/marchingCubes.cpp) | 85% | 每个网格单元输出的顶点数量不同，两次 Scan 分别解决什么问题？ |
| 4 | [volumeRender](../cpp/5_Domain_Specific/volumeRender/volumeRender_kernel.cu) | 85% | 一个屏幕像素怎样沿射线采样三维纹理，何时可以停止合成？ |
| 5 | [simpleGL](../cpp/5_Domain_Specific/simpleGL/simpleGL.cu) | 75% | CUDA 把波面写进哪份 VBO？GL 从什么时候可以绘制？ |
| 6 | [postProcessGL](../cpp/5_Domain_Specific/postProcessGL/main.cpp) | 75% | 画完的图如何作为 CUDA 输入，输出又怎样回到 GL？ |
| 7 | [simpleD3D12](../cpp/5_Domain_Specific/simpleD3D12/simpleD3D12.cpp) | 80% | 命令列表如何提交到队列？D3D12 和 CUDA 分别在何处等待或更新共享 fence？ |
| 8 | [simpleVulkan](../cpp/5_Domain_Specific/simpleVulkan/main.cpp) | 95% | Vulkan 分配的高度缓冲怎样交给 CUDA？二值与时间线信号量如何交接？ |
| 9 | [simpleVulkanMMAP](../cpp/5_Domain_Specific/simpleVulkanMMAP/MonteCarloPi.cu) | 95% | 改由 CUDA 分配后，导出句柄、本地虚拟地址和 Vulkan 顶点缓冲有什么关系？ |
| 10 | [vulkanImageCUDA](../cpp/5_Domain_Specific/vulkanImageCUDA/vulkanImageCUDA.cu) | 95% | 换成图像后，CUDA 如何访问各级 mip、做两遍滤波并把结果交还 Vulkan？ |

第 5、7、8 讲都用波面作对照。画图时标明谁分配、共享哪些字段、谁先读写、哪一次等待保护哪份数据。D3D 选 Windows 上的 D3D12，先读调用顺序，D3D11 的两种接口按需回看。第 10 讲之后接第 6 章 [transpose](../cpp/6_Performance/transpose/transpose.cu)。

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
| 已讨论并加注释 | [simpleCubemapTexture](knowledge.md#立方体贴图) 的六面顺序、面内坐标和方向向量。[交互图](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.html)可切换面、拖动采样点并对照读写结果。 |
| 已确认理解并加注释 | [simplePitchLinearTexture](knowledge.md#行跨度和纹理回绕) 比较二维线性显存与 CUDA 数组的纹理读取。用[交互图](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.html)切换行跨度，跟踪跨过右边界和下边界的线程。[自测](questions.md#行跨度和回绕寻址) |
| 已讨论并加注释 | [simpleSurfaceWrite](knowledge.md#surface-和-texture-共用一个数组) 通过 Surface 写入 CUDA 数组，再通过 Texture 旋转采样。[交互图](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.html)可改变四个线程写入的灰度，观察输出像素 `(300, 256)` 的变化。 |
| 已确认理解并加注释 | [simpleTexture3D](knowledge.md#三维纹理切片与-opengl-显示) 的三线性插值、跨文件调用、PBO 映射与 GL 双缓冲显示。[交互图](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.html)可切换深度和过滤方式，查看输出字节。[自测](questions.md#三维采样和像素缓冲区) |
| 已讨论并加注释 | [simpleCUDA2GL](knowledge.md#cuda-生成图像与-opengl-纹理) 从像素 `(37, 10)` 追踪两条纹理更新路径、裁剪坐标到 NDC 的变换和 UV 插值。已确认理解默认投影下左下角的顶点坐标。按公式推算的 262144 个像素与参考 PPM 的 RGB 一致。[交互图](../cpp/0_Introduction/simpleCUDA2GL/simpleCUDA2GL.html)可切换路径或翻转 V，反查对应的 CUDA 线程。[自测](questions.md#从窗口反查纹素和线程) |
| 已讨论、加注释并运行 | [simpleDrvRuntime](knowledge.md#runtime-与-driver-混用) 用 Driver API 加载模块，用 Runtime 分配数组和流。对照[参数布局与最后一个有效线程](knowledge.md#从主机参数到最后一个线程)，区分[设备代码和 Linux 共享库](knowledge.md#设备代码与-linux-共享库)。 |
| 已讨论并加注释 | [vectorAddDrv](knowledge.md#vectoradddrv-的两种传参方式) 用 Driver API 完成向量加法。对照 [32 字节的指针数组与 28 字节的参数值](knowledge.md#offset-在数什么)，区分默认流中的执行顺序和主机等待。[自测](questions.md#参数数组和字节偏移) |
| 已理解、加注释并运行 | [vectorAddMMAP](knowledge.md#虚拟内存和多卡显存) 区分虚拟地址、物理显存、句柄和访问权限。用[交互图](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.html)查看相邻元素怎样落到两份物理分配里。[自测](questions.md#虚拟地址和显存分段) |
| 已讨论、加注释并运行 | [vectorAdd_nvrtc](knowledge.md#从源码到函数句柄) 从源码生成 CUBIN，按名称查找核函数，再启动计算。用[两个实验](knowledge.md#从报错定位到源码)区分函数查找失败和 GPU 结果与预期不符。 |
| 已讨论、加注释并运行 | [matrixMulDrv](knowledge.md#从主机找到矩阵乘法入口) 的入口选择、[分块点积](knowledge.md#四轮怎样算出同一个元素)、[共享内存中的读写](knowledge.md#自己搬入的数和乘法所读的数)和主机计时。[分块乘法图](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.html)保留常量与稀疏输入两种模式。另有 [cuBLAS 调用对照](knowledge.md#工程中怎样调用现成的矩阵乘法)，未接入原例。 |
| 已讨论、加注释并运行 | [matrixMulDynlinkJIT](knowledge.md#动态加载和即时编译各做什么) 区分 CPU 函数地址和 GPU 入口，追踪 [PTX 到 SASS 的寄存器复用](knowledge.md#从一条乘加读懂寄存器复用)及[块在 SM 上的驻留限制](knowledge.md#一个块怎样在-sm-上执行)。[PTX 逐段导读](../cpp/0_Introduction/matrixMulDynlinkJIT/extras/README.TXT) · [寄存器记录](../cpp/0_Introduction/matrixMulDynlinkJIT/sm75/registers.txt) |
| 已讨论、加注释并运行 | [simpleTextureDrv](knowledge.md#纹理数据和采样规则) 复习二维拷贝、纹理对象与归一化坐标。跟踪输出 `(300, 256)` 从[双线性采样](../cpp/0_Introduction/simpleTextureDrv/simpleTexture_kernel.cu#L59)到保存为灰度 194，并核对纹理句柄的参数偏移。[自测](questions.md#纹理句柄和灰度值) |
| 已讨论并加注释 | [simpleMultiGPU](knowledge.md#多卡分段求和) 用一个 CPU 线程给每张卡提交工作。跟踪线程 773 的跨步累加、块内归约和 CPU 汇总。[自测](questions.md#多卡提交和归约) |
| 已讨论并加注释 | [simpleP2P](knowledge.md#跨卡拷贝和远端读取) 用 UVA 判断拷贝方向，用 P2P 让核函数直接读取另一张卡上的输入。[交互图](../cpp/0_Introduction/simpleP2P/simpleP2P.html) · [自测](questions.md#谁在读另一张卡的显存) |
| 已讨论并加注释 | [simpleIPC](knowledge.md#跨进程共享显存和事件) 通过主机共享内存传递 CUDA 句柄，区分子进程提交工作和 GPU 完成写入。[自测](questions.md#进程屏障和跨进程事件) |
| 已掌握并加注释 | [cudaOpenMP](knowledge.md#主机线程选卡和数组分段) 用 OpenMP 让每个主机线程选卡、分配显存并处理自己的数组段，区分单段回传和所有线程汇合。[自测](questions.md#主机线程和分段下标) |
| 已讨论并加注释 | [simpleMPI](knowledge.md#按进程分发数据和汇总局部和) 用两个进程追踪原始数组下标 2560773，区分 GPU 开平方、CPU 局部求和和进程间归约。[自测](questions.md#进程编号和局部和) |
| 已讨论、运行并加注释 | [deviceQuery](knowledge.md#从设备属性读懂线程块限制) 区分设备属性、查表得出的核心数和[具体核函数的驻留上限](knowledge.md#一个-sm-能同时放几个块)。[自测](questions.md#设备属性与驻留上限) |
| 已讨论、运行并加注释 | [deviceQueryDrv](knowledge.md#driver-查询设备与当前上下文) 用 Driver API 逐项查询设备。对照[显存总量和空闲量](knowledge.md#查总量和查空闲量为什么不同)，区分[独立显存与主机内存映射](knowledge.md#独立显存与映射主机内存)。[自测](questions.md#设备句柄与显存查询) |
| 已阅读并加注释 | [topologyQuery](knowledge.md#按方向查询-gpu-互连) 按源和目标设备区分 P2P 查询方向，核对两处 `atomicSupported` 各自在问哪一条连接。[自测](questions.md#互连方向和原子操作) |
| 已确认理解、运行并加注释 | [reduction](knowledge.md#十种求和归约怎样分工) 跟踪线程、warp 和块的局部和，比较两种 [Cooperative Groups 归约](knowledge.md#两种分组怎样合并局部和)。[图解](../cpp/2_Concepts_and_Techniques/reduction/reduction.html) · [自测](questions.md#归约中的线程和分组) |
| 已讨论、运行并加注释 | [scan](knowledge.md#每个线程怎样得到自己前面的和) 从四个线程的共享内存读写跟到 [三个核函数传递块偏移](knowledge.md#一个数组跨越多个块时怎样接上前缀和)。[逐轮图解](../cpp/2_Concepts_and_Techniques/scan/scan.html) · [分组自测](questions.md#前缀和的分组边界) |
| 已讨论、运行并加注释 | [shfl_scan](knowledge.md#线程-37-怎样用-shuffle-得到前缀和) 从 T37 的块内前缀到跨块加回，再跟踪像素 (597, 2) 的[行扫描](knowledge.md#积分图的一行怎样分给-120-个线程)、[两轮 XOR](knowledge.md#行扫描结果由谁写回)和[列扫描](knowledge.md#积分图怎样跨行累加)。[离线图解](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.html) · [原例限制与上游修复](knowledge.md#shfl_scan-的校验与分组限制)。一维前缀和已确认理解，二维部分可用[写回下标](questions.md#四个线程怎样分配写入位置)和[同一列的下一批](questions.md#同一列的下一批从哪里接上)复习。 |
| 已运行、部分讨论并加注释 | [histogram](knowledge.md#同一批字节怎样分成-64-桶和-256-桶) 从首个 uint4 对照 64 桶和 256 桶，记录[各线程的写入位置](knowledge.md#直方图中的共享计数器)和[两遍合并](knowledge.md#局部直方图怎样合并)。[交互图](../cpp/2_Concepts_and_Techniques/histogram/histogram.html) · [自测](questions.md#同一批字节怎样分桶) |
| 已讨论、运行并加注释 | [scalarProd](knowledge.md#批量点积的三层循环) 块 1 依次完成向量对 1 和 129 的点积，跟踪 T37 的 4 个局部和怎样合并。[自测](questions.md#一个线程负责哪些乘积) |
| 已讨论、运行并加注释 | [reductionMultiBlockCG](knowledge.md#一次启动怎样合并多个块的结果) 跟踪组内归约、每块局部和与全网格同步，区分每块的线程 0 和全局线程 0。[交互图](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.html) · [自测](questions.md#哪个线程负责最后一次加法) |
| 已讨论、运行并加注释 | [threadFenceReduction](knowledge.md#最后一个取号的块怎样收尾) 对照两种取号顺序，跟踪[设备级栅栏、原子计数和块内同步](knowledge.md#设备级栅栏与块内同步)。[交互图](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction.html) · [取号自测](questions.md#最后一张票的编号) · [顺序自测](questions.md#哪一步保证能读到局部和) |
| 已讨论、运行并加注释 | [radixSortThrust](knowledge.md#排序后怎样找回原来的数据) 跟踪原下标如何随键移动，对照粒子按网格分组后的位置重排。[交互图](../cpp/2_Concepts_and_Techniques/radixSortThrust/radixSortThrust.html) · [自测](questions.md#排好序后应该读哪个粒子) |
| 已讨论、运行并加注释 | [sortingNetworks](knowledge.md#双调排序中八项怎样合并) 从 8 项的六轮比较到 [2048 项的跨段合并](knowledge.md#从全局内存合并切回共享内存)，对照奇偶归并、结果校验和[实际选型](knowledge.md#实际排序怎么选)。[交互图](../cpp/2_Concepts_and_Techniques/sortingNetworks/sortingNetworks.html) · [下标自测](questions.md#双调排序中线程负责哪两个位置) · [边界自测](questions.md#步长只剩一时还会跨段吗) |
| 已讨论、运行并加注释 | [streamOrderedAllocation](knowledge.md#流里的释放和池里的保留) 跟踪下标 263 的计算，比较两个函数在释放并同步后的在用量和池持有量。[逐步回放](../cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.html) · [自测](questions.md#释放后池里还有多少显存) |
| 已讨论、单卡已运行并加注释 | [streamOrderedAllocationIPC](knowledge.md#跨进程共享池和池中的分配) 从父进程导出池和分配，跟到[子进程轮转和回收](knowledge.md#子进程轮流写哪一块显存)。[轮转图](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.html) · [导入自测](questions.md#跨进程共享显存要传哪两样东西) · [同步自测](questions.md#只等自己的流够不够) |
| 已讨论、已加注释，双卡推演 | [streamOrderedAllocationP2P](knowledge.md#一张卡上的线程怎样读另一张卡的显存) 跟踪第二张卡上块 1 的线程 7 读写下标 263，核对跨卡权限、事件和最后一次访问。[两条流的交互图](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/streamOrderedAllocationP2P.html) · [自测](questions.md#能访问显存就能马上读吗) |
| 已讨论、运行并加注释 | [threadMigration](knowledge.md#两个主机线程怎样共用一个上下文) 比较每条 CPU 线程的上下文栈、共享的句柄、独立的显存分配和计数器的锁。[上下文栈交互图](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.html) · [自测](questions.md#一个线程弹出上下文会影响另一个线程吗) |
| 已讨论、运行并加注释 | [inlinePTX](knowledge.md#用内联汇编读取线程束内的编号) 对照 CUDA C++、PTX 和 SASS，解释为什么块大小取 250 时 CPU 参考值会失配。[线程编号交互图](../cpp/2_Concepts_and_Techniques/inlinePTX/inlinePTX.html) · [自测](questions.md#换块之后如何计算线程束内的编号) |
| 已讨论、加注释，自动测试通过 | [FunctionPointers](knowledge.md#用设备函数指针组合图像滤波) 对照 GPU 端按编号查表和 CPU 端选取设备函数指针，跟踪同一像素的四种结果。[交互图](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers.html) · [自测](questions.md#两个滤波函数分别在哪里选择) |
| 已讲两次、运行并加注释 | [boxFilter](knowledge.md#滑动窗口怎样复用上一个和) 从半径 2 的五项滑动和推到[真实图像的两次读写](knowledge.md#茶壶图中的两个线程)和合并访存。[交互图](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter.html) · [自测](questions.md#为什么要多减一格) |
| 已讲两次、运行并加注释 | [convolutionSeparable](knowledge.md#带权卷积为什么分两遍) 从横向 8 个输出、左右邻域，跟到[纵向 17 项乘加](knowledge.md#纵向卷积怎样接住横向结果)，比较三种共享内存布局。[交互图](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.html#column) · [自测](questions.md#多一格后哪两个线程仍然冲突) |
| 已讲解、运行并加注释 | [convolutionTexture](knowledge.md#纹理卷积的两次读取) 从同一个 texSrc 读取原图与中间图，比较偏移、取样坐标和边界寻址。[交互图](../cpp/2_Concepts_and_Techniques/convolutionTexture/convolutionTexture.html) · [自测](questions.md#同一个纹理能直接读到线性输出吗) |
| 已讲三次、运行并加注释 | [dct8x8](knowledge.md#从灰度到余弦系数) 从 CPU Gold 1 到 [两种 GPU 线程分工](knowledge.md#两种线程分工怎样算出同一个系数)、[定点数与同步](knowledge.md#定点变换中的三次同步) 和 [PSNR](knowledge.md#怎样读最后的测试结果)。[交互图](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.html) · [自测](questions.md#谁把整数系数搬回显存) |
| 已讲两次、运行并加注释 | [eigenvalues](knowledge.md#二分时一个线程负责什么) 跟踪单块二分和[多块分组](knowledge.md#大矩阵怎样把区间分给多个块)，对照输入、临时输出和有序下标。[4 阶图](../cpp/2_Concepts_and_Techniques/eigenvalues/eigenvalues.html#small) · [2048 阶图](../cpp/2_Concepts_and_Techniques/eigenvalues/eigenvalues.html#large) · [自测](questions.md#为什么读入和写出的位置不同) |
| 已讲两次、运行并加注释 | [imageDenoising](knowledge.md#一个像素怎样给邻居打分) 比较 KNN、NLM 和 [NLM2 的共享权重](knowledge.md#64个线程怎样共用一张权重表)。[前两种算法](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising.html) · [共享权重交互图](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising.html#nlm2) · [自测](questions.md#右邻权重很小还有贡献吗) |
| 已讨论、加注释并运行三种实现 | [interval](knowledge.md#一个线程怎样找出两个根) 对照一个线程的两次分叉、[两种栈](knowledge.md#为什么用两种栈)和[候选区间](knowledge.md#候选区间和实根有什么区别)。[回放](../cpp/2_Concepts_and_Techniques/interval/interval.html) · [自测](questions.md#第一次分叉能把两个根分开吗) |
| 已讲两次、加注释并离屏验证 | [particles](knowledge.md#一颗粒子怎样找到邻居) 用 703 号串起[网格索引](../cpp/2_Concepts_and_Techniques/particles/particles.html#s50)、[四颗邻居的贡献](../cpp/2_Concepts_and_Techniques/particles/particles.html#collision)与[点精灵光照](../cpp/2_Concepts_and_Techniques/particles/particles.html#sprite)。[索引自测](questions.md#同格的两个粒子各读哪个下标) · [碰撞自测](questions.md#竖直速度增加为什么仍会下落) · [着色自测](questions.md#着色器算出的高度写进深度缓冲了吗) |
| 已讲两次、运行并加注释 | [segmentationTreeThrust](knowledge.md#一个像素怎样选出合并对象) 从[选邻居](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTreeThrust.html#pixel)和[重建图](knowledge.md#怎样把像素合并成新图)讲到[分割树的还原](knowledge.md#同一个区域为什么有两张偏移表)。[首轮自测](questions.md#为什么读最后一条边却选了左邻居) · [重建自测](questions.md#为什么旧边-11-由新线程-1-处理) |
| 已讲解、运行并加注释 | [MC_EstimatePiInlineP](knowledge.md#为什么随机撒点能估算圆周率) 从面积估计讲到[采样误差](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/MC_EstimatePiInlineP.html#spread)和[线程分工](knowledge.md#一个线程怎样贡献七次命中)。[自测](questions.md#采样更多为什么单次误差反而变大) |
| 已合讲、运行并加注释 | [MC_EstimatePiInlineQ、MC_EstimatePiP 和 MC_EstimatePiQ](knowledge.md#四种估算圆周率的方法) 对照采样分布、二维配对和分段。[MC_SingleAsianOptionP](knowledge.md#从一个点到一条路径) 对照时间上的连乘和路径间的并行。 |
| 已讲解、注释并运行 | [EGLStream_CUDA_Interop](knowledge.md#一帧图像怎样通过-eglstream-交接) 在同一设备上用两个上下文传递图像，比较[指针、数组和 4 种组合](knowledge.md#四种图像传输与像素偏移)。 |
| 已讲解、加注释并运行单卡路径 | [EGLStream_CUDA_CrossGPU](knowledge.md#两个进程如何共用一条-eglstream) 对照[跨进程传流](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/EGLStream_CUDA_CrossGPU.html#ipc)和[一个字节的三次写入](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/EGLStream_CUDA_CrossGPU.html#byte)。 |
| 两版均已讲解、运行并加注释 | [simpleCudaGraphs](knowledge.md#同一张图为什么能算出不同的和) 用[离线演示](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs.html)对照流捕获、手动添加依赖和六次启动。 |
| 两讲已看懂、注释并运行 | [graphConditionalNodes](knowledge.md#条件节点等谁又选哪个分支) 对比分支数量和前驱数量，再[回放两种循环](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.html#loops)。 |
| 已讲解并注释，六条路径均运行 | [graphMemoryNodes](knowledge.md#图里的显存从哪一步开始能用) 对照[双流与三个事件](knowledge.md#两条流怎样用三个事件保护同一份平方)和[图外释放](knowledge.md#同一张计算图怎样在图外释放三次)。 |
| 已讲解、注释并运行 | [graphMemoryFootprint](knowledge.md#八张图究竟占多少显存) 对照[四组显存读数](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.html)，区分分配结束和物理内存回收。 |
| 两讲已讲解并注释，三种模式均已运行 | [jacobiCudaGraphs](knowledge.md#为什么每轮交换两个解向量) 从线程 3 的写回地址追到[两种图更新](knowledge.md#同一张图怎样交换两个指针)，可[模拟第 2 轮漏更新](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobiCudaGraphs.html#methods)。 |
| 已讲解、注释并运行 | [StreamPriorities](knowledge.md#先提交的流会先跑完吗) 对比两条流的事件时间线，[交换优先级](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.html)后跟踪同一个线程搬运的元素。 |
| 已讲解、注释并运行 | [binaryPartitionCG](knowledge.md#一个-warp-怎样按奇偶分组) 跟踪[同一 lane 的两轮输入](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.html)，对照组内编号、归约与原子加。 |
| 两讲已讲解、注释并运行 | [warpAggregatedAtomicsCG](knowledge.md#一次原子加怎样分出多个下标) 比较[两组先后申请位置](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.html)，再对照[同组成员分配下标与求最大值](knowledge.md#同一个桶里分别写下标和最大值)。 |
| 三讲已讲解并加注释，八个版本均已运行 | [globalToShmemAsyncCopy](knowledge.md#谁在等共享内存里的数据) 从[单阶段读写](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.html)到[四个槽的复用](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.html#stages)，再到[线程分工与 B 地址](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.html#roles)。 |
| 三讲已复习到乘加，待确认跨批累加 | [cudaTensorCoreGemm](knowledge.md#一个-warp-如何算出一块矩阵) 从线性层和列主序 B 走到 [lane 9 的八个输出](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.html#lanes)，再看[两种 warp 分工](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.html#block)、[输入复用和写回](knowledge.md#六个输入片段如何完成八次乘加)。 |
| 一讲已讲解并加注释，未运行 CUDA | [bf16TensorCoreGemm](knowledge.md#bf16-搬运与混合精度) 用[两种分批配置](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.html)跟踪线程 0 和 144，区分[提交、等待和块同步](knowledge.md#提交后为什么可以推进指针)。 |
| 一讲已讲解并加注释，未运行 CUDA | [dmmaTensorCoreGemm](knowledge.md#dmma-的双精度乘加) 对照[逐线程与整组复制](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.html)，跟踪 8 × 8 × 4 的乘加和[换行、换批的区别](questions.md#换行和换批各改哪个下标)。 |
| 一讲已讲解并加注释，未运行 CUDA | [immaTensorCoreGemm](knowledge.md#imma-的整数乘加与量化) 用[线程搬运图](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.html#copy)对照 UINT8 与 INT32，计算[量化零点与整数系数](questions.md#零点和系数分别在哪里起作用)的影响。 |
| 一讲已讲解并加注释，未运行 CUDA | [tf32TensorCoreGemm](knowledge.md#tf32-的输入精度与矩阵乘加) 对照[输入精度](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.html#precision)、[换步与换批](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.html#copy)，区分 FP32 存储、TF32 乘数和 FP32 累加。 |
| 一讲已讲解、加注释，原例已运行 | [newdelete](knowledge.md#newdelete-的对象和存储) 从[设备指针槽和共享数组](../cpp/3_CUDA_Features/newdelete/newdelete.html#lifetime)跟到[线程 6](../cpp/3_CUDA_Features/newdelete/newdelete.html#stack)，再[核对有效值的数量](questions.md#空槽数量对不对)。 |
| 一讲已讲解、加注释，原例已运行 | [ptxjit](knowledge.md#ptxjit-从两行代码到一次显存写入) 从[构建 PTX](../cpp/3_CUDA_Features/ptxjit/CMakeLists.txt#L59) 到[加载模块](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L200)和[传入数组指针](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L276)。用[离线图](../cpp/3_CUDA_Features/ptxjit/ptxjit.html#thread)查看同一线程的下标与字节偏移。 |
| 一讲已讲解、加注释，已验证无窗口路径 | [bindlessTexture](knowledge.md#bindlesstexture-的两次采样) 从 [4 × 4 句柄表](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L352) 追到 [d_output 里的 RGBA](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L149)，复核[生成图层与选择图层](knowledge.md#生成图层和选择图层)和[全零输入漏报](knowledge.md#全黑参考图怎样通过了检查)。 |
| 一讲已讲解、加注释，已验证普通显存 | [cudaCompressibleMemory](knowledge.md#cudacompressiblememory-的分配与有效带宽) 从[设置属性](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L38)、[查询实际分配](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L101)到[设置读写权限](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L128)。[线程 6](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L53) 依次处理 6、6150、12294 等下标。对照[带宽公式](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L147)和[映射回收](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L158)。 |
| 两讲已讲解并加注释，分段验证 | [dmabufInterop](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L153) 对照 DRM PRIME 导出与导入。跟踪下标 518、[文件描述符传递](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop_helpers.h#L52)和[读完后的确认](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L269)。 |
| 一讲已讲解并加注释，单卡运行 | [memMapIPCDrv](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L655) 由父进程[创建并导出](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L200)物理分配，每个子进程[映射全部缓冲区](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L240)后轮换写入。 |
| 一讲已讲解并加注释，分组对照已运行 | [localityDomains](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L44) 对照[按域拆分 SM](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L99)和[指定内存池位置](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L147)，区分硬件局部域与软件请求的 SM 组。 |
| 一讲已讲解并加注释，普通 VMM 对照已运行 | [localityDomainsDrv](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp#L42) 对照[按域选择计算资源](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp#L88)和[按域分配显存](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp#L165)，观察两份物理分配如何共用一段连续虚拟地址。 |
| 两讲已讲解并加注释，单卡对照已运行 | [cftUnicastPut](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L496) 通过单播逻辑端点发整块数据，对照额外标志和[累计接收字节数](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L284)两种通知方式。 |
| 一讲已讲解并加注释，原例已运行 | [cdpSimplePrint](../cpp/3_CUDA_Features/cdpSimplePrint/cdpSimplePrint.cu#L79) 对照每个线程各启动一个子网格和每块仅启动一次，区分打印记录中的父线程号与当前块编号。 |
| 一讲已讲解并加注释，原例已运行 | [cdpSimpleQuicksort](../cpp/3_CUDA_Features/cdpSimpleQuicksort/cdpSimpleQuicksort.cu#L73) 每个网格一个线程分区，独立子网格处理左右两段，小区间由当前线程做选择排序。 |
| 三讲已讲解并加注释，原例及对照已运行 | [cdpAdvancedQuicksort](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L156) 从 [Warp 分配下标](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.html#partition)到[计数和递归](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.html#dispatch)，再看[环形记录与双调收尾](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.html#ring)。 |
| 一讲已讲解并加注释，原例和跟踪版已运行 | [cdpBezierTessellation](../cpp/3_CUDA_Features/cdpBezierTessellation/BezierLineCDP.cu#L64) 父线程按形状分配顶点并发起子网格，子线程各算一个位置。[拖动中间控制点](../cpp/3_CUDA_Features/cdpBezierTessellation/cdpBezierTessellation.html) |
| 两讲已讲解并加注释，原例和跟踪版已运行 | [cdpQuadtree](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L280) 从[根节点按象限分区](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.html#result)到[子网格递归、叶子回拷和 CPU 校验](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.html#tree)。 |
| 已讲解并加注释，原例和对照已运行 | [cubDeviceFind](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.cu#L291) 条件查找、查询临时空间和[有序表上下界](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.html#bounds)。 |
| 已讲解并加注释，原例和分界对照均已运行 | [cubDeviceSegmentedScan](../cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/cubDeviceSegmentedScan.cu#L209) 切换[分界位置](../cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/cubDeviceSegmentedScan.html#offsets)，对照一段内排除当前值或包含当前值的结果。 |
| 已讲解并加注释，原例和两组对照均已运行 | [cubDeviceTransform](../cpp/4_CUDA_Libraries/cubDeviceTransform/cubDeviceTransform.cu#L168) 跟踪下标 2，从[按下标生成第三个输入](../cpp/4_CUDA_Libraries/cubDeviceTransform/cubDeviceTransform.html#single)到[一次写回两个结果](../cpp/4_CUDA_Libraries/cubDeviceTransform/cubDeviceTransform.html#multi)。 |
| 已讲解并加注释，原例与两个视图对照均已运行 | [libcuxxMdspan](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L188) 跟踪[两种转置](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.html#view)和[裁剪区域的步长](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.html#roi)，区分元数据和实际矩阵存储。 |
| 已讲解并加注释，两个配置及种子对照已运行 | [libcuxxRandom](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.cu#L151) 从线程 2 的种子跟到四路样本，[切换块数和轮次](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.html#thread)对照写入位置与全体样本的分布。 |
| 两讲已讲解并加注释，图与普通路径均已运行 | [conjugateGradientCudaGraphs](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L136) 从 [CSR 和首轮](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.html#iteration)跟到[后续 7 次图启动](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.html#replay)，[查看实际捕获的 21 个节点](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.html#nodes)。 |
| 一讲已讲解并加注释，原例与四行对照已运行 | [conjugateGradientMultiBlockCG](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L302) 在一个核函数里完成迭代。[跟踪 12 个块的点积](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.html#dot) · [跨块读写](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.html#edge) · [六次同步](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.html#sync) |
| 一讲已讲解并加注释，原例跳过，单卡对照已运行 | [conjugateGradientMultiDeviceCG](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L380) 看[交错分行](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.html#rows)、[跨卡握手](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.html#sync)、[首次乘法的依赖](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.html#edge)和[分层汇总](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.html#dot)。 |
| 一讲已讲解并加注释，完整目标跳过，原核函数另行验证 | [cudaNvSci](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L627) 对照[两个缓冲区](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.html#buffers)、[两条流](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.html#wait)与[同一像素的两个线程](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.html#pixel)。 |
| 一讲已讲解并加注释，原例和对照均已运行 | [jitLto](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L159) 从[两个 getLTOIR](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L182)到[同一个链接句柄](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L217)，对照[普通调用与内联](../cpp/4_CUDA_Libraries/jitLto/jitLto.html#link)。跟踪 block 1 的线程 3 从设备数组偏移 524 字节处读写。[知识笔记](knowledge.md#两份设备源码怎样合成一个内核) |
| 一讲已讲解并加注释，原例和独立修复版已运行 | [lineOfSight](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L121) 从[串行维护最高仰角](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L372)到[三个阶段](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L268)，用[共线的两个点](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.html#scan)区分追平和严格创新高。[知识笔记](knowledge.md#从仰角到地形可见性) |
| 一讲已讲解并加注释，原例及独立测试已运行 | [oceanFFT](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L203) 将[随机初始谱](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L423)按时间更新，用 [cuFFT](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L471) 合成海面，借[两份 VBO](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L475) 给 [GLSL](../cpp/4_CUDA_Libraries/oceanFFT/data/ocean.vert#L15) 传高度与坡度。[单波实验](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.html#check)检查原文件测试漏过的错误。 |
| 一讲已讲解并加注释，原例及独立修复版已运行 | [randomFog](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L694) 对比 XORWOW、Sobol 与扰乱版 Sobol。从[按维度取数](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L206)到[球内均匀采样](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L184)，再由[主机顶点数组](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L784)画点。[离线图](../cpp/4_CUDA_Libraries/randomFog/randomFog.html#memory)可改变维数、顺读方式和取样间隔。 |
| 已加注释，未单独讲解 | 第 5 章 [22 个备查示例](knowledge.md#第五章按问题查源码)，涵盖图像、变换、模拟、采样和 D3D11。[三个可选自测](questions.md#第五章查代码时先看哪里)。 |
| 可穿插复习 | [simpleStreams](../cpp/0_Introduction/simpleStreams/simpleStreams.cu) 已在 T400 运行过，可回顾流间依赖。 |

## 最近的运行验证

如无其他说明，使用 NVIDIA T400（计算能力 7.5）和 CUDA 13.2。下面的命令从仓库根目录运行。后续示例的运行结果仅用于确认本机可以执行。

| 命令 | 实际输出 |
| --- | --- |
| `./build/simpleCooperativeGroups/simpleCooperativeGroups` | 整块求和得到 2016，四个小组分别得到 120。 |
| `./build/simpleVoteIntrinsics/simpleVoteIntrinsics` | 三项投票测试均输出 `OK`。 |
| `./build/simpleAWBarrier/simpleAWBarrier` | `Result = PASSED`。原有的 [pragma](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L189) 仍有编译警告。另用临时程序核对了每轮归约和两个数组各 1000 万个输出值，均符合预期。 |
| `./build/simpleAttributes/simpleAttributes` | T400 的 `persistingL2CacheMaxSize` 为 0，在[设备检查](../cpp/0_Introduction/simpleAttributes/simpleAttributes.cu#L201)处返回 `EXIT_WAIVED`（2）。核函数未运行，没有实测性能数据。 |
| `./build/cdpQuadtree/cdpQuadtree` | T400 上原例输出 `Results: OK`。临时跟踪版已核对[根节点的 6 × 16 个值](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.html#scan)和[整棵树](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.html#tree)的 193 个节点、3594 次分区写入、1024 个最终位置。可对照 [35 个点的例子](simpleVoteIntrinsics.md#让一个-warp-分批处理-35-个点)。 |
| `./build/cubDeviceFind/cubDeviceFind` | T400，CUDA 13.2.51，CCCL 3.3.3。三组结果为 `10`、`{1,2,3,4}`、`{1,1}` 和 `{3,3}`，均为 OK。临时程序另测乱序、无匹配和末尾边界，[交互图](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.html#bounds)对照 11 组 GPU 双边界结果。 |
| `./build/cubDeviceSegmentedScan/cubDeviceSegmentedScan` | 原例两项 OK。临时跟踪块 2 的线程 0，另测 21 种三段切法和整段对照，两种运算共 352 个结果与 [CPU 及交互图](knowledge.md#cubdevicesegmentedscan-从哪里重新开始)一致。 |
| `./build/cubDeviceTransform/cubDeviceTransform` | T400，CUDA 13.2.51，CCCL 3.3.3。两项 OK，结尾 Done。临时副本验证了 `-151.5 → -151` 和[交换输出迭代器](../cpp/4_CUDA_Libraries/cubDeviceTransform/cubDeviceTransform.html#multi)后 `sum[2] = 2`、`diff[2] = 18`。 |
| `./build/libcuxxMdspan/libcuxxMdspan` | T400，CUDA 13.2.51，CCCL 3.3.3，DLPack 1.3。按行缩放和转置均为 OK，结尾 Done。临时程序与[交互图](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.html#transpose)逐项核对 64 个位置和 4 × 4 区域。 |
| `./build/libcuxxRandom/libcuxxRandom` | T400，CUDA 13.2.51，CCCL 3.3.3。默认配置每种分布 4,194,304 个样本，`--blocks 1` 时各 65,536 个。原例打印统计值和 Done。临时计数版的第一个块与原核函数逐项一致。[实测图](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.html#hist) |
| `./build/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs` | T400，CUDA 12.1.1，默认开启图。首轮残差范数 `4.449882e+01`，第 8 轮 `1.600115e-06`。另用临时跟踪版核对[四行算例](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.html#csr)和原始规模，首轮的中间值见[记录](knowledge.md#共轭梯度的第一轮)。再对照临时副本中的 `WITH_GRAPH=0` 与 `WITH_GRAPH=1`，同一输入下最终解逐字节一致。详见[回放记录](knowledge.md#图里哪些值会随回放变化)。 |
| `./build/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG` | T400，CUDA 12.1.1，原例 `PASSED`，残差范数 `1.600115e-06`。跟踪版核对 12 块 × 512 线程、初次点积和 8 轮迭代。四行对照 2 轮结束。[数值记录](knowledge.md#多块协作如何完成共轭梯度) |
| `./build/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG` | T400，CUDA 13.2.51，直接用 nvcc 构建。仅一张卡，原例和 [PR #515](https://github.com/NVIDIA/cuda-samples/pull/515) 版均返回 `EXIT_WAIVED`（2）。[单卡分阶段与两块对照](knowledge.md#首轮的跨卡依赖)核对分界行、17 次点积与独立验算。双卡运行待验证。 |
| `(cd build/cudaNvSci/event && ./event)` | T400、CUDA 13.2.51。缺少 NvSciBuf 和 NvSciSync，原目标在 CMake 配置时跳过。此命令运行[普通 CUDA 对照](knowledge.md#用普通-cuda-对照两个核函数)，中心像素 `(194,196,188,0) → (194,194,194,0)`，写出 `teapot1024_out.ppm`。未验证 NvSci 导入与外部信号量。 |
| `./build/jitLto/jitLto` | T400、NVRTC 与 nvJitLink 13.2.51。末项 `29074.5`，打印 `PASSED!`。额外在[临时副本](knowledge.md#复现三份机器码和一次链接错误)中取出 cubin 和原始输出。三个成功版本的 4096 个 float 逐位一致。只漏加第二份 IR 时，`nvJitLinkComplete` 报未解析的 `_Z7computefff`。 |
| `./build/lineOfSight/lineOfSight` | T400、CUDA 13.2.51。默认 10000 × 100 地形打印 `Test passed`。只换成 3774 × 110 即在下标 380 复现并列最高角的分歧。[PR #516](https://github.com/NVIDIA/cuda-samples/pull/516) 修复版通过这两种尺寸与 102 组固定角度测试。另有一组近似相等的角度因两端舍入差异仍有分歧，详见[复现和适用范围](knowledge.md#共线时到底比较谁)。 |
| `(cd build/oceanFFT && ./oceanFFT -qatest)` | T400、CUDA 13.2.51、cuFFT 12.2.0.37。65536、131072 个 float 比较均为 `OK`。独立离屏副本验证 7 帧映射和着色，另测单对频率。[PR #517](https://github.com/NVIDIA/cuda-samples/pull/517) 的确定性检查能检出原例漏过的 7 种错误，见[验证范围](knowledge.md#海面测试究竟检查了什么)。 |
| `(cd build/randomFog && ./randomFog -qatest)` | T400、CUDA 13.2.51、cuRAND 10.4.2.51。1200000 个 float 比较通过。实心球半径 0.5 内有 25117 个点。另在虚拟显示器中运行原 GLUT 程序，检查形状和生成器切换。独立 [PR #518](https://github.com/NVIDIA/cuda-samples/pull/518) 修正初始化顺序，默认输出文件逐字节不变。[复现细节](knowledge.md#生成器和批量大小谁先就位) |
| `./build/reduction/reduction -n=65536 -threads=128 -kernel=7` | CPU 和 GPU 结果相同，输出 `Test passed`。 |
| `./build/reduction/reduction -n=256 -kernel=8`，再改用 `-kernel=9` | 原例随机输入，两次均为 1 个块、128 个线程，CPU 和 GPU 都得到 32454。另用临时程序传入连续整数 1～256，两版都得到 32896。 |
| [上游修复 PR #479](https://github.com/NVIDIA/cuda-samples/pull/479) 的独立构建 | CUDA 13.2 编译 SM 7.5 和 SM 8.0 目标，在 T400 上核对 459 次启动的各块输出和 45 次原例运行结果，均通过。SM 8.0 只做了编译检查。[问题与验证方式](knowledge.md#原例与上游修复的区别) |
| 运行原例 `scan` | 加注释前，原例的 9 种短数组和 8 种长数组均输出 `Results Match`。另用连续整数核对了各阶段的输出。加注释后未重新构建学习分支。 |
| 在临时目录运行 `shfl_scan` | 原例在 T400 上输出 `Test Sum: 65536`、一维校验差为 0、行扫描差为 0、积分图右下角为 2073600。另在临时副本记录了一维扫描的中间值，全 1 和仅将前四项改成 1～4 的两组输入均逐项核对了 65536 个输出。行、列两遍也分别核对了 2073600 个结果，均符合预期。添加注释后没有重新编译学习分支。 |
| 临时目录运行 `histogram` 原例 | 默认输入 67108864 字节，64 桶和 256 桶均与 CPU 匹配。另用临时副本核对了桶 14 从 2 到 7、247 和 1047900 的过程。加注释后未重新编译学习分支。 |
| 临时目录运行 `scalarProd` 原例与对照输入 | 加注释前原例输出 `L1 error: 2.745062E-08` 和 `Test passed`。另设第 v 对的 A 全为 v + 1、B 全为 1，原核函数和打印中间值的临时副本均逐项通过 256 个结果的检查，C[1] = 8192，C[129] = 532480。加注释后未重新编译。 |
| 临时目录运行 `reductionMultiBlockCG` | 默认 6 个块，每块 1024 个线程，GPU 和 CPU 均输出 1.992401361465。原程序传 `--n=256 --threads=64 --maxblocks=2` 实际为 2 块 × 1024 线程。另用临时程序直接调用原启动函数，指定 2 块 × 64 线程，输入 1～256 得 32896。用记录中间值的临时副本核对了每个线程、每个组和两个块的结果。加注释后未重新编译学习分支，另在浏览器核对了图中全部 128 个线程和两种到达顺序。 |
| 临时目录运行 `threadFenceReduction` | 默认 1048576 项、64 块 × 128 线程，GPU 和 CPU 分别输出 0.062298238277、0.062298242003，通过原例校验。另用 `--n=256 --threads=64 --maxblocks=2` 通过随机输入校验。临时程序用 1～256 调用原函数得到 [32896, 24640]，在记录中间值的副本上分别延迟两个块的取号，均核对了 128 份线程局部和及收尾块 64 份输入。 |
| `threadFenceReduction` 第二次对照 | 默认规模下，单次启动、`--multipass`、`--multipass --cpufinal` 和 `--multipass --cputhresh=64` 都通过原例校验。用 nvcc 13.2.51 和 nvdisasm 查看了 sm_75 的 64 线程特化。临时的设备级 acq_rel 版本每次改变输入，验证了 100 次总和、第二块的局部和以及计数器清零。学习分支加注释后未重新编译。浏览器中核对了 128 个线程的读数、五轮组内归约和两种取号次序。 |
| 临时目录运行 `radixSortThrust` | 默认 1048576 项，整数和浮点键各试了仅排键和键值对两种模式，四次均输出 `Test passed`。另用临时副本固定 6 个整数键，核对了原下标没有重复或遗漏、逐项对应原键。粒子部分仅作源码对照。学习分支加注释后未重新编译，在浏览器核对了交互图的六种模式和两轮分桶。 |
| 临时目录运行 `sortingNetworks` | 原版双调排序的 15 种长度均通过键和键值对应校验，均报告不稳定。另以 1 块 × 512 线程直接调用原版短数组核函数处理 128 组长度为 8 的输入。临时副本逐轮记录了第一组的比较位置、键和原下标，全部 1024 项的最终结果与原版一致。图解的六轮结果和 24 对位置已在浏览器核对。 |
| T400 单独核对长数组和奇偶归并 | 临时程序调用两个原版排序入口，单组 2048 项的升序、降序和键值对应均通过。临时核函数副本跟踪了最大键在共享内存的十轮移动，另用 256 组 8 项记录奇偶归并中第一组的六轮结果。已用浏览器核对交互图的 11 个步长和奇偶归并后四轮，检查了 375 像素宽度。原工程目标仅包含双调排序。学习分支加注释后未重新编译。 |
| 临时目录运行 `streamOrderedAllocation` | 在 T400 运行 Release 原例，两个函数均通过，第二个函数的 20 轮事件计时为 30.225056 ms。临时副本在原有同步点读到默认阈值下池持有 0 MiB，高阈值下第 1、2、20 轮结束后池均持有 32 MiB，应用在用量均为 0。额外同步采样的副本用于观察中间值。浏览器核对了 12 个状态、浅色和深色显示及 375 像素宽度。学习分支加注释后只检查差异。 |
| 临时目录运行 `streamOrderedAllocationIPC` | T400 单卡，1 个父进程和 1 个计算子进程。原例执行完成，未输出校验不匹配。系统调用记录显示共享内存大小为 2200 字节，父进程发送的池文件描述符为 40，子进程收到的为 5。临时副本由父进程先写入字节 42 并同步，子进程导入后读到 42，核函数写入 0，子进程退出后父进程回读到 0。核函数启动 48 个块，每块 128 个线程。轮转图在 1040 和 375 像素宽度下核对过单卡至三卡的六个轮次状态，多卡结果来自公式推演。加注释后只检查差异。 |
| 主机端复现 `streamOrderedAllocationP2P` 的输入 | 本机 C 库从种子 1 生成 1,048,576 个输入，整除后全为 0。交互图在浏览器中核对了两种输入、三种依赖条件和 1060、375 像素两种宽度。单卡环境未执行双卡路径，源码加注释后只检查差异。 |
| 临时目录运行 `threadMigration` | T400、计算能力 7.5，Release 原例使用 2 个工作线程，校验通过。临时副本在两个线程都完成分配后加入主机屏障，用 `cuCtxGetCurrent` 验证二者同时选中同一个上下文，两个 128 字节的设备地址不同。两份回读的下标 0、7、31 都为 32、25、1，成功计数为 2。浏览器在 1060 和 375 像素宽度下分别核对两种退出顺序、七个步骤和 32 个线程下标。添加注释后只检查差异。 |
| 临时目录运行 `inlinePTX` | T400、CUDA 13.2、sm_75，Release 原例打印 `Test Successful.`。临时程序调用原核函数和 CPU 参考函数，长度 1000，每块 256 个线程时完全一致，改为 250 时从下标 250 起有 750 项不同。两次 GPU 结果都与块内线程下标模 32 一致。另用 nvcc 和 nvdisasm 查看同一核函数的 PTX 与 SASS。浏览器在 1000 和 375 像素宽度下分别核对两种配置的全部 2000 项，添加注释后未重新编译。 |
| 临时目录运行 `FunctionPointers` | T400、CUDA 13.2，临时目录提供 GLUT 依赖。原例无窗口模式 0、1、2 通过，三张图的像素与对应参考图完全相同。另用临时程序链接原例的 CUDA 目标文件，测试两条计算路径各四种组合，亮度为 1，每次 262144 个像素都与 CPU 计算一致。交互图在 1000 和 375 像素宽度下分别核对四个相邻像素的 32 个结果。添加注释后只核对差异和链接，未重新编译或运行。 |
| 临时程序调用 boxFilter 的两个浮点全局内存核函数 | T400 上半径 1、2、3 各检查 64 个中间值和 64 个最终值，与 CPU 直接求和的绝对误差均不超过 0.0001。交互图在浏览器 1000 和 375 像素宽度下分别核对了全部 384 个结果，误差不超过显示精度。 |
| 临时目录运行 boxFilter 的 RGBA 路径 | CUDA 13.2，Release，原例半径 14 和 22 的单轮结果逐字节匹配参考图。没有启动 GL 窗口。临时程序链接原核函数，半径 14 时 (782, 132) 的下标为 135950。横向块 2 的线程 4 和纵向块 12 的线程 14 得到的 RGB 依次为 (134, 127, 93)、(105, 100, 73)，原图为 (135, 126, 90)。另用同一纹理对象对比整数采样和加半个像素的采样。浏览器在 1000 和 375 像素宽度分别核对了交互图中 3 条访存指令的 96 个地址。添加注释后只核对差异和链接，未重新编译或运行。 |
| 原例 convolutionSeparable 与临时回读程序 | T400、CUDA 13.2、Release。原例运行 16 次计时迭代，最终相对 L2 误差为 0，输出 Test passed。临时程序链接原例的 GPU 和 CPU 实现，分别对照横向中间图和最终输出，每张 9,437,184 项均相等。浏览器中第 132 行的 3072 个横向结果全部吻合。 |
| 列卷积的布局对照实验 | 三种布局各对照 9,437,184 项，全都和 CPU 相等。两次独立测试的列卷积中位数均约 4.7、1.54、1.28 ms，依次对应第二维 80、81、82。[测试方法与 SASS](knowledge.md#从源码核对到指令和计时)。浏览器对照 8 个输出、136 个乘积和三种布局下的 13,056 个线程访问，另查窄屏显示。加注释后只检查原有代码、差异与链接，未重新编译。 |
| convolutionTexture 原例及临时对照 | T400、CUDA 13.2，3072×1536，原例相对 L2 误差为 0，Test passed。默认模板和临时副本的普通循环分别回读横向与纵向结果，每遍均有 4,718,592 项与 CPU 完全一致。实测含半像素坐标、边缘和复制前后的纹理值。交互图核对了两种采样位置、三个数据传递阶段及三种边界策略。加注释后只核对差异和链接，未重新编译。 |
| dct8x8 原例及输入对照 | T400、CUDA 13.2，512×512，Test passed。Gold 1 对 CUDA 1、Gold 2 对 CUDA 2、Gold 2 对 CUDA short 分别为 62.845787、66.982300、40.958466 dB。五张重建图与仓库参考 BMP 逐字节相同。独立检查发现原版 BMP 像素起点偏早 84 字节，临时副本按文件头定位后灰度全对，已有 [PR #377](https://github.com/NVIDIA/cuda-samples/pull/377)。交互图用原版数据核对四个图块和三种模式。 |
| dct8x8 两个浮点版本 | T400 上的临时测试按相同方式计时，正向核函数单次约 154.43 和 30.85 微秒。临时副本回读两版的第一遍结果，最终系数与各自原核函数逐项一致。第二讲交互图核对 4 个图块的中间值、正变换和量化值。另测 [CUDA 2 的共享行跨度](knowledge.md#多放一列怎样改变访问位置)。 |
| dct8x8 定点版与误差检查 | T400、CUDA 13.2，定点正逆变换各阶段在四个图块上与交互图一致，最终 BMP 与原例逐字节相同。独立 CUDA Event 对照每批 32 份原输入，预热 8 批、计时 21 批，交替先后取每批平均的中位数，CUDA 2 约 31.87 微秒，short 约 23.30 微秒。只计正变换，原地运算每次都使用新输入。[上游修复 PR #493](https://github.com/NVIDIA/cuda-samples/pull/493) 的独立构建通过 18 组误差测试，原例五张输出与八个 PSNR 数字保持一致。 |
| eigenvalues 的两种输入 | T400、CUDA 13.2，计时参数设为 1。4×4 跳过自检，临时副本复核 20 轮共 71 次计数，四项结果对 LAPACK 的最大绝对误差约 3.70 × 10⁻⁶。默认 2048×2048 通过参考文件校验，复核 354 个区间和全部结果名次，对 LAPACK 的最大绝对误差约 5.61 × 10⁻⁶。[命令](knowledge.md#新区间为什么交给线程三) · [多块结果核对](knowledge.md#从输入下标到临时下标再到名次) |
| imageDenoising 无窗口路径 | T400、CUDA 13.2，在临时目录提供 GLUT 依赖。原例四种输出与各自参考图的 RGB 逐通道比较，最大差 1。网页 3 个样点的 294 个候选权重与 GPU 记录的绝对差均小于 10⁻⁶。[复现与对照](knowledge.md#如何复现降噪输出) |
| imageDenoising 的 NLM 和 NLM2 | T400、CUDA 13.2，320×408 原图，两种核函数单次耗时中位数约 15.026 和 0.501 ms。交互图中两个完整块的输出与 GPU 一致，128 个共享权重的最大绝对差小于 10⁻⁷。单独核对了 NLM2diag 在块 (8,28) 的诊断颜色。[测量范围与结果](knowledge.md#比较次数和实测耗时) |
| interval 三种实现 | T400、CUDA 13.2，原例三个模式均正常退出。独立程序对照每种实现的 65536 个方程与 CPU 参考，端点按原容差匹配。用解析解核对后，线程 0、58 各有一个多余候选。回放四线程共 72 步。[结果与计时](knowledge.md#复现区间求根和核对计时) |
| particles 网格和邻域 | T400、CUDA 13.2。原版参考文件模式输出 OK，另以默认时间步长运行 100 步。用独立程序核对第 1、50、100 步的格号、排列与区间。703 号各有 26、35、53 颗候选。[记录与复现](knowledge.md#如何核对粒子位置) |
| particles 碰撞和离屏绘制 | T400、CUDA 13.2、EGL 与 OpenGL 4.6。第 49～51 步无窗口路径和 GL 路径的位置、速度、排序副本及索引一致。复算 703 号速度，各分量误差小于 10⁻⁹。另验证白色点的 6 个片元。[实测范围](knowledge.md#离屏实测怎样核对) |
| segmentationTreeThrust 首轮与后续各层 | T400、CUDA 13.2。默认输入 1,228,800 个像素和 4,910,720 条边，第一轮生成 338,341 个区域。原例的两张对照图逐字节一致。另用临时副本核对原图 10 层、小图 2 层的重建与着色。[原例命令](knowledge.md#怎样核对首轮像素分组) · [分层核对](knowledge.md#原图的-1281-号去了哪里) |
| MC_EstimatePiInlineP | T400、CUDA 13.2、cuRAND 10.3.2.106 头文件。默认单精度命中 78438 次，估计值 3.137520。另在四档样本数上核对 256 个种子的分布，回读其中 8 组默认样本量的落点和块计数。[复现与验证](knowledge.md#怎样复现蒙特卡洛实验) |
| 其余四个 MC 示例 | T400 上 [四例单、双精度](knowledge.md#四个示例的复现与核对)运行通过。两种 Sobol 在 10 万点时相差 85 次命中，另两档点数的样本集合相同。亚式期权单精度 5.17157，双精度 5.16834。 |
| EGLStream_CUDA_Interop | [原例和临时副本](knowledge.md#怎样确认帧传输正确)在 T400 跑通 8 帧。独立的[上游 PR #497](https://github.com/NVIDIA/cuda-samples/pull/497)修复单帧校验失败仍报通过的问题。逐帧注入单字节错误后，修复版均释放对应帧并返回 1。 |
| EGLStream_CUDA_CrossGPU | T400 默认 10 轮、20 帧，两个进程都正常退出。临时副本核对 60 次字节变化和 20 次归还地址。`-crossdev` 跳过。独立修复后的 6 组参数[都已验证](knowledge.md#怎样验证跨进程和跨设备)。 |
| simpleCudaGraphs | T400 两版均有 5 个节点，各打印 6 次，和 CPU 独立求和匹配到显示的 6 位小数。[临时副本](knowledge.md#跟踪一个线程并验证结果)核对 4 条边、回调次数、块和与总和，未计时。另对照[手动添加或遗漏首条依赖](knowledge.md#手动建图时谁在等谁)的 13 个建图步骤。 |
| graphConditionalNodes | T400 上原例和 [PR #499 修复版](https://github.com/NVIDIA/cuda-samples/pull/499) 均跑通，五段输出一致。[三张父图的查询](knowledge.md#为什么传了前驱地址还可能缺边)均从两个起点、零条边变为一个起点、一条边。另用临时副本核对[两种循环的七组计数与捕获依赖](knowledge.md#手动加完-b-还要让-d-等它)。 |
| graphMemoryNodes | T400 上[原版与独立修复的测试](knowledge.md#图内存节点实测与边界检查)。默认显式图和捕获图均有 11 个节点、11 条边。另核对少一次等待的两组捕获结果、图外三轮读回值。修复后检查 7 种长度和 6 个单独注入错误的用例。 |
| graphMemoryFootprint | T400 原例和临时对照各运行三次。[四组实验](knowledge.md#四组实验的差别)分别观察到 64、64、448、512 MiB，逐流单独同步后为 64 MiB。[先释放再 trim](knowledge.md#释放后为什么还有-512-mib)后读数降到 0。 |
| jacobiCudaGraphs | T400 原例与 [PR #501](https://github.com/NVIDIA/cuda-samples/pull/501) 三种模式都在第 2954 轮通过。临时副本核对两份数组的全部分量和[每轮改动总量](knowledge.md#为什么第-2953-轮还不能停)，并核对分组位置的线程参与数。 另核对[两种模式的更新次数与漏更新结果](knowledge.md#第二轮漏更新会发生什么)，在临时图中增加空节点复现返回码 910。 |
| StreamPriorities | T400 优先级范围为 0 至 −5。原例 5 次、[临时对照](knowledge.md#两条时间线分别包含什么) 3 组各 5 次均通过两份数据校验。控制提交顺序对调优先级，优先级较高的流每次都先完成。 |
| binaryPartitionCG | T400 启动 6 × 1024 个线程。默认输入和四类边界情况的临时副本均[逐项核对](knowledge.md#分组结果的实测核对)子组编号、大小、组内和及全局统计。 |
| warpAggregatedAtomicsCG | T400 原例输出 PASSED。[单独核对过滤结果](knowledge.md#过滤结果怎样核对)时保留 8,001,536 项，临时副本逐项检查下标唯一性、写入值和各值出现次数，核对两种组间顺序和三种边界输入，并[逐项核对分桶和五个最大值](knowledge.md#两个分桶核函数的全量核对)，[校验修复](knowledge.md#桶的计数为什么可能被误判)通过六种错误注入测试。 |
| globalToShmemAsyncCopy | T400 默认尺寸八个版本均通过。临时副本核对块 (1, 1) 的全部线程，用带下标标记的输入验证读写位置。[PTX 对照](knowledge.md#两个编译目标的搬运指令)中，5 号面向 compute_80 编译时生成 cp.async。该目标仅做编译对照。4 号的[五段输入和竞争检查](knowledge.md#四槽实验的验证结果)区分了读错段和跨线程覆盖。[宽拷贝的列标记实验](knowledge.md#为什么默认通过换成带列标记的数据只得到-26)中，0、1、2、7 号算出 26，3 号和修复副本 2、7 号算出正确值 80。T400 上的 Racecheck 对块级异步屏障支持有限。 |
| cudaTensorCoreGemm | T400 按原例默认配置执行 compute_gemm。临时程序单独调用 simple_wmma_gemm，[核对 1536 个课堂输出、100 组尺寸及 4096 方阵抽样](knowledge.md#原样运行和单独验证简版)。优化版另做了[位置验证、数值对照与两条路径的计时](knowledge.md#初值精度和速度)，并核对[两组输入的 64 批搬运和 256 步乘加](knowledge.md#两组输入如何核对)。 |
| newdelete | T400 上，原例和[上游 PR #509](https://github.com/NVIDIA/cuda-samples/pull/509) 的独立修复版均报告 3/3。修复版另通过 37 组 GPU 配置。向结果数组写入 8 组人工数据，原例误收 3 组，修复版判断全部正确。[交互校验](../cpp/3_CUDA_Features/newdelete/newdelete.html#check)与两版实际结果一致。加中文注释后未重新编译。 |
| ptxjit | T400、CUDA 13.2.51。原例在临时目录找到 592 字节的 ptxjit_kernel64.ptx，加载 myKernel，核对 16384 个 int 后返回 0。独立临时副本在 [cuLinkComplete](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L190) 之后保存 3240 字节的 cubin，反汇编看到 IMAD、IMAD.WIDE、STG.E.SYS。拷回下标 0、6、518、16383 的值分别等于对应下标。 |
| bindlessTexture | T400 在 [无窗口模式](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L342) 运行。输出像素 (300, 160) 为 (167, 134, 1, 0)。[原校验](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L366)把 4 个字节读成一个 float，和全零文件比较仍返回成功。逐格对照三种单图输出后，发现原例与参考图有 9 格选图不同，共差 147456 个像素。独立的[上游修复 PR #510](https://github.com/NVIDIA/cuda-samples/pull/510) 固定测试用排列并按通道比较，生成结果与参考文件逐字节相同，能拒绝空白、错位、缺失和长度异常的输入。另用临时程序核对初始随机布局和三次换图，新旧四帧逐一相同。未测试 OpenGL 窗口。 |
| cudaCompressibleMemory | CUDA 13.2.51、T400。编译原例后，VMM 查询结果为 1，通用压缩查询结果为 0，程序按 [EXIT_WAIVED](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L185) 返回 2。另写临时入口，三份数组均请求普通显存，调用原 [allocateCompressible](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L67) 与 [launchSaxpy](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L76)，由初始化核函数填入 1。实测最小分配粒度 2 MiB，每份 160 MiB。SAXPY 启动 6 块、每块 1024 个线程，回读全部 10485760 个 float4 均为 (2,2,2,2)，随后按普通属性解除映射。未测压缩路径或加速比。 |
| dmabufInterop | [示例要求](../cpp/3_CUDA_Features/dmabufInterop/README.md#L54) CUDA Toolkit 13.4 及以上。T400、CUDA 13.2.51 编译原例后，[主机分配导出属性](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L506)为 0，程序打印 Skipping sample 并[返回 0](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L515)，三项共享测试均未运行。独立查询设备分配导出属性为 1。第一组临时实验直接访问锁页主机内存，CPU 和 GPU 校验 4096 项均正确，下标 518 为 4614，人工改错后分别检出 1、3 项。第二组改用 cuMemAlloc 导出 16384 字节，子进程 fd 39、父进程 fd 3，经 [SCM_RIGHTS](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop_helpers.h#L69) 传递后 inode 与长度相同。[cuImportExternalMemory](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L141) 返回 801（CUDA_ERROR_NOT_SUPPORTED）。未验证导入后的 GPU 读取或双卡共享。 |
| memMapIPCDrv | T400、CUDA 13.2.51。原例一个计算子进程执行一轮，父进程传入 fd 16，子进程收到 17。临时副本在同一张卡上用两个和三个工作进程，实测最小粒度 2 MiB，每块分配 4 MiB，启动 48 块 × 128 线程，所有字节校验一致。未运行多 GPU 路径。 |
| localityDomains | T400 驱动 API 版本 13.2。CUDA 13.2.51 头文件缺少局部域相关定义。临时使用 13.5 头文件与 Runtime 按主机 C++ 构建原例，两项计数均打印 0，退出码 2。单独检查发现[两次属性查询](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L65)均返回 cudaErrorInvalidValue，输出参数未改写。另用 13.2 的独立核函数对照普通流和 2+4 个 SM 的两组 Green Context，两个 1 MiB 普通设备缓冲区的标记与下标检查通过。 |
| localityDomainsDrv | T400，驱动 API 13.2，临时使用 13.5 头文件构建原例。程序打印两个 0 并返回 2。复核[两次属性查询](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp#L60)均返回 `CUDA_ERROR_INVALID_VALUE`，输出变量保留初值。另用 13.2 普通设备分配，在 4 MiB 的地址范围内[交换两段映射并跨界读回](knowledge.md#localitydomainsdrv-的连续虚拟地址)，结果符合预期。 |
| cftUnicastPut | 本机仅一张 T400，计算能力 7.5，未满足[原例硬件要求](../cpp/3_CUDA_Features/cftUnicastPut/README.md#L62)。临时对照程序用单卡 CUDA 填数、主机 MPI 传递，分别运行 2 和 3 个本地进程，每个进程校验 204800 个 int，均无不匹配。另用[本地计数对照](knowledge.md#cftunicastput-的两处计数)核对块 0 最后到达与重复写块 4 的区别。未验证 CFT 端点、屏障和跨卡通知。 |
| cdpSimplePrint | T400，CUDA 13.2.51，目标 sm_75。按深度 1～4 解析 GPU 逐块打印并核对每个子块的父块与发起线程。原版分别为 2、10、42、170 块，临时改为每块仅线程 0 发起后分别为 2、6、14、30 块。另打印实际块下标与线程号，核对同一子网格的两个子块均由各自线程 0 输出。[结果推导](knowledge.md#cdpsimpleprint-谁启动了子网格) |
| cdpSimpleQuicksort | T400，CUDA 13.2.51，目标 sm_75。原例 33、34、128 个元素均输出 OK。临时跟踪版对 1、32、33、34、128 个元素与 CPU 排序逐项比对均通过。默认根区间交换 23 次，分成 41 和 87 个元素，两侧共 14 个后代网格。[递归树](knowledge.md#cdpsimplequicksort-如何确定子区间) |
| cdpAdvancedQuicksort | T400，CUDA 13.2.51，目标 sm_75。原版默认 100 万元素和 1025 个小整数均通过。小输入另与 CPU 排序逐项比对。临时版跟踪首轮 3 次，逐线程核对掩码、组内偏移、输出及无重复下标。交互图保存前两次运行的起点，浏览器复算的 2050 个位置与记录一致。 |
| cdpAdvancedQuicksort 的计数与递归 | 原版和临时跟踪版以种子 87 运行 1025、1500、2048 个小整数，输出与 CPU 排序逐项相同。[离线图](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.html#dispatch)对 1025 和 2048 的两次记录，核对了全部 97 次首层计数与 5 个双调排序子任务。 |
| cdpAdvancedQuicksort 收尾 | 重放首轮 A、B 两份分区结果，核对初始状态与 55 步中每个值和原始下标。输入 518 分别落在 874、869。独立调用大段核函数，长度 1025 和 1035 的原地及异地输出与 CPU 排序一致。缩小至四槽的指定归还顺序和图中 10 个状态相符。 |
| cdpBezierTessellation | T400 上原例打印 Done!。临时跟踪版记录 256 条曲线、3941 个顶点，端点和顶点数全部符合预期。CPU 双精度分层插值与 GPU 坐标最大绝对误差约 1.26 × 10⁻⁷。[离线图](../cpp/3_CUDA_Features/cdpBezierTessellation/cdpBezierTessellation.html#curve)对照了全部顶点，检查拖动、选线程和恢复实测。 |
| [上游修复 PR #514](https://github.com/NVIDIA/cuda-samples/pull/514) 的独立构建 | 原版出现[回收报错但排序通过](knowledge.md#为什么原版有时先报错再显示通过)。49,152 组全局显存并发归还实验中，原版该次有 7016 组回收边界未推进到末尾，修复后为 0。修复版另通过 3072 次原例排序、256 个小环的并发申请和循环复用。临时合并 #513 后通过 529 组 CPU 对照。 |
| [上游修复 PR #513](https://github.com/NVIDIA/cuda-samples/pull/513) 的独立构建 | [混合输入](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.html#empty-left)在原版 10 次均错，修复版全通过。另测 529 组数组，逐项匹配 `std::sort`。1000 万元素在两版上均触及待处理启动数上限，临时调高后两版通过。 |
| [上游修复 PR #512](https://github.com/NVIDIA/cuda-samples/pull/512) 的独立构建 | simpleIPC、streamOrderedAllocationIPC、memMapIPCDrv 正常运行均返回 0。分别在校验前翻转主机缓冲区的首字节、下标 518、末字节，原版 9 次都报错却返回 0，修复版 9 次均返回 1。临时三进程版中轮流让一个进程校验失败，父进程均回收所有工作进程并报告失败。 |
| [上游修复 PR #496](https://github.com/NVIDIA/cuda-samples/pull/496) 的独立构建 | 在三个模式下分别修改线程 0、1、58、32768、65535 的结果数和区间，原版漏报所有非零编号。修复后全部检出，合法的反向写入仍通过。另用 CUDA 事件的原始毫秒数复算，确认每方程微秒数。[计时与检查方法](knowledge.md#复现区间求根和核对计时) |
| [上游修复 PR #495](https://github.com/NVIDIA/cuda-samples/pull/495) 的独立构建 | 默认参数下 NLM2diag 有 191 个块的红蓝标记与正常分支不符。独立修复后在五种噪声参数下均逐像素匹配，正常 NLM2 默认输出未变。另运行四种无窗口输出，和参考图逐通道最大差 1。[图块范围与诊断](knowledge.md#窗口和权重分别改变了什么) |
| [上游修复 PR #494](https://github.com/NVIDIA/cuda-samples/pull/494) 的独立构建 | 原版用 -filename-result=four.dat 指定输出文件时异常退出。单独修复文件名的使用方式后，4 阶和 1024 阶的默认输出、自定义文件名和带空格的路径均与原例相应尺寸的默认输出逐字节一致。2048 阶默认输入通过参考校验。[文件名的归属](knowledge.md#输出文件名由谁管理) |
| [上游修复 PR #492](https://github.com/NVIDIA/cuda-samples/pull/492) 的独立构建 | 两个半径各验证 1、2、3 轮。原版多轮在本机输出全黑，修复后六张图均与连续执行单轮的结果逐字节相同。另用 128×64 输入预填临时数组，分别检查两种封装连续调用两次的结果。浮点封装用独立的单通道纹理验证，额外试用 initTexture(..., false) 在本机创建归一化读取纹理时报错，未包含在本次修复中。 |
| [上游修复 PR #491](https://github.com/NVIDIA/cuda-samples/pull/491) 的独立构建 | T400 上修复版两个示例都通过。临时程序在同一进程内连续调用第二个函数 3 次，原版创建 6 个事件、销毁 0 个，修复版创建和销毁各 6 个。两版校验了每次调用的输出和 60 次流同步后的池属性。Clang 18 分别针对 x86-64 Linux 和 Windows MSVC 目标检查了常量宽度，Windows 只做编译期检查。[修复说明](knowledge.md#释放阈值的宽度和计时事件的清理) |
| [上游修复 PR #490](https://github.com/NVIDIA/cuda-samples/pull/490) 的独立构建 | [指数计数](knowledge.md#长度检查为何漏掉计数错误)单测覆盖 65553 个输入，修复前有 32783 个不符，修复后全部通过。T400 上运行修复版双调排序，原例 15 种长度全部通过。独立程序对两种排序分别测试 2～8192 的 13 种二次幂长度、升降序、互异键和重复键，共 104 组，每组 16384 项，核对顺序、分组、原下标排列和键值对应关系。 |
| [上游修复 PR #488](https://github.com/NVIDIA/cuda-samples/pull/488) 的独立构建 | 在 T400 上通过了 9 种规模 × 4 种模式共 36 组输入。另用临时副本为整数和浮点键分别检查 7 种情况。相同键对调原下标仍然通过，配错键、重复下标、两种越界下标和无序键均被检出，程序返回 1。[为什么只验有序会漏错](knowledge.md#排序后怎样找回原来的数据) |
| [上游修复 PR #487](https://github.com/NVIDIA/cuda-samples/pull/487) 的独立构建 | 在 T400 上复现了 `--threads=1024` 在两条启动路径上校验失败。修复版通过 84 组有效命令行参数，拒绝 5 组非法线程数。另用整数输入直接检查 528 次核函数调用，覆盖每块 1～1024 线程的 11 种规格，核对了输出和计数器。[原例的块大小限制](knowledge.md#线程数和最后一轮的边界) |
| [上游修复 PR #486](https://github.com/NVIDIA/cuda-samples/pull/486) 的独立构建 | 在 T400 上用 CUDA 13.2 检查了 38 组有效参数、10 组无效参数。以 7 种块大小和 21 种数组长度验证了 147 个整数序列的求和结果。学习分支保留原例，详见[启动参数与小输入](knowledge.md#一次启动怎样合并多个块的结果)。 |
| [上游修复 PR #484](https://github.com/NVIDIA/cuda-samples/pull/484) 的独立构建 | 修复版在计时前按输入量分配 64 桶的中间表。Release 通过 `-sizemult=1` 到 `10`，Debug 通过 8 和 10，均与 CPU 匹配。学习分支保留原例的[固定容量限制](knowledge.md#局部直方图怎样合并)。 |
| [上游修复 PR #483](https://github.com/NVIDIA/cuda-samples/pull/483) 的独立构建 | T400 上通过 Release 和主机端 UBSan 两次运行。CPU 校验检出一对相互抵消的错误，未再出现原例计时循环中的有符号溢出。 |
| [上游修正 PR #480](https://github.com/NVIDIA/cuda-samples/pull/480) 的独立构建 | 在 T400 上通过 17 项校验，两条性能汇总都显示 `Size = 6815744 Elements`，按[整批项数](knowledge.md#scan-的计时覆盖多少项)换算的时间与输出一致。SM 8.0 只做了编译检查。 |
| `(cd build/simpleDrvRuntime && ./simpleDrvRuntime)` | 找到 `./vectorAdd_kernel64.fatbin`，输出 `Result = PASS`。另用临时副本核对了上下文和四个参数的偏移，复用主上下文也通过校验。 |
| `(cd build/vectorAddMMAP && ./vectorAddMMAP)` | 设备 0 输出 `VIRTUAL ADDRESS MANAGEMENT SUPPORTED = 1` 和 `Result = PASS`。另用临时副本测得最小粒度 2 MiB，映射后权限由 0 变为授权后的 3。单卡分成两段、元素增至 1048576 的实验也通过校验。 |
| 在临时构建目录中运行 `./vectorAdd_nvrtc` | 添加注释前，临时补齐 NVRTC 13.2.51 后原例输出 `CUDA kernel launch with 196 blocks of 256 threads` 和 `Test PASSED`。修改临时源码副本做了两次对照，恢复后再次通过。临时依赖和构建目录已清理。 |
| `(cd build/matrixMulDrv && ./matrixMulDrv)` | 加注释前，原例输出 `32 block size selected` 和 `Result = PASS`。用同一个 fatbin 做了[前缀累加、稀疏输入和动态共享内存对照](knowledge.md#四轮怎样算出同一个元素)。本次加注释后没有重新编译 CUDA，另在浏览器里核对了交互图的下标和累加值。 |
| `./build/matrixMulDynlinkJIT/matrixMulDynlinkJIT` | 加注释前，原例输出 `Test run success!`，信息日志为空。`C[5027]` 回读约为 `26.44959259`，24576 项的均方误差约为 `2.73 × 10⁻¹¹`。文字和图更新后未重新编译或执行 CUDA。离线图在浏览器中核对了同一线程的 128 项和同一条指令的 32 个线程。 |
| `(cd build/simpleTextureDrv && ./simpleTextureDrv)` | 加注释前，T400 加载 `simpleTexture_kernel64.fatbin`，处理 512 × 512 的茶壶图并正常退出。`cmp teapot512_out.pgm ref_rotated.pgm` 在构建目录内确认两文件逐字节一致。仅修改注释和笔记后未重新编译或运行。 |
| `./build/deviceQuery/deviceQuery` | 加注释前输出 `Result = PASS`，识别到 1 张 T400、6 个 SM，每个 warp 有 32 个线程。另用 `CUDA_VISIBLE_DEVICES=-1 ./build/deviceQuery/deviceQuery` 模拟无可见设备，查询返回 100，程序退出码为 1。 |
| `./build/deviceQueryDrv/deviceQueryDrv` | 加注释前，T400 输出 `Result = PASS`。用 `CUDA_VISIBLE_DEVICES=-1` 隐藏设备时，`cuInit` 返回 100。单独测试时，在没有当前上下文的线程上查询显存总量成功，查询空闲量返回 201，创建上下文后成功。 |

复现 `matrixMulDrv` 时，从仓库根目录构建，再到生成的 `matrixMul_kernel64.fatbin` 所在目录运行。这里的架构 75 对应 T400。

```bash
cmake -S cpp/0_Introduction/matrixMulDrv -B build/matrixMulDrv \
    -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Debug
cmake --build build/matrixMulDrv --parallel 2
(cd build/matrixMulDrv && ./matrixMulDrv)
```

复现 `vectorAdd_nvrtc` 时需要可用的 NVRTC 头文件、库和匹配的内置库。下面按 T400 和完整的 CUDA Toolkit 写出从仓库根目录构建的命令。进入输出目录后程序会先查找本地的 `vectorAdd_kernel.cu`。运行时的编译目标由程序[重新查询所选 GPU](../Common/nvrtc_helper.h#L115)得到。

```bash
cmake -S cpp/0_Introduction/vectorAdd_nvrtc -B build/vectorAdd_nvrtc \
    -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Debug
cmake --build build/vectorAdd_nvrtc --parallel 2
(cd build/vectorAdd_nvrtc && ./vectorAdd_nvrtc)
```

T400 上的 `simpleDrvRuntime` 和 `vectorAddMMAP` 都用数字架构 75。前者见[单独的构建命令](knowledge.md#构建和运行-simpledrvruntime)。后者从仓库根目录执行以下命令，进入构建目录即可找到配套的 fatbin。

```bash
cmake -S cpp/0_Introduction/vectorAddMMAP -B build/vectorAddMMAP \
    -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build/vectorAddMMAP --parallel 2
(cd build/vectorAddMMAP && ./vectorAddMMAP)
```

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

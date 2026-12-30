# CUDA 知识笔记

[接着学](progress.md) · [问题与自测](questions.md) · [示例索引](README.md)

## 从线程定位数组元素

`vectorAdd` 把一个向量分给一维网格。块内编号 `threadIdx.x` 在每个块里都从 0 开始。线程负责的下标是 `blockIdx.x * blockDim.x + threadIdx.x`。1000 个数按每块 256 个线程分配，最后一块覆盖 768～1023，其中下标 1000～1023 的 24 个线程跳过读写。[vecAdd 源码](../cpp/0_Introduction/vectorAdd/vectorAdd.cu#L50)

## 主机内存与显存

| 申请方式 | 这份示例怎样用 | 释放方式 |
| --- | --- | --- |
| `cudaMallocHost(&h_A, mem_size_A, 0)` | CPU 填入矩阵 A。锁页主机内存适合异步拷贝。 | `cudaFreeHost(h_A)` |
| `cudaMalloc(reinterpret_cast<void **>(&d_A), mem_size_A)` | GPU 从这块设备内存读 A。示例先从 `h_A` 拷到 `d_A`。 | `cudaFree(d_A)` |
| `cudaMallocManaged(&A, bytes)` | CPU 和 GPU 都能用 `A`。驱动管理数据驻留和迁移，CPU 读 GPU 的结果前要确认写入已完成。 | `cudaFree(A)` |

`&d_A` 是指针变量的地址，CUDA 通过它写回显存地址，函数返回值报告调用状态。这里的 `reinterpret_cast` 把 `float **` 转为 `void **`。`dim3` 只保存尺寸。默认 A 有 320 × 320 个元素，所以 `mem_size_A` 是 `320 × 320 × 4 = 409600` 字节。[matrixMul 的分配](../cpp/0_Introduction/matrixMul/matrixMul.cu#L163) · [vectorAdd 的统一内存](../cpp/0_Introduction/vectorAdd/vectorAdd.cu#L110)

零拷贝的例子把主机内存映射给 GPU。独显直接访问这块主机内存时，数据仍要跨设备互连传输。反复读取同一批数据时，可以比较直接访问与先拷入显存的耗时。[simpleZeroCopy](../cpp/0_Introduction/simpleZeroCopy/simpleZeroCopy.cu#L331)

## 一个线程怎样算出矩阵乘积

复习 Driver 版时可打开[分块矩阵乘法交互图](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.html)，对照[同一线程的四轮计算](#四轮怎样算出同一个元素)。

沿用 `matrixMul` 默认尺寸。按行数 × 列数，A 是 320 × 320，B 是 320 × 640，C 是 320 × 640。矩阵下标从 0 开始，`dim3` 的 x 对应列，y 对应行。每块 32 × 32 个线程，每个线程负责 C 的一个元素。[核函数和块起点](../cpp/0_Introduction/matrixMul/matrixMul.cu#L65)

跟踪第 40 行、第 36 列，即 `C[39][35]`。块坐标是 `(bx, by) = (1, 1)`，线程坐标是 `(tx, ty) = (3, 7)`。

| 位置 | 第一轮 | 第二轮 |
| --- | --- | --- |
| A 小块的左上角 | `A[32][0]`，一维下标 10240 | 向右走 32 列，到 10272 |
| B 小块的左上角 | `B[0][32]`，一维下标 32 | 向下走 32 行，到 `32 + 32 × 640 = 20512` |
| 该线程累加的点积 | `A[39][k] × B[k][35]`，原矩阵的 k 为 0～31 | 原矩阵的 k 为 32～63，共享数组内的 k 仍从 0 开始 |

第一轮该线程自己搬的是 `A[39][3]` 和 `B[7][35]`，分别填入 `As[7][3]` 和 `Bs[7][3]`。算乘法时，它读取大家共同填好的 `As` 第 7 行和 `Bs` 第 3 列。每轮累加 32 项，10 轮算完 320 项，最后写入 `C[39 × 640 + 35]`，即 `C[24995]`。[搬入、乘加和写回](../cpp/0_Introduction/matrixMul/matrixMul.cu#L116)

## 两次同步各在等什么

- **写完再读。** 线程 `(3, 7)` 在 k 为 0 时要读 `Bs[0][3]`。这个格子由线程 `(3, 0)` 填写，所以要等整个块都填完。[第一次同步](../cpp/0_Introduction/matrixMul/matrixMul.cu#L121)
- **读完再写。** 本轮用完之前，快线程如果提前回到外层循环开头，会把下一轮的值写进原来的格子。第二次同步保护仍在读取的线程。[第二次同步](../cpp/0_Introduction/matrixMul/matrixMul.cu#L137)

`Csub` 是每个线程自己的部分和。`As` 和 `Bs` 由整个块共享，合计占 `2 × 32 × 32 × 4 = 8192` 字节。`<<<grid, threads, 0, stream>>>` 里的 0 表示额外动态共享内存为 0 字节。块执行结束后，它占用的共享内存可被复用。

## 流与事件

| 数据要交给谁 | 怎样保证顺序 |
| --- | --- |
| 同一条流里的下一个核函数 | 先提交拷入 A、B，再在该流启动乘法。CPU 可以继续提交，流内工作依次执行。 |
| 另一条计算流 | 在拷贝流上先提交 `cudaEventRecord(ready, copyStream)`，再调用 `cudaStreamWaitEvent(computeStream, ready, 0)`，最后向计算流提交乘法。 |
| CPU | 在拷回之后调用 `cudaStreamSynchronize(stream)`，或在拷回后记录事件并由 CPU 等待该事件。 |

`cudaStreamNonBlocking` 控制新流和传统默认流之间的隐式同步。即便使用这个标志，流内仍按顺序执行。事件只涵盖记录点之前已提交到该流的工作。单纯通知就绪时可用 `cudaEventDisableTiming`，测耗时则用支持计时的默认事件。[多流轮换](../cpp/0_Introduction/simpleMultiCopy/simpleMultiCopy.cu#L311) · [CPU 轮询事件](../cpp/0_Introduction/asyncAPI/asyncAPI.cu#L143)

## 矩阵乘法计时

在同一条流中，拷入和预热先完成，再记录 start，重复乘法 300 次，记录 stop，最后拷回。每次都重新写入同一个 C。总毫秒数除以 300 得到平均耗时。默认每次计算 `320 × 640 × 320 × 2 = 131072000` 次浮点运算，乘加按两次算。如果平均每次正好 1 ms，吞吐量就是 `0.131072 ÷ 0.001 = 131.072 GFLOP/s`。[计时代码](../cpp/0_Introduction/matrixMul/matrixMul.cu#L236)

## 原子更新

两个线程都读到了 5，各想加 1。第一个线程用 `atomicCAS` 成功写入 6。第二个线程预期值仍是 5，实际读到 6，这次不会写入。它改用 6 作为预期值重试，最终写入 7。原子性保护的是这一次读改写。其他数据何时可读，还要看程序的同步和内存顺序。[CAS 重试](../cpp/0_Introduction/simpleAtomicIntrinsics/simpleAtomicIntrinsics.cu#L382) · [CPU 和 GPU 的系统级原子操作](../cpp/0_Introduction/systemWideAtomics/systemWideAtomics.cu#L80)

## 协作组和归约

在 64 线程的 block 中，每 16 个线程分成一组。20 号线程在第二组，组内编号 `lane = 4`。本组共享区从 `workspace[16]` 开始。第一轮它读 `x[12]`，也就是 `workspace[28]`，得到 `4 + 12 = 16`。第二轮它把 16 写进 `x[4]`，由组内 0 号线程读走，后者算出 `8 + 16 = 24`。[归约循环](../cpp/0_Introduction/simpleCooperativeGroups/simpleCooperativeGroups.cu#L90)

`g.sync()` 的同步范围取决于传入的组。传整个块时等 64 个线程，传小组时只等组内 16 个线程。每组都以自己的 0～15 作为输入，因此四组各得到 120。整块用 0～63 作为输入，得到 2016。[分组与共享内存偏移](../cpp/0_Introduction/simpleCooperativeGroups/simpleCooperativeGroups.cu#L245)

## Warp 投票

[simpleVoteIntrinsics](simpleVoteIntrinsics.md) 中，32 号读到 0，33 号读到 33。两人分别投假、真，所在的 warp 有真也有假。因此两人对 `__any_sync` 都得到真，对 `__all_sync` 都得到假。即使只想让 lane 0 写结果，投票也要放在选择 lane 0 的分支之前。

| 要回答的问题 | 用哪个操作 | 对照源码 |
| --- | --- | --- |
| 还有人有任务吗？是否全部完成了？ | `__any_sync`、`__all_sync` | [32 个线程处理 35 个点](simpleVoteIntrinsics.md#让一个-warp-分批处理-35-个点) |
| 哪些 lane 投了真？总共多少个？ | `__ballot_sync` 生成位图，`__popc` 数其中的 1 | [reduce7 选出参与者](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L638) 和 [按象限计数](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L376) |
| 怎样拿到同组另一个线程手里的值？ | `__shfl_sync` 指定来源，`__shfl_down_sync` 按距离取值 | [取 3 号线程的 103](simpleVoteIntrinsics.md#投票和内存同步) 和 [warpReduceSum](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L97) |
| 哪些线程要等共享内存写完？ | 同一个 warp 的参与者可用 `__syncwarp`，整个块可用 `__syncthreads()` | [矩阵分块的两次同步](#两次同步各在等什么) |

投票的 `_sync` 让参与者在本次操作会合，不提供其他内存访问的顺序保证。对照 [图像分组](simpleVoteIntrinsics.md#图像分割时标记全背景和全前景) 和 [异常检测](simpleVoteIntrinsics.md#检测推理输出的-nan-和无穷大)，先判断是否需要同组其他线程的信息，再决定用普通 `if` 还是集体投票。

## 块内归约和网格同步

[simpleAWBarrier](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L185) 在 T400 上启动 6 个块，每块 1024 个线程。第一次归约中，块 0 的 32 号线程先算出 6512，作为 warp 1 的 lane 0 汇总出 208384，写到 `tmp[1]`。块内屏障通过后，warp 0 的 1 号线程读取它。再归约一次，块 0 的 0 号线程把 6668288 写进 `partialResults[0]`。

| 等待位置 | 等谁完成哪次写入 |
| --- | --- |
| [块内的 arrive 和 wait](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L136) | 全块 1024 个线程到达后，warp 0 才能安全读取本块 32 个 warp 写好的 `tmp`。 |
| [第一次网格同步](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L260) | 等 6 个块各自写好部分和，块 0 再读这 6 个数。 |
| [第二次网格同步](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L290) | 等块 0 把 `sqrt(40000000)` 写回第 0 格，所有块再用它作除数。 |
| [主机等待流](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L465) | 调用线程等流里的拷回操作完成，再读取主机端的 `vecA`。 |

## L2 缓存访问策略

[simpleAttributes](../cpp/0_Introduction/simpleAttributes/simpleAttributes.cu#L165) 让一半线程反复访问小数组 `data`，另一半访问大数组 `trash`。两个数组都可能进入 L2。缓存空间紧张时，希望硬件优先保留小数组，减少后续从显存读取的次数。

| 按源码顺序看 | 具体决定了什么 |
| --- | --- |
| [设置可预留容量](../cpp/0_Introduction/simpleAttributes/simpleAttributes.cu#L214) | `cudaDeviceSetLimit` 请求给持久化访问预留多少 L2 空间。多个流共享这部分容量。 |
| [选中一段显存](../cpp/0_Introduction/simpleAttributes/simpleAttributes.cu#L268) | `base_ptr` 是小数组的设备地址，`num_bytes` 是它占用的字节数。大数组在窗口外。 |
| [分配访问策略](../cpp/0_Introduction/simpleAttributes/simpleAttributes.cu#L276) | `hitRatio` 决定窗口内多大比例的内存段使用 `hitProp`，其余部分使用 `missProp`。本例整个小数组都请求优先保留。 |
| [应用窗口和重置旧缓存行](../cpp/0_Introduction/simpleAttributes/simpleAttributes.cu#L303) | `cudaStreamSetAttribute` 设置后续访问规则。`cudaCtxResetPersistingL2Cache` 将已有的持久缓存行恢复为普通优先级，流上的窗口仍然生效。 |

**用一次读取区分三个概念。** 假设小数组有 32768 个 `int`，块 0 中线程 `(2, 0)` [第一轮算出](../cpp/0_Introduction/simpleAttributes/simpleAttributes.cu#L110) `psRand = 540738`，取余后读写 `data[16450]`。即使 `hitRatio = 1`，第一次访问仍可能需要从显存取数据。下一次请求到达 L2 时能在那里找到它，才算一次缓存命中。[核函数末尾的 hit](../cpp/0_Introduction/simpleAttributes/simpleAttributes.cu#L153) 每轮累加一次，两种情况下都会加 1。[窗口字段定义](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/structcudaAccessPolicyWindow.html)

### 哪些数据值得优先保留

一张 16 位灰度校正表有 65536 个 `unsigned short`，占 128 KiB。每处理一帧 3840 × 2160 的图像，`output[i] = lut[input[i]]` 就要查表 8294400 次。每帧输入都换，表却能反复用。可以给 `lut` 设置窗口，把流过的大量像素留在窗口外。[图像查表和连续矩阵乘法](../cpp/0_Introduction/simpleAttributes/simpleAttributes.cu#L334) 都能这样分析。推理中，上层输出很快又会被下层读取，[TensorRT 也支持为中间激活数据设置缓存上限](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/architecture/how-trt-works.html#l2-persistent-cache-management)。

如果预留 2 MiB，频繁访问的窗口却有 4 MiB，可以从 `hitRatio = 0.5` 开始测试，减少优先保留的数据互相挤占缓存。固定输入和启动参数，对比开关窗口后的核函数耗时。[本例的 Processing time](../cpp/0_Introduction/simpleAttributes/simpleAttributes.cu#L330) 还包含分配、拷贝和回收，单次输出无法判断加速幅度。参考 [NVIDIA 的窗口调优实验](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#tuning-the-access-window-hit-ratio) 和 [L2 缓存控制说明](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html)。

## 块内归约和时钟计数

[timedReduction](../cpp/0_Introduction/clock/clock.cu#L63) 的 64 个块都读同一份 `input[0..511]`。输入下标只用到 `tid` 和 `blockDim.x`，写最小值和两次时钟读数时用 `bid` 区分各块。以 block 3 为例，按原始输入跟踪 [CUB 的归约过程](../cpp/0_Introduction/clock/clock.cu#L103)。

| 谁在做 | 读到了什么 | 结果交给谁 |
| --- | --- | --- |
| 100 号线程 | `input[100]` 和 `input[356]` | 在自己的两个数中选出 100，参加 warp 3 的归约。 |
| warp 3 的 96～127 号线程 | 这一组的 32 个局部最小值 | 96 号线程是这一组的 lane 0，把 96 写进共享内存。 |
| 块内 0 号线程 | 本组的 0 和其余 7 组的 32、64、96、128、160、192、224 | 合并后将 0 写到 `output[3]`。 |

全块都要调用 [CUB 的 BlockReduce](https://nvidia.github.io/cccl/unstable/cub/api/classcub_1_1BlockReduce.html)，只有块内 0 号线程可以使用最终返回值。即便最小值来自别的线程，负责写回的线程也不变。[换一个输入试算](questions.md#块内最小值和计时)

**如何读计时结果？** 假设 block 3 的 0 号线程[开始时](../cpp/0_Introduction/clock/clock.cu#L70)读到 40000，[全块会合后](../cpp/0_Introduction/clock/clock.cu#L134)读到 41300。CPU 计算 `timer[67] - timer[3] = 1300` 个周期，再对 [64 个差值取平均](../cpp/0_Introduction/clock/clock.cu#L205)。起点没有块内屏障，其他 warp 可能已经开始读取输入。等待访存和调度时，SM 的计数器也会继续走。[CUDA 手册中的 clock 和 clock64](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-support.html#clock-and-clock64)

各块可能同时执行，所以把 64 个周期差相加无法得出整个核函数的耗时。要测同一条流上从启动前到执行完毕经过的毫秒数，可以对照 [matrixMul 的 CUDA 事件计时](#矩阵乘法计时)。

## half2 点积

[fp16ScalarProduct](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L271) 把两个半精度数装进一个 4 字节的 `half2`。一个线程同时累加 x、y 两路乘积。每个向量有 262144 个 `half2`，共 524288 个标量。以 [block 3 的 100 号线程](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L171) 为例，起点是 `3 × 128 + 100 = 484`，每次加 16384，第 16 次读下标 246244。

假设每个位置都是 `a[i] = (2, 1)`、`b[i] = (3, 1)`。实际程序用随机输入，下表只演算这组固定值。

| 计算位置 | 计算过程 | 结果放在哪里 |
| --- | --- | --- |
| [线程内的两路乘加](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L182) | 每轮加 `(6, 1)`，16 轮后得到 `(96, 16)` | 先存在私有的 `value` 中，再写到本块的 `shArray[threadIdx.x]`。 |
| [块内的七轮归约](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L61) | 128 个线程的部分和按偏移量 64、32、16、8、4、2、1 合并 | 本块的 `shArray[0]` 得到 `(12288, 2048)`。 |
| [块内 0 号线程](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L208) | 分别转为 `float`，再计算 `12288 + 2048 = 14336` | 写入 `results[blockIdx.x]`，每块一格。 |
| [CPU 汇总](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L335) | `14336 × 128 = 1835008`，也可直接算 `262144 × 7` | 两次求和分别存入 `result_native` 和 `result_intrinsics`。 |

[`__hfma2`](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__ARITHMETIC.html) 在每个分量上执行融合乘加，最后只舍入一次。[运算符写法](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L241) 是否融合取决于编译结果。两个版本都在半精度下做块内归约，[打印 PASSED](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L354) 只说明两者的总和之差在指定容差内。

### 静态和动态共享内存

**两种共享内存都由同一个块里的线程共享，每个块各有一份。** [当前代码](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L146) 让 64 号线程写本块的 `shArray[64]`，等全块写完，0 号线程再读这个位置。其他块的同名数组有独立的存储空间。块结束后空间可复用，无需手动释放。

| 申请方式 | 核函数里的声明 | 启动配置 | 每块共享内存 |
| --- | --- | --- | --- |
| 源码中的静态数组 | `__shared__ half2 shArray[128];` | `<<<128, 128>>>` | 静态 512 字节 |
| 将同一数组改为动态大小 | `extern __shared__ half2 shArray[];` | `<<<128, 128, 512>>>` | 动态 512 字节 |
| 保留静态数组，另外申请动态空间 | 保留原声明，用另一个名字声明动态数组 | `<<<128, 128, 512>>>` | 合计 1024 字节，原数组长度不变 |

### FP16 什么时候能加速

**先固定要处理的标量个数。** 本例两个向量各有 524288 个数，[用 FP32 共占 4 MiB，用 FP16 共占 2 MiB](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L303)。如果大部分时间花在读输入，减少字节数就可能缩短耗时。支持相应指令的 GPU 还能用 [`__hfma2` 一次做两路乘加](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L194)。每轮对上一轮的依赖和块内同步仍然存在，实际加速比要通过计时获得。本例的两个版本都用 FP16。

**再决定在哪一步提高精度。** [最后一轮归约](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L97) 如果要合并 2048 和 1，数学结果 2049 位于两个相邻的 FP16 数 2048 和 2050 正中间，按最近偶数舍入得到 2048。此时再转成 `float` 已经丢掉了 1。对累加误差敏感时，可以[保留半精度输入，用 FP32 做乘加和块内归约](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L211)。

| 应用 | 怎么分配精度 |
| --- | --- |
| [摄像头图像归一化](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L363) | 先用 FP32 计算，再将结果写成 FP16。8 路 4K RGB、每路 30 帧/秒，估算输出写入量从 23.89 GB/s 降到 11.94 GB/s。 |
| [神经网络矩阵乘法](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L671) | A、B 用 `half`，累加器用 `float`。这个示例用 WMMA 调用 Tensor Core，点积里的 `__hfma2` 则由单个线程计算两个分量。 |
| [LayerNorm](../cpp/9_CUDA_Tile/tileLayerNorm/tileLayerNorm.cu#L136) | 输入用半精度存储，求均值和方差前转为 `float`。 |
| [音频频谱分析](https://docs.nvidia.com/cuda/cufft/index.html#half-precision-cufft-transforms) | 使用半精度 cuFFT 前，核对变换长度、设备支持和可接受误差。 |

## 纹理坐标和双线性插值

**每个线程固定写一个输出像素，旋转公式决定它去原图哪里取样。** [runTest](../cpp/0_Introduction/simpleTexture/simpleTexture.cu#L196) 把灰度图从主机拷到二维 CUDA 数组 `cuArray`。[创建纹理对象](../cpp/0_Introduction/simpleTexture/simpleTexture.cu#L258) 时，`texRes` 关联这张图，`texDescr` 指定坐标单位、过滤方式和越界规则。核函数通过 `tex2D<float>` 读取灰度，写入线性显存 `dData`。

### 为什么旋转后要加回 0.5

这张 PGM 从上往下存放，左上角的**边界**对应 UV 的 `(0, 0)`，U 向右、V 向下。图形学里还会遇到其他原点约定，读代码时要看图像的存放顺序和坐标换算。

跟踪 [transformKernel](../cpp/0_Introduction/simpleTexture/simpleTexture.cu#L90) 中块 `(37, 32)` 的线程 `(4, 0)`。每块有 8 × 8 个线程，它负责第 300 列、第 256 行，下标从 0 开始。

| 步骤 | 这一步的坐标 | 单位和原点 |
| --- | --- | --- |
| 确定输出位置 | `(300, 256)` | 输出数组的列、行下标 |
| 减去宽高的一半 | `(44, 0)` | 相对图片中心的像素偏移 |
| 旋转 0.5 弧度 | `(38.6136, 21.0947)` | 相对原图中心的像素偏移 |
| 各除以 512 | `(0.075417, 0.041201)` | 相对中心的宽、高比例 |
| 各加 0.5 | `(0.575417, 0.541201)` | 从原图左上边界量起的 UV |

例如横坐标 `38.6136 / 512 + 0.5` 等于 `(38.6136 + 256) / 512`。这里的 `0.5` 代表**半张图**。线程在这个 UV 采样，结果仍然写回 `dData[256 * 512 + 300]`，即 `dData[131372]`。

### 纹素中心在哪里

第 0 列的中心在距左边界**半个像素**处。第 x 列中心的 U 是 `(x + 0.5) / width`。反推参与[双线性插值](../cpp/0_Introduction/simpleTexture/simpleTexture.cu#L133)的邻点时，先算 `X = U * width - 0.5` 和 `Y = V * height - 0.5`。上例得到约 `(294.1136, 276.5947)`，因此要取第 294、295 列和第 276、277 行。小数部分决定向右和向下的插值权重。

换成[输出中心点](../cpp/0_Introduction/simpleTexture/simpleTexture.cu#L143)，UV 恰好是 `(0.5, 0.5)`，换算后 `X = Y = 255.5`。原图四个相邻灰度为 196、196、194、196，各占四分之一，平均得到 195.5。GPU 写入约 `195.5 / 255`，[保存为 PGM](../Common/helper_image.h#L112) 时转成 8 位灰度 195。重新读入后，[逐像素比较](../Common/helper_image.h#L528) 使用的是 `195 / 255`。

## 分层二维纹理

**用整数 `layer` 选图，用 `(u, v)` 在图内采样。** [simpleLayeredTexture](../cpp/0_Introduction/simpleLayeredTexture/simpleLayeredTexture.cu#L108) 让 5 张 512 × 512 的单通道浮点图共用一个纹理对象。可以把每层想成一路摄像头的画面。在某一路画面中做双线性过滤时，采样值只来自该路的邻近纹素。

### 同样的三个尺寸怎样区分层和深度

关键在 [cudaMalloc3DArray 的标志](../cpp/0_Introduction/simpleLayeredTexture/simpleLayeredTexture.cu#L186)。下表假设尺寸均为 `(512, 512, 5)`，并开启线性过滤。

| 资源 | 第三个尺寸的含义 | 采样方式 |
| --- | --- | --- |
| 加上 `cudaArrayLayered` 的二维分层数组 | 5 张独立图片 | `tex2DLayered(tex, u, v, 2)` 固定读取编号 2 的图，过滤限于这一层。 |
| 使用默认标志的三维数组 | 体数据沿深度方向有 5 个切片 | `tex3D(tex, u, v, w)` 用连续的深度坐标定位，可以在相邻切片间插值。 |

[源指针的 pitch](../cpp/0_Introduction/simpleLayeredTexture/simpleLayeredTexture.cu#L199) 与显示缓冲区的行跨度含义相同。这里每行紧密排列，下一行起点相距 `512 × 4 = 2048` 字节，下一层起点相距 `2048 × 512 = 1048576` 字节。

[拷贝范围](../cpp/0_Introduction/simpleLayeredTexture/simpleLayeredTexture.cu#L205)的宽度填 512，因为目标是 CUDA 数组，宽度按该数组的元素计。若两端都是线性指针，同一行的拷贝宽度就填 2048 字节。[CUDA 手册中的 cudaMemcpy3D 参数说明](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY.html#group__cudart__memory_1gafec7ee5257d48c8528a709ffad48d208)

### 同一位置换一层会变什么

沿用上一例的块 `(37, 32)`、线程 `(4, 0)`，它负责第 300 列、第 256 行。这里[先加半个像素再归一化](../cpp/0_Introduction/simpleLayeredTexture/simpleLayeredTexture.cu#L89)，得到 `(300.5 / 512, 256.5 / 512)`。反推纹素下标恰好是 `(300, 256)`。对照上一例的[半张图偏移](#为什么旋转后要加回-05)，看清 0.5 加在除法的哪一侧。

[CPU 初始化](../cpp/0_Introduction/simpleLayeredTexture/simpleLayeredTexture.cu#L148)在每层重置 `i`，所以该处输入始终为 `256 × 512 + 300 = 131372`。[核函数](../cpp/0_Introduction/simpleLayeredTexture/simpleLayeredTexture.cu#L102)把层号同时用于选择输入图、计算输出值和定位输出地址。以下是按源码推算的结果。

| 层号 | 采样值 | 输出值 `-采样值 + layer` | 输出下标 `layer × 262144 + 131372` |
| ---: | ---: | ---: | ---: |
| 0 | 131372 | -131372 | 131372 |
| 1 | 131372 | -131371 | 393516 |
| 2 | 131372 | -131370 | 655660 |
| 3 | 131372 | -131369 | 917804 |
| 4 | 131372 | -131368 | 1179948 |

[正式计时的循环](../cpp/0_Introduction/simpleLayeredTexture/simpleLayeredTexture.cu#L271)按层提交 5 次核函数，每次用 64 × 64 个块，每块 8 × 8 个线程。层数和启动次数可以分开设计。例如改用一个 `grid(64, 64, 5)` 时，可以在核函数中从 `blockIdx.z` 取层号，主机只启动一次。

### 怎样验证读对了层

[默认校验](../cpp/0_Introduction/simpleLayeredTexture/simpleLayeredTexture.cu#L309)逐项比较五层输出，但原来五层的输入完全相同。即使只把采样层号固定成 0，仍按正确的层号计算和写出，数值也一样。要专门检查选层，可以让 CPU 输入包含层号，例如 `layer × 1000000 + i`，保留原有的[参考公式](../cpp/0_Introduction/simpleLayeredTexture/simpleLayeredTexture.cu#L161)。这样读错层就会产生明显的数值差异。[分层纹理自测](questions.md#分层纹理的读写)

## 立方体贴图

[simpleCubemapTexture](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.cu#L80) 演示怎样用一个三维方向查到一张图上的一个纹素。用浏览器打开本地的[立方体贴图交互图](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.html)，选中面 0，拖动绿色采样点，再保持列号和行号不变切换到面 2，观察哪个方向分量固定为 1。

### 两个中心和面内坐标

把立方体的边长取为 2，六个面分别落在 `x、y、z` 等于 ±1 的平面上。立方体中心 `O = (0, 0, 0)` 是射线起点。从 O 向 +X 看，面中心位于 `(1, 0, 0)`，用该面自己的二维坐标表示就是 `(u, v) = (0, 0)`。

跟踪 [8 × 8 线程块](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.cu#L305)中块号为 `(4, 4)`、块内编号为 `(4, 0)` 的线程。下标从 0 开始，[取纹素中心并变换坐标](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.cu#L104)的过程如下。

| 这对数表示什么 | 水平方向 | 竖直方向 |
| --- | --- | --- |
| 纹素的列号和行号 | `x = 4 × 8 + 4 = 36` | `y = 4 × 8 + 0 = 32` |
| 纹素中心在整张图中的位置 | `U = 36.5 / 64` | `V = 32.5 / 64` |
| 相对面中心的偏移，以半个边长为单位 | `u = 2U − 1 = 9/64` | `v = 2V − 1 = 1/64` |

把第 0 行画在上面，向右列号增大，向下行号增大。乘以正数 2 再减 1 保留了这个方向，只把两条边界从 0 和 1 换成 -1 和 1。实际采样的纹素中心落在 `[-63/64, 63/64]`。正中间两列为 31 和 32，对应 `u = -1/64` 和 `+1/64`。

这里的 `(u, v)` 描述**某个面上离图心多远**，用来拼出采样方向。图形管线中的 NDC（归一化设备坐标）描述**投影后的位置**，由裁剪坐标的 `x、y、z` 分别除以 `w` 得到。单看数值是否落在 `[-1, 1]` 无法判断坐标的含义。

### 面号和展开方式

[分配立方体数组](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.cu#L262)时使用 `cudaArrayCubemap`，第三个尺寸是 6。CUDA 规定第 0 到第 5 个面依次对应 `+X、-X、+Y、-Y、+Z、-Z`。[CUDA 手册中的选面和面内坐标表](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#cubemap-textures)

将 +Z 放在展开图中央，可以把 -X 接在它的左边、+X 接在右边、+Y 接在上边、-Y 接在下边，再把 -Z 接在 +X 右边。也可以沿别的棱剪开。拼回去时，各面相邻边的方向要对上。图上从左往右的次序和内存面号是两回事。

只给出视线方向 +X，仍然可以绕这条视线转头。贴图的面内朝向约定补上了这个自由度。按第 0 行在上的画法，+X 面向上时 `v` 减小，`cy = -v` 增大，所以上边接 +Y。这个约定不限制游戏世界选择哪条轴朝上。

### 每个面的向右和向下

[六个分支](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.cu#L118)都可以用同一条式子推导。方向等于面中心方向，加上 `u × 向右的单位向量`，再加上 `v × 向下的单位向量`。例如 +X 面的三个向量依次为 `(1, 0, 0)`、`(0, 0, -1)`、`(0, -1, 0)`，相加就得到 `(1, -v, -u)`。

| 面号 | 面中心 | 向右（+u） | 向下（+v） | 传给采样器的方向 | 同一线程的输出下标 | 写入值 |
| ---: | --- | --- | --- | --- | ---: | ---: |
| 0 | +X | -Z | -Y | `(1, -v, -u)` | 2084 | -2084 |
| 1 | -X | +Z | -Y | `(-1, -v, u)` | 6180 | -6180 |
| 2 | +Y | +X | +Z | `(u, 1, v)` | 10276 | -10276 |
| 3 | -Y | +X | -Z | `(u, -1, -v)` | 14372 | -14372 |
| 4 | +Z | +X | -Y | `(u, -v, 1)` | 18468 | -18468 |
| 5 | -Z | -X | -Y | `(-u, -v, -1)` | 22564 | -22564 |

### 从方向推回纹素

[texCubemap](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.cu#L183) 只收到纹理对象和三个方向分量。采样器找出绝对值最大的分量，用它的轴和符号选面，记它的绝对值为 `m`。以表中第一行为例。

1. 方向是 `(1, -1/64, -9/64)`。X 分量绝对值最大，且为正，所以选中 +X 面，`m = 1`。
2. 按 +X 面的规则，`U = (-cz / m + 1) / 2 = 36.5 / 64`，`V = (-cy / m + 1) / 2 = 32.5 / 64`。即使给方向乘以 2，分子和 `m` 也会一起加倍，采样点保持不变。
3. 换回纹素下标，`(64U - 0.5, 64V - 0.5) = (36, 32)`。采样位置正好在纹素中心，线性过滤下该纹素的权重为 1。
4. [CPU 从头到尾连续编号](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.cu#L228)，所以读到 `32 × 64 + 36 = 2084`。取负后写入 `g_odata[2084]`。换到面 1，输入值和输出下标都增加 4096，写入值变为 -6180。

[正式计时](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.cu#L331)只启动一次核函数，4096 个线程各读六次，共 24576 次采样。[默认校验](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.cu#L360)逐项比较六个面。以上数值按源码推算。[立方体贴图自测](questions.md#立方体贴图的方向)

## 行跨度和纹理回绕

从 [simplePitchLinearTexture 的 main](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L132) 进入 [runTest](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L147)。CPU 给一张 2048 × 2048 的图从 0 开始连续编号，把同一份输入分别上传到两种 GPU 存储中。用浏览器打开本地的[行跨度和纹理回绕交互图](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.html)，可以分别观察显存地址和采样坐标。

| 调用顺序 | 二维线性显存 | CUDA 数组 |
| --- | --- | --- |
| 申请输入 | [cudaMallocPitch](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L207) 返回 `float *` 和实际行跨度 | [cudaMallocArray](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L216) 返回数组句柄 |
| 上传数据 | [cudaMemcpy2D](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L238) 分别指定源、目标跨度 | [cudaMemcpyToArray](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L242) 从数组左上角开始写入 |
| 描述纹理资源 | [Pitch2D](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L251) 指定指针、格式、宽高和行跨度 | [Array](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L282) 直接提供数组句柄 |
| 启动核函数 | [shiftPitchLinear](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L316) 用 `texRefPL` 采样 | [shiftArray](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L349) 用 `texRefArray` 采样 |

### 宽度和行跨度分别用什么单位

行跨度与显示缓冲区里的 stride 含义相同，表示相邻两行起始地址相差多远。以每行 5 个 float、显存行跨度假设为 32 字节的小图为例。

| 位置 | 单位 | 小图里的值 |
| --- | --- | --- |
| `cudaMallocPitch` 请求的宽度、`cudaMemcpy2D` 每行拷贝量 | 字节 | 20 |
| `cudaMemcpy2D` 上传时的源跨度、目标跨度 | 字节 | CPU 为 20，GPU 为 32 |
| `pitch2D.width`、`cudaMallocArray` 的宽度 | 纹素 | 5 |
| `pitch2D.pitchInBytes` | 输入显存的字节跨度 | 32 |
| 核函数的 `pitch` 参数 | 输出显存每行跨过的 float 数 | 若输出跨度同为 32 字节，则传 8 |

第 1 行第 2 列的 B2 在 CPU 上是下标 7，在 GPU 上是下标 10。两边的差值正好是前一行末尾 3 个 float 大小的填充。[CUDA 的二维分配与拷贝说明](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY.html)

源码每行有效数据为 8192 字节。要看清两处假设。[第二次分配](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L225)覆盖了第一次返回的 `d_pitchBytes`，后续上传依赖输入输出跨度相同。[创建输入纹理时](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L262)又使用了 `h_pitchBytes`，依赖 GPU 输入跨度等于 CPU 行跨度。换尺寸复用时，分别保存 `inPitchBytes`、`outPitchBytes`。输入上传和纹理描述使用前者，输出清零、寻址和拷回使用后者。只有作为 `float *` 的下标跨度时才除以 `sizeof(float)`。

### 从输出位置找输入纹素

[CPU 参考计算](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L302)对列、行分别取模。[shiftPitchLinear](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L105) 和 [shiftArray](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L121) 用归一化坐标和 Wrap 实现同样的回绕。以块 `(127, 127)` 中的线程 `(14, 13)` 为例，块内有 16 × 16 个线程。

1. 输出列为 `127 × 16 + 14 = 2046`，输出行为 `127 × 16 + 13 = 2045`。
2. 在输出列号上加 5，行号上加 7。将 `(2051, 2052)` 分别除以 2048，Wrap 保留每个坐标的小数部分，得到 `(3/2048, 4/2048)`。
3. Point 采样读取输入纹素 `(3, 4)`，数值为 `4 × 2048 + 3 = 8195`。写入 `odata[2045 × pitch + 2046]`。若输出跨度为 8192 字节，数组下标为 4190206。

固定输出位置向右、向下取数，图像内容就向左循环移动 5 列、向上循环移动 7 行。[CUDA 的纹理寻址规则](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#texture-memory)

### 怎样读测试结果

每条路径都用原输入执行 100 次，输出反复覆盖。事件只包住核函数循环。单次有效读写量为两张图共 32 MiB，单次采样量为 4194304 个纹素。分别除以单次平均耗时，再换算成 [GB/s](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L374) 和 [Mpix/s](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L381)。

[本例的校验参数](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L333)需要结合 [compareData 的实现](../Common/helper_image.h#L528)看。逐元素比较要求绝对误差为 0，整体通过的条件是错误元素占比小于 15%。只看最终的 `OK` 无法断定所有元素都相同。[行跨度和回绕寻址自测](questions.md#行跨度和回绕寻址)

## Surface 和 Texture 共用一个数组

从 [simpleSurfaceWrite 的 main](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu#L176) 进入 [runTest](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu#L211)。像素保存在 `cuArray` 中。[分配时](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu#L270) 加上 `cudaArraySurfaceLoadStore`，允许核函数通过 Surface 读写。对照 [surfRes](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu#L283) 和 [texRes](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu#L305)，两处都把同一个 `cuArray` 交给 CUDA，因此后一个核函数可以直接从这张图采样。

| 默认路径的执行顺序 | 从哪里读 | 写到哪里 |
| --- | --- | --- |
| `cudaMemcpy` | CPU 原图 `hData` | GPU 线性显存 `dData` |
| [surfaceWriteKernel](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu#L91) | `gIData` 指向 `dData` | 通过 `outputSurface` 写入 `cuArray` |
| [transformKernel](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu#L127) | 通过 `tex` 采样 `cuArray` | `gOData` 指向原来的 `dData`，现在存旋转结果 |

[两次启动用同一个默认流](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu#L330)。GPU 先把原图全部写入数组，再让旋转核函数采样并覆盖 `dData`。预热和计时各旋转一次，输入始终是 `cuArray` 中的原图。若在同一次核函数调用中对刚写入的位置做纹理采样，读到的值没有保证，块内同步也无法解决这个问题。[CUDA 读写一致性说明](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#read-write-coherency)

### 四个写入线程怎样影响一个输出像素

打开本地[交互图](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.html)，点选原图的 `(294, 276)`。同一个位置在三个步骤中有三种写法，下标从 0 开始。

1. [线性显存读取](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu#L102)用 `float` 元素下标。块 `(36, 34)` 中的线程 `(6, 4)` 读取 `dData[276 × 512 + 294]`，即 `dData[141606]`，得到 `194 / 255`。
2. [surf2Dwrite](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu#L120) 的横坐标用行内字节偏移，纵坐标用行号。第 294 列从字节 `294 × 4 = 1176` 开始，传入 `(1176, 276)`。CUDA 负责定位到该行。[Surface 寻址规则](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#surface-object-api)
3. [tex2D](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu#L164) 用归一化 UV。输出 `(300, 256)` 反查得到 UV 约为 `(0.575417, 0.541201)`，换算到[纹素中心坐标](#纹素中心在哪里)为 `(294.113633, 276.594724)`。刚才写入的纹素是[四个邻点](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu#L153)中的左上角，权重约为 `(1 − 0.113633) × (1 − 0.594724) ≈ 35.92%`。

在交互图中仅把左上角的写入灰度由 194 调为 0。采样位置没变，插值灰度会降低约 `194 × 0.359224 ≈ 69.69`，从 194.94 降至 125.25。截去小数后，输出灰度从 194 变为 125。这是用原图数据做的推算，示例源码本身原样写入。

### 什么时候直接写入数组

- **摄像头处理**可以在去噪核函数中把计算结果写到 `cuArray`。后续做畸变校正、缩放和鸟瞰图映射的核函数都能从这里采样，各算各的 UV。
- **可分离高斯模糊**可以让第一遍横向滤波写入中间数组，第二遍从这个数组采样相邻行，完成纵向滤波并写到另一块输出。这样省去一次把线性中间结果搬到 CUDA 数组的拷贝。

只上传现成图片时，[simpleTexture 的直接拷贝](../cpp/0_Introduction/simpleTexture/simpleTexture.cu#L256)更简单。已有符合要求的二维线性显存时，也可参考 [Pitch2D 纹理](#行跨度和纹理回绕)。[对照源码中的场景](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu#L321) · [自测](questions.md#surface-写入和纹理读取)

## 三维纹理切片与 OpenGL 显示

**一次上传 32 × 32 × 32 个体素，每帧画一张 512 × 512 的切片。** 输入保存在三维 CUDA 数组 `d_volumeArray`，占 32 KiB 的体素数据。交互模式下，输出写进 OpenGL 的像素缓冲对象（PBO），RGBA 每个分量一字节，共 1 MiB。同一帧共用一个深度坐标 `w`，所以二维网格就能为每个输出像素分配一个线程。

### 从两个文件跟踪一帧

[CMake](../cpp/0_Introduction/simpleTexture3D/CMakeLists.txt#L34) 把两个文件链接到同一程序。[跨文件声明](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L135) 的 `initCuda`、`render_kernel`、`setTextureFilterMode` 和 `cleanupCuda` 都是 CPU 函数。只有 [d_render](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D_kernel.cu#L53) 在 GPU 上执行。

| 触发时机 | simpleTexture3D.cpp | simpleTexture3D_kernel.cu |
| --- | --- | --- |
| 初始化 | [main](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L442) 调用 [initGL](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L357) 注册回调，[initGLBuffers](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L317) 建立输出，再由 [loadVolumeData](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L416) 读入原始数据 | [initCuda](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D_kernel.cu#L128) 上传体数据，建立三维纹理 |
| 窗口重绘 | GLUT 调用 [display](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L193)，进入 [render](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L164) 映射 PBO 并取得指针 | [render_kernel](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D_kernel.cu#L178) 把这个指针和当前纹理句柄传给 [d_render](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D_kernel.cu#L53) |
| 显示结果 | 回到 [render 解除映射](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L187)，再由 [glDrawPixels](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L217) 将像素画进后缓冲，最后交换前后缓冲 | 下一帧仍从同一个三维数组取样 |
| 改变切片或过滤方式 | [idle](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L229) 和 [keyboard](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L239) 可以改变 `w` 并请求重绘。空格暂停，`+`、`-` 步进，`f` 切换过滤 | 只有切换过滤模式时，才调用 [setTextureFilterMode](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D_kernel.cu#L100) 重建纹理对象 |
| 关闭窗口 | [cleanup](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L297) 必要时先解除映射，再注销 CUDA 资源、删除 GL 缓冲区 | [cleanupCuda](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D_kernel.cu#L186) 先销毁纹理句柄，再释放输入数组 |

### 从八个体素到一个红色像素

用浏览器打开本地[交互图](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.html)。固定块 `(8, 8)` 的线程 `(0, 0)`，改变深度，观察参与采样的体素和右侧四个输出字节。

1. [计算线程坐标](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D_kernel.cu#L53) 得到 `x = y = 8 × 16 = 128`。除以输出宽高 512，得到 `u = v = 0.25`。
2. [三线性过滤](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D_kernel.cu#L65) 按输入尺寸和体素中心定位。`w = 0.5` 时坐标为 `(7.5, 7.5, 15.5)`。两个相邻切片上各有四个体素参与计算，层内平均值分别为 72.5 和 126，深度方向等权得到 99.25。对照[整数层号和连续深度](#同样的三个尺寸怎样区分层和深度)。
3. [归一化读取](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D_kernel.cu#L172) 返回约 `99.25 / 255`。[写入](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D_kernel.cu#L95) 时乘回 255 并转为 `uint`，所以 `d_output[128 × 512 + 128]` 的值为 99。
4. [GL 读取像素](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L217) 时，小端内存中从字节 262656 开始的 `63 00 00 00`（十六进制）对应 RGBA `(99, 0, 0, 0)`。未启用 Alpha 混合，画面显示红色。仓库参考文件在这里的四个字节与推算一致。

### 一块 PBO 由谁访问和释放

OpenGL 用 `pbo` 绑定缓冲区，CUDA 用 `cuda_pbo_resource` 管理注册关系。每帧 [Map 后获取的 d_output](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L171) 只在本次映射期间有效。映射保证先前的 GL 操作完成后，指定流的后续 CUDA 工作才开始。解除映射保证该流先前的写入完成后，后续 GL 工作才开始。实时处理摄像头图像时，这种方式可以省去每帧拷回 CPU 再上传给 GL 的步骤。[CUDA 图形互操作说明](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__INTEROP.html)

绑定 `GL_PIXEL_UNPACK_BUFFER` 后，[`glDrawPixels` 的最后一个参数](https://docs.gl/gl2/glDrawPixels) 是 PBO 内的字节偏移。0 表示从头读取。[reshape 的正交投影](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L280) 和 `glRasterPos2i(0, 0)` 把绘制起点放在窗口左下角。PBO 提供像素，前后缓冲负责绘制和显示。

[自动测试](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L379) 中的 `-file` 指定参考结果。程序跳过窗口，用 `cudaMalloc` 分配输出，完成后用 `cudaFree` 释放。这里还要留意[比较函数](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L399)会把 [4 字节按 float 读取](../Common/helper_image.h#L774)，而核函数写的是整数位模式。即使测试通过，也不能据此断定红色通道逐像素匹配。[自测](questions.md#三维采样和像素缓冲区)

## CUDA 生成图像与 OpenGL 纹理

先读 [display](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L422) 的两次调用。第一步 [generateCUDAImage](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L269) 生成像素并更新纹理，第二步 [displayImage](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L344) 把整张纹理贴在全屏四边形上。上一例 [simpleTexture3D](#一块-pbo-由谁访问和释放) 直接画 PBO 里的像素，这里得到的纹理还可以贴到场景中的模型上。

### 一个线程写出的四个字节

从 [CPU 启动函数](../cpp/0_Introduction/simpleCUDA2GL/simpleCUDA2GL.cu#L93) 进入 [cudaProcess](../cpp/0_Introduction/simpleCUDA2GL/simpleCUDA2GL.cu#L56)。在[离线交互图](../cpp/0_Introduction/simpleCUDA2GL/simpleCUDA2GL.html)中保留默认方向，跟踪窗口左下方的蓝色像素 `(37, 10)`。所有坐标和下标从 0 开始。

1. 块 `(2, 0)` 中的线程 `(5, 10)` 得到列 `2 × 16 + 5 = 37`、行 `0 × 16 + 10 = 10`。线程只用坐标计算颜色，无须读入图片。
2. [掩码 0x20](../cpp/0_Introduction/simpleCUDA2GL/simpleCUDA2GL.cu#L71) 检查二进制的第 5 位。`37 & 32 = 32`，`10 & 32 = 0`，得到 `c4 = (100, 0, 0, 0)`。这两位分别控制蓝色和红色，每 32 个像素切换一次。每个色块覆盖 `2 × 2` 个线程块。
3. [传参顺序](../cpp/0_Introduction/simpleCUDA2GL/simpleCUDA2GL.cu#L87) 是 `c4.z, c4.y, c4.x`。[rgbToInt](../cpp/0_Introduction/simpleCUDA2GL/simpleCUDA2GL.cu#L46) 把 `(0, 0, 100)` 打包成 `0x00640000`，写到 `g_odata[10 × 512 + 37]`。下标 5157 对应字节偏移 20628。小端字节序为 `00 00 64 00`，按 RGBA 读出 `(0, 0, 100, 0)`。本例关闭混合，画面显示蓝色。

### 映射缓冲区和映射纹理

[USE_TEXSUBIMAGE2D](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L47) 在编译时选路径。常规显示都在 GPU 上交接像素。两条路径的核函数都写线性缓冲区，区别在于 CUDA 映射哪个 GL 对象，以及谁把缓冲区内容送进纹理。

| 一帧中要找的操作 | 默认分支 | `#else` 分支 |
| --- | --- | --- |
| 初始化时注册一次 | GL 创建 PBO 和 `GL_RGBA8` 纹理，CUDA [注册 PBO](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L201) | GL 创建整数纹理，CUDA [注册纹理](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L552)并[另申请 1 MiB 显存](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L729) |
| 核函数往哪里写 | [映射 PBO 并取得设备指针](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L278) | [直接使用 cuda_dest_resource](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L286) |
| 谁更新纹理 | [解除映射](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L307)后，GL 从 PBO 读取，用 [glTexSubImage2D](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L315) 更新纹理 | CUDA [映射纹理并取得第 0 层、第 0 级的数组句柄](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L324)，用 [cudaMemcpyToArray](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L336) 拷贝 1 MiB，再解除映射 |
| 蓝色通道的 100 怎样变为约 0.392157 | `GL_RGBA8` 采样时自动归一化 | [片段着色器](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L238) 用 `usampler2D` 取得整数，手动除以 255 |

同样写 `NULL`，含义取决于当时的 GL 绑定。[创建纹理](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L543)时尚未绑定像素解包缓冲区，表示不提供初始数据。[更新纹理](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L309)前绑定了 PBO，末尾的 `NULL` 表示从缓冲区的字节偏移 0 开始读取。[glTexSubImage2D 参数说明](https://docs.gl/gl2/glTexSubImage2D)

每帧 Map 后，指定流的后续 CUDA 工作要等先前 GL 操作完成。Unmap 后，后续 GL 工作要等该流先前的 CUDA 写入完成。映射取得的指针或数组句柄只在本次映射期间有效。[退出清理](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L618)时要区分 `cudaFree` 释放的独立显存和 GL 管理的纹理。原例 `#else` 分支在删除纹理前少了对 `cuda_tex_result_resource` 的显式注销。[CUDA 图形互操作说明](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__INTEROP.html)

### 顶点位置和 UV 原点

**先看顶点投影到哪里，再看这个顶点配了哪组 UV。** 默认分支的 [glOrtho](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L354) 把相机坐标变到裁剪空间。顶点 `(-1, -1, 0.5)` 对应裁剪坐标 `(-1, -1, -0.5, 1)`，将 xyz 除以 w 得到 NDC `(-1, -1, -0.5)`。[视口变换](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L371)将 NDC 的左下角映射到窗口边界 `(0, 0)`，中心映射到 `(256, 256)`。另一分支的[顶点着色器](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L229)直接输出 `gl_Vertex`，NDC 的 z 为 `+0.5`，xy 相同。

[四对顶点与 UV](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L383) 中，第一对把 `(u, v) = (0, 0)` 贴到左下角。顶点着色器把 UV 写进 [`gl_TexCoord[0].xy`](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L232)，光栅化时插值。这里的 0 选择第 0 组坐标。[`glUniform1i(id, 0)`](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L379) 里的 0 选择采样器要读的纹理单元。

窗口和纹理都是 512 × 512 时，窗口像素 `(37, 10)` 的中心是 `(37.5, 10.5)`。插值得到 `UV = (37.5/512, 10.5/512)`，最近点采样读到纹素 `(37, 10)`。在[交互图](../cpp/0_Introduction/simpleCUDA2GL/simpleCUDA2GL.html)里只把四角的 v 改成 `1 − v`，同一个窗口像素就会读到 `(37, 501)`，颜色从蓝变紫。

另一个容易混淆的翻转发生在[保存 PPM](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L454) 时。[保存函数](../Common/rendercheck_gl.h#L192)反转行序，所以原画面从下数第 10 行的蓝色像素保存在文件从上数第 501 行。这里仅改变文件行序，窗口中的颜色保持原样。[自测](questions.md#从窗口反查纹素和线程)

## Runtime 与 Driver 混用

[simpleDrvRuntime](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L102) 仍然只算 `C[i] = A[i] + B[i]`。和 [vectorAdd 的直接启动](../cpp/0_Introduction/vectorAdd/vectorAdd.cu#L123) 对照，最值得跟踪的是 CPU 如何找到核函数，以及它如何把已有的指针和流交给这个核函数。

### Runtime 和 Driver 怎么选

把 Runtime 理解成驱动之上的一层封装很贴切。两套 API 都可以在 CPU 程序中调用。[本例的链接配置](../cpp/0_Introduction/simpleDrvRuntime/CMakeLists.txt#L33) 同时引入了两个库。本次在 Linux 下用 `readelf -d` 查看主程序，能看到 `libcudart.so.13` 和 `libcuda.so.1`。

| 所在位置 | 本例中的例子 | 它负责什么 |
| --- | --- | --- |
| Runtime API，`libcudart.so` | `cudaMalloc`、`cudaStreamCreateWithFlags`、`cudaMemcpyAsync` | 提供常用操作，可以自动管理主上下文和随程序编译的核函数。 |
| Driver API，`libcuda.so` | `cuCtxCreate`、`cuModuleGetFunction`、`cuLaunchKernel` | 用户态驱动提供的接口，允许程序显式选择上下文、加载模块、按名字取得入口。 |
| Linux 用户态与内核态之间 | `ioctl(fd, request, ...)` | 通过文件描述符向设备驱动发控制请求。仅从一行 `cuLaunchKernel` 无法推断底层调用了几次 `ioctl`。 |

注意区分两种“内核”。Linux 内核中的驱动负责操作系统这一侧的设备管理，CUDA kernel 是在 GPU 线程上执行的函数。可对照 [NVIDIA 的用户态和内核态驱动说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/why-cuda-compatibility.html) 与 [Linux ioctl 手册](https://man7.org/linux/man-pages/man2/ioctl.2.html)。

生产代码按需要控制的对象来选。即便熟悉底层，写固定的计算流程时也常用 Runtime。同一份 GPU 机器码采用相同的启动配置，换一套主机 API 本身并不会减少核函数的计算量。

- **相机每帧做固定处理**。去畸变、缩放和归一化的核函数在构建时就已确定。用 Runtime 预分配缓冲区，在流中按帧提交任务即可。换图像通常只需更新数据。
- **程序在运行中才知道要用哪个算子**。例如插件带来一份设备代码和一个入口名。可以沿用现有的 Runtime 缓冲区和流，只在加载及启动时用本例的 Driver 接口。较新的 Runtime 也提供 [`cudaLibraryLoadData` 和 `cudaLibraryGetKernel`](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__LIBRARY.html)。
- **框架要管理资源归属**。多个插件共享主上下文时，一个插件擅自调用 `cudaDeviceReset` 可能让别的插件丢失资源。需要单独管理上下文时可用 Driver API，但多建上下文有内存和切换开销。只想让几条任务流水线并发时，通常先考虑同一上下文中的多条流。[两套 API 的取舍](https://docs.nvidia.com/cuda/cuda-runtime-api/driver-vs-runtime-api.html)
- **需要控制 GPU 虚拟地址映射**。例如 [vectorAddMMAP](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L139) 先保留连续虚拟地址，再把各段物理分配映射进去。这类需求可以直接查看 Driver 的虚拟内存接口。

### 上下文和流各管什么

本例中有一块 GPU、一个执行 `main` 的 CPU 线程，但先后出现了两个上下文。用 `P` 表示主上下文，`C` 表示程序自己创建的上下文。

| 顺着代码读 | 这个 CPU 线程当前使用谁 | 对接下来的影响 |
| --- | --- | --- |
| [cuInit(0)](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L118) | 初始化 Driver | 0 是保留标志，选设备在下一步。 |
| [findCudaDevice](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L122) | `P` | 走默认选卡分支时，辅助函数调用 [cudaSetDevice](../Common/helper_cuda.h#L913)，在当前环境中使该设备的主上下文成为当前上下文。 |
| [cuCtxCreate](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L133) | `C` | 把新上下文压到当前线程的上下文栈顶。后面加载的模块、分配的显存和创建的流都属于 `C`。 |
| [cuCtxDestroy](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L282) | 恢复到 `P` | 自建上下文已经销毁，原模块的函数句柄和这条流不能继续使用。 |

在临时副本中用 `cuCtxGetCurrent` 跟踪当前上下文，用 `cuPointerGetAttribute` 和 `cuStreamGetCtx` 核对三个设备指针和流，都指向 `C`。另一次对照实验直接复用 `P`，用完后显式销毁流，保留借用的主上下文，结果也为 `PASS`。这说明混用 API 时可以选择复用已有上下文。[NVIDIA 对当前上下文的说明](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__DRIVER.html)

上下文相同还需要保证读写顺序。这里把 [A 和 B 拷入](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L192)、[启动核函数](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L229)、[C 拷回](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L235) 都排在同一个 `stream` 上，最后由当前 CPU 线程等待 `cudaStreamSynchronize(stream)` 返回才校验 `h_C`。如果把计算移到另一条独立的非阻塞流，就要同时考虑输入就绪和计算完成这两处依赖。

### 从主机参数到最后一个线程

[参数数组](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L214) 里的 `&d_A` 和 [cudaMalloc](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L183) 用到的地址相同。分配时 Runtime 往这里**写入设备首地址**。启动时 Driver 从这里**读取设备首地址**，让核函数的形参 `A` 得到它。数组内容由拷贝命令单独传输。

在这次 64 位环境里，`args` 存四个主机指针，每个占 8 字节。用 [cuFuncGetParamInfo](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXEC.html) 查询设备端参数布局，三个指针参数各占 8 字节，偏移为 0、8、16。第四个参数从偏移 24 开始，只占 4 字节。因为 `args[3]` 指向的 `N` 是 `int`，GPU 收到整数 50000。

[VecAdd_kernel](../cpp/0_Introduction/simpleDrvRuntime/vectorAdd_kernel.cu#L46) 启动 196 × 256 = 50176 个线程。最后一块从下标 49920 开始。

| 块号 | 块内线程号 | 下标 i | 这个线程做什么 |
| --- | --- | --- | --- |
| 195 | 79 | 49999 | 从 A、B 各自首地址后 199996 字节处读取一个 `float`，相加后写 C 的最后 4 字节。 |
| 195 | 80 | 50000 | `i < N` 为假，跳过读写。一直到线程 255，共有 176 个线程跳过。 |

在 T400 上用临时副本检查拷回的数据，最后一项是 `0.649626732 + 0.307642996 ≈ 0.957269728`。数值受 `rand()` 实现影响，固定的是下标和每个数组 200000 字节的边界。

### 设备代码与 Linux 共享库

最像 Linux 共享库的是**加载模块、按名找入口**这两步。主机程序用 `dlopen` 打开 `.so`，用 `dlsym` 找到 CPU 能调用的函数。本例先把文件读到内存，再用 [cuModuleLoadData](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L163) 加载设备模块，用 [cuModuleGetFunction](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L168) 查到 `"VecAdd_kernel"`。得到的 `CUfunction` 要交给 `cuLaunchKernel`，实际执行加法的是 GPU 线程。

| 看到的文件 | 里面装了什么 | 以本例的加法为例 |
| --- | --- | --- |
| `.ptx` | 面向虚拟指令集的文本，执行前需要目标 GPU 的机器码 | 另用 `nvcc -ptx` 生成后能读到 `.entry VecAdd_kernel` 和 `add.f32`。驱动可以即时编译（JIT）并缓存结果。 |
| `.cubin` | 面向某个真实 GPU 架构的设备二进制 | 用 `nvcc -cubin -arch=sm_75` 生成的文件是 ELF 格式，目标是 NVIDIA GPU。即使能看到函数符号，CPU 也无法把它当作本机共享库调用。 |
| `.fatbin` | 能容纳多个目标架构的 CUBIN 或 PTX 的容器 | [本例的构建规则](../cpp/0_Introduction/simpleDrvRuntime/CMakeLists.txt#L49) 对每个架构只指定 `code=sm_...`。只传 75 时，包里是给 `sm_75` 用的机器码，没有额外的 PTX。 |

看编译选项时注意 `arch=compute_75,code=sm_75` 两部分。前者决定编译时采用的虚拟架构，后者决定这份输出中保留的代码。只带 `sm_75` 的包换到不兼容的显卡上时，需要为新目标重新构建。[NVIDIA 对 CUBIN、fatbin 和兼容性的说明](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)

### 动态加载和运行时编译

判断程序做了哪一步，先看它运行时读进来的文件。

- **本例读现成的设备代码包**。[CMake](../cpp/0_Introduction/simpleDrvRuntime/CMakeLists.txt#L64) 在构建时调用 `nvcc -fatbin`。运行时 [findModulePath](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L294) 读入 `vectorAdd_kernel64.fatbin`。T400 可以直接使用其中的 `sm_75` 代码，整个流程没有调用 NVRTC。
- **[vectorAdd_nvrtc](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp#L72) 读取 CUDA C++ 源码**。辅助函数把源码交给 [nvrtcCreateProgram 和 nvrtcCompileProgram](../Common/nvrtc_helper.h#L197)，用 [nvrtcGetCUBIN](../Common/nvrtc_helper.h#L233) 取出编译结果，最后仍用 [cuModuleLoadData](../Common/nvrtc_helper.h#L277) 加载。换用虚拟架构编译时，[NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html) 也能输出 PTX。

例如每帧只改亮度系数 `gain`，可以把它作为参数传给同一份核函数。若图像框架要等用户选好一串运算后，才决定把哪些步骤合到一个核函数里，就可以生成对应的 CUDA C++ 字符串，用 NVRTC 编译一次，缓存后供后续帧复用。

### 游戏为什么要准备着色器

上一例 `simpleCUDA2GL` 就有运行时编译 GLSL 的代码。在未定义 `USE_TEXSUBIMAGE2D` 的分支，[初始化](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L759) 传入顶点和片段着色器源码，依次经过 [glShaderSource 和 glCompileShader](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L663)、[glLinkProgram](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L707)。后面每帧绘制时用 [glUseProgram](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L377) 选中已有程序。这和 NVRTC 的共同点是程序运行后才把源码交给编译器，编译结果可以反复使用。

游戏里的“正在准备着色器”还可能包括从已有的中间代码生成本机代码、创建图形管线状态对象（PSO）或读取缓存。例如同一份着色器搭配不同的混合和深度测试状态，可能对应不同的 PSO。提前准备能减少第一次画到某种材质时的卡顿。只看进度条，无法判断游戏是否正在从源码重新编译。[Unreal Engine 的 PSO 预缓存说明](https://dev.epicgames.com/documentation/en-us/unreal-engine/pso-precaching-for-unreal-engine)

### 构建和运行 simpleDrvRuntime

以下命令从仓库根目录执行，使用本次 T400 对应的数字架构 75。换 GPU 时按计算能力调整。这里的自定义命令会直接拼接架构名，传 `native` 会拼出 `compute_native`。

```bash
cmake -S cpp/0_Introduction/simpleDrvRuntime -B build/simpleDrvRuntime \
    -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build/simpleDrvRuntime --parallel 2
(cd build/simpleDrvRuntime && ./simpleDrvRuntime)
```

[sdkFindFilePath](../Common/helper_string.h#L298) 先查当前工作目录。本次在仓库根目录直接运行 `./build/simpleDrvRuntime/simpleDrvRuntime` 时没有找到配套的 fatbin。进入构建目录后，输出中出现 `./vectorAdd_kernel64.fatbin`，最后一行是 `Result = PASS`。[回到自测](questions.md#跨-api-启动向量加法)

## vectorAddDrv 的两种传参方式

### 从混用两套 API 到只用 Driver

从 [vectorAddDrv 的 main](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L94) 对照 [simpleDrvRuntime](#runtime-与-driver-混用)。两例都从 fatbin 查找 `VecAdd_kernel`，都用 `cuLaunchKernel` 启动 196 个块，每块 256 个线程。两例实际执行的分支都用 `args` 传参。主要变化在核函数前后的内存管理和等待方式。

| 操作 | simpleDrvRuntime | vectorAddDrv |
| --- | --- | --- |
| 主程序链接的 CUDA 库 | [Runtime 和 Driver](../cpp/0_Introduction/simpleDrvRuntime/CMakeLists.txt#L33) | [只链接 Driver](../cpp/0_Introduction/vectorAddDrv/CMakeLists.txt#L31) |
| 选设备 | `findCudaDevice` 内部调用 `cudaSetDevice` | [findCudaDeviceDRV](../Common/helper_cuda_drvapi.h#L291) 使用 `cuDeviceGet` 取得设备句柄 |
| 主机数组 | `cudaMallocHost` 分配锁页内存，`cudaFreeHost` 释放 | `malloc` 分配普通主机内存，`free` 释放 |
| 设备数组 | `float *` 配合 `cudaMalloc`、`cudaFree` | `CUdeviceptr` 配合 [cuMemAlloc](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L151)、[cuMemFree](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L313) |
| 拷贝和启动 | `cudaMemcpyAsync` 和核函数使用同一条自建非阻塞流 | [cuMemcpyHtoD](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L161)、[核函数](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L191) 和 [cuMemcpyDtoH](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L289) 使用默认流 |
| CPU 何时能校验 | 拷回后等待 `cudaStreamSynchronize` 成功返回 | `cuMemcpyDtoH` 成功返回时，拷回已完成 |

顺着 `d_A` 看三个容易混淆的参数。分配时 `cuMemAlloc(&d_A, size)` 把地址写进主机变量。拷贝时 `cuMemcpyHtoD(d_A, h_A, size)` 把 200000 字节输入写到这个设备地址。启动时 [`args[0]`](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L185) 保存 `&d_A`，驱动从这里读取 8 字节的地址值。

`cuLaunchKernel` 返回时，GPU 可能还没做完加法。即使没有定义 `_DEBUG`、跳过了 [cuCtxSynchronize](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L281)，同一条流的顺序也保证先写完 `d_C` 再拷回。注意反方向的拷贝有不同细节，可分页主机内存拷到设备时，数据到达中转缓冲区后调用就可能返回。这里依靠同一条流的顺序保护 GPU 对 A、B 的读取。[CUDA 拷贝与启动的同步规则](https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html)

### offset 在数什么

[if (1)](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L166) 恒为真，所以原程序只走 `kernelParams`。结合上一例[同一核函数签名的参数布局](#从主机参数到最后一个线程)，可以区分三个数。

- **32 字节**是 64 位主机上的 `args` 数组大小。它装有四个指针，最后一个 `&N` 也占 8 字节。
- **28 字节**是本例四个实参值依次存放所需的空间。最后一个值 `N = 50000` 只占 4 字节。
- **200000 字节**是一个向量的大小。打包时只复制设备地址值，向量内容由拷贝命令搬运。

[else 的原始写法](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L193) 试图用 `offset` 记录已经写过的字节数。假设从字节偏移 0 开始，按原表达式静态推算如下。

| 写入的值 | 写入前的 offset | 目标字节范围 | 把 offset 当作 `void *` 数组下标时的起点 |
| --- | ---: | --- | --- |
| `d_A` | 0 | 0～7 | 0 |
| `d_B` | 8 | 8～15 | 8 × 8 = 64，位置错误 |
| `d_C` | 16 | 16～23 | 16 × 8 = 128，写入越界 |
| `N` | 24 | 24～27 | 24 × 8 = 192，超出数组 |

[原数组](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L223) 有 16 个指针槽位，共 128 字节。即使把它加大，第二个值仍会写到偏移 64。先算 `&argBuffer[offset]`，再强转成 `CUdeviceptr *`，强转无法改变下标乘过的步长。这里的越界是从源码推算出来的，原样例不会执行此分支。

### extra 如何描述打包好的参数

[注释中的参考写法](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L247) 用 `unsigned char packed[28]` 作为字节缓冲区，按 0、8、16、24 四个偏移用 `std::memcpy` 填入实参。随后用另一张 [config 配置表](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L258) 描述它。

| 配置项 | 紧跟的值 | 驱动如何解释 |
| --- | --- | --- |
| `CU_LAUNCH_PARAM_BUFFER_POINTER` | `packed` | 从这块主机内存取出参数值 |
| `CU_LAUNCH_PARAM_BUFFER_SIZE` | `&used` | 读取 `size_t` 变量中的有效字节数 28 |
| `CU_LAUNCH_PARAM_END` | 无 | 配置表到此结束 |

比较最后三个参数。`(NULL, args, NULL)` 和 `(NULL, NULL, config)` 的第一个 `NULL` 都代表默认流。后两个位置分别是 `kernelParams` 和 `extra`，两者互斥。[原分支的启动调用](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L276) 直接把数据交给了 `extra`，缺少描述数据的配置表。单改数组类型仍然无法正确启动。

已知参数签名时用 `args` 最直接。算子框架或跨语言绑定若已经准备好了符合设备端布局的连续参数，可以用 `extra`。换签名要核对每项大小、偏移和对齐填充，不能一律按大小直接相加。两种方式都会将同样的实参交给 [VecAdd_kernel](../cpp/0_Introduction/vectorAddDrv/vectorAdd_kernel.cu#L42)。[官方 cuLaunchKernel 与 cuFuncGetParamInfo 说明](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXEC.html) · [自测](questions.md#参数数组和字节偏移)

## 虚拟内存和多卡显存

从 [vectorAddMMAP.cpp 中给 d_A 分配显存的位置](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.cpp#L231) 读起。上一例用 [cuMemAlloc](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L151) 得到一个设备地址。这一例用 [simpleMallocMultiDeviceMmap](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L48) 选择每段显存的位置和读写权限。两种方式最终都可以把一个连续的数组地址交给 [VecAdd_kernel](../cpp/0_Introduction/vectorAddMMAP/vectorAdd_kernel.cu#L51)。[打开离线交互图](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.html)

### 物理分配和访问设备

- [getBackingDevices](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.cpp#L94) 先加入主设备，再检查主设备能否访问候选卡的显存。返回的 `backingDevices` 对应[函数声明](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.hpp#L82)里的 `residentDevices`。列表的顺序决定各段物理显存的位置。
- [mappingDevices](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.cpp#L162) 列出需要读写整个地址范围的 GPU。两张卡提供显存时，仍可以只给 GPU 0 设置权限。
- 本例只在选中的设备上创建上下文并[启动一次核函数](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.cpp#L251)。假设显存来自 `{0, 1}`，访问设备为 `{0}`，读第二段的线程仍在 GPU 0 上执行。

多卡时要检查访问方向。[cuDeviceCanAccessPeer](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.cpp#L115) 查询主设备能否访问候选设备。原样例在[下一项能力检查](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.cpp#L125)中又传了 `cuDevice`，没有逐张验证候选卡 `dev` 的 VMM 能力。单卡运行会跳过这段逻辑。

### 从预留地址到解除映射

按 [NVIDIA VMM 文档](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/04-special-topics/virtual-memory-management.html) 和本例的执行顺序，分别追踪虚拟地址、物理分配句柄以及访问权限。

| 调用 | 此时可以做什么 |
| --- | --- |
| [cuMemAddressReserve](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L139) | 往 `*dptr` 写入预留范围的首地址。尚未把任何物理显存映射进来。 |
| [cuMemCreate](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L158) | 按 `prop.location.id` 在指定 GPU 上分配一段显存，用句柄标识。这里的 `PINNED` 配合 `DEVICE` 使用。 |
| [cuMemMap](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L184) | 第 `idx` 段映射到 `*dptr + stripeSize * idx`。每次使用新句柄，所以每份物理分配内的起始偏移都是 0。 |
| [cuMemRelease](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L189) | 释放手中的句柄引用。已建立的映射仍然保留物理分配。 |
| [cuMemSetAccess](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L225) | 对完整映射范围一次授权。每个访问设备对应一条描述符。临时副本用 `cuMemGetAccess` 实测，授权前为 0，授权后为 3，即可读写。 |
| [cuMemUnmap](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L255) | 解除映射。本例已经释放了句柄，最后一份映射解除后物理显存也能释放，虚拟地址仍然预留。 |
| [cuMemAddressFree](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L264) | 归还完整预留范围，原地址不能继续使用。 |

[cuMemRelease 的生命周期规则](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html) 也适用于多重映射。若另一个地址仍映射到同一份物理分配，或仍保留着句柄引用，仅解除这一处映射不会释放该分配。

### 为什么只拷贝 200000 字节却释放 2 MiB

本次 T400 在[查询最小粒度](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L80)时返回 2097152 字节。示例取所有参与设备最小粒度的最大值 `G`，每个提供显存的列表项分到等长的一段。若有 `k` 段，[总长度](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L126)必须按 `k × G` 的倍数取整，才能保证每段满足这里的粒度要求。

- 原例 `N = 50000`，数组长度 `size = 50000 × 4 = 200000` 字节。函数只改动形参副本，主程序仍按这个长度[拷入](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.cpp#L237)和[拷回](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.cpp#L256)。如果按映射容量拷贝，就会越过主机数组的末尾。
- 单卡时 `allocationSize = stripeSize = 2097152` 字节。A、B、C 各自分配 2 MiB，共 6 MiB。B 和 C 的第二个参数传 `NULL` 只省去重复写回长度。三者各自都要用真实的映射长度[解除映射并释放](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.cpp#L280)。
- 块 195 的线程 79 计算 `i = 49999`，读写三个数组中偏移 199996 到 199999 的字节。临时副本回读得到 `0.649626732 + 0.307642996 ≈ 0.957269728`。线程 80 对应 `i = 50000`，虽然映射区还有 1897152 字节，仍须跳过读写。

### 连续地址怎样跨过两段显存

在[交互图](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.html)中选择“双卡 50000 个数”。假设两张卡粒度均为 2 MiB，总长度会取整到 4 MiB，前 200000 字节全在第一段。第二张卡虽已分配显存，却没有存放任何有效元素。

再切换到“双卡 4 MiB”，一个数组刚好装下 1048576 个 `float`。每段有 524288 项。在 GPU 0 执行的两个线程会分别访问下面的位置。

| 块号与线程号 | 元素 | 距虚拟首地址的字节偏移 | 假设两段由不同 GPU 提供 |
| --- | --- | ---: | --- |
| 块 2047，线程 255 | `A[524287]` | 2097148 | GPU 0 第一段的最后 4 字节 |
| 块 2048，线程 0 | `A[524288]` | 2097152 | GPU 1 第二段的最初 4 字节 |

**实际验证了单卡跨段访问。** 临时副本把设备 0 放入提供显存的列表两次，独立分配两段，每段 2 MiB，`N` 改为 1048576。核函数保持原样，校验通过。这台机器只有一张 T400，图中的双卡访问和 12 GiB 情形均为推算。

### 两张卡怎样提供一个 12 GiB 数组

CUDA 13.2 的 `cudaMalloc` 在当前设备上分配内存。需要明确指定两张卡各出 6 GiB、返回单一连续设备地址时，可以复用这个样例的 [头文件](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.hpp) 和 [实现](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp)。`simpleMallocMultiDeviceMmap` 是样例对 Driver API 的封装。下面只演示一个数组的分配与释放，假设已创建 GPU 0 上的上下文，已检查两卡 VMM 支持、GPU 0 到 GPU 1 的访问能力以及每张卡的可用显存。

```cpp
CUdeviceptr ptr = 0;
size_t mappedBytes = 0;
const std::vector<CUdevice> residentDevices{0, 1};
const std::vector<CUdevice> mappingDevices{0};
checkCudaErrors(simpleMallocMultiDeviceMmap(
    &ptr, &mappedBytes, 12ULL << 30, residentDevices, mappingDevices));

// 在这里使用 ptr。等到所有用它的拷贝和核函数完成后再释放。
checkCudaErrors(simpleFreeMultiDeviceMmap(ptr, mappedBytes));
```

按 2 MiB 粒度计算，12 GiB 刚好均分。两张标称 8 GiB 的卡还得各有足够空闲显存。若 A、B、C 都各占 12 GiB，合计需要 36 GiB。单个 12 GiB 数组就能容纳 3221225472 个 `float`，超过原例的 `int N` 范围，实际计算需要分批或改用足够宽的长度、下标和地址计算类型。

复用时还要检查[失败清理逻辑](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L231)。预留成功、只映射了部分区段就报错时，应记录并解除已经成功的映射，再释放完整预留范围。示例的错误分支尝试一次解除整个范围，没有逐段记录完成情况。

### 什么时候需要自己管理映射

| 需求 | 可选做法 |
| --- | --- |
| 单卡固定大小数组 | 直接用 `cudaMalloc` 或 `cuMemAlloc`。 |
| 单卡缓冲区逐步增长，已有指针要继续有效 | 先预留较大的虚拟地址范围，再在尾部增配显存、建立映射并授权。只要预留空间足够，就能保留原有地址和数据。[NVIDIA 的扩容示例](https://developer.nvidia.com/blog/introducing-low-level-gpu-virtual-memory-management/) |
| 各卡独立计算自己的数据 | [simpleMultiGPU](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.cu#L159) 用 `cudaSetDevice` 选卡，分别分配缓冲区、创建流并启动计算。 |
| 直接读写另一张卡的普通设备分配 | [simpleP2P](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L166) 检查能力后按方向启用访问。若只需复制，也可用 `cudaMemcpyPeerAsync`。[多 GPU 编程](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html) |
| 一段连续地址背后要指定各卡的物理分配 | 用本例的 VMM 接口。已有对应通信环境时，也可以了解 [WholeMemory 的连续设备内存模式](https://docs.nvidia.com/cugraph/latest/wholegraph/basics/wholememory_implementation_details/)。 |
| 只想让系统管理数据驻留和迁移 | [统一内存](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/04-special-topics/unified-memory.html)在支持的平台上可以超额分配。`cudaMallocManaged` 本身不保证两张卡各自固定存放 6 GiB。 |

[自测分配长度、物理位置与访问权限](questions.md#虚拟地址和显存分段)

## NVRTC 运行时编译

打开 [vectorAdd.cpp](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp#L66)，先跟着编译结果走到 `cuLaunchKernel`，再跟着第 49999 号元素回到 CPU。代码和数据在启动核函数时才碰到一起。程序为这次调用准备了一个 `CUfunction` 和[四个实参](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp#L144)。

### 从源码到函数句柄

| 从哪里进入 | 得到什么 | 接下来交给谁 |
| --- | --- | --- |
| [CMake 构建主程序](../cpp/0_Introduction/vectorAdd_nvrtc/CMakeLists.txt#L21)和[复制核函数源码](../cpp/0_Introduction/vectorAdd_nvrtc/CMakeLists.txt#L37) | 主机可执行文件和配套的 `vectorAdd_kernel.cu` | 运行时由 [sdkFindFilePath](../Common/helper_string.h#L286) 查找源码，返回路径 `kernel_file`。 |
| [compileFileToCUBIN](../Common/nvrtc_helper.h#L72) | 读入以空字符结尾的源码字符串 `memBlock`。查询选中设备的计算能力，拼出目标架构 | [nvrtcCreateProgram](../Common/nvrtc_helper.h#L197) 接收源码，创建编译对象 `prog`。 |
| [nvrtcCompileProgram](../Common/nvrtc_helper.h#L201) | `res` 表示成功或失败，编译结果保存在 `prog` 中 | 先取[编译日志](../Common/nvrtc_helper.h#L210)，再检查 `res`。错误时可以看到文件名、行号和具体诊断。 |
| [nvrtcGetCUBINSize 和 nvrtcGetCUBIN](../Common/nvrtc_helper.h#L231) | 在主机内存中得到 GPU 二进制代码 | 将地址和字节数写回 `main` 的 `cubin`、`cubinSize`。回到 [loadCUBIN 的调用处](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp#L78)。 |
| [loadCUBIN](../Common/nvrtc_helper.h#L251) | 在选定设备上创建上下文，[cuModuleLoadData](../Common/nvrtc_helper.h#L277) 加载代码并写回 `module` | [cuModuleGetFunction](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp#L84) 在模块里按名字查找 `vectorAdd`，得到句柄 `kernel_addr`。 |
| [cuLaunchKernel](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp#L151) | 在默认流上提交 196 个块，每块 256 个线程 | GPU 运行 [vectorAdd](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd_kernel.cu#L45)，CPU 等待[当前上下文中此前的任务](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp#L164)，再[拷回结果](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp#L169)。 |

无参数运行时会看到两行相同的设备名。[第一次选卡](../Common/nvrtc_helper.h#L111)决定编译目标，[第二次选卡](../Common/nvrtc_helper.h#L261)决定在哪张卡上创建上下文。两处调用同一个 [findCudaDeviceDRV](../Common/helper_cuda_drvapi.h#L291)，也都可以用 `-device=0` 指定设备。向量加法只启动一次。

在 T400 和 NVRTC 13.2.51 上，实际编译选项只有 `--gpu-architecture=sm_75`。添加中文注释前，源码占 1929 字节，编译后的 CUBIN 占 3112 字节，前四个字节为 ELF 标识 `7f 45 4c 46`。这两个长度随输入和工具链变化。向量本身的长度另外计算，每个数组有 50000 个 `float`，各占 200000 字节。

### 什么时候值得运行时编译

同一家厂商的不同 GPU 也会有机器码兼容范围。普通 `sm_86` 的 CUBIN 可以在计算能力 8.9 的设备上使用，无法直接在 9.0 上使用。CUDA 的架构版本描述设备能力，NVRTC 面向 NVIDIA GPU。CPU 侧也有针对指令集扩展预编译多份实现、运行时再选择的做法。[NVIDIA 的二进制兼容规则](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html) · [GCC 的 x86 和 AArch64 函数多版本示例](https://gcc.gnu.org/onlinedocs/gcc/Function-Multiversioning.html)

| 运行前已知什么 | 可以选择的做法 |
| --- | --- |
| 算法固定，只有输入数据、元素数量或亮度系数变化 | 用 `nvcc` 提前编译，运行时传参数。可用 fatbin 携带多个架构的机器码。 |
| 算法固定，希望支持将来的兼容 GPU | 随程序提供合适的 PTX，驱动可以在需要时将其即时编译成目标机器码。 |
| 运行时才知道要把哪些逐像素操作放在一起 | 例如按用户选项把亮度、对比度和 Gamma 变换合成一段 CUDA C++ 源码，交给 NVRTC 编译。相同源码、选项和兼容设备可以复用编译结果。 |

本例用固定加法演示第三种机制，每次运行都调用编译接口。实际框架可以缓存结果，例如 [CuPy RawKernel](https://docs.cupy.dev/en/stable/reference/generated/cupy.RawKernel.html) 默认使用 NVRTC，在首次调用时按需编译，并可复用磁盘缓存。如果把本例的目标换成虚拟架构 `compute_75`，`nvrtcGetCUBINSize` 返回的大小会是 0，后续要改用 `nvrtcGetPTXSize` 和 `nvrtcGetPTX`。[NVRTC 编译选项与输出接口](https://docs.nvidia.com/cuda/archive/13.2.0/nvrtc/index.html)

### 和计算着色器对照

之前的 [simpleCUDA2GL](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L663) 把顶点和片段着色器源码交给 OpenGL 编译、链接，再绘制四边形。本例也把文本交给编译器。如果关注一个线程怎样处理数组中的一项，更接近的是 **Compute Shader**。下面按用途对照，几个接口之间没有逐个替换的关系。

| 关注点 | 本例的 CUDA | OpenGL 计算着色器 |
| --- | --- | --- |
| 提交源码并编译 | `nvrtcCreateProgram` 和 `nvrtcCompileProgram` | `glShaderSource` 和 `glCompileShader` |
| 准备执行 | 驱动加载模块，按名称取得 `CUfunction`，启动时传入该句柄 | 链接着色器程序，再用 `glUseProgram` 选中程序 |
| 分配工作 | `cuLaunchKernel` 指定 196 个块、每块 256 个线程 | 着色器声明 `layout(local_size_x = 256) in`，主机调用 `glDispatchCompute(196, 1, 1)` |
| 确定全局下标 | `blockIdx.x * blockDim.x + threadIdx.x` | `gl_GlobalInvocationID.x` 等于 `gl_WorkGroupID.x * gl_WorkGroupSize.x + gl_LocalInvocationID.x` |

两种写法中，[最后一块的 79 号线程](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd_kernel.cu#L48)都算出 `195 × 256 + 79 = 49999`。它从 A、B 各自首地址后 199996 字节处读取一个数，向 C 的相同偏移写回结果。下一个线程的下标为 50000，必须先通过边界判断才能访问数组。[GLSL 内置变量](https://docs.vulkan.org/glsl/latest/chapters/builtins.html) · [CUDA 模块与函数句柄](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MODULE.html)

### 从报错定位到源码

先确认最后成功的调用，再找第一次出现偏差的地方。编译器负责生成设备代码，用户态驱动负责加载并提交工作。一次启动可能复用已编译的代码。继续往内核驱动、固件和硬件追踪时，需要对应平台的实现或跟踪记录。单凭这里的 [cuLaunchKernel](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp#L151) 无法推出 [ioctl 的次数](#runtime-和-driver-怎么选)或某个 SoC 寄存器的地址。

| 现象 | 优先检查哪里 |
| --- | --- |
| CMake 找不到 `CUDA::nvrtc` | 看[链接依赖](../cpp/0_Introduction/vectorAdd_nvrtc/CMakeLists.txt#L29)，确认同一套工具链中能找到 NVRTC 库和 `nvrtc.h`。此时连主机程序都还没启动。 |
| 改了源码，重新启动仍旧输出原结果 | 查看 [kernel_file](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp#L72) 和当前工作目录。源码目录与构建目录可能各有一份文件，主程序无须重新构建时 [POST_BUILD](https://cmake.org/cmake/help/latest/command/add_custom_command.html#build-events) 也不会再次复制。 |
| `nvrtcCompileProgram` 失败 | 看 [NVRTC 编译日志](../Common/nvrtc_helper.h#L210)，检查实际读入的文本、头文件和目标架构。 |
| 已生成 CUBIN，`cuModuleLoadData` 失败 | 对照[编译目标](../Common/nvrtc_helper.h#L125)与[加载时的设备和上下文](../Common/nvrtc_helper.h#L261)。 |
| `cuModuleGetFunction` 报 `named symbol not found` | 对照 [主机查找的名称](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp#L84)和 [核函数的导出名称](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd_kernel.cu#L45)。[报错行号](../Common/helper_cuda_drvapi.h#L68)来自主机 API 调用处。 |
| 启动后同步报错，或者拷回后校验失败 | 同步报错可能来自此前的异步执行。若同步和拷回均成功，按错误下标反推块号与线程号，对照传参、核函数写入值和 CPU 期望值。 |

**两次对照实验**都在 T400 上进行，临时目录里的 CPU 可执行文件校验值始终相同。每次只改实际读到的 `.cu` 副本，实验结束后恢复加法和原函数名，输出重新变为 `Test PASSED`。

1. 去掉 `extern "C"` 后，编译和加载成功。读出 CUBIN 符号表，入口变成 `_Z9vectorAddPKfS0_Pfi`，按原名查找返回错误 500，尚未执行向量加法。
2. 只让 `i == 49999` 的线程做减法。两次回读的输入都约为 0.664940238 和 0.307642996，输出从约 0.972583234 变成 0.357297242。[主机校验](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp#L175)仍按加法检查，准确报出下标 49999。

**复用辅助函数时的资源管理。** 原样例[用 new[] 分配代码数组](../Common/nvrtc_helper.h#L232)，加载后却[调用 free](../Common/nvrtc_helper.h#L280)，存在未定义行为。应配对使用 `delete[]`。取出编译结果后可以销毁 `prog`，加载后可以释放主机上的代码数组。只要模块和上下文仍然有效，后续还可以使用该函数句柄。收尾时还要处理路径、源码缓冲区、模块和自行创建的上下文，具体位置已在辅助函数中标明。[自测编译与启动](questions.md#运行时编译与核函数入口)

## Driver API 分块矩阵乘法

用浏览器打开[分块矩阵乘法交互图](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.html)。先保留 `C[39][35]`，按第 1 至第 4 轮依次切换。A 的高亮块向右走，B 的高亮块向下走，C 的目标格始终不动。再选“只留 2 和 3”，把 `k` 从 4 拖到 5，观察哪个线程搬数、哪个线程做乘加。

### 从主机找到矩阵乘法入口

1. [CMake 调用 nvcc](../cpp/0_Introduction/matrixMulDrv/CMakeLists.txt#L59) 把三个入口放进 `matrixMul_kernel64.fatbin`。从 [runTest](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp#L124) 进入 [initCUDA](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp#L316)，跟到 [findFatbinPath](../Common/helper_cuda_drvapi.h#L400) 读文件，再回到 [cuModuleLoadData](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp#L360) 加载模块。
2. 主机按边长 32、16、8 依次[查找入口](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp#L373)，用[占用率建议值](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp#L383)筛选。本次 T400 第一次返回最少 6 块、建议每块 1024 个线程。`32 × 32 ≤ 1024` 成立，选中 [matrixMul_bs32_64bit](../cpp/0_Introduction/matrixMulDrv/matrixMul_kernel.cu#L186)。建议值只能说明资源约束下的理论占用率。实际速度要测量。[NVIDIA 占用率 API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__OCCUPANCY.html)
3. 回到 [matrixMul.h 的尺寸宏](../cpp/0_Introduction/matrixMulDrv/matrixMul.h#L47)，A 为 192 × 128，B 为 128 × 128，C 为 192 × 128。每个块写 32 × 32 个输出，所以 [grid](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp#L193) 取 `(128 / 32, 192 / 32) = (4, 6)`，共 24 块。改选边长 16 时，矩阵也随之缩小，不能直接拿两次耗时比较块大小的优劣。
4. [参数数组](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp#L203)依次传 `C、A、B、wA、wB` 五个值各自在主机上的地址。[cuLaunchKernel](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp#L212) 用选好的函数句柄启动计算，设备端入口调用同一份 [matrixMul 模板](../cpp/0_Introduction/matrixMulDrv/matrixMul_kernel.cu#L58)。本次直接走 `if (1)`。未执行的 [extra 分支](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp#L252)中，五个参数起点分别是字节 0、8、16、24、32，共 40 字节。`CU_LAUNCH_PARAM_BUFFER_SIZE` 后应传 `size_t` 的地址，复用时要修正原例的 `int offset`，并处理好对齐。[NVIDIA 核函数启动参数](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXEC.html)

### 四轮怎样算出同一个元素

矩阵下标用 `[行][列]`，块和线程坐标用 `(x, y)`，都从 0 开始。`C[39][35]` 的线程位于块 `(1, 1)` 内的 `(3, 7)`。行号 `39 = 1 × 32 + 7`，列号 `35 = 1 × 32 + 3`。这个线程从头到尾负责同一个输出。

**固定 A 的行和 B 的列，沿着 A 的列和 B 的行同步移动。** [外层循环](../cpp/0_Introduction/matrixMulDrv/matrixMul_kernel.cu#L110)每轮搬一对 32 × 32 的小块。[内层循环](../cpp/0_Introduction/matrixMulDrv/matrixMul_kernel.cu#L154)每项读取 `As[7][k]` 和 `Bs[k][3]`。设轮号 `t` 从 0 开始，原矩阵的点积下标就是 `p = 32 × t + k`。

| 轮次 | A 左上角与 a | B 左上角与 b | 本轮的 p | 保留前缀时实测的 C[5027] |
| --- | --- | --- | --- | --- |
| 1 | `A[32][0]` → 4096 | `B[0][32]` → 32 | 0～31 | 0.319999963 |
| 2 | `A[32][32]` → 4128 | `B[32][32]` → 4128 | 32～63 | 0.639999688 |
| 3 | `A[32][64]` → 4160 | `B[64][32]` → 8224 | 64～95 | 0.959999382 |
| 4 | `A[32][96]` → 4192 | `B[96][32]` → 12320 | 96～127 | 1.279999137 |

`aBegin = 4096`，`aEnd = 4096 + 127 = 4223`。`a` 每次加 32，最后一次从 4192 开始，下一次 4224 已超出范围。`b` 每次加 `32 × 128 = 4096`。以上都是相对各自首地址的元素下标。

表格末列来自四次独立的 T400 对照运行。保持 A 全为 1，让 B 的前 32、64、96、128 行分别保留 `0.01f`，其余清零。这样可以从最终回读值推断每一轮结束时的部分和。原核函数只在[最后写回一次](../cpp/0_Introduction/matrixMulDrv/matrixMul_kernel.cu#L171)，`C[39 × 128 + 35]` 即 `C[5027]`，相对首地址偏移 20108 字节。

[原例的 CPU 校验](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp#L285)用 `128 × 0.01f` 得到约 1.279999971。GPU 逐项累加后约为 1.279999137，差约 `8.34 × 10⁻⁷`，小于容差 `1e-5`。对照 [Runtime 版本](#一个线程怎样算出矩阵乘积)时，同一对二维下标对应的行宽改为 640，写回位置随之变成 `C[24995]`，点积也从 4 轮变成 10 轮。

### 自己搬入的数和乘法所读的数

选“只留 2 和 3”。让 `A[39][37] = 2`、`B[37][35] = 3`，其余输入全为 0。第二轮 `t = 1`，第六项 `k = 5`，所以 `p = 37`。

| 谁在工作 | [搬入共享内存](../cpp/0_Introduction/matrixMulDrv/matrixMul_kernel.cu#L127)或[读取并计算](../cpp/0_Introduction/matrixMulDrv/matrixMul_kernel.cu#L155) |
| --- | --- |
| 线程 `(3, 7)` | 搬入 `A[39][35]` 和 `B[39][35]`，写到 `As[7][3]` 和 `Bs[7][3]`，都是 0。 |
| 线程 `(5, 7)` | 把 `A[39][37]` 即 `A[5029]` 的 2 写到 `As[7][5]`。 |
| 线程 `(3, 5)` | 把 `B[37][35]` 即 `B[4771]` 的 3 写到 `Bs[5][3]`。 |
| 线程 `(3, 7)` | 等[第一道屏障](../cpp/0_Introduction/matrixMulDrv/matrixMul_kernel.cu#L133)通过后，在 `k = 5` 时读到 2 和 3，得到 `Csub = 0 + 2 × 3 = 6`。 |

固定 `ty = 7` 的 32 个线程共享 As 的一行，固定 `tx = 3` 的 32 个线程共享 Bs 的一列。[第二道屏障](../cpp/0_Introduction/matrixMulDrv/matrixMul_kernel.cu#L162)等全块用完两张表，保护仍在读本轮数据的线程。后两轮加的都是 0，T400 临时实验中 24576 个输出只有 `C[5027]` 为 6。这个实验能发现取错行列的错误，原例的常量输入可能掩盖它。

**共享内存。** 两张静态表合计 `2 × 32 × 32 × 4 = 8192` 字节。本次查询静态用量也是 8192 字节。原例启动时又额外申请了 8192 字节动态区，核函数没有使用 `extern __shared__`。用同一个 fatbin 仅把启动时的动态字节数改成 0，输出逐项相同。仓库保留了原始启动参数。

**计时。** [sdkStartTimer](../Common/helper_timer.h#L403) 和 [sdkStopTimer](../Common/helper_timer.h#L417) 读取主机时钟。区间从[设置启动参数前](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp#L184)到[结果拷回后](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp#L271)，包含主机提交、等待和拷回。和前面用 CUDA 事件计时的 [300 次核函数执行](#矩阵乘法计时)统计范围不同。

### 工程中怎样调用现成的矩阵乘法

[示例开头](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.cpp#L31)说明了教学目的。做常规稠密矩阵乘法时，可以先用 NVIDIA [cuBLAS 的 GEMM](https://docs.nvidia.com/cuda/cublas/index.html#cublas-t-gemm) 验证结果和测量性能。单精度接口 `cublasSgemm` 计算 `C = α op(A) op(B) + β C`。本例取 `α = 1`、`β = 0`，只需要新乘积。分块、复用和线程协作交给库里的实现。

要注意存储顺序。这里每一行连续，传统 cuBLAS 按列解释同一段内存，于是看到的是转置。利用 `Cᵀ = Bᵀ Aᵀ`，先传 B，再传 A，并调换输出的行列数。无须额外搬数据。例如 `C[39][35]` 在行主序中是 `39 × 128 + 35`，列主序的 `Cᵀ[35][39]` 是 `35 + 39 × 128`，二者都在下标 5027。

下面是参数对照，假设矩阵紧密连续，`handle` 已在当前上下文中创建并使用默认的主机标量指针模式。`Adev`、`Bdev` 为 `const float *`，`Cdev` 为 `float *`，都指向设备内存。原样例中的 `CUdeviceptr` 如要用于这里，需要先转换成对应的设备指针类型。

```cpp
const int M = 192, N = 128, K = 128;  // A 为 M×K，B 为 K×N，C 为 M×N
const float alpha = 1.0f, beta = 0.0f;
cublasStatus_t status = cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                    N, M, K, &alpha,
                                    Bdev, N, Adev, K, &beta, Cdev, N);
```

两个 `CUBLAS_OP_N` 都表示按库看到的形状直接相乘。三个跨度 `N、K、N` 分别来自原 B、A、C 的行宽。使用时通过 `cublasCreate` 创建并复用句柄，检查返回的 `cublasStatus_t`，等待相应流上的计算和回读完成后再释放缓冲区，最后用 `cublasDestroy` 销毁句柄。也可以在 [cuBLASLt 矩阵布局](https://docs.nvidia.com/cuda/cublas/index.html#cublasltorder-t) 中显式指定 `CUBLASLT_ORDER_ROW`。这里仅做调用对照，原例运行的是手写核函数。[三道自测](questions.md#分块点积和线程协作)

## 从 PTX 到 SASS

在 [matrixMulDynlinkJIT 的离线图](../cpp/0_Introduction/matrixMulDynlinkJIT/matrixMulDynlinkJIT.html)里，先看默认的 `p = 37`，再切到同一指令的 32 个线程。前者能看清一次乘加怎样接上下一次，后者能看清每个线程的 R9 为什么可以存不同的值。可与[分块乘法图](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.html)对照。两例定位的是同一个输出，输入数据不同。

### 动态加载和即时编译各做什么

| 沿调用顺序读 | 输入、产物和检查位置 |
| --- | --- |
| [main](../cpp/0_Introduction/matrixMulDynlinkJIT/matrixMulDynlinkJIT.cpp#L289) → [initCUDA](../cpp/0_Introduction/matrixMulDynlinkJIT/matrixMulDynlinkJIT.cpp#L109) → [本地 cuInit](../cpp/0_Introduction/matrixMulDynlinkJIT/cuda_drvapi_dynlink.c#L416) | 本地头文件把 [API 版本](../cpp/0_Introduction/matrixMulDynlinkJIT/cuda_drvapi_dynlink_cuda.h#L26)写为 5000。包装层用这个值选择符号版本，真正的[驱动初始化函数](../cpp/0_Introduction/matrixMulDynlinkJIT/cuda_drvapi_dynlink_cuda.h#L1364)只接收 `Flags = 0`。 |
| [dlopen](../cpp/0_Introduction/matrixMulDynlinkJIT/cuda_drvapi_dynlink.c#L324) → [dlsym](../cpp/0_Introduction/matrixMulDynlinkJIT/cuda_drvapi_dynlink.c#L354) → [调用 _cuInit](../cpp/0_Introduction/matrixMulDynlinkJIT/cuda_drvapi_dynlink.c#L428) | Linux 上打开 `libcuda.so.1`，按名字取得 **CPU 函数地址**。例如 [cuCtxCreate_v2](../cpp/0_Introduction/matrixMulDynlinkJIT/cuda_drvapi_dynlink.c#L542) 的地址保存在 `cuCtxCreate`。缺库或缺符号，先查这一层。 |
| [cuModuleLoadDataEx](../cpp/0_Introduction/matrixMulDynlinkJIT/matrixMulDynlinkJIT.cpp#L240) | 驱动读取内嵌 PTX 和[三个选项](../cpp/0_Introduction/matrixMulDynlinkJIT/matrixMulDynlinkJIT.cpp#L200)，为当前设备准备机器码并返回模块。选项 0 是日志容量 1024，选项 1 是主机日志地址，选项 2 是每线程寄存器上限 32。信息日志可以为空，用返回码判断调用是否成功。 |
| [cuModuleGetFunction](../cpp/0_Introduction/matrixMulDynlinkJIT/matrixMulDynlinkJIT.cpp#L271) | 以模块和入口名查找 **GPU 核函数句柄**。找不到时，核对 [PTX 的 .entry](../cpp/0_Introduction/matrixMulDynlinkJIT/extras/matrixMul_kernel_64.ptx#L333)。64 位设备地址对应文件名中的 `_64`，块边长对应 `bs32`，两个 32 位行宽对应入口名中的 `_32bit`。 |
| [args](../cpp/0_Introduction/matrixMulDynlinkJIT/matrixMulDynlinkJIT.cpp#L356) → [cuLaunchKernel](../cpp/0_Introduction/matrixMulDynlinkJIT/matrixMulDynlinkJIT.cpp#L364) | 驱动从五个主机地址读取参数值。实测参数偏移依次是 0、8、16、24、28 字节，值共占 32 字节。在 64 位主机上，保存五个地址的 `args` 数组本身占 40 字节。提交后用 [cuCtxSynchronize](../cpp/0_Introduction/matrixMulDynlinkJIT/matrixMulDynlinkJIT.cpp#L407) 等待，注意此前的异步错误。 |

[构建规则](../cpp/0_Introduction/matrixMulDynlinkJIT/CMakeLists.txt#L22)编入的是两个 `*_ptxdump.c`。本例没有在运行时打开 `.ptx`，也没有像 [vectorAdd_nvrtc](#从源码到函数句柄) 那样先用 NVRTC 编译 CUDA C++。64 位数组共 26489 字节，含末尾的零。读 [ptx2c.py](../cpp/0_Introduction/matrixMulDynlinkJIT/extras/ptx2c.py#L76) 可以看到数组如何生成。[可读的 PTX](../cpp/0_Introduction/matrixMulDynlinkJIT/extras/matrixMul_kernel_64.ptx#L2) 声明目标 `sm_20`，数组里为 `sm_10`，还有旧的文件信息。核对过选中入口的指令，两边一致。修改可读 PTX 不会自动更新数组。

对照 NVIDIA 的 [cuInit](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__INITIALIZE.html)、[模块加载与函数查找](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MODULE.html) 和 [JIT 选项](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html)。示例中的双参数包装函数和错误检查[辅助函数](../cpp/0_Introduction/matrixMulDynlinkJIT/helper_cuda_drvapi.h#L50)均在用例目录内。

### 从一条乘加读懂寄存器复用

跟着块 `(1, 1)` 的线程 `(3, 7)`。按 [PTX 中文导读](../cpp/0_Introduction/matrixMulDynlinkJIT/extras/README.TXT)看第二轮 `t = 1`，块内 `k = 5`，全局下标 `p = 32 × 1 + 5 = 37`。原来在 CUDA C++ 里写成 `Csub += As[ty][k] * Bs[k][tx]` 的这一项，能在三处核对。

1. [PTX 第 428～430 行](../cpp/0_Introduction/matrixMulDynlinkJIT/extras/matrixMul_kernel_64.ptx#L428)的两条 `ld.shared.f32` 沿行走 20 字节、沿列走 640 字节，读出 `As[7][5]` 和 `Bs[5][3]`。接着 `mad.f32 %f21, %f19, %f20, %f18` 计算乘积加原部分和。
2. T400 的 JIT 结果先在 [0x0350](../cpp/0_Introduction/matrixMulDynlinkJIT/sm75/matrixMul_bs32_32bit.sass#L76) 把 B 装入 R12，再在 [0x0370](../cpp/0_Introduction/matrixMulDynlinkJIT/sm75/matrixMul_bs32_32bit.sass#L78) 一次读四个 A，第二个进入 R9。[0x03e0 的 FFMA](../cpp/0_Introduction/matrixMulDynlinkJIT/sm75/matrixMul_bs32_32bit.sass#L94) 为 `FFMA.FTZ R9, R12, R9, R8`，按目的寄存器在前的习惯读，运算顺序可类比 AArch64 的 `FMADD S9, S12, S9, S8`。这里的 `.FTZ` 会对单精度非正规输入和结果作归零处理。
3. [单步记录](../cpp/0_Introduction/matrixMulDynlinkJIT/sm75/registers.txt#L93)中，旧 R9 为 `A[39][37] ≈ 0.843488455`，R12 为 `B[37][35] ≈ 0.726605535`，R8 约为 `7.001205921`。执行后 R9 约为 `7.614089489`。[下一项](../cpp/0_Introduction/matrixMulDynlinkJIT/sm75/matrixMul_bs32_32bit.sass#L96)就用这个新 R9 做加数。每轮末尾交给 R11，第 4 轮结束后[写回 C 的下标 5027](../cpp/0_Introduction/matrixMulDynlinkJIT/sm75/matrixMul_bs32_32bit.sass#L160)，值为 `26.44959259033203`。

PTX 给旧乘数和新结果分别起名 `%f19`、`%f21`。旧乘数最后一次使用后，JIT 可以把两者安排在同一指令前后的 R9。看 [nvdisasm 活跃寄存器表](../cpp/0_Introduction/matrixMulDynlinkJIT/sm75/liveness.sass#L88)，这一行 R9 列为 `x`，表示读取并重写。看[指令编码](../cpp/0_Introduction/matrixMulDynlinkJIT/sm75/encoding.sass#L133)，两行各 64 位合成 16 字节，因此下一条偏移为 `0x03f0`。R9 是线程可见的通用寄存器编号，单凭它无法推出芯片上的物理位置或 SoC 外设地址。

### 一个块怎样在 SM 上执行

本例 [grid](../cpp/0_Introduction/matrixMulDynlinkJIT/matrixMulDynlinkJIT.cpp#L364) 为 `(4, 6, 1)`，每块 `(32, 32, 1)`。一个块驻留在一个 SM 上。目标线程的块内线性编号是 `7 × 32 + 3 = 227`，属于逻辑 warp 7、lane 3。实际分配到哪个 SM 由硬件调度。在[同一条指令的 32 个 lane 记录](../cpp/0_Introduction/matrixMulDynlinkJIT/sm75/registers.txt#L10)里，所有线程都读取 `A[39][37]`，各自用不同的 B 列和原部分和。它们执行同一条乘加，各自写自己的 R9。

Turing 每个 SM 有 4 个 warp 调度器。如果某条指令仍在等输入，调度器可以选择其他就绪的 warp。块内跨 warp 共享数据仍要显式同步。[第一道屏障](../cpp/0_Introduction/matrixMulDynlinkJIT/sm75/matrixMul_bs32_32bit.sass#L64)等所有线程写完本轮的 As 和 Bs，[第二道](../cpp/0_Introduction/matrixMulDynlinkJIT/sm75/matrixMul_bs32_32bit.sass#L150)保护尚未完成的读取。调试记录只能说明观察到的值，不能用单步耗时推算真实吞吐量。[Turing 调优指南](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html)

| 同一份 PTX 的 JIT 选项 | 每线程实际通用寄存器数 | 每个 SM 最多驻留的本例线程块数 |
| --- | --- | --- |
| 未指定上限 | 45 | 1 |
| 上限 32，原例 | 30 | 1 |
| 上限 24 | 24 | 1 |
| 上限 16，编译日志提示调整至 24 | 24 | 1 |

上表是 T400 上的对照结果。这张卡每个 SM 最多驻留 32 个 warp，单个块的 1024 个线程已经占满这个额度。缩减寄存器数也放不进第二块。每个版本的 24576 项输出一致，未测速度。一般还要考虑寄存器分配粒度、共享内存和溢出访存。每线程 30 个、该指令处活跃 25 个、PTX 声明 100 个浮点虚拟名字，分别回答了三个不同的问题。

本次通过 CUPTI 的模块加载回调拿到原例 JIT 生成的 CUBIN，使用 `cuobjdump` 和 `nvdisasm` 读取同一份机器码，用 CUDA-GDB 记录寄存器。仓库保留文本和相对偏移，换卡或驱动版本后应重新核对寄存器和偏移。[PTX 指令集](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) · [反汇编工具](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html) · [CUDA-GDB](https://docs.nvidia.com/cuda/cuda-gdb/index.html) · [自测](questions.md#从入口到寄存器)

## Driver API 纹理采样

`simpleTextureDrv` 和 [Runtime 版](#纹理坐标和双线性插值)用相同的茶壶图、角度和采样公式。先看 [runTest](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L119) 怎样准备输入和输出，再到 [transformKernel](../cpp/0_Introduction/simpleTextureDrv/simpleTexture_kernel.cu#L38) 追一个像素。

### 纹理数据和采样规则

| 用途 | Runtime 版 | 本例的 Driver API |
| --- | --- | --- |
| 给原图分配二维数组 | `cudaMallocArray` | [cuArrayCreate](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L174) 创建单通道 float 数组 `cu_array`，宽和高都按纹素数填 512。 |
| 上传原图 | `cudaMemcpyToArray` | [cuMemcpy2D](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L187) 从 `h_data` 拷 512 行。行首间距和每行有效数据长度恰好都是 2048 字节。 |
| 创建采样所需的句柄 | `cudaCreateTextureObject` | [ResDesc](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L194) 指定数组，[TexDesc](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L202) 指定回绕、双线性过滤和归一化 UV。[cuTexObjectCreate](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L211) 将句柄写回 `TexObject`，随后作为第五个参数传给核函数。 |
| 写入并取回结果 | `cudaMalloc`、`cudaMemcpy` | [cuMemAlloc](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L163) 分配线性输出 `d_data`，核函数写入后由 [cuMemcpyDtoH](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L318) 拷回 `h_odata`。 |

[读图时除以 255](../Common/helper_image.h#L87)改变灰度值的范围。[归一化坐标标志](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L208)决定 UV 的单位，增量 `1/512` 对应一个纹素。使用结束后[先销毁纹理对象](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L348)，再释放它引用的数组。两份设备存储各有自己的释放接口。[NVIDIA 纹理对象文档](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TEXOBJECT.html)

### 跟踪一个茶壶像素

块 `(37, 32)` 的线程 `(4, 0)` 写输出 `(300, 256)`，下标从 0 开始。[旋转后的 UV](#为什么旋转后要加回-05) 约为 `(0.575417, 0.541201)`。[四个邻点](../cpp/0_Introduction/simpleTextureDrv/simpleTexture_kernel.cu#L59)落在原图第 294、295 列与第 276、277 行，对应灰度为上排 194、193，下排 196、193。

本次 T400 回读的 `h_odata[131372]` 约为 `0.76447612`。[保存时乘 255 并截去小数](../Common/helper_image.h#L112)，得到灰度 194。[重读输出文件](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L337)后，比较的是 `194/255`。[compareData](../Common/helper_image.h#L528) 先统计绝对误差超过 0.005 的像素，再判断其占比是否严格小于 15%。本次额外用 `cmp` 核对过，输出文件与参考文件逐字节一致。

结合上一课看 [CMake 的生成选项](../cpp/0_Introduction/simpleTextureDrv/CMakeLists.txt#L41)。配置架构 75 时，构建阶段已把 `sm_75` 机器码放进 fatbin。[查找并读取文件](../Common/helper_cuda_drvapi.h#L400)后，[cuModuleLoadData](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L404) 加载该模块，[cuModuleGetFunction](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L408) 按名字查找入口。

PTX 是虚拟指令集，SASS 是目标 GPU 机器码的汇编表示。这次 [tex2D 和写回](../cpp/0_Introduction/simpleTextureDrv/simpleTexture_kernel.cu#L73)对应 `0x16a0` 处的 `TEX` 和 `0x16e0` 处的 `STG.E.SYS [R2], R5`。R5 暂存采样结果，偏移和寄存器号取决于具体构建。

### 手工打包纹理句柄

默认走 [args 数组](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L226)，驱动按形参布局读取五个值。用 `cuFuncGetParamInfo` 查询本次 64 位构建的核函数，`d_data`、`width`、`height`、`angle`、`TexObject` 的起始字节偏移依次为 0、8、12、16、24。`angle` 结束于偏移 19，随后需要 4 字节填充，8 字节的纹理句柄才符合对齐要求。

[原例的 else](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L270) 直接把句柄写在偏移 20，合计 28 字节，正确长度应为 32。[缓冲区大小参数](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L274)还需要传 `size_t *`，原例给的是 `int *`。这条分支未执行，保留原代码作为对照。[NVIDIA 启动参数规范](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXEC.html) · [自测](questions.md#纹理句柄和灰度值)

## 多卡分段求和

[simpleMultiGPU 的 main](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.cu#L119) 用一个 CPU 线程管理多张卡。每张卡的 [TGPUplan](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.cu#L62) 保存本卡的数据量、两端缓冲区和流。每张卡只读自己的输入，CPU 负责合并结果。以下按两张卡推算。

| 顺着一次求和往下看 | 数据怎样变化 |
| --- | --- |
| [拆分输入](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.cu#L146) | 33554432 个 float 平分成两份，每卡 16777216 个，即 64 MiB。若不能整除，前几张卡各多分一项。 |
| [网格跨步循环](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.cu#L106) | 每卡启动 32 × 256 个线程。块 3 中的线程 5 从下标 773 起步，每次加 8192，依次读 773、8965、17157，直到 16769797，共 2048 项。 |
| [块内归约](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.cu#L112) | 256 个线程共同调用 `Sum`。每块合并 524288 项，块 3 的线程 0 写 `d_Result[3]`。每卡共回传 32 个 float，即 128 字节。 |
| [CPU 汇总](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.cu#L225) | CPU 每次等一张卡回传完成，把 32 个数合成 `h_SumGPU[i]`，再把两张卡的结果相加。 |

### 为什么分两个循环

[提交循环](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.cu#L195)里每张卡的上传、归约、回传共用一条流。切换当前设备不会等待前一张卡完成。[等待循环](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.cu#L218)开始时，所有卡都已收到任务，CPU 等 GPU 0 回传时 GPU 1 仍可执行。用浏览器打开[双卡示意图](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.html)，可以对照每提交一张卡就等待的情况。[NVIDIA 多 GPU 编程说明](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html)

[起点](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.cu#L184)和[终点](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.cu#L251)都记录在 GPU 0 的默认流上。CPU 先等待各卡、汇总并释放资源，再提交终点事件。因此事件间隔可能包含 GPU 0 等待主机继续提交工作的空闲时间。CPU 用 double 从头累加原始输入的校验过程在计时区间外。[多卡自测](questions.md#多卡提交和归约)

## 跨卡拷贝和远端读取

[simpleP2P](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L71) 在同一个进程中分配两块独立显存。假设选中了 GPU 0 和 GPU 1，`g0` 属于前者，`g1` 属于后者。用浏览器打开[跨卡读取交互图](../cpp/0_Introduction/simpleP2P/simpleP2P.html)，切换两次核函数调用，观察访问方和数据来源怎样交换。

[cudaDeviceCanAccessPeer(&can_access_peer, i, j)](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L123) 查询 GPU i 能否直接访问 GPU j 的显存。API 返回状态码，能力结果写进 `can_access_peer`。[选卡条件](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L135)只要求一个方向支持，后面却需要双向访问。复用逻辑时应确认两个方向都可用。选中一对设备后，[先允许 GPU 0 访问 GPU 1](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L166)，再[允许 GPU 1 访问 GPU 0](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L169)。[NVIDIA 的单向授权说明](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__PEER.html)

### 拷贝测速与计算校验

[拷贝循环](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L210)用 `cudaMemcpy(目标, 源, 字节数, cudaMemcpyDefault)`。在统一虚拟地址空间（UVA）中，运行时能从指针判断内存归属。两个方向各拷贝 50 次，共 `100 × 64 MiB = 6.25 GiB`。源码的打印标签写作 GB/s，公式按 GiB/s 换算。[计时结束](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L217)后才[准备校验数据](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L232)。[UVA 和拷贝方向](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__UNIFIED.html)

核函数的参数顺序是 [SimpleKernel(源, 目标)](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L53)。[上传输入](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L237)只写 `g0`。两次启动各有 32768 个块，每块 512 个线程。块 8 的线程 5 对应下标 `8 × 512 + 5 = 4101`，初值为 `4101 % 4096 = 5`。

| 调用 | 发起访问的 GPU | 远端读取 | 本地写入 |
| --- | --- | --- | --- |
| [第一次传入 g0、g1](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L259) | GPU 1 | 从 GPU 0 读出 `g0[4101] = 5` | `g1[4101] = 10` |
| [第二次传入 g1、g0](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L274) | GPU 0 | 从 GPU 1 读出 `g1[4101] = 10` | `g0[4101] = 20` |

[第一次同步](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L262)让 CPU 等 GPU 1 写完 `g1` 才启动下一次计算。[第二次同步](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L277)等 GPU 0 写完 `g0`，随后结果拷回 `h0`。远端读取省去了显式复制整块输入的步骤，数据仍要经过硬件互连。[自测](questions.md#谁在读另一张卡的显存)

## 跨进程共享显存和事件

[simpleIPC 的 main](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L410) 按参数个数区分父子进程。[父进程](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L250)为每张入选的 GPU 分配 64 MiB 显存和一个事件，分别[导出显存句柄](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L360)和[事件句柄](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L364)。每张入选的卡对应一个计算子进程，父进程只负责管理资源。单卡满足条件时，仍有一个父进程和一个子进程。

在 Linux 上，父进程用自己的 PID 命名并[创建共享内存](../Common/helper_multiprocess.cpp#L32)，再通过 [fork 和 execvp](../Common/helper_multiprocess.cpp#L149) 带上子进程编号重新执行程序。[子进程](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L105)用父进程的 PID 找到并[映射同一个对象](../Common/helper_multiprocess.cpp#L75)。这里有两种共享，数据的归属不同。

| 进程共享什么 | 子进程怎样使用 |
| --- | --- |
| 主机上的 `shmStruct` | 读设备表和 CUDA 句柄，更新进程屏障的计数与放行标志。 |
| 父进程分配的显存和事件 | [导入显存](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L168)得到本进程可用的设备指针，地址数值可以与父进程不同。[导入事件](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L170)后可在本进程的流里等待另一进程记录的工作。 |

[选取缓冲区](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L188)用 `(轮次 + 子进程编号) % 子进程数`，[核函数](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L73)把每个字节写成发起计算的进程编号。下面用 `buf0` 和 `buf1` 表示两块缓冲区，跟踪每轮块 0 的线程 5 第一次写入的位置。下标从 0 开始。

| 轮次 | 进程 0 写入 | 进程 1 写入 |
| --- | --- | --- |
| 0 | `buf0[5] = 0` | `buf1[5] = 1` |
| 1 | `buf1[5] = 0` | `buf0[5] = 1` |

### 进程和流各等什么

[进程屏障](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L206)让所有子进程都提交本轮的[事件记录](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L199)后才进入下一轮。因为[流等待](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L192)取调用时最近一次记录的状态，若进程 0 过早等待缓冲区 1，事件可能还没有被记录。第一次记录前事件代表空工作，之后补交的记录不会改变已经发出的等待。[CUDA 事件记录语义](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html)

第二轮进程 0 的流等进程 1 写完缓冲区 1 才能覆盖它。最终进程 0 [回读缓冲区 0](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L214)，再由 CPU [等待自己的流完成](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L219)后检查数据。设有 `n` 个子进程，最后一轮写入者 `p` 满足 `(n - 1 + p) % n = id`，所以[预期字节值](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L226)为 `(id + 1) % n`。原例发现不匹配只打印提示，检查结果时也要看 `Verification mismatch`。

[子进程关闭导入的映射](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L241)，父进程[等待所有子进程退出](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L391)后[释放原始显存](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L403)。[CUDA IPC 接口](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__DEVICE.html) · [自测](questions.md#进程屏障和跨进程事件)

## 主机线程选卡和数组分段

[cudaOpenMP 的 main](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L65) 在同一个进程里分配主机数组 `a`。[omp_set_num_threads](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L133) 设置请求的 CPU 线程数。进入 [parallel 并行区](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L140)时，每个线程都执行同一段代码。这里没有 `omp for`，程序用[线程编号和实际线程总数](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L143)自己划分输入。[OpenMP 并行区](https://www.openmp.org/spec-html/5.1/openmpse14.html) · [如何确定实际线程数](https://www.openmp.org/spec-html/5.1/openmpsu40.html)

[选卡](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L154)用 `cpu_thread_id % num_gpus`，[分段起点](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L163)用 `cpu_thread_id * n / num_cpu_threads`。前者决定本线程在哪里分配显存和启动核函数，后者决定它读写主机数组的哪一段。即使多个线程选中同一张卡，每个线程也会单独申请 `d_a`。[CUDA 当前设备与主机线程](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__DEVICE.html)

以两张卡、实际两个线程为例，[总长度](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L106)为 `2 × 8192 = 16384` 个 int。下标从 0 开始，指针偏移按元素计数，[拷贝长度](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L165)按字节计数。

| CPU 线程 | GPU | 主机区间（含两端） | 每次拷贝 | 每次启动 |
| --- | --- | --- | --- | --- |
| 0 | 0 | `a[0..8191]` | 32 KiB | 64 块，每块 128 个线程 |
| 1 | 1 | `a[8192..16383]` | 32 KiB | 64 块，每块 128 个线程 |

1. CPU 线程 1 [上传第二段](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L175)，`sub_a = a + 8192`。因此 `d_a[133]` 的初值来自 `a[8192 + 133] = 8325`。
2. [核函数](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L41)中，GPU 1 上块 1 的线程 5 算出段内下标 `1 × 128 + 5 = 133`，就地加 3 得到 8328。
3. [回传](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L181)把 `d_a[133]` 放回 `sub_a[133]`，也就是 `a[8325]`。这次 `cudaMemcpy` 返回时，本段已拷完。[CUDA 拷贝的同步行为](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)
4. [并行区结束](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L185)时，CPU 线程在隐式屏障汇合。各段都已回传，主线程可以直接[检查整个数组](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L197)，无需拼接结果。

[块数公式](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L169)使用整数除法，核函数没有处理尾部。完整覆盖要求 `n` 能被 `128 × 实际 CPU 线程数` 整除。按默认配置每卡一个线程时每段 64 块，改成每卡两个线程时每段 32 块。实际分工可以对照[每个线程打印的编号和设备号](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L157)。[自测](questions.md#主机线程和分段下标)

## 按进程分发数据和汇总局部和

[simpleMPI.cpp 的 main](../cpp/0_Introduction/simpleMPI/simpleMPI.cpp#L63) 在每个进程里各执行一次。[commSize 和 commRank](../cpp/0_Introduction/simpleMPI/simpleMPI.cpp#L84) 分别表示通信器内的进程总数和当前进程编号。假设有两个进程，它们的 `commSize` 都是 2，`commRank` 分别是 0 和 1。源码打印的 `nodes` 统计进程数，两个进程可以在同一台机器上。

[每个进程的输入长度](../cpp/0_Introduction/simpleMPI/simpleMPI.cpp#L72)固定为 `10000 × 256 = 2560000` 个 float。只有 rank 0 [创建完整数组](../cpp/0_Introduction/simpleMPI/simpleMPI.cpp#L97)，每个进程都[创建自己的接收数组](../cpp/0_Introduction/simpleMPI/simpleMPI.cpp#L103)。两个进程都调用下面两个集合通信接口。

| 接口 | 每个进程参与的数据量 | rank 0 的职责 |
| --- | --- | --- |
| [MPI_Scatter](../cpp/0_Introduction/simpleMPI/simpleMPI.cpp#L116) | 每个进程接收 2560000 个 float，包括 rank 0 自己 | 将 5120000 个元素按 rank 顺序分成两段。其他进程的发送指针可以为 `NULL`。[发送缓冲区与计数](https://docs.open-mpi.org/en/main/man-openmpi/man3/MPI_Scatter.3.html) |
| [MPI_Reduce](../cpp/0_Introduction/simpleMPI/simpleMPI.cpp#L139) | 每个进程贡献 1 个 float，即本地的 `sumNode` | 用 `MPI_SUM` 汇总，只有 rank 0 的 `sumRoot` 保存最终结果。[归约和接收缓冲区](https://docs.open-mpi.org/en/main/man-openmpi/man3/MPI_Reduce.3.html) |

### 从原始下标到段内下标

1. 假设原始 `dataRoot[2560773]` 为 0.25。rank 1 的起点是 2560000，分发后这个数位于它的 `dataNode[773]`。根进程从阻塞式分发返回后就能[释放完整数组](../cpp/0_Introduction/simpleMPI/simpleMPI.cpp#L121)。
2. [computeGPU](../cpp/0_Introduction/simpleMPI/simpleMPI.cu#L79) 把本段数据[上传到显存](../cpp/0_Introduction/simpleMPI/simpleMPI.cu#L100)。[块 3 的线程 5](../cpp/0_Introduction/simpleMPI/simpleMPI.cu#L62) 算出 `tid = 3 × 256 + 5 = 773`，读取 `input[773]`，把平方根 0.5 写入 `output[773]`。
3. [拷回主机](../cpp/0_Introduction/simpleMPI/simpleMPI.cu#L109)后，rank 1 的 `dataNode[773]` 变成 0.5。[sum](../cpp/0_Introduction/simpleMPI/simpleMPI.cu#L117) 虽然定义在 `.cu` 文件中，仍由 CPU 累加本段结果。每个进程只需交出一个局部和。
4. rank 0 把总和[除以全部元素数](../cpp/0_Introduction/simpleMPI/simpleMPI.cpp#L143)，得到所有平方根的平均值。原例[打印 PASSED](../cpp/0_Introduction/simpleMPI/simpleMPI.cpp#L154) 前没有和数值参考结果比较。

前一例 [cudaOpenMP 显式选卡](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L154)。本例没有调用 `cudaSetDevice`，每个进程默认使用自己可见的设备 0。同机进程若看到相同的设备列表，可能共用同一张 GPU。[CUDA 默认设备](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html) · [自测](questions.md#进程编号和局部和)

## 从设备属性读懂线程块限制

[deviceQuery.cpp](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L74) 在 CPU 端用 CUDA Runtime 查询设备。读输出时先分清三个来源。SM 数来自设备属性，每个 SM 的 CUDA Core 数来自样例的查找表，某个核函数能同时驻留多少块还要结合编译结果。

### 接口返回值和输出参数

| 调用 | 本次在 T400 上看到的结果 |
| --- | --- |
| [cudaGetDeviceCount](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L87) | 返回 `cudaSuccess`（0），通过 `&deviceCount` 写回 1。用 `CUDA_VISIBLE_DEVICES=-1` 对单次运行隐藏所有设备时，返回 `cudaErrorNoDevice`（100），在[错误分支](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L91)退出。 |
| [cudaSetDevice](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L111) | 当前 CPU 线程选中可见设备 0。其他 CPU 线程可以分别选卡。 |
| [cudaGetDeviceProperties](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L115) | 把指定设备的属性写到主机局部变量 `deviceProp`。其中 `multiProcessorCount = 6`，离开循环体后结构体自动销毁。 |
| [cudaDeviceGetAttribute](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L165) | 按枚举值查一项。这里查到峰值时钟 1425000 kHz，换成 [cudaDevAttrMultiProcessorCount](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L421) 也能读出 6 个 SM。 |

本次[版本查询](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L123)得到两个 13020，分别表示驱动支持的最高 CUDA 版本和所用 Runtime 版本，均为 13.2。[编译条件](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L173)里的 `CUDART_VERSION` 来自头文件。GPU 计算能力则是 7.5，编译目标为 `sm_75` 时设备代码中的 `__CUDA_ARCH__` 为 750。[版本接口](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART____VERSION.html)

### 从编译命令核对实际链接方式

在 Linux 上将 CMake 和 nvcc 加入 `PATH` 后，从仓库根目录执行以下命令。这里的 75 对应本次使用的 T400。

```bash
cmake -S cpp/1_Utilities/deviceQuery -B build/deviceQuery -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/deviceQuery --parallel 2
./build/deviceQuery/deviceQuery
readelf -d build/deviceQuery/deviceQuery | grep libcudart
```

[启动提示](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L82)中的 `static linking` 是固定文字。这个 [CMake 目标](../cpp/1_Utilities/deviceQuery/CMakeLists.txt#L33) 链接 `CUDA::cudart`。本次在 ELF 的 `NEEDED` 项里找到了 `libcudart.so.13`，确认程序动态依赖 CUDA Runtime。沿调用向下看，Runtime 可以通过 CUDA 驱动获取设备信息。单凭返回的属性值还无法判断驱动这次是否直接读取了硬件寄存器。

### 一个 SM 能同时放几个块

[核心数的计算](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L159)用到了 [_ConvertSMVer2Cores](../Common/helper_cuda.h#L652)。`(7 << 4) + 5 = 0x75`，查到[每个 SM 有 64 个 CUDA Core](../Common/helper_cuda.h#L674)，整卡共 `6 × 64 = 384` 个。T400 [每个 SM 最多驻留 1024 个线程](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L252)，整卡最多驻留 6144 个线程。驻留表示 SM 保留了线程的执行状态，调度器从就绪的 warp 中选择要发射的指令。

固定 [matrixMul 的输出尺寸](../cpp/0_Introduction/matrixMul/matrixMul.cu#L361)为 320 行、640 列。下标从 0 开始。比较两种分块时保持矩阵大小不变，单独改变块边长。下表的网格由尺寸推算，资源用量和驻留上限由临时程序查询，未测速度。

| 同一个输出元素 `C[39][35]` | `MatrixMulCUDA<32>` | `MatrixMulCUDA<16>` |
| --- | ---: | ---: |
| 写入它的块 `(bx, by)` 和线程 `(tx, ty)` | (1, 1) 和 (3, 7) | (2, 2) 和 (3, 7) |
| 网格宽 × 高 | 20 × 10 | 40 × 20 |
| 每块线程数 / warp 数 | 1024 / 32 | 256 / 8 |
| 每块静态共享内存 | 8192 B | 2048 B |
| 每线程 32 位寄存器数 | 44 | 39 |
| 每个 SM 最多驻留的块数 | 1 | 4 |
| 6 个 SM 最多驻留的块数 | 6 | 24 |

用 32 × 32 的块时，行号为 `1 × 32 + 7 = 39`，列号为 `1 × 32 + 3 = 35`。换成 16 × 16 后，块起点仍是第 32 行、第 32 列。两种情况最终都把那一行和那一列的点积[写入](../cpp/0_Introduction/matrixMul/matrixMul.cu#L144) `C[39 × 640 + 35]`，一维下标为 24995。[跟踪这次点积](#一个线程怎样算出矩阵乘积)

32 × 32 的块只占 8 KiB 共享内存，低于[每块默认的 48 KiB 上限](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L231)。即使 SM 的 64 KiB 共享内存还有余量，第一块的 1024 个线程已经用完线程额度。换成 16 × 16，每块 256 个线程，按线程数能放 4 块。能否放满还要结合寄存器、共享内存和架构限制。

本次用 CUDA 13.2、`-O3 -arch=sm_75` 编译这两个模板实例。用 `cudaFuncGetAttributes` 读取 `numRegs` 和 `sharedSizeBytes`，再用 [cudaOccupancyMaxActiveBlocksPerMultiprocessor](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L416) 查询驻留上限。最后一个参数传 0，与 [matrixMul 的启动参数](../cpp/0_Introduction/matrixMul/matrixMul.cu#L227) 一致，两张静态共享数组已计入核函数本身。换编译选项后寄存器用量可能变化。[官方驻留查询接口](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__OCCUPANCY.html) · [自测](questions.md#设备属性与驻留上限)

## Driver 查询设备与当前上下文

[deviceQueryDrv.cpp](../cpp/1_Utilities/deviceQueryDrv/deviceQueryDrv.cpp#L48) 直接调用 Driver API。[cuInit(0)](../cpp/1_Utilities/deviceQueryDrv/deviceQueryDrv.cpp#L66) 中的 0 是初始化标志。[cuDeviceGetCount](../cpp/1_Utilities/deviceQueryDrv/deviceQueryDrv.cpp#L70) 返回 `CUDA_SUCCESS`，通过地址写回设备数 1。之后 [dev = 0](../cpp/1_Utilities/deviceQueryDrv/deviceQueryDrv.cpp#L82) 才表示第一张可见设备。也可以通过 `cuDeviceGet(&dev, ordinal)` 从序号取得设备句柄。[初始化](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__INITIALIZE.html) · [设备管理](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__DEVICE.html)

### 跟踪一次属性查询

| 想知道什么 | Runtime 版 | Driver 版 |
| --- | --- | --- |
| 可见设备数 | [cudaGetDeviceCount](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L87) | [cuDeviceGetCount](../cpp/1_Utilities/deviceQueryDrv/deviceQueryDrv.cpp#L70) |
| 计算能力 | [cudaGetDeviceProperties](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L115) 填写结构体的 `major` 和 `minor` | [cuDeviceGetAttribute](../cpp/1_Utilities/deviceQueryDrv/deviceQueryDrv.cpp#L90) 分两次写入 7 和 5 |
| 设备名 | `deviceProp.name` | [cuDeviceGetName](../cpp/1_Utilities/deviceQueryDrv/deviceQueryDrv.cpp#L94) 写入主机字符数组 |
| GPU 间访问能力 | [cudaDeviceCanAccessPeer](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L366) | [cuDeviceCanAccessPeer](../cpp/1_Utilities/deviceQueryDrv/deviceQueryDrv.cpp#L382) |

从 [SM 数量的查询](../cpp/1_Utilities/deviceQueryDrv/deviceQueryDrv.cpp#L133) 走一遍。主机传入 `&multiProcessorCount`，[getCudaAttribute<int>](../Common/helper_cuda_drvapi.h#L91) 把这个地址直接传给 `cuDeviceGetAttribute`。CUDA 13.2 头文件中 `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT` 的枚举值是 16，表示要查哪一项。设备 0 上实际写回的是 6，调用状态是 0。再按计算能力 7.5 [查表](../Common/helper_cuda_drvapi.h#L123)得到每个 SM 有 64 个核心，整卡共 384 个。

### 查总量和查空闲量为什么不同

`CUdevice` 指明设备。`CUcontext` 管理 GPU 执行环境，CPU 线程可以有一个当前上下文。[cuDeviceTotalMem](../cpp/1_Utilities/deviceQueryDrv/deviceQueryDrv.cpp#L118) 的参数里已经有设备句柄。`cuMemGetInfo` 只有两个输出地址，查询时需要当前上下文。[上下文管理](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__CTX.html) · [显存管理](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html)

下面是独立临时程序在同一 CPU 线程上的实测。原样例只查询设备属性和总量，没有创建上下文。

| 操作 | `cuCtxGetCurrent` 写回的值 | 结果 |
| --- | --- | --- |
| 初始化驱动，查询设备 0 的名称、计算能力和总显存 | `NULL` | T400，7.5，1760100352 字节 |
| 调用 `cuMemGetInfo` | `NULL` | 返回 201，即 `CUDA_ERROR_INVALID_CONTEXT` |
| 像 [vectorAddDrv](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L110) 一样调用 `cuCtxCreate`，再查空闲量 | 新建的上下文 | 成功，空闲 1623.6875 MiB，总量 1678.5625 MiB |
| [cuCtxDestroy](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L332) 销毁本次创建的上下文 | `NULL` | 该线程回到没有当前上下文的状态 |

重复这个实验时，先保存预期失败的 `CUresult`，用 `cuGetErrorName` 看错误名。直接将这次调用交给 [checkCudaErrors](../Common/helper_cuda_drvapi.h#L71) 会在 201 处退出，无法继续做第二次查询。空闲显存会随负载变化。

### 独立显存与映射主机内存

这张 T400 的 [integrated](../cpp/1_Utilities/deviceQueryDrv/deviceQueryDrv.cpp#L264) 为 0，说明它是独显。[canMapHostMemory](../cpp/1_Utilities/deviceQueryDrv/deviceQueryDrv.cpp#L267) 为 1，说明它还可以访问映射后的锁页主机内存。两个字段分别回答硬件类型和内存访问能力。

本次用 NVML 的字节数核对，物理显存 2048 MiB 减去预留的 369.4375 MiB，恰好得到 CUDA 报告的 1678.5625 MiB。两个样例都按整数显示成 1679。这个总量已经包含正在使用的部分。[显存统计](https://docs.nvidia.com/deploy/nvidia-smi/index.html) · [自测](questions.md#设备句柄与显存查询)

在 CMake 和 nvcc 都已加入 `PATH` 的 Linux 环境下，从仓库根目录执行以下命令。75 对应本次的 T400。

```bash
cmake -S cpp/1_Utilities/deviceQueryDrv -B build/deviceQueryDrv -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/deviceQueryDrv --parallel 2
./build/deviceQueryDrv/deviceQueryDrv
readelf -d build/deviceQueryDrv/deviceQueryDrv | grep libcuda
```

本次 [Driver 版链接目标](../cpp/1_Utilities/deviceQueryDrv/CMakeLists.txt#L33) 为 `CUDA::cuda_driver`，ELF 的 `NEEDED` 项包含 `libcuda.so.1`。上一例 [Runtime 版](#从编译命令核对实际链接方式) 直接依赖 `libcudart.so.13`。两份源码里的静态链接提示都是固定字符串。

## 按方向查询 GPU 互连

[topologyQuery.cu](../cpp/1_Utilities/topologyQuery/topologyQuery.cu#L47) 回到 Runtime API。先看每次查询有几个设备参数，就能分清两处同名的 `atomicSupported`。

| 查询的两端 | 源码 | 结果写到哪里 |
| --- | --- | --- |
| GPU 0 → GPU 1 | [cudaDeviceGetP2PAttribute](../cpp/1_Utilities/topologyQuery/topologyQuery.cu#L81) 的最后两个参数是源设备 0 和目标设备 1 | 内层循环的 `atomicSupported`，描述这条连接对原生原子操作的支持 |
| GPU 0 与主机 | [cudaDeviceGetAttribute](../cpp/1_Utilities/topologyQuery/topologyQuery.cu#L100) 的最后一个参数是设备 0，另一端由 `cudaDevAttrHostNativeAtomicSupported` 指定为主机 | 第二段循环新建的 `atomicSupported`，每张卡单独查询 |

### 怎样读两张卡的输出

假设只有 GPU 0 和 GPU 1 可见。[双重循环](../cpp/1_Utilities/topologyQuery/topologyQuery.cu#L60) 跳过相同编号，分别查询 0 → 1 和 1 → 0。虽然日志写着 `<->`，每组结果只描述当次参数指定的方向。对每个方向都先查完三项，再按 [accessSupported](../cpp/1_Utilities/topologyQuery/topologyQuery.cu#L85) 决定是否打印。

- [访问能力](../cpp/1_Utilities/topologyQuery/topologyQuery.cu#L74)决定这组结果是否显示。这里没有开启访问权限，可对照 [simpleP2P 分别开启两个方向](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L166)。
- [perfRank](../cpp/1_Utilities/topologyQuery/topologyQuery.cu#L76) 越小表示相对性能等级越好，0 是最佳等级。要知道实际带宽，还要做传输和计时。
- [原生原子操作](../cpp/1_Utilities/topologyQuery/topologyQuery.cu#L81)这一项为 1 表示全部支持。CUDA 13.2 还能用 `cudaDevP2PAttrOnlyPartialNativeAtomicSupported` 查询是否只支持部分操作。仅凭本例的 `no` 无法判断某一种具体操作是否可用。[NVIDIA 设备属性查询](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__DEVICE.html)

### 只有一张卡时还会查什么

按源码推演，若只看到设备 0，唯一的设备对 `(0, 0)` 会被 [continue](../cpp/1_Utilities/topologyQuery/topologyQuery.cu#L63) 跳过。随后 [GPU 与主机的循环](../cpp/1_Utilities/topologyQuery/topologyQuery.cu#L95) 执行一次。只要查询成功，就会打印 `GPU0 <-> CPU` 和一行 `Atomic Supported`。这里没有实测具体的 yes 或 no。

例如，两个 GPU 线程更新本卡显存中的同一计数器，可以回看 [atomicAdd](../cpp/0_Introduction/simpleAtomicIntrinsics/simpleAtomicIntrinsics.cu#L139)。若 CPU 和 GPU 并发更新同一个主机计数器，还要核对内存类型、互连能力以及两端使用的原子操作和作用域。能映射这块内存只说明可以访问它。[系统作用域的例子](../cpp/0_Introduction/systemWideAtomics/systemWideAtomics.cu#L80) · [自测](questions.md#互连方向和原子操作)

## 十种求和归约怎样分工

[离线逐轮图解](../cpp/2_Concepts_and_Techniques/reduction/reduction.html) · [Bank 访存](../cpp/2_Concepts_and_Techniques/reduction/reduction.html#banks) · [多块汇总](../cpp/2_Concepts_and_Techniques/reduction/reduction.html#blocks) · [自测](questions.md#归约中的线程和分组)

浏览器打开示例目录里的 `reduction.html` 就能单步看每轮读写。先用 1～8 比较配对，再切换成原例的一组随机数。前者得到 36，后者在一次 T400 测试中得到 1167。输入由 [主机上的 rand()](../cpp/2_Concepts_and_Techniques/reduction/reduction.cpp#L566) 生成，换环境后序列可能不同。

[runTest](../cpp/2_Concepts_and_Techniques/reduction/reduction.cpp#L512) 默认选第 7 版。[reduce](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L810) 在 CPU 端选核函数，每个块向 `g_odata[blockIdx.x]` 写一个局部和。[benchmarkReduce](../cpp/2_Concepts_and_Techniques/reduction/reduction.cpp#L293) 默认把这些和交给下一次 GPU 归约，直到剩一个值。`-cpufinal` 让 CPU 完成最后的合并。

| 版本 | 跟踪哪一步 |
| --- | --- |
| [0](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L160) → [1](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L203) | 输入 1～8。第一轮写下标 0、2、4、6，负责加法的线程从 0、2、4、6 换成 0、1、2、3。两版都得到 3、7、11、15，再合成 10、26，最后得到 36。 |
| [2](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L246) → [3](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L282) | 前半段加后半段得到 6、8、10、12。第 3 版用 4 个线程各读两个输入，先加再存，线程 0 的 `mySum` 依次为 6、16、36。 |
| [4](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L353) → [5](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L426) | 剩 64 项时由 warp 0 接手，先合并另一半，再做 shuffle。第 5 版展开前面的循环。128 线程版本生成的 PTX 省掉了两段加法，仍保留条件外的同步。 |
| [6](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L497) → [7](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L622) | 先跨步累加。第 7 版让每个 warp 先求和，只有 lane 0 写共享内存。128 个线程留下 4 项，通过一次块同步交给 warp 0。 |
| [8](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L670) → [9](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L735) | 第 8 版先在共享内存中合并到 32 项。第 9 版分成两个等大的组，各求一次和，块内线程 0 合并两项。 |

### 谁来收集块和

跟着 [主机循环](../cpp/2_Concepts_and_Techniques/reduction/reduction.cpp#L349) 中的 `s` 看。它表示还剩多少项。输入 1～16，第 0 版每块 8 线程，首轮两个块先后或并行完成，各自写出 36、100。接下来可以回读两个数让 CPU 相加，也可以在设备内复制这两项，再启动一块两个线程求出 136。下一次启动和拷贝在同一条流中按顺序执行。

默认规模为 2²⁴ 项，每块最多 256 线程。第 5 版每块处理 512 项，GPU 每次启动后依次剩 32768、64、1 项。第 6～9 版默认最多 64 块，首轮用跨步循环覆盖全部数据，再把这 64 项归约成 1 项。`-cputhresh=64` 会在剩余数量恰好为 64 时交给 CPU。

[第 6 版](../cpp/2_Concepts_and_Techniques/reduction/reduction.html#k6) 选 2 块、每块 32 线程。输入 1～256 时，块 0 的线程 0 依次读下标 0、32、128、160，私有值为 324。切换到 1～250 后，改读下标 0、64、128、192，得到 388。前者每次前进 128 个位置并读一对，后者每次前进 64 个位置只读一项。

### 按一次请求判断 Bank Conflict

对这个 `int` 数组，假设下标 0 在 Bank 0，按 `下标 % 32` 找 Bank。一次 warp 级共享内存读取中，多个线程读同一个 Bank 的不同 32 位字会引起冲突。读同一个字可以广播。不同 warp 各发请求，仍可能竞争带宽。[NVIDIA 对请求和冲突的说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#shared-memory)

- [第 1 版](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L205) 在 64 线程块中，首轮线程 0、16 同时读左操作数的下标 0、32，发生两路冲突。
- [第 4 版](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L357) 在 128 线程块中，线程 0 读 `sdata[64]` 再写 `sdata[0]`，属于不同指令。看同一轮 warp 0 的读请求，32 个线程读下标 64～95，分布在 32 个 Bank。

### 从 Shuffle 到 Redux

对照 [通用 shuffle 循环](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L97) 与 [整数特化](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L114)。NVCC 13.2 生成的 SM 7.5 PTX 用 `shfl.sync.down.b32` 取其他 lane 的值，再用 `add.s32` 相加。SM 8.0 目标用 `redux.sync.add.s32` 直接对掩码选中的线程做整数求和。后者只做了交叉编译。PTX 指令条数不能直接当成运行周期数。

[第 7 版](../cpp/2_Concepts_and_Techniques/reduction/reduction.html#k7) 用一个 128 线程块处理 1～256，四个 warp 的和分别为 5152、7200、9248、11296。[最后一次投票](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L638) 在 warp 0 得到 `0x0f`。通用 shuffle 循环仍从偏移 16 开始，lane 0 会尝试读未参与的 lane 16、8、4。T400 上临时打印这三次均得到 0，但 [CUDA 没有保证未参与线程会提供 0](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-shuffle-functions)。本例也验证了让整个 warp 0 参加、前 4 个 lane 读数据、其余显式填 0 的做法，结果为 32896。

### 原例与上游修复的区别

学习分支保留 NVIDIA 原算法。[英文 PR #479](https://github.com/NVIDIA/cuda-samples/pull/479) 在独立分支针对 [#398](https://github.com/NVIDIA/cuda-samples/issues/398) 提出修复。两次调用的参与者都从 lane 0 起连续排列，数量为 2 的幂，因此能用 `width = __popc(mask)` 确定分组宽度，从 `width / 2` 开始，并将 `width` 传给 shuffle。4 项只做偏移 2、1 两轮，1 项无需交换。稀疏掩码不能只数 1 来套用这个办法。

[非 2 的幂分支](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L1088) 还有一个容易被总和掩盖的问题。输入 2049 个 1，两个块各 1024 个线程。原代码传 `true`，块和为 `[2048, 1]`。按其他规格的单项跨步方式传 `false`，块和为 `[1025, 1024]`。两者最后都得到 2049，所以验证时还要逐块核对。

### 两种分组怎样合并局部和

用临时程序传入 1～256，设一个块、128 个线程。在 T400 上核对了中间值。两版的线程 100 都读下标 100 和 228，先算得 101 + 229 = 330。

- [第 8 版](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L703) 先把 128 个数写入共享内存。线程 36 在步长 64 时读取线程 100 的值。步长 32 时，线程 4 再读取线程 36 的结果。最后第 0 个 32 线程组共同调用 `cg::reduce`，仅线程 0 写出 32896。
- [第 9 版](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L784) 的两个组各有 64 个线程。线程 100 属于第 1 组，组内编号 36。线程 0、64 分别写出 12352、20544。块同步后，线程 0 串行相加。组内通信使用的 `scratch` 和存放两个结果的 `sdata` 是两份共享内存。[Cooperative Groups 文档](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/device-callable-apis.html#class-thread-block-tile)

[调度条件](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L825) 为 `threads < 64 && whichKernel == 9`。默认数据量下指定第 9 版，首轮 64 个块各 256 个线程，下一轮只需 32 个线程，实际回退到第 7 版。源码上方英文注释把限制方向写反了。[分组自测](questions.md#归约中的线程和分组)

## 每个线程怎样得到自己前面的和

输入 `[1, 2, 3, 4]`，加法归约得到 10，包含当前位置的前缀和为 `[1, 3, 6, 10]`。每项减掉自己的原值就得到排他前缀和 `[0, 1, 3, 6]`。对照 [CPU 参考实现](../cpp/2_Concepts_and_Techniques/scan/scan_gold.cpp#L40)，每个独立数组都从 0 开始。

用浏览器打开源码目录里的 [scan.html](../cpp/2_Concepts_and_Techniques/scan/scan.html#shared)，按左右方向键逐步查看每轮读取的下标。切到[三角形分配](../cpp/2_Concepts_and_Techniques/scan/scan.html#triangles)，四个线程分别生成 `[3, 5, 2, 4]` 个三角形。排他前缀和给出的写入起点是 `[0, 3, 8, 10]`。线程 2 负责下标 8、9，到下标 10 就交给线程 3。

[短数组核函数](../cpp/2_Concepts_and_Techniques/scan/scan.cu#L170) 每个线程接手一个 `uint4`。以 1～16 为一组，[scan4Inclusive](../cpp/2_Concepts_and_Techniques/scan/scan.cu#L122) 在每个线程内先求 4 项的前缀和，再把四个线程各自的 `.w` 交给 [scan1Exclusive](../cpp/2_Concepts_and_Techniques/scan/scan.cu#L108)。此时 `size = 16 / 4 = 4`。

| [scan1Inclusive](../cpp/2_Concepts_and_Techniques/scan/scan.cu#L73) 的阶段 | 共享内存下标 4～7 | 线程 2 的计算 |
| --- | --- | --- |
| 初始 | 10、26、42、58 | 在下标 6 放入 9 + 10 + 11 + 12 = 42 |
| 偏移 1 | 10、36、68、100 | 读下标 6 和 5，42 + 26 = 68 |
| 偏移 2 | 10、36、78、136 | 读下标 6 和 4，68 + 10 = 78 |

下标 0～3 存 0，给靠左的线程提供补位。第一道块屏障保证本轮读到已写好的值，第二道保证所有线程读完再覆盖。线程 2 取回 78，减去本线程的 42，得到同组前两个线程的和 36。给本线程的 `(9, 19, 30, 42)` 都加上 36，就得到 `(45, 55, 66, 78)`。[scan4Exclusive](../cpp/2_Concepts_and_Techniques/scan/scan.cu#L152) 再逐项减去输入 `(9, 10, 11, 12)`，返回 `(36, 45, 55, 66)`。[逐步跟踪线程 2](../cpp/2_Concepts_and_Techniques/scan/scan.html#vector)

临时程序使用 CUDA 13.2 和 T400，传入连续整数 1～1024，分别按 4、8、16、…、1024 项分组。9 种长度的短数组输出均与原例 CPU 参考实现及等差数列公式一致。原例 [main](../cpp/2_Concepts_and_Techniques/scan/main.cpp#L67) 用随机输入。[分组自测](questions.md#前缀和的分组边界)

### 一个数组跨越多个块时怎样接上前缀和

[scanExclusiveLarge](../cpp/2_Concepts_and_Techniques/scan/scan.cu#L364) 在同一默认流里顺序启动三个核函数。每块 256 个线程，第一、三步每线程处理 4 项。以一个数组 1～2048 为例，最终每项等于本块内排在它前面的和，加上同一数组前面所有块的总和。

| 核函数 | 启动规模 | T400 上临时程序读回的结果 |
| --- | --- | --- |
| [scanExclusiveShared](../cpp/2_Concepts_and_Techniques/scan/scan.cu#L379) | 2 块 × 256 线程 | 每块独立计算排他前缀和。块 1 开头四项为 `[0, 1025, 2051, 3078]`。 |
| [scanExclusiveShared2](../cpp/2_Concepts_and_Techniques/scan/scan.cu#L390) | 1 块 × 256 线程 | 用两个块的总和做排他前缀和，写出 `d_Buf = [0, 524800]`。 |
| [uniformUpdate](../cpp/2_Concepts_and_Techniques/scan/scan.cu#L399) | 2 块 × 256 线程 | 块 1 的线程 0 写回 `uint4` 下标 256，对应原数组下标 1024～1027，得到 `[524800, 525825, 526851, 527878]`。 |

[第二步的下标](../cpp/2_Concepts_and_Techniques/scan/scan.cu#L220) 按单个 `uint` 计。块 0 末项的排他结果是 523776，补上输入 1024 得 524800。块 1 同理为 1571328 + 2048 = 1573376。这里的 `N` 为第一步的总块数，`arrayLength` 为每个独立数组占的块数，本例都是 2。其余 254 个线程带着 0 参加块同步，跳过全局读写。

原例 [main](../cpp/2_Concepts_and_Techniques/scan/main.cpp#L163) 一批有 6815744 项，每个数组长 2048 时共有 3328 个数组。三个核函数依次启动 6656、26、6656 个块。第二步总共有 6656 项，每 2 项独立扫描，跨到下一个数组时偏移重新从 0 开始。[切换两个或四个块](../cpp/2_Concepts_and_Techniques/scan/scan.html#blocks) · [改变分组的自测](questions.md#前缀和的分组边界)

### scan 的计时覆盖多少项

`main.cpp` 对每种长度连续扫描 100 次，每次都处理整批 `N = 6815744` 项。等待 GPU 完成后，用总秒数除以 100 得到 `timerValue`。整批吞吐量以 MElements/s 为单位，计算公式为 `1.0e-6 * N / timerValue`。回读和 CPU 校验在计时结束后进行。

学习分支保留了原例的计算式，分子和打印的 `Size` 都取单个数组的长度。[短数组汇总](../cpp/2_Concepts_and_Techniques/scan/main.cpp#L142) 每批有 6656 个长度 1024 的数组，[长数组汇总](../cpp/2_Concepts_and_Techniques/scan/main.cpp#L201) 每批有 26 个长度 262144 的数组。同样的耗时换算为整批吞吐量，分别是原式的 6656 倍和 26 倍。向上游提交的 [PR #480](https://github.com/NVIDIA/cuda-samples/pull/480) 单独修正了统计口径和块大小相关的注释，核函数算法保持不变。

## 线程 37 怎样用 shuffle 得到前缀和

[一维逐轮读数](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.html#scan) · [16 个像素](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.html#row) · [四次写回](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.html#xor) · [纵向累加](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.html#column) · [比较两种 Bank 分布](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.html#banks)

用浏览器离线打开 shfl_scan.html。按左右方向键逐步查看，切换行扫描、XOR 和列扫描时保留同一像素。页面按原例全 1 输入推算。下面标明实测的表格来自单独的 GPU 测试。

[上一例](../cpp/2_Concepts_and_Techniques/scan/scan.cu#L93) 从共享内存读左边的旧值。[本例](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L106) 用 `__shfl_up_sync(mask, value, i, 32)` 取得同一 warp 中编号小 `i` 的 lane 在这一轮提供的 `value`。全 warp 参加交换，只有 `lane_id >= i` 的线程执行加法。每个位置保留包含自己的和。前四项换成 1、2、3、4 时，前四个结果是 1、3、6、10。[NVIDIA 的 warp shuffle 说明](https://docs.nvidia.com/cuda/archive/13.0.1/cuda-c-programming-guide/index.html#warp-shuffle-functions)

[原例输入](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L303) 全是 1。下面是 T400 上临时副本记录的块 0 线程 37 的读数。它属于 warp 1，lane 为 5。

| 偏移 | 参与加法的左侧值 | 更新后覆盖的下标 | `value` |
| --- | --- | --- | --- |
| 1 | 线程 36 的 1 | 36～37 | 2 |
| 2 | 线程 35 的 2 | 34～37 | 4 |
| 4 | 线程 33 的 2 | 32～37 | 6 |
| 8、16、32 | 跳过加法 | 32～37 | 6 |

各 warp 末线程将结果写入 [sums](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L119)。第一次块同步后，warp 0 的前 8 个线程把 8 个 32 扫描成 32、64、96、128、160、192、224、256。第二次块同步后，线程 37 [读取前一个 warp 的累计和](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L156)，把 6 + 32 写到 `data[37]`。

### 从块内的 38 到全局的 294

[原例](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L303) 的 65536 个输入都是 1。每个 warp 算完得到 1～32，末线程写入 32。每个块的 8 个 warp 合并后得到 1～256，线程 255 [把块总和 256 写入显存](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L168)。共享内存 `sums` 保存本块的 8 个 warp 和，显存 `d_partial_sums` 保存 256 个块的结果，供下次启动读取。

在 T400 上用临时程序按[原例的顺序和参数启动三次核函数](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L342)，每一步都回读并逐项检查 65536 个数据和 256 个块结果。

| 完成步骤 | `d_data[293]` | `d_data[549]` | `d_partial_sums` 前三项和末项 |
| --- | ---: | ---: | --- |
| 各块各自扫描 | 38 | 38 | 256、256、256、…、256 |
| 扫描块和 | 38 | 38 | 256、512、768、…、65536 |
| 跨块加回 | 294 | 550 | 256、512、768、…、65536 |

第二次只用一个 256 线程块，`data` 指向 `d_partial_sums`，结果原地写回。第三个形参[默认为 NULL](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L65)，跳过另存块总和的分支。

[第三次启动](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L346) 将数据首地址移到 `d_data + 256`，块和指针保持原位。新块 b 处理原第 b+1 号块，使用累计到原块 b 为止的和。新块 0 的线程 0 将 256 写进共享变量 `buf`，[块同步](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L192)后线程 37 写 `data[37]`，即 `d_data[293]`。它已有下标 256～293 的 38 项，再加 0～255 的 256 项，合计 294。原块 0 前面没有数据，无需加回。

[主机打印的总和](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L357)来自第二次启动写出的最后一个块前缀和。第三次启动负责补齐每个位置。原例的 [CPUverify](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L204) 将带符号的差累加，正负误差可能抵消。临时程序逐项比较，三个阶段的错误数均为 0。

## 积分图的一行怎样分给 120 个线程

[二维示例](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L388) 使用 1920 × 1080 的单通道图像，下标从 0 开始，x 表示列，y 表示行。输入每个字节都是 1。先沿行累加到 x，结果为 x + 1。再沿列把上面各行和本行的结果加起来，积分图中这一项就是左上角到 (x, y) 的矩形之和，等于 (x + 1) × (y + 1)。对普通图像同样可以用四个积分图读数求任意矩形内的像素和。

例如求列 596～597、行 1～2 的窗口和。用右下角的积分减去左侧和上方，再加回重复扣掉的左上角，得到 `I(597,2) - I(595,2) - I(597,0) + I(595,0) = 1794 - 1788 - 598 + 596 = 4`。即使图中像素值各不相同，仍只需这四次读取。窗口贴着上边或左边时，把越过边界的项当成零。

[输入填充](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L420) 按字节执行。一个 uint4 的四个分量均为 `0x01010101`，[拆开](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L43)后共 16 个值为 1 的像素。每行分 120 份，用一个块处理，一共 1080 个块。输出每像素 4 字节，16 个结果放入 [packed_result](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L52) 的四个 uint4。输入每行 120 个 uint4，输出每行 480 个 uint4。源码给两个设备数组都分配了实际图像所需容量的 4 倍，理解行跨度时按有效项数算。

在 [shfl_intimage_rows](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L223) 中取 `blockIdx.x = 2`、`threadIdx.x = 37`。读取 `img[2 × 120 + 37]`，对应这一行的列 592～607。先做四组独立的 1～4，再用[组末的值](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L102)依次补成 1～16。[warp 内扫描](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L137)时，lane 5 在偏移 1、2、4 时从线程 36、35、33 取得 16、32、32，每次都加到全部 16 项上，得到 81～96。再[补上 warp 0 的 512](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L190)，得到 593～608。

| 跟踪像素 (597, 2) | 数值 |
| --- | ---: |
| 线程 37 的第 5 号位置，含自己共 6 项 | 6 |
| 加上同一 warp 前五个线程 | 86 |
| 加上第一个 warp，得到行前缀和 | 598 |
| 把第 0、1、2 行在这一列的结果相加 | 1794 |

CUDA 13.2、T400 上，临时程序分别调用原行、列核函数，每次回读 2073600 个结果，逐项校验均通过。另调用原 `get_prefix_sum` 读到线程 37 的四组输出依次为 593～596、597～600、601～604、605～608。[原例最后的检查](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L464)只比较右下角的和。

**分组限制**　[NVIDIA 文档第 5.7.3.3.1 节](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/device-callable-apis.html#tiled-partition) 要求父组大小能被静态分组大小整除。原例 [120 个线程](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L409) 调用 [tiled_partition<32>](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L63) 时剩余 24 个线程。当前环境的实测结果不能保证这种配置在其他环境也能正确运行。

### 行扫描结果由谁写回

[`idxToElem`](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L230) 用 0～3 选择当前 `result.x/y/z/w`，按引用捕获，能看到交换后的内容。把行内第 j 个 `uint4` 记作 Vj，它包含列 4j～4j+3 的结果。输入全为 1 时，V0 为 (1, 2, 3, 4)，V1 为 (5, 6, 7, 8)。表中数字只表示 V 的编号。

| 线程 | 初始 x、y、z、w | [第一次交换后](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L303) | [第二次交换后](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L319) |
| --- | --- | --- | --- |
| T0 | 0、1、2、3 | 0、5、10、15 | 4、1、14、11 |
| T1 | 4、5、6、7 | 4、1、14、11 | 0、5、10、15 |
| T2 | 8、9、10、11 | 8、13、2、7 | 12、9、6、3 |
| T3 | 12、13、14、15 | 12、9、6、3 | 8、13、2、7 |

[`shfl_xor`](https://docs.nvidia.com/cuda/archive/13.0.1/cuda-c-programming-guide/index.html#warp-shuffle-functions) 从组内编号为 `lane ^ mask` 的线程复制同一字段。第一次 x 不动，y、z、w 分别用 1、2、3。第二次对四个字段都用 1。只改变编号最低两位，交换始终在每四个相邻线程内部进行。

| 写入行号 | T0～T3 依次写的行内向量下标 | 这些数据原来由谁计算 |
| --- | --- | --- |
| [309](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L309) | 0、1、2、3 | T0 |
| [313](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L313) | 10、11、8、9 | T2 |
| [329](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L329) | 4、5、6、7 | T1 |
| [332](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L332) | 14、15、12、13 | T3 |

[合并访问](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)看同一条访存指令的地址。以这四个线程为例，直接同时写自己的 x 会访问向量 0、4、8、12，涉及四段 32 字节空间。重排后第一次写 0、1、2、3，只涉及两段。第二次的 10、11、8、9 也覆盖相邻四个向量。这个推算没有计入交换和选择字段的开销。

在行 y=2，T37 计算 V148～V151。V149 的四个值为 597～600。两次 y 字段交换使它从 T37 到 T36 再回到 T37。第三次写的全局向量下标为 2 × 480 + 144 + 4 + 1 = 1109。第二个分量 598 对应标量下标 1109 × 4 + 1 = 4437，也就是 2 × 1920 + 597。

CUDA 13.2、T400 上用临时副本记录了第 2 号行 120 个线程在三处的字段和四次写入，480 个向量位置各写一次。原核函数编译出的 PTX 中有 28 条 `shfl.sync.bfly` 和 4 条 `st.global.v4.u32`，未测量重排带来的性能差异。

### 积分图怎样跨行累加

[列扫描启动](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L448)时，1920 列分给 60 个块。一个块有 32 × 8 个线程，每个 warp 横向读连续 32 列。块号 18 负责 x=576～607，沿纵向每次处理 8 行。[循环](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L377)写死了 135 次，刚好覆盖 1080 行，未用参数 `height` 控制边界。

像素坐标用 (x, y)，线程坐标用 (tx, ty)，都从 0 开始。输入全为 1，行扫描后 x=597 这一列每行都是 598。第一次迭代中，线程 (21, 2) 从 `img[2 × 1920 + 597]` 读到 598，留下自己的 `sum`，再将 598 写入 `sums[21][2]`。[第 386 行](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L386)让全块写完再按列取数。

原来同一列的 8 个值分属 8 个 warp。[重新分配读取位置](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L404)后，`k = tx / 8 + ty * 4` 选块内列，`j = tx % 8` 选这批里的行。warp 5 的线程 (8, 5)～(15, 5) 依次取出 `sums[21][0..7]`，于是这 8 个值就可以在同一 warp 内交换。线程 (21, 2) 这时也在干活，它计算的是 `sums[10][5]`，得到 587 × 6 = 3522，和它自己留下的 598 分开保存。

| warp 5 的 lane | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 组内编号 j | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| 读入 | 598 | 598 | 598 | 598 | 598 | 598 | 598 | 598 |
| i=1 | 598 | 1196 | 1196 | 1196 | 1196 | 1196 | 1196 | 1196 |
| i=2 | 598 | 1196 | 1794 | 2392 | 2392 | 2392 | 2392 | 2392 |
| i=4 | 598 | 1196 | 1794 | 2392 | 2990 | 3588 | 4186 | 4784 |

[`__shfl_up_sync`](https://docs.nvidia.com/cuda/archive/13.0.1/cuda-c-programming-guide/index.html#warp-shuffle-functions) 的宽度为 32。这里 `lane_id = tidx % 8` 等于 j。只有 j ≥ i 才累加，越过 8 人小组边界取得的值会被丢弃。i=8 时无人累加。

[第 425 行](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L425)让所有线程写完这批的列前缀再读。线程 (21, 2) 用自己的 598 加上线程 (9, 5) 写的 `sums[21][1]`，刚好包含前三行。若再把 598 加到线程 (10, 5) 写的 `sums[21][2]`，当前行就会算两次。

| step | 写回位置 | 当前行的 sum | 本批前两行的和 | 更早各批的 stepSum | 写回值 | 下一批的 stepSum |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | (597, 2) | 598 | 1196 | 0 | 1794 | 4784 |
| 1 | (597, 10) | 598 | 1196 | 4784 | 6578 | 9568 |
| 134 | (597, 1074) | 598 | 1196 | 641056 | 642850 | 645840 |

每个线程都用本列的 `sums[tx][7]` 更新自己的 `stepSum`。[第 443 行](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L443)保护本轮最后的共享内存读取，防止快线程提前写入下一批。随后 `*p = sum` 原地写回显存。

**为什么每列留 9 个位置**　按 [32 个 Bank 的映射规则](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks)，假设首字在 Bank 0。固定 ty 时，一个 warp 写 `sums[tx][ty]` 的 Bank 编号是 `(tx * 9 + ty) % 32`。步长 8 只用到 4 个 Bank，每个 Bank 对应 8 个不同地址。步长 9 让 32 个线程分到 32 个 Bank，代价是每块多 128 字节。换成 `sums[k][j]` 要重新判断，例如 warp 0 的 lane 0 和 29 访问字下标 0 和 32，仍落在同一 Bank。

两张表的值来自 CUDA 13.2、T400 上的临时副本。记录了 135 次迭代，行扫描和列扫描各检查 2073600 项，均与推算一致。Bank 分布按地址推算，未测量性能。

### shfl_scan 的校验与分组限制

个人分支保留 NVIDIA 原算法。下列修复分别针对不同问题，阅读本地代码时仍能看到原实现。

| 位置 | 原例的行为 | 上游记录 |
| --- | --- | --- |
| [CPUverify](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L204) | 输入 [1, 1] 时，期望 [1, 2]。若回读 [2, 1]，两项差为 −1、+1，原例会判为正确。计时又反复扫描上一轮输出，默认输入在首轮计时末尾算出 2147450880 + 65536，超出 32 位有符号整数范围。 | [PR #483](https://github.com/NVIDIA/cuda-samples/pull/483) 用独立缓冲区从原输入重新计算，每轮从 0 开始，计时后逐项统计不匹配数。 |
| [行扫描的分组与共享内存](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L165) | 120 个线程的末组缺少 lane 31。只有 T31、T63、T95 写入前三个槽位，warp 0 接着读取的 `sums[3..31]` 没有初始化。原例需要前三个累计和，实测通过仍不能保证分组合法。 | [Issue #473](https://github.com/NVIDIA/cuda-samples/issues/473) · [PR #474](https://github.com/NVIDIA/cuda-samples/pull/474) |
| [图像缓冲区](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu#L418) | 一张 1920 × 1080 灰度图只需 2073600 个输入字节，32 位积分图需 8294400 字节。原例两个显存区都申请了所需容量的 4 倍。 | [Issue #273](https://github.com/NVIDIA/cuda-samples/issues/273) · [PR #455](https://github.com/NVIDIA/cuda-samples/pull/455) |

在独立的 CPU 测试中，原函数接受了交换两项的错误结果，主机端 UBSan 也报告了上述溢出。PR #483 的函数检出两项错误，默认输入与含正、负值的非均匀输入均通过参考校验。计时不含参考缓冲区分配和逐项比较。另两个 PR 由其他贡献者提出。

## 同一批字节怎样分成 64 桶和 256 桶

[修改输入字节](../cpp/2_Concepts_and_Techniques/histogram/histogram.html#bins) · [查看线程布局](../cpp/2_Concepts_and_Techniques/histogram/histogram.html#private) · [查看 warp 计数](../cpp/2_Concepts_and_Techniques/histogram/histogram.html#warp) · [逐轮归约](../cpp/2_Concepts_and_Techniques/histogram/histogram.html#merge) · [检查容量](../cpp/2_Concepts_and_Techniques/histogram/histogram.html#size)

用浏览器直接打开 histogram.html，首屏可以改 16 个输入字节，例如全部填 59 后查看两个版本的计数。其余各页按默认的 64 MiB 输入重放。真实场景可以按灰度统计暗部和高光的比例，也可以在直方图上做一次包含式前缀和，得到灰度小于等于每个阈值的像素数。

[main.cpp](../cpp/2_Concepts_and_Techniques/histogram/main.cpp#L71) 默认生成 64 MiB，即 67108864 个字节。每项为 0～255 的整数。[两种 CPU 参考实现](../cpp/2_Concepts_and_Techniques/histogram/histogram_gold.cpp#L42) 给出了分桶规则。桶号是数组下标，桶里存放落入这个范围的输入个数。两种算法都统计每个输入字节一次。

| 本机首个 uint4 的分量 | 按地址递增读出的四个字节，也是 256 桶的桶号 | 64 桶的桶号 |
| --- | --- | --- |
| x | 59、21、126、181 | 14、5、31、45 |
| y | 165、211、57、169 | 41、52、14、42 |
| z | 234、141、30、189 | 58、35、7、47 |
| w | 76、112、243、213 | 19、28、60、53 |

[64 桶的 addWord](../cpp/2_Concepts_and_Techniques/histogram/histogram64.cu#L74) 取每个字节的高 6 位，桶号等于该字节整除 4。四个字节分别右移 2、10、18、26 位，再与 0x3F 做按位与。[256 桶的 addWord](../cpp/2_Concepts_and_Techniques/histogram/histogram256.cu#L61) 保留 8 位，分别右移 0、8、16、24 位，再与 0xFF 做按位与。

[块 0 的 T0](../cpp/2_Concepts_and_Techniques/histogram/histogram64.cu#L152) 首次读入 16 个字节。它的 threadPos 为 0，所以 [addByte](../cpp/2_Concepts_and_Techniques/histogram/histogram64.cu#L65) 在桶 14 写入的字节下标为 14 × 64 + 0 = 896。59 和 57 落在同一桶，四次 addWord 后这个字节依次为 1、2、2、2。循环结束时 T0 在桶 14 共记了 7 次，块 0 合计 247 次，全部块合并后是 1047900 次。

CUDA 13.2、T400 上，原例的两种 GPU 结果均与 CPU 相符。上面的中间值来自另一个临时副本，仍使用本机的 `srand(2009)` 和默认数据量。256 桶中下标 56～59 的计数分别为 262211、261781、262327、261581，正好加成 1047900。逐组核对全部 64 组均吻合，两种直方图的计数和都是 67108864。其他平台的随机数实现可能不同。

### 直方图中的共享计数器

| 观察项 | [histogram64Kernel](../cpp/2_Concepts_and_Techniques/histogram/histogram64.cu#L85) | [histogram256Kernel](../cpp/2_Concepts_and_Techniques/histogram/histogram256.cu#L72) |
| --- | --- | --- |
| 默认网格与块 | 4370 块，每块 64 个线程 | 240 块，每块 192 个线程 |
| 每次读取与跨步 | 16 字节，步长 279680 个 uint4 | 4 字节，步长 46080 个 uint |
| 共享数组 | 每桶给 64 个线程各留 1 字节，总共 4096 字节 | 6 个 warp 各有 256 个 uint，总共 6144 字节 |
| 同一桶的更新 | 线程各自对独立的字节执行 ++ | 同一 warp 对同一桶使用 [atomicAdd](../cpp/2_Concepts_and_Techniques/histogram/histogram256.cu#L59) |
| 每块的合并 | 一线程读同一桶的 64 个字节 | 一线程按桶号跨 6 行求和，T0～T63 再各处理一桶 |

[threadPos](../cpp/2_Concepts_and_Techniques/histogram/histogram64.cu#L114) 等于 `(t % 16) * 4 + t / 16`，除法取整。块 0 的 T0、T1、T16、T37 更新桶 14 时，对应共享内存字节号 896、900、897、918。各线程只改自己的字节。初始化后第一次同步保护清零与计数的先后，第二次同步让全块完成计数后再合并。源码中用于重排的常量 16 与 T400 的硬件 Bank 数要区分。[NVIDIA 的 Bank 映射说明](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks)

[256 桶的地址](../cpp/2_Concepts_and_Techniques/histogram/histogram256.cu#L81)以 uint 为单位。T10 和 T26 都属于 warp 0，计数时若同时读到 59，就会更新同一格。原子加保证两次贡献都被计入。T37 在 warp 1 更新同样的值则写下标 315。块同步后 T59 才能安全地读取所有行的桶 59。这里的 tag 不参与计数，`TAG_MASK` 为全 1。[NVIDIA 的 atomicAdd 说明](https://docs.nvidia.com/cuda/archive/13.0.1/cuda-c-programming-guide/index.html#atomicadd)

### 局部直方图怎样合并

第一阶段每块写入显存中的一行，第二阶段每块合并一列。下表依据本机 glibc 生成的相同输入与源码下标独立重放。原例的 GPU 实测范围见上方记录。图中保留了重放用的局部计数和部分输入，未将整张输入保存进仓库。

| 阶段 | [64 桶的桶 14](../cpp/2_Concepts_and_Techniques/histogram/histogram64.cu#L198) | [256 桶的桶 59](../cpp/2_Concepts_and_Techniques/histogram/histogram256.cu#L139) |
| --- | --- | --- |
| 块 0 的 T0 贡献 | 7 | 6，计入 warp 0 的 168 |
| 块 0 的总数 | T14 合并 64 个字节得 247 | T59 合并 168、170、168、175、158、181 得 1020 |
| 第二阶段的 T0 | 读取第 0、256、…、4352 行，共 18 项，合计 4167 | 读取第 0 行的 1020。T240～T255 补零 |
| 步长 128 到 1 共 8 轮后 | 1047900 | 261581 |

**原例的输入上限**　[64 桶入口](../cpp/2_Concepts_and_Techniques/histogram/histogram64.cu#L278) 每线程最多处理 15 个 uint4，也就是 240 个字节，即使全部落在同一桶也不会超过 uchar 上限。一个块最多处理 15360 字节，预留的 32768 行最多覆盖 480 MiB。学习分支请使用默认输入或 `-sizemult=1` 到 `-sizemult=7`。参数处理允许的 8～10 超出原例容量，不能依赖发布构建中的断言保护。

[独立修复 PR #484](https://github.com/NVIDIA/cuda-samples/pull/484) 把字节数传给初始化函数，申请空间和启动网格都使用同一套行数计算。默认输入只需 4370 行，最大输入 640 MiB 需要 43691 行。两个核函数保持不变。单独用全 0、全 59、全 255 的输入检查了 8 种大小，其中包括 480 MiB 及其前后各 16 字节，逐桶结果正确。此修复没有合入个人学习分支。

## 批量点积的三层循环

把 A、B 各看成 [256 行、每行 4096 个 float](../cpp/2_Concepts_and_Techniques/scalarProd/scalarProd.cu#L76)。[CPU 参考实现](../cpp/2_Concepts_and_Techniques/scalarProd/scalarProd_cpu.cpp#L37) 对同一行的对应元素相乘再求和，每行只产生一个 `C[vec]`。行号和下标都从 0 开始。

[启动 128 个块，每块 256 个线程](../cpp/2_Concepts_and_Techniques/scalarProd/scalarProd.cu#L146)。顺着 [scalarProdGPU 的三个 for](../cpp/2_Concepts_and_Techniques/scalarProd/scalarProd_kernel.cuh#L78) 看块 1 的线程 37。下表中的数组下标都以元素为单位。

| 循环 | 分配什么 | 块 1 的 T37 |
| --- | --- | --- |
| `vec += gridDim.x` | 块负责哪几对向量 | 先处理行 1，再处理行 129，步长 128 |
| `iAccum += blockDim.x` | 线程填共享数组中的哪些位置 | 从 37 开始，每次加 256，依次填 37、293、549、805 |
| `pos += ACCUM_N` | 一个位置累加哪些乘积 | 在行 1 填位置 37 时，从 4096 + 37 开始，每次加 1024，读 4133、5157、6181、7205 |

1024 个共享位置分给 256 个线程，每人填 4 个。4096 对元素分给 1024 个位置，每个位置累加 4 个乘积。每次切换 `iAccum` 都重新执行 `float sum = 0`，所以一个线程每行先写 4 份独立的局部和。对着 [T37 的 16 个输入下标](../cpp/2_Concepts_and_Techniques/scalarProd/scalarProd_kernel.cuh#L94)看，横着走一步加 1024，换下一格时起点加 256。把视角换到同一条访存指令，T32～T63 第一次读的下标是连续的 4128～4159，有利于合并访存。

[原例使用随机数](../cpp/2_Concepts_and_Techniques/scalarProd/scalarProd.cu#L125)。另做对照，让第 v 行的 A 全为 v + 1，B 全为 1。行 1 的每个乘积都是 2，T37 先写四个 8。[块内归约](../cpp/2_Concepts_and_Techniques/scalarProd/scalarProd_kernel.cuh#L136)中，步长 512 时，位置 37 和 549 合并、293 和 805 合并，得到两个 16。步长 256 时，位置 37 和 293 合并成 32。步长降到 32 时由 T5 读取位置 37，和位置 5 合并成 256。

每轮开始的 [块同步](../cpp/2_Concepts_and_Techniques/scalarProd/scalarProd_kernel.cuh#L139)让同块线程等上一轮写完再读。[循环后的同步](../cpp/2_Concepts_and_Techniques/scalarProd/scalarProd_kernel.cuh#L147)让 T1 等 T0 读完位置 1，之后才能把下一行的局部和写到那里。位置 0 的读出和下一行的覆盖都由 T0 顺序完成。

最终 T0 写 `C[1] = 4096 × 2 = 8192`。整个块复用共享数组处理行 129，写出 `C[129] = 4096 × 130 = 532480`。每一行由一个块独立算完，无需跨块再求和。CPU 用 double 顺序累加，GPU 用 float 分组求和，两者的结果可能略有差异。[主程序用相对 L1 误差校验](../cpp/2_Concepts_and_Techniques/scalarProd/scalarProd.cu#L178)，把这 256 个结果的绝对误差相加，再除以本例中非负的 CPU 参考值总和。

## 一次启动怎样合并多个块的结果

打开[离线交互图](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.html)，从块 1 的 T37 开始。先让两个块都到达，再点击执行最后一次加法，观察同步前后哪一步改写了第 0 项。

`scalarProd` 每行各留一个输出，`reductionMultiBlockCG` 要把所有块的结果合成一个数。先看[核函数最后几行](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu#L192)。每个块的 T0 把本块的 `sdata[0]` 写到全局内存 `g_odata[blockIdx.x]`，所有线程执行 `cg::sync(grid)`，最后只有块 0 的 T0 逐项累加。

为方便核对，用临时程序直接调用[原协作启动函数](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu#L217)，传入 2 个块、每块 64 个线程，令 `g_idata[i] = i + 1`，共 256 项。下面的中间值由临时副本记录。

1. [跨步读取](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu#L179)。块 1 的 T37 全局编号为 1 × 64 + 37 = 101，步长为 2 × 64 = 128。它读下标 101 和 229，把 102 + 230 = 332 放进本块的 `sdata[37]`。块 0 也有自己的位置 37。
2. [每 32 个线程求和](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu#L128)。块 1 的 T32～T63 各贡献一个数，依次为 322、324、…、384，和为 (322 + 384) × 32 / 2 = 11296。组内每个线程都把同一结果写回自己的位置。T37 的位置从 332 变为 11296。
3. [每块取一个数代表每个组](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu#L133)。块同步后，各块的 T0 只读位置 0、32，避免把每组的和重复加 32 次。块内用 double 累加，写入 `g_odata` 时转成 float。

| 块 | 位置 0～31 的每一项 | 位置 32～63 的每一项 | 网格同步前写入 |
| --- | ---: | ---: | --- |
| 0 | 5152 | 7200 | `g_odata[0] = 12352` |
| 1 | 9248 | 11296 | `g_odata[1] = 20544` |

[网格同步](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu#L201)保证全组到达，之前的写入对同步后的组员可见。所有 128 个线程都参加，块 0 的 T0 随后能读到两个局部和。它从下标 1 开始，把 `g_odata[0]` 更新成 12352 + 20544 = 32896。最终数组是 `[32896, 20544]`，[主机只取第一个 float](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu#L362)。对照 [simpleAWBarrier](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L290)，那里的所有块还要使用最终结果，本例到这里就结束了。[NVIDIA 对组同步与归约的说明](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html)

**默认启动配置**　[原例](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu#L422)在 T400 上选了每块 1024 个线程，动态共享内存为 1024 × 8 = 8192 字节。该核函数按此配置每个 SM 最多驻留 1 块，6 个 SM 最多协作启动 6 块。总计 6144 个线程依靠跨步循环覆盖 33554432 个输入。每次求和只启动一次核函数，[循环 100 次](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu#L350)用于计时。[NVIDIA 协作启动的块数限制](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EXECUTION.html)

**命令行容易误读的地方**　[参数解析](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu#L404)读了 `--threads`，但 [getNumBlocksAndThreads](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu#L311) 没有使用传入的 `maxThreads`。指定 `--threads=64` 仍可能看到 1024 个线程。上面的 64 线程算例用独立调用指定了块大小。

**小输入的边界**　[单元素路径](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu#L315)只启动一个线程，而 [NVIDIA 的分组要求](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/device-callable-apis.html)规定父组大小必须能被组大小整除，这里每组 32 个线程。另一个问题在[输出初始化](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu#L461)，当块数大于输入长度时，这次拷贝会读出输入数组范围。每块都会写出自己的局部和，因此可以省去这次拷贝。

[独立修复 PR #486](https://github.com/NVIDIA/cuda-samples/pull/486) 让显式指定的合法线程数生效，小输入也使用完整的线程组，取消了输出初始化拷贝。修复分支上 `--n=256 --threads=64 --maxblocks=2` 可选中 2 个块、每块 64 个线程，输入仍由原例随机生成。学习分支仅添加注释，保留了原始行为。

## 最后一个取号的块怎样收尾

[上一节](#一次启动怎样合并多个块的结果)让全网格到齐，固定由全局线程 0 收尾。本例用普通启动。每块只登记一次，先登记的块可以结束，最后登记的整个块负责合并局部和。

打开同目录的[离线图解](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction.html)，选块 1 的 T37，展开五轮加法，再依次让块 1、块 0 取号。合并后交换取号次序，观察哪一项随之改变。可用下面两组实测记录核对。

[runTest](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction.cu#L506) 先调用 `reduce` 预热。默认没有传 `--multipass`，计时循环会调用 [CPU 端的 reduceSinglePass](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction.cu#L313)。当 n = 256、每块 64 个线程、共 2 块时，[启动封装](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L403) 选择 [reduceSinglePass<64, true>](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L426)，转入[同名的核函数模板](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L203)。

对照输入为 1～256，原例默认生成随机数。[reduceBlocks](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L124) 每块每轮接手连续 128 项，块 1 的 T37 从 1 × 128 + 37 = 165 起步，第二个下标是 165 + 64 = 229，得到 166 + 230 = 396。再加整个网格的步长 256 就退出。块 0 的 T37 读下标 37 和 101，得到 38 + 102 = 140。每块的 T0 [写出一个局部和](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L156)，块 0 求 1～128 得 8256，块 1 求 129～256 得 24640。

块 1 的 T37 在[组内归约](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L89)中用 396 加 T53 的 428 得 824，接着加 T45 的 856 得 1680。步长降至 4 时，T37 的组内编号为 5，已经不再相加。T33 读走这份 1680，算出 3328，下一轮得到 6688，最后由 T32 合并成 13344。块 1 的 T0 再合并两个组，得到 11296 + 13344 = 24640。

[取号代码](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L251)中，`retirementCount` 存在设备上，由所有块共用。`amLast` 在共享内存中，每块各有一份。`atomicInc(&retirementCount, gridDim.x)` 返回旧值。计数从 0 开始，一共取两次，票号依次为 0、1，计数器变为 2。传入的上限是 2，只有旧值大于等于 2 时才会自动回绕，因此收尾后由 [T0 手动清零](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L286)。

| 临时副本中延迟哪个块取号 | 块 0 的票 | 块 1 的票 | 收尾的块 | 最终输出 |
| --- | ---: | ---: | ---: | --- |
| 块 0 | 1 | 0 | 0 | [32896, 24640] |
| 块 1 | 0 | 1 | 1 | [32896, 24640] |

依据是最后一次原子操作的顺序，不能由块号或局部和写入的先后直接推断。各块 T0 写好本块的 `amLast`，经 [cg::sync(cta)](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L260) 后同块线程共同决定是否进入收尾分支。[第二次块内归约](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L263) 的输入为 8256、24640 和 62 个 0。最后一个块的 T0 把 32896 写回第 0 项，主机只[拷回一个 float](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction.cu#L327)。

[`__threadfence()`](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L245) 约束调用线程在设备范围内的内存操作顺序。这里关注同一 T0 写局部和与递增计数的先后关系。栅栏本身既不等待其他块到达，也不足以单独保证跨线程可见性。[NVIDIA 对内存栅栏和 atomicInc 的说明](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html)

## 设备级栅栏与块内同步

继续用 1～256、2 块 × 64 线程。假定块 1 的 T0 先取号，块 0 的 T0 取得最后一张票。下表列出 nvcc 13.2.51 为 `reduceSinglePass<64, true>` 生成的部分指令，目标为 T400 的 sm_75。省略了地址计算、谓词和控制流。

| 谁在做什么 | PTX | SASS 中的对应指令 |
| --- | --- | --- |
| 块 1 的 T0 [写入 24640](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L157) | `st.global.f32` | `STG.E.SYS` |
| [设备级内存栅栏](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L245) | `membar.gl` | `MEMBAR.SC.GPU` |
| 各块的 T0 [原子取号](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L251) | `atom.global.inc.u32` | `ATOMG.E.INC.STRONG.GPU` |
| 同块线程[等待本块 T0 写好 amLast](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L260) | `barrier.sync 0` | `BAR.SYNC` |
| 收尾块的 T1 [读取 g_odata[1]](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L272) | `ld.global.f32` | `LDG.E.SYS` |

每个线程都会执行这里的栅栏。对发布块 1 的结果来说，关键是同一个 T0 先写局部和，再登记完成。设备级表示约束跨块观察到的次序，其他块无须在栅栏处集合。原子计数保证每个块取到不同的旧值。块内同步再把本块的决定传给 T1 等线程。三处各有分工。

**顺序和可见性**　两个地址的写入在源程序里有先后，其他线程观察到的次序还取决于同步协议。内存栅栏本身不保证其他线程都能读到新值，也不能从接口名推断所有缓存都被写回显存。[CUDA 内存栅栏示例](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html)给全局输出 `result` 加了 `volatile`，本仓库的 [volatile float *sdata](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L69) 指的是共享内存，[全局输出 g_odata](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L203) 是普通指针。传统 `atomicInc` 是 relaxed 原子操作，单靠它与前置栅栏不能推导出完整的接收端 acquire 语义。[CUDA C++ 对 volatile 的说明](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-support.html)也明确它本身不提供线程间同步。

**临时对照版**　每个块只有 T0 在写完本块结果后，对同一个设备级 `cuda::atomic_ref<unsigned, cuda::thread_scope_device>` 执行 `fetch_add(1, cuda::memory_order_acq_rel)`，替换原来的栅栏和取号。release 发布先前写入，acquire 接收同一计数器上之前的发布。每次读改写接续前一次，最后取号的 T0 再经块同步把结果传给全块。计数器从 0 开始，每块仅登记一次，收尾后由 T0 原子写回 0。该例假设没有其他并发启动共用计数器。对应 PTX 为 `atom.add.acq_rel.gpu.u32`。[NVIDIA 的发布与接收示例](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)

**CPU 对照**　用 Clang 18.1.3 将普通数据写入、原子标志的 release 存储和 acquire 读取编译到两个目标。AArch64 的标志操作是 `STLR`、`LDAR`，x86-64 都是 `MOV`。单独编译一次顺序一致的线程栅栏，分别得到 `DMB ISH` 和 `MFENCE`。这些是编译输出，未在两种 CPU 上分别做运行时测试。[处理器指令映射](https://www.cl.cam.ac.uk/~pes20/cpp/cpp0xmappings.html)

**另两条路径**　[默认路径](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction.cu#L313)由最后取号的块收尾。[--multipass](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction.cu#L253) 在同一流里先写局部和，再按阈值决定是否继续启动核函数。默认规模第一轮得到 64 个局部和，阈值为 1 时下一轮用 1 块 × 32 线程合并。加上 [--cpufinal](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction.cu#L261) 则直接拷回第一轮局部和交给 CPU。单独使用 `--cpufinal` 不会进入这条分支。

### 访存顺序与缓存位置

在块 1 的 T0 中，先写 `g_odata[1] = 24640`，再用原子操作更新 `retirementCount`。从约束这两次访存的顺序来理解，`__threadfence()` 更接近 Arm 的 DMB。DSB 还要等指定范围内的相关操作达到规定的完成条件，后续指令才能继续执行。[Arm 对 DMB 和 DSB 的说明](https://developer.arm.com/community/arm-community-blogs/b/architectures-and-processors-blog/posts/memory-access-ordering-part-3---memory-access-ordering-in-the-arm-architecture)

T400 上每个 SM 有自己的 L1，多个 SM 共用片上 L2，显卡上的 GDDR 显存是另一层。两个变量都在全局内存地址空间。仅凭源码不能断定它们分别停在哪一级缓存，也不能把设备级栅栏理解成强制将所有数据写回 GDDR。[NVIDIA 的存储层次说明](https://docs.nvidia.com/cuda/archive/13.4.3/cuda-programming-guide/01-introduction/programming-model.html)

### 线程数和最后一轮的边界

原版[多次启动](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L313)和[单次启动](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L410)的分支最大只到 512。默认长度下传 `--threads=1024` 会跳过核函数启动，程序接着读取已初始化的输出缓冲区。即使看到了计时结果，也要检查归约结果和退出码。[NVIDIA Issue #166](https://github.com/NVIDIA/cuda-samples/issues/166)

小输入还要看[实际分到的线程数](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction.cu#L195)。课堂的 2 块 × 64 线程若改用 `--multipass`，第二次启动只剩 2 个数，主机会选 1 个线程。原版固定[每组 32 个线程](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L72)，这时无法分出一组。若输入本身只有 1 项，原版还会因 1 是 2 的幂而[跳过第二项的边界检查](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L144)。

[独立修复 PR #487](https://github.com/NVIDIA/cuda-samples/pull/487) 补齐 1024 线程的启动分支，检查命令行线程数，让组大小适配小块，并在不能成对读取时保留判界。学习分支保留原始实现。上面的 acq_rel 对照实验也没有合入这份修复。

## 排序后怎样找回原来的数据

用浏览器打开同目录的[离线交互图](../cpp/2_Concepts_and_Techniques/radixSortThrust/radixSortThrust.html)，先选输出位置 2，看看它连到上排的哪一项。再切换“相同键交换”和“模拟重复下标”，比较两次结果中两个 1 各自对应的粒子。

[radixSortThrust](../cpp/2_Concepts_and_Techniques/radixSortThrust/radixSortThrust.cu#L286) 默认用无符号整数做键，`-float` 改用浮点键。默认还给每个键配一个值，[thrust::sequence](../cpp/2_Concepts_and_Techniques/radixSortThrust/radixSortThrust.cu#L165) 把它们初始化为从 0 开始的原下标。值的含义由调用者决定。

原程序用随机数。临时副本固定 6 个输入，T400 的键值对模式得到下表。按列看，每个键和它的原下标一起移动。

| 数组或位置 | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 输入键 | 3 | 1 | 3 | 2 | 1 | 0 |
| 输入值 | 0 | 1 | 2 | 3 | 4 | 5 |
| 输出键 | 0 | 1 | 1 | 2 | 3 | 3 |
| 输出值 | 5 | 1 | 4 | 3 | 0 | 2 |

[sort_by_key](../cpp/2_Concepts_and_Techniques/radixSortThrust/radixSortThrust.cu#L226) 按键升序排列，同时重排值。键的起点和尾后位置已经确定长度，值只需给起点。输出值 `h_values[2] = 4` 表示新位置 2 的键来自原位置 4。传 `-keysonly` 则调用 [sort](../cpp/2_Concepts_and_Techniques/radixSortThrust/radixSortThrust.cu#L224)，只留下有序键。两个 1 来源不同，若要求它们保留原先的相对次序，使用 [stable_sort_by_key](https://github.com/NVIDIA/cccl/blob/v3.2.0/thrust/thrust/sort.h)。

每轮在[开始计时前](../cpp/2_Concepts_and_Techniques/radixSortThrust/radixSortThrust.cu#L180)从主机恢复输入。当前 CUDA 13.2 的 [Thrust CUDA 实现](https://github.com/NVIDIA/cccl/blob/v3.2.0/thrust/thrust/system/cuda/detail/sort.h) 对本例的数值键和默认比较方式选用 CUB 的基数排序。`-keybits` 在样例中只参与参数检查和打印，没有传到排序调用。最后的 [is_sorted](../cpp/2_Concepts_and_Techniques/radixSortThrust/radixSortThrust.cu#L263) 只检查键有序。若要校验原下标，还要确认它们构成 0 到 n−1 的排列，且每项满足 `h_keysSorted[j] == h_keys[h_values[j]]`。

在粒子系统中，[calcHashD](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L184) 写出网格编号和粒子原下标，[sortParticles](../cpp/2_Concepts_and_Techniques/particles/particleSystem_cuda.cu#L256) 按网格编号排序。代入上表，[后续重排核函数](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L269)的全局线程 2 读取 `gridParticleIndex[2] = 4`，把 `oldPos[4]` 和 `oldVel[4]` 分别写到 `sortedPos[2]` 和 `sortedVel[2]`。相同网格的粒子因此连续存放。

回到 [ParticleSystem::update](../cpp/2_Concepts_and_Techniques/particles/particleSystem.cpp#L300) 串起这三次调用。网格 1 对应新位置区间 `[1, 3)`，遍历这段就能找到 P1 和 P4。碰撞结束后，[collideD](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L430) 再沿同一张表，把新位置 2 的速度写回原数组的第 4 项。

**为什么只验有序会漏错**　把输出下标的第 2 项从 4 改成 1，数组变为 `[5, 1, 1, 3, 0, 2]`。键仍然有序，两个位置查到的原键也都是 1，但 P1 用了两次，P4 丢失。临时副本复现了原版仍打印 `Test passed`。[独立修复 PR #488](https://github.com/NVIDIA/cuda-samples/pull/488) 在计时结束后检查下标范围、重复和键值对应关系，并让校验失败反映到进程退出码。学习分支保留原始逻辑。

**基数排序怎样用到直方图和前缀和**　[四个数的算例](../cpp/2_Concepts_and_Techniques/radixSortThrust/radixSortThrust.cu#L215)每轮只看一位。输入 `[3, 1, 2, 0]` 按低位分桶，两桶计数为 `[2, 2]`，排他前缀和为 `[0, 2]`，所以两桶分别从位置 0 和 2 开始写。保持桶内次序得到 `[2, 0, 3, 1]`。第二轮按高位稳定分桶，得到 `[0, 1, 2, 3]`。这个推演只说明分桶原理，实际实现可以每轮处理多位。

## 双调排序中八项怎样合并

[当前目标](../cpp/2_Concepts_and_Techniques/sortingNetworks/CMakeLists.txt#L22)编译了双调排序，`oddEvenMergeSort.cu` 是另一个实现。[main](../cpp/2_Concepts_and_Techniques/sortingNetworks/main.cpp#L127) 固定总数 1048576，每次改变独立排序的数组长度。首轮长度为 64，总共 16384 组。[短数组分支](../cpp/2_Concepts_and_Techniques/sortingNetworks/bitonicSort.cu#L352)用 1024 个块，每块 512 个线程把 1024 个键值对装入共享内存，块内独立排 16 组。两份 uint 数组共用 8 KiB。

[离线交互图](../cpp/2_Concepts_and_Techniques/sortingNetworks/sortingNetworks.html)采用独立实验的 8 项输入，每块装满 128 组。块 0 的 T2 在[加载时](../cpp/2_Concepts_and_Techniques/sortingNetworks/bitonicSort.cu#L66)取 2 和 514。[比较时](../cpp/2_Concepts_and_Techniques/sortingNetworks/bitonicSort.cu#L98)重新计算下标，第一组用 T0～T3 各管一对。给定长度和方向，每轮配对都预先确定，数据只影响是否交换。[Comparator](../cpp/2_Concepts_and_Techniques/sortingNetworks/sortingNetworks_common.cuh#L60) 在 `dir = 0` 时把较大键放左边，在 `dir = 1` 时把较小键放左边。值始终跟着自己的键移动。

输入键为 `3 7 4 2 6 8 5 1`，值为原下标 `0 1 2 3 4 5 6 7`。每轮开始前的块同步保护前一轮写入。例如 T3 第一轮将键 1 写到位置 6，T2 第二轮要从这个位置读取。下表来自临时副本的逐轮记录。

| 轮次 | 合并长度 | 步长 | 本轮结束后的键 | 键 8 的去向 |
| ---: | ---: | ---: | --- | --- |
| 1 | 2 | 1 | `7 3 2 4 8 6 1 5` | T2 把 8 从 5 移到 4 |
| 2 | 4 | 2 | `7 4 2 3 1 5 8 6` | T2 把 8 从 4 移到 6 |
| 3 | 4 | 1 | `7 4 3 2 1 5 6 8` | T3 把 8 从 6 移到 7 |
| 4 | 8 | 4 | `7 5 6 8 1 4 3 2` | T3 把 8 从 7 移到 3 |
| 5 | 8 | 2 | `7 8 6 5 3 4 1 2` | T1 把 8 从 3 移到 1 |
| 6 | 8 | 1 | `8 7 6 5 4 3 2 1` | T0 把 8 从 1 移到 0 |

第三轮结束时左半段递减，右半段递增。这样的双调序列可以先隔半段配对，让较大的四个数全部进入左侧，再各自递归合并。[原例推荐的双调合并图解](https://hwlang.de/algorithmen/sortieren/bitonic/bitonicen.htm)给出了这个性质的证明。[最后合并](../cpp/2_Concepts_and_Techniques/sortingNetworks/bitonicSort.cu#L116)直接用 `dir`，不再切换方向。输出的原下标依次为 `5 1 4 6 2 0 3 7`。

相等键在降序比较时也可能交换，因为 `(keyA > keyB) == 0` 成立。[主机校验](../cpp/2_Concepts_and_Techniques/sortingNetworks/sortingNetworks_validate.cpp#L131)单独报告相等键是否维持原来的相对次序，因此键值匹配通过时仍可显示 `NOT stable`。

## 从全局内存合并切回共享内存

能不能让一个块在共享内存中做完剩下的比较，要看它需要的数据是否都在自己负责的那一段里。[双调排序长数组分支](../cpp/2_Concepts_and_Techniques/sortingNetworks/bitonicSort.cu#L374)把每段定为 1024 项。[交互图第 03 节](../cpp/2_Concepts_and_Techniques/sortingNetworks/sortingNetworks.html#merge)可以切换 11 个步长。

[原例](../cpp/2_Concepts_and_Techniques/sortingNetworks/main.cpp#L127)在 `arrayLength = 2048` 时一次处理 `1048576 / 2048 = 512` 个独立数组。下面是单独在 T400 上跟踪的一组，`batchSize = 1`，输入键从 1 到 2048，值从 0 到 2047，按降序排。竖线在下标 1023 和 1024 之间。

| 启动的核函数 | 块数 × 每块线程数 | 这一阶段结束后的键 |
| --- | --- | --- |
| [bitonicSortShared1](../cpp/2_Concepts_and_Techniques/sortingNetworks/bitonicSort.cu#L179) | 2 × 512 | `1024 … 1  ｜ 1025 … 2048` |
| [bitonicMergeGlobal](../cpp/2_Concepts_and_Techniques/sortingNetworks/bitonicSort.cu#L213) | 4 × 256 | `1025 … 2048 ｜ 1024 … 1` |
| [bitonicMergeShared](../cpp/2_Concepts_and_Techniques/sortingNetworks/bitonicSort.cu#L293) | 2 × 512 | `2048 … 1025 ｜ 1024 … 1` |

1. 第一阶段用 `blockIdx.x & 1` 让偶数块降序、奇数块升序。两个块都把自己的结果写回全局内存。三次启动在同一条流里依次执行，下一次启动的块从全局内存重新取数。块内的 `cg::sync(cta)` 只管当前块。
2. 第二阶段的 `stride = 1024`。块 3 的 T255 算出全局编号 `g = 3 × 256 + 255 = 1023`，`pos = 2 × 1023 - (1023 & 1023) = 1023`。下标 1023 和 2047 上的两对数据是 `(1, 0)`、`(2048, 2047)`。交换后大的一对在 1023。此时前后两段已经分到各自该有的键，前半段还要调整次序。每一对位置在这一轮只由一个线程读写，所以目标数组也可以用作这一轮的输入。
3. 第三阶段从 `stride = 512` 开始。块 0 的 T511 比较下标 511、1023，读到 1536、2048，将 2048 放在 511。下一轮 T255 要读取 511，先用块同步等上一轮写完。键 2048 从原下标开始走过 `2047 → 1023 → 511 → 255 → 127 → 63 → 31 → 15 → 7 → 3 → 1 → 0`，值始终为 2047。核函数内的循环做完了 512 到 1 的十轮，所以主机端[直接 break](../cpp/2_Concepts_and_Techniques/sortingNetworks/bitonicSort.cu#L389)，退出当前合并长度的步长循环。

### 奇偶归并为什么一直跨段

[奇偶归并](../cpp/2_Concepts_and_Techniques/sortingNetworks/oddEvenMergeSort.cu#L86)的奇偶指下标。仍以 `3 7 4 2 6 8 5 1` 为例，两个四项段都先排成降序。取临时副本中块 0 的第一组，最后三轮如下。

| 步长 | 实际比较的下标 | 结果 |
| ---: | --- | --- |
| 准备好两段 | 各自降序 | `7 4 3 2 ｜ 8 6 5 1` |
| 4 | (0,4) (1,5) (2,6) (3,7) | `8 6 5 2 ｜ 7 4 3 1` |
| 2 | (2,4) (3,5) | `8 6 7 4 ｜ 5 2 3 1` |
| 1 | (1,2) (3,4) (5,6) | `8 7 6 5 ｜ 4 3 2 1` |

步长 2 结束后，偶数下标依次是 `8 7 5 3`，奇数下标依次是 `6 4 2 1`。两组内部各自有序，交错的位置还要比较。例如 T2 在 `size = 8` 时保存 `offset = 2 & 3 = 2`。步长为 2 时 `pos = 4`，比较 (2,4)。步长为 1 时仍有 `pos = 4`，比较 (3,4)。未满足 `offset >= stride` 的线程跳过比较，仍要参与块同步。

放大到 2048 项，看看[全局编号 512](../cpp/2_Concepts_and_Techniques/sortingNetworks/oddEvenMergeSort.cu#L137)。当步长小于 1024 时，`offset = 512`，`pos = 1024`，比较 `(1024 - stride, 1024)`。哪怕步长只剩 1，仍有 (1023,1024) 跨过中线。这份[奇偶归并实现](../cpp/2_Concepts_and_Techniques/sortingNetworks/oddEvenMergeSort.cu#L217)预排一次，再分 11 次启动合并。双调排序在相同长度下总共启动 3 次。这是由循环推算的启动次数，耗时还要另测。

### 结果校验看什么

[validateSortedKeys](../cpp/2_Concepts_and_Techniques/sortingNetworks/sortingNetworks_validate.cpp#L65) 对每个数组检查键的范围、各个键出现的次数和顺序。[validateValues](../cpp/2_Concepts_and_Techniques/sortingNetworks/sortingNetworks_validate.cpp#L140) 检查 `resKey[j] == srcKey[resVal[j]]`。原下标是整批的全局下标，所以切换数组时只移动两个结果指针，源数组基址保持不变。例如本次第一项满足 `2048 == srcKey[2047]`。相等键的原下标逆序会触发 `NOT stable`，函数仍只返回 `correctFlag`。[main](../cpp/2_Concepts_and_Techniques/sortingNetworks/main.cpp#L172) 汇总键的校验与对应关系的校验。

键值对应也有局限。输入 `[5,3,5,8]`，若降序结果的键为 `[8,5,5,3]`、原下标为 `[3,0,0,1]`，两个 5 都能回查到正确的键，但下标 0 被用两次，下标 2 丢失。严格检查时要先确认下标属于当前组，再确认每个原下标恰好出现一次。

## 实际排序怎么选

先确定哪些数据应该一起排。举例用同样的 1048576 项，整体排序需要从头到尾有序。若业务规定每 32 项独立排序，则有 32768 个独立数组，每块可以装 32 组。这时要保住组的边界。

| 需求 | 可以先试的做法 | 关键原因 |
| --- | --- | --- |
| 整批整数键或浮点键，按普通升序排列并保留原下标 | [thrust::sort_by_key](../cpp/2_Concepts_and_Techniques/radixSortThrust/radixSortThrust.cu#L226) | 本例的 Thrust CUDA 后端选择 CUB 基数排序，值随键重排。 |
| 通过自定义比较器决定次序 | 传入所需的比较器 | 此版本对不符合基数排序条件的类型组合走归并排序分支。 |
| 大量独立、定长的小数组 | 评估[双调排序](../cpp/2_Concepts_and_Techniques/sortingNetworks/main.cpp#L58) | 每轮配对预先确定，多个短数组可以放在同一块的共享内存中，内部完成多轮比较后才写回。 |

[Thrust 3.2 的 CUDA 后端](https://github.com/NVIDIA/cccl/blob/v3.2.0/thrust/thrust/system/cuda/detail/sort.h#L283)在 `can_use_primitive_sort` 中检查键和比较器的类型。即使自定义比较器内部只写了 `a < b`，它的类型也可能与库识别的 `less` 不同。[调用处的注释](../cpp/2_Concepts_and_Techniques/radixSortThrust/radixSortThrust.cu#L210)解释了这种区别。接口没有承诺固定的底层算法，比较性能时应固定相同的分组要求和输入规模。

### 长度检查为何漏掉计数错误

[factorRadix2](../cpp/2_Concepts_and_Techniques/sortingNetworks/bitonicSort.cu#L321) 要把非零长度拆成 `奇数 × 2^指数`。以 2048 为例，右移 11 次得到 1，函数应返回 1 并写回 11。[原例](../cpp/2_Concepts_and_Techniques/sortingNetworks/bitonicSort.cu#L328)写成 `*log2L++`，后缀递增先结合，相当于 `*(log2L++)`，指针移动而计数仍为 0。调用者只传入一个局部整数的地址，多次递增还会使指针运算越界。

[双调入口](../cpp/2_Concepts_and_Techniques/sortingNetworks/bitonicSort.cu#L344)和[奇偶归并入口](../cpp/2_Concepts_and_Techniques/sortingNetworks/oddEvenMergeSort.cu#L201)只检查返回的余因子，所以排序测试可能全部通过。[独立修复 PR #490](https://github.com/NVIDIA/cuda-samples/pull/490) 用 `(*log2L)++` 增加所指整数。对照测试专门传入 33 个整数的缓冲区使原实现的指针移动保持在数组内，同时核对返回值和第一个整数。学习分支保留原代码。

## 流里的释放和池里的保留

[main](../cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu#L302) 先检查设备是否支持内存池。主机通过 `malloc` 申请 a、b、c，设备端通过 [cudaMallocAsync](../cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu#L102) 申请 d_a、d_b、d_c。每个数组 1048576 个 float，占 4 MiB。两次调用各建一条流，第一条销毁后再进入第二个函数。这里没有切换当前池，两个函数都使用该设备的默认池。

分配调用成功时 CPU 拿到设备地址，可以把后续使用排进同一条流。流内顺序保证实际访问发生在分配完成后。[核函数](../cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu#L65) 中块 1 的 T7 计算 `1 × 256 + 7 = 263`。临时副本读到两项约为 0.637770951 和 0.759323597，CPU 与 GPU 的 float 结果都约为 1.39709449。

输入 A、B 最后由核函数读取，输出 C 最后由设备到主机的拷贝读取。[三次释放的位置](../cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu#L128)由这些访问决定。成功提交释放后，停止用旧指针发起新访问。若其他流也在使用同一分配，须显式保证所有使用都在分配完成之后、释放执行之前。[NVIDIA 流有序内存管理接口](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html)

[第二个函数](../cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu#L189) 把默认池的 `cudaMemPoolAttrReleaseThreshold` 从 0 提高到 `ULONG_MAX`。在本次 64 位 Linux 环境中该值为 2^64−1。阈值按字节计，控制同步时是否尝试缩池。调高阈值不预分配容量，也不会延长任何旧指针的有效期。下面的数值来自临时副本，按原例同步的版本核对了每轮结束读数，另一个副本增加同步观察中间值。[离线回放](../cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.html)

| 已完成的操作 | 应用在用量 | 池持有量 |
| --- | ---: | ---: |
| 默认阈值，第一种写法释放并同步 | 0 MiB | 0 MiB |
| 高阈值，第一次申请 A、B、C 后 | 12 MiB | 32 MiB |
| 释放 A、B 后 | 4 MiB | 32 MiB |
| 拷回 C，再释放 C 并同步 | 0 MiB | 32 MiB |
| 第二轮重新申请三个数组 | 12 MiB | 32 MiB |
| 第 20 轮结束，销毁流后也相同 | 0 MiB | 32 MiB |
| 临时副本额外调用 `cudaMemPoolTrimTo(memPool, 0)` 后 | 0 MiB | 0 MiB |

`cudaMemPoolAttrUsedMemCurrent` 统计池中尚在用的分配，`cudaMemPoolAttrReservedMemCurrent` 统计池持有的底层显存。32 MiB 只代表本次观测。[NVIDIA 对释放阈值和内存池统计的说明](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html)

[事件计时区间](../cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu#L209)覆盖 20 轮分配、拷贝、加法、释放及各轮同步之间的间隔。原例只给出这一种配置的计时，不能据此计算调高阈值带来的加速比。主机缓冲区由普通 `malloc` 分配，可分页，`cudaMemcpyAsync` 可能在主机侧等待。[CUDA 拷贝同步行为](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)

### 释放阈值的宽度和计时事件的清理

[原例设置阈值](../cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu#L193)时先取 `ULONG_MAX`，再赋给 `uint64_t`。在这次使用的 x86-64 Linux 上得到 18446744073709551615。在 [Windows MSVC](https://learn.microsoft.com/en-us/cpp/cpp/data-type-ranges?view=msvc-170) 上，`unsigned long` 只有 32 位，赋值后仍为 4294967295。两者都超过这次池持有的 32 MiB，因此这个算例看不出区别。若希望保持完整的 64 位最大值，用 `UINT64_MAX` 可明确表达意图。

第二个函数[创建了 start 和 end](../cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu#L184)，计时后[只销毁了流](../cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu#L279)。流、事件和默认池的生命周期不同。计时完成后，创建事件的代码应分别调用 [cudaEventDestroy](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html) 销毁两个事件。设备默认池由 CUDA 管理，销毁流不会重置池属性。长期运行的程序若临时改变池的阈值，还应考虑该池的其他使用者。

[独立修复 PR #491](https://github.com/NVIDIA/cuda-samples/pull/491) 将阈值设为 `UINT64_MAX`，并在计时区间外释放两个事件。学习分支保留原例，只添加注释。

## 跨进程共享池和池中的分配

先回忆 [simpleIPC](#跨进程共享显存和事件) 直接导出显存句柄，以及[上一节](#流里的释放和池里的保留)在一个进程里复用默认池。这一节的父进程要让另一个进程使用指定池中的某一份分配。默认设备池不支持 IPC，因此要[显式创建可导出的池](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L470)。[NVIDIA 对共享池和共享分配的说明](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html)

[main](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L552) 在没有额外参数时调用 `parentProcess(argv[0])`。父进程[选设备](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L353)，对每张入选设备创建一个池、一条流并分配 64 MiB。T400 单卡实验的 `supportedHandleTypes = 9`，其中 `9 & 1` 为 1，选用 POSIX 文件描述符。此时 `shm->nprocesses = 1`，这个字段只计计算子进程。父进程[构造参数](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L497)，通过 [fork 和 execvp](../Common/helper_multiprocess.cpp#L149) 再次执行同一程序，新增参数 `"0"`。子进程用编号 0 查 `shm->devices[0]` 得到设备号。

`allocType = cudaMemAllocationTypePinned` 指使用期间分配的位置固定，`location.type = cudaMemLocationTypeDevice` 和 `location.id` 指定所在 GPU。[四参数 cudaMallocAsync](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L476) 在本次 CUDA 13.2 的 `include/cuda_runtime.h` 中转调 `cudaMallocFromPoolAsync`。参数依次是接收设备地址的指针、字节数、显式池和流。

| 需要共享的对象 | 父进程 | 传递方式 | 子进程 |
| --- | --- | --- | --- |
| 内存池 | [cudaMemPoolExportToShareableHandle](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L479) | [Unix 域套接字发送文件描述符](../Common/helper_multiprocess.cpp#L436) | [cudaMemPoolImportFromShareableHandle](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L179) 得到本进程的池句柄 |
| 这份 64 MiB 分配 | [cudaMemPoolExportPointer](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L488) | 主机共享内存里的 `exportPtrData[0]` | [cudaMemPoolImportPointer](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L207) 用池和导出记录得到本进程的设备指针 |

原例一次运行中，父进程的文件描述符 40 通过 [SCM_RIGHTS](https://man7.org/linux/man-pages/man7/unix.7.html) 传递，子进程用 [recvmsg](../Common/helper_multiprocess.cpp#L320) 得到 5。这两个数字是各自进程中的编号。直接写入整数 40 无法把对应的内核对象交给对方。主机 [shmStruct](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L71) 实测占 2200 字节，包含 32 条各 64 字节的导出记录、设备表和同步字段等。共享内存和套接字都没有传送整份 64 MiB 数据。

父进程在[启动屏障](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L515)等所有子进程打开套接字并映射共享内存后再发送。这个屏障只协调 CPU 进程。[CUDA 接口要求](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html)实际访问发生在导出方分配完成之后。另做的临时实验在父进程分配后把下标 263 的字节写成 42，并显式同步该流。子进程导入后读到 42，随后执行原核函数写入进程编号 0。父进程等子进程退出后，通过自己的指针读到 0。这次额外的初始化、同步和前后回读只用于演示。

### 子进程轮流写哪一块显存

[子进程](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L161)用 `shm->devices[id]` 选定自己的 GPU，随后遍历所有池。假设进程 0 使用 GPU 0，当前导入的是池 1。[查询权限](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L187)时，`pools[1]` 是要访问的池，`location.id = 0` 表示发起访问的 GPU。若没有读写权限，就向 `cudaMemPoolSetAccess` 传入一条访问描述。再用 [cudaMemPoolImportPointer](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L207) 逐个尝试导出记录，成功后保存本进程里的设备指针。此时可以关闭用于传递池的文件描述符。

[写入循环](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L247)里，`i` 已经改为轮次，从 0 开始。进程 `id` 选中 `bufferId = (i + id) % procCount`，把自己的编号写满这块 64 MiB 缓冲区。两个进程各用一张卡时，按源码推演如下。

| 轮次 | 进程 0 | 进程 1 | B0[263] | B1[263] |
| --- | --- | --- | --- | --- |
| 0 | 写 B0 | 写 B1 | 0 | 1 |
| 1 | 写 B1 | 写 B0 | 1 | 0 |

单卡 T400 实测启动 48 个块，每块 128 个线程。[simpleKernel](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L83) 中块 2 的线程 7 从 `2 × 128 + 7 = 263` 开始，每次跳过 `48 × 128 = 6144` 个字节，依次向下标 263、6407、12551 等写入 0。下标从 0 开始。

双卡时只看 B1。第 0 轮进程 1 要先写完 1，第 1 轮进程 0 才能写 0。[cudaStreamSynchronize](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L254) 让每个 CPU 调用线程等自己的 GPU 流写完。[barrierWait](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L263) 再让所有计算子进程等齐，防止快进程提前覆盖慢进程还在写的缓冲区。这里的参与数为 `procCount`，只有[启动屏障](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L154)还要加上父进程。循环旁的英文注释提到 Event，这段实现实际使用主机共享内存里的计数和标志位。

最后一轮 `i = N - 1`，进程 `w` 写的是编号 `(w + N - 1) % N` 的缓冲区。因此编号为 `id` 的缓冲区最后由进程 `(id + 1) % N` 写入。每个进程把 [ptrs[id] 拷回主机并等待完成](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L271)，按这个编号逐字节比对。子进程先[释放导入的分配并同步](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L297)，父进程[等所有子进程退出](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.cu#L532)后再释放原分配、同步并销毁池。[交互图](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.html) · [NVIDIA 导入与释放规则](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html)

## 一张卡上的线程怎样读另一张卡的显存

[memPoolP2PCopy](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/streamOrderedAllocationP2P.cu#L190) 在同一进程内管理两张 GPU，无需跨进程传递池句柄。以下假设选中 GPU 0 和 GPU 1。原例先筛选支持内存池的设备，再按计算能力分组。[同组不足两张](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/streamOrderedAllocationP2P.cu#L131)时跳过。当前只有一张 T400，下面是双卡推演。可在[两条流的交互图](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/streamOrderedAllocationP2P.html)中切换输入值和依赖条件。

| 顺序 | GPU 0 的 stream1 | GPU 1 的 stream2 |
| --- | --- | --- |
| 准备 | [分配输入、从 CPU 拷入 4 MiB、记录事件](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/streamOrderedAllocationP2P.cu#L227) | [分配 4 MiB 输出](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/streamOrderedAllocationP2P.cu#L240)，这一步不依赖输入内容 |
| 计算 | 持有输入，供 GPU 1 读取 | [等事件再启动核函数](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/streamOrderedAllocationP2P.cu#L260)，远程读输入，在本地写两倍的值 |
| 收尾 | 输入最后一次被核函数读取 | [回传结果，再排入两次释放](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/streamOrderedAllocationP2P.cu#L265)，主机同步 stream2 后校验 |

[cudaMemPoolSetAccess](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/streamOrderedAllocationP2P.cu#L251) 的 `memPool` 是 GPU 0 的默认池，`desc.location.id` 是获准访问的 GPU 1，末尾的 1 指一条访问描述。设置作用于池中已有及后续的分配。[cudaStreamWaitEvent](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/streamOrderedAllocationP2P.cu#L260) 让 stream2 在等待点之后的工作依赖 GPU 0 的事件，CPU 可以继续提交命令。[NVIDIA 内存池权限](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html) · [跨设备事件等待](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html)

注意[能力查询的方向](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/streamOrderedAllocationP2P.cu#L152)。若按编号 0、1 枚举，源码查询 GPU 0 能否访问 GPU 1，而核函数需要 GPU 1 能访问 GPU 0。按实际读写方向，应该核实 `cudaDeviceCanAccessPeer(&access, 1, 0)` 的输出。不能从单向查询推断双向能力。[API 参数顺序](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__PEER.html)

网格有 1,048,576 ÷ 256 = 4096 个块。下标从 0 开始，[块 1 的线程 7](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/streamOrderedAllocationP2P.cu#L67) 负责 `1 × 256 + 7 = 263`。两个数组各自的字节偏移为 1052。假设输入为 7，GPU 1 从 GPU 0 读到 7，乘 2 后在本地写入 14。这个 7 是教学设值。[原例初始化](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/streamOrderedAllocationP2P.cu#L210)使用整数除法，只有 `rand() == RAND_MAX` 才得到 1。单独用本机 C 库从种子 1 复现，位置 263 的随机数为 552473416，除以 2147483647 得 0，本次 1,048,576 项全是 0。这个输入很难检出读错下标的问题。

在多卡渲染或模型推理中，一张卡可直接读取另一张卡生成的数据。若同一批数据需要反复读取，可以比较多次远程读取和先复制到本地再复用的耗时。原例没有计时，无法据此判断哪种更快。

## 两个主机线程怎样共用一个上下文

[runTest](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.cpp#L375) 的 `NumThreads = 2` 指每张卡创建两个 **CPU 工作线程**。一张 T400 上还有负责初始化和收尾的主线程。[CUDAContext 结构体](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.cpp#L97) 是示例写的参数包，里面的 `CUcontext hcuContext` 才是驱动上下文句柄。以下用 C0 表示这次创建的同一个上下文。打开[上下文栈交互图](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.html)，在第 5 步切换先退出的工作线程，观察另一个线程的栈顶。

1. [主线程创建 C0](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.cpp#L151)，C0 成为该线程的当前上下文。[构建规则](../cpp/2_Concepts_and_Techniques/threadMigration/CMakeLists.txt#L60) 把核函数编译为 fatbin。[findFatbinPath](../Common/helper_cuda_drvapi.h#L400) 读文件，[cuModuleLoadData 和 cuModuleGetFunction](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.cpp#L179) 在 C0 内加载模块并取得函数句柄。
2. [主线程弹出 C0](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.cpp#L193) 后保留句柄。参数 `NULL` 表示不需要接收弹出的句柄，原来的局部变量仍保存它。[给两个线程填参数](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.cpp#L464)时只复制上下文、模块、函数等句柄，[pthread_create](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.cpp#L482) 把不同参数包的地址交给两个线程。
3. [工作线程压入同一个 C0](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.cpp#L229)，各自的上下文栈顶都指向 C0。两次 `cuMemAlloc` 各分配 32 × 4 = 128 字节。分配都属于 C0，两个线程各用各的地址，互不覆盖。栈按 CPU 线程区分，压入上下文不会排斥其他线程同时选中它。[NVIDIA 上下文管理](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html)
4. [每次启动](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.cpp#L249) 使用 1 个块、32 个 GPU 线程，`args[0]` 是保存设备地址的主机变量的地址。两次启动各有自己的 [threadIdx.x = 7](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration_kernel.cu#L37)，分别向各自数组偏移 28 字节处写入 32 − 7 = 25。原例使用默认流，两个 CPU 线程都能选中 C0 并不代表两次核函数执行重叠。
5. [同步回读](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.cpp#L295) 完成后逐项校验。主机互斥锁只保护成功计数器的更新。每个工作线程[释放数组并弹出 C0](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.cpp#L319)。主线程 [pthread_join](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.cpp#L498) 等所有工作线程退出，确认两次校验成功后再 [cuCtxDestroy](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.cpp#L347)。[NVIDIA 的拷贝同步规则](https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html)

T400 原例运行通过。为区分“收到同一个句柄”和“当前确实选中同一上下文”，另用临时副本在两个线程都分配完、均未释放时设置主机屏障并查询当前上下文。下表中的空表示查询成功并返回空句柄。原例本身没有加这个屏障。

| 观察时机 | 主线程 | 工作线程 0 | 工作线程 1 |
| --- | --- | --- | --- |
| 创建并加载模块 | C0 | 未启动 | 未启动 |
| 主线程弹出后，工作线程尚未压入 | 空 | 空 | 空 |
| 两个工作线程均已压入并分配 | 空 | C0，数组 A | C0，数组 B |
| 各自弹出后 | 空 | 空 | 空 |

例如视频服务由主线程加载核函数，再由多个工作线程共享上下文。若各阶段使用不同的流，需要为同一帧的生产和消费安排事件依赖。工作线程压入上下文只决定使用哪个执行环境，不能据此判断上一阶段已经完成。

## 用内联汇编读取线程束内的编号

[启动配置](../cpp/2_Concepts_and_Techniques/inlinePTX/inlinePTX.cu#L123) 为 4 个一维块，每块 256 个线程。长度 1000，最后 24 个线程被 [elemID < length](../cpp/2_Concepts_and_Techniques/inlinePTX/inlinePTX.cu#L57) 挡住。全局下标 `elemID` 决定写入哪个数组元素，warp 内的 `laneid` 决定写进去的值。例如块 1 的线程 7 写入 `d_ptr[263] = 7`，块 0 的线程 100 在块内第 3 号 warp（下标从 0 开始）中写入 `d_ptr[100] = 4`。

[这一行](../cpp/2_Concepts_and_Techniques/inlinePTX/inlinePTX.cu#L74) 的 `%0` 是第一个操作数占位符，`"=r"(laneid)` 把只写的 32 位整数寄存器输出关联到 C++ 变量。`%%` 转义成一个百分号，PTX 的只读特殊寄存器 `%laneid` 给出线程在 warp 中的位置。[NVIDIA 内联 PTX 语法](https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html) · [特殊寄存器说明](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#special-registers-laneid)

| 层次 | T400 对照 | 含义 |
| --- | --- | --- |
| CUDA C++ | `asm("mov.u32 %0, %%laneid;" : "=r"(laneid));` | 指定指令模板和输出变量 |
| nvcc 生成的 PTX | `mov.u32 %r6, %laneid;` | 读入虚拟寄存器 |
| sm_75 的 SASS | `S2R R5, SR_LANEID`，随后 `STG.E.SYS [R2], R5` | 将特殊寄存器的值读到通用寄存器，再写入全局内存 |

寄存器编号取决于这次编译。[CPU 对照函数](../cpp/2_Concepts_and_Techniques/inlinePTX/inlinePTX.cu#L97) 依赖每块 256 恰好是 32 的倍数。每个块从自己的第一个 warp 开始分组。对本例的一维配置，通用对照为 `(elemID % blockDim.x) % 32`。临时程序改用每块 250 个线程后，块 1 的第一个线程写 `d_ptr[250] = 0`，原 CPU 公式却得到 26。下标 263 的块内编号也从 7 变为 13。两种配置都复用了原核函数。打开[线程编号交互图](../cpp/2_Concepts_and_Techniques/inlinePTX/inlinePTX.html)，在每块 250 个线程时选 249，观察末尾 6 个空位。再切回 256，选择 999，末尾 24 个线程已经启动但跳过写入。

内联 PTX 可以读取特殊寄存器，也能调用目标架构支持的指令。约束 `h`、`r`、`l` 分别要求 16、32、64 位整数寄存器，`f` 和 `d` 对应 32、64 位浮点寄存器。[SASS 指令说明](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)

## 用设备函数指针组合图像滤波

[initializeData](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers.cpp#L339) 把 `teapot512.pgm` 上传到纹理，调用 [setupFunctionTables](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.cu#L460) 读取并排列 [GPU 里的函数指针变量](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.cu#L178)。`cudaMemcpyFromSymbol` 将存放在符号中的指针值复制到主机，`cudaMemcpyToSymbol` 将排好的表写回设备。CPU 可以保存和传递这些设备地址，实际调用发生在 GPU 上。[CUDA 符号拷贝](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html) · [设备函数](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html)

| 阶段 | 实际如何选择 | 0 | 1 |
| --- | --- | --- | --- |
| 3×3 邻域滤波 | 主机传 `blockOperation`，GPU [按编号查设备表](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.cu#L388) | [ComputeSobel](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.cu#L100) | [ComputeBox](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.cu#L136) |
| 单像素后处理 | 主机在 [sobelFilter](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.cu#L511) 查主机表，将设备函数指针传给核函数，GPU [判空后调用](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.cu#L393) | [Threshold](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.cu#L155)，严格大于 150 才输出 255 | 空指针，保留滤波结果 |

这里的 block 表示像素邻域。头文件里的[两组枚举名称](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.h#L58)和用途容易混淆，按填表和调用处判断。虽然两个表都写回了设备，这条路径直接使用传入的点操作指针。[键盘回调](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers.cpp#L251) 用 I 显示原图，T、S 选择纹理或共享内存路径，B 切换邻域运算，P 切换阈值。[显示回调](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers.cpp#L159) 把映射出的 PBO 地址传给 CUDA，解除映射后再更新 OpenGL 纹理。

坐标从 0 开始，`fScale = 1`。[SobelTex](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.cu#L374) 每块处理一行。块 66 的线程 7 先计算列 7，再计算列 391，输出下标为 66 × 512 + 391 = 34183。以下为输入图中第 65～67 行、第 390～392 列的实际灰度值。

```text
 5   5   6
55  54  55
56  55  55
```

左右加权列和均为 171，水平差为 0。上、下加权行和分别为 21 和 221，垂直差为 −200。Sobel 取两个绝对值之和，得到 200。均值滤波把九项相加得到 346，整除 9 得 38。启用阈值后两者分别变成 255 和 0。

[共享内存版](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.cu#L525) 每块 16×4 个线程，每个 `uchar4` 存四个连续灰度像素。块 (1, 16) 的线程 (1, 2) 在 `ib = 17` 时写第 66 行第 388～391 列，391 对应 [out.w](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.cu#L315)。[交互图](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers.html)可切换这四列和滤波函数。

四个相邻的 3×3 窗口总共用到 3 行、6 列。第一次从共享内存读 9 个值，接下来每右移一列，保留上个窗口的两列，只换掉最左侧三个值。共读 9 + 3 × 3 = 18 个灰度值。[传参顺序](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.cu#L302)随覆盖的变量改变，以保证传给函数的九个值始终按行从左到右排列。

### 为什么每帧都要重新取得映射指针

[注册 PBO](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers.cpp#L401) 得到可反复使用的资源句柄。`display` 先映射这个资源，再通过 [cudaGraphicsResourceGetMappedPointer](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers.cpp#L176) 的两个输出参数取得本次设备地址和可用字节数。512×512 的灰度输出需要 262144 字节。CPU 保存这个地址供核函数写入，无需把输出先拷回主机。

同一默认流里，映射保证先前提交的 GL 操作完成后 CUDA 才开始写。[解除映射](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers.cpp#L185)保证该流先前的工作完成后，GL 才从 PBO [更新显示纹理](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers.cpp#L194)。此后 CUDA 不能继续使用旧地址，下次映射得到的值可能变化。窗口关闭时先注销资源，再由 GL 删除缓冲。与之对照，[无窗口测试](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers.cpp#L469) 自己分配显存，回读后自行调用 `cudaFree`。[CUDA 图形互操作的映射与同步约定](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__INTEROP.html)

## 滑动窗口怎样复用上一个和

上一例的 [ComputeBox](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.cu#L136) 每个输出都加九个灰度值。方框滤波给窗口内每个位置相同的权重。把一个 5×5 窗口按行分成五段，每段求五个数的均值，再对这五个均值取平均。精确计算下，原来 25 个数对结果的权重都是 1/25。沿同一行或列走的时候，还能保留上一格的和，省去重复相加。实际实现如果会在中间步骤转成字节，还要考虑量化。

### 第一个窗口和移出项

[d_boxfilter_x](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L121) 的 `id` 已指向当前行首。`w = 8` 和 `r = 2` 取自源码示意图，下面的数值是另选的课堂输入。用[滑动窗口交互图](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter.html)复习时，点“看起点”，再按右箭头。下标从 0 开始。

```text
列号     0   1   2   3   4    5   6   7
输入    10  20  30  40  50  100  70  80
```

[初始化](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L130)时，左边缺的两项各取一次第 0 列，再加上第 0～2 列。`t = 10 × 2 + 10 + 20 + 30 = 80`。写入时乘 `scale = 1 / (2r + 1) = 1/5`，得到 16。留在 `t` 里供下次使用的仍然是 80。

| 中心 x | 实际取到的五个列号 | 窗口和 t 的变化 | 横向结果 |
| --- | --- | --- | --- |
| 0 | 0、0、0、1、2 | 80 | 16 |
| 1 | 0、0、1、2、3 | 80 + 40 − 10 = 110 | 22 |
| 2 | 0、1、2、3、4 | 110 + 50 − 10 = 150 | 30 |
| 3 | 1、2、3、4、5 | 150 + 100 − 10 = 240 | 48 |
| 4 | 2、3、4、5、6 | 240 + 70 − 20 = 290 | 58 |
| 5 | 3、4、5、6、7 | 290 + 80 − 30 = 340 | 68 |
| 6 | 4、5、6、7、7 | 340 + 80 − 40 = 380 | 76 |
| 7 | 5、6、7、7、7 | 380 + 80 − 50 = 410 | 82 |

[主循环](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L150)里 `x` 表示**新中心**。旧中心是 `x - 1`，旧窗口最左项的下标是 `(x - 1) - r`，因此减 `id[x - r - 1]`。新窗口最右项是 `id[x + r]`。在 [x = 1、2](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L142) 时移出的是左侧补的值，在 [x = 6、7](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L162) 时加入的是右侧补的值。首次求和的工作量随半径增长，之后每次滑动都只需一次加和一次减。

### 两个线程怎样接力计算同一个像素

临时程序直接调用 [d_boxfilter_x_global](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L219) 和 [d_boxfilter_y_global](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L226)。输入为 8×8，每一行比前一行各加 10。两个核函数在同一流依次执行，每次启动一块 8 个线程。同一轮内，第一步按行并行，第二步按列并行。一个线程在它负责的行或列内顺序滑动。

以 (x, y) = (3, 0) 为例，横向线程 0 把 48 写到 `temp[3]`。纵向线程 3 拿到 `&temp[3]`，沿列每下移一行就跨 8 个元素。[纵向起点](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L183)使用全图下标 3、3、3、11、19，对应 48、48、48、58、68。最终 `out[3] = 270 / 5 = 54`。两个核函数间靠同一流的执行顺序保护中间图。课堂用的两个全局内存核函数与茶壶演示的 [RGBA 入口](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L624) 要分开看。

### 茶壶图中的两个线程

[runSingleTest](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter.cpp#L555) 将普通显存 `d_result` 传给 [boxFilterRGBA](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L624) 的 `d_dest`。[窗口模式](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter.cpp#L211) 则传入当前映射的 PBO 地址，计算完解除映射，再更新 GL 纹理。以下跟踪单轮 1024×1024 的茶壶图，半径 14，每个方向的 29 个采样值分别求平均。两次核函数都用 16 个块，每块 64 个线程，依次提交到同一默认流，横向写完中间图后纵向才会开始读。

| 阶段 | 块号、块内线程号 | (782, 132) 对应的数据 |
| --- | --- | --- |
| 输入图 | 单个原始纹素 | RGBA 为 (135, 126, 90, 0) |
| [横向](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L334) | 块 2，线程 4，固定 y = 2 × 64 + 4 = 132 | 窗口从 767～795 滑到 768～796。写 `d_temp[135950] = 0x005D7F86`，即 (134, 127, 93, 0) |
| [纵向](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L378) | 块 12，线程 14，固定 x = 12 × 64 + 14 = 782 | 窗口滑到 118～146 行。写 `d_dest[135950] = 0x00496469`，即 (105, 100, 73, 0) |

下标从 0 开始。数组下标为 `132 × 1024 + 782 = 135950`，每个 `unsigned int` 占 4 字节，字节偏移为 543800。[纵向核函数开头](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L380)已经将两个指针都移到第 782 列，随后使用 `od[y * w]`，再加一次 x 会算重。

### 一个线程与整个线程束的访问顺序

合并访存要在同一条指令上横向比较一个 warp 内各线程访问的地址。用[交互图的 warp 访存区](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter.html#warp)切换三条指令，观察同一个位置的写入和读出。

| 线性缓冲上的指令 | 同一 warp 的位置 | 相邻线程的字节间隔 | 覆盖的 32 字节区段数 |
| --- | --- | ---: | ---: |
| [横向写中间图](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L363) | 固定列 782，行号 128～159 | 4096 | 32 |
| [纵向读中间图](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L412) | 计算 y = 118，加入第 132 行，列号 768～799 | 4 | 4 |
| [纵向写结果](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L418) | 固定行 132，列号 768～799 | 4 | 4 |

按本次地址对齐和 T400 的 32 字节区段推算。一个纵向线程在相邻两次循环之间跨 4096 字节，同一步各线程取的却是连续的 32 个像素。横向读取若按行主序直接读线性数组，会遇到与横向写入一样的大跨度。示例让纹理单元读取二维邻域，利用二维空间局部性，同时处理插值和边界。横向输出依旧是跨行写。这些区段数不能直接换算成显存访问次数或加速比。[NVIDIA 合并访存说明](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory) · [纹理缓存](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#texture-memory)

### 整数纹理坐标与颜色打包

[initTexture](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L471) 的 `normalizedCoords = false` 指坐标用纹素为单位。此时 `Wrap` 会回退到 `Clamp`。`cudaReadModeNormalizedFloat` 管像素值，把 8 位无符号通道映射到 [0,1]。`cudaFilterModeLinear` 则决定二维插值。把坐标和读回值的归一化分开理解。[纹理对象参数](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TEXTURE__OBJECT.html) · [线性采样公式](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#linear-filtering)

在 T400 上用原例的纹理对象单独采样，将返回值乘 255，便于对照 PPM 文件。坐标 (782.5, 132.5) 正好落在纹素中心，得到 RGB (135, 126, 90)。原例的整数采样点 (782, 132) 位于四个纹素中心之间，得到约 (134, 126.751, 92)。绿色分量按理想双线性插值计算为 (128 + 129 + 124 + 126) / 4 = 126.75。一次横向滤波平均的是 29 次这样的采样结果。若把采样坐标都改为加 0.5，滤波结果会随之变化。

[rgbaFloatToInt](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L297) 先把四个浮点分量各自限制在 [0,1]，乘 255 后转无符号整数，舍去小数。按高位到低位排成 `0xAABBGGRR`。例如横向中间值 (134, 127, 93, 0) 的十六进制分量依次为 86、7F、5D、00。[rgbaIntToFloat](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L311) 取回各字节并除以 255。每个方向都经过一次量化，直接对原图求 29×29 的均值不一定得到相同字节。

第 782 列、第 118～146 行的横向中间值按字节求和为 (3067, 2924, 2141)。其中第 118～122 行的 RGB 全为 0，这解释了为什么红色分量从 134 降到 105。按字节尺度换算，三个和除以 29 得到约 (105.76, 100.83, 73.83)，转整数得到 (105, 100, 73)，与回读结果一致。

### 第一轮从哪里读原图

[原例](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L649)用总轮数 `iterations > 1` 选临时纹理。[d_tempArray](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu#L457) 刚分配时没有填入原图，第一次调用时就可能读到未初始化的数据，再次调用还可能读到前一帧。正确顺序为第 0 轮取原图，后面每轮取前一轮的结果，只有下一轮还要读时才把输出复制进临时数组。此处的 `d_tempArray` 用于两轮之间传递结果，`d_temp` 则在一轮的横向与纵向之间传递结果。

独立修复见 [NVIDIA/cuda-samples PR #492](https://github.com/NVIDIA/cuda-samples/pull/492)。原例附的两张参考图仅用于单轮。验证多轮时，使用相同半径连续运行原版单轮滤波，将上次输出作为下次输入，再把最后的图与一次多轮的输出逐字节比较。

## 带权卷积为什么分两遍

[convolutionSeparable 的说明](../cpp/2_Concepts_and_Techniques/convolutionSeparable/README.md) 提到了高斯滤波。[本版主程序](../cpp/2_Concepts_and_Techniques/convolutionSeparable/main.cpp#L110) 用 `srand(200)` 后的 `rand() % 16` 先生成 17 个系数，再生成一张 3072×3072 的单通道浮点图。实际权重没有按高斯函数生成，也没有归一化。这里沿用上一课的坐标 (782, 132)，图像内容已经换了。以下数字来自这次实测，不同 C 标准库的随机数序列可能有差别。

先看 [CPU 的计算](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable_gold.cpp#L54)。对输出列 x，输入从 x−8 读到 x+8，分别乘第 16 到第 0 个系数，最后求和。权重下标是 `8 - j`，因为数学上的卷积会翻转核。用不对称的权重就能看出区别。假设半径为 1，权重数组为 [1, 2, 3]，左、中、右三个输入依次乘 3、2、1。

| 窗口中的三个输入 | 从左到右相乘再相加 | 中间的数字 20 |
| --- | --- | --- |
| 10、20、30 | 10×3 + 20×2 + 30×1 = 100 | 在中心，贡献 40 |
| 20、30、40 | 20×3 + 30×2 + 40×1 = 160 | 移到左侧，贡献 60 |

[boxFilter 的滑动和](#滑动窗口怎样复用上一个和) 能直接减去旧值、加上新值，因为留下的输入权重不变。上面连保留下来的 20 和 30 对应的权重都变了，沿用 100 − 10 + 40 只能算出 130。这里转而复用相邻窗口读取的输入数据。

[main 的两次调用](../cpp/2_Concepts_and_Techniques/convolutionSeparable/main.cpp#L148) 先沿行从 `d_Input` 写到 `d_Buffer`，再沿列从 `d_Buffer` 写到 `d_Output`。把第二遍中的每个中间值展开，偏移 (j, k) 的二维权重正好是 `K[8-j] × K[8-k]`。这种能写成两个一维核外积的二维核叫可分离卷积核。本例行列共用同一套系数。对整张图，直接做 17×17 卷积每点有 289 项，分两遍各 17 项，平均每点共 34 项。省下的运算要和中间图的额外读写一起衡量。

[常量内存](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L54) 中的 `c_Kernel` 是权重表，`convolutionRowsKernel` 是执行计算的 GPU 核函数。[setConvolutionKernel](../cpp/2_Concepts_and_Techniques/convolutionSeparable/main.cpp#L131) 用 `cudaMemcpyToSymbol` 将 CPU 的 17 个 float 共 68 字节复制到设备上的常量符号。核函数只读它，调用者无需对符号做 cudaFree。每个线程要读的图像位置不同，但一个 warp 在同一个 j 上读取同一个系数，适合[常量内存的同址访问](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#constant-memory)。

### 一个线程怎样算八个输出

[半径和长度](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable_common.h#L40) 为 8 和 17。[行卷积配置](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L73) 中 `ROWS_RESULT_STEPS = 8` 是每线程输出个数，和半径恰巧相等，改变半径不必跟着改这个数。每块 16×4 个线程覆盖 128 列、4 行，共 512 个输出。[启动参数](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L187) 为 grid (24, 768)、block (16, 4)。最后一个实参 imageW 传给 pitch，表示相邻两行间隔 3072 个 float。

[块 (6, 33) 的起点](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L98) 可以从输出范围往前推。下标均从 0 开始。

| 位置 | 图像列号 x | 共享内存第二维 | 加载循环 i |
| --- | --- | --- | --- |
| 左侧额外输入 | 752～767 | 0～15 | 0 |
| 本块输出对应的输入 | 768～895 | 16～143 | 1～8 |
| 右侧额外输入 | 896～911 | 144～159 | 9 |

半径 8 只需要多看左右各 8 点。这里按 16 个线程一整组加载，`ROWS_HALO_STEPS = 1` 代表一侧一组。每行存 160 个 float，四行共 2560 字节。[加载顺序](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L112) 是先中间、再左右。超出本块输出区但仍在图内的列照常读，例如 x=771 需要 x=763。超出整张图的列填 0，例如 x=3 需要的 −5～−1 共五项。

线程 (14, 0) 的 `baseY = 33 × 4 + 0 = 132`，`baseX = (6 × 8 − 1) × 16 + 14 = 766`。输入和输出指针都先移动到元素 132 × 3072 + 766 = 406270。加载阶段它负责第 766、782、…、894、910 列。在计算阶段只写中间八个位置。固定 i 时，相邻的 16 个线程写相邻的 16 列。固定线程时，相邻两轮的输出列号相差 16。

| 计算循环 i | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 输出列 766 + 16i | 782 | 798 | 814 | 830 | 846 | 862 | 878 | 894 |
| 共享内存中心 14 + 16i | 30 | 46 | 62 | 78 | 94 | 110 | 126 | 142 |
| 实测横向结果 | 1158 | 1031 | 1176 | 1215 | 1522 | 1273 | 939 | 1383 |

### 一个输出的十七项乘加

[外层 i](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L150) 每换一个输出就把 sum 清零。[内层 j](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L168) 让窗口内的每个输入乘自己的系数。i = 1 时，线程 (14, 0) 以共享内存下标 30 为中心，读取 `s_Data[0][30 + j]`。具体输入、参与计算的权重和乘积逐列对应。

```text
j       −8  −7  −6  −5  −4  −3  −2  −1    0   1   2   3   4   5   6   7    8
输入     6   7   2  15   2  14   8   9   13   3  14   0  10   7   8   3   12
K[8−j]   9  14   2   2  15  11  10   7   15  14   6  14   9  10   4   0   11
乘积    54  98   4  30  30 154  80  63  195  42  84   0  90  70  32   0  132
```

对共享内存列 s，加载线程的 tx = s % 16，加载循环的 i = s / 16 取整数商。窗口两端是 s = 22 和 38，它们都由线程 (6, 0) 搬入，分别在加载阶段的 i = 1、2 读取原图第 774、790 列。中心 s = 30 由线程 (14, 0) 自己搬入。[cg::sync(cta)](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L146) 让本块 64 个线程都完成加载后再消费这些数据。算下一点时只移动读取位置，整个计算阶段不再覆盖这张共享表。

左八项之和为 513，中心为 13 × 15 = 195，右八项之和为 450。[写回](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L174) 的 `d_Dst[16]` 对应原来的 `d_Buffer[406270 + 16]`，也就是 `d_Buffer[406286] = 1158`。在[交互图](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.html)里切换 j = −8 和 +8，观察同一加载线程两次搬入的值。再切到 i = 8，看看为什么需要右边额外的一组。

### 纵向卷积怎样接住横向结果

[main 的两次调用](../cpp/2_Concepts_and_Techniques/convolutionSeparable/main.cpp#L148) 都在同一 CPU 线程的默认流中启动。按[流的顺序保证](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)，行卷积写完中间图后，列卷积才开始读它。两次启动有各自的线程块与共享内存，沿用的是全局内存中的 `d_Buffer`。

[列卷积的启动参数](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L348) 为 grid (192, 48)、block (16, 8)。每个块覆盖 16 列和 8 × 8 = 64 行。第 782 列、第 132 行这次属于块 (48, 2) 的线程 (14, 4)。该块负责第 768～783 列、第 128～191 行，向上、向下各多读 8 行，覆盖第 120～199 行。

| [指针与下标](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L254) | 跟踪线程 (14, 4) |
| --- | --- |
| baseX | 48 × 16 + 14 = 782 |
| baseY | (2 × 8 − 1) × 8 + 4 = 124 |
| 指针先移动的元素数 | 124 × 3072 + 782 = 381710 |
| 输出行 baseY + 8i | 132、140、148、156、164、172、180、188 |
| i = 1 的写回 | d_Dst[8 × 3072] 对应 d_Output[381710 + 24576]，即 d_Output[406286] |

[全局内存加载](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L274) 每下移一行跨过 3072 个 float，源码传入的 pitch 以元素计。固定 i 时，tx = 0～15 的线程读取同一行连续 16 个 float。搬进共享内存时改用 `s_Data[tx][ty + 8*i]`，沿列相邻的数据在共享内存中只差一个 float。交换共享数组的下标顺序不改变原图的排列。

[计算时](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L311) i = 1，中心为 `s_Data[14][12]`。在 [纵向交互图](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.html#column) 点 j = −1。读取 `s_Data[14][11]` 的是线程 (14, 4)，加载它的是线程 (14, 3)，因为 11 = 3 + 8 × 1。它们在块内的线性编号分别为 78、62，分属 warp 2 和 warp 1。[cg::sync(cta)](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L307) 等待整个块的 128 个线程完成共享数组的填充，保证别的 warp 写入的数据已经可见。这个屏障负责块内的读写关系，跨核函数的先后由流保证。

以下是实测中间图第 782 列的部分数据。全部 17 项见交互图。

| j | 图像行 | 共享下标 | d_Buffer 下标及值 | 系数 | 乘积 |
| --- | --- | --- | --- | --- | --- |
| −8 | 124 | [14][4] | 381710 → 1160 | K[16] = 9 | 10440 |
| −1 | 131 | [14][11] | 403214 → 906 | K[9] = 7 | 6342 |
| 0 | 132 | [14][12] | 406286 → 1158 | K[8] = 15 | 17370 |
| +1 | 133 | [14][13] | 409358 → 912 | K[7] = 14 | 12768 |
| +8 | 140 | [14][20] | 430862 → 881 | K[0] = 11 | 9691 |

上面八项共 82025，中心 17370，下面八项共 71478。相加得到 [`d_Output[406286]` 的最终值](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L336) 170873。原图同一位置的 13 在第一遍参与横向卷积，第二遍的 1158 只是这 17 个中间值之一。

### 多出一格怎样改变访问的存储体

[数组声明](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu#L248) 展开得到 `float s_Data[16][81]`。每列的 80 个有效值占下标 0～79，最后的 `[80]` 留空，让相邻两列的起点相隔 81 个 float。16 列共多用 64 字节，每块 5184 字节。图像在全局内存里的 pitch 仍为 3072。

根据 [NVIDIA 的共享内存说明](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks)，在 T400 上按同一 warp 的一条 32 位共享内存读指令推算。以数组起点为 bank 0，`bank = (tx × 第二维长度 + ty + 8i + j) % 32`。同一 bank 内的不同字地址会冲突，读同一地址则可以广播。

块内线程编号为 16 × ty + tx。线程 (14, 4) 的编号是 78，位于 warp 2 的 lane 14。这个 warp 的前 16 个线程 ty = 4，后 16 个 ty = 5。固定 i = 1、j = 0，下面每一行按 tx 从 0 排到 15。

```text
第二维    lane                     bank 编号
  80     0～15     12 28 12 28 12 28 12 28 12 28 12 28 12 28 12 28
  80    16～31     13 29 13 29 13 29 13 29 13 29 13 29 13 29 13 29
  81     0～15     12 29 14 31 16  1 18  3 20  5 22  7 24  9 26 11
  81    16～31     13 30 15  0 17  2 19  4 21  6 23  8 25 10 27 12
```

- 80 对 32 取余为 16，tx 每增加 2 就回到原 bank。共用 4 个 bank，每个处理 8 个不同地址。
- 81 对 32 取余为 17，两个半行各自都分散了。合看 32 个线程时，lane 0 的偏移 12 和 lane 31 的偏移 15 × 81 + 13 = 1228 都落在 bank 12，剩下一处两路冲突。目标线程 lane 14 的偏移为 1146，独占 bank 26。
- 对照实验用 82。步长对 32 取余为 18，前 16 个线程恰好覆盖全部偶数 bank，后 16 个线程恰好覆盖全部奇数 bank。换 j 会让全部编号一起平移，这一组访问仍覆盖 32 个 bank。结论依赖于当前的 16×8 线程布局和标量访问，换布局需重新算。

#### 从源码核对到指令和计时

用 CUDA 13.2 针对 sm_75 生成 cubin 并反汇编，列核函数中有 `IMAD R0, R27, 0x51, R22`。寄存器 R27 和 R22 分别来自 tx 和 ty，0x51 就是 81。同步后 `LDS.U R18, [R0.X4+0x20]` 对应在基础下标上再加 8 个 float。这个版本的机器码里有 136 条 FFMA 和 73 条共享内存 LDS 指令。相邻两个窗口相差 8 行，17 项中有 9 项重叠，8 个窗口总计只涉及 17 + 7 × 8 = 73 个不同位置。指令数随编译器和目标架构而变。

[原例计时](../cpp/2_Concepts_and_Techniques/convolutionSeparable/main.cpp#L137) 先预热一次，再对同一输入做 16 次完整的行、列卷积。计时开始和结束时都等 GPU 完成，报告平均每轮的时间。输入上传、最后的回读和 [CPU 校验](../cpp/2_Concepts_and_Techniques/convolutionSeparable/main.cpp#L174) 在计时区间外。输出中的 Workgroup = 0 来自打印调用的常数参数。此次相对 L2 误差为 0，程序的失败条件是误差大于 1e-6。

另用临时副本只改共享数组的第二维，在 T400 上预热后用 CUDA 事件单独测列卷积。用同一份中间图，轮换三种布局的测试顺序，各测 24 组，每组连续提交 6 次，取单次平均耗时的中位数。80、81、82 依次约为 4.73、1.54、1.28 ms，每种布局的 9,437,184 项结果都与 [CPU 列卷积](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable_gold.cpp#L73) 完全一致。用到的 bank 数和冲突路数来自地址推算，耗时来自此次设备实测，两者不能直接按倍数换算。源码保留原例的 81。

## 纹理卷积的两次读取

[convolutionTexture 的主程序](../cpp/2_Concepts_and_Techniques/convolutionTexture/main.cpp#L70) 仍然先横向再纵向，各取 [17 项](../cpp/2_Concepts_and_Techniques/convolutionTexture/convolutionTexture_common.h#L39)。和[共享内存版本](#一个线程怎样算八个输出)相比，本例的每个有效线程只写一个输出，直接用 tex2D 取邻居。相邻窗口的输入可以由纹理缓存复用，核函数中省掉了手工装载 Halo 和块内屏障。权重仍在 [c_Kernel](../cpp/2_Concepts_and_Techniques/convolutionTexture/convolutionTexture.cu#L69) 中。

本例图像为 3072×1536，随机种子 2009。上一例为 3072×3072，种子 200。以下数字取自本次运行。同一个位置恰好都以 13 开始，邻居、系数和边界规则却有差别。两个示例的原始计时无法直接用来判断哪种读取方式更快。

### 同一个纹理对象为什么读到不同的值

[创建资源](../cpp/2_Concepts_and_Techniques/convolutionTexture/main.cpp#L105) 时，a_Src 是 GPU 上的二维 CUDA 数组，d_Output 是可以通过下标写入的线性显存，两者各 18 MiB。[texSrc](../cpp/2_Concepts_and_Techniques/convolutionTexture/main.cpp#L138) 保存对数组的引用和采样规则。创建对象后，main 才将原图从 CPU 复制给 a_Src。行、列两个启动封装虽然接收 a_Src，实际传给 GPU 作输入的是 texSrc。

| 主机执行到哪一步 | a_Src 中 (782,132) 的值 | d_Output[406286] |
| --- | --- | --- |
| [上传原图](../cpp/2_Concepts_and_Techniques/convolutionTexture/main.cpp#L159) 后 | 原始值 13 | 尚未写入 |
| [行卷积](../cpp/2_Concepts_and_Techniques/convolutionTexture/main.cpp#L170) 后 | 仍为 13 | 428 + 13×10 + 306 = 864 |
| [设备内复制](../cpp/2_Concepts_and_Techniques/convolutionTexture/main.cpp#L199) 后 | 中间值 864 | 仍为 864 |
| [列卷积](../cpp/2_Concepts_and_Techniques/convolutionTexture/main.cpp#L214) 后 | 仍为 864 | 69520 + 864×10 + 63694 = 141854 |

行卷积输出位于 d_Output，列卷积仍用绑定到 a_Src 的 texSrc。缺少中间的复制会让第二遍再读原图。复制完成后直接复用原句柄即可。在[交互图](../cpp/2_Concepts_and_Techniques/convolutionTexture/convolutionTexture.html)切换三个阶段，观察箭头和内容的变化。程序为了分段计时，行和列各重复 10 次，中间只复制一次。

### 坐标中心与边界

[线程布局](../cpp/2_Concepts_and_Techniques/convolutionTexture/convolutionTexture.cu#L181) 为 block (16,12)、grid (192,128)。两次启动都用块 (48,11) 的线程 (14,0) 处理 (782,132)，下标为 132×3072+782=406286。[IMAD 宏](../cpp/2_Concepts_and_Techniques/convolutionTexture/convolutionTexture.cu#L51) 在此处的小整数范围内可按 a×b+c 理解。

[采样配置](../cpp/2_Concepts_and_Techniques/convolutionTexture/main.cpp#L130) 使用非归一化坐标、线性过滤、按元素类型返回 float。按 [CUDA 线性过滤公式](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#linear-filtering)，坐标先减 0.5 再计算相邻纹素的权重。因此 [ix、iy 各加 0.5](../cpp/2_Concepts_and_Techniques/convolutionTexture/convolutionTexture.cu#L138) 后恰好在纹素中心。原图实测 (782.5,132.5) 取 13，(782,132) 取 (6+5+2+13)/4 = 6.5。沿行或列移动整数个单位仍在中心，卷积的 17 个权重由程序显式相乘。

输出越界由[线程提前返回](../cpp/2_Concepts_and_Techniques/convolutionTexture/convolutionTexture.cu#L143)处理。合法输出的邻居越界则由纹理寻址处理。根据 [cudaCreateTextureObject 说明](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TEXTURE__OBJECT.html)，非归一化坐标下 Wrap 和 Mirror 按 Clamp 处理。这里用 [CPU 实现](../cpp/2_Concepts_and_Techniques/convolutionTexture/convolutionTexture_gold.cpp#L62) 和实际采样交叉验证。

- 算第 132 行、第 3 列，最左邻居的列号为 3−8=−5。采样坐标 (−4.5,132.5) 取 4，与第 0 列相同。若回绕，会取第 3067 列的 1。
- 第 −5～−1 列均使用第 0 列的 4，贡献 4×(4+5+3+0+12)=96。图内各项共 640，合计 736，GPU 与 CPU 一致。若补零则为 640，若回绕则为 786。

### 模板参数与循环偏移

先读 [普通循环](../cpp/2_Concepts_and_Techniques/convolutionTexture/convolutionTexture.cu#L166) 的 k = −8～8，列坐标为 x+k，权重为 K[8−k]。默认 [UNROLL_INNER=1](../cpp/2_Concepts_and_Techniques/convolutionTexture/convolutionTexture.cu#L55) 选择 [convolutionRow 模板](../cpp/2_Concepts_and_Techniques/convolutionTexture/convolutionTexture.cu#L98)。令 i=8−k，得到同一组配对。i 由 16 递减到 0，采样偏移 8−i 由 −8 递增到 8，特化的 i=−1 直接返回 0。这里的 i 在编译期确定。[列模板](../cpp/2_Concepts_and_Techniques/convolutionTexture/convolutionTexture.cu#L107) 只把偏移方向从 x 换到 y。两种写法对浮点加法的分组可以不同，本次小整数输入下的结果完全一致。

维护时留意两点。CUDA 13.2 对两处 [cudaMemcpyToArray](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY__DEPRECATED.html) 给出弃用警告，二维数据可改用 cudaMemcpy2DToArray，行宽以字节传入。[原例收尾](../cpp/2_Concepts_and_Techniques/convolutionTexture/main.cpp#L256) 未显式销毁 texSrc，也未释放 h_OutputCPU。若复用代码，先等采样结束，在 cudaFreeArray 前调用 cudaDestroyTextureObject，并对 h_OutputCPU 调用 free。

## 从灰度到余弦系数

[dct8x8 交互图](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.html) 默认选中 (72,208) 开始的 8×8 图块。点击中间的系数看对应的余弦图案，再点两边的像素看这项贡献了多少灰度。先切换“不量化”和“原例量化”，再看“只留量化后的直流”。

### 五种实现共用一张输入图

[main 中的五次调用](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.cu#L636) 都从 ImgSrc 读同一张 512×512 灰度图，各写到自己的 ImgDst。Gold 1 和 Gold 2 在 CPU 上算，CUDA 1、CUDA 2、CUDA short 在 GPU 上算。每条路径都完成正变换、量化与反量化、逆变换，最后 [保存五张 BMP](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.cu#L669)。可以用这段代码理解 JPEG 中的一部分计算。示例没有把系数编码成 JPEG 文件。

先读 [WrapperGold1](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.cu#L80)。CPU 申请 ImgF1 和 ImgF2 两张浮点图，输入灰度转成 float 后减 128，把 0～255 平移到 −128～127。常数平移只改变直流系数。对照 [JPEG T.81 附录 A.3.1](https://www.w3.org/Graphics/JPEG/itu-t81.pdf#page=30)。计时循环把同一份 ImgF1 正变换到 ImgF2 共 10 次，循环结束才量化一次。逆变换写回 ImgF1，加回 128，取整、限幅后写入 ImgDst，两个临时缓冲区都由 WrapperGold1 释放。

### 从一行乘一列到一块图像

这里的 [BLOCK_SIZE = 8](../cpp/2_Concepts_and_Techniques/dct8x8/Common.h#L51) 描述图块边长，CPU 同样按这个大小分块。512 / 8 = 64，整图共 64×64 = 4096 个互不重叠的图块。坐标写作 (x,y)，下标都从 0 开始，矩阵写作 [行][列]。

[computeDCT8x8Gold1](../cpp/2_Concepts_and_Techniques/dct8x8/DCT8x8_Gold.cpp#L142) 的 i 是起始行，j 是起始列。取 i=208、j=72，图块覆盖 208～215 行、72～79 列。实测 StrideF=512，以 float 元素计。左上角在整图的下标为 208×512+72=106568，下一行的起点加 512。临时数组 tmpblock 单独存一块，下一行的起点只加 8。

记减去 128 后的图块为 A，[DCTv8matrix](../cpp/2_Concepts_and_Techniques/dct8x8/DCT8x8_Gold.cpp#L52) 为 D，[DCTv8matrixT](../cpp/2_Concepts_and_Techniques/dct8x8/DCT8x8_Gold.cpp#L72) 为 Dᵀ。两次 [mult8x8](../cpp/2_Concepts_and_Techniques/dct8x8/DCT8x8_Gold.cpp#L113) 都做一行乘一列、8 个乘积求和。

```text
tmp[v][x] = Σy D[y][v] × A[y][x]       先沿每一列上下计算，得到 8 种纵向频率
  F[v][u] = Σx tmp[v][x] × D[x][u]     再沿每一行左右计算，得到 8 种横向频率
```

D 的第 0 列全是 1/√8，第 k 列在第 n 行的值为 0.5 × cos((2n+1)kπ/16)，k=1～7。DCT 输出仍有 64 个数。每个 F[v][u] 表示整块图像与一个固定图案的匹配程度，图案在位置 (x,y) 的权重是 D[y][v] × D[x][u]。F[0][1] 对左右变化敏感，F[1][0] 对上下变化敏感。下标越大，对应方向上明暗交替得越快。

### 为什么最后一行全变成了 246

取原版程序读到的 (72,208) 图块，64 个输入的和为 16045。直流图案的每个权重都是 1/√8 × 1/√8 = 1/8，所以 F[0][0]=(16045−64×128)/8=981.625。反过来，128+981.625/8=250.703125 就是原始平均灰度。

[quantizeGoldFloat](../cpp/2_Concepts_and_Techniques/dct8x8/DCT8x8_Gold.cpp#L210) 沿整张系数图遍历。用行列下标对 8 取余，在每个图块里复用同一张 [Q_GOLD](../cpp/2_Concepts_and_Techniques/dct8x8/DCT8x8_Gold.cpp#L92) 表。例子中上下变化的系数存到整图第 209 行、第 72 列，qy=1、qx=0，查表下标为 1×8+0=8。Q_GOLD 的步长随位置变化，不能假设它随频率单调增大。

| 系数 | 量化前 F | 步长 Q | 量化值 round_f(F / Q) | 乘回 Q 后写入 ImgF2 的值 |
| --- | ---: | ---: | ---: | ---: |
| [0][0] 整体亮度 | 981.625 | 32 | 31 | 992 |
| [1][0] 上下变化 | 24.8248 | 33 | 1 | 33 |
| [0][1] 左右变化 | −9.0773 | 33 | 0 | 0 |

[round_f](../cpp/2_Concepts_and_Techniques/dct8x8/BmpUtil.cpp#L64) 先取绝对值，加 0.5 后截断，再恢复符号。除法后取整会丢掉余量，乘回 Q 只能恢复到步长的整数倍。这块最终只有 992 和 33 两项非零，其余 62 项为零，数组空间仍占 64 个 float。图中另一个强边缘块 (448,64) 有 53 项非零。

[逆变换](../cpp/2_Concepts_and_Techniques/dct8x8/DCT8x8_Gold.cpp#L179) 计算 D × F′ × Dᵀ。跟踪左下角 (72,215)，原灰度 242，块内为第 7 行、第 0 列，整图下标为 215×512+72=110152。

- 直流项贡献 992/8=124。只保留它，整块会还原成 128+124=252。
- 上下变化项贡献 33 × D[7][1] × D[0][0]，约为 −5.7215。因为 u=0，换到这一行的其他列，第二个因子 D[x][0] 始终相同。
- 加回 128 后单精度实测值为 246.278442383。[CopyFloat2Byte](../cpp/2_Concepts_and_Techniques/dct8x8/BmpUtil.cpp#L179) 取整并限幅，写入 246。第一行则约为 257.72，限幅后为 255。

```text
块内第 7 行输入    242 246 242 241 242 244 245 253
只保留量化后直流   252 252 252 252 252 252 252 252
按原例量化后还原   246 246 246 246 246 246 246 246
```

临时对照程序用同一份 CPU Gold 1 系数分别求逆。跳过量化，转回 8 位灰度后整图与 ImgSrc 逐字节一致。按原例量化，262144 个像素中有 186311 个发生变化。这是本次输入和浮点实现的实测结果。理想正交变换可逆，实际浮点运算仍有舍入误差。

### 为什么测试通过仍可能读错图像

本节的坐标都指原版 ImgSrc。随附 [teapot512.bmp](../cpp/2_Concepts_and_Techniques/dct8x8/data/teapot512.bmp) 的 [bfOffBits 字段](https://learn.microsoft.com/en-us/windows/win32/api/wingdi/ns-wingdi-bitmapfileheader) 指定像素从文件偏移 138 开始。[LoadBmpAsGray](../cpp/2_Concepts_and_Techniques/dct8x8/BmpUtil.cpp#L311) 读取两个定长结构体后从偏移 14+40=54 取像素。相差 84 字节，在这张 24 位图中对应 28 个像素，每行开头还会跨到前一段数据。

独立解码 RGB 后按源码整数公式转灰度，有 193325 个像素与原版 ImgSrc 不同。临时副本按文件头定位，262144 个灰度值全部一致。[测试条件](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.cu#L717) 比较的是 CPU 和 GPU 分别重建的图像，它们用的都是同一份 ImgSrc，因此无法检出这个共同的输入错误。已有 [NVIDIA PR #377](https://github.com/NVIDIA/cuda-samples/pull/377)，学习分支保留原版。

## 两种线程分工怎样算出同一个系数

[第二讲交互图](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.html#gpu) 可以切换 F[1][0] 与刚好跨过取整边界的 F[0][0]。上面的图显示 CPU Gold 1，下面的图分别模拟两种 GPU 正变换。按下标 [v][u] 读频率，线程坐标按 (x,y,z) 书写。所有下标从 0 开始。

| 以 512×512 输入为例 | [WrapperCUDA1](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.cu#L207) | [WrapperCUDA2](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.cu#L344) |
| --- | --- | --- |
| 正变换 grid | 64×64 | 16×32 |
| 每块线程 | 8×8，64 个 | 8×4×2，64 个 |
| 每块覆盖像素 | 8×8，1 个图块 | 32×16，8 个独立图块 |
| 每线程最终输出 | 一个系数 | 同一图块的一列 8 个系数 |
| 变换次序 | 先列后行 | 先行后列 |
| 共享数组 | 2×64 个 float，共 512 字节 | 16×33 个 float，共 2112 字节 |

### 同一个位置怎样交给不同的线程

沿用左上角为 (72,208) 的图块。F[1][0] 写入整图第 209 行、第 72 列。本机两个浮点分配的行跨度均为 2048 字节，换成 float 元素是 512。两版写入的下标都为 209×512+72=107080。这一格在输入图里装着一个像素，在系数图里描述整块的上下变化。

**CUDA 1 每个线程写一个系数。** [线程块 (9,26) 的线程 (0,1)](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel1.cuh#L94) 采样 (72.5,209.5)，得到减去 128 后的 126，放进 CurBlockLocal1[8]。第一次 cg::sync(cta) 保护整块输入。它接下来读 CurBlockLocal1[0,8,16,24,32,40,48,56]，即第 0 列的 126、126、122、122、123、122、117、114，做一次点积，把 9.528781 写入 CurBlockLocal2[8]。DCTv8matrix 的下标从 ty 起每次加 8，用列访问就能读到转置矩阵的一行。

[第二次同步](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel1.cuh#L147) 后，线程 (0,1) 沿着 CurBlockLocal2[8]～[15] 取一行，8 个数来自线程 (0,1)～(7,1)。这些数依次约为 9.5288、6.3306、10.8773、11.5106、11.8094、9.4789、7.9364、2.7432。做完第二次点积得到 24.824768，暂存 CurBlockLocal1[8]。源码还有第三次同步，随后每个线程从自己刚写的格子读回，写入 Dst。最后这一步没有前两次那种跨线程取数的依赖。

**CUDA 2 每个线程先处理一行，再处理一列。** [线程块 (2,13)](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel2.cuh#L214) 覆盖横向 64～95、纵向 208～223 的 32×16 区域。把它划成 4 列、2 行的 8×8 图块。threadIdx.y 选择图块列，threadIdx.z 选择图块行，threadIdx.x 在图块内部编号 0～7。要找的是 y=1、z=0 的 8 个线程，它们的线性编号为 8～15。

| 阶段 | 线程 (0,1,0) | 线程 (1,1,0) |
| --- | --- | --- |
| 搬一列 | 从 (72,208) 开始向下搬 8 行到共享下标 8、41、74、107、140、173、206、239 | 从 (73,208) 开始向下搬 8 行到 9、42、75、108、141、174、207、240 |
| 等输入就绪，按行计算 | 读写共享下标 8～15，处理第 0 行 | 读写 41～48，处理第 1 行，把 356.735352 写入 41 |
| 等行变换完成，按列计算 | 再次沿 8、41、74… 读写，取走另一线程写入的 356.735352，算出第 0 列全部 8 项 | 处理第 1 列全部 8 项 |
| 源码第三次同步后写回 | 将 8 项分别写到整图列 72 的第 208～215 行，其中 F[1][0] 为 24.824749 | 将 8 项写到整图第 73 列 |

两次调用同一个 [原地一维变换函数](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel2.cuh#L107)。沿行用 Step=1，沿列用 Step=33。每次先取齐 8 个输入，把首尾等对称位置的和与差保存在局部变量里，复用这些中间值算出 8 个输出，再写回原处。对称性使固定长度的变换能少做乘法。按源表达式数，一个 8 点变换直接做 8 次点积要 64 个乘积，快速版写了 28 次乘法，实际机器指令还受编译优化影响。

### 多放一列怎样改变访问位置

[共享数组行跨度](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel2.cuh#L94) 是 32+1。读显存时，同一 warp 在循环的同一轮读取一行相邻的 32 个 float。读共享内存处理各行时，看线程 (0,1,0)～(7,1,0) 各自读取第一个数的那次访问。

- 行跨度为 32 时，下标 8、40、72、104、136、168、200、232 对 32 取余均为 8。同组 8 个线程读同一 Bank 中的 8 个不同地址。
- 行跨度为 33 时，下标 8、41、74、107、140、173、206、239 分布到 Bank 8～15。同一 warp 中其余三组使用 0～7、16～23、24～31。每组都能保留连续的 8 个有效数据。填充列只改变共享内存布局。参见 [NVIDIA 共享内存填充示例](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-in-matrix-multiplication-c-aat)。

[原例 CUDA 1 计时](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.cu#L275) 每次提交后都同步，[CUDA 2](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.cu#L383) 预热一次，再连续提交 100 次后同步。临时程序改用相同 CUDA Event 计时，只测原版正向 DCT。两版各自每轮先预热 20 次，连续执行 200 次求单次平均，交替先后顺序，取 11 轮中位数。T400、CUDA 13.2、512×512 下分别为 154.43 和 30.85 微秒，约差 5 倍。另一次独立对照只改变 CUDA 2 的共享行跨度，32 和 33 分别为 57.62 和 31.73 微秒，262144 个正变换系数逐项相同。性能数字随硬件和负载变化，两次实验分开理解。

### 量化与逆变换怎样接上

两个版本都用 [CUDAkernelQuantizationFloat](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel_quantization.cuh#L63)。这一步都是 8×8 个线程，一个线程负责一个系数，F[1][0] 由块 (9,26) 中的线程 (0,1) 取 Q[8]=33，两个值量化后都写成 33。

- [CUDA 1](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.cu#L291) 中 TexSrc 绑定 Src 数组，量化改的是 Dst，需要将 Dst 复制回 Src，逆变换才能读到系数。这是 GPU 内部复制，和 convolutionTexture 的中间复制同理。收尾先销毁纹理，再释放数组和线性内存。
- [CUDA 2](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.cu#L413) 两块都是带行跨度的线性内存，正变换从 src 读、向 dst 写。量化原地更新 dst，逆变换直接从 dst 读、向 src 写。最后两处显存都释放。两条路径回读后，(72,215) 的值都约为 118.27845，加回 128 后取整得到 246。

浮点运算顺序也会影响取整。图块 (224,264) 的直流系数在两版分别得到 912 和 911.9999389648438，除以步长 32 得 28.5 和 28.49999809。roundf 在正半整数处向上取整，得到 29 和 28，乘回 32 后分别为 928 和 896。整图中两版量化后的系数有 28 项不同。

## 定点变换中的三次同步

[第三讲交互图](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.html#short) 分别点第 72、73 列。橙色标记同一线程成对搬入的两个值，绿色标记列变换，蓝色标记行变换。线程写作 (x,y,z)，图像坐标写作 (列,行)，频率系数写作 F[纵向][横向]，下标从 0 开始。

[WrapperCUDAshort](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.cu#L459) 在 CPU 上把 8 位灰度减去 128，存为有符号 short。GPU 只分配一张 SrcDst，正变换、量化、逆变换依次原地更新。每个 8×8 图块独立计算，正逆变换都先把要用的像素或系数搬进共享内存，各块写回区域互不重叠。回读后加回 128、限幅到 0～255，分别用 cudaFree 和 FreePlane 释放设备和主机缓冲区。本机的 DeviceStride 由 1024 字节换算成 512 个 short。传二维拷贝时行宽和跨度都用字节。

[正向内核](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel_short.cuh#L487) 的 grid 为 16×16，每块 8×4×4=128 个线程。一个线程块覆盖 32×32 个像素，内含 16 个独立的 8×8 图块。固定 z 的 32 个线程组成一个 warp，内部编号 t=y×8+x。列计算时 z 选纵向哪 8 行，行计算时 z 选横向哪 8 列。

### 同一格如何在两个线程束之间传递

追踪起点 (72,208) 的图块内第 1 行、第 0 列，对应整图 (72,209)。块 (2,6) 的左上角是 (64,192)，所以这格在 32×32 区域中是第 17 行、第 8 列。整图下标为 209×512+72=107080，共享下标为 17×34+8=586。两种下标都按 short 算。

| 执行阶段 | 谁访问共享下标 586 | 具体数据 |
| --- | --- | --- |
| [装入](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel_short.cuh#L511) | warp 2 的 t=4，线程 (4,0,2) | 循环 i=1 时从 (72,209)、(73,209) 一起取 126、124，写入 586 和 587。 |
| 第一次同步后 [按列计算](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel_short.cuh#L524) | warp 2 的 t=4，线程 (4,0,2) | 读取 552、586、620、654、688、722、756、790，列变换后的第 1 项为 9，写回 586。 |
| 第二次同步后 [按行计算](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel_short.cuh#L529) | warp 1 的 t=17，线程 (1,2,1) | 读取 586～593 的 9、6、11、11、12、9、8、3，行变换得到 F[1][0]=24，写回 586。 |
| 第三次同步后 [成对写回](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel_short.cuh#L538) | warp 2 的 t=4，线程 (4,0,2) | 把 586 和 587 的系数 24、3 写回 SrcDst[107080] 和 SrcDst[107081]。 |

第一次同步等输入就绪，同一对里的奇数列由另一个线程处理。第二次同步等各列中间结果就绪，第三次同步等行结果就绪，最后两次都有跨 warp 的交接。三个 cg::sync(cta) 都放在分支外，整个线程块参与。

每个 warp 的前 16 个线程成对搬运，全部 32 个线程参与运算。[列号重排](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel_short.cuh#L498) 在 t=0～31 的范围内可写成 (t%16)×2+t/16，除法取整数。前半组处理偶数列，后半组处理奇数列。局部列 8 和 9 由 t=4 一起搬入，随后由 t=4 和 t=20 分开计算。每个 warp 都负责一个 8 行高的区域，行变换时改为一个 8 列宽的区域。

[共享行跨度 34](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel_short.cuh#L79) 包含 32 个有效 short 和两个填充 short，一行 68 字节。以 32 位为单位访问时跨行要跳 17 个字，整块共享数组占 32×34×2=2176 字节。做行变换时，32 个线程访问各行相同位置的 32 位字，行跨度为 17 个字，在 32 个 Bank 上能错开。每行有效数据仍为 32 个 short。[PackedShorts](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel_short.cuh#L234) 让一行中的 8 个 short 分 4 个 32 位字读写，运算前拆成独立的整数。

### 定点缩放和量化分开看

数据存成 16 位有符号整数，中间加减乘主要用 int。用固定缩放倍数把小数系数表示为整数。以第 72 列首项为例，[8 个输入之和为 972](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel_short.cuh#L205)。常量 0x5A82=23170，结合 [unfixh](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel_short.cuh#L126) 的右移 16 位，等效比例约为 0.35355。先算 972×23170=22521240，加上半个单位 32768 后右移 16 位，得到 344。unfixo 在另一组中间计算中右移 13 位。正向列变换已把中间值取整，最终系数会和直接把浮点结果取整有所不同。

[整数步长量化](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel_quantization.cuh#L101) 单独启动 8×8 线程块。对幅值先加步长的一半，再做整数除法，负数恢复符号。F[1][0]=24，Q[8]=33，(24+16)/33 得 1，写回 33。CUDA 1、CUDA 2 均为约 24.8248，量化后也得到 33。[逆变换](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel_short.cuh#L563) 同样先列后行。整块还原后 (72,215) 为 118，加 128 得 246。取整边界图块 (224,264) 的直流系数在 short 版为 912，量化后为 928，和 CUDA 1 相同。

### 怎样读最后的测试结果

[CalculateMSE](../cpp/2_Concepts_and_Techniques/dct8x8/BmpUtil.cpp#L462) 逐像素求差、平方、取平均。[CalculatePSNR](../cpp/2_Concepts_and_Techniques/dct8x8/BmpUtil.cpp#L494) 用 8 位灰度的峰值 255 和均方误差换算成分贝，均方误差越小，PSNR 越高。每项对比的是最终 8 位图像。[交互图](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.html#psnr) 可切换对照组。

| 两张图 | 均方误差 | PSNR | 参与最终判定 |
| --- | ---: | ---: | --- |
| 原始输入与 CUDA short | 36.550358 | 32.501888 dB | 否 |
| Gold 1 与 CUDA 1 | 0.033768 | 62.845787 dB | 是 |
| Gold 2 与 CUDA 2 | 0.013027 | 66.982300 dB | 是 |
| Gold 2 与 CUDA short | 5.214752 | 40.958466 dB | 是 |

[最终条件](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.cu#L717) 要求三组 CPU 和 GPU 重建图的 PSNR 都严格大于 40 dB。这个阈值对应均方根误差小于 2.55 个灰度级。本次 Gold 2 和 short 的均方根误差约 2.28，262144 个像素里仍有 142441 个不同，最大相差 24。这个检查允许局部差异，也不检查读取原始图像的方式是否正确。

原版 CalculateMSE 的 32 位无符号累加器在两张 512×512 的纯色图逐像素相差 128 时恰好回绕为零，导致误报无穷大的 PSNR。独立分支将累加器拓宽到 64 位后为 5.9866 dB，详情见 [NVIDIA PR #493](https://github.com/NVIDIA/cuda-samples/pull/493)。上表的平方误差和都在 32 位范围内，学习分支保留原版便于复核。

## 二分时一个线程负责什么

[eigenvalues 交互图](../cpp/2_Concepts_and_Techniques/eigenvalues/eigenvalues.html) · [小矩阵启动](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_small.cu#L85) · [核函数](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_small.cuh#L59) · [原理说明](../cpp/2_Concepts_and_Techniques/eigenvalues/doc/eigenvalues.pdf)

`eigenvalues` 第 1/2 讲。一个正在做二分的线程负责数轴上的一个区间。给它中点 `x`，它顺序读完整个三对角矩阵，算出小于 `x` 的特征值个数。不同区间的线程能同时做这件事。可以略读数学证明，精读第 2、3 轮产生新区间时的下标和同步。

### 从两条数组还原输入

[runTest](../cpp/2_Concepts_and_Techniques/eigenvalues/main.cu#L292) 默认读取 2048 阶矩阵，精度参数为 0.00001，计时重复 100 次。加 `-matrix-size=4 -iters-timing=1` 后，在 [initInputData](../cpp/2_Concepts_and_Techniques/eigenvalues/main.cu#L98) 用固定种子生成四阶数据，完整求解一次。下面的数值来自本机这次运行，别的 C 库可能生成不同的随机数。下标从 0 开始。

```text
a = [−0.861845,  0.774545, −0.198331,  0.341155]
b = [ 0,         0.699640, −0.795752, −0.774965]

     列 0        列 1        列 2        列 3
行 0 −0.861845    0.699640    0           0
行 1  0.699640    0.774545   −0.795752    0
行 2  0          −0.795752   −0.198331   −0.774965
行 3  0           0          −0.774965    0.341155
```

对称三对角矩阵只要保存主对角线 `a[i]` 和紧邻的一条斜线。比如 `b[2]` 同时表示位置 (2,1) 和 (1,2)。[设备指针](../cpp/2_Concepts_and_Techniques/eigenvalues/main.cu#L145) 从 `g_b_raw + 1` 开始。核函数加载 `g_s + threadIdx.x - 1` 时，线程 0 读的是整块分配的第 0 项，也就是补好的 0。这样消元循环的第一行也能沿用同一句计算。

CPU 调用 [computeGerschgorin](../cpp/2_Concepts_and_Techniques/eigenvalues/gerschgorin.cpp#L51)，每行以主对角线元素为中心，把这一行左右两个邻居的绝对值相加作为半径。第 2 行给出最低的下界，约为 −0.198331 − 0.795752 − 0.774965 = −1.769048。第 1 行给出最高的上界，约为 0.774545 + 0.699640 + 0.795752 = 2.269937。再向外留出浮点误差余量，得到覆盖四个特征值的范围 [−1.769053, 2.269942]。

### 线程怎样知道左边有几个值

[分支条件](../cpp/2_Concepts_and_Techniques/eigenvalues/main.cu#L327) 和 [config.h](../cpp/2_Concepts_and_Techniques/eigenvalues/config.h#L40) 规定阶数不超过 512 时只启动一个含 512 个线程的块。[线程 0 初始化](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_small.cuh#L133)第一个区间，左、右端点对应的计数分别为 0、4，`num_threads_active = 1`。第一轮只有线程 0 负责二分，线程 0～3 仍一起搬四对输入，全部 512 个线程都要参加块内同步。

第一轮的中点约为 0.250445。矩阵减去 `xI` 后，所有特征值都平移了 −x。小于 x 的那些值恰好变成负值。对本例的移位矩阵做对称消元，数出负主元的个数，就得到小于 x 的特征值个数 `C(x)`。主元本身是消元过程的中间量。[实际循环](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_util.cu#L202)每行都依赖前一行算出的 `delta`。

```cpp
float delta = 1.0f;
unsigned int count = 0;
for (unsigned int k = 0; k < n; ++k) {
    delta = s_d[k] - x - (s_s[k] * s_s[k]) / delta;
    count += (delta < 0) ? 1 : 0;
}
```

| 线程 0 顺序读的行 | s_d[k] | s_s[k] | 新 delta 约为 | 负数累计 |
| --- | ---: | ---: | ---: | ---: |
| 0 | −0.861845 | 0 | −1.112289 | 1 |
| 1 | 0.774545 | 0.699640 | 0.964180 | 1 |
| 2 | −0.198331 | −0.795752 | −1.105521 | 2 |
| 3 | 0.341155 | −0.774965 | 0.633957 | 2 |

表中的主元用本次输入和中点重算，GPU 实际返回 `mid_count = 2`。按左闭右开理解两个子区间，左边有 `C(M) − C(L)` 个，右边有 `C(R) − C(M)` 个。这里是 2 − 0 和 4 − 2。计数是相对整条数轴的累计数，只有相减后才是某个区间内的数量。

[两个共享数组](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_small.cuh#L78)在一轮中换了两次用途。所有负责区间的线程先把自己的边界读到局部变量，再允许线程 0～3 用这两张表[暂存矩阵](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_util.cu#L188)。搬完一起同步，负责计数的线程才能读全四行。返回后还有一次[块内同步](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_small.cuh#L189)，确保最后一个读矩阵的线程也已读完，才能把下一轮边界写回同一片共享内存。

### 新区间为什么交给线程三

| 轮次 | 线程 | 中点 M 约为 | C(L), C(M), C(R) | 左、右各几个 | 写到哪里 |
| --- | ---: | ---: | --- | --- | --- |
| 1 | 0 | 0.250445 | 0, 2, 4 | 2, 2 | 左留槽 0，右追加到槽 1 |
| 2 | 0 | −0.759304 | 0, 2, 2 | 2, 0 | 仅留左半段，写槽 0 |
| 2 | 1 | 1.260193 | 2, 3, 4 | 1, 1 | 左留槽 1，右追加到槽 2 |
| 3 | 0 | −1.264179 | 0, 1, 2 | 1, 1 | 左留槽 0，右追加到槽 3 |
| 3 | 1 | 0.755319 | 2, 3, 3 | 1, 0 | 仅留左半段，写槽 1 |
| 3 | 2 | 1.765068 | 3, 4, 4 | 1, 0 | 仅留左半段，写槽 2 |

[storeNonEmptyIntervals](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_util.cu#L338) 先把第一个非空子区间写回原槽。如果还有第二个，就标记 1。第 3 轮的标记为 `[1,0,0]`。[偏移一格存标记](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_small.cuh#L106)，再做[前缀和](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_util.cu#L381)，从原数组起点读到的前三项 `[0,1,1]` 分别表示各线程前面已有几个新增任务。只有线程 0 [执行追加](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_util.cu#L457)，下标为 3 + 0 = 3。第 4 轮开始，线程 3 才接手 [−1.264179, −0.759304)。它在最初启动时就存在。

每个区间只剩一个值后，还得继续二分才能确定小数位。[终止条件](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_util.cu#L134)比较区间宽度与容差。足够窄时把两端合并到同一个近似值，保留原来的名次。本例第 19 轮结束已有三个槽收敛。第 20 轮只有线程 1 需要再次计数，下一次循环检查时整个块退出。若端点已经合并但计数差仍大于 1，示例会[拆分名次](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_util.cu#L521)，本例没有走到该分支。

[GPU 写回](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_small.cuh#L294)的槽顺序和 [CPU 放入结果数组](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_small.cu#L195)的顺序不同。

| 槽 i | GPU 的 left[i] | left_count[i] | CPU 写入 |
| ---: | ---: | ---: | --- |
| 0 | −1.28119993 | 0 | eigenvalues[0] |
| 1 | 0.62246549 | 2 | eigenvalues[2] |
| 2 | 1.51060057 | 3 | eigenvalues[3] |
| 3 | −0.79633236 | 1 | eigenvalues[1] |

本机在临时目录使用 CUDA 13.2 和 T400 单独构建。配置好 CMake 和 nvcc 后，可从仓库根目录运行下面的命令。[独立构建需指定目标架构](../cmake/DetectCudaArch.cmake#L1)，这里的 75 对应 T400，换卡时按目标设备调整。命令会把输出留在构建目录。

```bash
cmake -S cpp/2_Concepts_and_Techniques/eigenvalues -B build/eigenvalues -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/eigenvalues --parallel
(cd build/eigenvalues && ./eigenvalues -matrix-size=4 -iters-timing=1 && cat eigenvalues.dat)
(cd build/eigenvalues && ./eigenvalues -iters-timing=1)
```

四阶输入会打印 [skipping self-check](../cpp/2_Concepts_and_Techniques/eigenvalues/main.cu#L345)，`Test Succeeded!` 只说明走完了这条路径。临时副本记录了 20 轮的 71 次有效计数，生成的 `eigenvalues.dat` 与原程序逐字节一致。保留输入和结果的单精度有效数字后，用双精度 LAPACK DSTERF 独立核对，最大绝对误差约 3.70 × 10⁻⁶。第二条运行命令保留默认 2048 阶输入，实际通过了[参考文件的相对 L2 误差检查](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_large.cu#L371)。

## 大矩阵怎样把区间分给多个块

[eigenvalues 第 2/2 讲交互图](../cpp/2_Concepts_and_Techniques/eigenvalues/eigenvalues.html#large) · [主机调度](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_large.cu#L150) · [复现命令](#新区间为什么交给线程三)

默认矩阵是 2048 阶。本次只传 `-iters-timing=1`，保留随示例提供的输入，完整求解一次。显式传入 `-matrix-size=2048` 会让 [getMatrixSize](../cpp/2_Concepts_and_Techniques/eigenvalues/main.cu#L172) 切到随机输入，分组和数值都会变化。下文下标从 0 开始，名次从 1 开始。

| 本次实际执行顺序 | 启动规模 | 工作与结果 |
| --- | --- | --- |
| [bisectKernelLarge](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_large.cu#L182) | 1 块 × 256 线程 | 先粗分 9 轮，再把 354 个非空区间分成两张表 |
| [bisectKernelLarge_OneIntervals](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_large.cu#L228) | 1 块 × 256 线程 | 32 个区间各含一个值，原位缩小，得到 32 个结果 |
| [bisectKernelLarge_MultIntervals](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_large.cu#L261) | 11 块 × 256 线程 | 322 个区间各含多个值，分组后在各块内继续拆分，共得到 2016 个结果 |

这是两步计算、三次启动。后两个核函数都读第一个核函数写入显存的任务表。代码每次启动后都调用 `cudaDeviceSynchronize()`，主机线程在此等设备完成先前工作，再停止相应的计时器。两条后续路径按顺序运行。CPU 从设备[取回单值区间数](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_large.cu#L211)和[多值组数](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_large.cu#L251)决定两个网格的大小，区间本身仍在显存，前后两次启动不能直接共享上一块的共享内存。

### 每次计数怎样读完两千多行

[computeNumSmallerEigenvalsLarge](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_util.cu#L256) 把 2048 行分为 8 批。所有线程协作搬数据，每个负责计数的线程用自己的中点顺序扫过整批。第一轮线程 0 取 `x ≈ 0.01449645`，其余线程也在搬数据。线程 7 先把第 7 行的一对数写到共享下标 7，第二批把第 263 行的一对数写到同一位置。

| 全局行号 | 线程 0 的累计负主元数 | 本批末尾的 delta 约为 |
| --- | ---: | ---: |
| 0～255 | 134 | 0.404006 |
| 256～511 | 262 | −0.941680 |
| 512～767 | 388 | −2.347012 |
| 768～1023 | 523 | −0.690802 |
| 1024～1279 | 651 | 0.162842 |
| 1280～1535 | 790 | −10.569410 |
| 1536～1791 | 920 | −1.354001 |
| 1792～2047 | 1049 | −3.377062 |

`delta` 和 `count` 初始化在外层循环之前，后续各批接着上一批算。循环开头的块同步保护上一批的读取，防止快线程提前覆盖共享数组。搬完后的块同步确保所有新数据可读。第一轮中点左侧有 1049 个特征值，右侧有 2048 − 1049 = 999 个。

[粗分的退出判断](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_large.cuh#L381)使用 `ceilPow2(num_threads_active)`。本次区间数从 1 依次变为 2、4、6、12、24、47、92、182、354。182 向上取到 2 的幂是 256，还能再分一轮。354 向上取到 512，超过块大小，转到分类。此时有 354 个区间，块内仍是 256 个线程。[第二个下标](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_large.cuh#L409)取 `tid + 256`，线程 0～97 分别兼顾槽 256～353。

### 单值区间只需比较一次计数

[按两端计数差分类](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_large.cuh#L450)后，用前缀和把单值区间和多值区间分别紧凑存储。原槽 6 是第一个只含一个值的区间，成为单值表的第 0 项。左右端点约为 −1.803508、−1.792145，计数是 36、37。右端点计数 37 标识第 37 小的值，保存在 [g_pos_one](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_large.cuh#L634)。

[单值核函数](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_large_onei.cuh#L137)里，线程 0 第一次取中点 −1.797827，得到 `mid_count = 37`。右半段含 37 − 37 = 0 个值，故执行 `right = mid`。若计数为 36，就执行 `left = mid`。每轮恰好保留一个子区间，无须为新任务做 scan。11 轮后，线程 0 把 −1.80186284 [写回原位置](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_large_onei.cuh#L180)。线程 32～255 没有负责的区间，仍参与搬运和块同步。

### 从输入下标到临时下标再到名次

[分组时](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_large.cuh#L933)按每个区间包含的特征值个数合并相邻子树。若合并后会超过 256，就把两个子树分开。一个最终值占用一个槽，需要给分裂出的任务留位置。每块最多 256 个结果，不要求恰好填满。默认数据得到 11 组，这个数字由第一阶段计算得出。

[多值核函数加载](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_large_multi.cuh#L127)用两张前缀表。第一张按输入区间个数累计，第二张按输出特征值个数累计。读下标和输出下标均采用左闭右开的范围。

| 块 | blocks_mult 给出的输入 | 初始区间数量 | blocks_mult_sum 对应的输出 | 结果数量 |
| --- | --- | ---: | --- | ---: |
| 0 | [0, 27) | 27 | [0, 164) | 164 |
| 1 | [27, 54) | 27 | [164, 360) | 196 |
| 2 | [54, 85) | 31 | [360, 535) | 175 |
| … | … | … | … | … |
| 10 | [292, 322) | 30 | [1837, 2016) | 179 |

跟踪块 1 的线程 0。分类前的槽 32 前面有 5 个单值区间，因此它对应多值表的下标 32 − 5 = 27。块内线程 0 将它读进共享槽 0。这个区间为 [−0.985406, −0.974043)，两端计数 416 和 423，内含第 417～423 小的 7 个值。

第一次取中点 −0.979725，计数 418。左半段有 2 个，右半段有 5 个。左半段保留在槽 0，右半段按[前缀和分配](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_large_multi.cuh#L240)写到共享槽 27，下一轮交给本块线程 27。这里全局输入下标 27 和共享槽 27 恰好相同，前者由上一块有 27 个输入决定，后者由本块起初有 27 个输入、线程 0 前面零个新增任务决定。

最终 [GPU 的临时输出下标](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_kernel_large_multi.cuh#L285)为 `164 + tid`。[CPU 按名次还原](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_large.cu#L348)，下面列出这个原始区间里的前三个结果。

| 名次 | 最后负责的线程 | GPU 临时下标 | CPU 数组下标 | 近似值 |
| ---: | ---: | ---: | ---: | ---: |
| 417 | 0 | 164 | 416 | −0.98414934 |
| 418 | 86 | 250 | 417 | −0.98366117 |
| 419 | 27 | 191 | 418 | −0.97933364 |

小矩阵记录 `left_count`，直接用作从 0 开始的下标。大矩阵两条路径都保存单个结果的右端计数，名次从 1 开始，所以 CPU 要减去 1。两种方式在每个槽只对应一个值时等价。

本次原例通过 [reference.dat 检查](../cpp/2_Concepts_and_Techniques/eigenvalues/bisect_large.cu#L387)。临时副本仅回读各阶段数组，另一次加入设备端记录，所有回读数组逐字节一致。验证了 354 个初始分组区间和全部 2048 个结果的名次，对参考文件重算[相对 L2 误差](../Common/helper_image.h#L812)约为 2.50 × 10⁻⁶，低于示例阈值 1.50 × 10⁻⁵。用相同输入的双精度 LAPACK DSTERF 独立对照，最大绝对误差约 5.61 × 10⁻⁶。以上数字来自这次默认输入，交互图展示每块首个多值区间的全部去向。

### 输出文件名由谁管理

[main.cu](../cpp/2_Concepts_and_Techniques/eigenvalues/main.cu#L256) 默认使用字符串常量 `eigenvalues.dat`。如果传了 `-filename-result=four.dat`，[getCmdLineArgumentString](../Common/helper_string.h#L262) 把指针指向命令行原字符串中的 `four.dat`，它的有效期覆盖整个求解过程。接收指针不意味着接管这段存储的释放责任。

学习分支保留了上游原版。这里复制字符串时少留了结尾空字符的位置，随后还会对借用的指针调用 `free`。本机原版在正常指定文件名时异常退出，复习时省略这一选项即可。独立的 [NVIDIA PR #494](https://github.com/NVIDIA/cuda-samples/pull/494) 直接借用只读文件名。小矩阵、大矩阵的输出函数都只在返回前用它打开文件，无须额外复制或释放。

## 一个像素怎样给邻居打分

[imageDenoising 第 1/2 讲交互图](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising.html) · [选择算法](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoisingGL.cpp#L145) · [KNN](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_knn_kernel.cuh#L33) · [NLM](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm_kernel.cuh#L34)

前面学过均值滤波和固定卷积核。在这个例子里，每个输出像素会根据输入图像重新计算一套权重。两种算法都有一个 7×7 的搜索窗口，含中心在内共 49 个候选。KNN 比较两点的 RGB，NLM（非局部均值）比较以这两点为中心的两个 7×7 图块。此处 KNN 按连续权重混色，没有排序选前 K 项。

### 跟踪肖像图里的一个线程

从 [main](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoisingGL.cpp#L542) 传 `-file` 进入 [runAutoTest](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoisingGL.cpp#L471)。输入固定为 `data/portrait_noise.bmp`，`-file` 设置输出名。`-kernel=0` 直通，1 是 KNN，2 是 NLM，3 是快速 NLM2。无窗口路径拷回并保存结果，源码这里没有自动对比参考文件。

[读 BMP](../cpp/2_Concepts_and_Techniques/imageDenoising/bmploader.cpp#L125) 时按文件中的行序，把 BGR 转成 RGB，装进 `uchar4` 的前三个分量。此图的高度为正，纹理第 0 行对应正常显示时的底行。[CUDA_MallocArray](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising.cu#L108) 按行拷入 CUDA 数组并创建纹理对象。位置按像素计，颜色在读出时归一化。用 (219.5, 219.5) 正好采到下标 (219, 219) 的像素中心。

[启动配置](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm_kernel.cuh#L119)和[半径](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising.h#L40)要分开读。320×408 的图用 40×51 个线程块，每块 8×8 个线程。块 (27,27) 的线程 (3,3) 得到 `ix = iy = 27×8+3 = 219`，最后写 `dst[219×320+219]`，即 `dst[70299]`。线程块的 8×8 决定由谁写像素，图像窗口的 7×7 决定写入前要比较哪些颜色。线程可以从纹理中读到自己线程块所负责区域之外的输入。

### 同样离一格为什么选择不同

本机原图中心的 RGB 是 (167,133,53)。固定两个距离相同的候选，让空间项都等于 1/49。所有坐标、线程号、下标从 0 开始。

| 候选 | RGB | 两点平方距离 | 两图块的累计平方距离 | KNN 权重 | NLM 权重 |
| --- | --- | ---: | ---: | ---: | ---: |
| 自身 (219,219) | (167,133,53) | 0 | 0 | 1 | 1 |
| 右邻 (220,219) | (172,137,59) | 0.001184 | 5.491565 | 0.968533 | 0.071911 |
| 上邻 (219,220) | (167,136,123) | 0.075494 | 2.847075 | 0.468765 | 0.252954 |

[KNN 的 vecLen](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_knn_kernel.cuh#L61) 调用[三个通道的差值平方和](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising.cu#L65)，没有开平方。右邻只差 (5,4,6)，归一化的平方距离为 `(25+16+36)/255²`。默认 [knnNoise 和 nlmNoise](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoisingGL.cpp#L101) 分别是 0.32 和 1.45。主机传给内核的是这两个数的平方的倒数。两种算法都用 `exp(-(颜色距离 × Noise + 空间项))`，距离越大，候选的权重越小。

[NLM 的外层循环](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm_kernel.cuh#L55)用 (j,i) 选候选，内层用 (m,n) 比较图块里的对应位置。选右邻 (1,0) 时，两个中心只差 77 个平方单位。但取 (m,n) = (−2,1)，就要比较 (217,220) 和 (218,220)。这一对 RGB 为 (112,124,98) 和 (252,186,177)，差值平方和为 29685。把 49 对全加起来，右邻为 357089/255²，上邻为 185131/255²。两个候选的优先顺序就反过来了。

每个输出像素有 49 个候选。KNN 做 49 次 RGB 距离计算，普通 NLM 做 49×49 = 2401 次。两层半径各为 3，采样位置合起来最多落在 13×13 的区域内，许多输入会被重复读取。2401 是源码中的比较次数，不能直接当作访问显存的次数或性能倍数。

### 权重很小的像素还会不会参与

[累加颜色](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm_kernel.cuh#L79)只使用候选中心的 RGB。候选周围的图块用于确定权重。即使右邻权重 0.071911 低于 0.10，它仍贡献颜色和权重，只是不会增加 `fCount`。按权重和归一化后，右邻分别占 KNN 和 NLM 两个均值的约 5.71% 和 1.74%。

[混色](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm_kernel.cuh#L104)时，`fCount` 表示过阈值的项数占 49 项的比例。KNN 要求至少 39 个权重大于 0.02，NLM 要求至少 5 个权重大于 0.10。满足时取 0.2，反之取 0.8。[lerpf](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising.cu#L60) 的第二个参数是原始颜色，所以这个数是保留原色的比例。

| (219,219) 的中间量 | KNN | NLM |
| --- | ---: | ---: |
| 权重和 | 16.947773 | 4.129010 |
| 过阈值的项数 | 46 | 7 |
| 保留原色 | 20% | 20% |
| 加权均值，换回 0～255 | (178.518,137.640,92.156) | (186.395,142.951,101.676) |
| 最终输出 | (176,136,84) | (182,140,91) |

NLM 红色通道约为 `0.8×186.395 + 0.2×167 = 182.516`。[make_color](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising.cu#L72) 把归一化值乘 255 后转成整数，正数截掉小数得到 182。同样计算绿色和蓝色，写成一个 32 位 TColor。另一个样点 (195,347) 的原色为 (255,165,118)，NLM 只有中心过阈值，保留 80% 原色，输出 (249,157,113)。交互图中可以切换这两种情形。

### 如何复现降噪输出

已配置 CMake、CUDA、OpenGL 和 GLUT 开发文件时，从仓库根目录执行。75 是本机 T400 的目标架构。即使选无窗口路径，[这个构建目标](../cpp/2_Concepts_and_Techniques/imageDenoising/CMakeLists.txt#L34)也会链接图形库。

```bash
cmake -S cpp/2_Concepts_and_Techniques/imageDenoising -B build/imageDenoising -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
cmake --build build/imageDenoising --parallel
(cd build/imageDenoising && ./imageDenoising -kernel=1 -file=out_knn.ppm)
(cd build/imageDenoising && ./imageDenoising -kernel=2 -file=out_nlm.ppm)
```

只比较 PPM 的 RGB 像素数据，跳过文件头中的注释。T400、CUDA 13.2 上原例的直通、KNN、NLM 和 NLM2 与自带参考图分别有 0、3、6、2 个通道值不同，最大差为 1。另用临时副本记录 GPU 中间量。网页的 3 个样点共 294 个候选权重与记录的绝对差均小于 10⁻⁶，输出 RGB 都和原例一致。加记录后的 NLM 输出与原例完全相同，KNN 在样点之外的 (235,131) 绿色通道由 136 变为 135。以上参考图比较均采用原例输出。

## 64个线程怎样共用一张权重表

[imageDenoising 第 2/2 讲交互图](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising.html#nlm2) · [启动 cuda_NLM2](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm2_kernel.cuh#L177) · [算权重](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm2_kernel.cuh#L87) · [读表混色](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm2_kernel.cuh#L120)

普通 NLM 给每个输出像素单独计算 49 个权重。NLM2 选定块里的一个像素作为参考，64 个线程各算一个权重，所有线程共用这张表。可以把表看成对着输入图像算出来的滤波核。在同一个块里，核的系数固定，采样中心随输出像素移动。下一个块会根据自己的参考点重新算表。

### 跟踪 fWeights 的第 28 项

所有下标从 0 开始。块 (27,27) 覆盖 x、y 各 216～223。每个线程有自己的 `(x,y)`，而 [cx 和 cy](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm2_kernel.cuh#L75) 全块相同。半径为 3，参考点选在线程 (3,3) 的位置，像素下标 (219,219)，纹理中心 (219.5,219.5)。原例计算 cy 时也用 blockDim.x，在这里两个方向都是 8。

1. 线程 (4,3) 负责输出 (220,219)。写表阶段比较以 (219,219) 和 (220,219) 为中心的两张 7×7 图块。按[上一讲的输入](#同样离一格为什么选择不同)，49 对 RGB 的平方距离和约 5.491565，空间距离平方为 1。权重 `exp(−5.491565 / 1.45² − 1/49) ≈ 0.071911`，写到 `fWeights[3×8+4]`。
2. [共享数组](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm2_kernel.cuh#L64)每块 64 个 float，占 256 字节。第一个 warp 写 0～31，第二个写 32～63。[cg::sync(cta)](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm2_kernel.cuh#L108) 让本块所有线程完成写入再读表。例如线程 (0,0) 属于第一个 warp，也得读第二个 warp 写的第 63 项。之后只读表，块结束前不再覆盖，故无须第二道屏障。
3. 读表时每个线程都从自己的 `idx = 0` 开始，外层 i、内层 j 都从 −3 走到 +4。下标等于 `(i+3)×8+(j+3)`，所以第 28 项永远代表右邻 (j,i) = (1,0)。[纹理取色](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm2_kernel.cuh#L134)用的是线程自己的 `(x+j,y+i)`。

| 读表线程 | 输出像素 | 第 28 项乘谁的 RGB | 自己算的右邻权重 | 共享的右邻权重 | NLM2 写回 |
| --- | --- | --- | ---: | ---: | --- |
| (3,3) | (219,219) | (220,219) 的 (172,137,59) | 0.071911 | 0.071911 | `dst[70299]` = (183,142,92) |
| (0,0) | (216,216) | (217,216) 的 (136,113,136) | 0.021592 | 0.071911 | `dst[69336]` = (178,139,106) |

例如线程 (0,0) 累加红色时，这一项贡献 `136×0.071911 ≈ 9.780`，按 0～255 表示。累加完 64 项，除以权重和约 4.646516 得 183.614。再混回 20% 原色，`183.614×0.8 + 159×0.2 ≈ 178.691`，截断写 178。全块的权重和、过阈值项数、保留原色的比例相同。每个线程读取的颜色和写回地址各自独立。

**两个分母。** [fCount](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm2_kernel.cuh#L146) 仍按[头文件的 1/49](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising.h#L44) 累加，64 项中每有一项权重大于 0.10 就加一次，达到 5 项就保留 20% 原色。本块有 8 项通过，`fCount = 8/49 ≈ 0.163265`。NLM2 中它可以超过 1。归一化颜色时用的是实际权重和。

本例图像 320×408 恰好分成 40×51 个完整块。若换成宽高不能被 8 整除的输入，要注意[边界判断](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm2_kernel.cuh#L80)也包住了写表和块同步，边缘块可能缺少写表线程。只把网格向上取整不能保证表完整。

### 窗口和权重分别改变了什么

普通 NLM 候选偏移是 −3 到 +3，NLM2 是 −3 到 +4，新增一行一列共 15 项。两种正常路径给一个候选打分时都比较 7×7 对 RGB。交互图中增加一列对照，保持每个像素自己算权重，只把候选改为 8×8。下表中间一列由网页推算，两边是 T400 实测 RGB。

| 输出像素 | 普通 NLM，自己算 49 项 | 只扩大窗口，自己算 64 项 | NLM2，共用 64 项 |
| --- | --- | --- | --- |
| (219,219) | (182,140,91) | (183,142,92) | (183,142,92) |
| (216,216) | (177,138,101) | (178,139,103) | (178,139,106) |
| (71,229) | (253,179,100) | (253,179,100) | (124,100,58) |

参考点 (219,219) 使用自己的表，差异来自新增的候选。再看块 (8,28) 的线程 (7,5)。它负责的 (71,229) 是亮色 (255,181,101)，参考点 (67,227) 却是暗色 (0,34,26)。前者自己算 64 项时仅一项过阈值，保留 80% 原色。改用后者的权重后有 26 项通过，加权均值红色通道约 92.394，只保留 20% 原色，最终 `92.394×0.8 + 255×0.2 ≈ 124.915`。在明暗交界处，一套权重难以同时代表两侧的邻域。

**诊断图有一处差异。** 窗口按 [4](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoisingGL.cpp#L298) 选择快速 NLM，再按 `*` 切换诊断。对照 [NLM2](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm2_kernel.cuh#L87) 和 [NLM2diag](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising_nlm2_kernel.cuh#L213)，后者连比较图块的两层循环也多走一格，每个权重比较 64 对。按原图重算，块 (8,28) 从 26 项通过变成 3 项。单独运行诊断核函数确实得到蓝色 (0,0,255)，正常路径实测 `lerpQ ≈ 0.2`。诊断颜色在这里不能直接代表正常混色分支。

[上游修复提案 #495](https://github.com/NVIDIA/cuda-samples/pull/495) 只让诊断版打分时也使用 7×7 图块。后面遍历权重表的两重循环仍各走 8 步。独立测试在普通 NLM2 的临时副本中记录了每个像素实际选择的混色分支，并核对副本与原版 RGB 完全一致。默认参数下，原诊断图有 191 个块、12224 个像素与实际分支不符。修复版在噪声参数 1.0、1.25、1.45、1.6、1.8 下逐像素核对均无差异。默认参数下普通 NLM2 输出逐字节不变。学习分支保留原始实现，便于复现。

### 比较次数和实测耗时

| 完整 8×8 线程块 | 普通 NLM | NLM2 |
| --- | ---: | ---: |
| 图块内的 RGB 比较次数 | 64×49×49 = 153664 | 64×49 = 3136 |
| 求指数的次数 | 64×49 = 3136 | 64 |
| 混色阶段的候选项数 | 64×49 = 3136 | 64×64 = 4096 |

图块比较降为原来的 1/49。混色项数有所增加，还有共享内存读写和同步开销。实际耗时要单独测。在 T400、CUDA 13.2、`-O3 -arch=sm_75` 下，用临时程序直接调用两个原始启动函数，输入及参数与[原例](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoisingGL.cpp#L164)一致。预热后用 CUDA 事件计时，每种 21 组，每组连续启动 20 次，交替安排两种方法的先后顺序。取每组单次平均耗时的中位数，NLM 约 15.026 ms，NLM2 约 0.501 ms，本次约 30 倍。计时不含文件、主机拷贝和 GL 显示。

两种输出逐通道绝对差的全图均值为 2.118，最大值 129 出现在 (71,229) 的红色通道。这个指标衡量两种输出相差多少，无法单凭它判断谁更接近干净原图。另在临时副本中记录两个块的 128 个权重，加入记录前后整幅 NLM2 输出完全一致。网页重算的权重与 GPU 记录最大绝对差小于 10⁻⁷，两个块的 128 个像素在两种算法下都与 GPU 输出一致。

### 从 CUDA 写入到 GL 显示

从 [initOpenGLBuffers](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoisingGL.cpp#L408) 看清三个对象。`texImage` 读取原始带噪图，`gl_PBO` 装滤波后的像素，`gl_Tex` 用于绘制。GL 在初始化时绑定 `GL_PIXEL_UNPACK_BUFFER_ARB`，为 PBO 分配 `320×408×4 = 522240` 字节，并向 CUDA 注册一次。

每帧在 [displayFunc](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoisingGL.cpp#L194) 执行以下操作。

1. 映射已注册的 PBO，获取本次映射的设备指针 `d_dst` 和字节数。这里的指针随映射使用，不交给 `cudaFree`。
2. [runImageFilters](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoisingGL.cpp#L175) 在 `g_Kernel = 3` 且关闭诊断时启动 `cuda_NLM2`，结果直接写进 PBO。解除映射后由 GL 使用。
3. [glTexSubImage2D](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoisingGL.cpp#L226) 的 `BUFFER_DATA(0)` 表示从当前 PBO 的第 0 字节开始读，更新显示纹理。再画一个覆盖视口的大三角形，交换前后缓冲。这条路径没有把整帧拷回 CPU。
4. [清理时](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoisingGL.cpp#L458)才注销 CUDA 图形资源。窗口流程按源码跟踪，未实开 GL 窗口。无窗口模式用独立的 `cudaMalloc` 输出缓冲区，拷回 CPU 保存 PPM 后释放。

按[上一讲的构建步骤](#如何复现降噪输出)准备好可执行文件后，从仓库根目录运行 `(cd build/imageDenoising && ./imageDenoising -kernel=3 -file=out_nlm2.ppm)`。可检查 RGB 下标 (219,219) 和 (71,229)，跳过 PPM 文件头并按数据行序读取。

## 一个线程怎样找出两个根

[interval 出栈回放](../cpp/2_Concepts_and_Techniques/interval/interval.html) · [方程和导数](../cpp/2_Concepts_and_Techniques/interval/cuda_interval.h#L106) · [核函数入口](../cpp/2_Concepts_and_Techniques/interval/cuda_interval.h#L367) · [基础版工作栈](../cpp/2_Concepts_and_Techniques/interval/cuda_interval.h#L301)

上一个例子里，同块的线程要同步后才能读完整张权重表。本例把 65536 个独立方程交给 65536 个线程。每个线程都从相同的区间开始，但方程的系数取决于线程号。两个根可能落在哪段、哪一段先处理，都由该线程自己决定。这里没有块内交换数据的步骤。

### 从块号找到具体方程

[启动参数](../cpp/2_Concepts_and_Techniques/interval/interval.h#L34)为 1024 块，每块 64 线程。[主机](../cpp/2_Concepts_and_Techniques/interval/interval.cu#L118)传给每个线程的初始搜索区间都约为 [0.01, 4]。传入的 0.01f 先按 float 表示，再转换为 double，回放里能看到实际下界约 0.00999999977648。100 次启动用于重复计时，每次重新求同一批方程。

第 t 个线程的方程为 `f(x) = (x−1)² − (t/65536)x`。取块 512 的线程 0，`t = 512×64+0 = 32768`，所以 `f(x) = (x−1)² − 0.5x = (x−0.5)(x−2)`。已知解析根 0.5 和 2，可用来对照每步记录。GPU 的求解代码没有使用求根公式。

[interval_gpu<double>](../cpp/2_Concepts_and_Techniques/interval/cuda_interval_lib.h#L38) 只存上下界，`I(m)` 表示 [m,m]，`I(l,u)` 表示 [l,u]。例如 [1,2] 减 [3,5]，下界用 1−5，上界用 2−3，得到 [−4,−1]。[减法运算符](../cpp/2_Concepts_and_Techniques/interval/cuda_interval_lib.h#L122)分别向下和向上舍入，尽量把精确结果包在区间里。[双精度实现](../cpp/2_Concepts_and_Techniques/interval/cuda_interval_rounded_arith.h#L110)中，例如 `__dadd_rd` 向负无穷方向舍入，`__dadd_ru` 向正无穷方向舍入。向下舍入对负数也同样遵循这个方向。

### 线程 32768 的两次分叉

[基础版](../cpp/2_Concepts_and_Techniques/interval/cuda_interval.h#L305)先把起始区间放入私有的 `work` 栈。每轮弹出一个区间 I，检查停止条件。需要继续时，[取中点 m](../cpp/2_Concepts_and_Techniques/interval/cuda_interval.h#L322)，计算点上的函数值 `f([m,m])` 和整段的导数范围 `f′(I)`。用 `m − f(m)/f′(I)` 更新候选，再与原区间求交。

| 出栈步骤 | 当前区间 I | 中点 m | 中点函数值 | 导数范围 |
| --- | --- | ---: | ---: | --- |
| 第 1 步 | [0.01, 4] | 2.005 | 0.007525 | [−2.48, 5.5] |
| 第 2 步 | [0.01, 2.003632] | 1.006816 | −0.503361 | [−2.48, 1.507264] |

第一轮导数可能为正也可能为负，不能把整个范围当作一个普通非零数去除。对正的分子 0.007525，[负分母一侧](../cpp/2_Concepts_and_Techniques/interval/cuda_interval_lib.h#L285)的商不大于约 −0.003034，[正分母一侧](../cpp/2_Concepts_and_Techniques/interval/cuda_interval_lib.h#L303)的商不小于约 0.001368。从中点分别减去这两段商，再做[求交](../cpp/2_Concepts_and_Techniques/interval/cuda_interval_lib.h#L164)，得到以下工作栈。

| 步骤 | 先压 part1 | 后压 part2，下一步先处理 |
| --- | --- | --- |
| 第 1 步 | [2.008034, 4]，没有解析根 | [0.01, 2.003632]，两个根都在这里 |
| 第 2 步 | [1.340773, 2.003632]，含 2 | [0.01, 0.803848]，含 0.5 |

[入栈顺序](../cpp/2_Concepts_and_Techniques/interval/cuda_interval.h#L352)决定后进先出。第二步结束后栈里还有三项，第一步的右侧区间仍在栈底。T400 回放中，第 7 步写入覆盖 0.5 的区间，第 12 步写入覆盖 2 的区间。最后三步处理栈底那段，求交变空后不再入栈，至第 15 步结束。分叉数、候选数和不同实根的数量各有含义。

[should_bisect](../cpp/2_Concepts_and_Techniques/interval/cuda_interval.h#L138) 的 0.99 是收缩门槛。只要有一段仍比原区间宽度的 99% 更宽，当前步就改用中点二分。它与方程中随线程号变化的 alpha 用途不同。回放的四个线程都未触发此分支。

### 为什么用两种栈

[local_stack](../cpp/2_Concepts_and_Techniques/interval/cuda_interval.h#L40) 是每线程独立的工作栈，用来保存稍后还要继续细分的区间。[global_stack](../cpp/2_Concepts_and_Techniques/interval/cuda_interval.h#L67) 借用主机事先分配的全局内存保存结果，线程各有自己的写入位置。递归版另外用设备函数调用栈管理尚未返回的调用。

| 选项 | 待处理分支怎么存 | 线程 32768 的实际写入顺序 |
| --- | --- | --- |
| [--n=0 基础版](../cpp/2_Concepts_and_Techniques/interval/cuda_interval.h#L291) | 两个非空分支依次压栈，先弹出 part2 | 0.5，2 |
| [--n=1 优化版](../cpp/2_Concepts_and_Techniques/interval/cuda_interval.h#L207) | 尽量让当前区间留在 ix，两个分支都待处理时只把 part2 压栈，继续 part1 | 2，0.5 |
| [--n=2 递归版](../cpp/2_Concepts_and_Techniques/interval/cuda_interval.h#L278) | 先递归处理 part2，返回后再进入 part1 | 0.5，2 |

[主机配置](../cpp/2_Concepts_and_Techniques/interval/interval.cu#L105)请求优先使用 L1，并设置每线程设备调用栈上限为 8192 字节。缓存偏好无法保证工作栈始终命中 L1。优化版把当前区间单独放在变量中，有机会减少来回读写栈数组的次数，实际寄存器分配由编译器决定。

[结果表](../cpp/2_Concepts_and_Techniques/interval/cuda_interval.h#L85)可看成 128 行 × 65536 列。每个元素是两个 double，共分配 128 MiB。列号是线程号，行号是结果序号，从 0 开始。线程 32768 的两个下标为 32768 和 98304，线程 32769 的为 32769 和 98305。相邻线程写相同行时地址连续。最终 [nresults[thread_id]](../cpp/2_Concepts_and_Techniques/interval/cuda_interval.h#L399) 记录本线程写入项数，未写入的行不读。

### 候选区间和实根有什么区别

[停止条件](../cpp/2_Concepts_and_Techniques/interval/cuda_interval.h#L126)要求区间非空，且以下两项满足任一项。第一项是区间宽度不超过 `10⁻⁶ × |中点|`，第二项是函数值区间的宽度不超过 `10⁻⁶`。第二项只约束变化范围，没有检查该范围是否包含 0。

[控制台](../cpp/2_Concepts_and_Techniques/interval/interval.cu#L143)只显示线程 0 的结果。它的方程为 `(x−1)² = 0`，只有一个不同的实根 1。基础版写出 [0.999655515093009, 1.00011722206639] 和 [1.00011907576551, 1.00044661086269]。第二段完全大于 1，但其函数值范围宽度仅约 1.85×10⁻⁷，触发第二项。线程 58 也多保留一段 [0.9204523714, 0.9204541014]，其函数值范围宽度约 2.77×10⁻⁷。可以在回放中点“多出的候选”查看判定。

[CPU 参考](../cpp/2_Concepts_and_Techniques/interval/cpu_interval.h#L259)遍历所有线程号，[原版校验](../cpp/2_Concepts_and_Techniques/interval/cpu_interval.h#L297)只检查线程 0，允许结果顺序颠倒。独立测试按相同的端点容差 10⁻⁶ 比对全部线程，三种实现都与 CPU 匹配。再用 60 位十进制精度计算各方程的解析根并检查区间覆盖，每种实现的 131073 个候选覆盖全部 131071 个实根（按方程分别计数，重根计一次），另有上面两个无根候选。CPU 和 GPU 一致只能说明两份实现结果吻合。

### 复现区间求根和核对计时

在仓库根目录执行以下命令。75 对应本次测试的 T400，工具链为 CUDA 13.2。

```bash
cmake -S cpp/2_Concepts_and_Techniques/interval -B build/interval -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
cmake --build build/interval --parallel
./build/interval/interval --n=0
./build/interval/interval --n=1
./build/interval/interval --n=2
```

[计时代码](../cpp/2_Concepts_and_Techniques/interval/interval.cu#L155)中，`cudaEventElapsedTime` 返回毫秒。除以 `65536×100` 后乘 1000 才是微秒，原版乘 1000000，数值为纳秒，标签却写成了 us。本次三个模式折算后分别约 85.0、57.9、58.6 ns/方程。它们表示整批并发计算的总时间摊到每个方程上的值，无法据此推出单个线程从开始到结束的延迟。计时段不含回读或 CPU 参考计算。

[上游修复提案 #496](https://github.com/NVIDIA/cuda-samples/pull/496) 保持屏幕只展示第一个方程的做法，把端点与数量检查扩展到所有列，并修正微秒换算。以一次独立运行的事件读数为例，379.304 ms × 1000 ÷ (65536×100) ≈ 0.05788 µs/方程。测试时分别扰动线程 0、1、58、32768 和 65535 的计数及区间，包含线程 58 的中间项，修复版都能检出，整列顺序颠倒仍可通过。学习分支保留原版逻辑以便复现。

## 一颗粒子怎样找到邻居

[particles 交互图](../cpp/2_Concepts_and_Techniques/particles/particles.html)用同一颗粒子对照第 1、50、100 步。以 16384 颗小球为例，每颗都遍历其余 16383 颗要检查 268419072 次距离。这个例子先用空间位置筛选候选，再算精确距离。第 1 步根据实测网格统计，全部小球合计只需 391834 次距离检查。两个数量都把 A 查 B 和 B 查 A 分开计数，均不含光标大球。这个比例随粒子分布变化，也没计入建表和排序的开销。

从 [ParticleSystem::update](../cpp/2_Concepts_and_Techniques/particles/particleSystem.cpp#L276) 读最省力。主机先用 [setParameters](../cpp/2_Concepts_and_Techniques/particles/particleSystem_cuda.cu#L132) 把参数拷进设备常量内存。下面按一轮模拟的读写顺序看，所有下标从 0 开始。

| 调用 | 读什么 | 写什么 |
| --- | --- | --- |
| [integrateSystem](../cpp/2_Concepts_and_Techniques/particles/particleSystem_cuda.cu#L151) | Thrust 把同一原编号的位置和速度配成一对 | 原地更新速度、位置，处理墙面反弹 |
| [calcHashD](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L161) | 按原编号读新位置 | 一对「格号、原编号」 |
| [sortParticles](../cpp/2_Concepts_and_Techniques/particles/particleSystem_cuda.cu#L243) | 网格编号作键，原编号作值 | 按键一起重排两个整数数组，位置和速度仍按原编号存放 |
| [reorderDataAndFindCellStartD](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L192) | 按排序下标查到原编号 | 复制到 `sortedPos`、`sortedVel`，记录每格的起止下标 |
| [collideD](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L375) | 按排序下标读本粒子和邻居的快照 | 将新速度写回原编号，下一次积分再用 |

### 703 号粒子的三套坐标

- **初始摆放**　[reset](../cpp/2_Concepts_and_Techniques/particles/particleSystem.cpp#L497) 取能装下 16384 颗的最小整数边长 26，25³ 只有 15625 个位置。[initGrid](../cpp/2_Concepts_and_Techniques/particles/particleSystem.cpp#L444) 让 x 最快变化，`703 = 1×26² + 1×26 + 1`，对应 (1, 1, 1)。位置有小幅随机扰动。26 只用于初始排列。
- **CUDA 线程**　[calcHash 的启动配置](../cpp/2_Concepts_and_Techniques/particles/particleSystem_cuda.cu#L164)为 64 个块，每块 256 个线程。`703 = 2×256 + 191`，所以 `blockIdx.x = 2`、`threadIdx.x = 191` 读 `pos[703]`。这是一个 `float4`，前三项是球心。此处 64 来自 `16384 / 256`。
- **空间分格**　[默认每轴 64 格](../cpp/2_Concepts_and_Techniques/particles/particles.cpp#L79)，共 262144 格。[半径](../cpp/2_Concepts_and_Techniques/particles/particleSystem.cpp#L60)为 1/64，格宽取直径 1/32，原点为 (−1, −1, −1)。粒子在移动，每次更新都要重新计算格号。

第 1 步采用 `dt = 0.5`。703 号初速度为 0，[先更新速度，再更新位置](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L80)。全局阻尼为 1，`vy = −0.0003 × 0.5 = −0.00015`，所以 y 约减少 0.000075，从 −0.953101575 变成 −0.953176558。这里用碰撞前的速度。这颗球没有撞墙。

```text
pos[703].xyz ≈ (−0.953262210, −0.953176558, −0.953110814)
(p + 1) × 32 ≈ (1.49561, 1.49835, 1.50045)
取 floor 得 (1, 1, 1)
hash = z × 64 × 64 + y × 64 + x = 4161
```

[calcGridPos 和 calcGridHash](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L136)把连续坐标变成三维整数格，再展平成一维地址。向右走一格，格号加 1。向 y 正方向走一格加 64，向 z 正方向走一格加 4096。按位与 63 会让越界的格号回绕，例如查询 z = −1 时访问 z = 63 的那层。此技巧要求每轴格数为 2 的幂。小球撞墙的处理发生在积分阶段，查询回绕不会把球传送到另一侧。

### 同一格为什么能用两个下标表示

先回忆 [6 个键值对](knowledge.md#排序后怎样找回原来的数据)。第 1 步格号恰好已按升序排列，很容易误以为原编号永远等于排序下标。切到[第 50 步](../cpp/2_Concepts_and_Techniques/particles/particles.html#s50)，703 号还在格 4161，729 号也进来了。这次回读的相邻四项如下。这里只要求同格记录连续，不能据此假设等键总是保持输入次序。

| 排序下标 i | 格号 | `gridParticleIndex[i]` 原编号 | 与前一项比较 |
| ---: | ---: | ---: | --- |
| 703 | 4160 | 728 | 同格 |
| 704 | 4161 | 703 | 第一次出现 4161，写 `cellStart[4161] = 704` |
| 705 | 4161 | 729 | 同格，继续沿用起点 |
| 706 | 4162 | 704 | 切换到下一格，写 `cellEnd[4161] = 706` |

于是 4161 对应 `[704, 706)`，只迭代 704、705。[重排线程 704](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L269)用 `gridParticleIndex[704] = 703` 读 `oldPos[703]`、`oldVel[703]`，写到 `sortedPos[704]`、`sortedVel[704]`。碰撞核函数中，形参 `oldPos` 已经接收重排后的数组。负责排序下标 704 的线程处理原粒子 703，[最终写回](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L430) `newVel[703]`。

**257 个共享内存元素怎样用**　[每块传入](../cpp/2_Concepts_and_Techniques/particles/particleSystem_cuda.cu#L202) `(256 + 1) × 4 = 1028` 字节。线程 tx 把自己的格号放在 `sharedHash[tx+1]`。[块内同步](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L221)确保本块所有线程已写完，随后读 `sharedHash[tx]` 拿到前一个格号。以第 50 步的 i = 704 为例，tx = 192 把 4161 写到下标 193，再读线程 191 放在下标 192 的 4160，便知道格号变了。

换到[第 1 步的 i = 256](../cpp/2_Concepts_and_Techniques/particles/particles.html#block)。此时 tx = 0，它把自己的 598 写入下标 1，又从**全局内存**补读 `gridParticleHash[255] = 597` 到本块下标 0。排序结果在启动这个核函数前已经就绪，块之间不用互相等待。全局 i = 0 没有前一个元素，[直接写起点](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L251)。最后一个线程负责写最后一格的尾后下标 16384。

### 27 格能筛掉多少候选

[collideD](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L404) 沿三个轴各取 −1、0、1，合计 27 格，包含自己那一格。等半径小球需要球心距离小于一个直径才会重叠。只要某轴相隔两格或更多，该轴的距离就至少有一个格宽。若把格宽缩小，或换用更大的作用半径，就要重新评估搜索范围。程序对半径 0.2 的光标球另做一次检测。

[collideCell](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L331) 先读 `cellStart[hash]`。主机每轮[将起点数组填为全 1](../cpp/2_Concepts_and_Techniques/particles/particleSystem_cuda.cu#L197)。起点仍为 `0xffffffff` 就跳过，因而不需要清空 `cellEnd`。非空格遍历 `[start,end)`，用 `j != index` 排除自己的排序下标。

| 703 号所在步 | 格号 | 本格范围 | 自己的排序下标 | 27 格内排除自己后 | 距离小于 0.03125 |
| --- | ---: | --- | ---: | ---: | ---: |
| 1 | 4161 | [703, 704) | 703 | 26 颗 | 3 颗 |
| 50 | 4161 | [704, 706) | 704 | 35 颗 | 4 颗 |
| 100 | 8257 | [1343, 1348) | 1344 | 53 颗 | 11 颗 |

第 1 步的 3 颗分别是 27、677、702 号。左右各看一颗，702 号在格 4160，距离约 0.03102709，发生重叠。704 号在格 4162，距离约 0.03127288，没碰到。到[第 100 步](../cpp/2_Concepts_and_Techniques/particles/particles.html#s100)，754 号已与 703 号同格，距离约 0.03607023，仍然没有重叠。一个立方格的体对角线比边长长。

### 如何核对粒子位置

在仓库根目录用已配置的 CUDA 工具链执行。以下是 Linux 和 T400 的配置。即使不打开窗口，[构建目标](../cpp/2_Concepts_and_Techniques/particles/CMakeLists.txt#L31)也需要 OpenGL 和 GLUT 开发库。

```bash
cmake -S cpp/2_Concepts_and_Techniques/particles -B build/particles \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/particles --target particles --parallel
(cd build/particles && ./particles -file=data/ref_particles.bin)
(cd build/particles && ./particles -benchmark -i=100)
```

- **参考文件模式**　[initParams](../cpp/2_Concepts_and_Techniques/particles/particles.cpp#L650) 在传入 `-file` 后把时间步长设为 0。原程序运行一次，比较 65536 个 float 并输出 `OK`。该检查有容差。单独用 `update(0)` 取回的全部位置和本次生成的 `particles.bin` 逐字节一致。
- **模拟模式**　不带 `-file` 时，[默认步长为 0.5](../cpp/2_Concepts_and_Techniques/particles/particles.cpp#L114)。原版无窗口运行 100 步成功。命令本身只打印汇总。交互图的数据另用临时程序复用原始目标文件，按 [CONFIG_GRID 初始化](../cpp/2_Concepts_and_Techniques/particles/particles.cpp#L154)并调用 [update](../cpp/2_Concepts_and_Techniques/particles/particles.cpp#L220)。回读原始位置、速度、排序副本、格号、原编号和各格范围。逐项检查格号有序、原编号无重复无遗漏、位置映射一致、每个非空区间覆盖正确。按回读位置复算球心距离。T400 和 CUDA 13.2 上两次独立运行在表中三个时刻一致。跨平台随机数序列、浮点误差和等键次序可能改变具体数值。

## 碰撞怎样改变下一步的速度

[第 50 步碰撞交互图](../cpp/2_Concepts_and_Techniques/particles/particles.html#collision)可切换四颗邻居。先选 729 号，沿一个线程看完整个调用过程。

[collide](../cpp/2_Concepts_and_Techniques/particles/particleSystem_cuda.cu#L215) 为 16384 颗粒子启动 256 个线程块，每块 64 个线程。与前面每块 256 个线程的重排核函数不同。此时 `blockIdx.x = 11`、`threadIdx.x = 0` 对应全局下标 704。[collideD](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L375) 读 `oldPos[704]`、`oldVel[704]`，取得原粒子 703 的位置与碰撞前速度。进入 [collideCell](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L355)，格 4161 的区间是 [704, 706)。跳过自己 j = 704，用 j = 705 取原粒子 729，一起传给 [collideSpheres](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L283)。

| 球 | 排序下标 | 球心 (x, y, z) | 积分后、碰撞前速度 (vx, vy, vz) |
| --- | ---: | --- | --- |
| A，703 号 | 704 | (−0.94815415, −0.96299034, −0.94159013) | (0.00195257, −0.00152313, 0.00143256) |
| B，729 号 | 705 | (−0.95490670, −0.94039035, −0.95630509) | (−0.00075338, −0.00249987, 0.00042327) |

### 一对球沿哪个方向分开

1. `relPos = posB − posA` 从 A 指向 B。[长度](../Common/helper_math.h#L1319)约为 0.02780084，小于半径之和 0.03125，重叠约 0.00344916。若刚好相切，严格小于条件不成立，返回零向量。
2. `norm = relPos / dist` 约为 (−0.242890, 0.812925, −0.529299)。B 在 A 的斜上方，A 受到的弹力沿 −norm，向下的分量为负。这里要求球心不重合，原例没有给 `dist == 0` 单独选取法线。
3. [相对速度](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L304)是 `velB − velA`。点积 `dot(relVel, norm) ≈ 0.00039745` 为正，两球中心的距离正在增大，但这一刻还有重叠。沿球心连线的相对速度为[点积](../Common/helper_math.h#L1275)乘以法线，减掉它就得到表面相对滑动的速度 `tanVel`。

```cpp
float3 tanVel = relVel - dot(relVel, norm) * norm;
```

用[默认系数](../cpp/2_Concepts_and_Techniques/particles/particleSystem.cpp#L74)代入[四项贡献](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L311)，只盯着 Y 轴就能判断方向。

| 729 号对 703 号的影响 | 向量计算 | Y 分量约为 |
| --- | --- | ---: |
| 弹力 | `−0.5 × 重叠量 × norm` | −0.00140195 |
| 阻尼 | `0.02 × relVel`，用完整的相对速度 | −0.00001953 |
| 剪切 | `0.1 × tanVel`，只取切向相对运动 | −0.00012998 |
| 吸引 | `0 × relPos`，只在重叠分支内计算 | 0 |
| 单对小球合计 | 加到 703 号的速度上 | **−0.00155147** |

[写回处](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L430)直接使用 `vel + force`，这里的 `force` 按一次更新的速度增量使用。没有再除以质量或乘一次时间步长。`damping` 是碰撞项，`globalDamping` 用于积分，`boundaryDamping` 用于撞墙，三处不要混在一起。

### 两个线程都算这次碰撞会重复吗

[主机传参](../cpp/2_Concepts_and_Techniques/particles/particleSystem.cpp#L326)把排序副本 `m_dSortedVel` 用作输入，原顺序的 `m_dVel` 用作输出。两个线程读同一时刻的旧数据，各写一颗球。交换 A 与 B 后，法线和相对速度都反向，这一对给两颗球的速度增量也互为相反数。

| 碰撞线程 | 从排序数组读自己 | 从排序数组读邻居 | 最终唯一写入位置 |
| --- | --- | --- | --- |
| 704 | 704 → 703 号 | 705 → 729 号 | `newVel[703]` |
| 705 | 705 → 729 号 | 704 → 703 号 | `newVel[729]` |

每个线程先在局部变量中加完邻居的贡献。原编号数组是一一对应的排列，因此这里不用 `atomicAdd`。如果改成每对球只算一次，同时更新两颗球，就要另外处理多个线程同时更新同一颗球的问题。

第 50 步的 703 号在 35 颗候选里与 4 颗球重叠。[光标球](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L416)距离约 1.76724，超过半径之和 0.215625，贡献为 0。下面按遍历顺序列出竖直分量，保留到小数点后 8 位。

```text
碰撞前 vy                       −0.00152313
677、729、1353、1405 的贡献     +0.00205542 − 0.00155147 + 0.00167547 − 0.00149739
合计 Δvy                       +0.00068203
写回 newVel[703].y             −0.00084110
```

**向上的增量让它下落得慢了。** 这一步 [integrateSystem](../cpp/2_Concepts_and_Techniques/particles/particleSystem.cpp#L295) 已经写完 `pos[703].y ≈ −0.96299034`，碰撞核函数不再写位置。第 51 步[重新积分](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L80)，先计重力，`vy ≈ −0.00084110 − 0.0003 × 0.5 = −0.00099110`。再用这个速度乘 0.5 更新 y，GPU 读回约 −0.96348590。它仍在下落。

## 一个点怎样画成小球

[交互图的着色部分](../cpp/2_Concepts_and_Techniques/particles/particles.html#sprite)可以依次切换方形覆盖区域、裁圆、法线和漫反射。法线颜色是为复习增加的观察方式。原程序在一个片元着色器中完成裁剪、法线恢复和光照。

### CUDA 写入的球心怎样交给 OpenGL

[main](../cpp/2_Concepts_and_Techniques/particles/particles.cpp#L783) 注册 GLUT 回调。窗口需要重绘时调用 [display](../cpp/2_Concepts_and_Techniques/particles/particles.cpp#L273)，未暂停就调用 `psystem->update(timestep)`。Linux 构建中，多份 C++ 文件共用 [helper_gl.h 中的 GL 函数指针](../Common/helper_gl.h#L64)。再沿以下路径看位置缓冲区。

| 时机 | 操作 | 资源归属与读写 |
| --- | --- | --- |
| 初始化 | [创建位置 VBO](../cpp/2_Concepts_and_Techniques/particles/particleSystem.cpp#L185)，[注册给 CUDA](../cpp/2_Concepts_and_Techniques/particles/particleSystem_cuda.cu#L85) | OpenGL 分配 16384 × 16 = 262144 字节，CUDA 得到资源句柄。初始位置经 [setArray](../cpp/2_Concepts_and_Techniques/particles/particleSystem.cpp#L421) 写入时会注销并重新注册 |
| 每次更新开始 | [mapGLBufferObject](../cpp/2_Concepts_and_Techniques/particles/particleSystem_cuda.cu#L98) | 映射 1 个资源，流参数为 0。`cudaGraphicsResourceGetMappedPointer` 返回本次有效的设备地址和可访问的字节数 |
| CUDA 更新 | [积分、排序、碰撞](../cpp/2_Concepts_and_Techniques/particles/particleSystem.cpp#L291) | 积分按原编号写位置 VBO，排序另做副本。碰撞写速度数组 |
| CUDA 更新结束 | [unmapGLBufferObject](../cpp/2_Concepts_and_Techniques/particles/particleSystem.cpp#L338) | 交还图形 API，旧指针停止使用。下一次映射重新取指针 |
| 绘制 | [setVertexBuffer](../cpp/2_Concepts_and_Techniques/particles/render_particles.cpp#L67) 保存 VBO 编号和数量，[绘制调用](../cpp/2_Concepts_and_Techniques/particles/render_particles.cpp#L92)读取位置与颜色 | 703 号的四个 float 从位置缓冲区偏移 `703 × 16 = 11248` 字节处开始。无需每帧把坐标拷到 CPU 再传回 |
| 销毁 | [注销后删除](../cpp/2_Concepts_and_Techniques/particles/particleSystem.cpp#L260) | CUDA 注销图形资源，OpenGL 删除缓冲区。非图形模式的独立设备分配走 `cudaFree` |

[CUDA 图形互操作的同步约定](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__INTEROP.html)保证，先前提交的图形工作完成后，映射所指定流的后续 CUDA 工作才能开始。解除映射时，该流在此之前提交的 CUDA 工作要先于后续图形工作完成。映射期间 OpenGL 不应访问这块资源。这里保护的是同一块位置缓冲区的先后读写。

### 方形点怎样有了球面光照

[显示回调](../cpp/2_Concepts_and_Techniques/particles/particles.cpp#L319)里的 `glutSolidSphere` 只绘制一个红色光标球。16384 颗小球走 [PARTICLE_SPHERES](../cpp/2_Concepts_and_Techniques/particles/render_particles.cpp#L124) 分支，提交 `glDrawArrays(GL_POINTS, 0, 16384)`。每个粒子提供一个顶点。`GL_COORD_REPLACE_ARB` 让片元获得点内部的局部 UV，这里没有采样球面贴图。

1. [顶点着色器](../cpp/2_Concepts_and_Techniques/particles/shaders.cpp#L37) 用模型视图投影矩阵生成裁剪坐标，另用观察空间距离控制点的像素边长。[窗口高度 480、垂直视角 60°](../cpp/2_Concepts_and_Techniques/particles/particles.cpp#L366)时，`pointScale ≈ 831.38`。初始视图向 z 负方向平移 3，第 50 步的 703 号离相机约 4.16683，`gl_PointSize ≈ (1/64) × 831.38 / 4.16683 ≈ 3.12` 像素。
2. [片元着色器](../cpp/2_Concepts_and_Techniques/particles/shaders.cpp#L63) 令 `x = 2u − 1`，`y = 1 − 2v`。UV 的 v 向下增加，法线的 y 向上增加。若 `x² + y² > 1` 就丢弃这个片元，否则用 `z = √(1 − x² − y²)` 得到朝向观察者的半球法线。
3. [漫反射](../cpp/2_Concepts_and_Techniques/particles/shaders.cpp#L84) 系数为 `max(0, dot(lightDir, N))`。光从右上前方照来。右上侧比圆心更亮，左下侧更暗。原程序把系数乘以[每个粒子的颜色](../cpp/2_Concepts_and_Techniques/particles/particleSystem.cpp#L215)。`N.z` 用于光照，代码没有写 `gl_FragDepth`，点覆盖的圆面仍沿用点的深度。

### 离屏实测怎样核对

在 T400、CUDA 13.2 上，原程序 `-benchmark -i=51` 完成。另用临时测试程序复用原样例的粒子系统、CUDA 核函数、渲染器和着色器，创建 EGL 离屏 OpenGL 4.6 上下文。`CONFIG_GRID` 初始化后步长 0.5，第 49、50、51 步从 GL 位置 VBO 及各设备数组读到的位置、速度、排序副本、格号和原编号与无 GL 路径逐字节一致。用回读的输入按双精度复算 4 个邻居的增量，再加碰撞前速度，三个分量与 `newVel[703]` 的最大绝对差约为 9.8×10⁻¹⁰。

第 50 步按默认相机和 640×480 视口绘制 16384 个粒子点。为单独观察片元，另在 479×479 视口中央绘制一个白色点，调整相机距离使边长约为 100 像素。以下 UV 是按目标点宽推算的取样点，数值是 `glReadPixels` 读出的 8 位红色通道。

| 取样位置 | UV | 漫反射系数约值 | 实测通道值 |
| --- | --- | ---: | ---: |
| 圆心 | (0.5, 0.5) | 0.577 | 147 |
| 右侧或上侧 | (0.75, 0.5) 或 (0.5, 0.25) | 0.788 | 201 |
| 下侧 | (0.5, 0.75) | 0.211 | 54 |
| 右上 | (0.75, 0.25) | 0.985 | 251 |
| 圆外 | (0.9, 0.1) | 丢弃 | 64，背景灰色 |

表中圆内各点的深度都是 0.228821，圆外取样点保留清屏深度 1。这个对照只运行了离屏绘制，未启动 GLUT 交互窗口。

## 游戏里的碰撞检测也会用到 CUDA 吗

和这次的粒子系统一样，游戏里的物理引擎通常先缩小候选集合，再做精确的几何检测。具体怎样分区、如何求解接触，以及在哪个处理器上执行，是可以分别选择的。

| 阶段 | 本例中第 50 步的 703 号 | 游戏物理中的对应工作 |
| --- | --- | --- |
| 粗检测（Broad Phase） | [查找 27 格](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L404)，排除自己后得到 35 颗候选 | 用包围盒、扫描与剪枝或空间层次结构筛掉不可能相交的物体 |
| 精检测（Narrow Phase） | [比较距离和半径之和](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L297)，发现 4 颗重叠 | 按碰撞形状计算距离、接触点和法线 |
| 碰撞响应（Collision Response） | [累加速度增量](../cpp/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh#L433)，只写回 703 号 | 根据接触约束、摩擦和恢复系数等更新运动状态 |

本例所有小球等大，格宽等于直径，所以每个球心只登记到一个格子就够了。换成一辆跨过几十个小格的卡车，只登记其中心并搜索周围 27 格就可能漏掉车头处的接触。可按包围盒覆盖的区域登记，或改用[扫描与剪枝](https://nvidia-omniverse.github.io/PhysX/physx/latest/docs/RigidBodyCollision.html)或[动态包围盒树](https://box2d.org/documentation/group__tree.html)等结构。

[PhysX 默认使用 CPU](https://nvidia-omniverse.github.io/PhysX/physx/latest/index.html)。在支持 CUDA 的环境中，设置好 CUDA 上下文管理器后，可在创建场景时分别启用 GPU 粗检测（`PxBroadPhaseType::eGPU`）和 GPU 刚体动力学（`PxSceneFlag::eENABLE_GPU_DYNAMICS`）。后者包括支持的接触生成和约束求解。可以混合分工，具体要看物体数量、数据在哪里、游戏逻辑何时需要结果以及同步开销。[PhysX 的 GPU 模拟选项](https://nvidia-omniverse.github.io/PhysX/physx/latest/docs/GPURigidBodies.html)

判断一款程序是否使用 CUDA 做物理计算，需要追踪物理引擎的配置和计算调用。仅凭 OpenGL 或其他图形 API 在 GPU 上画出效果无法确定。本例可以明确追到 [collideD 的核函数启动](../cpp/2_Concepts_and_Techniques/particles/particleSystem_cuda.cu#L231)，它直接使用 CUDA，没有依赖 PhysX。

## 一个像素怎样选出合并对象

[segmentationTreeThrust](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L995) 第 1/2 讲。第一轮，每个像素从上下左右选一个颜色最接近的邻居，再沿选择关系找到同一个区域的代表。下一轮，每个区域作为一个新顶点，继续选跨出区域的最小权边。这是 Borůvka 最小生成树算法在图像分割里的用法。区域编号只表达归属，不含“人”“车”这样的语义。

**阅读顺序**　[main](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L1010) 加载 RGB 图像 → [buildGraph](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L922) 在 CPU 建图 → [run](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L418) 准备内存池并在 [initalizeData](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L498) 里把三张表拷到 GPU → 循环调用 [invokeStep](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L547)。先看一轮中“选谁”和“归哪一组”，内存池的实现可略读。

### 六个像素为什么有十四条边

打开[小图交互页](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTreeThrust.html#six)，展开底部的 14 条边。所有下标从 0 开始。每个像素的 G 都是 40，B 都是 50，所以 [distance](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L910) 算出的 RGB 欧氏距离在这里正好等于 R 之差的绝对值。

```text
像素编号 v          红色分量 R         只连上下左右
0   1   2          10   12  200       0 ── 1 ── 2
3   4   5          11   14  203       │    │    │
                                      3 ── 4 ── 5
```

横向 4 对、纵向 3 对。每对都记录两个方向，因为计算 0 的候选需要 0 → 1，计算 1 的候选也需要 1 → 0。一般图像有 `W × H` 个顶点，`2 × ((W − 1) × H + (H − 1) × W)` 条有向边。

[Graph](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L197) 用三个数组存邻接关系。`vertices[v]` 是像素 v 的第一条边在数组里的下标。`edges[k]` 是第 k 条边的终点编号，`weights[k]` 是这条边的颜色距离。每个像素按上、下、左、右的顺序追加合法邻居，直接跳过越界方向。表里的竖线只是帮助分组。

```text
vertices = [0, 2, 5, 7, 9, 12]

源像素 v       0   |     1    |   2   |  3  |     4     |    5
边下标 k     0  1  | 2  3   4 | 5   6 | 7 8 | 9 10   11 | 12  13
edges        3  1  | 4  0   2 | 5   1 | 0 4 | 1  3    5 |  2   4
weights      1  2  | 2  2 188 | 3 188 | 1 3 | 2  3  189 |  3 189
flags        1  0  | 1  0   0 | 1   0 | 1 0 | 1  0    0 |  1   0
前缀胜者     3  3  | 4  0   0 | 5   5 | 0 0 | 1  1    1 |  2   2
```

例如 1 号位于首行中间，没有上邻居。它的区间是 `[vertices[1], vertices[2]) = [2, 5)`。边 2、3、4 分别连向下方 4、左边 0、右边 2。最小色差都是 2 的两个候选里，0 的编号更小，最终取 0。最后一个像素 5 没有下一个起点，源码用总边数 14 作为右边界。

### 1281 号的四条边

[原图交互页](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTreeThrust.html#pixel) 打开时正好停在并列的那一步。默认 `test.ppm` 是 1280 × 960。坐标 `(1, 1)` 是从左上数第二行第二列，编号 `1 × 1280 + 1 = 1281`，RGB 为 `(46, 50, 49)`。

- 首行两个角各有 2 条边，中间 1278 个像素各有 3 条。首行一共 `2 + 1278 × 3 + 2 = 3838` 条。
- 第二行最左边的 1280 号有 3 条。因此 `vertices[1281] = 3838 + 3 = 3841`，`vertices[1282] = 3845`。
- [启动配置](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L528) 给点和边分别安排线程。默认图的顶点核函数每块 256 个线程，`blockIdx.x = 5`、`threadIdx.x = 1` 对应 `tid = 1281`。边标记数组先清零，[markSegments](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/kernels.cuh#L71) 里这个线程只写 `flags[vertices[1281]] = 1`，即 `flags[3841] = 1`。

| 边下标 k | 标记 | 终点 | 邻居 RGB | 颜色距离 | 扫到这里的最小二元组 |
| --- | --- | --- | --- | --- | --- |
| 3841 | 1 | 上，1 | (44, 50, 50) | √5 | (√5, 1) |
| 3842 | 0 | 下，2561 | (47, 51, 50) | √3 | (√3, 2561) |
| 3843 | 0 | 左，1280 | (45, 49, 48) | √3 | (√3, 1280) |
| 3844 | 0 | 右，1282 | (46, 50, 51) | 2 | (√3, 1280) |

[thrust::inclusive_scan_by_key](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L584) 同时处理多个段。以前学过的前缀和会保留“到这里的和”，这次保留“从本段开头到这里最小的二元组”。逐行推导方便检查结果，实际由 Thrust 并行完成。

| 参数 | 这一步具体做什么 |
| --- | --- |
| `dEdgesFlags` 和结束迭代器 | 给每条边提供一个段首标记 |
| 输入 `make_zip_iterator(dWeights_, dEdges_)` | 在同一个 k 上配对 `(距离, 邻居编号)`，省去单独构造二元组数组 |
| 输出 `make_zip_iterator(dMinScannedWeights, dMinScannedEdges)` | 每个位置分别留下当前最小距离和胜出的邻居编号 |
| `greater_equal<uint>()` | 比较前一个和当前的**标记**。首轮每段至少两项，`1 ≥ 0` 和 `0 ≥ 0` 继续，`0 ≥ 1` 为假，另起一段。若一般数据存在单元素段，连续的两个 1 也会满足 `1 ≥ 1`，搬用前要重新检查这个条件 |
| `minimum<tuple<float, uint>>()` | 比较二元组，先比颜色距离，再比邻居编号。3843 号边与前一个最小值距离相等，1280 小于 2561，所以改选 1280 |

[getSuccessors](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/kernels.cuh#L101) 中的 1281 号线程读 `vertices[1282] − 1 = 3844`。这里已经包含四条边的比较结果，所以 `successors[1281] = minScannedEdges[3844] = 1280`。注意原始 `edges[3844]` 仍然是右邻居 1282。

### 直接邻居和区域代表

1280 和 2560 的 RGB 都是 `(45, 49, 48)`，相距 0，彼此选中。沿着 `1281 → 1280 → 2560 → 1280 → …` 会永远绕圈。[removeCycles](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/kernels.cuh#L122) 让互选中编号较小的 1280 指向自己。随后 [getRepresentatives](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/kernels.cuh#L145) 顺着箭头走，发现 `successors[1280] == 1280` 就能写 `representatives[1281] = 1280`。这里的代表沿用旧像素编号。

中间还有一次[普通前缀和再减一](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L626)。它累计从整个数组开头到当前位置遇到了多少个段首，把从 1 开始的段数转换成从 0 开始的起点编号。边 3841～3844 都已遇到 1282 个段首，故这四个 `startpoints[k]` 都是 1281。后面重建图时，每条边就有了明确的起点和终点。

```text
小图原编号           0  1  2  3  4  5
选中的直接邻居       3  0  5  0  1  2
解除互选之后         0  0  2  0  1  2
沿箭头找到的代表     0  0  2  0  0  2
```

小图里的 4 号最能说明区别。它选的直接邻居是 1，沿 `4 → 1 → 0 → 0` 走到代表 0。首轮形成 `{0, 1, 3, 4}` 和 `{2, 5}` 两个区域。从 [swap](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L642) 往下看，这时变量 `dSuccessors` 已经改指向整张代表表。

### 怎样核对首轮像素分组

T400、CUDA 13.2、CMake 3.26.4，下面从仓库根目录运行原例。`75` 对应这张卡的计算能力 7.5。

```bash
cmake -S cpp/2_Concepts_and_Techniques/segmentationTreeThrust -B build/segmentationTreeThrust \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/segmentationTreeThrust --target segmentationTreeThrust --parallel
(
  cd build/segmentationTreeThrust &&
  ./segmentationTreeThrust &&
  cmp level_00.ppm ref_00.ppm &&
  cmp level_09.ppm ref_09.ppm
)
```

原例正常退出，写出 10 张 PPM。[程序内置对照](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L1038) 只检查两端并允许误差。另用 `cmp` 严格比较，这两张图与对应参考文件逐字节相同。[dump](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L244) 反向导出，第一轮分区对应 `level_09.ppm`。输出用[伪彩色](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L370) 区分区域。

另用临时副本在核函数之间回读中间数组，原图 10 个文件与原例逐字节相同。独立 CPU 程序从 PPM 重建邻接关系，逐项核对首轮的边、权重、段首、分段前缀最小值、直接邻居、解环结果、起点、代表和新编号。1,228,800 个像素、4,910,720 条边都吻合，237,117 个像素有最小色差并列，形成 338,341 个区域。3 × 2 小图的 6 个像素、14 条边也全部吻合。这些中间统计来自额外回读，原例终端只显示构建耗时和导出提示。

## 怎样把像素合并成新图

`segmentationTreeThrust` 第 2/2 讲，接上[上一讲的 6 个像素](#六个像素为什么有十四条边)。从这里开始，代码要同时回答两个问题。**下一轮每个区域能和谁合并？将来画图时，每个区域覆盖哪些原始像素？** 第一个问题由新图回答，第二个问题由分割树回答。[交互回放](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTreeThrust.html#merge)可点任意一个旧像素或旧边号。

### 排序位置怎样换回原像素编号

[交换设备指针](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L642) 的 `swap(dSuccessors, dRepresentatives)` 交换两个设备指针。之后 `dSuccessors` 指向代表表，原来存直接后继的缓冲区归还内存池。`sequence` 写入旧像素编号，`sort` 按 `(代表, 旧像素号)` 排序，两列一起移动。

```text
原像素号       0  1  2  3  4  5
原代表         0  0  2  0  0  2

排序位置 tid   0  1  2  3  4  5
排序后的代表   0  0  0  0  2  2
对应旧像素号   0  1  3  4  2  5
换组标记       0  0  0  0  1  0
新区域号       0  0  0  0  1  1
```

[adjacent_difference](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L668) 传入 `not_equal_to`，相邻代表不同才记 1。首个元素没有前项，算法会把首个输入复制出来，所以另将首项清零，确保第一个新编号为 0。`inclusive_scan` 累加换组次数，得到连续编号。CPU 只需从显存[读最后一个编号再加一](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L686)便知道本轮有 2 个区域。

[getVerticesMapping](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/kernels.cuh#L84) 按旧像素号写回，便于后面的线程直接查原始边的两个端点。小图启动一个块、6 个线程，`tid = 4` 负责排序位置 4，读出旧像素 2 和新区域 1，执行 `verticesMapping[2] = 1`。旧像素 4 则由 `tid = 3` 处理。排序时把旧编号一起带上，才能保留这种对应关系。

```text
旧像素号    0  1  2  3  4  5
mapping     0  0  1  0  0  1

旧像素     0 ─ 1 │ 2        新区域     0  0 │ 1
           3 ─ 4 │ 5                   0  0 │ 1
```

### 为什么两个区域还剩四条边

[invalidateLoops](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/kernels.cuh#L166) 给每条旧边分配一个线程。线程 2 读到旧边 `1 → 4`，查表后得到 `0 → 0`。两个端点已属于同一个区域，直接把 `edges[2]` 标为 `UINT_MAX`。线程 11 读到旧边 `4 → 5`，查表得到 `0 → 1`，保留旧终点 5 供后面查表。

[calculateEdgesInfo](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/kernels.cuh#L189) 生成可排序的二元组。有效边记 `(新起点, 旧边号)`，失效边记 `(区域数 + 新起点, UINT_MAX)`。本例失效边的键是 2 或 3。[排序和 find_if](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L762) 后，第一个起点大于等于 2 的位置是 4，前四项即全部有效边。顺序按新起点和旧边号确定。

| 新边位置 | 旧边号 | 原像素方向 | 新区域方向 | 保留的权重 |
| --- | --- | --- | --- | --- |
| 0 | 4 | 1 → 2 | 0 → 1 | 188 |
| 1 | 11 | 4 → 5 | 0 → 1 | 189 |
| 2 | 6 | 2 → 1 | 1 → 0 | 188 |
| 3 | 13 | 5 → 4 | 1 → 0 | 189 |

左右分界线上有上下两处相邻像素，每处都记录两个方向。代码保留了同一对区域之间的平行边。下一轮仍能找到颜色差异最小的边界位置，无需计算区域的平均 RGB。

- [copy_if](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L775) 只看有效前缀。起点 `[0, 0, 1, 1]` 的段首标记为 `[1, 0, 1, 0]`。这里要取每组第一条边的位置，首项设为 1。对计数迭代器产生的 `[0, 1, 2, 3]` 做筛选，保留位置 `[0, 2]`。
- [makeNewEdges](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/kernels.cuh#L216) 在小图中只启动 4 个线程。线程 1 读 `survivedEdgesIDs[1] = 11`，再读 `edges[11] = 5`，查 `verticesMapping[5] = 1`，写入 `newEdges[1] = 1`。权重照抄 `weights[11] = 189`。旧边号 11 对应的工作从旧核函数的线程 11 转到新核函数的线程 1。
- [交换数组并更新计数](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L826) 后，下一轮只需看 2 个顶点、4 条边。两个区域各自比较 188 和 189，都选中权重 188 的边，相互选择后合成一个区域。

### 同一个区域为什么有两张偏移表

[分割树交互页](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTreeThrust.html#levels)里切换区域 0 和 1，分别看边和子节点。

| 数组用途 | 偏移表 | 被索引的数据 | 区域 0 的区间 |
| --- | --- | --- | --- |
| 下一轮找相邻区域 | `vertices = [0, 2]` | `edges = [1, 1, 0, 0]`，`weights = [188, 189, 188, 189]` | `[0, 2)`，两条出边都指向 1 |
| 复原这一层的成员 | `superNodesOffsets = [0, 4]` | `nodes = [0, 1, 3, 4, 2, 5]` | `[0, 4)`，包含 4 个旧像素 |

[sort_by_key](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L847) 将 `(新区域号, 旧顶点号)` 按新区域号分组。`unique_by_key_copy` 取每组开头的计数位置并丢弃键，拿到成员偏移表。排序只要求同组放在一起，表中组内顺序是本次实测值。[addLevel](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L231) 通过 [buildFromDeviceData](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L273) 把两张成员表从显存拷到主机，随后 GPU 临时数组可归还内存池。每层只保存父区域到**紧邻上一层**顶点的对应关系。

[退出判断](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L690) 在构造普通映射之前执行。如果区域数没有减少，直接结束。小图第二轮只剩一个区域，走另一个分支，保存 `offsets = [0]` 和 `nodes = [0, 1]`，随后返回。最后两个编号代表第一轮生成的两个区域。

[导出](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L244) 从最后保存的一层往回走。[dumpLevel](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTree.cu#L309) 的队列里，每一项是 `(当前要展开的节点, 选定输出层的区域号)`。往下只替换第一项，第二项一路保留到原始像素。

- 小图导出 `level_0.ppm` 时先放入 `(0, 0)` 和 `(1, 0)`，表示两个子区域都属于根 0。展开后旧像素 0、1、3、4、2、5 的第二项全部为 0，整张图只有一种颜色。
- 小图导出 `level_1.ppm` 时直接得到 `(0, 0)、(1, 0)、(3, 0)、(4, 0)、(2, 1)、(5, 1)`，左边四个像素与右边两个像素分别着色。每层开始时先保存队列长度，保证新入队的子节点留到下一层再展开。

### 原图的 1281 号去了哪里

实际首轮中，1281 号的代表是 1280，排序位置是 2014。`getVerticesMapping` 的 `tid = 2014 = 7 × 256 + 222`，读取旧像素 1281 和新区域 484，写 `mapping[1281] = 484`。原像素之前选择的边 3843 从 `1281 → 1280` 变成 `484 → 484`，于是从新图删除。右边的边 3844 从 `1281 → 1282` 变成 `484 → 485`，在新图位置 3367，仍保留距离 2。

- 新图中 484 的出边区间是 `[3364, 3370)`，目标依次为 `[0, 0, 848, 485, 1167, 848]`。
- 树中 484 的成员区间是 `[2013, 2016)`，里面只有 `[1280, 1281, 2560]` 三个像素。
- 第二轮 484 归入 176。这个新区域由 12 个第一轮区域组成，一共覆盖 46 个原像素。每一轮的编号都只在当层有效。

| 合并轮次 | 该层区域总数 | 1281 所属区域 | 该区域覆盖的原像素数 | 输出 |
| --- | ---: | ---: | ---: | --- |
| 1 | 338,341 | 484 | 3 | `level_09.ppm` |
| 2 | 79,482 | 176 | 46 | `level_08.ppm` |
| 3 | 16,693 | 0 | 76 | `level_07.ppm` |
| 4 | 3,469 | 0 | 238 | `level_06.ppm` |
| 5 | 748 | 8 | 1,741 | `level_05.ppm` |
| 6 | 150 | 2 | 3,399 | `level_04.ppm` |
| 7 | 34 | 2 | 20,307 | `level_03.ppm` |
| 8 | 7 | 0 | 58,679 | `level_02.ppm` |
| 9 | 3 | 0 | 667,872 | `level_01.ppm` |
| 10 | 1 | 0 | 1,228,800 | `level_00.ppm` |

T400、CUDA 13.2 上用临时副本在各阶段回读数组，原例的 10 张图和临时副本逐字节一致。独立程序以每轮的代表表为输入，复算两种数据的排序、换组、映射、删边、平行边顺序、出边偏移和旧权重，再检查每个子节点恰好属于一个对应区域。把归属表从原像素向上逐轮组合，按本机相同的调色顺序复算每个像素，与默认图的 10 层和小图的 2 层输出全部相符。[复现原例](#怎样核对首轮像素分组)。网页按 10 × 10 像素取一个颜色样本绘制分布，表中数量来自全图。

## 为什么随机撒点能估算圆周率

[MC_EstimatePiInlineP](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/piestimator.cu#L114) 用蒙特卡洛法把一个积分写成期望，再用很多个样本的平均值去估计期望。`InlineP` 里 P 表示伪随机，Inline 表示线程在核函数里生成点并立即使用。[离线实验](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/MC_EstimatePiInlineP.html#points)有落点、误差和线程三个视图。

想象一张面积为 1 的正方形纹理，左下角是圆心，半径为 1 的四分之一圆内填白色，其余填黑色。均匀随机取一个纹理坐标，读到的值只有 1 或 0。要估计整张图的平均亮度，可以独立取很多个位置，累计亮度再除以采样数。平均亮度就是白色的面积占比。

- 数学模型中 `X,Y` 独立且在单位区间上均匀。指示函数 `H = 1{X² + Y² < 1}` 只依赖点的位置，判定命中时用不到 π。
- `E[H] = P(H=1) = (π/4) / 1 = π/4`。令 `K = ΣHᵢ`，用 `K/N` 估计这个面积比，得到 `π̂ = 4K/N`。换成任意形状，只要能判断是否在内部，就能用外接矩形面积乘命中率估计面积。
- 推广到一般亮度函数 `f`，均匀采样时积分约等于采样区域的面积乘以 `f` 的样本均值。真实渲染中可以让每条光路贡献一个 RGB 值。像素抗锯齿、面光源软阴影、路径追踪都能用到这种思路。
- 渲染中还会按方向的重要程度分配样本。若在目标积分所用的同一测度下按概率密度 `q` 抽样，单个样本贡献为 `f(X)/q(X)`，并要保证有贡献的区域能被采到。密度选得合适能减少波动，密度很小而贡献很大时反而可能出现亮点。

**均匀为何重要。** 在交互图中用相同的随机数 `u,v` 做对照。原例取 `x=u, y=v`，10 万点命中 78438 次，估计值 3.137520。改成 `x=u²`，一半的点挤进宽度 1/4 的左侧，那里更容易命中。直接计数得到 87292 次，估计值变成 3.491680。对照积分换元 `dx=2u du`，改为每个命中点贡献 `2u` 后，本次得到 3.130133。纠偏恢复正确的期望，但单次结果仍有随机波动。后两种方式是网页使用相同样本做的教学对照，原例只实现第一种。

### 为什么样本量乘四才大约稳一倍

独立均匀采样时，一次判断是成功率 `p=π/4` 的伯努利试验。由 `H²=H` 得 `Var(H)=p(1−p)`。N 个独立样本相加，方差相加得到 `Np(1−p)`。求平均时方差除以 `N²`，最后乘 4 时方差乘 16。于是

$$
\operatorname{SD}(\widehat{\pi})=4\sqrt{\frac{p(1-p)}{N}}=\sqrt{\frac{\pi(4-\pi)}{N}}.
$$

大数定律说明样本均值的长期趋势，标准差刻画反复估计的典型波动。对固定分布且独立、有限方差的普通蒙特卡洛采样，标准差按 `1/√N` 下降。把波动压到十分之一，通常要把样本量增至一百倍。这是统计规律，单次绝对误差可以暂时变大。

[误差实验](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/MC_EstimatePiInlineP.html#spread)用原有的 `initRNG` 和 `computeValue<float>`，分别取 1234～1489 共 256 个种子。下表使用 GPU 返回的整数命中数计算 `4K/N`。各档采用相同的网格和初始状态，因此同一种子对应较长序列会包含较短序列的样本。

| 每次样本数 | 种子 1234 命中数 | 该次估计值 | 256 次样本标准差 | 独立模型理论标准差 |
| ---: | ---: | ---: | ---: | ---: |
| 100,000 | 78,438 | 3.137520 | 0.005080 | 0.005193 |
| 400,000 | 314,014 | 3.140140 | 0.002642 | 0.002597 |
| 1,600,000 | 1,256,541 | 3.141353 | 0.001289 | 0.001298 |
| 6,400,000 | 5,026,744 | 3.141715 | 0.000643 | 0.000649 |

其中 65 个种子从 10 万点加到 40 万点时单次误差增大。种子 1272 是一个例子，估计值从 3.141600 变成 3.144150。更换 float 和 double 也无法消除采样误差。这里两种 [getPoint](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/piestimator.cu#L96) 的随机数接口不同，本机 cuRAND 头文件中 XORWOW 的单精度每个坐标取一次底层输出，双精度取两次，所得点集也有变化。

### 一个线程怎样贡献七次命中

[入口](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/main.cpp#L98) 默认用 float，[参数](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/inc/test.h#L50) 为 100000 个样本、每块 128 线程、种子 1234。[test()](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/main.cpp#L232) 调用 [Test::operator()](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/test.cpp#L70)，其中的 `estimator()` 进入 [PiEstimator::operator()](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/piestimator.cu#L180)。想先看算法，可直接读 [computeValue](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/piestimator.cu#L114)。

1. [确定线程数](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/piestimator.cu#L211)。T400 有 6 个 SM，`ceil(100000/128) = 782`。超过 `2×10×6 = 120` 个块便右移一位，网格从 782 到 391、195、97，步长为 `97×128 = 12416`。这是本例选取总启动块数的经验规则，与每个 SM 同时驻留的块数有区别。
2. [设置状态](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/piestimator.cu#L52)。`curand_init(seed, tid, 0, &rngStates[tid])` 分别传种子、子序列号、子序列内偏移和状态地址。所有线程共享种子，以全局编号选择不同子序列。本机 `sizeof(curandState) = 48`，共分配 12416 份。两次核函数[按顺序提交到同一默认流](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/piestimator.cu#L293)，后者才能安全读取初始化后的状态。
3. [逐点采样](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/piestimator.cu#L128)。随机数状态复制到线程私有变量 `localState`，每次取 x、y 都推进它。本机 `curand_uniform` 返回 `(0,1]` 中的浮点数，核函数使用严格小于 1 的判定。循环中的 i 决定工作分配，实际坐标由随机数状态生成。原例只执行一次估计，末尾未把推进后的状态写回显存，复用相同初态再启动会重复先前的点。
4. [线程回放](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/MC_EstimatePiInlineP.html#thread)里选择 `tid=1281=10×128+1`。八个 i 分别为 1281、13697、26113、38529、50945、63361、75777、88193。前两次坐标约为 (0.177691, 0.295131) 和 (0.359970, 0.961131)，平方和分别为 0.118676 和 1.053350。只有第二次没命中。下一个 i 为 100609，循环结束。
5. [块内求和](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/piestimator.cu#L65)。每块动态共享内存 128×4 = 512 字节，块 10 内的线程 1 写 `sdata[1]=7`。每轮 `cg::sync(cta)` 保护下一轮对本块上一轮结果的读取。七轮折半后由块内线程 0 [写入 `results[10] = 809`](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/piestimator.cu#L162)。
6. [CPU 合计](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/piestimator.cu#L301)。只拷回 97 个无符号整数，共 388 字节，得到 78438 次命中。除以全部样本数再乘 4，得到 3.137520。返回前[释放状态和结果数组](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/piestimator.cu#L329)。`100000=8×12416+672`，前 672 个线程各取 9 个点，其余各取 8 个，所以要按总点数汇总。

### 怎样复现蒙特卡洛实验

从仓库根目录运行。T400 用计算能力 7.5。完整工具链若已经能找到 `curand_kernel.h`，直接使用下面的配置。

```bash
cmake -S cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP -B build/MC_EstimatePiInlineP \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/MC_EstimatePiInlineP --target MC_EstimatePiInlineP --parallel
build/MC_EstimatePiInlineP/MC_EstimatePiInlineP
build/MC_EstimatePiInlineP/MC_EstimatePiInlineP --seed=1272 --sims=100000
build/MC_EstimatePiInlineP/MC_EstimatePiInlineP --seed=1272 --sims=400000
```

本次 CUDA 13.2 工具链单独安装，配置时用 `"-DCMAKE_CUDA_FLAGS=-I$CURAND_INCLUDE"` 指向已有 cuRAND 10.3.2.106 头文件所在目录。构建有旧向量类型弃用警告，成功生成可执行文件。默认单精度输出 3.137520，相对误差约 0.1296%。[自检](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/test.cpp#L82)采用 1% 的相对误差容限。`main.cpp` 中 `test();` 没有接收返回的布尔值，核对时还应看终端中的误差和提示。

额外统计由临时程序调用原例核函数取得，原例终端不打印全部采样点和逐块计数。对种子 1234～1241 的 10 万点逐点回读，用 CPU 重算圆内判定和每块合计，与 GPU 的 97 份结果一致。交互图中 10、100、1000、10000 是默认运行按样本下标取前一部分的演示，原例命令行的样本数范围是 100000 到 10000000。

## 四种估算圆周率的方法

先看[采样分布与线程分工图](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineQ/MC_EstimatePiInlineQ.html#points)。四个程序都计算 `4 × 命中数 / N`。名字里的 P、Q 决定选点规则，Inline 说明点由消费它的核函数现场生成，和 C++ 是否内联函数无关。表中是 T400 默认单精度、10 万个点的结果。

| 采样规则 | 在自己的核函数里取点 | 先让 cuRAND 批量写显存 |
| --- | --- | --- |
| P，伪随机 | [InlineP](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/src/piestimator.cu#L128) 同一状态接连取两个数，78438 次命中，π ≈ 3.137520 | [P](../cpp/2_Concepts_and_Techniques/MC_EstimatePiP/src/piestimator.cu#L228) 指定种子后生成 2N 个数，78408 次命中，π ≈ 3.136320 |
| Q，Sobol 准随机 | [InlineQ](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineQ/src/piestimator.cu#L123) 每个维度各取一个数，78631 次命中，π ≈ 3.145240 | [Q](../cpp/2_Concepts_and_Techniques/MC_EstimatePiQ/src/piestimator.cu#L242) 设成二维，78546 次命中，π ≈ 3.141840 |

把正方形划成 8×8 格，批量 P 的前 64 个点有 26 格没落点，最挤的格有 4 个。批量 Q 的前 64 个点恰好每格 1 个，前 256 个每格 4 个。Sobol 用确定的顺序让点分布得更均匀。换样本数、网格或跳过一部分点后，要重新看覆盖情况。前一节独立随机试验的误差估算不能直接套在这组确定性采样上。[Sobol 序列的均衡性](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.Sobol.html)

### 批量生成的两个坐标放在哪里

[批量 P](../cpp/2_Concepts_and_Techniques/MC_EstimatePiP/src/piestimator.cu#L248) 和[批量 Q](../cpp/2_Concepts_and_Techniques/MC_EstimatePiQ/src/piestimator.cu#L264) 都在 CPU 端调用 cuRAND 主机接口，GPU 将数据写到 `d_points`。单精度数组占 `2 × 100000 × 4 = 800000` 字节。P 将一批标量的前后两半配对，Q [指定二维及默认排列](../cpp/2_Concepts_and_Techniques/MC_EstimatePiQ/src/piestimator.cu#L252)后，库按维度放好坐标。[cuRAND 主机接口与输出顺序](https://docs.nvidia.com/cuda/curand/host-api-overview.html)

```text
下标       0     1  …   99999   100000  100001  …  199999
内容      x0    x1  …  x99999       y0      y1  …  y99999
```

[两个指针](../cpp/2_Concepts_and_Techniques/MC_EstimatePiP/src/piestimator.cu#L89)相隔 N 个元素。块 10 的线程 1 从 `i=1281` 开始，读 `points[1281]` 和 `points[101281]`。下一轮两个指针都前进 12416 个元素。相邻线程分别连续读 x 和连续读 y。P 第一对约为 (0.177691, 0.046411)，上一例 InlineP 同一线程约为 (0.177691, 0.295131)。相同种子也要结合子序列分配与配对顺序理解。批量 Q [销毁生成器](../cpp/2_Concepts_and_Techniques/MC_EstimatePiQ/src/piestimator.cu#L281)后仍可读写已生成的数据，[结果拷回后](../cpp/2_Concepts_and_Techniques/MC_EstimatePiQ/src/piestimator.cu#L323)才释放点数组。

### 为什么两个 Sobol 结果不一样

[InlineQ 初始化](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineQ/src/piestimator.cu#L74)给 x、y 分别使用[两组方向向量](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineQ/src/piestimator.cu#L322)。可以把它们理解成从同一序号 k 算出两个不同坐标的两套规则。`curand_init` 的 offset 让两个维度从同一个 k 开始，[getPoint](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineQ/src/piestimator.cu#L123) 每轮各取一次。这种未扰乱的 Sobol 初始化不传随机种子。[cuRAND 设备端 Sobol 接口](https://docs.nvidia.com/cuda/curand/device-api-overview.html)

在[线程分工图](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineQ/MC_EstimatePiInlineQ.html#offset)里区分三个编号，全部从 0 起。

- `tid` 是线程号。`step=97×128=12416`，1281 号线程的 x、y 状态在 `rngStates[1281]`、`rngStates[13697]`。
- `i = tid + j × step` 是[外层循环](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineQ/src/piestimator.cu#L160)第 j 轮负责的样本下标。批量 Q 直接读取序号 i 的点。
- InlineQ 每个线程[预留](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineQ/src/piestimator.cu#L85) `ceil(100000/12416)=9` 个序号，实际第 j 轮用 `k = 9 × tid + j`。线程 1281 第一轮取 k=11529，点约为 (0.694763, 0.859192)，在圆外。批量 Q 第一轮取 k=1281，约为 (0.507324, 0.624512)，在圆内。

`100000 = 8 × 12416 + 672`。前 672 个线程各用满 9 个点，剩下的线程各用 8 个。线程 672 只取 6048～6055，第九轮 i=100000 已经越界。线程 673 从 6057 开始，6056 被跳过。每段都留足了空间，线程之间不会重复取点。

逐点对照发现，前 10 万个序号里有 10439 个未被 InlineQ 使用，改取了序号不小于 100000 的另 10439 个点。两组分别命中 8116、8201 次，差值为 `4 × 85 / 100000 = 0.003400`。下表在 T400 上成立，其他 GPU 选出的网格可能不同。

| 总点数 | 总线程数 | 每线程实际点数 | 批量 Q 命中 | InlineQ 命中 |
| --- | --- | --- | --- | --- |
| 100000 | 12416 | 8 或 9 | 78546 | 78631 |
| 100352 | 12544 | 8 | 78824 | 78824 |
| 131072 | 8192 | 16 | 102946 | 102946 |

后两行恰好能均分，序号集合完全相同，线程访问的排列顺序仍有差别。InlineQ 省去整批坐标数组，还需要两份状态和方向向量。比较显存占用时别漏掉这些分配。

## 从一个点到一条路径

[MC_SingleAsianOptionP 的三个核函数](../cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP/src/pricingengine.cu#L363)依次初始化随机状态、生成路径、计算收益。估算 π 时一个样本贡献 0 或 1。这里一个样本是 87 次观测形成的一条路径，贡献是这条路径的到期收益。[离线图可切换 1281 号线程的 8 条路径](../cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP/MC_SingleAsianOptionP.html#path)。

1. [输入参数](../cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP/src/test.cpp#L70)为初始价 40、执行价 35、年利率 0.03、年波动率 0.20。期限 1/3 年，每步 1/261 年，得到 [87 步](../cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP/src/pricingengine.cu#L328)。初始价本身不参与这 87 次平均。
2. [generatePaths](../cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP/src/pricingengine.cu#L98) 每换一条路径就令 `s=1`，继续用线程本地的随机状态。每步 [getPathStep](../cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP/src/pricingengine.cu#L63) 取一个标准正态数，通过指数得到正的涨跌倍数。每次 `s *= 倍数`，存入相对于初始价的**累计倍数**。同一条路径内后一时刻依赖前一时刻，各线程处理的不同路径可以并行。
3. `paths[t × 100000 + i]` 按时间分行，每行 10 万条路径。路径 1281 的前三次写入下标为 1281、101281、201281，值约为 1.022378、1.015856、1.011557。第 1 天的价格约为 `40 × 1.022378 = 40.8951`。第 87 天写 `paths[8601281]`。相邻线程在同一个 t 的写入地址相邻。单精度路径表占 34800000 字节。
4. [computeValue](../cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP/src/pricingengine.cu#L163) 沿同一列累加 87 个倍数，乘 40 再除 87，得到均价。默认的算术平均价格看涨期权按 `max(均价 − 35, 0)` 算到期收益。[亚式期权的均价与执行价](https://www.mathworks.com/help/fininst/pricing-asian-options.html)

| 同一线程的前三条路径 | 最后一次价格 | 87 次均价 | 到期收益 |
| --- | --- | --- | --- |
| 1281 | 49.8490 | 44.8029 | 9.8029 |
| 13697 | 32.9265 | 34.7728 | 0 |
| 26113 | 31.0369 | 37.3781 | 2.3781 |

[比较后两条](../cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP/MC_SingleAsianOptionP.html#payoff)。最后一天都低于 35，只有 26113 的均价高于 35。两条路径分别计算收益再平均，得到约 1.1891。若先合并两条路径的均价再减 35，只得到约 1.0755。这个差异来自中间的 `max`。

线程 1281 的 8 条路径收益合计约 28.75639，块 10 的结果约 5358.13。[CPU 合并 97 个块的结果](../cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP/src/pricingengine.cu#L385)，按全部 10 万条路径求平均得到约 5.223544，再乘 `exp(−0.03 × 1/3)` 折现，得到 5.17157。示例内置参考值为 5.162534，允许的绝对误差为 0.1。

### 四个示例的复现与核对

下面从仓库根目录运行，假定 CUDA 工具链能找到 cuRAND 头文件和库。分开安装时，本机另给 CMake 传入 `"-DCMAKE_CUDA_FLAGS=-I$CURAND_INCLUDE"`、`"-DCMAKE_CXX_FLAGS=-I$CURAND_INCLUDE"` 和 `"-DCUDA_curand_LIBRARY:FILEPATH=$CURAND_LIBRARY"`，分别指向头文件目录和库文件。

```bash
for name in MC_EstimatePiInlineQ MC_EstimatePiP MC_EstimatePiQ MC_SingleAsianOptionP
do
    cmake -S "cpp/2_Concepts_and_Techniques/$name" -B "build/$name" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
    cmake --build "build/$name" --target "$name" --parallel
    "build/$name/$name" --precision=single
    "build/$name/$name" --precision=double
done
for name in MC_EstimatePiInlineQ MC_EstimatePiQ
do
    "build/$name/$name" --sims=100352
    "build/$name/$name" --sims=131072
done
```

T400、CUDA 13.2、cuRAND 10.3.2.106。上文使用默认单精度。双精度按上方循环顺序得到 3.145240、3.137160、3.141840、5.16834。额外的两档点数，两个 Q 示例分别都输出 3.141901 和 3.141663。

原程序只显示汇总值。逐点数据由临时副本回读，另外用 CPU 按原顺序复算每块计数、两种精度下每条路径的均价及收益、每块小计和最后的折现。两张离线图只嵌入讲解用的样本和汇总值，打开时不需要 GPU。

## 一帧图像怎样通过 EGLStream 交接

[离线逐帧回放](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/EGLStream_CUDA_Interop.html#handoff) · [main.cpp](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/main.cpp#L58) · [cuda_producer.cpp](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_producer.cpp#L146) · [cuda_consumer.cpp](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_consumer.cpp#L46)

本例可以看作一个相机图像处理流程的简化版。用本地文件提供像素，用一次回读比对代替图像算法。两个端点都是 CUDA，主线程依次调用生产者和消费者。这个示例的 [CMakeLists.txt](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/CMakeLists.txt#L24) 编译四个 C++ 文件，链接 EGL 和 CUDA Driver API，没有用户核函数和 OpenGL 绘制。

| 对象 | 负责什么 |
| --- | --- |
| `EGLStreamKHR eglStream` | 一端提交图像帧，另一端获取和释放帧。默认 mailbox 模式下，生产过快时新的待取帧可替代旧的待取帧。 |
| `CUcontext context` | 决定当前 CPU 线程调用 CUDA Driver API 时使用哪个上下文。本例两个上下文都在 T400 的设备 0 上。 |
| `CUeglStreamConnection cudaConn` | 某一端的连接句柄。生产者和消费者各持一份，指向同一条 EGLStream。 |
| `CUstream` | CUDA 的执行流，负责相关工作的执行顺序。这里提交、获取、释放、收回的 CUDA 流参数都传 NULL。 |
| `CUgraphicsResource` 与 `CUeglFrame` | 前者是消费者取得的资源句柄，后者描述平面数、数据格式和访问入口。取得描述符本身不会把图像拷进主机数组。 |

[eglSetupExtensions](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/eglstrm_common.cpp#L51) 通过 `eglGetProcAddress` 查找[扩展函数表](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/eglstrm_common.h#L51)里的入口。用过加载 OpenGL 函数的工具可以对照这一段。[EGLStreamInit](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/eglstrm_common.cpp#L67) 找到能查询出 CUDA 编号的 EGL 设备，为它取得 `EGLDisplay`，初始化后[创建通道](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/eglstrm_common.cpp#L132)。这里没有开窗口。创建时设 `EGL_SUPPORT_REUSE_NV = EGL_FALSE`，消费者等不到新帧时不会退回上一次取得的帧。

同一个设备上创建[生产者上下文](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_producer.cpp#L359)和[消费者上下文](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_consumer.cpp#L340)。[连接时](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/main.cpp#L107)先接消费者，再接生产者。`cuCtxPushCurrent` 把指定上下文压到当前线程的栈顶，`cuCtxPopCurrent` 弹出它并恢复上一个上下文。两次切换之间只调用对应端的逻辑。[Khronos EGL_KHR_stream 规范](https://registry.khronos.org/EGL/extensions/KHR/EGL_KHR_stream.txt)

### 提交和归还一帧的顺序

先跟踪 [i=0、j=0](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/main.cpp#L174)。`i` 选择格式和存储方式，`j` 选择输入文件。第一个文件是 `cuda_yuv_f_1.yuv`。下列步骤的返回值均需检查，`CUDA_SUCCESS` 表示相应 CUDA 调用成功。

1. 生产者读文件到 `pBuff`，按[平面偏移和尺寸](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_producer.cpp#L219)将数据依次拷到三块线性显存。把三个设备指针和描述信息填进 [CUeglFrame](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_producer.cpp#L269)，用 [PresentFrame](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_producer.cpp#L314) 提交给 EGLStream。
2. 主线程切换到消费者上下文。消费者[先查询流状态](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_consumer.cpp#L64)，只有看到 `NEW_FRAME_AVAILABLE` 才执行 [AcquireFrame](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_consumer.cpp#L75)。最后的 16000 是 16000 微秒，也就是 16 毫秒的获取超时参数。此处没有循环等待新帧，也没有要求每帧固定睡 16 毫秒。
3. [GetMappedEglFrame](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_consumer.cpp#L92) 从资源句柄取回描述符。后两个 0 指定立方体贴图的面索引与 mip 层级。选取平面要看 `frame.pPitch[i]` 或 `frame.pArray[i]`。随后 `cuCtxSynchronize` 让调用线程等待当前消费者上下文中先前提交的工作完成。
4. [按 frameType 选入口](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_consumer.cpp#L109)，按测试配置选择[线性回读](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_consumer.cpp#L176)或[数组回读](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_consumer.cpp#L203)。本例为了写文件和比对才将像素拷回 CPU。实际处理时可以在这一段读设备资源，把帧的使用限制在取得与释放之间。
5. 消费者调用 [ReleaseFrame](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_consumer.cpp#L259)，结束对这份资源的使用。生产者在下一次调用 [ReturnFrame](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_producer.cpp#L295) 收回上一帧，遇到 `CUDA_ERROR_LAUNCH_TIMEOUT` 会重试。释放访问权和释放设备内存是两个操作。

**复用缓冲区时要注意原例的顺序。** 源码在下一次 `cudaProducerTest` 内先上传新数据，随后收回旧帧，再提交新帧。主线程逐帧跑完消费者后才重新进入生产者。8 次提交只显式收回了前 7 帧，最后直接[进入清理](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_producer.cpp#L453)。并发实现应先确认对应缓冲区已归还再覆盖。原例清理时先释放已提交的设备资源，再断开生产者，这一点与 [NVIDIA 对 PresentFrame 的生命周期要求](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EGL.html)冲突。实际工程要保留这些资源直到生产者断开。

### 四种图像传输与像素偏移

[主循环](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/main.cpp#L141)将像素格式和访问方式组合起来，每种配置传两帧。数值取自本机的默认输入，[交互图](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/EGLStream_CUDA_Interop.html#layout)可切换平面、访问方式和坐标。

| i | 程序标签 | 访问入口 | 每帧有效字节 |
| --- | --- | --- | --- |
| 0 | YUV / PitchLinear | 三个 `pPitch` 设备指针 | 345600 + 86400 + 86400 = 518400 |
| 1 | ARGB / PitchLinear | 一个 `pPitch` 设备指针 | 720 × 480 × 4 = 1382400 |
| 2 | YUV / BlockLinear | 三个 `pArray` 数组句柄 | 518400 |
| 3 | ARGB / BlockLinear | 一个 `pArray` 数组句柄 | 1382400 |

在第一帧取坐标 (101, 51)，下标从 0 开始。Y 平面有 720 列、480 行，每位置 1 字节。两个色度平面各有 360 列、240 行，每 2×2 个亮度样本共用一对色度。色度坐标取整得到 (50, 25)。

| 平面 | 平面内字节偏移 | 紧密排列的文件偏移 | 实测字节 |
| --- | --- | --- | --- |
| Y | 51 × 720 + 101 = 36821 | 36821 | 80 |
| 第一个色度 | 25 × 360 + 50 = 9050 | 345600 + 9050 = 354650 | 157 |
| 第二个色度 | 9050 | 432000 + 9050 = 441050 | 111 |

[读取函数](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_producer.cpp#L63)将两个色度缓冲依次命名为 V、U，帧描述使用 `CU_EGL_COLOR_FORMAT_YUV420_PLANAR`。本测试比较原始字节，无法由此验证色彩显示和通道解释是否正确。文件是一段连续数据，三个设备平面各自分配，访问各平面指针时只加平面内偏移。

Pitch 是线性布局下相邻两行起点的字节距离。若行尾有额外填充，应按实际 pitch 寻址。CUDA array 要通过数组接口访问，不能把文件字节偏移直接加到句柄上。ARGB 有 720 个像素、每行 2880 个有效字节。原例将 2880 也用于 [CUeglFrame.width](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_producer.cpp#L277) 和[四通道数组的宽度](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_producer.cpp#L397)。这处单位问题已有[上游讨论 #475](https://github.com/NVIDIA/cuda-samples/issues/475)。回读看到的 width 值不等于这张图的像素宽度。

### 怎样确认帧传输正确

在仓库根目录构建。需要 Linux、CUDA Driver 和 EGL 开发文件，假设 CMake 3.20 以上及 CUDA Toolkit 已配置在 PATH 中。本机为 T400，计算能力 7.5。用临时工作目录避免覆盖已有的 `cuda_out1.yuv`、`cuda_out2.yuv`。

```bash
sample=EGLStream_CUDA_Interop
src="cpp/2_Concepts_and_Techniques/$sample"
cmake -S "$src" -B "build/$sample" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build "build/$sample" --target "$sample" --parallel
exe="$PWD/build/$sample/$sample"
run_dir="$(mktemp -d)"
cp "$src"/cuda_{f,yuv_f}_{1,2}.yuv "$run_dir/"
(
    cd "$run_dir" || exit 1
    "$exe" > run.log 2>&1 && cat run.log &&
    test "$(grep -c '^Frame check Passed' run.log)" -eq 8 &&
    ! grep -q FAILED run.log &&
    cmp cuda_f_1.yuv cuda_out1.yuv && cmp cuda_f_2.yuv cuda_out2.yuv
)
```

上面两个 `cmp` 只检查最后一轮。原例每轮都会重用[两个输出文件名](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_consumer.cpp#L360)，[校验时](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/cuda_consumer.cpp#L236)允许匹配任一输入。本机用临时副本为每次传输单独命名，8 份输出各自与对应输入逐字节相同。

另在临时测试里逐次改变某一帧首平面的 1 个字节，覆盖全部 8 个位置。原例打印单帧失败，却仍能在 [main 末尾](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/main.cpp#L252)打印 PASSED 并返回 0。[独立上游修复 PR #497](https://github.com/NVIDIA/cuda-samples/pull/497) 保留原有匹配规则，先释放帧，再把不匹配传给调用方并以失败码退出。修复版正常输入 8 帧通过，8 次异常测试均释放出错帧并返回 1。个人学习分支保留原始执行逻辑。

### EGL、Mesa 和 Linux 图像共享

桌面 OpenGL 和 OpenGL ES 都能用 EGL 创建上下文，X11 下还可用 GLX。`eglBindAPI` 选择创建哪类上下文，`eglMakeCurrent` 建立线程绑定，`glDraw*` 由当前上下文对应的 GL 实现处理。[EGL 1.5 规范](https://registry.khronos.org/EGL/specs/eglspec.1.5.pdf) · [libglvnd 分派机制](https://github.com/NVIDIA/libglvnd/blob/master/README.md)

[Mesa](https://docs.mesa3d.org/egl.html) 同时提供 EGL、GL、GLES 等实现，厂商也可提供自己的库。按本例的[设备选择过程](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/eglstrm_common.cpp#L93)另做离屏测试，在同一个 NVIDIA EGLDisplay 上分别创建了桌面 GL 4.6 和 ES 3.2 上下文，渲染器均为 T400。另一可初始化的 Mesa 设备返回 llvmpipe 软件渲染。`eglQueryString(dpy, EGL_VENDOR)` 给出 EGL 实现，绑定上下文后 `glGetString(GL_RENDERER)` 给出渲染器。

从 ISP 输出跟到显示，可先读 [Linux 图像缓冲交换](https://docs.kernel.org/userspace-api/dma-buf-alloc-exchange.html)。[dma-buf](https://docs.kernel.org/driver-api/dma-buf.html) 跨子系统共享底层存储。GEM handle 属于某个 DRM 打开文件的句柄空间，[PRIME](https://docs.kernel.org/gpu/drm-uapi.html) 把 dma-buf fd 与 GEM handle 对接。分配可以来自 [V4L2 的 MMAP 缓冲池](https://docs.kernel.org/userspace-api/media/v4l/vidioc-expbuf.html)、[DMA-BUF heaps](https://docs.kernel.org/userspace-api/dma-buf-heaps.html) 或图形分配器。V4L2 若接收外部分配的缓冲区，走 [V4L2_MEMORY_DMABUF](https://docs.kernel.org/userspace-api/media/v4l/dmabuf.html)。

- 若 KMS plane 能直接扫描该布局，应用在显示 DRM fd 上调用 `drmPrimeFDToHandle`，再用 `drmModeAddFB2` 或带 modifier 的版本得到 fb_id，提交到 plane 的 FB_ID。该路径可以跳过 GPU 绘制和 EGL。
- 若要用着色器处理图像，按 [EGL_EXT_image_dma_buf_import](https://registry.khronos.org/EGL/extensions/EXT/EGL_EXT_image_dma_buf_import.txt) 创建 EGLImage，再绑定到 GL 可用的纹理。fd 之外还要知道宽高、DRM FourCC、各平面 fd、offset、pitch 以及适用的 modifier。图像平面数与 fd 数量可以不同。
- 本机 NVIDIA EGL 公布了 13 个 NV12 modifier，线性布局返回 `external_only = EGL_TRUE`，对应 `GL_TEXTURE_EXTERNAL_OES`。这是[能力枚举](https://registry.khronos.org/EGL/extensions/EXT/EGL_EXT_image_dma_buf_import_modifiers.txt)，未接入实际 ISP 缓冲进行导入或显示测试。
- 缓冲区何时能重用取决于同步。单路直显从 A 翻到 B，翻转完成后，若没有其他使用者，能归还给采集队列的是旧的 A。B 还在扫描输出。[KMS 同步](https://docs.kernel.org/gpu/drm-kms.html)

**用同一个坐标对照 NV12。** 假设 ISP 输出 1920×1080 的线性 8 位 NV12，两个平面紧密排在同一份 dma-buf 中，没有额外对齐。导入 EGLImage 时两组平面属性可填写同一个 fd。创建 DRM framebuffer 时，两项 handles 也可填写同一个导入后的 GEM handle。下表是布局推算，真实设备以协商的 stride、偏移与 modifier 为准。

| 平面 | 起始字节 | 每行字节与行数 | 亮度坐标 (101, 51) 对应的缓冲区偏移 |
| --- | --- | --- | --- |
| Y | 0 | 1920 × 1080 | 51 × 1920 + 101 = 98021 |
| 交织 UV | 2073600 | 1920 × 540 | 2073600 + 25 × 1920 + 50 × 2 = 2121700，U 和 V 相邻 |

UV 每行有 960 对样本，每对占 2 字节，整帧共 3110400 字节。对照上面的三平面例子，色度坐标还是 (50, 25)，这里的 U 和 V 放在同一行相邻的两个字节。帧的平面数、底层分配数和传入的不同 fd 数要分别确认。

同为文件描述符，下一例的 [eglGetStreamFileDescriptorKHR](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/main.cpp#L182) 导出的是 [EGLStream 通道](https://registry.khronos.org/EGL/extensions/KHR/EGL_KHR_stream_cross_process_fd.txt)。第 3 章 [dmabufInterop](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L123) 导出的是共享存储。sync_file fd 则关联同步栅栏。

## 两个进程如何共用一条 EGLStream

[交互回放](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/EGLStream_CUDA_CrossGPU.html#ipc) · [消费者入口](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/main.cpp#L124) · [生产者入口](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/main.cpp#L271) · [两端的核函数](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/kernel.cu#L101)

这一例仍然是 CUDA 生产、CUDA 消费。上一例的两个上下文由一个线程切换，本例是两个进程，各自有 CUDA 上下文、执行流、EGL 句柄和文件描述符表。默认两端用同一块 GPU。下面的数字来自一次 T400 运行。

### 为什么消费者先发 FD

1. 最先进入 [main](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/main.cpp#L88) 的进程默认是消费者。它[创建 EGLStream](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/eglstrm_common.cpp#L160)，[请求 FIFO 长度 5](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/eglstrm_common.cpp#L81)，并禁止重用旧帧。再调用 [launchProducer](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/helper.h#L215)，用同一个可执行文件加 `-proctype prod` 和 socket 路径启动后台生产者。路径带有消费者的 PID。
2. 生产者[监听并 accept](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/eglstrm_common.cpp#L383)，消费者[主动 connect](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/eglstrm_common.cpp#L285)。生产者拿到连接 socket 后会关闭监听 socket。谁先执行、谁监听、谁生产图像是三个独立问题。
3. 消费者在连接 CUDA 消费端之前，先[导出 EGLStream fd](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/main.cpp#L182)。[KHR 跨进程扩展](https://registry.khronos.org/EGL/extensions/KHR/EGL_KHR_stream_cross_process_fd.txt)要求这时流处于 `CREATED`，同一条流最多导出一次。随后消费者通过 [sendmsg](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/eglstrm_common.cpp#L348) 传递该 fd。
4. 生产者用 [recvmsg](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/eglstrm_common.cpp#L464) 取得跨进程引用，再[导入 EGLStream 并关闭收到的 fd](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/eglstrm_common.cpp#L253)。两个进程持有各自可用的 EGLStreamKHR 句柄，都指向同一条流。关闭用于导入的 fd 后，这条流仍然有效。消费者在[处理完帧后](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/main.cpp#L244)关闭自己导出的 fd。
5. 发送之后，两端可以独立向前执行。生产者导入和[消费者接入](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/main.cpp#L203)的先后不固定。生产者[等到 CONNECTING](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/main.cpp#L339)，确认消费者已接入，再连生产端。

| 本次跟踪的对象 | 消费者进程 | 生产者进程 |
| --- | --- | --- |
| 应用建立的 Unix 域 socket | `send_fd = 45` | `listen_fd = 20`，`accept` 返回 `connect_fd = 21`，随后关闭监听用的 20 |
| 通过该连接传递的 EGLStream fd | `fileDescriptor = 47` | 接收端新分配的 `fileDescriptor = 20`，复用了已经空出的编号 |

`msg_iov` 里只有 1 字节的 `x`。`msg_control` 里用 `SOL_SOCKET / SCM_RIGHTS` 指明要传的对象。[Linux unix(7)](https://manpages.debian.org/bookworm/manpages/unix.7.en.html) 说明这种传递相当于在另一个进程中复制一个描述符。直接发整数 47，接收方得到的只是数值，内核不会为它安装新的描述符。跟踪中两端的 47 与 20 对应同一个内核文件对象，和通信使用的 45 与 21 分开。

对照 [ISP 和 DRM 图像共享](#eglmesa-和-linux-图像共享)，dma-buf fd 可用同样的机制跨进程传递，接收端再导入存储。本例将 fd 交给 `eglCreateStreamFromFileDescriptorKHR`，只需建一次通道，后续 20 帧由 EGLStream 交接。仅凭 socket 的载荷大小无法判断驱动内部是否复制过图像。

### 一块缓冲区里的三次写入

[生产者](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/cuda_producer.cpp#L269)用 1 填充主机暂存区，再拷到两份线性显存 `cudaPtr` 和 `cudaPtr1`，下文分别叫 A、B。每份都有自己的 [CUeglFrame](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/cuda_producer.cpp#L56)。默认宽高 8192×8192，ARGB 每像素 4 字节，行距 32768 字节，一帧为 268435456 字节，即 256 MiB。

[生产者每轮](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/main.cpp#L371)先提交 A、B，再收回两帧。[消费者每轮](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/main.cpp#L211)执行两次获取、处理和释放。每轮两帧共用同一个 j，10 轮一共 20 帧。FIFO 长度 5 表示待取帧的队列容量，与生产者分配两份存储是分开的。[KHR FIFO 规范](https://registry.khronos.org/EGL/extensions/KHR/EGL_KHR_stream_fifo.txt)

仍然跟踪上例的 (101, 51)，这次只看这个像素在内存中的首字节。两端调用 filter 时把每行的字节数传进名为 width 的参数。核函数的 `char *` 加 1 就偏移 1 字节。[写入线程](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/kernel.cu#L84)的地址和启动规模都可以算出来。

```text
像素首字节偏移 = 51 × 32768 + 101 × 4 = 1671572
线程下标       = blockIdx.x × 1024 + threadIdx.x
               = 1632 × 1024 + 404 = 1671572
默认每次启动   = 268435456 / 1024 = 262144 个 block
```

在同卡模式下，每端都在自己的 CUDA 执行流里先启动检查核函数，再启动写入核函数。按 [INIT_DATA、PROD_DATA、CONS_DATA](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/eglstrm_common.h#L89) 得到下面的变化。表中取单卡运行的实测值，[切换 20 帧](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/EGLStream_CUDA_CrossGPU.html#byte)可查看各轮。

| 轮次 | 提交前检查 | 生产者写入 | 消费者检查后写入 | 生产者收回并检查后写入 |
| --- | --- | --- | --- | --- |
| j = 0 | 1 | 7 | 4 | 2 |
| j = 1 | 2 | 8 | 5 | 3 |
| j = 9 | 10 | 16 | 13 | 11 |
| 每轮的 A 和 B | 1 + j | 7 + j | 4 + j | 2 + j |

- [生产者](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/cuda_producer.cpp#L127)在 `prodCudaStream` 上排入检查和写入，再用同一流提交。第一次期望读到初始化的 1，然后写入 7。
- [消费者](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/cuda_consumer.cpp#L109)先轮询新帧状态，再 Acquire，拿到 `pPitch[0]`。在 `consCudaStream` 读 7、写 4、[释放帧](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/cuda_consumer.cpp#L188)。16000 微秒是 Acquire 的参数，前面轮询花的时间另算。
- [生产者收回帧](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/cuda_producer.cpp#L175)时对超时重试，在生产端流上检查 4，写回 2。[文件作用域的 flag](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/cuda_producer.cpp#L156) 初值是 0，第一次收回时将 `cudaPresentReturnData` 从 1 加到 2，第二次收回沿用 2。每轮只递增一次。提交函数里用于计时的同名局部变量与它无关。

原例在调用 ReturnFrame 前先记住参数里的指针，之后用这个指针做校验。临时副本记录了 20 次实际归还的设备地址，逐次与预期相符。两块缓冲区值相同，仅比对内容不能证明地址对应。在两端分别额外同步和回读上面这个字节，20 帧共 60 次写入前后均与公式相符，两个进程各自的错误计数均为 0。额外同步会改变时序，不能用它衡量性能。

### 怎样验证跨进程和跨设备

从仓库根目录构建。启动时要进入生成的可执行文件目录，后台进程命令使用相对路径 `./EGLStream_CUDA_CrossGPU`。

```bash
sample=EGLStream_CUDA_CrossGPU
cmake -S "cpp/2_Concepts_and_Techniques/$sample" -B "build/$sample" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build "build/$sample" --target "$sample" --parallel
(
    cd "build/$sample" || exit 1
    trace="$(mktemp)"
    strace -f -yy -s 160 -o "$trace" -e trace=execve,sendmsg,recvmsg,exit_group "./$sample" -v
    grep -E 'iov_base="x"|exit_group|execve\("\./EGLStream_' "$trace"
    "./$sample" -crossdev
)
```

在 T400 上原版默认参数运行时，两个进程都使用 GPU 0，退出码都是 0。正常路径直接到 [main 末尾](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/main.cpp#L435)，不会走到 `DoneCons` 中的 PASSED。程序把生产者放在后台，单看前台退出码不能证明生产者也成功。

`-crossdev` 的目标是集显生产、独显消费。[参数解析](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/helper.h#L122)先检查有无 CUDA 集成 GPU。随后 EGL 选择代码让[消费者取首个可用设备](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/eglstrm_common.cpp#L118)，[生产者在跨卡时取第二个](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/eglstrm_common.cpp#L200)，依赖枚举次序。T400 这次打印 `Waiving the execution` 并以 0 退出，未执行跨卡传输。

[NVIDIA CUDA EGL 接口](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EGL.html)指出 iGPU 与 dGPU 间使用 PITCH，ARRAY 不支持。按[示例的跨卡分支](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/kernel.cu#L109)，生产者会跳过旧值检查，仍然执行写入。Return 说明缓冲区可收回，并不保证消费者修改过的像素已复制回原 GPU。

**自定义参数的复现。** [原版 launchProducer](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/helper.h#L223) 遗漏 `-n`、`-width`、`-height`。消费者跑 11 轮时生产者仍跑 10 轮，第 11 轮获取失败。指定 720×480 时，生产者依然按 8192×8192 校验，发现未改写的字节。独立的[上游 PR #498](https://github.com/NVIDIA/cuda-samples/pull/498)传递这三项参数，在 T400 上验证了默认、1 轮、11 轮、720×480 和两组组合参数。学习分支保留原例，复习时先按默认参数运行。

## 嵌入式 Linux 从一帧像素看图形栈

[切换 ISP 直显、CPU 写色条、GLES、Vulkan 和离屏回读](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/EGLStream_CUDA_CrossGPU.html#linux) · [回顾 dma-buf、GEM 与 NV12 偏移](#eglmesa-和-linux-图像共享)

先分开找三个动作。谁分配目标？谁向它写像素？谁让显示控制器读取它？一个进程可以包办所有动作，也可以由 ISP、应用和 Wayland 合成器分工。

| 部分 | 哪件事归它管 | 读代码时先找 |
| --- | --- | --- |
| OpenGL ES、Vulkan | 应用描述图元、资源、管线和着色器，两套 API 各有实现 | `glDrawArrays`，`vkCmdDraw` 和 `vkQueueSubmit` |
| [EGL](https://www.khronos.org/egl/) | 在特定平台上选择配置，创建 GL 或 GLES 上下文及表面，绑定线程，交换缓冲，还提供图像和同步互操作 | `eglMakeCurrent` 把上下文与读写表面绑定到调用线程 |
| [Vulkan WSI](https://docs.vulkan.org/guide/latest/wsi.html) | 管理窗口等呈现目标与交换链 | `VkSurfaceKHR`、`VkSwapchainKHR`、`vkQueuePresentKHR` |
| [Mesa](https://docs.mesa3d.org/sourcetree.html) | 一组用户态图形实现，包含 API 入口、状态跟踪、编译器、硬件与软件驱动、EGL、GBM 等组件 | 确认使用 Mesa 还是厂商实现，不能只凭链接的库名判断 |
| [Gallium](https://docs.mesa3d.org/gallium/intro.html) | Mesa 内部的驱动接口。状态跟踪器把 GL 语义交给实现这些接口的驱动 | `pipe_screen` 管设备能力和资源创建，`pipe_context` 管一组状态、绘制和提交操作，`pipe_resource` 表示纹理或缓冲等资源 |
| [GBM](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/gbm/main/gbm.c#L489) | 从 DRM fd 建立设备对象，创建、导入、映射或导出缓冲区，提供可与 EGL 配合的 surface | `gbm_device`、`gbm_bo`、`gbm_surface` |
| [DRM](https://docs.kernel.org/gpu/drm-uapi.html) 与 [KMS](https://docs.kernel.org/gpu/drm-kms.html) | 内核图形子系统与其中的显示配置接口。libdrm 是用户态调用封装 | GPU 作业提交与显示 atomic commit 分开查 |

**EGL 与 GLES 是两组配合使用的入口。** 用 [GBM 平台扩展](https://registry.khronos.org/EGL/extensions/KHR/EGL_KHR_platform_gbm.txt)时，`gbm_device` 为 EGL 提供原生显示对象，`gbm_surface` 可用来创建 EGL 窗口表面。EGL 也可直接对接 Wayland、X11 或设备平台。上下文绑定后，GL 命令按当前上下文分派，无需每次 draw 再调用 EGL。上一例中 [EGLStream](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/eglstrm_common.cpp#L132) 的两端都是 CUDA，也能完全不建 GLES 上下文。

**Vulkan 通常走独立的用户态驱动。** [Vulkan Loader](https://github.com/KhronosGroup/Vulkan-Loader/blob/main/docs/LoaderInterfaceArchitecture.md) 负责发现和分派给安装的驱动，应用用命令缓冲区记录绘制，提交队列处理。需要呈现才涉及 WSI，离屏任务可以只有 VkImage。Mesa 也有不同组合，例如 [Zink](https://docs.mesa3d.org/drivers/zink.html) 接收 Gallium 操作并发出 Vulkan 调用。看到 Vulkan 位于 GL 下面时，先看它是否属于这种翻译路径。

**GLFW 是可选的窗口库。** GLES 就是 OpenGL ES。桌面 OpenGL 和 GLES 都可以用 EGL 建上下文，选择哪套 API 要看驱动和应用需求，和 x86、ARM 没有一一对应关系。使用 [GLFW 的 EGL 路径](https://www.glfw.org/docs/latest/window_guide.html#window_hints_ctx)时，应用调 `glfwMakeContextCurrent`，GLFW 在内部调用 `eglMakeCurrent`。嵌入式 Linux 上也可以自己调用 EGL 绑定上下文，再直接用 `glDrawArrays` 发出绘制。GLFW 独立于 Mesa，换成 Vulkan 时仍能用它创建窗口和表面。

### 同一个三角形怎样走到 Adreno

下面对照 **Mesa 25.2.8、Adreno 6xx、Linux msm DRM** 的一条普通非索引绘制路径。已核对源码，省略可选的线程分派和状态转换。不同 SoC、内核接口与厂商库会有其他实现。[Freedreno 和 Turnip 的硬件背景](https://docs.mesa3d.org/drivers/freedreno.html)

| 跟踪位置 | GLES 与 Freedreno | Vulkan 与 Turnip |
| --- | --- | --- |
| 应用输入 | `glDrawArrays(GL_TRIANGLES, 0, 3)` | 管线选三角形列表，`vkCmdDraw(cmd, 3, 1, 0, 0)` |
| 入口 | [_mesa_DrawArrays](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/mesa/main/draw.c#L1369) 取当前上下文，检查参数，整理起点 0、数量 3、实例数 1 | [tu_CmdDraw](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/freedreno/vulkan/tu_cmd_buffer.cc#L7065) 取得传入的命令缓冲区和其中的绘制命令流 |
| 用户态分工 | [准备绘制状态](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/mesa/main/draw.c#L1176) → [st_draw_gallium](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/mesa/state_tracker/st_draw.c#L114) → [cso_draw_vbo](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/gallium/auxiliary/cso_cache/cso_context.h#L224) → [pipe_context.draw_vbo](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/gallium/include/pipe/p_context.h#L162) → [fd_draw_vbo](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/gallium/drivers/freedreno/freedreno_draw.c#L296) | Turnip 直接记录 Adreno 绘制命令。着色器编译还有 [SPIR-V 到 NIR](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/freedreno/vulkan/tu_shader.cc#L39) 等步骤。NIR 是着色器中间表示，与 Gallium 的驱动接口分工不同 |
| GPU 命令 | [fd6_draw.cc](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/gallium/drivers/freedreno/a6xx/fd6_draw.cc#L182) 普通直接绘制分支写入 `CP_DRAW_INDX_OFFSET`，实例数 1，顶点数 3 | [tu_cmd_buffer.cc](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/freedreno/vulkan/tu_cmd_buffer.cc#L7078) 写入同一类命令、实例数与顶点数 |
| 批量提交 | [Freedreno 的 msm 提交实现之一](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/freedreno/drm/msm/msm_ringbuffer_sp.c#L132) | [Turnip 的 msm 提交](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/freedreno/vulkan/tu_knl_drm_msm.cc#L954) |

两端均能走到 [DRM_IOCTL_MSM_GEM_SUBMIT](https://codebrowser.dev/linux/linux/include/uapi/drm/msm_drm.h.html) 和[内核 msm_gem_submit.c](https://codebrowser.dev/linux/linux/drivers/gpu/drm/msm/msm_gem_submit.c.html)。用户态驱动会合并多条绘制命令，不能按 draw 次数推算 ioctl 次数。命令处理器读取绘制包，着色器处理器执行编译后的程序。包名里的 INDX 也可用于自动生成索引的非索引绘制。配置显示 plane 的寄存器属于另一条 KMS 路径。

### GBM 用例究竟测到了什么

1. **只分配与共享。** `gbm_bo_create` 返回 BO，支持导出时 [gbm_bo_get_fd](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/gbm/main/gbm.c#L336) 每次返回一个需要关闭的新 fd。`GBM_BO_USE_RENDERING` 声明用途。此时没有发出画三角形的命令。GBM 允许不同后端，例如 [NVIDIA 提供的 GBM 后端](https://download.nvidia.com/XFree86/Linux-x86_64/570.124.04/README/gbm.html)。
2. **CPU 写色条，KMS 扫描。** 在允许 CPU 映射和显示读取的 BO 上，[gbm_bo_map](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/gbm/main/gbm.c#L615) 返回 CPU 地址和映射行距，按它写入再 unmap。KMS 登记的是实际 BO 的格式、行距、偏移、modifier，映射可能经过暂存。若 GBM 和 KMS 使用不同的 DRM 打开文件，需要通过 dma-buf / PRIME 在目标 fd 上取得 GEM handle。直接分配的 BO 用完销毁。
3. **ISP 输出 NV12，KMS 直显。** V4L2 导出 dma-buf，或接收外部分配的 dma-buf。若目标 plane 支持这个格式、布局、缩放和色彩要求，就可以使用它直接扫描。此时 GBM、EGL、GLES 和 Vulkan 均可省略。若视频和 UI 能分别占用两个硬件 plane，也可能直接叠加。
4. **GLES 渲染到 GBM，应用自己提交 KMS。** 相机输入可经 EGLImage 导入纹理。输出是另一组供渲染和显示的 BO。画完后 [eglSwapBuffers 的 GBM 平台实现](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/egl/drivers/dri2/platform_drm.c#L312) 交接前后缓冲。随后 [gbm_surface_lock_front_buffer](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/gbm/main/gbm.c#L749) 取得要呈现的 BO，应用登记或查找 fb_id，提交 `drmModeAtomicCommit`。锁住 BO 只阻止复用，仍要处理渲染完成同步。参考 [kmscube 的实际顺序](https://sources.debian.org/src/kmscube/0.0.0~git20210103-1/drm-atomic.c/)。
5. **Wayland 窗口。** GLES 经 EGL 交换缓冲，Vulkan 经 WSI 请求呈现。最终由 [Wayland 合成器](https://wayland.freedesktop.org/docs/book/Architecture.html) 选择合成、硬件 plane 或直接扫描，并提交 KMS。客户端通常没有显示控制权。

`/dev/dri/renderD*` 可供渲染，不能设置显示模式。直接操作显示通常使用具有相应控制权的 `/dev/dri/card*`。同一 SoC 上 GPU 和显示控制器可能由不同 DRM 设备驱动。单路显示从 A 切换到 B 时，先保证 B 写完，例如 plane 的 IN_FENCE_FD 指向渲染完成栅栏。切换生效后，若没有别的读者，再用 [gbm_surface_release_buffer](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/gbm/main/gbm.c#L767) 归还旧的 A。B 仍在扫描。

### 同一份 GLES 离屏程序的两种实现

本机用临时程序从 EGL 设备平台建 720×480 pbuffer，绑定 GLES 上下文，清成蓝色。顶点着色器把 (-1,-1)、(1,-1)、(-1,1) 直接输出到裁剪空间，片段着色器写红色。执行 `glDrawArrays(GL_TRIANGLES, 0, 3)` 后，以 GL 左下角为原点，用 `glReadPixels` 读两点。

| EGL_VENDOR | GL_RENDERER | (101, 51) 的 RGBA | (600, 400) 的 RGBA |
| --- | --- | --- | --- |
| NVIDIA | T400 | (255, 0, 0, 255) | (0, 0, 255, 255) |
| Mesa Project | llvmpipe，CPU 软件渲染 | (255, 0, 0, 255) | (0, 0, 255, 255) |

两个可用实现均报告 EGL 1.5 和 GLES 3.2。另一个枚举到的 EGL 设备初始化失败。本次会话没有打开 DRM 节点的权限，GBM 测试停在打开设备，未实测 BO 分配、KMS 上屏或 Adreno 路径。

## 第 3 章哪些值得精读

[第 3 章索引](README.md#3_cuda_features)共 28 例。目录按主题分类。线程和 warp 分工、访存和数据复用、同步与依赖、CPU 和 GPU 的任务提交依然是基础。第 3 章里有 5 例围绕图、5 例围绕 Tensor Core、5 例围绕动态并行。同组优先精读一例再比较差异。[CUDA 最佳实践](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)

以下百分比按本仓库的学习目标估计投入，以 `reduction` 为 100% 参照，不代表实际项目使用率或预计加速比。

| 建议投入 | 重点看哪一例 | 要能说清的问题 |
| --- | --- | --- |
| 100% | [cudaTensorCoreGemm](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L716) | 从线性层读到 warp 共同执行的矩阵乘加，再追到 PTX 与 SASS。其余精度先看差异。 |
| 95% | [simpleCudaGraphs 流捕获](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu#L76) 与 [显式建图](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_explicit.cu#L97) | 把输入拷贝、两级归约、结果回读和主机回调连起来，何时记录、实例化和重复提交？ |
| 95% | [dmabufInterop](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L123) | 此处导出的是页对齐的锁页主机内存，和 EGLStream 的 fd 有何区别？ |
| 90% | [memMapIPCDrv](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L206) 和 [ptxjit](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L157) | 跨进程共享分配时各自怎么映射？驱动怎样链接 PTX？ |
| 90% | [globalToShmemAsyncCopy](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L154) | 分别追踪下一块数据的搬运与当前块的计算。 |
| 70%～80% | [jacobiCudaGraphs](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L407) 和 [warpAggregatedAtomicsCG](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L50) | 原图参数变化了怎样复用？同一个 warp 可以怎样减少原子更新？ |
| 30%～50% 起步 | 动态并行先读 [cdpSimplePrint](../cpp/3_CUDA_Features/cdpSimplePrint/)，其余递归算法与专用硬件示例按需回看 | 先认出谁启动了子任务、依赖什么设备条件，暂时跳过重复算法的实现细节。 |

[CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) 适合多次提交相似的工作流，尤其是大量短核函数的启动开销已经可见时。图本身不会改写归约算法。T400 的计算能力为 7.5，部分示例有更高硬件门槛，例如 [BF16 示例](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L845) 要求 SM 8.0。可先读思路。本章的第一组实测见下方流捕获笔记。

## 同一张图为什么能算出不同的和

[离线回放捕获、实例化和六次启动](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs.html) · [主程序](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu#L163) · [流捕获](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu#L76) · [两级归约与回调](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs.cuh#L57)

对照 `reduction`，这次多学一层。前面关心单个核函数内部谁负责相加，这里关心 CPU 能否把前后两次拷贝、两次归约和一次回调一起提交。图的节点表示操作，边表示依赖。这个例子只有一条链，后一步依赖前一步完成。

| 从左到右依次完成 | 本轮读写 | 线程和数据量 |
| --- | --- | --- |
| [H2D](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu#L80) | 锁页主机内存 `inputVec_h` → 显存 `inputVec_d` | `1 << 24` 个 float，64 MiB。`cudaMemcpyDefault` 根据指针推断方向 |
| [reduce](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs.cuh#L81) | `inputVec_d` → `outputVec_d` | 512 块，每块 512 线程。每块写一个 double，共 4 KiB |
| [reduceFinal](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs.cuh#L111) | `outputVec_d` → `result_d[0]` | 1 块 512 线程，每线程读一个块和，最后由 0 号线程写 8 字节 |
| [D2H](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu#L89) | `result_d` → CPU 变量 `result_h` | 回传 1 个 double，8 字节 |
| [主机回调](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs.cuh#L57) | `hostFnData.data` 指向 `result_h` | CPU 读取、打印后把该变量清零。后续查看这个变量会看到 0 |

### 哪些语句会被反复执行

1. [捕获](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu#L76)。对 `stream1` 调用 `cudaStreamBeginCapture`，提交到它的五项操作会记录下来。`cudaStreamCaptureModeGlobal` 约束捕获期间其他线程也可能发出的不安全调用，不会把所有流自动录进去。`hostFnData.data = &result_h` 这种普通的 CPU 赋值当场执行。`cudaLaunchHostFunc` 在这里登记回调，回调函数本身到执行时才运行。
2. [结束捕获与实例化](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu#L103)。`cudaStreamEndCapture` 写出描述节点和依赖的 `cudaGraph_t`。`cudaGraphInstantiate` 校验并准备可执行的 `cudaGraphExec_t`。这里各个 CUDA API 的返回值是状态码，对象通过输出参数写回。此时尚未求和。
3. [提交](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu#L132)。每轮 CPU 先填数据，再用 `cudaGraphLaunch(graphExec, streamForGraph)` 提交整条链。捕获用的流和执行用的流可以不同。示例让它们分开，便于认清两个阶段。图保存了拷贝地址与长度，每次执行 H2D 时读取地址处的内容。
4. [再运行三次](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu#L146)。原图用三次，[克隆并单独实例化](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu#L124)的图也用三次。克隆没有复制那几块输入输出内存，本例两组用同一条执行流，逐轮完成。若只想跑六次，原来的 `graphExec` 也能直接复用六次。

**谁在等谁。** 图内的四条边保证顺序。图外的 CPU 循环可以在提交后马上向下走。如果去掉 `cudaStreamSynchronize(streamForGraph)`，下一轮 `init_input` 可能在上一轮 H2D 读完之前覆盖 `inputVec_h`。示例让发起调用的 CPU 线程等本轮整条流做完，包括回调。这样 `result_h` 和 `hostFnData` 也不会在回调使用前离开作用域。最后[销毁可执行图、图和流](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu#L154)，回到 [main 释放四块内存](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu#L199)。

### 跟踪一个线程并验证结果

第一层取 `blockIdx.x=1`、`threadIdx.x=5`。[全局编号](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs.cuh#L89)为 517，网格步长为 262144。该线程读下标 517、262661、524805，一直读到 16515589，共 64 项。全 1 时局部和为 64。第 1 块的 0 号线程把 512 × 64 写到 `outputVec_d[1]`。第二层只有一个块，块内 1 号线程读这个 32768，最终 0 号线程写出 512 × 32768。

从仓库根目录运行，以下命令假定 CMake 和 nvcc 已在 PATH 中，架构 75 对应本机 T400。

```bash
cmake -S cpp/3_CUDA_Features/simpleCudaGraphs -B build/simpleCudaGraphs -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/simpleCudaGraphs --parallel 3
./build/simpleCudaGraphs/simpleCudaGraphs_capture
./build/simpleCudaGraphs/simpleCudaGraphs_explicit
```

- 原版在 T400、CUDA 13.2 上均报告 5 个节点。两版各自的六个结果是 `0.996214、0.996187、0.996120、0.996150、0.996184、0.996056`，和 CPU 单独求和打印到小数点后六位的结果一致。[初始化](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs.cuh#L71)只取随机数最低 8 位，再除以本机 `RAND_MAX = 2147483647`，因此一千多万项加起来仍接近 1。其他平台的伪随机序列可能不同。
- 临时副本用 `cudaGraphGetEdges` 和 `cudaGraphDebugDotPrint` 核对了 4 条边。捕获前全填 0，结束捕获和完成两次实例化时，回调次数仍为 0。在同一地址依次全填 1 到 6 后再启动，六轮 `outputVec_d[1]` 均等于填充值 × 32768，CPU 回调打印填充值 × 16777216。每轮同步后 `result_h` 已清零。原始示例未改动。

经常重跑、含多个短核函数的处理过程，有机会通过建图分摊 CPU 准备和提交开销。本例每轮还有 CPU 填数、64 MiB 拷贝、打印和等待，未测加速比。[CUDA Graphs 指南](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) · [流捕获模式](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__STREAM.html) · [主机回调的限制](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EXECUTION.html)

### 哪些场合用流捕获或显式建图

- 已有一段可以捕获、能反复运行的流操作，优先试流捕获，原来的拷贝、核函数和库调用可以保留。例子有 [PyTorch 的 torch.cuda.graph](https://docs.pytorch.org/docs/stable/generated/torch.cuda.graph.html) 和 [TensorRT 的 enqueueV3](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/performance/optimization.html)。这是一条选型建议，不能从两个例子推算行业使用比例。
- 程序本来就有任务依赖表，需要单独管理某些节点时，可以直接用显式 API。多条流通过事件也能捕获分支和汇合，两种建图方式还可以[混用](https://developer.nvidia.com/blog/constructing-cuda-graphs-with-dynamic-parameters)。
- 两版都复用可执行图。只统计每轮提交任务的 API 调用，逐项提交需要五次，建图后只需一次 `cudaGraphLaunch`。这不含图外的填数、同步和一次性建图准备。图内仍会发生两次拷贝、两次核函数执行和一次 CPU 回调。底层有多少次 ioctl 或硬件交互需要另行观测。
- 可以借 TensorFlow 1.x 的建图再运行来记忆。[Session.run](https://www.tensorflow.org/api_docs/python/tf/compat/v1/Session) 会按所请求的输出执行所需的子图。本例的 CUDA 图记录已经选定的拷贝、核函数、回调和依赖，执行时通过同一批缓冲区传入数据。

### 手动建图时谁在等谁

[逐步查看节点和前驱列表](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs.html#manual) · [cudaGraphsManual](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_explicit.cu#L54) · [cudaGraphAddNode 接口](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__GRAPH.html)

[第一个节点](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_explicit.cu#L97)从空图起步。`cudaGraphAddNode(&新节点, graph, 前驱数组, 边属性, 前驱数, &nodeParams)` 返回状态码，第一个实参接收新节点的句柄。这里的边属性传 `NULL`，使用默认的完成依赖。`nodeParams = {}` 清零联合体未使用的部分，再用 `type` 选择拷贝、核函数或回调。描述拷贝的 `extent` 是 64 MiB × 1 × 1 或 8 字节 × 1 × 1，实际使用一维连续内存。

| 加入节点的语句 | 这次传入的直接前驱 | 要保护的读写 |
| --- | --- | --- |
| [H2D](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_explicit.cu#L108) | 空 | 图启动后可把主机输入拷入 `inputVec_d` |
| [reduce](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_explicit.cu#L133) | H2D | 第 1 块 5 号线程开始读 `inputVec_d[517]` 前，输入要拷完 |
| [reduceFinal](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_explicit.cu#L158) | reduce | 唯一一块的 1 号线程要读取上一步第 1 块写入的 `outputVec_d[1]` |
| [D2H](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_explicit.cu#L185) | reduceFinal | `result_d[0]` 写完再回拷 8 字节 |
| [CPU 回调](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_explicit.cu#L207) | D2H | `result_h` 收到本轮的值再打印 |

把 [reduce 的启动配置](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_explicit.cu#L116) 对照 [流捕获版](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu#L84)。`func` 是函数，`gridDim` 和 `blockDim` 分别为 512 个块和每块 512 个线程。`kernelArgs` 放的是主机上各实参变量的地址，CUDA 据此复制参数值。`&inputVec_d` 让 CUDA 取得设备指针值，真正的 64 MiB 输入由拷贝节点搬运。`streamForGraph` 在[提交整张图](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_explicit.cu#L235)时才指定。

**为什么可以清空列表？** `nodeDependencies` 是 CPU 端给下一次调用准备的前驱数组。[push_back](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_explicit.cu#L112) 只改数组。`cudaGraphAddNode` 成功后，依赖已经存入图。随后 [clear 和 push_back](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_explicit.cu#L140) 把数组从 `[H2D]` 改为 `[]` 再改为 `[reduce]`。复用 `kernelNode` 变量时只覆盖变量里保存的句柄。前面创建的节点仍在图里，最后由[销毁图的代码](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_explicit.cu#L249)一起清理。

**T400 实测。** 在临时副本的 13 个位置查询节点、边和无前驱的起点。第 134、140、142 行之后始终是 2 个节点和 1 条边。最终有 5 个节点、4 条边，起点只有 H2D。另一份对照只将第 134 行传入的前驱数改成 0，最后 5 个节点只剩 3 条边，H2D 和 reduce 都可先开始。即使代码先写拷贝，也无法保证 reduce 读到完整输入。缺边版仅检查图结构，未启动。

### 跳过 clear 会产生循环依赖吗

在[手动建图演示](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs.html#manual)里选建图方式，再点「看完整图」。图中的 A、B、C、D、E 分别是 H2D、reduce、reduceFinal、D2H、CPU 回调。只保留链上相邻的边，已经保证后面的任务能看到前面写好的数据。

| 建图方式 | 创建 C 时传入的列表 | A 到 E 各自的直接前驱数 | 总边数 |
| --- | --- | --- | --- |
| 原例 | `[B]` | 0、1、1、1、1 | 4 |
| 只跳过[第一次 clear](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_explicit.cu#L140) | `[A, B]` | 0、1、2、1、1 | 5 |
| 跳过所有三次 clear | `[A, B]` | 0、1、2、3、4 | 10 |
| 添加 B 时把前驱数改为 0，其他步骤照常 | `[B]` | 0、0、1、1、1 | 3 |

表中两种省略清空的结果按源码推导。只跳过第一次时，先保留 A，再压入 B，创建 C 时会多出 A → C。原有 A → B → C 已经保护同样的顺序。每条边都从先建好的节点指向后加的节点，没有箭头从 C 返回 A，所以仍是有向无环图。全部跳过时，原链上的 4 条边都还在，只多了 6 条冗余边。漏掉 A → B 则会丢失必要的读写顺序。

多前驱也有必要的场景。比如相机帧交给两条独立路径，一路缩放后推理，另一路做直方图统计和曝光分析。合并节点依赖两个结果时，应把推理和曝光分析两个句柄放进同一个列表。若它们互不依赖，少等任何一路都可能读到未完成的输出。

## 条件节点等谁又选哪个分支

[离线切换输入、分支类型和依赖](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.html) · [程序入口](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L640) · [CUDA 条件节点规则](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#conditional-nodes)

上一例已经知道，图中的边规定谁等谁。这里要再解决一个问题。前一步的 GPU 计算结果出来后，接下来要不要执行某个子图？例如图像处理第一步已经在 GPU 上算出本帧是否有运动，就可以让条件节点决定是否执行检测子图，省掉中途回读一个标志再由 CPU 提交分支的往返。

### 从一个输入字节跟到 IF 节点

1. CPU 在 [simpleIfGraph](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L81) 中申请 1 字节显存 `dPtr`，另建和本图关联的条件句柄 `handle`。前者存放输入，后者让核函数和条件节点访问同一个条件值。
2. [核函数节点 A](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L109) 只有一个块、一个线程。每次启动图后，线程 0 运行 [ifGraphKernelA](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L65)，读 `*dPtr`，取最低位，再用 `cudaGraphSetConditional(handle, value)` 写入 0 或 1。若输入是 2，二进制末位为 0。输入 3 的末位为 1。
3. [条件节点 B](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L123) 绑定这个句柄，类型为 IF，`conditional.size = 1` 让 CUDA 建立一个空的分支子图。添加 B 时须指定 A 为前驱，见下方的依赖对照。
4. 添加 B 成功后，CPU 从 [`phGraph_out[0]`](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L135) 取出子图句柄，再把 [ifGraphKernelC](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L78) 加到子图。C 在子图内可以没有前驱，只有 B 选中该子图后它才会运行。父图直接包含 A 和 B。
5. [实例化一次，启动两次](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L147)。`cudaMemset(dPtr, 0, 1)` 和 `cudaMemset(dPtr, 1, 1)` 在图外改写同一字节，每轮在流 0 上启动。CPU 的 `cudaDeviceSynchronize()` 等待这一轮完成，无需在 A 和 B 中间参与分支判断。[最后](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L167)销毁执行实例和图，再释放 `dPtr`，条件句柄由图管理。

### 三种分支的区别

| 函数 | A 写入的值 | `conditional.size` | 条件节点 B 选择的子图 |
| --- | --- | --- | --- |
| [simpleIfGraph](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L125) | 输入最低位 | 1 | 非零执行子图 0 中的 C，零时跳过 |
| [simpleIfElseGraph](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L481) | 输入最低位 | 2 | 非零执行子图 0 中的 C，零执行子图 1 中的 D |
| [simpleSwitchGraph](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L599) | [直接写入输入值](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L546) | 4 | 下标 0、1、2、3 分别执行 C、D、E、F。输入 4 找不到对应子图，本轮只执行设置条件的核函数 |

### 为什么传了前驱地址还可能缺边

`cudaGraphAddNode` 的第三个参数提供前驱数组地址，第五个参数决定读取几个句柄。学习分支保留的原版在 [IF](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L132)、[IF/ELSE](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L485)、[SWITCH](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L602) 三处都传了 `&kernelNode` 和数量 `0`。B 没有被要求等待 A。本例三个句柄都没有设置 `cudaGraphCondAssignDefault`，每次启动时[初始条件值未定义](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#conditional-handles)。普通输出符合预期也不能证明依赖存在。

独立的[上游 PR #499](https://github.com/NVIDIA/cuda-samples/pull/499) 只把这三处前驱数从 0 改成 1。T400 临时副本在创建条件节点后查询了三张父图，结果一致。

| 检查项 | 学习分支原例 | PR 修复版 |
| --- | --- | --- |
| 父图节点数 | 2 | 2 |
| `cudaGraphGetRootNodes` | A、B 两个起点 | 只有 A |
| `cudaGraphGetEdges` | 0 条 | 1 条，A → B |
| `cudaGraphNodeGetDependencies` 查询 B | 无 | 唯一前驱等于 A 的句柄 |

从仓库根目录运行原例。以下命令假定 CMake 和 nvcc 已在 PATH 中，架构 75 对应本机 T400。

```bash
cmake -S cpp/3_CUDA_Features/graphConditionalNodes -B build/graphConditionalNodes -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/graphConditionalNodes --parallel 2
./build/graphConditionalNodes/graphConditionalNodes
```

本机 CUDA 13.2 跑通五个演示，原版和修复版的打印内容相同。IF 输入 0 跳过 C，输入 1 执行 C。IF/ELSE 输入 0 执行 D，输入 1 执行 C。另用修复版临时副本测试 2、3，分支分别与 0、1 一致。SWITCH 依次测试 0～4，前四次选择 C 到 F，最后一次只打印条件值。两个 WHILE 场景的计数与前驱关系见下文。

### 两种 WHILE 写法为什么循环次数不同

[逐步回放计数器、条件值与打印值](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.html#loops) · [CUDA 条件节点](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#conditional-nodes)

前面 IF 示例的 [bodyNode](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L139) 是子图里一个节点的句柄，`bodyGraph` 是装这些节点的整张子图。IF 在条件非零时执行一次子图。WHILE 每次检查条件，非零就执行整个子图，等这轮子图完成再检查。重复由条件节点控制，父图依赖保持无环。

#### 初值 1 保证进入第一轮

[simpleDoWhileGraph](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L208) 的父图里只有 WHILE 节点 A。`cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault)` 让每次启动整张图时条件从 1 开始。`cudaMemset(dPtr, 10, 1)` 另将一字节显存填成 10。前一个 1 是条件初值，后一个 1 是字节数，`conditional.size = 1` 则是一个循环体子图。

[创建 A 并取出子图](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L226)后，用 [cudaStreamBeginCaptureToGraph](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L243) 把 B → C → D 录入现有 `bodyGraph`。B、C 各打印一条占位日志。[D 的唯一线程](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L196)先对计数器执行 `--(*dPtr)`，减到 0 时才把条件写成 0，然后打印新计数。初值 10 时，前九轮结束条件一直为 1，第十轮变 0。整组打印计数 9 到 0，占位日志 20 条。原例使用正初值，直接把计数设为 0 也会先进入循环并执行减法。

#### 前置核函数已经减了一次

[capturedWhileGraph](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L312) 重新使用了 A、B、C、D 这些字母。父图为 A → B → D，B 是 WHILE，子图中只有 C。A 和 C 对应 [同一个核函数](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L292) 的两个节点。每次由线程 0 先打印旧计数，非零才减 1，最后总把新计数写作条件。A 在循环外，执行一次就把初值 10 变为 9。C 只需九轮。D 在 B 完成后打印一次 `capturedWhileEmptyKernel()`，即使 B 跳过 C 也要执行。

| 初始输入 | A 打印并写条件 | C 打印的计数 | C 执行次数 | D 执行次数 |
| --- | --- | --- | ---: | ---: |
| 0 | 打印 0，写 0 | 无 | 0 | 1 |
| 1 | 打印 1，写 0 | 无 | 0 | 1 |
| 3 | 打印 3，写 2 | 2、1 | 2 | 1 |
| 10 | 打印 10，写 9 | 9 到 1 | 9 | 1 |

原例两次启动分别输入 [0](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L404) 和 [10](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L412)。输入 10 时末轮把 1 写成 0 后就退出，因而看不到打印 0。两种例子都由 CPU 在图外提交和同步，GPU 在图内判断每一轮是否继续。

#### 手动加完 B 还要让 D 等它

1. [第一次取捕获信息](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L337)拿到正在录制的父图，前驱数为 0，用这张图创建条件句柄。记录 A 后，[第二次查询](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L352)得到一个前驱 A。
2. [手动插入 B](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L362)时传入刚才查询的数组和数量 1，建立 A → B。此时捕获流对下一项工作的前驱仍是 A。
3. [更新捕获前驱](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L371)传 `cudaStreamSetCaptureDependencies`，把前驱集合替换为 B。此时录下 D 才会形成 B → D。[另开一条流](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L389)把 C 填入 B 的子图，随后实例化整图。这里 D 的源码行早于 C，运行时 D 仍须等整个循环结束。[捕获依赖接口](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__STREAM.html)

[查看对照](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.html#handoff)。T400、CUDA 13.2 的临时副本区分 A 和 C 的打印，第一种测了 1、3、10，第二种测了 0、1、3、10。第一种父图与子图分别有 1、3 个节点，第二种分别有 3、1 个。用 `cudaGraphGetEdges` 查到第二种父图有 A → B、B → D。只跳过更新前驱的对照得到 A → B、A → D，D 不再保证等到循环结束。对照图仅查询结构，未启动。

## 图里的显存从哪一步开始能用

[点选 11 个节点，切换两条读取分支的完成顺序](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.html) · [显式建图入口](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L615) · [NVIDIA 图内存节点文档](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#graph-memory-nodes)

这次跟踪 `createNegateSquaresGraphExplicitly(&graphExec, device, &hostArrays)`，第四个参数默认是 `NULL`，三个设备数组都在图中分配和释放。它们各存 8,000,000 个 `float`，每份 32,000,000 字节，约 30.52 MiB。[CPU 端的三个数组](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L117)由 `malloc` 另外分配。GPU 端还有一份用于校验的参考结果，不算在这三份图分配里。

### 建图拿到地址，执行时按依赖使用

1. 在 [allocParams](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L187) 里填每次分配的字节数、分配类型、位置和设备号。这里 `location.type = cudaMemLocationTypeDevice`，位置在选中的 GPU。虽然类型名有 `Pinned`，这里申请的是设备内存。以前给 CPU 申请锁页缓冲区用的是 `cudaMallocHost`。
2. CPU 调用 [cudaGraphAddMemAllocNode](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L220)。返回的 `cudaError_t` 表示调用结果，`allocNodeInput` 接收节点句柄，`allocParams.dptr` 接收设备虚拟地址。下一行先把地址存进 `d_input`，因为同一个配置结构随后又用来申请 `d_square`，届时 `dptr` 会更新。CPU 现在可以把设备地址写进后续节点的参数。
3. [实例化后销毁构图对象](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L327)，回到 [main 启动可执行图](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L616)。GPU 执行到分配节点，本轮分配的生存期才开始。对它的每一次读写都要在分配之后、释放之前完成。主机的 `cudaStreamSynchronize(stream)` 等待这条流此前提交的工作完成，然后 CPU 才检查拷回的结果。
4. 在[第一次拷贝](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L235)中，目标是 `d_input`，直接前驱却是 `allocNodeSquare`。沿着箭头看，分配输入 → 分配平方 → 拷入输入。拷贝已经间接等了输入分配，所以不需要再加一条直达边。

### 用下标 515 追踪两个地址

[原例用随机输入](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L86)。下面是 T400、CUDA 13.2 的临时副本，两次启动同一个显式图。把输入数组和负平方数组先后用到的同一虚拟地址记为 P，平方数组地址记为 Q。这里记录的是地址比较，无法据此判断底层物理页是否相同。

两个核函数各自用 `blockIdx.x = 1`、`threadIdx.x = 3` 的线程处理下标 `1 × 512 + 3 = 515`。三个数组都是 `float` 数组，偏移为 515 个元素，即 2060 字节。核函数之间经由显存 Q 交接，第二次启动核函数时不依赖前一次的线程寄存器。

| 本轮固定输入 | [squareArray 从 P 读，写到 Q](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L49) | [negateArray 从 Q 读，写到新分配的 P](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L62) |
| --- | --- | --- |
| 0.5 | 0.25 | −0.25 |
| 0.75 | 0.5625 | −0.5625 |

[平方完成 → 释放输入 → 分配负平方](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L270)保证两次使用 P 的时间不重叠。原地址可以复用，旧内容不可依赖。即使另一台设备给负平方数组不同的虚拟地址，计算仍应成立。这里还有一个间接依赖，`negateKernelNode` 只直接等 [allocNodeNegSquare](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L292)，而沿上述路径已经等到了平方计算。

### 释放平方为什么必须等两条分支

| 缓冲区 | 最后还可能读取它的操作 | 释放节点的直接前驱 |
| --- | --- | --- |
| `d_input` | 计算平方 | [squareKernelNode](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L270) |
| `d_square` | 拷回平方、计算负平方 | [copyNodeSquare 和 negateKernelNode](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L296) |
| `d_negSquare` | 拷回负平方 | [copyNodeNegSquare](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L318) |

两条分支都只读 `d_square`，图中允许它们重叠。若取负先完成，`copyNodeSquare` 可能仍在读 Q。若回传先完成，`negateKernelNode` 可能仍在读 Q。因此释放 Q 要同时等它们。回传负平方只读 P，释放 Q 无需等这项拷贝。三个数组中同时有效的最多两份，合计 64,000,000 字节。这个数表示图内三份分配的有效字节数峰值，实际物理显存用量还涉及其他分配、分配粒度和缓存。

### 图内存节点实测与边界检查

```bash
cmake -S cpp/3_CUDA_Features/graphMemoryNodes -B build/graphMemoryNodes -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/graphMemoryNodes --parallel 2
./build/graphMemoryNodes/graphMemoryNodes
```

- 原例在 T400 上打印六次 `Validation PASSED!`，两次报告 `d_negSquare` 和 `d_input` 使用相同虚拟地址。第一次在建图阶段就完成了[指针比较](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L281)。临时副本查询默认显式图得到 11 个节点、11 条边，两次启动后逐元素比较两个输出，各 8,000,000 个值均与 CPU 计算一致。
- [原版的块数计算](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L108)对已经除过一次的块数取余。默认 8,000,000 ÷ 512 正好是 15,625，实际启动 15,626 块，最后一块所有线程均被边界判断挡住。临时改到 262,145 个元素后，原例只启动 512 块，两个输出都漏算下标 262,144。
- [上游 PR #500](https://github.com/NVIDIA/cuda-samples/pull/500)用元素数判断余数，初始化校验标志，并在清理后返回六次校验合并的退出状态。独立修复版在 1、511、512、513、262144、262145、8000000 七种规模下通过全部路径。另在 262144 个元素下，每次只对一条路径注入一个结果错误，原版六次都打印失败但返回 0，修复版六次均返回 1，清理正常。学习分支保留原例。

### 两条流怎样用三个事件保护同一份平方

[交互对照三个事件](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.html#streams) · [双流函数](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L369) · [NVIDIA 跨流捕获规则](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#cross-stream-dependencies-and-events)

[第一条路径](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L594)把 `main` 的 `stream` 作为 `stream1` 传进来，函数内另建 `stream2`。沿每条流分别看顺序。`cudaMallocAsync` 在主机调用时把设备地址写回指针变量，设备端的分配和释放按照流的顺序生效。在另一条流使用它们时，需要明确建立相应的先后关系。

- [第一次等待](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L397)保护读之前的写。`stream1` 计算平方，记录 `squareKernelCompleteEvent`。`stream2` 等到该位置，才允许把平方从 GPU 拷到 CPU。此处只等到平方写完，后面的取负和负平方回传无需一起等完。
- [第二次等待](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L428)保护释放之前的两次读。`stream2` 自己的平方回传排在释放前，同流顺序已保证这一项。`stream1` 的 `negateArray` 也需要读平方，取负完成后[记录事件](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L413)。`stream2` 在回传后、释放前等这个事件。这样两个读取者可以各自推进，释放时再汇合。若把等待移到回传之前，回传也被迫等取负。
- [第三次等待](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L432)反向交接。`stream2` 在释放平方之后记录 `squareFreeEvent`，`stream1` 等它。直接执行时，[CPU 只同步第一条流](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L595)就能覆盖第二条流这段工作。捕获时，这一步让第二条流汇合回开始录制的那条流。

`cudaStreamWaitEvent` 约束目标流中随后提交的工作。CPU 可以继续提交，主机等待发生在显式同步等位置。这里主机数组由 `malloc` 分配，涉及可分页主机内存的 `cudaMemcpyAsync` 也可能阻塞主机。图中允许并行的两项操作在一次运行中是否真的重叠，需要时间线验证。[CUDA 拷贝的同步行为](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)

### 只在一条流开始录制为什么能录到另一条流

[第二条路径](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L604)在 [createNegateSquaresGraphWithStreamCapture](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L463) 中创建一条录制流，复用同一个双流函数。录制时 `cudaMallocAsync` 和 `cudaFreeAsync` 成为图中的分配和释放节点。`stream2` 等待本次捕获中记录的第一个事件时加入同一张图。两个方向的事件依赖转成图上的顺序关系。结束捕获后实例化，再由 `main` 的流启动这张图。

在 T400、CUDA 13.2 上用临时副本查询，直接执行时两条流都没有捕获。录制时，`cudaStreamIsCapturing` 返回的状态显示第二条流在第一次等待前为未捕获，调用后为捕获中。下表仅比较默认在图内释放负平方的版本。

| 对照 | 结束捕获 | 用 `cudaGraphGetEdges` 核对 |
| --- | --- | --- |
| 三次等待齐全 | 成功 | 11 个节点、11 条边，与手动版逐条一致 |
| 只去掉第二次等待 | 成功 | 11 个节点、10 条边，少了取负 → 释放平方。只查结构，未启动 |
| 只去掉第三次等待 | `cudaErrorStreamCaptureUnjoined`，错误码 904 | 没有生成图 |

### 同一张计算图怎样在图外释放三次

[切换三轮执行顺序](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.html#release) · [是否传出指针](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L315) · [NVIDIA 图分配的生存期](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#graph-memory-nodes)

[构造保留负平方结果的图](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L630)传入 `&d_negSquare`，函数通过 `float **d_negSquare_out` 把设备地址写回主机指针变量。于是构图时跳过最后的释放节点，实测计算图只有 10 个节点、10 条边。负平方仍会拷回主机，图外的 [validateGPU](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L514) 还会直接读取设备数组，和 [prepareRefArrays](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L483) 预存的设备参考结果比较。它与计算图提交到同一条流，所以会等图执行完。

| 路径 | 谁保证最后一次读先于释放 | 临时副本的下标 515 |
| --- | --- | --- |
| [第 4 轮](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L631) | CPU 先用 `cudaStreamSynchronize` 等到校验结束，再调用 `cudaFree` | 0.5 → 0.25 → −0.25 |
| [第 5 轮](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L649) | 同流顺序为计算图 → 校验 → `cudaFreeAsync`，CPU 在后面等再查标志 | 0.75 → 0.5625 → −0.5625 |
| [第 6 轮](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L662) | 同流顺序为计算图 → 校验 → [只有一个释放节点的图](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L130)，图内零条边 | 0.25 → 0.0625 → −0.0625 |

第 4～6 轮只建一次计算图，分别启动三次。每次执行到分配节点时，新的分配在同一个虚拟地址上生效，上一轮的释放结束了上一轮的生存期。原例没有在这三轮之间更改输入。临时副本每轮修改下标 515 并同步更新参考值，在校验后和释放前同流额外拷回一个 float，得到上表结果。六条路径的两份主机输出均逐元素核对，每份 8,000,000 个值，无差异。

## 八张图究竟占多少显存

[逐步切换实验和读数](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.html) · [main 的四次调用](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L457) · [NVIDIA 图内存管理](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#physical-memory-footprint)

`graphMemoryFootprint` 每次分配 `64 × 1024 × 1024 = 67,108,864` 字节，即 64 MiB。判断能否复用时，先找上一次释放和下一次分配的顺序。上一份数据仍需保留时，即使所有图在一条流中串行执行，后面的分配也要有自己的空间。

### 读懂 FOOTPRINT

[printMemoryFootprint](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L42) 查询 `cudaDeviceGetGraphMemAttribute(device, (cudaGraphMemAttributeType)0, &footprint)`。第一个参数指定设备，返回的 `cudaError_t` 表示调用结果，最后一个参数接收字节数。CUDA 13.2 的 `driver_types.h` 将枚举 0 定义为 `cudaGraphMemAttrUsedMemCurrent`。要把三个量分开看。

| 观察方式 | 能确定什么 |
| --- | --- |
| 比较 `d_a == d_b` | 两个设备虚拟地址的数值是否相同。建图时就能比较，不能只靠它判断物理页 |
| `cudaGraphMemAttrUsedMemCurrent` | 当前至少被一个图映射的物理内存总量，同一份物理内存可以对应不同的虚拟地址 |
| `cudaGraphMemAttrReservedMemCurrent` | 当前进程中，驱动在指定设备上为图分配保留的物理内存总量 |

[CUDA 图管理接口](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__GRAPH.html)查询的范围有限。其他分配和上下文仍可能占用显存。即便两种属性的当前值都归零，也不能据此判断整张显卡没有显存占用。

### 四组实验的差别

1. [单图内比较地址](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L79)。顺序是分配 A → 释放 A → 分配 B → 释放 B。B 的前驱是 `freeNodeA`，本次两个虚拟地址相等，图完成后读到 64 MiB。临时对照改成分配 A → 分配 B → 释放 A → 释放 B。两个数组要同时有效，地址不同，读数为 128 MiB。
2. [同一条流上复用物理内存](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L215)。创建 8 张图，每张都是分配 → 核函数 → 释放。实例化完读数为 0。G0 启动两次，接着 G1 至 G7 各启动一次，共 9 次。第一次启动后到第九次提交后，每次都是 64 MiB。[逐对比较](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L267)确认 8 个虚拟地址互不相同。前一张图释放的 64 MiB 可以通过不同的虚拟地址供后续图使用。
3. [分流提交](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L310)。创建 8 条流和 8 张图，但[启动循环](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L320)从 1 开始，只提交 G1 到 G7。各流可以重叠，本次依次读到 64、128、192、256、320、384、448 MiB。临时对照在每次提交后立刻同步那条流，下一张图启动前前一张图已经完成，七次均为 64 MiB。不同流并不必然占用多份物理空间。提交后查询是主机侧的观察点，不能凭它断言七个核函数同时在执行。
4. [单流中只分配不释放](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L357)。每张图只有一个分配节点，指针保存在 `dPtrs[i]`。这次从 0 启动到 7，图结束后八份分配仍然有效，共 512 MiB。上一讲用这个特性在图外执行 `validateGPU`。

[clockBlock](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L137) 用来延长图执行时间。[构图参数](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L175)按 64 MiB ÷ 4 ÷ 512 得到 32,768 个块。本机查询的峰值频率为 1,425,000 kHz，目标 5 微秒换算为 7,125 个周期。以第 1 号块的线程 3 为例，它只读 `clock()`，用无符号差值判断是否达到阈值。没有设备数组指针传给它，也就没有上例的下标 515 读写。实际运行时间受到时钟频率和调度影响，5 微秒是单个线程的换算目标。

### 释放后为什么还有 512 MiB

| [最后一组操作](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L388) | 仍有效的分配数 | 映射量 | 保留量 |
| --- | ---: | ---: | ---: |
| 同步后 | 8 | 512 MiB | 512 MiB |
| [首次 trim](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L391) | 8 | 512 MiB | 512 MiB |
| [八次 cudaFree](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L398) | 0 | 512 MiB | 512 MiB |
| [再次 trim](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L406) | 0 | 0 | 0 |

同步保证此前的工作已完成。`cudaFree` 结束分配的生存期，旧指针此时不能继续读写。CUDA 可以保留映射，避免下次启动付出重新分配和映射的开销。`cudaDeviceGraphMemTrim(device)` 请求收回空闲图内存，未释放的分配以及已调度或正在运行的图所需的空间不受影响。第二次 trim 时图实例还没有销毁。做持续推理时通常希望复用，阶段结束后若要把空间让给其他任务，再考虑 trim。图内存与 `cudaMemPoolTrimTo` 操作的普通异步分配池分开管理。

在 T400、CUDA 13.2 上从仓库根目录运行。原程序只打印映射量，保留量来自临时对照程序。原例和对照各运行三次，本机三次读数一致。多流情况下的分配量可能随设备和调度变化。

```bash
cmake -S cpp/3_CUDA_Features/graphMemoryFootprint -B build/graphMemoryFootprint -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/graphMemoryFootprint --parallel 2
./build/graphMemoryFootprint/graphMemoryFootprint
```

## 为什么每轮交换两个解向量

[按轮次查看读写方向和下标](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobiCudaGraphs.html) · [main 选择三种路径](../cpp/3_CUDA_Features/jacobiCudaGraphs/main.cpp#L186) · [普通迭代](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L454)

`jacobiCudaGraphs` 有三种提交方式。先从 `-gpumethod=2` 读起，三种路径都调用同一个 `JacobiMethod`。本例的图每次只做一轮的清零、计算和读回。是否还要下一轮，由主机检查这轮的结果后决定。

### 一轮内所有行都读同一份旧值

[维数](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.h#L34)为 512。[createLinearSystem](../cpp/3_CUDA_Features/jacobiCudaGraphs/main.cpp#L221) 把 `A` 设成行主序的 512 × 512 矩阵，对角元都是 513，其余元素都是 1，`b[i]` 都是 1024。每行与全 1 向量做点积得到 `513 + 511 = 1024`，因此可以用已知答案检查数值误差。

给定上轮的 `x`，先算一行还差多少，再除以对角元，得到这一行需要的改变量 `dx`。例如第 1 轮（`k = 0`）从全零出发，第 0 行会算出 `1024 / 513 ≈ 1.996101365`。若立刻把它写回旧数组，第 1 行的点积可能提前读到这个数。Jacobi 要求第 1 行这轮也用全零的旧解。

[CPU 版](../cpp/3_CUDA_Features/jacobiCudaGraphs/main.cpp#L240) 先更新 `x_new`，完成整轮后才逐个复制给 `x`。因此下一轮开始时两份内容相同，`x_new[i] += temp_dx` 的起点正好是旧解。GPU 在 [main](../cpp/3_CUDA_Features/jacobiCudaGraphs/main.cpp#L171) 一次申请两段各 4096 字节的显存并清零，之后轮流写，省去整轮复制。`main` 最后[释放两段显存](../cpp/3_CUDA_Features/jacobiCudaGraphs/main.cpp#L206)。

| 轮次 | 循环变量 | 核函数形参 `x` 读 | 形参 `x_new` 写 | 刚写完的下标 11 |
| --- | --- | --- | --- | --- |
| 1 | [k = 0](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L481) | `d_x` | `d_x_new` | 1.996101365 |
| 2 | [k = 1](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L484) | `d_x_new` | `d_x` | 0.007782072 |
| 3 | k = 2 | `d_x` | `d_x_new` | 1.988349632 |
| 2954 | k = 2953 | `d_x_new` | `d_x` | 0.999990258 |

从全零出发，这个特殊方程组各分量在数学上始终相同。令上次的值为 `u`，行点积就是 `1024u`。新值为 `u + (1024 − 1024u)/513 = (1024 − 511u)/513`。每轮相对 1 的偏差乘以 `−511/513`，所以在 1 的两边来回跳，幅度缓慢缩小。此简化依赖默认矩阵、右端项和初值。

### 从线程 3 跟到第 11 行

[启动参数](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L465)是每块 256 个线程，`ROWS_PER_CTA = 8`。源码发出 `512 / 8 + 2 = 66` 个块，0～63 覆盖全部有效行，块 64、65 的行循环因 `i < N_ROWS` 不成立而跳过，最终加零。下面的编号从 0 开始。

1. **准备共享内存。** Block 1 处理行 8～15。[线程 3 按步长 256](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L82) 搬旧解的第 3 和 259 项，又把 `b[11]` 写进 `b_shared[11 % 9]` 即槽 2。第一次 `cg::sync(cta)` 等全块填好共享数组。这个同步只覆盖当前块，无法保证其他块已经读完旧解。
2. **每行由整块做点积。** [行循环](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L105)走到 `i = 11`，线程 3 用两列算 `A[5635] × x_shared[3] + A[5891] × x_shared[259]`，其中 `11 × 512 = 5632`。两个系数都是 1。对角元 `A[5643] = 513` 由线程 11 参与相乘。256 个线程每人两项，刚好 512 项。
3. **先在 warp 内求和，再合并 8 份。** [每个 warp](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L116)按 16、8、4、2、1 归约。线程 0、32、…、224 分别用 `atomicAdd` 从共享槽 2 扣掉一份。原子操作避免多个 warp 更新同一槽时丢失加数。[第二次块同步](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L129)保证接下来取槽 2 时该行的所有扣减都已完成。
4. **最后才一人写一行。** [线程 3](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L146) 从槽 2 取差额，除以 `A[5643]`，加到 `x_shared[11]`，写到这轮输出数组的下标 11。前 8 个线程各有一个 `|dx|`，在 8 线程小组内按 4、2、1 归约，由线程 0 向全局 `d_sum` 原子加一次。

[当前学习分支的分组位置](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L135)值得单独留意。`tiled_partition<8>(cta)` 的父组是整个块，[NVIDIA 的分组要求](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html#creating-cooperative-groups)是父组全员参加。可先让 256 个线程一起分组，再只用第一个完整小组做归约。原例将分组放进 `if`，只有 8 个线程到达。独立的 [PR #501](https://github.com/NVIDIA/cuda-samples/pull/501) 将分组移到分支之前，学习分支原逻辑保留。临时计数器记录每块 2954 轮共 23,632 次到达，调整后为 756,224 次。T400 上两版都正常结束。

### 为什么第 2953 轮还不能停

[循环开头](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L475)把 `d_sum` 的 8 字节清零，随后提交计算、拷回一个 `double`，CPU 等这条流完成后再读取 `sum`。主机[设置阈值 0.01](../cpp/3_CUDA_Features/jacobiCudaGraphs/main.cpp#L138)，最多运行 1,048,576 轮。核函数形参里也有 `conv_threshold`，实际判断在主机端。达到阈值后，主机再次清零 `d_sum`，让 [finalError](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L170) 在最新的一份解上计算另一项和。

| 轮次 | 本轮改动总量 Σ abs(dx) | 与全 1 解的总距离 Σ abs(xᵢ − 1) | CPU 动作 |
| --- | --- | --- | --- |
| 2953 | 0.010034320 | 约 0.005007361 | 继续 |
| 2954 | 0.009995200 | 约 0.004987839 | 进入 [finalError 的奇数 k 分支](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L503)，读取 `d_x` |

表中改动量来自临时副本中普通模式的 GPU 读回值，距离按该轮下标 11 的偏差乘 512 估算。原例只计算最后一轮的总距离，打印 `GPU error : 4.988e-03`。[main 判断 PASSED](../cpp/3_CUDA_Features/jacobiCudaGraphs/main.cpp#L213) 时比较 CPU 与 GPU 两个总距离的差值绝对值是否小于 0.01。

在 T400、CUDA 13.2 上，原例和独立修复版的三种模式均在第 2954 轮通过。另用临时副本在每轮同步后读回两个数组的全部元素，与长双精度递推值比较，逐项偏差未超过 `1e-11`，改动总量偏差未超过 `1e-8`。临时核对产生额外拷贝，不能用来做性能对比。

```bash
cmake -S cpp/3_CUDA_Features/jacobiCudaGraphs -B build/jacobiCudaGraphs -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/jacobiCudaGraphs --parallel 2
for m in 2 0 1; do
    ./build/jacobiCudaGraphs/jacobiCudaGraphs -gpumethod="$m"
done
```

## 同一张图怎样交换两个指针

[切换普通提交、单节点更新和整图更新](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobiCudaGraphs.html#methods) · [main 的三个分支](../cpp/3_CUDA_Features/jacobiCudaGraphs/main.cpp#L186) · [NVIDIA 图更新指南](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#updating-instantiated-graphs)

一轮内只有三项 GPU 工作，按 `清零 d_sum → JacobiMethod → 把 d_sum 拷回 sum` 串起来。两种图模式每轮各调用一次 `cudaGraphLaunch(graphExec, stream)`。循环、选参数、等本轮流工作结束、判断 `sum <= conv_threshold` 和最后独立调用的 `finalError` 都在图外。两轮之间需要交换的是输入和输出地址，显存中的数据留在原地。

- `cudaGraph_t graph` 保存节点和依赖。录制结束或手动建图得到它。
- `cudaGraphExec_t graphExec` 由 `cudaGraphInstantiate` 生成，供 `cudaGraphLaunch` 提交。改变定义之后，必须让实例接收更新才能改变后续启动。已经排队或正在运行的启动保留提交时的参数。
- `cudaGraphNode_t jacobiKernelNode` 是模式 0 在原图中添加核函数时拿到的节点句柄。更新时通过它定位实例里对应的节点。单独更新实例不会反过来改原图。

### 模式 0 只改中间节点

[清零节点](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L250) 的 `elementSize = sizeof(float)`、`width = 2`、`height = 1` 让一次清零覆盖 4 × 2 × 1 = 8 字节，`d_sum` 仍指向一个 `double`。[添加计算节点](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L280) 时传入清零节点作为直接前驱，随后 `clear()` 并加入计算节点，把它作为[拷回节点](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L300)的直接前驱。至此共 3 个节点、2 条边。[实例化](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L303)在循环外只做一次。

| 哪组参数 | 第 4 个实参，核函数形参 `x` | 第 5 个实参，核函数形参 `x_new` | 第 11 项写回 |
| --- | --- | --- | --- |
| [NodeParams0](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L274)，k = 0 | 从 `&x` 取 `d_x` | 从 `&x_new` 取 `d_x_new` | `d_x_new[11] ≈ 1.996101365` |
| [NodeParams1](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L312)，k = 1 | 从 `&x_new` 取 `d_x_new` | 从 `&x` 取 `d_x` | `d_x[11] ≈ 0.007782072` |

`kernelArgs` 是主机端的参数地址表。每一项指向存放实参值的主机内存，CUDA 取出对应的值传给核函数。标量 `&conv_threshold` 对应一个 `float`，指针 `&x` 对应一个设备指针值。即使第 4 项写成 `(void *)&x_new`，核函数收到的仍是 `double *`，形参名仍叫 `x`。Block 1 的线程 3 在两轮中执行同一条[写回语句](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L151)，写入哪段显存由第 5 个参数决定。

[每轮设置参数](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L322)的三个输入是可执行实例、原图内的节点句柄和本轮完整的 `cudaKernelNodeParams`。成功时返回 `cudaSuccess`，后面另行启动图。源码连 `k=0` 也设置一次 `NodeParams0`，虽然初始建图时这一组已经生效。核函数、66 个块、每块 256 个线程和动态共享内存 0 字节保持不变。

### 模式 1 重新录制后更新原实例

[每轮捕获](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L384)期间，CPU 按 `k` 的奇偶性选择一条启动语句，因此每次只录到一个计算节点。结束捕获取得一份新图定义。第 1 轮从这份定义[创建可执行实例](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L400)。从第 2 轮开始，[cudaGraphExecUpdate](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L407)尝试把新定义中的参数应用到原实例，随后[启动并同步](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L424)。这种更新要求拓扑一致，节点和依赖能按顺序配对，并满足各节点类型的更新限制。

T400、CUDA 13.2 的临时计数结果如下。两种模式都在第 2954 轮停止，同一模式下每次启动拿到的都是该次运行中的同一个实例句柄。表中不包括循环外的初始化拷贝和末尾的校验。

| 模式 | 手动建图 | 捕获 | 实例化 | 设置单节点参数 | 整图更新 | 图启动 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 0 | 1 | 2954 | 0 | 2954 |
| 1 | 0 | 2954 | 1 | 0 | 2953 | 2954 |

在这个例子中，变动位置明确且已有句柄，直接更新目标节点更省事。若录制了一段库调用，内部多个节点参数会变、调用者又不方便逐个管理句柄，重新捕获并尝试整图更新更方便。两种更新方式都可用于满足各自约束的图，图是怎样建出来的并不决定只能用哪种方式更新。

### 第二轮漏更新会发生什么

临时副本用 `cudaGraphGetNodes`、`cudaGraphGetEdges` 和 `cudaGraphKernelNodeGetParams` 观察图定义，再在原有同步后读取两个设备数组的第 11 项。下表均为 `k=1`。第二轮故意跳过更新的对照只运行前两轮。

| 实验 | 图定义记录的方向 | 实例实际执行的方向 | `d_x[11]` | `d_x_new[11]` |
| --- | --- | --- | ---: | ---: |
| 模式 0，正常 | x → x_new | x_new → x | 0.007782072 | 1.996101365 |
| 模式 1，正常 | x_new → x | x_new → x | 0.007782072 | 1.996101365 |
| 模式 0，漏设置参数 | x → x_new | x → x_new | 0 | 1.996101365 |
| 模式 1，漏整图更新 | x_new → x | x → x_new | 0 | 1.996101365 |

漏更新时又从全零的 `d_x` 计算了一遍，改动总量仍为 1022.003898636。正常第二轮会降到 1018.019477978。模式 1 即使已经录到了正确方向，直接启动旧实例仍会重复第一轮。可在[离线演示](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobiCudaGraphs.html#methods)中选择模式 1，再点「试试第 2 轮漏更新」。

### 整图更新失败时先看返回值

本机 CUDA 13.2 的 `cuda_runtime.h` 提供源码所用的四参数 C++ 包装。`graphExec` 是待更新实例，`graph` 是新定义，`NULL` 表示不需要返回出错节点，`&updateResult_out` 接收更新结果。包装函数同时返回 `cudaError_t`。常规更新成功时两者分别为 `cudaSuccess` 和 `cudaGraphExecUpdateSuccess`。

为观察失败路径，临时在第 2 轮捕获后给图定义额外添加了一个空节点。实测返回 `cudaErrorGraphExecUpdateFailure`（910），更新结果为 `cudaGraphExecUpdateErrorTopologyChanged`（2）。[更新调用](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L407)外层的 [checkCudaErrors](../Common/helper_cuda.h#L589) 遇到非零值直接退出，没走到后面的销毁和重新实例化。若要在项目里支持回退，需先识别可回退的更新失败，单独处理其他 API 错误。默认矩阵只轮换两个指针，没有触发此失败。[CUDA Runtime 的 Graph Management](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__GRAPH.html)

销毁时还要区分这两类对象。模式 0 每次更新仍使用原图的节点句柄，应把原图保留到最后一次节点更新结束。模式 1 一轮的图定义在实例化或更新完成、确认后续无需再用后就可 `cudaGraphDestroy`。最后对可执行实例调用 `cudaGraphExecDestroy`。原例成功路径只显式释放 `d_sum`，没有完整回收这些图对象。

## 先提交的流会先跑完吗

[StreamPriorities.cu](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.cu#L95) · [切换实测的优先级组合和轮次](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.html) · [NVIDIA 流优先级](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html#stream-prioritization)

当两条流都有已就绪的计算，GPU 有机会优先调度高优先级流中尚未开始的工作。优先级不会让已在执行的工作停下来，也不承诺谁先开始或先结束。两个流如果有数据依赖，仍应由生产者在写完后记录事件，消费者在读之前用 `cudaStreamWaitEvent` 排入等待。

[查询范围](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.cu#L123)时，第一个输出参数接收最低优先级，第二个接收最高优先级。T400 本次返回 0 和 −5，数值越小优先级越高。0 是默认优先级，本机同时也是最低优先级。其他设备要重新查询。两端相等时无法借此做出高低差异。

[创建两条流](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.cu#L134)时，`cudaStreamCreateWithPriority(&st_hi, cudaStreamNonBlocking, priority_hi)` 通过第一个参数写回流句柄。第二个参数控制与传统默认流的隐式同步，第三个参数给出调度优先级。两个 API 成功时都返回 `cudaSuccess`。原例的两条流各用一对设备数组，互不读写对方的数据。实际项目中，等工作完成并用完结果后，分别用 `cudaEventDestroy`、`cudaStreamDestroy`、`cudaFree` 和 `free` 回收事件、流、设备数组和主机数组。原例最后直接结束进程。

### 为何这里专门写了复制核函数

主机端[准备四个数组](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.cu#L143)，设备端也有[四个独立分配](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.cu#L162)，每个 256 MiB，主机和设备各占 1 GiB 的数据空间。`h_dst_low` 和 `h_dst_hi` 仍在主机上。两次主机到设备的拷贝在事件计时前，计时后才把结果拷回主机并逐字节比较。

计时区间内调用 [memcpy_kernel](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.cu#L70)。它是 SM 上的线程执行的普通 CUDA 核函数，计算内容恰好是从显存读一个 int 写回另一份显存。CUDA Runtime 对流优先级的说明指出，当前实现中主机和设备之间的传输不受这种优先级影响。[创建流的 API 说明](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__STREAM.html)

[提交循环](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.cu#L198)中的 `i` 按字节计，`j = i / sizeof(int)` 换成指针要前进的元素数。每条流分两次处理 256 MiB。每次 128 MiB 有 33,554,432 个 int，共 1024 × 512 = 524,288 个线程，每个线程正好处理 64 项。下标从零开始，Block 1 的线程 3 得到 `id = 1 × 512 + 3 = 515`。

| 第几次启动 | 数组起点 j | 第 1 项下标 | 第 2 项下标 | 第 64 项下标 |
| --- | ---: | ---: | ---: | ---: |
| 第一段 | 0 | 515 | 524803 | 33030659 |
| 第二段 | 33554432 | 33554947 | 34079235 | 66585091 |

第二次启动时传入的指针已偏移，核函数内部的首个局部下标仍是 515。[mem_init](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.cu#L88) 把下标当作值，所以第二段第一次读到 33554947，写进对应流的目标数组同一位置。每条流最后都要通过[整段 memcmp](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.cu#L227)。

### 两条时间线分别包含什么

令 A 对应 `st_low`，B 对应 `st_hi`，下标表示前后两段。CPU 依次提交 A₀、B₀、A₁、B₁。同一流内 A₀ 先于 A₁，B₀ 先于 B₁。两条流的结束事件均已提交后，CPU [先等待 A 的结束事件](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.cu#L214)，不会要求 B 等 A。B 可以在主机还在等 A 时完成。

[每条流的耗时](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.cu#L236)由各自的开始和结束事件给出。间隔可包含资源等待及其他流的工作。两条流起点各自记录，把耗时相加无法得到总耗时，单看两段区间也无法判断具体哪个线程块何时在哪个 SM 上运行。[NVIDIA 事件计时说明](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html)

在 T400、CUDA 13.2 上，原程序独立运行 5 次，A 和 B 的流内耗时中位数分别为 16.278 ms 和 8.311 ms。下面另用临时副本，保持提交顺序不变，创建后用 `cudaStreamGetPriority` 核对实际优先级，再在两流起始事件前记录并同步一个公共参考事件。每组 5 次，交换优先级后 A 和 B 的变量名仍保持原样。所有运行均通过两份数据的完整校验。

| 临时对照 | A 优先级 | B 优先级 | A 耗时中位数 | B 耗时中位数 | 先到达结束事件 |
| --- | ---: | ---: | ---: | ---: | --- |
| B 优先 | 0 | −5 | 16.787 ms | 8.551 ms | B，5 次 |
| A 优先 | −5 | 0 | 8.286 ms | 16.363 ms | A，5 次 |
| 同级 | 0 | 0 | 12.025 ms | 15.992 ms | A，5 次 |

本次观察到优先级影响完成时刻。不要从同级这组推断跨流先进先出，也不要用这几组时间推断固定加速比。一个例子是相机预览和离线批量处理同时占用 GPU 时，把影响下一帧显示的短核函数放在高优先级流中，最后用帧延迟验证效果。

[构建规则](../cpp/3_CUDA_Features/StreamPriorities/CMakeLists.txt#L24)针对 Linux 并跳过 aarch64。以下命令对应 T400 上的构建和原例，临时对照数据保存在同目录的离线演示中。

```bash
cmake -S cpp/3_CUDA_Features/StreamPriorities -B build/StreamPriorities -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/StreamPriorities --parallel 2
./build/StreamPriorities/StreamPriorities
```

## 一个 warp 怎样按奇偶分组

[原例核函数](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.cu#L72) · [逐轮点选线程和子组](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.html) · [NVIDIA 分组约定](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html#creating-cooperative-groups) · [binary_partition 接口](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/device-callable-apis.html#binary-partition)

[main](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.cu#L145) 准备 102400 个 int，输入占 400 KiB。[initOddEvenArr](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.cu#L58) 通过 `rand() % 50` 填入 0～49。设备上的输出只有三个 int，即奇数个数、奇数之和和偶数之和。先[在同一条流里拷入并清零](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.cu#L162)，然后启动一次核函数，[拷回三个值并等这条流完成](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.cu#L180)。偶数个数可由总数减去奇数个数得出。

### 同一个 lane 为什么能换组

[占用率接口](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.cu#L171)在本机 T400 上给出 6 个块，每块 1024 个线程。于是整个网格有 6144 个线程，192 个 warp。[循环](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.cu#L84)从网格内的线性编号开始，步长为 6144。取 Block 0 的首个 warp，第一轮读取下标 0～31，下一轮读取 6144～6175。各下标从 0 开始。

`cg::tiled_partition<32>(cta)` 按每 32 个线程划分块。`cg::binary_partition(tile32, elem & 1)` 在当前 32 个线程中按各自读到的值分组，返回调用线程所属的 `coalesced_group`。奇数的最低位是 1，偶数的最低位是 0。所有父组成员先参加分组，之后再按同一条件走各自分支。输入数组的位置和原 warp 中的 lane 均保持不变。一个组全是奇数或全是偶数时，只有一个非空子组。

| 首轮 lane | 输入 | 所属组 | 子组 rank | 子组大小 | 每个成员拿到的和 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 0 | 33 | 奇 | 0 | 17 | 433 |
| 1 | 36 | 偶 | 0 | 15 | 410 |
| 2 | 27 | 奇 | 1 | 17 | 433 |
| 3 | 15 | 奇 | 2 | 17 | 433 |
| 4 | 43 | 奇 | 3 | 17 | 433 |
| 5 | 35 | 奇 | 4 | 17 | 433 |
| 6 | 36 | 偶 | 1 | 15 | 410 |
| 7 | 42 | 偶 | 2 | 15 | 410 |

lane 3 读到 15，前面只有 lane 0、2 也读到奇数，所以它在奇数组排第 3，编号为 2。表只列前 8 个线程，组大小和总和覆盖全部 32 个。下一轮这个线程读到 `inputArr[6147] = 14`，前面两个偶数来自 lane 0、1。它在偶数组的编号也恰好为 2，拿到的和变为 452。该轮奇数组的新组长是 lane 2。

### 一轮为什么只用三次原子加

[奇数组](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.cu#L97)和[偶数组](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.cu#L115)分别用 `cg::reduce(subTile, elem, cg::plus<int>())` 求和。组内每个成员都参与归约并得到相同结果。只允许本组 rank 为 0 的线程提交本组贡献，可以避免重复相加。首轮实测如下。

| 写回者 | 全局目标 | 本组贡献 |
| --- | --- | ---: |
| lane 0 | `numOfOdds` | +17 |
| lane 0 | `sumOfOddAndEvens[0]` | +433 |
| lane 1 | `sumOfOddAndEvens[1]` | +410 |

其他 warp 也在更新这三个地址，所以组间仍需 `atomicAdd`。若直接逐元素更新，17 个奇数各做计数和求和，15 个偶数各做一次求和，首轮合计 49 次。先分组归约后只有 3 次。全偶时只需 1 次，全奇时只需 2 次。减少原子操作的次数不等于得到相同比例的加速，分组、分支和归约本身也有开销。

[循环尾部](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.cu#L130)的 `cg::sync(tile32)` 让原来的 32 个线程在进入下一轮连续读之前汇合。它只同步本 tile，无法替代不同 warp 之间的原子更新。这里 `102400 = 16 × 6144 + 4096`，最后一轮还有 128 个完整 warp。若修改长度，注意不能让同一 tile 只有部分线程进入要求全员到达的集体操作。

### 分组结果的实测核对

在 T400、CUDA 13.2 上，原例输出 50945 个奇数，奇数和 1272565，偶数和 1233938，推得 51455 个偶数。具体输入序列受本机 C 运行库影响。[源码末尾](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.cu#L187)只打印数据，随后释放主机锁页数组和设备数组。长期使用时也应回收流句柄。

用临时副本记录每个元素对应的 lane、子组编号、子组大小和归约值，逐项与 CPU 分组核对。原始输入覆盖 3200 组 32 元素，恰好每组都同时有奇偶数。另一组人工数据轮换全偶、全奇、只有 lane 3 为奇数、只有 lane 29 为偶数四种情况。两份 102400 元素输入的逐项记录和三个全局结果均通过核对。[演示](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.html)保留原输入首个 warp 的 17 轮和人工输入的四种分组。

```bash
cmake -S cpp/3_CUDA_Features/binaryPartitionCG -B build/binaryPartitionCG -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/binaryPartitionCG --parallel 2
./build/binaryPartitionCG/binaryPartitionCG
```

## 一次原子加怎样分出多个下标

[过滤分支](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L86) · [atomicAggInc](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L50) · [切换输入与申请顺序](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.html)

假设一组有 5 个线程要把正数写进同一个输出数组。由组长通过 `atomicAdd(counter, 5)` 一次预留连续的 5 个位置。每个成员用返回的旧值加上自己的组内编号，就有了唯一的写入下标。上一例 [binaryPartitionCG](#一个-warp-怎样按奇偶分组) 只需要组长写统计量。这次组长负责申请位置，每个入选线程仍要写自己的值。

### 先从过滤条件看数据去向

[main](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L322) 用 `rand() % 5` 填充 1000 万个 int。核函数的 `src` 和 `dst` 分别指向设备输入和输出，各预留 4000 万字节，足以应付全部通过的情形。`nres` 指向所有线程共享的一个设备 int，启动前[清零](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L348)。它在分配过程中表示已预留的位置数，核函数结束后才可把它当作写完的元素数。

[核函数启动](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L355)使用 19532 个块，每块 512 个线程。总步长为 10000384，超过数组长度，最后一个块前 128 个线程有数据，余下 384 个不进循环。本次每个有效线程最多处理一个元素。只要 `src[i] > 0`，该线程就进入 `atomicAggInc(nres)`，返回后执行 `dst[返回的下标] = src[i]`。

### 跟着 lane 6 走一次

把计数器设为 100，模拟前面已经预留了 100 个位置。用一个 warp 输入 A，前 8 项是 `[0, 3, 0, 2, 4, 0, 1, 2]`，剩下 24 项为 0。这个独立用例中，5 个通过过滤的线程在调用点形成同一组。所有编号从 0 开始。

| 原 lane | 输入 | 组内 rank | 广播前的 res | 广播后的 res | 最终写入 |
| --- | --- | --- | --- | --- | --- |
| 1 | 3 | 0 | 100 | 100 | `dst[100] = 3` |
| 3 | 2 | 1 | 0 | 100 | `dst[101] = 2` |
| 4 | 4 | 2 | 0 | 100 | `dst[102] = 4` |
| 6 | 1 | 3 | 0 | 100 | `dst[103] = 1` |
| 7 | 2 | 4 | 0 | 100 | `dst[104] = 2` |

1. [cg::coalesced_threads()](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L55) 在分支内取得同一 warp 此刻一起执行的活跃线程。lane 0 没通过，lane 1 成为组内 0 号。lane 6 前面有 1、3、4 三个成员，组内编号为 3。实际执行中，同一 warp 满足谓词的线程也可能分批到达，按每次实际形成的组计算。[NVIDIA 对活跃组的说明](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/device-callable-apis.html#class-coalesced-group)
2. [组长执行原子加](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L63)。计数器从 100 变为 105，lane 1 的局部变量 `res` 拿到旧值 100。其他成员的 `res` 仍为 0。原子操作保护同一计数器的读改写，其他组无法重复领取 100～104。[atomicAdd 的返回值](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#atomicadd)
3. [active.shfl(res, 0)](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L69) 由全组调用，第二个参数指定源成员的组内编号。这里所有成员都读到 lane 1 的 100。若这时再去读全局计数器，读到的可能已是 105 或更大的值。
4. [res + active.thread_rank()](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L74) 让 lane 6 返回 `100 + 3 = 103`。回到 [filter_arr](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L89)，它把 `src[6]` 的值 1 写到 `dst[103]`。若误加原 lane 号就会写到 106，超出本组范围。

### 两组先后申请会改变什么

另一个 warp 输入 B 仅 lane 0、2、4 非零，依次为 4、1、3。临时程序按指定顺序启动两个单 warp 核函数，共用一个从 100 开始的计数器。这样能分别复现两种分配次序，观察 `dst[100..107]`。

| 申请顺序 | A 的旧值 | A 中 lane 6 写入 | B 的旧值 | 8 个新值 | 最终计数 |
| --- | --- | --- | --- | --- | --- |
| A 先，B 后 | 100 | `dst[103]` | 105 | 3、2、4、1、2、4、1、3 | 108 |
| B 先，A 后 | 103 | `dst[106]` | 100 | 4、1、3、3、2、4、1、2 | 108 |

在一次网格启动中，哪个组先更新计数器没有按输入下标排序的保证。若要求保留输入相对顺序，可回顾 scan，对每个元素的 0/1 保留标记做排他前缀和，得到前面有几个元素被保留。[NVIDIA 对两种过滤方式的比较](https://developer.nvidia.com/blog/cuda-pro-tip-optimized-filtering-warp-aggregated-atomics/)

边界输入也从 100 开始。全零时没有线程调用 `atomicAggInc`，计数仍是 100。只有 lane 6 有效时它自己当组长，写到 100，计数变成 101。32 个线程都有效且组成一个活跃组时，组长一次加 32，全组写入 100～131，计数变成 132。

### 过滤结果怎样核对

[主机先拷回计数](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L358)，再据此申请 CPU 输出空间，只拷回有效部分。[CPU 逐个过滤](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L370)时可以直接递增局部计数。原例对过滤部分[只比较保留数量](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L395)，最后还会合并两个分桶测试的状态。[退出前](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L401)分别释放过滤所用的设备内存和主机内存。

本次 T400、CUDA 13.2 原程序输出 `Warp Aggregated Atomics PASSED`。另用临时程序对原版过滤核函数和记录下标的副本分别核对了值的出现次数。下表取决于本机 C 运行库的随机数序列，原例本身不打印这些数字。

| 值 | 0 | 1 | 2 | 3 | 4 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 输入 | 1,998,464 | 1,999,544 | 1,999,008 | 2,001,252 | 2,001,732 | 10,000,000 |
| 输出 | 0 | 1,999,544 | 1,999,008 | 2,001,252 | 2,001,732 | 8,001,536 |

记录版另检查了每个保留元素的组内编号、组大小、广播值和写入下标。8,001,536 个位置各写一次，读回值与对应输入一致。本次有 312,500 个组长执行原子加。首个 warp 的 26 个成员拿到的起点恰为 2665，lane 6 的组内编号为 4，把 1 写到 `dst[2669]`。启动顺序、编译结果和记录代码都可能影响各组拿到的区间。这里统计的是源代码中组长执行更新的次数，不能直接换算成加速倍数。

在仓库根目录构建并运行原例，计算能力 7.5 对应下面的 75。

```bash
cmake -S cpp/3_CUDA_Features/warpAggregatedAtomicsCG -B build/warpAggregatedAtomicsCG -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/warpAggregatedAtomicsCG --parallel 2
./build/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG
```

## 同一个桶里分别写下标和最大值

[main 的两个调用](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L387) · [点选 lane 3 和 lane 7](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.html#buckets) · [上一讲的单计数器](#一次原子加怎样分出多个下标)

例子里有三次独立计算，输入都来自 `d_data_to_filter`。前面过滤掉的 0 在后面是合法的桶号。看第 297、298 行的参数就能确定，求最大值用不到分桶的输出。

| 任务 | 由什么分组 | 组内谁更新全局状态 | 输出 |
| --- | --- | --- | --- |
| `filter_arr` | 进入 `src[i] > 0` 的活跃线程 | 组长给一个计数器加组大小，各成员再写值 | 保留的 `src[i]` |
| [mapToBuckets](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L127) | 活跃组内 `srcArr[i]` 相同的成员 | 每个子组的组长更新对应桶的写入位置，各成员再写下标 | 每个桶收到了哪些原下标 `i` |
| [calculateMaxInEachBuckets](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L230) | 同样按 `srcArr[i]` 分组 | 每个子组的组长提交一次组内最大值 | 每个桶对应的 `valueInBuckets[i]` 最大值 |

可以想象图像处理时已为每个像素分了类。`i` 是像素在一维缓冲区里的位置，`srcArr[i]` 是它的类别，`valueInBuckets[i]` 是它的亮度。一个任务要列出每类的像素位置，另一个只求每类最亮的数值。

### 桶号、组内编号和数组下标

[mapIndicesToBuckets](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L148) 给五个桶各预留 `NUM_ELEMS = 10,000,000` 个 int，足够容纳所有元素集中到任意一桶的情形。`d_indicesBuckets` 是一段连续的 200,000,000 字节显存。另有五个 int 存放各桶下一次可预留的绝对下标。为了能直接写 `indicesBuckets[返回值]`，[初值](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L159)设为 `桶号 × NUM_ELEMS`。

用单个 warp 复现上讲输入 A，保留原例的桶容量。下面是人工指定的两个输入数组，编号从 0 开始。后 24 个线程也进入桶 0。

```text
原下标 i          0   1   2   3   4   5   6   7   8～31
srcArr[i]         0   3   0   2   4   0   1   2   全 0
valueInBuckets[i] 11  7   36  12  25  8   42  90  全 0
```

[atomicAggIncMulti](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L97) 先取 `active`，再执行 `cg::labeled_partition(active, bucket)`。每个成员拿到自己所属的子组。同一父组中标签相同的成员可以相隔多个 lane。每个子组各自从 0 编号，其他 warp 也能有桶号相同的另一组。上次按奇偶分两组的 `binary_partition` 用的就是真假两种标签。这里允许多个整数标签，要求计算能力至少 7.0。[NVIDIA 分组接口](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/device-callable-apis.html#labeled-partition)

| 桶 | 本轮成员的原 lane | 组长 | 计数器初值 | 本轮更新后 | 组内最大值 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 0、2、5、8～31 | 0 | 0 | 27 | 36 |
| 1 | 6 | 6 | 10,000,000 | 10,000,001 | 42 |
| 2 | 3、7 | 3 | 20,000,000 | 20,000,002 | 90 |
| 3 | 1 | 1 | 30,000,000 | 30,000,001 | 7 |
| 4 | 4 | 4 | 40,000,000 | 40,000,001 | 25 |

1. 上讲的 lane 6 在五个正数里排第 4，rank 为 3。本次只有它的桶号为 1，所以自己当组长，在桶 1 内 rank 为 0，写 `indicesBuckets[10000000] = 6`。
2. 桶 2 有两个成员。lane 3 执行 [atomicAdd](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L111)，计数器加 2，返回旧值 20,000,000。[shfl](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L116) 在该子组中广播旧值。lane 3 加 0，lane 7 加 1。
3. 回到[写入语句](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L141)，得到 `indicesBuckets[20000000] = 3` 和 `indicesBuckets[20000001] = 7`。右侧为原下标 `i`。CPU 用末尾计数器减去桶起点，得到 20,000,002 − 20,000,000 = 2 项。

### 最大值来自谁又由谁提交

[主机另生成一份数值](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L265)。原例使用非负的 `rand()`，所以先把五个最大值清零。对可能全为负数的输入，初值应按实际值域选择，例如有符号 int 可以用 `INT_MIN`。

[atomicAggMaxMulti](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L208) 再次按标签分组。这里形参 `counter` 实际指向 `bucketsMax`。桶 2 的 lane 3 和 7 分别传入 12 和 90。`cg::greater<int>()` 返回两个操作数中较大的数，`cg::reduce` 让两名成员都拿到 90。提供 90 的是 lane 7，执行 `atomicMax(&counter[2], 90)` 的是组长 lane 3。其他组也会更新同一地址，所以仍然需要原子操作。这里忽略 `atomicMax` 返回的旧值，没有为各成员分配下标的需求，可以省去上讲的广播。[归约运算符](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/device-callable-apis.html#reduce-operators) · [atomicMax](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#atomicmax)

[演示中的三种初始状态](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.html#buckets)均已在 T400 上核对，后两种由临时程序直接预置桶 2 的计数器和已有最大值，模拟其他组先更新。

| 桶 2 已有项数 | 已有最大值 | lane 7 写入的下标 | 组内最大值 | 桶 2 更新后的最大值 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 20,000,001 | 90 | 90 |
| 3 | 60 | 20,000,004 | 90 | 90 |
| 3 | 99 | 20,000,004 | 90 | 99 |

### 两个分桶核函数的全量核对

[分桶启动配置](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L172) 和[求最大值启动配置](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L278)用整数除法得到 19,531 个块，每块 512 个线程，总步长 9,999,872。剩下的 128 项由全局编号 0～127 的线程在第二轮处理。例如线程 0 先读 0，再读 9,999,872。它在两轮的原 lane 相同，桶号可以改变。

在 T400、CUDA 13.2 上，临时程序用原版两个核函数处理 1000 万个按原例方法生成的输入。逐个取回每个桶的有效下标，检查是否越界、重复、漏掉或分到错误的桶，另用 CPU 对照五个最大值。全部通过。下表是本机这次记录，原程序只拷回计数器和最大值用于检查。

| 桶 | 末尾计数器 | 实际项数 | 最大值 |
| ---: | ---: | ---: | ---: |
| 0 | 1,998,464 | 1,998,464 | 2,147,483,578 |
| 1 | 11,999,544 | 1,999,544 | 2,147,482,561 |
| 2 | 21,999,008 | 1,999,008 | 2,147,482,882 |
| 3 | 32,001,252 | 2,001,252 | 2,147,483,611 |
| 4 | 42,001,732 | 2,001,732 | 2,147,482,359 |

### 桶的计数为什么可能被误判

[原例的检查](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L184)遇到第一个不匹配的桶就 `break`，这时 `finalElems` 只累计到了当前桶。给临时副本注入一组错误的回读计数器 `[10000000, 10000000, 20000000, 30000000, 40000000]`，它表示所有项都进桶 0。CPU 明明只期望 1,998,464 项，但第一个桶已让 `finalElems == NUM_ELEMS`，于是 `!allMatch && finalElems != NUM_ELEMS` 为假，原程序打印 PASSED。这里模拟的是校验逻辑的输入，正常运行的核函数没有产生这个错误。

[上游 PR #502](https://github.com/NVIDIA/cuda-samples/pull/502) 逐桶对照 CPU 计数，任一不匹配直接判失败。CPU 每个元素恰好计数一次，逐桶相等就保证总数也相等。另一处最大值校验中 `finalElems` 从未更新，直接使用比较结果即可。最后让进程退出状态和打印结果一致。分桶函数通过同一个清理路径释放两块主机数组和两块显存，包含 200,000,000 字节的索引数组。学习分支保留原例，修复分支没有改动核函数。

T400 上两版默认输入均通过。临时副本另外测试全部报入首桶、首两桶各偏差一项且总数相同、末桶少一项、全部报入末桶、一个桶的最大值错误、过滤数量错误。原版首种误报成功，其他五种打印 FAILED 且退出码为 0。修复版六种均打印 FAILED 且退出码为 1。在 `mapIndicesToBuckets` 调用前后用 `cudaMemGetInfo` 观察可用显存，本次原版减少 192 MiB，修复版净变化为 0。该差值是这次运行的观测值，分配请求按前面的实际字节数计算。

## 谁在等共享内存里的数据

[6 号常规版](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L711) · [5 号单阶段版](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L389) · [拖动 k 观察共享内存读写](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.html)

[枚举](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L70)列了 8 种核函数，命令行省略 `-kernel` 时默认选 0。先看 6 和 5，保持点积、数据布局、线程块大小不变，只比较一轮中怎样装入共享内存。[主机端 cudaMemcpyAsync](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L937) 把主机输入送到设备。核函数中的 `cuda::memcpy_async` 则由 GPU 线程发起，本例的源是 GPU 全局内存，目标是本块共享内存。

### 同一个线程搬入和消费的元素

[main 中的 matrixBlock = 32](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L1136) 只参与计算默认尺寸 10 × 4 × 32 = 1280。实际[块边长](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L91)是 16。[这两个版本的启动配置](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L943)为 80 × 80 个块，每块 16 × 16 = 256 个线程，共 8 个 warp。每块用两张 16 × 16 的 float 表 As、Bs，共 2048 字节静态共享内存。

下标从 0 起，线程与块的坐标写作 (x, y)，矩阵坐标写作 [行][列]。以 blockIdx = (1, 1)、threadIdx = (3, 2) 为例，块内线性编号 2 × 16 + 3 = 35，属于 warp 1 的 lane 3。这个线程写回 C 的第 18 行、第 19 列，在线性数组中的下标为 18 × 1280 + 19 = 23059。[内核末尾](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L470)只有一次标量赋值，原英文注释里提到的四个元素与该语句不符。

对这个块，aBegin = 20480，bBegin = 16。每轮 A 沿列前进 16 个元素，B 向下移动 16 行，步长为 20480 个元素。下表固定 k = 5，比较[搬入的两个元素](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L433)与[点积取出的两个元素](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L454)。

| 轮次 t | 线程 (3, 2) 搬到 As[2][3] | 搬到 Bs[2][3] | k = 5 读 As[2][5] | k = 5 读 Bs[5][3] |
| --- | --- | --- | --- | --- |
| 0 | A[18][3] 即 A[23043] | B[2][19] 即 B[2579] | A[18][5] 即 A[23045] | B[5][19] 即 B[6419] |
| 1 | A[18][19] 即 A[23059] | B[18][19] 即 B[23059] | A[18][21] 即 A[23061] | B[21][19] 即 B[26899] |

As[2][5] 由线程 (5, 2) 搬入，块内编号 37，属于 warp 1。Bs[5][3] 由线程 (3, 5) 搬入，编号 83，属于 warp 2。每轮同一组共享内存格子接收不同的源数据。第 t 轮的第 k 项取 A 的列号与 B 的行号都为 16 × t + k。

### 交给流水线与交给全块的等待

[6 号](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L754)直接赋值再同步。[5 号创建的 pipe](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L419) 作用域为 `cuda::thread_scope_thread`。`aligned_size_t<alignof(float)>(sizeof(float))` 表达 4 字节对齐且拷贝 4 字节，两个调用分别搬一个 float。

| 按执行顺序 | 这一步保证什么 |
| --- | --- |
| [producer_acquire → 两次 memcpy_async → producer_commit](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L429) | 本线程开始一个阶段，把 A 和 B 的两次拷贝作为同一批提交。提交本身不证明数据已经可读。 |
| [consumer_wait](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L441) | 调用线程等自己这批数据就绪。线程 (3, 2) 可以确认自己负责的两个格子，无法据此推断线程 (3, 5) 的工作也已完成。 |
| [第一次 __syncthreads](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L445) | 本块所有线程都执行完自己的等待再继续，随后允许跨线程读取共享内存中整行与整列的数据。 |
| [第二次 __syncthreads](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L462) | 全块都用完这一轮的元素，才能让更快的线程在下一轮覆盖相同位置。它不等其他块，也不让 CPU 参与。 |

本机 CUDA 13.2 的 `cuda/pipeline` 头文件中，`pipeline<thread_scope_thread>` 的 `producer_acquire()` 和 `consumer_release()` 都是空函数。此版本没有显式调用后者。单阶段版本在提交后紧接着等待，仅有一对缓冲区，尚未把下一轮的搬运与本轮乘加交错安排。其他流水线作用域的阶段管理要分别看。[NVIDIA 流水线说明](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/pipelines.html)

### 两个编译目标的搬运指令

[全局内存到共享内存的硬件异步拷贝](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)从计算能力 8.0 开始支持。下面按函数名分别截取 CUDA 13.2 生成的 PTX，列出循环里的关键指令。PTX 是编译结果，这里没有统计硬件指令的执行次数。

| 编译目标 | 6 号 MatrixMulNaive | 5 号 MatrixMulAsyncCopySingleStage |
| --- | --- | --- |
| compute_75 | `ld.global.f32` → `st.shared.f32` | `ld.global.u32` → `st.shared.u32` |
| compute_80 | `ld.global.f32` → `st.shared.f32` | `cp.async.ca.shared.global`，随后有 `cp.async.commit_group` 和等待指令 |

`u32` 在这里搬运 float 的 32 位原始内容，数据没有做浮点到整数的数值转换。两个目标的两个版本都保留了块级屏障。T400 为 7.5，运行验证使用该设备，compute_80 只做了交叉编译。

从仓库根目录分别复现两个版本。

```bash
cmake -S cpp/3_CUDA_Features/globalToShmemAsyncCopy -B build/globalToShmemAsyncCopy -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/globalToShmemAsyncCopy --parallel 2
./build/globalToShmemAsyncCopy/globalToShmemAsyncCopy -kernel=6
./build/globalToShmemAsyncCopy/globalToShmemAsyncCopy -kernel=5
```

若要看 PTX，可在同一目录执行以下命令。生成物放入临时目录，先定位 `MatrixMulAsyncCopySingleStage` 对应的 `.entry`，以免把另七个核函数的指令混在一起。

```bash
ptx_dir=$(mktemp -d)
for arch in 75 80; do
    nvcc --ptx -arch=compute_${arch} -std=c++17 -O3 --extended-lambda -ICommon \
        cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu -o "$ptx_dir/$arch.ptx"
    echo "compute_$arch"
    sed -n '/^\.visible \.entry .*MatrixMulAsyncCopySingleStage/,/^}/p' "$ptx_dir/$arch.ptx" | grep -E 'ld\.global|st\.shared|cp\.async|bar\.sync'
done
```

两次默认尺寸均打印 `Result = PASS`。编译器另对 [3 号核函数的共享状态](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L631)给出 #20054-D 警告，本讲未运行 3 号。

[默认输入](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L904)为 A 全 1.0f，B 全 2.10f。临时程序用原版 6、5 号核函数分别计算 1,638,400 个输出，两版逐项一致。数学结果为 2688，实际 C[23059] 均为 2688.01294，和逐步模拟 FP32 累加一致。单次计时差不代表硬件异步拷贝带来的加速。

常量输入难以发现取错地址。另用 `A[i] = i + 1` 和 `B[i] = -(i + 1)` 标记线性下标。临时记录版对两套输入、两种实现都跟踪了块 (1, 1) 中 256 个线程的 1280 项点积，核对了各自搬运的格子、实际参与乘法的格子以及最终写回值。

## 四个槽能提前搬几段

[4 号原版](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L479) · [逐轮对照四个槽](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.html#stages) · [PR #503 的两处改动](https://github.com/NVIDIA/cuda-samples/pull/503/files)

沿点积方向，每 16 项算一段。每段需要一张 16 × 16 的 A 小表和一张 16 × 16 的 B 小表。5 号核函数只有一对表，提交这一段就等待并使用。4 号把表扩成 [As 和 Bs 各四份](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L488)，每个块为这些数组占 4 × 2 × 16 × 16 × 4 = 8192 字节。这里称对应的 As[j]、Bs[j] 为槽 j。

理想的四槽调度同时容纳当前要算的一段和后面最多三段。先把 0、1、2、3 段的搬运提交，再等待最早的一批。第 0 段已经可以计算时，其余段的搬运可能还在进行。是否真正重叠取决于硬件和执行时序。T400 的计算能力是 7.5，走上一讲核对过的普通加载和存储路径。[NVIDIA 的流水线说明](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/pipelines.html) · [异步拷贝的硬件支持](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)

### 先分清计算位置和预取位置

| 变量 | 表示什么 | 怎么前进 |
| --- | --- | --- |
| [i](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L524) | 外层当前要计算的段号 | 算完 16 次乘加后加 1 |
| a、b | 当前计算段的 A、B 起点 | 分别前进 16 和 16 × wB，4 号代码中 b 自增但没有参与实际读取 |
| [iStage、aStage、bStage](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L532) | 预取循环下一候选段的编号和源地址 | 在外层循环开始前初始化一次，内层前进后保留，不会每轮回到 0 |
| [写入时的 j](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L536) | `iStage % 4` | 第 0、4、8 段都写槽 0 |
| [计算时的 j](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L559) | `i % 4` | 两个 j 位于不同作用域。计算段 1 时可以先向槽 0 提交段 4 |

[第 533 行](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L533)的 `aStage <= aEnd` 判断源矩阵里还有没有有效数据。收尾时内层计数仍可能前进，超过 aEnd 的候选不再提交拷贝。[B 的实际地址](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L545)用的是 `bStage + wB * threadIdx.y + threadIdx.x`。

### 跟着五段数据看槽 0

固定块 (1, 1)、线程 (3, 2)，仍然算 C[18][19]。为了恰好走五轮，实验用 A 为 32 × 80、B 为 80 × 48，C 的一维下标变为 18 × 48 + 19 = 883。A 每行按列分成五段，段内分别全为 1、2、3、4、5，B 全为 1。这里所有编号从 0 开始。

aBegin = 80 × 16 = 1280，aEnd = 1359，bBegin = 16。A 横向每段 16 项，B 下移 16 行，每段步长 16 × 48 = 768。线程 (3, 2) 负责各槽小表的 [2][3]。

| 段 | aStage | bStage | 写槽 | 自己搬入的 A、B 一维下标 | 本段贡献 |
| ---: | ---: | ---: | ---: | --- | ---: |
| 0 | 1280 | 16 | 0 | 1443、115 | 16 |
| 1 | 1296 | 784 | 1 | 1459、883 | 32 |
| 2 | 1312 | 1552 | 2 | 1475、1651 | 48 |
| 3 | 1328 | 2320 | 3 | 1491、2419 | 64 |
| 4 | 1344 | 3088 | 0 | 1507、3187 | 80 |

[原版预取上界](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L532)为 `aStage <= a + aStep * maxPipelineStages`。首轮上界是 1280 + 16 × 4 = 1344，等于 1344 也会进入，而且 1344 ≤ 1359，所以一口气提交 5 批，写槽顺序为 0、1、2、3、0。在 T400 的同步回退路径上，计算开始前段 4 已覆盖段 0。比如 k = 5，线程原本应从槽 0 读取 A[18][5] 和 B[5][19]，却读到了 A[18][69] 和 B[69][19]。B 全为 1，A 从 1 变成了 5。

| i | 修复版在这一轮新提交 | 读取槽号 | 原版实测段号 | 原版 Csub | 修复版实测段号 | 修复版 Csub |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0、1、2、3 | 0 | 4 | 80 | 0 | 16 |
| 1 | 4 | 1 | 1 | 112 | 1 | 48 |
| 2 | 无 | 2 | 2 | 160 | 2 | 96 |
| 3 | 无 | 3 | 3 | 224 | 3 | 160 |
| 4 | 无 | 0 | 4 | 304 | 4 | 240 |

默认输入 A 全 1.0f、B 全 2.10f，每段贡献一样，默认运行仍会显示 PASS。上面的次序来自 T400。真正使用异步拷贝的设备不应依赖冲突时的读写顺序。

### 改预取上界后为什么还要同步

把预取上界改为 `aStage < a + aStep * maxPipelineStages` 后，首轮只提交 0～3 段。第 1 轮开头要搬段 4，目标是刚刚用于计算段 0 的槽 0。上一讲中线程 (3, 2) 要读线程 (3, 5) 搬的 Bs[0][5][3]，两者位于不同 warp。若生产者先进入下一轮，它就可能把这个格子改成 Bs 中段 4 的数据。

- [consumer_wait() 和第一次块同步](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L551)让整块在读取前等到当前批次就绪。已提交的后续批次不必在这里全部完成。
- [consumer_release()](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L571) 操作的是线程自己的流水线。本机 CUDA 13.2 的这个线程级特化中它是空函数，无法让另一个 warp 也完成读取。
- [独立修复](https://github.com/NVIDIA/cuda-samples/pull/503/files)在释放后增加 `if (aStage <= aEnd) { __syncthreads(); }`。条件只依赖本块统一的循环位置。还有有效预取时，整个块都读完才能复用。所有段都已提交时，后面只计算，省去这次防覆盖的同步。

### 四槽实验的验证结果

T400、CUDA 13.2 上，原例 `./build/globalToShmemAsyncCopy/globalToShmemAsyncCopy -kernel=4` 的默认输入通过。上面五段实验由临时程序直接调用核函数，固定 3 × 2 个块，每块 16 × 16 个线程，逐项比较 CPU 参考值。两份带记录的临时副本还分别取回了表中的每轮累加结果。

| 版本 | 五段输入下的输出 | Compute Sanitizer 的 Racecheck |
| --- | --- | --- |
| 学习分支原版 | 1536 项全部为 304，期望 240 | 未报告冲突，顺序执行也可能读错段 |
| 仅改成严格小于 | 这次 1536 项都是 240 | 报告了共享内存读写竞争 |
| 限制预取数量并在复用前同步 | 1536 项都为 240 | 未报告冲突 |

修复副本还用 1、2、3、4、5、6、8、9、13、80 段分别测试全 1、A 逐段递增、B 逐段递增、两者都是带正负号的非均匀整数，40 组各运行 3 次，均与 CPU 结果一致。4、5、9 段的非均匀输入另通过 racecheck、synccheck、memcheck。SM 8.0 仅做编译对照，没有在该硬件上运行。

## 一次搬四个数由谁负责

[线程分工与 B 地址交互图](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.html#roles) · [前一讲的四槽实验](#四个槽能提前搬几段)

`globalToShmemAsyncCopy` 第三讲，仍然算 A[32 × 80] 乘 B[80 × 48]。每个块负责 C 的 16 × 16 个数，沿 K 分成 5 段。以下坐标都从 0 开始，线程写成 (x, y)，矩阵写成 [行][列]。固定块 (1, 1) 的线程 (3, 2)，它输出 C[18][19]，线性下标 18 × 48 + 19 = 883。

| 版本 | 一段内谁搬 A 和 B | 何时能读取和复用 |
| --- | --- | --- |
| [7 号普通赋值](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L832) | 每行前 4 个线程各搬两个 float4 | 一对表。计算前后各一次块同步 |
| [1 号单阶段](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L247) | 同样 64 人，改用两次异步拷贝 | 搬运者先等自己的拷贝，再全块同步。读完还要全块同步 |
| [0 号多阶段](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L148) | 同样 64 人，四对表循环使用 | 线程级流水线。原版仍有上一讲的预取上界和复用问题 |
| [2 号块级屏障](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L344) | 同样 64 人，拷贝绑定到同一个 bar | 一对表。全块先等拷贝完成，再等所有人读完 |
| [3 号分工](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L636) | 额外 32 人逐个 float 搬运，原有 256 人计算 | 块级流水线按槽协调生产者和消费者 |

### 搬第 12 到 15 列的线程算哪一列

[7 号核函数](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L803)用 `t4x = 4 * threadIdx.x` 定位连续四个 float 的起点。`t4x < 16` 选出 x = 0、1、2、3，分别负责两张共享小表同一行的第 0～3、4～7、8～11、12～15 列。x = 4 时起点已经是 16，直接跳过搬运。每行 4 个线程，共 64 个，分布在 8 个 warp 里，每个 warp 有两行。

`float4` 在这里占 16 字节，要求 16 字节对齐。`alignas(alignof(float4))` 保证共享数组起点对齐，整行的字节数和 `t4x * sizeof(float)` 也都是 16 的倍数。指针转换只改变如何解释地址，真正搬运发生在 `*A4s = *A4` 和 `*B4s = *B4`。1 号的 [shape4](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L232)把拷贝大小和对齐保证传给异步拷贝接口，调用者负责满足对齐条件。每段总量仍是 64 × 2 × 16 = 2048 字节，速度还取决于生成的指令和硬件。

以第 0 段的正确寻址为准，线程 (3, 2) 的 t4x = 12，搬入下面两组数据。

| 表中目的地 | 应读的源坐标 | 一维下标 |
| --- | --- | --- |
| As[2][12～15] | A[18][12～15] | 1280 + 80 × 2 + 12 = 1452，连续到 1455 |
| Bs[2][12～15] | B[2][28～31] | 16 + 48 × 2 + 12 = 124，连续到 127 |

[计算](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L855)仍用原来的 x 和 y。k = 5 时，As[2][5] 来自线程 (1, 2) 搬的第 4～7 列，Bs[5][3] 来自线程 (0, 5) 搬的第 0～3 列。线程 (3, 2) 这次乘法的两个数都是别人提供的。循环完 80 次乘加只写一个 C 元素。几个版本的英文注释提到每人写四个元素，复习时以 C 的实际写回语句为准。

### 只有 64 个搬运者为什么要等 256 次到达

[2 号屏障初始化](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L301)和每段循环里的两次等待要分开看。`bar` 是块内共享的屏障对象。初始化一次之后分阶段复用。`blockDim.x * blockDim.y = 256` 是本例每个阶段预期的线程到达次数。

1. 初始化后执行 `__syncthreads()`，让全块都能安全使用已经初始化的屏障。原版 `threadIdx.x == 0` 同时选中了 (0, 0) 到 (0, 15) 共 16 个线程。这个二维块只需 (0, 0) 执行一次 `init`，所有线程依然要走到同步点。
2. 64 个线程各发起两次 [cuda::memcpy_async](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L354)。目的地址在共享内存，源地址在全局内存，长度各 16 字节，最后的 `bar` 关联当前阶段。全体 256 个线程都调用[第一次 arrive_and_wait](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L360)。只有线程全部到达、关联拷贝全部完成，大家才能读取 As、Bs。拷贝完成的跟踪交给接口，初始化时不用手工再加 128。
3. [第二次 arrive_and_wait](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L374)已是下一阶段。等所有乘法都用完这一对表，下一轮才可以覆盖。这里没有绑定新的拷贝。参见 [NVIDIA 的拷贝与屏障示例](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)。

### 额外的一个 warp 怎样填满两张表

[3 号启动配置](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L949)是 16 × 18，共 288 个线程。输出仍是一块 16 × 16，所以 grid 高度按 16 除。日志里的 [WorkgroupSize](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L1055)用的是普通版本的 `threads.x * threads.y`，在这里会打印 256。

| threadIdx.y | 从 0 数的 warp | [任务分配](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L653) |
| --- | --- | --- |
| 0～15 | 0～7 | 256 个消费者。每人累加一个 C 元素 |
| 16 | 8 的前半 | 16 个生产者。x 固定为列，依次搬 0、2、4、6、8、10、12、14 行 |
| 17 | 8 的后半 | 16 个生产者。x 固定为列，依次搬 1、3、5、7、9、11、13、15 行 |

`rowId` 从 `threadIdx.y - 16` 开始，步长 `18 - 16 = 2`。每次分别搬 A 和 B 的一个 float。32 人 × 每人 8 行 × 两张表 × 4 字节，仍是每段 2 KiB。第 0 段 k = 5，线程 (3, 2) 乘的还是 As[0][2][5] 和 Bs[0][5][3]，现在分别由线程 (5, 16) 和 (3, 17) 提供。前者搬偶数行时经过第 2 行，后者搬奇数行时经过第 5 行。

[块内共享的四阶段流水线](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L631)把每个槽的写入与读完联系起来。生产者 `producer_acquire()` 等槽可写，发出该阶段的拷贝后调用  `producer_commit()`。消费者 [consumer_wait()](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L681) 等该槽就绪，做完 16 次乘加后 [consumer_release()](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L691)。一个线程释放只代表自己读完。

这里内层上界同样写了 `<=`。当有 5 段时，生产者可以尝试第 5 次申请，但要复用槽 0，必须等 256 个消费者都释放段 0。消费者在另外 8 个 warp，能在生产者等待期间完成乘加。上一讲 4 号的流水线归每个线程自己所有，缺少这项跨线程的保护。参见 [NVIDIA 流水线说明](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/pipelines.html)。

### 为什么默认通过换成带列标记的数据只得到 26

[7 号](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L840)、[1 号](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L252)、[2 号](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L350)读取 B 时用了 `a + wA * threadIdx.y + t4x`。对应 B 的式子应为 `b + wB * threadIdx.y + t4x`。[0 号](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L157)预取用的也应该是 bStage 和 wB。即使 A 和 B 行宽相同，两个起点也可能不同。若输出行数大于列数，照搬 A 的下标还可能超出 B 的分配范围。

取 A 全 1。B 的每一行只让列 16～31 为 1，其他列为 0。线程 (3, 2) 所求的 C[18][19] 应该读 B 的第 19 列，80 项全为 1。分清两个地址。

- 线程 (3, 2) 自己搬的 B 数据从 B[124] 开始才对。7 号原版读 B[1452]，即 B[30][12]。
- 线程 (3, 2) 在第 0 段 k = 5 真正乘的是 Bs[5][3]。提供它的线程 (0, 5) 搬四个数，再取其中下标为 3 的那一个。正确下标 16 + 48 × 5 + 3 = 259，对应 B[5][19] = 1。原版下标 1280 + 80 × 5 + 3 = 1683，对应 B[35][3] = 0。

7 号的错误地址每次 k 加一就增加 80，实际行宽只有 48。第 0 段的列号按 35、19、3 循环，只有 k = 1、4、7、10、13 时读到 1。对其余段同样取余，五段相加得到 5 + 5 + 6 + 5 + 5 = 26。[逐项点击看余数](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.html#roles)。

在 T400、CUDA 13.2 上，5 个原版的默认输入都显示 PASS。下面改用临时测试程序，在 3 × 2 个块上逐项比较 CPU 结果。官方命令行没有这两种输入模式。

| 版本 | A 全 1，B 带列标记，观察 C[18][19] | A 每段分别为 1～5，B 全 1 |
| --- | ---: | ---: |
| CPU 参考、原版 3 号 | 80 | 240 |
| 原版 7、1、2 号 | 26 | 240 |
| 原版 0 号 | 26 | 304 |
| 2 号只改为单线程初始化 | 26 | 240 |
| 修复副本 7、2 号 | 80 | 240 |

带列标记时，4 个原版宽拷贝核函数各有 1536 项与参考值不同。2 号只改 B 下标也能在这次测试中得到 80，不能据此判断多线程同时初始化屏障是安全的。0 号还存在提前覆盖，让 A 逐段递增就能把它和地址问题区分开。默认输入 A、B 各自为常数，读到同一矩阵里的其他值仍然相同。

- 7、2 号的[英文修复 PR #504](https://github.com/NVIDIA/cuda-samples/pull/504/files)独立于学习分支。另有 [PR #263](https://github.com/NVIDIA/cuda-samples/pull/263/files)涉及 0、1 号，[PR #503](https://github.com/NVIDIA/cuda-samples/pull/503/files)涉及 4 号。
- 修复副本 7、2 号以及原版 3 号都核对了 1、2、3、4、5、6、8、9、13、80 段和四种输入，另在 K = 80 下交叉检查 M = 16、32、64 和 N = 16、32、48，逐项匹配 CPU。SM 8.0 仅编译。
- 在 64 × 80 乘 80 × 32 的非均匀输入上，三者的 memcheck、synccheck 未报错。Racecheck 在 T400 上对 2 号修复前后和 3 号都报告了共享内存读写冲突。独立的 64 线程对照实验中，两组结果都正确，使用 `bar.arrive_and_wait()` 有报告，换 `__syncthreads()` 就没有。按 [NVIDIA 的工具支持说明](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#racecheck-support-for-cuda-barrier)，Racecheck 从 Ampere 才能识别 `cuda::barrier` 同步。T400 是 Turing，仍需在支持的设备上复查，不能把数值吻合当作没有竞争的证明。

## 一个 warp 如何算出一块矩阵

[simple_wmma_gemm 函数定义](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L643) · [五段累加和 256 个位置的交互图](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.html#wmma) · [核对自己能否算出地址](questions.md#为什么相同的下标能读到不同矩阵)

本例分三讲，建议投入 100%。每讲沿 D[18][19] 跟踪一条计算路径，复习时可按编号跳转。线性层和注意力里的矩阵乘法、推理算子的分块，以及从 CUDA C++ 到 PTX、SASS 的调用关系可以在这里接起来。先精读行列布局、warp 分工、fragment 和累加过程。具体 lane 的存储位置只用来理解一次真实执行。

### 按注释分段读矩阵乘法

重看搬运和计算时，可直接用[九步 WebGL 图和宏速查](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html)对照[各阶段的源码行号](#从显存跟到一次乘加)。想知道实际项目是否需要自己写这些循环，见[矩阵乘法实现的选择](#实际项目如何选择矩阵乘法实现)。

先读 [1.1　一个输出用哪些数](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L623)。等能指出 D[18][19] 用的是哪一行、哪一列，再选下一个编号。下表按阅读顺序排，代码里简版位于分块版后面。

| 复习哪一段 | 直接跳到源码中的中文注释 |
| --- | --- |
| 第一讲　简版，输入为 32 × 80 和 80 × 48 | [1.1　一个输出用哪些数](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L623) · [1.2　行列怎样换成地址](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L646) · [1.3　哪一个 warp 负责](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L656) · [1.4　四个 fragment 各存什么](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L665) · [1.5　取第一段的两个起点](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L683) · [1.6　让 16 变成 48](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L706) · [1.7　从 240 到 276](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L722) |
| 第二讲　分块版，在 4096 方阵中找 C | [2.1　为什么是 64 KiB](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L853) · [2.2　先固定一个 128 × 128 大块](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L257) · [2.3　同一格的两种分工](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L278) · [2.4　六个块怎样分任务](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L305) · [2.5　线程 36 搬入 C](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L330) · [2.6　读懂八张累加器小表](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L365) |
| 第三讲　仍用 4096 方阵，跟踪 A、B 和 D | [3.1　谁负责 A 和 B](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L418) · [3.2　每批 64 项](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L434) · [3.3　跟踪线程 16 和 152](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L453) · [3.4　一批分成四步](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L502) · [3.5　六个片段配成八次乘加](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L528) · [3.6　何时可以覆盖旧数据](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L561) · [3.7　线程 36 写回 D](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L569) |

容易混淆的两个 80 是不同的量。第一讲用 80 个数做一次点积。第三讲每次只搬 64 项，另留 16 个位置作填充，得到共享内存行跨度 80。第三讲的点积总长度仍是 4096。

### 把一层网络和一次乘法对上

以连续存储的 [torch.nn.Linear(80, 48)](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Linear.html) 为例。32 个 token 组织成 X[32][80]，权重 W[48][80]，投影结果为 X × Wᵀ。只看第 18 个 token 的第 19 个输出，计算要取 X 的第 18 行和 W 的第 19 行，各取 80 个数做点积。

- 用行主序 A 表示 X，用列主序 B 表示 Wᵀ。逻辑上 B 是 80 × 48，B[p][19] 与 W[19][p] 线性下标同为 19 × 80 + p，连续存放的 W 可以用另一种布局直接解释，省掉单独搬运转置数据。这是数学和地址布局的对应关系，实际框架会按形状、类型和硬件选择实现。
- 样例算的是 D = αAB + βC。普通无偏置线性层取 α = 1、β = 0 就有相同数学结果，带偏置时每一行都加同一向量。原例 C 是完整矩阵，并且简版即便 β 为 0 也会执行加载 C 的代码。α = β = 1 且维度匹配时，C 也可以表达一份残差。
- 注意力一个头中，QKᵀ 的行、列对应查询和键的位置。得分经过缩放、掩码和 softmax 后还会与 V 相乘。两次矩阵乘法之间有额外的操作。卷积也可通过 [implicit GEMM](https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/index.html) 按需要组织输入窗口，避免显式存下所有展开的图像块。
- 从库往下读，可用 [cuBLAS 的 GEMM 接口](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmex) 区分输入类型和计算精度，用 [CUTLASS 的分层分块说明](https://docs.nvidia.com/cutlass/4.3.1/media/docs/cpp/efficient_gemm.html) 定位线程块、warp 和指令分别负责的区域。模型里的算子不一定调用这份示例使用的 C++ WMMA 接口。

### 从线程坐标找一块输出

[宏定义](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L106)里局部尺寸 M、N、K 和 WMMA_M、WMMA_N、WMMA_K 都是 16。全局 M_GLOBAL、N_GLOBAL、K_GLOBAL 各为 16 × 256 = 4096。简版每次矩阵乘加的形状为 16 × 16 × 16，每个 warp 在整个 K 方向上重复 256 次，最终写 16 × 16 个输出。

[简版分支](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L911)设 blockDim = (128, 4, 1)。一块有 512 个线程，每行 4 个 warp，4 行共 16 个 warp。覆盖 64 × 64 个结果。默认尺寸若走这条分支会启动 64 × 64 个线程块。T400 上原例实际进入优化版，下面用临时程序单独调用简版。

沿用上一例的形状，A 为 32 × 80，B 为 80 × 48，C、D 为 32 × 48。下标从 0 开始，矩阵写 [行][列]，线程写 (x, y)。一个线程块能覆盖这个小实验，只有 2 × 3 个 warp 有有效输出，其余 10 个 warp 通过边界条件跳过计算。源码要求三个尺寸均是 16 的倍数，检查块起点并不能处理半块越界。

跟踪 blockIdx = (0, 0) 中的 threadIdx = (41, 1)。线程线性编号为 1 × 128 + 41 = 169，块内 warp 号 169 / 32 取整为 5，lane 号 169 % 32 = 9。同一 warp 的线程 x = 32～63，y 均为 1。

| [源码里的量](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L661) | 代入值 | 含义 |
| --- | --- | --- |
| warpM | (0 × 128 + 41) / 32 = 1 | 输出块行号，本例用 x 方向定位行 |
| warpN | 0 × 4 + 1 = 1 | 输出块列号，本例用 y 方向定位列 |
| aRow、cRow | 1 × 16 = 16 | A、C、D 的起始行 |
| bCol、cCol | 1 × 16 = 16 | B、C、D 的起始列 |
| aCol、bRow | i = 0、16、32、48、64 | A 向右取下一块，B 向下取下一块 |

这个 warp 写 D[16～31][16～31]。D[18][19] 在小块内的坐标为 [2][3]，在线性输出数组里是 D[18 × 48 + 19] = D[883]。这一节里输出坐标只能直接定位到一个 warp。

### 两个起点同为 1280 的原因

[lda、ldb、ldc](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L645) 的单位是元素。A 按行存，相邻两行起点相差 K = 80 个 half。B 按列存，相邻两列起点也相差 K = 80 个 half。C 和 D 按行存，相邻两行起点相差 N = 48 个 float。

| [第 0 段传入的指针](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L702) | 小块首元素 | 所选输出在段内 k = 5 时用到的元素 |
| --- | --- | --- |
| a + aCol + aRow × lda | A[16][0] → a + 1280 | A[18][5] → a[1445] |
| b + bRow + bCol × ldb | B[0][16] → b + 1280 | B[5][19] → b[1525] |
| c + cCol + cRow × ldc | C[16][16] → c + 784 | C[18][19] → c[883]，只在 K 循环结束后读取 |

前两行的基地址属于不同的数组，这一块的行、列编号恰好相等才让偏移相同。B 在[上一个例子](#为什么默认通过换成带列标记的数据只得到-26)按行存时，同一个逻辑元素的下标为 5 × 48 + 19 = 259。这里按列存时变成 19 × 80 + 5 = 1525。指针加 1 跳过一个对应类型的元素，不能再乘一次 sizeof。

### 从 fragment 到 D

1. [四个 fragment](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L671) 的前几个模板参数指定角色和乘加形状。A 是 M × K、B 是 K × N，均用 half。acc_frag 是 M × N 的 float 累加器，c_frag 先装输入 C，后保存加权结果。每个线程持有本地片段，32 个线程协同表示整个矩阵块。`fill_fragment(acc_frag, 0.0f)` 在 K 循环外清零一次。
2. [load_matrix_sync](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L702) 传片段、块首地址和跨行或跨列步长。A、B 的布局来自声明，加载 C 和存 D 时显式传 mem_row_major。这个接口要求起点 32 字节对齐，本例 half 步长为 8 的倍数，float 步长为 4 的倍数。整个 warp 都要以一致的指针和布局参与。这里没有等待其他 warp 的块级屏障。
3. [mma_sync(acc_frag, a_frag, b_frag, acc_frag)](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L716) 让整个 warp 共同做一次小矩阵乘加。第四个参数提供旧和，第一个参数接收新和。一次从数学上完成 16 × 16 个长度为 16 的点积并累加，共 4096 次标量乘加。下一轮继续累加到同一块。
4. [缩放和写回](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L730) 只在全部 K 段处理完以后执行。同类型同形状的两个累加器对相应位置统一做 `α × acc + β × C`，最后全 warp 调用 `store_matrix_sync` 写 D。C 本身保持不变。这些接口通过传入的片段或地址写结果，返回类型为 void，片段是局部对象，函数退出后无须手动释放。见 [WMMA 的接口约定](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-matrix-functions)。

[逐段实验](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.html#trace)使用 A[r][p] = 1 + r % 3 + ⌊p / 16⌋，B[p][c] = 1 + (c + 1) % 4，C 全为 10。对 D[18][19] 而言，B 的这一列均为 1。记录每次 mma_sync 后的输出小块，从局部下标 2 × 16 + 3 = 35 读出下面的累计值。

| i | 全局 p 范围 | A 第 18 行的值 | 本段贡献 | 实测累计 |
| ---: | --- | ---: | ---: | ---: |
| 0 | 0～15 | 1 | 16 | 16 |
| 16 | 16～31 | 2 | 32 | 48 |
| 32 | 32～47 | 3 | 48 | 96 |
| 48 | 48～63 | 4 | 64 | 160 |
| 64 | 64～79 | 5 | 80 | 240 |

[实际系数](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L874)为 1.1 和 1.2。D[18][19] = 1.1 × 240 + 1.2 × 10 = 276。相同的 C 项在最后只加一次。

### 两个 warp 会覆盖彼此的 fragment 吗

简版的 warp 4 和 warp 5 都执行[同一对加载语句](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L702)。第一轮，warp 4 的 A 从 a + 0 开始，warp 5 的 A 从 a + 1280 开始。它们都从 b + 1280 读 B 的同一片数据。各线程持有自己的局部 fragment，所以两组线程即使读同一个地址，加载结果也各自保存。进入下一轮时，同一 warp 才会用新的 A、B 片段替换上一轮输入，累加器保留之前的部分和。

对本次实验中的 float 累加器，整个 warp 对应 256 个输出，每个线程有 8 个局部元素。统一缩放时，线程直接把两个同类型片段里相同下标的元素配对。调用 [store_matrix_sync](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L748) 时，整个 warp 指定相同的小块起点 d + 784、行跨度 48 和行主序布局，WMMA 将局部坐标 [2][3] 的结果写到 d[784 + 2 × 48 + 3]，即 d[883]。代码无需查找保存该值的线程。

### 从一次位置实验看 lane 和寄存器

另一次实验中 A、B 置零，β 置一，C 的每个元素填入自身的线性下标。在临时记录版中把全部 c_frag.x 复制出来，在 CPU 端解读。线程 (41, 1) 的 [lane 9 实测](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.html#lanes)如下。

| x 下标 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 下标标记 | 882 | 883 | 1266 | 1267 | 890 | 891 | 1274 | 1275 |
| 课堂输入的 acc_frag | 960 | 240 | 1600 | 400 | 960 | 240 | 1600 | 400 |
| 课堂输入的 c_frag 最终值 | 1068 | 276 | 1772 | 452 | 1068 | 276 | 1772 | 452 |

这次恰好由 lane 9 的 x[1] 保存 D[18][19]。不同架构和编译版本可以改变对应关系。统一的逐元素缩放可以直接遍历 x，需要根据行列选择不同操作时，应先把片段存到布局明确的内存中。本机 a_frag 和 b_frag 每线程的 num_elements 是 16，两个 float 累加器均为 8，不能把 256 / 32 当作所有输入片段的通用存储规则。

CUDA 13.2 面向 sm_75 编译，简版的 PTX 中有 `wmma.load.a`、`wmma.load.b`、`wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32` 和 `wmma.store.d`。另编译一个只保留单次 16 × 16 × 16 乘加的最小核函数，观察到一条 PTX wmma.mma 对应四条 SASS `HMMA.1688.F32`。这只描述本次编译，无法据此推出芯片上专用单元的数量、吞吐率或加速比。

### 原样运行和单独验证简版

在仓库根目录运行 `./build/cudaTensorCoreGemm/cudaTensorCoreGemm`。本机 T400 的每个 SM 共享内存为 65,536 字节，等于样例的申请量。[主机端](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L888)选择 compute_gemm。[CPU_DEBUG](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L87) 默认为 0，计时完成不代表程序已逐项校验。

临时测试程序直接调用原版 simple_wmma_gemm。课堂输入的 1,536 个结果全部与[源码中的 CPU 参考实现](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L756)一致。额外验证 M ∈ {16, 32, 64, 80, 128}、N ∈ {16, 48, 64, 80, 144}、K ∈ {16, 32, 80, 128} 的 100 种组合，450,560 项最大绝对误差约 1.53 × 10⁻⁵。另用原例初始化函数生成 4096 方阵，简版抽查 258 个输出，最大绝对误差约 4.88 × 10⁻⁴。所有测试尺寸均为 16 的倍数。

## 同一块矩阵为什么要分两次工

[cudaTensorCoreGemm 第二讲交互图](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.html#block) · [启动分支](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L858) · [compute_gemm](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L259) · [换个坐标自测](questions.md#同一个元素能从两个指针找到吗)

第二讲。在投影层中，同行的多个输出通道会用到同一行输入，很多 token 又会用到同一组权重。增大每个线程块计算的区域，就有机会让一次搬入的数据服务更多点积。这里先跟踪 C 的搬运，把线程块、warp 和一次 WMMA 各自负责的范围分开，下一讲再沿 K 看 A、B 的复用。

### 先定输出范围再计算资源

[分块常量](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L179)里的 ROW 表示沿一行向右排，COL 表示沿一列向下排。行列坐标从 0 开始。以下形状均按行数 × 列数写。

| 层次 | 高度 | 宽度 | 输出元素数 |
| --- | ---: | ---: | ---: |
| 一个 16 × 16 子块 | 16 | 16 | 256 |
| 一个 warp 的 8 个子块 | 2 × 16 = 32 | 4 × 16 = 64 | 2048 |
| 一个线程块的一轮工作 | 4 × 32 = 128 | 2 × 64 = 128 | 16384 |
| 全部大块 | 32 × 128 = 4096 | 32 × 128 = 4096 | 16777216 |

一个 warp 持有 `c[2][4]` [累加器数组](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L376) 这 8 个 float 累加器片段，每个线程在每个片段里有 8 个 float，共 64 个累计值。256 个线程合计 16,384 个，正好覆盖整块。这个 64 只统计累计值。本机 CUDA 13.2、sm_75 查询到原版 compute_gemm 每线程使用 204 个寄存器，简版为 36，二者都没有报告寄存器溢出到本地内存。增加复用也会增加寄存器压力。

[SHMEM_SZ](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L867) 取两种用途的较大值。动态共享内存在当前块存活期间由不同阶段复用，单位为字节。

| 阶段 | 使用方式 | 需要的容量 |
| --- | --- | ---: |
| C 搬入，装到累加器 | 128 × 128 个 float | 64 KiB |
| 按 K 分段搬入 A、B | 两张 128 × (4 × 16 + 16) 的 half 表，最后 16 个位置为填充 | 40 KiB |
| D 准备写回 | 128 × 128 个 float | 64 KiB |

[shmem](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L264) 声明为每行 80 个 half，以便访问 A、B。处理 C 和 D 时重新从同一基址按 float 寻址，行跨度为 128 个 float。这里没有把 half 的数值转换成 float。共享内存中的旧内容会在允许覆盖后被下一阶段改写。

本机 T400 有 6 个 SM，每个 SM 共 64 KiB 共享内存，单块默认上限 48 KiB，显式申请后的单块上限 64 KiB。原例 [cudaFuncSetAttribute](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L893) 为该核函数设置动态共享内存上限 65536，启动配置第三项再指定每块使用 65536 字节。实测该函数静态共享内存为 0，资源占用接口给出每个 SM 最多同时驻留 1 个这样的块。源码判断的是每 SM 总量，移植时还要看静态加动态用量是否满足设备的每块 opt-in 上限。[CUDA Runtime 的函数属性约定](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html)

### 六个线程块如何覆盖一千零二十四块输出

[启动配置](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L897) 的网格大小取设备 SM 数。启动 6 个线程块并不指定各块的物理 SM 编号。每个线程块反复执行 [block_pos 循环](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L310)，同一块的后一个编号比前一个多 6。0 号块处理 0、6、12、18、24、30、36……，3 号块处理 3、9、15、21、27、33……。实际记录到的六个块各处理 171、171、171、171、170、170 个大块。

把 p = block_pos 先换成行列坐标。矩阵每行 32 个大块，一个大块每边 8 个 WMMA 子块，每个子块每边 16 个元素。

| p | 大块坐标 | block_tile_i、block_tile_j | 首元素坐标 |
| ---: | --- | --- | --- |
| 0 | (0, 0) | (0, 0) | [0][0] |
| 6 | (0, 6) | (0, 48) | [0][768] |
| 31 | (0, 31) | (0, 248) | [0][3968] |
| 32 | (1, 0) | (8, 0) | [128][0] |
| 33 | (1, 1) | (8, 8) | [128][128] |
| 1023 | (31, 31) | (248, 248) | [3968][3968] |

源码中 i = (p × 8 / 256) × 8，整数除法舍去余数。j = (p × 8) % 256。它们指向左上角的 16 × 16 子块，分别再乘 16 才是全局起始行列。

### 从大块坐标到共享内存下标

以 [block_pos = 33](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L319) 为例。大块坐标 (1, 1)、左上角小块坐标 (8, 8)、首元素坐标 [128][128] 指向同一个起点。每个方向上都有 1 × 128 = 8 × 16。搬运时，每个 warp 负责一排小块，所以 warp 1 从全局第 (8 + 1) × 16 = 144 行开始，起始列仍是 8 × 16 = 128。

比较两轮工作中的同一个块内坐标 [18][19]。以下一维下标均以 float 为单位，各线程块独立使用自己的共享内存。

| block_pos | 全局坐标 | 显存下标 | 块内坐标 | 共享下标 |
| ---: | --- | ---: | --- | ---: |
| 0 | [18][19] | 73747 | [18][19] | 2323 |
| 33 | [146][147] | 598163 | [18][19] | 2323 |

两个循环里的 i 有不同的单位。[搬运时](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L343)，i 每加 1 下移一行元素。warp 1 的 lane 4 在 i = 2 时搬入第 18 行的第 16～19 列。[装入片段时](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L380)，i 每加 1 下移一排 16 行的片段，j 每加 1 右移 16 列。warp 0 在 i = 1、j = 1 时取出包含目标的整张小表。两种分工对同一位置的计算如下。

```text
搬运    (1 × 16 + 2) × 128 + (4 × 4 + 3) = 2323
读片段  (1 × 16 + 2) × 128 + (1 × 16 + 3) = 2323
```

### 同一个数经过两个 warp

下面跟踪第一块 C[18][19]，全局行宽为 4096，线性下标 73,747。对照第一讲临时小矩阵时，那里行宽只有 48，所以同一坐标下标为 883。

1. [搬入指针](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L292)按完整行分工。warp w 搬行 16w～16w+15 的全部 128 列，共 2048 个数。这里的 stream 指连续搬运用的内存指针。每次 [int4 赋值](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L356) 整体复制 16 字节，即 4 个 float 的原始位。转成 int4 指针之后加 1 跨过 16 字节。第 18 行由 warp 1 在循环 i = 2 时搬。lane 4 即线程 36 搬列 16～19。全局源下标 73,744～73,747，目标是共享内存中 float 下标 2320～2323。
2. [第一次块同步](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L361)让 8 个 warp 都搬完 C，再按计算区域读。相邻 32 个 lane 合起来刚好覆盖一行，每次覆盖 512 字节。不能据此断言只产生一笔硬件访存。
3. [计算指针](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L284)把同一块数据按 4 行 × 2 列划分。warp w 从第 (w / 2) × 32 行、第 (w % 2) × 64 列开始算 32 × 64 个输出。warp 0 负责行 0～31、列 0～63。这里查找 `c[1][1]`。[第二行第二列片段的起点](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L389)为 16 × 128 + 16 = 2064，目标在该子块局部 [2][3]，共享下标 2064 + 2 × 128 + 3 = 2323。传给 WMMA 的行跨度仍是 128。标号实验中 warp 0 的 lane 9 在 c[1][1].x[1] 读到 73,747。这个映射只描述这次编译。
4. [第二次块同步](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L398)等所有线程把 C 读进累加器，再允许 A、B 改写共享内存。后面的 C 缩放使用各线程的局部片段。两次同步分别保护 C 的写后读和读后覆盖。

### 初值、精度和速度

[第 300 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L300)先令 β 变为 β / α，[第 413 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L413)把 C 乘以新系数作为初值。这样原地累加 AB，最后[统一乘 α](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L587)。数学上 α × (AB + βC / α) = αAB + βC，要求 α 非零。有限精度下，两种顺序的舍入会不同。

- 位置实验用 A、B 全 0，α = β = 1，C 的每个 float 写入线性下标。记录版核对了全部 1024 个大块的分配和第 0 块 16,384 个片段位置。原核函数的 D 与 C 全部一致。
- 数值实验把第一讲的点积规则保留在 4096 方阵的前 80 项，后续乘积置零。C 全为 10 时，所选位置的初值约 10.909091，加上 240 得到约 250.909088，最后为 276。另用 C[r][c] = (r + c) % 59 进行对照，三组输入的原版和记录版输出均逐项相同。
- 临时程序用原始初始化函数生成同一组 4096 方阵。两种原核函数各预热一次、交替执行六次，用 CUDA 事件计时，简版与优化版中位数分别约 526.39 和 529.03 ms。两者所有输出的最大绝对差约 0.0004883，另以双精度参考抽查了 258 项。这里的计时只描述本机这次运行。
- 同一个 128 × 128 输出区域、一次 K = 16 的切片，简版 64 个 warp 分别读取两张 16 × 16 的 half 表，按逻辑请求量算共 64 KiB。优化版在块内复用 128 × 16 的 A 和 16 × 128 的 B，合计 8 KiB。从源码推导的请求量不等于实际 DRAM 流量。缓存命中、同步、寄存器与共享内存开销都会影响端到端速度，定位瓶颈还需要性能计数器。可对照 [CUTLASS 的多级分块和输出重排](https://docs.nvidia.com/cutlass/4.3.1/media/docs/cpp/efficient_gemm.html)。

## 六个输入片段如何完成八次乘加

[compute_gemm 搬运和计算](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L420) · [滑动点积下标 p，观察两组实测值](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.html#chunks) · [换一批还能找到搬运线程吗](questions.md#换一批还能找到搬运线程吗)

把线性层的 A 看成每个 token 的输入，B 的一列是一组输出权重。要算出第 18 行、第 19 列的加权结果，就沿输入维度 p 做点积，最后得到 D[18][19]。同一行输入会用到许多列的权重，同一列权重会被许多行输入使用。这个例子把复用分成两级。块内先通过共享内存让多个 warp 复用同一批数据，warp 内再通过 fragment 让多个输出子块复用相同的输入片段。

### 分清一批和一步

下标从 0 开始，固定观察 `block_pos = 0`。前面计算的是输出大块编号，这一节用 p 表示点积中的全局下标。每轮[外层循环](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L440)让 8 个 warp 合搬 128 × 64 的 A 和 64 × 128 的 B。[内层循环](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L508)每步消耗其中的 16 项，4 步用完一批。每个目标片段在 64 批中更新 64 × 4 = 256 次。

| tile_k，以 16 项为单位 | 这批覆盖的 p | k_step = 0 | k_step = 1 | k_step = 2 | k_step = 3 |
| ---: | --- | --- | --- | --- | --- |
| 0 | 0～63 | 0～15 | 16～31 | 32～47 | 48～63 |
| 4 | 64～127 | 64～79 | 80～95 | 96～111 | 112～127 |
| 252 | 4032～4095 | 4032～4047 | 4048～4063 | 4064～4079 | 4080～4095 |

每步中的第 q 项满足 `p = (tile_k + k_step) × 16 + q`，q 从 0 到 15。q 只用于解释矩阵运算。程序通过一次 warp 级 WMMA 调用完成整个 16 × 16 × 16 的乘加。

### 从显存到两条共享内存行

[warp_ptr](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L430) 选起点。warp 0、1、2、3 依次搬 A 的 0～31、32～63、64～95、96～127 行。warp 4、5、6、7 按同样的区间搬 B 的列。B 按列存放，沿一列走，p 每增加 1 就前进一个 half。共享内存前 128 行放 A，后 128 行放 B，第 19 列 B 对应共享内存第 128 + 19 = 147 行。

[拷贝宏](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L161)默认选择 CHUNK_K = 4。一行有 4 × 16 = 64 个有效 half，占 128 字节。一个 int4 搬 16 字节，保留 8 个 half 的原始位。因此一行需要 8 个 lane。一个 warp 的 32 个 lane 分成 4 组，一轮共搬 512 字节，8 轮搬完 32 行或列。第 451、465 行英文注释描述的半个 warp 一行适用于 CHUNK_K = 8，届时每行需要 16 个 lane。后一种配置仅按源码推算。

把 [lane_ptr](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L462) 和 [8 轮拷贝](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L480)拆开。以下 i 是搬运循环下标，整数除法向下取整。

```text
line  = 32 × (warpId % 4) + laneId / 8 + 4 × i
start = 8 × (laneId % 8)
全局起点 = line × 4096 + tile_k × 16 + start
共享起点 = shmem[(搬 A 时为 0，搬 B 时为 128) + line][start]
```

指针先按 half 计算行列起点，强转成 int4 指针以后再加 1 就跨 8 个 half。下一轮把指针转回 half*，前进 4 × 4096 个 half。共享内存里的行号同时加 4。

- 线程 16 是 warp 0 的 lane 16。它依次负责 A 的 2、6、10、14、18、22、26、30 行。i = 4 时轮到第 18 行。
- 线程 152 是 warp 4 的 lane 24。它依次负责 B 的 3、7、11、15、19、23、27、31 列。i = 4 时轮到第 19 列。
- 两个 lane 的组内编号都是 0，负责每批的前 8 项。下面所有全局下标都以对应矩阵的 half 元素为单位。

| p | 搬 A 的线程、全局下标 | 搬 B 的线程、全局下标 | 两个共享内存位置 | 课堂输入中的乘积 |
| ---: | --- | --- | --- | ---: |
| 5 | 16，73733 | 152，77829 | [18][5]、[147][5] | 1 × 1 |
| 21 | 18，73749 | 154，77845 | [18][21]、[147][21] | 2 × 1 |
| 37 | 20，73765 | 156，77861 | [18][37]、[147][37] | 3 × 1 |
| 53 | 22，73781 | 158，77877 | [18][53]、[147][53] | 4 × 1 |
| 69 | 16，73797 | 152，77893 | [18][5]、[147][5] | 5 × 1 |

### lane_ptr 和读取数据的区别

[第 462 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L462)只计算显存中的源地址。[第 488 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L488)才通过 `*lane_ptr` 读取 16 字节，写到共享内存。在大块 33 的第一批，warp 0 的 lane 17 从 A 第 128 行开始，先用 17 / 8 = 2 下移到第 130 行，再用 17 % 8 = 1 向右跨过一个 int4，即 8 个 half。第一次搬 A[130][8～15] 到 shmem[2][8～15]。之后每次跨过 4 行，i = 4 时搬 A[146][8～15] 到 shmem[18][8～15]。

接下来 k_step = 0 的一次乘加就会一起用到这些输入。对于 D[146][147]，线程 16 和 17 分别搬了 A 第 146 行的前 8 项和后 8 项，线程 152 和 153 搬了 B 第 147 列的相同两段。同步后，warp 0 从共享内存装入 a[1] 和 b[1]。由整个 warp 共同更新 c[1][1]，不要求读取输入的线程独自负责对应输出。

### 每行为什么留出十六个 half

[共享内存声明](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L264)中，一行有 64 个数据位置和 16 个填充位置，行跨度为 80 个 half。WMMA 的载入参数也要传 80。选 p = 5 时，两个共享内存下标为 18 × 80 + 5 = 1445 和 147 × 80 + 5 = 11765。共占 256 × 80 × 2 = 40 KiB，其中 8 KiB 是填充。前面搬 C 和最后写 D 时，这块内存改按 128 列 float 使用。

共享内存连续的 32 位字依次分配到 32 个 bank。把首地址所在的 bank 记为相对 0，每两个 half 占一个 32 位字，所以相对 bank 编号为 `(half 下标 / 2) % 32`，除法取整。每行 64 个 half 时，行跨度是 32 个字，行首依次落在 0、0、0、0。填充的 16 个 half 占了接下来的 8 个字，下一行便从 bank 8 开始。每行 80 个 half 时，行跨度为 40 个字，行首依次落在 0、8、16、24，再回到 0。这样错开一些行首，同时多出的 16 个 half 恰好是 32 字节，保留了 WMMA 片段起点要求的 256 位对齐。是否发生 bank 冲突还要看同一条访存指令如何访问这些位置，本次没有测量冲突次数。[NVIDIA 的 bank 映射说明](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks) · [WMMA 的指针对齐和跨度](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-matrix-functions)

### 为什么只在 i 等于零时读 B

[第 499 行同步](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L499)让整个块等到本批 A、B 写完。此后 8 个 warp 都参加计算。以 k_step = 0 为例，warp 0 读入 A 的 0～15 和 16～31 行，并与 B 的 0～63 列配对。A 片段起点在共享行 0、16，B 在共享行 128、144、160、176。每个片段覆盖 16 × 16 个数。k_step 改变时，共享列起点变为 16、32、48。

| warp 0 的输出 | b[0]，列 0～15 | b[1]，列 16～31 | b[2]，列 32～47 | b[3]，列 48～63 |
| --- | --- | --- | --- | --- |
| a[0]，行 0～15 | ① c[0][0] | ② c[0][1] | ③ c[0][2] | ④ c[0][3] |
| a[1]，行 16～31 | ⑤ c[1][0] | **⑥ c[1][1]** | ⑦ c[1][2] | ⑧ c[1][3] |

[第 531 行的条件](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L531)只包住 B 的加载。i = 0 时，每次换 j，先加载一张 b[j]，随即乘加。i = 1 时，加载新的 a[1]，依次重用前面的四张 b[j]。因此每个 warp 每步调用 6 次 load_matrix_sync、8 次 mma_sync。每张 A 用了 4 次，每张 B 用了 2 次。下一步重新装入 6 个输入，8 张 c 继续累加。跨 warp 看，warp 0 和 1 都用前 32 行 A，warp 0、2、4、6 都用前 64 列 B。

第 ⑥ 次的结果覆盖输出行 16～31、列 16～31。目标 D[18][19] 在其中的局部坐标为 [2][3]。k_step = 0 时的 A、B 片段首地址是 shmem[16][0] 和 shmem[144][0]，第 5 项就取 shmem[16 + 2][5] 和 shmem[144 + 3][5]。整个 warp 协作计算。记录版读到 lane 9 的 c[1][1].x[1] 与这个坐标的值一致，跨平台定位元素仍用 store_matrix_sync 和矩阵下标。

[第 566 行同步](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L566)等整个块读完这批数据，下一批的 p = 69 才能覆盖 p = 5 的位置。四个 k_step 之间只读同一批共享数据，不会中途覆盖。最后一批结束也要同步，接下来会向同一块内存写 D。

### 输出怎样回到线程 36

课堂输入延续前两讲，方阵边长 4096，前 80 项按第一讲生成，其后乘积全为零。C 为 10，α 为 1.1，β 为 1.2。目标值从 βC / α ≈ 10.909091 开始累加。

| 全局 p 范围 | 增加的点积 | T400 记录的累计值，约 |
| --- | ---: | ---: |
| 0～15 | 16 | 26.909090 |
| 16～31 | 32 | 58.909088 |
| 32～47 | 48 | 106.909088 |
| 48～63 | 64 | 170.909088 |
| 64～79 | 80 | 250.909088 |
| 80～4095 | 0 | 250.909088 |

[统一乘 α](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L587)后得到 276。warp 0 按 128 个 float 的行跨度把 c[1][1] 写入共享内存，起点为 16 × 128 + 16 = 2064。局部 [2][3] 对应 2064 + 2 × 128 + 3 = 2323。[第 598 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L598)等整个块写完 D，接下来按连续行读。warp 1 的 lane 4 即线程 36 在 i = 2 时读取 2320～2323，一次 int4 搬 4 个 float，把 [540, 804, 1068, 276] 写入 D[73744～73747]。[第 619 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L619)等整个块读完共享内存里的 D，下一轮 block_pos 就能用新 C 覆盖它。整段同步只涉及本线程块。

### 换到位置 33 后哪些下标会变

沿用[第二讲的坐标](#从大块坐标到共享内存下标)，从 C[146][147] 追到 D[146][147]。以下是按课堂输入推算的结果。输出位置在大块 33 内仍为 [18][19]，行列的全局起点都是 128。固定一项 p = 5，A 的行号和 B 的列号要加上各自的大块起点。点积方向的 p 在两个大块中都从 0 走到 4095。

| 对照项 | 大块 0 | 大块 33 |
| --- | --- | --- |
| 线程 16 读 A | A[18][5]，half 下标 73733 | A[146][5]，half 下标 598021 |
| 线程 152 读 B | B[5][19]，half 下标 77829 | B[5][147]，half 下标 602117 |
| 写入共享内存 | shmem[18][5] 和 shmem[147][5] | shmem[18][5] 和 shmem[147][5] |
| warp 0 更新的片段 | c[1][1] 内的 [2][3] | c[1][1] 内的 [2][3] |
| 线程 36 写 D | D[18][19]，float 下标 73747 | D[146][147]，float 下标 598163 |

B 的全局列号 147 和共享行号 147 在大块 33 中碰巧相等。前者是大块起始列 128 加块内列号 19，后者是 A 占用的 128 条共享行加块内列号 19。换到大块 0，全局列号变成 19，共享行仍是 147。

用前 80 项的课堂规则，A 第 146 行每 16 项的值依次为 3、4、5、6、7，B 第 147 列对应的值均为 1。之后乘积为零。点积为 16 × (3 + 4 + 5 + 6 + 7) = 400，D[146][147] = 1.1 × 400 + 1.2 × 10 = 452。[WebGL 写回图](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html#write)默认跟踪大块 33。[原第三讲的实测图](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.html#chunks)跟踪大块 0 的 D[18][19]，课堂输入下该位置的实测结果为 276。

### 两组输入如何核对

在 T400 上用临时程序分别调用原版 compute_gemm 与增加记录的副本。两组输入都沿用示例的 4096 方阵和启动配置，输入数据特意构造。原例的随机输入不会固定得到 276。

第二组让 p 从 0 到 4095 都按同一规则取值，避免后面大片零掩盖搬运错误。A[r][p] = (3r + 7p) % 13 − 6，B[p][c] = (5c + 11p) % 17 − 8，C[r][c] = (r + c) % 9，α = β = 1。目标初值 1，第一步后为 −7，第一批后为 67。最后一步由 −37 加上 −13 得到 −50，线程 36 搬出的四个 float 是 [−1, 65, 37, −50]。

- 每组分别比较了原版与记录版 16,777,216 个最终输出，逐项相等。
- 对第一个 128 × 128 大块，分别核对了 64 批共 131,072 次 int4 拷贝的起止位置，以及写入的 1,048,576 个 half 值。
- 对 warp 0 的 c[1][1]，分别取回 256 步 × 256 个中间值，与 CPU 双精度参考对照。两组最大绝对误差依次约为 3.35 × 10⁻⁵ 和 0。交互图保留了其中 [2][3] 的逐步实测值。记录版仅用于核对数据流。

## 从显存跟到一次乘加

在示例目录用浏览器打开 [cudaTensorCoreGemm.webgl.html](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html)。下载单个 HTML 就能离线使用九个阶段、源码和宏速查。用侧边栏行号查原文，在 VS Code 中按 Ctrl+G 跳到同一行。页内带有本次源码快照，仓库中的行号随今后注释增删可能移动。

保持大块 33，局部 [18][19]，点积下标 p = 5。先看一条完整路径，再动滑杆。表中数值按课堂规则推算，原程序随机初始化时位置关系不受影响。

| 在图中操作 | 对照源码 | 要看清的一件事 |
| --- | --- | --- |
| [定位大块](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html#tile) 切到 0、6、33 | [310～325 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L310) | 33 指全局大块位置。先换成大块坐标 (1, 1)，再变成小块坐标 (8, 8)，最后得到元素坐标 [128][128]。 |
| [搬入 C](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html#copyC) 选 i = 2 | [337～361 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L337) | 线程 36 搬 4 个 float，C[598163] 在最后一格。显存跨行加 4096，共享内存加 128。 |
| [装入片段](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html#fragment) 对照两张分工图 | [376～413 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L376) | 同一个共享下标 2323，写入方是 warp 1 的 lane 4，读取方是 warp 0。计算时它属于 c[1][1] 中的 [2][3]。 |
| [分配 A 和 B](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html#split) 先看一批 | [430～449 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L430) | A 按行、B 按列连续。A 的共享行是 18，B 在另一半，行号为 128 + 19 = 147。 |
| [逐线程搬运](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html#copy) 点“线程 17”，对照 i = 0 和 4，再展开 8 个 half | [462～499 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L462) | 预设切换到 p = 9。线程 17 从 A[130][8] 开始，每轮下移四行，第五轮到 A[146][8]，目标是这次复制中的第二项。 |
| [观察 bank](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html#bank) 回到 p = 5 | [211～218 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L211) | 两个相邻 half 占一个 32 位字。共享 half 下标 1445 落在相对 bank 18。这里只推算地址。 |
| [八次乘加](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html#mma) 先点 [0][1] 再点 [1][1]，展开 16 × 16 | [508～556 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L508) | 在同一个 k_step 内，上下两张表用同一份 b[1]。目标单项为 3 × 1，整段有 16 项，贡献 48。 |
| [沿 K 累加](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html#sum) 切换 p = 5、53、69 | [556～566 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L556) | 5 和 53 分属同一批的第 1 步和第 4 步。5 和 69 分属不同批，共用相同的共享地址。所有 warp 都读完才能换批。 |
| [写回 D](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html#write) 切回大块 0 | [586～619 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L586) | 大块 33 写回 [892, 1332, 1772, 452]，大块 0 写回 [540, 804, 1068, 276]。负责整行搬运的线程仍为 36。 |

右上角可以查 cudaTensorCoreGemm.cu 定义的 34 个宏。`CHUNK_K` 的两行定义共用一个名称。默认 4 段时每行 8 个 lane，改成 8 段后每行 16 个 lane。`SHMEM_SZ` 是枚举，`MAX`、`checkCudaErrors` 和 `EXIT_WAIVED` 来自辅助头文件，`#pragma unroll` 是编译指示。宏速查同时给出这些容易混淆的符号。

## 实际项目如何选择矩阵乘法实现

常规矩阵乘法先找框架或库的现成实现。这里值得反复用的是判断数据如何布局、在哪一级复用、哪一步可以省掉中间读写的方法。手算某个 lane 的偏移适合调试自定义内核，日常调用库时只需给出矩阵、精度和执行条件。

### 用同一层 Transformer 比较不同实现

假设 128 个 token，每个有 4096 个特征，投影到 11008 维。输入 X 为 128 × 4096，按行存放的权重 W 为 11008 × 4096。计算 `Y = XWᵀ`，在数学上 M = 128、N = 11008、K = 4096。输入和权重各取一行，沿 4096 个特征做点积，得到 Y 的一格。一次只给单条序列生成一个 token 时，M 会缩到 1，值得重新测量。两种形状的最优实现可能不同。

| 当前需要 | 先试哪个入口 | 开发者负责什么 |
| --- | --- | --- |
| 在模型里表达线性层 | [PyTorch Linear](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Linear.html) | 明确输入、权重、偏置和精度。具体后端取决于执行环境和编译路径。 |
| CUDA C++ 直接做稠密 GEMM | [cuBLAS 的 cublasGemmEx](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmex) | 指定转置、M/N/K、数据和计算类型、指针、矩阵跨度及 α、β。经典接口把结果写进 C。 |
| 同尺寸、固定间距的一批矩阵 | [cublasGemmStridedBatchedEx](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmstridedbatchedex) | 在单张矩阵跨度之外，再明确相邻矩阵的起点间隔和批大小。 |
| 输入 C 与输出 D 分开、布局可配或尝试融合偏置和激活 | [cuBLASLt 的 cublasLtMatmul](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmul) | 描述运算、布局、计算类型、可用工作区和输出处理。用[算法查询](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmulalgogetheuristic)取得可用候选并实测。融合支持受设备、类型、布局和算法限制。 |
| 特殊布局或输出变换，用现成接口达不到目标 | [CUTLASS 设备级算子和组件](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html) | 先用现有模板配置算子，必要时再替换主循环或输出阶段。用 [Profiler](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/profiler.html) 筛选编入工具的候选，再回到应用验证。 |

**用已有知识检查库调用。** 上面的行主序 X 和 W 也能作为列主序 Xᵀ 和 Wᵀ 读取。用经典 cuBLAS 的列主序接口计算 Yᵀ = W Xᵀ，先传权重并转置，后传输入且不转置。对应 `m = 11008, n = 128, k = 4096`，紧密存放时 `lda = ldb = 4096, ldc = 11008`。列主序 Yᵀ 与行主序 Y 的线性布局一致。这里假定 α = 1、β = 0、没有偏置。换成带填充的缓冲区要按真实跨度传参。这个检查比背下某个 warp 的编号更常用。

**融合为什么值得测？** 如果在这次投影后另启核函数做偏置加 GELU，中间矩阵有 128 × 11008 = 1,409,024 个元素。按 FP16 输出计，写出一次再读入一次，逻辑上多走 5,636,096 字节，即 5.375 MiB。在支持 [GELU 和偏置融合](https://docs.nvidia.com/cuda/cublas/index.html#cublasltepilogue-t)的组合上，输出阶段可以在写出前完成处理。实际 DRAM 流量还受缓存影响，最终收益要测整个算子链的耗时。

### 从调用进入实现的三次阅读

1. **先读调用。** 本仓库第 4 章的 [conjugateGradientCudaGraphs](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L308) 用 cuBLAS 做向量运算。直接看矩阵乘法可以读 NVIDIA 的 [cuBLAS 双精度 GEMM 第 101～118 行](https://github.com/NVIDIA/CUDALibrarySamples/blob/a94482ebecf8b16d5b83ab276b7db3a84979f0e5/cuBLAS/Level-3/gemm/cublas_gemm_example.cu#L101-L118)，从创建句柄、绑定流看到一次调用。对照 [cuBLASLt 单精度示例第 65～100 行](https://github.com/NVIDIA/CUDALibrarySamples/blob/a94482ebecf8b16d5b83ab276b7db3a84979f0e5/cuBLASLt/LtSgemm/sample_cublasLt_LtSgemm.cu#L65-L100)，重点看描述符、工作区上限、候选算法和提交。两份示例用于学习调用方式，精度与这里的 FP16 输入不同。
2. **再读 CUTLASS 的设备级模板。** [00_basic_gemm 第 103～133 行](https://github.com/NVIDIA/cutlass/blob/cec0533f12bfdbb160b7274e54e66e779907efe7/examples/00_basic_gemm/basic_gemm.cu#L103-L133) 先定类型和列主序布局，再构造 `Arguments`、调用 `gemm_operator(args)`。这是基础 FP32 示例，使用 `device::Gemm`。读新接口时再找 `GemmUniversalAdapter`。先弄清配置和调用路径，不必逐个展开所有模板。
3. **最后精读一条计算路径。** 对照 [CUTLASS 分层实现](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)，用本例的 [block_pos](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L310) 理解输出分块，用 [tile_k 到 mma_sync](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L440) 理解 mainloop，用[缩放和写回](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L586) 理解 epilogue。想看地址映射怎样表示，再选 [CuTe 的 GEMM 教程](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0x_gemm_tutorial.html) 追一组 Copy 和 MMA。只在确实要调度数据时深入流水线。

### 哪些优化能直接带走

让多个输出复用同一批输入，沿 K 保留局部和，按适合显存访问的方式写回，这些思路在高性能内核里很常见。具体 8 个 warp、128 × 128 的大块、每行填 16 个 half 都要结合硬件和工作负载选。其他内核可以换分工、流水线和底层指令。这个样例固定 4096 方阵，分块版按完整大块读写，且先算 β / α。移到任意尺寸或 α = 0 的业务必须重新处理边界和数值条件。

在本机 T400 的[既有对照记录](#初值精度和速度)中，简版与分块版各预热一次、交替六次，中位数约 526.39 和 529.03 ms。两者同样用 WMMA，这组数据没有显示分块版更快。它也没有测 cuBLAS 或 CUTLASS。真实项目应固定设备、维度、布局、精度和融合范围，先核对结果，再比较多次耗时、工作区和实际应用延迟。只有定位到值得优化的瓶颈，再开相应层次的源码。

## BF16 搬运与混合精度

[main](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L833) · [0 号异步复制](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L453) · [1 号普通复制](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L245) · [2 号简版](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L727) · [离线交互图](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.html) · [换批与同步自测](questions.md#同一个点积下标由谁搬运)

建议投入 75%，一讲。已经看过 FP16 的 128 × 128 输出分块，优先看本例的输入类型、每批宽度和复制完成条件。以下数字按源码推算。T400 的计算能力是 7.5，本例在[主机检查](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L845)要求至少 8.0，三个版本都受此限制。本次未编译或运行 CUDA。

### 同样两个字节能表示什么

| 格式 | 符号、指数、显式小数位 | 1 附近向上的间距 | 存入 1.001 | 存入 70000 |
| --- | --- | --- | --- | --- |
| FP16 | 1、5、10 | 1/1024 | 1.0009765625 | 正无穷 |
| BF16 | 1、8、7 | 1/128 | 1 | 70144 |
| FP32 | 1、8、23 | 1/8388608 | 约 1.001000047 | 70000 |

上表按舍入到最近可表示值、正中时取偶数计算，不启用饱和转换。训练里的激活值、梯度可能跨越多个数量级，BF16 能保留更大的动态范围。例如 70000 在 FP16 中溢出，同样宽度的 BF16 仍有有限值。对非常接近 1 的两个量，FP16 则能分辨更小的差别。参见 [CUDA 浮点类型](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html)。

在[本例的片段声明](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L641)里，A、B 是 BF16，乘加结果用 FP32 累加，C 和 D 也是 FP32。这种组合可减小长点积继续累加时的舍入误差。若两个输入在转成 BF16 时已经相同，后续再转回 float 也无法区分它们。[初始化](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L222)只生成 0、1、2，三者都可精确表示，无法用这组输入比较两种格式的舍入差异。[WMMA 支持的类型和形状](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-matrix-functions)

### 为什么换成十六个 lane 搬一条

这里一条指 A 的一行或 B 的一列中，本批沿 p 连续的部分。两个版本每个 lane 都搬 16 字节，正好 8 个输入。变化来自 [CHUNK_K](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L147) 和[由它算出的宏](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L154)。在[交互图](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.html)里只改 CHUNK_K，矩阵和数据类型保持不变，就能看出原因。

| 对照项 | CHUNK_K = 8，BF16 默认 | CHUNK_K = 4，限制到 64 KiB |
| --- | --- | --- |
| 一条的有效元素数 | 128 | 64 |
| 搬一条需要多少 lane | 16 | 8 |
| 一个 warp 每轮搬几条 | 2 | 4 |
| 搬完 32 条的轮数 | 16 | 8 |
| 填充后行跨度 | 144 个 BF16 | 80 个 BF16 |
| 同时缓存 A 与 B | 72 KiB | 40 KiB |
| C 或 D 单独使用 | 64 KiB | 64 KiB |
| [每块最终申请](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L908) | 72 KiB | 64 KiB |

A 和 B 同时驻留，大小相加。C 先装进累加器，D 等乘加全部结束才写回，两者在不同时间复用同一段存储，故取各阶段的最大值。默认布局下行首相隔 144 × 2 ÷ 4 = 72 个 32 位字，相对 bank 每行加 8。[填充目的](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L177)与前一例相同。

### 提交后为什么可以推进指针

下标从 0 开始，固定观察 D[146][147]。方阵边长从 4096 变成 8192，每行的大块数从 32 变成 64。[大块位置](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L502)从 33 变成 65，块坐标仍是 (1, 1)，左上角为 [128][128]，局部坐标仍为 [18][19]。

1. [搬 C](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L514) 时，线程 36 是 warp 1 的 lane 4。i = 2 时它把四个 float 从全局 1196176～1196179 搬到共享 2320～2323。最后一项接下来交给计算区域所属的 warp 0，位于 `c[1][1]` 的 [2][3]。
2. [算 A 和 B 的地址](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L606) 时，laneId / 16 选两条中的一条，(laneId % 16) × 8 选条内起点。p = 5、i = 9 时，线程 0 搬 A[146][0～7]，线程 144 搬 B[0～7][147]。目标在显存中的 BF16 偏移分别为 1196037、1204229，在共享内存中为 2597、21173。
3. [发起和提交](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L621) 时源和目的地址已经传给复制操作。改局部指针变量不影响已提交的地址。[显存指针加 16384 个 BF16](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L626)，共享行号加 2。于是 i = 10 时两线程分别去 A 的第 148 行和 B 的第 149 列，搬的仍是 p = 0～7。移动指针不能当作复制完成的标志。
4. [两层等待](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L632) 中，`pipeline_consumer_wait_prior<0>` 等当前线程此前提交的复制，接着 `__syncthreads()` 让全块会合。warp 0 才能读 warp 4 搬来的 B。读完这批后，[另一次块同步](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L676)保护旧数据免遭提前覆盖。这里只有一份 A、B 缓冲，下一批复制要等这一批算完。可对照 [CUDA 异步复制文档](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)。
5. [计算](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L669) 时，warp 0 的 `a[1]` 和 `b[1]` 分别提供 [2][5] 和 [5][3]，乘积加进 `c[1][1]` 的 [2][3]。同一输出共经历 64 批 × 8 步，每步加入 16 项。最后乘回 α，按原来的共享位置交给[线程 36 写回 D](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L708)。

### 换步和换批的区别

在[交互图](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.html)里保持 CHUNK_K = 8，依次选 5、69、133。每行跟踪 D[146][147] 的一个乘积，线程号从本块的 0 开始。

| p | tile_k | k_step | 段内下标 | 搬 A、B 的线程 | 两个共享位置 |
| --- | --- | --- | --- | --- | --- |
| 5 | 0 | 0 | 5 | 0、144 | [18][5]、[147][5] |
| 69 | 0 | 4 | 5 | 8、152 | [18][69]、[147][69] |
| 133 | 8 | 0 | 5 | 0、144 | [18][5]、[147][5] |

从 5 到 69，两个数已经在同一批缓存里，乘加只需换片段。从 5 到 133，显存下标各加 128，共享位置会复用。[外层 tile_k](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L593) 每次加 8 个 K 片段，[内层 k_step](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L640) 每次加 1。两个循环都不会重新清零 `c`。

### 简版 B 的小块起点

对照 [2 号的坐标](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L769)、[列主序载入](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L776)和 [CPU 参考](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L823)。当 warpN = 9、i = 0，应从 B[0][144] 读入，原例从 B[144][0] 读入。对应 D[146][147] 的 p = 5，块内坐标是 [5][3]，应读 B[5][147]，实际地址却指向 B[149][3]。二者都在矩阵范围内。检查这类错误，可以固定 A 某行只有 p = 5 为 1，其余为 0，令 C 为 0，让这两个 B 元素分别为 1 和 2，预期与当前地址对应的结果就分别是 α 和 2α。

这处偏差限于简版，显式选择 2 号或进入[回退分支](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L985)时要留意。上游已有 [问题 #505](https://github.com/NVIDIA/cuda-samples/issues/505) 和 [修复 PR #506](https://github.com/NVIDIA/cuda-samples/pull/506/files)。学习分支保留原算法。以上是地址推导，没有用 GPU 执行简版。

## DMMA 的双精度乘加

[从 main 选版本](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L1040) · [简版先读一次乘加](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L956) · [逐线程复制](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L599) · [按组复制](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L829) · [普通复制](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L368) · [离线交互图](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.html) · [换组自测](questions.md#半个-warp-搬一条时地址怎么变)

一讲，建议投入 55%。本例可用来理解一项数值精度要求如何改变 WMMA 的形状、分块大小与复制分工。以下为源码推导，未在 GPU 上运行。本机 T400 的计算能力为 7.5，低于 [main 中的 8.0 要求](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L1052)。

### 哪些计算用到双精度矩阵乘加

求解稠密线性方程组时，分块 LU 分解的一步会更新剩余子矩阵 `A22 ← A22 − L21 × U12`。对应 `D = αAB + βC`，令 A、B 分别为 L21、U12，C 为原先的 A22，α = −1，β = 1。[LAPACK 的 DGETRF](https://netlib.org/lapack/double/dgetrf.f) 在更新这块矩阵时调用 DGEMM。DGEMM 描述运算，底层可选择不同实现。这里学的是一种通过 [FP64 WMMA](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-matrix-functions) 完成它的 CUDA 写法。

| 看源码时要分清的尺寸 | 上一例 BF16 | 本例 DMMA |
| --- | --- | --- |
| 输入与累加 | BF16 乘，FP32 累加 | FP64 乘，FP64 累加 |
| [一次 warp 乘加](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L111) | 16 × 16 乘 16 × 16 | 8 × 4 乘 4 × 8 |
| A、B 在显存中的形状 | 两张 8192 方阵 | 8192 × 4096、4096 × 8192 |
| 单个 warp 计算的区域（分块版） | 32 行 × 64 列 | 16 行 × 32 列 |
| 256 个线程一次完成的输出 | 128 × 128 | 64 × 64 |
| 每个 lane 的 16 字节可装多少输入 | 8 个 BF16 | 2 个 double |

[3 号简版](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L937)每个 warp 只算一个 8 × 8 片段。默认的[二维线程块](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L1188)有 128 × 4 个线程，按 4 × 4 个 warp 排列，所以每块覆盖 **32 × 32**，网格为 256 × 256。原英文注释仍写着 64 × 64。对比 0、1、2 号，这三种分块版让一个 warp 算 8 个片段。

### 谁把两个 double 交给 warp 2

固定 D[146][147]，下标从 0 开始。分块版把输出分成 128 × 128 个大块，每个大块 64 × 64。[block_pos](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L502) 为 2 × 128 + 2 = 258，左上角是 [128][128]，目标落在局部 [18][19]。这里 p 是全局点积下标，取值 0～4095。

| 顺序 | 对照 0 号核函数 | 追踪的元素 |
| --- | --- | --- |
| 1 | [线程 73 搬 C](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L526) | warp 2 的 lane 9 在 i = 2 把 C[146][146～147] 写到共享下标 1170～1171。warp 2 把第二项装到 `c[0][2]` 的 [2][3]。 |
| 2 | [线程 34 搬 A](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L599) | warp 1 的 lane 2 在 i = 2 搬 A[146][4～5]，其中 A[146][5] 的显存偏移为 598021，写到 `shmem[18][5]`，偏移 1229。 |
| 3 | [线程 162 搬 B](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L613) | warp 5 的 lane 2 在 i = 3 搬 B[4～5][147]，其中 B[5][147] 的显存偏移为 602117，写到 `shmem[83][5]`，偏移 5649。 |
| 4 | [等本批写完](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L627) 后 [warp 2 乘加](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L659) | k_step = 1 处理 p = 4～7。`a[0]` 的 [2][1] 与 `b[2]` 的 [1][3] 相乘，和另外三项一起累加到 `c[0][2]` 的 [2][3]。 |
| 5 | [等旧数据读完](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L666) | p = 69 在下一批，显存偏移各加 64，共享位置与 p = 5 相同。全块读完旧值后才可覆盖。 |
| 6 | [乘回 α](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L680) 并[写回 D](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L698) | 整个点积共 64 批 × 16 步 × 4 项。warp 2 把结果写到共享下标 1171，线程 73 把它写到 D 的偏移 1196179。 |

表中偏移都以 double 为单位。第 2 与第 3 行说明两条复制路线，两个 warp 的相对执行先后不固定。共享空间用于 C、D 时每行跨 64 个 double，用于 A、B 时每行跨 68 个。线程 73 按连续两项读写 C、D，无法由此断定计算时片段内的 [2][3] 也保存在它的寄存器里。

### 同一条数据的三种复制方式

以 [交互图](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.html)默认的 A[146][5] 为例，整条是 A[146][0～63]。0 号与 1 号给出了两种不同的地址粒度，可对照 [CUDA 异步复制指南](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)。

| 核函数 | 本轮如何指定源与目的 | 什么时候可跨 warp 读 |
| --- | --- | --- |
| [0 号 cuda::memcpy_async](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L613) | 线程 34 的 lane 2 从 A[146][4] 向 `shmem[18][4]` 复制 16 字节。位置 5 是这两个数的后一项。 | 各线程等待先前提交的复制，再执行块同步。 |
| [1 号 cg::memcpy_async](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L844) | warp 1 的 32 个成员共同指定 A[146][0]、`shmem[18][0]` 和 512 字节。组内具体分工交给接口。 | [cg::wait(cta)](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L856) 让整个线程块等到异步复制完成。 |
| [2 号 int4 赋值](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L368) | 先指向条首，再按 int4 加 2，即跳过 4 个 double。最终范围与 0 号线程 34 一样。 | 写完后执行块同步。 |

看[逐线程版的指针推进](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L621)和[组版的指针推进](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L852)。默认情况下，显存每轮加 4096 个 double，跨 32768 字节。共享行号加 1，跨 68 个 double，即 544 字节。前者由完整矩阵的点积长度决定，后者只跨一批的 64 项和 4 项填充。这两行把 A 从第 146 行移到第 147 行，或把 B 移到下一列，p 不变。改变局部指针不会修改已经提交的复制请求。

| [编译期配置](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L137) | 默认 CHUNK_K = 16 | 限制 64 KiB 时 CHUNK_K = 8 |
| --- | --- | --- |
| 一条的有效长度 | 64 个 double，512 字节 | 32 个 double，256 字节 |
| [一组人数](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L722)与每轮条数 | 32 人，1 条 | 16 人，2 条 |
| 每个 warp 搬完 16 条的轮数 | 16 | 8 |
| A、B 每条的共享跨度 | 68 个 double | 36 个 double |
| [每块共享内存](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L1114) | max(68, 32) = 68 KiB | max(36, 32) = 36 KiB |

C 每行始终有 64 个 double，1 号搬 C 用固定的 `tile32`。A、B 的连续长度由 CHUNK_K 决定，所以另建 `tileChunkCopy`。试把图切到 8 再从 A 切到 B，两次只有各自半个 warp 参与所选条的复制。

## IMMA 的整数乘加与量化

[主机入口](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L611) · [分块版](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L241) · [简版](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L502) · [线程与地址](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.html#copy) · [量化与整数除法](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.html#math) · [自测](questions.md#换一个点积下标和换一轮复制有什么区别)

一讲，建议投入 80%。A、B 以 UINT8 存放，C、D 与累加器使用 INT32。默认矩阵边长为 4096，系数 α = β = 1，所以 D = AB + C。T400 报告计算能力 7.5，满足[程序的 7.2 检查](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L622)。本次只核对代码、推算和交互图，未编译、运行 CUDA 或测量吞吐量。

### 输入的小整数从哪里来

[原例](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L219)直接生成 0、1、2。实际推理中，线性层可把一行激活与一列权重分别量化后，再做整数乘加。以下三项是另选的课堂输入。先把 C 置零，两个缩放因子都取 0.1。

| 数据 | 原浮点值 | 零点取 0 | 零点取 128 |
| --- | --- | --- | --- |
| A 的一行 | [0.2, 0.5, 0.8] | [2, 5, 8] | [130, 133, 136] |
| B 的一列 | [0.3, 0.6, 0.2] | [3, 6, 2] | [131, 134, 130] |
| 直接点积 | 0.52 | 52 | 52532 |

零点 z 表示实数 0 的整数编码。一般先把 x 除以 scale，舍入后加 z，再限制到目标整数范围。对单个缩放因子和零点固定的每一侧，恢复点积时用 `scaleA × scaleB × Σ (qA − zA)(qB − zB)`。可以把零点补偿展开到其他步骤。原例没有这些补偿或缩放，只计算整数 GEMM。可对照 ONNX 的 [QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) 和 [MatMulInteger](https://onnx.ai/onnx/operators/onnx__MatMulInteger.html)。

把[交互图](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.html#math)切到 128，先减掉两边的零点，整数点积又是 2 × 3 + 5 × 6 + 8 × 2 = 52。恢复原单位得 52 × 0.1 × 0.1 = 0.52。这里刻意取了可被步长表示的值。若输入为 0.23、步长仍为 0.1，恢复值只有 0.2。增加累加器位宽也找不回量化时丢掉的小数。

### 为什么要用 INT32 累加

[加载 A、B 的片段](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L414)指定 uint8_t，[保存部分和的片段](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L319)指定 int。255 × 255 = 65025，已经超过无符号 8 位整数能容纳的范围。若 4096 项都取最大值，点积为 266342400，可以用 INT32 保存。实际输入只有 0～2，连同 C，默认结果最大为 4096 × 4 + 2 = 16386。改变 K、系数或 C 的取值后需要重算上界。

4096² 个元素的 A、B 各占 16 MiB，C、D 各占 64 MiB，共 160 MiB。估算模型存储时也可先看类型。十亿个参数仅计权重本体，FP32、FP16、INT8 和紧密打包的 INT4 分别约 4、2、1 和 0.5 GB，未计量化参数、激活和工作区。CUDA 的 [int4 向量](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html)含四个 32 位 int，共 16 **字节**，量化 INT4 的 4 指单个数占 4 **位**。

### 同一个 int4 怎样搬两类矩阵

[分块配置](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L158)默认 CHUNK_K = 8。单次 warp 复制的总量为 32 × 16 = 512 字节。每条指一行 A 或一列 B 在当前批次中沿点积下标 p 连续的那一段。

| 配置 | 每条有效数据 | 每条用几个 lane | 一轮搬几条 | 搬完 32 条 | A、B 同时缓存 | 每块申请 |
| --- | --- | --- | --- | --- | --- | --- |
| CHUNK_K = 8 | 128 字节 | 8 | 4 | 8 轮 | 40 KiB | 64 KiB |
| CHUNK_K = 16 | 256 字节 | 16 | 2 | 16 轮 | 72 KiB | 72 KiB |

A、B 每条还需 32 字节填充。C、D 先后各占 128 × 128 × 4 = 64 KiB，与 A、B 复用同一片空间，[按阶段取最大值](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L693)。输入时每个 int4 可装 16 个 UINT8，输出时只能装 4 个 INT32。

固定 D[146][147]，下标从 0 开始。大块位置为 1 × 32 + 1 = 33，首元素为 [128][128]，局部位置是 [18][19]。在[交互图](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.html#copy)保持默认配置，依次选 p = 5、21、133。

| p | tile_k 与 k_step | 线程号 A、B | 共享行与列 A、B | 发生了什么 |
| --- | --- | --- | --- | --- |
| 5 | 0、0 | 16、152 | [18][5]、[147][5] | 两个搬运者在 i = 4 取 p = 0～15 |
| 21 | 0、1 | 17、153 | [18][21]、[147][21] | 同一批，换成组内下一个 lane 和下一张 K 片段 |
| 133 | 8、0 | 16、152 | [18][5]、[147][5] | 显存偏移加 128，复用第一批的共享位置 |

1. [线程 36](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L307) 是 warp 1 的 lane 4。搬 C 时 i = 2，把显存 int 下标 598160～598163 送到共享下标 2320～2323。最后一项在计算阶段属于 warp 0 的 `c[1][1]`，片段内位置 [2][3]。
2. [线程 16 和 152](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L395) 分别是 warp 0 的 lane 16、warp 4 的 lane 24。18 = 4 × 4 + 2，19 = 4 × 4 + 3，所以轮次相同、组号相邻。p = 5 时，A 从显存字节偏移 598021 到共享偏移 2885，B 从 602117 到 23525。
3. [推进指针](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L401) 时，显存每轮跨 4096 × 4 = 16384 字节。原代码先转回 uint8_t*。若直接给 int4* 加 16384，实际会跨 262144 字节。共享行号只加 4，实际跨 4 × 160 = 640 字节。线程 16 接着去搬 A 第 150 行，线程 152 去搬 B 第 151 列，p 不变。
4. [等搬入完成](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L406) 后，warp 0 用 `a[1]` 的 [2][5] 和 `b[1]` 的 [5][3] 参与[矩阵乘加](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L442)。一批 8 步，一步加入 16 项，共 32 批。下一批覆盖前先[等所有 warp 读完](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L449)。最后线程 36 从共享下标 2323 取出结果，[写回 D](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L483) 的 int 下标 598163。

### 先做整数除法会丢掉什么

令 S = 52、C = 3，单独检查 GEMM 系数。这里的 α、β 与量化时的 scale 分别起作用。对照[分块版先除](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L275)、[最后乘回](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L464)和[简版直接合并](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L571)。

| α、β | 分块版 α × (S + trunc(β / α) × C) | 简版与 CPU 的 α × S + β × C |
| --- | --- | --- |
| 1、1，原例默认 | 55 | 55 |
| 2、1 | 104 | 107 |
| 2、4 | 116 | 116 |
| 0、1 | 整数除零，结果无定义 | 3 |

对非零 α，整数除法向零截断。若 β 不能被 α 整除，分块版可能丢掉一部分 C。当前默认输入不触发这处差异。简版另有方阵假设，[A 的行跨度](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L515)直接取了 m_ld，[B 的起点和边界检查](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L544)也要结合实际地址阅读。当前 4096 方阵里，B 的地址是 `b + i + (warpN × 16) × ldb`，与列主序一致。改成矩形时须按 K 检查逻辑行、按 N 检查逻辑列。

## TF32 的输入精度与矩阵乘加

[主机端选核函数](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L947) · [简版](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L731) · [异步复制](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L458) · [普通复制](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L240) · [输入舍入图](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.html#precision) · [搬运与乘加图](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.html#copy) · [自测](questions.md#四个-float-怎样凑成八项乘加)

一讲，建议投入 75%。这例最值得读的是显存中的 float、参与乘法的 TF32 和累加用的 FP32 分别出现在什么地方。T400 的计算能力 7.5 低于[这个示例的 8.0 门槛](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L867)。下面按源码推算，未在 GPU 上测量性能。

### 前四个 GEMM 也用 Tensor Core 吗

都用，包括各自的 simple 版本。下面的源码链接直接定位到每个简版中的 `wmma::mma_sync`。维度按 WMMA 接口的 M × N × K 写，一次调用由同一个 warp 的 32 个线程一起执行。编译后的机器指令条数和形式取决于目标架构。

| 简版的乘加位置 | A、B 的存储 | 乘数精度 | 累加器 | M × N × K |
| --- | --- | --- | --- | --- |
| [cudaTensorCoreGemm](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L716) | half | FP16 | FP32 | 16 × 16 × 16 |
| [bf16TensorCoreGemm](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L780) | `__nv_bfloat16` | BF16 | FP32 | 16 × 16 × 16 |
| [dmmaTensorCoreGemm](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L984) | double | FP64 | FP64 | 8 × 8 × 4 |
| [immaTensorCoreGemm](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L557) | uint8_t | UINT8 | INT32 | 16 × 16 × 16 |
| [tf32TensorCoreGemm](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L801) | float | TF32 | FP32 | 16 × 16 × 8 |

第 0 章 [matrixMul 的内层循环](../cpp/0_Introduction/matrixMul/matrixMul.cu#L130)让每个线程用标量浮点乘加更新一个 Csub。这里的简版让整个 warp 共同更新一个 16 × 16 片段。两个版本都能写成矩阵乘法，判断采用哪种计算方式要看实际乘加语句。对照 [NVIDIA 的 WMMA 说明](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-matrix-functions)。

| 在 TF32 简版里看到的名称 | 职责 |
| --- | --- |
| [fragment](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L752) 和 [fill_fragment](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L758) | 声明分布在 warp 各线程的片段，把累加器置零。 |
| [load_matrix_sync](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L779) | 按指针、布局和跨度装入 A、B。 |
| [__float_to_tf32](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L789) | 每个线程转换自己持有的输入成员。函数接收和返回 float，返回值具有 TF32 精度。 |
| [mma_sync](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L801) | 由 Tensor Core 做矩阵乘加。第四个参数提供旧累加值，第一个接收新的结果。 |
| [store_matrix_sync](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L820) | 合并系数后，按行主序和真实行跨度写回 FP32 结果。 |

### 输入舍入后还剩多少精度

本例的 A、B、C、D [都按 float 分配](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L900)。A 和 B 各占 128 MiB，C 和 D 各占 256 MiB，共 768 MiB。以 [Ampere 架构](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)为例，TF32 有 8 位指数和 10 位显式尾数，FP32 有 8 位指数和 23 位显式尾数。这里保留原有的显存布局，只在乘加前降低 A、B 片段的数值精度。

在[交互图](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.html#precision)里取 n = 4，让 x = 1 + 4 × 2⁻¹⁴ = 1.000244140625。用 [x, 1, 0, …] 与 [1, −1, 0, …] 做点积，原输入算出 2⁻¹²。x 靠近 1，转换后得到 1，两项正好抵消。再取 n = 12，观察 x 向右端点舍入。两次都使用 FP32 累加，输入转换引入的差值依然存在。

[原例](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L222)只生成 0、1、2，三个值都能用 TF32 精确表示。简版最后合并 α、β，分块版[先把 C 乘以 β / α](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L488)再累加，最后[乘回 α](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L693)。舍入顺序仍可能影响结果。默认关闭 CPU_DEBUG，即便打开，[绝对误差超过 0.1 才打印](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L1026)，上面的微小差值也不会触发输出。

实际使用 FP32 矩阵的线性层可在误差允许时评估 TF32。[cuBLAS 的 CUBLAS_COMPUTE_32F_FAST_TF32](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmex)允许库选择这种计算方式。要用实际输入检查误差和耗时，仅看 float 指针或显存占用无法确定乘数精度。

### 从线程 1 和 145 到线程 36

[0 号异步版](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L458)和[1 号普通版](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L240)都按 128 × 128 分块。D 宽 8192，每行 64 个大块，所以 D[146][147] 落在位置 65，左上角 [128][128]，局部 [18][19]。下标从 0 开始。

1. [搬入 C](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L527) 时，线程 36 是 warp 1 的 lane 4。在 i = 2 时复制 C[146][144～147]，最后一项从显存下标 1196179 放到共享下标 2323。warp 0 将这项装进 c[1][1] 的逻辑位置 [2][3]。
2. [计算 A、B 的地址](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L580) 时，默认 CHUNK_K = 8，每批 64 个 float，每条用 16 个 lane，一轮搬两条。局部行 18 = 9 × 2 + 0，局部列 19 = 9 × 2 + 1。线程 1 和 145 在 i = 9 搬到目标行和列。0 号在 [float 指针](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L598)上先加 4，1 号在 [int4 指针](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L363)上加 1，偏移量同为 16 字节。
3. [提交复制](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L612)后，先等此前提交的复制完成，再[等待全块会合](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L624)。线程 1 搬 A[146][5]，显存下标 598021 到共享下标 1301。线程 145 搬 B[5][147]，显存下标 602117 到共享下标 10589。下标以 float 为单位。
4. [warp 0 计算](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L672)时，a[1] 的 [2][5] 和 b[1] 的 [5][3] 贡献给 c[1][1] 的 [2][3]。每次更新 256 个输出，每个输出加 8 项。外层总计 64 批 × 8 步 × 8 项 = 4096 项。全块[读完才能换批](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L679)。
5. 由 warp 0 [写回共享内存](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L697)，等所有矩形写完，线程 36 [搬回显存](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L711)的 D[146][147]。搬入 C、写回 D 时共享行跨度为 128，缓存 A、B 时为 64 + 8 = 72。

在[搬运图](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.html#copy)中保持默认配置，依次切换下面三项。若改为 CHUNK_K = 4，每条只要 8 个 lane，每轮搬 4 条，共享行跨度变为 40，每块共享内存需求从 72 KiB 降到 64 KiB。

| p | tile_k | k_step | 搬运线程 A、B | 共享下标 A、B |
| --- | --- | --- | --- | --- |
| 5 | 0 | 0 | 1、145 | [18][5]、[147][5] |
| 13 | 0 | 1 | 3、147 | [18][13]、[147][13] |
| 69 | 8 | 0 | 1、145 | [18][5]、[147][5] |

## newdelete 的对象和存储

[主机入口](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L344) · [基类和两个构造函数](../cpp/3_CUDA_Features/newdelete/container.hpp#L36) · [对象的生命周期](../cpp/3_CUDA_Features/newdelete/newdelete.html#lifetime) · [线程 6 的数据](../cpp/3_CUDA_Features/newdelete/newdelete.html#stack) · [测试能发现哪些错误](../cpp/3_CUDA_Features/newdelete/newdelete.html#check) · [自测](questions.md#线程-6-会取回自己压入的值吗)

一讲，建议投入 40%。第一组把对象放在设备堆上，跨几次核函数启动使用。第二、三组把对象放在共享内存里，同一个 block 的线程协作使用。阅读时先找对象本身的地址，再找元素数组，最后看谁负责回收。

### 为什么需要二级指针

[主机设置设备堆](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L356)时请求 128 MiB。这个限额供设备端动态分配使用，与后面的主机端 cudaMalloc 分开计算。主机向 [vectorCreate](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L59) 传入 d_container 的值，核函数用 `*g_container = new Vector<int>(max_size)` 把实际对象的地址写进设备上的指针槽。后续核函数接收相同的槽地址，就能读到同一个对象指针。

| 存储 | 在哪里产生 | 在哪里释放 |
| --- | --- | --- |
| 设备上的指针槽，64 位环境通常 8 字节 | 主机 [cudaMalloc](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L363) | 主机 [cudaFree(d_container)](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L378) |
| Vector 对象 | 设备线程 [`new Vector<int>`](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L68) | 设备线程 [delete *g_container](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L119) |
| 16384 个 int，64 KiB | 构造函数 [`new T[max_size]`](../cpp/3_CUDA_Features/newdelete/container.hpp#L77) | [派生类析构函数](../cpp/3_CUDA_Features/newdelete/container.hpp#L96)里的 delete[] |
| d_result，第一组共 16384 个 int | [testContainer](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L283) 里单独申请 | CPU 拷回并检查后 [cudaFree(d_result)](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L299) |

销毁对象时先通过[虚析构](../cpp/3_CUDA_Features/newdelete/container.hpp#L45)释放元素数组，再释放对象本身。此时指针槽还在，槽里的地址已经失效。由于 d_result 单独分配，删除容器不会妨碍随后拷回结果。带虚函数的对象在 GPU 端构造并在那里调用虚函数，不能把 CPU 构造好的多态对象整块复制过去直接调用。[CUDA 的虚函数限制](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#virtual-functions)

### 两次 placement new 和两次同步

[placementNew](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L130) 预留 s_buffer 放对象，s_data 放 1024 个 int，s_vector 保存对象指针。线程 0 在 s_buffer 上构造对象，[第二个构造函数](../cpp/3_CUDA_Features/newdelete/container.hpp#L83) 又在给定的 s_data 上放置元素。这里没有向设备堆申请这两块存储。块结束后共享内存失效，不会自动调用 placement new 对象的析构函数。原例的析构函数会执行 delete[]，不能照搬到借用共享存储的路径。

- [第一次块同步](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L150) 等线程 0 构造对象，防止其他线程提前读取指针或栈顶。
- [第二次块同步](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L162) 等所有偶数线程把数据写完。每次 [push](../cpp/3_CUDA_Features/newdelete/container.hpp#L104) 的原子加先推进栈顶，普通数组写入在后面。要是另一个线程在这两步之间 pop，就可能拿到还没有写好的位置。
- 第一组的生产者跨越多个 block，依靠[同一流里先后提交的核函数](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L290)隔开两个阶段。单个 block 的屏障无法替其他 block 保证写入完成。

[交互图](../cpp/3_CUDA_Features/newdelete/newdelete.html#stack)用 8 个线程模拟第二组。顺序 A 中，线程 4、0、6、2 依次取得写入位置，栈内从低到高是 [2, 0, 3, 1]。线程 6 压入的 3 在 s_data[2]。同步后，线程 4 先读出 1，线程 1 再用旧栈顶 2 取出 3，写到 d_result[1]。切换到顺序 B，同一个 3 会被线程 7 取走。两种顺序是教学推演。

[原例的 pop](../cpp/3_CUDA_Features/newdelete/container.hpp#L118) 在普通读取 m_top 后进行原子减，另一个线程可能也看到了同一个非负值。真正取得的旧值还要检查，多个尝试甚至会让栈顶小于 −1。普通读取与其他线程的原子写混用还存在竞态。加上 push 没有容量检查，不能将这个示例容器直接当成通用并发栈。

[第三组](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L191)沿用相同的构造和同步流程。线程 6 压入的结构体为 `{3, 0, 0.005859375f, 0.0f}`，出栈时只回写 a 字段。因此三组默认测试全通过也不能证明其余字段都正确。

### 为什么全是负一也会通过

[原 checkResult](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L247) 排序后跳过开头的 −1，遇到第一项有效值才开始和 0、1、2、… 比较。若全部是 −1，test 一直为 false，短路条件让比较一次也不执行。若仅返回 0、1、2，检查也不知道还缺少 3。完整检查需要预先知道有效项数。

| 测试 | 总槽数 | 有效项 | 应有的 −1 |
| --- | --- | --- | --- |
| 设备堆 | 128 × 128 | 128 个 block 各一次，0～127 | 16256 |
| 共享内存 int | 1024 | 偶数线程各一次，0～511 | 512 |
| 共享内存结构体 | 1024 | 只核对 a，0～511 | 512 |

在[校验页](../cpp/3_CUDA_Features/newdelete/newdelete.html#check)选全空、缺少尾项和多出一项，三者都能通过原检查。独立的 [NVIDIA PR #509](https://github.com/NVIDIA/cuda-samples/pull/509) 让调用方传入期望有效数，排序后逐项检查空槽和数值。设备端实现不变，学习分支保留原始校验。

在 T400 上用 CUDA 13.2 向设备结果数组写入 8 组人工数据，再分别调用原版和修复版的主机校验。原版误收上述 3 组，修复版接受 2 组合法排列并拒绝 6 组错误数据。两个版本的默认三组测试均通过，修复版还运行了 37 组额外的 GPU 配置。

## ptxjit 从两行代码到一次显存写入

[示例索引](README.md) · [链接状态和模块](../cpp/3_CUDA_Features/ptxjit/ptxjit.html#link) · [切换线程看指令](../cpp/3_CUDA_Features/ptxjit/ptxjit.html#thread) · [自测](questions.md#销毁链接状态后还能启动吗)

建议投入 90%，一讲。核函数只做 `data[tid] = tid`，适合把主机程序、设备编译器和用户态驱动连起来。先读[这两行计算](../cpp/3_CUDA_Features/ptxjit/ptxjit_kernel.cu#L44)，再看[构建规则](../cpp/3_CUDA_Features/ptxjit/CMakeLists.txt#L57)、[主机入口](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L214)和 [ptxJIT](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L115)。下面区分本次测到的数值和便于手算的假设地址。

### 哪一步才生成机器码

| 时机 | 输入与调用 | 得到什么 |
| --- | --- | --- |
| 构建 | [主机 C++](../cpp/3_CUDA_Features/ptxjit/CMakeLists.txt#L20) 链接 [Driver API 与 Runtime API](../cpp/3_CUDA_Features/ptxjit/CMakeLists.txt#L32) | 负责读取 PTX 的可执行程序 `ptxjit` |
| 构建 | [nvcc -ptx](../cpp/3_CUDA_Features/ptxjit/CMakeLists.txt#L59) 编译 `ptxjit_kernel.cu` | 单独的 `ptxjit_kernel64.ptx` 文本。构建依赖只保证文件先生成 |
| 运行 | [读取 PTX](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L91)，[添加输入](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L175)并[完成链接](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L190) | 驱动 JIT 编译并链接出目标 GPU 的 cubin。输入已有 PTX，可以直接从这里开始 |
| 运行 | [加载映像](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L200)，[按导出名查找](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L205) | 当前上下文里的模块和 `myKernel` 入口。之后才[提交执行](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L282) |
| 另做分析 | 在链接状态销毁前复制出 cubin，用 `nvdisasm` 读取 | 可以阅读的 SASS 指令清单。原例执行不需要落盘或反汇编 |

之前的 `vectorAdd_nvrtc` 在运行时从 CUDA C++ 源码开始编译。本例把产生 PTX 这一步留在构建期。若程序要启动同一个核函数一千次，可在上下文与模块有效期间重复使用入口。链接、装入模块和启动是三件独立的事。

本次使用 CUDA 13.2.51 生成的 PTX 头部是 `.version 9.2`、`.target sm_75`、`.address_size 64`。三者分别描述 PTX 指令集版本、目标和地址宽度。[自定义构建命令](../cpp/3_CUDA_Features/ptxjit/CMakeLists.txt#L59)没有显式传入 `-arch`，复现时应看实际命令和文件头。[版本检查](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L242)比较的是驱动所支持的 CUDA 版本和编译所用的 Runtime 版本。这些数字不能相互代替。

### 为什么销毁链接状态之后还能启动

看[九步交互图](../cpp/3_CUDA_Features/ptxjit/ptxjit.html#link)，点到第 6 步。成功加载后，链接状态和已加载模块各有自己的生命周期。

| 主机变量 | 谁提供内容 | 可以用到什么时候 |
| --- | --- | --- |
| `ptx_source` | [文件读取](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L99)后复制到 `std::string`。正文 592 字节，调用时传 593 字节，包含末尾的 `\0` | [cuLinkAddData](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L175) 返回后，驱动就不再要求调用者保留这份输入 |
| `lState`、`cuOut` | [cuLinkCreate](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L157) 建立状态。[cuLinkComplete](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L190) 交回映像首地址和长度，本次为 3240 字节 | [cuLinkDestroy](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L210) 同时结束链接状态及其输出映像，不能再读 `cuOut`，也无需自行释放 |
| `hModule`、`hKernel` | [cuModuleLoadData](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L200) 装入映像，[cuModuleGetFunction](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L205) 查到入口 | [cuModuleUnload](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L316) 卸载模块时，属于它的函数句柄一起失效 |
| `d_data`、`h_data` | [cudaMalloc](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L261) 和 [malloc](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L254) 各分配 65536 字节 | [cudaFree](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L305) 和 [free](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L310) 分别释放 |

可以借用动态库的 `dlopen → dlsym → dlclose` 理解模块的操作次序。`CUfunction` 要交给驱动提交，CPU 不能把它当作普通函数指针调用。详见 [CUDA Driver API 模块管理](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MODULE.html)。

[日志参数](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L133)中的 `&walltime` 是可写的主机地址，两个日志数组也是主机缓冲区，容量 8192 和详细日志开关 1 按值放入选项数组。T400 上一次原例打印 `0.000000 ms`，同一份日志还打印 `ptxas Compile time = 1.869 ms`。这两条都出现在核函数启动之前，不能拿来计算 GPU 执行耗时。

### 为什么两次都写 d_data 的地址

1. [分配](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L261)时 `cudaMalloc(&d_data, memSize)` 把设备地址**写进**主机变量 `d_data`。
2. [设置参数表](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L276)时 `args[0] = &d_data`，驱动从这个主机位置**读出**指针值。这里指针占 8 字节，设备数组本身占 65536 字节。
3. [设备入口](../cpp/3_CUDA_Features/ptxjit/ptxjit_kernel.cu#L38)收到一个 `int *data`。每个线程拿到相同基址，按各自的下标写入。
4. [默认流上的拷回](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L288)排在核函数后面。同步拷贝返回后主机才检查数据。[校验循环](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L295)在首个不相等的位置停下，全部通过时看进程退出码。

本例利用 Runtime 和 Driver API 共享当前上下文。[findCudaDeviceDRV](../Common/helper_cuda_drvapi.h#L291) 返回设备句柄，主程序的 [dev](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L237) 没再传给其他接口。多 GPU 上要另外核对当前上下文所在设备。PTX 找不到时先看 [sdkFindFilePath](../Common/helper_string.h#L286) 实际返回的路径，JIT 失败时先看 [error_log](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L183)。能从本例追到的是用户态驱动调用和生成的设备代码。具体提交到哪条硬件队列、写了哪些寄存器，还需要相应平台的驱动资料。

### 线程 518 究竟写到哪里

[切换块号和线程号](../cpp/3_CUDA_Features/ptxjit/ptxjit.html#thread)。按从 0 开始的下标观察 block 2 里的线程 6。假设设备数组基址为 `0x10000000`。以下指令来自本次 T400 的实际反汇编，寄存器里的具体值由指令语义推得。

| 操作 | PTX | 本次 sm_75 的 SASS 和推导 |
| --- | --- | --- |
| 取得参数 | `ld.param.u64`、`cvta.to.global.u64` | 求地址时直接引用 `c[0x0][0x160]` 中的参数 |
| [算下标](../cpp/3_CUDA_Features/ptxjit/ptxjit_kernel.cu#L44) | 读 `%ctaid.x`、`%ntid.x`、`%tid.x`，用 `mad.lo.s32` 乘加 | `S2R` 取块号与块内线程号。`IMAD` 算得 `R5 = 2 × 256 + 6 = 518` |
| 算字节地址 | `mul.wide.s32` 和 `add.s64` | `MOV R2, 0x4` 提供步长。`IMAD.WIDE` 一次算出基址加 `518 × 4 = 2072 = 0x818`，地址放入 R2、R3 |
| [写值](../cpp/3_CUDA_Features/ptxjit/ptxjit_kernel.cu#L51) | `st.global.u32` | `STG.E.SYS [R2], R5` 将 518 写到 `0x10000818` 起的四个字节。拷回后 `h_data[518] = 518` |

本次日志报告每线程 8 个寄存器，栈帧与溢出读写均为 0。PTX 中的 `%r4` 是虚拟寄存器，编译器可以把它的结果安排到 SASS 的 `R5`。编号不等于芯片上寄存器文件里的物理位置。这里的常量偏移、指令组合、日志输出和二进制大小都可能随构建条件改变。[PTX 指令集手册](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)和[二进制工具手册](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)可用来继续查指令。

### 如何复核生成物

在仓库根目录、CUDA 和 CMake 已配置好的终端中运行下面的命令。本仓库[单独构建示例时要求显式传架构](../cmake/DetectCudaArch.cmake#L1)，此处 75 对应 T400。换设备时按实际架构调整，然后检查 PTX 文件头。进入构建目录是为了让程序能直接找到同目录的 PTX。

```sh
cmake -S cpp/3_CUDA_Features/ptxjit -B build/ptxjit -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/ptxjit --target ptxjit --verbose
(
    cd build/ptxjit || exit 1
    head -n 20 ptxjit_kernel64.ptx
    wc -c ptxjit_kernel64.ptx
    ./ptxjit
    printf 'exit code = %d\n' "$?"
)
```

原例只在内存中使用 cubin。另做反汇编时，这次在独立临时副本的 [cuLinkComplete](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L190) 后、[cuLinkDestroy](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L210) 前将 `cuOut` 起始的 `outSize` 字节完整写入 `myKernel.cubin`，再运行 `nvdisasm myKernel.cubin`。只看主机可执行文件会漏掉本次运行时生成的设备映像。离线页已收录这次指令，复习时无需改动原例。

## bindlessTexture 的两次采样

[交互选图](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.html#sample) · [逐级缩小](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.html#mip) · [PBO 与文件校验](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.html#path) · [自测](questions.md#同一个表项里的两个像素颜色一样吗)

建议投入 80%，一讲。每个线程先从一张小表读出纹理对象的句柄，再用它取得真正的颜色。可以把表里的每项看作对一份纹理资源的引用。比如一束光线分别击中路面和车身，各个线程可按自己的命中材质选择贴图。本例用屏幕位置选图，三张图都已驻留，不涉及缺页加载。

### 先跟踪绘制入口

[主机入口](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L436) → [loadImageData](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L385) → [initAtlasAndImages](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L418) 只准备一次资源。准备好后，两条路径都会调到 [renderAtlasImage](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L156)，由它调节 LOD、补上 `atlasImage.textureObject`，提交 [d_render](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L108)。

| 路径 | 写到哪里 | 谁等谁，何时释放 |
| --- | --- | --- |
| [display](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L171) → [render](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L146) | OpenGL 创建 [PBO](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L286)，GPU 通过[本帧映射地址](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L155)直接写入 | [映射](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L151)保证先前的图形操作在流中后续 CUDA 工作前完成。[解映射](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L167)保证后续图形命令能消费这次写入。[glDrawPixels](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L189) 的最后一个 0 是 PBO 字节偏移。退出时先[注销](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L274)，再删除缓冲区 |
| [runAutoTest](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L342) | [cudaMalloc](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L347) 分配 512 × 512 × 4 = 1048576 字节 | 主机[同步](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L354)后把结果拷回、保存并比较，再分别释放主机副本和设备数组。此路径不进入窗口循环 |

[Image](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.h#L48) 只记录尺寸、数组和对象句柄等字段。输入 PPM 和句柄表用的是两套主机数据。原例的 [images[i].h_data](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L422) 并没有复制到 [contentImages[i]](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L424)，后者的 [free 分支](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L388) 因而无法回收前者的像素。阅读时把给裸指针赋值、像素复制和所有权转移分开看。

### 一个线程访问的三个位置

选[课堂像素](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.html#sample) (300,160)，所有下标从 0 开始。表格按数组下标列出第 0 行，窗口中的第 0 行从左下角开始画。

1. [线程](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L111)属于块 (18,10)，块内坐标 (12,0)，每块 16 × 16 个线程。输出大小为 512 × 512，所以 `u = 300/512 = 0.5859375`、`v = 160/512 = 0.3125`。
2. [第一次采样](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L125)查 4 × 4 句柄表。列 `floor(4u) = 2`，行 `floor(4v) = 1`。CPU 上对应 `h_data[6]`，偏移 48 字节。初始布局的这一格选择花朵。
3. [第二次采样](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L141)从花朵图取色，坐标为 `(u, 1-v) = (0.5859375, 0.6875)`。它保留整幅输出的 UV，所以每一格只画原图的一部分。若先取 `4u`、`4v` 的小数部分再翻转纵轴，就会在每格重复一张完整图片，这个点改采 `(0.34375, 0.75)`。
4. [写回](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L148)的下标为 `160 × 512 + 300 = 82220`，输出缓冲区的字节偏移为 `82220 × 4 = 328880`。上面的 48 是主机句柄表里的偏移，不能与此处的像素偏移混用。

[encodeTextureObject](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L79) 将 64 位句柄的低、高半部分分别放入 `uint2.x`、`uint2.y`，[decodeTextureObject](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L86) 还原原始位模式。句柄表使用[点采样与整数读取](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L510)，精确返回某个句柄。内容图使用[单层内线性过滤、层间线性过滤与归一化颜色](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L473)。在两次采样中，`normalizedCoords` 都只规定坐标单位。[CUDA 纹理对象描述符](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__TEXTURE__OBJECT.html)

[按 R 换表](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L236)只需替换 16 个 `uint2` 的映射，上传 128 字节。观察临时程序固定 LOD 0.5 时，同一个像素按四次布局得到的值。H0、H1、H2 是三份资源的代号，实际句柄由 CUDA 分配。

| 布局 | 第 6 项 | 输出 RGBA |
| --- | --- | --- |
| 初始 | H0 花朵 | (167,134,1,0) |
| 换表一次 | H1 人物 | (252,204,191,0) |
| 换表两次 | H0 花朵 | (167,134,1,0) |
| 换表三次 | H2 海绵 | (161,118,40,0) |

交互页从三组单图输出各取每隔 4 个像素的 RGB 值，并按实际查得的五组表项重现各帧。格内 UV 一项用于演示不同坐标算法。图中圆圈表示采样位置，显示时忽略用于填充的第四个通道。

### 生成图层和选择图层

- **生成**时，先[分配整套 mipmap](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L437)，只上传第 0 层。[generateMipMaps](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L222) 每轮选择相邻两层，临时纹理读上一层，Surface 写下一层。[等待核函数完成](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L303)后销毁这两个临时对象。各层数据一直留在数组内，绘制结束后再[释放整套存储](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L397)。
- 海绵图为 `640×480 → 320×240 → 160×120 → 80×60 → 40×30 → 20×15 → 10×7 → 5×3 → 2×1 → 1×1`。每张图共 10 层，各需要 9 次 [d_mipmap](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L186)。对 L1 的 (10,20)，四个采样点组合自 `u ∈ {10/320, 11/320}` 和 `v ∈ {20/240, 21/240}`。[平均的四项](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L204)都已做过层内过滤。[surf2Dwrite](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L216) 写 (40,20)，横坐标按字节计。
- **绘制**时，最终内容纹理引用[完整层级](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L465)。[tex2DLod](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L141) 显式指定 LOD。每层内部双线性过滤，相邻两层再按小数权重线性混合。LOD 1.25 取 L1 的 75% 和 L2 的 25%。[主机函数](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L161)将非负输入折返，最高层为 9 时输入 8、9、10 分别得到 8、9、8。

T400 临时副本读取花朵图同一个点，乘 255 后 L0 的 RGB 约 (168.05,135.74,0.94)，L1 约 (167.30,134.12,1.59)，LOD 0.5 约 (167.67,134.93,1.26)。[转成 uchar4](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu#L96) 时截去小数，得到首行实测结果。

### 全黑参考图怎样通过了检查

[读 PPM 时](../Common/helper_image.h#L265)第四个字节补 0。[原例的文件比较](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L366)把四个字节交给 [fread](../Common/helper_image.h#L774) 按 `float` 读取。小端主机把 `A7 86 01 00` 当作 `0x000186A7`，数值约为 `1.4014 × 10⁻⁴⁰`。它与 0 的差远小于 5。即使全帧的 262144 个像素都和全零参考文件不同，原例依然报告成功。

另一个差异来自参考图的输入。固定 [srand(15234)](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.cpp#L458) 并不保证各平台的 C 库生成同样的序列。将参考图每格与三次单图渲染匹配，16 格都能逐字节找到对应内容，但有 9 格与本机初始表选择的图片不同，合计影响 147456 个像素。

[上游 PR #510](https://github.com/NVIDIA/cuda-samples/pull/510) 在独立分支中为文件测试使用固定排列，按[通道值之差](../Common/helper_image.h#L598)和[不合格分量占比](../Common/helper_image.h#L622)判断。本机修复版与参考文件逐字节相同，全黑文件有 771611 个通道误差达到阈值，判为失败。学习分支保留官方原始实现。窗口交接过程按源码说明，实测和交互布局对照均未打开 OpenGL 窗口。

## cudaCompressibleMemory 的分配与有效带宽

[分配与回收](../cpp/3_CUDA_Features/cudaCompressibleMemory/cudaCompressibleMemory.html#vmm) · [线程与带宽](../cpp/3_CUDA_Features/cudaCompressibleMemory/cudaCompressibleMemory.html#stride) · [自测](questions.md#释放句柄后还能访问吗)

### 什么决定显存能否压缩

本例保留 `float4 *` 指针和完整的数组长度，计算仍按 `z[i] = a × x[i] + y[i]` 逐分量进行。硬件可以对适合的数据透明压缩。大量重复值、稀疏数据等有机会减少 DRAM 传输、L2 读取和容量占用。实际收益需要拿业务数据测量。[NVIDIA 对可压缩内存的说明](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html#compressible-memory)

| 要查什么 | 读哪行 | 得到的结论 |
| --- | --- | --- |
| 设备支持吗 | [VMM](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L171) 和 [通用压缩](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L182) | 两轮都用 VMM。任一检查不通过，原例两轮都跳过。 |
| 这次请求了什么 | [setProp](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L38) | `location` 选定当前 GPU。传 true 才把 `compressionType` 设为 `GENERIC`。这里的 `PINNED` 配合设备位置使用，和 `cudaMallocHost` 分配的锁页主机内存要分开看。 |
| 申请结果如何 | [创建](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L92)后[回查句柄](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L101) | 设备支持也可能因资源限制拿不到压缩属性。实际代码应先确认查询成功，再读返回的属性。 |
| 传输了多少字节 | [事件计时](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L129)和[带宽公式](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L147) | 公式给出有效带宽。要看实际 DRAM 流量还需硬件计数器。仅看分配属性和一次计时都推不出压缩比。 |

### 从一段地址到一次读写

[main](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L151) 把 `&x` 交给 [allocateCompressible](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L67)。本例 `n = 10485760`，每个 `float4` 有四个单精度分量，共 16 字节。每个数组申请 167772160 字节，即 160 MiB。按 T400 普通分配测得的[最小粒度](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L77) 2 MiB，[向上取整](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L82)后仍是 80 个单位。若申请 161 MiB，要映射 81 个单位即 162 MiB。换设备或属性应重新查询。

| 步骤 | 本例中的状态 |
| --- | --- |
| [cuMemAddressReserve](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L86) | 预留连续虚拟地址，把起点写进 `dptr`。还没有物理存储。 |
| [cuMemCreate](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L92) | 物理分配由 `allocationHandle` 标识。此时 `dptr` 还没关联它。 |
| [cuMemMap](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L112) | 建立映射。句柄和映射各自持有引用。新映射仍需授权。 |
| [cuMemRelease](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L118) | 放掉手中这一份句柄引用。映射还在，物理存储仍有效。 |
| [cuMemSetAccess](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L128) | 允许指定 GPU 读写，参数 1 表示一条访问描述符。通过 [`*adr`](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L134) 把设备地址写回主机变量 `x`。 |
| [等待 stop](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L134) 后进入 [freeCompressible](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L140) | 调用者确认本次计算已经完成。按匹配的属性重新计算映射长度。 |
| [cuMemUnmap 与 cuMemAddressFree](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L158) | 先解除映射。这里没有其余映射或句柄，物理分配可回收。再归还预留地址。若解除映射失败，`||` 会短路。 |

把 [VMM 资源的生命周期](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html) 和本例的三个名字对应起来。`dptr` 用于操作映射，`allocationHandle` 引用物理分配，`adr` 指向调用者存放设备地址的变量。地址已预留、已有映射、已获读写权限是三个不同的状态。

### 两轮里的布尔参数

[第一轮](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L200)分别为输入请求压缩。输出由 `saxpy` 直接写，所以样例按计算能力选择输出属性与输入初始化方式。下表只列通过两个设备检查的情况。

| 分支 | 第一轮 x、y | 第一轮 z | [第二轮](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L238) x、y、z | 两轮如何初始化输入 |
| --- | --- | --- | --- | --- |
| [SM 8.0 或 8.6](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L205) | 请求压缩 | 普通 | 普通 | [CPU 填值，再 cudaMemcpy](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L99) |
| [其余设备](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L214) | 请求压缩 | 请求压缩 | 普通 | [GPU 运行 init](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L116) |

[第二次调用](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L245)沿用 `compressibleZbuf`。到 [launchSaxpy](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L93) 里它只决定初始化方法。即便传 true，第二轮的三个数组也已经按普通属性分配好了。另一个细节出现在第一轮回收时，SM 8.0 和 8.6 分支的 z [分配时传 false](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L209)，[释放时传 true](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L233)。若重查粒度得到的对齐长度与原映射不同，清理就有风险。保留实际映射长度可省去重算。这里没有在相应设备上复现释放失败。

### 线程 6 和最后一轮

T400 运行原例时，VMM 为 1、通用压缩为 0，返回 [EXIT_WAIVED](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L185)。另用临时入口为三个数组都申请普通显存，访问权限均为 0x3，调用 `launchSaxpy(1, x, y, z, n, 1, true)`。下面的配置和计时只来自这次普通分配对照。

1. [saxpy 启动配置](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L121)为 6 个块，每块 1024 个线程。全局编号 6 属于块 0 的线程 6。[跨步循环](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L53)依次访问 `6 → 6150 → 12294 → 18438 → … → 10481670`。每轮跨 6144 项，即同一数组内跨 98304 字节。
2. 第一轮 [`x[6]` 和 `y[6]`](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L56) 相对各自起点都偏移 96 字节。对四个分量各算 `1 × 1 + 1 = 2`，把 `(2,2,2,2)` 写进 [z 的第 6 号元素](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L60)。每一项只有一个线程写。临时入口回读全部 10485760 项，结果一致。原例只计时。
3. `10485760 = 1706 × 6144 + 4096`。编号 0～4095 的线程各处理 1707 项，其余线程处理 1706 项。线程 4095 最后访问 10485759。线程 4096 最后访问 10479616，再加 6144 正好等于 n，循环条件不成立。

[计时区间](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L129)只包含一次 SAXPY，分配和初始化在区间外。读 x、读 y、写 z 对应每项 `16 + 16 + 16 = 48` 字节，合计 503316480 字节，即 480 MiB。毫秒换秒乘 1000，字节换十进制 TB 除以 10¹²，合起来就是 `503316480 / 6.771 / 10⁹ ≈ 0.0743 TB/s`。原例按三位小数打印 0.074 TB/s。单次结果适合复核单位，未测可压缩显存的性能。

## 从 DRM PRIME 到 CUDA 外部内存

[DRM PRIME](https://docs.kernel.org/gpu/drm-mm.html#prime-buffer-sharing) 通过 DMA-BUF 共享缓冲区。`drmPrimeHandleToFD` 导出 fd，`drmPrimeFDToHandle` 导入后得到接收方的 GEM handle。它和 CPU 指针、设备访问地址是不同的概念。用户态可以把句柄直接交给支持它的接口，设备地址由相应驱动建立。图像格式、平面偏移、行跨度等仍需双方约定。

[dmabufInterop](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L153) 的生产者用 [cuMemAllocHost](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L118) 申请锁页主机内存。4096 个 int 占 16 KiB，按本机 4 KiB 页对齐。原始申请再留一页供起点对齐。`allocBase` 留到释放，`alignedPtr` 用来写数据和[导出 DMA-BUF](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L123)。[导入](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L141)得到 `CUexternalMemory`，[映射](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L146)才得到 CUDA 设备地址。块 2 的线程 6 写入 `2 × 256 + 6 = 518` 号元素，偏移 2072 字节，值为 `0x1000 + 518 = 4614`。消费者通过自己的映射验证同一偏移。按 [CUDA Driver API](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-driver-api/group__CUDA__EXTRES__INTEROP.html) 的要求，映射成功的缓冲区用完还需 `cuMemFree`。原例[清理段](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L183)漏了这一步。

[两个子进程](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L492)在父进程初始化 CUDA 前创建。单卡 IPC 的[子进程](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L202)先初始化 CUDA 和选卡，再等父进程的 `G`。生产者[等待写入完成](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L215)才发 fd。[sendFd](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop_helpers.h#L52) 的普通数据是一个 `F`，控制消息携带 `SCM_RIGHTS`。[父进程](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L247)接收、导入并校验，[等待核函数完成](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L264)后回 `A`，告知生产者可以回收。ACK 表达读完的时机，校验结果另看返回状态。跨卡版在两端[选不同设备](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L324)，底层仍为主机内存。

[SCM_RIGHTS](https://man7.org/linux/man-pages/man7/unix.7.html) 传递文件引用。临时显存实验中普通 write/read 只传整数 39，接收方检查该编号得到 EBADF。改用 [recvmsg](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop_helpers.h#L94) 后接收方得到 3。预先用其他文件占住 3 时得到 5，4 是通信 socket。每次收发两端的 inode 和长度一致。T400 的主机分配导出属性为 0，原例跳过。改用设备显存的对照能导出和传递，但 CUDA 导入返回 801。两次测试都没有证实 DMA-BUF 导入后的 GPU 读取。

## memMapIPCDrv 中的两套地址

[父进程](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L469)统一管理显存，子进程计算。[main](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L655) 按参数个数分工。Linux 的 [spawnProcess](../Common/helper_multiprocess.cpp#L149) 在 fork 后用 execvp 重新运行可执行文件。子进程参数 `devId` 是设备编号，`id` 是工作进程序号。父进程不参加轮换。原例为每张入选 GPU 启动一个计算子进程。

| 共享的内容 | 传递或使用方式 |
| --- | --- |
| [主机控制数据](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L64) | 本机 `sizeof(shmStruct) = 16`，含进程数量、屏障计数和放行标志。子进程通过父 PID 拼出共享内存名。 |
| [设备物理分配](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L200) | 有 N 个工作进程便创建 N 份，每份 4 MiB，全部由[第一张入选的卡](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L597)提供。事先声明 [POSIX fd 类型](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L90)，用 [cuMemExportToShareableHandle](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L206) 导出。 |
| [每个子进程的设备地址](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L388) | 每个子进程都收到全部 N 个 fd，预留 N × 4 MiB 连续虚拟地址。逐份[导入、映射、释放临时句柄](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L234)，最后为本进程使用的设备[授权读写](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L251)。 |

上一例和本例都能用 [SCM_RIGHTS](../Common/helper_multiprocess.cpp#L423)。本例通过 Unix 域数据报套接字[逐份发给每个子进程](../Common/helper_multiprocess.cpp#L447)，传递的是 [CUDA VMM 分配的共享句柄](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-driver-api/group__CUDA__VA.html)。应按分配时指定的类型选择导入 API，单看 C 类型是 int 无法判断用途。

[cuMemMap](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L240) 的第一个参数 `d_ptr + i × mapSize` 决定第 i 份分配在本进程虚拟地址中的起点。第三个参数 0 表示每份物理分配从自己的开头映射。两个进程的 `d_ptr` 可以不同，编号相同的区间对应同一份底层存储。映射保留引用，故可以先 [cuMemRelease](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L246) 并[关闭 fd](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L398)。子进程用完后[解除映射并归还地址](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L265)，父进程[等待子进程后释放原始句柄](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L640)。

### 哪个进程最后写入

原例在 T400 只有一个工作进程。临时副本让两个或三个进程共用同一张 T400，保留原核函数和轮换公式，每轮在所有写入完成后抽读首字节、下标 518 和末字节，补一道屏障等待抽读结束。下表是三个进程的实测值，P 表示进程，B 表示物理分配。每次写入的值等于进程序号。

| 轮次 i | P0 写 | P1 写 | P2 写 | B0、B1、B2 的下标 518 |
| --- | --- | --- | --- | --- |
| 0 | B0 | B1 | B2 | 0、1、2 |
| 1 | B1 | B2 | B0 | 2、0、1 |
| 2 | B2 | B0 | B1 | 1、2、0 |

[每轮的目标](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L405)是 `(i + id) % N`。[核函数](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc_kernel.cu#L31)逐字节写，每块 128 线程，实测 48 块。块 4 的线程 6 从 `4 × 128 + 6 = 518` 开始，每次加 6144，依次访问 518、6662、12806 等。上一例是 int，这里的 518 直接表示字节偏移。

[启动屏障](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L359)等父进程和 N 个子进程，防止父进程在接收端就绪前发 fd。计算时先用 [cuStreamSynchronize](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L418) 等本进程的 GPU 流写完，再由 [barrierWait](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L424) 等 N 个子进程全部到达。这样下一轮才可以覆盖上一轮写过的缓冲区。

最后一轮 i = N − 1，进程 p 写到 `(p − 1 + N) % N`。所以 [进程 id 拷回 B[id]](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L436) 应读到 [`(id + 1) % N`](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L441)。三个进程分别检查全部 4194304 字节，错误计数都为 0。单卡实验没有覆盖跨卡访问。

[原例发现错误](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L444)仅打印并跳出循环，清理后仍[返回成功](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L465)。[上游 PR #512](https://github.com/NVIDIA/cuda-samples/pull/512) 在独立分支修复本例与 simpleIPC、streamOrderedAllocationIPC 的校验状态传递。修复版在子进程清理后报告校验失败，父进程等待其他工作进程退出并完成资源回收，再向调用者返回失败。

## localityDomains 如何配对计算与显存

[这个 Runtime 示例](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L44)做两次独立的选择。假设 GPU 0 报告两个局部域，跟踪 i = 1。域的完整标识是设备 0、局部域 1。同一张卡上的不同域有各自的 SM 和设备内存，独立工作负载可以尝试将计算和主要访问的数据放在同一域。[CUDA 局部域指南](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/04-special-topics/locality-domains.html)

| 路径 | 源码中的选择与回查 |
| --- | --- |
| 计算 | [查询设备 SM 资源](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L85)后给 `params[1]` 设置[按局部域选择的标志和编号 1](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L91)。清零后 `smCount = 0` 表示自动发现符合条件的数量。[拆分](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L99)的 `result[1]` 生成[资源描述符、Green Context 和流](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L112)。[回查流](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L124)时，先确认 flags 有对应标志，再看域号。 |
| 显存 | [poolProps.location](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L147) 同时指定设备 0 和域 1。创建池后[分配 1 MiB](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L153)。`pools[1]` 指定来源，`streams[1]` 决定分配操作与其他工作的顺序。[指针查询](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L164)成功后 `localityDomainOrdinal = -1` 表示未局部化。 |
| 配对 | 实际项目还需让 `streams[1]` 上的核函数处理 `localizedPtrs[1]`。原例只回查属性，随后[异步释放、等待、销毁流、上下文和池](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L178)，没有提交计算或测量加速比。 |

[Green Context](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/04-special-topics/green-contexts.html) 可以按 SM 数量划分计算资源，不要求先有多个硬件局部域。分组本身不保证两个核函数同时执行。单独做的 T400 对照用普通设备内存池，每条流在独立的 1 MiB 缓冲区写 262144 个 32 位元素，启动 2048 块 × 128 线程，记录流标签、SM 编号和下标低 16 位。块 4 的线程 6 写下标 518，偏移 2072 字节。两条普通流各观察到 SM 0～5，改用两个 Green Context 后分别观察到 0、1 和 2～5。这些编号是当次测量结果，不能用它们推断 T400 有两个局部域。

原例把两个计数初始化为 0，未检查查询错误。[第 74 行](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L74)的跳过分支既可能来自成功查询的 0，也可能来自保留初值。本机单独用非零初值复核，两次查询都返回 cudaErrorInvalidValue 且初值未变。

## localityDomainsDrv 的连续虚拟地址

[Runtime 例子](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L153)从不同池各取 1 MiB，两次分配没有相邻保证。[Driver 例子](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp#L145)先用域 0 的属性查最小粒度 `G`，整段只[预留一次 GPU 虚拟地址](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp#L151)。假设域数为 2、`G = 2 MiB`、基址为 `0x10000000`，区间均左闭右开。

| i | [虚拟地址](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp#L157) | [物理分配与映射](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp#L165) |
| --- | --- | --- |
| 0 | `[0x10000000, 0x10200000)` | 在 GPU 0 的域 0 创建 A，从 A 的第 0 字节映射 |
| 1 | `[0x10200000, 0x10400000)` | 在 GPU 0 的域 1 创建 B，从 B 的第 0 字节映射 |

[cuMemMap](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp#L168) 的第一个参数按字节移动到 `base + i × G`，第三个参数相对于本次的分配句柄，当前接口要求为 0。映射后还需[设置读写权限](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp#L176)。显存放置可选局部域，访问控制按整张设备生效。要让计算靠近显存，应用还要在[域 1 的流](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp#L110)提交使用 `localizedPtrs[1]` 的任务。假设按 32 位元素写入，块 4、每块 128 个线程、块内线程 6 写下标 518，地址为 `0x10200000 + 518 × 4 = 0x10200818`。原例只[回查分配属性](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp#L189)，没有启动核函数。[CUDA 局部域指南](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/04-special-topics/locality-domains.html)

[cuMemRelease](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp#L178) 放掉当前句柄引用，映射仍使分配存活。所有读写结束后[逐段取消映射，整段归还地址](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp#L208)。所有映射和句柄引用都释放后，物理存储才可回收。[Driver API 虚拟内存管理](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html)

T400 上另做普通设备内存对照。实测 `G = 2097152` 字节，A、B 分别填 `0x11`、`0x22`。从 `base + G - 2` 一次拷出 4 字节，得到 `11 11 22 22`。为了交换映射，第一次保留两个句柄。等待写完、读完，取消映射，按 B、A 顺序重新映射并设置访问权限，再释放句柄。未改写内容，同一地址读出 `22 22 11 11`。这验证了虚拟地址的连续性和句柄释放后的映射有效性。局部域放置与性能尚未实测。

## cftUnicastPut 的发送与接收

[默认启动](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L759)在同一条流上先发数据，再发通知并等收件。按[源码常量](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L480)是 100 个 block，每块 [8192 字节](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L120)，每个进程发 819200 字节。示例 [README](../cpp/3_CUDA_Features/cftUnicastPut/README.md#L84) 中的 1000 块需要显式传入。以下用三个 MPI 进程讲清方向，假设同一台机器上每个进程各用一张卡。

| 在 rank 1 看什么 | 方向和作用 |
| --- | --- |
| [环形关系](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L544) | 数据按 0 → 1 → 2 → 0 传递。rank 1 的 `sendRank = 2`，`recvRank = 0`。 |
| [交换端点句柄](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L688) | rank 1 把自己的接收端点交给 0，并从 2 取得端点句柄，导入到当前进程的 `leId + 2`。端点 ID 属于各自进程，跨进程传递的是句柄。 |
| [两个入口](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L712) | 每张卡用 `cuMemMap` 把自己的接收显存映射给本地 `exportPtr`，再用 [cuLogicalEndpointBindMem](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L737) 将同一分配绑到自己的端点。各进程绑定后汇合。远端通过导入的端点 ID 和字节偏移定位这份显存。 |

[填数](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L310)时，每块 32 个线程协作填 2048 个 int。rank 1 的 block 4、线程 6 在第 17 次迭代写 `smemBuf[6 + 16 × 32] = 2048 + 518 = 2566`。块内同步后，线程 0 通过 [fence_proxy_async 和 fabric_try_put](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L320) 发整块。块起点为 `4 × 8192 = 32768` 字节，跟踪的值落在 rank 2 接收区字节偏移 `32768 + 518 × 4 = 34840`，即 int 下标 8710。[接收校验](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L777)算出 `1 × 2048 + 8710 % 2048 = 2566`。块号只改变落点，同一发送方的每块内容相同。

[putBar](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L330) 跟踪本块发出的操作，1 个线程到达，按每 16 字节一个单位计 512，完成后还要检查错误报告。成功路径上，同流第二个核函数等全部数据块结束，再向 2 的同步区[写 16 字节标志](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L386)。rank 1 随后[轮询自己接收区的第一个标志字](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L423)，等 0 发来通知。该标志说明上游已发完，不能说明下游已消费数据。[NVIDIA CFT 指南](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/04-special-topics/compute-fabric-transport.html)

单卡对照只复用了填数、邻居计算和校验代码。用 rank 编号代替端点句柄，数据先从 T400 拷回主机再用 MPI 传递。三个进程在下标 8710 分别收到 4614、518、2566。这只验证了数据方向和下标，未执行真实 CFT 指令或跨卡通知。

## cftUnicastPut 的两处计数

使用 `--counted` 时，先[检查硬件能力](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L470)，再[给端点启用计数](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L660)。每个进程把自己的接收显存[清零](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L722)，在 819200 字节数据后复用 16 字节同步区的前 8 字节作为计数器，起点满足 256 字节对齐。默认模式的标志和这个计数器在不同运行模式下使用。[一次启动](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L750)就能完成发送和接收等待。

| 跟着 rank 1 读 | 方向、地址和单位 |
| --- | --- |
| [发给 2](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L237) | block 4 的线程 0 把共享内存里的 8192 字节发往 2。`offset = 32768` 选数据位置，`counterOffset = 819200` 选同一远端端点的计数器。所有块的数据偏移不同，计数器偏移相同。 |
| [本块等发送](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L248) | `putBar` 在 rank 1 本块的共享内存里，等一次线程到达和 `8192 / 16 = 512` 个传输计数单位。屏障阶段完成后再读错误报告。 |
| [本卡等接收](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L284) | 只有 rank 1 的 block 0 线程 0 用 `counterPtr` 轮询本卡计数器，等 0 发来的总字节数达到 `100 × 8192 = 819200`。它无需先等本卡其他 block。CPU 在[流同步](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L763)处等整个核函数结束，才拷回校验。 |

[PTX 的计数规则](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#fabric-counted-completion-mechanism)按目标数据的字节数计，更新是系统作用域的原子操作，每次更新多少字节没有固定保证。中途的数值无法定位哪些块已到。最终值能用来等待这批数据的前提是初值、总量、写入范围和发送次数都正确。发送方还要检查操作状态。传输可能部分执行，带计数的请求出错后不能直接重发。[NVIDIA CFT 错误处理](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/04-special-topics/compute-fabric-transport.html)

本地单卡实验沿用 rank 1 的填数公式，用普通显存写入和 `atomicAdd` 模拟每块记一次账，每轮结束后才读回，未执行跨卡 CFT。先只写块 1～99，累计 811008 字节，`received[8710] = 2566`，`received[0] = 0`。补写块 0 后总计 819200，首元素 2048，全对。重置后刻意漏写块 0、重复写块 4，同样累计 819200，却有 2048 个 int 不匹配。计数和[逐项校验](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L777)回答不同问题。

示例[解析并打印错误](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L180)，没有自动恢复。如果计数无法达到目标，[调试等待](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L158)约 30 秒后报告超时，调用方执行 `__trap()`。定义 `NDEBUG` 时没有该超时。正常完成后[所有进程汇合](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L803)，释放导入的端点引用，解绑并销毁自己的端点，归还编号后再释放 VMM 资源。

## cdpSimplePrint 谁启动了子网格

[CPU 只启动一次](../cpp/3_CUDA_Features/cdpSimplePrint/cdpSimplePrint.cu#L174)，`<<<2, 2>>>` 表示每个网格 2 块，每块 2 线程。默认 `max_depth = 2`，实际打印深度 0、1。每个线程的 `depth` 是按值传入的参数。[先加一再判断](../cpp/3_CUDA_Features/cdpSimplePrint/cdpSimplePrint.cu#L99)，到达上限就返回。[第 107 行](../cpp/3_CUDA_Features/cdpSimplePrint/cdpSimplePrint.cu#L107)在所有线程的执行路径上，所以每个未到上限的父线程各启动一个完整的子网格。每个父块产生 `2 个线程 × 2 个子块 = 4 个子块`。

| 打印深度 | 本层网格 | 本层块 | 本层线程 | 谁发起 |
| --- | ---: | ---: | ---: | --- |
| 0 | 1 | 2 | 4 | CPU |
| 1 | 4 | 8 | 16 | 上层 4 个线程 |
| 2（最大深度至少为 3） | 16 | 32 | 64 | 上层 16 个线程 |

每个网格的 `blockIdx.x` 都重新从 0 开始。[全局计数器](../cpp/3_CUDA_Features/cdpSimplePrint/cdpSimplePrint.cu#L39)让每块的线程 0 通过 [atomicAdd 取旧值](../cpp/3_CUDA_Features/cdpSimplePrint/cdpSimplePrint.cu#L87)，写进本块的 `s_uid`。第一次同步保护另一个线程对编号的读取。[print_info](../cpp/3_CUDA_Features/cdpSimplePrint/cdpSimplePrint.cu#L45) 只让当前块线程 0 打印，末尾同步让本块两个线程都经过打印步骤才继续。缩进表示深度，编号分配和打印顺序可能不同。

跟踪 UID 0 的线程 1。它发起 `cdp_kernel<<<2, 2>>>(2, 1, 1, 0)`。两个子块都收到父线程号 1 和父块号 0，打印均由各自的线程 0 执行。在一次 T400 运行中，这两行是 `BLOCK 6 launched by thread 1 of block 0` 和 `BLOCK 7 launched by thread 1 of block 0`。这两个编号会随运行变化。传给子网格的是父块编号的整数值，每个子块都另有自己的共享内存。[父网格的完成包含后代网格的完成](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/04-special-topics/dynamic-parallelism.html)，因此 [CPU 在末尾等待](../cpp/3_CUDA_Features/cdpSimplePrint/cdpSimplePrint.cu#L180)就覆盖了整棵启动树。父线程提交一次启动后可以继续执行。

[构建开关](../cpp/3_CUDA_Features/cdpSimplePrint/CMakeLists.txt#L35)启用了可分离编译。本次构建可见 `-rdc=true`、设备链接和 `-lcudadevrt`。本机 nvcc 13.2.51 编出的 PTX 先调用 `__cudaCDP2GetParameterBufferV2`，再向偏移 0、4、8、12 字节写入最大深度、下一层深度、父线程号和父块号，随后调用 `__cudaCDP2LaunchDeviceV2`。这些内部符号用于观察编译结果。

在仓库根目录复现 T400 的三层输出，可以逐层数含 `BLOCK` 的打印行，核对 2、8、32，合计 42。

```bash
cmake -S cpp/3_CUDA_Features/cdpSimplePrint -B build/cdpSimplePrint -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/cdpSimplePrint --parallel 2
./build/cdpSimplePrint/cdpSimplePrint -depth=3
```

## cdpSimpleQuicksort 如何确定子区间

[run_qsort](../cpp/3_CUDA_Features/cdpSimpleQuicksort/cdpSimpleQuicksort.cu#L154) 从 CPU 启动 `<<<1, 1>>>(data, 0, 127, 0)`。每个网格仅有一个线程，串行扫描当前区间，分完后由这个 GPU 线程启动最多两个独立的子网格。各层沿用同一块全局显存，只改变闭区间和递归深度。

用本机[种子 2047](../cpp/3_CUDA_Features/cdpSimpleQuicksort/cdpSimpleQuicksort.cu#L176)生成的 128 个元素，按 0 起始下标跟踪[第一轮分区](../cpp/3_CUDA_Features/cdpSimpleQuicksort/cdpSimpleQuicksort.cu#L85)。取中间下标 63 的值 25 作为比较基准。左指针跳过小于 25 的值，右指针跳过大于 25 的值。[交换](../cpp/3_CUDA_Features/cdpSimpleQuicksort/cdpSimpleQuicksort.cu#L116)保存好的两个数后，左右指针各前进一格，即使两边都等于 25 也能继续推进。

| 第几次交换 | 左端下标和值 | 右端下标和值 | 交换后的观察 |
| --- | --- | --- | --- |
| 1 | `0 → 126` | `125 → 15` | 右指针先跳过下标 127 的 59、126 的 106，交换后指针指向 1 和 124。 |
| 2 | `2 → 30` | `123 → 6` | 左指针跳过 1 的 8，右指针跳过 124 的 76。 |
| 16 | `28 → 116` | `63 → 25` | 值 25 移到下标 28，原下标 63 变成 116。局部变量 `pivot` 仍为 25。 |
| 23 | `36 → 91` | `41 → 22` | 下标 37～40 的值为 6、20、2、8。左指针继续到 41，右指针停在 40。 |

[指针相减](../cpp/3_CUDA_Features/cdpSimpleQuicksort/cdpSimpleQuicksort.cu#L125)得到元素下标，`nright = 40` 是左段终点，`nleft = 41` 是右段起点。此时左段最大值 25，右段最小值 26，两段内部仍待排序。GPU 分别启动[左段](../cpp/3_CUDA_Features/cdpSimpleQuicksort/cdpSimpleQuicksort.cu#L135)和[右段](../cpp/3_CUDA_Features/cdpSimpleQuicksort/cdpSimpleQuicksort.cu#L146)。父线程在启动前对全局内存的写入对子网格可见，两段互不重叠，允许并发。销毁流保留已提交的工作，CPU 在[根网格启动后](../cpp/3_CUDA_Features/cdpSimpleQuicksort/cdpSimpleQuicksort.cu#L166)等整棵树完成。[动态并行执行模型](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/04-special-topics/dynamic-parallelism.html) · [流销毁语义](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-runtime-api/group__CUDART__STREAM.html)

[停止条件](../cpp/3_CUDA_Features/cdpSimpleQuicksort/cdpSimpleQuicksort.cu#L79)是深度至少 16 或 `right - left <= 32`。两端都算，所以最多 33 个元素就会直接进入[选择排序](../cpp/3_CUDA_Features/cdpSimpleQuicksort/cdpSimpleQuicksort.cu#L43)。宏名 `INSERTION_SORT` 和英文注释容易误导。以右段为例，`[41,127]` 按 51 切成 `[41,67]` 和 `[68,127]`。前一段有 27 个元素，当前线程在第一趟把下标 55 的 26 与下标 41 的 30 交换，无需新启动网格。最终 25 排在下标 40。

```text
[0,127]  基准 25
├─ [0,40]  基准 3
│  ├─ [0,4]  选择排序
│  └─ [5,40]  基准 5
│     ├─ [5,6]  选择排序
│     └─ [7,40]  基准 16 → [7,19]、[20,40] 各自选择排序
└─ [41,127]  基准 51
   ├─ [41,67]  选择排序
   └─ [68,127]  基准 114
      ├─ [68,116]  基准 100 → [68,100]、[101,116] 各自选择排序
      └─ [117,127]  选择排序
```

T400 实测共有 7 个分区网格和 8 个收尾网格。原例[只校验相邻元素是否非降序](../cpp/3_CUDA_Features/cdpSimpleQuicksort/cdpSimpleQuicksort.cu#L192)，临时跟踪版额外逐项比较 CPU 的 `std::sort` 结果。从根目录复现输入时可用 `-v=1`，本分支[单字母参数处理](../Common/helper_string.h#L103)会让 `-v` 保留开头的连字符，无法匹配 `v`。原例打印输入和校验结果，分区树来自临时跟踪。

```bash
cmake -S cpp/3_CUDA_Features/cdpSimpleQuicksort -B build/cdpSimpleQuicksort -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/cdpSimpleQuicksort --parallel 2
./build/cdpSimpleQuicksort/cdpSimpleQuicksort -num_items=128 -v=1
```

## cdpAdvancedQuicksort 如何分配写入位置

[打开离线交互图](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.html)，选线程 518，切换运行 A、B，再比较 512 和 1024。图中两次记录来自同一输入的 T400 临时跟踪版，展示的是第一轮分区结果，后续还会排序。

[默认输入](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L600)有 100 万个元素。课堂改用 `-size=1025 -seed=87 -debug`，在本机生成 0～9 的小整数。按[头文件](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpQuicksort.h#L34)和[启动分支](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L438)，1024 个及以下直接做双调排序。1025 个会启动 3 个块，每块 512 线程，最后一块仅线程 0 继续。第一轮从 `gpudata` 读，左右两组都向同一个 `scratchdata` 写。下标从 0 开始，按元素计。

| 跟踪运行 A | 推导 |
| --- | --- |
| [读数](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L169) | Block 1、线程 6 对应 `thread_id = (1 << 9) + 6 = 518`，块内 Warp 0、lane 6。区间起点 0，基准值 `indata[512] = 4`，当前值 `indata[518] = 8`。 |
| [投票](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L197) | 输入下标 512～543 的 32 个数中，右组 `gt_mask = 0xa2183a76` 有 14 个 1，左组 `lt_mask = 0x5de7c589` 有 18 个 1。最低位对应 lane 0。 |
| [申请和广播](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L219) | lane 0 对两个计数器分别执行原子加。左侧旧计数 437，留出 437～454。右侧旧计数 493，起点 `1025 - (493 + 14) = 518`，留出 518～531。用 `active.shfl(..., 0)` 广播两段起点。 |
| [组内编号与写入](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L237) | [PTX 的 %lanemask_lt](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#special-registers-lanemask-lt) 给 lane 6 的低 6 位置 1。`0xa2183a76 & 0x3f = 0x36`，右组里排在它前面的 lane 有 1、2、4、5。`__popc` 得 4，写入 `scratchdata[0 + 518 + 4] = 8`。运行 B 的右侧旧计数 494，写入下标变为 521。两次输入相同、组内编号相同，原子申请顺序可以变化。 |

[第一次 gt_mask 为零](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L203)只说明当前活跃组内无人严格大于基准。改成 `>=` 再投一次，等于基准的值就能分到右侧。本次线程 512 和 1024 的值都为 4，前者所在组有更大的值，4 去左组。尾组只有一个 4，重投后去右组。整轮左侧 486 个，右侧 539 个，两个区间内还没排好序。各 Warp 拿到互不重叠的范围，同一 Warp 靠同组前缀计数区分每个线程的写入位置。

从仓库根目录复现原例，`-verbose` 显示输入和最终结果，临时跟踪的中间位置可在图中查看。

```bash
cmake -S cpp/3_CUDA_Features/cdpAdvancedQuicksort -B build/cdpAdvancedQuicksort -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/cdpAdvancedQuicksort --parallel 2
./build/cdpAdvancedQuicksort/cdpAdvancedQuicksort -size=1025 -seed=87 -debug -verbose
```

## cdpAdvancedQuicksort 谁启动下一轮

[按原子加次序回放](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.html#dispatch) · [两个缓冲区的去向](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.html#children) · [自测](questions.md#谁接手临时数组的下标-522)

### 从线程 518 跟到下一个核函数

[第 248 行](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L248)每个有效线程写一个元素。[第 253～268 行](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L253)只有每个有效 Warp 的 lane 0 更新 `sorted_count`，加的是本组的有效元素数。左右的 `lt_offset` 和 `gt_offset` 用来分配位置，它们在搬数据之前就增加了。`sorted_count` 用来决定由谁启动后续任务，计满时各段内部还要排序。

用 `-size=1025 -seed=87 -debug` 单独记录首层的 33 次原子加。记录按返回的旧值排列，和上节跟踪写入位置的运行 A、B 分开采集。每次先取旧值，再把自己的增量加一次与 `len` 比较。若先原子加、再单独读总数，多个线程都有机会读到最终值。

| 本次报数的线程 | 左 + 右 | 旧值 + 本组数量 | 下一步 |
| --- | --- | --- | --- |
| Block 1，块内线程 0，全局 512 | 18 + 14 | 256 + 32 = 288 | 全局线程 518 是这个 Warp 的 lane 6。它参与写入，由 512 代整组计数。 |
| Block 0，块内线程 64 | 15 + 17 | 992 + 32 = 1024 | 还差一个，当前组退出。 |
| Block 2，块内线程 0，全局 1024 | 0 + 1 | 1024 + 1 = 1025 | 本次由它读取两段长度、创建流并启动子任务。 |

`atomicAdd` 返回旧值，对同一计数器的每次非零增量都唯一确定一段计数范围。只有最后一次恰好到达 `len`。这里没有全网格集合等待。[普通原子操作](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/05-appendices/cpp-language-extensions.html#atomic-functions)使用 relaxed 内存序。按[动态并行的全局内存可见性规则](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/04-special-topics/dynamic-parallelism.html)，子网格能看到启动线程在启动前可见的写入。原版计数能选出唯一的启动者，仅凭计数无法证明其他线程写出的数据都已对它可见。下述独立修复版先同步活跃组，再由各组的 lane 0 以设备作用域的 acquire/release 原子加交接。

### 两个子区间写到哪里

用 G 表示 [gpudata](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L490)，S 表示 scratchdata。`source_is_indata` 为真表示本层的 `indata` 指向 G，否则本层的 `outdata` 指向 G。父线程[释放当轮计数记录](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L280)后仍保留两个数组。左右子任务分别提交到 `lstream`、`rstream`，各自只处理自己的范围，是否重叠执行由调度决定。[CPU 在这里等整棵任务树完成](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L452)。

| 本次运行 | 下标范围，含两端 | 任务 | 读 → 写 |
| --- | --- | --- | --- |
| 1025，左 486 | 0～485 | [双调排序](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L336)，1 块 × 512 线程 | S → G |
| 1025，右 539 | 486～1024 | [双调排序](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L380)，1 块 × 1024 线程 | S → G |
| 2048，左 1013 | 0～1012 | 1 块 × 1024 线程收尾 | S → G |
| 2048，右 1035 | 1013～2047 | [递归分区](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L365)，3 块 × 512 线程，深度 1 | S → G |
| 1035 再分，左 627 | 1013～1639 | 1 块 × 1024 线程收尾 | G → G |
| 1035 再分，右 408 | 1640～2047 | 1 块 × 512 线程收尾 | G → G |

接上节运行 A 的写入 `S[522] = 8`。右段的局部下标是 `522 - 486 = 36`，新核函数的线程 36 把它[读入 `sortbuf[36]`](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpBitonicSort.cu#L101)。整段经共享内存排序后，线程 36 从同一格[写回](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpBitonicSort.cu#L165) `G[522] = 5`。这组输入排序后所有 8 在 813～921，单看数值无法分辨原来的那个 8。

长度在 2～1024 时，[第 334 行](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L334)用 [`__qsflo`](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L58) 找出 `len - 1` 的最高置位，再取能容纳 `len` 的最小 2 的幂。486 补 26 个，539 补 485 个，空位用 `0xffffffffu`，写回仅覆盖有效元素。长度 1 只需确保数据在 G。超过 1024 且当前深度小于 16 时才继续快排，达到深度上限的大段交给 [big_bitonicsort](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L354)。

把命令改为 `-size=2048 -seed=87 -debug`。首层全局 Warp 49（Block 3、块内 Warp 1）的线程 1568 最后报数，`2016 + (10 + 22) = 2048`。右段在递归时把指针从 `(G, S)` 换为 `(S, G)`，原数据无须额外整段复制。记录中 `S[1013 + 1035 / 2] = S[1530] = 7`，下一层分成 627 和 408。各 Warp 拿到位置的顺序可能改变，下层基准和长度也可能随之改变。此时子网格已经将分区结果写到 G，两个小段都可以先读入共享内存，再原地写回 G。

### 左侧为空能否直接结束

[原版第 287 行](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L287)认为 `lt_len == 0` 表示全相等。[对照实验](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.html#empty-left)中，前 32 个元素是 9、8 交替，其余 993 个为 4，基准值是 4。首个 Warp 全部大于 4，其余各组[重投时使用 >=](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L203)，也全部进入右侧。左 0、右 1025，首组里相邻的 9、8 仍然逆序。T400 上直接调用原版 `run_quicksort_cdp`，10 次都能复现，另两次全 4 对照通过。

[独立上游 PR #513](https://github.com/NVIDIA/cuda-samples/pull/513)记录是否有整组严格大于基准。左侧为空时若存在这样的组，继续排右侧。只有全部相等才直接返回。修复版与 `std::sort` 逐项核对的 529 组数组全部通过。当前学习分支保留原版。

另一个独立限制来自[待处理启动数](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L650)。本机运行 `-size=10000000 -seed=87` 时两版都触发了 `cudaLimitDevRuntimePendingLaunchCount`，在临时构建中将 4096 提至 32768 后均通过。该数字只对应这次实验，PR 没有改动这个上限。

## cdpAdvancedQuicksort 怎样收尾

[四个槽位的回放](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.html#ring) · [跟踪线程 36 或输入 518](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.html#bitonic) · [自测](questions.md#为什么线程-36-没有把原来的-8-写回去)

### 每个分区有一条计数记录

`gpudata`、`scratchdata` 保存元素。[qsortAtomicData](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpQuicksort.h#L46) 保存一个快排区间的左右预留量、已报数的元素个数和分配编号。同一轮快排的所有 Block 共用这一条。实际 `sizeof(qsortAtomicData) = 128`，四个 unsigned 占 16 字节，结构体按 128 字节对齐。[主机预留](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L412) 2²⁰ 条，共 128 MiB。根任务直接使用编号 0，故 `head = 1`，其余三个计数初值为 0。1025 个输入分出 486 与 539 后直接双调收尾，只用编号 0。上一讲 2048 那次，右段 1035 需要再申请编号 1。

[归还记录](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L280)之前，最后报数的线程已把两段长度保存在局部变量里。子区间若要[继续快排](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L358)才申请新记录并清零三个分区计数。整棵任务树结束后，主机才[释放管理结构和记录数组](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L474)。

[分配](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L95)时取 `head` 原子加之前的值作为完整编号，槽位为 `index & (stacksize - 1)`，容量是 2 的幂。把容量缩为 4，编号 4 和 0 都落在槽 0，记录里存完整编号以区分两次使用。[归还函数](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L113)里 `count` 数累计归还了几条，`max` 记录已报告归还的最大编号加 1，`tail` 是回收边界，编号小于它的记录已允许复用。头文件中 count、max 的英文说明容易造成误解，以实际更新语句为准。

以下用 T400 上单线程调用原函数，指定顺序，每次操作都完整结束后再执行下一步。假设每个编号只归还一次，归还了 3 条且最大编号为 2，就能确定归还的是 0、1、2。

| 动作 | head | tail | count | max | 解释 |
| --- | ---: | ---: | ---: | ---: | --- |
| 预留 0 | 1 | 0 | 0 | 0 | 根分区 |
| 还 0，申请 1、2 | 3 | 1 | 1 | 1 | 两个子区间 |
| 先还 2 | 3 | 1 | 2 | 3 | 只归还了 0、2，缺 1 |
| 申请 3、4 | 5 | 1 | 2 | 3 | 4 绕回槽 0，逻辑编号仍为 4 |
| 还 1 | 5 | 3 | 3 | 3 | 0～2 齐了，允许复用槽 1、2 |
| 还 4 | 5 | 3 | 4 | 5 | 还缺 3 |
| 还 3 | 5 | 5 | 5 | 5 | 全部归还 |

### 为什么原版有时先报错再显示通过

单个原子操作不会丢失更新，先改 count 再改 max 这两步却可能和另一次归还穿插。假设 0 已归还，1 和 2 在用。

1. 归还 2 的线程把 count 加到 2，暂时还没更新 max。
2. 归还 1 的线程把 count 加到 3，max 更新为 2。局部判断 `2 != 3`。
3. 归还 2 的线程把 max 更新为 3，手上仍是自己的局部 count 2。局部判断 `3 != 2`。

结果两个全局值最终都为 3，tail 仍为 1。原版程序用下面的命令可尝试复现，发生与否取决于调度。T400 某次在 28608 个元素时打印 `head = 60, tail = 58, count = max = 60`。[检查环形记录](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L465)打印错误后仍会继续，[后面的 PASSED](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L573)只检查元素是否为非降序。

```bash
./build/cdpAdvancedQuicksort/cdpAdvancedQuicksort -size=65536 -seed=87 -loop-step=64
```

[独立上游 PR #514](https://github.com/NVIDIA/cuda-samples/pull/514) 先报告编号，再用设备作用域的 acquire/release 原子加累计归还数，最后重新读最大值。申请时用比较交换保留检查过的槽位，固定重试次数，避免满时 `loop--` 从 0 回绕。满环通过缩小容量单测。原例深度 0～16 的快排任务总数至多 2¹⁷ − 1，实际容量 2²⁰ 条，正常调用不需要绕回。并发归还的报错在原例容量下也能发生。

### 线程 36 的搭档和输入 518 的去向

[右段启动](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L380) → [bitonicsort 入口](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpBitonicSort.cu#L302) → [bitonicsort_kernel](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpBitonicSort.cu#L92)。一个 Block 有 1024 个线程，`sortbuf` 是 4096 字节的静态共享内存。右段 `offset = 486, len = 539`，线程 0～538 读取 S[486～1024]，539～1023 把 `0xffffffffu` 填进自己的格子。填充值参与比较，最终只写回前 539 格。

[外层 k](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpBitonicSort.cu#L113) 依次为 2、4、8、…、1024。同一阶段每 k 个相邻元素为一组，`(t & k) == 0` 的组升序，另一组降序。内层 j 从 k/2 逐步减半到 1。[搭档 t ^ j](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpBitonicSort.cu#L119) 只翻转一位，配对双方互相指向。最后 `k = 1024` 时所有线程都满足 `t & k == 0`，整段升序。共 10 个阶段，1 + 2 + … + 10 = 55 步。

| 运行 A，固定线程 36 | k | j | 搭档 | 两格比较前 → 比较后，线程 36 在前 |
| --- | ---: | ---: | ---: | --- |
| 第 1 步 | 2 | 1 | 37 | 8, 9 → 8, 9 |
| 第 2 步 | 4 | 2 | 38 | 8, 6 → 8, 6 |
| 第 3 步 | 4 | 1 | 37 | 8, 9 → 9, 8 |
| 第 16 步 | 64 | 32 | 4 | 8, 5 → 8, 5，跨 Warp |
| 第 46 步 | 1024 | 512 | 548 | 5, MAX → 5, MAX |
| 第 55 步 | 1024 | 1 | 37 | 5, 5 → 5, 5 |

第 3 步对照[判断方向](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpBitonicSort.cu#L134)。36 在左侧，`ascend = 0, descend = 4`，`36 & 4 = 4`，走小于比较，8 < 9。37 在右侧，`ascend = 4, descend = 0`，`37 & 4 = 4`，走大于比较，9 > 8。两个线程都决定交换，36 把 8 写到格 37，37 把 9 写到格 36。每步[读完同步](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpBitonicSort.cu#L124)防止别人覆盖尚未读取的旧值，[写完同步](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpBitonicSort.cu#L157)保证下一步读到本步的结果。

用第 1 讲保存的分区结果单独重放右段，临时版本给每个数附上原始下标，同步移动标签，比较时仅用数值。运行 A 的输入 518 从格 36 出发，最后在格 388，由线程 388 写到 G[874]。线程 36 写 G[522] = 5。运行 B 的输入 518 从格 35 出发，最终写到 G[869]。原版没有标签，只有最终数组时不能分辨重复值。

### 大段的备用路径

[深度上限分支](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu#L353)只在深度已达 16 且子段仍超过 1024 时启动 [big_bitonicsort](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpBitonicSort.cu#L312)。另做直接调用测试，取 `offset = 1013, len = 1035`，补到 2048，和上一讲实际继续递归的路径分开。前 1035 个位置在 indata，余下 1013 个位置借用 [backbuf](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpBitonicSort.cu#L207)。一块 1024 个线程，每个线程按步长 1024 处理多个逻辑下标。每对由[较小下标的线程](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpBitonicSort.cu#L232)负责读写双方，每轮 j [同步一次](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpBitonicSort.cu#L279)。只有输出地址不同时才[复制有效结果](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpBitonicSort.cu#L286)。

## cdpBezierTessellation 一条曲线如何分给一个 Warp

[拖动控制点与选择子线程](../cpp/3_CUDA_Features/cdpBezierTessellation/cdpBezierTessellation.html) · [源码](../cpp/3_CUDA_Features/cdpBezierTessellation/BezierLineCDP.cu#L64) · [自测](questions.md#九个顶点为什么要除以八)

[主机初始化](../cpp/3_CUDA_Features/cdpBezierTessellation/BezierLineCDP.cu#L195) 256 段二次贝塞尔曲线。每段的 P₀ 继承上一段的 P₂，第一段从 (0, 0) 开始。相邻曲线共享端点，切线方向可能不连续。每段都有自己的 `vertexPos`，所以相邻两段各自保存一份接头坐标。P₁ 控制形状，曲线一般不经过它。

| 取本机下标 82 的曲线 | 过程和数据 |
| --- | --- |
| [父网格](../cpp/3_CUDA_Features/cdpBezierTessellation/BezierLineCDP.cu#L220) | 4 块 × 64 线程，块 1 的线程 18 计算 `lidx = 1 × 64 + 18 = 82`。一条曲线由一个父线程负责。 |
| [估计细分程度](../cpp/3_CUDA_Features/cdpBezierTessellation/BezierLineCDP.cu#L112) | P₀ ≈ (0.13824, 0.36044)，P₁ ≈ (0.32481, 0.93190)，P₂ ≈ (0.90848, 0.62210)。端点中点 M ≈ (0.52336, 0.49127)。P₁ 到 M 的距离除以端点间距为 `0.48330 / 0.81347 ≈ 0.59411`。变量 `curvature` 是形状估计量，同一直线上的控制点偏离中点也会让它变大。公式要求两端点不同。 |
| [申请和启动](../cpp/3_CUDA_Features/cdpBezierTessellation/BezierLineCDP.cu#L115) | 比值乘 16 得到约 9.506，转 int 截为 9，再限制到 4～32。设备端申请 `9 × sizeof(float2) = 72` 字节。每条曲线单独启动一个子网格，`ceil(9 / 32.0f) = 1` 块，32 线程。所有合法顶点数都只用一块。 |
| [子线程 4](../cpp/3_CUDA_Features/cdpBezierTessellation/BezierLineCDP.cu#L76) | 线程 0～8 写 9 个顶点，9～31 跳过计算。`u = 4/(9−1) = 0.5`。这是沿曲线的参数，均匀取 u 不保证相邻点距离相同。 |
| [计算和写入](../cpp/3_CUDA_Features/cdpBezierTessellation/BezierLineCDP.cu#L87) | 依次用 `(1-u)²`、`2u(1-u)`、`u²` 加权 P₀、P₁、P₂。线程 4 的权重为 1/4、1/2、1/4，结果刚好在 M 与 P₁ 的中间。T400 写出 `bLines[82].vertexPos[4] ≈ (0.4240842, 0.7115822)`。每个参与线程自己累加三个控制点，彼此写不同槽位。 |
| [释放](../cpp/3_CUDA_Features/cdpBezierTessellation/BezierLineCDP.cu#L227) | 计算与清理由主机按序提交至同一流。[父网格完成包含其子网格完成](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/04-special-topics/dynamic-parallelism.html)。随后 [freeVertexMem](../cpp/3_CUDA_Features/cdpBezierTessellation/BezierLineCDP.cu#L131) 由设备线程释放各自的顶点数组。主机释放 `bLines_d` 和 `bLines_h`。[设备端的 cudaMalloc 与 cudaFree](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/05-appendices/device-callable-apis.html) 使用设备堆，需要和主机侧分配区分。 |

[第 222 行的 Done!](../cpp/3_CUDA_Features/cdpBezierTessellation/BezierLineCDP.cu#L222) 紧接异步启动，后面只留了绘图注释。原例没有画线或逐点验证。临时跟踪版在释放前用另一个核函数把顶点整理到主机预先申请的设备缓冲区，再拷回 CPU。T400 上 256 段合计 3941 个顶点，逐段连线可得 3685 条线段。CPU 用双精度做两层线性插值，逐坐标与 GPU 记录比较，最大绝对误差约 1.26 × 10⁻⁷。具体控制点随平台的 `rand()` 序列而变化。

[离线图](../cpp/3_CUDA_Features/cdpBezierTessellation/cdpBezierTessellation.html#curve)默认显示本次实测的曲线 82，拖动 P₁ 后切换到浏览器计算。点“把 P₁ 放到 M”可观察直线与 4 点下限，切换曲线 100 可观察 32 点上限。手动复现原例可从仓库根目录执行以下命令。

```bash
cmake -S cpp/3_CUDA_Features/cdpBezierTessellation -B build/cdpBezierTessellation -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/cdpBezierTessellation --parallel 2
./build/cdpBezierTessellation/cdpBezierTessellation
```

## cdpQuadtree 一个点写到哪里

[选一个点](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.html#space) · [对照 32 个 lane](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.html#vote) · [查看共享内存的六个阶段](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.html#scan) · [核对下标](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.html#result) · [自测](questions.md#为什么输入-582-写到下标-395)

第 1/2 讲跟踪根节点。四叉树把平面分成四块，连续保存每块里的点。以地图框选为例，查询框只落在右上区时，其他三区可以整段跳过。本例负责建树。读这一步时，把“点在平面上的位置”和“点在数组里的位置”分开。输入 582 的坐标始终约为 `(0.607401, 0.853004)`，根节点重排后它位于下标 395，子节点内还会继续重排。

### 从两个坐标找到线程 70

[主机端](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L703)用 Thrust 分配两对设备数组。[Points](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L46) 每个对象保存两个指针。`points[0].get_point(582)` 组合 `x_d0[582]` 和 `y_d0[582]`，`points[1]` 指向另一对数组。坐标归四个 `device_vector` 管，复制两个 `Points` 对象只复制指针。[节点](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L136)记住本层编号、包围盒和点的左闭右开区间。根节点覆盖 `[0,1) × [0,1)`，点区间是 `[0,1024)`。[中心](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L105)取包围盒对角点的中点 `(0.5, 0.5)`。落在中线上的点按 `x >= 0.5` 归右、`y >= 0.5` 归上。

[根节点启动](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L753)代入得 `<<<1, 128, 64>>>`。128 个线程分成 4 个 Warp。动态共享内存为 4 个象限 × 4 个 Warp × 4 字节，共 64 字节。[行指针](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L289)把 16 个连续的 `int` 看成一张表，`s_num_pts[1][2]` 就是 `smem[6]`。

[划分输入](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L347)时每个 Warp 取 `max(32, ceil(1024 / 4)) = 256` 个点。四个 Warp 分别读 `[0,256)`、`[256,512)`、`[512,768)`、`[768,1024)`。每个 Warp 都会遇到四个象限。线程 70 属于 Warp 2，lane 为 6。[读点循环](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L366)从 `512 + 6` 开始，步长为 32。`tile32.any` 让整组一起决定是否再做一轮，`is_active` 单独保护每个 lane 的读取和投票。根节点正好满 8 轮。尾轮不足 32 个时可对照 [35 个点的例子](simpleVoteIntrinsics.md#让一个-warp-分批处理-35-个点)。

| 第几轮 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 线程 70 读的下标 | 518 | 550 | 582 | 614 | 646 | 678 | 710 | 742 |
| 这个点的象限 | 左上 | 左下 | 右上 | 右上 | 右下 | 右下 | 左下 | 右下 |
| Warp 2 整轮的右上点数 | 5 | 8 | 9 | 9 | 6 | 11 | 7 | 7 |
| 线程 70 根节点写出的下标 | 129 | 637 | 395 | 400 | 920 | 928 | 673 | 945 |

### 第一遍按列计数，再按行求前缀和

[第一遍](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L376)对每个象限分别投票。`ballot` 的每一位告诉我们对应 lane 是否命中，`__popc` 统计置位总数，`shfl(num_pts, 0)` 广播 lane 0 的计数。每个线程都有自己的 `warp_cnts[4]`。同一 Warp 内各线程得到相同的四项计数，只让 [lane 0 写共享表](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L394)。第 403 行全块同步，保证后面跨 Warp 读一整行时四列都已填好。

| 象限 | Warp 0 | Warp 1 | Warp 2 | Warp 3 | 合计 | 根节点输出范围 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 左上 | 68 | 60 | 62 | 66 | 256 | `[0,256)` |
| 1 右上 | 69 | 53 | 62 | 52 | 236 | `[256,492)` |
| 2 左下 | 64 | 73 | 60 | 65 | 262 | `[492,754)` |
| 3 右下 | 55 | 70 | 72 | 73 | 270 | `[754,1024)` |

[扫描](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L411)时换了分工。`s_num_pts[warp_id][tile32.thread_rank()]` 让 Warp 1 的 lane 0～3 取出右上整行。它们分别处理最初 Warp 0～3 的计数。以右上这一行为例，依次点击图里的六个阶段。

| 阶段 | 列 0 | 列 1 | 列 2 | 列 3 | 重点 |
| --- | ---: | ---: | ---: | ---: | --- |
| 计数 | 69 | 53 | 62 | 52 | Warp 2 贡献 62 个右上点 |
| `shfl_up` 距离 1 | 69 | 122 | 115 | 114 | 第 2 列取上一步的 62 + 53 |
| `shfl_up` 距离 2 | 69 | 122 | 184 | 236 | 第 2 列取 115 + 69，行尾是右上总数 |
| [加前面象限的总数](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L433) | 325 | 378 | 440 | 492 | Warp 0 给右上每列加左上总数 256，得到各组的结束下标 |
| [整体右移一格](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L454) | 256 | 325 | 378 | 440 | 各组起点。右上首格取左上末格的 256 |
| [搬运结束](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L546) | 325 | 378 | 440 | 492 | 每个 Warp 的 lane 0 写回下一个可用位置，最后一列确定右边界 |

右移时把 16 格连成一排，首格填 0，各格再加 `node.points_begin()`，根节点这里加 0。前 16 个线程先把旧值读到各自的 `val`，第 462 行同步后才覆盖共享内存，避免前一个线程过早改掉后一个线程要读的值。第 469 行同步让整块看到新起点。Warp 2 的右上段为 `[378,440)`，长度正好为 62。

### 第二遍用位掩码排出同轮次序

[再次读点](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L477)时，`warp_cnts[1]` 已改存右上区下一个可写下标。Warp 2 从 378 开始，头两轮共写入 `5 + 8` 个，第三轮从 391 开始。对输入 `576～607`，[右上区投票](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L508)命中 lane 0、2、3、5、6、9、14、15、29。

```cpp
// 线程 70 在 Warp 2 内是 lane 6，只保留编号小于 6 的位。
int lane_mask_lt = (1 << 6) - 1;               // 0x0000003f
int vote = 0x2000c26d;                         // 9 个右上点
int rank = __popc(vote & lane_mask_lt);        // 0x2d，4 个更早的右上点
int dest = 391 + rank;                         // 395
```

按输入次序看，前面共有 `256 + (69 + 53) + (5 + 8) + 4 = 395` 个要先排入输出的点。按存储看，线程 70 调用 `out_points.set_point(395, p)`，分别写 `x_d1[395]` 和 `y_d1[395]`。本轮 9 个命中的 lane 依次拿到 391～399。全 Warp 的右上游标随后加 9 变成 400。各 Warp 区间分开，同轮各点的排名也互不重复，全程无需靠原子加抢位置。第 543 行保证搬运结束再复用共享表，第 554 行保证读取边界前四列都已更新。

**实测范围**　在 T400 上，CUDA 13.2 编译的原例输出 `Results: OK`。以上坐标、掩码和表格来自临时跟踪版，随输入而变。CPU 以象限编号稳定分组，核对了全部 1024 个点的坐标与根节点下标。离线图使用这批坐标复算，写入位置及 6 × 16 个阶段值均与记录一致。只运行原例可以检查树的校验结果。

```bash
cmake -S cpp/3_CUDA_Features/cdpQuadtree -B build/cdpQuadtree -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/cdpQuadtree --parallel 2
./build/cdpQuadtree/cdpQuadtree
```

## cdpQuadtree 从父节点到叶子

[逐层切换线程和数组](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.html#tree) · [回看根节点分区](#cdpquadtree-一个点写到哪里) · [自测](questions.md#为什么-288-还要拷回-288)

第 2/2 讲从上次的下标 395 出发。为方便对照，把 `points[0]` 和 `points[1]` 两对设备坐标数组简写为 A、B，把整棵树的节点数组首地址记为 `tree`。`A[582]` 表示一次 `points[0].get_point(582)` 组合出的两个坐标。所有编号从 0 开始。

### 线程 127 创建四个孩子

[第 543～554 行](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L543)先等块内所有线程完成点的搬运，再由每个 Warp 的 lane 0 把下一个写入下标存回共享表。第二次块同步后，[线程 127](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L562)才读表。所谓最后一个线程指编号最大。它在 Warp 3，lane 31。Warp 3 的 lane 0 是线程 96，已经写好最后一列。此时四行的最后一列恰好是四个象限的结束下标。若改让线程 0 发起，读取边界时也要把列号改为最后一列。

[第 586～601 行](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L586)为四个孩子各保存包围盒和连续下标区间。根节点的孩子使用下表。空间范围和数组区间均左闭右开。

| 子网格 `blockIdx.x` | 象限 | X 范围 | Y 范围 | 在 B 中的区间 | 点数 |
| ---: | --- | --- | --- | --- | ---: |
| 0 | 左上 | `[0,0.5)` | `[0.5,1)` | `[0,256)` | 256 |
| 1 | 右上 | `[0.5,1)` | `[0.5,1)` | `[256,492)` | 236 |
| 2 | 左下 | `[0,0.5)` | `[0,0.5)` | `[492,754)` | 262 |
| 3 | 右下 | `[0.5,1)` | `[0,0.5)` | `[754,1024)` | 270 |

[第 607 行](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L607)由每个需要继续细分的块发起一次 `<<<4,128,64>>>`。四个块分别接手四个孩子，每块各有 64 字节动态共享内存。传给孩子的是全局内存里的节点和坐标指针，孩子不继承父块的共享表。前面的块同步也把其他线程完成的写入交给启动线程。启动调用可以先返回，整个父网格需要等它启动的子网格全部完成才能被视作完成。四个块不要求同时执行。参见 [NVIDIA 动态并行指南的父子网格与内存可见性](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/dynamic-parallelism.html)。

### 为什么有三个编号和两个指针

[取当前节点](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L312)用 `nodes[blockIdx.x]`。传进来的 `nodes` 指向本次网格负责的四兄弟之首，根网格只有一个节点。`node.id()` 是节点在本层的编号，`blockIdx.x` 是它在当前网格内的编号。整层按满四叉树预留位置，第 `d` 层有 `4^d` 个槽位，层首在 `tree[(4^d-1)/3]`。实际分配到任务的块数可以更少。[构造函数](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L217)里每层乘 4，第 195 行旧注释写的 `2^k` 与实现不符。

| 深度 | 输入 `nodes` | 块号 | 层内 `id` | 当前节点 | 该节点覆盖的点 |
| ---: | --- | ---: | ---: | --- | --- |
| 0 | `tree + 0` | 0 | 0 | `tree[0]` | `[0,1024)` |
| 1 | `tree + 1` | 1 | 1 | `tree[2]` | `[256,492)` |
| 2 | `tree + 9` | 0 | 4 | `tree[9]` | `[256,310)` |
| 3 | `tree + 37` | 2 | 18 | `tree[39]` | `[279,295)` |

[第 566～577 行](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L566)的关键是 `children` 指向下一整层的起点，`&children[child_offset]` 指向这个父节点自己的四个孩子。四个连续的兄弟编号只差低两位，`id & ~3` 抹掉这两位，得出本组第一个兄弟在当前层的编号。可以先减掉这段偏移回到当前层开头，再跳过整层容量。

以深度 2 的 `id = 4` 为例，当前网格负责层内编号 4～7，收到 `nodes = tree + 9`。本层起点在 `tree + 5`。代入得

```cpp
// 对应第 511、514、547、293 行，以下只展示指针运算。
children     = (tree + 9) + (16 - (4 & ~3)); // tree + 21，深度 3 的层首
child_offset = 4 * 4;                        // 层内编号从 16 起
// &children[16] = tree + 37，子网格处理的四个节点是 tree[37]～tree[40]
// 子网格块 2 取得 tree[37 + 2]，即 tree[39]，其层内 id 是 16 + 2 = 18。
```

### 同一个点怎样走到下标 288

`Parameters(params, true)` 选择带两个实参的构造函数。第二个形参在实现里没有名字。每次调用都把深度加 1、层容量乘 4，并把 `point_selector` 在 0 和 1 之间切换。孩子只重排收到的子区间，各分支独立停止。

| 深度 | 本次中心 | 同一点相对中心的象限 | 块内线程 | 数据流 |
| ---: | --- | --- | ---: | --- |
| 0 | `(0.5, 0.5)` | 右上 | 70 | `A[582] → B[395]` |
| 1 | `(0.75, 0.75)` | 左上 | 85 | `B[395] → A[288]` |
| 2 | `(0.625, 0.875)` | 左下 | 32 | `A[288] → B[288]` |
| 3 | 已达叶子 | 区间 `[279,295)` | 9 | `B[288] → A[288]` |

- **深度 1**　[每个 Warp 分到](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L347) `max(32, ceil(236 / 4)) = 59` 个点。Warp 2 从 `256 + 2 × 59 = 374` 开始。第一轮 lane 21 读 `374 + 21 = 395`，线程号 `2 × 32 + 21 = 85`。点 `(0.607401, 0.853004)` 在这个小区域的左上。四个 Warp 分别有 11、14、16、13 个左上点。前两组占 25 个位置。本轮 lane 3、7、10、12、16、18、19 先命中，因而 [写入下标](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L499)是 `256 + 25 + 7 = 288`。
- **深度 2**　这个节点有 54 个点，每个 Warp 至少分配 32 个输入位置。Warp 0 处理 32 个，Warp 1 处理剩下的 22 个，另外两个 Warp 没有有效点。线程 32 是 Warp 1 的 lane 0，它读取 `256 + 32 = 288`，这次点在左下。四个子区间点数依次为 10、13、16、15。左下区从 `256 + 10 + 13 = 279` 开始，Warp 0 已占 9 个位置，lane 0 前无其他 lane，故[左下写入位置](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L523)恰好还是 `279 + 9 = 288`。
- **深度 3**　[第 326 行](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L326)判断 `295 - 279 = 16`，达到停止条件。选择器为 1，最新数据在 B。线程 9 取 `279 + 9 = 288`，同下标从 B 复制到 A。若叶子停在偶数深度则 A 已是最新，可以直接返回。输入 0 在深度 4 停止，最终位于 `A[435]`，可以在图里对照。

### CPU 收到什么

[主机端](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L763)取回 A 的两个坐标数组及节点数组。[内部节点校验](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L623)要求四个孩子的点数总和等于父节点点数。CPU 递归传入的是下一层层首，`idx` 使用本层编号。[叶子校验](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L648)检查点下标上界和坐标是否落在包围盒内。这里 `0.5 ≤ 0.607401 < 0.625`、`0.75 ≤ 0.853004 < 0.875`。结束后[回收节点和指针表](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L777)，Thrust 容器在退出函数时释放所管理的坐标存储。

**本次验证**　T400 上原例和临时跟踪版均输出 `Results: OK`。跟踪版记录 193 个节点，其中 48 个内部节点各启动一个子网格，145 个叶子。深度 3 停止的 502 个点需要复制，深度 4 停止的 522 个点已在 A。另用 CPU 按象限稳定分组，并与离线图、GPU 逐项比对 3594 次分区写入和 1024 个最终位置。这些逐点检查超出了原例自带的校验范围。

**深度边界**　[分配循环](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L739)只计入深度 0～7，共 21845 个槽位。按当前递归条件，如果深度 7 仍有节点多于 16 个点，还会创建深度 8 的孩子。完整预留到深度 8 需要 87381 个槽位。这是按源码计算的容量差异，本次输入最深只到 4，没有触发该边界。

## cubDeviceFind 返回哪个下标

[按条件查找](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.html#find) · [移动查询值观察上下界](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.html#bounds) · [自测](questions.md#查两次-2-为什么得到两个-1)

[main](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.cu#L291) 依次运行三项测试，`ok &= ...` 保证前一项返回 false 后仍会尝试下一项。三个 CUB 接口的函数返回值都是 `cudaError_t`，交给 `checkCudaErrors` 检查。下标由 GPU 写入设备端输出数组。所有下标从 0 开始。

| 函数 | 这个例子给定的条件 | GPU 输出 |
| --- | --- | --- |
| [FindIf](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.cu#L72) | 输入 0～15，找首个大于 9 的元素 | `{10}` |
| [LowerBound](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.cu#L126) | 在 `{0,2,4,6,8}` 中分别找 1、3、5、7 的下界 | `{1,2,3,4}` |
| [LowerBound 和 UpperBound](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.cu#L191) | 在 `{0,2,2,4,6,8}` 中独立查询两次 2 | 下界 `{1,1}`，上界 `{3,3}` |

### 一次查询字节数，一次真正搜索

[第 66～82 行](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.cu#L66)的 `is_greater_than_t predicate{9}` 把阈值放进一个函数对象。`predicate(10)` 调用它的 `operator()`，得到 `10 > 9`。`__host__ __device__` 让这段判断能在 CPU 和 GPU 编译。原例 CPU 参考值另外使用 `std::find_if` 和等价的 lambda。

1. [第 89 行](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.cu#L89)只把临时存储指针设为 `nullptr`。`temp_bytes` 是主机端 `size_t`，CUB 通过引用写出需要的字节数。输入、输出迭代器照传。临时实验把 `d_out[0]` 预填为 −77，查询后仍为 −77。
2. [第 93～103 行](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.cu#L93)使用 `device_vector<char>` 管理设备上的临时空间。`sizeof(char) = 1`，所以元素个数等于字节数。`raw_pointer_cast(temp.data())` 取得原始设备指针，数据留在显存。再次调用提交搜索，省略流参数时使用默认流。临时空间由调用者持有，要保留到 GPU 用完。
3. [第 106～118 行](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.cu#L106)主机线程等待当前设备先前提交的工作完成，读取 `d_out[0]`。临时跟踪版中块 0 的线程 9 判断 9 得假、线程 10 判断 10 得真。线程分工取决于库实现，接口保证的是满足条件的最小输入下标。主机减去起始迭代器，得到相同的下标。各局部向量在函数退出时释放自己管理的存储。

**实测字节数**　CCCL 3.3.3 本例的 `FindIf` 查询到 511 字节。[分配请求](https://github.com/NVIDIA/cccl/blob/v3.3.3/cub/cub/device/dispatch/dispatch_find.cuh#L145-L159)计入一个位置变量，[对齐计算](https://github.com/NVIDIA/cccl/blob/v3.3.3/cub/cub/util_temporary_storage.cuh#L55-L71)把大小向上取整到 256，再预留最多 255 字节供首地址对齐。两种边界查询各得到 1 字节，这版 [ForEachN](https://github.com/NVIDIA/cccl/blob/v3.3.3/cub/cub/device/device_for.cuh#L264-L279) 用这个值维持两次调用的约定。实际开发按查询值分配。相同配置反复执行，可以在循环外准备空间，确保同一时刻没有其他任务占用它。

**乱序对照**　临时程序用 5 个图像分块的亮度值 `{48,212,75,240,50}`。第一个大于 200 的值是 212，输出下标 1。改查大于 250 的值时输出 5。按 [DeviceFind 接口约定](https://github.com/NVIDIA/cccl/blob/v3.3.3/cub/cub/device/device_find.cuh#L29-L34)，无匹配时写入输入长度，取值前要检查 `index < num_items`。

### 两个边界怎样圈出重复值

[第 131～161 行](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.cu#L131)用 `d_range` 存有序数据，用 `d_values` 存待查的值。每个查询都有独立的结果，所以分配 `d_values.size()` 个输出位置。这里的 `cuda::std::less{}` 对应升序。比如 `d_values[2] = 5`，在偶数表中第一个大于等于 5 的值是 6，故 `d_out[2] = 3`。该版本的[边界查找实现](https://github.com/NVIDIA/cccl/blob/v3.3.3/cub/cub/device/device_find.cuh#L185-L209)把查询值和输出位置配对，并行处理多项查询，每一项在同一张表中二分查找。

[第 200～203 行](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.cu#L200)换成带重复值的有序表。下界 LB 找第一个 `≥ x` 的下标，上界 UB 找第一个 `> x` 的下标。相等元素位于 `[LB,UB)`，数量为 `UB - LB`。

```text
下标     0  1  2  3  4  5   6
值       0  2  2  4  6  8  end
查 2        ↑     ↑
           LB    UB
```

| 查找值 | LB | UB | 解释 |
| ---: | ---: | ---: | --- |
| 2 | 1 | 3 | 下标 1、2 等于 2，下标 3 已指向 4 |
| 3 | 3 | 3 | 3 不存在，可以插在原下标 3 的 4 前面 |
| 8 | 5 | 6 | 8 位于最后一格，上界为数组长度 |
| 9 | 6 | 6 | 两个边界都在末尾，没有可读元素 |

在工程里，如果按时间戳升序保存相机帧，查找时间段 `[t0,t1)` 可以各求一次下界，取 `[LB(t0),LB(t1))`。要包含恰好等于 `t1` 的所有帧，右端换成 `UB(t1)`。

### 与 cuBLAS 和 cuDNN 怎样配合

以视觉推理为例，可以用 [cuDNN](https://docs.nvidia.com/cudnn/overview) 做卷积，用 [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html) 做全连接层的矩阵乘法，再用 [CUB](https://github.com/NVIDIA/cccl) 在设备上处理候选框。查首个超过阈值的结果可用 `FindIf`，要保留全部命中项可用 `DeviceSelect::If`。各库的功能有重叠，例如 cuDNN 也支持矩阵乘法。衔接时确认数据类型和布局一致，按流的顺序或用事件保证前一步已经写完，临时空间保留到最后一次使用结束。

**复现**　T400、CUDA 13.2.51、CCCL 3.3.3。系统工具包所带 CUB 3.2 缺少此头文件，本次在忽略的 `build/deps` 下保留了 [CMake 指定的版本](../cpp/4_CUDA_Libraries/cubDeviceFind/CMakeLists.txt#L25)。在当前工作区直接运行 `./build/cubDeviceFind/cubDeviceFind`，三组均为 `OK`，结尾为 `Done`。其他机器从仓库根目录构建时，可让 CMake 拉取固定版本，或在配置时指定 `-DCCCL_SOURCE_DIR` 指向本地 CCCL 源码。显卡架构 75 对应这里的 T400。

```bash
cmake -S cpp/4_CUDA_Libraries/cubDeviceFind -B build/cubDeviceFind -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/cubDeviceFind --parallel 2
./build/cubDeviceFind/cubDeviceFind
```

## cubDeviceSegmentedScan 从哪里重新开始

[移动两条分界](../cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/cubDeviceSegmentedScan.html#offsets) · [排他和](../cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/cubDeviceSegmentedScan.html#sum) · [包含式最大值](../cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/cubDeviceSegmentedScan.html#max) · [自测](questions.md#下标-6-还能看到前面的-9-吗)

[main](../cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/cubDeviceSegmentedScan.cu#L209) 调用两个测试。普通 Scan 从整条输入的开头算前缀，分段 Scan 从当前段开头算，输出仍然和输入逐项对应。每段内部可以并行合并前缀，运算要满足结合律。想复习 Warp 内部的实现可回看[线程 37](#线程-37-怎样用-shuffle-得到前缀和)。

[第 102～114 行](../cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/cubDeviceSegmentedScan.cu#L102)把四个元素下标 `{0,3,5,8}` 存在同一份设备向量里。`d_offsets.begin() + 1` 将迭代器向后移一个 `size_t` 元素，数据本身没有改动。段数是 4 − 1 = 3，每段取一对相邻边界。末尾的 8 可以当右边界，不能读取 `d_in[8]`。

| 段号 s | `begin_offsets[s]` | `end_offsets[s]` | 有效下标 | 排他求和 | 包含式最大值 |
| ---: | ---: | ---: | --- | --- | --- |
| 0 | 0 | 3 | 0、1、2 | 1、2、3 → 0、1、3 | 3、1、4 → 3、3、4 |
| 1 | 3 | 5 | 3、4 | 4、5 → 0、4 | 5、2 → 5、5 |
| 2 | 5 | 8 | 5、6、7 | 6、7、8 → 0、6、13 | 9、7、8 → 9、9、9 |

**排他求和**　[GPU 调用](../cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/cubDeviceSegmentedScan.cu#L118)使用加法和初值 0。[CPU 参考](../cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/cubDeviceSegmentedScan.cu#L70)在段首重置 running，每次先写再加。下标 7 只计入 6 和 7，故输出 13。假设三帧图像分别有 3、2、3 个分块，输入是各分块产生的候选框数量，输出就是各分块在本帧缓冲区里的起始偏移。第三帧最后一块从 13 写 8 个框，占用 `[13,21)`。多帧共用一块大缓冲区时还需加上本帧的起点。

**包含式最大值**　[第 159～185 行](../cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/cubDeviceSegmentedScan.cu#L159)换了一组输入。`max_op` 指定两个值如何合并，`Inclusive` 指定把当前位置算进去。[CPU 参考](../cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/cubDeviceSegmentedScan.cu#L88)先更新最大值再写出，初始值取 int 最小值，负数输入也能正确处理。GPU 这一重载从本段首值开始，无需传入初值。

**跟踪块 2**　CCCL 3.3.3 的[核函数](https://github.com/NVIDIA/cccl/blob/v3.3.3/cub/cub/device/dispatch/kernels/kernel_segmented_scan.cuh#L59-L73)用 `blockIdx.x` 选段，再由 [consume_range](https://github.com/NVIDIA/cccl/blob/v3.3.3/cub/cub/agent/agent_segmented_scan.cuh#L199-L233) 分批加载、扫描、写回。T400 的临时跟踪版中，两次运算各启动 3 块，每块 128 个线程。加载完成后块 2 的线程 0 持有的三个有效值分别由 `{6,7,8}` 变成 `{0,6,13}`、由 `{9,7,8}` 变成 `{9,9,9}`。块协作把结果写到 `d_out[5..7]`。加载、写回涉及块内重排，线程局部数组和全局访存分工要分开看。该布局取决于版本和设备。

**边界对照**　最大值输入的后两段首项 5、9 恰好都超过前面的所有值。整段运行也输出 `{3,3,4,5,5,9,9,9}`。只把偏移表改成 `{0,3,6,8}`，9 就归到上一段，末段 `{7,8}` 输出 `{7,8}`。同一改动下排他和变为 `{0,1,3,0,4,9,0,7}`。两种算法各按[上一课的方式](#一次查询字节数一次真正搜索)查询并分配临时空间，这次各查到 1 字节，块内仍有独立的共享内存。

**运行记录**　从仓库根目录执行 `./build/cubDeviceSegmentedScan/cubDeviceSegmentedScan`。T400、CUDA 13.2.51、CCCL 3.3.3 的原例两项均为 `OK`，结尾 `Done`。临时版本另跑了三个非空连续段的全部 21 种切法及整段对照，44 个结果向量与 CPU 参考和离线图一致。

## cubDeviceTransform 同一位置的输入和输出

[按列看输入](../cpp/4_CUDA_Libraries/cubDeviceTransform/cubDeviceTransform.html#single) · [试着交换输出](../cpp/4_CUDA_Libraries/cubDeviceTransform/cubDeviceTransform.html#multi) · [自测](questions.md#下标-2-的-18-会写到哪里)

[main](../cpp/4_CUDA_Libraries/cubDeviceTransform/cubDeviceTransform.cu#L168) 用两组独立数据演示逐元素变换。上一课的 [Scan](#cubdevicesegmentedscan-从哪里重新开始) 要考虑本段前面的元素，这里只看下标 i 这一列。N 和 M 表示每列有几路输入和输出，`a.size()` 才是列数。调用方要保证每一路都能处理这么多项。

**三路输入**　[第 59～79 行](../cpp/4_CUDA_Libraries/cubDeviceTransform/cubDeviceTransform.cu#L59)把 `a.begin()`、`b.begin()`、`counting` 放在一个元组里。CUB 从各路取同一位置的值，依次传给 `op(x, y, z)`。`counting_iterator<int>{100}` 的[下标运算](https://github.com/NVIDIA/cccl/blob/v3.3.3/libcudacxx/include/cuda/__iterator/counting_iterator.h#L220-L236)直接返回起点加偏移。即使先算下标 2 也能得到 102，无需等别的线程递增计数器，也省去了第三个输入数组。

| i | x 来自 a | y 来自 b | z = 100 + i | (x + y) × z 的 float 实测值 | result[i] |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 5.2f | 100 | 520 | 520 |
| 1 | -2 | 3.1f | 101 | 111.0999908447 | 111 |
| 2 | 5 | -1.1f | 102 | 397.8000183105 | 397 |
| 3 | 3 | 3.0f | 103 | 618 | 618 |

算术按 float 精度进行，表中显示到小数点后十位。[第 70 行](../cpp/4_CUDA_Libraries/cubDeviceTransform/cubDeviceTransform.cu#L70)最后把可表示范围内的结果向零截断。临时把 `b[1]` 改为 0.5f，算出 `(-2 + 0.5) × 101 = -151.5`，GPU 写回 -151。只改一列，其他三个结果保持不变。

**两路输出**　[第 112～130 行](../cpp/4_CUDA_Libraries/cubDeviceTransform/cubDeviceTransform.cu#L112)换了一组数组。固定 i = 2，输入迭代器元组按顺序给出 `a[2] = 10` 和 `b[2] = 8`。op 返回的是一对值 `{18, 2}`。输出迭代器元组指定这两个值的去处。CCCL 3.3.3 的 [TransformInternal](https://github.com/NVIDIA/cccl/blob/v3.3.3/cub/cub/device/device_transform.cuh#L119-L134) 用 `make_zip_iterator` 把两个写入位置组合起来，仍然写到两个独立的设备向量里。

| 输出迭代器顺序 | sum | diff |
| --- | --- | --- |
| 原例 `{sum.begin(), diff.begin()}` | 5, 7, **18**, 8, 12 | -3, 3, **2**, 6, -6 |
| 只交换输出 `{diff.begin(), sum.begin()}` | -3, 3, **2**, 6, -6 | 5, 7, **18**, 8, 12 |

**从调用到线程**　这两个重载直接传输入、输出、元素个数和 op，省略流时使用默认流。调用方无需像前两例那样查询临时空间。`Transform` 返回 CUDA 状态，计算值写到预先分配的输出里。可以在 [CUB 内核的一种实现](https://github.com/NVIDIA/cccl/blob/v3.3.3/cub/cub/device/dispatch/kernels/kernel_transform.cuh#L117-L155)中看到块偏移、有效范围检查和 `out[idx] = f(...)`。临时跟踪版观察到两次调用的块 0 都有 256 个线程，线程 2 分别收到上面两组数据。实际每线程能处理几个元素取决于实现和数据量，使用时按下标推导就够了。

**校验与用途**　[第一组校验](../cpp/4_CUDA_Libraries/cubDeviceTransform/cubDeviceTransform.cu#L79)和[第二组校验](../cpp/4_CUDA_Libraries/cubDeviceTransform/cubDeviceTransform.cu#L130)都由 CPU 等待当前设备此前提交的工作完成，再拷到 host_vector，按原公式逐项比较。两个函数中的 device_vector 在各自离开作用域时释放所管理的设备内存。图像处理中，若要同时得到每个像素的校正亮度和原始饱和标记，一次读取就能计算这两项。能否提速要按真实图像尺寸实测。

**运行记录**　仓库根目录执行 `./build/cubDeviceTransform/cubDeviceTransform`。T400、CUDA 13.2.51、CCCL 3.3.3 上两项均为 OK，结尾 Done。线程跟踪和两组对照只在临时副本运行，交互图核对了原例、负值取整及交换输出的结果。

## libcuxxMdspan 从一维显存到二维视图

[原地缩放](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.html#scale) · [跟踪共享内存转置](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.html#transpose) · [只交换步长](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.html#view) · [裁剪区域](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.html#roi) · [自测](questions.md#两次读到-57-地址也相同吗)

[main](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L188) 中始终只有两块用 cudaMalloc 分配的矩阵存储。`d_in` 和 `d_out` 各有 64 个 float，占 256 字节。`DLTensor` 记录数据所在的设备、地址、类型和布局。`mdspan` 是借用这块存储的多维视图，可以用行列下标访问元素。创建视图只需要处理指针和布局等信息。本例确实发生了[输入拷贝](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L209)、[按行缩放](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L228)、[转置写回](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L262)和两次结果拷回，分别看清每一步碰了哪些数据。

**描述一个像素的位置**　[make_row_major_dltensor](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L166) 把已有的设备指针放在 `tensor.data`。设备为 `kDLCUDA` 和本机选中的卡号，`ndim = 2`，`dtype = {kDLFloat, 32, 1}` 表示每个元素是一个 FP32 标量。这里的 lanes 描述元素类型。图中坐标从 0 开始，矩阵按 `[行][列]`，线程按 `(x,y)` 排列。

| 字段 | 本例值 | 解释 |
| --- | --- | --- |
| shape | {8, 8} | 行数和列数，各方向的合法坐标都是 0～7 |
| strides | {8, 1} | 行号加 1 跨 8 个 float，列号加 1 跨 1 个 float |
| byte_offset | 0 | 从 data 到逻辑起点的字节偏移 |

[步长以元素计](https://github.com/dmlc/dlpack/blob/v1.3/include/dlpack/dlpack.h#L254-L277)，`byte_offset` 以字节计。以 FP32 为例，字节偏移为 `byte_offset + (r × strides[0] + c × strides[1]) × 4`。所以 `[2][3]` 的元素下标是 19，离起点 76 字节。可对照[纹理的行跨度](#行跨度和纹理回绕)。本例只有一个块，块内线程的线性编号也恰巧等于矩阵下标。图像有行填充或分成多个块后，两套编号要分别计算。

**谁保管元数据**　[DLTensorStorage](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L136) 在主机端拥有 shape、strides 两个小数组，`tensor.shape` 和 `tensor.strides` 都是指向它们的指针。[复制时](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L152)先复制字段和数组，再让指针指向新对象自己的成员，避免按值返回后指向失效的局部对象。设备指针仍指向同一份矩阵。[to_device_mdspan<float, 2>](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L218) 在主机端根据张量描述建立二维 float 视图。CCCL 3.3.3 会检查设备类型、维数和数据类型等，再[计算起点，保存形状和步长](https://github.com/NVIDIA/cccl/blob/v3.3.3/libcudacxx/include/cuda/__mdspan/dlpack_to_mdspan.h#L156-L206)。

**跟踪 19 → 57**　[初始化](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L203)让初值等于元素下标。`block(8,8)` 和 `grid(1,1)` 共启动 64 个线程。[缩放核函数](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L83)里线程 (3,2) 算出 r = 2、c = 3，`tensor(2,3) *= 3`，把 19 改成 57。`tensor.extent(0)` 给行数，`extent(1)` 给列数。[第 255～256 行](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L255)用原指针重新创建稠密行优先的只读输入和可写输出视图。只读视图也能看见 57。这里省略步长是因为原矩阵恰好紧密排列。带行填充的缓冲区需要保留真实步长。

**跟踪 57 → d_out[26]**　[第二个核函数](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L101)使用 `__shared__ float smem_storage[64]` 分配每块 256 字节的共享内存，再用 `shared_memory_mdspan` 把它解释成 8 × 8。这里每个线程先按自己的行、列写入，等整个块到齐后，再交换行、列读取。

| 块内线程号 | (x,y) | [同步前写](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L116) | [同步后读](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L131) | 输出 |
| ---: | --- | --- | --- | --- |
| 19 | (3,2) | smem(2,3) ← 57 | smem(3,2) → 104 | d_out[19] = 104 |
| 26 | (2,3) | smem(3,2) ← 104 | smem(2,3) → 57 | d_out[26] = 57 |

线程 19 和 26 都在 warp 0。图中再选 `[2][5]`，线程 21（warp 0）把 63 放到 `smem(2,5)`，线程 42（warp 1，lane 10）读出并写入 `d_out[42]`。这说明为什么[第 121 行](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L121)要让整块线程同步。这里没有循环覆盖同一块共享内存。多块情况下，[第 125～126 行](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L125)调换块在输出中的行列位置，`smem(tc,tr)` 负责块内的转置。当前只有块 (0,0)，前一层交换看不出变化。

**两种转置和裁剪**　后两行是临时 GPU 对照实验。使用方如果支持自定义步长，可以直接读取同一缓冲区的其他视图。需要连续的行优先结果时，原例的转置写回让后续读取更直接。

| 方式 | 形状和步长 | 读取坐标 | 值 57 的存储位置 |
| --- | --- | --- | --- |
| [转置写回](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.html#transpose) | {8,8}，{8,1} | [3][2] | d_out[3 × 8 + 2] = d_out[26] |
| [仅交换步长](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.html#view) | {8,8}，{1,8} | [3][2] | d_in[3 × 1 + 2 × 8] = d_in[19] |
| [从原图的第 1 行第 1 列裁剪](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.html#roi) | {4,4}，{8,1} | [1][2] | 起点偏移 36 字节，d_in[9 + 1 × 8 + 2] = d_in[19] |

**导出与释放**　[第 288 行](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L288)导出的是 `out_md`，它与核函数用的 `out_md_rw` 指向相同的 `d_out`。对照固定版本的实现，文件开头两处说明需要留意。[默认布局](https://github.com/NVIDIA/cccl/blob/v3.3.3/libcudacxx/include/cuda/__mdspan/dlpack_to_mdspan.h#L234-L246) 是 `layout_stride`，第 78 行写的 `layout_stride_relaxed` 与该版本不符。[导出函数](https://github.com/NVIDIA/cccl/blob/v3.3.3/libcudacxx/include/cuda/__mdspan/mdspan_to_dlpack.h#L218-L231)返回保存元数据的包装对象，[get() 按值返回 DLTensor](https://github.com/NVIDIA/cccl/blob/v3.3.3/libcudacxx/include/cuda/__mdspan/mdspan_to_dlpack.h#L153-L169)，第 32 行提到的 `DLManagedTensor` 没有出现在这条调用路径中。使用 shape、strides 的指针期间应保留 dl_wrapper。示例只打印元数据，没有把矩阵移交给其他框架，最后由 [main 释放两块显存](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.cu#L308)。

**运行记录**　从仓库根目录执行 `./build/libcuxxMdspan/libcuxxMdspan`。T400、CUDA 13.2.51、CCCL 3.3.3、DLPack 1.3 上原例两个核函数均为 OK，输出 shape [8,8]、strides [8,1]，结尾 Done。临时副本另核对了视图的指针、布局和导出类型，以及 64 个位置的缩放、共享内存写读、转置视图和 16 个区域元素。

## libcuxxRandom 线程的种子和写入下标

[切换线程与轮次](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.html#thread) · [四种分布的实测直方图](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.html#hist) · [自测](questions.md#线程-2-的第二轮会写到哪里) · [回顾蒙特卡洛估计圆周率](#为什么随机撒点能估算圆周率)

[main](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.cu#L151) 默认启动 64 个块，每块 256 个线程。每个线程[循环 256 轮](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.cu#L95)，每轮给四个数组各写一个值。每种分布有 64 × 256 × 256 = 4,194,304 个样本。两个 float 数组、两个 int 数组，每个占 16 MiB，共 64 MiB 设备输出，主机端另外接收一份。[核函数执行后](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.cu#L189)，主机等待 GPU 完成，再将四路结果拷回做统计，最后[释放显存](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.cu#L212)。

**引擎和分布**　[线程局部的引擎](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.cu#L74)产生伪随机整数序列，分布对象按需要从引擎取数并生成目标样本。线程 2 的 PCG64 种子是 `0xC0FFEE00 + 2 = 0xC0FFEE02`，Philox 的种子是 `0xC0FFEE00 + 17 + 2 = 0xC0FFEE13`。17 是示例选择的偏移。两个引擎和四个分布对象都在循环前构造，每个线程保留自己的状态。均匀、正态、泊松依次使用该线程的同一个 PCG64，改变调用顺序可能改变后续取到的数。伯努利使用另一个 Philox。对照实验中，给所有线程完全相同的一对种子并保持相同调用顺序，首块的 256 个线程逐轮产生了相同的四元组。给种子加 tid 可以避免这种直接重复，但不同种子本身不能证明序列独立。

| [分布](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.cu#L83) | 这次抽什么 | 用途示例 |
| --- | --- | --- |
| 均匀 | [0,1) 内的实数，等宽区间等概率 | 像素内抖动采样 |
| 正态 | 均值 0，标准差 1，允许负数 | 模拟近似高斯的读出噪声 |
| 泊松 | 一段时间内的非负整数计数，平均 4 次 | 简化的光子到达模型 |
| 伯努利 | 单次返回真或假，真概率为 0.25，这里写 1 或 0 | 生成随机掩码 |

**跟踪全局线程 2**　把每个数组画成 256 行、16,384 列，行号是轮次 i，列号是线程号 tid。`idx = i × total_threads + tid`。同一轮同一数组中，相邻线程写连续的元素，便于合并访存。每个 (i, tid) 只写属于自己的位置，线程之间没有读写依赖。下表是 T400 临时副本读取的原核函数输出，浮点数显示六位小数。

| i | 默认 idx | 1 块时 idx | 均匀 | 正态 | 泊松 | 伯努利 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2 | 2 | 0.171602 | -1.180200 | 4 | 0 |
| 1 | 16386 | 258 | 0.491071 | 0.463207 | 2 | 0 |
| 2 | 32770 | 514 | 0.977223 | -0.126701 | 6 | 0 |
| 255 | 4177922 | 65282 | 0.892234 | 0.331834 | 4 | 0 |

**一次抽样可以调用几次引擎**　CCCL 3.3.3 的[正态分布](https://github.com/NVIDIA/cccl/blob/v3.3.3/libcudacxx/include/cuda/std/__random/normal_distribution.h#L108-L134)生成一对正态样本，当前返回一个，缓存另一个。线程 2 在前四轮仅为正态采样调用 PCG64 的次数依次是 2、0、6、0。第 2 轮有重试。第 1 轮的正态值直接来自缓存，这一轮的均匀和泊松仍然分别调用 PCG64 一次和三次。缓存属于当前线程的分布对象。调用次数来自这个版本的实测，不能推广到所有实现。

**怎么看结果**　[summarize](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.cu#L117) 在 CPU 上求均值，第二遍按 n − 1 计算样本方差。[summarize_bernoulli](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.cu#L142) 直接用 1 的数量除以 n。输出中的 exp 指[预设理论值](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.cu#L203)。默认配置下均匀分布的均值和方差为 0.5001、0.0834，正态为 0.0000、0.9999，泊松为 4.0004、4.0025。伯努利的 1 有 1,050,657 个，占约 25.05%。原程序打印四位小数，没有为统计偏差设置通过阈值。

**运行记录**　在仓库根目录执行 `./build/libcuxxRandom/libcuxxRandom`，再加 `--blocks 1` 对照。T400、CUDA 13.2.51、CCCL 3.3.3。默认配置重复运行得到相同的打印结果。临时副本在两种启动配置下分别核对首块每种分布的 65,536 个样本，给引擎加调用计数前后的输出逐项相同。图中给出前 8 个线程的 5 个轮次和全部样本的分布。

## 共轭梯度的第一轮

[切换两组数据](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.html#csr) · [逐步检查显存](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.html#iteration) · [源码](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L136) · [自测](questions.md#为什么步长必须看全部行)

把右端向量记为 `b`。求解 `Ax = b` 时，当前猜测 `x` 给出的结果是 `Ax`，残差 `r = b − Ax` 记录每行还差多少。选定方向 `p` 后，若让 `x` 沿这个方向走一步 `a`，左边就会改变 `a × Ap`。因此同一轮可以用 `Ap` 更新残差，无需再把新解代入矩阵乘一次。首轮取 `p = r`。

**先定位一行**　[原例](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L175)有 1,048,576 行和同样多的列。首尾各存 2 项，中间各存 3 项，共 3,145,726 个系数。完整 FP32 矩阵需 4 TiB。CSR 的两组 32 位整数和一组 FP32 系数共 29,360,116 字节，约 28 MiB，不含向量和临时区。[生成函数](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L62)把上一行的右邻系数复制成下一行的左邻系数，令矩阵对称。对角是 10 到 11，其他两项的和最多 2，因此这个实对称矩阵正定。

取一个能手算的四行对照，固定对角为 10，相邻系数为 1。下标从 0 开始。

```text
 A                      I   = [0, 2, 5, 8, 10]
 10  1  0  0            J   = [ 0,1,  0, 1,2,  1, 2,3,  2, 3]
  1 10  1  0            val = [10,1,  1,10,1,  1,10,1,  1,10]
  0  1 10  1
  0  0  1 10
```

第 2 行占用 `[I[2], I[3]) = [5, 8)`。从 `J[5..7]` 取到 1、2、3，再读向量相应位置。该行乘任意向量 `v` 得 `v[1] + 10v[2] + v[3]`。末尾 [CPU 逐项验证](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L528)也用这两个间接下标。[矩阵与向量描述符](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L231)保存格式和现有设备指针，首次调用前才把矩阵[拷入显存](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L280)。销毁描述符与释放数据是独立操作。

**跟到线程 2**　[调用处](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L285)给 [initVectors](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L104) 的 `rhs` 形参传入 `d_r`。T400 这次采用 6 块，每块 1024 线程，块 0 的线程 2 依次处理 2、6146、12290 等位置，把 `d_r[i]` 写为 1，`d_x[i]` 写为 0。下表再跟踪向量的下标 2。库内部的线程分配由实现决定。

| 同一条 stream1 上的工作 | 4 行对照的数学值 | 原例的 T400 跟踪值 |
| --- | --- | --- |
| [SpMV 使用 vecx](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L295) | 初始 x 全零，`d_Ax[2] = 0` | 0 |
| [SAXPY 减去 Ax](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L308)和[残差点积](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L314) | `r[2] = 1`，`r·r = 4` | 1，1,048,576 |
| [复制 p 并换成 vecp](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L319) | `p = r`，新的 `d_Ax` 存 `q = Ap = [11,12,12,11]` | `q[2] ≈ 0.798440 + 10.911648 + 0.197551 ≈ 11.90764` |
| [点积](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L335)和[单线程除法](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L338) | `p·q = 46`，步长 `a = 4/46 = 2/23` | 12,058,323，约 0.08695869 |
| [更新解](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L341) | `x[2] = 0 + a × 1 = 2/23` | 约 0.08695869 |
| [步长取负](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L344)再[更新残差](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L348) | `r[2] = 1 − a × 12 = −1/23` | 约 −0.03547275 |
| [保留旧平方和](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L351)再求新值 | `d_r0 = 4`，`d_r1 = 4/529` | 1,048,576 和约 1980.144775 |
| [回传 4 字节并等待](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L357) | `sqrt(r·r) = 2/23` | 44.49882 |

**步长怎么来的**　对称正定时，沿 `x + a p` 最小化二次函数 `½ xᵀAx − bᵀx`，导数为 `−p·r + a(p·Ap)`。第一轮 `p = r`，令导数为零得到 `a = (r·r)/(p·Ap)`。小矩阵的新残差为 `[1,−1,−1,1]/23`，与本轮方向 `[1,1,1,1]` 正交。内侧两行算高一点，外侧两行算低一点。

**标量在哪里**　[SpMV](https://docs.nvidia.com/cuda/archive/12.1.1/cusparse/index.html#cusparsespmv) 计算 `Y = αAX + βY`，本例传入主机常数 1 和 0。两个库各有句柄，[设置 cuBLAS 指针模式](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L312)只影响该句柄的[标量指针](https://docs.nvidia.com/cuda/archive/12.1.1/cublas/index.html#scalar-parameters)。`d_r1`、`d_dot`、`d_a` 和 `d_na` 都是设备上的单个 float。[SAXPY](https://docs.nvidia.com/cuda/archive/12.1.1/cublas/index.html#cublas-t-axpy) 做 `Y ← aX + Y`，传入的两个步长 1 代表相邻元素连续。库调用返回状态码，数值写到参数指定的地址。

**实测范围**　使用 CUDA 12.1.1、cuBLAS 和 cuSPARSE 编译原例，T400 上默认图路径运行 8 轮，最后打印的残差范数约为 `1.600115 × 10⁻⁶`。临时跟踪版读取原规模首轮中间值及 CPU 复算的最大绝对误差 `2.980232 × 10⁻⁷`。原例按六位小数显示为 0.000000。另用临时副本把 `N` 设为 4、对角设为 10、相邻值设为 1，GPU 首轮打印 `8.695652 × 10⁻²`，与手算一致到显示精度。原程序没有切换到小矩阵的命令行参数。

## 图里哪些值会随回放变化

[逐轮回放](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.html#replay) · [实测图节点](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.html#nodes) · [首轮推导](#共轭梯度的第一轮) · [自测](questions.md#录制后改系数会怎样)

**从方向更新看第二轮**　取[首轮](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L319)的四行例子，下标从 0 开始。令 ρ 表示残差点积 `r·r`。首轮直接用 `p = r`，第一次更新后才同时有前后两份 ρ。首轮结束时，`d_r0[0] = 4`、`d_r1[0] = 4/529`，残差为 `[1,−1,−1,1]/23`，原方向仍为四个 1。

| 顺序 | 对应语句 | 精确算术下的结果 |
| --- | --- | --- |
| 1 | [一个线程做除法](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L383) | 块 0 的线程 0 读 `d_r1[0]` 和 `d_r0[0]`，写 `d_b[0] = 1/529`。这是方向系数。 |
| 2 | [Sscal 缩放](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L388) | `p ← d_b × p`，所以下标 2 从 1 变成 1/529。 |
| 3 | [Saxpy 加残差](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L395) | `p ← 1 × r + p`。下标 2 变成 `−1/23 + 1/529 = −22/529`。新方向为 `[24,−22,−22,24]/529`。 |
| 4 | [SpMV 计算 q = Ap](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L404) | 按 CSR 第 2 行，`q[2] = p[1] + 10p[2] + p[3] = −218/529`。 |
| 5 | [点积](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L419)和[除法](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L422) | `p·q = 20056/529²`，步长 `a = (4/529)/(p·q) = 23/218`。 |
| 6 | [更新解](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L425)和[更新残差](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L431) | `x[2] = 2/23 + a × (−22/529) = 9/109`。`r[2] = −1/23 − a × (−218/529) = 0`。 |

四行精确解为 `[10,9,9,10]/109`。把第 2 行代回去就是 `(9 + 90 + 10)/109 = 1`。实测 FP32 的 `x[2] ≈ 0.08256881`，整条残差的二范数约为 `1.14 × 10⁻⁸`。方向中加上旧方向的分量有数学意义，这里 `p旧 · (A × p新) = (218 − 218 − 218 + 218)/529 = 0`，新旧方向关于 A 共轭。

**为什么同一条流里来回换模式**　[cuBLAS 的图捕获规则](https://docs.nvidia.com/cuda/archive/12.1.1/cublas/index.html#cuda-graphs-support)区分了主机系数和设备系数。模式只控制句柄怎样解释标量指针，向量 `d_p` 和 `d_r` 始终在显存里。

| 设置 | 关联参数 | 这次调用的行为 |
| --- | --- | --- |
| [cuBLAS DEVICE](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L386) | `d_b` | Sscal 每次执行都读前一节点刚写的方向系数。 |
| [cuBLAS HOST](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L391) | `&alpha` | 捕获 SAXPY 时记录主机系数 1。对照实验在实例化后把主机变量改为 17，原规模解与基线逐字节相同。 |
| [cuBLAS DEVICE](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L398) | `d_dot`、`d_a`、`d_na`、`d_r1` | 点积直接写设备标量，后面的除法和向量操作可以接着读。点积若直接输出到主机标量会要求同步，影响捕获。 |
| [cuSPARSE HOST](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L401) | `&alpha`、`&beta` | 独立句柄，两个常数为 1、0。不要把它们和 `d_a`、`d_b` 混用。 |

**谁录制，谁执行，谁等待**　两个句柄都向 `stream1` 提交工作。[开始捕获](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L378)后主机继续调用各个 API，GPU 工作及依赖被加入图。[结束捕获](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L446)得到 `initGraph`，再[实例化](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L449)得到 `graphExec`。跟踪版在这两步后读取的 `p[2]` 都还是 1。`cudaStreamCaptureModeGlobal` 涉及捕获期间对其他主机线程部分操作的限制，其他流不会自动加入这张图。[CUDA 流捕获](https://docs.nvidia.com/cuda/archive/12.1.1/cuda-c-programming-guide/index.html#creating-a-graph-using-stream-capture)

[循环在 CPU 上](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L458)。每次 `cudaGraphLaunch(graphExec, streamForGraph)` 提交一轮。图的末尾把 `d_r1` 的 4 字节写到 `&r1`。调用线程[等待 streamForGraph](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L464)完成这次回传，才能打印并判断下一轮。记录路径和提交路径可以用同一条流，本例选择两条。输入输出的地址和宿主变量的生命周期必须覆盖相关执行。把某个主机指针变量重新赋值不会自动替换图中已经记录的地址。

**原规模 T400 记录**　按轮次回读标量和少数向量分量，以下是 CUDA 12.1.1 上一次实测的近似值。`d_b` 取上轮结束时的 `d_r1 / d_r0`，两列平方和记录本轮完成后的状态。

| 完成阶段 | 本轮 d_b | p[2] | d_r0 | d_r1 与主机 r1 | 打印的二范数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首轮，捕获后及实例化后相同 | 未使用 | 1 | 1048576 | 1980.144775 | 44.49882 |
| 第一次回放，第 2 轮 | 0.001888413 | −0.03358434 | 1980.144775 | 10.531438 | 3.245218 |
| 第二次回放，第 3 轮 | 0.005318519 | 0.000817710 | 10.531438 | 0.07237284 | 0.2690220 |
| 第七次回放，第 8 轮 | 0.008413063 | −6.86363 × 10⁻⁹ | 2.86753 × 10⁻¹⁰ | 2.56037 × 10⁻¹² | 1.600115 × 10⁻⁶ |

**一次 API 调用有多少节点**　临时副本在捕获期间用 `cudaStreamGetCaptureInfo_v2` 和 `cudaGraphGetNodes` 对照每条语句前后的节点集合。捕获结束后从根节点沿依赖检查，此次共 21 个节点、20 条边。包括 13 个核函数节点、2 次清零、2 次复制、2 对分配与释放。切换指针模式新增 0 个节点，一次 SpMV 有两个核函数节点，一次点积对应分配、两个核函数、释放。具体结构可能随库版本、算法和输入变化。图减少了每轮 CPU 的重复提交，仍有多个 GPU 操作。这里没有比较两条路径的耗时。

**对照、验证与回收**　[普通路径](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L467)由主机每轮向 `stream1` 提交操作，在[这条流上等待](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L504)。它省略了图路径中两次点积前的显式清零。临时副本分别以 `-DWITH_GRAPH=1`、`-DWITH_GRAPH=0` 编译。两种输入各自对照，最终解逐字节一致。CPU [重算最大绝对误差](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L533)，与迭代残差的二范数含义不同。

- [循环出口](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L582)检查的是递增后的 k。四行临时副本将 `max_iter` 设为 2，第 2 轮收敛后 k 已为 3，实际退出码为 1。默认上限 10000 的原例没有触发此边界。
- [清理部分](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L542)销毁执行实例、图、流、库句柄和描述符。原例没有显式释放六个设备标量、工作区 `buffer` 和旧式 `descr`。重复调用时应在相关工作结束后分别配对 `cudaFree` 与 `cusparseDestroyMatDescr`。学习分支保留官方可执行代码。

## 多块协作如何完成共轭梯度

[从初始点积开始](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.html#dot) · [第 511 行的跨块读取](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.html#edge) · [每轮六次同步](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.html#sync) · [自测](questions.md#点积已经用了原子加还要等谁)

从[上一例的主机循环](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu#L458)切换到[本例的 GPU 循环](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L347)。主机只发起一次[协作启动](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L556)。八轮循环里调用的 `gpuSpMV`、`gpuSaxpy`、`gpuDotProduct` 都是同一个核函数里的设备函数。每个线程有自己的 `k`、`r0`、`r1`、`a`、`b`。各线程读到相同的全网格点积，按同样的条件继续或退出。CPU [在启动后等待完成](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L559)，随后读取托管内存并验算。

**为什么只用 12 个块**　[查询可驻留块数](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L547)要代入真实核函数、512 线程和每块 136 字节动态共享内存。本次 T400 有 6 个 SM，每个 SM 最多同时驻留 2 块，所以本例取 12 块，共 6144 线程。[协作启动的网格限制](https://docs.nvidia.com/cuda/archive/12.1.1/cuda-c-programming-guide/index.html#grid-synchronization)让各块能够共同参加全网格屏障。要覆盖更多元素就让每个线程循环处理多个下标。[初始化与上一例相同](#共轭梯度的第一轮)，CSR 矩阵有 1,048,576 行。所有编号从 0 开始。

**第一次 r · r**　此时 r 全为 1。因此能用输入位置数核对每一层的和。`1048576 = 6144 × 170 + 4096`，前 4096 个全局线程各多读一个数。

| 观察位置 | 块 0 的线程 2 | 块 8 的线程 2 |
| --- | --- | --- |
| [全局编号和网格步长](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L246) | 全局 2，取 2、6146、12290、…、1044482 | 全局 4098，取 4098、10242、16386、…、1042434 |
| 线程私有累加 | 171 | 170 |
| [Warp 0 的归约](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L255) | 32 × 171 = 5472 | 32 × 170 = 5440 |
| [本块第二次归约](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L270) | 16 × 5472 = 87552 | 16 × 5440 = 87040 |

- 512 个线程切成 16 个 Warp。每组 lane 0 将结果写进自己的 `tmp[warpId]`。主机[申请](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L542) 17 个 double 共 136 字节，代码实际只访问了前 16 个，即 128 字节。
- [块内同步](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L263)等本块的 16 次写入。随后只有 Warp 0 继续归约，lane 0～15 各读一格，lane 16～31 提供 0。块内线程 2 先给 Warp 0 贡献自己的部分和，第二阶段又负责读 Warp 2 的 `tmp[2]`。这里的两级分工也见[块内归约和网格同步](#块内归约和网格同步)。
- [块内线程 0](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L275)各做一次全局原子加，`8 × 87552 + 4 × 87040 = 1048576`。原子加保证并发更新不会丢失，[网格屏障](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L340)保证各线程读总和之前所有块都加完。四行对照仅线程 0～3 读到了向量，其他线程以 0 参与，仍要遵守[组内集体操作的参与要求](https://docs.nvidia.com/cuda/archive/12.1.1/cuda-c-programming-guide/index.html#group-collectives)。

**第 2 轮的线程 2**　[一次循环完成缩放与相加](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L295)。上一例先做 `p = b × p`，再做 `p = r + p`。这里直接写 `p[i] = r[i] + b × p[i]`，省掉中间向量的一次写回和重读。四行手算例仍是 `−1/23 + 1/529 = −22/529`。原规模本次 `b ≈ 0.001888414`，线程 2 写 `p[2] ≈ −0.03547284 + 0.001888414 × 1 ≈ −0.03358443`。它从 [CSR 第 2 行](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L205)取下标 5、6、7，读取更新后的 `p[1]、p[2]、p[3]`，得到 `Ax[2] ≈ −0.39423087`。本轮 `a ≈ 0.09250715`，更新后 `x[2] ≈ 0.08385190`、`r[2] ≈ 0.00099634`。

**在两个块的交界处观察**　原例第 2 轮，块 0 的线程 511 计算矩阵第 511 行，存储区间是 `[1532,1535)`。第一轮 p 全是 1，这次三项都要用新值。

| 矩阵系数 | 本轮输入 | 谁写入 p |
| --- | --- | --- |
| `val[1532] ≈ 0.98664367` | `p[510] ≈ −0.10031410` | 块 0，线程 510 |
| `val[1533] ≈ 10.52126122` | `p[511] ≈ −0.02354464` | 块 0，线程 511 |
| `val[1534] ≈ 0.28427994` | `p[512] ≈ 0.06067678` | 块 1，线程 0 |

本次实测 `Ax[511] ≈ −0.32944435`。如果仅把第三项换成旧值 1，按给定系数推算得到约 `−0.06241361`。这组假设只用于说明依赖，没有执行去掉屏障的程序。

**每轮六个网格屏障**　`dot_result` 只有 8 字节，在两个阶段之间复用。每个块对同一个地址原子累加两次，分属两次不同的点积。两次清零只由整个网格的线程 0 执行。

| 屏障位置 | 它保护的读写 |
| --- | --- |
| [1 · 写完方向](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L360) | 等各块把 p 写完再跨块读邻居。此时所有线程也已取走上次的残差平方和。 |
| [2 · 清零后](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L370) | 确保 Ax 和初值 0 已就绪，才累加 `p·Ax`。 |
| [3 · 求步长前](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L376) | 先等所有块加完，再读完整的分母。 |
| [4 · 再次清零前](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L391) | 等所有线程用完分母，完成 x 与 r 的更新，允许线程 0 清零。 |
| [5 · 再次清零后](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L397) | 确认清零完成，防止覆盖接下来 `r·r` 的部分和。 |
| [6 · 判断收敛前](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L403) | 等 `r·r` 汇总完成，所有线程据此判断要不要进入下一轮。 |

**核对结果**　在 T400 上以 CUDA 12.1.1 编译并运行 `./build/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG`，原例输出 `PASSED`，残差范数 `1.600115e-06`。用临时跟踪副本核对全部 6144 个线程的首次部分和、192 个 Warp 的和、12 个块的和。原规模执行 8 轮，按控制流每个线程经过 `3 + 8 × 6 = 51` 次网格屏障，整网格共求 `1 + 8 × 2 = 17` 次点积。四行对照执行 2 轮，残差范数约 `1.174552e-08`。两种规模分别比较，加设备跟踪前后的最终向量逐字节一致。

本例先用 float 算乘积，再用 double 做局部累加和全局原子加，回到线程的 `r1` 时转为 float。上一例调用 `cublasSdot`，两版的舍入与归约路径有差异。CPU 另算的最大绝对误差本次约为 `3.58 × 10⁻⁷`。[通过条件](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L613)检查残差二范数。原例事件计时可能包含托管内存迁移，单次结果不适合给两种实现排快慢。

## 两张卡怎样分一条向量

[选一行](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.html#rows) · [单步查看两种到达顺序](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.html#sync) · [初始向量的分界行](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.html#edge) · [八轮点积](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.html#dot) · [自测](questions.md#为什么两卡各有一个零号线程)

对照[上一例的单卡网格](#多块协作如何完成共轭梯度)和[第 0 章的独立求和](#多卡分段求和)。这次两张卡共同求解同一个线性方程组，乘法会跨分区读取邻居，每轮还要共享步长与收敛判断。数学公式不变，新增的关键代码都在 [PeerGroup](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L207) 及调用它的位置。示例中 CG 表示共轭梯度，`cg::` 是 Cooperative Groups 的命名空间别名。

**选卡与启动**　[设备筛选](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L529)先查 `cooperativeLaunch` 和 `concurrentManagedAccess`，再按计算能力分组。设备数量相同时取计算能力更高的组。程序选两张卡，优先尝试能做 P2P 的组合，没有合适的组合也有[回退选择](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L620)。设备 ID 和组内 rank 可以不同。每卡分别查询 SM 数和可同时驻留的块数，取[两个最小值的乘积](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L724)作为两卡相同的网格块数。实际数值取决于具体内核和设备。

[启动循环](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L834)切换当前设备，给各自的流各发一次 `cudaLaunchCooperativeKernel`。参数 `MultiDeviceData` 按值传入，因而两份结构体各自有自己的 rank，里面的指针却指向同一字节。两次都发出后，CPU 才[逐条等流](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L848)。若先等第一张卡完成再启动第二张，第一张可能卡在等待同伴的屏障上。之后 CPU 再发起[回主机的预取](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L857)，等待当前设备完成并验算。

**跟踪两个本地线程 2**　单张 T400 对本例的实际占用率查询为 6 个 SM、每 SM 可同时驻留 2 个块。每块 512 线程、136 字节动态共享内存。假设两卡都采用这个配置，每卡总线程数 `T = 6144`。两张卡分别调用 [this_grid()](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L394)，各自的线程号都从 0 开始。[PeerGroup 补上 rank 偏移](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L249)，再按两卡总线程数跨步。

```text
本地编号     = blockIdx.x × 512 + threadIdx.x
第一个行号   = deviceRank × T + 本地编号
第 m 次行号  = 第一个行号 + m × (2 × T)      m 从 0 开始
```

| 同一个线程依次处理的行 | 第 1 次 | 第 2 次 | 第 3 次 |
| --- | ---: | ---: | ---: |
| rank 0，块 0，线程 2 | 2 | 12290 | 24578 |
| rank 1，块 0，线程 2 | 6146 | 18434 | 30722 |
| rank 0，块 11，线程 511 | 6143 | 18431 | 30719 |

[矩阵有 20971520 行](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L650)，三对角 CSR 共 62914558 项。对一行 i，先看 `i / T` 的整数商。偶数段归 rank 0，奇数段归 rank 1。卡内编号 `i % T`。分工来自下标，数据放置由驱动按访问情况和提示管理。

| 对象 | 本例的处理 |
| --- | --- |
| [I、J、val](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L668) | 由 CPU 准备，GPU 只读。ReadMostly 允许在适当情况下复制只读页。[每卡预取](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L744)提前请求数据。I 申请了 N+1 项，预取参数只写 N 项。 |
| [x、r、p、Ax](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L751) | 按 T 个元素一段设置 PreferredLocation 和 AccessedBy，分别提示优先驻留位置和预期访问设备。每段 6144 个 float 共 24 KiB。只对 1706 个完整的双卡区间循环设置提示，最后 8192 项仍由核函数处理。 |
| [grid_dot_result](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L63) 和 [dot_result](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L676) | 前者是每卡各自的设备变量，后者指向两卡共享的 8 字节托管内存。 |
| [hostMemoryArrivedList](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L803) | 用 `cudaHostAllocPortable` 分配的锁页主机内存。两卡只传递到达和放行状态，需要一个字节。CPU 等任务完成后用 `cudaFreeHost` 释放，托管内存用 [cudaFree](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L890)。 |

位置提示、预取、同步分别解决放在哪里、何时请求迁移、何时可以读的问题。访问提示无法保证另一张卡已经写完。[CUDA 统一内存 API](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY.html)

### 一个字节怎样让两张卡会合

[PeerGroup::sync](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L252) 把一次跨卡屏障分成三步。这里解释本次 SM 7.5 编译路径。

1. [各卡先集合](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L255)。每卡所有线程执行本卡的 `grid.sync()`。代表必须等本地写入者到齐后才能发信号。
2. 每卡本地 0 号线程执行协议。rank 1 [写 1 并等 0](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L279)，rank 0 [等 1 并回写 0](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L266)。谁先到都可以。rank 1 先写了本轮的 1，随后才能把读到的 0 当成放行。标志本身没有存放矩阵或点积。
3. [各卡再集合](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L286)。未参与握手的线程等本卡代表返回，才能进入下一阶段。

[写标志的 PTX](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L233) 是 `st.release.sys.global.u8`，[读标志](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L221) 是 `ld.acquire.sys.global.u8`。u8 对应一个字节，sys 是系统作用域。配对的 release 和 acquire 让看到标志的一方能按规定的顺序访问数据。协调线程还执行 `__threadfence_system()`。决定等谁的是两边的轮询条件和卡内屏障。参考 [PTX 内存一致性模型](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-consistency-model)和 [Cooperative Groups 的组范围](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html)。

### 每卡各加一次和全局只清一次

第一次 r·r 若初始化正确，则每项都是 1。`20971520 = 1706 × 12288 + 8192`。最后一组的前 6144 项给 rank 0，余下 2048 项给 rank 1。单卡分阶段对照的部分和如下。

| 参与者 | 本地 0 号对应的全局编号 | 项数与本卡点积 |
| --- | ---: | --- |
| rank 0 | 0 | 6144 × 1707 = 10487808 |
| rank 1 | 6144 | 2048 × 1707 + 4096 × 1706 = 10483712 |

- [每块提交](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L358)一次 `atomicAdd(&grid_dot_result, temp_sum)`。每卡做 12 次，本卡所有块完成后才可读取这份小计。
- [每卡提交](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L432)一次 `atomicAdd_system(dot_result, grid_dot_result)`。本地 0 号共两个，提交后各自清掉自己的小计。[跨卡同步](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L437)后所有线程才能把 20971520 当成一个完整的结果。系统范围原子操作有相应硬件和内存条件，见 [CUDA 原子操作](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#atomic-functions)。
- [清共享结果](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L459)时条件换成 `peer_group.thread_rank() == 0`。两卡只有 rank 0 的本地 0 号满足。沿用上一例清零前后各保护一次读写的思路。
- 循环中的六次跨卡屏障依次保护[新 p](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L454)、[Ax 和清零](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L463)、[分母](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L475)、[分母用完](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L489)、[再次清零](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L496)、[新残差平方和](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L507)。每次点积阶段还需要卡内集合来等各块提交部分和。

### 首轮的跨卡依赖

第 6143 行由 rank 0 的最后一个线程处理，[系数区间](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L303)为 `[18428, 18431)`。第 2 轮单卡分阶段跟踪得到下面的分量，表内显示舍入值。

| CSR 下标 | val | 列号 J | 方向分量 p | 写入者 |
| --- | ---: | ---: | ---: | --- |
| 18428 | 0.05296168 | 6142 | 0.04843339 | rank 0，块 11，线程 510 |
| 18429 | 10.88282871 | 6143 | 0.03323460 | rank 0，块 11，线程 511 |
| 18430 | 0.20377953 | 6144 | 0.05889491 | rank 1，块 0，线程 0 |

三个乘积累加后写 `Ax[6143] ≈ 0.37625310`。[循环内的 A×p](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L454)已经使用跨卡等待。初始 A×x 同样读邻居，而[首次乘法前](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L412)只有卡内同步。给原例的[英文修复 PR #515](https://github.com/NVIDIA/cuda-samples/pull/515)在这里复用 `peer_group.sync()`。学习分支保留上游算法作对照。

**单张 T400 能验证到哪里**　用 CUDA 13.2.51 直接编译 .cu，原例与修复版在[设备筛选](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L576)处返回 `EXIT_WAIVED`（2），没有启动双卡求解。修复版同时编译了 SM 75、80、90。以下均为单卡临时对照，不能推断跨卡带宽、实际时序或故障概率。

```bash
sample=conjugateGradientMultiDeviceCG
mkdir -p "build/$sample"
nvcc -std=c++17 -O3 --extended-lambda -arch=sm_75 -ICommon \
  "cpp/4_CUDA_Libraries/$sample/$sample.cu" -o "build/$sample/$sample"
"./build/$sample/$sample"
echo "$?"
```

- **原规模**　将 x 预填成 1 代表旧值，让两个 rank 在同一张卡上分阶段执行原例的行循环和 SpMV。先初始化一组并乘，再初始化另一组并乘，交换次序后重做。两种次序各有 3413 个分界行非零。rank 0 先乘时，`Ax[6143] ≈ 0.20377953`。两组都初始化后再乘，则所有输出为零。按后一个顺序用同一张卡分阶段调用原例的向量、乘法与点积函数，8 轮累计 17 次点积，最终残差范数约 7.16×10⁻⁶，原方程最大绝对差约 3.58×10⁻⁷。
- **1024 行小矩阵**　主对角为 10，两侧为 1，两个 512 线程的块分别模拟两组，各有独立的部分和，沿用锁页标志协议。轮流延迟一组初始化。只等本组时 48 次首轮乘法各有一行出错，延迟 rank 0 影响第 512 行，延迟 rank 1 影响第 511 行。改成两组会合后 48 次全为零。
- **独立验算**　在上述小矩阵上再跑完整循环，每种延迟方向各测 12 次。若首轮错误地用旧值 1 替代了相邻的 0，受影响行的残差就从 1 变成 0，相当于改了右端向量。迭代沿着这个错误的起点继续，递推残差范数仍能降到 2.73×10⁻⁶，但代回原方程最大绝对差约 1。跨组等待后，最大绝对差约为 9.09×10⁻⁷。原例最终打印的 [err](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L908) 和决定通过的 [sqrt(r1)](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L909) 检查的量不同。

## 同一幅图的两次等待

[对象关系](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.html#buffers) · [六步时序图](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.html#wait) · [可选像素](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.html#pixel) · [单卡复现](#用普通-cuda-对照两个核函数) · [自测](questions.md#谁在等旋转完成)

从 [main.cpp](../cpp/4_CUDA_Libraries/cudaNvSci/main.cpp#L112) 进入 [runCudaNvSci](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L627)。两个 CPU 线程分别向各自的非阻塞 CUDA 流提交工作。[构造函数](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L600)在一张合格卡时让两端使用同一设备，有多张时选择前两张。示例在一个进程中处理一幅图。可以把它和[之前的 DMA-BUF 导入](#从-drm-prime-到-cuda-外部内存)对照。Linux 的 DMA-BUF 负责共享存储，dma_fence 表达异步操作的完成点。这里拿到的是 NvSci 对象，没有传 DMA-BUF fd。[Linux 缓冲区与同步](https://docs.kernel.org/driver-api/dma-buf.html)

### 两个缓冲区和一次交接

| 对象 | 使用者 | 怎样进入 CUDA |
| --- | --- | --- |
| [imageBufObj](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L643) | 旋转端 | 图像分配 → 外部内存 → [一层 mipmapped array](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L354) → [第 0 层](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L361) → 绑定为输入纹理。 |
| [rawBufObj](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L637) | 旋转端写，灰度端读写 | 同一对象两次分别导入。两端各映射为自己的 [d_outputBuf](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L298)，[消费者的映射](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L571)也从字节偏移 0 开始。 |
| [syncObj](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L654) | 发信号端和等待端 | 分别导入为 [signalSem](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L250) 和 [waitSem](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L523)，表示两个角色使用同一个同步对象。 |
| [fence](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L623) | 两端 CPU 线程共享它的存储 | 一次 Signal 提供本次完成点，随后为这次完成点提交 Wait。它与常驻的同步对象用途不同。 |

**先约定要求，再分配。** 两端通过各自的属性列表说明大小、权限、GPU UUID 等，主线程把列表交给 `NvSciBufAttrListReconcile`，再调用 `NvSciBufObjAlloc`。图像输入[只有一份要求](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L687)，线性中间区[需要两份](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L677)。灰度端也要写结果，因此申请 ReadWrite。这里的 RawBuffer 表示线性存储，与相机传感器 RAW 格式无关。同步对象也要协调[信号端](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L104)和[等待端](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L441)的要求。[NvSciBuf 属性协商与分配](https://developer.nvidia.com/docs/drive/drive-os/6.0.10/public/drive-os-linux-sdk/api_reference/group__nvscibuf__obj__api.html)

**再导入和映射。** [导入](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L289)得到 `cudaExternalMemory_t`，映射后才有指针可做下标运算。两端的指针数值可以不同。1024 × 1024 × 4 = 4194304 字节即 4 MiB，是线性交接区的大小。输入图像另有 [BlockLinear 布局和留白](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L175)，实际存储大小应查询属性。它在 [H2D](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L365) 中接收 1024 行，CPU 源行距和复制的有效行宽均为 4096 字节。两步计算间共享中间结果，省去显式搬运，读入和保存文件仍有 H2D 和 D2H。

### 一次等提交一次等执行

```text
CPU A  提交上传、旋转和 Signal，得到本次 fence → workSubmitted = true → 通知
CPU B  条件变量等谓词为真 → 提交 Wait、灰度与回拷 → 等流 B 完成 → 存盘

流 A   上传 image → 纹理采样并写 raw → Signal
                                        ↓  本轮 fence 满足
流 B                              Wait 通过 → 原地灰度 → D2H
```

1. [线程 A](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L576) 持锁提交 Signal，准备好本次 fence 后再设谓词、发通知。若[线程 B](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L595)先到，它在等条件变量时释放互斥锁。收到通知后还要重新取得锁并检查谓词。A 先通知也可以，B 进来先查谓词。
2. [cudaSignalExternalSemaphoresAsync](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L266) 令本例的 Signal 排在旋转之后，传入的 fence 供后续 Wait 使用。CPU 调用返回时，旋转可能仍在运行。[cudaWaitExternalSemaphoresAsync](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L540) 把等待排在流 B，后面的灰度操作必须等对应信号满足才能访问 raw。两个调用都传入一个信号量，flags 为 0，保留默认的 NvSciBuf 内存同步。[CUDA 与 NvSci 的互操作](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/graphics-interop.html) · [CUDA 13.2 外部资源 API](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-runtime-api/group__CUDART__EXTRES__INTEROP.html)
3. [cudaStreamSynchronize](../cpp/4_CUDA_Libraries/cudaNvSci/imageKernels.cu#L120) 让 CPU 线程 B 等回拷完成，之后文件助手才可以从锁页数组读数据。[join](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L670) 等两个 CPU 线程退出。若改成连续视频，生产者重用同一缓冲区前还要知道下游已读完，或使用多份缓冲区并跟踪每份的完成点。

### 从纹理到线性缓冲区的同一个像素

[旋转入口](../cpp/4_CUDA_Libraries/cudaNvSci/imageKernels.cu#L141)使用 128 × 128 个块，每块 8 × 8。下标从 0 开始，输出列 x、行 y 都为 512 时，块 (64,64) 的线程 (0,0) 减去图像中心后得到 (0,0)，所以 0.5 弧度旋转后仍采样 UV (0.5,0.5)。[线性过滤](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L389)下，纹素坐标为 `0.5 × 1024 - 0.5 = 511.5`，恰落在四个纹素之间。[CUDA 纹理线性过滤](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#linear-filtering)

| 原图坐标 (x,y) | R | G | B |
| --- | ---: | ---: | ---: |
| (511,511) | 194 | 197 | 190 |
| (512,511) | 192 | 194 | 186 |
| (511,512) | 195 | 198 | 189 |
| (512,512) | 196 | 197 | 189 |
| 四个值等权平均 | 194.25 | 196.5 | 188.5 |

- [读纹理](../cpp/4_CUDA_Libraries/cudaNvSci/imageKernels.cu#L75)返回归一化 float4，按通道乘 255 再转整数。原图由 [sdkLoadPPM4](../Common/helper_image.h#L265) 补第四字节 0。对照中[打包写入](../cpp/4_CUDA_Libraries/cudaNvSci/imageKernels.cu#L78) `0x00BCC4C2`，在小端机器上依次为 (194,196,188,0)。
- 像素下标 `512 × 1024 + 512 = 524800`，字节偏移 `524800 × 4 = 2099200`。因为灰度核函数每块有 1024 个线程，同一像素对应[一维块 512 的线程 512](../cpp/4_CUDA_Libraries/cudaNvSci/imageKernels.cu#L85)。换成 `uchar4*` 后元素仍为 4 字节。
- [灰度](../cpp/4_CUDA_Libraries/cudaNvSci/imageKernels.cu#L94)按 `194 × 0.30 + 196 × 0.59 + 188 × 0.11 = 194.52` 得到 194。在原偏移写回 (194,194,194,0)，[sdkSavePPM4ub](../Common/helper_image.h#L348) 保存前三个分量。换一个位置 (640,512) 可看到采样移动到 UV 约 (0.609698,0.559928)，旋转结果为 (183,183,170,0)，灰度为 181。

**移植时检查。** 默认图宽高是 8 的倍数，[旋转网格](../cpp/4_CUDA_Libraries/cudaNvSci/imageKernels.cu#L143)直接整除，无越界守卫。处理任意分辨率时要同时考虑向上取整和边界保护。读取[图像返回属性](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L318)时要核对 SDK 类型和长度，例如 DRIVE OS 6.0.10 的宽高属性为 uint32_t 数组，示例中统一用 uint64_t 解引用不宜照抄。[NvSciBuf 图像属性键](https://developer.nvidia.com/docs/drive/drive-os/6.0.10/public/drive-os-linux-sdk/api_reference/group__nvscibuf__attr__key.html)

**回收顺序。** 先确认设备工作结束，销毁纹理等使用者，线性映射用 `cudaFree`，数组映射用 `cudaFreeMipmappedArray`，再释放导入的外部内存、信号量等句柄。原 NvSci 对象仍由应用管理。阅读[旋转端](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L109)和[灰度端](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.cpp#L445)析构时要留意原例的先后顺序。长期服务还应补上属性列表、fence、NvSci 对象和模块以及主机输入内存的清理。

### 用普通 CUDA 对照两个核函数

当前 T400 只有 CUDA Toolkit，未找到 NvSciBuf、NvSciSync 的开发头和库。[查找模块](../cmake/Modules/FindNVSCI.cmake#L45)需要四项都满足，否则[跳过创建原目标](../cpp/4_CUDA_Libraries/cudaNvSci/CMakeLists.txt#L49)。下面用普通 CUDA 数组、同一设备缓冲区和 Event 复用原例的两个核函数及纹理参数。只验证数据计算与流依赖，没有执行 NvSci 对象协商、导入、外部信号量和跨设备访问。

<details>
<summary>从仓库根目录构建对照程序并保存输出，目标为本机 SM 7.5</summary>

```bash
set -e
sample=cpp/4_CUDA_Libraries/cudaNvSci
out=build/cudaNvSci/event
mkdir -p "$out"
cp "$sample/teapot1024.ppm" "$out/"
cat > "$out/event.cu" <<'CUDA_EXAMPLE'
#include <string>
#include "imageKernels.cu"
#define OK(x) checkCudaErrors(x)

int main() {
    constexpr int W = 1024, H = 1024;
    constexpr size_t bytes = size_t(W) * H * sizeof(uchar4);
    unsigned int w = 0, h = 0;
    unsigned char *host = nullptr;
    if (!sdkLoadPPM4("teapot1024.ppm", &host, &w, &h) || w != W || h != H) return 1;
    cudaStream_t a, b;
    cudaEvent_t ready;
    OK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
    OK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
    OK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    cudaArray_t img;
    auto fmt = cudaCreateChannelDesc<uchar4>();
    OK(cudaMallocArray(&img, &fmt, W, H));
    unsigned int *raw;
    OK(cudaMalloc(&raw, bytes));
    cudaResourceDesc res{};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = img;
    cudaTextureDesc desc{};
    desc.normalizedCoords = true;
    desc.addressMode[0] = desc.addressMode[1] = cudaAddressModeWrap;
    desc.filterMode = cudaFilterModeLinear;
    desc.readMode = cudaReadModeNormalizedFloat;
    cudaTextureObject_t tex;
    OK(cudaCreateTextureObject(&tex, &res, &desc, nullptr));

    uchar4 *center;
    OK(cudaMallocHost(&center, sizeof(uchar4)));
    constexpr int i = 512 * W + 512;
    OK(cudaMemcpy2DToArrayAsync(img, 0, 0, host, W * 4, W * 4, H, cudaMemcpyHostToDevice, a));
    rotateKernel(tex, 0.5f, raw, W, H, a);
    OK(cudaGetLastError());
    // 在灰度覆盖之前把这 4 个字节留作观察。
    OK(cudaMemcpyAsync(center, raw + i, 4, cudaMemcpyDeviceToHost, a));
    OK(cudaEventRecord(ready, a));
    OK(cudaStreamWaitEvent(b, ready, 0));
    launchGrayScaleKernel(raw, "teapot1024.ppm", W, H, b);
    // 上面的助手已等待流 b 的回拷完成。
    uchar4 gray{};
    OK(cudaMemcpy(&gray, raw + i, 4, cudaMemcpyDeviceToHost));
    printf("(%d,%d,%d,%d) -> (%d,%d,%d,%d)\n",
           center->x, center->y, center->z, center->w, gray.x, gray.y, gray.z, gray.w);
    OK(cudaDestroyTextureObject(tex));
    OK(cudaFreeArray(img));
    OK(cudaFree(raw));
    OK(cudaFreeHost(center));
    OK(cudaEventDestroy(ready));
    OK(cudaStreamDestroy(a));
    OK(cudaStreamDestroy(b));
    free(host);
}
CUDA_EXAMPLE
nvcc -std=c++17 -O3 -arch=sm_75 -ICommon -I"$sample" "$out/event.cu" -o "$out/event"
(cd "$out" && ./event)
```

</details>

本机 CUDA 13.2.51 输出 `(194,196,188,0) -> (194,194,194,0)`，生成 `build/cudaNvSci/event/teapot1024_out.ppm`。另一个临时跟踪程序用两条 CPU 线程，在旋转执行前人为暂停生产流。此时已提交记录和等待，事件与消费者流的查询均返回 `cudaErrorNotReady`。放行后，原核函数产生的 1048576 个像素均满足 R=G=B，输出文件与上方单线程提交的对照逐字节相同。交互图取其中 96 × 96 个位置的实测数据。

## 两份设备源码怎样合成一个内核

[jitLto.cpp](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L89) · [切换四组实测结果](../cpp/4_CUDA_Libraries/jitLto/jitLto.html#link) · [选择线程](../cpp/4_CUDA_Libraries/jitLto/jitLto.html#thread) · [复现实验](#复现三份机器码和一次链接错误) · [自测](questions.md#为什么有乘加仍可能有函数调用)

第 0 章 [vectorAdd_nvrtc](#nvrtc-运行时编译) 把一份完整的设备源码交给 NVRTC，直接[取回 cubin](../Common/nvrtc_helper.h#L231)。这里把同一项工作拆开。第一份源码提供遍历数组的核函数，第二份提供单个元素的运算。当两份代码要独立维护、运行时才能确定组合时，链接器可以把它们合在一起再优化。

例如图像处理程序中，沿用一份负责定位像素、处理行跨度和边界的内核，运行时按管线生成一份像素变换函数。可以先准备好通用部分的 LTO IR，运行时再编译变化的部分，链接后反复处理多帧。只改增益等标量时，直接传核函数参数即可。这里两段源码都固定，每次启动程序都编译两次，用来展示这条路径。[NVIDIA 的离线与在线 IR 混合链接示例](https://docs.nvidia.com/cuda/archive/13.2.0/nvjitlink/index.html)

### 跟着 compute 走过编译和链接

[构建规则](../cpp/4_CUDA_Libraries/jitLto/CMakeLists.txt#L46)先让主机程序能调用三个库。运行时，`lto_saxpy.cu`、`lto_compute.cu` 是传给 [nvrtcCreateProgram](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L119) 的诊断名，实际输入来自两个字符串。`saxpy` 由主机启动，`compute` 由设备线程调用。

| 在哪里停下来 | 手里有什么 | 还差什么 |
| --- | --- | --- |
| [第一次 getLTOIR](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L182) | `saxpy` 中有 [compute 的声明](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L90)，编译器已能检查三个实参 | 只有引用，缺少函数体 |
| [第二次 getLTOIR](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L183) | 另一份 IR 含有[计算表达式](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L107) | 两份独立产物尚未放到同一链接会话中 |
| [两次 nvJitLinkAddData](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L217) | 同一个 `handle` 收到两份 IR，按设备符号匹配引用和定义 | 还要完成链接。两个诊断名只用于标识输入 |
| [nvJitLinkComplete](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L231) | 链接器优化合并后的 IR，生成目标设备的二进制映像 | 用 [GetLinkedCubin](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L248) 复制到自己的主机缓冲区 |
| [加载并查入口](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L258) | `cuModuleLoadData` 得到 `CUmodule`，`cuModuleGetFunction` 取出 `CUfunction`。`extern "C"` 让入口名保留为 `saxpy` | [传参数并发射](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L287)后才有线程计算数据 |

这里的 JIT 指程序运行时才做编译或链接，LTO 指链接时可以跨编译单元优化。两项开关分别传给不同的库。

- [NVRTC 的 `-dlto`](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L130) 保留 LTO IR。此时用 [nvrtcGetLTOIR](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L149) 取二进制中间表示，长度按字节计。CUDA 13.2 下它隐含 `-rdc=true`，源码还显式写出了允许跨单元引用的选项。这个模式无需再取 PTX 或 cubin。[NVRTC 选项](https://docs.nvidia.com/cuda/archive/13.2.0/nvrtc/index.html)
- [nvJitLink 的 `-lto`](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L212) 要求优化合并后的 IR。搭配的目标选项来自[计算能力查询](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L201)，T400 得到 `7 × 10 + 5 = 75`，拼成 `-arch=sm_75`。运行时打印的 `CUDA 13.2` 是[链接库版本](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L164)。[nvJitLink 选项](https://docs.nvidia.com/cuda/archive/13.2.0/nvjitlink/index.html)

[销毁编译对象](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L154)时，调用方已经复制了 IR。[销毁链接句柄](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L251)时，调用方已经复制了 cubin。这时可释放两份 IR。要复用已加载的函数，应保留其模块和上下文。原例在[完成回拷后](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L320)释放设备内存、卸载模块、销毁上下文，并释放主机缓冲区。[Driver API 模块管理](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-driver-api/group__CUDA__MODULE.html)

### 乘加落在哪个函数里

在 T400 上用 CUDA 13.2.51 跑原例，再用临时副本把最终 cubin 和回拷数据保存出来。下表是这次 [cuobjdump 反汇编](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-binary-utilities/index.html) 的观测，其他版本的指令、寄存器、大小都可能变。

| [对照方式](../cpp/4_CUDA_Libraries/jitLto/jitLto.html#link) | 实际执行路径 | 最终 cubin |
| --- | --- | ---: |
| 原例开启 LTO | `saxpy` 中有两次 `LDG`、一条 `FFMA`、一次 `STG`，没有 `CALL`。符号表只见核函数，乘加已经内联 | 3240 B |
| 普通设备链接 | 两份可重定位 cubin 参与链接。`saxpy` 中的 `CALL.ABS.NOINC` 转到独立的 `compute`，做 `FFMA` 后 `RET.ABS.NODEC` 返回 | 4584 B |
| LTO 且只在定义上加 `__noinline__` | `CALL.REL.NOINC 0x120` 跳到同一代码段中的局部函数，做 `FFMA` 后返回 | 3496 B |
| 两次编译都完成，只漏掉[第二次 AddData](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L221) | `nvJitLinkComplete` 失败，报 `Unresolved extern function '_Z7computefff'`，尚未加载模块 | 无 |

三个成功版本都只启动一次 `saxpy`，都做了融合乘加。判断内联要检查调用点和函数体。三份回拷结果逐字节相同，每份 16384 字节。这里没有做性能计时。若出现最后一行的错误，在 Linux 上运行 `c++filt _Z7computefff` 可读出 `compute(float, float, float)`，再检查声明、定义和传给该句柄的输入。

### 从主机参数到第 131 号元素

[args](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L283) 的顺序对应 `saxpy(a, x, y, out, n)`。`&dX` 是主机变量的地址，驱动从中取出设备地址这个值交给核函数。该数组的内容早已在 [cuMemcpyHtoD](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L278) 时拷入。[Driver API 参数说明](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-driver-api/group__CUDA__EXEC.html)

下标从 0 开始。取 block 1、线程 3，[tid](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L95) 为 `1 × 128 + 3 = 131`。本次 T400 上原例的机器码里，`R2.64` 承载以字节计的偏移 524，基址由 `ULDC.64` 指令先后装入统一寄存器。下面省略了下标计算和边界判断。

| 指令偏移 | 关键指令 | 代入当前线程 |
| --- | --- | --- |
| `00b0` | `LDG.E.SYS R0, [R2.64+UR4]` | 从 X 基址加 524 字节处读出 `x[131] = 131` |
| `00c0` | `LDG.E.SYS R5, [R2.64+UR6]` | 从 Y 基址加 524 字节处读出 `y[131] = 262` |
| `00d0` | `ULDC.64 UR4, c[0x0][0x178]` | 原来的 X 基址已用完，`UR4` 现在装入输出数组基址 |
| `00e0` | `FFMA R5, R0, c[0x0][0x160], R5` | `R5 ← 131 × 5.1f + 262`，只有最终结果舍入一次 |
| `00f0` | `STG.E.SYS [R2.64+UR4], R5` | 向输出基址加 524 字节处写 `out[131]`，完整的 float 值为 `930.0999755859375`，程序显示 `930.1` |

[cuCtxSynchronize](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L300) 让调用线程等当前上下文里此前提交的工作完成，随后把所有元素拷回。[校验](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L312)只看最后一个线程写的 `out[31 × 128 + 127]` 是否等于 `29074.5`。校验失败的分支也能走到 `return 0`，应查看 `PASSED!`。

### 复现三份机器码和一次链接错误

从仓库根目录运行。已有可执行文件时只需最后一行。新环境使用完整的 CUDA 13.2 开发工具链和 CMake，下面以 T400 为例。

```bash
cmake -S cpp/4_CUDA_Libraries/jitLto -B build/jitLto -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/jitLto --target jitLto
./build/jitLto/jitLto | tail -n 2
```

末两行应为 `5.1 * 4095 + 8190 = 29074.5` 和 `PASSED!`。这是程序运行时才生成的 cubin，直接反汇编主机可执行文件无法取出这份内核。只看结果可打开[四组对照图](../cpp/4_CUDA_Libraries/jitLto/jitLto.html#link)。

<details>
<summary>在 Linux 上用临时副本保存 cubin、反汇编和原始浮点输出</summary>

从仓库根目录运行。需要 Python 3、g++、CUDA 13.2 开发文件、能找到的 `nvcc` 以及 NVIDIA 驱动。脚本在 `build/jitLto` 下创建新目录，打印路径并保留各组产物。普通链接一组按 T400 写了 `sm_75`，换卡时应调整成实际目标。若开发组件单独放在本次使用的 `build/deps/cuda-jit-13.2.51` 下，脚本优先使用该目录。

```bash
(
set -eu
cuda=$(dirname "$(dirname "$(command -v nvcc)")")
jit="$cuda"
if [ -e build/deps/cuda-jit-13.2.51/lib/libnvrtc.so ]; then
    jit="$PWD/build/deps/cuda-jit-13.2.51"
fi
lib="$jit/lib64"
if [ ! -e "$lib/libnvrtc.so" ]; then lib="$jit/lib"; fi
mkdir -p build/jitLto
lab=$(mktemp -d build/jitLto/probe.XXXXXX)
echo "$lab"
python3 - "$lab" <<'PY'
from pathlib import Path
import sys
d = Path(sys.argv[1])
s = '#include <cstdio>\n' + Path('cpp/4_CUDA_Libraries/jitLto/jitLto.cpp').read_text()
def edit(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)
def dump(src, anchor, file, ptr, size):
    return edit(src, anchor, anchor + '''
    {
        FILE *fp = fopen("%s", "wb");
        if (!fp) return 2;
        if (fwrite(%s, 1, %s, fp) != %s) return 3;
        if (fclose(fp)) return 4;
    }''' % (file, ptr, size, size))
s = dump(s, 'nvJitLinkGetLinkedCubin(handle, cubin));', 'out.cubin', 'cubin', 'cubinSize')
s = dump(s, 'cuMemcpyDtoH(hOut, dOut, bufferSize));', 'out.raw', 'hOut', 'bufferSize')
(d/'lto.cpp').write_text(s)
(d/'noinline.cpp').write_text(edit(s, '__device__  float compute', '__device__ __noinline__ float compute'))
skip = '''    NVJITLINK_SAFE_CALL(handle,
                        nvJitLinkAddData(handle, NVJITLINK_INPUT_LTOIR, (void *)ltoIR2, ltoIR2Size, "lto_compute"));'''
(d/'missing.cpp').write_text(edit(s, skip, ''))
r = edit(s, '"-dlto", "--relocatable-device-code=true"', '"--gpu-architecture=sm_75", "-rdc=true"')
r = r.replace('nvrtcGetLTOIR', 'nvrtcGetCUBIN').replace('NVJITLINK_INPUT_LTOIR', 'NVJITLINK_INPUT_CUBIN')
r = edit(r, '{"-lto", smbuf}', '{smbuf}')
r = edit(r, 'nvJitLinkCreate(&handle, 2, lopts)', 'nvJitLinkCreate(&handle, 1, lopts)')
(d/'link.cpp').write_text(r)
PY
cd "$lab"
for mode in lto link noinline missing; do
    mkdir "$mode"
    g++ -std=c++17 -O3 -I"$jit/include" -I"$cuda/include" "$mode.cpp" \
        -L"$lib" -Wl,--disable-new-dtags,-rpath,"$lib" -lnvrtc -lnvJitLink -lcuda -o "$mode/test"
    echo "=== $mode ==="
    if [ "$mode" = missing ]; then
        if (cd missing && ./test > run.log 2>&1); then exit 1; fi
        grep -E 'nvJitLinkComplete|_Z7computefff' missing/run.log
    else
        (cd "$mode" && ./test > run.log)
        grep -Fx 'PASSED!' "$mode/run.log"
        "$jit/bin/cuobjdump" -sass "$mode/out.cubin" > "$mode/sass.txt"
        grep -E 'Function :|CALL|FFMA|RET\.' "$mode/sass.txt"
    fi
done
cmp lto/out.raw link/out.raw
cmp lto/out.raw noinline/out.raw
wc -c */out.cubin */out.raw
)
```

三次 `PASSED!` 后，第四组应报告未解析的 `compute`。两个 `cmp` 成功时没有输出。查看每组的 `sass.txt`，能同时看到读写指令、调用点和乘加的位置。

</details>

## 从仰角到地形可见性

[可调地形剖面](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.html#profile) · [包含式最大值](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.html#scan) · [T400 实测点](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.html#trace) · [自测](questions.md#看得见更高的山吗)

`lineOfSight` 研究观察者沿**一个水平方向**依次能看到哪些地形采样点。把眼睛和某个目标连成直线，若较近的点超过了这条线，目标就被挡住。较远的山即使海拔更高，也可能在视线下方。一个方向对应一条高程剖面，判断整张地图还要覆盖其他方向。本例只比较离散采样点。

### 同一条射线的三步计算

从[串行参考](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L372)看起。CPU 用 `angleMax` 记住此前的最大仰角。第一个点前先设为 `asin(−1)`，即 −90°。低于眼睛的点也可能可见。CPU 每次先比后更新，只有严格超过旧纪录才写 1。

[runTest](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L121) 里每轮 GPU 计算分成三个阶段。下表的 `i` 均指样本下标，外层计时循环的同名变量是轮次。

| 源码 | 对某一项做什么 | 输出 |
| --- | --- | --- |
| [computeAngles_kernel](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L323) | 每个线程独立定位一个点，读高度，算仰角 | `A[i] = angles[i]`，单位为弧度 |
| [thrust::inclusive_scan](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L277) | 用 `thrust::maximum<float>` 组合，保留从开头到当前点的最高仰角 | `P[i] = max(A[0], …, A[i])` |
| [computeVisibilities_kernel](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L349) | 各线程分别读同一下标的 A、P。原 GPU 判定 `P[i] <= A[i]` | `visibilities[i]`，一个字节的 0 或 1 |

[前缀和](#线程-37-怎样用-shuffle-得到前缀和)把元素相加，这里取最大值。`max` 满足结合律，较远一段可以先求本段前缀，再合入前段的最高角。例如把 `[10,30,20,40]` 分成两段分别求前缀，得到 `[10,30]` 和 `[20,40]`。第二段合入第一段的 30 后变成 `[30,40]`，整条结果是 `[10,30,30,40]`。这是并行思路，实际分段由库选择。一次归约只能给出最后的 40，无法判别每个点。[Thrust 对包含式扫描的定义](https://github.com/NVIDIA/cccl/blob/v3.2.0/thrust/thrust/scan.h#L212-L258)

两个自写内核按[相同配置](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L256)各启动 40 块，每块 256 个线程。满的 39 块先覆盖 9984 项，最后一块只有线程 0～14 有效。Thrust 从设备迭代器识别输入，独立安排扫描。这里三步依次使用默认流，扫描依赖角度表，最后的内核依赖两张表。各次发射通过设备数组传值。**整条射线共用一个前缀，跨过 block 边界也不重置。** 下标 512 是块 2 的第一个线程，它的最高角仍来自 271 号点。单独从 512 开始扫描会误判该点可见。

[重复 100 轮](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L264)后，CPU 在 [cudaDeviceSynchronize](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L292) 等待，停表后才[拷回标记](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L298)。原例的 [compareData](../Common/helper_image.h#L528) 对全部 9999 个字节逐项检查，两项容差都为 0。[8192 字节](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L251) 是每线程栈大小的请求值，供调试构建的深调用链使用。[CUDA 设备限制](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-runtime-api/group__CUDART__DEVICE.html)

### 第 272 号点为什么被挡住

[高度图](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L151)有 10000 列和 100 行，行主序存放 100 万个 `float`。[观察者](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L214)在 (0,0,2)。射线沿 (9999,99) 走 9999 步，第一步跳过距离为 0 的观察点。下标从 0 开始，默认方向上每一步的理论位移是 (1,1/101)。

1. [线程下标](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L325)为 `1 × 256 + 16 = 272`。传给 [getLocation](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L408) 的是第 273 步。用平面位移[乘比例](../Common/helper_math.h#L762)，得到 (273, 2.70297027)。
2. [点采样](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L331)使用[非归一化坐标](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L198)，取第 2 行第 273 列。主机数组对应 `height[2 × 10000 + 273]`。纹理读数约为 54.988972。这里的 20273 是主机线性下标，设备侧用纹理对象访问 CUDA 数组。[CUDA 最近点采样规则](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-c-programming-guide/index.html#nearest-point-sampling)
3. [getAngle](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L419) 用原始浮点坐标计算[水平距离](../Common/helper_math.h#L1314)，约 273.013367。高差是地形高度减眼高。`atan((54.988972 − 2) / 273.013367)` 得到约 0.191705793 弧度，写入 `angles[272]`。
4. 扫描后 `scannedAngles[272]` 仍是前一点的 0.191716492 弧度。第二个内核在两个角度数组各自偏移 `272 × 4 = 1088` 字节处取数，在标记数组偏移 272 字节处写 0。

| 实测下标 | 水平距离 | 高度 | 当前仰角 | 前缀最大角 | 可见 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 270 | 271.013275 | 54.599819 | 10.983737° | 10.983737° | 1 |
| 271 | 272.013336 | 54.797897 | 10.984546° | 10.984546° | 1 |
| 272 | 273.013367 | 54.988972 | 10.983933° | 10.984546° | 0 |
| 273 | 274.013428 | 55.173119 | 10.981926° | 10.984546° | 0 |

把眼睛经过第 271 号点的视线延伸到下一步，高度约为 `2 + (54.797897 − 2) × 273.013367 / 272.013336 ≈ 54.9920`。目标低了约 0.0030。两个角都显示为 10.98° 时也能分出先后，要用原始精度比较。

打开[实测图](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.html#trace)切到 1318 号点。沿射线走到第 1319 步时，实测 x≈1318.99988，向下取整读第 1318 列。9999 个点里有 10 个点的列号因浮点舍入与理论步数不同。页面内嵌每点的高度、水平距离和仰角，以相同的单精度步骤重算位置，取最大值并生成标记，已逐项核对。这份统计来自临时测量副本。

### 共线时到底比较谁

[8 点小图](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.html#profile)的眼高是 2，水平距离从 1 到 8，高度依次为 `3, 3, 6, 7, 8, 10, 9, 14`。在临时副本中把地图改为 9 列 1 行，第 0 列放 0，其余 8 列按这个顺序赋值。保留原核函数，得到下表。角度显示到两位小数。

| 下标 i | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 步数 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| 仰角 A | 45° | 26.57° | 53.13° | 51.34° | 50.19° | 53.13° | 45° | 56.31° |
| 前缀 P | 45° | 45° | 53.13° | 53.13° | 53.13° | 53.13° | 53.13° | 56.31° |
| 原 GPU | 1 | 0 | 1 | 0 | 0 | **1** | 0 | 1 |
| CPU 与独立修复版 | 1 | 0 | 1 | 0 | 0 | **0** | 0 | 1 |

第 3 步斜率为 `(6−2)/3 = 4/3`，第 6 步为 `(10−2)/6 = 8/6`。两个点共线，后者追平了先前的最高角。

- [原 GPU](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L360) 看 `P[i] <= A[i]`。对于有限角，`P[i]` 已包含 `A[i]`，所以只有相等时才通过。刷新纪录和追平纪录都会相等。
- [CPU](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L387) 看 `A[i] > 之前的最高角`。近处的点如果正好落在视线上，远点也算被挡住。
- [英文 PR #516](https://github.com/NVIDIA/cuda-samples/pull/516) 沿用包含式扫描，统一按 CPU 的严格规则。第一个点使用 −90°，其他点读前一项 `P[i−1]`。如果只把原 GPU 的 `<=` 改成 `<`，对有限输入会全部判为 0。

```cpp
const float previousMax = i == 0 ? asinf(-1.0f) : scannedAngles[i - 1];
visibilities[i] = angles[i] > previousMax;
```

**复现**　仓库根目录执行以下命令，T400 用计算能力 7.5。已构建时仅执行第三行即可。

```bash
cmake -S cpp/4_CUDA_Libraries/lineOfSight -B build/lineOfSight -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
cmake --build build/lineOfSight --target lineOfSight
./build/lineOfSight/lineOfSight
```

在 T400、CUDA 13.2.51 的 Release 构建上，默认地形打印 `Test passed`。另行回读时统计到 54 个可见点，最后一个在下标 271。学习分支保留原式。可在 Linux 从仓库根目录只改临时副本的尺寸来复现并列条件。

```bash
mkdir -p build/lineOfSight
probe=$(mktemp -d build/lineOfSight/tie.XXXXXX)
sed 's/make_int2(10000, 100)/make_int2(3774, 110)/' \
    cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu > "$probe/test.cu"
nvcc -O3 -std=c++17 -arch=sm_75 -ICommon --extended-lambda "$probe/test.cu" -o "$probe/test"
"$probe/test"
```

此环境下，原例报告 `Test failed!`。测量副本显示 367 和 380 号点的仰角都是 0.197315142 弧度，只有 380 的标记不同。独立修复版通过。若换设备后没出现并列，也可保留默认尺寸，在填充高度图后、上传前插入 `height[1] = 2.0f; height[2] = 2.0f;`，前两点仰角全为 0，第二个点即可复现。

**修复范围**　固定输入角度的独立 GPU 测试覆盖 17 种长度、6 种角度序列，含负仰角、反复并列、跨块追平和尾块，修复版 102 组均与严格规则一致。另一次 3737 × 109 地形测试里，CPU 计算的 367 与 380 号角相等，GPU 算出的两个角相差一个 `float` 间隔。此时严格比较仍有一项不同。PR 只处理相同角度下判定规则的分歧，没有引入新的浮点容差。

## 从频谱到海面像素

[离线操控海面](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.html#ocean) · [频谱与高度图](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.html#trace) · [三角形与像素](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.html#pixel) · [自测](questions.md#一个频率对应一个顶点吗)

**建议投入 90%，一讲。** 已经学过傅里叶和 OpenGL，可以略读随机数公式、窗口输入。重点精读 [runCuda](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L460)，它把 CUDA 核函数、cuFFT 和两份 GL 缓冲区串成一帧。这个例子适合看大范围、随风变化的水面。船体推水、浪花飞溅和近岸破碎还需要额外建模，当前代码没有求解这些交互。

[main](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L203) 默认进入 [runGraphicsTest](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L282)。[initGL](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L787) 创建窗口并在运行时[编译](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L950)、[链接](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L994)两段 GLSL。CPU 生成初始频谱，主机代码创建 cuFFT 计划、分配显存并准备 GL 网格。第一次 [runCuda](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L351) 完成后注册回调。[timerEvent](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L676) 按经过的毫秒数推进 `animTime`，申请重绘。[display](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L567) 每帧先更新 GPU 数据，再提交画图命令。暂停后可复用最近一帧的缓冲区。

| 什么时候 | 谁准备了什么 | 下一步谁使用 |
| --- | --- | --- |
| 一次 | CPU 为 [h_h0](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L321) 填 257 × 257 个有效复数，物理行距 260。上传至 `d_h0` | 频谱核函数读取正向项和镜像项 |
| 一次 | [cufftPlan2d](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L314) 成功后通过输出参数写入 256 × 256、单精度复数到复数的计划句柄 | [cufftExecC2C](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L471) 每帧执行同一计划，方向为逆变换 |
| 一次 | GL 生成[水平网格](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L911)和[连接顺序](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L879)，为高度和坡度分配并[注册两份 VBO](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L336) | 网格与索引固定，CUDA 逐帧更新两份动态属性 |
| 每帧 | [更新频谱](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L466)后在 `d_ht` 原地逆变换 | 高度核函数读实部并修正符号，坡度核函数再读四邻域 |
| 每帧 | CUDA [解除映射](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L492)后 GL 才使用更新的缓冲区 | [顶点程序](../cpp/4_CUDA_Libraries/oceanFFT/data/ocean.vert#L15)负责位移与法线，[片元程序](../cpp/4_CUDA_Libraries/oceanFFT/data/ocean.frag#L40)负责颜色 |
| 退出 | Esc 进入 [cleanup](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L686) | 先注销互操作资源再删除 VBO，普通显存和 CPU 数组分别回收，[销毁计划](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L702) |

### 同一个下标跨过逆变换

先看[单对波](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.html#ocean)。海面上的一个波峰可能横跨整片区域，因此一个频率能影响许多顶点。反过来，每个顶点的高度都由许多频率共同决定。

[初始谱](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L423)中，横纵轴的 128 对应零波数。模拟区域边长为 100，向右一格就是一个横跨整个区域的周期。沿行号方向移动，相位不变。[Phillips 谱](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L389)给不同波长、方向分配功率，开方之后再由[高斯随机数](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L441)确定复系数。风向为 60°，对逆风项再乘 0.07 的是功率。[Tessendorf 的海面模拟讲义](https://people.computing.clemson.edu/~jtessen/reports/papers_files/coursenotes2002.pdf)讨论了这种用一组波合成海面的方法。

**完整海面，首帧 t = 0。** 下标从 0 开始，坐标顺序为 (列 x, 行 y)。每个[自写核函数](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT_kernel.cu#L169)用 8 × 8 个线程一块，256 × 256 个点刚好覆盖 32 × 32 个块。按同一组逻辑坐标追踪三次独立启动，cuFFT 内部的线程布局由库决定。

| [频谱线程](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT_kernel.cu#L64)的任务 | 代入 blockIdx = (16,16)、threadIdx = (1,0) |
| --- | --- |
| 定位频点 | x = 16 × 8 + 1 = 129，y = 16 × 8 = 128，波矢为 (2π/100, 0) |
| [取正向初值](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT_kernel.cu#L67) | `128 × 260 + 129 = 33409`，约 0.01055110 − 0.01857240i |
| [取镜像初值](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT_kernel.cu#L70) | (256−129, 256−128) = (127,128)，下标 33407，约 −0.00381055 − 0.01381570i |
| [组合当前谱](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT_kernel.cu#L95) | 两项的时间相位因子均为 1。第二个数先取共轭，所以和约为 0.00674055 − 0.00475670i |
| [写紧排频谱](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT_kernel.cu#L72) | `128 × 256 + 129 = 32897`。每个复数占 8 字节，这里的 260、256 都以元素计 |

这里镜像用 `256−x`，因为围绕 **128** 对称。若 x=0，会读第 256 列，所以初始谱在 [CPU 循环](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L426)里填到下标 256。每行分配 260 项，最后三项没有参与变换。角频率随波矢长度变化，本例约 0.7851 弧度/秒。经过 250 毫秒，时间参数变为 −0.25，重新转动两项的相位，无需重新随机。

```cpp
checkCudaErrors(cufftExecC2C(fftPlan, d_ht, d_ht, CUFFT_INVERSE));
```

输入输出指针相同，原先的频谱被空间样本覆盖。这个例子使用 [cuFFT 的未归一化逆变换](https://docs.nvidia.com/cuda/archive/13.2.0/cufft/index.html)。用默认的 `numpy.fft.ifft2` 复核原始复数时要乘回 `256 × 256`。随后再单独检查[符号修正](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT_kernel.cu#L115)，二者用途不同。

- **修正符号。** 源码把零频放在中心，两轴相对 FFT 的常规次序各平移了半个频带，变回空间域时就带了 `(−1)^(x+y)`。再乘同样的符号消除棋盘交替。可以想象只给中心频点设一个实数 1，修正前是正负交错，修正后整张表为 1。
- **跟踪完整海面。** 实测逆变换后 `d_ht[32897] ≈ −0.010827862 + 0.000003467i`。图形分支取实部，129 + 128 = 257 是奇数，最终 `h[32897] ≈ 0.010827862`。不能从同下标一个频率直接推算这个高度。
- **换成单对波。** 独立副本只保留初始谱 (127,128)、(129,128)，让原核函数和 cuFFT 继续执行。此时频谱中心 (128,128) 的系数为 0。对于空间列 x=128，两项的空间相位因子却都为 −1。相加后虚部抵消，中心高度为 `−2 × 0.006740547 ≈ −0.013481094`，与 T400 读回一致。全图各行完全相同，沿 x 方向有一个周期。

### 一份高度要留到什么时候

GL 的缓冲区名字、注册给 CUDA 的资源句柄、本次映射的设备指针分别用于绑定、映射、读写。注册只做一次。每帧 [map](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L475) 后重新[取指针和字节数](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L477)，因为下一轮映射地址可能改变。注册时的写丢弃提示表示允许覆盖旧数据，本轮写完的高度仍要保留给坡度线程读。

1. 本例没有给计划或核函数另设流。默认流内依次生成频谱、执行逆变换、[写高度](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L480)、[算坡度](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L488)。当坡度线程开始读邻居时，整张高度图已经写好，邻居可以位于另一个 block。
2. 两份缓冲区在算坡度时都要处于映射状态。先把高度解除映射会让 `g_hptr` 失去访问资格。GL 也不能在 CUDA 映射期间使用该缓冲区。
3. [解除映射](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L492)保证先前提交到指定流的 CUDA 工作完成后，后续图形操作再使用资源。不同 API 之间通过映射和解除映射交接，主机不必逐帧回读两张表。参见 [CUDA 图形互操作的同步语义](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-runtime-api/group__CUDART__INTEROP.html)。

完整海面首帧的 [32897 号坡度线程](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT_kernel.cu#L138)读取下面四个位置。实际数组是连续存储的一维 `float`。

| 两个分量 | 前一个邻居 | 后一个邻居 | 后减前 |
| --- | --- | --- | --- |
| 沿列，对应世界 X | 32896，0.01964049 | 32898，0.00026819 | −0.01937230 |
| 沿行，对应世界 Z | 32641，0.02121871 | 33153，−0.00083982 | −0.02205853 |

最外圈保留 (0,0)。内点写出的两项是**高度差**。一个顶点的高度只占 4 字节，坡度占 8 字节，所以两份 VBO 中同一编号的字节偏移为 131588、263176。[display](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L593) 用 0、1 两组[顶点纹理坐标数组](https://docs.gl/gl2/glTexCoordPointer)送入 `gl_MultiTexCoord0.x` 和 `gl_MultiTexCoord1.xy`。两次 `glTexCoordPointer` 描述当前绑定缓冲区的格式，着色器无需采样纹理。

### 从顶点到一个真实像素

[水平位置](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L911)取 `x/255 × 2 − 1`、`y/255 × 2 − 1`，竖直位移为 `0.5 × h`。编号 32897 的[顶点](../cpp/4_CUDA_Libraries/oceanFFT/data/ocean.vert#L30)约为 (0.011765, 0.005414, 0.003922)。[法线](../cpp/4_CUDA_Libraries/oceanFFT/data/ocean.vert#L24)用沿 Z 的切线叉乘沿 X 的切线。两条水平跨度均按着色器的 `2/256` 代入，得到 `normalize(−64 × slope.x, 1, −64 × slope.y)`，约为 (0.58251, 0.46983, 0.66328)。几何上两个邻居隔了两格共 `4/255`，这里按原例的着色比例还原。

[索引缓冲](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L879)开头为 0、256、1、257，相邻两行交替，组成网格三角形。用[重复索引](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L887)将条带接起来，换行时多出来的三角形面积为零。一次 [glDrawElements](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L650) 读取 131070 项索引，覆盖 65536 个不同顶点和 130050 个有效三角形。

**跟踪屏幕像素。** 见[放大图](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.html#pixel)。初始 [20° 俯仰](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L582)、[60° 透视投影](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L778)和 512 × 512 视口下，顶点 32897 投影到窗口坐标 (258.62,256.83)。以左下为原点，像素 (258,256) 的中心 (258.5,256.5) 落在 33152、32897、33153 三个顶点构成的三角形里。

1. 用读回的矩阵和顶点反算，三个顶点的透视校正权重约为 0.06715、0.78533、0.14753。插值后[重新归一化](../cpp/4_CUDA_Libraries/oceanFFT/data/ocean.frag#L18)的世界法线约为 (0.56984,0.48631,0.66241)。
2. [从上方照明](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L636)，漫反射系数为 0.48631。[观察空间点积](../cpp/4_CUDA_Libraries/oceanFFT/data/ocean.frag#L21)约为 0.78530，天空项的权重约为 `(1 − 0.78530)⁵ = 0.000456`。越接近掠射，水面越显天空颜色。
3. [最终颜色](../cpp/4_CUDA_Libraries/oceanFFT/data/ocean.frag#L40)为 `(0,0.1,0.4) × 0.48631 + (1,1,1) × 0.000456`。乘 255 得 (0.12,12.52,49.72)，RGBA8 目标上 T400 实际读回的 RGB 为 **(0,13,50)**。这里没有用浅水混合、环境贴图或光线追踪。

### 海面测试究竟检查了什么

| 路径 | 存储及分量 | 覆盖范围 |
| --- | --- | --- |
| [图形帧](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L460) | VBO 映射指针，[取实部](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT_kernel.cu#L118) | 动态顶点、GLSL、绘制 |
| [原例 -qatest](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L497) | 独立分配的 CUDA 显存，[取虚部](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT_kernel.cu#L133) | 主机读回高度和坡度，与两个文件比较 |
| [英文 PR #517](https://github.com/NVIDIA/cuda-samples/pull/517) 的独立版本 | 保留文件测试，再送入可手算的单对波，走实部和坡度路径 | 检查所有高度、内部差分和边界，不创建窗口 |

内部正负频点配对，首帧测得内部的共轭误差为 0。下标 0 对应的镜像会读取额外生成的端点 256，离散周期边界处并不完全共轭，逆变换后仍有小虚部。本次图形路径首帧高度约在 [−0.243,0.229]，测试路径高度绝对值最大约 0.0001774。

[文件比较](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L519)按 [float 的绝对差](../Common/helper_image.h#L598)逐个判定，超限数量要[严格小于](../Common/helper_image.h#L622)总数量的 15%。[两个参数](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L79)中的单项容差是 0.10，两个参考文件的最大绝对值为 0.09819454、0.03284409。给[比较函数](../Common/helper_image.h#L782)直接传两组全零输出也得到两个 `OK`。

[独立对照](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.html#check)将初始谱清零，只设 (192,64) 的系数为 `0.5 − 0.25i`。此时首帧高度沿 `(x−y) mod 4` 循环取 1、0.5、−1、−0.5。对 (129,128)，高度为 0.5，两个方向高度差分别为 −2、2。原版和独立版正常运行时，两个输出文件逐字节一致。另在七份临时核函数中分别注入高度全零、误用虚部、去掉符号修正、坡度全零、交换坡度方向、漏取共轭和实部高度写 NaN，原例均通过，独立检查全部报错退出。学习分支保留官方计算与测试逻辑。

**从仓库根目录运行。** [构建规则](../cpp/4_CUDA_Libraries/oceanFFT/CMakeLists.txt#L31)需要 cuFFT、OpenGL、GLU 和 GLUT 开发文件。下面按完整 Toolkit 和 T400 写，其他卡按实际计算能力调整。已构建时仅运行最后一行即可，输出文件生成在构建目录。

```bash
cmake -S cpp/4_CUDA_Libraries/oceanFFT -B build/oceanFFT -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
cmake --build build/oceanFFT --target oceanFFT
(cd build/oceanFFT && ./oceanFFT -qatest)
```

在支持 CUDA 与 GL 互操作的图形会话中，去掉 `-qatest` 进入交互路径。空格暂停，w 切换线框，p 切换点，Esc 退出。[运行时着色器](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L797)和参考数据由 [POST_BUILD](../cpp/4_CUDA_Libraries/oceanFFT/CMakeLists.txt#L53) 复制到构建目录的 `data` 下。

**本次验证边界。** Linux T400、CUDA 13.2.51、cuFFT 12.2.0.37。原程序的两项文件比较通过。另用临时 EGL 离屏副本替代 GLUT 窗口与回调调度，保留原核函数、VBO、着色器、矩阵与绘制。未实际操作 GLUT 窗口。对 `t = 0、−0.25、−0.5、−1、−2、−4、−8` 七帧，映射期间从 CUDA 读出的高度和坡度与解除映射后 GL 读出的缓冲区逐字节一致。用同一份变换前数据做 CPU 逆变换并乘回 65536，复数最大绝对误差小于 8 × 10⁻⁸。

[离线页](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.html#ocean)用 JavaScript 重建本次 Linux 随机序列，WebGL 2 绘制，缺少 WebGL 时显示二维高度图。与上述七帧比较，高度和坡度的最大绝对误差均约 7.45 × 10⁻⁸。浏览器侧的视口、抗锯齿和舍入会影响像素。本次将浏览器画布设为 512 × 512 时，选中像素 RGB 为 (0,13,49)，与 T400 的蓝通道差 1。跨平台的主机随机序列也可能不同。

## 从一批随机数到一片点云

[三种分布](../cpp/4_CUDA_Libraries/randomFog/randomFog.html#cloud) · [查主机下标](../cpp/4_CUDA_Libraries/randomFog/randomFog.html#memory) · [实心球的体积](../cpp/4_CUDA_Libraries/randomFog/randomFog.html#sphere) · [自测](questions.md#连取三个数就是三维点吗)

**建议投入 65%，一讲。** 重点是维度、批量和采样分布。第 2 章的[批量蒙特卡洛](#批量生成的两个坐标放在哪里)让 GPU 核函数直接读随机数。这次可在图上看到坐标搭配方式对覆盖范围的影响。比如在路径追踪中，若用一对数决定镜头上采样的位置，应取同一个二维样本的两个分量。把一维 Sobol 中相邻两项拼起来，平面上可能留下大片空白。

### 六批和七批

[main](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L694) 分配 20 万个点和六个轴端点。[RNG(12345, 1, 100000)](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L745) 的参数依次为 XORWOW 的种子、两种 Sobol 的初始维数和每批最多容纳的 **float 数量**。默认形状是实心球，默认使用 XORWOW。读例子时先看更简单的 [createCube](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L105)，便于追踪整数下标。

1. [构造函数](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L46)分别用 `malloc`、`cudaMalloc` 申请各 400000 字节。创建 [XORWOW](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L100)、[Sobol32](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L109) 和[扰乱版 Sobol32](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L118) 三个生成器。`m_pCurrent` 指向当前句柄成员，解引用后才得到传给库的句柄。
2. [getNextU01](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L188) 在主机上执行。当剩余计数为 0 时调 [generateBatch](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L156)。主机调用 `curandGenerateUniform(*m_pCurrent, m_d_samples, m_nSamplesBatchActual)`，GPU 把结果写入设备数组。接口返回 `curandStatus_t`，成功值为 `CURAND_STATUS_SUCCESS`，结果范围是 (0,1]。[cuRAND 主机 API](https://docs.nvidia.com/cuda/archive/13.2.0/curand/group__HOST.html)
3. [同步回拷](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L178)等默认流先前生成完成，CPU 收到整批后逐个取数。这里的长度要乘 `sizeof(float)`。调用者每消耗一个数，剩余量减 1。没有公开的 CUDA 线程下标，不能把 CPU 的第 i 个点等同于 GPU 的第 i 个线程。
4. [cleanup](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L410) 删除 RNG 时，[析构函数](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L140)销毁三个生成器，释放两块缓存。顶点数组使用 `new[]` 和 `delete[]` 单独管理。

无跳过时，立方体和实心球每点各取 3 个数，平面和球壳每点各取 2 个。下表按新生成器、空缓存、20 万个立方体点计算，已核对实际生成调用。

| 当前生成器 | [实际批量](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L353) | 一个完整批可提供 | 共需几次生成和回拷 |
| --- | ---: | --- | ---: |
| XORWOW | 100000 | 33333 点再多一个标量 | 6 |
| 三维 Sobol 或三维扰乱版 | 99999 | 33333 组三维样本 | 7 |

三维时配额向下取整为 `(100000 / 3) × 3`，整数商是 33333。第六批结束只完成 199998 个点，第七批仍然生成 99999 项，只消费前两组。XORWOW 中点 33333 横跨两批，本次 X 的 U 取首批下标 99999，约 0.041857，Y、Z 从次批的 0、1 取 0.312628 和 0.601406。三维 Sobol 的同一点正好从第二批第 0 组开始。

### 三维 Sobol 的点 2 在哪

[取数函数](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L206)的 `index` 是本批中的标量消费序号，0 起算。以三维 Sobol、初始偏移 0、无跳过为例。按照 [cuRAND 的准随机排列规则](https://docs.nvidia.com/cuda/archive/13.2.0/curand/host-api-overview.html)，一批返回每一维各自连续的一段。把 99999 个数看作 3 行、33333 列，每列是一个三维样本。

| 内存中的维度 | 点 0 | 点 1 | **点 2** | … | 点 33332 |
| --- | ---: | ---: | ---: | --- | ---: |
| X | 0 | 1 | **2** | … | 33332 |
| Y | 33333 | 33334 | **33335** | … | 66665 |
| Z | 66666 | 66667 | **66668** | … | 99998 |

```cpp
unsigned int index         = m_nSamplesBatchActual - m_nSamplesRemaining--;
unsigned int samplesPerDim = m_nSamplesBatchActual / m_qrngDimensions;
unsigned int dimOffset     = (index % m_qrngDimensions) * samplesPerDim;
unsigned int drawOffset    = index / m_qrngDimensions;
return m_h_samples[dimOffset + drawOffset];
```

后缀 `--` 在本次减法中使用旧值。首项是 99999 − 99999 = 0。对[点 2 的 Y](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L121)，已经取完两点和当前点的 X，共七项。此时 `index = 99999 − 99992 = 7`，余数 1 选维度，整数商 2 选样本，所以到 `1 × 33333 + 2 = 33335` 读数。没有额外转置整个数组。

| 点 2 | 序号 | 实际下标 | 普通 Sobol 首批实测 U | [立方体坐标](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L113) 2U−1 |
| --- | ---: | ---: | ---: | ---: |
| X | 6 | 2 | 0.75 | 0.5 |
| Y | 7 | 33335 | 0.25 | −0.5 |
| Z | 8 | 66668 | 0.25 | −0.5 |

**做一次对照。** 在[离线图](../cpp/4_CUDA_Libraries/randomFog/randomFog.html#memory)追踪同一个点。勾选“直接顺读 Sobol 内存”，三个地址变成 6、7、8，读到的全是第一维。改成只勾选 `nSkip1=1` 则在 X 后丢弃一个值，每点消耗 4 个数，下一点的 X 也移位了。

以下都用同一版库从序列起点取 64 个立方体点，沿 Z 轴投影，看 XY 平面 8 × 8 个格子的占用。在坐标轴上格子左闭右开，最右端包含 1。

| 输入方式 | 空格数 | 最密一格的点数 |
| --- | ---: | ---: |
| XORWOW，种子 12345 | 22 | 4 |
| 一维 Sobol，顺读并每三个值拼一点 | 48 | 4 |
| 三维 Sobol，每点取完整一列 | 0 | 1 |
| 三维扰乱版 Sobol，每点取完整一列 | 0 | 1 |
| 三维 Sobol，故意顺读数组 | 48 | 4 |
| 三维 Sobol，按源码换算但 X 后跳过一项 | 26 | 3 |

XORWOW 用伪随机序列，Sobol 追求用有限样本均匀覆盖多维空间，扰乱版改变各点位置并保留低差异结构。这里每格恰好一个点与选定的点数、投影、格子和维度有关。换成[平面](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L143)后，每点两个数，选二维 Sobol 才能让每点对齐一组。用一维 Sobol 拼成平面点时，上述 64 格中有 56 格空着。

### 为什么半径要开三次方

[createSphere](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L170) 从默认 XORWOW 的开头依次取得约 0.29889852、0.72813672、0.11662363。

| 用途 | 计算 | 首点 |
| --- | --- | --- |
| [半径](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L184) | `r = ∛U₀` | 0.668613 |
| [绕 Z 的方位角](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L197) | `ρ = 2πU₁` | 4.575018 弧度 |
| [纬度](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L205) | `sin θ = 2U₂−1`，再取反正弦 | θ ≈ −0.873767 弧度 |
| [直角坐标](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L214) | XY 投影半径为 `r cos θ`，Z 为 `r sin θ` | (−0.058776, −0.425168, −0.512661) |

半径减半，体积只剩 1/8。若 `r = U`，一半的点都会挤在这 1/8 的体积里。让 `r³ = U` 后，`r ≤ 0.5` 等价于 `U ≤ 0.125`。20 万点预计有 25000 个在里面，原例实测 **25117** 个。[拖动内球半径](../cpp/4_CUDA_Libraries/randomFog/randomFog.html#sphere)可比较不同比例。角度同理，球面等高窄带面积相同，让单位球面 Z 坐标均匀可以避免两极过密。选球壳时固定 `r = 1`，跳过半径随机数。

### 从主机顶点数组到 GL_POINTS

[SVertex](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L71) 交错存位置和白色 RGB，共六个 float。本例用[顶点指针](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L784)和[颜色指针](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L790)引用主机数组，两次步长均为 24 字节。点 2 的位置和颜色从字节偏移 48 和 60 开始。[drawPoints](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L279) 以 GL_POINTS 提交前 20 万个顶点，三条坐标轴另用最后六个顶点。[上一例 oceanFFT](#一份高度要留到什么时候)让 CUDA 直接写映射的 GL 缓冲区，这一例能在 [cudaMemcpy](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L178) 看到设备到主机的传输。

- [旋转](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L370)只改变观察矩阵，点本身不变。[切换形状](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L436)或 [reCreate](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L388) 会重填数组，按键 t、z 也会触发重新生成。
- [切换生成器](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L246)会放弃主机缓存尾部。其内部偏移并不自动重置。[r 键](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L273)只重设 XORWOW。[左方括号](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L296)将 Sobol 恢复为 1 维，右方括号每次加 1，修改维数时[两个 Sobol 偏移归零](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L318)。
- 原窗口从启动状态依次按 `a b c [ ] ]`，先停转、选立方体和普通 Sobol，再从一维升到三维。离线页每次固定首批和起点，只改变指定条件。

### 生成器和批量大小谁先就位

[原构造函数](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L130)先调 `resetSeed()`，其中又[调用 setBatchSize](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L290)。这时 [m_pCurrent](../cpp/4_CUDA_Libraries/randomFog/rng.h#L53) 还没指向任何已选生成器，[比较](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L355)提前读取了该成员。对于主程序中的普通 `new RNG(...)`，这个值未初始化。默认维数为 1，两个批量公式碰巧都是 100000，原有数值测试看不出问题。

可用静态存储的 `static RNG rng(12345, 3, 100000);` 做确定性对照。它在构造前已被零初始化。连续取 100000 次并记录 `curandGenerateUniform` 的长度，原版默认 XORWOW 生成两批 99999 项。独立[英文 PR #518](https://github.com/NVIDIA/cuda-samples/pull/518)先指向 XORWOW，再调 `resetSeed()`，只需一批 100000 项。主动切换三维 Sobol 后仍生成 99999 项。独立主机测试用成功返回的 CUDA、cuRAND 替身隔离构造路径，Clang 18 MemorySanitizer 在原版定位到提前读取，调整顺序后通过。批量记录与数值测试另外使用真实设备及库。学习分支保留原算法。

**从仓库根目录运行。** 本例[只编译 C++ 文件](../cpp/4_CUDA_Libraries/randomFog/CMakeLists.txt#L47)，GPU 工作由 cuRAND 库提供。[构建](../cpp/4_CUDA_Libraries/randomFog/CMakeLists.txt#L41)需要能找到 CUDA Toolkit、cuRAND、OpenGL、GLU 与 GLUT。示例用 T400 的计算能力 7.5，其他设备按实际调整，已构建时只执行最后一行。

```bash
cmake -S cpp/4_CUDA_Libraries/randomFog -B build/randomFog -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
cmake --build build/randomFog --target randomFog
(cd build/randomFog && ./randomFog -qatest)
```

本次 T400、CUDA 13.2.51、cuRAND 10.4.2.51，原程序 [QA 分支](../cpp/4_CUDA_Libraries/randomFog/randomFog.cpp#L755)通过。[写出的文件](../Common/rendercheck_gl.h#L310)有 4800000 字节，按[比较函数](../Common/rendercheck_gl.h#L494)检查 1200000 个 float，不含坐标轴。与参考文件最大绝对差约 1.79 × 10⁻⁷，独立修复版的输出和原版逐字节相同。该 QA 仅覆盖默认实心球。去掉 `-qatest` 可进入图形模式，另外用 Xvfb 与软件 OpenGL 跑过原 GLUT 窗口，测试了生成器、维数和形状切换，随机数仍由 T400 生成。

离线页嵌入本次采集的样本前缀，支持最多 512 点。浏览器重算的 7 种序列配置、4 种形状共 14336 个顶点与 C++ 对照，立方体和平面坐标相同，球体与球壳的最大坐标绝对差约 1.2 × 10⁻⁷。半径直方图来自原例 20 万点的完整输出。

## 第五章按问题查源码

[10 讲选读顺序](progress.md#第五章选读顺序) · [三个可选自测](questions.md#第五章查代码时先看哪里) · [完整目录](README.md#5_domain_specific)

以下 22 例作为备查材料，可以直接从遇到的问题跳到对应函数。像素和数组下标从 0 开始。表中的数值是源码推演或由随附输入文件复算的结果，本次未编译和运行这些示例。双目匹配和纹理压缩共用 [sdkLoadPPM4ub](../Common/helper_image.h#L862)，它把 RGB 三字节扩成四字节像素，末尾补 0。

### 图像与纹理

| 什么时候翻 | 从调用处跟到关键语句 | 一次具体读写 |
| --- | --- | --- |
| SobelFilter · 邻居能复用几次 | [选择分支](../cpp/5_Domain_Specific/SobelFilter/SobelFilter_kernels.cu#L276) → [滑动窗口](../cpp/5_Domain_Specific/SobelFilter/SobelFilter_kernels.cu#L160) → [算梯度](../cpp/5_Domain_Specific/SobelFilter/SobelFilter_kernels.cu#L71) | `teapot.pgm` 的 (391,530) 得到 72。逐点路径由块 530 的线程 7 处理，分块路径由块 (1,132) 的线程 (1,2) 写 `out.w`。 |
| stereoDisparity · 两幅图怎么对齐 | [位移范围](../cpp/5_Domain_Specific/stereoDisparity/stereoDisparity.cu#L92) → [横向求和](../cpp/5_Domain_Specific/stereoDisparity/stereoDisparity_kernel.cuh#L177) → [保留最佳位移](../cpp/5_Domain_Specific/stereoDisparity/stereoDisparity_kernel.cuh#L199) | 随附双目图的 (100,100) 与右图 (93,100) 对齐时，17×17 窗的绝对差之和为 2476。位移 -7 编码为 1，写到下标 64100。 |
| bicubicTexture · 如何少发采样指令 | [按模式选纹理](../cpp/5_Domain_Specific/bicubicTexture/bicubicTexture_cuda.cu#L115) → [四行点采样](../cpp/5_Domain_Specific/bicubicTexture/bicubicTexture_kernel.cuh#L107) / [线性采样组合](../cpp/5_Domain_Specific/bicubicTexture/bicubicTexture_kernel.cuh#L153) | 同一个 4×4 邻域，普通 B 样条发出 16 次点采样，快速版发出 4 次双线性采样。 |
| bilateralFilter · 空间接近为何仍能保边 | [默认参数](../cpp/5_Domain_Specific/bilateralFilter/bilateralFilter.cpp#L84) → [权重乘积](../cpp/5_Domain_Specific/bilateralFilter/bilateral_kernel.cu#L124) | 相距 1 像素且只有红通道差 0.2 时，空间权重约 0.969，乘上颜色权重后只剩约 0.131。 |
| recursiveGaussian · 为什么要转置两次 | [两遍调度](../cpp/5_Domain_Specific/recursiveGaussian/recursiveGaussian_cuda.cu#L94) → [列内递推](../cpp/5_Domain_Specific/recursiveGaussian/recursiveGaussian_kernel.cuh#L206) | 宽 4 高 3 时第 1 行第 2 列下标为 6，转置后为 7。第二次列滤波沿原图的行前进。 |
| dxtc · 纹理压缩块存了什么 | [4×4 重排](../cpp/5_Domain_Specific/dxtc/dxtc.cu#L638) → [并行选方案](../cpp/5_Domain_Specific/dxtc/dxtc.cu#L448) → [重新打包](../cpp/5_Domain_Specific/dxtc/dxtc.cu#L421) | 每块两个 RGB565 端点加 16 个两位编号，合计 8 字节。原图 (10,5) 对应块 130 的局部编号 6。 |
| volumeFiltering · 多次处理后哪份卷最新 | [三维采样](../cpp/5_Domain_Specific/volumeFiltering/volumeFilter_kernel.cu#L65) → [换读写指针](../cpp/5_Domain_Specific/volumeFiltering/volumeFilter_kernel.cu#L118) → [选择显示输入](../cpp/5_Domain_Specific/volumeFiltering/volumeFiltering.cpp#L252) | 原始卷 → 工作卷 0 → 工作卷 1，默认两轮返回工作卷 1。当前绘制调用实际传原始卷。 |

### 变换与模拟

| 什么时候翻 | 从调用处跟到关键语句 | 一次具体读写 |
| --- | --- | --- |
| convolutionFFT2D · 频域卷积为何偏了一列 | [卷积锚点](../cpp/5_Domain_Specific/convolutionFFT2D/main.cpp#L103) → [移动小核](../cpp/5_Domain_Specific/convolutionFFT2D/convolutionFFT2D.cuh#L64) → [图像补边](../cpp/5_Domain_Specific/convolutionFFT2D/convolutionFFT2D.cuh#L103) | 卷积核 [3][4] 移到变换平面 [0][0]。相邻的 [3][3] 移到 [0][2047]，对应列偏移 -1。 |
| dwtHaar1D · 归约时还想保留差值 | [分层启动](../cpp/5_Domain_Specific/dwtHaar1D/dwtHaar1D.cu#L245) → [首层系数](../cpp/5_Domain_Specific/dwtHaar1D/dwtHaar1D_kernel.cuh#L164) | `signal.dat` 前两项的差除以 √2 约为 0.508403，写在 `od[2048]`。和除以 √2 约为 0.835282，供下一层读取。 |
| fastWalshTransform · 异或卷积和普通卷积有何区别 | [CPU 下标](../cpp/5_Domain_Specific/fastWalshTransform/fastWalshTransform_gold.cpp#L98) → [大跨度与块内收尾](../cpp/5_Domain_Specific/fastWalshTransform/fastWalshTransform_kernel.cuh#L162) | 输出 5 配核系数 3，取数据元素 `5 ^ 3 = 6`。默认 6 轮大跨度蝶形后剩 4096 段，每段 2048 项。 |
| nbody · 所有目标都需要同一批源数据 | [按设备分段](../cpp/5_Domain_Specific/nbody/bodysystemcuda.cu#L254) → [分批装载](../cpp/5_Domain_Specific/nbody/bodysystemcuda.cu#L147) → [更新状态](../cpp/5_Domain_Specific/nbody/bodysystemcuda.cu#L212) | 每块 256 线程时，块 1 的线程 3 在单卡上更新目标 259，前两轮分别帮全块搬源 3 和 259。 |
| FDTD3d · 如何复用三维邻域 | [按时间步启动](../cpp/5_Domain_Specific/FDTD3d/src/FDTD3dGPU.cu#L190) → [滑动窗口](../cpp/5_Domain_Specific/FDTD3d/inc/FDTD3dGPUKernel.cuh#L113) → [合并邻居](../cpp/5_Domain_Specific/FDTD3d/inc/FDTD3dGPUKernel.cuh#L164) | 半径 4 的轴向模板只取 25 项。z 方向前后各 4 项归线程私有，x、y 邻居用共享平面。 |
| Mandelbrot · 每个像素迭代次数不同 | [选精度](../cpp/5_Domain_Specific/Mandelbrot/Mandelbrot_cuda.cu#L393) → [检查逃逸](../cpp/5_Domain_Specific/Mandelbrot/Mandelbrot_kernel.cuh#L192) → [更新颜色](../cpp/5_Domain_Specific/Mandelbrot/Mandelbrot_cuda.cu#L75) | `c=(1.5,0)` 的实部依次为 0、1.5、3.75。预算 512 时第三次检查返回 509，着色计数为 3。 |
| fluidsGL · 512、514、257 为什么都能表示一行 | [一帧四步](../cpp/5_Domain_Specific/fluidsGL/fluidsGL.cpp#L120) → [实数行](../cpp/5_Domain_Specific/fluidsGL/fluidsGL_kernels.cu#L150) → [复数行](../cpp/5_Domain_Specific/fluidsGL/fluidsGL_kernels.cu#L191) | 512 个实数格点，原地 FFT 的存储按 514 个 float 或 257 个复数跨行。归一化仍按 512²。 |
| smokeParticles · 半透明粒子怎样改变绘制顺序 | [计算排序键](../cpp/5_Domain_Specific/smokeParticles/particles_kernel_device.cuh#L124) → [排序编号](../cpp/5_Domain_Specific/smokeParticles/ParticleSystem_cuda.cu#L164) → [按索引绘制](../cpp/5_Domain_Specific/smokeParticles/SmokeRenderer.cpp#L139) | 投影为 2、5、1，取负后升序排列得到编号 1、0、2。坐标和速度无需跟着重排。 |

### 批量计算与采样

| 什么时候翻 | 从调用处跟到关键语句 | 一次具体读写 |
| --- | --- | --- |
| BlackScholes · 一个线程处理几组输入 | [启动参数](../cpp/5_Domain_Specific/BlackScholes/BlackScholes.cu#L156) → [计算组号](../cpp/5_Domain_Specific/BlackScholes/BlackScholes_kernel.cuh#L101) → [打包写回](../cpp/5_Domain_Specific/BlackScholes/BlackScholes_kernel.cuh#L124) | 块 1 的线程 3 处理第 131 对，即标量下标 262 和 263。每组各出 Call 和 Put 两个值，[误差检查](../cpp/5_Domain_Specific/BlackScholes/BlackScholes.cu#L209)只比较 Call。 |
| binomialOptions · 分段递推如何取到右邻居 | [CPU 逐层覆盖](../cpp/5_Domain_Specific/binomialOptions/binomialOptions_gold.cpp#L123) → [块内交换](../cpp/5_Domain_Specific/binomialOptions/binomialOptions_kernel.cu#L113) | 一个块处理一棵 2048 步的树。线程 3 保存末层的 48～63，要从线程 4 取第 64 项。两个屏障分别保证写完再读、读完再复用。 |
| MonteCarloMultiGPU · 多卡按什么切任务 | [分配输入](../cpp/5_Domain_Specific/MonteCarloMultiGPU/MonteCarloMultiGPU.cpp#L362) → [取样](../cpp/5_Domain_Specific/MonteCarloMultiGPU/MonteCarlo_kernel.cu#L122) → [合并统计量](../cpp/5_Domain_Specific/MonteCarloMultiGPU/MonteCarlo_reduction.cuh#L74) | 10 份输入分给 3 张卡，各得 4、3、3 份。每份 262144 个样本，256 个线程各取 1024 个。块内统计和与平方和，[CPU 再算均值和区间半宽](../cpp/5_Domain_Specific/MonteCarloMultiGPU/MonteCarlo_kernel.cu#L178)。 |
| SobolQRNG · 如何直接算第 2 号点 | [方向表](../cpp/5_Domain_Specific/SobolQRNG/sobol_gold.cpp#L113) → [格雷码](../cpp/5_Domain_Specific/SobolQRNG/sobol_gpu.cu#L102) → [输出](../cpp/5_Domain_Specific/SobolQRNG/sobol_gpu.cu#L125) | 8 个三维点按维度存放，读 2、10、18 得 (0.75,0.25,0.25)。换成 [randomFog 的批长](#三维-sobol-的点-2-在哪)会改变下标。 |
| quasirandomGenerator · 两段测试是否串联 | [选第 0、2 位](../cpp/5_Domain_Specific/quasirandomGenerator/quasirandomGenerator_kernel.cu#L61) → [第二段传空指针](../cpp/5_Domain_Specific/quasirandomGenerator/quasirandomGenerator.cpp#L147) → [重新产生输入](../cpp/5_Domain_Specific/quasirandomGenerator/quasirandomGenerator_kernel.cu#L175) | 第一段编号 5 在第 2 维写下标 2097157。第二段复用输出空间，自己取 1365、2730、4095 等整数做逆累积分布测试。 |

### D3D11 的两种资源交接

第 7 讲选 [simpleD3D12](../cpp/5_Domain_Specific/simpleD3D12/simpleD3D12.cpp)。碰到 D3D11 项目时，先看要共享的是顶点还是纹理，再选下面的一行。

| 什么时候翻 | 从调用处跟到关键语句 | 一次具体读写 |
| --- | --- | --- |
| simpleD3D11 · 长期映射一份顶点缓冲 | [首帧](../cpp/5_Domain_Specific/simpleD3D11/simpleD3D11.cpp#L634) → [CUDA 等待](../cpp/5_Domain_Specific/simpleD3D11/sinewave_cuda.cu#L140) → [D3D11 获取并绘制](../cpp/5_Domain_Specific/simpleD3D11/simpleD3D11.cpp#L569) | 初始键 0，CUDA 取得后写顶点并发布 1。D3D11 等 1、绘制、发布 2。下一轮 CUDA 等 2。按 [DXGI 的键匹配规则](https://learn.microsoft.com/en-us/windows/win32/api/dxgi/nf-dxgi-idxgikeyedmutex-acquiresync)判断何时能接手。 |
| simpleD3D11Texture · 每帧映射纹理 | [映射和解除映射](../cpp/5_Domain_Specific/simpleD3D11Texture/simpleD3D11Texture.cpp#L1222) → [二维拷贝](../cpp/5_Domain_Specific/simpleD3D11Texture/simpleD3D11Texture.cpp#L974) / [三维寻址](../cpp/5_Domain_Specific/simpleD3D11Texture/texture_3d.cu#L60) / [立方体选面](../cpp/5_Domain_Specific/simpleD3D11Texture/simpleD3D11Texture.cpp#L1024) | 临时线性缓冲里的体素 (3,2,1) 位于字节 16908。核函数写临时区，GPU 再复制到映射数组。按 [CUDA 的图形映射规则](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__INTEROP.html)解除映射，再让 D3D11 绘制。 |

### 读示例时容易忽略的三个条件

下面只追踪当前分支的实参和执行顺序，尚未在 GPU 上复现相关现象。原算法保持不变。

- **双边滤波的第一轮读谁？** [初始化](../cpp/5_Domain_Specific/bilateralFilter/bilateral_kernel.cu#L143)只上传了原图。默认一轮读取原图。设两轮时，[选择输入](../cpp/5_Domain_Specific/bilateralFilter/bilateral_kernel.cu#L262)看的是总轮数，第一轮就选临时图。程序在这次计算之后才[拷贝到临时图](../cpp/5_Domain_Specific/bilateralFilter/bilateral_kernel.cu#L276)，首次多轮处理时要核实首轮输入。
- **做了体滤波，显示的就是结果吗？** [返回的工作卷](../cpp/5_Domain_Specific/volumeFiltering/volumeFiltering.cpp#L216)只存入局部变量。[窗口](../cpp/5_Domain_Specific/volumeFiltering/volumeFiltering.cpp#L252)和[文件校验](../cpp/5_Domain_Specific/volumeFiltering/volumeFiltering.cpp#L670)都传原始卷。另有一处坐标问题，[纹理启用了归一化坐标和 Wrap](../cpp/5_Domain_Specific/volumeFiltering/volume.cpp#L79)，[滤波却传整数坐标](../cpp/5_Domain_Specific/volumeFiltering/volumeFilter_kernel.cu#L67)。按 [CUDA 的纹理寻址规则](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#texture-memory)，3 和 4 绕回后都是 0。宽 32 时，第 3、4 列中心应分别用 3.5/32 和 4.5/32 访问。
- **顶点写了颜色，着色器就能收到吗？** [输入布局](../cpp/5_Domain_Specific/simpleD3D11/simpleD3D11.cpp#L507)给 COLOR 选了槽 1、字节偏移 12，[绘制前](../cpp/5_Domain_Specific/simpleD3D11/simpleD3D11.cpp#L573)只绑定槽 0。按 [D3D11 输入元素的定义](https://learn.microsoft.com/en-us/windows/win32/api/d3d11/ns-d3d11-d3d11_input_element_desc)，先选缓冲槽，再应用元素偏移。排查时两处都要看。

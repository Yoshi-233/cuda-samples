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
| 哪些 lane 投了真？总共多少个？ | `__ballot_sync` 生成位图，`__popc` 数其中的 1 | [reduce7 选出参与者](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L499) 和 [按象限计数](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L348) |
| 怎样拿到同组另一个线程手里的值？ | `__shfl_sync` 指定来源，`__shfl_down_sync` 按距离取值 | [取 3 号线程的 103](simpleVoteIntrinsics.md#投票和内存同步) 和 [warpReduceSum](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L75) |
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

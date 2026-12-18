# simpleVoteIntrinsics 详解

[示例索引](README.md#0_introduction) · [学习进度](progress.md) · [自测题](questions.md#warp-投票) · [四个应用场景](#四个应用场景)

**32 号线程投了假票，为什么它会写出 1？** 因为 `input[32]` 表示一个线程的输入，`result[32]` 保存这个线程收到的集体结论。第二个 warp 中还有 33 号等线程投了真票。

先看 [main](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L274) 的调用，再在下面两张表里查对应下标。示例正常运行时只给出各项校验的 `OK`，不逐个打印数组。表中的中间结果是在 T400 上用临时程序读取并核对的，0 表示假，1 表示真。

<details>
<summary>在 VS Code 里看三次拷回的真实数据</summary>

从仓库根目录构建带有主机调试信息的版本。先确保 `cmake` 和 `nvcc` 在命令行可用。

```bash
cmake -S cpp/0_Introduction/simpleVoteIntrinsics -B build/simpleVoteIntrinsics-debug \
    -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_BUILD_TYPE=Debug
cmake --build build/simpleVoteIntrinsics-debug --parallel 2
```

用 C++ 调试器启动 `build/simpleVoteIntrinsics-debug/simpleVoteIntrinsics`，将断点放在三次 `checkResults...` 调用处。此时前一条从 GPU 拷回 CPU 的操作已完成，可以在“监视”窗口直接输入下表中的表达式。本机用 GDB 在这三处断点核对过结果。

| 停在哪里 | 监视表达式 | 依次看到 |
| --- | --- | --- |
| [第一次校验前](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L345) | `h_input[32]`、`h_input[33]`、`h_result[32]`、`h_result[33]` | 0、33、1、1 |
| [第二次校验前](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L366) | `h_result[32]`、`h_result[33]` | 0、0 |
| [第三次校验前](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L393) | `hinfo[150]`、`hinfo[151]`、`hinfo[152]` | true、true、false |

</details>

## 谁跟谁投票

本例每次只启动一个一维 block。对其中一个线程，`threadIdx.x / 32` 得到块内 warp 编号，`threadIdx.x % 32` 得到组内位置 lane。换到下一个 block，编号重新从 0 开始。

- **前两个测试**各有 128 个线程。100 号在 warp 3 的 lane 4，投票范围为 96～127。即使 95 号投假也影响不到它。
- **第三个测试**只有 96 个线程，最后一个是 95 号。这里没有 100 号。
- **对照矩阵乘法**，二维块的线性编号是 `threadIdx.y * blockDim.x + threadIdx.x`。32 × 32 的块中，坐标 `(4, 3)` 对应 100 号。块宽改为 16 时，同一个 warp 就跨两行。

`__any_sync(mask, predicate)` 问“至少一个为真吗”，`__all_sync(mask, predicate)` 问“所有人都为真吗”。每个参与者提供一个整数，0 为假，非零为真。指令将同一个结果交给每个参与者。接口保证真时返回非零，本例得到 1。

| `mask` | 选中的 lane | 在包含 100 号线程的 warp 中对应哪些线程 |
| --- | --- | --- |
| `0xffffffffu` | 0～31 | 96～127 |
| `0x0000ffffu` | 0～15 | 96～111 |
| `0xffff0000u` | 16～31 | 112～127 |
| `0x0000000fu` | 0～3 | 96～99 |

**掩码描述参与者，条件描述这一票。** 每个调用者自己的位必须为 1，被选中且尚未退出的线程都要用相同掩码参加这次调用。部分掩码还要配合同样的调用范围。不要把全掩码投票放进只有非零输入才进入的分支，否则还在执行的零输入线程就缺席了。[NVIDIA 的投票接口说明](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-vote-functions)和[掩码约束](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-sync-intrinsic-constraints)给出了完整规则。

## 前两项测试共用一份输入

[genVoteTestPattern](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L81) 在 CPU 填 128 个 `unsigned int`。第二段循环从 `2 × 128 / 8 = 32` 开始，到 `4 × 128 / 8 = 64` 之前结束。`i & 0x01` 取最低位，奇数得 1，偶数得 0。第三段将三目运算符的两个分支交换。

| 线程范围 | CPU 生成的输入 | 真票数 | [第一次 any](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh#L60) | [第二次 all](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh#L93) |
| --- | --- | ---: | --- | --- |
| 0～31 | 全 0 | 0 | 32 个 0 | 32 个 0 |
| 32～63 | 0、33、0、35、…、0、63 | 16 | 32 个 1 | 32 个 0 |
| 64～95 | 64、0、66、0、…、94、0 | 16 | 32 个 1 | 32 个 0 |
| 96～127 | 全为 `0xffffffff` | 32 | 32 个 1 | 32 个 1 |

同一个 `0xffffffff` 放在第一个参数里，32 位分别选中 32 个 lane。作为 `input[100]` 传到第二个参数时，整个数只算 100 号的一张真票。

[申请内存](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L313)时，`h_input`、`h_result`、`d_input`、`d_result` 每份是 `128 × 4 = 512` 字节。输入只拷到 GPU 一次。两个核函数依次把结果写入同一个 `d_result`，每次拷回 `h_result` 后立即校验。比如下标 33 第一次是 1，第二次变为 0，两次都正确。

### CPU 如何判定通过

[checkErrors1](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L120) 要求和为 0，[checkErrors2](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L143) 要求和为 32。两者都检查左闭右开的区间 `[start, end)`，只对输出求和。它们假设每段恰好 32 个元素，每个结果为 0 或 1。

| 校验函数 | 第 0 组 | 第 1 组 | 第 2 组 | 第 3 组 | 返回值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [checkResultsVoteAnyKernel1](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L167) 的实测和 | 0 | 32 | 32 | 32 | 0 |
| [checkResultsVoteAllKernel2](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L195) 的实测和 | 0 | 0 | 0 | 32 | 0 |

第一次共 96 个 1，第二次共 32 个 1。两个校验函数都返回 0，表示没有检查失败的组。假设把第一次结果的 `h_result[32]` 和 `h_result[33]` 同时改成 0，第 1 组的和从 32 降为 30，`checkErrors2` 只返回 1。再改错另一组，才会累计到 2。

## 第三项测试每个线程写三列

[启动和初始化](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L376)用到的两个 3 分别代表 3 个 warp 和每个线程 3 列结果。共 `32 × 3 × 3 = 288` 个 `bool`。[VoteAnyKernel3](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh#L117) 用 `tx >= 48` 代替数组输入。`info + tx * 3` 定位行首，和二维数组按行展开的算法相同。若改用 `info + tx`，0 号和 1 号就会同时写下标 1、2。

| 线程范围 | 其中一个线程的结果位置 | any | 自己 | all |
| --- | --- | ---: | ---: | ---: |
| 0～31 | 31 号对应 `info[93..95]` | 0 | 0 | 0 |
| 32～47 | 32 号对应 `info[96..98]` | 1 | 0 | 0 |
| 48～63 | 50 号对应 `info[150..152]` | 1 | 1 | 0 |
| 64～95 | 64 号对应 `info[192..194]` | 1 | 1 | 1 |

只有最后一个 warp 进入写入第三列的 `if`。其余行的第三列靠主机 `calloc` 清零后拷到设备上来保证初值。单独调用 `cudaMalloc` 不保证这个值。

[checkResultsVoteAnyKernel3](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L232) 收到 `size = 96`，遍历 `i = 0～287`。用 `i / 3` 能看出是哪一行，用 `i % 3` 决定检查哪一列。

| 余数 | 对照 50 号线程 | 判断式代入 | 该列首个真值下标 | 整列真值数 |
| ---: | --- | --- | --- | ---: |
| 0 | `hinfo[150]` | `150 >= 96` 成立 | `32 × 3 + 0 = 96` | 64 |
| 1 | `hinfo[151]` | `151 >= 144` 成立 | `48 × 3 + 1 = 145` | 48 |
| 2 | `hinfo[152]` | `152 >= 192` 不成立 | `64 × 3 + 2 = 194` | 32 |

三个比较的阈值 96、144、192 是相应线程的行首。只有余数为 1 才会检查第二列，所以 `i = 144` 不会被当作第二列。第三项按格子计错，错两个元素就返回 2。三项都通过时 `error_count = {0, 0, 0}`，释放缓冲区后程序以 `EXIT_SUCCESS` 退出。

## 四个应用场景

先问一句，下一步是由一个线程自己的数据决定，还是要根据同组其他线程的情况决定？只处理当前像素时通常一个 `if` 就够了。需要集体决定时再考虑投票。下列代码是独立的教学核函数，包含 `<cuda_runtime.h>` 后可用 `nvcc` 编译。它们不改变 NVIDIA 示例的输出。

以下使用一维网格、完整的 32 线程 warp。第 1、3、4 个例子让 `blockDim.x` 为 32 的整数倍，启动足够的线程覆盖 `n` 个元素。尾部超出 `n` 的线程仍执行投票，用条件保护数组访问。用求值短路的 `&&` 或条件表达式，可以让这些线程不读越界地址。

### 图像分割时标记全背景和全前景

把分割结果中 0 看作背景，非零看作前景。希望每 32 个连续像素只输出一个分类，0 表示全背景，1 表示混合，2 表示全前景。给 `state` 分配 `(n + 31) / 32` 个元素。如果需要按图像行分组，要在每行起点重新划分，避免一组跨过行尾。

```cpp
__global__ void classifyMask(const unsigned char *pixels, int n, unsigned char *state)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = i < n;
    bool foreground = valid && pixels[i] != 0;

    bool any = __any_sync(0xffffffffu, foreground);
    bool all = __all_sync(0xffffffffu, !valid || foreground);

    if (threadIdx.x % 32 == 0 && valid) {
        state[i / 32] = !any ? 0 : (all ? 2 : 1);
    }
}
```

先让所有线程投票，再由 lane 0 写一次。把前两项测试的四组输入按“非零为前景”转换成 0 和 255，四组输出依次是 `[0, 1, 1, 2]`。后续只对混合组做组内边界查找时，可以跳过两端的纯色组。如果算法还要比较相邻组的像素，就要另外处理组与组之间的边界。

**最后一组只有 3 个有效像素且全是前景时会怎样？** 多出来的 29 个线程给 any 提供假，给 all 提供真。这样它们不会改变 3 个有效像素的结论。若把第二个条件写成 `foreground`，这 29 张假票会把全前景误判成混合组。

### 让一个 warp 分批处理 35 个点

仓库中的 [cdpQuadtree](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L340) 用 `tile32.any` 决定是否继续，用 `is_active` 保护单点读取，再用 `tile32.ballot` 和 `__popc` 统计落入各象限的点数。这里缩小到一个 warp，以原点为中心，只统计左上区域，启动 `countTopLeft<<<1, 32>>>(points, 35, counts)`。输出需要两个整数。

```cpp
__global__ void countTopLeft(const float2 *points, int n, int *counts)
{
    int lane = threadIdx.x;
    for (int i = lane; __any_sync(0xffffffffu, i < n); i += 32) {
        bool hit = i < n && points[i].x < 0 && points[i].y >= 0;
        unsigned votes = __ballot_sync(0xffffffffu, hit);
        if (lane == 0) {
            counts[i / 32] = __popc(votes);
        }
    }
}
```

令偶数下标的点是 `(-1, 1)`，奇数下标的点是 `(1, 1)`。最低位对应 lane 0。

| 进入循环前 | 候选下标 | 有效点数 | any 还有任务 | 命中的位图 | 写出的个数 |
| --- | --- | ---: | ---: | --- | ---: |
| 第 1 次判断 | 0～31 | 32 | 1 | `0x55555555` | 16 |
| 第 2 次判断 | 32～63 | 3 | 1 | `0x00000005` | 2 |
| 第 3 次判断 | 64～95 | 0 | 0 | 不进入循环 | 无写入 |

第二轮只有 lane 0、1、2 读内存，其余 29 个线程仍然参加集体操作。点 32 和 34 命中，对应 lane 0 和 2。位图是 `(1u << 0) | (1u << 2) = 5`，二进制含两个 1，所以第二个计数是 2。若把循环条件改成每个线程各自判断 `i < n`，就不能在这段循环里原样使用全掩码投票。

`__any_sync` 回答“有没有”，`__ballot_sync` 返回“哪些 lane”，[__popc](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__INT.html) 在一个线程内数位图里有几个 1。可以在 [点的重新排列](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L453) 看到同一张位图怎样用来计算写入位置。

### 检测推理输出的 NaN 和无穷大

假设只关心整个输出有没有异常。启动前把设备端的一个 `int` 用 `cudaMemset(errorFlag, 0, sizeof(int))` 清零。检测完成后把它拷回 CPU，0 表示未发现异常，1 表示至少一处异常。

```cpp
__global__ void flagNonFinite(const float *output, int n, int *errorFlag)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool bad = i < n && !isfinite(output[i]);
    bool hasError = __any_sync(0xffffffffu, bad);
    if (threadIdx.x % 32 == 0 && hasError) {
        atomicExch(errorFlag, 1);
    }
}
```

一个 warp 里有 20 个异常时，逐个上报会有 20 个线程请求原子写。投票后只让 lane 0 请求一次，即使 lane 0 自己读到的是正常值。不同 warp 仍可能同时写同一个标志，所以保留原子操作。若需要异常**数量**，可以让所有线程先执行 `__ballot_sync`，再让 lane 0 对位图做 `__popc`，用 `atomicAdd` 累加组内数量。是否更快取决于异常密度和后续工作，原子请求减少多少不能直接换算成加速比。

### 全组收敛后停止迭代

用“每一步把非负误差减半”模拟迭代过程，阈值设为 `1e-5f`。给每个 warp 留一个 `steps` 元素，记录它实际运行的轮数。已完成的线程停止更新误差，但仍须参与循环开头的投票。

```cpp
__global__ void halveErrors(float *errors, int n, int *steps)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float e = i < n ? errors[i] : 0.0f;
    int round = 0;
    while (round < 1000) {
        bool finished = e < 1e-5f;
        if (__all_sync(0xffffffffu, finished)) break;
        if (!finished) e *= 0.5f;
        ++round;
    }
    if (i < n) errors[i] = e;
    if (threadIdx.x % 32 == 0 && i < n) steps[i / 32] = round;
}
```

让 0～30 号线程的初值为 1，31 号为 `262144 = 2^18`。前 31 个线程在第 17 轮达到要求，最后一个要到第 35 轮。第 18～35 轮中只有最后一个线程继续减半，整个 warp 仍一起检查停止条件。若每个线程只关心自己的最终结果，也没有任何后续组内操作，可以直接独立迭代。

## 投票和内存同步

`__any_sync` 和 `__all_sync` 会等参与者到达投票点，但不保证其他内存访问的顺序。通过共享内存交换数据时，同一 warp 可以用 `__syncwarp`，跨 warp 的块内协作要用适当的块级同步，例如 `matrixMul` 的两次 `__syncthreads()`。

用 `compareBroadcast<<<1, 32>>>(fromShared, fromLane)` 比较两种办法。两个输出数组各留 32 个整数。每个线程都要得到 3 号线程手里的值 103。

```cpp
__global__ void compareBroadcast(int *fromShared, int *fromLane)
{
    __shared__ int cache[32];
    int lane = threadIdx.x;
    int value = 100 + lane;

    cache[lane] = value;
    __syncwarp(0xffffffffu);
    fromShared[lane] = cache[3];

    fromLane[lane] = __shfl_sync(0xffffffffu, value, 3);
}
```

第一种写法要等共享内存写好。第二种直接从指定 lane 取值，所有参与者都执行同一次 shuffle。对照 [cdpQuadtree 中的 tile32.shfl](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu#L349)，以及 [reduction 中的 __shfl_down_sync](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L101)，后者按相对距离取值来分轮求和。[NVIDIA 的 Warp 函数说明](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-functions)列出了各个操作的适用范围。

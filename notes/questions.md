# CUDA 问题与自测

[学习进度](progress.md) · [知识笔记](knowledge.md) · [示例索引](README.md)

## 待解问题

目前没有明确遗留的问题。新增时记下具体函数、输入值和卡住的那一步。讲清楚后，把结论放进知识笔记，在本页留一个链接。

## Warp 投票

先看 [VoteAnyKernel1](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh#L41) 和 [VoteAllKernel2](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh#L53)。同一个 warp 里，32 号线程读到 0，33 号读到 33。这两个线程分别会把什么写进 `result[tx]`？

<details>
<summary>核对前两项测试</summary>

这里把 0 当成假，非零当成真。32～63 号线程中，偶数号输入都是 0，奇数号输入都是非零。只看 32 号和 33 号就能确定这个 warp 既有假也有真。第一个核函数问“有没有一个为真”，所以两个线程都写入 1。第二个核函数问“是否全部为真”，所以两个线程都写入 0。[输入数据生成位置](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L56)

示例默认只打印每项测试是否通过。下表是在 T400 上用临时测试程序调用原核函数后读到的值。

| `tx` | `input[tx]` | 第一个核函数的 `result[tx]` | 第二个核函数的 `result[tx]` |
| --- | --- | --- | --- |
| 32 | 0 | 1 | 0 |
| 33 | 33 | 1 | 0 |

</details>

再看 [VoteAnyKernel3](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh#L63)。

核函数用 96 个线程组成 3 个 warp，每个 warp 有 32 个线程。每个线程判断 `tx >= 48`。同一个 warp 内的 32 号和 50 号线程，各自的判断、`__any_sync` 和 `__all_sync` 各是什么？如果 32 号线程自己的条件为假，它为什么还能收到真的投票结果？

<details>
<summary>展开核对 32 号和 50 号线程</summary>

它们都在第二个 warp，编号范围是 32～63。32～47 号共 16 个线程条件为假，48～63 号共 16 个线程条件为真。示例用掩码 `0xffffffff` 让这个 warp 的全部 32 个线程参与。

| 线程 | 自己的条件 | 至少一个为真 `__any_sync` | 全部为真 `__all_sync` |
| --- | --- | --- | --- |
| 32 号 | 假 | 真 | 假 |
| 50 号 | 真 | 真 | 假 |

再对照源码的写入顺序。每个线程占 3 个位置，依次记录 any、自身条件、all。因此 32 号线程对应 `info[96..98]`，内容为真、假、假。50 号线程对应 `info[150..152]`，内容为真、真、假。主机先把结果缓冲区清零，核函数只在 all 为真时写入第三个位置。[主机端初始化与启动](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L260)

</details>

## 已讨论的问题

| 想回顾什么 | 推导和代码 |
| --- | --- |
| `cudaMallocManaged` 的数据在哪里？为什么 `cudaMalloc` 要传 `&d_A`？ | [内存分配与指针](knowledge.md#主机内存与显存) |
| 算 `C[39][35]` 时，A、B 两个起点为什么都不为 0？ | [跟踪一个线程](knowledge.md#一个线程怎样算出矩阵乘积) |
| 每个线程都按顺序执行循环，为什么还要同步两次？ | [共享数组的读写顺序](knowledge.md#两次同步各在等什么) |
| 同一流、跨流、CPU 读取结果分别要等谁？ | [流与事件](knowledge.md#流与事件) |
| 连续算 300 次的时间怎样换成 GFLOP/s？ | [计时和换算](knowledge.md#矩阵乘法计时) |

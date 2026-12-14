# CUDA 学习进度

[示例索引](README.md) · [知识笔记](knowledge.md) · [问题与自测](questions.md) · [给 AI 的说明](../AGENTS.md)

## 下次从这里开始

**2026-12-14 · 建议从 [simpleVote_kernel.cuh 的 VoteAnyKernel1](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh#L41) 继续。** 先看主机端的 [genVoteTestPattern](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L56)。前两项测试各启动 128 个线程，第二个 warp 中 `input[32] = 0`，`input[33] = 33`。这两个线程执行 `__any_sync(mask, input[tx])` 后各得到什么？再对照 [VoteAllKernel2](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh#L53) 看结果怎么变。

**接着只看一个 warp。** 在 [VoteAnyKernel3](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh#L63) 中跟踪 32～63 号线程。条件为 `tx >= 48` 时，32 号线程自己判断为假，它收到的 `__any_sync` 投票结果会是什么？[先想一想，再核对推导](questions.md#warp-投票)

上一份带注释的示例是 `simpleCooperativeGroups`。需要回顾组内编号和同步范围时，沿着 [20 号线程的例子](knowledge.md#协作组和归约) 看一轮数据交接。

## 已有记录

| 进度依据 | 示例和内容 |
| --- | --- |
| 已逐步讨论并加注释 | [vectorAdd](../cpp/0_Introduction/vectorAdd/vectorAdd.cu) 的线程下标、统一内存和 CPU 校验。[matrixMul](../cpp/0_Introduction/matrixMul/matrixMul.cu) 的分块点积、两次同步、流、事件和吞吐量。 |
| 已有异步执行注释 | [asyncAPI](../cpp/0_Introduction/asyncAPI/asyncAPI.cu) 的事件轮询、[simpleMultiCopy](../cpp/0_Introduction/simpleMultiCopy/simpleMultiCopy.cu) 的多流轮换、[simpleCallback](../cpp/0_Introduction/simpleCallback/simpleCallback.cu) 的主机回调。 |
| 已有内存注释 | [simpleZeroCopy](../cpp/0_Introduction/simpleZeroCopy/simpleZeroCopy.cu) 的主机内存映射、[UnifiedMemoryStreams](../cpp/0_Introduction/UnifiedMemoryStreams/UnifiedMemoryStreams.cu) 的统一内存和多线程任务分配。 |
| 已有并发与协作注释 | [simpleAtomicIntrinsics](../cpp/0_Introduction/simpleAtomicIntrinsics/simpleAtomicIntrinsics.cu) 的原子操作和 CAS、[systemWideAtomics](../cpp/0_Introduction/systemWideAtomics/systemWideAtomics.cu) 的 CPU/GPU 并发更新、[simpleCooperativeGroups](../cpp/0_Introduction/simpleCooperativeGroups/simpleCooperativeGroups.cu) 的分组归约。 |
| 可穿插复习 | [reduction](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L104) 和 [simpleStreams](../cpp/0_Introduction/simpleStreams/simpleStreams.cu) 已在 T400 运行过。可对照组内归约和流间依赖再读。 |

## 最近的运行验证

在 NVIDIA T400（计算能力 7.5）上使用 CUDA 13.2 编译。下面两条命令从仓库根目录运行。

| 命令 | 实际输出 |
| --- | --- |
| `./build/simpleCooperativeGroups/simpleCooperativeGroups` | 整块求和得到 2016，四个小组分别得到 120。 |
| `./build/simpleVoteIntrinsics/simpleVoteIntrinsics` | 三项投票测试均输出 `OK`。 |

首次在一台机器上运行时，先构建示例。下面的 Bash 命令使用 CMake 3.24 或更高版本，在有可见 GPU 的机器上用 `native` 选择当前架构。先让 `cmake` 和 `nvcc` 在命令行可用。

```bash
for sample in simpleCooperativeGroups simpleVoteIntrinsics; do
    cmake -S "cpp/0_Introduction/$sample" -B "build/$sample" -DCMAKE_CUDA_ARCHITECTURES=native || break
    cmake --build "build/$sample" --parallel 2 || break
done
```

## 换电脑时怎么接上

1. 在已克隆的仓库里运行 `git status --short --branch`。保存好本地工作后，执行 `git switch notes-zh`，再执行 `git pull --ff-only origin notes-zh`。首次克隆可直接用 `git clone -b notes-zh https://github.com/Yoshi-233/cuda-samples.git`。
2. 在仓库根目录打开 AI。可以直接说“读 AGENTS.md 和 notes/progress.md，从上次的位置继续，一次讲一个问题”。这句话也适用于需要手动指定上下文的工具。
3. 学完时说“记录今天的进度、知识点和未解决的问题，把本次笔记和注释推到 notes-zh”。下一台机器拉取后就能接上。

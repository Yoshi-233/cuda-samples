# CUDA 学习进度

[示例索引](README.md) · [知识笔记](knowledge.md) · [问题与自测](questions.md) · [给 AI 的说明](../AGENTS.md)

## 下次从这里开始

**2026-12-14 · 已读到 [simpleVoteIntrinsics 的第三项校验](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L232) 和 [main 的返回值](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L409)。** 学习者已确认理解 `.cuh` 中的三个核函数。随后讨论了输入生成、CPU 校验和实际用途。回顾时可以直接查 [50 号线程的三个值](simpleVoteIntrinsics.md#第三项测试每个线程写三列) 和 [四个应用场景](simpleVoteIntrinsics.md#四个应用场景)。

沿用 [示例索引](README.md#0_introduction) 的顺序。下一份是 [simpleAWBarrier 的 reduceBlockData](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L46)。先追踪各个 warp 的 lane 0 把部分和写到 `tmp` 的哪个位置，然后看 [barrier.arrive() 和 barrier.wait()](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L61)。第一个 warp 要读其他 warp 的部分和，为什么单个 warp 内的投票无法保证这些数据已经写好？

## 已有记录

| 进度依据 | 示例和内容 |
| --- | --- |
| 已逐步讨论并加注释 | [vectorAdd](../cpp/0_Introduction/vectorAdd/vectorAdd.cu) 的线程下标、统一内存和 CPU 校验。[matrixMul](../cpp/0_Introduction/matrixMul/matrixMul.cu) 的分块点积、两次同步、流、事件和吞吐量。 |
| 已有异步执行注释 | [asyncAPI](../cpp/0_Introduction/asyncAPI/asyncAPI.cu) 的事件轮询、[simpleMultiCopy](../cpp/0_Introduction/simpleMultiCopy/simpleMultiCopy.cu) 的多流轮换、[simpleCallback](../cpp/0_Introduction/simpleCallback/simpleCallback.cu) 的主机回调。 |
| 已有内存注释 | [simpleZeroCopy](../cpp/0_Introduction/simpleZeroCopy/simpleZeroCopy.cu) 的主机内存映射、[UnifiedMemoryStreams](../cpp/0_Introduction/UnifiedMemoryStreams/UnifiedMemoryStreams.cu) 的统一内存和多线程任务分配。 |
| 已有并发与协作注释 | [simpleAtomicIntrinsics](../cpp/0_Introduction/simpleAtomicIntrinsics/simpleAtomicIntrinsics.cu) 的原子操作和 CAS、[systemWideAtomics](../cpp/0_Introduction/systemWideAtomics/systemWideAtomics.cu) 的 CPU/GPU 并发更新、[simpleCooperativeGroups](../cpp/0_Introduction/simpleCooperativeGroups/simpleCooperativeGroups.cu) 的分组归约。 |
| 已讨论并加注释 | [simpleVoteIntrinsics](simpleVoteIntrinsics.md) 的掩码、组内投票、`tx * 3` 和 `i % 3`、四组输入及三次 CPU 校验。[问题与自测](questions.md#warp-投票) 有折叠答案。 |
| 可穿插复习 | [reduction](../cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L104) 和 [simpleStreams](../cpp/0_Introduction/simpleStreams/simpleStreams.cu) 已在 T400 运行过。可对照组内归约和流间依赖再读。 |

## 最近的运行验证

在 NVIDIA T400（计算能力 7.5）上使用 CUDA 13.2 编译。下面的命令从仓库根目录运行。后续示例的运行结果仅用于确认本机可以执行。

| 命令 | 实际输出 |
| --- | --- |
| `./build/simpleCooperativeGroups/simpleCooperativeGroups` | 整块求和得到 2016，四个小组分别得到 120。 |
| `./build/simpleVoteIntrinsics/simpleVoteIntrinsics` | 三项投票测试均输出 `OK`。 |
| `./build/simpleAWBarrier/simpleAWBarrier` | `Result = PASSED`。编译器对原文件第 87 行的 `#pragma` 发出警告，程序运行通过。 |
| `./build/cdpQuadtree/cdpQuadtree` | `Results: OK`。可对照 [35 个点的例子](simpleVoteIntrinsics.md#让一个-warp-分批处理-35-个点)。 |
| `./build/reduction/reduction -n=65536 -threads=128 -kernel=7` | CPU 和 GPU 结果相同，输出 `Test passed`。 |

首次在一台机器上运行时，先构建示例。只想编译当前一课时，循环里可以只保留 `cpp/0_Introduction/simpleVoteIntrinsics` 这一个路径。下面的 Bash 命令使用 CMake 3.24 或更高版本，在有可见 GPU 的机器上用 `native` 选择当前架构。先让 `cmake` 和 `nvcc` 在命令行可用。

```bash
for src in cpp/0_Introduction/{simpleCooperativeGroups,simpleVoteIntrinsics,simpleAWBarrier} \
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

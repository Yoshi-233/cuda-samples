/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/*
 * Various kernels and functors used throughout the algorithm. For details
 * on usage see "SegmentationTreeBuilder::invokeStep()".
 */

#ifndef _KERNELS_H_
#define _KERNELS_H_

#include <stdio.h>

#include "common.cuh"

// 调用方在 segmentationTree.cu 的 invokeStep。核函数的 tid 从 0 开始，每个阶段都要重新判断
// 它索引哪张表。配套的 segmentationTreeThrust.html 可以按像素号、旧边号逐个检查。
// 小图像素按行编号为 [0,1,2]、[3,4,5]，颜色的 R 分量分别为 [10,12,200]、[11,14,203]。
// Functors used with thrust library.
template <typename Input> struct IsGreaterEqualThan
{
    // 构造时传入新区域数 K。有效起点为 [0,K)，排序后第一个 >= K 的键即无效区间的开头。
    __host__ __device__ IsGreaterEqualThan(uint upperBound)
        : upperBound_(upperBound)
    {
    }

    __host__ __device__ bool operator()(const Input &value) const { return value >= upperBound_; }

    uint upperBound_;
};

// CUDA kernels.
// 此处按边并行。对所有段首标记做前缀和后，第一段编号为 1，传入 scalar = -1 将它转成 0。
__global__ void addScalar(uint *array, int scalar, uint size)
{
    uint tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < size) {
        // 例如边 11 之前及当前位置一共出现 5 个段首，5 减 1 得到起点 4，和终点 5 配成 4 → 5。
        array[tid] += scalar;
    }
}

// 按顶点并行，在已经清零的边数组中标出每个顶点的第一条出边。一个线程只写一个标记，
// 后面 Thrust 会为同一个起点的所有出边执行分段最小值扫描。
__global__ void markSegments(const uint *verticesOffsets, uint *flags, uint verticesCount)
{
    uint tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < verticesCount) {
        // 默认图每块 256 线程，块 5 的线程 1 得到 tid = 1281。读取起点偏移 3841 后写 flags[3841]。
        // 下一位顶点线程在 3845 写 1，所以 1281 的扫描段是 [3841,3845)，标记为 [1,0,0,0]。
        flags[verticesOffsets[tid]] = 1;
    }
}

// 调用顺序在 getRepresentatives 和按代表排序之后。此时 tid 索引排序位置，
// 目标下标则来自旧顶点号。旧编号是一个排列，每个目标位置恰好由一个线程填写。
__global__ void getVerticesMapping(const uint *clusteredVerticesIDs,
                                   const uint *newVerticesIDs,
                                   uint       *verticesMapping,
                                   uint        verticesCount)
{
    uint tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < verticesCount) {
        // 小图排序后的旧顶点号 [0,1,3,4,2,5]，对应新区域号 [0,0,0,0,1,1]。
        // tid=4 读到旧顶点 2，将 1 写到 verticesMapping[2]。最终按原顺序查到 [0,0,1,0,0,1]。
        // 原图另一个例子是块 7、块内线程 222，排序位置 2014，写 verticesMapping[1281] = 484。
        uint vertexID             = clusteredVerticesIDs[tid];
        verticesMapping[vertexID] = newVerticesIDs[tid];
    }
}

// 按顶点取扫描段的最后一个结果。minScannedEdges[k] 存的是截至 k 胜出的邻居编号。
__global__ void getSuccessors(const uint *verticesOffsets,
                              const uint *minScannedEdges,
                              uint       *successors,
                              uint        verticesCount,
                              uint        edgesCount)
{
    uint tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < verticesCount) {
        // 下一段开始位置减一就是本段最后一条边。最后一个顶点没有下个偏移，用总边数减一。
        // 小图顶点 5 占 [12,14)，取位置 13。原图 1281 占 [3841,3845)，取位置 3844。
        uint successorPos = (tid < verticesCount - 1) ? (verticesOffsets[tid + 1] - 1) : (edgesCount - 1);

        // 原图 edges[3844] 是右邻居 1282，但到这里比较完四条边后，minScannedEdges[3844] 是 1280。
        // 左边 1280 和下方 2561 与中心都相距 √3，二元组里的第二项让较小的编号 1280 胜出。
        successors[tid] = minScannedEdges[successorPos];
    }
}

// 每个顶点只有一条选中的出边。若 A 选 B、B 又选 A，后续沿箭头寻找代表会绕圈。
// 这里为这种互选选出一个根，让编号较小的顶点指向自己，另一个顶点仍然指向它。
__global__ void removeCycles(uint *successors, uint verticesCount)
{
    uint tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < verticesCount) {
        // 原图 1280、2560 的 RGB 都是 (45,49,48)，互相选中。以 1280 为起点读两跳会回到 1280。
        uint successor     = successors[tid];
        uint nextSuccessor = successors[successor];

        // 两个分支的目标相同。以互选前的值推算，无论从哪端发现这一对，目标都是让 1280 → 1280。
        // 这里原地读写 successors，线程执行先后没有保证，不能把这个例子推广成任意环的并发消除方法。
        if (tid == nextSuccessor) {
            if (tid < successor) {
                successors[tid] = tid;
            }
            else {
                successors[successor] = successor;
            }
        }
    }
}

// 一个线程负责一个旧顶点。只读已经解除互选的后继表，把最终代表写到另一张表中。
__global__ void getRepresentatives(const uint *successors, uint *representatives, uint verticesCount)
{
    uint tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < verticesCount) {
        uint successor     = successors[tid];
        uint nextSuccessor = successors[successor];

        // 小图 tid=4 从 4 → 1 → 0 → 0 开始。初值 successor=1，nextSuccessor=0。
        // 迭代一次后两者都是 0，说明已经走到指向自己的根。不同线程走的链长可以不同。
        while (successor != nextSuccessor) {
            successor     = nextSuccessor;
            nextSuccessor = successors[nextSuccessor];
        }

        // 这里写 representatives[4] = 0。六个结果为 [0,0,2,0,0,2]，代表仍沿用旧顶点号。
        representatives[tid] = successor;
    }
}

// 按旧边并行。收缩顶点之后，原来不同的两个端点可能变成同一区域，这种边在新图中会成为自环。
__global__ void invalidateLoops(const uint *startpoints, const uint *verticesMapping, uint *edges, uint edgesCount)
{
    uint tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < edgesCount) {
        uint  startpoint = startpoints[tid];
        // endpoint 是设备数组元素的引用。后面的赋值会直接在原来的终点表中留下标记。
        uint &endpoint   = edges[tid];

        uint newStartpoint = verticesMapping[startpoint];
        uint newEndpoint   = verticesMapping[endpoint];

        // 例如小图旧边 2 为 1 → 4，映射成 0 → 0，设置无效标记。
        // 旧边 11 为 4 → 5，映射成 0 → 1，仍然保留原终点 5，等 makeNewEdges 再转换为区域号。
        // 原图旧边 3843 曾帮助 1281 选中 1280。两者合并到区域 484 后，这条边也就完成了作用。
        if (newStartpoint == newEndpoint) {
            endpoint = UINT_MAX;
        }
    }
}

// 为排序生成两列数据。一个线程对应一条旧边，第一列决定去哪个分组，第二列用来回查原边。
// 这一阶段没有读取 weights，保留边的原始色差在 makeNewEdges 中取出。
__global__ void calculateEdgesInfo(const uint  *startpoints,
                                   const uint  *verticesMapping,
                                   const uint  *edges,
                                   const float *weights,
                                   uint        *newStartpoints,
                                   uint        *survivedEdgesIDs,
                                   uint         edgesCount,
                                   uint         newVerticesCount)
{
    uint tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < edgesCount) {
        uint startpoint = startpoints[tid];
        uint endpoint   = edges[tid];

        // 小图 K=2。有效键是新起点 0、1，无效键是 2、3，因此排序后所有无效项都会落在末尾。
        // 已标记的终点为 UINT_MAX，不能把它当成顶点下标。这里需要查表的只有仍然有效的旧起点。
        newStartpoints[tid] =
            endpoint < UINT_MAX ? verticesMapping[startpoint] : newVerticesCount + verticesMapping[startpoint];

        // 例如旧边 11 生成 (0,11)，旧边 2 生成 (2,UINT_MAX)。排序后有效旧边号为 [4,11,6,13]。
        survivedEdgesIDs[tid] = endpoint < UINT_MAX ? tid : UINT_MAX;
    }
}

// 调用方已把有效项排到前面，传进来的 edgesCount 是筛选后的数量。tid 表示新边位置，
// survivedEdgesIDs[tid] 才表示旧边下标。新边表与旧边表分开，避免覆盖其他线程还要读的旧数据。
__global__ void makeNewEdges(const uint  *survivedEdgesIDs,
                             const uint  *verticesMapping,
                             const uint  *edges,
                             const float *weights,
                             uint        *newEdges,
                             float       *newWeights,
                             uint         edgesCount)
{
    uint tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < edgesCount) {
        // 小图 tid=1 → edgeID=11 → oldEdge=edges[11]=5 → verticesMapping[5]=1。
        // 这个线程在新位置 1 写终点 1，并把旧边 11 的权重 189 原样带过来。
        uint edgeID  = survivedEdgesIDs[tid];
        uint oldEdge = edges[edgeID];

        // 四条新边的目标是 [1,1,0,0]，权重是 [188,189,188,189]。平行边保留各自的边界色差。
        // 原图边 3844 从 1281 → 1282 变成 484 → 485，新的位置是 3367，色差仍为 2。
        newEdges[tid]   = verticesMapping[oldEdge];
        newWeights[tid] = weights[edgeID];
    }
}

#endif // #ifndef _KERNELS_H_

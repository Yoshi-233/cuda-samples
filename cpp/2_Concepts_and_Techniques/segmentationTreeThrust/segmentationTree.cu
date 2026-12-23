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
 * This application demonstrates an approach to the image segmentation
 * trees construction. It is based on Boruvka's MST algorithm.
 * Here's the complete list of references:
 * 1) V. Vineet et al, "Fast Minimum Spanning Tree for
 *    Large Graphs on the GPU";
 * 2) P. Felzenszwalb et al, "Efficient Graph-Based Image Segmentation";
 * 3) A. Ion et al, "Considerations Regarding the Minimum Spanning
 *    Tree Pyramid Segmentation Method".
 */

// 阅读路线可以先看 main → buildGraph → SegmentationTreeBuilder::run → invokeStep。
// 第一遍跟一个像素选邻居，看到 getRepresentatives 即可。第二遍从 swap 开始，看怎样把区域
// 当成下一轮的顶点，再到 Pyramid::dumpLevel 看这些区域如何展开成原始像素。核函数在 kernels.cuh。
// 同目录的 segmentationTreeThrust.html 可以离线点选像素、回放 14 条边、切换十层分割结果。
// 下面用两组数据。默认 test.ppm 是 1280 × 960，重点跟踪 (x=1, y=1) 的 1281 号像素。
// 手算图是 3 × 2，像素号按行从 0 排到 5，R 值分别为 [10, 12, 200] 和 [11, 14, 203]，
// G、B 恒为 40、50。在这张小图上，RGB 欧氏距离恰好等于两个 R 值之差的绝对值。
// System includes.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// STL includes.
#include <algorithm>
#include <deque>
#include <fstream>
#include <iostream>
#include <iterator>
#include <list>
#include <vector>

// Thrust library includes.
#include <thrust/adjacent_difference.h>
#include <thrust/copy.h>
#include <thrust/device_free.h>
#include <thrust/device_malloc.h>
#include <thrust/fill.h>
#include <thrust/find.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

// for cuda::std::identity
#include <cuda/std/functional>

// Sample framework includes.
#include <helper_cuda.h>
#include <helper_functions.h>

// Project includes.
#include "common.cuh"

// Kernels.
#include "kernels.cuh"

using std::cin;
using std::cout;
using std::deque;
using std::endl;
using std::list;
using std::vector;

// Very simple von Neumann middle-square prng.  rand() is different across
// various OS platforms, which makes testing and the output inconsistent.
// 这里的随机数只给输出区域挑选显示颜色。算法选边时比较的是输入图的 RGB，和这套颜色无关。
int myrand(void)
{
    static int seed = 72191;
    char       sq[22];

    seed *= seed;
    sprintf(sq, "%010d", seed);
    // pull the middle 5 digits out of sq
    sq[8] = 0;
    seed  = atoi(&sq[3]);

    return seed;
}

// Simple memory pool class. It is nothing more than array of fixed-sized
// arrays.
// 宿主端维护一张空闲地址表，表里的各个地址指向同一大块显存的不同区间。
// 一轮中反复借出和归还临时数组，后续顶点、边越来越少，初始容量足够继续使用。
template <typename T> class DeviceMemoryPool
{
public:
    // The parameters of the constructor are as follows:
    // 1) uint chunkSize --- size of the particular array;
    // 2) uint chunksCount --- number of fixed-sized arrays.
    DeviceMemoryPool(uint chunkSize, uint chunksCount)
        : chunkSize_(chunkSize)
    {
        // chunkSize 的单位是元素，chunkRawSize_ 的单位是字节。每份数组的字节跨度向上取整到
        // 512 的整数倍，例如小图放 6 个 uint 只用 24 字节，下一份数组的起点仍向后移动 512 字节。
        chunkRawSize_ = (chunkSize * sizeof(T) + 511) & ~511;

        try {
            basePtr_ = thrust::device_malloc(chunkRawSize_ * chunksCount);
        }
        catch (thrust::system_error &e) {
            cout << "Pool memory allocation failed (" << e.what() << ")" << endl;
            exit(EXIT_FAILURE);
        }

        // 先转成 char* 再加字节偏移，最后恢复成 device_ptr<T>，避免偏移被 sizeof(T) 再乘一次。
        for (uint chunkIndex = 0; chunkIndex < chunksCount; ++chunkIndex) {
            chunks_.push_back(thrust::device_ptr<T>(
                reinterpret_cast<T *>(static_cast<char *>(basePtr_.get()) + chunkRawSize_ * chunkIndex)));
        }
    }

    ~DeviceMemoryPool()
    {
        try {
            // 各个子数组共享这一笔分配。run 退出时由池的析构函数统一释放基地址。
            thrust::device_free(basePtr_);
        }
        catch (thrust::system_error &e) {
            cout << "Pool memory allocation failed (" << e.what() << ")" << endl;
            exit(EXIT_FAILURE);
        }
    }

    // Returns an address of the first available array
    // in the memory pool.
    // get() 从空闲表取走一份，put() 只归还使用权。旧内容仍在，借用者要先写后读。
    // 注意区别下面的 device_ptr.get()，后者只是取裸设备指针，方便传给 cudaMemcpy 或核函数。
    thrust::device_ptr<T> get()
    {
        thrust::device_ptr<T> ptr(chunks_.back());
        chunks_.pop_back();

        return ptr;
    }

    // Pushes an address stored in "ptr" to the list
    // of available arrays of the memory pool.
    // It should be noted that it is user who is responsible for returning
    // the previously requested memory to the appropriate pool.
    inline void put(const thrust::device_ptr<T> &ptr) { chunks_.push_back(ptr); }

    uint totalFreeChunks() const { return chunks_.size(); }

private:
    uint                     chunkSize_, chunkRawSize_;
    thrust::device_ptr<void> basePtr_;

    list<thrust::device_ptr<T>> chunks_;
};

// Graph structure.
// 第一轮顶点是像素，以后顶点是区域。图用三个相互配合的数组表示，结构类似 CSR。
// 小图按上、下、左、右枚举存在的邻居，每个竖线分隔一个顶点的出边。
// 顶点 v           0   |    1    |   2   |  3  |    4     |    5
// vertices[v]      0   |    2    |   5   |  7  |    9     |   12
// 边下标 k        0 1  | 2 3   4 | 5   6 | 7 8 | 9 10  11 | 12  13
// edges[k]        3 1  | 4 0   2 | 5   1 | 0 4 | 1  3   5 |  2   4
// weights[k]      1 2  | 2 2 188 | 3 188 | 1 3 | 2  3 189 |  3 189
// 顶点 1 占 [vertices[1], vertices[2]) = [2, 5)，边 4 的终点是 2，色差为 188。
// vertices 没有多存一个结束偏移，因此顶点 5 的出边区间为 [12, edges.size())。
struct Graph
{
    Graph() {}

    Graph(uint verticesCount, uint edgesCount)
        : vertices(verticesCount)
        , edges(edgesCount)
        , weights(edgesCount)
    {
    }

    // This vector stores offsets for each vertex in "edges" and "weights"
    // vectors. For example:
    // "vertices[0]" is an index of the first outgoing edge of vertex #0,
    // "vertices[1]" is an index of the first outgoing edge of vertex #1, etc.
    vector<uint> vertices;

    // This vector stores indices of endpoints of the corresponding edges.
    // For example, "edges[vertices[0]]" is the first neighbouring vertex
    // of vertex #0.
    vector<uint> edges;

    // This vector stores weights of the corresponding edges.
    vector<float> weights;
};

// Simple segmentation tree class.
// Each level of the tree corresponds to the segmentation.
// See "Level" class for the details.
// Graph 让算法知道下一轮能向谁连边。Pyramid 保留每个新区域是由哪些上一层顶点组成的。
// 小图先把 6 个像素收成 2 个区域，再把 2 个区域收成 1 个根，总共保存两层父子关系。
class Pyramid
{
public:
    void addLevel(uint                     totalSuperNodes,
                  uint                     totalNodes,
                  thrust::device_ptr<uint> superVerticesOffsets,
                  thrust::device_ptr<uint> verticesIDs)
    {
        // totalSuperNodes 是这一层的区域数，totalNodes 是紧邻的上一层的顶点数。
        // 第一轮传入 (2, 6)，第二轮传入 (1, 2)。无需每一轮都保存一份与原图等大的标签图。
        levels_.push_back(Level(totalSuperNodes, totalNodes));
        levels_.back().buildFromDeviceData(superVerticesOffsets, verticesIDs);
    }

    uint levelsCount() const { return static_cast<uint>(levels_.size()); }

    void dump(uint width, uint height) const
    {
        char filename[256], format[256];
        uint levelIndex = 0;

        // 按层数的十进制位数补零。默认图 10 层输出 level_00.ppm 到 level_09.ppm，小图只有 0、1 两层。
        uint requiredDigitsCount = static_cast<uint>(log10(static_cast<float>(levelsCount()))) + 1;
        sprintf(format, "level_%%0%uu.ppm", requiredDigitsCount);

        // rbegin() 从最后一次合并开始。因此默认图中第 10 轮只有一个区域，对应 level_00.ppm。
        // 第 1 轮有 338341 个区域，最后才导出，对应 level_09.ppm。
        for (LevelsIterator level = levels_.rbegin(); level != levels_.rend(); ++level, ++levelIndex) {

            sprintf(filename, format, levelIndex);
            dumpLevel(level, width, height, filename);
        }
    }

private:
    // Level of the segmentation tree.
    class Level
    {
    public:
        Level(uint totalSuperNodes, uint totalNodes)
            : superNodesOffsets_(totalSuperNodes)
            , nodes_(totalNodes)
        {
        }

        void buildFromDeviceData(thrust::device_ptr<uint> superVerticesOffsets, thrust::device_ptr<uint> verticesIDs)
        {
            // 两次同步拷回会把 GPU 临时数组的内容保存到当前 Level 自己的 CPU 容器里。
            // 后面显存归还内存池、甚至整个池被销毁，都不会影响 dumpLevel 读这些关系。
            checkCudaErrors(cudaMemcpy(&(superNodesOffsets_[0]),
                                       superVerticesOffsets.get(),
                                       sizeof(uint) * superNodesOffsets_.size(),
                                       cudaMemcpyDeviceToHost));

            checkCudaErrors(
                cudaMemcpy(&(nodes_[0]), verticesIDs.get(), sizeof(uint) * nodes_.size(), cudaMemcpyDeviceToHost));
        }

    private:
        friend class Pyramid;

        // The pair of the following vectors describes the
        // relation between the consecutive levels.
        // Consider an example. Let the index of the current level be n.
        // Then nodes of level #(n-1) with indices stored in
        // "nodes[superNodesOffsets_[0]]",
        // "nodes[superNodesOffsets_[0] + 1]",
        // ...,
        // "nodes[superNodesOffsets_[1] - 1]"
        // correspond to vertex #0 of level #n. An so on.
        // 小图第一层的 offsets = [0, 4]，nodes = [0, 1, 3, 4, 2, 5]。
        // 区域 0 覆盖成员表 [0, 4)，含像素 0、1、3、4。区域 1 覆盖 [4, 6)，含 2、5。
        // 第二层 offsets = [0]，nodes = [0, 1]，这里的两个编号指第一层的两个区域。
        vector<uint> superNodesOffsets_;
        vector<uint> nodes_;
    };

    typedef list<Level>::const_reverse_iterator LevelsIterator;

    // Dumps level to the file "level_n.ppm" where n
    // is index of the level. Segments are drawn in random colors.
    void dumpLevel(LevelsIterator level, uint width, uint height, const char *filename) const
    {
        // 队列项是 (接下来要展开的子节点, 输出图所用的区域编号)。向下走时第一项会变化，
        // 第二项保持不变，这样同一个输出区域下的所有原始像素最终都能取到同一种颜色。
        deque<std::pair<uint, uint>> nodesQueue;

        uint totalSegments;

        {
            const vector<uint> &superNodesOffsets = level->superNodesOffsets_;
            const vector<uint> &nodes             = level->nodes_;

            totalSegments = static_cast<uint>(superNodesOffsets.size());

            // 先展开希望显示的那一层。画小图的 level_0.ppm 时，根 0 先产生 (0,0)、(1,0)。
            // 若画 level_1.ppm，则这一轮直接得到 (0,0)、(1,0)、(3,0)、(4,0)、(2,1)、(5,1)。
            for (uint superNodeIndex = 0, nodeIndex = 0; superNodeIndex < superNodesOffsets.size(); ++superNodeIndex) {

                uint superNodeEnd = superNodeIndex + 1 < superNodesOffsets.size()
                                      ? superNodesOffsets[superNodeIndex + 1]
                                      : static_cast<uint>(nodes.size());

                for (; nodeIndex < superNodeEnd; ++nodeIndex) {
                    nodesQueue.push_back(std::make_pair(nodes[nodeIndex], superNodeIndex));
                }
            }
        }

        // 这是反向迭代器，++level 朝更早保存、更细的一层移动。若已经到了原像素就跳过下面的循环。
        ++level;

        while (level != levels_.rend()) {
            // 只处理本层开始时已有的元素。新追加的子节点留到下一次外层循环，届时才换用它们所在层的成员表。
            uint superNodesCount = static_cast<uint>(nodesQueue.size());

            const vector<uint> &superNodesOffsets = level->superNodesOffsets_;
            const vector<uint> &nodes             = level->nodes_;

            while (superNodesCount--) {
                std::pair<uint, uint> currentNode = nodesQueue.front();
                nodesQueue.pop_front();

                // 例如展开 (1,0)，读第一层区域 1 的成员区间 [4,6)，得到像素 2 和 5。
                uint superNodeBegin = superNodesOffsets[currentNode.first];

                uint superNodeEnd = currentNode.first + 1 < superNodesOffsets.size()
                                      ? superNodesOffsets[currentNode.first + 1]
                                      : static_cast<uint>(nodes.size());

                for (uint nodeIndex = superNodeBegin; nodeIndex < superNodeEnd; ++nodeIndex) {

                    // 追加的是 (2,0)、(5,0)，继承父区域 0 的着色编号。展开完另一支，六个像素都归根 0。
                    nodesQueue.push_back(std::make_pair(nodes[nodeIndex], currentNode.second));
                }
            }

            ++level;
        }

        // 每个区域分配一组显示用的 RGB。跨层比较时同一块位置的颜色可以改变，
        // 成员归属由上面的两张表决定，不能根据颜色反推出区域数量或语义。
        vector<uint> colors(3 * totalSegments);

        for (uint colorIndex = 0; colorIndex < totalSegments; ++colorIndex) {
            colors[colorIndex * 3]     = myrand() % 256;
            colors[colorIndex * 3 + 1] = myrand() % 256;
            colors[colorIndex * 3 + 2] = myrand() % 256;
        }

        uchar *image = new uchar[width * height * 3];

        while (!nodesQueue.empty()) {
            std::pair<uint, uint> currentNode = nodesQueue.front();
            nodesQueue.pop_front();

            // 第一项已经一路展开为原始像素号，决定图像中的写入位置。第二项决定去调色表读哪个三元组。
            // 例如小图 level_1.ppm 的像素 5 属于区域 1，读 colors[3..5]，写 image[15..17]。
            uint pixelIndex   = currentNode.first;
            uint pixelSegment = currentNode.second;

            image[pixelIndex * 3]     = colors[pixelSegment * 3];
            image[pixelIndex * 3 + 1] = colors[pixelSegment * 3 + 1];
            image[pixelIndex * 3 + 2] = colors[pixelSegment * 3 + 2];
        }

        __savePPM(filename, image, width, height, 3);

        delete[] image;
    }

    list<Level> levels_;
};

// The class that encapsulates the main algorithm.
class SegmentationTreeBuilder
{
public:
    SegmentationTreeBuilder()
        : verticesCount_(0)
        , edgesCount_(0)
    {
    }

    ~SegmentationTreeBuilder() {}

    // Repeatedly invokes the step of the algorithm
    // until the limiting segmentation is found.
    // Returns time (in ms) spent on building the tree.
    // CPU 在这里分配显存、发起拷贝并控制迭代。每一步中大批顶点和边由 Thrust 与自定义核函数并行处理。
    float run(const Graph &graph, Pyramid &segmentations)
    {
        cudaEvent_t start, stop;

        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        // 开始事件排在内存池准备和输入上传之前，停止事件排在建树完成之后。时间覆盖这段流时间线，
        // 可能含主机提交工作造成的空档。CPU 建初始图和最终写 PPM 都在 run 外部。
        cudaEventRecord(start, 0);

        // Allocate required memory pools. We need just 4 types of arrays.
        // 按元素类型和容量分成四个池。顶点映射最多需要 V 个元素，边权或段首标记最多需要 E 个。
        // 初始图 V = 1228800、E = 4910720，把顶点数组和边数组拿反就会错用容量。
        MemoryPoolsCollection pools = {
            DeviceMemoryPool<uint>(static_cast<uint>(graph.vertices.size()), kUintVerticesPoolsRequired),
            DeviceMemoryPool<float>(static_cast<uint>(graph.vertices.size()), kFloatVerticesPoolsRequired),
            DeviceMemoryPool<uint>(static_cast<uint>(graph.edges.size()), kUintEdgesPoolsRequired),
            DeviceMemoryPool<float>(static_cast<uint>(graph.edges.size()), kFloatEdgesPoolsRequired)};

        // Initialize internal variables
        try {
            initalizeData(graph, pools);
        }
        catch (thrust::system_error &e) {
            cout << "Initialization failed (" << e.what() << ")" << endl;
            exit(EXIT_FAILURE);
        }

        // Run steps
        AlgorithmStatus status;

        try {
            // 每次 invokeStep 合并一轮并保存关系。小图为 6 → 2 → 1，原图前两轮为
            // 1228800 → 338341 → 79482，最终第 10 轮只剩 1 个区域。
            do {
                status = invokeStep(pools, segmentations);
            } while (status != ALGORITHM_FINISHED);
        }
        catch (thrust::system_error &e) {
            cout << "Algorithm failed (" << e.what() << ")" << endl;
            exit(EXIT_FAILURE);
        }

        cudaEventRecord(stop, 0);
        // CPU 等 stop 完成才读 elapsedTime。此时每个 Level 已经把需要的索引复制到主机。
        cudaEventSynchronize(stop);

        float elapsedTime;
        cudaEventElapsedTime(&elapsedTime, start, stop);

        return elapsedTime;
    }

private:
    void printMemoryUsage()
    {
        size_t availableMemory, totalMemory, usedMemory;

        cudaMemGetInfo(&availableMemory, &totalMemory);
        usedMemory = totalMemory - availableMemory;

        cout << "Device memory: used " << usedMemory << " available " << availableMemory << " total " << totalMemory
             << endl;
    }

    struct MemoryPoolsCollection
    {
        DeviceMemoryPool<uint>  uintVertices;
        DeviceMemoryPool<float> floatVertices;
        DeviceMemoryPool<uint>  uintEdges;
        DeviceMemoryPool<float> floatEdges;
    };

    // 这些常量表示各池预留的数组份数，与 GPU 的线程块数量无关。
    static const uint kUintVerticesPoolsRequired  = 8;
    static const uint kFloatVerticesPoolsRequired = 3;
    static const uint kUintEdgesPoolsRequired     = 8;
    static const uint kFloatEdgesPoolsRequired    = 4;

    void initalizeData(const Graph &graph, MemoryPoolsCollection &pools)
    {
        // Get memory for the internal variables
        verticesCount_ = static_cast<uint>(graph.vertices.size());
        edgesCount_    = static_cast<uint>(graph.edges.size());

        // dVertices_ 保存出边偏移，dEdges_ 保存终点，dWeights_ 保存权重。复制的元素数分别是 V、E、E。
        dVertices_ = pools.uintVertices.get();
        dEdges_    = pools.uintEdges.get();
        dWeights_  = pools.floatEdges.get();

        dOutputEdgesFlags_ = pools.uintEdges.get();

        // Copy graph to the device memory
        checkCudaErrors(
            cudaMemcpy(dVertices_.get(), &(graph.vertices[0]), sizeof(uint) * verticesCount_, cudaMemcpyHostToDevice));
        checkCudaErrors(
            cudaMemcpy(dEdges_.get(), &(graph.edges[0]), sizeof(uint) * edgesCount_, cudaMemcpyHostToDevice));
        checkCudaErrors(
            cudaMemcpy(dWeights_.get(), &(graph.weights[0]), sizeof(float) * edgesCount_, cudaMemcpyHostToDevice));


        // 这里清的是成员 dOutputEdgesFlags_。invokeStep 内用于分段扫描的 dEdgesFlags 会另外借出并清零。
        thrust::fill(dOutputEdgesFlags_, dOutputEdgesFlags_ + edgesCount_, 0);
    }

    static const uint kMaxThreadsPerBlock = 256;

    // Calculates grid parameters of the consecutive kernel calls
    // based on the number of elements in the array.
    void calculateThreadsDistribution(uint totalElements, uint &blocksCount, uint &threadsPerBlockCount)
    {
        // 大数组用向上取整的块数覆盖尾部，多出来的线程由核函数里的 tid < count 排除。
        // 对 6 个顶点的小图，只启动一个含 6 个线程的块。换成 14 条边就用一个含 14 个线程的块。
        if (totalElements > kMaxThreadsPerBlock) {
            blocksCount = (totalElements + kMaxThreadsPerBlock - 1) / kMaxThreadsPerBlock;

            threadsPerBlockCount = kMaxThreadsPerBlock;
        }
        else {
            blocksCount          = 1;
            threadsPerBlockCount = totalElements;
        }
    }

    enum AlgorithmStatus { ALGORITHM_NOT_FINISHED, ALGORITHM_FINISHED };

    // 一轮的前半段建立“旧顶点 → 代表”，后半段把代表编成连续的编号，更新图并记录父子关系。
    // 所有下标只对当前这一轮有效。下一轮的 0 号顶点可能已经包含上一轮的许多顶点。
    AlgorithmStatus invokeStep(MemoryPoolsCollection &pools, Pyramid &segmentations)
    {
        uint blocksCount, threadsPerBlockCount;

        // 后面的核函数有三种工作量，分别是旧边数、旧顶点数、筛完后的新边数。
        // 同一个 tid 在不同核函数里可能指不同的对象。例如小图有 14 条旧边、6 个旧顶点、4 条新边。
        calculateThreadsDistribution(edgesCount_, blocksCount, threadsPerBlockCount);
        dim3 gridDimsForEdges(blocksCount, 1, 1);
        dim3 blockDimsForEdges(threadsPerBlockCount, 1, 1);

        calculateThreadsDistribution(verticesCount_, blocksCount, threadsPerBlockCount);
        dim3 gridDimsForVertices(blocksCount, 1, 1);
        dim3 blockDimsForVertices(threadsPerBlockCount, 1, 1);

        thrust::device_ptr<uint> dEdgesFlags = pools.uintEdges.get();

        // 一条边对应一个标记，先全部写 0，再由每个顶点线程把本段第一条边标为 1。
        // 小图得到 [1,0 | 1,0,0 | 1,0 | 1,0 | 1,0,0 | 1,0]。
        thrust::fill(dEdgesFlags, dEdgesFlags + edgesCount_, 0);

        // Mark the first edge for each vertex in "dEdgesFlags"
        markSegments<<<gridDimsForVertices, blockDimsForVertices, 0>>>(
            dVertices_.get(), dEdgesFlags.get(), verticesCount_);
        getLastCudaError("markSegments launch failed.");

        // Now find minimum edges for each vertex.
        thrust::device_ptr<uint>  dMinScannedEdges   = pools.uintEdges.get();
        thrust::device_ptr<float> dMinScannedWeights = pools.floatEdges.get();

        // 这里做分段前缀最小值。先看两个操作符分别接收什么，再看输入和输出迭代器。
        // greater_equal 比较前后两个段首标记。1→0、0→0 继续，0→1 开新段。
        // 本例二维原图每段起码有两条边。若改用可能出现单边段的图，1→1 也会继续，需重新检查分段条件。
        // 输入 zip 让同一下标的 (权重, 终点号) 一起参与 minimum，先比较权重，平局选较小的终点号。
        // 输出 zip 把每个位置的胜者分别写进最小权重表和终点表。扫描的每个位置包含它自己。
        // 原图 1281 号顶点占边 [3841,3845)，当前四条边依次为
        // (√5,1)、(√3,2561)、(√3,1280)、(2,1282)，前缀胜者依次为 1、2561、1280、1280。
        // 第 3 条与第 2 条等距，1280 小于 2561。这样的逐项推导用来检查并行扫描的结果。
        thrust::inclusive_scan_by_key(dEdgesFlags,
                                      dEdgesFlags + edgesCount_,
                                      thrust::make_zip_iterator(dWeights_, dEdges_),
                                      thrust::make_zip_iterator(dMinScannedWeights, dMinScannedEdges),
                                      thrust::greater_equal<uint>(),
                                      thrust::minimum<cuda::std::tuple<float, uint>>());

        // To make things clear.
        // Let "dEdgesFlags" denote groups of edges that
        // correspond to the same vertices. Then the last edge of each group
        // (in "dMinScannedEdges" and "dMinScannedWeights") is now minimal.

        // Calculate a successor vertex for each vertex. A successor of the
        // vertex v is a neighbouring vertex connected to v
        // by the minimal edge.
        thrust::device_ptr<uint> dSuccessors = pools.uintVertices.get();

        // 每个顶点只读本段最后一个扫描结果。小图 1 号顶点三条边的胜者为 4、0、0，因此选中 0。
        // 六个顶点得到 dSuccessors = [3, 0, 5, 0, 1, 2]，此时仍可能出现相互选择。
        getSuccessors<<<gridDimsForVertices, blockDimsForVertices, 0>>>(
            dVertices_.get(), dMinScannedEdges.get(), dSuccessors.get(), verticesCount_, edgesCount_);
        getLastCudaError("getSuccessors launch failed.");

        // 最后一次使用这两份缓冲区的工作已经提交。put 只改主机端的空闲表，不会替 GPU 等待完成。
        // 这里的后续复用依赖同一默认流中的执行顺序。若改用多条流，要另行处理跨流的读写依赖。
        pools.uintEdges.put(dMinScannedEdges);
        pools.floatEdges.put(dMinScannedWeights);

        // Remove cyclic successor dependencies. Note that there can be only
        // two vertices in a cycle. See [1] for details.
        // 0 和 3 互选，2 和 5 互选。分别让 0 和 2 指向自己，得到 [0, 0, 2, 0, 1, 2]。
        removeCycles<<<gridDimsForVertices, blockDimsForVertices, 0>>>(dSuccessors.get(), verticesCount_);
        getLastCudaError("removeCycles launch failed.");

        // Build up an array of startpoints for edges. As already stated,
        // each group of edges denoted by "dEdgesFlags"
        // has the same startpoint.
        thrust::device_ptr<uint> dStartpoints = pools.uintEdges.get();

        // 这是整张 flags 表的普通前缀和。每遇到一个段首就加 1，减 1 后得到从 0 开始的起点号。
        // 小图 startpoints = [0,0 | 1,1,1 | 2,2 | 3,3 | 4,4,4 | 5,5]。
        // 例如 startpoints[11] = 4，edges[11] = 5，边线程现在能直接查到两端，无需再搜索偏移表。
        thrust::inclusive_scan(dEdgesFlags, dEdgesFlags + edgesCount_, dStartpoints);

        addScalar<<<gridDimsForEdges, blockDimsForEdges, 0>>>(dStartpoints.get(), -1, edgesCount_);
        getLastCudaError("addScalar launch failed.");

        // Shrink the chains of successors. New successors will eventually
        // represent superpixels of the new level.
        thrust::device_ptr<uint> dRepresentatives = pools.uintVertices.get();

        // 沿每条后继链走到自指的顶点。小图 4 → 1 → 0 → 0，最后 4 和 1 的代表都是 0。
        getRepresentatives<<<gridDimsForVertices, blockDimsForVertices, 0>>>(
            dSuccessors.get(), dRepresentatives.get(), verticesCount_);
        getLastCudaError("getRepresentatives launch failed.");

        // 第二讲从这里开始。交换设备指针后 dSuccessors 指向代表表 [0, 0, 2, 0, 0, 2]。
        // dRepresentatives 此时指向用完的旧后继表，下一句归还的是这份旧缓冲区。
        swap(dSuccessors, dRepresentatives);

        pools.uintVertices.put(dRepresentatives);

        // Group vertices by successors' indices.
        thrust::device_ptr<uint> dClusteredVerticesIDs = pools.uintVertices.get();

        // 生成旧顶点号 [0,1,2,3,4,5]。排序时要带上它，后面才能把新区域号写回原顶点对应的位置。
        thrust::sequence(dClusteredVerticesIDs, dClusteredVerticesIDs + verticesCount_);

        // 按 (代表, 旧顶点号) 排序，代表相同的顶点排在一起，小图的两列同时被重排。
        // 排序位置            0 1 2 3 | 4 5
        // 代表                0 0 0 0 | 2 2
        // 旧顶点号            0 1 3 4 | 2 5
        thrust::sort(thrust::make_zip_iterator(thrust::device_ptr<uint>(dSuccessors),
                                               thrust::device_ptr<uint>(dClusteredVerticesIDs)),
                     thrust::make_zip_iterator(thrust::device_ptr<uint>(dSuccessors + verticesCount_),
                                               thrust::device_ptr<uint>(dClusteredVerticesIDs + verticesCount_)));

        // Mark those groups.
        thrust::device_ptr<uint> dVerticesFlags_ = pools.uintVertices.get();

        thrust::fill(dVerticesFlags_, dVerticesFlags_ + verticesCount_, 0);

        // 这里传入 not_equal_to，相邻代表不同时才写 1。adjacent_difference 的首项直接复制首个输入，
        // 所以单独把首项清零，确保第一个区域从 0 开始编号，即使第一个代表恰好不是 0 也适用。
        thrust::adjacent_difference(
            dSuccessors, dSuccessors + verticesCount_, dVerticesFlags_, thrust::not_equal_to<uint>());

        cudaMemset((void *)dVerticesFlags_.get(), 0, sizeof(uint));

        // Assign new indices to the successors (the indices of vertices
        // at the new level).
        thrust::device_ptr<uint> dNewVerticesIDs_ = pools.uintVertices.get();

        // 换组标记 [0,0,0,0,1,0] 累加成 [0,0,0,0,1,1]，每个值表示到当前位置为止换过几次组。
        // 此时下标仍是排序位置。位置 4 对应旧顶点 2，所以它应写入新区域 1。
        thrust::inclusive_scan(dVerticesFlags_, dVerticesFlags_ + verticesCount_, dNewVerticesIDs_);

        pools.uintVertices.put(dVerticesFlags_);

        // Now we can calculate number of resulting superpixels easily.
        uint newVerticesCount;
        // 新编号从 0 开始又单调不减，只拷回末尾的一个 uint 就能算区域数。小图末项 1 加一得到 2。
        cudaMemcpy(
            &newVerticesCount, (dNewVerticesIDs_ + verticesCount_ - 1).get(), sizeof(uint), cudaMemcpyDeviceToHost);
        ++newVerticesCount;

        // There are two special cases when we can stop our algorithm:
        // 1) number of vertices in the graph remained unchanged;
        // 2) only one vertex remains.
        // 若顶点数不变，继续迭代也没有进一步合并，这一轮不再追加一层。
        if (newVerticesCount == verticesCount_) {
            return ALGORITHM_FINISHED;
        }
        else if (newVerticesCount == 1) {
            // 小图第二轮只剩根 0。全部旧顶点都归它，直接生成 offsets = [0] 和成员 [0,1] 即可。
            // 此时成员 0、1 都是第一轮产生的区域。这里提前返回，省掉了重建没有跨区域边的图。
            thrust::device_ptr<uint> dDummyVerticesOffsets = pools.uintVertices.get();

            cudaMemset((void *)dDummyVerticesOffsets.get(), 0, sizeof(uint));

            thrust::device_ptr<uint> dDummyVerticesIDs = pools.uintVertices.get();

            thrust::sequence(dDummyVerticesIDs, dDummyVerticesIDs + verticesCount_);

            segmentations.addLevel(1, verticesCount_, dDummyVerticesOffsets, dDummyVerticesIDs);

            return ALGORITHM_FINISHED;
        }

        // Calculate how old vertices IDs map to new vertices IDs.
        thrust::device_ptr<uint> dVerticesMapping = pools.uintVertices.get();

        // 按排序后的旧顶点号分散写回。小图 tid=4 将区域号 1 写到 mapping[2]。
        // 这样每条边都能直接查 mapping[旧起点] 和 mapping[旧终点]。小图的结果为 [0,0,1,0,0,1]。
        getVerticesMapping<<<gridDimsForVertices, blockDimsForVertices, 0>>>(
            dClusteredVerticesIDs.get(), dNewVerticesIDs_.get(), dVerticesMapping.get(), verticesCount_);
        getLastCudaError("getVerticesMapping launch failed.");

        pools.uintVertices.put(dNewVerticesIDs_);
        pools.uintVertices.put(dClusteredVerticesIDs);
        pools.uintVertices.put(dSuccessors);

        // Invalidate self-loops in the reduced graph (the graph
        // produced by merging all old vertices that have
        // the same successor).
        // 从这里起一条旧边对应一个线程。两个端点若归入同一区域，收缩后就只剩一条自环。
        // 小图旧边 2 是 1→4，变成 0→0，标为无效。旧边 11 是 4→5，变成 0→1，保留。
        invalidateLoops<<<gridDimsForEdges, blockDimsForEdges, 0>>>(
            dStartpoints.get(), dVerticesMapping.get(), dEdges_.get(), edgesCount_);
        getLastCudaError("invalidateLoops launch failed.");

        // Calculate various information about the surviving
        // (new startpoints IDs and IDs of edges) and
        // non-surviving/contracted edges (their weights).
        thrust::device_ptr<uint> dNewStartpoints   = pools.uintEdges.get();
        thrust::device_ptr<uint> dSurvivedEdgesIDs = pools.uintEdges.get();

        // 有效边产生 (新起点, 旧边号)，无效边的起点键加上区域数，第二项设为 UINT_MAX。
        // 小图有效键为 0 或 1，无效键为 2 或 3。这样一次排序就能把待剔除项移到末尾。
        calculateEdgesInfo<<<gridDimsForEdges, blockDimsForEdges, 0>>>(dStartpoints.get(),
                                                                       dVerticesMapping.get(),
                                                                       dEdges_.get(),
                                                                       dWeights_.get(),
                                                                       dNewStartpoints.get(),
                                                                       dSurvivedEdgesIDs.get(),
                                                                       edgesCount_,
                                                                       newVerticesCount);
        getLastCudaError("calculateEdgesInfo launch failed.");

        pools.uintEdges.put(dStartpoints);

        // Group that information by the new startpoints IDs.
        // Keep in mind that we want to build new (reduced) graph and apply
        // the step of the algorithm to that one. Hence we need to
        // preserve the structure of the original graph: neighbours and
        // weights should be grouped by vertex.
        // 按新起点和旧边号成对排序。有效前缀为 (0,4)、(0,11)、(1,6)、(1,13)。
        // 两处像素边界各自贡献正反两条边。同一对区域之间仍可有多条权重不同的边。
        thrust::sort(thrust::make_zip_iterator(dNewStartpoints, dSurvivedEdgesIDs),
                     thrust::make_zip_iterator(dNewStartpoints + edgesCount_, dSurvivedEdgesIDs + edgesCount_));

        // Find the group of contracted edges.
        // find_if 返回第一个起点键 >= 区域数的位置。指针相减得到元素数，小图前 4 条有效。
        // 若没找到无效键，返回区间尾，指针差就是原边数。
        uint *invalidEdgesPtr =
            thrust::find_if(dNewStartpoints, dNewStartpoints + edgesCount_, IsGreaterEqualThan<uint>(newVerticesCount))
                .get();

        // Calculate how many edges there are in the reduced graph.
        uint validEdgesCount = static_cast<uint>(invalidEdgesPtr - dNewStartpoints.get());

        // Mark groups of edges corresponding to the same vertex in the
        // reduced graph.
        // 这次相邻比较是为了找每个区域第一条出边的位置。有效起点 [0,0,1,1] 应标成 [1,0,1,0]。
        thrust::adjacent_difference(
            dNewStartpoints, dNewStartpoints + edgesCount_, dEdgesFlags, thrust::not_equal_to<uint>());

        // 这次首项必须是 1，后面的筛选才会留下位置 0。cudaMemset 按字节填充，先将首个 uint
        // 的 4 个字节清零，再将最低地址的 1 个字节写成 1，在这里的小端设备上得到整数 1。
        cudaMemset((void *)dEdgesFlags.get(), 0, sizeof(uint));
        cudaMemset((void *)dEdgesFlags.get(), 1, 1);

        pools.uintEdges.put(dNewStartpoints);

        // Now we are able to build the reduced graph. See "Graph"
        // class for the details on the graph's internal structure.

        // Calculate vertices' offsets for the reduced graph.
        // counting_iterator 提供位置 [0,1,2,3]，identity 把同位置的标记交给 copy_if 判断。
        // 只有标记非零的位置被复制，新图 vertices = [0,2]。只检查有效前缀，忽略排序后的无效尾部。
        thrust::copy_if(thrust::make_counting_iterator(0U),
                        thrust::make_counting_iterator(validEdgesCount),
                        dEdgesFlags,
                        dVertices_,
                        cuda::std::identity())
            .get();

        pools.uintEdges.put(dEdgesFlags);

        // Build up a neighbourhood for each vertex in the reduced graph
        // (this includes recalculating edges' weights).
        // 过滤后重新算启动规模。小图原来有 14 条边，现在只要 4 个线程去写新边。
        calculateThreadsDistribution(validEdgesCount, blocksCount, threadsPerBlockCount);
        dim3 newGridDimsForEdges(blocksCount, 1, 1);
        dim3 newBlockDimsForEdges(threadsPerBlockCount, 1, 1);

        thrust::device_ptr<uint>  dNewEdges   = pools.uintEdges.get();
        thrust::device_ptr<float> dNewWeights = pools.floatEdges.get();

        // makeNewEdges 把旧终点映射到新区域，权重直接沿用旧边的色差。两个区域都能看到 188 和 189，
        // 下一轮各自选中 188。这里没有对两个区域的 RGB 求平均，也没有把平行边提前合成一条。
        makeNewEdges<<<newGridDimsForEdges, newBlockDimsForEdges, 0>>>(dSurvivedEdgesIDs.get(),
                                                                       dVerticesMapping.get(),
                                                                       dEdges_.get(),
                                                                       dWeights_.get(),
                                                                       dNewEdges.get(),
                                                                       dNewWeights.get(),
                                                                       validEdgesCount);
        getLastCudaError("makeNewEdges launch failed.");

        // 把新数组换到成员指针下，归还原来的两张表。小图下一轮的输入为
        // vertices = [0,2]，edges = [1,1,0,0]，weights = [188,189,188,189]。
        swap(dEdges_, dNewEdges);
        swap(dWeights_, dNewWeights);

        pools.uintEdges.put(dNewEdges);
        pools.floatEdges.put(dNewWeights);

        pools.uintEdges.put(dSurvivedEdgesIDs);

        // The graph's reconstruction is now finished.

        // Build new level of the segmentation tree. It is a trivial task
        // as we already have "dVerticesMapping" that contains all
        // sufficient information about the vertices' transformations.
        thrust::device_ptr<uint> dVerticesIDs        = pools.uintVertices.get();
        thrust::device_ptr<uint> dNewVerticesOffsets = pools.uintVertices.get();

        // 图已重建。现在换个方向组织数据，为每个新区域收集下一次展开时要访问的旧顶点。
        thrust::sequence(dVerticesIDs, dVerticesIDs + verticesCount_);

        // 这次按 mapping 的值分组，旧编号随键移动。小图实测 keys = [0,0,0,0,1,1]，
        // 成员顺序为 [0,1,3,4,2,5]。只要求每个区域的成员连续，组内顺序不影响着色。
        thrust::sort_by_key(dVerticesMapping, dVerticesMapping + verticesCount_, dVerticesIDs);

        // 每组只取第一项。丢掉重复压缩后的区域号，保留计数迭代器在各组开头产生的位置 [0,4]。
        // 注意这是成员表的偏移。刚才找出边得到 [0,2]，因为区域 0 有 4 个成员，却只有 2 条出边。
        thrust::unique_by_key_copy(dVerticesMapping,
                                   dVerticesMapping + verticesCount_,
                                   thrust::make_counting_iterator(0),
                                   thrust::make_discard_iterator(),
                                   dNewVerticesOffsets);

        // 原图也能验证这一点。首轮 484 号区域的成员位于 [2013,2016)，即像素 1280、1281、2560。
        // 同一顶点在新图中的出边位于 [3364,3370)，共 6 条。addLevel 只需保存还原成员关系的两张表。
        segmentations.addLevel(newVerticesCount, verticesCount_, dNewVerticesOffsets, dVerticesIDs);

        pools.uintVertices.put(dVerticesIDs);
        pools.uintVertices.put(dNewVerticesOffsets);
        pools.uintVertices.put(dVerticesMapping);

        // We can now safely set new counts for vertices and edges.
        // 旧数组的有效范围已经读完，下一轮只看新顶点数和有效边数。小图从 (6,14) 变成 (2,4)。
        verticesCount_ = newVerticesCount;
        edgesCount_    = validEdgesCount;

        return ALGORITHM_NOT_FINISHED;
    }

    uint verticesCount_;
    uint edgesCount_;

    thrust::device_ptr<uint>  dVertices_;
    thrust::device_ptr<uint>  dEdges_;
    thrust::device_ptr<float> dWeights_;

    thrust::device_ptr<uint> dOutputEdgesFlags_;
};

// Loads PPM image.
int loadImage(const char *filename, const char *executablePath, vector<uchar3> &data, uint &width, uint &height)
{
    const char *imagePath = sdkFindFilePath(filename, executablePath);

    if (imagePath == NULL) {
        return -1;
    }

    uchar       *dataHandle = NULL;
    unsigned int channels;

    // 默认的彩色 PPM 每个像素连续保存 R、G、B 三个字节，下面按一个 uchar3 对应一个像素来读。
    if (!__loadPPM(imagePath, &dataHandle, &width, &height, &channels)) {
        return -1;
    }

    // assign 将像素复制到主机 vector，完成后即可释放加载器返回的原始缓冲区。
    data.assign(reinterpret_cast<uchar3 *>(dataHandle), reinterpret_cast<uchar3 *>(dataHandle) + width * height);

    free(reinterpret_cast<void *>(dataHandle));

    return 0;
}

// uchar3 的三个分量在这里分别是 R、G、B。差值先用有符号 int 表示，平方求和后再开根。
// 例如 (46,50,49) 和 (45,49,48) 之差为 (1,1,1)，边权为 √3。图像坐标只决定谁能成为邻居。
inline float distance(const uchar3 &first, const uchar3 &second)
{
    int dx = static_cast<int>(first.x) - static_cast<int>(second.x);
    int dy = static_cast<int>(first.y) - static_cast<int>(second.y);
    int dz = static_cast<int>(first.z) - static_cast<int>(second.z);

    uint sqrResult = dx * dx + dy * dy + dz * dz;

    return sqrt(static_cast<float>(sqrResult));
}

// Builds a net-graph for the image with 4-connected pixels.
void buildGraph(const vector<uchar3> &image, uint width, uint height, Graph &graph)
{
    uint totalNodes = static_cast<uint>(image.size());

    // 顶点数 W×H。横向相邻对有 (W−1)×H，纵向有 (H−1)×W，每对都要记录两个方向。
    // 合计 4WH−2(W+H) 条有向边，1280×960 的默认图有 4910720 条，3×2 的小图有 14 条。
    graph.vertices.resize(totalNodes);
    graph.edges.reserve(4 * totalNodes - 2 * (width + height));
    // reserve 只改变容量。main 传入空 Graph 时，此处 edges.size() 仍为 0，
    // 所以这句并未为全部权重预留空间。下面 push_back 仍会按需扩容，产生正确的数据。
    graph.weights.reserve(graph.edges.size());

    uint edgesProcessed = 0;

    for (uint y = 0; y < height; ++y) {
        for (uint x = 0; x < width; ++x) {
            // 按行排列，x 向右，y 随行号向下，左上是 (0,0)。默认图 (1,1) 对应 1×1280+1 = 1281。
            uint          nodeIndex   = y * width + x;
            const uchar3 &centerPixel = image[nodeIndex];

            // 在插入当前像素的第一条边前记下已处理的边数。首行两角各有 2 条，其余 1278 个点各 3 条，
            // 共 3838 条。第二行第一个像素再占 3 条，故 vertices[1281] = 3841，下个起点为 3845。
            graph.vertices[nodeIndex] = edgesProcessed;

            // 按 y−1、y+1、x−1、x+1 的顺序写合法邻居，无对角线。按文件中的行序，y−1 是上一行。
            // 原图 1281 依次连到 1、2561、1280、1282。小图的 1 在首行，跳过上方后只剩 4、0、2。
            if (y > 0) {
                uint          lowerNodeIndex = (y - 1) * width + x;
                const uchar3 &lowerPixel     = image[lowerNodeIndex];

                graph.edges.push_back(lowerNodeIndex);
                graph.weights.push_back(distance(centerPixel, lowerPixel));

                ++edgesProcessed;
            }

            if (y + 1 < height) {
                uint          upperNodeIndex = (y + 1) * width + x;
                const uchar3 &upperPixel     = image[upperNodeIndex];

                graph.edges.push_back(upperNodeIndex);
                graph.weights.push_back(distance(centerPixel, upperPixel));

                ++edgesProcessed;
            }

            if (x > 0) {
                uint          leftNodeIndex = y * width + x - 1;
                const uchar3 &leftPixel     = image[leftNodeIndex];

                graph.edges.push_back(leftNodeIndex);
                graph.weights.push_back(distance(centerPixel, leftPixel));

                ++edgesProcessed;
            }

            if (x + 1 < width) {
                uint          rightNodeIndex = y * width + x + 1;
                const uchar3 &rightPixel     = image[rightNodeIndex];

                graph.edges.push_back(rightNodeIndex);
                graph.weights.push_back(distance(centerPixel, rightPixel));

                ++edgesProcessed;
            }
        }
    }
}

static char *kDefaultImageName = (char *)"test.ppm";

// 调用关系可以分成三段。CPU 把 RGB 变成带权图，GPU 反复找最小出边、收缩图，
// CPU 根据每轮保存的父子关系给原像素着色。看输出时要区分合并轮次和倒序的文件编号。
int main(int argc, char **argv)
{
    vector<uchar3> image;
    uint           imageWidth, imageHeight;
    char          *imageName;

    printf("%s Starting...\n\n", argv[0]);

    imageName = (char *)kDefaultImageName;

    // 省略 -file 时加载随示例提供的 test.ppm。换图会改变图大小和层数，末尾的对照文件仍然固定。
    if (checkCmdLineFlag(argc, (const char **)argv, "file")) {
        getCmdLineArgumentString(argc, (const char **)argv, "file", &imageName);
    }

    if (loadImage(imageName, argv[0], image, imageWidth, imageHeight) != 0) {
        printf("Failed to open <%s>, program exit...\n", imageName);
        exit(EXIT_FAILURE);
    }

    findCudaDevice(argc, (const char **)argv);

    Graph graph;
    // 这里先在主机按像素生成邻接关系。真正的图数据上传发生在 run 调用的 initalizeData 里。
    buildGraph(image, imageWidth, imageHeight, graph);

    Pyramid segmentations;

    cout << "* Building segmentation tree... ";
    cout.flush();

    SegmentationTreeBuilder algo;
    // 一轮将每个顶点与最相似的邻居连接，沿连接关系找代表，再把同组顶点收缩为一个。
    // 下一轮只在跨区域的边界上继续选择。输出是逐层变粗的像素分区，没有人物、车辆等类别标签。
    float                   elapsedTime = algo.run(graph, segmentations);

    cout << "done in " << elapsedTime << " (ms)" << endl;

    cout << "* Dumping levels for each tree..." << endl << endl;

    // 写到进程当前工作目录。默认输入会生成 10 张与原图等宽等高的 PPM，变化的是每层的区域数。
    segmentations.dump(imageWidth, imageHeight);

    bool bResults[2];

    // 内置检查只将第 00 和 09 两张图与参考文件按容差比较。使用自定义图时，
    // 即使已经完成建树与导出，这两个文件名或参考内容也可能与实际输出不符。
    bResults[0] = sdkComparePPM("level_00.ppm", sdkFindFilePath("ref_00.ppm", argv[0]), 5.0f, 0.15f, false);
    bResults[1] = sdkComparePPM("level_09.ppm", sdkFindFilePath("ref_09.ppm", argv[0]), 5.0f, 0.15f, false);

    exit((bResults[0] && bResults[1]) ? EXIT_SUCCESS : EXIT_FAILURE);
}

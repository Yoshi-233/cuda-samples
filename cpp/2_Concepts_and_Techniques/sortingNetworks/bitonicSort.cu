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

// Based on http://www.iti.fh-flensburg.de/lang/algorithmen/sortieren/bitonic/bitonicen.htm

#include <assert.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;
#include <helper_cuda.h>

#include "sortingNetworks_common.cuh"
#include "sortingNetworks_common.h"

/*
 * 主机入口 bitonicSort 在文件末尾。读核函数时先区分三个长度，所有下标从 0 开始。
 *   arrayLength   一组有多少项。批内的不同组各自有序即可。
 *   size          这一阶段要把多长的一段合成有序段，从 2、4、8 一直增加到 arrayLength。
 *   stride        当前一对元素相距多远。每个阶段从 size / 2 逐轮减半到 1。
 *
 * 一轮比较有固定的连线，元素的值只影响是否交换。打开同目录 sortingNetworks.html，
 * 勾选“跟随键 8”看同一个键由哪些线程接手，或点击 T2 看同一线程每轮负责的两个位置。
 */
////////////////////////////////////////////////////////////////////////////////
// Monolithic bitonic sort kernel for short arrays fitting into shared memory
////////////////////////////////////////////////////////////////////////////////
__global__ void
bitonicSortShared(uint *d_DstKey, uint *d_DstVal, uint *d_SrcKey, uint *d_SrcVal, uint arrayLength, uint dir)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // Shared memory storage for one or more short vectors
    // 两张表由本块 512 个线程共享，共占 8 KiB。原例首轮每组 64 项，一个块刚好装 16 组。
    // 演示每组 8 项时，实际给一个块 128 组输入。下面只展开第一组，由 T0～T3 负责比较。
    __shared__ uint s_key[SHARED_SIZE_LIMIT];
    __shared__ uint s_val[SHARED_SIZE_LIMIT];

    // Offset to the beginning of subbatch and load data
    // 每个线程先把自己的四个指针移到同一全局下标。块 0 的 T2 加载位置 2、514，
    // 如果还有块 1，它的 T2 就加载位置 1026、1538。两个块各自写入本块表中的位置 2、514。
    // 这样相邻线程在每次加载时读的是连续地址。稍后 T2 负责比较的下标还会随 stride 改变。
    d_SrcKey += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    d_SrcVal += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    d_DstKey += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    d_DstVal += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    s_key[threadIdx.x + 0]                       = d_SrcKey[0];
    s_val[threadIdx.x + 0]                       = d_SrcVal[0];
    s_key[threadIdx.x + (SHARED_SIZE_LIMIT / 2)] = d_SrcKey[(SHARED_SIZE_LIMIT / 2)];
    s_val[threadIdx.x + (SHARED_SIZE_LIMIT / 2)] = d_SrcVal[(SHARED_SIZE_LIMIT / 2)];

    /*
     * 本组输入键为 3 7 4 2 6 8 5 1，目标是降序。竖线只标出两个四项段的分界。
     * 前两阶段先让相邻段方向相反。每一行内的四对比较可并行，不同行按顺序执行。
     *
     *   size  stride   T0    T1    T2    T3       本轮结束后的键       键 8 的位置
     *      2       1   0,1   2,3   4,5   6,7      7 3 2 4 | 8 6 1 5    T2  5 → 4
     *      4       2   0,2   1,3   4,6   5,7      7 4 2 3 | 1 5 8 6    T2  4 → 6
     *      4       1   0,1   2,3   4,5   6,7      7 4 3 2 | 1 5 6 8    T3  6 → 7
     */
    for (uint size = 2; size < arrayLength; size <<= 1) {
        // Bitonic merge
        // size / 2 个线程负责一个 size 项的段。用对应的那一位判断段号奇偶，异或 1 时翻转方向。
        // dir = 0 时，size = 2 的方向为降、升、降、升。size = 4 时 T0、T1 降序，T2、T3 升序。
        uint ddd = dir ^ ((threadIdx.x & (size / 2)) != 0);

        for (uint stride = size / 2; stride > 0; stride >>= 1) {
            // 第一次等所有线程搬完数据。之后每轮先等上轮读写结束，包括换到下一个 size 的时候。
            // 例如第一轮 T3 把 1 写到 s_key[6]，下一轮 T2 读位置 4、6，不能提前读到旧的 5。
            cg::sync(cta);
            // 每 2 × stride 项分成左右两半，线程 t 把左半第 r 项和右半第 r 项配对。
            // stride 是 2 的幂，r = t & (stride - 1) 等于 t % stride。
            // 写成 t = q × stride + r，左端位置就是 q × 2 × stride + r = 2 × t - r。
            // 例如 t = 2、stride = 2，pos = 4 - (2 & 1) = 4，这次比较位置 4、6。
            uint pos = 2 * threadIdx.x - (threadIdx.x & (stride - 1));
            Comparator(s_key[pos + 0], s_val[pos + 0], s_key[pos + stride], s_val[pos + stride], ddd);
        }
    }

    // ddd == dir for the last bitonic merge step
    /*
     * 现在前四项递减，后四项递增，形成双调序列。最后合并一整组时各组都要按传入的 dir 排列。
     * 若仍按段号交替翻转，批内相邻两组就会排成相反方向。因此这里把最后一个 size 单独拿出来。
     *
     *   size  stride   T0    T1    T2    T3       本轮结束后的键       键 8 的位置
     *      8       4   0,4   1,5   2,6   3,7      7 5 6 8 | 1 4 3 2    T3  7 → 3
     *      8       2   0,2   1,3   4,6   5,7      7 8 6 5 | 3 4 1 2    T1  3 → 1
     *      8       1   0,1   2,3   4,5   6,7      8 7 6 5 | 4 3 2 1    T0  1 → 0
     *
     * 隔 4 比完，大的四个数已在左边，各半内部仍需继续合并。最后 s_val 为 5 1 4 6 2 0 3 7。
     */
    {
        for (uint stride = arrayLength / 2; stride > 0; stride >>= 1) {
            cg::sync(cta);
            uint pos = 2 * threadIdx.x - (threadIdx.x & (stride - 1));
            Comparator(s_key[pos + 0], s_val[pos + 0], s_key[pos + stride], s_val[pos + stride], dir);
        }
    }

    // 最后一轮 T1 比较位置 2、3，负责把位置 2 写回显存的却是 T2。全块等最后一次交换完成，
    // 再按最初搬入的布局写回。此时块 0 的 T0 把 (8,5) 写到全局下标 0，键 8 来自输入下标 5。
    cg::sync(cta);
    d_DstKey[0]                       = s_key[threadIdx.x + 0];
    d_DstVal[0]                       = s_val[threadIdx.x + 0];
    d_DstKey[(SHARED_SIZE_LIMIT / 2)] = s_key[threadIdx.x + (SHARED_SIZE_LIMIT / 2)];
    d_DstVal[(SHARED_SIZE_LIMIT / 2)] = s_val[threadIdx.x + (SHARED_SIZE_LIMIT / 2)];
}

////////////////////////////////////////////////////////////////////////////////
// Bitonic sort kernel for large arrays (not fitting into shared memory)
////////////////////////////////////////////////////////////////////////////////
// Bottom-level bitonic sort
// Almost the same as bitonicSortShared with the exception of
// even / odd subarrays being sorted in opposite directions
// Bitonic merge accepts both
// Ascending | descending or descending | ascending sorted pairs
/*
 * 长数组的第一次启动。拿一组 2048 项单独演示，输入键是 1～2048，值是原下标 0～2047。
 * 两个块各排连续的 1024 项。先在块内构造一降一升的两个 512 项子段，再由块号决定
 * 本块最后合并的方向。这个阶段没有接收最终的 dir，目标是给下一次合并准备方向相反的两段。
 */
__global__ void bitonicSortShared1(uint *d_DstKey, uint *d_DstVal, uint *d_SrcKey, uint *d_SrcVal)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // Shared memory storage for current subarray
    __shared__ uint s_key[SHARED_SIZE_LIMIT];
    __shared__ uint s_val[SHARED_SIZE_LIMIT];

    // Offset to the beginning of subarray and load data
    d_SrcKey += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    d_SrcVal += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    d_DstKey += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    d_DstVal += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    s_key[threadIdx.x + 0]                       = d_SrcKey[0];
    s_val[threadIdx.x + 0]                       = d_SrcVal[0];
    s_key[threadIdx.x + (SHARED_SIZE_LIMIT / 2)] = d_SrcKey[(SHARED_SIZE_LIMIT / 2)];
    s_val[threadIdx.x + (SHARED_SIZE_LIMIT / 2)] = d_SrcVal[(SHARED_SIZE_LIMIT / 2)];

    for (uint size = 2; size < SHARED_SIZE_LIMIT; size <<= 1) {
        // Bitonic merge
        uint ddd = (threadIdx.x & (size / 2)) != 0;

        for (uint stride = size / 2; stride > 0; stride >>= 1) {
            cg::sync(cta);
            uint pos = 2 * threadIdx.x - (threadIdx.x & (stride - 1));
            Comparator(s_key[pos + 0], s_val[pos + 0], s_key[pos + stride], s_val[pos + stride], ddd);
        }
    }

    // Odd / even arrays of SHARED_SIZE_LIMIT elements
    // sorted in opposite directions
    // 偶数块 ddd = 0 做降序，奇数块 ddd = 1 做升序。两个块写回后，全局下标 1023 和 1024 之间是分界。
    //   块 0 写回 1024 1023 … 2 1  |  块 1 写回 1025 1026 … 2047 2048
    // 键和原下标都要写回全局内存。块执行完毕后，本块的共享内存就结束了生命周期。
    uint ddd = blockIdx.x & 1;
    {
        for (uint stride = SHARED_SIZE_LIMIT / 2; stride > 0; stride >>= 1) {
            cg::sync(cta);
            uint pos = 2 * threadIdx.x - (threadIdx.x & (stride - 1));
            Comparator(s_key[pos + 0], s_val[pos + 0], s_key[pos + stride], s_val[pos + stride], ddd);
        }
    }

    cg::sync(cta);
    d_DstKey[0]                       = s_key[threadIdx.x + 0];
    d_DstVal[0]                       = s_val[threadIdx.x + 0];
    d_DstKey[(SHARED_SIZE_LIMIT / 2)] = s_key[threadIdx.x + (SHARED_SIZE_LIMIT / 2)];
    d_DstVal[(SHARED_SIZE_LIMIT / 2)] = s_val[threadIdx.x + (SHARED_SIZE_LIMIT / 2)];
}

// Bitonic merge iteration for stride >= SHARED_SIZE_LIMIT
/*
 * 长数组的第二次启动，每个线程只处理一对。单组 2048 项、stride = 1024 时，
 * 启动 4 块 × 256 线程，共做 1024 对比较。这里的块号和上次启动的块号没有继承关系。
 *   全局编号 0 比较 (0,1024)，编号 1 比较 (1,1025)，一直到编号 1023 比较 (1023,2047)。
 *   这些位置跨过了上一步的分段边界，需要从全局内存读取两边的结果。
 */
__global__ void bitonicMergeGlobal(uint *d_DstKey,
                                   uint *d_DstVal,
                                   uint *d_SrcKey,
                                   uint *d_SrcVal,
                                   uint  arrayLength,
                                   uint  size,
                                   uint  stride,
                                   uint  dir)
{
    // 一组 arrayLength 项有 arrayLength / 2 个比较。用全局编号计算整批地址，用组内编号计算方向。
    // 比如每组 2048 项，全局编号 1024 是第二组的第一个比较，掩码 1023 将它映射回组内编号 0。
    uint global_comparatorI = blockIdx.x * blockDim.x + threadIdx.x;
    uint comparatorI        = global_comparatorI & (arrayLength / 2 - 1);

    // Bitonic merge
    // 跟踪块 3 的 T255。全局编号 g = 3 × 256 + 255 = 1023，组内编号也是 1023。
    // size = 2048，dir = 0，1023 & 1024 为 0，因此 ddd = 0。pos = 2 × 1023 - (1023 & 1023) = 1023。
    uint ddd = dir ^ ((comparatorI & (size / 2)) != 0);
    uint pos = 2 * global_comparatorI - (global_comparatorI & (stride - 1));

    // 取全局位置 1023 的 (1,0) 和位置 2047 的 (2048,2047)，先把两对数据都读进当前线程的局部变量。
    uint keyA = d_SrcKey[pos + 0];
    uint valA = d_SrcVal[pos + 0];
    uint keyB = d_SrcKey[pos + stride];
    uint valB = d_SrcVal[pos + stride];

    Comparator(keyA, valA, keyB, valB, ddd);

    // 降序交换，(2048,2047) 写到 1023，(1,0) 写到 2047。该轮的位置对互不重叠，
    // 所以允许 d_SrcKey 和 d_DstKey 指向同一份数组，Val 也一样。下一轮由同一流中的下一次启动接手。
    // 这一轮结束后为 1025 1026 … 2048 | 1024 1023 … 1。较大的 1024 项已全部在左半，左半仍是升序。
    d_DstKey[pos + 0]      = keyA;
    d_DstVal[pos + 0]      = valA;
    d_DstKey[pos + stride] = keyB;
    d_DstVal[pos + stride] = valB;
}

// Combined bitonic merge steps for
// size > SHARED_SIZE_LIMIT and stride = [1 .. SHARED_SIZE_LIMIT / 2]
/*
 * 单组 2048 项的第三次启动。stride 从 512 开始，比较的两个位置总在同一个对齐的
 * 2 × stride 项区间里。区间长度依次为 1024、512、256、…、2，都能整分 1024。
 * 因此每对位置都落在同一块负责的 1024 项中，两块各加载一次就能独立做完十轮。
 */
__global__ void bitonicMergeShared(uint *d_DstKey,
                                   uint *d_DstVal,
                                   uint *d_SrcKey,
                                   uint *d_SrcVal,
                                   uint  arrayLength,
                                   uint  size,
                                   uint  dir)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // Shared memory storage for current subarray
    __shared__ uint s_key[SHARED_SIZE_LIMIT];
    __shared__ uint s_val[SHARED_SIZE_LIMIT];

    d_SrcKey += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    d_SrcVal += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    d_DstKey += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    d_DstVal += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    s_key[threadIdx.x + 0]                       = d_SrcKey[0];
    s_val[threadIdx.x + 0]                       = d_SrcVal[0];
    s_key[threadIdx.x + (SHARED_SIZE_LIMIT / 2)] = d_SrcKey[(SHARED_SIZE_LIMIT / 2)];
    s_val[threadIdx.x + (SHARED_SIZE_LIMIT / 2)] = d_SrcVal[(SHARED_SIZE_LIMIT / 2)];

    // Bitonic merge
    // size 仍为 2048。比较的方向沿用这次合并在整组中的方向，pos 则只需计算本块表内的下标。
    // 举例，块 1 的 T0 是全局编号 512，stride = 1 时比较本块位置 0、1，即全局位置 1024、1025。
    uint comparatorI = UMAD(blockIdx.x, blockDim.x, threadIdx.x) & ((arrayLength / 2) - 1);
    uint ddd         = dir ^ ((comparatorI & (size / 2)) != 0);

    /*
     * 在块 0 跟着最大键走。表中线程号和位置均从本块的 0 开始计数。键 2048 的 Val 始终为 2047。
     *
     *   stride    线程       比较位置       读入的键           2048 到达
     *      512    T511      511,1023      1536,2048             511
     *      256    T255      255,511       1792,2048             255
     *      128    T127      127,255       1920,2048             127
     *       64    T63        63,127       1984,2048              63
     *       32    T31        31,63        2016,2048              31
     *       16    T15        15,31        2032,2048              15
     *        8    T7          7,15        2040,2048               7
     *        4    T3          3,7         2044,2048               3
     *        2    T1          1,3         2046,2048               1
     *        1    T0          0,1         2047,2048               0
     *
     * 每轮开始前 cg::sync(cta) 等本块所有线程到达。第二轮的 T255 要等第一轮 T511 写好位置 511。
     * 其余比较对也在同一轮并行处理。表中每行只挑出了含最大键的那一对。
     */
    for (uint stride = SHARED_SIZE_LIMIT / 2; stride > 0; stride >>= 1) {
        cg::sync(cta);
        uint pos = 2 * threadIdx.x - (threadIdx.x & (stride - 1));
        Comparator(s_key[pos + 0], s_val[pos + 0], s_key[pos + stride], s_val[pos + stride], ddd);
    }

    // 全块等最后一轮交换结束后写回。此例输出 2048 … 1025 | 1024 … 1，第一项是 (2048,2047)。
    cg::sync(cta);
    d_DstKey[0]                       = s_key[threadIdx.x + 0];
    d_DstVal[0]                       = s_val[threadIdx.x + 0];
    d_DstKey[(SHARED_SIZE_LIMIT / 2)] = s_key[threadIdx.x + (SHARED_SIZE_LIMIT / 2)];
    d_DstVal[(SHARED_SIZE_LIMIT / 2)] = s_val[threadIdx.x + (SHARED_SIZE_LIMIT / 2)];
}

////////////////////////////////////////////////////////////////////////////////
// Interface function
////////////////////////////////////////////////////////////////////////////////
// Helper function (also used by odd-even merge sort)
/*
 * 对非零 L 反复除以 2，直到只剩奇数。设计上返回奇数部分，并通过 *log2L 传出除以 2 的次数。
 * 例如 12 = 3 × 2^2，余因子 3。2048 = 1 × 2^11，余因子 1，所以 2048 是 2 的幂。
 * 0 右移仍然是 0，需要提前返回。
 *
 * 阅读原例时留意下面的 *log2L++。后缀 ++ 优先，实际解析为 *(log2L++)，会移动指针，
 * 计数仍为 0。调用者只传了一个 uint 的地址，再次递增指针就可能超出合法范围。
 * 要增加所指整数应写 (*log2L)++。两处排序入口只检查返回的奇数部分，所以样例能漏掉计数错误。
 * 学习分支保留原句，单独的修复见 NVIDIA/cuda-samples PR #490。
 */
extern "C" uint factorRadix2(uint *log2L, uint L)
{
    if (!L) {
        *log2L = 0;
        return 0;
    }
    else {
        for (*log2L = 0; (L & 1) == 0; L >>= 1, *log2L++)
            ;

        return L;
    }
}

extern "C" uint
bitonicSort(uint *d_DstKey, uint *d_DstVal, uint *d_SrcKey, uint *d_SrcVal, uint batchSize, uint arrayLength, uint dir)
{
    // Nothing to sort
    if (arrayLength < 2)
        return 0;

    // Only power-of-two array lengths are supported by this implementation
    uint log2L;
    uint factorizationRemainder = factorRadix2(&log2L, arrayLength);
    // 正整数反复除 2 后只剩 1，说明长度满足要求。定义 NDEBUG 时 assert 不执行，调用者仍须保证输入有效。
    assert(factorizationRemainder == 1);

    dir = (dir != 0);

    // 主机启动入口。前四个参数依次是设备上的输出键、输出值、输入键、输入值。
    // 原例总量固定为 1048576 项，因此共享内存版本总是 1024 块，每块 512 线程，每线程搬两项。
    uint blockCount  = batchSize * arrayLength / SHARED_SIZE_LIMIT;
    uint threadCount = SHARED_SIZE_LIMIT / 2;

    if (arrayLength <= SHARED_SIZE_LIMIT) {
        // 核函数总会搬满 1024 项，没有为不满一块的末尾做保护。
        // 用 8 项跟读时可以提供 128 组，128 × 8 = 1024。单独给 1 组 8 项会得到 blockCount = 0。
        assert((batchSize * arrayLength) % SHARED_SIZE_LIMIT == 0);
        bitonicSortShared<<<blockCount, threadCount>>>(d_DstKey, d_DstVal, d_SrcKey, d_SrcVal, arrayLength, dir);
    }
    else {
        /*
         * 长度 2048 时只有一个合并阶段，size = 2048。下表是块数 × 每块线程数。
         *
         *   核函数                  演示的 1 组       main 的 512 组      工作
         *   bitonicSortShared1       2 × 512          1024 × 512         每段 1024 项，相邻段方向相反
         *   bitonicMergeGlobal       4 × 256          2048 × 256         只做 stride = 1024 的跨段比较
         *   bitonicMergeShared       2 × 512          1024 × 512         一次做完 stride = 512 到 1
         *
         * 三次启动由 CPU 提交到同一默认流。GPU 按顺序执行，上一阶段写回后下一阶段才能读。
         * CPU 可以继续提交后续工作，不必在相邻启动之间调用 cudaDeviceSynchronize。
         * cg::sync(cta) 只协调同一块里的线程，跨块的阶段交接靠同一流中的核函数先后顺序。
         */
        bitonicSortShared1<<<blockCount, threadCount>>>(d_DstKey, d_DstVal, d_SrcKey, d_SrcVal);

        for (uint size = 2 * SHARED_SIZE_LIMIT; size <= arrayLength; size <<= 1)
            for (unsigned stride = size / 2; stride > 0; stride >>= 1)
                if (stride >= SHARED_SIZE_LIMIT) {
                    // 每个线程做一次比较，每块 256 个线程处理 512 项。源和目标都指向刚才的输出数组。
                    bitonicMergeGlobal<<<(batchSize * arrayLength) / 512, 256>>>(
                        d_DstKey, d_DstVal, d_DstKey, d_DstVal, arrayLength, size, stride, dir);
                }
                else {
                    // 此时 stride 已到 512，剩余十轮在核函数内做完，所以只传 size，不需要额外传 stride。
                    bitonicMergeShared<<<blockCount, threadCount>>>(
                        d_DstKey, d_DstVal, d_DstKey, d_DstVal, arrayLength, size, dir);
                    // 只退出内层循环。若 arrayLength = 4096，外层还会进入 size = 4096，
                    // 先做 2048、1024 两轮全局比较，再启动一次块内合并完成 512 到 1。
                    break;
                }
    }

    // 返回给 main 打印 Workgroup。这个数值只描述共享内存核函数的块大小，完成时间由调用者同步后测量。
    return threadCount;
}

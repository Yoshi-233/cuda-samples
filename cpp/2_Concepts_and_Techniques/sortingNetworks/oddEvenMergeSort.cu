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

// Based on http://www.iti.fh-flensburg.de/lang/algorithmen/sortieren/networks/oemen.htm


#include <assert.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

#include <helper_cuda.h>

#include "sortingNetworks_common.cuh"
#include "sortingNetworks_common.h"

////////////////////////////////////////////////////////////////////////////////
// Monolithic Bacther's sort kernel for short arrays fitting into shared memory
////////////////////////////////////////////////////////////////////////////////
/*
 * 对照 bitonicSort.cu 来读。两个实现都提前规定好每轮比较哪两个下标，都用同一个 Comparator。
 * 双调合并先把相邻两段排成相反方向。奇偶归并先把两段都排成目标方向，再分别合并偶数下标
 * 和奇数下标上的元素，最后调整交错位置。“奇偶”说的是位置，键本身可以是任意奇数或偶数。
 *
 * 本文件的主机入口是末尾的 oddEvenMergeSort。默认 CMake 目标只运行双调排序。
 * 同目录 sortingNetworks.html 的第 03 节可切换步长，展开底部的 8 项算例可按颜色分开看奇偶位置。
 */
__global__ void
oddEvenMergeSortShared(uint *d_DstKey, uint *d_DstVal, uint *d_SrcKey, uint *d_SrcVal, uint arrayLength, uint dir)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // Shared memory storage for one or more small vectors
    __shared__ uint s_key[SHARED_SIZE_LIMIT];
    __shared__ uint s_val[SHARED_SIZE_LIMIT];

    // Offset to the beginning of subbatch and load data
    // 仍然是每块 512 线程装入 1024 项。以长度 8 为例，每块有 128 组，T0～T3 比较第一组。
    // 块 0 的 T2 搬的是 2、514，开始比较之后才按当前步长重新计算位置。
    d_SrcKey += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    d_SrcVal += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    d_DstKey += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    d_DstVal += blockIdx.x * SHARED_SIZE_LIMIT + threadIdx.x;
    s_key[threadIdx.x + 0]                       = d_SrcKey[0];
    s_val[threadIdx.x + 0]                       = d_SrcVal[0];
    s_key[threadIdx.x + (SHARED_SIZE_LIMIT / 2)] = d_SrcKey[(SHARED_SIZE_LIMIT / 2)];
    s_val[threadIdx.x + (SHARED_SIZE_LIMIT / 2)] = d_SrcVal[(SHARED_SIZE_LIMIT / 2)];

    /*
     * 将 3 7 4 2 6 8 5 1 按降序排。下面是每轮比较完成后的键，横线表示该线程这轮跳过比较。
     *   size  stride    T0    T1    T2    T3       键的排列
     *      2       1    0,1   2,3   4,5   6,7      7 3 4 2 | 8 6 5 1
     *      4       2    0,2   1,3   4,6   5,7      7 3 4 2 | 8 6 5 1
     *      4       1     -    1,2    -    5,6      7 4 3 2 | 8 6 5 1
     *      8       4    0,4   1,5   2,6   3,7      8 6 5 2 | 7 4 3 1
     *      8       2     -     -    2,4   3,5      8 6 7 4 | 5 2 3 1
     *      8       1     -    1,2   3,4   5,6      8 7 6 5 | 4 3 2 1
     *
     * 第五轮后分开读，位置 0、2、4、6 为 8 7 5 3，位置 1、3、5、7 为 6 4 2 1。两组各自有序。
     * 余下要处理的是中间相邻的奇、偶位置。最后一轮 (3,4) 仍然跨过了原先两个四项段的分界。
     */
    for (uint size = 2; size <= arrayLength; size <<= 1) {
        uint stride = size / 2;
        // offset 表示线程在当前 size 项这段所用的 size / 2 个线程里的编号。
        // 只在进入该 size 时计算一次。size = 8 时，T0～T3 得到 0、1、2、3，T4 从 0 重新开始。
        uint offset = threadIdx.x & (stride - 1);

        {
            // 每个 size 的首轮，所有线程都比较 (pos, pos + stride)，两边用同一目标方向。
            // size = 8 时，T2 的 pos = 4 - (2 & 3) = 2，取位置 2、6 的 3、5，交换成 5、3。
            cg::sync(cta);
            uint pos = 2 * threadIdx.x - (threadIdx.x & (stride - 1));
            Comparator(s_key[pos + 0], s_val[pos + 0], s_key[pos + stride], s_val[pos + stride], dir);
            stride >>= 1;
        }

        for (; stride > 0; stride >>= 1) {
            // 只跳过本轮不需要的比较。所有线程仍要等上轮写完，因此同步放在 if 外面。
            cg::sync(cta);
            uint pos = 2 * threadIdx.x - (threadIdx.x & (stride - 1));

            // 后续轮次把比较向左移一个 stride。offset 仍按初始步长算，用来拦住会越过本段左端的配对。
            // 当 stride = 2，T0、T1 跳过，T2 的 pos = 4，比较 (2,4)，把 5、7 换成 7、5。
            // 当 stride = 1，只有 T0 跳过，T2 的 pos 仍为 4，比较 (3,4)，把 4、5 换成 5、4。
            // 对下一组的 T4 同样要跳过 (7,8)，否则会把两个独立数组串在一起。
            if (offset >= stride)
                Comparator(s_key[pos - stride], s_val[pos - stride], s_key[pos + 0], s_val[pos + 0], dir);
        }
    }

    // 等所有最后一轮的写入结束，按搬入时的下标写回。第一组键值对应的原下标为 5 1 4 6 2 0 3 7。
    cg::sync(cta);
    d_DstKey[0]                       = s_key[threadIdx.x + 0];
    d_DstVal[0]                       = s_val[threadIdx.x + 0];
    d_DstKey[(SHARED_SIZE_LIMIT / 2)] = s_key[threadIdx.x + (SHARED_SIZE_LIMIT / 2)];
    d_DstVal[(SHARED_SIZE_LIMIT / 2)] = s_val[threadIdx.x + (SHARED_SIZE_LIMIT / 2)];
}

////////////////////////////////////////////////////////////////////////////////
// Odd-even merge sort iteration kernel
// for large arrays (not fitting into shared memory)
////////////////////////////////////////////////////////////////////////////////
__global__ void oddEvenMergeGlobal(uint *d_DstKey,
                                   uint *d_DstVal,
                                   uint *d_SrcKey,
                                   uint *d_SrcVal,
                                   uint  arrayLength,
                                   uint  size,
                                   uint  stride,
                                   uint  dir)
{
    // 一次启动只做一个步长。这里用整批的全局线程编号 g，每个块 256 线程，块 2 的 T0 就是 g = 512。
    uint global_comparatorI = blockIdx.x * blockDim.x + threadIdx.x;

    // Odd-even merge
    uint pos = 2 * global_comparatorI - (global_comparatorI & (stride - 1));

    if (stride < size / 2) {
        // 核函数每次启动都要重新算 offset，仍用该阶段的初始步长 size / 2。
        // 以 size = 2048、g = 512 为例，offset = 512。步长从 512 减到 1，pos 一直是 1024。
        uint offset = global_comparatorI & ((size / 2) - 1);

        if (offset >= stride) {
            // 步长 512 比较 (512,1024)，步长 256 比较 (768,1024)，步长 1 仍要比较 (1023,1024)。
            // 对照双调合并，最后一轮全局编号 512 在块 1 的 T0 上，比较 (1024,1025)，两项都在右边。
            uint keyA = d_SrcKey[pos - stride];
            uint valA = d_SrcVal[pos - stride];
            uint keyB = d_SrcKey[pos + 0];
            uint valB = d_SrcVal[pos + 0];

            Comparator(keyA, valA, keyB, valB, dir);

            d_DstKey[pos - stride] = keyA;
            d_DstVal[pos - stride] = valA;
            d_DstKey[pos + 0]      = keyB;
            d_DstVal[pos + 0]      = valB;
        }
    }
    else {
        // 每个合并阶段先走这里。size = 2048、stride = 1024 时，g = 512 比较 (512,1536)。
        // 在同一步长内，每个被选中的位置只有一个线程负责，可以从输出数组读出一对再写回原位置。
        uint keyA = d_SrcKey[pos + 0];
        uint valA = d_SrcVal[pos + 0];
        uint keyB = d_SrcKey[pos + stride];
        uint valB = d_SrcVal[pos + stride];

        Comparator(keyA, valA, keyB, valB, dir);

        d_DstKey[pos + 0]      = keyA;
        d_DstVal[pos + 0]      = valA;
        d_DstKey[pos + stride] = keyB;
        d_DstVal[pos + stride] = valB;
    }
}

////////////////////////////////////////////////////////////////////////////////
// Interface function
////////////////////////////////////////////////////////////////////////////////
// Helper function
// 实现在 bitonicSort.cu，两个入口都检查除尽因子 2 后的余数是否为 1。
extern "C" uint factorRadix2(uint *log2L, uint L);

extern "C" void oddEvenMergeSort(uint *d_DstKey,
                                 uint *d_DstVal,
                                 uint *d_SrcKey,
                                 uint *d_SrcVal,
                                 uint  batchSize,
                                 uint  arrayLength,
                                 uint  dir)
{
    // Nothing to sort
    if (arrayLength < 2)
        return;

    // Only power-of-two array lengths are supported by this implementation
    uint log2L;
    uint factorizationRemainder = factorRadix2(&log2L, arrayLength);
    assert(factorizationRemainder == 1);

    dir = (dir != 0);

    uint blockCount  = (batchSize * arrayLength) / SHARED_SIZE_LIMIT;
    uint threadCount = SHARED_SIZE_LIMIT / 2;

    if (arrayLength <= SHARED_SIZE_LIMIT) {
        // 这个断言只检查一块能装下整数个组。blockCount 使用整数除法，调用者还要保证总项数填满整块。
        // 例如 128 组 × 8 项恰好填一块。若只有 129 组，最后 8 项会落在块数计算舍去的余数里。
        assert(SHARED_SIZE_LIMIT % arrayLength == 0);
        oddEvenMergeSortShared<<<blockCount, threadCount>>>(d_DstKey, d_DstVal, d_SrcKey, d_SrcVal, arrayLength, dir);
    }
    else {
        // 降序时，相邻的两个 1024 项段都先排成降序。下一阶段再把两段合成一段。
        oddEvenMergeSortShared<<<blockCount, threadCount>>>(
            d_DstKey, d_DstVal, d_SrcKey, d_SrcVal, SHARED_SIZE_LIMIT, dir);

        for (uint size = 2 * SHARED_SIZE_LIMIT; size <= arrayLength; size <<= 1)
            for (unsigned stride = size / 2; stride > 0; stride >>= 1) {
                // Unlike with bitonic sort, combining bitonic merge steps with
                // stride = [SHARED_SIZE_LIMIT / 2 .. 1] seems to be impossible as there
                // are dependencies between data elements crossing the SHARED_SIZE_LIMIT
                // borders
                // 即使只剩相邻比较也可能跨过原来的 1024 项分界，不能直接让两段各自在块内做完剩余轮次。
                // 本实现每轮由一次启动完成，同一流中的下一次启动读到上一轮的结果。单组 2048 项时，
                // 预排 1 次，合并 11 次，共 12 次启动。双调版本共 3 次，耗时比例需要单独测量。
                oddEvenMergeGlobal<<<(batchSize * arrayLength) / 512, 256>>>(
                    d_DstKey, d_DstVal, d_DstKey, d_DstVal, arrayLength, size, stride, dir);
            }
    }
}

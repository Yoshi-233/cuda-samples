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

// This is a basic, recursive bitonic sort taken from
// http://www.iti.fh-flensburg.de/lang/algorithmen/sortieren/bitonic/oddn.htm
//
// The parallel code is based on:
// http://www.tools-of-computing.com/tc/CS/Sorts/bitonic_sort.htm
//
// The multithread code is from me.

#include <cooperative_groups.h>
#include <stdio.h>

namespace cg = cooperative_groups;

#include "cdpQuicksort.h"

// Inline PTX call to return index of highest non-zero bit in a word
// 和主文件的 __qsflo 类似，通过最高置位求补齐长度。这里由超过 1024 的大段备用路径使用。
static __device__ __forceinline__ unsigned int __btflo(unsigned int word)
{
    unsigned int ret;
    asm volatile("bfind.u32 %0, %1;" : "=r"(ret) : "r"(word));
    return ret;
}

////////////////////////////////////////////////////////////////////////////////
//
//  qcompare
//
//  Comparison function. Note difference from libc standard in
//  that we take by reference, not by pointer. I can't figure
//  out how to get a template-to-pointer specialisation working.
//  Perhaps it requires a class?
//
////////////////////////////////////////////////////////////////////////////////
__device__ __forceinline__ int qcompare(unsigned &val1, unsigned &val2)
{
    return (val1 > val2) ? 1 : (val1 == val2) ? 0 : -1;
}

////////////////////////////////////////////////////////////////////////////////
//
//  Basic any-N bitonic sort. We sort "len" elements of "indata", starting
//  from the "offset" elements into the input data array. Note that "outdata"
//  can safely be the same as "indata" for an in-place sort (we stage through
//  shared memory).
//
//  We handle non-power-of-2 sizes by padding out to the next largest power of
//  2.
//  This is the fully-generic version, for sorting arbitrary data which does not
//  have a clear "maximum" value. We track "invalid" entries in a separate array
//  to make sure that they always sorts as "max value" elements. A template
//  parameter "OOR" allows specialisation to optimise away the invalid tracking.
//
//  We can do a more specialised version for int/longlong/flat/double, in which
//  we pad out the array with max-value-of-type elements. That's another
//  function.
//
//  The last step copies from indata -> outdata... the rest is done in-place.
//  We use shared memory as temporary storage, which puts an upper limit on
//  how much data we can sort per block.
//
////////////////////////////////////////////////////////////////////////////////
// 【常规收尾】取 1025 个输入首次分区的右段，offset = 486，len = 539。本块实际启动 1024 个线程。
static __device__ __forceinline__ void
bitonicsort_kernel(unsigned *indata, unsigned *outdata, unsigned int offset, unsigned int len, cg::thread_block cta)
{
    // 整块共享同一份 1024 个 unsigned，合计 4096 字节。排序中数据在格子之间换位，线程编号不动。
    __shared__ unsigned sortbuf[1024]; // Max of 1024 elements - TODO: make this dynamic

    // First copy data into shared memory.
    // 线程 36 读 S[486 + 36] = 8，存入 sortbuf[36]。线程 539～1023 也必须参加后面的同步和比较。
    unsigned int inside  = (threadIdx.x < len);
    // 无效位置填最大值，最终整段升序时它们不会挤走较小的真实元素。最后只写回 len 个数。
    sortbuf[threadIdx.x] = inside ? indata[threadIdx.x + offset] : 0xffffffffu;
    // 等本块把整张表填好，才能在第一轮中读到搭档装入的值。
    cg::sync(cta);

    // Now the sort loops
    // Here, "k" is the sort level (remember bitonic does a multi-level butterfly
    // style sort)
    // and "j" is the partner element in the butterfly.
    // Two threads each work on one butterfly, because the read/write needs to
    // happen
    // simultaneously
    // k 是本阶段的分组长度。2、4、8 直到 1024，共 10 个阶段，相邻组的有序方向交替。
    for (unsigned int k = 2; k <= blockDim.x; k *= 2) // Butterfly stride increments in powers of 2
    {
        // j 是本步配对距离。每阶段依次减半到 1，1024 个线程一共做 1 + 2 + ... + 10 = 55 步。
        for (unsigned int j = k >> 1; j > 0; j >>= 1) // Strides also in powers of to, up to <k
        {
            // 异或只翻转 j 对应的那一位，双方正好互指。线程 36 在 j = 2 时配 38，在 j = 1 时配 37。
            unsigned int swap_idx  = threadIdx.x ^ j; // Index of element we're compare-and-swapping with
            unsigned     my_elem   = sortbuf[threadIdx.x];
            unsigned     swap_elem = sortbuf[swap_idx];

            // 第一次屏障保护本步读取旧值。所有线程把两个数读到私有变量后，才可以覆盖别人的格子。
            cg::sync(cta);

            // The k'th bit of my threadid (and hence my sort item ID)
            // determines if we sort ascending or descending.
            // However, since threads are reading from the top AND the bottom of
            // the butterfly, if my ID is > swap_idx, then ascending means mine<swap.
            // Finally, if either my_elem or swap_elem is out of range, then it
            // ALWAYS acts like it's the largest number.
            // Confusing? It saves us two writes though.
            // 看 k = 4、j = 1。36 & 4 和 37 & 4 都是 4，因此这一组要降序，较大的数应在前面。
            unsigned int ascend  = k * (swap_idx < threadIdx.x);
            unsigned int descend = k * (swap_idx > threadIdx.x);
            bool         swap    = false;

            // 线程 37 是这对中的大下标，ascend = 4。这步读到 9 > 8，准备将 9 送到格 36。
            if ((threadIdx.x & k) == ascend) {
                if (my_elem > swap_elem)
                    swap = true;
            }

            // 线程 36 的 descend = 4，读到 8 < 9，决定把 8 送到格 37。两端各自判断，各写对方一格。
            if ((threadIdx.x & k) == descend) {
                if (my_elem < swap_elem)
                    swap = true;
            }

            // If we had to swap, then write my data to the other element's position.
            // Don't forget to track out-of-range status too!
            if (swap) {
                sortbuf[swap_idx] = my_elem;
            }

            // 第二次屏障保护下一步读取新值。所有本步交换完成后才能换搭档。
            cg::sync(cta);
        }
    }

    // Copy the sorted data from shared memory back to the output buffer
    // 最后 k 等于整块长度，所有有效位置整体升序。线程 36 将格 36 中的新值 5 写到 G[522]。
    if (threadIdx.x < len)
        // 另给数据加标签追踪时，运行 A 原输入 518 的 8 被线程 388 写到 G[874]。原版没有保存这些标签。
        outdata[threadIdx.x + offset] = sortbuf[threadIdx.x];
}

//////////////////////////////////////////////////////////////////////////////////
//  This is an emergency-CTA sort, which sorts an arbitrary sized chunk
//  using a single block. Useful for if qsort runs out of nesting depth.
//
//  Note that bitonic sort needs enough storage to pad up to the nearest
//  power of 2. This means that the double-buffer is always large enough
//  (when combined with the main buffer), but we do not get enough space
//  to keep OOR information.
//
//  This in turn means that this sort does not work with a generic data
//  type. It must be a directly-comparable (i.e. with max value) type.
//
////////////////////////////////////////////////////////////////////////////////
// 【深度达到上限且段长仍超过 1024】此处单独举 len = 1035 的例子。一般浅层会继续快排。
static __device__ __forceinline__ void big_bitonicsort_kernel(unsigned        *indata,
                                                              unsigned        *outdata,
                                                              unsigned        *backbuf,
                                                              unsigned int     offset,
                                                              unsigned int     len,
                                                              cg::thread_block cta)
{
    // 向上补到 2048。前 1035 个逻辑位置对应原段，余下 1013 个使用 backbuf 的一部分。
    unsigned int len2 = 1 << (__btflo(len - 1U) + 1); // Round up len to nearest power-of-2

    if (threadIdx.x >= len2)
        return; // Early out for case where more threads launched than there is
                // data

    // First, set up our unused values to be the max data type.
    // 一个块只有 1024 个线程，用步长 blockDim.x 遍历。线程 0 从逻辑位置 1035 开始补最大值。
    for (unsigned int i = len; i < len2; i += blockDim.x) {
        unsigned int index = i + threadIdx.x;

        if (index < len2) {
            // Must split our index between two buffers
            if (index < len)
                indata[index + offset] = 0xffffffffu;
            else
                // 逻辑下标 1035 减掉有效长度后为 0，实际落在 backbuf[offset]，不会写到原段末尾之外。
                backbuf[index + offset - len] = 0xffffffffu;
        }
    }

    cg::sync(cta);

    // Now the sort loops
    // Here, "k" is the sort level (remember bitonic does a multi-level butterfly
    // style sort)
    // and "j" is the partner element in the butterfly.
    // Two threads each work on one butterfly, because the read/write needs to
    // happen
    // simultaneously
    for (unsigned int k = 2; k <= len2; k *= 2) // Butterfly stride increments in powers of 2
    {
        for (unsigned int j = k >> 1; j > 0; j >>= 1) // Strides also in powers of to, up to <k
        {
            // 每个线程可以处理多个逻辑下标。元素分布在两个数组中，配对仍按同一套完整逻辑下标做异或。
            for (unsigned int i = 0; i < len2; i += blockDim.x) {
                unsigned int index    = threadIdx.x + i;
                unsigned int swap_idx = index ^ j; // Index of element we're compare-and-swapping with

                // Only do the swap for index<swap_idx (avoids collision between other
                // threads)
                // 此处每对只交给较小下标一侧的线程。由它读取双方，交换时也由它写回两端。
                if (swap_idx > index) {
                    unsigned my_elem, swap_elem;

                    if (index < len)
                        my_elem = indata[index + offset];
                    else
                        my_elem = backbuf[index + offset - len];

                    // 伙伴可能跨过 len 这条分界，必须单独判断它属于 indata 还是 backbuf。
                    if (swap_idx < len)
                        swap_elem = indata[swap_idx + offset];
                    else
                        swap_elem = backbuf[swap_idx + offset - len];

                    // The k'th bit of my index (and hence my sort item ID)
                    // determines if we sort ascending or descending.
                    // Also, if either my_elem or swap_elem is out of range, then it
                    // ALWAYS acts like it's the largest number.
                    bool swap = false;

                    if ((index & k) == 0) {
                        if (my_elem > swap_elem)
                            swap = true;
                    }

                    if ((index & k) == k) {
                        if (my_elem < swap_elem)
                            swap = true;
                    }

                    // If we had to swap, then write my data to the other element's
                    // position.
                    if (swap) {
                        if (swap_idx < len)
                            indata[swap_idx + offset] = my_elem;
                        else
                            backbuf[swap_idx + offset - len] = my_elem;

                        if (index < len)
                            indata[index + offset] = swap_elem;
                        else
                            backbuf[index + offset - len] = swap_elem;
                    }
                }
            }

            // 同一个 j 下各对互不重叠。等整块线程处理完各自的所有位置再进入下一步 j。
            cg::sync(cta); // Only need to sync for each "j" pass
        }
    }

    // Copy the sorted data from the input to the output buffer, because we sort
    // in-place
    // 有效部分已经在 indata 中排好。只有最终输出要求落在另一个数组时才再搬一次。
    if (outdata != indata) {
        for (unsigned int i = 0; i < len; i += blockDim.x) {
            unsigned int index = i + threadIdx.x;

            if (index < len)
                outdata[index + offset] = indata[index + offset];
        }
    }
}

////////////////////////////////////////////////////////////////////////////////
// KERNELS
////////////////////////////////////////////////////////////////////////////////

// __launch_bounds__ caps registers to the launch block size so -G builds stay within the per-block register limit (Blackwell sm_110+).
// 从主文件启动小段时进这里，一个线程对应共享内存中的一个位置。
__launch_bounds__(BITONICSORT_LEN) __global__ void bitonicsort(unsigned *indata, unsigned *outdata, unsigned int offset, unsigned int len)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    bitonicsort_kernel(indata, outdata, offset, len, cta);
}

// __launch_bounds__ caps registers to the launch block size so -G builds stay within the per-block register limit (Blackwell sm_110+).
__launch_bounds__(BITONICSORT_LEN) __global__ void
// 从深度上限分支进入这里，多传一份 backbuf 供补齐长度时使用。
big_bitonicsort(unsigned *indata, unsigned *outdata, unsigned *backbuf, unsigned int offset, unsigned int len)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    big_bitonicsort_kernel(indata, outdata, backbuf, offset, len, cta);
}

////////////////////////////////////////////////////////////////////////////////

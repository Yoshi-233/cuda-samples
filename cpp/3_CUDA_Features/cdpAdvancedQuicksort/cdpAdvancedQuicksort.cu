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

////////////////////////////////////////////////////////////////////////////////
//
//  cdpAdvancedQuicksort.cu
//
//  Implementation of a parallel quicksort in CUDA. It comes in
//  several parts:
//
//  1. A small-set insertion sort. We do this on any set with <=32 elements
//  2. A partitioning kernel, which - given a pivot - separates an input
//     array into elements <=pivot, and >pivot. Two quicksorts will then
//     be launched to resolve each of these.
//  3. A quicksort co-ordinator, which figures out what kernels to launch
//     and when.
//
////////////////////////////////////////////////////////////////////////////////
#include <cooperative_groups.h>
#include <thrust/device_vector.h>
#include <thrust/random.h>

namespace cg = cooperative_groups;

#include <helper_cuda.h>
#include <helper_string.h>

#include "cdpQuicksort.h"

////////////////////////////////////////////////////////////////////////////////
// Inline PTX call to return index of highest non-zero bit in a word
////////////////////////////////////////////////////////////////////////////////
// 【先读 run_quicksort_cdp，再看 qsort_warp】同目录的 HTML 可切换两次实测，追踪输入 518。
static __device__ __forceinline__ unsigned int __qsflo(unsigned int word)
{
    unsigned int ret;
    // bfind.u32 返回非零数最高置位的位置，最低位编号 0。对 485 得 8，随后 1 << 9 得 512。
    asm volatile("bfind.u32 %0, %1;" : "=r"(ret) : "r"(word));
    return ret;
}

////////////////////////////////////////////////////////////////////////////////
//
//  ringbufAlloc
//
//  Allocates from a ringbuffer. Allows for not failing when we run out
//  of stack for tracking the offset counts for each sort subsection.
//
//  We use the atomicMax trick to allow out-of-order retirement. If we
//  hit the size limit on the ringbuffer, then we spin-wait for people
//  to complete.
//
////////////////////////////////////////////////////////////////////////////////
// 【计数记录的分配】本例把所有区间需要的计数器放在一个数组中，传给子网格的是其中一条的地址。
template <typename T> static __device__ T *ringbufAlloc(qsortRingbuf *ringbuf)
{
    // Wait for there to be space in the ring buffer. We'll retry only a fixed
    // number of times and then fail, to avoid an out-of-memory deadlock.
    unsigned int loop = 10000;

    // 以 head - tail 估计还占用多少槽。原版检查与下面的领取分开，满时还要留意无符号 loop-- 回绕。
    while (((ringbuf->head - ringbuf->tail) >= ringbuf->stacksize) && (loop-- > 0))
        ;

    if (loop == 0)
        return NULL;

    // Note that the element includes a little index book-keeping, for freeing
    // later.
    // 领到完整编号后才映射成槽位。把容量缩成 4 演示，编号 4 & 3 = 0，会再次用到编号 0 用过的槽。
    unsigned int index = atomicAdd((unsigned int *)&ringbuf->head, 1);
    T           *ret   = (T *)(ringbuf->stackbase) + (index & (ringbuf->stacksize - 1));
    // 记录中保留完整编号，归还时可以区分两轮。这里没有给被排序的数字分配空间。
    ret->index         = index;

    return ret;
}

////////////////////////////////////////////////////////////////////////////////
//
//  ringBufFree
//
//  Releases an element from the ring buffer. If every element is released
//  up to and including this one, we can advance the tail to indicate that
//  space is now available.
//
////////////////////////////////////////////////////////////////////////////////
// 【计数记录的归还】区间 A 先于 B 申请，B 可能先结束。回收边界只能跨过连续已归还的编号。
template <typename T> static __device__ void ringbufFree(qsortRingbuf *ringbuf, T *data)
{
    unsigned int index = data->index; // Non-wrapped index to free
    // 此处 count 是本次归还后累计完成的条数。atomicAdd 返回旧值，所以还要加 1。
    unsigned int count = atomicAdd((unsigned int *)&(ringbuf->count), 1) + 1;
    // atomicMax 返回更新前的最大值。后面的 if 把局部 max 调整到至少 index + 1。
    unsigned int max   = atomicMax((unsigned int *)&(ringbuf->max), index + 1);

    // Update the tail if need be. Note we update "max" to be the new value in
    // ringbuf->max
    if (max < (index + 1))
        max = index + 1;

    // 若顺序归还了 0、2，count = 2，max = 3，中间还有 1。再归还 1 得到 3 和 3，才可推进到 3。
    // 并发时两个原子操作之间可被穿插。若两次调用分别看到 (count,max) 为 (3,2)、(2,3)，
    // 两边都会错过推进，即使全局两个值最终都是 3。见知识笔记里的复现和独立修复，学习分支保留原版。
    if (max == count)
        atomicMax((unsigned int *)&(ringbuf->tail), count);
}

////////////////////////////////////////////////////////////////////////////////
//
//  qsort_warp
//
//  Simplest possible implementation, does a per-warp quicksort with no
//  inter-warp
//  communication. This has a high atomic issue rate, but the rest should
//  actually
//  be fairly quick because of low work per thread.
//
//  A warp finds its section of the data, then writes all data <pivot to one
//  buffer and all data >pivot to the other. Atomics are used to get a unique
//  section of the buffer.
//
//  Obvious optimisation: do multiple chunks per warp, to increase in-flight
//  loads
//  and cover the instruction overhead.
//
////////////////////////////////////////////////////////////////////////////////
// __launch_bounds__ caps registers to the launch block size so -G (device-debug) builds stay
// within the per-block register limit (big register usage under -G overflows it on Blackwell sm_110+).
// 【分区】indata 和 outdata 指向两块不同的设备数组，本层只处理 [offset, offset + len)。
// 首轮以 G 代表 gpudata，以 S 代表 scratchdata。下面取 -size=1025 -seed=87 -debug 的一次跟踪。
__launch_bounds__(QSORT_BLOCKSIZE) __global__ void qsort_warp(unsigned        *indata,
                           unsigned        *outdata,
                           unsigned int     offset,
                           unsigned int     len,
                           qsortAtomicData *atomicData,
                           qsortRingbuf    *atomicDataStack,
                           unsigned int     source_is_indata,
                           unsigned int     depth)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // Find my data offset, based on warp ID
    // 每块 1 << 9 = 512 个线程。块 1 的线程 6 得到相对下标 518，实际读取位置还要加 offset。
    unsigned int thread_id = threadIdx.x + (blockIdx.x << QSORT_BLOCKSIZE_SHIFT);
    // unsigned int warp_id = threadIdx.x >> 5;   // Used for debug only
    // 每 32 个线程一个 Warp。线程 6 在块内第 0 个 Warp，lane_id = 6。
    unsigned int lane_id = threadIdx.x & (warpSize - 1);

    // Exit if I'm outside the range of sort to be done
    // 第 2 块只剩下标 1024 有效，其余线程在投票前离开。尾组报数时只能加 1。
    if (thread_id >= len)
        return;

    //
    // First part of the algorithm. Each warp counts the number of elements that
    // are
    // greater/less than the pivot.
    //
    // When a warp knows its count, it updates an atomic counter.
    //

    // Read in the data and the pivot. Arbitrary pivot selection for now.
    // 首轮 offset = 0，共 1025 个数，各线程比较同一基准 G[512] = 4。线程 518 读 G[518] = 8。
    unsigned pivot = indata[offset + len / 2];
    unsigned data  = indata[offset + thread_id];

    // Count how many are <= and how many are > pivot.
    // If all are <= pivot then we adjust the comparison
    // because otherwise the sort will move nothing and
    // we'll iterate forever.
    // 仅让当前活跃组投票。上述完整 Warp 处理 512～543，掩码最低位对应 lane 0。
    cg::coalesced_group active  = cg::coalesced_threads();
    unsigned int        greater = (data > pivot);
    // 这一组大于 4 的位图是 0xa2183a76，置位 14 个。8 > 4，所以 lane 6 属于右组。
    unsigned int        gt_mask = active.ballot(greater);

    // 重投由每一组独立决定。只有本组无人严格大于基准，才改用 >=，允许相等的值进入右组。
    if (gt_mask == 0) {
        // 例如 512 和 1024 都是 4。前者同组有 8，4 留在左边。后者独自一组，重投后进右边。
        greater = (data >= pivot);
        gt_mask = active.ballot(greater); // Must re-ballot for adjusted comparator
    }

    // 直接向活跃组询问另一边的成员。尾组中已经退出的线程不属于任何一边。
    unsigned int lt_mask  = active.ballot(!greater);
    unsigned int gt_count = __popc(gt_mask);
    unsigned int lt_count = __popc(lt_mask);

    // Atomically adjust the lt_ and gt_offsets by this amount. Only one thread
    // need do this. Share the result using shfl
    unsigned int lt_offset, gt_offset;

    // 每个活跃组由 lane 0 统一预留左右区间。两侧各做至多一次原子加，减少线程逐个争抢计数器的开销。
    if (lane_id == 0) {
        if (lt_count > 0)
            // 运行 A 的左侧旧计数 437，给左边 18 个成员预留 [437, 455)。
            lt_offset = atomicAdd((unsigned int *)&atomicData->lt_offset, lt_count);

        if (gt_count > 0)
            // 右侧从数组末尾往前分。旧计数 493，本组有 14 个，起点 = 1025 - 493 - 14 = 518。
            gt_offset = len - (atomicAdd((unsigned int *)&atomicData->gt_offset, gt_count) + gt_count);
    }

    // 把起点从组内第 0 个线程广播到其他成员。下面每个线程只取自己所在一侧的起点。
    lt_offset = active.shfl((int)lt_offset, 0); // Everyone pulls the offsets from lane 0
    gt_offset = active.shfl((int)gt_offset, 0);

    // Now compute my own personal offset within this. I need to know how many
    // threads with a lane ID less than mine are going to write to the same buffer
    // as me. We can use popc to implement a single-operation warp scan in this
    // case.
    unsigned lane_mask_lt;
    // %lanemask_lt 把比自己 lane 编号小的位设为 1。lane 6 对应低 6 位，即 0x3f。
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lane_mask_lt));
    unsigned int my_mask   = greater ? gt_mask : lt_mask;
    // 0xa2183a76 & 0x3f = 0x36，右组里排在自己之前的是 1、2、4、5，共 4 个。
    unsigned int my_offset = __popc(my_mask & lane_mask_lt);

    // Move data.
    // 运行 A 写 S[0 + 518 + 4] = 8。运行 B 的右侧旧计数为 494，同一输入写到 S[521]。
    my_offset += greater ? gt_offset : lt_offset;
    // 各组申请次序可变，分区结果内部还没排好。最终排序完成前不要用写入位置标识相等的数。
    outdata[offset + my_offset] = data;

    // Count up if we're the last warp in. If so, then Kepler will launch the next
    // set of sorts directly from here.
    // 【谁启动子任务】预留位置时计数就已经增加了，因此另用 sorted_count 选出最后报数的线程。
    if (lane_id == 0) {
        // Count "elements written". If I wrote the last one, then trigger the next
        // qsorts
        // 线程 518 所在组由全局线程 512 代表，一次加 18 + 14 = 32。尾组只有一个有效成员。
        unsigned int mycount = lt_count + gt_count;

        // 原子加返回旧值。另一次报数跟踪中，倒数第二组得到 992 + 32 = 1024，尾组得到 1024 + 1 = 1025。
        // 只有一次加法恰好达到 len。若改成加完再读总数，就可能有多个线程看到相同的最终值。
        // 注意普通 atomicAdd 的宽松内存序。选出一个启动者本身，不能保证其他线程之前写的数组对它可见。
        // 若要以计数发布数据，还需组内同步和跨组的内存顺序保证。对应的独立修复见 notes/knowledge.md。
        if (atomicAdd((unsigned int *)&atomicData->sorted_count, mycount) + mycount == len) {
            // We're the last warp to do any sorting. Therefore it's up to us to
            // launch the next stage.
            // 这一轮最终有 486 个在左、539 个在右。先保存长度，归还记录后不再通过旧记录读这些数据。
            unsigned int lt_len = atomicData->lt_offset;
            unsigned int gt_len = atomicData->gt_offset;

            cudaStream_t lstream, rstream;
            // 两个流分别接收两个不重叠区间的任务。它们可以并发，不能从发起先后推断谁先执行完。
            cudaStreamCreateWithFlags(&lstream, cudaStreamNonBlocking);
            cudaStreamCreateWithFlags(&rstream, cudaStreamNonBlocking);

            // Begin by freeing our atomicData storage. It's better for the ringbuffer
            // algorithm
            // if we free when we're done, rather than re-using (makes for less
            // fragmentation).
            // 归还的只有分区计数记录。G 和 S 的显存仍然保留到主机取回结果。
            ringbufFree<qsortAtomicData>(atomicDataStack, atomicData);

            // Exceptional case: if "lt_len" is zero, then all values in the batch
            // are equal. We are then done (may need to copy into correct buffer,
            // though)
            // 原版把左段为空推作全相等，有反例。让前 32 个值交替为 9、8，其余 993 个为 4。
            // 第一组全大于 4，其他组把相等的值重投到右侧。此时左侧空，右侧的 9、8 仍逆序。
            if (lt_len == 0) {
                if (source_is_indata)
                    // 首层数据刚从 G 写入 S。若要在这里结束，须把这一段送回调用者最终会读取的 G。
                    cudaMemcpyAsync(indata + offset,
                                    outdata + offset,
                                    gt_len * sizeof(unsigned),
                                    cudaMemcpyDeviceToDevice,
                                    lstream);

                return;
            }

            // Start with lower half first
            // 【左段的三条路径】根据长度和递归深度，在继续分区、块内双调排序、大段双调排序之间选择。
            if (lt_len > BITONICSORT_LEN) {
                // If we've exceeded maximum depth, fall through to backup
                // big_bitonicsort
                if (depth >= QSORT_MAXDEPTH) {
                    // The final bitonic stage sorts in-place in "outdata". We therefore
                    // re-use "indata" as the out-of-range tracking buffer. For (2^n)+1
                    // elements we need (2^(n+1)) bytes of oor buffer. The backup qsort
                    // buffer is at least this large when sizeof(QTYPE) >= 2.
                    // 深度已达上限，借用另一个数组装补齐的部分。对应实现见 cdpBitonicSort.cu 的 big_bitonicsort_kernel。
                    big_bitonicsort<<<1, BITONICSORT_LEN, 0, lstream>>>(
                        outdata, source_is_indata ? indata : outdata, indata, offset, lt_len);
                }
                else {
                    // Launch another quicksort. We need to allocate more storage for the
                    // atomic data.
                    // 只有继续快排的子段才需要单独的左右计数和报数记录，两个子段不会共用父区间的记录。
                    if ((atomicData = ringbufAlloc<qsortAtomicData>(atomicDataStack)) == NULL)
                        printf("Stack-allocation error. Failing left child launch.\n");
                    else {
                        atomicData->lt_offset = atomicData->gt_offset = atomicData->sorted_count = 0;
                        unsigned int numblocks =
                            (unsigned int)(lt_len + (QSORT_BLOCKSIZE - 1)) >> QSORT_BLOCKSIZE_SHIFT;
                        // 下一层交换读写指针，直接读本层刚写出的数据。布尔值跟着反转，以便收尾时认出哪个指针是 G。
                        qsort_warp<<<numblocks, QSORT_BLOCKSIZE, 0, lstream>>>(
                            outdata, indata, offset, lt_len, atomicData, atomicDataStack, !source_is_indata, depth + 1);
                    }
                }
            }
            else if (lt_len > 1) {
                // Final stage uses a bitonic sort instead. It's important to
                // make sure the final stage ends up in the correct (original) buffer.
                // We launch the smallest power-of-2 number of threads that we can.
                // 2～1024 个数用一个块处理。486 从 485 的最高位推得 512，剩下的 26 格填最大无符号数。
                unsigned int bitonic_len = 1 << (__qsflo(lt_len - 1U) + 1);
                // 首轮左段读 S[0..485]，结果写回 G。若下一轮的 outdata 已经指向 G，就让收尾函数原地排序。
                bitonicsort<<<1, bitonic_len, 0, lstream>>>(
                    outdata, source_is_indata ? indata : outdata, offset, lt_len);
            }
            // Finally, if we sorted just one single element, we must still make
            // sure that it winds up in the correct place.
            else if (source_is_indata && (lt_len == 1))
                // 只有一个值时顺序已经正确，仍需保证它位于 G。
                indata[offset] = outdata[offset];

            if (cudaPeekAtLastError() != cudaSuccess)
                printf("Left-side launch fail: %s\n", cudaGetErrorString(cudaGetLastError()));

            // Now the upper half.
            // 【右段】起点统一用 offset + lt_len。切分一次以后，后续的 offset 可能非零。
            if (gt_len > BITONICSORT_LEN) {
                // If we've exceeded maximum depth, fall through to backup
                // big_bitonicsort
                if (depth >= QSORT_MAXDEPTH)
                    big_bitonicsort<<<1, BITONICSORT_LEN, 0, rstream>>>(
                        outdata, source_is_indata ? indata : outdata, indata, offset + lt_len, gt_len);
                else {
                    // Allocate new atomic storage for this launch
                    if ((atomicData = ringbufAlloc<qsortAtomicData>(atomicDataStack)) == NULL)
                        printf("Stack allocation error! Failing right-side launch.\n");
                    else {
                        atomicData->lt_offset = atomicData->gt_offset = atomicData->sorted_count = 0;
                        unsigned int numblocks =
                            (unsigned int)(gt_len + (QSORT_BLOCKSIZE - 1)) >> QSORT_BLOCKSIZE_SHIFT;
                        // 另一组输入共 2048 个，左长 1013、右长 1035。右侧继续递归，3 块读 S[1013..2047] 并写 G。
                        qsort_warp<<<numblocks, QSORT_BLOCKSIZE, 0, rstream>>>(outdata,
                                                                               indata,
                                                                               offset + lt_len,
                                                                               gt_len,
                                                                               atomicData,
                                                                               atomicDataStack,
                                                                               !source_is_indata,
                                                                               depth + 1);
                    }
                }
            }
            else if (gt_len > 1) {
                // 回到 1025 个的例子。右段 539 个元素向上补到 1024，需要 485 个填充值。
                unsigned int bitonic_len = 1 << (__qsflo(gt_len - 1U) + 1);
                // 右段线程 36 读 S[486 + 36]，即运行 A 中输入 518 写下的 8。排序后线程 36 写 G[522] = 5。
                bitonicsort<<<1, bitonic_len, 0, rstream>>>(
                    outdata, source_is_indata ? indata : outdata, offset + lt_len, gt_len);
            }
            else if (source_is_indata && (gt_len == 1))
                indata[offset + lt_len] = outdata[offset + lt_len];

            if (cudaPeekAtLastError() != cudaSuccess)
                printf("Right-side launch fail: %s\n", cudaGetErrorString(cudaGetLastError()));
        }
    }
}

////////////////////////////////////////////////////////////////////////////////
//
//  run_quicksort
//
//  Host-side code to run the Kepler version of quicksort. It's pretty
//  simple, because all launch control is handled on the device via CDP.
//
//  All parallel quicksorts require an equal-sized scratch buffer. This
//  must be passed in ahead of time.
//
//  Returns the time elapsed for the sort.
//
////////////////////////////////////////////////////////////////////////////////
// 【主机入口】先建计数记录池，再为整个输入选择分区或直接做双调排序，最后检查记录是否归还。
float run_quicksort_cdp(unsigned *gpudata, unsigned *scratchdata, unsigned int count, cudaStream_t stream)
{
    unsigned int stacksize = QSORT_STACK_ELEMS;

    // This is the stack, for atomic tracking of each sort's status
    qsortAtomicData *gpustack;
    checkCudaErrors(cudaMalloc((void **)&gpustack, stacksize * sizeof(qsortAtomicData)));
    // 这里只清零第一条记录，对应根分区。之后分配给子任务的记录由设备线程初始化。
    checkCudaErrors(cudaMemset(gpustack, 0, sizeof(qsortAtomicData))); // Only need set first entry to 0

    // Create the memory ringbuffer used for handling the stack.
    // Initialise everything to where it needs to be.
    qsortRingbuf  buf;
    qsortRingbuf *ringbuf;
    checkCudaErrors(cudaMalloc((void **)&ringbuf, sizeof(qsortRingbuf)));
    // 第 0 条记录已经给根网格。下一号 head 从 1 开始，尚未归还，tail、count 和 max 都从 0 开始。
    buf.head      = 1; // We start with one allocation
    buf.tail      = 0;
    buf.count     = 0;
    buf.max       = 0;
    buf.stacksize = stacksize;
    buf.stackbase = gpustack;
    checkCudaErrors(cudaMemcpy(ringbuf, &buf, sizeof(buf), cudaMemcpyHostToDevice));

    // Timing events...
    cudaEvent_t ev1, ev2;
    checkCudaErrors(cudaEventCreate(&ev1));
    checkCudaErrors(cudaEventCreate(&ev2));
    // 当前调用传 NULL 流，两个默认流事件夹住排序工作。计时不含上面的主机分配和下面的结果回读。
    checkCudaErrors(cudaEventRecord(ev1));

    // Now we trivially launch the qsort kernel
    if (count > BITONICSORT_LEN) {
        // 向上取整 (1025 + 511) >> 9 = 3。根任务以 G 作输入，S 作输出，offset、depth 都是 0。
        unsigned int numblocks = (unsigned int)(count + (QSORT_BLOCKSIZE - 1)) >> QSORT_BLOCKSIZE_SHIFT;
        qsort_warp<<<numblocks, QSORT_BLOCKSIZE, 0, stream>>>(
            gpudata, scratchdata, 0U, count, gpustack, ringbuf, true, 0);
    }
    else {
        // 总长度不超过 1024，整段在 G 内原地排序，不会启动快排子任务。
        bitonicsort<<<1, BITONICSORT_LEN>>>(gpudata, gpudata, 0, count);
    }

    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaEventRecord(ev2));
    // CPU 在这里等整棵嵌套启动树完成，再读耗时、回收记录和最终数据。
    checkCudaErrors(cudaDeviceSynchronize());

    float elapse = 0.0f;

    if (cudaPeekAtLastError() != cudaSuccess)
        printf("Launch failure: %s\n", cudaGetErrorString(cudaGetLastError()));
    else
        checkCudaErrors(cudaEventElapsedTime(&elapse, ev1, ev2));

    // Sanity check that the stack allocator is doing the right thing
    checkCudaErrors(cudaMemcpy(&buf, ringbuf, sizeof(*ringbuf), cudaMemcpyDeviceToHost));

    // 计数记录是否归还与数组是否有序分开检查。这一处只打印错误，所以后面仍可能看到 PASSED。
    if (count > BITONICSORT_LEN && buf.head != buf.tail) {
        printf("Stack allocation error!\nRingbuf:\n");
        printf("\t head = %u\n", buf.head);
        printf("\t tail = %u\n", buf.tail);
        printf("\tcount = %u\n", buf.count);
        printf("\t  max = %u\n", buf.max);
    }

    // Release our stack data once we're done
    checkCudaErrors(cudaFree(ringbuf));
    checkCudaErrors(cudaFree(gpustack));

    return elapse;
}

////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////
int run_qsort(unsigned int size, int seed, int debug, int loop, int verbose)
{
    if (seed > 0)
        srand(seed);

    // Create and set up our test
    unsigned *gpudata, *scratchdata;
    // G 和 S 各能容纳整个输入。指针交换用来减少层与层之间的复制，最终结果统一留在 G。
    checkCudaErrors(cudaMalloc((void **)&gpudata, size * sizeof(unsigned)));
    checkCudaErrors(cudaMalloc((void **)&scratchdata, size * sizeof(unsigned)));

    // Create CPU data.
    unsigned    *data = new unsigned[size];
    unsigned int min  = loop ? loop : size;
    unsigned int max  = size;
    loop              = (loop == 0) ? 1 : loop;

    for (size = min; size <= max; size += loop) {
        if (verbose)
            printf(" Input: ");

        for (unsigned int i = 0; i < size; i++) {
            // Build data 8 bits at a time
            data[i]   = 0;
            char *ptr = (char *)&(data[i]);

            for (unsigned j = 0; j < sizeof(unsigned); j++) {
                // Easy-to-read data in debug mode
                // 本机小端环境中 -debug 只写最低字节，便于用 0～9 对照位图和重复元素。
                if (debug) {
                    *ptr++ = (char)(rand() % 10);
                    break;
                }

                *ptr++ = (char)(rand() & 255);
            }

            if (verbose) {
                if (i && !(i % 32))
                    printf("\n        ");

                printf("%u ", data[i]);
            }
        }

        if (verbose)
            printf("\n");

        checkCudaErrors(cudaMemcpy(gpudata, data, size * sizeof(unsigned), cudaMemcpyHostToDevice));

        // So we're now populated and ready to go! We size our launch as
        // blocks of up to BLOCKSIZE threads, and appropriate grid size.
        // One thread is launched per element.
        float elapse;
        elapse = run_quicksort_cdp(gpudata, scratchdata, size, NULL);

        // run_bitonicsort<SORTTYPE>(gpudata, scratchdata, size, verbose);
        checkCudaErrors(cudaDeviceSynchronize());

        // Copy back the data and verify correct sort
        // 校验统一从 gpudata 读取。这也解释了子网格收尾时为什么要看 source_is_indata。
        checkCudaErrors(cudaMemcpy(data, gpudata, size * sizeof(unsigned), cudaMemcpyDeviceToHost));

        if (verbose) {
            printf("Output: ");

            for (unsigned int i = 0; i < size; i++) {
                if (i && !(i % 32))
                    printf("\n        ");

                printf("%u ", data[i]);
            }

            printf("\n");
        }

        unsigned int check;

        // 这里只判断相邻元素是否非降序。排查丢失或重复写入时，可另和 CPU 的 std::sort 逐项比较。
        for (check = 1; check < size; check++) {
            if (data[check] < data[check - 1]) {
                printf("FAILED at element: %d\n", check);
                break;
            }
        }

        if (check != size) {
            printf("    cdpAdvancedQuicksort FAILED\n");
            exit(EXIT_FAILURE);
        }
        else
            printf("    cdpAdvancedQuicksort PASSED\n");

        // Display the time between event recordings
        printf("Sorted %u elems in %.3f ms (%.3f Melems/sec)\n", size, elapse, (float)size / (elapse * 1000.0f));
        fflush(stdout);
    }

    // Release everything and we're done
    checkCudaErrors(cudaFree(scratchdata));
    checkCudaErrors(cudaFree(gpudata));
    // data 由 new unsigned[size] 创建，配对释放应使用 delete[]。这里保留官方示例原文。
    delete (data);
    return 0;
}

static void usage()
{
    printf("Syntax: cdpAdvancedQuicksort [-size=<num>] [-seed=<num>] [-debug] "
           "[-loop-step=<num>] [-verbose]\n");
    printf("If loop_step is non-zero, will run from 1->array_len in steps of "
           "loop_step\n");
}

// Host side entry
int main(int argc, char *argv[])
{
    // 默认 100 万个元素。想跟图复习分区，用 -size=1025 -seed=87 -debug，观察递归时改成 -size=2048。
    int          size    = 1000000;
    unsigned int seed    = 0;
    int          debug   = 0;
    int          loop    = 0;
    int          verbose = 0;

    if (checkCmdLineFlag(argc, (const char **)argv, "help") || checkCmdLineFlag(argc, (const char **)argv, "h")) {
        usage();
        printf("&&&& cdpAdvancedQuicksort WAIVED\n");
        exit(EXIT_WAIVED);
    }

    if (checkCmdLineFlag(argc, (const char **)argv, "size")) {
        size = getCmdLineArgumentInt(argc, (const char **)argv, "size");
    }

    if (checkCmdLineFlag(argc, (const char **)argv, "seed")) {
        seed = getCmdLineArgumentInt(argc, (const char **)argv, "seed");
    }

    if (checkCmdLineFlag(argc, (const char **)argv, "loop-step")) {
        loop = getCmdLineArgumentInt(argc, (const char **)argv, "loop-step");
    }

    if (checkCmdLineFlag(argc, (const char **)argv, "debug")) {
        debug = 1;
    }

    if (checkCmdLineFlag(argc, (const char **)argv, "verbose")) {
        verbose = 1;
    }

    // Get device properties
    int            cuda_device = findCudaDevice(argc, (const char **)argv);
    cudaDeviceProp properties;
    checkCudaErrors(cudaGetDeviceProperties(&properties, cuda_device));
    int cdpCapable = (properties.major == 3 && properties.minor >= 5) || properties.major >= 4;

    printf("GPU device %s has compute capabilities (SM %d.%d)\n", properties.name, properties.major, properties.minor);

    if (!cdpCapable) {
        printf("cdpAdvancedQuicksort requires SM 3.5 or higher to use CUDA Dynamic "
               "Parallelism.  Exiting...\n");
        exit(EXIT_WAIVED);
    }

    printf("Running qsort on %d elements with seed %d, on %s\n", size, seed, properties.name);

    // Increase the pending kernel launch limit
    // 这里设置的是设备运行时可挂起启动的数量限制，与计数记录池容量、单块线程数是三个不同的量。
    cudaDeviceSetLimit(cudaLimitDevRuntimePendingLaunchCount, 4096);

    run_qsort(size, seed, debug, loop, verbose);

    exit(EXIT_SUCCESS);
}

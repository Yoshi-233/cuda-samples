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

// Definitions for GPU quicksort

#ifndef QUICKSORT_H
#define QUICKSORT_H

// 【三个尺度】1 << 9 = 512 个线程参与一块的分区。每个有效线程搬一个数，最后一块可以不满。
#define QSORT_BLOCKSIZE_SHIFT 9
#define QSORT_BLOCKSIZE       (1 << QSORT_BLOCKSIZE_SHIFT)
// 单个子段长度最多 1024 时可在一个块中用共享内存排序，实际启动的线程数还要向上凑到 2 的幂。
#define BITONICSORT_LEN       1024 // Must be power of 2!
// 深度从 0 数。深度 16 的分区若仍产生超过 1024 个数的子段，就转入大段双调排序。
#define QSORT_MAXDEPTH        16   // Will force final bitonic stage at depth QSORT_MAXDEPTH+1

////////////////////////////////////////////////////////////////////////////////
// The algorithm uses several variables updated by using atomic operations.
////////////////////////////////////////////////////////////////////////////////
// 【一个待分区的区间共用一条】所有块都向同一条记录报告。四个 unsigned 占 16 字节，
// 由于结构体按 128 字节对齐，本例数组中相邻两条记录的起点相距 128 字节。
typedef struct __align__(128) qsortAtomicData_t
{
    // lt_offset、gt_offset 分别记录从左端、右端预留了多少格。等于基准的数可能去任一侧。
    volatile unsigned int lt_offset;    // Current output offset for <pivot
    volatile unsigned int gt_offset;    // Current output offset for >pivot
    // 该值数的是各组已经报告的元素总数。计满说明有了下一步的发起者，子段内部还需要排序。
    volatile unsigned int sorted_count; // Total count sorted, for deciding when
                                        // to launch next wave
    volatile unsigned int index;        // Ringbuf tracking index. Can be ignored if not using ringbuf.
} qsortAtomicData;

////////////////////////////////////////////////////////////////////////////////
// A ring-buffer for rapid stack allocation
////////////////////////////////////////////////////////////////////////////////
// 【管理计数记录】看主文件 ringbufAlloc 和 ringbufFree 中的读写，可以区分下列计数的用途。
typedef struct qsortRingbuf_t
{
    // head 是下一次要分配的完整编号。tail 以下的连续编号都已允许复用。
    volatile unsigned int head;      // Head pointer - we allocate from here
    volatile unsigned int tail;      // Tail pointer - indicates last still-in-use element
    // 按本版本的归还代码理解，count 统计累计归还数，max 记录报告过归还的最大编号加一。
    volatile unsigned int count;     // Total count allocated
    volatile unsigned int max;       // Max index allocated
    unsigned int          stacksize; // Wrap-around size of buffer (must be power of 2)
    volatile void        *stackbase; // Pointer to the stack we're allocating from
} qsortRingbuf;

// Stack elem count must be power of 2!
// 预留 2^20 条，每条 128 字节，共 128 MiB。原始数组和临时数组另行申请。
#define QSORT_STACK_ELEMS 1 * 1024 * 1024 // One million stack elements is a HUGE number.

// 跟实际调用时以 .cu 里的定义为准。那里在 outdata 与 len 之间还传了一个区间起点 offset。
__global__ void qsort_warp(unsigned        *indata,
                           unsigned        *outdata,
                           unsigned int     len,
                           qsortAtomicData *atomicData,
                           qsortRingbuf    *ringbuf,
                           unsigned int     source_is_indata,
                           unsigned int     depth);
__global__ void bitonicsort(unsigned *indata, unsigned *outdata, unsigned int offset, unsigned int len);
__global__ void
big_bitonicsort(unsigned *indata, unsigned *outdata, unsigned *backbuf, unsigned int offset, unsigned int len);

#endif // QUICKSORT_H

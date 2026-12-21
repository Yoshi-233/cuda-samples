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

#include <assert.h>
#include <cooperative_groups.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace cg = cooperative_groups;
#include <helper_cuda.h>

#include "histogram_common.h"

/*
 * 从文件末尾的 histogram256 跟进。本例按字节的完整数值分成 256 个桶。
 * 对照 histogram64.cu，假如仍给每个线程一张 256 项的 uint 表，192 个线程需要 192 KiB 共享内存。
 * 本例让每个 warp 共用一张表，每块只需 6 KiB。不同 warp 写不同的表，同一 warp 中可能写到同一格。
 *
 * 默认数据跟踪桶 59。按本机的 srand(2009) 输入重放，块 0 的 T0 贡献 6 次，
 * 它所在的 warp 0 合计 168 次，整个块合计 1020 次。240 个块合并后是 261581 次。
 * 同目录 histogram.html 可以逐层查看。对照 64 桶时还要把值 56、57、58 的次数一起加入桶 14。
 */

////////////////////////////////////////////////////////////////////////////////
// Shortcut shared memory atomic addition functions
////////////////////////////////////////////////////////////////////////////////

// 掩码的 32 位全为 1。下文 count & TAG_MASK 保留原计数的每一位。
#define TAG_MASK 0xFFFFFFFFU
// data 取值 0～255。s_WarpHist + data 指向本 warp 在共享内存中的那个桶。
// atomicAdd 把“读旧值、加 1、写回”作为一次原子操作，返回更新前的值，这里不需要返回值。
// 例如同一 warp 两个线程都命中桶 59，原值为 10。两次原子加完成后为 12，先后顺序不影响总数。
// 普通 ++ 可能同时读到 10，最终都写回 11。threadTag 在当前实现中没有参与加法。
inline __device__ void addByte(uint *s_WarpHist, uint data, uint threadTag) { atomicAdd(s_WarpHist + data, 1); }

inline __device__ void addWord(uint *s_WarpHist, uint data, uint tag)
{
    // 一次处理一个 uint 的 4 个字节。低 8 位掩码 0xFF 保留完整的亮度值。
    // 块 0 的 T0 第一次读取 0xB57E153B，依次加到 59、21、126、181。T1 读 165、211、57、169。
    // 与 64 桶版对照，那里是 T0 一次读 16 字节，59 和 57 都被归入桶 14。
    addByte(s_WarpHist, (data >> 0) & 0xFFU, tag);
    addByte(s_WarpHist, (data >> 8) & 0xFFU, tag);
    addByte(s_WarpHist, (data >> 16) & 0xFFU, tag);
    addByte(s_WarpHist, (data >> 24) & 0xFFU, tag);
}

__global__ void histogram256Kernel(uint *d_PartialHistograms, uint *d_Data, uint dataCount)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // Per-warp subhistogram storage
    // 把 s_Hist 看成 uint 表 [6][256]。下标以 uint 计，6 × 256 × 4 = 6144 字节。
    // T0～T31 使用起点 0，T32～T63 使用起点 256，最后 T160～T191 使用起点 1280。
    // T37 的 warp 号 = 37 >> 5 = 1。若它命中 59，写 s_Hist[256+59]，与 warp 0 的桶 59 分开。
    __shared__ uint s_Hist[HISTOGRAM256_THREADBLOCK_MEMORY];
    uint           *s_WarpHist = s_Hist + (threadIdx.x >> LOG2_WARP_SIZE) * HISTOGRAM256_BIN_COUNT;

// Clear shared memory storage for current threadblock before processing
    // 192 个线程每轮各清一个 uint，共 1536 / 192 = 8 轮。T37 清 37、229、421、…、1381。
    // 初始化是按全块线性下标分工，后面统计时才按 warp 选择表的起点。
#pragma unroll

    for (uint i = 0; i < (HISTOGRAM256_THREADBLOCK_MEMORY / HISTOGRAM256_THREADBLOCK_SIZE); i++) {
        s_Hist[threadIdx.x + i * HISTOGRAM256_THREADBLOCK_SIZE] = 0;
    }

    // Cycle through the entire data set, update subhistograms for each warp
    // 32 - 5 = 27，左移后只保留线程编号低 5 位并移入最高 5 位。例如 T37 与 T5 都得到 0x28000000。
    // 这里的 tag 一路传给 addByte，但实际执行的是 atomicAdd。计数器不需要为 tag 预留位。
    const uint tag = threadIdx.x << (UINT_BITS - LOG2_WARP_SIZE);

    // 等全块把表清零。原子加保护同一地址的并发更新，不能替代这个“先清零再计数”的阶段同步。
    cg::sync(cta);

    // 默认共 67108864 / 4 = 16777216 个 uint。网格步长为 192 × 240 = 46080 个 uint。
    // 块 0 的 T0 读下标 0、46080、92160、…，每次 addWord 统计 4 个字节。
    // 16777216 = 364 × 46080 + 4096，前 4096 个全局线程各读 365 轮，其他线程读 364 轮。
    // 本机输入的一个竞争例子是第 153 轮（从 0 算），块 0 的 T10、T26 读到的第二个字节都是 59。
    // 两个线程同属 warp 0，都会对 s_Hist[59] 原子加 1。另一个 warp 遇到同一值会加在另一行。
    for (uint pos = UMAD(blockIdx.x, blockDim.x, threadIdx.x); pos < dataCount; pos += UMUL(blockDim.x, gridDim.x)) {
        uint data = d_Data[pos];
        addWord(s_WarpHist, data, tag);
    }

    // Merge per-warp histograms into per-block and write to global memory
    // 等 6 个 warp 都结束计数。后面要跨行读取同一桶，不能在其他 warp 仍在更新时开始求和。
    cg::sync(cta);

    // 一个块只有 192 个线程，要写 256 个桶。第一轮全部线程处理 0～191，
    // 第二轮只有 T0～T63 继续处理 192～255。T59 负责 59 和 251，T64 只负责 64。
    for (uint bin = threadIdx.x; bin < HISTOGRAM256_BIN_COUNT; bin += HISTOGRAM256_THREADBLOCK_SIZE) {
        uint sum = 0;

        // 每个桶只有一个线程负责合并。例如 T59 读取下标 59、315、571、827、1083、1339。
        // 在本机的块 0，六行贡献为 168 + 170 + 168 + 175 + 158 + 181 = 1020。
        for (uint i = 0; i < WARP_COUNT; i++) {
            sum += s_Hist[bin + i * HISTOGRAM256_BIN_COUNT] & TAG_MASK;
        }

        // 显存中的表按 [240 个块][256 个桶] 展开。块 0 的桶 59 写到下标 59，块 1 的写到下标 315。
        // 各块各写一行，行内每个桶只有一个写入者，此处可以直接赋值。
        d_PartialHistograms[blockIdx.x * HISTOGRAM256_BIN_COUNT + bin] = sum;
    }
}

////////////////////////////////////////////////////////////////////////////////
// Merge histogram256() output
// Run one threadblock per bin; each threadblock adds up the same bin counter
// from every partial histogram. Reads are uncoalesced, but mergeHistogram256
// takes only a fraction of total processing time
////////////////////////////////////////////////////////////////////////////////
#define MERGE_THREADBLOCK_SIZE 256

__global__ void mergeHistogram256Kernel(uint *d_Histogram, uint *d_PartialHistograms, uint histogramCount)
{
    // 第二阶段启动 256 个块，每块只负责一个桶。块 59 合并 240 张局部表中下标为 59 的计数。
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();

    // 这里的线程编号代表局部表的行号。T0～T239 各读一行，T240～T255 跳过循环，贡献 0。
    // 例如块 59 的 T0 读下标 59 得到 1020，T1 读下标 315 得到 1134。相邻线程相距 256 个 uint。
    // 仍保留步长为 256 的循环，所以增加局部表数量时也能让每个线程处理多行。
    uint sum = 0;

    for (uint i = threadIdx.x; i < histogramCount; i += MERGE_THREADBLOCK_SIZE) {
        sum += d_PartialHistograms[blockIdx.x + i * HISTOGRAM256_BIN_COUNT];
    }

    // 未读取局部表的 16 个线程也要写入 0 并参加同步。共享内存 256 × 4 = 1024 字节。
    __shared__ uint data[MERGE_THREADBLOCK_SIZE];
    data[threadIdx.x] = sum;

    // 第一次同步让所有线程先写完 data。每轮将上半段加到下半段，下一轮开始时等上一次写入完成。
    // 块 59 的 data[0] 从 1020 开始，依次为 2152、4316、8628、16283、32644、65430、130710、261581。
    for (uint stride = MERGE_THREADBLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        cg::sync(cta);

        if (threadIdx.x < stride) {
            data[threadIdx.x] += data[threadIdx.x + stride];
        }
    }

    // 最后一步由 T0 算出 data[0]，仍由它将整个输入中这个值的出现次数写入最终结果。
    if (threadIdx.x == 0) {
        d_Histogram[blockIdx.x] = data[0];
    }
}

////////////////////////////////////////////////////////////////////////////////
// Host interface to GPU histogram
////////////////////////////////////////////////////////////////////////////////
// histogram256kernel() intermediate results buffer
// 固定启动 240 个局部统计块，每块一张 256 桶的表。输入变大时增加跨步循环的轮数。
// 240 是这个实现选用的网格大小，与输入像素值的个数、当前显卡的 SM 数量没有直接对应关系。
static const uint PARTIAL_HISTOGRAM256_COUNT = 240;
static uint      *d_PartialHistograms;

// Internal memory allocation
extern "C" void initHistogram256(void)
{
    // 240 × 256 × 4 = 245760 字节，即 240 KiB。用于两次内核之间传递局部表，每轮运行都会重写。
    checkCudaErrors(
        cudaMalloc((void **)&d_PartialHistograms, PARTIAL_HISTOGRAM256_COUNT * HISTOGRAM256_BIN_COUNT * sizeof(uint)));
}

// Internal memory deallocation
// 只释放本文件的中间显存。输入和最终输出由 main 统一释放。
extern "C" void closeHistogram256(void) { checkCudaErrors(cudaFree(d_PartialHistograms)); }

extern "C" void histogram256(uint *d_Histogram, void *d_Data, uint byteCount)
{
    // 入口收到的是字节数。内核一次读完整的 uint，要求字节数是 4 的倍数，没有单独的尾部处理。
    assert(byteCount % sizeof(uint) == 0);
    // 第一阶段 <<<240, 192>>>，块内将 6 个 warp 的结果合并为 1 行，共产生 240 行。
    histogram256Kernel<<<PARTIAL_HISTOGRAM256_COUNT, HISTOGRAM256_THREADBLOCK_SIZE>>>(
        d_PartialHistograms, (uint *)d_Data, byteCount / sizeof(uint));
    getLastCudaError("histogram256Kernel() execution failed\n");

    // 第二阶段 <<<256, 256>>>，块数取决于桶数，块内线程数取决于归约配置，碰巧都为 256。
    // 两次启动在同一默认流中按序执行。调用方在 main.cpp 等待 GPU 完成后回读 1024 字节。
    mergeHistogram256Kernel<<<HISTOGRAM256_BIN_COUNT, MERGE_THREADBLOCK_SIZE>>>(
        d_Histogram, d_PartialHistograms, PARTIAL_HISTOGRAM256_COUNT);
    getLastCudaError("mergeHistogram256Kernel() execution failed\n");
}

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

#ifndef HISTOGRAM_COMMON_H
#define HISTOGRAM_COMMON_H

////////////////////////////////////////////////////////////////////////////////
// Common definitions
////////////////////////////////////////////////////////////////////////////////
// 一个 bin 是一个计数位置。输入的每个字节只进入一个桶，桶内保存出现次数。
// 对于值 v，64 桶的下标为 v >> 2，256 桶的下标为 v。两者最后都用 32 位无符号整数存放结果。
// 例子中 v=57 和 v=59 在 64 桶里同属桶 14，在 256 桶里分别属于桶 57 和 59。
#define HISTOGRAM64_BIN_COUNT  64
#define HISTOGRAM256_BIN_COUNT 256
#define UINT_BITS              32
typedef unsigned int  uint;
typedef unsigned char uchar;

////////////////////////////////////////////////////////////////////////////////
// GPU-specific common definitions
////////////////////////////////////////////////////////////////////////////////
// 2^5 = 32。线程编号右移 5 位等价于除以 32 取整，得到一维线程块内的 warp 号。
#define LOG2_WARP_SIZE 5U
#define WARP_SIZE      (1U << LOG2_WARP_SIZE)

// May change on future hardware, so better parametrize the code
// 原例用常量 16 构造 histogram64.cu 的字节排列和块大小。它没有查询当前设备的物理 Bank 数。
// 例如 T400 的共享内存有 32 个 Bank。修改这个宏时还要重新推导 threadPos、合并下标与缓冲区容量。
#define SHARED_MEMORY_BANKS 16

// Threadblock size: must be a multiple of (4 * SHARED_MEMORY_BANKS)
// because of the bit permutation of threadIdx.x
// 每块 64 个线程，每线程独占 64 个 uchar 计数器，共 4096 字节。
// 这里线程数和桶数恰好都为 64，寻址时用线程数作每个桶的跨度，用桶数决定有多少行。
#define HISTOGRAM64_THREADBLOCK_SIZE (4 * SHARED_MEMORY_BANKS)

// Warps ==subhistograms per threadblock
// 256 桶版本按 warp 分表。6 个 warp 各有一张直方图，块内共有 6 × 32 = 192 个线程。
#define WARP_COUNT 6

// Threadblock size
#define HISTOGRAM256_THREADBLOCK_SIZE (WARP_COUNT * WARP_SIZE)

// Shared memory per threadblock
// 这个宏以 uint 元素为单位。6 × 256 = 1536 个 uint，占 6144 字节共享内存。
#define HISTOGRAM256_THREADBLOCK_MEMORY (WARP_COUNT * HISTOGRAM256_BIN_COUNT)

// 普通整数乘法与乘加。UMAD(blockIdx.x, blockDim.x, threadIdx.x) 计算一维全局线程号。
#define UMUL(a, b)    ((a) * (b))
#define UMAD(a, b, c) (UMUL((a), (b)) + (c))

////////////////////////////////////////////////////////////////////////////////
// Reference CPU histogram
////////////////////////////////////////////////////////////////////////////////
// extern "C" 约定跨编译单元的链接方式。这里声明的都是 CPU 可调用的函数。
// 两个 CPU 参考函数从主机地址 h_Data 读取 byteCount 个字节，结果写到调用方提供的 h_Histogram。
extern "C" void histogram64CPU(uint *h_Histogram, void *h_Data, uint byteCount);

extern "C" void histogram256CPU(uint *h_Histogram, void *h_Data, uint byteCount);

////////////////////////////////////////////////////////////////////////////////
// GPU histogram
////////////////////////////////////////////////////////////////////////////////
// 一次 init → 多次计算 → 一次 close。每个 .cu 各自保存一块中间显存 d_PartialHistograms，
// 由对应的 init 申请、close 释放。输入和最终输出则由 main 申请和释放，两个版本复用它们。
extern "C" void initHistogram64(void);
extern "C" void initHistogram256(void);
extern "C" void closeHistogram64(void);
extern "C" void closeHistogram256(void);

// d_Histogram 是显存输出，d_Data 是显存输入，byteCount 始终以字节传入。
// 各入口再换算成内核的读取次数，64 桶按 uint4 计，256 桶按 uint 计。
extern "C" void histogram64(uint *d_Histogram, void *d_Data, uint byteCount);

extern "C" void histogram256(uint *d_Histogram, void *d_Data, uint byteCount);

#endif

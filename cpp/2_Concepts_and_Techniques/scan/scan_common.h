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

#ifndef SCAN_COMMON_H
#define SCAN_COMMON_H

#include <stdlib.h>

////////////////////////////////////////////////////////////////////////////////
// Shortcut typename
////////////////////////////////////////////////////////////////////////////////
// 本例按 32 位无符号整数计算。加法超过可表示范围时按 2^32 取模，CPU 和 GPU 都使用这个类型。
// uint4 的 x、y、z、w 各存一个 uint。一个 uint4 占 16 字节，指针向后移动一项会跨过四个标量。
typedef unsigned int uint;

////////////////////////////////////////////////////////////////////////////////
// Implementation limits
////////////////////////////////////////////////////////////////////////////////
// 常量在 scan.cu 中定义。MAX_BATCH_ELEMENTS 限制整批总项数，其余四个限制每个独立数组的长度。
// 例如 64 个数组各 16 项，batchSize = 64，arrayLength = 16，整批共 1024 项。
extern "C" const uint MAX_BATCH_ELEMENTS;
extern "C" const uint MIN_SHORT_ARRAY_SIZE;
extern "C" const uint MAX_SHORT_ARRAY_SIZE;
extern "C" const uint MIN_LARGE_ARRAY_SIZE;
extern "C" const uint MAX_LARGE_ARRAY_SIZE;

////////////////////////////////////////////////////////////////////////////////
// CUDA scan
////////////////////////////////////////////////////////////////////////////////
// extern "C" 统一这些对外函数的链接名。这里声明的是主机可调用的接口，核函数的启动语法留在 scan.cu。
// initScan 在当前设备预留长数组需要的 d_Buf。完成全部测试后由 closeScan 释放这块显存。
extern "C" void initScan(void);
extern "C" void closeScan(void);

/**
 * 两个 GPU 接口都将连续存放的 batchSize 个数组分别做排他前缀和。每个数组的第 0 项输出为 0。
 * d_Src 和 d_Dst 指向调用方管理的显存，按 uint 计，每个缓冲区都要能放下 batchSize * arrayLength 项。
 * 示例分开申请输入和输出。长数组的第二个核函数还要读取原输入，不能提前覆盖。
 * 返回值为每块线程数 256。GPU 的计算结果写入 d_Dst，主机读取前要等待相应的工作完成。
 * 短数组长度取 4～1024 之间的 2 的幂，整批数量要能填满整数个 1024 项的块。
 */
extern "C" size_t scanExclusiveShort(uint *d_Dst, uint *d_Src, uint batchSize, uint arrayLength);

// 长数组长度取 2048～262144 之间的 2 的幂。每个数组占用 2～256 个块，需要额外计算块偏移量。
extern "C" size_t scanExclusiveLarge(uint *d_Dst, uint *d_Src, uint batchSize, uint arrayLength);

////////////////////////////////////////////////////////////////////////////////
// Reference CPU scan
////////////////////////////////////////////////////////////////////////////////
// CPU 参考实现使用主机指针。与 GPU 传入相同的分组参数，才会在相同位置重新从 0 开始。
extern "C" void scanExclusiveHost(uint *dst, uint *src, uint batchSize, uint arrayLength);

#endif

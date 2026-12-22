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

#ifndef SORTINGNETWORKS_COMMON_CUH
#define SORTINGNETWORKS_COMMON_CUH

#include "sortingNetworks_common.h"

// Enables maximum occupancy
// 这里的 1024 是本例给每块安排的键值对数。512 个线程各搬两对。
// s_key 和 s_val 都有 1024 个 uint，每块静态共享内存共 2 × 1024 × 4 = 8192 字节。
// 每块可驻留多少线程以及每个 SM 能同时驻留多少块，还取决于硬件、寄存器和共享内存用量。
#define SHARED_SIZE_LIMIT 1024U

// Map to single instructions on G8x / G9x / G100
// __umul24 使用两个操作数的低 24 位。按本例的启动规模，UMAD(blockIdx.x, blockDim.x, threadIdx.x)
// 可以直接按 blockIdx.x × blockDim.x + threadIdx.x 理解，得到这一轮的全局线程编号。
#define UMUL(a, b)    __umul24((a), (b))
#define UMAD(a, b, c) (UMUL((a), (b)) + (c))

/*
 * 一次比较交换。调用者选好左右两个位置，当前线程通过引用直接修改传入的键和值。
 * 在共享内存版本中传入 s_key、s_val 的元素，在全局合并版本中传入线程读到的局部变量。
 *
 *   dir = 0    keyA > keyB 为假时交换，大的键留在左边，两个键相等也会交换。
 *   dir = 1    keyA > keyB 为真时交换，小的键留在左边。
 *
 * 例子用 (键, 原下标) 表示一项。降序比较 (3,0) 和 (7,1)，结果是 (7,1) 和 (3,0)。
 * 如果只交换键，下标 0 就会被错误地配给 7。即使两个键都是 5，(5,0) 和 (5,1)
 * 也可能交换成 (5,1) 和 (5,0)，这就是校验中“有序”和“稳定”要分开看的原因。
 */
__device__ inline void Comparator(uint &keyA, uint &valA, uint &keyB, uint &valB, uint dir)
{
    uint t;

    if ((keyA > keyB) == dir) {
        t    = keyA;
        keyA = keyB;
        keyB = t;
        t    = valA;
        valA = valB;
        valB = t;
    }
}

#endif

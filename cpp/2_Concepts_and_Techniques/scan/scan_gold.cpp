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

#include "scan_common.h"

/**
 * 先从 CPU 看清目标。下标从 0 开始，dst[j] 是同一个数组内 src[0] 到 src[j-1] 的和。
 * 输入          1  2  3   4
 * 包含自身      1  3  6  10     inclusive
 * 排除自身      0  1  3   6     exclusive，本例校验这一行
 * 对照上一例 reduction，加法归约只需要总和 10，前缀和则为每个位置保留一个结果。
 *
 * 应用举例。四个线程要分别生成 3、5、2、4 个三角形，扫描数量得到写入起点 0、3、8、10。
 * 它们可分别写下标 0～2、3～7、8～9、10～13，写入区间互不重叠。最后的起点 10 加数量 4 得总数 14。
 */
extern "C" void scanExclusiveHost(uint *dst, uint *src, uint batchSize, uint arrayLength)
{
    // 外层每次将两个指针都向后移动 arrayLength 项。输入 1～8 分成两个长度为 4 的数组时，
    // 结果为 [0,1,3,6] 和 [0,5,11,18]。第二组的首项不会继承前一组的总和。
    for (uint i = 0; i < batchSize; i++, src += arrayLength, dst += arrayLength) {
        // 当前位置之前没有元素，加法的单位元为 0。
        dst[0] = 0;

        // j=3 时，用前一步的 3 加上 src[2] 的 3 得到 6。单个数组内，这种写法逐项依赖上一个结果。
        // GPU 在 scan.cu 的 scan1Inclusive 中让线程先读同一轮旧值，再一起写新值，逐轮扩大覆盖范围。
        for (uint j = 1; j < arrayLength; j++)
            dst[j] = src[j - 1] + dst[j - 1];
    }
}

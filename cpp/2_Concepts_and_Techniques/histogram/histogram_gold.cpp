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

#include "histogram_common.h"

/*
 * 这两个函数在 CPU 上产生参考结果，便于单独看清每个字节该进哪个桶。
 * 两个版本共用同一份输入，读取时不修改它。先把自己的输出桶清零，每读一个字节就让一个桶加 1。
 *
 * 默认输入开头在本机是 59、21、126、181、165、211、57、169。只看这 8 个字节，
 *   64 桶的下标为 14、5、31、45、41、52、14、42。桶 14 中累计 2 次。
 *   256 桶直接用原值作下标，桶 57 和桶 59 各 1 次。每个版本的所有桶相加都应为 8。
 * 可在同目录的 histogram.html 中修改输入，验证桶的边界。
 */

extern "C" void histogram64CPU(uint *h_Histogram, void *h_Data, uint byteCount)
{
    // main 按 256 个 uint 分配主机结果数组，这一轮只使用下标 0～63。
    for (uint i = 0; i < HISTOGRAM64_BIN_COUNT; i++)
        h_Histogram[i] = 0;

    // 每次按一个 32 位字读取 4 个字节，没有单独处理末尾 1～3 字节的代码。
    assert(sizeof(uint) == 4 && (byteCount % 4) == 0);

    for (uint i = 0; i < (byteCount / 4); i++) {
        // 转换指针后，i 号字覆盖字节 4i～4i+3。小端机器上第一个字为 0xB57E153B。
        // 对第 k 个字节，先跳过前面 8k 位，再丢弃最低 2 位。0x3F 仅保留接下来的 6 位。
        // 例如 (0xB57E153B >> 2) & 0x3F = 14。第一轮分别累加桶 14、5、31、45。
        uint data = ((uint *)h_Data)[i];
        h_Histogram[(data >> 2) & 0x3FU]++;
        h_Histogram[(data >> 10) & 0x3FU]++;
        h_Histogram[(data >> 18) & 0x3FU]++;
        h_Histogram[(data >> 26) & 0x3FU]++;
    }
}

extern "C" void histogram256CPU(uint *h_Histogram, void *h_Data, uint byteCount)
{
    // 重新清零全部 256 项，覆盖刚才的 64 桶结果。调用顺序见 main.cpp 的两次 CPU 校验。
    for (uint i = 0; i < HISTOGRAM256_BIN_COUNT; i++)
        h_Histogram[i] = 0;

    assert(sizeof(uint) == 4 && (byteCount % 4) == 0);

    for (uint i = 0; i < (byteCount / 4); i++) {
        // 这次保留完整字节。移位 0、8、16、24 位后取低 8 位，首轮得到 59、21、126、181。
        // 对任意 b∈[0,63]，把这里的桶 4b、4b+1、4b+2、4b+3 加起来就应等于 64 桶版本的桶 b。
        // 例如 56～59 的计数 262211 + 261781 + 262327 + 261581 = 1047900，对应桶 14。
        uint data = ((uint *)h_Data)[i];
        h_Histogram[(data >> 0) & 0xFFU]++;
        h_Histogram[(data >> 8) & 0xFFU]++;
        h_Histogram[(data >> 16) & 0xFFU]++;
        h_Histogram[(data >> 24) & 0xFFU]++;
    }
}

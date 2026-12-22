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

/**
**************************************************************************
* \file dct8x8_kernel_quantization.cu
* \brief Contains unoptimized quantization routines. Device code.
*
* This code implements CUDA versions of quantization of Discrete Cosine
* Transform coefficients with 8x8 blocks for float and short arrays.
*/

#pragma once
#include <cooperative_groups.h>

namespace cg = cooperative_groups;
#include "Common.h"

/**
 *  JPEG quality=0_of_12 quantization matrix
 */
// CPU 的 Q_GOLD 与两种 GPU 量化路径使用相同的 64 个步长。它们按图块内的频率位置排列。
// 每项执行除以步长、取整，再乘回步长。为了演示逆变换，数组中直接保存乘回步长后的值。
__constant__ short Q[] = {32, 33, 51, 81, 66, 39, 34, 17, 33, 36, 48, 47, 28, 23, 12, 12, 51, 48, 47, 28, 23, 12,
                          12, 12, 81, 47, 28, 23, 12, 12, 12, 12, 66, 28, 23, 12, 12, 12, 12, 12, 39, 23, 12, 12,
                          12, 12, 12, 12, 34, 12, 12, 12, 12, 12, 12, 12, 17, 12, 12, 12, 12, 12, 12, 12};

/**
**************************************************************************
*  Performs in-place quantization of given DCT coefficients plane using
*  predefined quantization matrices (for floats plane). Unoptimized.
*
* \param SrcDst         [IN/OUT] - DCT coefficients plane
* \param Stride         [IN] - Stride of SrcDst
*
* \return None
*/
// 两种浮点正变换都走这里。即使 CUDA 2 之前每线程输出 8 项，这次也重新按每块 8×8 个线程启动。
__global__ void CUDAkernelQuantizationFloat(float *SrcDst, int Stride)
{
    // Block index
    int bx = blockIdx.x;
    int by = blockIdx.y;

    // Thread index (current coefficient)
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // copy current coefficient to the local variable
    // 对图块起点 (72,208)，块号 (9,26)，线程 (0,1) 读取整图 [209][72]，下标为 107080。
    // 查表只用块内下标 1×8+0=8，Q[8]=33。一个线程读写一格，其他线程不会覆盖它。
    float curCoef  = SrcDst[(by * BLOCK_SIZE + ty) * Stride + (bx * BLOCK_SIZE + tx)];
    float curQuant = (float)Q[ty * BLOCK_SIZE + tx];

    // quantize the current coefficient
    // 24.824768 和 24.824749 都会得到等级 1，最终写回 33。取整会丢失信息，也可能放大细微差异。
    // 例如图块 (224,264) 的直流系数在 CUDA 1 为 912，在 CUDA 2 为 911.999939，Q[0]=32。
    // 两者除以 32 后分别是 28.5 和 28.499998，roundf 得 29 和 28，写回 928 和 896。
    float quantized = roundf(curCoef / curQuant);
    curCoef         = quantized * curQuant;

    // copy quantized coefficient back to the DCT-plane
    SrcDst[(by * BLOCK_SIZE + ty) * Stride + (bx * BLOCK_SIZE + tx)] = curCoef;
}

/**
**************************************************************************
*  Performs in-place quantization of given DCT coefficients plane using
*  predefined quantization matrices (for shorts plane). Unoptimized.
*
* \param SrcDst         [IN/OUT] - DCT coefficients plane
* \param Stride         [IN] - Stride of SrcDst
*
* \return None
*/
// short 正变换和逆变换按 32×32 区域工作。量化仍按每块 8×8 个线程，一线程处理一个整数系数。
__global__ void CUDAkernelQuantizationShort(short *SrcDst, int Stride)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // Block index
    int bx = blockIdx.x;
    int by = blockIdx.y;

    // Thread index (current coefficient)
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // copy current coefficient to the local variable
    // Stride 的单位是 short，整图下标和查表下标的算法与浮点版一致。读数来自同一张 SrcDst。
    short curCoef  = SrcDst[(by * BLOCK_SIZE + ty) * Stride + (bx * BLOCK_SIZE + tx)];
    short curQuant = Q[ty * BLOCK_SIZE + tx];

    // quantize the current coefficient
    // 整数除法会截断，先给幅值加上步长的一半来实现就近取整，负数最后恢复符号。
    // 例如 −24、步长 33，(24+16)/33 取整数为 1，恢复负号后是 −1，最后写回 −33。
    if (curCoef < 0) {
        curCoef = -curCoef;
        curCoef += curQuant >> 1;
        curCoef /= curQuant;
        curCoef = -curCoef;
    }
    else {
        // 原例 F[1][0]=24，步长为 33。加 16 后整除 33 得 1，反量化为 33，与两个浮点版相同。
        curCoef += curQuant >> 1;
        curCoef /= curQuant;
    }

    // 保留原版块同步。各线程的 curCoef 和 curQuant 都是局部量，这里的计算没有跨线程交换数据。
    cg::sync(cta);

    // 乘回步长后可以直接交给 CUDAkernelShortIDCT。相邻系数互不依赖，这里没有压缩数组长度。
    curCoef = curCoef * curQuant;

    // copy quantized coefficient back to the DCT-plane
    SrcDst[(by * BLOCK_SIZE + ty) * Stride + (bx * BLOCK_SIZE + tx)] = curCoef;
}

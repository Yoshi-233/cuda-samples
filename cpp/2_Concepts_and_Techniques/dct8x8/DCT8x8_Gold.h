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
* \file DCT8x8_Gold.h
* \brief Contains declaration of CPU versions of DCT, IDCT and quantization
* routines.
*
* Contains declaration of CPU versions of DCT, IDCT and quantization
* routines.
*/

#pragma once

#include "BmpUtil.h"

// 这几个接口由 DCT8x8_Gold.cpp 在 CPU 上实现，dct8x8.cu 通过这里的声明调用。
// 图像按行存放，Size 只描述有效宽高。Stride 以指针指向的元素为单位，包含行末可能的填充。
extern "C"
{
    // Gold 1 用两次 8×8 矩阵乘法。正向从减了 128 的灰度生成系数，逆向从系数恢复平移后的灰度。
    void computeDCT8x8Gold1(const float *fSrc, float *fDst, int Stride, ROI Size);
    void computeIDCT8x8Gold1(const float *fSrc, float *fDst, int Stride, ROI Size);
    // 量化与反量化在同一数组中完成，返回时每项都是对应步长的整数倍。两个 Gold 路径都用 float 版。
    void quantizeGoldFloat(float *fSrcDst, int Stride, ROI Size);
    void quantizeGoldShort(short *fSrcDst, int Stride, ROI Size);
    // Gold 2 把二维变换拆成两遍快速一维变换，方便和 CUDA 2、CUDA short 的重建结果对照。
    void computeDCT8x8Gold2(const float *fSrc, float *fDst, int Stride, ROI Size);
    void computeIDCT8x8Gold2(const float *fSrc, float *fDst, int Stride, ROI Size);
}

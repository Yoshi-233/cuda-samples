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

/*
 * This sample demonstrates two adaptive image denoising techniques:
 * KNN and NLM, based on computation of both geometric and color distance
 * between texels. While both techniques are already implemented in the
 * DirectX SDK using shaders, massively speeded up variation
 * of the latter technique, taking advantage of shared memory, is implemented
 * in addition to DirectX counterparts.
 * See supplied whitepaper for more explanations.
 */

// 本文件把 CUDA 数组、纹理对象和四组核函数连在一起。入口在 imageDenoisingGL.cpp。
// 先读 CUDA_MallocArray 看输入是什么，再从 runImageFilters 追到对应的 .cuh。
// 同目录 imageDenoising.html 可以切换样点，把每个候选的权重、混色和实际输出放在一起比较。
#include <helper_cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "imageDenoising.h"

////////////////////////////////////////////////////////////////////////////////
// Helper functions
////////////////////////////////////////////////////////////////////////////////
float Max(float x, float y) { return (x > y) ? x : y; }

float Min(float x, float y) { return (x < y) ? x : y; }

// 网格按块向上取整。图像 320×408，每块 8×8 个线程，恰好为 40×51 个完整块。
int iDivUp(int a, int b) { return ((a % b) != 0) ? (a / b + 1) : (a / b); }

// lerpf(a,b,c) 等于 (1−c)×a + c×b。调用处 a 是降噪后的均值，b 是原色，c 是保留原色的比例。
// 普通 NLM 在 (219,219) 的红色通道按 0～255 计，约为 0.8×186.395 + 0.2×167 = 182.516。
__device__ float lerpf(float a, float b, float c) { return a + (b - a) * c; }

// 这里只算三个颜色通道差值的平方和，不开方，忽略 w。纹理读出的 RGB 已归一化。
// (167,133,53) 与右邻 (172,137,59) 的距离是 (5²+4²+6²)/255² ≈ 0.001184。
// KNN 每个候选调用一次，普通 NLM 则把两个 7×7 图块中 49 对像素的距离相加。
__device__ float vecLen(float4 a, float4 b)
{
    return ((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y) + (b.z - a.z) * (b.z - a.z));
}

// 把归一化颜色换回字节值，正数转 int 截去小数，例如 182.516 得到 182。
// 按位打包得到 0xAABBGGRR，小端内存按地址递增依次为 R、G、B、A。调用者将 A 置 0。
__device__ TColor make_color(float r, float g, float b, float a)
{
    return ((int)(a * 255.0f) << 24) | ((int)(b * 255.0f) << 16) | ((int)(g * 255.0f) << 8) | ((int)(r * 255.0f) << 0);
}

////////////////////////////////////////////////////////////////////////////////
// Global data handlers and parameters
////////////////////////////////////////////////////////////////////////////////
// Texture object and channel descriptor for image texture
// a_Src 存像素数据，uchar4tex 描述每个元素的四个 8 位通道，texImage 指定如何采样该数组。
// 输出另由调用方提供 d_dst。每轮都读原图，同一帧内也不会读取其他线程刚写的降噪结果。
cudaTextureObject_t   texImage;
cudaChannelFormatDesc uchar4tex = cudaCreateChannelDesc<uchar4>();

// CUDA array descriptor
cudaArray *a_Src;

////////////////////////////////////////////////////////////////////////////////
// Filtering kernels
////////////////////////////////////////////////////////////////////////////////
// 从这里进入四份实现。每份都提供可由 C++ 调用的 cuda_* 主机函数，再由它发起 <<<grid,threads>>>。
// 推荐先读 Copy 看坐标和写回，再对比 KNN、NLM 的距离，最后看 NLM2 在块内共享权重。
#include "imageDenoising_copy_kernel.cuh"
#include "imageDenoising_knn_kernel.cuh"
#include "imageDenoising_nlm2_kernel.cuh"
#include "imageDenoising_nlm_kernel.cuh"

// h_Src 指向主机指针，*h_Src 才是 BMP 解码后的像素首地址。函数把输入拷入 CUDA 数组，
// 并通过文件级变量保存数组与纹理句柄。它不接管主机缓冲区，主机缓冲区仍由调用方释放。
extern "C" cudaError_t CUDA_MallocArray(uchar4 **h_Src, int imageW, int imageH)
{
    cudaError_t error;

    // cudaMallocArray 的宽高以元素数、行数计。下一行的源行跨度与拷贝宽度都以字节计。
    // 本例一行 320×4 = 1280 字节，从目标偏移 (0,0) 开始拷 408 行。
    // 注意这里连续给 error 赋值，返回值只保留了第二次调用的状态。
    error = cudaMallocArray(&a_Src, &uchar4tex, imageW, imageH);
    error = cudaMemcpy2DToArray(
        a_Src, 0, 0, *h_Src, sizeof(uchar4) * imageW, sizeof(uchar4) * imageW, imageH, cudaMemcpyHostToDevice);

    cudaResourceDesc texRes;
    memset(&texRes, 0, sizeof(cudaResourceDesc));

    // 把纹理资源关联到刚填好的数组。创建纹理对象时不用再拷贝一份像素。
    texRes.resType         = cudaResourceTypeArray;
    texRes.res.array.array = a_Src;

    cudaTextureDesc texDescr;
    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    // 区分坐标和颜色。坐标未归一化，(219.5,219.5) 采到像素 (219,219) 的中心。
    // 虽使用线性过滤，后续只加整数偏移，仍落在各像素中心。颜色归一化由 readMode 单独控制。
    // 这里填写 Wrap，但 CUDA 对未归一化坐标会把 Wrap 调整为 Clamp。靠边取样会落在边缘像素。
    texDescr.normalizedCoords = false;
    texDescr.filterMode       = cudaFilterModeLinear;
    texDescr.addressMode[0]   = cudaAddressModeWrap;
    texDescr.addressMode[1]   = cudaAddressModeWrap;
    texDescr.readMode         = cudaReadModeNormalizedFloat;

    // 创建成功后，主机把 texImage 作为参数传给核函数，设备端可用 tex2D<float4> 读取。
    checkCudaErrors(cudaCreateTextureObject(&texImage, &texRes, &texDescr, NULL));

    return error;
}

// 这个函数只释放数组。原例没有显式调用 cudaDestroyTextureObject。
// 复用代码时应先等最后一次采样完成，销毁纹理对象，再释放底层 CUDA 数组。
extern "C" cudaError_t CUDA_FreeArray() { return cudaFreeArray(a_Src); }

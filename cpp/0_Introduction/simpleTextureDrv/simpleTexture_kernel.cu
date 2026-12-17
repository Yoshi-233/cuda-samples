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

#ifndef _SIMPLETEXTURE_KERNEL_H_
#define _SIMPLETEXTURE_KERNEL_H_
#include <cuda.h>

////////////////////////////////////////////////////////////////////////////////
//! Transform an image using texture lookups
//! @param g_odata  output data in global memory
////////////////////////////////////////////////////////////////////////////////
// extern "C" 保留入口名 transformKernel，便于主机用 cuModuleGetFunction 按名字查找。
// g_odata 对应输出显存 d_data。tex 是按值传来的纹理句柄，关联输入 cu_array 以及采样规则。
extern "C" __global__ void transformKernel(float *g_odata, int width, int height, float theta, CUtexObject tex)
{
    // calculate normalized texture coordinates
    // 沿用 simpleTexture 的例子。坐标 (x, y) 表示 (列, 行)，下标从 0 开始，每块 8 × 8 个线程。
    // 块 (37, 32) 的线程 (4, 0) 负责输出 (37 × 8 + 4, 32 × 8 + 0) = (300, 256)。
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    // 写入位置保持不变。先把输出坐标换成相对图像中心的像素偏移 (44, 0)，再反查原图的采样位置。
    float u  = (float)x - (float)width / 2;
    float v  = (float)y - (float)height / 2;
    // theta = 0.5 弧度。旋转后偏移约为 (38.6136, 21.0947)，本图的行号向下增加。
    float tu = u * cosf(theta) - v * sinf(theta);
    float tv = v * cosf(theta) + u * sinf(theta);

    // 每个方向都除以 512，得到相对中心的比例 (0.075417, 0.041201)。
    tu /= (float)width;
    tv /= (float)height;

    // read from texture and write to global memory
    /*
     * 最后加上半张图，得到 UV ≈ (0.575417, 0.541201)。主机已开启归一化坐标和双线性过滤。
     * 每个纹素的中心离自身左边和上边各半格。要找插值的四个邻点，算 X = U × 512 - 0.5，Y = V × 512 - 0.5。
     * 得到 (294.1136, 276.5947)，小数部分是向右、向下的插值权重。原图灰度如下。
     *
     *                  第 294 列   第 295 列
     *      第 276 行       194          193
     *      第 277 行       196          193
     *
     * cu_array 存的是这些灰度除以 255 后的 float。T400 上回读到约 0.76447612，
     * 写入位置为 g_odata[256 × 512 + 300]，即 g_odata[131372]。保存到 PGM 后灰度为 194。
     *
     * 本次 sm_75 的反汇编中，核函数内偏移 0x16a0 的 TEX 把采样结果放进 R5，
     * 0x16e0 的 STG.E.SYS [R2], R5 再把结果写入全局内存。其他编译配置下偏移和寄存器号可能变化。
     */
    g_odata[y * width + x] = tex2D<float>(tex, tu + 0.5f, tv + 0.5f);
}

#endif // #ifndef _SIMPLETEXTURE_KERNEL_H_

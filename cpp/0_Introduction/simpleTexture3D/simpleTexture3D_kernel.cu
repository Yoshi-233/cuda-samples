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

#ifndef _SIMPLETEXTURE3D_KERNEL_CU_
#define _SIMPLETEXTURE3D_KERNEL_CU_

#include <helper_cuda.h>
#include <helper_math.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned int  uint;
typedef unsigned char uchar;

/*
 * 配合 simpleTexture3D.cpp 阅读。这个文件既有 CPU 函数，也有 GPU 核函数。
 *   加载时  loadVolumeData → initCuda，把 Bucky.raw 上传到下面的三维数组，创建纹理对象。
 *   每一帧  display → render → render_kernel → d_render，输出一张 512 × 512 的切片。
 *   按下 f  keyboard → setTextureFilterMode，复用原数组，切换线性过滤和点采样。
 *   关闭时  cleanup → cleanupCuda，销毁纹理对象，释放数组。
 *
 * d_volumeArray 保存体素，tex 描述如何读取这些体素。d_output 是调用者传进来的另一块输出空间。
 */
cudaArray          *d_volumeArray = 0;
cudaTextureObject_t tex; // 3D texture

__global__ void d_render(uint *d_output, uint imageW, uint imageH, float w, cudaTextureObject_t texObj)
{
    // 跟踪块 (8, 8) 中的线程 (0, 0)，所有下标从 0 开始。__umul24 用两个无符号数的低 24 位相乘，
    // 在本例的数值范围内按普通乘法计算即可。输出列 x 和行 y 都是 8 × 16 + 0 = 128。
    uint x = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
    uint y = __umul24(blockIdx.y, blockDim.y) + threadIdx.y;

    // 除以输出图宽高 512，得到 u = v = 0.25。纹理硬件再按输入体数据的尺寸 32 定位。
    // w 由 CPU 传入，同一帧的所有线程共用它。改变 w 就能沿深度观察切片，无需重新上传体数据。
    float u = x / (float)imageW;
    float v = y / (float)imageH;
    // read from 3D texture
    /*
     * 假设当前 w = 0.5。用 Bucky.raw 中的真实字节推算一次三线性插值。
     * 第 0 个体素的中心在 0.5。为了让整数下标对应体素中心，先把归一化坐标乘各轴尺寸再减 0.5。
     *   X = 0.25 × 32 - 0.5 = 7.5，Y = 7.5，Z = 0.5 × 32 - 0.5 = 15.5。
     * 三个方向都落在两个中心的正中间，因此 2 × 2 × 2 个邻点各占 1/8。
     *
     *              z = 15                 z = 16
     *           x = 7   x = 8          x = 7   x = 8
     *   y = 7      63     117            117     181
     *   y = 8      44      66             91     115
     *
     * 例如 (7, 7, 15) 的 63 来自原文件偏移 15 × 1024 + 7 × 32 + 7 = 15591 字节。
     *   先在 z = 15 平面做双线性插值    (63 + 117 + 44 + 66) / 4 = 72.5
     *   再在 z = 16 平面做双线性插值    (117 + 181 + 91 + 115) / 4 = 126
     *   最后沿 z 插值                    72.5 × 0.5 + 126 × 0.5 = 99.25
     * 以上为了方便手算，沿用文件的 0～255 量程。cudaReadModeNormalizedFloat 会把 uchar 归一化，
     * 所以这里一次 tex3D<float> 返回的 voxel 约为 99.25 / 255 = 0.389216。
     *
     * 对照键盘操作。保持 w = 0.5 切到 Point 时，直接取 floor((u, v, w) × 32) = (8, 8, 16)，
     * 对应 115。在线性模式下把 w 调到 0.51 时，Z ≈ 15.82，两层的权重变为约 18% 和 82%。
     * 交互图见 ../../../notes/diagrams/simpleTexture3D.html。硬件权重精度有限，结果可能与手算略有差异。
     */
    float voxel = tex3D<float>(texObj, u, v, w);

    // 这里只检查输出范围，采样在前面已经发生。默认网格正好覆盖 512 × 512 个像素。
    if ((x < imageW) && (y < imageH)) {
        // write output color
        // i = 128 × 512 + 128 = 65664。下标按 uint 计，在输出缓冲区中的字节偏移是 262656。
        // w = 0.5 时，99.25 转成 uint 截去小数，写入 99。小端内存中四字节为 63 00 00 00（十六进制）。
        // 回到 .cpp 的 display 看 glDrawPixels，GL_RGBA 按字节取到的红色分量为 99，其他分量为 0。
        uint i      = __umul24(y, imageW) + x;
        d_output[i] = voxel * 255;
    }
}

extern "C" void setTextureFilterMode(bool bLinearFilter)
{
    // CPU 在 keyboard 的 'f' 分支调用这里。只销毁旧采样句柄，原始数据仍在 d_volumeArray 中。
    if (tex) {
        checkCudaErrors(cudaDestroyTextureObject(tex));
    }
    cudaResourceDesc texRes;
    memset(&texRes, 0, sizeof(cudaResourceDesc));

    texRes.resType         = cudaResourceTypeArray;
    texRes.res.array.array = d_volumeArray;

    cudaTextureDesc texDescr;
    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    texDescr.normalizedCoords = true;
    // true 在相邻体素之间插值，false 只读一个体素。坐标、边界和返回值的规则与 initCuda 相同。
    texDescr.filterMode       = bLinearFilter ? cudaFilterModeLinear : cudaFilterModePoint;
    ;
    texDescr.addressMode[0] = cudaAddressModeWrap;
    texDescr.addressMode[1] = cudaAddressModeWrap;
    texDescr.addressMode[2] = cudaAddressModeWrap;
    texDescr.readMode       = cudaReadModeNormalizedFloat;

    // 新句柄写回全局变量 tex。下一次调用 render_kernel 时就会把它传给 GPU。
    checkCudaErrors(cudaCreateTextureObject(&tex, &texRes, &texDescr, NULL));
}

extern "C" void initCuda(const uchar *h_volume, cudaExtent volumeSize)
{
    // create 3D array
    // 由 .cpp 的 loadVolumeData 调用。每个体素是一个 8 位无符号数，输入尺寸为 32 × 32 × 32。
    // 与 simpleLayeredTexture 对照，此处没有 cudaArrayLayered。第三个尺寸表示连续的深度方向，
    // tex3D 可以跨层插值。tex2DLayered 用整数层号选定一张图后，只在那张图里过滤。
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<uchar>();
    checkCudaErrors(cudaMalloc3DArray(&d_volumeArray, &channelDesc, volumeSize));

    // copy data to 3D array
    // 清零后源、目标起点都是 (0, 0, 0)。源指针描述依次给出 CPU 地址、行跨度、有效行宽和每层行数。
    // 每行 32 个 uchar，行跨度和有效行宽恰好都是 32 字节，向后跨一层需要跳过 32 × 32 = 1024 字节。
    cudaMemcpy3DParms copyParams = {0};
    copyParams.srcPtr =
        make_cudaPitchedPtr((void *)h_volume, volumeSize.width * sizeof(uchar), volumeSize.width, volumeSize.height);
    copyParams.dstArray = d_volumeArray;
    // 目标是 CUDA 数组，extent.width 按数组元素计。整次拷贝覆盖 32 列、32 行、32 层。
    copyParams.extent   = volumeSize;
    copyParams.kind     = cudaMemcpyHostToDevice;
    checkCudaErrors(cudaMemcpy3D(&copyParams));

    // texRes 指定数据来源。纹理对象关联已上传的数组，创建句柄无需再复制一份体数据。
    cudaResourceDesc texRes;
    memset(&texRes, 0, sizeof(cudaResourceDesc));

    texRes.resType         = cudaResourceTypeArray;
    texRes.res.array.array = d_volumeArray;

    cudaTextureDesc texDescr;
    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    // access with normalized texture coordinates
    // normalizedCoords 决定坐标的单位，沿任意轴移动 1/32 就走过一个体素间距。
    texDescr.normalizedCoords = true;
    // linear interpolation
    // 三维 Linear 最多混合八个邻点。d_render 的 (128, 128) 示例正好能看到八个体素一起贡献。
    texDescr.filterMode = cudaFilterModeLinear;
    // wrap texture coordinates
    // 三项分别控制 u、v、w。Wrap 周期重复，深度越过 1 后又回到开头。
    // 例如 w = 0 对应 Z = -0.5，线性过滤的两个相邻深度下标 -1 和 0 会回绕到 31 和 0。
    texDescr.addressMode[0] = cudaAddressModeWrap;
    texDescr.addressMode[1] = cudaAddressModeWrap;
    texDescr.addressMode[2] = cudaAddressModeWrap;
    // readMode 决定取值的单位。0～255 的 uchar 在采样时映射到 [0, 1]，底层仍按单字节存储。
    texDescr.readMode       = cudaReadModeNormalizedFloat;

    // 通过 &tex 取得句柄，最后的 NULL 表示不额外指定资源视图。返回 .cpp 后可以释放 CPU 输入。
    checkCudaErrors(cudaCreateTextureObject(&tex, &texRes, &texDescr, NULL));
}

extern "C" void render_kernel(dim3 gridSize, dim3 blockSize, uint *d_output, uint imageW, uint imageH, float w)
{
    // 这是 CPU 函数。交互模式的 render 传入映射的 PBO 指针，runAutoTest 则传入 cudaMalloc 的指针。
    // 这里用当前的 tex 启动 GPU 核函数。32 × 32 个块，每块 16 × 16 个线程，使用默认流。
    // 启动返回后，交互路径由 .cpp 的 Unmap 安排 CUDA 与 GL 的先后顺序，测试路径由 CPU 等待完成。
    d_render<<<gridSize, blockSize>>>(d_output, imageW, imageH, w, tex);
}

void cleanupCuda()
{
    // .cpp 的 cleanup 已经处理了输出 PBO。这里释放输入，先销毁引用数组的纹理对象，再释放数组。
    if (tex) {
        checkCudaErrors(cudaDestroyTextureObject(tex));
    }
    if (d_volumeArray) {
        checkCudaErrors(cudaFreeArray(d_volumeArray));
    }
}

#endif // #ifndef _SIMPLETEXTURE3D_KERNEL_CU_

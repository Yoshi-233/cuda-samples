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
* \file dct8x8_kernel1.cu
* \brief Contains 1st CUDA implementations of DCT, IDCT and quantization
*routines,
*        used in JPEG internal data processing. Device code.
*
* This code implements first CUDA versions of forward and inverse Discrete
*Cosine
* Transform to blocks of image pixels (of 8x8 size), as in JPEG standard. The
*data
* processing is done using floating point representation.
* The routine that performs quantization of coefficients can be found in
* dct8x8_kernel_quantization.cu file.
*/
#pragma once
#include <cooperative_groups.h>

namespace cg = cooperative_groups;
#include "Common.h"

/**
 *  This unitary matrix performs discrete cosine transform of rows of the matrix
 * to the left
 */
// WrapperCUDA1 从本文件启动正变换和逆变换。DCTv8matrix 是所有线程块共用的只读系数表 D，
// 每项 D[n][k] 给出位置 n 在频率 k 上的权重。通过改变下标增量，同一张表可按行读，也可按列读。
__constant__ float DCTv8matrix[] = {
    0.3535533905932738f,  0.4903926402016152f,  0.4619397662556434f,  0.4157348061512726f,  0.3535533905932738f,
    0.2777851165098011f,  0.1913417161825449f,  0.0975451610080642f,  0.3535533905932738f,  0.4157348061512726f,
    0.1913417161825449f,  -0.0975451610080641f, -0.3535533905932737f, -0.4903926402016152f, -0.4619397662556434f,
    -0.2777851165098011f, 0.3535533905932738f,  0.2777851165098011f,  -0.1913417161825449f, -0.4903926402016152f,
    -0.3535533905932738f, 0.0975451610080642f,  0.4619397662556433f,  0.4157348061512727f,  0.3535533905932738f,
    0.0975451610080642f,  -0.4619397662556434f, -0.2777851165098011f, 0.3535533905932737f,  0.4157348061512727f,
    -0.1913417161825450f, -0.4903926402016153f, 0.3535533905932738f,  -0.0975451610080641f, -0.4619397662556434f,
    0.2777851165098009f,  0.3535533905932738f,  -0.4157348061512726f, -0.1913417161825453f, 0.4903926402016152f,
    0.3535533905932738f,  -0.2777851165098010f, -0.1913417161825452f, 0.4903926402016153f,  -0.3535533905932733f,
    -0.0975451610080649f, 0.4619397662556437f,  -0.4157348061512720f, 0.3535533905932738f,  -0.4157348061512727f,
    0.1913417161825450f,  0.0975451610080640f,  -0.3535533905932736f, 0.4903926402016152f,  -0.4619397662556435f,
    0.2777851165098022f,  0.3535533905932738f,  -0.4903926402016152f, 0.4619397662556433f,  -0.4157348061512721f,
    0.3535533905932733f,  -0.2777851165098008f, 0.1913417161825431f,  -0.0975451610080625f};

// Temporary blocks
// 尽管声明写在函数外，每个线程块仍有自己的一对共享数组。64 个线程合计用 2×64×4=512 字节。
// 正向流程是纹理 → Local1 存像素 → Local2 存列变换结果 → Local1 存最终系数 → Dst。
// 两个内核分开启动，数据跨启动保存在设备内存里，不能依赖共享数组在下次启动时保留原值。
__shared__ float CurBlockLocal1[BLOCK_SIZE2];
__shared__ float CurBlockLocal2[BLOCK_SIZE2];

/**
**************************************************************************
*  Performs 1st implementation of 8x8 block-wise Forward Discrete Cosine
*Transform of the given
*  image plane and outputs result to the array of coefficients.
*
* \param Dst            [OUT] - Coefficients plane
* \param ImgWidth       [IN] - Stride of Dst
* \param OffsetXBlocks  [IN] - Offset along X in blocks from which to perform
*processing
* \param OffsetYBlocks  [IN] - Offset along Y in blocks from which to perform
*processing
*
* \return None
*/
// dct8x8.html 第二讲的绿色行对应下面的第二遍点积。每块 8×8，线程 (tx,ty) 最终写 F[ty][tx]。
__global__ void
CUDAkernel1DCT(float *Dst, int ImgWidth, int OffsetXBlocks, int OffsetYBlocks, cudaTextureObject_t TexSrc)
{
    // Handle to thread block group
    // cta 代表本块的 64 个线程。cg::sync(cta) 在这里是块级屏障，别的块可以独立推进。
    cg::thread_block cta = cg::this_thread_block();
    // Block index
    // 两个偏移都以 8×8 图块计，本例传 0。选块 (9,26)，整图起点为 (72,208)。
    const int bx = blockIdx.x + OffsetXBlocks;
    const int by = blockIdx.y + OffsetYBlocks;

    // Thread index (current coefficient)
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Texture coordinates
    // 线程 (0,1) 采样 (72.5,209.5)。左移 3 位把图块号换成像素坐标，再加 0.5 对准纹素中心。
    const float tex_x = (float)((bx << BLOCK_SIZE_LOG2) + tx) + 0.5f;
    const float tex_y = (float)((by << BLOCK_SIZE_LOG2) + ty) + 0.5f;

    // copy current image pixel to the first block
    // 此线程写 Local1[1×8+0]，值是原灰度 254 减 128 得到的 126。其余 63 个线程各填自己的格子。
    CurBlockLocal1[(ty << BLOCK_SIZE_LOG2) + tx] = tex2D<float>(TexSrc, tex_x, tex_y);

    // synchronize threads to make sure the block is copied
    // 第一次同步保护下面的列读取。线程 (0,1) 还要读第 0 列中另外 7 个线程搬入的数据。
    cg::sync(cta);

    // calculate the multiplication of DCTv8matrixT * A and place it in the second
    // block
    // 第一遍先取纵向频率 ty。D 的第 ty 列也是 Dᵀ 的第 ty 行，按列取权重就省去单独存放 Dᵀ。
    // 线程 (0,1) 从 D[1] 和 Local1[0] 起步。两边的下标每轮都加 8，沿列向下走。
    float curelem             = 0;
    int   DCTv8matrixIndex    = 0 * BLOCK_SIZE + ty;
    int   CurBlockLocal1Index = 0 * BLOCK_SIZE + tx;
    // D 的下标      1    9   17   25   33   41   49   57
    // 像素下标      0    8   16   24   32   40   48   56
    // 像素数值    126  126  122  122  123  122  117  114
    // 每个线程自己累加 8 项。unroll 允许编译器展开固定次数的循环，64 个点积由不同线程并行完成。
#pragma unroll

    for (int i = 0; i < BLOCK_SIZE; i++) {
        curelem += DCTv8matrix[DCTv8matrixIndex] * CurBlockLocal1[CurBlockLocal1Index];
        DCTv8matrixIndex += BLOCK_SIZE;
        CurBlockLocal1Index += BLOCK_SIZE;
    }

    // 线程 (0,1) 写 Local2[8]≈9.528781。此时得到的只是第 0 列在纵向频率 1 上的系数。
    CurBlockLocal2[(ty << BLOCK_SIZE_LOG2) + tx] = curelem;

    // synchronize threads to make sure the first 2 matrices are multiplied and
    // the result is stored in the second block
    // 第二次同步保护两件事。整块都已读完 Local1 的原像素，下一遍才能复用这块存储。
    // 同时所有列的中间值都已写好，线程可以横向读取同一频率在相邻列上的分量。
    cg::sync(cta);

    // calculate the multiplication of (DCTv8matrixT * A) * DCTv8matrix and place
    // it in the first block
    // 第二遍再取横向频率 tx。清零累加器，Local2 从第 ty 行开头连续取 8 项，D 仍按列取数。
    // 对于线程 (0,1)，Local2[8..15] 由线程 (0,1)～(7,1) 写入，依次约为
    // 9.5288、6.3306、10.8773、11.5106、11.8094、9.4789、7.9364、2.7432。
    curelem                 = 0;
    int CurBlockLocal2Index = (ty << BLOCK_SIZE_LOG2) + 0;
    DCTv8matrixIndex        = 0 * BLOCK_SIZE + tx;
#pragma unroll

    for (int i = 0; i < BLOCK_SIZE; i++) {
        curelem += CurBlockLocal2[CurBlockLocal2Index] * DCTv8matrix[DCTv8matrixIndex];
        CurBlockLocal2Index += 1;
        DCTv8matrixIndex += BLOCK_SIZE;
    }

    // 乘上 D 第 0 列的 8 个权重并相加，得到 F[1][0]≈24.824768，写回 Local1[8]。
    CurBlockLocal1[(ty << BLOCK_SIZE_LOG2) + tx] = curelem;

    // synchronize threads to make sure the matrices are multiplied and the result
    // is stored back in the first block
    // 源码保留了第三道块级屏障。这次紧接着每个线程只取自己写的那一格，没有前两次的跨线程取值。
    // 对比 short 版本，那里最后成对搬出的线程可能和写系数的线程分属不同 warp。
    cg::sync(cta);

    // copy current coefficient to its place in the result array
    // ImgWidth 接收的是包装函数传来的 DstStride，以 float 为单位。本机写 Dst[209×512+72]=Dst[107080]。
    // 这里相同的行列位置已经改为存整块的频率系数。单看输入像素 126 无法推出这格的最终值。
    Dst[FMUL(((by << BLOCK_SIZE_LOG2) + ty), ImgWidth) + ((bx << BLOCK_SIZE_LOG2) + tx)] =
        CurBlockLocal1[(ty << BLOCK_SIZE_LOG2) + tx];
}

/**
**************************************************************************
*  Performs 1st implementation of 8x8 block-wise Inverse Discrete Cosine
*Transform of the given
*  DCT coefficients plane and outputs result to the image array
*
* \param Dst            [OUT] - Image plane
* \param ImgWidth       [IN] - Stride of Dst
* \param OffsetXBlocks  [IN] - Offset along X in blocks from which to perform
*processing
* \param OffsetYBlocks  [IN] - Offset along Y in blocks from which to perform
*processing
*
* \return None
*/
// 返回 WrapperCUDA1 后，量化核函数原地更新 Dst，再将 Dst 复制回纹理绑定的数组，才进入此函数。
__global__ void
CUDAkernel1IDCT(float *Dst, int ImgWidth, int OffsetXBlocks, int OffsetYBlocks, cudaTextureObject_t TexSrc)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // Block index
    int bx = blockIdx.x + OffsetXBlocks;
    int by = blockIdx.y + OffsetYBlocks;

    // Thread index (current image pixel)
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Texture coordinates
    // 坐标寻址与正向一致。这里采样的是量化并乘回步长的系数，(72.5,209.5) 读到 33。
    const float tex_x = (float)((bx << BLOCK_SIZE_LOG2) + tx) + 0.5f;
    const float tex_y = (float)((by << BLOCK_SIZE_LOG2) + ty) + 0.5f;

    // copy current image pixel to the first block
    CurBlockLocal1[(ty << BLOCK_SIZE_LOG2) + tx] = tex2D<float>(TexSrc, tex_x, tex_y);

    // synchronize threads to make sure the block is copied
    // 等整块的系数写好。以 (72,208) 为起点的图块只有两个非零项，分别为 992 和 33。
    cg::sync(cta);

    // calculate the multiplication of DCTv8matrix * A and place it in the second
    // 第一遍把纵向频率合成为像素行。按行读 D，D 的下标每次加 1，Local1 的下标每次加 8。
    // block
    float curelem             = 0;
    int   DCTv8matrixIndex    = (ty << BLOCK_SIZE_LOG2) + 0;
    int   CurBlockLocal1Index = 0 * BLOCK_SIZE + tx;
#pragma unroll

    for (int i = 0; i < BLOCK_SIZE; i++) {
        curelem += DCTv8matrix[DCTv8matrixIndex] * CurBlockLocal1[CurBlockLocal1Index];
        DCTv8matrixIndex += 1;
        CurBlockLocal1Index += BLOCK_SIZE;
    }

    CurBlockLocal2[(ty << BLOCK_SIZE_LOG2) + tx] = curelem;

    // synchronize threads to make sure the first 2 matrices are multiplied and
    // 等各列全部写进 Local2，下面横向合成像素时要读取这些结果。
    // the result is stored in the second block
    cg::sync(cta);

    // calculate the multiplication of (DCTv8matrix * A) * DCTv8matrixT and place
    // it in the first block
    // 第二遍相当于右乘 Dᵀ，读 Local2 的一行和 D 的一行，两个下标都加 1。
    curelem                 = 0;
    int CurBlockLocal2Index = (ty << BLOCK_SIZE_LOG2) + 0;
    DCTv8matrixIndex        = (tx << BLOCK_SIZE_LOG2) + 0;
#pragma unroll

    for (int i = 0; i < BLOCK_SIZE; i++) {
        curelem += CurBlockLocal2[CurBlockLocal2Index] * DCTv8matrix[DCTv8matrixIndex];
        CurBlockLocal2Index += 1;
        DCTv8matrixIndex += 1;
    }

    CurBlockLocal1[(ty << BLOCK_SIZE_LOG2) + tx] = curelem;

    // synchronize threads to make sure the matrices are multiplied and the result
    // is stored back in the first block
    cg::sync(cta);

    // copy current coefficient to its place in the result array
    // 输出仍是减去 128 的灰度。线程 (0,7) 写整图 (72,215)，约 118.27845。
    // CPU 读回后加上 128，再取整、限幅，最终得到灰度 246。
    Dst[FMUL(((by << BLOCK_SIZE_LOG2) + ty), ImgWidth) + ((bx << BLOCK_SIZE_LOG2) + tx)] =
        CurBlockLocal1[(ty << BLOCK_SIZE_LOG2) + tx];
}

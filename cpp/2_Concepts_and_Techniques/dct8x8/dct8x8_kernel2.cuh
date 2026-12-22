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
* \file dct8x8_kernel2.cu
* \brief Contains 2nd kernel implementations of DCT and IDCT routines, used in
*        JPEG internal data processing. Optimized device code.
*
* This code implements traditional approach to forward and inverse Discrete
* Cosine Transform to blocks of image pixels (of 8x8 size), as in JPEG standard.
* The data processing is done using floating point representation.
* The routine that performs quantization of coefficients can be found in
* dct8x8_kernel_quantization.cu file.
*/

#pragma once

#include <cooperative_groups.h>

namespace cg = cooperative_groups;

#include "Common.h"

// Used in forward and inverse DCT
// CUDA 2 与 CPU Gold 2 采用同一种快速 8 点变换。对照第一版时关注两个变化。
// 一个线程一次算出 8 个结果，复用对称位置的和与差。同一个线程块能同时处理 8 个独立图块。
#define C_a 1.387039845322148f //!< a = (2^0.5) * cos(    pi / 16);
#define C_b 1.306562964876377f //!< b = (2^0.5) * cos(    pi /  8);
#define C_c 1.175875602419359f //!< c = (2^0.5) * cos(3 * pi / 16);
#define C_d 0.785694958387102f //!< d = (2^0.5) * cos(5 * pi / 16);
#define C_e 0.541196100146197f //!< e = (2^0.5) * cos(3 * pi /  8);
#define C_f 0.275899379282943f //!< f = (2^0.5) * cos(7 * pi / 16);

/**
 *  Normalization constant that is used in forward and inverse DCT
 */
#define C_norm 0.3535533905932737f // 1 / (8^0.5)

/**
 *  Width of data block (2nd kernel)
 */
// 下面的宽高描述一个 CUDA 线程块覆盖的图像区域。原始 8×8 图块的变换尺寸依然由 BLOCK_SIZE 指定。
// 横向 32/8=4 块，纵向 16/8=2 块。threads=(8,4,2)，总计 64 个线程，恰好两个 warp。
#define KER2_BLOCK_WIDTH 32

/**
 *  Height of data block (2nd kernel)
 */
#define KER2_BLOCK_HEIGHT 16

/**
 *  LOG2 of width of data block (2nd kernel)
 */
#define KER2_BW_LOG2 5

/**
 *  LOG2 of height of data block (2nd kernel)
 */
#define KER2_BH_LOG2 4

/**
 *  Stride of shared memory buffer (2nd kernel)
 */
// 每行存 32 个有效 float 再加 1 个填充位，整块 16×33×4=2112 字节。
// 例如同一 warp 中 8 个线程各读自己一行的首项，假定起始列为 8。
// 行跨度 32 时下标为 8、40、72、104、136、168、200、232，按 32 取余全为 8，读的是不同地址。
// 行跨度 33 时下标为 8、41、74、107、140、173、206、239，分布在 Bank 8～15。
// 同一 warp 的另三组分别访问 Bank 0～7、16～23、24～31，行变换时这次读取不再发生冲突。
#define KER2_SMEMBLOCK_STRIDE (KER2_BLOCK_WIDTH + 1)

/**
**************************************************************************
*  Performs in-place DCT of vector of 8 elements.
*
* \param Vect0          [IN/OUT] - Pointer to the first element of vector
* \param Step           [IN/OUT] - Value to add to ptr to access other elements
*
* \return None
*/
// Vect0 指向共享内存中的起点。Step 是相邻两项隔多少个 float。传 1 取一行，传 33 取一列。
// 一次调用由一个线程完成。先读齐原来的 8 项再写回，其他线程在这一阶段处理不相交的向量。
__device__ void CUDAsubroutineInplaceDCTvector(float *Vect0, int Step)
{
    float *Vect1 = Vect0 + Step;
    float *Vect2 = Vect1 + Step;
    float *Vect3 = Vect2 + Step;
    float *Vect4 = Vect3 + Step;
    float *Vect5 = Vect4 + Step;
    float *Vect6 = Vect5 + Step;
    float *Vect7 = Vect6 + Step;

    // 将输入按首尾对称位置分为 (0,7)、(1,6)、(2,5)、(3,4)。相加的结果供偶数频率复用。
    float X07P = (*Vect0) + (*Vect7);
    float X16P = (*Vect1) + (*Vect6);
    float X25P = (*Vect2) + (*Vect5);
    float X34P = (*Vect3) + (*Vect4);

    // 差值用于奇数频率。注意 X61M 是第 6 项减第 1 项，X43M 是第 4 项减第 3 项。
    float X07M = (*Vect0) - (*Vect7);
    float X61M = (*Vect6) - (*Vect1);
    float X25M = (*Vect2) - (*Vect5);
    float X43M = (*Vect4) - (*Vect3);

    float X07P34PP = X07P + X34P;
    float X07P34PM = X07P - X34P;
    float X16P25PP = X16P + X25P;
    float X16P25PM = X16P - X25P;

    // 输出 0 是 8 项之和乘 1/√8。对原例第 209 行第 72～79 列，减 128 后是
    // 126、124、126、125、127、127、127、127，和为 1009，得到第 0 项约 356.73535。
    (*Vect0) = C_norm * (X07P34PP + X16P25PP);
    (*Vect2) = C_norm * (C_b * X07P34PM + C_e * X16P25PM);
    (*Vect4) = C_norm * (X07P34PP - X16P25PP);
    (*Vect6) = C_norm * (C_e * X07P34PM - C_b * X16P25PM);

    // 四项奇数频率各复用四个差值。按源表达式计，8 个输出共写了 28 次乘法，直接做 8 次点积要 64 次。
    // 编译器可能合并乘加或化简常量，实际机器指令数要另行检查。
    (*Vect1) = C_norm * (C_a * X07M - C_c * X61M + C_d * X25M - C_f * X43M);
    (*Vect3) = C_norm * (C_c * X07M + C_f * X61M - C_a * X25M + C_d * X43M);
    (*Vect5) = C_norm * (C_d * X07M + C_a * X61M + C_f * X25M - C_c * X43M);
    (*Vect7) = C_norm * (C_f * X07M + C_d * X61M + C_c * X25M + C_a * X43M);
}

/**
**************************************************************************
*  Performs in-place IDCT of vector of 8 elements.
*
* \param Vect0          [IN/OUT] - Pointer to the first element of vector
* \param Step           [IN/OUT] - Value to add to ptr to access other elements
*
* \return None
*/
// 仍然用同一根指针和相同步长，输入换为系数。先从偶数和奇数频率分别求贡献，再成对恢复位置。
__device__ void CUDAsubroutineInplaceIDCTvector(float *Vect0, int Step)
{
    float *Vect1 = Vect0 + Step;
    float *Vect2 = Vect1 + Step;
    float *Vect3 = Vect2 + Step;
    float *Vect4 = Vect3 + Step;
    float *Vect5 = Vect4 + Step;
    float *Vect6 = Vect5 + Step;
    float *Vect7 = Vect6 + Step;

    float Y04P   = (*Vect0) + (*Vect4);
    float Y2b6eP = C_b * (*Vect2) + C_e * (*Vect6);

    float Y04P2b6ePP   = Y04P + Y2b6eP;
    float Y04P2b6ePM   = Y04P - Y2b6eP;
    float Y7f1aP3c5dPP = C_f * (*Vect7) + C_a * (*Vect1) + C_c * (*Vect3) + C_d * (*Vect5);
    float Y7a1fM3d5cMP = C_a * (*Vect7) - C_f * (*Vect1) + C_d * (*Vect3) - C_c * (*Vect5);

    float Y04M   = (*Vect0) - (*Vect4);
    float Y2e6bM = C_e * (*Vect2) - C_b * (*Vect6);

    float Y04M2e6bMP   = Y04M + Y2e6bM;
    float Y04M2e6bMM   = Y04M - Y2e6bM;
    float Y1c7dM3f5aPM = C_c * (*Vect1) - C_d * (*Vect7) - C_f * (*Vect3) - C_a * (*Vect5);
    float Y1d7cP3a5fMM = C_d * (*Vect1) + C_c * (*Vect7) - C_a * (*Vect3) + C_f * (*Vect5);

    // 0 与 7 共享 Y04P2b6ePP，最后一个取和、一个取差。原来的 8 个频率值已经全部用过，可以覆盖。
    (*Vect0) = C_norm * (Y04P2b6ePP + Y7f1aP3c5dPP);
    (*Vect7) = C_norm * (Y04P2b6ePP - Y7f1aP3c5dPP);
    (*Vect4) = C_norm * (Y04P2b6ePM + Y7a1fM3d5cMP);
    (*Vect3) = C_norm * (Y04P2b6ePM - Y7a1fM3d5cMP);

    (*Vect1) = C_norm * (Y04M2e6bMP + Y1c7dM3f5aPM);
    (*Vect5) = C_norm * (Y04M2e6bMM - Y1d7cP3a5fMM);
    (*Vect2) = C_norm * (Y04M2e6bMM + Y1d7cP3a5fMM);
    (*Vect6) = C_norm * (Y04M2e6bMP - Y1c7dM3f5aPM);
}

/**
**************************************************************************
*  Performs 8x8 block-wise Forward Discrete Cosine Transform of the given
*  image plane and outputs result to the array of coefficients. 2nd
*implementation.
*  This kernel is designed to process image by blocks of blocks8x8 that
*  utilizes maximum warps capacity, assuming that it is enough of 8 threads
*  per block8x8.
*
* \param SrcDst                     [OUT] - Coefficients plane
* \param ImgStride                  [IN] - Stride of SrcDst
*
* \return None
*/

// 对照 dct8x8.html 第二讲的蓝色列。取 blockIdx=(2,13)，该块覆盖列 64～95、行 208～223。
// 要找的 8×8 图块从 (72,208) 开始。threadIdx.y=1 选横向第 1 块，z=0 选上半区，x=0～7。
__global__ void CUDAkernel2DCT(float *dst, float *src, int ImgStride)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();

    __shared__ float block[KER2_BLOCK_HEIGHT * KER2_SMEMBLOCK_STRIDE];

    // 一个线程块有两个 warp。固定 z 时，编号 y×8+x 恰好从 0 连续到 31，分别对应区域内的 32 列。
    // OffsThreadInRow 是行内的列偏移，OffsThreadInCol 选择起始行 0 或 8。注意变量名和下标的对应关系。
    int OffsThreadInRow = threadIdx.y * BLOCK_SIZE + threadIdx.x;
    int OffsThreadInCol = threadIdx.z * BLOCK_SIZE;
    // 线程 (0,1,0) 的两个偏移为 8、0，起点在 (72,208)。线程 (1,1,0) 的起点在右边一列 (73,208)。
    // src 和 dst 都向前移动到本线程的起点，指针值是各线程私有的。ImgStride 是整图的元素跨度。
    src += FMUL(blockIdx.y * KER2_BLOCK_HEIGHT + OffsThreadInCol, ImgStride) + blockIdx.x * KER2_BLOCK_WIDTH
         + OffsThreadInRow;
    dst += FMUL(blockIdx.y * KER2_BLOCK_HEIGHT + OffsThreadInCol, ImgStride) + blockIdx.x * KER2_BLOCK_WIDTH
         + OffsThreadInRow;
    // 共享内存按区域内坐标定位，不加 blockIdx 的整图偏移。两个线程的 bl_ptr 分别指向 block[8]、block[9]。
    float *bl_ptr = block + OffsThreadInCol * KER2_SMEMBLOCK_STRIDE + OffsThreadInRow;

    // 先按列搬运。线程 (0,1,0) 读 (72,208)～(72,215)，写入共享下标 8、41、74、107、140、173、206、239。
    // 一个线程前后两轮读显存相隔 ImgStride。固定某轮看同一个 warp，32 个线程读的是一行中连续的 32 项。
#pragma unroll

    for (unsigned int i = 0; i < BLOCK_SIZE; i++)
        bl_ptr[i * KER2_SMEMBLOCK_STRIDE] = src[i * ImgStride];

    // 第一次同步等整块输入装好。搬入时每个线程写一列，下面按行读取时就要使用其他线程搬入的元素。
    cg::sync(cta);
    // process rows
    // 把指针表达式化简，起始行 = z×8+x，起始列 = y×8，步长 1。
    // 线程 (1,1,0) 取共享下标 41～48，完成行变换，第一项约 356.73535 写回 block[41]。
    // 这格的原始像素 126 是线程 (0,1,0) 搬来的。此时横向已变成频率，纵向仍是行号。
    CUDAsubroutineInplaceDCTvector(
        block + (OffsThreadInCol + threadIdx.x) * KER2_SMEMBLOCK_STRIDE + OffsThreadInRow - threadIdx.x, 1);

    // 第二次同步等所有行写完。若提前按列读取，就可能混入尚未变换的像素。
    cg::sync(cta);
    // process columns
    // 回到自己的 bl_ptr，步长 33。线程 (0,1,0) 沿共享列 8 读到的 8 项约为
    // 357.7960、356.7354、352.1392、352.1392、346.1288、346.1288、336.2293、329.1582。
    // 这 8 个数来自 8 个不同线程。一次调用算出 F[0][0]～F[7][0]，其中 F[1][0]≈24.824749。
    CUDAsubroutineInplaceDCTvector(bl_ptr, KER2_SMEMBLOCK_STRIDE);

    // 源码在回写前再次同步。这里每个线程刚算完一列，又从同一列搬出 8 项。
    cg::sync(cta);
    // 同一个 warp 按轮写回连续 32 项。例子中 i=1 时，线程 (0,1,0) 写回原始 dst[209×512+72]。
    // 本内核先行后列，CUDA 1 先列后行，理论结果相同。浮点累加顺序不同，最低几位可能不同。
    for (unsigned int i = 0; i < BLOCK_SIZE; i++)
        dst[i * ImgStride] = bl_ptr[i * KER2_SMEMBLOCK_STRIDE];
}

/**
**************************************************************************
*  Performs 8x8 block-wise Inverse Discrete Cosine Transform of the given
*  coefficients plane and outputs result to the image. 2nd implementation.
*  This kernel is designed to process image by blocks of blocks8x8 that
*  utilizes maximum warps capacity, assuming that it is enough of 8 threads
*  per block8x8.
*
* \param SrcDst                     [OUT] - Coefficients plane
* \param ImgStride                  [IN] - Stride of SrcDst
*
* \return None
*/

// WrapperCUDA2 传入 (src,dst,DeviceStride)，因此这里形参 src 指向调用者量化后的 dst。
// 输出写到第一个参数，调用者可复用原输入存储，无需像纹理版那样先做一次数组复制。
__global__ void CUDAkernel2IDCT(float *dst, float *src, int ImgStride)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();

    __shared__ float block[KER2_BLOCK_HEIGHT * KER2_SMEMBLOCK_STRIDE];

    int OffsThreadInRow = threadIdx.y * BLOCK_SIZE + threadIdx.x;
    int OffsThreadInCol = threadIdx.z * BLOCK_SIZE;
    src += FMUL(blockIdx.y * KER2_BLOCK_HEIGHT + OffsThreadInCol, ImgStride) + blockIdx.x * KER2_BLOCK_WIDTH
         + OffsThreadInRow;
    dst += FMUL(blockIdx.y * KER2_BLOCK_HEIGHT + OffsThreadInCol, ImgStride) + blockIdx.x * KER2_BLOCK_WIDTH
         + OffsThreadInRow;
    float *bl_ptr = block + OffsThreadInCol * KER2_SMEMBLOCK_STRIDE + OffsThreadInRow;

#pragma unroll

    // 每个线程从系数图搬一列到共享内存，仍用 33 的行跨度。每次拷贝同一 warp 访问一行相邻的系数。
    for (unsigned int i = 0; i < BLOCK_SIZE; i++)
        bl_ptr[i * KER2_SMEMBLOCK_STRIDE] = src[i * ImgStride];

    // 等系数装好，再按行做逆变换。行处理结束必须等其他线程写完，才能按列合成输出。
    cg::sync(cta);
    // process rows
    CUDAsubroutineInplaceIDCTvector(
        block + (OffsThreadInCol + threadIdx.x) * KER2_SMEMBLOCK_STRIDE + OffsThreadInRow - threadIdx.x, 1);

    cg::sync(cta);
    // process columns
    // 仍然由一个线程负责一列的 8 个值。例子中末行得到约 118.27845，CPU 恢复为灰度 246。
    CUDAsubroutineInplaceIDCTvector(bl_ptr, KER2_SMEMBLOCK_STRIDE);

    cg::sync(cta);

    // 将 8 项从共享内存搬回线性显存。这里只处理完整的 32×16 区域，启动网格由包装函数计算。
    for (unsigned int i = 0; i < BLOCK_SIZE; i++)
        dst[i * ImgStride] = bl_ptr[i * KER2_SMEMBLOCK_STRIDE];
}

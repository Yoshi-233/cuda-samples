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
* \file dct8x8_kernel_short.cu
* \brief Contains kernel implementations of DCT and IDCT routines for 16-bit
*        integers, used in JPEG internal data processing. Optimized device code.
*
* This code implements traditional approach to forward and inverse Discrete
* Cosine Transform to blocks of image pixels (of 8x8 size), as in JPEG standard.
* The data processing is performed using short data type.
* The routine that performs quantization of coefficients can be found in
* dct8x8_kernel_quantization.cu file.
*/

#pragma once

#include <cooperative_groups.h>

namespace cg = cooperative_groups;
#include "Common.h"

// 第三讲对照 dct8x8.html 中的第 72 列、第 73 列。这里用有符号 short 存数据，用整数表示缩放后的
// 小数系数，主要用 int 计算中间结果。它和 half 都占 16 位，编码方式和运算方式不同。
/**
 *  Width of data block (short kernel)
 */
// 一个线程块负责 32×32 像素，即 4×4 个独立的 8×8 变换。线程布局为 (8,4,4)，共 128 个线程。
// 固定 threadIdx.z 的 32 个线程组成一个 warp。下文 t 表示该 warp 内的编号 y×8+x。
#define KERS_BLOCK_WIDTH 32

/**
 *  Height of data block (short kernel)
 */
#define KERS_BLOCK_HEIGHT 32

/**
 *  LOG2 of width of data block (short kernel)
 */
#define KERS_BW_LOG2 5

/**
 *  LOG2 of height of data block (short kernel)
 */
#define KERS_BH_LOG2 5

/**
 *  Stride of shared memory buffer (short kernel)
 */
// 每行 32 个有效 short 后面多留两个 short，相当于额外填充一个 32 位字。
// 每行 34×2=68 字节，按 32 位读写相邻行的起点相隔 17 个字，数组总计 32×34×2=2176 字节。
// 行变换时一个 warp 的 32 个线程分别选不同的行。固定读行内的同一对元素，Bank 编号每次加 17，
// 对 32 取余能遍历 32 个 Bank。若每行只有 16 个字，同样的读取就只会落在两个 Bank 上。
#define KERS_SMEMBLOCK_STRIDE (KERS_BLOCK_WIDTH + 2)

/**
 *  Half of data block width (short kernel)
 */
// 成对搬运时 16 个线程就能搬完一行的 32 个 short。做变换时整个 warp 的 32 个线程都参加。
#define KERS_BLOCK_WIDTH_HALF (KERS_BLOCK_WIDTH / 2)

// 这些整数常量已包含缩放因子，读数时要与后面的移位一起看。0x5A82=23170。
// 例如求第 0 项时，乘以 23170 再除以 65536，等效系数约 0.353546，接近浮点版的 1/√8。
#define SIN_1_4 0x5A82
#define COS_1_4 0x5A82
#define SIN_1_8 0x30FC
#define COS_1_8 0x7642

#define OSIN_1_16 0x063E
#define OSIN_3_16 0x11C7
#define OSIN_5_16 0x1A9B
#define OSIN_7_16 0x1F63

#define OCOS_1_16 0x1F63
#define OCOS_3_16 0x1A9B
#define OCOS_5_16 0x11C7
#define OCOS_7_16 0x063E

/**
 *  Package of 2 shorts into 1 int - designed to perform i/o by integers to avoid
 * bank conflicts
 */
// hInt 和两个 short 字段共用起始存储。读一个 32 位字后用 hShort1、hShort2 拿到两个有符号值。
// 这里利用的是同一批位的两种访问方式。拆开后各自参与运算，不能把整个字当作单个像素去计算。
// hInt 每次访问 4 字节。整个 union 的大小还受成员对齐要求影响，不能据此假定 sizeof(PackedShorts) 为 4。
union PackedShorts
{
    struct __align__(8)
    {
        short hShort1;
        short hShort2;
    };
    unsigned int hInt;
};

/**
 *  Converts fixed point value to short value
 */
// 右移 16 位前加半个单位 32768，相当于先补偿舍入再去掉缩放。对有符号数，这里使用算术右移。
// 例如 (22521240+32768)>>16 得 344。负半整数时这条路径向正方向取舍，和 roundf 的规则有区别。
__device__ inline short unfixh(int x) { return (short)((x + 0x8000) >> 16); }

/**
 *  Converts fixed point value to short value
 */
// 这条中间计算路径的比例不同，先加 4096 再右移 13 位。后续还要与左移 2 位的差值相加减。
__device__ inline int unfixo(int x) { return (x + 0x1000) >> 13; }

/**
**************************************************************************
*  Performs in-place DCT of vector of 8 elements (used to access columns in
*shared memory).
*
* \param SrcDst         [IN/OUT] - Pointer to the first element of vector
* \param Stride         [IN] - Value to add to ptr to access other elements
*
* \return None
*/
// 第一种重载沿列取 8 个 short，调用者传入 Stride=34。当前线程只读写自己负责的那一列、那 8 行。
__device__ void CUDAshortInplaceDCT(short *SrcDst, int Stride)
{
    int in0, in1, in2, in3, in4, in5, in6, in7;
    int tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7;
    int tmp10, tmp11, tmp12, tmp13;
    int tmp14, tmp15, tmp16, tmp17;
    int tmp25, tmp26;

    // 一次跨两行是为了按频率 0、2、4、6 和 1、3、5、7 分两组输出，真实行跨度仍然是 34。
    int DoubleStride = Stride << 1;

    // 以图块起点 (72,208) 的第 0 列为例，共享下标为 552、586、620、654、688、722、756、790。
    // 读出的 8 项分别为 126、126、122、122、123、122、117、114。先把所有输入读到局部变量，再原地覆盖。
    short *DstPtr = SrcDst;
    in0           = *DstPtr;
    DstPtr += Stride;
    in1 = *DstPtr;
    DstPtr += Stride;
    in2 = *DstPtr;
    DstPtr += Stride;
    in3 = *DstPtr;
    DstPtr += Stride;
    in4 = *DstPtr;
    DstPtr += Stride;
    in5 = *DstPtr;
    DstPtr += Stride;
    in6 = *DstPtr;
    DstPtr += Stride;
    in7 = *DstPtr;

    // 先利用对称性，四对输入分别求和与差。tmp0～3 的和是整列的和，tmp4～7 保存明暗变化信息。
    tmp0 = in7 + in0;
    tmp1 = in6 + in1;
    tmp2 = in5 + in2;
    tmp3 = in4 + in3;
    tmp4 = in3 - in4;
    tmp5 = in2 - in5;
    tmp6 = in1 - in6;
    tmp7 = in0 - in7;

    tmp10 = tmp3 + tmp0;
    tmp11 = tmp2 + tmp1;
    tmp12 = tmp1 - tmp2;
    tmp13 = tmp0 - tmp3;

    // 两个乘积先经 unfixo 去掉部分缩放，下面给 tmp4 和 tmp7 左移两位，与它们放在相同尺度上组合。
    tmp16 = unfixo(FMUL(tmp6 + tmp5, SIN_1_4));
    tmp15 = unfixo(FMUL(tmp6 - tmp5, COS_1_4));

    tmp4 <<= 2;
    tmp7 <<= 2;

    tmp14 = tmp4 + tmp15;
    tmp25 = tmp4 - tmp15;
    tmp26 = tmp7 - tmp16;
    tmp17 = tmp7 + tmp16;

    DstPtr  = SrcDst;
    // 本例 tmp10+tmp11=972。972×23170=22521240，unfixh 后得 344，写回 block[552]。
    // 浮点 CUDA 1 同一中间值约为 343.6539。定点版在第一遍变换后已经舍入，第二遍处理的输入也会不同。
    *DstPtr = unfixh(FMUL(tmp10 + tmp11, SIN_1_4));
    DstPtr += DoubleStride;
    *DstPtr = unfixh(FMUL(tmp13, COS_1_8) + FMUL(tmp12, SIN_1_8));
    DstPtr += DoubleStride;
    *DstPtr = unfixh(FMUL(tmp10 - tmp11, COS_1_4));
    DstPtr += DoubleStride;
    *DstPtr = unfixh(FMUL(tmp13, SIN_1_8) - FMUL(tmp12, COS_1_8));

    // 从第二个位置开始填奇数频率。第一项结果 9 写回 block[586]，它稍后由另一个 warp 的行变换读取。
    DstPtr  = SrcDst + Stride;
    *DstPtr = unfixh(FMUL(tmp17, OCOS_1_16) + FMUL(tmp14, OSIN_1_16));
    DstPtr += DoubleStride;
    *DstPtr = unfixh(FMUL(tmp26, OCOS_3_16) - FMUL(tmp25, OSIN_3_16));
    DstPtr += DoubleStride;
    *DstPtr = unfixh(FMUL(tmp26, OCOS_5_16) + FMUL(tmp25, OSIN_5_16));
    DstPtr += DoubleStride;
    *DstPtr = unfixh(FMUL(tmp17, OCOS_7_16) - FMUL(tmp14, OSIN_7_16));
}

/**
**************************************************************************
*  Performs in-place DCT of vector of 8 elements (used to access rows in shared
*memory).
*
* \param V8         [IN/OUT] - Pointer to the first two elements of vector
*
* \return None
*/
// 第二种重载沿行处理，连续 8 个 short 存在 4 个 unsigned int 中。每个线程负责一个 8 点向量。
__device__ void CUDAshortInplaceDCT(unsigned int *V8)
{
    int          in0, in1, in2, in3, in4, in5, in6, in7;
    int          tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7;
    int          tmp10, tmp11, tmp12, tmp13;
    int          tmp14, tmp15, tmp16, tmp17;
    int          tmp25, tmp26;
    PackedShorts sh0, sh1, sh2, sh3;

    // 以共享下标 586 为起点，V8[0] 含 586、587，后面三项依次包含 588～593。
    // 4 个字拆出 9、6、11、11、12、9、8、3，这些是 8 个列线程刚才算好的中间值。
    sh0.hInt = V8[0];
    sh1.hInt = V8[1];
    sh2.hInt = V8[2];
    sh3.hInt = V8[3];
    in0      = sh0.hShort1;
    in1      = sh0.hShort2;
    in2      = sh1.hShort1;
    in3      = sh1.hShort2;
    in4      = sh2.hShort1;
    in5      = sh2.hShort2;
    in6      = sh3.hShort1;
    in7      = sh3.hShort2;

    // 从这里开始与列重载复用相同的变换思路。改变的是取数和写回的组织方式。
    tmp0 = in7 + in0;
    tmp1 = in6 + in1;
    tmp2 = in5 + in2;
    tmp3 = in4 + in3;
    tmp4 = in3 - in4;
    tmp5 = in2 - in5;
    tmp6 = in1 - in6;
    tmp7 = in0 - in7;

    tmp10 = tmp3 + tmp0;
    tmp11 = tmp2 + tmp1;
    tmp12 = tmp1 - tmp2;
    tmp13 = tmp0 - tmp3;

    // 8 项之和为 69。乘以 23170 后调用 unfixh 得 24。当前处理的是纵向频率 1 的一行，
    // 所以这里的第 0 个输出是 F[1][0]，对应整图第 209 行、第 72 列。
    sh0.hShort1 = unfixh(FMUL(tmp10 + tmp11, SIN_1_4));
    sh2.hShort1 = unfixh(FMUL(tmp10 - tmp11, COS_1_4));

    sh1.hShort1 = unfixh(FMUL(tmp13, COS_1_8) + FMUL(tmp12, SIN_1_8));
    sh3.hShort1 = unfixh(FMUL(tmp13, SIN_1_8) - FMUL(tmp12, COS_1_8));

    tmp16 = unfixo(FMUL(tmp6 + tmp5, SIN_1_4));
    tmp15 = unfixo(FMUL(tmp6 - tmp5, COS_1_4));

    tmp4 <<= 2;
    tmp7 <<= 2;

    tmp14 = tmp4 + tmp15;
    tmp25 = tmp4 - tmp15;
    tmp26 = tmp7 - tmp16;
    tmp17 = tmp7 + tmp16;

    // 奇数项填在每一对的第二个 short 中。示例的 F[1][1]=3，与 F[1][0]=24 共用第一个 32 位字。
    sh0.hShort2 = unfixh(FMUL(tmp17, OCOS_1_16) + FMUL(tmp14, OSIN_1_16));
    sh3.hShort2 = unfixh(FMUL(tmp17, OCOS_7_16) - FMUL(tmp14, OSIN_7_16));
    sh2.hShort2 = unfixh(FMUL(tmp26, OCOS_5_16) + FMUL(tmp25, OSIN_5_16));
    sh1.hShort2 = unfixh(FMUL(tmp26, OCOS_3_16) - FMUL(tmp25, OSIN_3_16));

    // 成对写回原先的共享内存位置。此时才得到二维变换系数，量化要等整个正变换核函数结束。
    V8[0] = sh0.hInt;
    V8[1] = sh1.hInt;
    V8[2] = sh2.hInt;
    V8[3] = sh3.hInt;
}

/**
**************************************************************************
*  Performs in-place IDCT of vector of 8 elements (used to access columns in
*shared memory).
*
* \param SrcDst         [IN/OUT] - Pointer to the first element of vector
* \param Stride         [IN] - Value to add to ptr to access other elements
*
* \return None
*/
// 逆变换的列重载。对已经乘回量化步长的系数做变换，先从纵向频率合成各行。
__device__ void CUDAshortInplaceIDCT(short *SrcDst, int Stride)
{
    int in0, in1, in2, in3, in4, in5, in6, in7;
    int tmp10, tmp11, tmp12, tmp13;
    int tmp20, tmp21, tmp22, tmp23;
    int tmp30, tmp31;
    int tmp40, tmp41, tmp42, tmp43;
    int tmp50, tmp51, tmp52, tmp53;

    short *DstPtr = SrcDst;
    in0           = *DstPtr;
    DstPtr += Stride;
    in1 = *DstPtr;
    DstPtr += Stride;
    in2 = *DstPtr;
    DstPtr += Stride;
    in3 = *DstPtr;
    DstPtr += Stride;
    in4 = *DstPtr;
    DstPtr += Stride;
    in5 = *DstPtr;
    DstPtr += Stride;
    in6 = *DstPtr;
    DstPtr += Stride;
    in7 = *DstPtr;

    // 先组合偶数频率项。例子中第 0 列系数为 992、33、0、0、0、0、0、0。
    tmp10 = FMUL(in0 + in4, COS_1_4);
    tmp11 = FMUL(in0 - in4, COS_1_4);
    tmp12 = FMUL(in2, SIN_1_8) - FMUL(in6, COS_1_8);
    tmp13 = FMUL(in6, SIN_1_8) + FMUL(in2, COS_1_8);

    tmp20 = tmp10 + tmp13;
    tmp21 = tmp11 + tmp12;
    tmp22 = tmp11 - tmp12;
    tmp23 = tmp10 - tmp13;

    // 再处理奇数频率项，和上面的偶数部分在后面按位置做和与差。
    tmp30 = unfixo(FMUL(in3 + in5, COS_1_4));
    tmp31 = unfixo(FMUL(in3 - in5, COS_1_4));

    in1 <<= 2;
    in7 <<= 2;

    tmp40 = in1 + tmp30;
    tmp41 = in7 + tmp31;
    tmp42 = in1 - tmp30;
    tmp43 = in7 - tmp31;

    tmp50 = FMUL(tmp40, OCOS_1_16) + FMUL(tmp41, OSIN_1_16);
    tmp51 = FMUL(tmp40, OSIN_1_16) - FMUL(tmp41, OCOS_1_16);
    tmp52 = FMUL(tmp42, OCOS_5_16) + FMUL(tmp43, OSIN_5_16);
    tmp53 = FMUL(tmp42, OSIN_5_16) - FMUL(tmp43, OCOS_5_16);

    // 按原行跨度依次存回 8 项。图块第 0 列变为 367、364、360、354、347、342、337、335。
    // 这些值还要做横向逆变换，此时不能直接加 128 生成图像。
    DstPtr  = SrcDst;
    *DstPtr = unfixh(tmp20 + tmp50);
    DstPtr += Stride;
    *DstPtr = unfixh(tmp21 + tmp53);
    DstPtr += Stride;
    *DstPtr = unfixh(tmp22 + tmp52);
    DstPtr += Stride;
    *DstPtr = unfixh(tmp23 + tmp51);
    DstPtr += Stride;
    *DstPtr = unfixh(tmp23 - tmp51);
    DstPtr += Stride;
    *DstPtr = unfixh(tmp22 - tmp52);
    DstPtr += Stride;
    *DstPtr = unfixh(tmp21 - tmp53);
    DstPtr += Stride;
    *DstPtr = unfixh(tmp20 - tmp50);
}

/**
**************************************************************************
*  Performs in-place IDCT of vector of 8 elements (used to access rows in shared
*memory).
*
* \param V8         [IN/OUT] - Pointer to the first two elements of vector
*
* \return None
*/
// 逆变换的行重载。与正向的行函数一致，4 次 32 位读取提供 8 个有符号的输入。
__device__ void CUDAshortInplaceIDCT(unsigned int *V8)
{
    int          in0, in1, in2, in3, in4, in5, in6, in7;
    int          tmp10, tmp11, tmp12, tmp13;
    int          tmp20, tmp21, tmp22, tmp23;
    int          tmp30, tmp31;
    int          tmp40, tmp41, tmp42, tmp43;
    int          tmp50, tmp51, tmp52, tmp53;
    PackedShorts sh0, sh1, sh2, sh3;

    sh0.hInt = V8[0];
    sh1.hInt = V8[1];
    sh2.hInt = V8[2];
    sh3.hInt = V8[3];
    in0      = sh0.hShort1;
    in1      = sh0.hShort2;
    in2      = sh1.hShort1;
    in3      = sh1.hShort2;
    in4      = sh2.hShort1;
    in5      = sh2.hShort2;
    in6      = sh3.hShort1;
    in7      = sh3.hShort2;

    tmp10 = FMUL(in0 + in4, COS_1_4);
    tmp11 = FMUL(in0 - in4, COS_1_4);
    tmp12 = FMUL(in2, SIN_1_8) - FMUL(in6, COS_1_8);
    tmp13 = FMUL(in6, SIN_1_8) + FMUL(in2, COS_1_8);

    tmp20 = tmp10 + tmp13;
    tmp21 = tmp11 + tmp12;
    tmp22 = tmp11 - tmp12;
    tmp23 = tmp10 - tmp13;

    tmp30 = unfixo(FMUL(in3 + in5, COS_1_4));
    tmp31 = unfixo(FMUL(in3 - in5, COS_1_4));

    in1 <<= 2;
    in7 <<= 2;

    tmp40 = in1 + tmp30;
    tmp41 = in7 + tmp31;
    tmp42 = in1 - tmp30;
    tmp43 = in7 - tmp31;

    tmp50 = FMUL(tmp40, OCOS_1_16) + FMUL(tmp41, OSIN_1_16);
    tmp51 = FMUL(tmp40, OSIN_1_16) - FMUL(tmp41, OCOS_1_16);
    tmp52 = FMUL(tmp42, OCOS_5_16) + FMUL(tmp43, OSIN_5_16);
    tmp53 = FMUL(tmp42, OSIN_5_16) - FMUL(tmp43, OCOS_5_16);

    // 本例图块第 7 行输入为 335 和 7 个 0，行逆变换得到 8 个相同的 118。
    // 该行没有剩余的横向变化，主机加回 128 后整行灰度都为 246。
    sh0.hShort1 = unfixh(tmp20 + tmp50);
    sh0.hShort2 = unfixh(tmp21 + tmp53);
    sh1.hShort1 = unfixh(tmp22 + tmp52);
    sh1.hShort2 = unfixh(tmp23 + tmp51);
    sh2.hShort1 = unfixh(tmp23 - tmp51);
    sh2.hShort2 = unfixh(tmp22 - tmp52);
    sh3.hShort1 = unfixh(tmp21 - tmp53);
    sh3.hShort2 = unfixh(tmp20 - tmp50);

    V8[0] = sh0.hInt;
    V8[1] = sh1.hInt;
    V8[2] = sh2.hInt;
    V8[3] = sh3.hInt;
}

/**
**************************************************************************
*  Performs 8x8 block-wise Forward Discrete Cosine Transform of the given
*  image plane and outputs result to the array of coefficients. Short
*implementation.
*  This kernel is designed to process image by blocks of blocks8x8 that
*  utilize maximum warps capacity, assuming that it is enough of 8 threads
*  per block8x8.
*
* \param SrcDst                     [OUT] - Coefficients plane
* \param ImgStride                  [IN] - Stride of SrcDst
*
* \return None
*/

// 下面两个宏只做整数地址计算。IMAD(a,b,c) 等于 a×b+c，先看清乘的是整图跨度还是共享跨度。
#define IMAD(a, b, c) (((a) * (b)) + (c))
#define IMUL(a, b)    ((a) * (b))

// WrapperCUDAshort 启动 grid=(16,16)，threads=(8,4,4)。追踪整图坐标 (72,209)，
// 它属于块 (2,6)，块起点为 (64,192)，在块内位于第 17 行、第 8 列。下面三个阶段会换人处理它。
__global__ void CUDAkernelShortDCT(short *SrcDst, int ImgStride)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    __shared__ short block[KERS_BLOCK_HEIGHT * KERS_SMEMBLOCK_STRIDE];
    // OffsThreadInRow 就是 t，范围 0～31。OffsThreadInCol 为 z×8，取 0、8、16、24。
    // 搬运和列变换时 z 选纵向的 8 行，行变换时 z 选横向的 8 列。同样的数字在不同阶段承担不同角色。
    int              OffsThreadInRow = FMUL(threadIdx.y, BLOCK_SIZE) + threadIdx.x;
    int              OffsThreadInCol = FMUL(threadIdx.z, BLOCK_SIZE);
    // 只看 t 的低 5 位，等价于 (t%16)×2+t/16，其中除法取整数。0～15 映射到偶数列，
    // 16～31 映射到奇数列。t=4 和 t=20 分别处理第 8、9 列，所有 32 列各有一人负责。
    int              OffsThrRowPermuted =
        (OffsThreadInRow & 0xFFFFFFE0) | ((OffsThreadInRow << 1) | (OffsThreadInRow >> 4) & 0x1) & 0x1F;

    // 搬入时一人负责相邻两列，所以列偏移用 2×t。线程 (4,0,2) 的 t=4、z=2，
    // 全图起点为 (64+8,192+16)=(72,208)，相应共享起点是 block[16×34+8]=block[552]。
    SrcDst += IMAD(IMAD(blockIdx.y, KERS_BLOCK_HEIGHT, OffsThreadInCol),
                   ImgStride,
                   IMAD(blockIdx.x, KERS_BLOCK_WIDTH, OffsThreadInRow * 2));
    short *bl_ptr = block + IMAD(OffsThreadInCol, KERS_SMEMBLOCK_STRIDE, OffsThreadInRow * 2);

    // load data to shared memory (only first half of threads in each row performs
    // data moving (each thread moves 2 shorts)
    // 每个 warp 只让 t<16 的线程搬数据。16 个线程各读一个 32 位字，合起来一行正好 32 个 short。
    if (OffsThreadInRow < KERS_BLOCK_WIDTH_HALF) {
#pragma unroll

        // 指针从 short* 转成 int*，换行要以 32 位字为单位，整图步长从 512 变为 256，共享步长从 34 变为 17。
        // 线程 (4,0,2) 在 i=1 时把 (72,209)、(73,209) 的 126、124 放到 block[586]、block[587]。
        for (int i = 0; i < BLOCK_SIZE; i++)
            ((int *)bl_ptr)[i * (KERS_SMEMBLOCK_STRIDE / 2)] = ((int *)SrcDst)[i * (ImgStride / 2)];
    }

    // 第一次同步在 if 外面，128 个线程都要到达。未参与搬运的后半个 warp 即将使用前半组搬来的奇数列。
    cg::sync(cta);
    // 先沿列。线程 (4,0,2) 按步长 34 处理第 8 列，block[586] 变为 9。线程 (4,2,2) 的 t=20，
    // 负责刚才同一对数据里的奇数列 9，block[587] 变为 6。
    CUDAshortInplaceDCT(block + OffsThreadInCol * KERS_SMEMBLOCK_STRIDE + OffsThrRowPermuted, KERS_SMEMBLOCK_STRIDE);
    // 第二次同步等全部列结果就绪。接下来一行要读 8 个列线程的输出，负责行计算的还可能是另一个 warp。
    cg::sync(cta);
    // 再沿行。这次 t 用作行号，z×8 用作起始列。线程 (1,2,1) 的 t=17、z=1，起点为 17×34+8=586。
    // 它读 586～593，按 4 对数据处理，得到 F[1][0]=24 和 F[1][1]=3 等 8 项。
    CUDAshortInplaceDCT((unsigned int *)(block + OffsThreadInRow * KERS_SMEMBLOCK_STRIDE + OffsThreadInCol));
    // 第三次同步保护跨 warp 写回。上一步的行结果由 warp 1 的 t=17 生成，下面由 warp 2 的 t=4 搬走。
    // 如果后者提前读，可能拿到列变换后的 9 和 6。这里需要的是行变换后的 24 和 3。
    cg::sync(cta);

    // store data to global memory (only first half of threads in each row
    // performs data moving (each thread moves 2 shorts)
    // 仍由各 warp 前 16 个线程成对搬运。示例中写回整图下标 209×512+72=107080 和 107081。
    // 原输入已在第一次同步前装进共享内存，其他块处理的区域不重叠，因此这里可以覆盖 SrcDst。
    if (OffsThreadInRow < KERS_BLOCK_WIDTH_HALF) {
#pragma unroll

        for (int i = 0; i < BLOCK_SIZE; i++)
            ((int *)SrcDst)[i * (ImgStride / 2)] = ((int *)bl_ptr)[i * (KERS_SMEMBLOCK_STRIDE / 2)];
    }
}

/**
**************************************************************************
*  Performs 8x8 block-wise Inverse Discrete Cosine Transform of the given
*  image plane and outputs result to the array of coefficients. Short
*implementation.
*  This kernel is designed to process image by blocks of blocks8x8 that
*  utilize maximum warps capacity, assuming that it is enough of 8 threads
*  per block8x8.
*
* \param SrcDst                     [OUT] - Coefficients plane
* \param ImgStride                  [IN] - Stride of SrcDst
*
* \return None
*/

// 正变换之后先在 dct8x8_kernel_quantization.cuh 中量化。此内核重新装入 SrcDst 里的系数，
// 新启动的共享数组与上次相互独立。量化和逆变换在同一个默认流中依次执行。
__global__ void CUDAkernelShortIDCT(short *SrcDst, int ImgStride)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    __shared__ short block[KERS_BLOCK_HEIGHT * KERS_SMEMBLOCK_STRIDE];

    int OffsThreadInRow = IMAD(threadIdx.y, BLOCK_SIZE, threadIdx.x);
    int OffsThreadInCol = IMUL(threadIdx.z, BLOCK_SIZE);
    int OffsThrRowPermuted =
        (OffsThreadInRow & 0xFFFFFFE0) | ((OffsThreadInRow << 1) | (OffsThreadInRow >> 4) & 0x1) & 0x1F;

    SrcDst += IMAD(IMAD(blockIdx.y, KERS_BLOCK_HEIGHT, OffsThreadInCol),
                   ImgStride,
                   IMAD(blockIdx.x, KERS_BLOCK_WIDTH, OffsThreadInRow * 2));
    short *bl_ptr = block + IMAD(OffsThreadInCol, KERS_SMEMBLOCK_STRIDE, OffsThreadInRow * 2);

    // 输入和输出都按 32 位字成对搬运。对课堂图块，量化后的 64 项只有第一列的 992、33 非零。
    // load data to shared memory (only first half of threads in each row performs
    // data moving (each thread moves 2 shorts)
    if (OffsThreadInRow < KERS_BLOCK_WIDTH_HALF) {
#pragma unroll

        for (int i = 0; i < BLOCK_SIZE; i++)
            ((int *)bl_ptr)[i * (KERS_SMEMBLOCK_STRIDE / 2)] = ((int *)SrcDst)[i * (ImgStride / 2)];
    }

    // 同样的三次块同步分别保护系数装入、列结果交给行线程、行结果交给成对写回的线程。
    cg::sync(cta);
    CUDAshortInplaceIDCT(block + OffsThreadInCol * KERS_SMEMBLOCK_STRIDE + OffsThrRowPermuted, KERS_SMEMBLOCK_STRIDE);
    cg::sync(cta);
    // 行逆变换完成后仍是平移过的整数灰度。此处不做限幅，主机在加回 128 后再限制到 0～255。
    CUDAshortInplaceIDCT((unsigned int *)(block + OffsThreadInRow * KERS_SMEMBLOCK_STRIDE + OffsThreadInCol));
    cg::sync(cta);

    // store data to global memory (only first half of threads in each row
    // performs data moving (each thread moves 2 shorts)
    // 线程 (4,0,2) 在 i=7 搬出 (72,215) 与 (73,215) 的 118、118，最后两者都恢复到 246。
    if (OffsThreadInRow < KERS_BLOCK_WIDTH_HALF) {
#pragma unroll

        for (int i = 0; i < BLOCK_SIZE; i++)
            ((int *)SrcDst)[i * (ImgStride / 2)] = ((int *)bl_ptr)[i * (KERS_SMEMBLOCK_STRIDE / 2)];
    }
}

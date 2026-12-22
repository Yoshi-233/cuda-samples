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
* \file DCT8x8_Gold.cpp
* \brief Contains DCT, IDCT and quantization routines, used in JPEG internal
* data processing. Host code.
*
* This sample implements forward and inverse Discrete Cosine Transform to blocks
* of image pixels (of 8x8 size), as in JPEG standard. The data processing is
*done
* using floating point representation.
* The routine that performs quantization of coefficients is also included.
*/

// CPU 对照路径。Gold 1 直接做矩阵乘法，Gold 2 利用对称性把一维变换拆成和与差。
// dct8x8.html 第一讲可切换四个真实图块、选择不同频率的图案，核对下方数字。
#include "BmpUtil.h"
#include "Common.h"

/**
 *  This unitary matrix performs DCT of rows of the matrix to the left
 */
// 把这张固定的 8×8 表记作 D。按 D[位置 n][频率 k] 读取，列号越大，沿这一维变化越快。
// 第 0 列都是 1/√8。两维都取第 0 列时，整块 64 个输入各乘 1/8，得到直流系数。
// 其余 63 项描述横向、纵向或两者叠加的明暗变化。负系数表示沿该图案的反方向变化。
const float DCTv8matrix[BLOCK_SIZE2] = {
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

/**
 *  This unitary matrix performs DCT of columns of the matrix to the right
 */
// Dᵀ 的每一行就是 D 的一列。CPU 版预存这张表，可直接取行参与点积。
// CUDA 1 只存 D，读同一列时让下标依次加 8，效果相同。
const float DCTv8matrixT[BLOCK_SIZE2] = {
    0.3535533905932738f,  0.3535533905932738f,  0.3535533905932738f,  0.3535533905932738f,  0.3535533905932738f,
    0.3535533905932738f,  0.3535533905932738f,  0.3535533905932738f,  0.4903926402016152f,  0.4157348061512726f,
    0.2777851165098011f,  0.0975451610080642f,  -0.0975451610080641f, -0.2777851165098010f, -0.4157348061512727f,
    -0.4903926402016152f, 0.4619397662556434f,  0.1913417161825449f,  -0.1913417161825449f, -0.4619397662556434f,
    -0.4619397662556434f, -0.1913417161825452f, 0.1913417161825450f,  0.4619397662556433f,  0.4157348061512726f,
    -0.0975451610080641f, -0.4903926402016152f, -0.2777851165098011f, 0.2777851165098009f,  0.4903926402016153f,
    0.0975451610080640f,  -0.4157348061512721f, 0.3535533905932738f,  -0.3535533905932737f, -0.3535533905932738f,
    0.3535533905932737f,  0.3535533905932738f,  -0.3535533905932733f, -0.3535533905932736f, 0.3535533905932733f,
    0.2777851165098011f,  -0.4903926402016152f, 0.0975451610080642f,  0.4157348061512727f,  -0.4157348061512726f,
    -0.0975451610080649f, 0.4903926402016152f,  -0.2777851165098008f, 0.1913417161825449f,  -0.4619397662556434f,
    0.4619397662556433f,  -0.1913417161825450f, -0.1913417161825453f, 0.4619397662556437f,  -0.4619397662556435f,
    0.1913417161825431f,  0.0975451610080642f,  -0.2777851165098011f, 0.4157348061512727f,  -0.4903926402016153f,
    0.4903926402016152f,  -0.4157348061512720f, 0.2777851165098022f,  -0.0975451610080625f};

/**
 *  JPEG quality=0_of_12 quantization matrix
 */
// 每个 8×8 图块都重复使用同一张量化表。下标为纵向频率 v × 8 + 横向频率 u。
// 步长越大，取整后能区分的等级越粗。要查实际表值，这里的步长并不随频率单调增加。
float Q_GOLD[BLOCK_SIZE2] = {32.f, 33.f, 51.f, 81.f, 66.f, 39.f, 34.f, 17.f, 33.f, 36.f, 48.f, 47.f, 28.f,
                             23.f, 12.f, 12.f, 51.f, 48.f, 47.f, 28.f, 23.f, 12.f, 12.f, 12.f, 81.f, 47.f,
                             28.f, 23.f, 12.f, 12.f, 12.f, 12.f, 66.f, 28.f, 23.f, 12.f, 12.f, 12.f, 12.f,
                             12.f, 39.f, 23.f, 12.f, 12.f, 12.f, 12.f, 12.f, 12.f, 34.f, 12.f, 12.f, 12.f,
                             12.f, 12.f, 12.f, 12.f, 17.f, 12.f, 12.f, 12.f, 12.f, 12.f, 12.f, 12.f};

/**
**************************************************************************
*  Performs multiplication of two 8x8 matrices
*
* \param M1             [IN] - Pointer to the first matrix
* \param M1Stride       [IN] - Stride of the first matrix
* \param M2             [IN] - Pointer to the second matrix
* \param M2Stride       [IN] - Stride of the second matrix
* \param Mres           [OUT] - Pointer to the result matrix
* \param MresStride     [IN] - Stride of the result matrix
*
* \return None
*/
// 计算 Mres=M1×M2。三者各有自己的行跨度，单位为 float 个数。
// 常量矩阵和临时小表的下一行只隔 8 个元素，嵌在整图中的图块换行则要加整图 Stride。
void mult8x8(const float *M1, int M1Stride, const float *M2, int M2Stride, float *Mres, int MresStride)
{
    for (int i = 0; i < BLOCK_SIZE; i++) {
        for (int j = 0; j < BLOCK_SIZE; j++) {
            float accumul = 0;

            // 固定输出位置 [i][j]，k 同时走过左矩阵的第 i 行、右矩阵的第 j 列。8 个乘积累加成一个数。
            for (int k = 0; k < BLOCK_SIZE; k++) {
                accumul += M1[i * M1Stride + k] * M2[k * M2Stride + j];
            }

            Mres[i * MresStride + j] = accumul;
        }
    }
}

/**
**************************************************************************
*  Performs 8x8 block-wise Forward Discrete Cosine Transform of the given
*  image plane and outputs result to the plane of coefficients.
*  1st version.
*
* \param fSrc       [IN] - Source image plane
* \param fDst       [OUT] - Destination coefficients plane
* \param Stride     [IN] - Stride of both planes
* \param Size       [IN] - Size of planes
*
* \return None
*/
extern "C" void computeDCT8x8Gold1(const float *fSrc, float *fDst, int Stride, ROI Size)
{
    // 当前图块 A 已经减去 128。两个循环每次走 8 个像素，i 是起始行，j 是起始列。
    // 例子取 i=208、j=72，左上角在 fSrc 中的下标为 208×512+72=106568。
    float tmpblock[BLOCK_SIZE2];

    // perform block wise DCT
    // DCT(A) = DCTv8matrixT * A * DCTv8matrix
    for (int i = 0; i + BLOCK_SIZE - 1 < Size.height; i += BLOCK_SIZE) {
        for (int j = 0; j + BLOCK_SIZE - 1 < Size.width; j += BLOCK_SIZE) {
            // tmpblock = DCTv8matrixT * A
            // 第一次沿列计算。tmpblock[v][x] 表示块内第 x 列在纵向频率 v 上的分量。
            // 例如第 0 列是 126、126、122、122、123、122、117、114。取 v=1 得到约 9.5288。
            mult8x8(DCTv8matrixT, BLOCK_SIZE, fSrc + i * Stride + j, Stride, tmpblock, BLOCK_SIZE);
            // DCT(A) = tmpblock * DCTv8matrix
            // 第二次沿行计算。取 tmpblock 的第 v 行与 D 的第 u 列点乘，得到 F[v][u]。
            // F[1][0]≈24.8248，写入整图第 209 行、第 72 列，即 fDst[107080]。它由整个图块共同决定。
            // 原始灰度和为 16045。F[0][0]=(16045−64×128)/8=981.625，对应均值 128+981.625/8=250.703125。
            mult8x8(tmpblock, BLOCK_SIZE, DCTv8matrix, BLOCK_SIZE, fDst + i * Stride + j, Stride);
        }
    }
}

/**
**************************************************************************
*  Performs 8x8 block-wise Inverse Discrete Cosine Transform of the given
*  coefficients plane and outputs result to the image plane.
*  1st version.
*
* \param fSrc       [IN] - Source coefficients plane
* \param fDst       [OUT] - Destination image plane
* \param Stride     [IN] - Stride of both planes
* \param Size       [IN] - Size of planes
*
* \return None
*/
// 输入已被量化、反量化。正变换是 Dᵀ×A×D，逆变换用 D×F′×Dᵀ，交换两张常量矩阵的位置。
extern "C" void computeIDCT8x8Gold1(const float *fSrc, float *fDst, int Stride, ROI Size)
{
    float tmpblock[BLOCK_SIZE2];

    // perform block wise IDCT
    // IDCT(A) = DCTv8matrix * A * DCTv8matrixT
    for (int i = 0; i + BLOCK_SIZE - 1 < Size.height; i += BLOCK_SIZE) {
        for (int j = 0; j + BLOCK_SIZE - 1 < Size.width; j += BLOCK_SIZE) {
            // tmpblock = DCTv8matrix * A
            // 先把纵向频率还原为行坐标，再把横向频率还原为列坐标。中间图块仍按连续的 8×8 存放。
            mult8x8(DCTv8matrix, BLOCK_SIZE, fSrc + i * Stride + j, Stride, tmpblock, BLOCK_SIZE);
            // DCT(A) = tmpblock * DCTv8matrixT;
            // 例子只有 992 和 33 两项非零。前者对每个像素贡献 124，后者在最后一行贡献约 −5.72。
            // 两项的横向频率都为 0，所以最后一行的 8 个值相同。调用者加 128 后得到约 246.28。
            mult8x8(tmpblock, BLOCK_SIZE, DCTv8matrixT, BLOCK_SIZE, fDst + i * Stride + j, Stride);
        }
    }
}

/**
**************************************************************************
*  Performs in-place quantization of given coefficients plane using
*  predefined quantization matrices (float elements)
*
* \param fSrcDst        [IN/OUT] - Coefficients plane
* \param Stride         [IN] - Stride of SrcDst
* \param Size           [IN] - Size of the plane
*
* \return None
*/
// 这里合并了量化和反量化。舍入成整数等级的那一步损失了精度，乘回步长只恢复数值尺度。
extern "C" void quantizeGoldFloat(float *fSrcDst, int Stride, ROI Size)
{
    // perform block wise in-place quantization using Q_GOLD
    // Q_GOLD(A) = round(A ./ Q_GOLD) .* Q_GOLD;
    for (int i = 0; i < Size.height; i++) {
        for (int j = 0; j < Size.width; j++) {
            // i、j 是整图下标，qy、qx 是图块内下标。整图 [209][72] 对应 [1][0]，查 Q_GOLD[8]=33。
            int   qx                = j % BLOCK_SIZE;
            int   qy                = i % BLOCK_SIZE;
            // 块内系数        变换后的值     步长     取整后的等级     写回值
            // F[0][0]           981.625        32          31            992
            // F[1][0]            24.8248       33           1             33
            // F[0][1]            −9.0773       33           0              0
            // 该图块 64 项中有 62 项写成 0。数组没有缩短，后续编码器可以利用连续的零减少存储。
            float quantized         = round_f(fSrcDst[i * Stride + j] / Q_GOLD[(qy << BLOCK_SIZE_LOG2) + qx]);
            fSrcDst[i * Stride + j] = quantized * Q_GOLD[(qy << BLOCK_SIZE_LOG2) + qx];
        }
    }
}

/**
**************************************************************************
*  Performs in-place quantization of given coefficients plane using
*  predefined quantization matrices (short elements)
*
* \param fSrcDst        [IN/OUT] - Coefficients plane
* \param Stride         [IN] - Stride of SrcDst
* \param Size           [IN] - Size of the plane
*
* \return None
*/
// CPU 的 short 量化辅助函数，供对照 GPU 的 CUDAkernelQuantizationShort。
// main 的 Gold 1、Gold 2 都调用上面的浮点版，程序中没有单独运行 CPU short 全流程。
void quantizeGoldShort(short *fSrcDst, int Stride, ROI Size)
{
    // perform block wise in-place quantization using Q_GOLD
    // Q_GOLD(A) = round(A ./ Q_GOLD) .* Q_GOLD;
    for (int i = 0; i < Size.height; i++) {
        for (int j = 0; j < Size.width; j++) {
            int   qx    = j % BLOCK_SIZE;
            int   qy    = i % BLOCK_SIZE;
            short temp  = fSrcDst[i * Stride + j];
            short quant = (short)(Q_GOLD[(qy << BLOCK_SIZE_LOG2) + qx]);

            // 先按幅值加半个步长再整除，最后恢复符号。例如 −24 用步长 33 得到等级 −1，写回 −33。
            if (temp < 0) {
                temp = -temp;
                temp += quant >> 1;
                temp /= quant;
                temp = -temp;
            }
            else {
                temp += quant >> 1;
                temp /= quant;
            }

            fSrcDst[i * Stride + j] = temp * quant;
        }
    }
}

// Used in forward and inverse DCT.
// 下面是 Gold 2。把 8 点变换所需的余弦组合提前算好，一整行或一整列都能复用这些常数。
float C_a = 1.387039845322148f; //!< a = (2^0.5) * cos(    pi / 16);
float C_b = 1.306562964876377f; //!< b = (2^0.5) * cos(    pi /  8);
float C_c = 1.175875602419359f; //!< c = (2^0.5) * cos(3 * pi / 16);
float C_d = 0.785694958387102f; //!< d = (2^0.5) * cos(5 * pi / 16);
float C_e = 0.541196100146197f; //!< e = (2^0.5) * cos(3 * pi /  8);
float C_f = 0.275899379282943f; //!< f = (2^0.5) * cos(7 * pi / 16);

/**
 *  Normalization constant that is used in forward and inverse DCT
 */
float C_norm = 0.3535533905932737f; // 1 / (8^0.5)

/**
**************************************************************************
*  Performs DCT of vector of 8 elements.
*
* \param FirstIn        [IN] - Pointer to the first element of input vector
* \param StepIn         [IN] - Value to add to ptr to access other input
*elements
* \param FirstOut       [OUT] - Pointer to the first element of output vector
* \param StepOut        [IN] - Value to add to ptr to access other output
*elements
*
* \return None
*/
// StepIn 与 StepOut 以 float 为单位。步长 1 沿行取数，步长 Stride 沿列取数，算法相同。
void SubroutineDCTvector(float *FirstIn, int StepIn, float *FirstOut, int StepOut)
{
    // 读成四对对称位置。名称 07P 表示第 0 项加第 7 项，61M 表示第 6 项减第 1 项，留心符号顺序。
    float X07P = FirstIn[0 * StepIn] + FirstIn[7 * StepIn];
    float X16P = FirstIn[1 * StepIn] + FirstIn[6 * StepIn];
    float X25P = FirstIn[2 * StepIn] + FirstIn[5 * StepIn];
    float X34P = FirstIn[3 * StepIn] + FirstIn[4 * StepIn];

    float X07M = FirstIn[0 * StepIn] - FirstIn[7 * StepIn];
    float X61M = FirstIn[6 * StepIn] - FirstIn[1 * StepIn];
    float X25M = FirstIn[2 * StepIn] - FirstIn[5 * StepIn];
    float X43M = FirstIn[4 * StepIn] - FirstIn[3 * StepIn];

    float X07P34PP = X07P + X34P;
    float X07P34PM = X07P - X34P;
    float X16P25PP = X16P + X25P;
    float X16P25PM = X16P - X25P;

    // 偶数频率复用四组和，奇数频率复用四组差。写输出前已读齐输入，所以列变换能在同一列上原地进行。
    FirstOut[0 * StepOut] = C_norm * (X07P34PP + X16P25PP);
    FirstOut[2 * StepOut] = C_norm * (C_b * X07P34PM + C_e * X16P25PM);
    FirstOut[4 * StepOut] = C_norm * (X07P34PP - X16P25PP);
    FirstOut[6 * StepOut] = C_norm * (C_e * X07P34PM - C_b * X16P25PM);

    FirstOut[1 * StepOut] = C_norm * (C_a * X07M - C_c * X61M + C_d * X25M - C_f * X43M);
    FirstOut[3 * StepOut] = C_norm * (C_c * X07M + C_f * X61M - C_a * X25M + C_d * X43M);
    FirstOut[5 * StepOut] = C_norm * (C_d * X07M + C_a * X61M + C_f * X25M - C_c * X43M);
    FirstOut[7 * StepOut] = C_norm * (C_f * X07M + C_d * X61M + C_c * X25M + C_a * X43M);
}

/**
**************************************************************************
*  Performs IDCT of vector of 8 elements.
*
* \param FirstIn        [IN] - Pointer to the first element of input vector
* \param StepIn         [IN] - Value to add to ptr to access other input
*elements
* \param FirstOut       [OUT] - Pointer to the first element of output vector
* \param StepOut        [IN] - Value to add to ptr to access other output
*elements
*
* \return None
*/
void SubroutineIDCTvector(float *FirstIn, int StepIn, float *FirstOut, int StepOut)
{
    // 逆变换先组合偶数和奇数频率分量，再用和、差成对恢复原始位置，如 0 与 7、1 与 6。
    float Y04P   = FirstIn[0 * StepIn] + FirstIn[4 * StepIn];
    float Y2b6eP = C_b * FirstIn[2 * StepIn] + C_e * FirstIn[6 * StepIn];

    float Y04P2b6ePP = Y04P + Y2b6eP;
    float Y04P2b6ePM = Y04P - Y2b6eP;
    float Y7f1aP3c5dPP =
        C_f * FirstIn[7 * StepIn] + C_a * FirstIn[1 * StepIn] + C_c * FirstIn[3 * StepIn] + C_d * FirstIn[5 * StepIn];
    float Y7a1fM3d5cMP =
        C_a * FirstIn[7 * StepIn] - C_f * FirstIn[1 * StepIn] + C_d * FirstIn[3 * StepIn] - C_c * FirstIn[5 * StepIn];

    float Y04M   = FirstIn[0 * StepIn] - FirstIn[4 * StepIn];
    float Y2e6bM = C_e * FirstIn[2 * StepIn] - C_b * FirstIn[6 * StepIn];

    float Y04M2e6bMP = Y04M + Y2e6bM;
    float Y04M2e6bMM = Y04M - Y2e6bM;
    float Y1c7dM3f5aPM =
        C_c * FirstIn[1 * StepIn] - C_d * FirstIn[7 * StepIn] - C_f * FirstIn[3 * StepIn] - C_a * FirstIn[5 * StepIn];
    float Y1d7cP3a5fMM =
        C_d * FirstIn[1 * StepIn] + C_c * FirstIn[7 * StepIn] - C_a * FirstIn[3 * StepIn] + C_f * FirstIn[5 * StepIn];

    FirstOut[0 * StepOut] = C_norm * (Y04P2b6ePP + Y7f1aP3c5dPP);
    FirstOut[7 * StepOut] = C_norm * (Y04P2b6ePP - Y7f1aP3c5dPP);
    FirstOut[4 * StepOut] = C_norm * (Y04P2b6ePM + Y7a1fM3d5cMP);
    FirstOut[3 * StepOut] = C_norm * (Y04P2b6ePM - Y7a1fM3d5cMP);

    FirstOut[1 * StepOut] = C_norm * (Y04M2e6bMP + Y1c7dM3f5aPM);
    FirstOut[5 * StepOut] = C_norm * (Y04M2e6bMM - Y1d7cP3a5fMM);
    FirstOut[2 * StepOut] = C_norm * (Y04M2e6bMM + Y1d7cP3a5fMM);
    FirstOut[6 * StepOut] = C_norm * (Y04M2e6bMP - Y1c7dM3f5aPM);
}

/**
**************************************************************************
*  Performs 8x8 block-wise Forward Discrete Cosine Transform of the given
*  image plane and outputs result to the plane of coefficients.
*  2nd version.
*
* \param fSrc       [IN] - Source image plane
* \param fDst       [OUT] - Destination coefficients plane
* \param Stride     [IN] - Stride of both planes
* \param Size       [IN] - Size of planes
*
* \return None
*/
extern "C" void computeDCT8x8Gold2(const float *fSrc, float *fDst, int Stride, ROI Size)
{
    for (int i = 0; i + BLOCK_SIZE - 1 < Size.height; i += BLOCK_SIZE) {
        for (int j = 0; j + BLOCK_SIZE - 1 < Size.width; j += BLOCK_SIZE) {
            // process rows
            // 先从输入图读取连续 8 项，输出到另一张图。循环 k=0～7 处理完 8 行。
            for (int k = 0; k < BLOCK_SIZE; k++) {
                SubroutineDCTvector((float *)fSrc + (i + k) * Stride + j, 1, fDst + (i + k) * Stride + j, 1);
            }

            // process columns
            // 再固定一列，首地址相同，沿着整图跨度读写。对照 GPU 的 dct8x8_kernel2.cuh，
            // CPU 在整图中换行用 512，GPU 把图块装入共享内存后换行用 33。
            for (int k = 0; k < BLOCK_SIZE; k++) {
                SubroutineDCTvector(fDst + i * Stride + (j + k), Stride, fDst + i * Stride + (j + k), Stride);
            }
        }
    }
}

/**
**************************************************************************
*  Performs 8x8 block-wise Inverse Discrete Cosine Transform of the given
*  coefficients plane and outputs result to the image plane
*  2nd version.
*
* \param fSrc       [IN] - Source coefficients plane
* \param fDst       [OUT] - Destination image plane
* \param Stride     [IN] - Stride of both planes
* \param Size       [IN] - Size of planes
*
* \return None
*/
// 逆向也分两遍，复用相同的按行和按列寻址，换成 SubroutineIDCTvector。
// 加回 128、转回 byte 和临时内存的释放都由 WrapperGold2 完成。
extern "C" void computeIDCT8x8Gold2(const float *fSrc, float *fDst, int Stride, ROI Size)
{
    for (int i = 0; i + BLOCK_SIZE - 1 < Size.height; i += BLOCK_SIZE) {
        for (int j = 0; j + BLOCK_SIZE - 1 < Size.width; j += BLOCK_SIZE) {
            // process rows
            for (int k = 0; k < BLOCK_SIZE; k++) {
                SubroutineIDCTvector((float *)fSrc + (i + k) * Stride + j, 1, fDst + (i + k) * Stride + j, 1);
            }

            // process columns
            for (int k = 0; k < BLOCK_SIZE; k++) {
                SubroutineIDCTvector(fDst + i * Stride + (j + k), Stride, fDst + i * Stride + (j + k), Stride);
            }
        }
    }
}

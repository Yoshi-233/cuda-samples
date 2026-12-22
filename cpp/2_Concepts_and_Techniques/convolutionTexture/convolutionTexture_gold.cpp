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

#include "convolutionTexture_common.h"

/*
 * 这里的 CPU 循环能帮助核对纹理的实际寻址方式。坐标从 0 开始，x 为列、y 为行。
 * 线性数组地址是 y*imageW+x。GPU 的 tex2D 在 (x+0.5,y+0.5) 处恰好读到这个纹素的值。
 * 输入、输出和系数都是 float。每一遍逐点做 17 项乘加，不除以窗口大小。
 */
////////////////////////////////////////////////////////////////////////////////
// Reference row convolution filter
////////////////////////////////////////////////////////////////////////////////
extern "C" void convolutionRowsCPU(float *h_Dst, float *h_Src, float *h_Kernel, int imageW, int imageH, int kernelR)
{
    // h_Src 是 h_Input，h_Dst 是 h_Buffer。CPU 顺序遍历输出，GPU 则为每个输出分配一个线程。
    for (int y = 0; y < imageH; y++)
        for (int x = 0; x < imageW; x++) {
            float sum = 0;

            // k 是相对中心的偏移，d 是要读的绝对列号。卷积翻转权重，因此 k=-8 对应 K[16]。
            for (int k = -kernelR; k <= kernelR; k++) {
                int d = x + k;

                /*
                 * main.cpp 中 normalizedCoords=false，纹理请求的 Wrap 会按 Clamp 处理。
                 * 在第 132 行算 x=3 时，最左端的 d=3-8=-5。把 d 夹到 0，不改变 k 和它配对的系数。
                 *
                 *   k           -8  -7  -6  -5  -4  -3  -2  -1   0
                 *   请求列      -5  -4  -3  -2  -1   0   1   2   3
                 *   实际列       0   0   0   0   0   0   1   2   3
                 *   原图值       4   4   4   4   4   4   2   5  12
                 *   K[8-k]       4   5   3   0  12  13  14  13  10
                 *
                 * 五个越界位置额外贡献 4×(4+5+3+0+12)=96。第六项本来就在第 0 列，属于图内项。
                 * 图内各项合计 640，加起来得到 736。若改用补零得到 640，若从图像右边绕回则为 786。
                 */
                if (d < 0)
                    d = 0;

                // 右端同理。例如 d=3072 时复制最后一列 3071。x 作为输出列号保持不动。
                if (d >= imageW)
                    d = imageW - 1;

                sum += h_Src[y * imageW + d] * h_Kernel[kernelR - k];
            }

            // 课堂中心点 (782,132) 的左右邻居都在图内，得到 h_Buffer[406286]=864。
            h_Dst[y * imageW + x] = sum;
        }
}

////////////////////////////////////////////////////////////////////////////////
// Reference column convolution filter
////////////////////////////////////////////////////////////////////////////////
extern "C" void convolutionColumnsCPU(float *h_Dst, float *h_Src, float *h_Kernel, int imageW, int imageH, int kernelR)
{
    // 这次 h_Src 是上一步生成的 h_Buffer，h_Dst 是 h_OutputCPU。固定 x，只移动行号。
    for (int y = 0; y < imageH; y++)
        for (int x = 0; x < imageW; x++) {
            float sum = 0;

            for (int k = -kernelR; k <= kernelR; k++) {
                int d = y + k;

                // 上下越界时分别使用第 0 行和第 imageH-1 行，复现第二维的纹理寻址。
                if (d < 0)
                    d = 0;

                if (d >= imageH)
                    d = imageH - 1;

                // 下一行跨过 imageW 个 float。对 (782,132) 依次读取第 124～140 行的横向结果。
                sum += h_Src[d * imageW + x] * h_Kernel[kernelR - k];
            }

            // 69520 + 864×10 + 63694 = 141854。main 最后用这张参考图和 GPU 回读的结果做比较。
            h_Dst[y * imageW + x] = sum;
        }
}

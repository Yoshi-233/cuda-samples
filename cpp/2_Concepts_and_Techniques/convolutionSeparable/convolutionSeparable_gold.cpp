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

#include "convolutionSeparable_common.h"

/*
 * 先用这两个普通循环读懂一个输出的数学含义，再去 .cu 看多个线程如何合搬数据。
 * 两遍都按行优先存储。坐标 (x,y) 的 x 是列，y 是行，均从 0 开始。
 * 一维下标 y*imageW+x 以 float 元素计。图像宽度为 3072 时，位置 (782,132) 的下标为 406286。
 * 接口中输出指针在前。main 第一次把 h_Buffer 作为目的地，第二次把它作为数据源。
 */
////////////////////////////////////////////////////////////////////////////////
// Reference row convolution filter
////////////////////////////////////////////////////////////////////////////////
extern "C" void convolutionRowCPU(float *h_Dst, float *h_Src, float *h_Kernel, int imageW, int imageH, int kernelR)
{
    // 外面两层循环枚举输出坐标，最里面的 k 才是在这个点的 17 个邻居之间移动。
    for (int y = 0; y < imageH; y++)
        for (int x = 0; x < imageW; x++) {
            // 各输出从 0 开始求带权和。这里既不除以 17，也不对权重做归一化。
            float sum = 0;

            /*
             * 例子取半径 1，权重表按下标从小到大存 [1,2,3]。卷积时翻转系数，故左中右乘 [3,2,1]。
             *   输入 [10,20,30]，结果 10×3 + 20×2 + 30×1 = 100
             *   输入 [20,30,40]，结果 20×3 + 30×2 + 40×1 = 160
             * 向右移一步，留下来的 20 和 30 对应的权重也变了。照搬 boxFilter 的 100-10+40 只得 130。
             * GPU 版本会复用窗口里已经搬来的像素，依然为每个输出分别计算乘加。
             */
            for (int k = -kernelR; k <= kernelR; k++) {
                int d = x + k;

                // k 是相对中心的偏移，d 是原图列号。x=3、R=8 时，d 从 -5 到 11。
                // 跳过负列号等价于在图外补 0。第一个有效输入在 d=0，k=-3，依旧乘 K[11]。
                // 图像右端也一样。不复制边缘像素，不把有效权重向一侧挪动。
                if (d >= 0 && d < imageW)
                    sum += h_Src[y * imageW + d] * h_Kernel[kernelR - k];
            }

            // 此处 h_Dst 是 h_Buffer。本次 (782,132) 读第 774～790 列，左八项加中心再加右八项。
            // 513 + 13×15 + 450 = 1158，写回 h_Buffer[406286]。
            h_Dst[y * imageW + x] = sum;
        }
}

////////////////////////////////////////////////////////////////////////////////
// Reference column convolution filter
////////////////////////////////////////////////////////////////////////////////
extern "C" void convolutionColumnCPU(float *h_Dst, float *h_Src, float *h_Kernel, int imageW, int imageH, int kernelR)
{
    // 仍按行扫描输出。对每个固定的 (x,y)，只改变中间图的行号，列号 x 保持不动。
    for (int y = 0; y < imageH; y++)
        for (int x = 0; x < imageW; x++) {
            float sum = 0;

            // (782,132) 的 17 项来自第 782 列的第 124～140 行。先前算出的 1158 仅占中心一项。
            for (int k = -kernelR; k <= kernelR; k++) {
                int d = y + k;

                // 向下走一步，全局下标增加 imageW。上下越界行贡献 0，与 GPU 在共享内存填 0 等价。
                if (d >= 0 && d < imageH)
                    sum += h_Src[d * imageW + x] * h_Kernel[kernelR - k];
            }

            // 第 131 行的中间值 906 乘 K[9]=7，中心行的 1158 乘 K[8]=15，以此类推。
            // 上八项 82025 + 中心 17370 + 下八项 71478 = 170873，写入 h_OutputCPU[406286]。
            h_Dst[y * imageW + x] = sum;
        }
}

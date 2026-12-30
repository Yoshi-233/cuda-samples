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

/* Simple kernel computes a Stereo Disparity using CUDA SIMD SAD intrinsics. */

#ifndef _STEREODISPARITY_KERNEL_H_
#define _STEREODISPARITY_KERNEL_H_

#define blockSize_x 32
#define blockSize_y 8

// RAD is the radius of the region of support for the search
#define RAD 8
// STEPS is the number of loads we must perform to initialize the shared memory
// area (see convolution CUDA Sample for example)
#define STEPS 3

#include <cooperative_groups.h>

namespace cg = cooperative_groups;

////////////////////////////////////////////////////////////////////////////////
// This function applies the video intrinsic operations to compute a
// sum of absolute differences.  The absolute differences are computed
// and the optional .add instruction is used to sum the lanes.
//
// For more information, see also the documents:
//  "Using_Inline_PTX_Assembly_In_CUDA.pdf"
// and also the PTX ISA documentation for the architecture in question, e.g.:
//  "ptx_isa_3.0K.pdf"
// included in the NVIDIA GPU Computing Toolkit
////////////////////////////////////////////////////////////////////////////////
// 把 A、B 各拆成四个无符号字节，对应通道相减取绝对值，再把四项和加到 C 上。
// 例如 (20,10,40,0) 与 (21,8,36,0) 的单点代价为 1+2+4+0=7，越小表示越接近。
__device__ unsigned int __usad4(unsigned int A, unsigned int B, unsigned int C = 0)
{
    unsigned int result;

    // Kepler (SM 3.x) and higher supports a 4 vector SAD SIMD
    asm("vabsdiff4.u32.u32.u32.add"
        " %0, %1, %2, %3;"
        : "=r"(result)
        : "r"(A), "r"(B), "r"(C));

    return result;
}

////////////////////////////////////////////////////////////////////////////////
//! Simple stereo disparity kernel to test atomic instructions
//! Algorithm Explanation:
//! For stereo disparity this performs a basic block matching scheme.
//! The sum of abs. diffs between and area of the candidate pixel in the left
//! images
//! is computed against different horizontal shifts of areas from the right.
//! The shift at which the difference is minimum is taken as how far that pixel
//! moved between left/right image pairs.   The recovered motion is the
//! disparity map
//! More motion indicates more parallax indicates a closer object.
//! @param g_img1  image 1 in global memory, RGBA, 4 bytes/pixel
//! @param g_img2  image 2 in global memory
//! @param g_odata disparity map output in global memory,  unsigned int
//! output/pixel
//! @param w image width in pixels
//! @param h image height in pixels
//! @param minDisparity leftmost search range
//! @param maxDisparity rightmost search range
////////////////////////////////////////////////////////////////////////////////
// 每个线程寻找一个左图像素的最佳水平位移。以随附两幅 PPM 的 (100,100) 为例，
// 块 (3,12) 内线程 (4,4) 负责中心，结果写到下标 100×640+100=64100。
// 共享数组按 [行][列] 排列。中心在 [12][12]，17×17 窗口用到行、列各 4～20。
__global__ void stereoDisparityKernel(unsigned int       *g_img0,
                                      unsigned int       *g_img1,
                                      unsigned int       *g_odata,
                                      int                 w,
                                      int                 h,
                                      int                 minDisparity,
                                      int                 maxDisparity,
                                      cudaTextureObject_t tex2Dleft,
                                      cudaTextureObject_t tex2Dright)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // access thread id
    const int          tidx = blockDim.x * blockIdx.x + threadIdx.x;
    const int          tidy = blockDim.y * blockIdx.y + threadIdx.y;
    const unsigned int sidx = threadIdx.x + RAD;
    const unsigned int sidy = threadIdx.y + RAD;

    unsigned int            imLeft;
    unsigned int            imRight;
    unsigned int            cost;
    unsigned int            bestCost      = 9999999;
    unsigned int            bestDisparity = 0;
    // 共享表要包住 32×8 个中心和四周各 8 个像素，共 24 行 × 48 列，需 4608 字节。
    // 每个值保存当前候选下的匹配代价，下一次位移会复用同一张表。
    __shared__ unsigned int diff[blockSize_y + 2 * RAD][blockSize_x + 2 * RAD];

    // store needed values for left image into registers (constant indexed local
    // vars)
    unsigned int imLeftA[STEPS];
    unsigned int imLeftB[STEPS];

    // 左图位置固定，先读进线程局部数组。8 行线程分三次覆盖 24 行，纵向偏移为 -8、0、8。
    // 对 (100,100) 这个线程，A 取列 92，B 取列 124，分别在行 92、100、108 取样。
    for (int i = 0; i < STEPS; i++) {
        int offset = -RAD + i * RAD;
        imLeftA[i] = tex2D<unsigned int>(tex2Dleft, tidx - RAD, tidy + offset);
        imLeftB[i] = tex2D<unsigned int>(tex2Dleft, tidx - RAD + blockSize_x, tidy + offset);
    }

    // for a fixed camera system this could be hardcoded and loop unrolled
    // d 只改变右图的列号。比如 d=-7 就把左图列 100 同右图列 93 对齐，再比较两个邻域。
    for (int d = minDisparity; d <= maxDisparity; d++) {
// LEFT
#pragma unroll
        for (int i = 0; i < STEPS; i++) {
            int offset = -RAD + i * RAD;
            // imLeft = tex2D( tex2Dleft, tidx-RAD, tidy+offset );
            imLeft                          = imLeftA[i];
            imRight                         = tex2D<unsigned int>(tex2Dright, tidx - RAD + d, tidy + offset);
            cost                            = __usad4(imLeft, imRight);
            diff[sidy + offset][sidx - RAD] = cost;
        }

// RIGHT
#pragma unroll

        for (int i = 0; i < STEPS; i++) {
            int offset = -RAD + i * RAD;

            // 32 列线程已经填完共享列 0～31，前 16 列线程补写列 32～47，恰好填齐左右边缘。
            if (threadIdx.x < 2 * RAD) {
                // imLeft = tex2D( tex2Dleft, tidx-RAD+blockSize_x, tidy+offset );
                imLeft  = imLeftB[i];
                imRight = tex2D<unsigned int>(tex2Dright, tidx - RAD + blockSize_x + d, tidy + offset);
                cost    = __usad4(imLeft, imRight);
                diff[sidy + offset][sidx - RAD + blockSize_x] = cost;
            }
        }

        // 等全块填好逐点代价才可以横向求和。下面把二维窗口拆成横向 17 项、纵向 17 个行和。
        cg::sync(cta);

// sum cost horizontally
#pragma unroll

        for (int j = 0; j < STEPS; j++) {
            int offset = -RAD + j * RAD;
            cost       = 0;
#pragma unroll

            for (int i = -RAD; i <= RAD; i++) {
                cost += diff[sidy + offset][sidx + i];
            }

            // 即将把行和写回原位置。先等邻居都读完原始代价，写完再等全块发布行和，避免混用新旧值。
            cg::sync(cta);
            diff[sidy + offset][sidx] = cost;
            cg::sync(cta);
        }

        // sum cost vertically
        cost = 0;
#pragma unroll

        // 同列累加 17 个行和，得到这一位移下全部 289 个像素的代价总和。
        for (int i = -RAD; i <= RAD; i++) {
            cost += diff[sidy + i][sidx];
        }

        // see if it is better or not
        // 按仓库图像逐项复算，(100,100) 在 d=-8、-7、-6 时分别得 3979、2476、3746。
        // 17 个候选中 -7 最小，因此存 -7+8=1。同分时严格小于会保留先遇到的候选。
        // 注意 d<-8 时 d+8 为负，赋给 unsigned int 会按无符号规则转换。输出经过编码，不能直接当距离。
        if (cost < bestCost) {
            bestCost      = cost;
            bestDisparity = d + 8;
        }

        // 所有纵向读取结束才能用下一个 d 的代价覆盖 diff。边界线程也要走到这里，最后才限制写出。
        cg::sync(cta);
    }

    if (tidy < h && tidx < w) {
        g_odata[tidy * w + tidx] = bestDisparity;
    }
}

// CPU 版是检查算法的最短路径。分别夹紧左、右列号，尤其右列要先对原坐标加 d 再夹紧。
void cpu_gold_stereo(unsigned int *img0,
                     unsigned int *img1,
                     unsigned int *odata,
                     int           w,
                     int           h,
                     int           minDisparity,
                     int           maxDisparity)
{
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            unsigned int bestCost      = 9999999;
            unsigned int bestDisparity = 0;

            for (int d = minDisparity; d <= maxDisparity; d++) {
                unsigned int cost = 0;

                for (int i = -RAD; i <= RAD; i++) {
                    for (int j = -RAD; j <= RAD; j++) {
                        // border clamping
                        int yy, xx, xxd;
                        yy = y + i;

                        if (yy < 0)
                            yy = 0;

                        if (yy >= h)
                            yy = h - 1;

                        xx = x + j;

                        if (xx < 0)
                            xx = 0;

                        if (xx >= w)
                            xx = w - 1;

                        xxd = x + j + d;

                        if (xxd < 0)
                            xxd = 0;

                        if (xxd >= w)
                            xxd = w - 1;

                        // sum abs diff across components
                        unsigned char *A       = (unsigned char *)&img0[yy * w + xx];
                        unsigned char *B       = (unsigned char *)&img1[yy * w + xxd];
                        unsigned int   absdiff = 0;

                        for (int k = 0; k < 4; k++) {
                            absdiff += abs((int)(A[k] - B[k]));
                        }

                        cost += absdiff;
                    }
                }

                if (cost < bestCost) {
                    bestCost      = cost;
                    bestDisparity = d + 8;
                }

            } // end for disparities

            // store to best disparity
            odata[y * w + x] = bestDisparity;
        }
    }
}
#endif // #ifndef _STEREODISPARITY_KERNEL_H_

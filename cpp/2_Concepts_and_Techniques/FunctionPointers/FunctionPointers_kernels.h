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

#ifndef __SOBELFILTER_KERNELS_H_
#define __SOBELFILTER_KERNELS_H_

// 默认输入是单通道 teapot512.pgm。一个 Pixel 存一个 0～255 的灰度值，占 1 字节。
// SobelShared 把四个相邻的 Pixel 打包到一个 uchar4 里，四个分量对应同一行的四列。
typedef unsigned char Pixel;

// global determines which filter to invoke
// 第一层选择由 I / T / S 控制，决定 sobelFilter 启动哪个核函数。
// 0 复制原图并调整亮度，1 直接采样纹理，2 先把纹理的一小片搬进块内共享内存。
// 后两种模式都能做 Sobel 或均值滤波。名字里的 SOBEL 不能用来判断按 B 后选中了谁。
enum SobelDisplayMode { SOBELDISPLAY_IMAGE = 0, SOBELDISPLAY_SOBELTEX, SOBELDISPLAY_SOBELSHARED };

// Enums to set up the function table
// note: if you change these be sure to recompile those files
// that include this header or ensure the .h is in the
// dependencies for the related object files
/*
 * 第二层选择要对照 .cu 的 setupFunctionTables 读。枚举类型名和实际用途交叉了。
 *
 * 传给 sobelFilter 的参数    键     编号 0                   编号 1
 * blockOperation             B     SOBEL_FILTER             BOX_FILTER
 *                                  读 3×3 计算边缘强度       读 3×3 计算平均亮度
 * pointOperation             P     THRESHOLD_FILTER         NULL_FILTER
 *                                  将单个结果二值化           保留上一步的结果
 *
 * 例如 (1, 0) 表示先求均值，再用 150 做阈值。两个 LAST_* 的当前值都是 2，
 * 代表可选项数，数组的有效下标只有 0、1。新增第三种滤波时，要一并核对
 * 这里的枚举、键盘取模的上限、两端表的容量以及 cudaMemcpyToSymbol 的字节数。
 */
enum POINT_ENUM { SOBEL_FILTER = 0, BOX_FILTER, LAST_POINT_FILTER };

enum BLOCK_ENUM { THRESHOLD_FILTER = 0, NULL_FILTER, LAST_BLOCK_FILTER };

// 这份状态定义在 FunctionPointers.cpp。键盘回调改它，display 读它，再把值传给 .cu。
extern enum SobelDisplayMode g_SobelDisplayMode;

// 下面的接口由主机调用。extern "C" 约定链接名，使 .cpp 能找到 .cu 中对应的主机函数。
// odata 是可供 GPU 写入的地址，来自已映射的 PBO 或 cudaMalloc。输出通过这块内存返回。
// iw、ih 以像素计，fScale 调整亮度。函数只负责提交工作，输出的使用时机由调用方控制。
extern "C" void sobelFilter(Pixel                *odata,
                            int                   iw,
                            int                   ih,
                            enum SobelDisplayMode mode,
                            float                 fScale,
                            int                   blockOperation,
                            int                   pointOperation);
// setupTexture 接收主机图像和每像素字节数。deleteTexture 清理输入侧的 CUDA 资源。
extern "C" void setupTexture(int iw, int ih, Pixel *data, int Bpp);
extern "C" void deleteTexture(void);
// 这个示例实际走的是下面的 setupFunctionTables，主程序没有调用 initFilter。
extern "C" void initFilter(void);
void            setupFunctionTables();

#endif

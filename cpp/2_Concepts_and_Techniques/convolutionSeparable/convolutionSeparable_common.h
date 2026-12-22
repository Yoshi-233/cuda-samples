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

#ifndef CONVOLUTIONSEPARABLE_COMMON_H
#define CONVOLUTIONSEPARABLE_COMMON_H

/*
 * 在 main.cpp、GPU 实现和 CPU 对照之间共用同一套尺寸约定。
 * 半径 R=8 表示中心的每侧各取 8 项，偏移 -8～+8 一共有 17 个权重。
 * 两个方向都取 K[8-j]。每个方向的 j 都只沿一个坐标轴移动。
 *
 * 一个线程计算几个输出，由 .cu 中的 ROWS_RESULT_STEPS 和 COLUMNS_RESULT_STEPS 决定。
 * 这两个值恰好也为 8。若换半径，还要检查每侧额外加载的范围能否覆盖新半径。
 * 按当前配置，行卷积每侧多取 16 列，列卷积每侧多取 8 行。
 */
#define KERNEL_RADIUS 8
#define KERNEL_LENGTH (2 * KERNEL_RADIUS + 1)

////////////////////////////////////////////////////////////////////////////////
// Reference CPU convolution
////////////////////////////////////////////////////////////////////////////////
// 两个函数都在 convolutionSeparable_gold.cpp 中用 CPU 循环实现。
// extern "C" 约定链接名，便于各编译单元找到同一函数。h_ 开头的参数指向主机内存。
// 参数按输出、输入、系数表的顺序传入。imageW 和 imageH 以像素计，kernelR 以单侧元素数计。
extern "C" void convolutionRowCPU(float *h_Dst, float *h_Src, float *h_Kernel, int imageW, int imageH, int kernelR);

// 这里的 h_Src 接上一遍写出的 h_Buffer。结果存到 h_Dst，最终由 main 与 GPU 的结果逐点比较。
extern "C" void convolutionColumnCPU(float *h_Dst, float *h_Src, float *h_Kernel, int imageW, int imageH, int kernelR);

////////////////////////////////////////////////////////////////////////////////
// GPU convolution
////////////////////////////////////////////////////////////////////////////////
// 下面三个函数本身都由 CPU 调用。先把 17 个 float 从主机复制到设备常量符号 c_Kernel。
// 后面两个启动函数无需再传权重指针。GPU 在编译时就知道半径和系数表长度。
extern "C" void setConvolutionKernel(float *h_Kernel);

// d_ 开头的指针来自 main 的 cudaMalloc。行卷积从 d_Input 读，写满 d_Buffer。
extern "C" void convolutionRowsGPU(float *d_Dst, float *d_Src, int imageW, int imageH);

// 列卷积从 d_Buffer 读，写满 d_Output。两遍都要保留邻居的输入值，因此使用独立的源和目标。
// 分配与释放由调用者负责，启动函数返回时 GPU 仍可能在执行。
extern "C" void convolutionColumnsGPU(float *d_Dst, float *d_Src, int imageW, int imageH);

#endif

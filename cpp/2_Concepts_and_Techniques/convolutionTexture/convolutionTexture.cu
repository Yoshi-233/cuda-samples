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

/*
 * 建议先读 convolutionRowsGPU 和 convolutionRowsKernel 里的 #else 普通循环，
 * 再回来看默认选中的卷积模板。列核函数只需对照输入资源和偏移方向的变化。
 * 同目录 convolutionTexture.html 可以切换两次卷积之间的复制、纹素中心和三种边界策略。
 *
 * 上一例每线程写 8 个结果，整块协作把邻域搬进共享内存。这里每个有效线程写 1 个结果。
 * 类比片段着色器，先从自己的输出坐标构造一串采样坐标，再把取出的值乘上对应权重。
 * 相邻线程的窗口有 16 个像素重叠，纹理缓存有机会复用这部分数据，命中情况由硬件决定。
 */

#include <helper_cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "convolutionTexture_common.h"

////////////////////////////////////////////////////////////////////////////////
// GPU-specific defines
////////////////////////////////////////////////////////////////////////////////
// Maps to a single instruction on G8x / G9x / G10x
// 旧架构的优化写法。__mul24 对两个操作数的低 24 位做有符号乘法，使用乘积的低 32 位。
// 本例的块号、图像尺寸和下标都很小，可直接按 a*b+c 手算。宏名不保证今天的编译器只生成一条指令。
#define IMAD(a, b, c) (__mul24((a), (b)) + (c))

// Use unrolled innermost convolution loop
// 预处理阶段选分支。设为 1 时使用模板，设为 0 时编译下方两个 #else 循环，运行时不需要再判断。
#define UNROLL_INNER 1

// Round a / b to nearest higher integer value
// 按正整数向上取整。宽 3072 除以 16 恰好是 192，若宽为 3073 则需 193 个块，末块只有一列有效。
inline int iDivUp(int a, int b) { return (a % b != 0) ? (a / b + 1) : (a / b); }

// Align a to nearest higher multiple of b
// iAlignUp 返回补齐后的长度。例如 3073 补齐为 3088。下方求块数用 iDivUp，没有调用这个函数。
inline int iAlignUp(int a, int b) { return (a % b != 0) ? (a - a % b + b) : a; }

////////////////////////////////////////////////////////////////////////////////
// Convolution kernel and input array storage
////////////////////////////////////////////////////////////////////////////////
// 一维卷积核系数与纹理图像分开存。warp 中各线程读取不同位置的纹素，却能在同一步读取同一常量地址。
__constant__ float c_Kernel[KERNEL_LENGTH];

extern "C" void setConvolutionKernel(float *h_Kernel)
{
    // CPU 在 main 中调用一次，默认从主机起始位置拷入 KERNEL_LENGTH×4=68 字节。
    // cudaMemcpyToSymbol 返回 cudaError_t，原例的 void 封装未检查它。设备常量符号无需单独 cudaFree。
    cudaMemcpyToSymbol(c_Kernel, h_Kernel, KERNEL_LENGTH * sizeof(float));
}

////////////////////////////////////////////////////////////////////////////////
// Loop unrolling templates, needed for best performance
////////////////////////////////////////////////////////////////////////////////
/*
 * 先把普通循环里的偏移 k 和模板参数 i 对上。半径 R=8，这里 i 是系数下标。
 *   普通循环    k 从 -8 增加到 +8     每项读取位置 x+k       系数 K[8-k]
 *   模板链      i 从 16 递减到  0     每项读取位置 x+(8-i)   系数 K[i]
 * 只要令 i=8-k，两个表达式就使用相同的输入和系数。以 (782.5,132.5) 为中心展开几层。
 *
 *   convolutionRow<16>    取第 774 列的 15 × K[16]，再加 convolutionRow<15> 的结果
 *   convolutionRow<15>    取第 775 列的 13 × K[15]，再加 convolutionRow<14> 的结果
 *          ...
 *   convolutionRow< 8>    取第 782 列的 13 × K[ 8]，再加 convolutionRow< 7> 的结果
 *          ...
 *   convolutionRow< 0>    取第 790 列的  8 × K[ 0]，再加 convolutionRow<-1> 的结果
 *
 * 模板参数在编译时确定，每次实例化把 i 减 1。所有项都由同一个线程计算，边界检查由纹理寻址处理。
 * 模板可让编译器看到固定的采样偏移，作用类似上一例的循环展开。实际生成哪些指令仍取决于编译器。
 * 表达式的加法分组和 for 循环的逐项累加可能不同，一般浮点数不保证每一位都相同。
 */
template <int i> __device__ float convolutionRow(float x, float y, cudaTextureObject_t texSrc)
{
    return tex2D<float>(texSrc, x + (float)(KERNEL_RADIUS - i), y) * c_Kernel[i] + convolutionRow<i - 1>(x, y, texSrc);
}

// 显式特化终止递归。i=0 仍要读取最右端，i=-1 才直接返回 0，既不采样也不读 K[-1]。
template <> __device__ float convolutionRow<-1>(float x, float y, cudaTextureObject_t texSrc) { return 0; }

// 同样展开 17 项。列方向保持 x 不动，沿 y 从上到下取样。此时 texSrc 已经能读到行卷积产生的中间图。
template <int i> __device__ float convolutionColumn(float x, float y, cudaTextureObject_t texSrc)
{
    return tex2D<float>(texSrc, x, y + (float)(KERNEL_RADIUS - i)) * c_Kernel[i]
         + convolutionColumn<i - 1>(x, y, texSrc);
}

// 给最下端的有效项加 0，结束列模板链。
template <> __device__ float convolutionColumn<-1>(float x, float y, cudaTextureObject_t texSrc) { return 0; }

////////////////////////////////////////////////////////////////////////////////
// Row convolution filter
////////////////////////////////////////////////////////////////////////////////
// 这次启动时，texSrc 从二维 CUDA 数组 a_Src 取原图，d_Dst 指向独立的线性显存 d_Output。
__global__ void convolutionRowsKernel(float *d_Dst, int imageW, int imageH, cudaTextureObject_t texSrc)
{
    // 坐标从 0 开始。每个有效线程负责一个像素。对块 (48,11) 的线程 (14,0) 代入下式。
    // ix=16×48+14=782，iy=12×11+0=132。下面的全局写入用整数下标，纹理采样用浮点坐标。
    const int   ix = IMAD(blockDim.x, blockIdx.x, threadIdx.x);
    const int   iy = IMAD(blockDim.y, blockIdx.y, threadIdx.y);
    /*
     * 非归一化的线性过滤可按先减 0.5、再依小数部分在相邻纹素间插值来理解。
     * 原图上这个点周围的 4 个纹素实测如下。
     *
     *                      列 781       列 782
     *          行 131         6            5
     *          行 132         2           13
     *
     * 传 (782,132)，两轴各在相邻纹素的中点，返回 (6+5+2+13)/4=6.5。
     * 传 (782.5,132.5)，正好落在 (782,132) 的中心，只取 13。再加整数 k 仍位于邻居的中心。
     * 过滤模式决定一次采样如何得到值，下面的 17 项卷积权重仍需分别相乘再求和。
     */
    const float x  = (float)ix + 0.5f;
    const float y  = (float)iy + 0.5f;

    // 这里保护的是输出地址。向上取整时，最右或最下的块可能有线程落在图像外。
    // 合法输出需要的邻居仍可能越界，交给 texSrc 的寻址规则处理。两种越界各有自己的处理位置。
    if (ix >= imageW || iy >= imageH) {
        return;
    }

    // 这个线程的 17 次采样都来自本次启动期间不被写入的数组。线程间没有交换临时数据，无需块内屏障。
    float sum = 0;

#if (UNROLL_INNER)
    // 默认实际走这里，2×8=16。模板从系数下标 16 一直取到 0，共 17 个有效项。
    sum = convolutionRow<2 * KERNEL_RADIUS>(x, y, texSrc);
#else

    /*
     * 直接读循环更容易看出卷积的含义。以 ix=782 为例，固定 y=132.5，x+k 从 774.5 增到 790.5。
     *     k       -8  -7  -6  -5  -4  -3  -2  -1    0   1   2   3   4   5   6   7   8
     *   原图      15  13  15  11  15   4   0   2   13   4   4   2  14   0   5   0   8
     *   K[8-k]     4   5   3   0  12  13  14  13   10   9   9   3   5   5  14   5  11
     *   乘积      60  65  45   0 180  52   0  26  130  36  36   6  70   0  70   0  88
     * 左八项 428，中心 130，右八项 306，和为 864。
     *
     * 再看左边缘的 ix=3。k=-8 时调用 tex2D(texSrc,-4.5,132.5)。main 请求 Wrap，
     * 但 normalizedCoords=false 时实际会夹到第 0 列，得到 4。详见 _gold.cpp 里逐项比较的 736。
     */
    for (int k = -KERNEL_RADIUS; k <= KERNEL_RADIUS; k++) {
        sum += tex2D<float>(texSrc, x + (float)k, y) * c_Kernel[KERNEL_RADIUS - k];
    }

#endif

    // 132×3072+782=406286，故写回 d_Output[406286]=864。此时再从 texSrc 采样原位置，仍会得到 13。
    d_Dst[IMAD(iy, imageW, ix)] = sum;
}

// 这是 CPU 调用的行卷积启动函数。a_Src 在 main 里已通过资源描述符关联到 texSrc。
// 本函数没有重新绑定资源，单改 a_Src 这个形参也不会改变 texSrc 指向的数组。
extern "C" void convolutionRowsGPU(float *d_Dst, cudaArray *a_Src, int imageW, int imageH, cudaTextureObject_t texSrc)
{
    // 一个块 16×12=192 个线程。网格 (192,128)，本图恰好整除，共有 4,718,592 个有效输出。
    dim3 threads(16, 12);
    dim3 blocks(iDivUp(imageW, threads.x), iDivUp(imageH, threads.y));

    // 传入输出指针、图像宽高和纹理句柄，按默认流启动。这里没有动态共享内存。
    convolutionRowsKernel<<<blocks, threads>>>(d_Dst, imageW, imageH, texSrc);
    // 立即检查启动错误。等 GPU 工作全部完成的操作位于 main 的计时代码中。
    getLastCudaError("convolutionRowsKernel() execution failed\n");
}

////////////////////////////////////////////////////////////////////////////////
// Column convolution filter
////////////////////////////////////////////////////////////////////////////////
// main 已把整张 d_Output 复制到 a_Src。仍用原 texSrc 读取，采样到的值换成了横向中间结果。
__global__ void convolutionColumnsKernel(float *d_Dst, int imageW, int imageH, cudaTextureObject_t texSrc)
{
    // 网格与块形状沿用第一遍，所以 (782,132) 仍由块 (48,11) 的线程 (14,0) 处理。
    // 两次启动各有独立的线程与局部变量。跨核函数保留的是设备存储中的内容。
    const int   ix = IMAD(blockDim.x, blockIdx.x, threadIdx.x);
    const int   iy = IMAD(blockDim.y, blockIdx.y, threadIdx.y);
    const float x  = (float)ix + 0.5f;
    const float y  = (float)iy + 0.5f;

    // 对最后一块的无效输出提前返回。合法输出的上下边缘由纹理对象的第二维地址模式处理。
    if (ix >= imageW || iy >= imageH) {
        return;
    }

    float sum = 0;

#if (UNROLL_INNER)
    // i=16 对应上方第 8 个邻居，i=8 对应中心，i=0 对应下方第 8 个邻居。
    sum = convolutionColumn<2 * KERNEL_RADIUS>(x, y, texSrc);
#else

    /*
     * x 固定为 782.5，y+k 从 124.5 走到 140.5。下表各项按从上到下的顺序排列。
     *   上八项   1286   822   878   872   916  1262   971  1280    分别乘 K[16]～K[9]，共 69520
     *   中心      864                                              乘 K[8]=10，得到 8640
     *   下八项    794  1178  1115   874   911  1150  1214  1046    分别乘 K[7]～K[0]，共 63694
     * 在图像上移动一行，采样坐标加 1 即可。数组的物理布局交给纹理硬件处理。
     * CPU 对照用线性指针读取同一列时，行号加 1 对应下标增加 imageW 个 float。
     */
    for (int k = -KERNEL_RADIUS; k <= KERNEL_RADIUS; k++) {
        sum += tex2D<float>(texSrc, x, y + (float)k) * c_Kernel[KERNEL_RADIUS - k];
    }

#endif

    // 同一个线性下标 406286 现在写入 69520+8640+63694=141854。中间图已在 a_Src 中，可覆盖 d_Output。
    d_Dst[IMAD(iy, imageW, ix)] = sum;
}

extern "C" void
convolutionColumnsGPU(float *d_Dst, cudaArray *a_Src, int imageW, int imageH, cudaTextureObject_t texSrc)
{
    // 每线程独立计算一个输出。沿列取样只改变邻域的方向，输出的行优先存储和线程布局都不变。
    dim3 threads(16, 12);
    dim3 blocks(iDivUp(imageW, threads.x), iDivUp(imageH, threads.y));

    // 主机返回后可继续提交下一轮列卷积。10 次都读取同一张中间图，最终由 main 同步、回读并校验。
    convolutionColumnsKernel<<<blocks, threads>>>(d_Dst, imageW, imageH, texSrc);
    getLastCudaError("convolutionColumnsKernel() execution failed\n");
}

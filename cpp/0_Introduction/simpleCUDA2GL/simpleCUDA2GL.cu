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

// Utilities and system includes

#include <helper_cuda.h>

/*
 * 从 main.cpp 的 generateCUDAImage() 跳到本文件末尾的 launch_cudaProcess，再往上读 cudaProcess。
 * 这一帧没有输入图片。每个线程只根据自己负责的像素坐标生成颜色，写出一个 32 位整数。
 * g_odata 指向映射后的 PBO 或 cudaMalloc 分配的线性显存。两个分支使用同一个核函数。
 * 在仓库根目录打开 notes/diagrams/simpleCUDA2GL.html，可切换坐标、显示路径和 UV 方向。
 */

// clamp x to range [a, b]
__device__ float clamp(float x, float a, float b) { return max(a, min(b, x)); }

__device__ int clamp(int x, int a, int b) { return max(a, min(b, x)); }

// convert floating point rgb color to 8-bit integer
// 三个参数都是 0～255 尺度。先把超范围的值限制在边界，再用 int 截去小数部分。
__device__ int rgbToInt(float r, float g, float b)
{
    r = clamp(r, 0.0f, 255.0f);
    g = clamp(g, 0.0f, 255.0f);
    b = clamp(b, 0.0f, 255.0f);
    // 每个通道占 8 位，移到互不重叠的位置后按位或。整数从高位到低位写成 0x00BBGGRR。
    // 小端内存从低地址到高地址依次是 R、G、B、0。GL 按四个字节读，最高字节成为 Alpha。
    return (int(b) << 16) | (int(g) << 8) | int(r);
}

__global__ void cudaProcess(unsigned int *g_odata, int imgw)
{
    // 这里只声明了动态共享内存，下面没有读写 sdata。调用处传 0 字节即可。
    extern __shared__ uchar4 sdata[];

    // 坐标从 0 开始。跟踪块 (2, 0) 中的线程 (5, 10)，块宽高 bw、bh 都是 16。
    // 列下标 x = 2 × 16 + 5 = 37，行下标 y = 0 × 16 + 10 = 10。
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bw = blockDim.x;
    int bh = blockDim.y;
    int x  = blockIdx.x * bw + tx;
    int y  = blockIdx.y * bh + ty;

    /*
     * 为什么是 32 × 32 的色块？0x20 = 32，只检查坐标的第 5 位（最低位编号为 0）。
     *   37 = 0010 0101，和 0010 0000 按位与得到 32，条件为真，c4.x = 100。
     *   10 = 0000 1010，和 0010 0000 按位与得到  0，条件为假，c4.z = 0。
     * 坐标 0～31 时这一位为 0，32～63 为 1，64～95 又为 0。每隔 32 个像素切换一次，
     * 每 64 个像素重复。一个色块恰好覆盖 2 × 2 个线程块，颜色周期由掩码决定。
     *
     * uchar4 的 x、y、z、w 各占 1 字节。看下一行实参顺序，c4.z 给红色，c4.x 给蓝色。
     *   横坐标 x 控制蓝色，纵坐标 y 控制红色。绿色恒为 0，打包时不使用 c4.w。
     *   (10, 42) 红    (37, 42) 紫       对应窗口左下方的四格，y 向上增大。
     *   (10, 10) 黑    (37, 10) 蓝
     */
    uchar4 c4             = make_uchar4((x & 0x20) ? 100 : 0, 0, (y & 0x20) ? 100 : 0, 0);
    // (37, 10) 得到 c4 = (100, 0, 0, 0)，调用 rgbToInt(0, 0, 100) 得到 0x00640000。
    // imgw 是每行的像素数。下标 10 × 512 + 37 = 5157，起始字节偏移 5157 × 4 = 20628。
    // 这四个字节是十六进制 00 00 64 00，即 RGBA (0, 0, 100, 0)。本例未开启 Alpha 混合。
    // 每个线程只写自己的像素，无需块内同步。默认网格正好覆盖 512 × 512 个像素。
    g_odata[y * imgw + x] = rgbToInt(c4.z, c4.y, c4.x);
}

// CPU 函数。extern "C" 让这里的定义与 main.cpp 的声明使用一致的 C 链接名。
// 第三个启动参数 sbytes 是每块额外的共享内存字节数。省略第四个参数表示使用默认流。
// 核函数提交后 CPU 就可以返回 generateCUDAImage()，后续读写顺序由流和图形资源映射保证。
extern "C" void launch_cudaProcess(dim3 grid, dim3 block, int sbytes, unsigned int *g_odata, int imgw)
{
    cudaProcess<<<grid, block, sbytes>>>(g_odata, imgw);
}

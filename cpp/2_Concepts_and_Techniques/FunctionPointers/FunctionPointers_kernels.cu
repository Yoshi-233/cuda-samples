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

#include <cooperative_groups.h>
#include <stdio.h>
#include <stdlib.h>

namespace cg = cooperative_groups;

#include <helper_cuda.h>

#include "FunctionPointers_kernels.h"

/*
 * 第一次读可以先跳到文件末尾的 sobelFilter。它在 CPU 上根据 I / T / S 选择核函数。
 * 先看 T 路径的 SobelTex，弄清楚一个像素如何连续经过两个函数，再看 S 路径的 SobelShared。
 * 同目录 FunctionPointers.html 可以切换 B / P 按键，对照两条路径如何写出同一个像素。
 *
 * 把函数表和图像分开看。setupTexture 上传一次输入图，setupFunctionTables 排列好函数地址。
 * 每次启动核函数只需传入纹理句柄、输出地址和本帧选项。按键不会重新编译 GPU 函数。
 */
// Texture object for reading image
// array 保存输入图，tex 描述如何读取它。LocalBlock 由每个 CUDA 线程块独享，
// 虽然声明写在函数外，各个块仍有各自的动态共享内存，字节数见 SobelShared 的启动参数。
cudaTextureObject_t             tex;
extern __shared__ unsigned char LocalBlock[];
static cudaArray               *array = NULL;

// 邻域半径为 1，边长为 2 × 1 + 1 = 3。中心像素周围各多读一行和一列。
#define RADIUS 1

// pixel value used for thresholding function,
// works well with sample image 'teapot512'
#define THRESHOLD 150.0f

#ifdef FIXED_BLOCKWIDTH
#define BlockWidth  80
#define SharedPitch 384
#endif

// A function pointer can be declared explicitly like this line:
//__device__ unsigned char (*pointFunction)(unsigned char, float ) = NULL;
// or by using typedef's like below:

/*
 * 把 (*blockFunction_t) 读成“指向函数的指针类型”。括号里的星号决定了它是指针。
 * 函数接收按行排列的 9 个灰度值和 1 个亮度系数，返回一个 unsigned char。
 * ComputeSobel 和 ComputeBox 的形参列表一致，所以同一个调用点能切换两种算法。
 *
 * 以输入茶壶图的 (x, y) = (391, 66) 为中心，行列从 0 开始，下面是实际输入。
 *                x=390   391   392             缩写                  局部变量
 * y=65              5      5     6            ul um ur             pix00 pix01 pix02
 * y=66             55     54    55            ml mm mr             pix10 pix11 pix12
 * y=67             56     55    55            ll lm lr             pix20 pix21 pix22
 * 第一个字母 u / m / l 代表上、中、下三行，第二个字母 l / m / r 代表左、中、右三列。
 */
typedef unsigned char (*blockFunction_t)(unsigned char,
                                         unsigned char,
                                         unsigned char,
                                         unsigned char,
                                         unsigned char,
                                         unsigned char,
                                         unsigned char,
                                         unsigned char,
                                         unsigned char,
                                         float);

// 第二类函数只读上一步算出的一个灰度和阈值，返回处理后的灰度。两类指针签名不同，不能混用。
typedef unsigned char (*pointFunction_t)(unsigned char, float);

// 这是文件作用域的设备变量，SobelShared 会向它写入所选函数地址。所有块都能访问同一份变量。
// 本例一次启动只传一个 blockOperation，各线程会写同一个值。相同的值并不能消除并发写入的竞争。
// 若要让线程各自保存选中的地址，可以用局部变量。SobelTex 直接查表调用，无需这个中转。
__device__ blockFunction_t blockFunction;

__device__ unsigned char ComputeSobel(unsigned char ul, // upper left
                                      unsigned char um, // upper middle
                                      unsigned char ur, // upper right
                                      unsigned char ml, // middle left
                                      unsigned char mm, // middle (unused)
                                      unsigned char mr, // middle right
                                      unsigned char ll, // lower left
                                      unsigned char lm, // lower middle
                                      unsigned char lr, // lower right
                                      float         fScale)
{
    // 左右两列各按 1、2、1 加权，再做右减左，得到水平方向的灰度变化。
    // 右列 6 + 2×55 + 55 = 171，左列 5 + 2×55 + 56 = 171，所以 Horz = 0。
    short Horz = ur + 2 * mr + lr - ul - 2 * ml - ll;
    // 竖直方向做上减下。上行 5 + 2×5 + 6 = 21，下行 56 + 2×55 + 55 = 221，所以 Vert = -200。
    // 中心 mm 虽为 54，但在两个方向的权重都是 0。这里的亮度跳变主要发生在上下两行之间。
    short Vert = ul + 2 * um + ur - ll - 2 * lm - lr;
    // 取两个方向的绝对值再相加，避免正负抵消。fScale = 1 时得到 200。
    // 先转为 short，再限制到灰度范围 [0,255]。强边缘超过 255 时输出白色，避免直接转字节回绕。
    short Sum  = (short)(fScale * (abs((int)Horz) + abs((int)Vert)));
    return (unsigned char)((Sum < 0) ? 0 : ((Sum > 255) ? 255 : Sum));
}

// define a function pointer and initialize to NULL
// 这段演示不用 typedef 时怎样显式声明函数指针。实际填表用的是下面三个初始化过的 pCompute* 符号。
__device__ unsigned char (*varFunction)(unsigned char,
                                        unsigned char,
                                        unsigned char,
                                        unsigned char,
                                        unsigned char,
                                        unsigned char,
                                        unsigned char,
                                        unsigned char,
                                        unsigned char,
                                        float x) = NULL;

__device__ unsigned char ComputeBox(unsigned char ul, // upper left
                                    unsigned char um, // upper middle
                                    unsigned char ur, // upper right
                                    unsigned char ml, // middle left
                                    unsigned char mm, // middle...middle
                                    unsigned char mr, // middle right
                                    unsigned char ll, // lower left
                                    unsigned char lm, // lower middle
                                    unsigned char lr, // lower right
                                    float         fscale)
{
    // 同样的九个参数，这次中心 54 也参与计算。三行分别合计 16、164、166，总和 346。
    // 两个整数做除法，346 / 9 先截去余数得到 38，再乘 fscale。先求均值、后调亮度的顺序会影响舍入。
    short Sum = (short)(ul + um + ur + ml + mm + mr + ll + lm + lr) / 9;
    Sum *= fscale;
    return (unsigned char)((Sum < 0) ? 0 : ((Sum > 255) ? 255 : Sum));
}
// 进入此函数时，in 已经是上一个函数的返回值。门限设为 150 时，200 变为 255，38 变为 0。
// 条件是严格大于，恰好 150 也输出 0。若主机传入 NULL，核函数直接跳过这一步。
__device__ unsigned char Threshold(unsigned char in, float thresh)
{
    if (in > thresh) {
        return 0xFF;
    }
    else {
        return 0;
    }
}

// Declare function tables, one for the point function chosen, one for the
// block function chosen.  The number of entries is determined by the
// enum in FunctionPointers_kernels.h
// 这两张表放在设备端，数组元素是设备函数指针。下方 setupFunctionTables 确定各下标的含义。
// 本例只在核函数里查第一张表。第二张虽也拷到设备上，调用时直接用主机选好的指针参数。
__device__ blockFunction_t blockFunction_table[LAST_BLOCK_FILTER];
__device__ pointFunction_t pointFunction_table[LAST_POINT_FILTER];

// Declare device side function pointers.  We retrieve them later with
// cudaMemcpyFromSymbol to set our function tables above in some
// particular order specified at runtime.
// 例如 ComputeSobel 是设备函数，pComputeSobel 是设备上保存它的入口地址的变量。
// 这样主机可以按符号读取变量里的值。拷贝的大小等于一个指针的大小，函数代码仍在 GPU 上。
__device__ blockFunction_t pComputeSobel     = ComputeSobel;
__device__ blockFunction_t pComputeBox       = ComputeBox;
__device__ pointFunction_t pComputeThreshold = Threshold;

// Allocate host side tables to mirror the device side, and later, we
// fill these tables with the function pointers.  This lets us send
// the pointers to the kernel on invocation, as a method of choosing
// which function to run.
// h_ 表示数组本身放在主机。里面的指针仍然指向设备代码，CPU 可以保存、选择、传回，却不能直接调用。
blockFunction_t h_blockFunction_table[2];
pointFunction_t h_pointFunction_table[2];

// Perform a filter operation on the data, using shared memory
// The actual operation performed is
// determined by the function pointer "blockFunction" and selected
// by the integer argument "blockOperation" and has access
// to an apron around the current pixel being processed.
// Following the block operation, a per-pixel operation,
// pointed to by pPointFunction is performed before the final
// pixel is produced.
/*
 * S 路径也从纹理读输入，先合作搬到共享内存，再在块里反复取用。
 * 用一个具体线程对照 T 路径。输入 512×512，块 (1, 16)，线程 (1, 2)。
 *
 * 行号 v = 16×4 + 2 = 66。块的起始列 u = 4×1×80 = 320，暂时按像素计。
 * 线程 x 从 1 起，每次加 16，依次处理 ib = 1、17、33、49、65 这五组。
 * 取 ib = 17，第一列是 320 + 4×17 = 388，四个输出为第 388、389、390、391 列。
 * 其中 out.w 就是要跟踪的 (391, 66)。这里的 uchar4 装的是四个灰度像素。
 */
__global__ void SobelShared(uchar4        *pSobelOriginal,
                            unsigned short SobelPitch,
#ifndef FIXED_BLOCKWIDTH
                            short BlockWidth,
                            short SharedPitch,
#endif
                            short               w,
                            short               h,
                            float               fScale,
                            int                 blockOperation,
                            pointFunction_t     pPointFunction,
                            cudaTextureObject_t tex)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    short            u   = 4 * blockIdx.x * BlockWidth;
    short            v   = blockIdx.y * blockDim.y + threadIdx.y;
    short            ib;

    // SharedPitch 表示共享内存中相邻行首相差多少字节。本线程起点 2×384 = 768。
    // 搬入时把整个区域向左、向上各扩一格，覆盖边缘像素求 3×3 时要读的邻居。
    int SharedIdx = threadIdx.y * SharedPitch;

    // 一行分 82 组，每组读 4 个字节。16 个 x 线程错开起点，步长 16，共同覆盖 0～81 组。
    // 本线程 ib=17 时，将原图第 65 行、第 387～390 列写进 LocalBlock[836..839]。
    // 相邻线程 x=2 负责 ib=18，继续写入第 391～394 列。后面算 out.w 时会读到它搬来的数据。
    for (ib = threadIdx.x; ib < BlockWidth + 2 * RADIUS; ib += blockDim.x) {
        LocalBlock[SharedIdx + 4 * ib + 0] =
            tex2D<unsigned char>(tex, (float)(u + 4 * ib - RADIUS + 0), (float)(v - RADIUS));
        LocalBlock[SharedIdx + 4 * ib + 1] =
            tex2D<unsigned char>(tex, (float)(u + 4 * ib - RADIUS + 1), (float)(v - RADIUS));
        LocalBlock[SharedIdx + 4 * ib + 2] =
            tex2D<unsigned char>(tex, (float)(u + 4 * ib - RADIUS + 2), (float)(v - RADIUS));
        LocalBlock[SharedIdx + 4 * ib + 3] =
            tex2D<unsigned char>(tex, (float)(u + 4 * ib - RADIUS + 3), (float)(v - RADIUS));
    }

    // 块 (1,16) 要写第 64～67 行，计算时需要第 63～68 行，共 6 行输入。
    // 上面的 ty=0、1、2、3 已搬原图第 63～66 行，下面再由 ty=0、1 补第 67、68 行。
    // 它们写到共享内存第 4、5 行，所以和先前搬入的四行互不覆盖。
    if (threadIdx.y < RADIUS * 2) {
        //
        // copy trailing RADIUS*2 rows of pixels into shared
        //
        SharedIdx = (blockDim.y + threadIdx.y) * SharedPitch;

        for (ib = threadIdx.x; ib < BlockWidth + 2 * RADIUS; ib += blockDim.x) {
            LocalBlock[SharedIdx + 4 * ib + 0] =
                tex2D<unsigned char>(tex, (float)(u + 4 * ib - RADIUS + 0), (float)(v + blockDim.y - RADIUS));
            LocalBlock[SharedIdx + 4 * ib + 1] =
                tex2D<unsigned char>(tex, (float)(u + 4 * ib - RADIUS + 1), (float)(v + blockDim.y - RADIUS));
            LocalBlock[SharedIdx + 4 * ib + 2] =
                tex2D<unsigned char>(tex, (float)(u + 4 * ib - RADIUS + 2), (float)(v + blockDim.y - RADIUS));
            LocalBlock[SharedIdx + 4 * ib + 3] =
                tex2D<unsigned char>(tex, (float)(u + 4 * ib - RADIUS + 3), (float)(v + blockDim.y - RADIUS));
        }
    }

    // 这里等本块全部 64 个线程完成搬运。线程 (1,2) 要读原图第 65～67 行，还要读 x=2
    // 搬进来的列。自己写完不能说明邻居已写完，所以要在所有线程都能走到的位置同步。
    cg::sync(cta);

    // u 的单位从像素换成四像素一组，320 >> 2 得 80。先把首地址转为 char * 再加
    // v * SobelPitch，按字节跨过 66×512 个字节。到达行首后才转为 uchar4 *，下标每加 1 前进 4 字节。
    u >>= 2; // index as uchar4 from here
    uchar4 *pSobel = (uchar4 *)(((char *)pSobelOriginal) + v * SobelPitch);
    // 有的线程刚才补过末尾两行，这里统一恢复到各自计算输出时需要的第一行。
    SharedIdx      = threadIdx.y * SharedPitch;

    // 和 SobelTex 选择同一个邻域函数。这里先把选中的地址写进文件开头声明的设备变量。
    blockFunction = blockFunction_table[blockOperation];

    // 搬入时额外多读的两组只用来提供邻域，这里只循环 80 个输出组。图像右侧部分组会被写回条件挡住。
    for (ib = threadIdx.x; ib < BlockWidth; ib += blockDim.x) {
        uchar4 out;

        // 本线程 ib=17，起始下标 768 + 4×17 = 836。每跨一行加 384，每跨一列加 1。
        // 第一次取三行三列，即原图第 65～67 行、第 387～389 列，算中心列 388 的 out.x。
        unsigned char pix00 = LocalBlock[SharedIdx + 4 * ib + 0 * SharedPitch + 0];
        unsigned char pix01 = LocalBlock[SharedIdx + 4 * ib + 0 * SharedPitch + 1];
        unsigned char pix02 = LocalBlock[SharedIdx + 4 * ib + 0 * SharedPitch + 2];
        unsigned char pix10 = LocalBlock[SharedIdx + 4 * ib + 1 * SharedPitch + 0];
        unsigned char pix11 = LocalBlock[SharedIdx + 4 * ib + 1 * SharedPitch + 1];
        unsigned char pix12 = LocalBlock[SharedIdx + 4 * ib + 1 * SharedPitch + 2];
        unsigned char pix20 = LocalBlock[SharedIdx + 4 * ib + 2 * SharedPitch + 0];
        unsigned char pix21 = LocalBlock[SharedIdx + 4 * ib + 2 * SharedPitch + 1];
        unsigned char pix22 = LocalBlock[SharedIdx + 4 * ib + 2 * SharedPitch + 2];

        out.x = (*blockFunction)(pix00, pix01, pix02, pix10, pix11, pix12, pix20, pix21, pix22, fScale);

        // 中心右移到 389，保留 388、389，原先存 387 的 pix00/10/20 改存新列 390。
        // 看下面传参顺序，每行按 01、02、00 这样的次序传进去，恰好恢复从左到右的顺序。
        pix00 = LocalBlock[SharedIdx + 4 * ib + 0 * SharedPitch + 3];
        pix10 = LocalBlock[SharedIdx + 4 * ib + 1 * SharedPitch + 3];
        pix20 = LocalBlock[SharedIdx + 4 * ib + 2 * SharedPitch + 3];
        out.y = (*blockFunction)(pix01, pix02, pix00, pix11, pix12, pix10, pix21, pix22, pix20, fScale);

        // 再右移到 390，保留 389、390，覆盖最旧的 388，补入 391。第一行改按 02、00、01 传参。
        pix01 = LocalBlock[SharedIdx + 4 * ib + 0 * SharedPitch + 4];
        pix11 = LocalBlock[SharedIdx + 4 * ib + 1 * SharedPitch + 4];
        pix21 = LocalBlock[SharedIdx + 4 * ib + 2 * SharedPitch + 4];
        out.z = (*blockFunction)(pix02, pix00, pix01, pix12, pix10, pix11, pix22, pix20, pix21, fScale);

        // 最后中心到 391，补入 392，顺序回到 00、01、02。此时九个值正是文件开头列出的 3×3。
        // 四个窗口若各自重读需要 4×9 个灰度值，这段代码从共享内存读 9 + 3×3 = 18 个就够了。
        pix02 = LocalBlock[SharedIdx + 4 * ib + 0 * SharedPitch + 5];
        pix12 = LocalBlock[SharedIdx + 4 * ib + 1 * SharedPitch + 5];
        pix22 = LocalBlock[SharedIdx + 4 * ib + 2 * SharedPitch + 5];
        out.w = (*blockFunction)(pix00, pix01, pix02, pix10, pix11, pix12, pix20, pix21, pix22, fScale);

        // 后处理只依赖每个结果本身，四个分量分别判断，不需要再读周围像素。
        if (pPointFunction != NULL) {
            out.x = (*pPointFunction)(out.x, THRESHOLD);
            out.y = (*pPointFunction)(out.y, THRESHOLD);
            out.z = (*pPointFunction)(out.z, THRESHOLD);
            out.w = (*pPointFunction)(out.w, THRESHOLD);
        }

        // 按组检查横向边界，按像素检查纵向边界。此处 80 + 17 = 97 < 512 / 4。
        // pSobel[97] 一次写四字节，对应行内偏移 388～391，out.w 落到整幅图的字节偏移 34183。
        if (u + ib < w / 4 && v < h) {
            pSobel[u + ib] = out;
        }
    }

    // 块内最后一次会合只涉及本块的线程。向 OpenGL 交还缓冲的顺序由主机端解除映射保证。
    cg::sync(cta);
}

// I 路径。一个块负责一行，线程从自己的列开始，每次跳过 blockDim.x 列。
// 只读取对应的一个纹素，乘亮度系数并限制范围。默认亮度下 (391, 66) 直接输出 54。
__global__ void
SobelCopyImage(Pixel *pSobelOriginal, unsigned int Pitch, int w, int h, float fscale, cudaTextureObject_t tex)
{
    unsigned char *pSobel = (unsigned char *)(((char *)pSobelOriginal) + blockIdx.x * Pitch);

    for (int i = threadIdx.x; i < w; i += blockDim.x) {
        pSobel[i] = min(max((tex2D<unsigned char>(tex, (float)i, (float)blockIdx.x) * fscale), 0.f), 255.f);
    }
}

// Perform block and pointer filtering using texture lookups.
// The block and point operations are determined by the
// input argument (see comment above for "SobelShared" function)
/*
 * T 路径最适合先读。每个输出像素都走三个步骤。
 *   取数       用 tex2D 读围绕 (i, blockIdx.x) 的 3×3 窗口。
 *   邻域操作   按整数 blockOperation 查 GPU 上的表，求边缘强度或平均值。
 *   单点操作   若主机传来的设备指针非空，就用它处理上一步的结果，再写到输出。
 * 两次函数调用都由当前 GPU 线程执行，中间的 tmp 是该线程自己的局部变量。
 */
__global__ void SobelTex(Pixel              *pSobelOriginal,
                         unsigned int        Pitch,
                         int                 w,
                         int                 h,
                         float               fScale,
                         int                 blockOperation,
                         pointFunction_t     pPointOperation,
                         cudaTextureObject_t tex)
{
    // 注意 blockIdx.x 在此处是行号。Pitch 按字节计，默认每行 512 字节。
    // 块 66 先把输出指针移到第 66 行开头，跳过 66×512 = 33792 字节。
    unsigned char *pSobel = (unsigned char *)(((char *)pSobelOriginal) + blockIdx.x * Pitch);
    unsigned char  tmp    = 0;

    // 块里只有 384 个线程。线程 7 处理 i=7 和 i=7+384=391，再加 384 就越过 512 了。
    // 线程 128 第二次的 i 已经是 512，因此只有线程 0～127 需要处理第二个像素。
    for (int i = threadIdx.x; i < w; i += blockDim.x) {
        // i=391 时，上行 y=65，中行 y=66，下行 y=67。每行的横坐标依次是 390、391、392。
        // tex2D 使用 (x,y)，而 pix 的两个数字按行、列编号。中间的 pix11 是灰度 54。
        unsigned char pix00 = tex2D<unsigned char>(tex, (float)i - 1, (float)blockIdx.x - 1);
        unsigned char pix01 = tex2D<unsigned char>(tex, (float)i + 0, (float)blockIdx.x - 1);
        unsigned char pix02 = tex2D<unsigned char>(tex, (float)i + 1, (float)blockIdx.x - 1);
        unsigned char pix10 = tex2D<unsigned char>(tex, (float)i - 1, (float)blockIdx.x + 0);
        unsigned char pix11 = tex2D<unsigned char>(tex, (float)i + 0, (float)blockIdx.x + 0);
        unsigned char pix12 = tex2D<unsigned char>(tex, (float)i + 1, (float)blockIdx.x + 0);
        unsigned char pix20 = tex2D<unsigned char>(tex, (float)i - 1, (float)blockIdx.x + 1);
        unsigned char pix21 = tex2D<unsigned char>(tex, (float)i + 0, (float)blockIdx.x + 1);
        unsigned char pix22 = tex2D<unsigned char>(tex, (float)i + 1, (float)blockIdx.x + 1);
        // 可拆开读成两步。先取 blockFunction_t f = blockFunction_table[blockOperation]，
        // 再执行 tmp = f(九个灰度值, fScale)。选择 0 得到 Sobel 的 200，选择 1 得到均值 38。
        tmp                 = (*(blockFunction_table[blockOperation]))(
            pix00, pix01, pix02, pix10, pix11, pix12, pix20, pix21, pix22, fScale);

        // 这里收到的已是设备函数地址，省掉在 GPU 上再查一次点操作表的步骤。
        // pointOp=1 时该地址为 NULL，保留 tmp。pointOp=0 时调用 Threshold，得到 255 或 0。
        if (pPointOperation != NULL) {
            tmp = (*pPointOperation)(tmp, 150.0);
        }

        // 加上此前算过的行首偏移，写入字节 33792 + 391 = 34183。每个线程写自己的列，
        // 相邻线程只有读输入时的邻域重叠，互相不依赖输出，这条路径无需块内同步。
        pSobel[i] = tmp;
    }
}

// 由 FunctionPointers.cpp 的 initializeData 在主机上调用。以下按默认的单通道 PGM 跟踪。
extern "C" void setupTexture(int iw, int ih, Pixel *data, int Bpp)
{
    cudaChannelFormatDesc desc;

    // Bpp 表示每个像素的字节数。1 选单个 8 位无符号分量，4 选四个 8 位分量。
    if (Bpp == 1) {
        desc = cudaCreateChannelDesc<unsigned char>();
    }
    else {
        desc = cudaCreateChannelDesc<uchar4>();
    }

    // cudaMallocArray 的宽高用元素数。cudaMemcpy2DToArray 的两处 iw * Bpp * sizeof(Pixel)
    // 分别是主机相邻行首的字节距离、每行实际复制的字节数。这里都是 512，复制 512 行。
    // 目标从 (0,0) 开始。同步拷贝返回后主机可以改写 pixels，不会改变设备数组中已有的图像。
    checkCudaErrors(cudaMallocArray(&array, &desc, iw, ih));
    checkCudaErrors(cudaMemcpy2DToArray(
        array, 0, 0, data, iw * Bpp * sizeof(Pixel), iw * Bpp * sizeof(Pixel), ih, cudaMemcpyHostToDevice));

    cudaResourceDesc texRes;
    memset(&texRes, 0, sizeof(cudaResourceDesc));

    // 资源描述决定“从哪读”，这里绑定刚分配并已填好的二维 CUDA 数组。
    texRes.resType         = cudaResourceTypeArray;
    texRes.res.array.array = array;

    // 纹理描述决定“怎样读”。清零后使用非归一化坐标、点采样，按原始元素类型返回。
    // 地址模式的零值是 Wrap，但非归一化坐标不支持 Wrap，实际退回 Clamp。
    // 例如左上角访问 (-1,-1) 会取 (0,0) 的灰度，因此 SobelTex 不用手写边界分支。
    cudaTextureDesc texDescr;
    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    // 返回的 tex 是纹理对象句柄，启动核函数时按值传入。创建句柄不需要再上传一次图像。
    checkCudaErrors(cudaCreateTextureObject(&tex, &texRes, &texDescr, NULL));
}

extern "C" void deleteTexture(void)
{
    // 这两个调用分别释放像素存储和销毁采样句柄。调用前要保证核函数已不再使用这份输入。
    checkCudaErrors(cudaFreeArray(array));
    checkCudaErrors(cudaDestroyTextureObject(tex));
}

// Copy the pointers from the function tables to the host side
/*
 * 函数地址如何走一遍 GPU → CPU → GPU
 *
 * 设备端指针变量       主机暂存表                    复制到设备的表
 * pComputeSobel   →   h_blockFunction_table[0]  →  blockFunction_table[0]
 * pComputeBox     →   h_blockFunction_table[1]  →  blockFunction_table[1]
 * pComputeThreshold → h_pointFunction_table[0]  →  pointFunction_table[0]
 * 主机直接填 NULL  →   h_pointFunction_table[1]  →  pointFunction_table[1]
 *
 * 这样安排是为了同时演示两种传参方式。主机能决定函数排列的顺序，GPU 能用编号查表。
 * 主机也可以自己挑一个设备地址当启动参数传入，下面的后处理就走这条路。
 */
void setupFunctionTables()
{
    // Dynamically assign the function table.
    // Copy the function pointers to their appropriate locations according to the
    // enum
    // 以第一行举例。第一个参数是主机数组第 0 格的地址，第二个参数指明设备符号，
    // 第三个参数只复制一个函数指针的字节数。默认从符号内偏移 0 开始，方向为设备到主机。
    checkCudaErrors(cudaMemcpyFromSymbol(&h_blockFunction_table[SOBEL_FILTER], pComputeSobel, sizeof(blockFunction_t)));
    checkCudaErrors(cudaMemcpyFromSymbol(&h_blockFunction_table[BOX_FILTER], pComputeBox, sizeof(blockFunction_t)));

    // do the same for the point function, where the 2nd function is NULL ("no-op"
    // filter, skipped in kernel code)
    checkCudaErrors(
        cudaMemcpyFromSymbol(&h_pointFunction_table[THRESHOLD_FILTER], pComputeThreshold, sizeof(pointFunction_t)));
    // 空指针本身就表示跳过，核函数先判空，所以这里不需要再写一个直接返回输入的设备函数。
    h_pointFunction_table[NULL_FILTER] = NULL;

    // now copy the function tables back to the device, so if we wish we can use
    // an index into the table to choose them
    // We have now set the order in the function table according to our enum.
    // 接下来每次复制整张表，方向为主机到设备。两个 LAST_* 目前恰好都是 2。
    // 数组是静态定义的，拷贝只填入已有空间，切换选项时也无需分配或释放表项。
    checkCudaErrors(
        cudaMemcpyToSymbol(blockFunction_table, h_blockFunction_table, sizeof(blockFunction_t) * LAST_BLOCK_FILTER));
    checkCudaErrors(
        cudaMemcpyToSymbol(pointFunction_table, h_pointFunction_table, sizeof(pointFunction_t) * LAST_POINT_FILTER));
}

// Wrapper for the __global__ call that sets up the texture and threads
// Below two methods for selecting the image processing function to run are
// shown.
// BlockOperation is an integer kernel argument used as an index into the
// blockFunction_table on the device side
// pPointOp is itself a function pointer passed as a kernel argument, retrieved
// from a host side copy of the function table
/*
 * CPU 上的统一入口。窗口 display 传映射的 PBO，自动测试 runAutoTest 传 d_result。
 * 两者都通过 odata 接收结果。tex 是读取原图的纹理句柄，odata 是写入结果的设备指针。
 * 例如选择 B 后 blockOperation=1，再开 P 使 pointOperation=0，GPU 先求均值再做阈值。
 * I、T、S 决定启动哪个核函数，B、P 决定 T 和 S 在里面调用什么设备函数。
 */
extern "C" void sobelFilter(Pixel                *odata,
                            int                   iw,
                            int                   ih,
                            enum SobelDisplayMode mode,
                            float                 fScale,
                            int                   blockOperation,
                            int                   pointOperation)
{
    // 点操作在 CPU 上查表，只传选好的设备指针。邻域操作保留整数编号，让 GPU 自己查表。
    // 虽然每种模式都会执行这行查表，SobelCopyImage 没有接收 pPointOp 或 blockOperation。
    pointFunction_t pPointOp = h_pointFunction_table[pointOperation];

    switch (mode) {
    case SOBELDISPLAY_IMAGE:
        // <<<ih, 384>>> 即 512 个块、每块 384 个线程。后面连续的两个 iw 分别是输出行跨度
        // 和图像像素宽度。本例每个灰度像素占 1 字节，两者数值才会相同。
        SobelCopyImage<<<ih, 384>>>(odata, iw, iw, ih, fScale, tex);
        break;

    case SOBELDISPLAY_SOBELTEX:
        // T 和 I 分工相同。此处多传了一个整数和一个指针，重点跟到 SobelTex 里的两次间接调用。
        SobelTex<<<ih, 384>>>(odata, iw, iw, ih, fScale, blockOperation, pPointOp, tex);
        break;

    case SOBELDISPLAY_SOBELSHARED: {
        // 16×4 = 64 个线程。每行的 16 个线程各算 5 组，每组 4 个灰度值，共 320 个输出像素。
        dim3 threads(16, 4);
#ifndef FIXED_BLOCKWIDTH
        int BlockWidth = 80; // must be divisible by 16 for coalescing
#endif
        // 横向向上取整得到 ceil(512/320) = 2 块，纵向 ceil(512/4) = 128 块。
        // 最后一块横向只剩 192 个有效像素，SobelShared 会检查写回下标。
        dim3 blocks =
            dim3(iw / (4 * BlockWidth) + (0 != iw % (4 * BlockWidth)), ih / threads.y + (0 != ih % threads.y));
        // 共享内存每行按 80 + 2×1 = 82 组准备，读取 82×4 = 328 个字节。
        // 实际覆盖 320 个输出的 3×3 窗口只需 322 列，整组搬运会多读。加 63 再清掉低 6 位，
        // 把行跨度向上取整到 64 的倍数，得到 SharedPitch = 384 字节。
        int SharedPitch = ~0x3f & (4 * (BlockWidth + 2 * RADIUS) + 0x3f);
        // 每块写 4 行，需要上下各 1 行输入，故每块动态共享内存为 384×6 = 2304 字节。
        int sharedMem   = SharedPitch * (threads.y + 2 * RADIUS);

        // for the shared kernel, width must be divisible by 4
        // 把低两位清零等于向下取整到 4 的倍数，512 保持不变。这个写法假设原图宽度适合四个一组，
        // 若换成非 4 倍数的宽度，就要另外处理行跨度和末尾像素，不能指望这句自动补齐。
        iw &= ~3;

        // 第三个启动参数以字节为单位，给本块的 LocalBlock 分配空间。没有写第四个参数，使用默认流。
        // 核函数按组把四个相邻灰度字节写入同一个输出缓冲，调用方仍按宽 512 的普通灰度图使用。
        SobelShared<<<blocks, threads, sharedMem>>>((uchar4 *)odata,
                                                    iw,
#ifndef FIXED_BLOCKWIDTH
                                                    BlockWidth,
                                                    SharedPitch,
#endif
                                                    iw,
                                                    ih,
                                                    fScale,
                                                    blockOperation,
                                                    pPointOp,
                                                    tex);
    } break;
    }
}

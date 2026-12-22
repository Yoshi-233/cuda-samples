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
 * 配合同目录 convolutionSeparable.html 阅读。main.cpp 调用本文件的三个主机入口。
 *   setConvolutionKernel     将一维系数表复制到 GPU，两个方向使用同一份权重。
 *   convolutionRowsGPU       调用行核函数，把 d_Input 变成 d_Buffer。
 *   convolutionColumnsGPU    调用列核函数，把 d_Buffer 变成 d_Output。
 *
 * 从 0 开始编号，x 表示列，y 表示行，tx 和 ty 分别代指 threadIdx.x 和 threadIdx.y。
 * 先按一个线程看它循环 8 次写到哪里，再固定一次循环看同一 warp 的 32 个线程访问什么地址。
 * 下文用示例在 T400 上生成的图像跟踪 (782,132)，由 13 得到 1158，再得到 170873。
 * 源码把 i 用在几个彼此独立的循环中。装载阶段 i 选择要搬的一组数据，
 * 计算阶段 i 选择要写的输出，内层 j 选择这个输出的第几个邻居。
 */

#include <assert.h>
#include <cooperative_groups.h>
#include <helper_cuda.h>

namespace cg = cooperative_groups;
#include "convolutionSeparable_common.h"

////////////////////////////////////////////////////////////////////////////////
// Convolution kernel storage
////////////////////////////////////////////////////////////////////////////////
// 此处 kernel 指卷积核的权重表。下面带 __global__ 的 kernel 才是 GPU 执行的函数。
// 同一 warp 的线程在同一个 j 上都读 c_Kernel[8-j]，适合常量缓存对同一地址的广播。
// 每个线程配对相乘的像素则随 tx、ty 改变，来自块内共享内存。
__constant__ float c_Kernel[KERNEL_LENGTH];

extern "C" void setConvolutionKernel(float *h_Kernel)
{
    // CPU 端的 h_Kernel 指向 17 个 float。默认从主机复制到设备符号的起始位置，共 68 字节。
    // 第一个实参直接写符号名。函数返回 cudaError_t，原例在这个 void 封装里没有检查该返回值。
    // 只要不更换权重，就可以跨越预热和 16 次计时迭代复用这次复制的结果。
    cudaMemcpyToSymbol(c_Kernel, h_Kernel, KERNEL_LENGTH * sizeof(float));
}

////////////////////////////////////////////////////////////////////////////////
// Row convolution filter
////////////////////////////////////////////////////////////////////////////////
/*
 * 一块由 16×4=64 个线程组成，每线程计算同一行的 8 个输出。全块覆盖 128 列、4 行。
 * ROWS_RESULT_STEPS=8 代表每线程的工作量，KERNEL_RADIUS=8 代表单侧要读多远，含义不同。
 * ROWS_HALO_STEPS=1 代表每侧再搬一组 16 个数，供输出区域最靠边的线程读取邻居。
 * 实际只需左右各 8 列。这里按 16 个线程整组搬入，方便所有线程使用统一的下标。
 */
#define ROWS_BLOCKDIM_X   16
#define ROWS_BLOCKDIM_Y   4
#define ROWS_RESULT_STEPS 8
#define ROWS_HALO_STEPS   1

__global__ void convolutionRowsKernel(float *d_Dst, float *d_Src, int imageW, int imageH, int pitch)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    /*
     * 每块一份 [4][160]，共 4×160×4 = 2560 字节。ty 决定使用其中哪一行。
     * 块 (6,33) 输出第 768～895 列、第 132～135 行。下面把同一行摊开。
     *
     *   区域                左侧 Halo        本块输出对应的输入       右侧 Halo
     *   共享内存第二维         0～15                 16～143             144～159
     *   原图列号            752～767               768～895             896～911
     *   加载循环 i              0                     1～8                  9
     *
     * 同一行的 16 个线程分别填每组的第 0～15 格。各格都有唯一的写者，完成时间可以不同。
     */
    __shared__ float s_Data[ROWS_BLOCKDIM_Y][(ROWS_RESULT_STEPS + 2 * ROWS_HALO_STEPS) * ROWS_BLOCKDIM_X];

    // Offset to the left halo edge
    // 先找到本块第一个输出列 6×8×16=768，再回退一组到 752，最后加本线程的 tx。
    // 线程 (14,0) 得到 baseX=766、baseY=132。766 是它在左边那组的位置，首个输出还要右移 16 列。
    const int baseX = (blockIdx.x * ROWS_RESULT_STEPS - ROWS_HALO_STEPS) * ROWS_BLOCKDIM_X + threadIdx.x;
    const int baseY = blockIdx.y * ROWS_BLOCKDIM_Y + threadIdx.y;

    // 启动时 pitch 传入 imageW=3072，按 float 元素计。两个指针各自前移 132×3072+766=406270。
    // 参数是各线程私有的指针副本，main 中保存的原始地址不变。后面都要把相对下标加回此偏移。
    d_Src += baseY * pitch + baseX;
    d_Dst += baseY * pitch + baseX;

// Load main data
    // 主区域 i=1～8。编译器可按编译期常量展开循环，各线程的工作量仍是 8 次搬运。
    // tx=14 时，写共享内存第 30、46、62、78、94、110、126、142 格。
    // 全局列号为 782、798、814、830、846、862、878、894。每个 i 下相邻 tx 访问相邻的列。
#pragma unroll

    for (int i = ROWS_HALO_STEPS; i < ROWS_HALO_STEPS + ROWS_RESULT_STEPS; i++) {
        s_Data[threadIdx.y][threadIdx.x + i * ROWS_BLOCKDIM_X] = d_Src[i * ROWS_BLOCKDIM_X];
    }

// Load left halo
    // i=0 时读取 baseX。若块号为 0，左边一组对应列 -16～-1，条件失败，就地填 0。
    // 越出本块不一定越出图像。块 6 算 x=771 时要读 x=763，仍从原图读取这个有效邻居。
#pragma unroll

    for (int i = 0; i < ROWS_HALO_STEPS; i++) {
        s_Data[threadIdx.y][threadIdx.x + i * ROWS_BLOCKDIM_X] =
            (baseX >= -i * ROWS_BLOCKDIM_X) ? d_Src[i * ROWS_BLOCKDIM_X] : 0;
    }

// Load right halo
    // i=9，条件等价于 baseX+9×16 < imageW。例子中线程 (14,0) 搬入第 910 列。
    // x=894 的窗口从 886 到 902，用到了第 896～902 列这 7 个右侧邻居。
    // 若 x=3070，窗口一直到 3078，第 3072～3078 列超出整张图，右边这 7 项才需要补 0。
#pragma unroll

    for (int i = ROWS_HALO_STEPS + ROWS_RESULT_STEPS; i < ROWS_HALO_STEPS + ROWS_RESULT_STEPS + ROWS_HALO_STEPS; i++) {
        s_Data[threadIdx.y][threadIdx.x + i * ROWS_BLOCKDIM_X] =
            (imageW - baseX > i * ROWS_BLOCKDIM_X) ? d_Src[i * ROWS_BLOCKDIM_X] : 0;
    }

    // Compute and store results
    /*
     * cg::sync(cta) 在本块 64 个线程之间建立屏障。先保证整个表都写好，才开始读其他线程搬来的值。
     * 例如线程 (14,0) 第一个输出的两端为共享内存下标 22 和 38。
     *   22 = 6 + 1×16，由线程 (6,0) 在加载循环 i=1 搬入原图第 774 列。
     *   38 = 6 + 2×16，仍由线程 (6,0) 在加载循环 i=2 搬入第 790 列。
     * 两端相距 16 列，恰好由同一个线程分两次搬入。这里同步完成后，整张表只读。
     * matrixMul 会反复拿下一组子矩阵覆盖共享内存，这里 8 次计算只移动读取中心，所以无需每轮再等一次。
     */
    cg::sync(cta);
    // 外层 i=1～8 只写中间的 8 组，左右额外的输入只参与计算。
#pragma unroll

    for (int i = ROWS_HALO_STEPS; i < ROWS_HALO_STEPS + ROWS_RESULT_STEPS; i++) {
        // 这是单个线程对一个输出的局部累加器。换下一个输出时从 0 重新开始。
        float sum = 0;

        /*
         * i=1 时，线程 (14,0) 的共享内存中心为 14+16=30，依次读 s_Data[0][22..38]。
         * 图像列号从 774 增加到 790。卷积会翻转权重，K[8-j] 的下标从 16 减少到 0。
         *
         *       j       -8  -7  -6  -5  -4  -3  -2  -1    0   1   2   3   4   5   6   7    8
         *     输入       6   7   2  15   2  14   8   9   13   3  14   0  10   7   8   3   12
         *   K[8-j]       9  14   2   2  15  11  10   7   15  14   6  14   9  10   4   0   11
         *     乘积      54  98   4  30  30 154  80  63  195  42  84   0  90  70  32   0  132
         *
         * 左八项共 513，中心 13×15=195，右八项共 450。一个线程独立累加 17 项得到 1158。
         * 同行相邻的另一个线程会用到很多相同的输入，但用自己的中心、系数配对和累加器。
         */
#pragma unroll

        for (int j = -KERNEL_RADIUS; j <= KERNEL_RADIUS; j++) {
            sum += c_Kernel[KERNEL_RADIUS - j] * s_Data[threadIdx.y][threadIdx.x + i * ROWS_BLOCKDIM_X + j];
        }

        // i=1 时 d_Dst[16] 对应 d_Buffer[406270+16]，即 (782,132) 的 d_Buffer[406286]。
        // 同一线程 i=1～8 依次写出 1158、1031、1176、1215、1522、1273、939、1383。
        d_Dst[i * ROWS_BLOCKDIM_X] = sum;
    }
}

extern "C" void convolutionRowsGPU(float *d_Dst, float *d_Src, int imageW, int imageH)
{
    // 主区域的加载和写回没有逐点边界判断。要求每侧额外搬入的列数足够，宽为 128 的倍数，高为 4 的倍数。
    // 定义 NDEBUG 后 assert 可被移除，调用者仍应满足这些限制。不能只把网格除法换成向上取整。
    assert(ROWS_BLOCKDIM_X * ROWS_HALO_STEPS >= KERNEL_RADIUS);
    assert(imageW % (ROWS_RESULT_STEPS * ROWS_BLOCKDIM_X) == 0);
    assert(imageH % ROWS_BLOCKDIM_Y == 0);

    // 网格 (3072/128, 3072/4) = (24,768)。每块写 512 个点，一共写 9,437,184 个点。
    dim3 blocks(imageW / (ROWS_RESULT_STEPS * ROWS_BLOCKDIM_X), imageH / ROWS_BLOCKDIM_Y);
    dim3 threads(ROWS_BLOCKDIM_X, ROWS_BLOCKDIM_Y);

    // 最后一个参数作为 pitch 使用，本例由线性 cudaMalloc 分配，行与行之间没有额外间距。
    // 共享数组是静态声明的，启动时无需动态共享内存。未显式给出流，使用调用线程的默认流。
    convolutionRowsKernel<<<blocks, threads>>>(d_Dst, d_Src, imageW, imageH, imageW);
    // 这里检查启动错误。它不充当等待 GPU 完成的屏障，异步执行错误还可能在后面的同步调用中暴露。
    getLastCudaError("convolutionRowsKernel() execution failed\n");
}

////////////////////////////////////////////////////////////////////////////////
// Column convolution filter
////////////////////////////////////////////////////////////////////////////////
// 列卷积改为每块 16×8=128 个线程。每线程向下计算 8 个输出，一块写 16 列、64 行，共 1024 点。
// 每侧多读一组 8 行，正好够半径 8。此时 d_Src 指向横向结果 d_Buffer，d_Dst 指向 d_Output。
#define COLUMNS_BLOCKDIM_X   16
#define COLUMNS_BLOCKDIM_Y   8
#define COLUMNS_RESULT_STEPS 8
#define COLUMNS_HALO_STEPS   1

__global__ void convolutionColumnsKernel(float *d_Dst, float *d_Src, int imageW, int imageH, int pitch)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    /*
     * 为什么交换下标，并在数组末尾多留一格？
     *
     * s_Data[tx][s] 的第一维选择图像中的一列。第二维 s 从上往下排，沿同一列的邻居现在相隔 1 个 float。
     * 块 (48,2) 的 tx=14 对应原图第 782 列。这一列在共享内存里的布局如下。
     *
     *   s 下标          0～7         8～71          72～79          80
     *   图像行号      120～127     128～191       192～199         空着
     *   用途          上方邻居      主区域         下方邻居         填充
     *
     * 80 个有效元素加 1 个空位，得到 [16][81]。每块多用 16×4=64 字节，共用 5184 字节。
     * Halo 存的值要参与乘加。最后一格 padding 只改变相邻两列的起始地址间隔，不参与乘加。
     *
     * 看同一 warp 在同一条 32 位共享内存读指令上的地址。以数组开头为 bank 0，
     * 对当前 float 布局，bank = (tx × 第二维长度 + ty + i×8 + j) % 32。
     * 线程 (14,4) 的块内编号为 4×16+14=78，即 warp 2 的 lane 14。
     * 这个 warp 的 lane 0～15 属于 ty=4，lane 16～31 属于 ty=5，两个半行都要看。
     *
     * 固定 i=1、j=0，前半行读 [tx][12]，后半行读 [tx][13]。同目录交互图可切换三种布局。
     *   长度 80，80%32=16，每隔两个 tx 又落回同一个 bank。
     *      ty=4     12 28 12 28 12 28 12 28 12 28 12 28 12 28 12 28
     *      ty=5     13 29 13 29 13 29 13 29 13 29 13 29 13 29 13 29
     *   32 个不同的地址只分配到 4 个 bank，每个 bank 处理 8 个地址。
     *
     *   原例长度 81，81%32=17，跨列时多走一格，使用了 31 个 bank。
     *      ty=4     12 29 14 31 16  1 18  3 20  5 22  7 24  9 26 11
     *      ty=5     13 30 15  0 17  2 19  4 21  6 23  8 25 10 27 12
     *   lane 0 读偏移 12，lane 31 读偏移 15×81+13=1228。两者对 32 取余都为 12。
     *   两个不同地址不能用同址广播，仍有一处两路冲突。目标 lane 14 读偏移 1146，落在 bank 26。
     *
     *   对照长度 82，82%32=18，这次 ty=4 覆盖 16 个偶数 bank，ty=5 覆盖 16 个奇数 bank。
     *   改变 j 时，所有编号一起平移，仍覆盖 32 个 bank。改变线程形状或访存宽度后应重新推算。
     *
     * 在 T400 上临时对照过 80、81、82，三种布局的最终输出均与 CPU 一致。仅计列卷积，
     * 每种测 24 组，每组 6 次，单次平均时间的中位数依次约为 4.73、1.54、1.28 ms。
     * 上面的冲突路数由地址推算，时间来自 CUDA 事件实测。冲突倍数不能直接当作整段程序的加速倍数。
     */
    __shared__ float s_Data[COLUMNS_BLOCKDIM_X]
                           [(COLUMNS_RESULT_STEPS + 2 * COLUMNS_HALO_STEPS) * COLUMNS_BLOCKDIM_Y + 1];

    // Offset to the upper halo edge
    // 块 (48,2) 输出列 768～783、行 128～191。先向上退一组，额外输入从第 120 行开始。
    // 线程 (14,4) 的 baseX=48×16+14=782，baseY=(2×8-1)×8+4=124。
    const int baseX = blockIdx.x * COLUMNS_BLOCKDIM_X + threadIdx.x;
    const int baseY = (blockIdx.y * COLUMNS_RESULT_STEPS - COLUMNS_HALO_STEPS) * COLUMNS_BLOCKDIM_Y + threadIdx.y;
    // 各自的指针偏移为 124×3072+782=381710。图像的全局行跨度仍是 3072，和共享数组的 81 无关。
    d_Src += baseY * pitch + baseX;
    d_Dst += baseY * pitch + baseX;

// Main data
    /*
     * 固定一个线程，i 增加 1 对应全局内存向下移动 8 行，跨 8×3072 个 float。
     * 固定同一次加载，连续 16 个 tx 在同一行读相邻的 16 个 float，warp 的另半组读取相邻的下一行。
     * 因此单线程纵向跨行移动，和同一条指令里相邻线程的合并访存可以同时成立。
     *
     * 线程 (14,4) 从第 782 列搬入这些数。i=0、9 由下面的两个 Halo 循环负责。
     *    加载 i       0     1     2     3     4     5     6     7     8     9
     *    图像行     124   132   140   148   156   164   172   180   188   196
     *    共享 s       4    12    20    28    36    44    52    60    68    76
     *    中间值    1160  1158   881  1193   793  1341   891  1043   972   954
     */
#pragma unroll

    for (int i = COLUMNS_HALO_STEPS; i < COLUMNS_HALO_STEPS + COLUMNS_RESULT_STEPS; i++) {
        s_Data[threadIdx.x][threadIdx.y + i * COLUMNS_BLOCKDIM_Y] = d_Src[i * COLUMNS_BLOCKDIM_Y * pitch];
    }

// Upper halo
    // 若是图像最上方的块，i=0 对应的行号为 -8～-1，填 0。这里的块 (48,2) 能读到真实数据。
#pragma unroll

    for (int i = 0; i < COLUMNS_HALO_STEPS; i++) {
        s_Data[threadIdx.x][threadIdx.y + i * COLUMNS_BLOCKDIM_Y] =
            (baseY >= -i * COLUMNS_BLOCKDIM_Y) ? d_Src[i * COLUMNS_BLOCKDIM_Y * pitch] : 0;
    }

// Lower halo
    // i=9 负责最下面 8 行。条件等价于 baseY+i×8 < imageH，整张图以外的行补 0。
#pragma unroll

    for (int i = COLUMNS_HALO_STEPS + COLUMNS_RESULT_STEPS;
         i < COLUMNS_HALO_STEPS + COLUMNS_RESULT_STEPS + COLUMNS_HALO_STEPS;
         i++) {
        s_Data[threadIdx.x][threadIdx.y + i * COLUMNS_BLOCKDIM_Y] =
            (imageH - baseY > i * COLUMNS_BLOCKDIM_Y) ? d_Src[i * COLUMNS_BLOCKDIM_Y * pitch] : 0;
    }

    // Compute and store results
    /*
     * 一次跨 warp 的交接。线程 (14,4) 要算第 132 行，偏移 j=-1 时读 s_Data[14][11]。
     *   写者 (14,3) 在加载阶段 i=1，3+8=11，从 d_Buffer[403214] 搬入第 131 行的 906。
     *   读者 (14,4) 在计算阶段 i=1，4+8-1=11，用 906×K[9] 得到 6342。
     * 写者在线程块内编号为 62，属于 warp 1。读者编号为 78，属于 warp 2。
     * 只等读者所在的 warp 无法保证写者已经完成。本处同步整个块，保护共享数组的先写后读。
     * 前一遍行卷积写 d_Buffer 和本遍读 d_Buffer 之间的顺序由同一个流保证，属于另一层依赖。
     */
    cg::sync(cta);
    // 计算阶段只取 i=1～8 的中心。线程 (14,4) 写第 782 列的第 132、140、148、156、164、172、180、188 行。
#pragma unroll

    for (int i = COLUMNS_HALO_STEPS; i < COLUMNS_HALO_STEPS + COLUMNS_RESULT_STEPS; i++) {
        float sum = 0;
        /*
         * 第一次 i=1，中心 s=4+8=12，j 从 -8 到 8 读 s_Data[14][4..20]，即第 124～140 行。
         *   j=-8    第 124 行    1160 × K[16] = 1160×9  = 10440
         *   j=-1    第 131 行     906 × K[9]  =  906×7  =  6342
         *   j= 0    第 132 行    1158 × K[8]  = 1158×15 = 17370
         *   j=+1    第 133 行     912 × K[7]  =  912×14 = 12768
         *   j=+8    第 140 行     881 × K[0]  =  881×11 =  9691
         * 全部 17 项的和为 82025 + 17370 + 71478 = 170873。这里的 1158 是上一遍算出的横向和。
         *
         * 在本次 CUDA 13.2 的 sm_75 反汇编中可找到 IMAD R0, R27, 0x51, R22。
         * R27 是 tx，R22 是 ty，0x51=81。再看 LDS.U R18, [R0.X4+0x20]，
         * 乘 4 变成字节偏移，再加 32 字节，正好对应 i=1、j=0 的 tx×81+ty+8。
         * 相邻输出行相差 8，两个 17 项窗口重叠 9 项。8 个窗口只覆盖 17+7×8=73 个不同位置。
         * 此版本的列核函数可数到 73 条 LDS 和 136 条 FFMA，其他编译器及架构可能生成不同指令。
         */
#pragma unroll

        for (int j = -KERNEL_RADIUS; j <= KERNEL_RADIUS; j++) {
            sum += c_Kernel[KERNEL_RADIUS - j] * s_Data[threadIdx.x][threadIdx.y + i * COLUMNS_BLOCKDIM_Y + j];
        }

        // i=1 时写 d_Dst[24576]，把指针初始偏移加回来就是 d_Output[381710+24576]。
        // 同一个 (782,132) 在原图、中间图、最终图的下标均为 406286，三处的值依次为 13、1158、170873。
        d_Dst[i * COLUMNS_BLOCKDIM_Y * pitch] = sum;
    }
}

extern "C" void convolutionColumnsGPU(float *d_Dst, float *d_Src, int imageW, int imageH)
{
    // 纵向每侧额外加载 8 行。主区域写回需要宽能被 16 整除、高能被 64 整除。
    assert(COLUMNS_BLOCKDIM_Y * COLUMNS_HALO_STEPS >= KERNEL_RADIUS);
    assert(imageW % COLUMNS_BLOCKDIM_X == 0);
    assert(imageH % (COLUMNS_RESULT_STEPS * COLUMNS_BLOCKDIM_Y) == 0);

    // 网格 (192,48)，每个块 (16,8)，192×48×128×8 = 9,437,184，覆盖整张图。
    dim3 blocks(imageW / COLUMNS_BLOCKDIM_X, imageH / (COLUMNS_RESULT_STEPS * COLUMNS_BLOCKDIM_Y));
    dim3 threads(COLUMNS_BLOCKDIM_X, COLUMNS_BLOCKDIM_Y);

    // 与行卷积一样使用默认流。回到 main 后可继续提交下一轮，整个基准在最后一次设备同步后停表。
    convolutionColumnsKernel<<<blocks, threads>>>(d_Dst, d_Src, imageW, imageH, imageW);
    getLastCudaError("convolutionColumnsKernel() execution failed\n");
}

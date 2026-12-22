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
 * This sample implements a separable convolution filter
 * of a 2D image with an arbitrary kernel.
 */

/*
 * 推荐先看本文件的两次 GPU 调用，再对照 convolutionSeparable_gold.cpp 的 CPU 公式，
 * 最后到 convolutionSeparable.cu 跟一个线程。可配合同目录的 convolutionSeparable.html 逐项点选。
 *
 * 什么样的 17×17 权重可以拆成两遍？若偏移 (j,k) 对应的权重能写成两个一维权重的乘积，
 * 就能先在每一行计算横向和，再把同一列的横向和按纵向权重相加。本例两个方向共用 K。
 *   横向 B(x,y) = Σ I(x+j,y) × K[8-j]                  j 从 -8 到 +8
 *   纵向 O(x,y) = Σ B(x,y+k) × K[8-k]                  k 从 -8 到 +8
 * 把 B 代回，原图 I(x+j,y+k) 的系数恰好为 K[8-j] × K[8-k]。任意二维权重未必能这样分解。
 * 例如把 [1,2,1] 写成一列，再与行向量 [1,2,1] 做外积，得到三行 [1,2,1]、[2,4,2]、[1,2,1]。
 * 对整张图而言，每个输出平均从 17×17=289 项降到 17+17=34 项，代价是多写、再读一张中间图。
 * 单看一个最终像素仍需要 17 个横向结果。相邻输出会用到许多相同的横向结果，节省来自复用。
 */

// CUDA runtime
#include <cuda_runtime.h>

// Utilities and system includes
#include <helper_cuda.h>
#include <helper_functions.h>

#include "convolutionSeparable_common.h"

////////////////////////////////////////////////////////////////////////////////
// Reference CPU convolution
////////////////////////////////////////////////////////////////////////////////
// 两个声明与公共头中的原型一致。形参在这里叫 h_Result 和 h_Data，在实现里叫 h_Dst 和 h_Src。
extern "C" void convolutionRowCPU(float *h_Result, float *h_Data, float *h_Kernel, int imageW, int imageH, int kernelR);

extern "C" void
convolutionColumnCPU(float *h_Result, float *h_Data, float *h_Kernel, int imageW, int imageH, int kernelR);

////////////////////////////////////////////////////////////////////////////////
// Main program
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    // start logs
    printf("[%s] - Starting...\n", argv[0]);

    // 两条路径用相同的原图和系数。h_OutputGPU 位于主机，用来接收 GPU 算完拷回的最终结果。
    // CPU 直接用 h_Input → h_Buffer → h_OutputCPU，GPU 用 d_Input → d_Buffer → d_Output。
    float *h_Kernel, *h_Input, *h_Buffer, *h_OutputCPU, *h_OutputGPU;

    float *d_Input, *d_Output, *d_Buffer;

    // 单通道图像，宽和高以像素计。3072×3072 = 9,437,184 个 float，每张 36 MiB。
    // iterations 是基准测试轮数。下面每轮都读同一张原图，结果不会被反复滤波 16 层。
    const int imageW     = 3072;
    const int imageH     = 3072;
    const int iterations = 16;

    StopWatchInterface *hTimer = NULL;

    // Use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    // 先选设备，后面的 cudaMalloc、常量写入和核函数启动都使用该设备。
    findCudaDevice(argc, (const char **)argv);

    // 使用主机端 SDK 计时器。核函数是异步提交的，计时端点要和 GPU 的执行进度对齐。
    sdkCreateTimer(&hTimer);

    printf("Image Width x Height = %i x %i\n\n", imageW, imageH);
    printf("Allocating and initializing host arrays...\n");
    // h_Kernel 只有 17 个 float，共 68 字节。其余四个数组大小各为一整张图。
    h_Kernel    = (float *)malloc(KERNEL_LENGTH * sizeof(float));
    h_Input     = (float *)malloc(imageW * imageH * sizeof(float));
    h_Buffer    = (float *)malloc(imageW * imageH * sizeof(float));
    h_OutputCPU = (float *)malloc(imageW * imageH * sizeof(float));
    h_OutputGPU = (float *)malloc(imageW * imageH * sizeof(float));
    /*
     * README 提到高斯滤波。本版实际用 0～15 的伪随机整数生成权重和像素，再存成 float。
     * 固定种子后先取 17 个权重，接着才逐行填图。换一套 C 标准库，rand() 序列可能不同。
     * 课堂实测 K[0..16] 依次为
     *   11  0  4  10  9  14  6  14  15  7  10  11  15  2  2  14  9
     * 权重不对称，便于核对卷积为什么反向取系数。每遍直接求加权和，输出可大于输入的数值范围。
     */
    srand(200);

    for (unsigned int i = 0; i < KERNEL_LENGTH; i++) {
        h_Kernel[i] = (float)(rand() % 16);
    }

    // 坐标下标从 0 开始。本次 (x,y)=(782,132) 的下标为 132×3072+782=406286，输入为 13。
    // 这里沿用 boxFilter 课堂上的坐标，已经换了图像内容、尺寸和数据类型。
    for (unsigned i = 0; i < imageW * imageH; i++) {
        h_Input[i] = (float)(rand() % 16);
    }

    printf("Allocating and initializing CUDA arrays...\n");
    // 日志里的 arrays 指此处的三个线性 float 数组。各自有独立设备地址，总大小 108 MiB。
    // d_Buffer 保存横向结果供整张图下一遍读取，生命周期跨越两个核函数。
    checkCudaErrors(cudaMalloc((void **)&d_Input, imageW * imageH * sizeof(float)));
    checkCudaErrors(cudaMalloc((void **)&d_Output, imageW * imageH * sizeof(float)));
    checkCudaErrors(cudaMalloc((void **)&d_Buffer, imageW * imageH * sizeof(float)));

    // 小表由 .cu 的 setConvolutionKernel 拷到 __constant__ 符号，大图由这里的 cudaMemcpy 拷入显存。
    // 两项工作均在计时开始前完成。两个核函数会写满各自的输出，无需提前把中间图和输出清零。
    setConvolutionKernel(h_Kernel);
    checkCudaErrors(cudaMemcpy(d_Input, h_Input, imageW * imageH * sizeof(float), cudaMemcpyHostToDevice));

    printf("Running GPU convolution (%u identical iterations)...\n\n", iterations);

    // 主机循环 i=-1 预热，i=0～15 计时。每轮调用两个核函数，总计 34 次启动，计时包含其中 32 次。
    for (int i = -1; i < iterations; i++) {
        // i == -1 -- warmup iteration
        if (i == 0) {
            // CPU 等待预热中的行、列卷积完成，再把主机计时器清零并启动。
            checkCudaErrors(cudaDeviceSynchronize());
            sdkResetTimer(&hTimer);
            sdkStartTimer(&hTimer);
        }

        // 两个封装的第一个实参都是输出。行卷积读取同一行的 17 个值，写回整张中间图。
        // (782,132) 由块 (6,33) 的线程 (14,0) 负责。第一次输出时 d_Buffer[406286] = 1158。
        convolutionRowsGPU(d_Buffer, d_Input, imageW, imageH);

        // 仍由同一主机线程往同一个默认流提交。GPU 先完成行卷积，之后列卷积才读取 d_Buffer。
        // 两次调用之间无需 CPU 额外等待。列卷积使用新的一组块和线程，不能沿用上次的共享内存。
        // 块 (48,2) 的线程 (14,4) 读取中间图第 782 列的 17 行，写 d_Output[406286] = 170873。
        convolutionColumnsGPU(d_Output, d_Buffer, imageW, imageH);
    }

    // CPU 在这里等设备完成已提交的工作。若前面只提交了命令就停表，会漏掉仍在执行的 GPU 工作。
    checkCudaErrors(cudaDeviceSynchronize());
    sdkStopTimer(&hTimer);
    // SDK 计时值单位为毫秒，乘 0.001 转成秒，再除以 16。gpuTime 是完整一轮行加列的平均墙钟时间。
    // 它包含这段主机提交和等待的开销。单独用 CUDA Event 测列核函数时，计时范围更小。
    double gpuTime = 0.001 * sdkGetTimerValue(&hTimer) / (double)iterations;
    // 每轮产出一张最终图。9,437,184 / 秒数 / 10^6 得到 MPixels/s，横纵两遍合起来只算一张。
    // 最后两个实参 1 和 0 是打印用的常数。Workgroup=0 不表示没有线程，两个块大小分别为 64 和 128。
    printf("convolutionSeparable, Throughput = %.4f MPixels/sec, Time = %.5f s, "
           "Size = %u Pixels, NumDevsUsed = %i, Workgroup = %u\n",
           (1.0e-6 * (double)(imageW * imageH) / gpuTime),
           gpuTime,
           (imageW * imageH),
           1,
           0);

    printf("\nReading back GPU results...\n\n");
    // 计时结束后只取回最后一轮的 d_Output。课堂的中间值由另一次临时程序回读 d_Buffer 得到。
    checkCudaErrors(cudaMemcpy(h_OutputGPU, d_Output, imageW * imageH * sizeof(float), cudaMemcpyDeviceToHost));

    printf("Checking the results...\n");
    printf(" ...running convolutionRowCPU()\n");
    // CPU 从同一份原始输入独立算出中间图和最终图。若结果不符，可先比较两个 Buffer 来定位是哪一遍。
    convolutionRowCPU(h_Buffer, h_Input, h_Kernel, imageW, imageH, KERNEL_RADIUS);

    printf(" ...running convolutionColumnCPU()\n");
    convolutionColumnCPU(h_OutputCPU, h_Buffer, h_Kernel, imageW, imageH, KERNEL_RADIUS);

    printf(" ...comparing the results\n");
    // 相对 L2 误差为 ||GPU-CPU||₂ / ||CPU||₂。这里的 L2 指向量范数，与 GPU 的 L2 缓存无关。
    // delta 汇总逐点误差的平方，sum 汇总参考值的平方。累加器使用 double，输入像素仍为 float。
    double sum = 0, delta = 0;

    for (unsigned i = 0; i < imageW * imageH; i++) {
        delta += (h_OutputGPU[i] - h_OutputCPU[i]) * (h_OutputGPU[i] - h_OutputCPU[i]);
        sum += h_OutputCPU[i] * h_OutputCPU[i];
    }

    // 本例生成的参考图能量非零。若复用到全零参考图，需要另外处理分母为 0 的情况。
    double L2norm = sqrt(delta / sum);
    printf(" ...Relative L2 norm: %E\n\n", L2norm);
    printf("Shutting down...\n");

    // 三个 cudaMalloc 对应三次 cudaFree，五个 malloc 对应五次 free。
    // c_Kernel 是设备常量符号，由运行时随设备模块管理。每个块的共享内存在块结束时自动回收。
    checkCudaErrors(cudaFree(d_Buffer));
    checkCudaErrors(cudaFree(d_Output));
    checkCudaErrors(cudaFree(d_Input));
    free(h_OutputGPU);
    free(h_OutputCPU);
    free(h_Buffer);
    free(h_Input);
    free(h_Kernel);

    // 主机计时器由 sdkCreateTimer 创建，在这里交还给 SDK。
    sdkDeleteTimer(&hTimer);

    // 阈值检验的是整张图的相对误差。本次原例输出 Relative L2 norm 为 0，最后打印 Test passed。
    if (L2norm > 1e-6) {
        printf("Test failed!\n");
        exit(EXIT_FAILURE);
    }

    printf("Test passed\n");
    exit(EXIT_SUCCESS);
}

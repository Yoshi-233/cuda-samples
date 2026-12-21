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
 * This sample implements 64-bin histogram calculation
 * of arbitrary-sized 8-bit data array
 */

// CUDA Runtime
#include <cuda_runtime.h>

// Utility and system includes
#include <helper_cuda.h>
#include <helper_functions.h> // helper for shared that are common to CUDA Samples

// project include
#include "histogram_common.h"

/*
 * 直方图回答“每个取值或区间出现过多少次”。横轴是桶号，纵轴是次数，所有桶的计数和等于输入字节数。
 * 如果把每个字节当灰度值，64 桶把 56～59 都归到第 14 号桶，256 桶则保留这四个亮度各自的次数。
 * 例如做自动曝光时可以统计暗部与高光的占比，做直方图均衡化时还可以对各桶计数继续求前缀和。
 * 本例只统计随机字节，既不加载图像，也不执行曝光调整。
 *
 * 阅读顺序
 *   ① 看下面初始化的输入，再读 histogram_gold.cpp 中的两个 CPU 函数，先确认桶号如何计算。
 *   ② 从 histogram64 进入 histogram64.cu，看每个线程怎样用独立的字节计数器统计数据。
 *   ③ 从 histogram256 进入 histogram256.cu，看一个 warp 怎样共享一张表并用 atomicAdd 计数。
 *   ④ 两个版本都先生成每块一张的局部表，再由第二个核函数跨块合并。最终结果在这里逐桶核对。
 * 同目录的 histogram.html 可以离线查看分桶、线程布局和归约。所有示例下标均从 0 开始。
 */

const int          numRuns    = 16;
const static char *sSDKsample = "[histogram]\0";

int main(int argc, char **argv)
{
    // h_Data 与 d_Data 分别指向主机和显存中的输入，每个样本只占一个字节。
    // h_HistogramGPU 是把 GPU 输出拷回后的主机副本。GPU 真正写入的最终结果在 d_Histogram。
    uchar              *h_Data;
    uint               *h_HistogramCPU, *h_HistogramGPU;
    uchar              *d_Data;
    uint               *d_Histogram;
    StopWatchInterface *hTimer       = NULL;
    int                 PassFailFlag = 1;
    // 默认 64 MiB = 67108864 个字节。这里的 64 是输入大小，下面的 64 和 256 则是输出桶数。
    uint                byteCount    = 64 * 1048576;
    uint                uiSizeMult   = 1;

    cudaDeviceProp deviceProp;
    deviceProp.major = 0;
    deviceProp.minor = 0;

    // set logfile name and start logs
    printf("[%s] - Starting...\n", sSDKsample);

    // Use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    int dev = findCudaDevice(argc, (const char **)argv);

    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, dev));

    printf("CUDA device [%s] has %d Multi-Processors, Compute %d.%d\n",
           deviceProp.name,
           deviceProp.multiProcessorCount,
           deviceProp.major,
           deviceProp.minor);

    sdkCreateTimer(&hTimer);

    // Optional Command-line multiplier to increase size of array to histogram
    // 传 -sizemult=2 时输入增至 128 MiB，输出桶数不变。原例把参数限制在 1～10，
    // 但 histogram64.cu 只给 32768 张局部直方图留了空间，最多覆盖 480 MiB。
    // 本分支保留原逻辑，请用 1～7。8～10 超过容量，关闭 assert 的构建也不会自动扩大缓冲区。
    if (checkCmdLineFlag(argc, (const char **)argv, "sizemult")) {
        uiSizeMult = getCmdLineArgumentInt(argc, (const char **)argv, "sizemult");
        uiSizeMult = MAX(1, MIN(uiSizeMult, 10));
        byteCount *= uiSizeMult;
    }

    printf("Initializing data...\n");
    printf("...allocating CPU memory.\n");
    // 输入的最大单值是 255。若所有样本都相同，单桶可能累计到 byteCount，故最终计数使用 uint。
    // CPU 参考结果和 GPU 回读结果各按较大的 256 桶分配 256 × 4 = 1024 字节，两个测试顺序复用。
    h_Data         = (uchar *)malloc(byteCount);
    h_HistogramCPU = (uint *)malloc(HISTOGRAM256_BIN_COUNT * sizeof(uint));
    h_HistogramGPU = (uint *)malloc(HISTOGRAM256_BIN_COUNT * sizeof(uint));

    printf("...generating input data\n");
    // 固定随机种子，同一 rand 实现下可以复现输入。不同平台的 rand 序列可能不同。
    // 本机前 16 个字节为 59、21、126、181、165、211、57、169、234、141、30、189、76、112、243、213。
    // 前 8 项里 59 和 57 共用 64 桶版的桶 14。可用这两项跟踪两个内核的计数方式。
    srand(2009);

    for (uint i = 0; i < byteCount; i++) {
        h_Data[i] = rand() % 256;
    }

    printf("...allocating GPU memory and copying input data\n\n");
    // 只拷贝一次输入。两个实现都只读 d_Data，每轮合并都会覆盖所用的输出桶，主机无需先清零结果。
    checkCudaErrors(cudaMalloc((void **)&d_Data, byteCount));
    checkCudaErrors(cudaMalloc((void **)&d_Histogram, HISTOGRAM256_BIN_COUNT * sizeof(uint)));
    checkCudaErrors(cudaMemcpy(d_Data, h_Data, byteCount, cudaMemcpyHostToDevice));

    {
        printf("Starting up 64-bin histogram...\n\n");
        // initHistogram64 申请保存各块局部表的显存，放在计时循环外，预热和正式运行都复用。
        initHistogram64();

        printf("Running 64-bin GPU histogram for %u bytes (%u runs)...\n\n", byteCount, numRuns);

        // iter=-1 先完整预热一次。iter=0 时让 CPU 等待预热完成再计时，0～15 共计 16 次正式运行。
        // 每次调用会重新生成一张完整直方图，最后回读的是最后一轮结果，不会把 16 轮的计数叠加。
        for (int iter = -1; iter < numRuns; iter++) {
            // iter == -1 -- warmup iteration
            if (iter == 0) {
                cudaDeviceSynchronize();
                sdkResetTimer(&hTimer);
                sdkStartTimer(&hTimer);
            }

            // 主机入口内部按同一默认流依次提交 histogram64Kernel 和 mergeHistogram64Kernel。
            // 前者默认产生 4370 张 64 桶的局部表，后者把各表中相同桶的计数相加。
            histogram64(d_Histogram, d_Data, byteCount);
        }

        // SDK 计时器在 CPU 上运行。停表前要等已提交的 GPU 工作完成，否则可能只量到提交耗时。
        // 总毫秒数 × 0.001 ÷ 16 得到每轮秒数。吞吐量只按输入字节计算，1 MB = 1000000 字节。
        // 计时包括两次内核的提交和执行，不含申请显存、最初的输入拷贝、回读和 CPU 参考计算。
        cudaDeviceSynchronize();
        sdkStopTimer(&hTimer);
        double dAvgSecs = 1.0e-3 * (double)sdkGetTimerValue(&hTimer) / (double)numRuns;
        printf("histogram64() time (average) : %.5f sec, %.4f MB/sec\n\n",
               dAvgSecs,
               ((double)byteCount * 1.0e-6) / dAvgSecs);
        printf("histogram64, Throughput = %.4f MB/s, Time = %.5f s, Size = %u Bytes, "
               "NumDevsUsed = %u, Workgroup = %u\n",
               (1.0e-6 * (double)byteCount / dAvgSecs),
               dAvgSecs,
               byteCount,
               1,
               HISTOGRAM64_THREADBLOCK_SIZE);

        printf("\nValidating GPU results...\n");
        printf(" ...reading back GPU results\n");
        // 只回读前 64 个 uint，共 256 字节。CPU 独立扫描原始数据，下面逐桶比对，任一桶不等就记失败。
        checkCudaErrors(
            cudaMemcpy(h_HistogramGPU, d_Histogram, HISTOGRAM64_BIN_COUNT * sizeof(uint), cudaMemcpyDeviceToHost));

        printf(" ...histogram64CPU()\n");
        histogram64CPU(h_HistogramCPU, h_Data, byteCount);

        printf(" ...comparing the results...\n");

        for (uint i = 0; i < HISTOGRAM64_BIN_COUNT; i++)
            if (h_HistogramGPU[i] != h_HistogramCPU[i]) {
                PassFailFlag = 0;
            }

        printf(PassFailFlag ? " ...64-bin histograms match\n\n" : " ***64-bin histograms do not match!!!***\n\n");

        printf("Shutting down 64-bin histogram...\n\n\n");
        // 只释放 64 桶版本私有的局部表。d_Data 和 d_Histogram 仍交给第二组测试使用。
        closeHistogram64();
    }

    {
        printf("Initializing 256-bin histogram...\n");
        // 256 桶版的中间区固定为 240 张表。阶段一每块 192 个线程，阶段二每个桶用一块归约。
        initHistogram256();

        printf("Running 256-bin GPU histogram for %u bytes (%u runs)...\n\n", byteCount, numRuns);

        for (int iter = -1; iter < numRuns; iter++) {
            // iter == -1 -- warmup iteration
            if (iter == 0) {
                checkCudaErrors(cudaDeviceSynchronize());
                sdkResetTimer(&hTimer);
                sdkStartTimer(&hTimer);
            }

            // 输入字节与上面完全相同。这条路径保留每个字节的全部 8 位，统计每个具体值出现的次数。
            histogram256(d_Histogram, d_Data, byteCount);
        }

        cudaDeviceSynchronize();
        sdkStopTimer(&hTimer);
        double dAvgSecs = 1.0e-3 * (double)sdkGetTimerValue(&hTimer) / (double)numRuns;
        printf("histogram256() time (average) : %.5f sec, %.4f MB/sec\n\n",
               dAvgSecs,
               ((double)byteCount * 1.0e-6) / dAvgSecs);
        printf("histogram256, Throughput = %.4f MB/s, Time = %.5f s, Size = %u Bytes, "
               "NumDevsUsed = %u, Workgroup = %u\n",
               (1.0e-6 * (double)byteCount / dAvgSecs),
               dAvgSecs,
               byteCount,
               1,
               HISTOGRAM256_THREADBLOCK_SIZE);

        printf("\nValidating GPU results...\n");
        printf(" ...reading back GPU results\n");
        // 现在回读全部 256 个 uint，共 1024 字节。两种粒度各自对照对应的 CPU 结果。
        checkCudaErrors(
            cudaMemcpy(h_HistogramGPU, d_Histogram, HISTOGRAM256_BIN_COUNT * sizeof(uint), cudaMemcpyDeviceToHost));

        printf(" ...histogram256CPU()\n");
        histogram256CPU(h_HistogramCPU, h_Data, byteCount);

        printf(" ...comparing the results\n");

        // PassFailFlag 在两次测试间没有重置。若第一轮已失败，下面的打印会保留失败状态，
        // 单看第二条失败提示无法判断 256 桶本身有没有差异，排查时应查看本轮逐桶比较。
        for (uint i = 0; i < HISTOGRAM256_BIN_COUNT; i++)
            if (h_HistogramGPU[i] != h_HistogramCPU[i]) {
                PassFailFlag = 0;
            }

        printf(PassFailFlag ? " ...256-bin histograms match\n\n" : " ***256-bin histograms do not match!!!***\n\n");

        printf("Shutting down 256-bin histogram...\n\n\n");
        closeHistogram256();
    }

    printf("Shutting down...\n");
    // 两个 close 已各自释放中间区。最后由 main 释放公用计时器、两个设备数组和三个 malloc 主机数组。
    sdkDeleteTimer(&hTimer);
    checkCudaErrors(cudaFree(d_Histogram));
    checkCudaErrors(cudaFree(d_Data));
    free(h_HistogramGPU);
    free(h_HistogramCPU);
    free(h_Data);

    printf("\nNOTE: The CUDA Samples are not meant for performance measurements. "
           "Results may vary when GPU Boost is enabled.\n\n");

    printf("%s - Test Summary\n", sSDKsample);

    // pass or fail (for both 64 bit and 256 bit histograms)
    if (!PassFailFlag) {
        printf("Test failed!\n");
        exit(EXIT_FAILURE);
    }

    printf("Test passed\n");
    exit(EXIT_SUCCESS);
}

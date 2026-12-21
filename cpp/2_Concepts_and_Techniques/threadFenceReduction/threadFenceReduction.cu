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
  Parallel reduction

  This sample shows how to perform a reduction operation on an array of values
  to produce a single value in a single kernel (as opposed to two or more
  kernel calls as shown in the "reduction" CUDA Sample).  Single-pass
  reduction requires global atomic instructions (Compute Capability 1.1 or
  later) and the __threadfence() intrinsic (CUDA 2.2 or later).

  Reductions are a very common computation in parallel algorithms.  Any time
  an array of values needs to be reduced to a single value using a binary
  associative operator, a reduction can be used.  Example applications include
  statistics computations such as mean and standard deviation, and image
  processing applications such as finding the total luminance of an
  image.

  This code performs sum reductions, but any associative operator such as
  min() or max() could also be used.

  It assumes the input size is a power of 2.

  COMMAND LINE ARGUMENTS

  "--shmoo":         Test performance for 1 to 32M elements with each of the
                     7 different kernels
  "--n=<N>":         Specify the number of elements to reduce (default 1048576)
  "--threads=<N>":   Specify the number of threads per block (default 128)
  "--maxblocks=<N>": Specify the maximum number of thread blocks to launch
                     (kernel 6 only, default 64)
  "--cpufinal":      Read back the per-block results and do final sum of block
                     sums on CPU (default false)
  "--cputhresh=<N>": The threshold of number of blocks sums below which to
                     perform a CPU final reduction (default 1)
  "--multipass":     Use a multipass reduction instead of a single-pass reduction
*/

/*
 * 读这一例先抓住一个问题。每块都能把自己的输入加成一个数，谁来合并这些数？
 *
 *   runTest 选规模并准备数据 → benchmarkReduce 选路径 → threadFenceReduction_kernel.cuh 选模板。
 *   默认路径在一次启动中让每块 T0 登记，最后登记的块负责收尾。先看 .cuh 中的 reduceSinglePass。
 *   --multipass 将局部和留给下一次启动，或用 --multipass --cpufinal 拷回 CPU 求最后的和。
 *   这两条路径的第一轮都调用 reduceBlocks，差别在于怎样把本轮结果交给下一阶段。
 *
 * 传 --n=256 --threads=64 --maxblocks=2 可以复现课堂的线程布局。程序默认填的是随机数。
 * 同目录 threadFenceReduction.html 把输入换成 1～256，方便跟踪一个线程并交换两块的取号顺序。
 */

// includes, system
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// includes, project
#include <helper_cuda.h>
#include <helper_functions.h>

#define VERSION_MAJOR (CUDART_VERSION / 1000)
#define VERSION_MINOR (CUDART_VERSION % 100) / 10

const char *sSDKsample = "threadFenceReduction";

#if CUDART_VERSION >= 2020
// 启动封装、核函数、设备计数器和 setRetirementCount 的实现都随这个头文件编译。
#include "threadFenceReduction_kernel.cuh"
#else
#pragma comment(user, "CUDA 2.2 is required to build for threadFenceReduction")
#endif

////////////////////////////////////////////////////////////////////////////////
// declaration, forward
bool runTest(int argc, char **argv);

extern "C"
{
    // 两个都是供 CPU 调用的启动函数。size 是元素数，threads 是每块线程数，blocks 是块数。
    // d_idata、d_odata 是设备内存地址，分配和释放都留给调用者。
    void reduce(int size, int threads, int blocks, float *d_idata, float *d_odata);
    void reduceSinglePass(int size, int threads, int blocks, float *d_idata, float *d_odata);
}

#if CUDART_VERSION < 2020
void reduce(int size, int threads, int blocks, float *d_idata, float *d_odata)
{
    printf("reduce(), compiler not supported, aborting tests\n");
}

void reduceSinglePass(int size, int threads, int blocks, float *d_idata, float *d_odata)
{
    printf("reduceSinglePass(), compiler not supported, aborting tests\n");
}
#endif

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    cudaDeviceProp deviceProp;
    deviceProp.major = 0;
    deviceProp.minor = 0;
    int dev;

    printf("%s Starting...\n\n", sSDKsample);

    // 选设备并打印计算能力。下面通过 runTest 的返回值决定进程退出码，普通运行时 0 表示校验通过。
    dev = findCudaDevice(argc, (const char **)argv);

    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, dev));

    printf("GPU Device supports SM %d.%d compute capability\n\n", deviceProp.major, deviceProp.minor);

    bool bTestResult = false;

#if CUDART_VERSION >= 2020
    bTestResult = runTest(argc, argv);
#else
    print_NVCC_min_spec(sSDKsample, "2.2", "Version 185");
    exit(EXIT_SUCCESS);
#endif

    exit(bTestResult ? EXIT_SUCCESS : EXIT_FAILURE);
}

////////////////////////////////////////////////////////////////////////////////
//! Compute sum reduction on CPU
//! We use Kahan summation for an accurate sum of large arrays.
//! http://en.wikipedia.org/wiki/Kahan_summation_algorithm
//!
//! @param data       pointer to input data
//! @param size       number of input data elements
////////////////////////////////////////////////////////////////////////////////
template <class T> T reduceCPU(T *data, int size)
{
    // CPU 参考值使用 Kahan 补偿求和。默认 T = float，这里直接取首项，要求 size 至少为 1。
    T sum = data[0];
    T c   = (T)0.0;

    for (int i = 1; i < size; i++) {
        // 本次实际增加的量是 t - sum，和期望的 y 相差 c。下一轮先减去 c 再加新项，补偿舍入误差。
        T y = data[i] - c;
        T t = sum + y;
        c   = (t - sum) - y;
        sum = t;
    }

    return sum;
}

unsigned int nextPow2(unsigned int x)
{
    // 正整数向上取到 2 的幂。例 25 先减成二进制 11000，右移并按位或补成 11111，再加 1 得 32。
    // 先减 1 可以让本来就是 32 的输入仍返回 32。
    --x;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return ++x;
}

////////////////////////////////////////////////////////////////////////////////
// Compute the number of threads and blocks to use for the reduction
// We set threads / block to the minimum of maxThreads and n/2.
////////////////////////////////////////////////////////////////////////////////
void getNumBlocksAndThreads(int n, int maxBlocks, int maxThreads, int &blocks, int &threads)
{
    // blocks、threads 是引用输出。先按每个线程一轮最多读两项来分配，再把块数限制在 maxBlocks 以内。
    // n = 1 虽然在这里设成 1 块 1 线程，仍须留意原核函数中无条件读第二项和固定 32 线程分组的前提。
    if (n == 1) {
        threads = 1;
        blocks  = 1;
    }
    else {
        // 默认 1048576 项，每块 128 线程，先算出 1048576 / (128 × 2) = 4096 块。
        // 课堂例 256 项，maxThreads = 64，得到 2 块。若只剩 64 项，默认上限下用 1 块 × 32 线程。
        threads = (n < maxThreads * 2) ? nextPow2(n / 2) : maxThreads;
        blocks  = max(1, n / (threads * 2));
    }

    // 默认只发出 64 块。剩余数据由核函数的 while 循环跨步读完，每块处理 4096 / 64 = 64 轮。
    // 这里用整数除法，末尾多出来的项也由跨步循环处理。普通启动允许不同批次的块先后驻留在 SM 上。
    blocks = min(maxBlocks, blocks);
}

////////////////////////////////////////////////////////////////////////////////
// This function performs a reduction of the input data multiple times and
// measures the average reduction time.
////////////////////////////////////////////////////////////////////////////////
/*
 * testIterations 表示同一组输入做多少次完整的求和。每次都从 d_idata 重新读，互不累加。
 * 一次求和内要启动几次核函数取决于 multiPass 和阈值。先读下方默认分支，再回头看多次启动。
 * bNeedReadback 为 true 表示最后还要从设备取回 1 个 float。CPU 已做完收尾就可以省掉这次拷贝。
 */
float benchmarkReduce(int                 n,
                      int                 numThreads,
                      int                 numBlocks,
                      int                 maxThreads,
                      int                 maxBlocks,
                      int                 testIterations,
                      bool                multiPass,
                      bool                cpuFinalReduction,
                      int                 cpuFinalThreshold,
                      StopWatchInterface *timer,
                      float              *h_odata,
                      float              *d_idata,
                      float              *d_odata)
{
    float       gpu_result    = 0;
    bool        bNeedReadback = true;
    cudaError_t error;

    for (int i = 0; i < testIterations; ++i) {
        gpu_result          = 0;
        // 每轮计时前由 CPU 把设备计数器设为 0。多次启动路径虽然也会重置它，实际求和时并不取号。
        unsigned int retCnt = 0;
        error               = setRetirementCount(retCnt);
        checkCudaErrors(error);

        // 先等当前设备上此前提交的工作完成，第一轮也会等预热结束。计数器初始化在计时区间之外。
        cudaDeviceSynchronize();
        sdkStartTimer(&timer);

        if (multiPass) {
            // execute the kernel
            // 默认规模第一轮产生 64 个局部和。这里启动的是 reduceMultiPass，写完各块结果就返回。
            reduce(n, numThreads, numBlocks, d_idata, d_odata);

            // check if kernel execution generated an error
            getLastCudaError("Kernel execution failed");

            if (cpuFinalReduction) {
                // sum partial sums from each block on CPU
                // copy result from device to host
                // --multipass --cpufinal 直接取回 64 × 4 = 256 字节。拷贝和 CPU 求和都计入每轮耗时。
                error = cudaMemcpy(h_odata, d_odata, numBlocks * sizeof(float), cudaMemcpyDeviceToHost);
                checkCudaErrors(error);

                for (int i = 0; i < numBlocks; i++) {
                    gpu_result += h_odata[i];
                }

                bNeedReadback = false;
            }
            else {
                // sum partial block sums on GPU
                // s 表示待合并的项数。默认 s = 64、阈值为 1，继续在 GPU 上合并。
                // 若传 --multipass --cputhresh=64，则 64 > 64 不成立，直接走下方 CPU 收尾。
                int s = numBlocks;

                while (s > cpuFinalThreshold) {
                    int threads = 0, blocks = 0;
                    getNumBlocksAndThreads(s, maxBlocks, maxThreads, blocks, threads);

                    // 默认第二轮在同一流中启动，前一轮所有块都写完后才会执行。1 块 × 32 线程读 64 项，
                    // T0 先读下标 0、32，T31 读 31、63，全块归约后由 T0 把总和写回 d_odata[0]。
                    reduce(s, threads, blocks, d_odata, d_odata);

                    // 默认得到 64 / (32 × 2) = 1，结束循环。自定义规模要核对实际 blocks 和整数商。
                    // 若中间轮仍有多个块，还要检查输入输出共用 d_odata 时是否会覆盖其他块尚未读取的项。
                    s = s / (threads * 2);
                }

                if (s > 1) {
                    // copy result from device to host
                    // 剩余数量已降到阈值以内，但仍有多个数。只回传这 s 项，由 CPU 串行合并。
                    error = cudaMemcpy(h_odata, d_odata, s * sizeof(float), cudaMemcpyDeviceToHost);
                    checkCudaErrors(error);

                    for (int i = 0; i < s; i++) {
                        gpu_result += h_odata[i];
                    }

                    bNeedReadback = false;
                }
            }
        }
        else {
            getLastCudaError("Kernel execution failed");

            // execute the kernel
            // 默认走这里。每轮只启动一次，最后取号的块在核函数内部做第二次块内归约。
            // 启动返回时 GPU 可能仍在计算。下面先检查启动错误，真正等待完成的是后面的设备同步。
            reduceSinglePass(n, numThreads, numBlocks, d_idata, d_odata);

            // check if kernel execution generated an error
            getLastCudaError("Kernel execution failed");
        }

        // CPU 等 GPU 完成后才停主机计时器。这里的同步跨越一次完整求和，和核函数内部的块同步作用不同。
        cudaDeviceSynchronize();
        sdkStopTimer(&timer);
    }

    if (bNeedReadback) {
        // copy final sum from device to host
        // 默认 100 轮都用了相同的输入，只在所有计时结束后取最后一轮的第 0 项，共 4 字节。
        error = cudaMemcpy(&gpu_result, d_odata, sizeof(float), cudaMemcpyDeviceToHost);
        checkCudaErrors(error);
    }

    return gpu_result;
}

////////////////////////////////////////////////////////////////////////////////
// This function calls benchmarkReduce multiple times for a range of array sizes
// and prints a report in CSV (comma-separated value) format that can be used
// for generating a "shmoo" plot showing the performance for each kernel
// variation over a wide range of input sizes.
////////////////////////////////////////////////////////////////////////////////
void shmoo(int minN, int maxN, int maxThreads, int maxBlocks)
{
    // 可选的批量计时。先为最大输入分配一次内存，后面不同规模复用同一个输入数组的前缀。
    // create random input data on CPU
    unsigned int bytes = maxN * sizeof(float);

    float *h_idata = (float *)malloc(bytes);

    for (int i = 0; i < maxN; i++) {
        // Keep the numbers small so we don't get truncation error in the sum
        h_idata[i] = (rand() & 0xFF) / (float)RAND_MAX;
    }

    int maxNumBlocks = min(65535, maxN / maxThreads);

    // allocate mem for the result on host side
    float *h_odata = (float *)malloc(maxNumBlocks * sizeof(float));

    // allocate device memory and data
    float *d_idata = NULL;
    float *d_odata = NULL;

    checkCudaErrors(cudaMalloc((void **)&d_idata, bytes));
    checkCudaErrors(cudaMalloc((void **)&d_odata, maxNumBlocks * sizeof(float)));

    // copy data directly to device memory
    checkCudaErrors(cudaMemcpy(d_idata, h_idata, bytes, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_odata, h_idata, maxNumBlocks * sizeof(float), cudaMemcpyHostToDevice));

    // warm-up
    reduce(maxN, maxThreads, maxNumBlocks, d_idata, d_odata);
    int testIterations = 100;

    StopWatchInterface *timer = NULL;
    sdkCreateTimer(&timer);

    // print headers
    printf("N, %d blocks one pass, %d blocks multipass\n", maxBlocks, maxBlocks);

    // 从 1 开始依次翻倍到 33554432。当前代码对每种长度比较单次启动和多次启动两种模式，
    // 每种各做 100 轮，打印平均毫秒数。表头中的 maxBlocks 是上限，小输入实际使用的块数更少。
    for (int i = minN; i <= maxN; i *= 2) {
        printf("%d, ", i);

        for (int multiPass = 0; multiPass <= 1; multiPass++) {
            sdkResetTimer(&timer);
            int numBlocks  = 0;
            int numThreads = 0;
            getNumBlocksAndThreads(i, maxBlocks, maxThreads, numBlocks, numThreads);

            benchmarkReduce(i,
                            numThreads,
                            numBlocks,
                            maxThreads,
                            maxBlocks,
                            testIterations,
                            multiPass == 1,
                            false,
                            1,
                            timer,
                            h_odata,
                            d_idata,
                            d_odata);

            float reduceTime = sdkGetAverageTimerValue(&timer);
            printf("%f%s", reduceTime, multiPass == 0 ? ", " : "\n");
        }
    }

    printf("\n");

    // cleanup
    sdkDeleteTimer(&timer);
    free(h_idata);
    free(h_odata);

    cudaFree(d_idata);
    cudaFree(d_odata);
}

////////////////////////////////////////////////////////////////////////////////
// The main function which runs the reduction test.
////////////////////////////////////////////////////////////////////////////////
bool runTest(int argc, char **argv)
{
    // 默认输入有 2^20 = 1048576 个 float，占 4 MiB。maxThreads 与 maxBlocks 是上限，实际配置稍后算。
    int  size              = 1 << 20; // number of elements to reduce
    int  maxThreads        = 128;     // number of threads per block
    int  maxBlocks         = 64;
    bool cpuFinalReduction = false;
    int  cpuFinalThreshold = 1;
    bool multipass         = false;
    bool bTestResult       = false;

    if (checkCmdLineFlag(argc, (const char **)argv, "n")) {
        size = getCmdLineArgumentInt(argc, (const char **)argv, "n");
    }

    if (checkCmdLineFlag(argc, (const char **)argv, "threads")) {
        maxThreads = getCmdLineArgumentInt(argc, (const char **)argv, "threads");
    }

    if (checkCmdLineFlag(argc, (const char **)argv, "maxblocks")) {
        maxBlocks = getCmdLineArgumentInt(argc, (const char **)argv, "maxblocks");
    }

    printf("%d elements\n", size);
    printf("%d threads (max)\n", maxThreads);

    // --cpufinal 和 --cputhresh 只在多次启动分支生效。单独传 --cpufinal 仍由最后取号的块合并。
    cpuFinalReduction = checkCmdLineFlag(argc, (const char **)argv, "cpufinal");
    multipass         = checkCmdLineFlag(argc, (const char **)argv, "multipass");

    if (checkCmdLineFlag(argc, (const char **)argv, "cputhresh")) {
        cpuFinalThreshold = getCmdLineArgumentInt(argc, (const char **)argv, "cputhresh");
    }

    bool runShmoo = checkCmdLineFlag(argc, (const char **)argv, "shmoo");

    if (runShmoo) {
        // 批量计时不做下方 CPU 数值校验，原代码也没有把 bTestResult 置为 true。读结果时留意其退出码。
        shmoo(1, 33554432, maxThreads, maxBlocks);
    }
    else {
        // create random input data on CPU
        unsigned int bytes = size * sizeof(float);

        float *h_idata = (float *)malloc(bytes);

        // rand() 只保留低 8 位再除以 RAND_MAX，所以每项都很小。即使设 n = 256 也不会得到 32896，
        // 课堂用的 1～256 在独立对照实验中填入，方便逐项验算。
        for (int i = 0; i < size; i++) {
            // Keep the numbers small so we don't get truncation error in the sum
            h_idata[i] = (rand() & 0xFF) / (float)RAND_MAX;
        }

        int numBlocks  = 0;
        int numThreads = 0;
        getNumBlocksAndThreads(size, maxBlocks, maxThreads, numBlocks, numThreads);

        // 只发出一块时，第一轮就是最终结果，不需要 CPU 再合并多份局部和。
        if (numBlocks == 1) {
            cpuFinalThreshold = 1;
        }

        // allocate mem for the result on host side
        // h_odata 需要能容纳全部局部和，留给 CPU 收尾路径使用。默认 64 项，共 256 字节。
        float *h_odata = (float *)malloc(numBlocks * sizeof(float));

        printf("%d blocks\n", numBlocks);

        // allocate device memory and data
        float *d_idata = NULL;
        float *d_odata = NULL;

        // d_idata 放原始输入，d_odata 按块数分配。即便最后只回传 4 字节，也要给每个块留出写入位置。
        checkCudaErrors(cudaMalloc((void **)&d_idata, bytes));
        checkCudaErrors(cudaMalloc((void **)&d_odata, numBlocks * sizeof(float)));

        // copy data directly to device memory
        checkCudaErrors(cudaMemcpy(d_idata, h_idata, bytes, cudaMemcpyHostToDevice));
        // 第二次拷贝用输入前几项初始化输出。正常启动时每个块都会覆盖对应槽位，求和不依赖这些初值。
        checkCudaErrors(cudaMemcpy(d_odata, h_idata, numBlocks * sizeof(float), cudaMemcpyHostToDevice));

        // warm-up
        // 两种模式都先用 reduce 预热一轮，生成的局部和稍后会被覆盖。正式计时才按 multipass 选择路径。
        reduce(size, numThreads, numBlocks, d_idata, d_odata);
        int testIterations = 100;

        StopWatchInterface *timer = 0;
        sdkCreateTimer(&timer);

        float gpu_result = 0;

        gpu_result = benchmarkReduce(size,
                                     numThreads,
                                     numBlocks,
                                     maxThreads,
                                     maxBlocks,
                                     testIterations,
                                     multipass,
                                     cpuFinalReduction,
                                     cpuFinalThreshold,
                                     timer,
                                     h_odata,
                                     d_idata,
                                     d_odata);

        // SDK 计时器给出每轮平均毫秒数。有效带宽按原始输入字节数除以耗时估算。
        // 这里 sizeof(int) 与 sizeof(float) 在本平台同为 4。字节 / 毫秒再除以 10^6 得十进制 GB/s。
        // 分子没有统计中间数组、原子操作和回传流量，因此这个值不能直接当成显存总线实测带宽。
        float reduceTime = sdkGetAverageTimerValue(&timer);
        printf("Average time: %f ms\n", reduceTime);
        printf("Bandwidth:    %f GB/s\n\n", (size * sizeof(int)) / (reduceTime * 1.0e6));

        // compute reference solution
        float cpu_result = reduceCPU<float>(h_idata, size);

        printf("GPU result = %0.12f\n", gpu_result);
        printf("CPU result = %0.12f\n", cpu_result);

        // GPU 树形相加与 CPU 补偿求和的加法顺序不同，浮点末位可能不同。这里比较绝对误差。
        // 默认 size 下容差约为 0.01049。小输入做调试时，最好同时核对每块的局部和和最终值。
        double threshold = 1e-8 * size;
        double diff      = abs((double)gpu_result - (double)cpu_result);
        bTestResult      = (diff < threshold);

        // cleanup
        // 计时器交给 SDK 销毁，主机 malloc 配对 free，设备 cudaMalloc 配对 cudaFree。
        sdkDeleteTimer(&timer);

        free(h_idata);
        free(h_odata);
        cudaFree(d_idata);
        cudaFree(d_odata);
    }

    return bTestResult;
}

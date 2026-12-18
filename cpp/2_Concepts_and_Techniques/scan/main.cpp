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

#include <cuda_runtime.h>
#include <helper_cuda.h>
#include <helper_functions.h>

#include "scan_common.h"

/**
 * 建议先看 scan_gold.cpp 的 scanExclusiveHost，再看 scan.cu 的 scan1Inclusive 和 scan4Exclusive。
 * 回到这里观察整批数据怎样分组，然后沿 scanExclusiveLarge 看三个核函数如何交接。图解见同目录 scan.html。
 *
 * 下标从 0 开始。本文件中的 N 是整批元素数，arrayLength 是单个数组的长度，N / arrayLength 是数组个数。
 * 例如同样是 1～16，按长度 4 分成四组时，原下标 4 的元素是新组的开头，输出 0。
 * 按长度 16 看成一组时，同一位置前面有 1、2、3、4，输出 10。实际启动时整批包含许多这样的组。
 */
int main(int argc, char **argv)
{
    printf("%s Starting...\n\n", argv[0]);

    // Use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    findCudaDevice(argc, (const char **)argv);

    // 三个 h_ 指针都在主机侧。h_OutputGPU 接收从显存回读的结果，供 CPU 与 h_OutputCPU 逐项核对。
    uint               *d_Input, *d_Output;
    uint               *h_Input, *h_OutputCPU, *h_OutputGPU;
    StopWatchInterface *hTimer = NULL;
    // 13 × 2^19 = 6815744。每个 uint 占 4 字节，单个输入或输出缓冲区为 26 MiB。
    // 这个数量能被所有测试长度整除。两个测试循环始终处理同样多的元素，只改变每组的边界。
    const uint          N      = 13 * 1048576 / 2;

    printf("Allocating and initializing host arrays...\n");
    sdkCreateTimer(&hTimer);
    h_Input     = (uint *)malloc(N * sizeof(uint));
    h_OutputCPU = (uint *)malloc(N * sizeof(uint));
    h_OutputGPU = (uint *)malloc(N * sizeof(uint));
    // 同一个环境下固定随机种子便于复测。课堂推导和 scan.html 用连续整数，不能拿那些数值直接比对 rand()。
    srand(2009);

    for (uint i = 0; i < N; i++) {
        h_Input[i] = rand();
    }

    printf("Allocating and initializing CUDA arrays...\n");
    // 输入和输出分开申请。长数组的第二步需要同时读第一步的结果和原输入对应的最后一项。
    checkCudaErrors(cudaMalloc((void **)&d_Input, N * sizeof(uint)));
    checkCudaErrors(cudaMalloc((void **)&d_Output, N * sizeof(uint)));
    // 只拷入一次，后面的各次启动都读取 d_Input，反复覆盖 d_Output。初次传输发生在计时之前。
    checkCudaErrors(cudaMemcpy(d_Input, h_Input, N * sizeof(uint), cudaMemcpyHostToDevice));

    printf("Initializing CUDA-C scan...\n\n");
    // 进入 scan.cu 申请长数组用的临时显存 d_Buf。本次申请在后续所有长度和重复测试之间复用。
    initScan();

    // globalFlag 汇总所有长度的校验结果。szWorkgroup 接收每块线程数，真正的前缀和由 d_Output 带回。
    int       globalFlag = 1;
    size_t    szWorkgroup;
    // 每个长度测量 100 次独立扫描，分摊一次计时中的波动。上一次的输出不会当作下一次的输入。
    const int iCycles = 100;
    printf("*** Running GPU scan for short arrays (%d identical iterations)...\n\n", iCycles);

    // 短数组共有 9 种长度。每次左移一位，依次测 4、8、16、32、64、128、256、512、1024。
    // 例如长度为 16 时，共有 425984 个独立数组。每个块处理 1024 项，正好容纳 64 个这样的数组。
    for (uint arrayLength = MIN_SHORT_ARRAY_SIZE; arrayLength <= MAX_SHORT_ARRAY_SIZE; arrayLength <<= 1) {
        printf("Running scan for %u elements (%u arrays)...\n", arrayLength, N / arrayLength);
        // 计时器在 CPU 端。开始前先等当前设备之前的工作完成，重置上一组的累计时间。
        checkCudaErrors(cudaDeviceSynchronize());
        sdkResetTimer(&hTimer);
        sdkStartTimer(&hTimer);

        for (int i = 0; i < iCycles; i++) {
            // 进入 scan.cu 的短数组入口。第四个参数以 uint 为单位，核函数内部才转换到每线程一个 uint4。
            szWorkgroup = scanExclusiveShort(d_Output, d_Input, N / arrayLength, arrayLength);
        }

        // 主机等待本次 100 轮 GPU 工作完成再停表。否则可能只量到提交命令的时间。
        checkCudaErrors(cudaDeviceSynchronize());
        sdkStopTimer(&hTimer);
        // SDK 计时器返回毫秒。先乘 10^-3 化成秒，再除以 100，得到平均每次处理整批 N 项所用的秒数。
        double timerValue = 1.0e-3 * sdkGetTimerValue(&hTimer) / iCycles;

        printf("Validating the results...\n");
        printf("...reading back GPU results\n");
        // 只取最后一次扫描的输出。显存回读、CPU 参考计算和逐项比较都在计时区间之外。
        checkCudaErrors(cudaMemcpy(h_OutputGPU, d_Output, N * sizeof(uint), cudaMemcpyDeviceToHost));

        printf(" ...scanExclusiveHost()\n");
        // 同一份原始输入交给 scan_gold.cpp，用与 GPU 相同的 batchSize 和 arrayLength。
        scanExclusiveHost(h_OutputCPU, h_Input, N / arrayLength, arrayLength);

        // Compare GPU results with CPU results and accumulate error for this test
        printf(" ...comparing the results\n");
        int localFlag = 1;

        // 比较全部 N 个位置。只核对最后一个数会漏掉中间位置的错误，也可能漏掉分组边界处的错误。
        for (uint i = 0; i < N; i++) {
            if (h_OutputCPU[i] != h_OutputGPU[i]) {
                localFlag = 0;
                break;
            }
        }

        // Log message on individual test result, then accumulate to global flag
        printf(" ...Results %s\n\n", (localFlag == 1) ? "Match" : "DON'T Match !!!");
        // 任何一个长度失败后，后续长度即使通过也无法把 globalFlag 恢复成 1。
        globalFlag = globalFlag && localFlag;

        // Data log
        // 只在短数组最长的 1024 项这一档打印性能。一次处理 6656 个数组，共 6815744 项。
        // 下方原式的分子和 Size 都只取了 arrayLength。按整批吞吐量计算，应为 1.0e-6 * N / timerValue，
        // 单位是每秒百万个元素。用相同耗时换算，这一档的整批速率是原打印值的 6656 倍。向上游提交的修正见 PR #480。
        if (arrayLength == MAX_SHORT_ARRAY_SIZE) {
            printf("\n");
            printf("scan, Throughput = %.4f MElements/s, Time = %.5f s, Size = %u "
                   "Elements, NumDevsUsed = %u, Workgroup = %u\n",
                   (1.0e-6 * (double)arrayLength / timerValue),
                   timerValue,
                   (unsigned int)arrayLength,
                   1,
                   (unsigned int)szWorkgroup);
            printf("\n");
        }
    }

    printf("***Running GPU scan for large arrays (%u identical iterations)...\n\n", iCycles);

    // 长数组共 8 种长度，从 2048 到 262144。这里一个数组跨多个块，分组边界依然由 arrayLength 决定。
    for (uint arrayLength = MIN_LARGE_ARRAY_SIZE; arrayLength <= MAX_LARGE_ARRAY_SIZE; arrayLength <<= 1) {
        printf("Running scan for %u elements (%u arrays)...\n", arrayLength, N / arrayLength);
        checkCudaErrors(cudaDeviceSynchronize());
        sdkResetTimer(&hTimer);
        sdkStartTimer(&hTimer);

        for (int i = 0; i < iCycles; i++) {
            // 长度 2048 时，batchSize = 3328。一次调用依次启动 6656、26、6656 个块。
            // 先各块单独计算，再求块偏移量，最后把偏移量加回。一次测试的 100 次调用共提交 300 次核函数启动。
            szWorkgroup = scanExclusiveLarge(d_Output, d_Input, N / arrayLength, arrayLength);
        }

        // 三个核函数之间由同一流的执行顺序保证依赖。这里只在 100 次调用结束后统一等待，计算整批平均时间。
        checkCudaErrors(cudaDeviceSynchronize());
        sdkStopTimer(&hTimer);
        double timerValue = 1.0e-3 * sdkGetTimerValue(&hTimer) / iCycles;

        printf("Validating the results...\n");
        printf("...reading back GPU results\n");
        checkCudaErrors(cudaMemcpy(h_OutputGPU, d_Output, N * sizeof(uint), cudaMemcpyDeviceToHost));

        printf("...scanExclusiveHost()\n");
        // CPU 仍按原数组长度求和，无需模仿 GPU 的分块过程。这样可以检查跨块偏移有没有漏加或跨组累加。
        scanExclusiveHost(h_OutputCPU, h_Input, N / arrayLength, arrayLength);

        // Compare GPU results with CPU results and accumulate error for this test
        printf(" ...comparing the results\n");
        int localFlag = 1;

        for (uint i = 0; i < N; i++) {
            if (h_OutputCPU[i] != h_OutputGPU[i]) {
                localFlag = 0;
                break;
            }
        }

        // Log message on individual test result, then accumulate to global flag
        printf(" ...Results %s\n\n", (localFlag == 1) ? "Match" : "DON'T Match !!!");
        globalFlag = globalFlag && localFlag;

        // Data log
        // 最长的 262144 项数组每批有 26 个，计时包含全部 26 个。整批速率是原式结果的 26 倍。
        // 这里的 26 表示本批独立数组个数。长度为 2048 时第二个核函数也启动 26 个块，两个数字含义不同。
        if (arrayLength == MAX_LARGE_ARRAY_SIZE) {
            printf("\n");
            printf("scan, Throughput = %.4f MElements/s, Time = %.5f s, Size = %u "
                   "Elements, NumDevsUsed = %u, Workgroup = %u\n",
                   (1.0e-6 * (double)arrayLength / timerValue),
                   timerValue,
                   (unsigned int)arrayLength,
                   1,
                   (unsigned int)szWorkgroup);
            printf("\n");
        }
    }

    printf("Shutting down...\n");
    // closeScan 释放内部的 d_Buf。随后由 main 释放自己申请的两个设备缓冲区和 SDK 计时器。
    // 上面用 malloc 申请的三块主机内存没有显式 free，示例退出时由系统收回。在长驻进程中应配对释放。
    closeScan();
    checkCudaErrors(cudaFree(d_Output));
    checkCudaErrors(cudaFree(d_Input));

    sdkDeleteTimer(&hTimer);

    // pass or fail (cumulative... all tests in the loop)
    // 检查所有长度的结果。原例成功时能看到 9 + 8 = 17 次 Results Match，进程返回成功状态。
    exit(globalFlag ? EXIT_SUCCESS : EXIT_FAILURE);
}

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
 * This sample illustrates the usage of CUDA events for both GPU timing and
 * overlapping CPU and GPU execution.  Events are inserted into a stream
 * of CUDA calls.  Since CUDA stream calls are asynchronous, the CPU can
 * perform computations while GPU is executing (including DMA memcopies
 * between the host and device).  CPU can query CUDA events to determine
 * whether GPU has completed tasks.
 *
 * 读这个例子时，注意区分 CPU 提交任务和 GPU 完成任务这两个时刻。
 * CPU 可以连续提交异步拷贝和核函数，随后一边计数，一边查询 GPU 的进度。
 * 同一条默认流中的执行顺序是 start → 拷入 → 每个元素加 26 → 拷回 → stop。
 */

// includes, system
#include <stdio.h>

// includes CUDA Runtime
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

// includes, project
#include <helper_cuda.h>
#include <helper_functions.h> // helper utility functions

__global__ void increment_kernel(int *g_data, int inc_value)
{
    // blockIdx.x 和 threadIdx.x 都从 0 开始。块 1 的线程 3 处理下标 1 × 512 + 3 = 515。
    int idx     = blockIdx.x * blockDim.x + threadIdx.x;
    g_data[idx] = g_data[idx] + inc_value;
}

bool correct_output(int *data, const int n, const int x)
{
    for (int i = 0; i < n; i++)
        if (data[i] != x) {
            printf("Error! data[%d] = %d, ref = %d\n", i, data[i], x);
            return false;
        }

    return true;
}

int main(int argc, char *argv[])
{
    int            devID;
    cudaDeviceProp deviceProps;

    printf("[%s] - Starting...\n", argv[0]);

    // This will pick the best possible CUDA capable device
    devID = findCudaDevice(argc, (const char **)argv);

    // get device name
    checkCudaErrors(cudaGetDeviceProperties(&deviceProps, devID));
    printf("CUDA device [%s]\n", deviceProps.name);

    int n      = 16 * 1024 * 1024;
    int nbytes = n * sizeof(int);
    int value  = 26;

    // allocate host memory
    int *a = 0;
    // a 指向锁页主机内存，供 cudaMemcpyAsync 异步传输。每次拷贝 16,777,216 个 int，共 64 MiB。
    checkCudaErrors(cudaMallocHost((void **)&a, nbytes));
    memset(a, 0, nbytes);

    // allocate device memory
    int *d_a = 0;
    checkCudaErrors(cudaMalloc((void **)&d_a, nbytes));
    // cudaMemset 按字节填入 0xFF。第一次拷入会用 a 中的零覆盖这些字节。
    checkCudaErrors(cudaMemset(d_a, 255, nbytes));

    // set kernel launch configuration
    // dim3 省略的 z 默认为 1。这里 y、z 都为 1，网格和线程块都是一维的。
    // threads.x 表示每块 512 个线程，blocks.x = n / 512 = 32768。这里恰好整除，每个元素对应一个线程。
    dim3 threads = dim3(512, 1);
    dim3 blocks  = dim3(n / threads.x, 1);

    // create cuda event handles
    // 这里只创建两个支持计时的 CUDA 事件。稍后 GPU 执行到流中的事件时才记录时间戳。
    cudaEvent_t start, stop;
    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));

    // 这是 CPU 端的秒表。创建并清零后，到 sdkStartTimer 才开始计时。
    StopWatchInterface *timer = NULL;
    sdkCreateTimer(&timer);
    sdkResetTimer(&timer);

    // 先等前面的设备初始化操作完成，把这部分工作排除在计时区间之外。
    checkCudaErrors(cudaDeviceSynchronize());
    float gpu_time = 0.0f;

    // asynchronously issue work to the GPU (all to stream 0)
    // cudaProfilerStart 和 cudaProfilerStop 控制性能分析工具的采集范围。checkCudaErrors 检查返回值。
    checkCudaErrors(cudaProfilerStart());
    // 用 CPU 时钟测量下面五次 CUDA 调用的耗时，不包含后面的轮询。
    sdkStartTimer(&timer);
    // 第二个参数 0 指默认流。CPU 把 start 放入队列，GPU 执行到这里时用自己的时钟记下 T1。
    cudaEventRecord(start, 0);
    // 两次拷贝和核函数都提交到同一条流。CPU 可以先提交下一步，GPU 仍按流中的顺序执行。
    cudaMemcpyAsync(d_a, a, nbytes, cudaMemcpyHostToDevice, 0);
    // 启动参数的两个 0 分别表示额外的动态共享内存为 0 字节、使用默认流。核函数会等拷入完成。
    increment_kernel<<<blocks, threads, 0, 0>>>(d_a, value);
    cudaMemcpyAsync(a, d_a, nbytes, cudaMemcpyDeviceToHost, 0);
    // GPU 完成拷回并执行到 stop 时才记下 T2。CPU 提交完 stop 就可以停表，此时 GPU 可能还在工作。
    cudaEventRecord(stop, 0);
    sdkStopTimer(&timer);
    checkCudaErrors(cudaProfilerStop());

    // have CPU do some work while waiting for stage 1 to finish
    unsigned long int counter = 0;

    // cudaEventQuery 立即查询进度。每次返回 cudaErrorNotReady，CPU 就用 counter++ 模拟做一点其他工作。
    // 返回 cudaSuccess 表示这条流已执行到 stop，CPU 可以读取 a。首次查询就成功时，counter 为 0。
    while (cudaEventQuery(stop) == cudaErrorNotReady) {
        counter++;
    }

    // gpu_time = T2 - T1（毫秒），包括拷入、核函数和拷回。过早读取时间差可能得到 cudaErrorNotReady。
    // 若只想测核函数，可把 start 和 stop 紧挨着放在核函数调用前后。
    // 这样 stop 会排在拷回之前，校验 a 前还需用 cudaStreamSynchronize(0) 等待拷回完成。
    checkCudaErrors(cudaEventElapsedTime(&gpu_time, start, stop));

    // print the cpu and gpu times
    printf("time spent executing by the GPU: %.2f\n", gpu_time);
    printf("time spent by CPU in CUDA calls: %.2f\n", sdkGetTimerValue(&timer));
    printf("CPU executed %lu iterations while waiting for GPU to finish\n", counter);

    // check the output for correctness
    // 输入元素全为 0，每个线程加一次 value，拷回后每个元素都应等于 26。
    bool bFinalResults = correct_output(a, n, value);

    // release resources
    checkCudaErrors(cudaEventDestroy(start));
    checkCudaErrors(cudaEventDestroy(stop));
    checkCudaErrors(cudaFreeHost(a));
    checkCudaErrors(cudaFree(d_a));

    exit(bFinalResults ? EXIT_SUCCESS : EXIT_FAILURE);
}

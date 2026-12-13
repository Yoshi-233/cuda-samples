/* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
 * simpleCallback
 * --------------
 * An example of a heterogeneous pipeline in the form:
 *
 *      CPU pre-process  ->  GPU kernel  ->  CPU post-process
 *
 * CPU 工作线程先准备输入，再把四项任务依次提交到同一条流。
 * 拷入 GPU → incrementKernel 逐元素加 1 → 拷回 CPU → 在 CPU 上执行 postprocess。
 * 把回调排在拷回之后，CUDA 会在结果就绪时调用它，CPU 无需像 asyncAPI 示例那样反复调用 cudaEventQuery。
 *
 * The whole pipeline is coordinated by a *single* CUDA stream. A stream
 * executes the operations enqueued on it in order, so we can simply push work
 * onto it and let CUDA take care of ordering and dependencies for us.
 *
 * Two different "CPU" mechanisms appear in this sample so you can see how they
 * differ:
 *
 *    1. The CPU pre-processing runs on a dedicated worker thread created with
 *      C++ std::thread. This shows how ordinary host-side threading can be
 *      combined with CUDA. The worker fills the input buffer and then enqueues
 *      the GPU pipeline itself; main joins it and waits on the stream.
 *
 *   2. The CPU post-processing is scheduled *on the stream itself* with
 *      cudaLaunchHostFunc(). CUDA calls our host function automatically once all
 *      the preceding stream work (copies + kernel) has completed. This is the
 *      modern, non-deprecated replacement for cudaStreamAddCallback().
 *
 * IMPORTANT rule for cudaLaunchHostFunc callbacks:
 *   The host function must NOT call any CUDA runtime/driver API (no cudaMalloc,
 *   cudaFree, kernel launches, etc.). It should only do plain CPU work.
 *
 * NOTE: For clarity this sample intentionally omits CUDA error checking. Real
 * applications should check the return code of every CUDA call.
 */

// System includes
#include <cstdio>
#include <cstdlib>

#include <thread>    // std::thread — C++11 standard threading

// CUDA runtime
#include <cuda_runtime.h>

const int NumElements = 100000;

// Everything a single pipeline needs. Passed by pointer to both the 
// std::thread worker and to the stream host-function callback.
// main、preprocess 和 postprocess 共用同一个 Workload。它和缓冲区都要保持有效，直到回调返回。
struct Workload
{
    int          id      = 0;       // arbitrary tag added to each element
    int         *h_data  = nullptr; // pinned host buffer (fast async copies)
    int         *d_data  = nullptr; // device buffer
    cudaStream_t stream  = nullptr; // the single stream that orders all the work
    bool         success = false;   // set by the post-processing callback
};

// GPU kernel: increment every element by one.
__global__ void incrementKernel(int *data, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // 391 个块 × 每块 256 个线程 = 100096 个线程。最后 96 个线程跳过读写，避免越界。
    if (i < n) {
        data[i] += 1;
    }
}

// Forward declaration: postprocess is defined below but called from preprocess.
void CUDART_CB postprocess(void *arg);

// Worker thread: CPU pre-processing + full GPU pipeline enqueue.
//
// std::thread passes arguments with their actual types, so no void* casting
// is needed. This thread fills the input buffer, then enqueues the full GPU
// pipeline (H2D, kernel, D2H, host func) onto the workload's stream.
void preprocess(Workload *workload)
{
    // Stage 1: CPU pre-processing ----------------------------------
    printf("[thread]    Stage 1: CPU pre-processing on a worker thread...\n");
    // main 将 id 设为 42，前三个输入依次为 42、43、44。
    for (int i = 0; i < NumElements; ++i) {
        workload->h_data[i] = workload->id + i;
    }
    printf("[thread]    Filled %d elements. First 3 inputs: %d, %d, %d\n\n",
           NumElements, workload->h_data[0], workload->h_data[1], workload->h_data[2]);

    // Stage 2: enqueue GPU work from this thread -------------------
    const size_t  bytes          = NumElements * sizeof(int);
    const int     threadsPerBlock = 256;
    const int     blocks          = (NumElements + threadsPerBlock - 1) / threadsPerBlock;

    printf("[thread]    Stage 2: enqueuing H2D copy, kernel, D2H copy on the stream\n");
    // 工作线程可以连续提交这三步。流内按顺序执行，核函数等拷入完成，拷回等核函数完成。
    cudaMemcpyAsync(workload->d_data, workload->h_data, bytes, cudaMemcpyHostToDevice, workload->stream);
    incrementKernel<<<blocks, threadsPerBlock, 0, workload->stream>>>(workload->d_data, NumElements);
    cudaMemcpyAsync(workload->h_data, workload->d_data, bytes, cudaMemcpyDeviceToHost, workload->stream);

    // Stage 3: schedule CPU post-processing on the stream -----------
    printf("[thread]    Registering post-processing callback with cudaLaunchHostFunc\n\n");
    // 三个参数依次是流、回调函数、回调参数。等这条流的前三步全部完成，CUDA 才会调用 postprocess(workload)。
    // 若在这里直接调用 postprocess(workload)，异步拷回可能还没完成，CPU 就会过早读取 h_data。
    cudaLaunchHostFunc(workload->stream, postprocess, workload);
}

// Stage 3: CPU post-processing, scheduled on the stream via cudaLaunchHostFunc.
//
// CUDA invokes this automatically once the H2D copy, the kernel, and the D2H
// copy that precede it on the stream have all finished. Every element should
// now equal its original value plus one (from the kernel).
//
// Reminder: DO NOT call any CUDA API from inside this function.
// 回调在 CPU 上执行，内部不能调用 CUDA API。同一条流中排在它之后的任务要等它返回才能继续。
void CUDART_CB postprocess(void *arg)
{
    // recover the typed pointer from the callback's void* arg
    // arg 就是 cudaLaunchHostFunc 的第三个参数。转回 Workload* 后即可访问原来的缓冲区。
    auto *workload = static_cast<Workload *>(arg);

    // Stage 3: CPU post-processing — runs automatically when all stream work above is done
    printf("[host func] Stage 3: callback fired automatically - the GPU work is done!\n");
    printf("[host func] First 3 results: %d, %d, %d (each input +1)\n",
           workload->h_data[0], workload->h_data[1], workload->h_data[2]);

    // 此时拷回已经完成，可以安全读取 h_data。前三个结果应为 43、44、45，逐项检查后把结果传给 main。
    bool verify = true;
    for (int i = 0; i < NumElements; ++i) {
        if (workload->h_data[i] != workload->id + i + 1) {
            verify = false;
            break;
        }
    }
    workload->success = verify;
    printf("[host func] Verified all %d results: %s\n", NumElements, verify ? "PASS" : "MISMATCH");
}

int main()
{
    printf("=====================================================\n");
    printf("  simpleCallback: CPU -> GPU -> CPU pipeline demo\n");
    printf("=====================================================\n");

    // Use the first available CUDA device.
    int devID = 0;
    cudaSetDevice(devID);

    int major = 0, minor = 0, smCount = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, devID);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, devID);
    cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, devID);
    printf("Using GPU %d: compute capability %d.%d, %d SMs\n", devID, major, minor, smCount);

    // Allocate resources 
    Workload workload;
    workload.id = 42; // Any number can be used

    // Pinned (page-locked) host memory enables true asynchronous copies.
    // h_data 是锁页主机内存，既保存输入，也接收拷回的结果。d_data 是 GPU 原地加 1 的设备缓冲区。
    const size_t bytes = NumElements * sizeof(int);
    cudaMallocHost(&workload.h_data, bytes);
    cudaMalloc(&workload.d_data, bytes);
    cudaStreamCreate(&workload.stream);

    // Launch worker thread; it fills the buffer AND enqueues the full GPU pipeline.
    std::thread worker(preprocess, &workload);
    // join 只等工作线程结束，确保四项任务都已提交。此时 GPU 或回调仍可能在执行。
    worker.join();
    printf("[main]      Worker thread joined; GPU work has been enqueued.\n");

    // Block until the whole pipeline (including the host function) is complete.
    printf("[main]      Waiting for the stream (and callback) to finish...\n\n");
    // 回调由 CUDA 自动触发。主线程在这里等整条流完成，随后才能释放缓冲区并读取回调写入的 success。
    cudaStreamSynchronize(workload.stream);

    // Clean up
    // Safe to call CUDA APIs here: we are back on the main thread, not inside
    // the host-function callback.
    cudaStreamDestroy(workload.stream);
    cudaFree(workload.d_data);
    cudaFreeHost(workload.h_data);

    printf("\n[main]      Pipeline complete. Result: %s\n", workload.success ? "SUCCESS" : "FAILURE");
    return workload.success ? EXIT_SUCCESS : EXIT_FAILURE;
}

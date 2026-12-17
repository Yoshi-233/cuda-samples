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

/* Simple example demonstrating how to use MPI with CUDA
 *
 *  Generate some random numbers on one node.
 *  Dispatch them to all nodes.
 *  Compute their square root on each node's GPU.
 *  Compute the average of the results using MPI.
 *
 *  simpleMPI.cu: GPU part, compiled with nvcc
 */

#include <iostream>
using std::cerr;
using std::endl;

#include "simpleMPI.h"

// Error handling macro
// CUDA 调用返回错误时，打印调用表达式并转到 simpleMPI.cpp 的 my_abort，通知 MPI 终止任务。
#define CUDA_CHECK(call)                                                     \
    if ((call) != cudaSuccess) {                                             \
        cudaError_t err = cudaGetLastError();                                \
        cerr << "CUDA error calling \"" #call "\", code is " << err << endl; \
        my_abort(err);                                                       \
    }

// Device code
// Very simple GPU Kernel that computes square roots of input numbers
__global__ void simpleMPIKernel(float *input, float *output)
{
    /*
     * tid 从本进程这段数据的起点开始计算。下标从 0 开始，块 3 的线程 5 得到 3 × 256 + 5 = 773。
     * rank 0 的这个线程处理原数组下标 773，rank 1 的同号线程处理原数组下标 2560000 + 773。
     * MPI_Scatter 已经分好段，所以两个进程中对应的线程都用段内下标 773 访问各自的数组。
     */
    int tid     = blockIdx.x * blockDim.x + threadIdx.x;
    // 假设 rank 1 收到的 input[773] 是 0.25，这个线程求平方根，将 0.5 写入 output[773]。
    output[tid] = sqrt(input[tid]);
}

// Initialize an array with random data (between 0 and 1)
void initData(float *data, int dataSize)
{
    // main 中只有 rank 0 调用这个普通主机函数。data 指向完整数组 dataRoot。
    for (int i = 0; i < dataSize; i++) {
        // 先把 rand() 的结果转成 float 再做除法，保留 0 到 1 之间的小数部分。
        data[i] = (float)rand() / RAND_MAX;
    }
}

// CUDA computation on each node
// No MPI here, only CUDA
void computeGPU(float *hostData, int blockSize, int gridSize)
{
    // hostData 指向调用进程的 dataNode。每个进程只处理自己收到的 2560000 个元素。
    int dataSize = blockSize * gridSize;

    // Allocate data on GPU memory
    /*
     * 本例没有调用 cudaSetDevice。每个进程默认使用自己可见的设备 0。
     * 如果两个进程在同一台机器上且可见设备列表相同，它们可能使用同一张卡。
     * MPI 的 rank 决定收到哪段数据，选用哪张 GPU 取决于可见设备和 CUDA 当前设备。
     */
    float *deviceInputData = NULL;
    // &deviceInputData 接收显存地址。CUDA 按字节计数，每个输入数组占 2560000 × 4 字节。
    CUDA_CHECK(cudaMalloc((void **)&deviceInputData, dataSize * sizeof(float)));

    // 输出另占一块同样大小的显存，内核读取输入数组，写入输出数组。
    float *deviceOutputData = NULL;
    CUDA_CHECK(cudaMalloc((void **)&deviceOutputData, dataSize * sizeof(float)));

    // Copy to GPU memory
    // rank 1 的 hostData[773] 来自原始 dataRoot[2560773]，上传后对应 deviceInputData[773]。
    CUDA_CHECK(cudaMemcpy(deviceInputData, hostData, dataSize * sizeof(float), cudaMemcpyHostToDevice));

    // Run kernel
    // 启动参数按网格、线程块的顺序填写。总线程数恰好等于元素数，内核省去了边界判断。
    simpleMPIKernel<<<gridSize, blockSize>>>(deviceInputData, deviceOutputData);

    // Copy data back to CPU memory
    // 同一默认流先算完再回传。此次 cudaMemcpy 返回后，CPU 可以直接读取 hostData 中的结果。
    // 沿用上面的假设，rank 1 的 dataNode[773] 已从 0.25 变成 0.5。
    CUDA_CHECK(cudaMemcpy(hostData, deviceOutputData, dataSize * sizeof(float), cudaMemcpyDeviceToHost));

    // Free GPU memory
    // 本函数只释放两块显存。主机数组仍归 main 所有，接下来还要用它求局部和。
    CUDA_CHECK(cudaFree(deviceInputData));
    CUDA_CHECK(cudaFree(deviceOutputData));
}

float sum(float *data, int size)
{
    // sum 是普通的主机函数。每个进程用 CPU 累加自己那一段的平方根。
    float accum = 0.f;

    for (int i = 0; i < size; i++) {
        accum += data[i];
    }

    // 返回 simpleMPI.cpp 后，这一个数存入 sumNode，随后参加 MPI_Reduce。
    return accum;
}

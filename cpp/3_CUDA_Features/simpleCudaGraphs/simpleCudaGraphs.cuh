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
 * Shared code for the simpleCudaGraphs sample. Both the explicit-graph and
 * stream-capture demos build a graph around the same two-pass reduction, so the
 * reduction kernels, the host callback and its data type, and the input-fill
 * helper live here to avoid duplicating them across the two .cu files.
 */

#pragma once

#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// 两个 .cu 都用这份头文件。每块线程数既是启动配置，也是下面 CUB 块归约的模板参数，两者应保持一致。
// 第一层恰巧也是 512 个块。网格大小和块大小是两个独立的量，第二层就只有 1 个块。
#define THREADS_PER_BLOCK 512

// Payload passed to the host-callback node: the demo name and the reduced result.
// 两种建图方法最终都会把 &hostFnData 传给同一个回调。fn_name 区分版本，data 指向主机上的 result_h。
typedef struct callBackData
{
    const char *fn_name;
    double     *data;
} callBackData_t;

// Host-callback node body: prints the reduced result, then resets it for the next launch.
// 这是在 CPU 上执行的图节点。它必须排在 D2H 之后，否则可能读到上一轮的值或未完成的回拷。
// 回调返回后，依赖这个节点的工作才能继续。回调内部不要调用 CUDA API，也不要等待排在它后面的工作。
inline void CUDART_CB myHostNodeCallback(void *data)
{
    // 第一次取回参数结构体，第二次从结构体取得 &result_h。这里可以直接解引用主机地址。
    callBackData_t *tmp    = (callBackData_t *)(data);
    double         *result = (double *)(tmp->data);
    // 本机两种原版首次都打印 0.996214。临时副本把所有输入换成 1.0f 时，这里打印 16777216.000000。
    printf("[%s] Host callback final reduced sum = %lf\n", tmp->fn_name, *result);
    // 只重置 CPU 上的 result_h。同步完成后再查看该变量就会看到 0。设备上的 result_d 由下一轮核函数重新写。
    *result = 0.0; // reset the result
}

// Fill the host input buffer with fresh pseudo-random values. Called before each
// graph launch so the same graph processes different data every iteration.
// 这是图外的普通 CPU 函数，每次 cudaGraphLaunch 前调用一次。六次启动使用相同地址，内容随轮次改变。
inline void init_input(float *inputVec, size_t size)
{
    // rand() & 0xFF 只剩低 8 位，范围 0～255。分母仍取整个 RAND_MAX，先转 float，避免整数除法。
    // 本机 RAND_MAX 为 2147483647。粗略用均值 127.5 估算，16777216 项相加约为 0.9961，和接近 1 很正常。
    for (size_t i = 0; i < size; i++)
        inputVec[i] = (rand() & 0xFF) / (float)RAND_MAX;
}

// Pass 1: reduce the input float vector to one partial sum per block.
// 第一层从 inputVec_d 读 16777216 个 float，按 512 个块归约，分别写到 outputVec_d[0..511]。
__global__ void reduce(float *inputVec, double *outputVec, size_t inputSize, size_t outputSize)
{
    // BlockReduce 的元素类型是 double，模板中的 512 表示参与这次块内归约的线程数。
    typedef cub::BlockReduce<double, THREADS_PER_BLOCK> BlockReduceT;
    // 每个块有自己的静态共享临时空间，供本块 512 个线程协作。此处不占启动参数指定的额外动态共享内存。
    __shared__ typename BlockReduceT::TempStorage temp_storage;

    // 坐标从 0 开始。取 blockIdx.x=1、threadIdx.x=5，全局编号为 1×512+5=517。
    size_t globaltid = blockIdx.x * blockDim.x + threadIdx.x;

    // Each thread adds its assigned elements into a local partial sum
    double temp_sum = 0.0;
    // 步长为整张网格的线程数 512×512=262144。该线程读取下标 517、262661、524805、…、16515589。
    // 它共读 64 个元素。先转 double，再累加到线程私有的 temp_sum。若输入全是 1，此处每个线程都算出 64。
    for (size_t i = globaltid; i < inputSize; i += (size_t)gridDim.x * blockDim.x)
        temp_sum += (double)inputVec[i];

    // CUB reduces all per-thread partial sums to a single block sum; result lands on thread 0
    // 整个块共同调用 Sum，合并 512 份局部和。块内 0 号线程拿到有效的块和，其他线程不负责输出。
    double block_sum = BlockReduceT(temp_storage).Sum(temp_sum);

    // 第 1 块的 5 号线程虽不写结果，其 64 仍参与求和。0 号线程把 512×64=32768 写到 outputVec[1]。
    // outputSize 是中间数组的元素个数。默认 512 个块各写一个 double，没有两个块写同一个位置。
    if (threadIdx.x == 0 && blockIdx.x < outputSize)
        outputVec[blockIdx.x] = block_sum;
}

// Pass 2: reduce the per-block partial sums to a single scalar result.
// 第二层从上一节点的 outputVec_d 读 512 个 double，只写一个最终结果。图里的依赖保证所有块都已写完。
// 这里单独启动一个核函数来跨块汇总。第一层的 CUB 块归约只能合并同一块内的局部和。
__global__ void reduceFinal(double *inputVec, double *result, size_t inputSize)
{
    // 第二层也是每块 512 线程，使用自己的 TempStorage。上一个核函数的共享内存已经结束生命周期。
    typedef cub::BlockReduce<double, THREADS_PER_BLOCK> BlockReduceT;
    __shared__ typename BlockReduceT::TempStorage temp_storage;

    // 只启动一个块，blockIdx.x 为 0。线程编号直接对应上一层的块号，1 号线程正好读 outputVec_d[1]。
    size_t globaltid = blockIdx.x * blockDim.x + threadIdx.x;

    // Each thread adds its assigned elements into a local partial sum
    double temp_sum = 0.0;
    // 此处 inputSize 为 512，步长也是 512，所以每线程只读 1 个部分和。若部分和更多，循环还可继续跨步读。
    for (size_t i = globaltid; i < inputSize; i += (size_t)gridDim.x * blockDim.x)
        temp_sum += (double)inputVec[i];

    // CUB reduces all per-thread partial sums to a single block sum; result lands on thread 0
    // 对全 1 的例子，合并 512 个 32768 得 16777216。若输入全是 2，块和和总和都翻倍。
    double block_sum = BlockReduceT(temp_storage).Sum(temp_sum);

    // 只有唯一块的 0 号线程写 result_d[0]。紧接着的 D2H 节点将这 8 字节复制到 CPU 的 result_h。
    if (threadIdx.x == 0)
        result[0] = block_sum;
}

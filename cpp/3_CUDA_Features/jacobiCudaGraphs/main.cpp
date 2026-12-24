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

// This sample demonstrates Instantiated CUDA Graph Update
// with Jacobi Iterative Method in 3 different methods:
// 1 - JacobiMethodGpuCudaGraphExecKernelSetParams() - CUDA Graph with
// cudaGraphExecKernelNodeSetParams() 2 - JacobiMethodGpuCudaGraphExecUpdate() -
// CUDA Graph with cudaGraphExecUpdate() 3 - JacobiMethodGpu() - Non CUDA Graph
// method

// Jacobi method on a linear system A*x = b,
// where A is diagonally dominant and the exact solution consists
// of all ones.
// The dimension N_ROWS is included in jacobi.h

// 建议先看 createLinearSystem 和 JacobiMethodCPU，再到 jacobi.cu 读普通版，最后比较两种图更新。
// 文件开头的 1、2、3 是介绍顺序。运行时 -gpumethod 的实际取值是 0、1、2，默认选 0。
// 从仓库根目录执行 ./build/jacobiCudaGraphs/jacobiCudaGraphs -gpumethod=2 可先看普通版。
// 同目录 jacobiCudaGraphs.html 可以切换轮次、选中线程，或对照第二轮漏更新时的两个数组。
#include <cuda_runtime.h>
#include <helper_cuda.h>
#include <helper_timer.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "jacobi.h"

// 这三个 extern 声明对应 jacobi.cu 中的三个主机函数，链接后由下面的 main 选择其一。
// 它们借用 main 准备的四个设备地址和同一条流。达到阈值后返回与全 1 向量的总误差。
// 注意形参名。主机函数的 x、x_new 对应 d_x、d_x_new，传给核函数时两者会轮流当输入。
// Run the Jacobi method for A*x = b on GPU with CUDA Graph -
// cudaGraphExecKernelNodeSetParams().
extern double JacobiMethodGpuCudaGraphExecKernelSetParams(const float  *A,
                                                          const double *b,
                                                          const float   conv_threshold,
                                                          const int     max_iter,
                                                          double       *x,
                                                          double       *x_new,
                                                          cudaStream_t  stream);

// Run the Jacobi method for A*x = b on GPU with Instantiated CUDA Graph Update
// API - cudaGraphExecUpdate().
extern double JacobiMethodGpuCudaGraphExecUpdate(const float  *A,
                                                 const double *b,
                                                 const float   conv_threshold,
                                                 const int     max_iter,
                                                 double       *x,
                                                 double       *x_new,
                                                 cudaStream_t  stream);

// Run the Jacobi method for A*x = b on GPU without CUDA Graph.
extern double JacobiMethodGpu(const float  *A,
                              const double *b,
                              const float   conv_threshold,
                              const int     max_iter,
                              double       *x,
                              double       *x_new,
                              cudaStream_t  stream);

// creates N_ROWS x N_ROWS matrix A with N_ROWS+1 on the diagonal and 1
// elsewhere. The elements of the right hand side b all equal 2*n, hence the
// exact solution x to A*x = b is a vector of ones.
void createLinearSystem(float *A, double *b);

// Run the Jacobi method for A*x = b on CPU.
void JacobiMethodCPU(float *A, double *b, float conv_threshold, int max_iter, int *numit, double *x);

int main(int argc, char **argv)
{
    if (checkCmdLineFlag(argc, (const char **)argv, "help")) {
        printf("Command line: jacobiCudaGraphs [-option]\n");
        printf("Valid options:\n");
        printf("-gpumethod=<0,1 or 2>  : 0 - [Default] "
               "JacobiMethodGpuCudaGraphExecKernelSetParams\n");
        printf("                       : 1 - JacobiMethodGpuCudaGraphExecUpdate\n");
        printf("                       : 2 - JacobiMethodGpu - Non CUDA Graph\n");
        printf("-device=device_num     : cuda device id");
        printf("-help         : Output a help message\n");
        exit(EXIT_SUCCESS);
    }

    // 先看模式 2 每轮怎样单独提交三项操作。模式 0 手动建图并改一个节点，模式 1 重新录制再更新实例。
    // 三种路径都调用 JacobiMethod。每次运行只走其中一条，CPU 参考答案在三种模式下都要计算。
    int gpumethod = 0;
    if (checkCmdLineFlag(argc, (const char **)argv, "gpumethod")) {
        gpumethod = getCmdLineArgumentInt(argc, (const char **)argv, "gpumethod");

        if (gpumethod < 0 || gpumethod > 2) {
            printf("Error: gpumethod must be 0 or 1 or 2, gpumethod=%d is invalid\n", gpumethod);
            exit(EXIT_SUCCESS);
        }
    }

    int dev = findCudaDevice(argc, (const char **)argv);

    // CPU 既要用 A、b 求参考解，又要把相同输入复制给 GPU。两者在主机侧使用锁页内存。
    // 行主序矩阵 A 有 512 × 512 个 float，共 1 MiB。右端向量 b 有 512 个 double，共 4 KiB。
    double *b = NULL;
    float  *A = NULL;
    checkCudaErrors(cudaMallocHost(&b, N_ROWS * sizeof(double)));
    memset(b, 0, N_ROWS * sizeof(double));
    checkCudaErrors(cudaMallocHost(&A, N_ROWS * N_ROWS * sizeof(float)));
    memset(A, 0, N_ROWS * N_ROWS * sizeof(float));

    // 先构造一个有已知精确解的方程组。下面 calloc 得到的全零向量只是 CPU 的初始猜测。
    createLinearSystem(A, b);
    double *x = NULL;
    // start with array of all zeroes
    x = (double *)calloc(N_ROWS, sizeof(double));

    // 最多 4 × 512 × 512 = 1,048,576 轮。每轮把 512 个改变量的绝对值相加，总量不超过 0.01 就停。
    // 这里的 0.01 作用于整条向量。最后检查答案时还会用它比较 CPU 和 GPU 的两个总误差。
    float conv_threshold = 1.0e-2;
    int   max_iter       = 4 * N_ROWS * N_ROWS;
    int   cnt            = 0;

    // create timer
    StopWatchInterface *timerCPU = NULL, *timerGpu = NULL;
    sdkCreateTimer(&timerCPU);

    sdkStartTimer(&timerCPU);
    JacobiMethodCPU(A, b, conv_threshold, max_iter, &cnt, x);

    // 刚才求解时累加的是每轮改动。这里重新从零开始计算 Σ|x[i] − 1|，与固定的精确解比较。
    // CPU 计时覆盖求解和这次检查。默认输入在 T400 测试环境中迭代 2954 轮，打印 4.988e-03。
    double sum = 0.0;
    // Compute error
    for (int i = 0; i < N_ROWS; i++) {
        double d = x[i] - 1.0;
        sum += fabs(d);
    }
    sdkStopTimer(&timerCPU);
    printf("CPU iterations : %d\n", cnt);
    printf("CPU error : %.3e\n", sum);
    printf("CPU Processing time: %f (ms)\n", sdkGetTimerValue(&timerCPU));

    float       *d_A;
    double      *d_b, *d_x, *d_x_new;
    cudaStream_t stream1;
    // NonBlocking 让此流不参加与传统默认流之间的隐式同步。流内的清零、输入拷贝、后续求解仍然有序。
    checkCudaErrors(cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking));
    checkCudaErrors(cudaMalloc(&d_b, sizeof(double) * N_ROWS));
    checkCudaErrors(cudaMalloc(&d_A, sizeof(float) * N_ROWS * N_ROWS));
    // 两份设备端解向量各 4 KiB，申请一次后反复轮换。第 1 轮读 d_x、写 d_x_new，第 2 轮反过来。
    // 同一轮的所有块都必须看到同一份旧解。若就地覆盖，其他块可能还没读完要用的旧值。
    checkCudaErrors(cudaMalloc(&d_x, sizeof(double) * N_ROWS));
    checkCudaErrors(cudaMalloc(&d_x_new, sizeof(double) * N_ROWS));

    // GPU 也从零开始，CPU 已经算出的 x 不会传给它。A、b 在各轮之间保持不变，只在这里拷入一次。
    checkCudaErrors(cudaMemsetAsync(d_x, 0, sizeof(double) * N_ROWS, stream1));
    checkCudaErrors(cudaMemsetAsync(d_x_new, 0, sizeof(double) * N_ROWS, stream1));
    checkCudaErrors(cudaMemcpyAsync(d_A, A, sizeof(float) * N_ROWS * N_ROWS, cudaMemcpyHostToDevice, stream1));
    checkCudaErrors(cudaMemcpyAsync(d_b, b, sizeof(double) * N_ROWS, cudaMemcpyHostToDevice, stream1));

    // 这是主机秒表。计时从输入拷贝提交后开始，此前同一条流的工作可能还没完成。
    // 时间还包含建图或捕获、更新、CPU 等待、最终校验等开销，不能直接当作一次核函数的执行时间。
    sdkCreateTimer(&timerGpu);
    sdkStartTimer(&timerGpu);

    double sumGPU = 0.0;
    if (gpumethod == 0) {
        // 已知哪个节点的参数会变，保留其句柄。每轮更新可执行图里这个节点的第 4、5 个实参。
        sumGPU = JacobiMethodGpuCudaGraphExecKernelSetParams(d_A, d_b, conv_threshold, max_iter, d_x, d_x_new, stream1);
    }
    else if (gpumethod == 1) {
        // 每轮都捕获一份图定义。默认路径第一轮创建实例，以后让现有实例接收新参数。
        sumGPU = JacobiMethodGpuCudaGraphExecUpdate(d_A, d_b, conv_threshold, max_iter, d_x, d_x_new, stream1);
    }
    else if (gpumethod == 2) {
        // 对照组直接提交清零、核函数和读回。三种路径都由 CPU 判断是否需要下一轮。
        sumGPU = JacobiMethodGpu(d_A, d_b, conv_threshold, max_iter, d_x, d_x_new, stream1);
    }

    sdkStopTimer(&timerGpu);
    printf("GPU Processing time: %f (ms)\n", sdkGetTimerValue(&timerGpu));

    // 三条路径都已等到最后一次读回完成。main 释放自己申请的设备数组，锁页内存配对 cudaFreeHost。
    // 原例结束时未显式销毁 stream1、两个秒表及主机端 x。在反复调用的业务代码中，应在用完后各自回收。
    checkCudaErrors(cudaFree(d_b));
    checkCudaErrors(cudaFree(d_A));
    checkCudaErrors(cudaFree(d_x));
    checkCudaErrors(cudaFree(d_x_new));

    checkCudaErrors(cudaFreeHost(A));
    checkCudaErrors(cudaFreeHost(b));

    // PASSED 检查两个总误差之差的绝对值。它不逐项比较结果，也没有校验两个实现的迭代次数。
    printf("&&&& jacobiCudaGraphs %s\n", (fabs(sum - sumGPU) < conv_threshold) ? "PASSED" : "FAILED");

    return (fabs(sum - sumGPU) < conv_threshold) ? EXIT_SUCCESS : EXIT_FAILURE;
}

// 用行号 11 举例（下标从 0 开始）。行首偏移是 11 × 512 = 5632，对角元在 A[5643]。
// 先把一整行填 1，再把对角元改成 513。每行都有 511 个 1 和一个 513，行和正好为 1024。
// 所以 x 的每个分量都取 1 时，A 的每一行与 x 的点积都等于 b[i]，方便求解后独立检查。
void createLinearSystem(float *A, double *b)
{
    int i, j;
    for (i = 0; i < N_ROWS; i++) {
        b[i] = 2.0 * N_ROWS;
        for (j = 0; j < N_ROWS; j++)
            A[i * N_ROWS + j] = 1.0;
        A[i * N_ROWS + i] = N_ROWS + 1.0;
    }
}

// CPU 参考实现。每轮先固定一份旧解 x，逐行求出需要的修正，全部算完后再把 x_new 复制回 x。
// GPU 版省去了末尾这次复制，下一轮直接交换输入和输出指针。
void JacobiMethodCPU(float *A, double *b, float conv_threshold, int max_iter, int *num_iter, double *x)
{
    double *x_new;
    x_new = (double *)calloc(N_ROWS, sizeof(double));
    int k;

    for (k = 0; k < max_iter; k++) {
        double sum = 0.0;
        for (int i = 0; i < N_ROWS; i++) {
            // 先从 b[i] 中减掉第 i 行与旧向量的完整点积，连对角项也减掉。
            // 第 1 轮所有 x[j] 都为 0，差额就是 1024。
            double temp_dx = b[i];
            for (int j = 0; j < N_ROWS; j++)
                temp_dx -= A[i * N_ROWS + j] * x[j];
            // 用对角元 513 把差额换算成当前分量需要增加的量。第 1 轮为 1024 / 513 ≈ 1.996101365。
            // 这里能写 +=，因为初始两份数组均为零，后续每轮开始时 x_new 也仍保存着上一轮结果。
            temp_dx /= A[i * N_ROWS + i];
            x_new[i] += temp_dx;
            sum += fabs(temp_dx);
        }

        // 在第 0 行算完就改 x[0] 会影响第 1 行。等所有行都用完旧解，再统一更新输入。
        // 本例构造对称，从全零开始时各分量在数学上相等。若旧值为 u，行点积就是 1024u。
        // 新值 u + (1024 − 1024u)/513 = (1024 − 511u)/513。相对 1 的偏差每轮乘以 −511/513。
        // 因此先到 1.996101365，再到 0.007782072，随后到 1.988349632，在 1 两侧交替靠近。
        for (int i = 0; i < N_ROWS; i++)
            x[i] = x_new[i];

        if (sum <= conv_threshold)
            break;
    }
    // 从 break 走到这里时，k 从 0 开始计数，k + 1 才是实际轮数。若跑满上限自然退出，k 已是 max_iter，
    // 这行会多报一轮。默认测试在 k = 2953 提前结束，函数只释放自己申请的临时向量。
    *num_iter = k + 1;
    free(x_new);
}

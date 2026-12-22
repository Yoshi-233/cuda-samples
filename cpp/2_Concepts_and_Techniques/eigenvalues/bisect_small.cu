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

/* Computation of eigenvalues of a small symmetric, tridiagonal matrix */

// includes, system
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// includes, project
#include "config.h"
#include "helper_cuda.h"
#include "helper_functions.h"
#include "matlab.h"
#include "structs.h"

// includes, kernels
// 先从本文件的 computeEigenvaluesSmallMatrix 看启动参数，再进这里包含的 bisectKernel。
// 区间的二分、计数和前缀和由 bisect_util.cu 中的设备函数完成。同目录 eigenvalues.html 可逐轮对照。
#include "bisect_kernel_small.cuh"

// includes, file
#include "bisect_small.cuh"

////////////////////////////////////////////////////////////////////////////////
//! Determine eigenvalues for matrices smaller than MAX_SMALL_MATRIX
//! @param TimingIterations  number of iterations for timing
//! @param  input  handles to input data of kernel
//! @param  result handles to result of kernel
//! @param  mat_size  matrix size
//! @param  lg  lower limit of Gerschgorin interval
//! @param  ug  upper limit of Gerschgorin interval
//! @param  precision  desired precision of eigenvalues
//! @param  iterations  number of iterations for timing
////////////////////////////////////////////////////////////////////////////////
void computeEigenvaluesSmallMatrix(const InputData   &input,
                                   ResultDataSmall   &result,
                                   const unsigned int mat_size,
                                   const float        lg,
                                   const float        ug,
                                   const float        precision,
                                   const unsigned int iterations)
{
    StopWatchInterface *timer = NULL;
    sdkCreateTimer(&timer);
    sdkStartTimer(&timer);

    // iterations 用于测量完整求解的平均时间。四阶例只启动一次，核函数内部仍做了 20 轮二分。
    // 计时从主机发起循环之前开始，包含启动与最后等待，输入准备和最终回读在区间外。
    for (unsigned int i = 0; i < iterations; ++i) {
        // 同一块内的线程能共用一张区间表并做块同步。阶数为 4 也按配置启动 512 个线程。
        // 第 1 轮只有线程 0 计算中点，线程 0～3 负责搬数据。后面随区间增加，更多线程开始计算。
        dim3 blocks(1, 1, 1);
        dim3 threads(MAX_THREADS_BLOCK_SMALL_MATRIX, 1, 1);

        // 开头三个参数说明矩阵来自哪里、有几行。g_b 已跳过补位，内核搬第 0 行时会向前读一项。
        // 最后五个参数给出左右端点、两端的累计计数和精度。四阶时约为 -1.769053、2.269942、0、4、1e-5。
        bisectKernel<<<blocks, threads>>>(input.g_a,
                                          input.g_b,
                                          mat_size,
                                          result.g_left,
                                          result.g_right,
                                          result.g_left_count,
                                          result.g_right_count,
                                          lg,
                                          ug,
                                          0,
                                          mat_size,
                                          precision);
    }

    // 主机等之前提交的工作完成再停表，以免只量到 CPU 发出启动请求的时间。
    checkCudaErrors(cudaDeviceSynchronize());
    sdkStopTimer(&timer);
    getLastCudaError("Kernel launch failed");
    printf("Average time: %f ms (%i iterations)\n", sdkGetTimerValue(&timer) / (float)iterations, iterations);

    sdkDeleteTimer(&timer);
}

////////////////////////////////////////////////////////////////////////////////
//! Initialize variables and memory for the result for small matrices
//! @param result  handles to the necessary memory
//! @param  mat_size  matrix_size
////////////////////////////////////////////////////////////////////////////////
void initResultSmallMatrix(ResultDataSmall &result, const unsigned int mat_size)
{
    // mat_size 按元素计。下面两个字段是分别给 float 和 unsigned int 数组准备的字节数。
    // 四阶时每个数组 4 项、16 字节，计数范围 0～4。
    result.mat_size_f  = sizeof(float) * mat_size;
    result.mat_size_ui = sizeof(unsigned int) * mat_size;

    result.eigenvalues = (float *)malloc(result.mat_size_f);

    // helper variables
    result.zero_f  = (float *)malloc(result.mat_size_f);
    result.zero_ui = (unsigned int *)malloc(result.mat_size_ui);

    for (unsigned int i = 0; i < mat_size; ++i) {
        result.zero_f[i]  = 0.0f;
        result.zero_ui[i] = 0;

        result.eigenvalues[i] = 0.0f;
    }

    // 这四个数组按矩阵阶数分配。核函数的整张临时区间表在共享内存中，
    // 结束时只导出 g_left 和 g_left_count。此路径不靠 g_right 和 g_right_count 返回结果。
    checkCudaErrors(cudaMalloc((void **)&result.g_left, result.mat_size_f));
    checkCudaErrors(cudaMalloc((void **)&result.g_right, result.mat_size_f));

    checkCudaErrors(cudaMalloc((void **)&result.g_left_count, result.mat_size_ui));
    checkCudaErrors(cudaMalloc((void **)&result.g_right_count, result.mat_size_ui));

    // initialize result memory
    checkCudaErrors(cudaMemcpy(result.g_left, result.zero_f, result.mat_size_f, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(result.g_right, result.zero_f, result.mat_size_f, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(result.g_right_count, result.zero_ui, result.mat_size_ui, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(result.g_left_count, result.zero_ui, result.mat_size_ui, cudaMemcpyHostToDevice));
}

////////////////////////////////////////////////////////////////////////////////
//! Cleanup memory and variables for result for small matrices
//! @param  result  handle to variables
////////////////////////////////////////////////////////////////////////////////
void cleanupResultSmallMatrix(ResultDataSmall &result)
{
    // 释放初始化时创建的三份主机缓冲和四份显存。输入矩阵的生命周期由 main.cu 负责。
    freePtr(result.eigenvalues);
    freePtr(result.zero_f);
    freePtr(result.zero_ui);

    checkCudaErrors(cudaFree(result.g_left));
    checkCudaErrors(cudaFree(result.g_right));
    checkCudaErrors(cudaFree(result.g_left_count));
    checkCudaErrors(cudaFree(result.g_right_count));
}

////////////////////////////////////////////////////////////////////////////////
//! Process the result obtained on the device, that is transfer to host and
//! perform basic sanity checking
//! @param  input  handles to input data
//! @param  result  handles to result data
//! @param  mat_size   matrix size
//! @param  filename  output filename
////////////////////////////////////////////////////////////////////////////////
void processResultSmallMatrix(const InputData       &input,
                              const ResultDataSmall &result,
                              const unsigned int     mat_size,
                              const char            *filename)
{
    const unsigned int mat_size_f  = sizeof(float) * mat_size;
    const unsigned int mat_size_ui = sizeof(unsigned int) * mat_size;

    // copy data back to host
    float        *left       = (float *)malloc(mat_size_f);
    unsigned int *left_count = (unsigned int *)malloc(mat_size_ui);

    // 收敛后两个端点相同，每槽只需传近似值和左端累计计数。下面的 eigenvalues 是本函数的临时数组。
    checkCudaErrors(cudaMemcpy(left, result.g_left, mat_size_f, cudaMemcpyDeviceToHost));
    checkCudaErrors(cudaMemcpy(left_count, result.g_left_count, mat_size_ui, cudaMemcpyDeviceToHost));

    float *eigenvalues = (float *)malloc(mat_size_f);

    // 四阶例按线程槽号读回的 left 约为 [-1.281200, 0.622465, 1.510601, -0.796332]，
    // left_count 为 [0,2,3,1]。线程 3 最晚接到任务，找到的却是第 2 小的值。
    // 例如 i=3 时写 eigenvalues[1]。直接使用左端计数，省掉了在 CPU 上重新排序的步骤。
    for (unsigned int i = 0; i < mat_size; ++i) {
        eigenvalues[left_count[i]] = left[i];
    }

    // save result in matlab format
    // 把主对角线、去掉补位的斜对角线和有序结果写入当前目录。此处不与参考值做比较。
    writeTridiagSymMatlab(filename, input.a, input.b + 1, eigenvalues, mat_size);

    freePtr(left);
    freePtr(left_count);
    freePtr(eigenvalues);
}

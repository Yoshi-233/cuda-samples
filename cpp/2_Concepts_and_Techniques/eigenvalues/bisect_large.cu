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

/* Computation of eigenvalues of a large symmetric, tridiagonal matrix */

// includes, system
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// includes, project
#include "bisect_large.cuh"
#include "config.h"
#include "helper_cuda.h"
#include "helper_functions.h"
#include "matlab.h"
#include "structs.h"
#include "util.h"

// includes, kernels
// 三个核函数分别在下面的头文件里。先看 computeEigenvaluesLargeMatrix 的三次启动，
// 再按角色读粗分、单值、多值三个核函数。交互图 eigenvalues.html 的第二页给出了实测的 11 组。
#include "bisect_kernel_large.cuh"
#include "bisect_kernel_large_multi.cuh"
#include "bisect_kernel_large_onei.cuh"

////////////////////////////////////////////////////////////////////////////////
//! Initialize variables and memory for result
//! @param  result handles to memory
//! @param  matrix_size  size of the matrix
////////////////////////////////////////////////////////////////////////////////
void initResultDataLargeMatrix(ResultDataLarge &result, const unsigned int mat_size)
{
    // helper variables to initialize memory
    // 按 n 项容量预留，实际生效的长度由第一阶段决定。浮点数组存端点或结果，整数数组存计数、名次或偏移。
    // 两步之间靠显存中的表传递任务，不能依赖上一次启动的共享内存。
    unsigned int zero        = 0;
    unsigned int mat_size_f  = sizeof(float) * mat_size;
    unsigned int mat_size_ui = sizeof(unsigned int) * mat_size;

    float        *tempf  = (float *)malloc(mat_size_f);
    unsigned int *tempui = (unsigned int *)malloc(mat_size_ui);

    for (unsigned int i = 0; i < mat_size; ++i) {
        tempf[i]  = 0.0f;
        tempui[i] = 0;
    }

    // number of intervals containing only one eigenvalue after the first step
    // 这里只分配一个 unsigned int，用来让 CPU 获知有几个单值区间。另一个标量给出多值路径的网格大小。
    checkCudaErrors(cudaMalloc((void **)&result.g_num_one, sizeof(unsigned int)));
    checkCudaErrors(cudaMemcpy(result.g_num_one, &zero, sizeof(unsigned int), cudaMemcpyHostToDevice));

    // number of (thread) blocks of intervals with multiple eigenvalues after
    // the first iteration
    checkCudaErrors(cudaMalloc((void **)&result.g_num_blocks_mult, sizeof(unsigned int)));
    checkCudaErrors(cudaMemcpy(result.g_num_blocks_mult, &zero, sizeof(unsigned int), cudaMemcpyHostToDevice));

    // 单值区间有左右端点和名次，下一次启动只需缩小区间。多值区间还会继续分裂，因此保留两端的计数。
    checkCudaErrors(cudaMalloc((void **)&result.g_left_one, mat_size_f));
    checkCudaErrors(cudaMalloc((void **)&result.g_right_one, mat_size_f));
    checkCudaErrors(cudaMalloc((void **)&result.g_pos_one, mat_size_ui));

    checkCudaErrors(cudaMalloc((void **)&result.g_left_mult, mat_size_f));
    checkCudaErrors(cudaMalloc((void **)&result.g_right_mult, mat_size_f));
    checkCudaErrors(cudaMalloc((void **)&result.g_left_count_mult, mat_size_ui));
    checkCudaErrors(cudaMalloc((void **)&result.g_right_count_mult, mat_size_ui));

    checkCudaErrors(cudaMemcpy(result.g_left_one, tempf, mat_size_f, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(result.g_right_one, tempf, mat_size_f, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(result.g_pos_one, tempui, mat_size_ui, cudaMemcpyHostToDevice));

    checkCudaErrors(cudaMemcpy(result.g_left_mult, tempf, mat_size_f, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(result.g_right_mult, tempf, mat_size_f, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(result.g_left_count_mult, tempui, mat_size_ui, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(result.g_right_count_mult, tempui, mat_size_ui, cudaMemcpyHostToDevice));

    // 两种偏移都由第一阶段在 GPU 生成。blocks_mult 按输入区间计，blocks_mult_sum 按将要写出的结果计。
    // 默认输入块 1 的两项起始偏移分别为 27、164，不能互换。
    checkCudaErrors(cudaMalloc((void **)&result.g_blocks_mult, mat_size_ui));
    checkCudaErrors(cudaMemcpy(result.g_blocks_mult, tempui, mat_size_ui, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMalloc((void **)&result.g_blocks_mult_sum, mat_size_ui));
    checkCudaErrors(cudaMemcpy(result.g_blocks_mult_sum, tempui, mat_size_ui, cudaMemcpyHostToDevice));

    // 多值路径的输出另有一张表。每个临时槽把一个近似值 g_lambda_mult 和全局名次 g_pos_mult 配在一起。
    checkCudaErrors(cudaMalloc((void **)&result.g_lambda_mult, mat_size_f));
    checkCudaErrors(cudaMemcpy(result.g_lambda_mult, tempf, mat_size_f, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMalloc((void **)&result.g_pos_mult, mat_size_ui));
    checkCudaErrors(cudaMemcpy(result.g_pos_mult, tempf, mat_size_ui, cudaMemcpyHostToDevice));
}

////////////////////////////////////////////////////////////////////////////////
//! Cleanup result memory
//! @param result  handles to memory
////////////////////////////////////////////////////////////////////////////////
void cleanupResultDataLargeMatrix(ResultDataLarge &result)
{
    // processResultDataLargeMatrix 已回读所需结果。这里释放 initResultDataLargeMatrix 中分配的设备缓冲。
    checkCudaErrors(cudaFree(result.g_num_one));
    checkCudaErrors(cudaFree(result.g_num_blocks_mult));
    checkCudaErrors(cudaFree(result.g_left_one));
    checkCudaErrors(cudaFree(result.g_right_one));
    checkCudaErrors(cudaFree(result.g_pos_one));
    checkCudaErrors(cudaFree(result.g_left_mult));
    checkCudaErrors(cudaFree(result.g_right_mult));
    checkCudaErrors(cudaFree(result.g_left_count_mult));
    checkCudaErrors(cudaFree(result.g_right_count_mult));
    checkCudaErrors(cudaFree(result.g_blocks_mult));
    checkCudaErrors(cudaFree(result.g_blocks_mult_sum));
    checkCudaErrors(cudaFree(result.g_lambda_mult));
    checkCudaErrors(cudaFree(result.g_pos_mult));
}

////////////////////////////////////////////////////////////////////////////////
//! Run the kernels to compute the eigenvalues for large matrices
//! @param  input   handles to input data
//! @param  result  handles to result data
//! @param  mat_size  matrix size
//! @param  precision  desired precision of eigenvalues
//! @param  lg  lower limit of Gerschgorin interval
//! @param  ug  upper limit of Gerschgorin interval
//! @param  iterations  number of iterations (for timing)
////////////////////////////////////////////////////////////////////////////////
void computeEigenvaluesLargeMatrix(const InputData       &input,
                                   const ResultDataLarge &result,
                                   const unsigned int     mat_size,
                                   const float            precision,
                                   const float            lg,
                                   const float            ug,
                                   const unsigned int     iterations)
{
    // 第一步只用一个块，先在块内同步并收集任务。第二步的两个网格各有多少块由第一次启动的输出决定。
    // 下面实测数值取自 T400、CUDA 13.2 的默认文件，命令只加 -iters-timing=1。
    dim3 blocks(1, 1, 1);
    dim3 threads(MAX_THREADS_BLOCK, 1, 1);

    StopWatchInterface *timer_step1      = NULL;
    StopWatchInterface *timer_step2_one  = NULL;
    StopWatchInterface *timer_step2_mult = NULL;
    StopWatchInterface *timer_total      = NULL;
    sdkCreateTimer(&timer_step1);
    sdkCreateTimer(&timer_step2_one);
    sdkCreateTimer(&timer_step2_mult);
    sdkCreateTimer(&timer_total);

    sdkStartTimer(&timer_total);

    // do for multiple iterations to improve timing accuracy
    // 此循环每次从最初的上下界重新求解，内部三次启动按顺序完成。三个阶段计时器分别累计，
    // 总计时器还包括中途两次回读计数、CPU 计算网格大小等时间。
    for (unsigned int iter = 0; iter < iterations; ++iter) {
        sdkStartTimer(&timer_step1);
        // 第一步，1 块 × 256 线程。0 与 mat_size 是小于上下界的特征值个数。
        // 默认运行中 9 轮产生 354 个区间。32 个区间各含一个值，其余 322 个区间共含 2016 个值。
        // 返回的两张任务表分别供下面两个核函数读取，它们都只依赖第一步的分类结果。
        bisectKernelLarge<<<blocks, threads>>>(input.g_a,
                                               input.g_b,
                                               mat_size,
                                               lg,
                                               ug,
                                               0,
                                               mat_size,
                                               precision,
                                               result.g_num_one,
                                               result.g_num_blocks_mult,
                                               result.g_left_one,
                                               result.g_right_one,
                                               result.g_pos_one,
                                               result.g_left_mult,
                                               result.g_right_mult,
                                               result.g_left_count_mult,
                                               result.g_right_count_mult,
                                               result.g_blocks_mult,
                                               result.g_blocks_mult_sum);

        getLastCudaError("Kernel launch failed.");
        // CPU 在这里等待之前提交的设备工作完成，停表时已经算入这一阶段的实际执行时间。
        // 下面读取计数只拷回一个整数，区间和名次表仍在 GPU 上。
        checkCudaErrors(cudaDeviceSynchronize());
        sdkStopTimer(&timer_step1);

        // get the number of intervals containing one eigenvalue after the first
        // processing step
        unsigned int num_one_intervals;
        checkCudaErrors(cudaMemcpy(&num_one_intervals, result.g_num_one, sizeof(unsigned int), cudaMemcpyDeviceToHost));

        dim3 grid_onei;
        // util.h 中的 getNumBlocksLinear 做向上取整。32 个单值任务除以 256 需要 1 个块。
        // 线程 32～255 没有单独的区间，仍要参与分批加载矩阵和同步。
        grid_onei.x = getNumBlocksLinear(num_one_intervals, MAX_THREADS_BLOCK);
        dim3 threads_onei;
        // use always max number of available threads to better balance load times
        // for matrix data
        threads_onei.x = MAX_THREADS_BLOCK;

        // compute eigenvalues for intervals that contained only one eigenvalue
        // after the first processing step
        sdkStartTimer(&timer_step2_one);

        // 第二步的单值路径。原地更新 g_left_one，名次 g_pos_one 在第一阶段已经确定。
        // 例如第 0 项的名次为 37，收敛后 CPU 会将其放到 eigenvals[36]。
        bisectKernelLarge_OneIntervals<<<grid_onei, threads_onei>>>(input.g_a,
                                                                    input.g_b,
                                                                    mat_size,
                                                                    num_one_intervals,
                                                                    result.g_left_one,
                                                                    result.g_right_one,
                                                                    result.g_pos_one,
                                                                    precision);

        getLastCudaError("bisectKernelLarge_OneIntervals() FAILED.");
        checkCudaErrors(cudaDeviceSynchronize());
        sdkStopTimer(&timer_step2_one);

        // process intervals that contained more than one eigenvalue after
        // the first processing step

        // get the number of blocks of intervals that contain, in total when
        // each interval contains only one eigenvalue, not more than
        // MAX_THREADS_BLOCK threads
        // 这里读取的是已经分好的组数。默认输入有 322 个待拆区间、2016 个结果、11 个组。
        // 把 322 直接除以线程数只考虑了起始任务数，后续一分为二时需要额外的槽。
        unsigned int num_blocks_mult = 0;
        checkCudaErrors(
            cudaMemcpy(&num_blocks_mult, result.g_num_blocks_mult, sizeof(unsigned int), cudaMemcpyDeviceToHost));

        // setup the execution environment
        dim3 grid_mult(num_blocks_mult, 1, 1);
        dim3 threads_mult(MAX_THREADS_BLOCK, 1, 1);

        sdkStartTimer(&timer_step2_mult);

        // 第二步的多值路径。每个块读自己的区间范围，独立地二分和压紧，写到预留的输出段。
        // 块 1 读区间 [27,54)，写结果 [164,360)。块间没有共享工作队列，也无需跨块屏障。
        bisectKernelLarge_MultIntervals<<<grid_mult, threads_mult>>>(input.g_a,
                                                                     input.g_b,
                                                                     mat_size,
                                                                     result.g_blocks_mult,
                                                                     result.g_blocks_mult_sum,
                                                                     result.g_left_mult,
                                                                     result.g_right_mult,
                                                                     result.g_left_count_mult,
                                                                     result.g_right_count_mult,
                                                                     result.g_lambda_mult,
                                                                     result.g_pos_mult,
                                                                     precision);

        getLastCudaError("bisectKernelLarge_MultIntervals() FAILED.");
        checkCudaErrors(cudaDeviceSynchronize());
        sdkStopTimer(&timer_step2_mult);
    }

    sdkStopTimer(&timer_total);

    // 输出的是每次完整求解的平均毫秒数。CPU 还原顺序及与参考文件比较都在返回之后，不在 TOTAL 内。
    printf("Average time step 1: %f ms\n", sdkGetTimerValue(&timer_step1) / (float)iterations);
    printf("Average time step 2, one intervals: %f ms\n", sdkGetTimerValue(&timer_step2_one) / (float)iterations);
    printf("Average time step 2, mult intervals: %f ms\n", sdkGetTimerValue(&timer_step2_mult) / (float)iterations);

    printf("Average time TOTAL: %f ms\n", sdkGetTimerValue(&timer_total) / (float)iterations);

    sdkDeleteTimer(&timer_step1);
    sdkDeleteTimer(&timer_step2_one);
    sdkDeleteTimer(&timer_step2_mult);
    sdkDeleteTimer(&timer_total);
}

////////////////////////////////////////////////////////////////////////////////
//! Process the result, that is obtain result from device and do simple sanity
//! checking
//! @param  input   handles to input data
//! @param  result  handles to result data
//! @param  mat_size  matrix size
//! @param  filename  output filename
////////////////////////////////////////////////////////////////////////////////
bool processResultDataLargeMatrix(const InputData       &input,
                                  const ResultDataLarge &result,
                                  const unsigned int     mat_size,
                                  const char            *filename,
                                  const unsigned int     user_defined,
                                  char                  *exec_path)
{
    bool               bCompareResult = false;
    const unsigned int mat_size_ui    = sizeof(unsigned int) * mat_size;
    const unsigned int mat_size_f     = sizeof(float) * mat_size;

    // copy data from intervals that contained more than one eigenvalue after
    // the first processing step
    // 这里按分配容量回读。实际索引范围见下方两个 for，不能把数组尾部的初始化数据当成结果。
    float *lambda_mult = (float *)malloc(sizeof(float) * mat_size);
    checkCudaErrors(cudaMemcpy(lambda_mult, result.g_lambda_mult, sizeof(float) * mat_size, cudaMemcpyDeviceToHost));
    unsigned int *pos_mult = (unsigned int *)malloc(sizeof(unsigned int) * mat_size);
    checkCudaErrors(cudaMemcpy(pos_mult, result.g_pos_mult, sizeof(unsigned int) * mat_size, cudaMemcpyDeviceToHost));

    unsigned int *blocks_mult_sum = (unsigned int *)malloc(sizeof(unsigned int) * mat_size);
    checkCudaErrors(
        cudaMemcpy(blocks_mult_sum, result.g_blocks_mult_sum, sizeof(unsigned int) * mat_size, cudaMemcpyDeviceToHost));

    unsigned int num_one_intervals;
    checkCudaErrors(cudaMemcpy(&num_one_intervals, result.g_num_one, sizeof(unsigned int), cudaMemcpyDeviceToHost));

    // 名次总数为 n。每个单值区间只贡献一项，剩下的 2048-32=2016 项来自多值路径。
    // sum_blocks_mult 用来限制回读后处理的元素数量，和前面启动使用的 num_blocks_mult=11 单位不同。
    unsigned int sum_blocks_mult = mat_size - num_one_intervals;

    // copy data for intervals that contained one eigenvalue after the first
    // processing step
    float        *left_one  = (float *)malloc(mat_size_f);
    float        *right_one = (float *)malloc(mat_size_f);
    unsigned int *pos_one   = (unsigned int *)malloc(mat_size_ui);
    checkCudaErrors(cudaMemcpy(left_one, result.g_left_one, mat_size_f, cudaMemcpyDeviceToHost));
    checkCudaErrors(cudaMemcpy(right_one, result.g_right_one, mat_size_f, cudaMemcpyDeviceToHost));
    checkCudaErrors(cudaMemcpy(pos_one, result.g_pos_one, mat_size_ui, cudaMemcpyDeviceToHost));

    // extract eigenvalues
    float *eigenvals = (float *)malloc(mat_size_f);

    // singleton intervals generated in the second step
    // 大矩阵的两个核函数都保存右端的累计计数，某槽只剩一个值时它就是从 1 开始的名次。
    // 例如块 1 线程 0 把 -0.98414934 写在临时下标 164，pos_mult[164]=417，CPU 写 eigenvals[416]。
    // 同一输入区间拆出的第 419 小的值由线程 27 写在 164+27=191，CPU 放到下标 418。
    for (unsigned int i = 0; i < sum_blocks_mult; ++i) {
        eigenvals[pos_mult[i] - 1] = lambda_mult[i];
    }

    // singleton intervals generated in the first step
    unsigned int index = 0;

    // 两张结果表使用全局名次，所以可以直接写进同一个数组。单值表第 0 项写入 37-1=36。
    // 对照小矩阵路径，那里导出左端计数，已经是从 0 开始的下标。
    for (unsigned int i = 0; i < num_one_intervals; ++i, ++index) {
        eigenvals[pos_one[i] - 1] = left_one[i];
    }

    // 自定义矩阵没有配套的参考文件，输出 d、s 和 eigvals 三个向量供独立核对。
    if (1 == user_defined) {
        // store result
        writeTridiagSymMatlab(filename, input.a, input.b + 1, eigenvals, mat_size);
        // getLastCudaError( sdkWriteFilef( filename, eigenvals, mat_size, 0.0f));

        printf("User requests non-default argument(s), skipping self-check!\n");
        bCompareResult = true;
    }
    else {
        // compare with reference solution

        float       *reference       = NULL;
        unsigned int input_data_size = 0;

        char *ref_path = sdkFindFilePath("reference.dat", exec_path);
        assert(NULL != ref_path);
        sdkReadFile(ref_path, &reference, &input_data_size, false);
        assert(input_data_size == mat_size);

        // there's an imprecision of Sturm count computation which makes an
        // additional offset necessary
        // Common/helper_image.h 中的 sdkCompareL2fe 比较 ||计算结果-参考||₂ / ||参考||₂。
        // 默认 2048 项实测约 2.50e-6，低于 1.50e-5。这个判据衡量整体误差，和单次二分的宽度容差分开。
        float tolerance = 1.0e-5f + 5.0e-6f;

        if (sdkCompareL2fe(reference, eigenvals, mat_size, tolerance) == true) {
            bCompareResult = true;
        }
        else {
            bCompareResult = false;
        }

        free(ref_path);
        free(reference);
    }

    freePtr(eigenvals);
    freePtr(lambda_mult);
    freePtr(pos_mult);
    freePtr(blocks_mult_sum);
    freePtr(left_one);
    freePtr(right_one);
    freePtr(pos_one);

    return bCompareResult;
}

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

/* Computation of eigenvalues of symmetric, tridiagonal matrix using
 * bisection.
 */

// includes, system
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// includes, project
#include <helper_cuda.h>
#include <helper_functions.h>

#include "bisect_large.cuh"
#include "bisect_small.cuh"
#include "config.h"
#include "gerschgorin.h"
#include "matlab.h"
#include "structs.h"
#include "util.h"

////////////////////////////////////////////////////////////////////////////////
// declaration, forward
// 阅读顺序见同目录 eigenvalues.html。先走 4 阶的小矩阵路径，再对照默认 2048 阶的分组过程。
// 本例只求实对称三对角矩阵的全部特征值。记 C(x) 为小于 x 的特征值个数，重数也计入。
// 知道 C(L) 与 C(R) 就能用差值求出 [L,R) 内有几个值。选中点 M，仅需再算一次 C(M)，
// 便能决定左右两半各有几个值。下标从 0 开始，第 k 小的特征值放在输出数组的第 k-1 项。
bool runTest(int argc, char **argv);

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    bool bQAResults = false;

    printf("Starting eigenvalues\n");

    // main 只把 runTest 返回的布尔值变成进程退出码。想确认数值是否与参考文件一致，
    // 还要看本次有没有打印 skipping self-check，尤其是手工指定阶数的情况。
    bQAResults = runTest(argc, argv);
    printf("Test %s\n", bQAResults ? "Succeeded!" : "Failed!");

    exit(bQAResults ? EXIT_SUCCESS : EXIT_FAILURE);
}

////////////////////////////////////////////////////////////////////////////////
//! Initialize the input data to the algorithm
//! @param input  handles to the input data
//! @param exec_path  path where executable is run (argv[0])
//! @param mat_size  size of the matrix
//! @param user_defined  1 if the matrix size has been requested by the user,
//!                      0 if the default size
////////////////////////////////////////////////////////////////////////////////
void initInputData(InputData &input, char *exec_path, const unsigned int mat_size, const unsigned int user_defined)
{
    // allocate memory
    // 以 4 阶为例，矩阵的四行可写为
    //     a[0]  b[1]    0     0
    //     b[1]  a[1]  b[2]    0
    //       0   b[2]  a[2]  b[3]
    //       0     0   b[3]  a[3]
    // 对称的两条斜线共用一份数据。a 存 n 个主对角元，b 存一个补位和 n-1 个相邻元素。
    // n=2048 时两个 float 数组总共 16 KiB，展开成稠密的 2048×2048 个 float 就要 16 MiB。
    input.a = (float *)malloc(sizeof(float) * mat_size);
    input.b = (float *)malloc(sizeof(float) * mat_size);

    if (1 == user_defined) {
        // initialize diagonal and superdiagonal entries with random values
        // 固定种子使同一套 rand() 实现便于复现。-matrix-size=4 时本机输入取六位小数为
        // a ≈ [-0.861845, 0.774545, -0.198331, 0.341155]，b 补位后为 [0, 0.699640, -0.795752, -0.774965]。
        // 更换 C 运行库后可能得到另一组随机数。
        srand(278217421);

        // srand( clock());
        for (unsigned int i = 0; i < mat_size; ++i) {
            input.a[i] = (float)(2.0 * (((double)rand() / (double)RAND_MAX) - 0.5));
            input.b[i] = (float)(2.0 * (((double)rand() / (double)RAND_MAX) - 0.5));
        }

        // the first element of s is used as padding on the device (thus the
        // whole vector is copied to the device but the kernels are launched
        // with (s+1) as start address
        // 第 0 行没有左邻。让 b[0]=0 后，消元第一步的 b[0]² / delta 自然为 0。
        input.b[0] = 0.0f;
    }
    else {
        // read default matrix
        // 默认输入读自随样例提供的两个文本文件，superdiagonal.dat 的第一个数已经是 0。
        // 只有这一组矩阵能直接与随样例提供的 reference.dat 配对。
        unsigned int input_data_size = mat_size;
        char        *diag_path       = sdkFindFilePath("diagonal.dat", exec_path);
        assert(NULL != diag_path);
        sdkReadFile(diag_path, &(input.a), &input_data_size, false);

        char *sdiag_path = sdkFindFilePath("superdiagonal.dat", exec_path);
        assert(NULL != sdiag_path);
        sdkReadFile(sdiag_path, &(input.b), &input_data_size, false);

        free(diag_path);
        free(sdiag_path);
    }

    // allocate device memory for input
    checkCudaErrors(cudaMalloc((void **)&(input.g_a), sizeof(float) * mat_size));
    checkCudaErrors(cudaMalloc((void **)&(input.g_b_raw), sizeof(float) * mat_size));

    // copy data to device
    checkCudaErrors(cudaMemcpy(input.g_a, input.a, sizeof(float) * mat_size, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(input.g_b_raw, input.b, sizeof(float) * mat_size, cudaMemcpyHostToDevice));

    // g_b_raw 指向 cudaMalloc 返回的起点，g_b 指向第一个真实的斜对角元，偏移单位是 float。
    // 计数函数中线程 t 读 *(g_s + t - 1)，其中 g_s 就是 g_b。t=0 时恰好回到 g_b_raw[0]，
    // t=2 时读 g_b_raw[2]，即位置 (2,1) 的值。两个指针只对应一次分配。
    input.g_b = input.g_b_raw + 1;
}

////////////////////////////////////////////////////////////////////////////////
//! Clean up input data, in particular allocated memory
//! @param input  handles to the input data
////////////////////////////////////////////////////////////////////////////////
void cleanupInputData(InputData &input)
{
    freePtr(input.a);
    freePtr(input.b);

    checkCudaErrors(cudaFree(input.g_a));
    input.g_a = NULL;
    // 释放原始分配的地址。g_b 只是偏移后的别名，随后一起清空。
    checkCudaErrors(cudaFree(input.g_b_raw));
    input.g_b_raw = NULL;
    input.g_b     = NULL;
}

////////////////////////////////////////////////////////////////////////////////
//! Check if a specific matrix size has to be used
//! @param argc  number of command line arguments (from main(argc, argv)
//! @param argv  pointers to command line arguments (from main(argc, argv)
//! @param matrix_size  size of matrix, updated if specific size specified on
//!                     command line
////////////////////////////////////////////////////////////////////////////////
void getMatrixSize(int argc, char **argv, unsigned int &mat_size, unsigned int &user_defined)
{
    int temp = -1;

    if (checkCmdLineFlag(argc, (const char **)argv, "matrix-size")) {
        temp = getCmdLineArgumentInt(argc, (const char **)argv, "matrix-size");
    }

    // 即使显式传 -matrix-size=2048 与默认阶数相同，也会置 user_defined=1，改用随机输入。
    // 大矩阵第一阶段在共享内存里用 unsigned short 存计数，断言要求 2 ≤ n < 65536。
    // assert 在定义 NDEBUG 的构建中通常被去掉，不能依赖它替调用方校验参数。
    if (temp > 0) {
        mat_size = (unsigned int)temp;
        // data type short is used in the kernel
        assert(mat_size < (1 << 16));

        // mat_size should be large than 2
        assert(mat_size >= 2);

        user_defined = 1;
    }

    printf("Matrix size: %i x %i\n", mat_size, mat_size);
}

////////////////////////////////////////////////////////////////////////////////
//! Check if a specific precision of the eigenvalue has to be obtained
//! @param argc  number of command line arguments (from main(argc, argv)
//! @param argv  pointers to command line arguments (from main(argc, argv)
//! @param iters_timing  numbers of iterations for timing, updated if a
//!                      specific number is specified on the command line
//! @param user_defined  1 if the precision has been requested by the user,
//!                      0 if the default size
////////////////////////////////////////////////////////////////////////////////
void getPrecision(int argc, char **argv, float &precision, unsigned int &user_defined)
{
    float temp = -1.0f;

    if (checkCmdLineFlag(argc, (const char **)argv, "precision")) {
        temp = getCmdLineArgumentFloat(argc, (const char **)argv, "precision");
        printf("Precision is between [0.001, 0.000001]\n");
    }

    // 按下面的实际比较理解范围，严格大于 1e-6 且不超过 0.001。生效后也会切换到随机输入。
    // precision 用于判断区间是否足够窄，最终与参考向量比较时另有整体误差阈值。
    if (temp > 1e-6 && temp <= 0.001) {
        precision    = temp;
        user_defined = 1;
    }

    printf("Precision: %f\n", precision);
}

////////////////////////////////////////////////////////////////////////////////
//! Check if a particular number of iterations for timings has to be used
//! @param argc  number of command line arguments (from main(argc, argv)
//! @param argv  pointers to command line arguments (from main(argc, argv)
//! @param  iters_timing  number of timing iterations, updated if user
//!                       specific value
////////////////////////////////////////////////////////////////////////////////
void getItersTiming(int argc, char **argv, unsigned int &iters_timing)
{
    int temp = -1;

    if (checkCmdLineFlag(argc, (const char **)argv, "iters-timing")) {
        temp = getCmdLineArgumentInt(argc, (const char **)argv, "iters-timing");
    }

    // 只传 -iters-timing=1 可保留默认文件，完整求解一次。一次求解中仍会二分许多轮。
    if (temp > 0) {
        iters_timing = temp;
    }

    printf("Iterations to be timed: %i\n", iters_timing);
}

////////////////////////////////////////////////////////////////////////////////
//! Check if a particular filename has to be used for the file where the result
//! is stored
//! @param argc  number of command line arguments (from main(argc, argv)
//! @param argv  pointers to command line arguments (from main(argc, argv)
//! @param  filename  filename of result file, updated if user specified
//!                   filename
////////////////////////////////////////////////////////////////////////////////
void getResultFilename(int argc, char **argv, char *&filename)
{
    char *temp = NULL;
    // Common/helper_string.h 让 temp 借用 argv 内的字符串。此学习分支保留上游原始写法。
    // 下方复制没有为字符串结尾的空字符留空间，且借用的地址不应传给 free。
    // 复现两讲时都省略 -filename-result，让结果写入当前目录的 eigenvalues.dat。
    getCmdLineArgumentString(argc, (const char **)argv, "filename-result", &temp);

    if (NULL != temp) {
        filename = (char *)malloc(sizeof(char) * strlen(temp));
        strcpy(filename, temp);

        free(temp);
    }

    printf("Result filename: '%s'\n", filename);
}

////////////////////////////////////////////////////////////////////////////////
//! Run a simple test for CUDA
////////////////////////////////////////////////////////////////////////////////
bool runTest(int argc, char **argv)
{
    bool bCompareResult = false;

    findCudaDevice(argc, (const char **)argv);

    StopWatchInterface *timer       = NULL;
    StopWatchInterface *timer_total = NULL;
    sdkCreateTimer(&timer);
    sdkCreateTimer(&timer_total);

    // default
    // 两条阅读路线都在构建目录运行。第一条追踪每个区间，第二条观察多个块如何分工。
    // ./eigenvalues -matrix-size=4 -iters-timing=1
    // ./eigenvalues -iters-timing=1
    unsigned int mat_size = 2048;
    // flag if the matrix size is due to explicit user request
    unsigned int user_defined = 0;
    // desired precision of eigenvalues
    float        precision    = 0.00001f;
    unsigned int iters_timing = 100;
    char        *result_file  = (char *)"eigenvalues.dat";

    // check if there is a command line request for the matrix size
    getMatrixSize(argc, argv, mat_size, user_defined);

    // check if user requested specific precision
    getPrecision(argc, argv, precision, user_defined);

    // check if user requested specific number of iterations for timing
    getItersTiming(argc, argv, iters_timing);

    // file name for result file
    getResultFilename(argc, argv, result_file);

    // set up input
    InputData input;
    initInputData(input, argv[0], mat_size, user_defined);

    // compute Gerschgorin interval
    float lg = FLT_MAX;
    float ug = -FLT_MAX;
    // CPU 在启动前先估计覆盖全部特征值的左右边界，见 gerschgorin.cpp。传 b+1 跳过补位。
    // 小例得 [-1.769053, 2.269942]，默认文件得 [-2.894310, 2.923303]，均为近似显示。
    computeGerschgorin(input.a, input.b + 1, mat_size, lg, ug);
    printf("Gerschgorin interval: %f / %f\n", lg, ug);

    // two kernels, for small matrices a lot of overhead can be avoided
    // 分界值在 config.h。本实现给每个最终结果预留一个槽和一个负责它的线程。
    // 小矩阵的全部区间能在一个块内处理完，大矩阵先粗分再把独立的区间组分别交给多个块。
    if (mat_size <= MAX_SMALL_MATRIX) {
        // initialize memory for result
        ResultDataSmall result;
        initResultSmallMatrix(result, mat_size);

        // run the kernel
        // 进入 bisect_small.cu，单次启动内重复细分直到整块收敛。CPU 只需回读左端点和对应计数。
        computeEigenvaluesSmallMatrix(input, result, mat_size, lg, ug, precision, iters_timing);

        // get the result from the device and do some sanity checks,
        // save the result
        processResultSmallMatrix(input, result, mat_size, result_file);

        // clean up
        cleanupResultSmallMatrix(result);

        // 自定义的四阶样例没有配套参考文件。此处直接置 true，打印成功只表示走完流程。
        // 笔记中的误差是另用相同输入与双精度 LAPACK 对照得到的。
        printf("User requests non-default argument(s), skipping self-check!\n");
        bCompareResult = true;
    }
    else {
        // initialize memory for result
        ResultDataLarge result;
        initResultDataLargeMatrix(result, mat_size);

        // run the kernel
        // 进入 bisect_large.cu。第一步生成两张任务表，第二步分别细化单值区间和多值区间。
        // 默认输入实测得到 32 + 2016 个结果，最后由 CPU 按名次合并。
        computeEigenvaluesLargeMatrix(input, result, mat_size, precision, lg, ug, iters_timing);

        // get the result from the device and do some sanity checks
        // save the result if user specified matrix size
        // 保留默认文件时读 reference.dat 做相对 L2 误差校验。自定义输入时改为写结果文件。
        bCompareResult = processResultDataLargeMatrix(input, result, mat_size, result_file, user_defined, argv[0]);

        // cleanup
        cleanupResultDataLargeMatrix(result);
    }

    cleanupInputData(input);

    return bCompareResult;
}

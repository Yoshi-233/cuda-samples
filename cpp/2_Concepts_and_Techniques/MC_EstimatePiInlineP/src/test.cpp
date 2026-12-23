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


#include "../inc/test.h"

#include <cassert>
#include <cuda_runtime.h>
#include <helper_timer.h>
#include <iomanip>
#include <iostream>
#include <math.h>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <stdio.h>
#include <typeinfo>

#include "../inc/piestimator.h"

// main.cpp 中的 test() 调用这里，里面的 estimator() 又会调用 piestimator.cu 的计算入口。
// Test 负责计时和对照真值，PiEstimator 只负责从随机点得到估计值。
template <typename Real> bool Test<Real>::operator()()
{
    using std::endl;
    using std::setw;
    using std::stringstream;

    StopWatchInterface *timer = NULL;
    sdkCreateTimer(&timer);

    // Get device properties
    struct cudaDeviceProp deviceProperties;
    cudaError_t           cudaResult = cudaGetDeviceProperties(&deviceProperties, device);

    if (cudaResult != cudaSuccess) {
        std::string msg("Could not get device properties: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Evaluate on GPU
    printf("Estimating Pi on GPU (%s)\n\n", deviceProperties.name);
    // 计时器包围一次完整的 estimator() 调用，包含设备查询、分配、随机状态初始化、采样归约、
    // 结果回传及释放。不能直接把这一整段墙钟时间当成 computeValue 单个核函数的时间。
    PiEstimator<Real> estimator(numSims, device, threadBlockSize, seed);
    sdkStartTimer(&timer);
    Real result = estimator();
    sdkStopTimer(&timer);
    // 计时器返回毫秒，除以 1000 保存成秒，便于下面用总样本数除以秒数求吞吐率。
    elapsedTime = sdkGetAverageTimerValue(&timer) / 1000.0f;

    // Tolerance to compare result with expected
    // This is just to check that nothing has gone very wrong with the
    // test, the actual accuracy of the result depends on the number of
    // Monte Carlo trials
    // 0.01 表示相对误差容限 1%。这是用于发现明显异常的测试阈值，并未给出置信区间。
    const Real tolerance = static_cast<Real>(0.01);

    // Display results
    // 默认单精度结果 3.137520，绝对误差约 0.004073，相对误差约 0.1296%，通过本例检查。
    // 这里的分母显式转为 float。切换到 double 时，打印的相对误差仍使用这个单精度分母。
    Real abserror = fabs(result - static_cast<Real>(PI));
    Real relerror = abserror / static_cast<float>(PI);
    printf("Precision:      %s\n", (typeid(Real) == typeid(double)) ? "double" : "single");
    printf("Number of sims: %d\n", numSims);
    printf("Tolerance:      %e\n", tolerance);
    printf("GPU result:     %e\n", result);
    printf("Expected:       %e\n", PI);
    printf("Absolute error: %e\n", abserror);
    printf("Relative error: %e\n\n", relerror);

    // Check result
    // 固定种子 1272 时，T400 单精度下从 10 万点增加到 40 万点，估计值从 3.141600 变为 3.144150。
    // 同时做 256 个种子的实验，样本标准差从约 0.005080 降到 0.002642。总体更稳和某次更偏可以并存。
    if (relerror > tolerance) {
        printf("computed result (%e) does not match expected result (%e).\n", result, PI);
        pass = false;
    }
    else {
        pass = true;
    }

    // Print results
    // sims/s 计算每秒处理的二维点数，一个点是一次模拟。每次模拟要生成两个坐标。
    printf("MonteCarloEstimatePiInlineP, Performance = %.2f sims/s, Time = "
           "%.2f(ms), NumDevsUsed = %u, Blocksize = %u\n",
           numSims / elapsedTime,
           elapsedTime * 1000.0f,
           1,
           threadBlockSize);

    sdkDeleteTimer(&timer);

    return pass;
}

// Explicit template instantiation
template struct Test<float>;
template struct Test<double>;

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

#include "../inc/asianoption.h"
#include "../inc/pricingengine.h"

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

    // This test prices a single Asian call option with European
    // exercise, with the priced averaged arithmetically on discrete
    // trading days (weekdays).
    // 默认合约只在到期时结算一次，结算依据是每个交易日的观测价格的算术均值。Single 指一份合约。
    AsianOption<Real> option;
    // 路径从 40 起步。假设某条路径的均价为 38，Call 的到期收益就是 38 - 35 = 3，均价低于 35 则为 0。
    option.spot   = static_cast<Real>(40);
    option.strike = static_cast<Real>(35);
    option.r      = static_cast<Real>(0.03);
    option.sigma  = static_cast<Real>(0.20);
    // 期限和步长的单位是年，二者相除得到 87 个观测点。第一个观测点在一次价格更新之后。
    option.tenor  = static_cast<Real>(1.0 / 3.0);
    option.dt     = static_cast<Real>(1.0 / 261);
    option.type   = AsianOption<Real>::Call;
    option.value  = static_cast<Real>(0.0);
    // 参考价只用于校验。这组参数或收益规则变化后，判断误差也需要对应的参考价。
    option.golden = static_cast<Real>(5.162534);

    // Evaluate on GPU
    printf("Pricing option on GPU (%s)\n\n", deviceProperties.name);
    // 构造函数保存运行参数。下面的 pricer(option) 通过引用回写 option.value，具体见 pricingengine.cu。
    PricingEngine<Real> pricer(numSims, device, threadBlockSize, seed);
    // 计时覆盖分配、三个核函数、拷回、CPU 汇总和释放，单位从毫秒换成秒，不能单独代表路径模拟核函数的耗时。
    sdkStartTimer(&timer);
    pricer(option);
    sdkStopTimer(&timer);
    elapsedTime = sdkGetAverageTimerValue(&timer) / 1000.0f;

    // Tolerance to compare result with expected
    // This is just to check that nothing has gone very wrong with the
    // test, the actual accuracy of the result depends on the number of
    // Monte Carlo trials
    // 这里比较的是价格绝对误差。默认单精度实测约 5.17157，双精度约 5.16834，和 5.162534 相差都小于 0.1。
    const Real tolerance = static_cast<Real>(0.1);

    // Display results
    stringstream output;
    output << "Precision:      " << ((typeid(Real) == typeid(double)) ? "double" : "single") << endl;
    output << "Number of sims: " << numSims << endl;
    output << endl;
    output << "   Spot    |   Strike   |     r      |   sigma    |   tenor    |  "
              "Call/Put  |   Value    |  Expected  |"
           << endl;
    output << "-----------|------------|------------|------------|------------|--"
              "----------|------------|------------|"
           << endl;
    output << setw(10) << option.spot << " | ";
    output << setw(10) << option.strike << " | ";
    output << setw(10) << option.r << " | ";
    output << setw(10) << option.sigma << " | ";
    output << setw(10) << option.tenor << " | ";
    output << setw(10) << (option.type == AsianOption<Real>::Call ? "Call" : "Put") << " | ";
    output << setw(10) << option.value << " | ";
    output << setw(10) << option.golden << " |";

    printf("%s\n\n", output.str().c_str());

    // Check result
    if (fabs(option.value - option.golden) > tolerance) {
        printf("computed result (%e) does not match expected result (%e).\n", option.value, option.golden);
        pass = false;
    }
    else {
        pass = true;
    }

    // Print results
    // sims/s 按每秒模拟的完整路径数计算，一条路径含 87 次价格更新。分母为上面整次调用的耗时。
    printf("MonteCarloSingleAsianOptionP, Performance = %.2f sims/s, Time = "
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

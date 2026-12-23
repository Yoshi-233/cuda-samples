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

#ifndef ASIANOPTION_H
#define ASIANOPTION_H

// 这是一份合约参数和结果。Single 指只为这一份合约估值，同一份输入可以模拟十万条不同的价格路径。
template <typename Real> struct AsianOption
{
    enum CallPut { Call, Put };

    // Parameters
    // spot 是起始价格，strike 是和 87 次观测均价比较的执行价。两者单位相同。
    Real spot;
    Real strike;
    // r 为年利率，sigma 为年化波动率。tenor 是总期限，dt 是单步长度，这里都以年为单位。
    Real r;
    Real sigma;
    Real tenor;
    Real dt;

    // Value
    // golden 是 test.cpp 提供的固定参考值。value 是 PricingEngine 计算后写回的估计值。
    Real golden;
    Real value;

    // Option type
    // Call 计算均价高过执行价的部分，Put 计算执行价高过均价的部分，两者的到期收益都以 0 为下限。
    CallPut type;
};

#endif

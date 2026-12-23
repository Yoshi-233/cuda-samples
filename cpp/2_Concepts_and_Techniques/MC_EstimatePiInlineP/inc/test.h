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

#ifndef TEST_H
#define TEST_H

// Test 把命令行选项传给估计器，并保存这一次测试的相对误差检查结果与耗时。elapsedTime 单位为秒。
template <typename Real> struct Test
{
    Test()
        : pass(false) {};

    int          device;
    unsigned int numSims;
    unsigned int threadBlockSize;
    unsigned int seed;

    bool   pass;
    double elapsedTime;

    bool operator()();
};

// Defaults are arbitrary to give sensible runtime
// sims 是总点数，bsize 是一个块内的线程数。两者可以不整除，核函数会检查 i < numSims。
#define k_sims_min  100000
#define k_sims_max  10000000
#define k_sims_def  100000
#define k_sims_qa   100000
#define k_bsize_min 32
#define k_bsize_def 128
#define k_bsize_qa  128
// 固定非零种子便于比较不同配置。只重复运行完全相同的配置，通常会重现同一组点。
#define k_seed_def  1234

// Target value
// PI 只用于 test.cpp 在 CPU 侧核对答案，设备端判定命中只需计算 x*x + y*y < 1。
#define PI 3.14159265359

#endif

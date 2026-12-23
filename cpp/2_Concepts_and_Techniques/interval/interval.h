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

#ifndef INTERVAL_H
#define INTERVAL_H

#define DEVICE   0
// 一个区间存低、高两个端点。这里用 double，一个 interval_gpu<double> 占 16 字节。
// NUM_RUNS 是性能计时期间重复启动整批方程的次数，单个方程需要迭代多少步由求解器决定。
#define TYPE     double
#define NUM_RUNS (100)

typedef TYPE T;

// 每个线程独立求一个方程。1024 块 × 每块 64 个线程 = 65536 个方程。
// 核函数用 BLOCK_SIZE 计算全局编号，结果表用 THREADS 作为行跨度，改启动配置时要让这几处保持一致。
int const BLOCK_SIZE   = 64;
int const GRID_SIZE    = 1024;
int const THREADS      = GRID_SIZE * BLOCK_SIZE;
// 每个方程预留 128 个候选区间，结果表共 128 行、65536 列，行号为结果序号，列号为线程号。
// GPU 内部的 DEPTH_WORK 也取 128，控制待处理区间栈的容量，和最终结果容量属于两个不同的限制。
int const DEPTH_RESULT = 128;

// 检查 CUDA Runtime 返回值。若有错误，输出调用位置、表达式和错误码后退出。
// 这个宏不额外等待 GPU，异步执行期间的错误还可能在后续同步或拷贝时报告。
#define CHECKED_CALL(func)                                                                                            \
    do {                                                                                                              \
        cudaError_t err = (func);                                                                                     \
        if (err != cudaSuccess) {                                                                                     \
            printf(                                                                                                   \
                "%s(%d): ERROR: %s returned %s (err#%d)\n", __FILE__, __LINE__, #func, cudaGetErrorString(err), err); \
            exit(EXIT_FAILURE);                                                                                       \
        }                                                                                                             \
    } while (0)

#endif

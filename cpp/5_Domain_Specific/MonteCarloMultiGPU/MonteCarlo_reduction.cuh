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

#ifndef MONTECARLO_REDUCTION_CUH
#define MONTECARLO_REDUCTION_CUH

#include <cooperative_groups.h>

namespace cg = cooperative_groups;

////////////////////////////////////////////////////////////////////////////////
// This function calculates total sum for each of the two input arrays.
// SUM_N must be power of two
// Unrolling provides a bit of a performance improvement for small
// to medium path counts.
////////////////////////////////////////////////////////////////////////////////

// 256 个元素分成 8 个 warp。每个 warp 同时合并两条数列，避免为了第二个统计量再启动一次内核。
template <class T, int SUM_N, int blockSize>
__device__ void
sumReduce(T *sum, T *sum2, cg::thread_block &cta, cg::thread_block_tile<32> &tile32, __TOptionValue *d_CallValue)
{
    const int VEC = 32;
    const int tid = cta.thread_rank();

    T beta  = sum[tid];
    T beta2 = sum2[tid];
    T temp, temp2;

    // lane 编号决定谁参与加法，tid 决定在整个块的表中读哪里。第二个 warp 的 lane 0 是线程 32，
    // 它先读 48，再读 40、36、34、33。每次读到的右侧值已经包含上一轮的小计。
    for (int i = VEC / 2; i > 0; i >>= 1) {
        if (tile32.thread_rank() < i) {
            temp  = sum[tid + i];
            temp2 = sum2[tid + i];
            beta += temp;
            beta2 += temp2;
            sum[tid]  = beta;
            sum2[tid] = beta2;
        }
        cg::sync(tile32);
    }
    // 组内同步只能保护各自的 32 项。下面线程 0 需要读其他七组的结果，因此还得等整个块。
    cg::sync(cta);

    if (tid == 0) {
        beta  = 0;
        beta2 = 0;
        // 两张表各取下标 0、32、64、96、128、160、192、224。最终只有线程 0 写这一份统计量。
        for (int i = 0; i < blockDim.x; i += VEC) {
            beta += sum[i];
            beta2 += sum2[i];
        }
        __TOptionValue t = {beta, beta2};
        *d_CallValue     = t;
    }
    // 防止其他 warp 先进入下一个 optionIndex，把线程 0 还在用的共享槽覆盖。
    cg::sync(cta);
}

#endif

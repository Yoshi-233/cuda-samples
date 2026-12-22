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

/* Determine eigenvalues for large matrices for intervals that contained after
 * the first step one eigenvalue
 */

#ifndef _BISECT_KERNEL_LARGE_ONEI_H_
#define _BISECT_KERNEL_LARGE_ONEI_H_

#include <cooperative_groups.h>

namespace cg = cooperative_groups;

// includes, project
#include "config.h"
#include "util.h"

// additional kernel
#include "bisect_util.cu"

////////////////////////////////////////////////////////////////////////////////
//! Determine eigenvalues for large matrices for intervals that after
//! the first step contained one eigenvalue
//! @param  g_d  diagonal elements of symmetric, tridiagonal matrix
//! @param  g_s  superdiagonal elements of symmetric, tridiagonal matrix
//! @param  n    matrix size
//! @param  num_intervals  total number of intervals containing one eigenvalue
//!                         after the first step
//! @param g_left  left interval limits
//! @param g_right  right interval limits
//! @param g_pos  index of interval / number of intervals that are smaller than
//!               right interval limit
//! @param  precision  desired precision of eigenvalues
////////////////////////////////////////////////////////////////////////////////
// 第二阶段的单值路径。每个区间只含一个特征值，所以二分后总有且仅有一半需要保留。
// 不必为第二个孩子分配位置，也不需要用前缀和整理任务。这里的名次从 1 开始。
__global__ void bisectKernelLarge_OneIntervals(float             *g_d,
                                               float             *g_s,
                                               const unsigned int n,
                                               unsigned int       num_intervals,
                                               float             *g_left,
                                               float             *g_right,
                                               unsigned int      *g_pos,
                                               float              precision)
{
    // Handle to thread block group
    cg::thread_block   cta  = cg::this_thread_block();
    // gtid 定位单值表中的一项。矩阵搬运仍按块内 threadIdx.x 分工，各块都要读完整的输入矩阵。
    const unsigned int gtid = (blockDim.x * blockIdx.x) + threadIdx.x;

    __shared__ float s_left_scratch[MAX_THREADS_BLOCK];
    __shared__ float s_right_scratch[MAX_THREADS_BLOCK];

    // active interval of thread
    // left and right limit of current interval
    float left, right;
    // number of threads smaller than the right limit (also corresponds to the
    // global index of the eigenvalues contained in the active interval)
    unsigned int right_count;
    // flag if current thread converged
    unsigned int converged = 0;
    // midpoint when current interval is subdivided
    float mid = 0.0f;
    // number of eigenvalues less than mid
    unsigned int mid_count = 0;

    // read data from global memory
    // 默认文件中原槽 6 压紧后成为单值表第 0 项。线程 0 取到 [-1.80350792,-1.79214549)，
    // 两端计数为 36、37。只需保存右端计数 37，就知道目标是全局第 37 小的特征值。
    if (gtid < num_intervals) {
        left        = g_left[gtid];
        right       = g_right[gtid];
        right_count = g_pos[gtid];
    }

    // flag to determine if all threads converged to eigenvalue
    __shared__ unsigned int converged_all_threads;

    // initialized shared flag
    if (0 == threadIdx.x) {
        converged_all_threads = 0;
    }

    cg::sync(cta);

    // process until all threads converged to an eigenvalue
    // while( 0 == converged_all_threads) {
    while (true) {
        // 每轮先假定本块能结束。计数函数中的块同步保证大家完成这一步后才会有人把标志重新置 0。
        // converged 属于单个线程，converged_all_threads 属于整个线程块。
        atomicExch(&converged_all_threads, 1);

        // update midpoint for all active threads
        if ((gtid < num_intervals) && (0 == converged)) {
            mid = computeMidpoint(left, right);
        }

        // find number of eigenvalues that are smaller than midpoint
        // 此调用在上面的 if 外。32 个单值区间只需 32 个计算线程，另 224 个线程仍要搬运矩阵。
        // 提前返回会让共享数组缺失相应的数据，也会破坏所有线程按同样次序参加块同步的安排。
        mid_count = computeNumSmallerEigenvalsLarge(
            g_d, g_s, n, mid, gtid, num_intervals, s_left_scratch, s_right_scratch, converged, cta);

        cg::sync(cta);

        // for all active threads
        if ((gtid < num_intervals) && (0 == converged)) {
            // udpate intervals -- always one child interval survives
            // 线程 0 首次取 M ≈ -1.79782677。C(M)=37 与 C(R) 相等，右半段有 37-37=0 个值，
            // 所以令 right=mid。第 3 轮 C(M)=36，左半段为空，改为令 left=mid。
            // 每次都只有一个区间，右端累计计数始终是 37，循环中无需更新这个名次。
            if (right_count == mid_count) {
                right = mid;
            }
            else {
                left = mid;
            }

            // check for convergence
            float t0 = right - left;
            float t1 = max(abs(right), abs(left)) * precision;

            // 本路径要求区间宽度严格小于两个容差的较小者。目标在 -1.8 附近时取 1e-5。
            // 示例里线程 0 经 11 轮达到要求，取最后两个端点的中点作为结果。
            if (t0 < min(precision, t1)) {
                float lambda = computeMidpoint(left, right);
                left         = lambda;
                right        = lambda;

                converged = 1;
            }
            else {
                atomicExch(&converged_all_threads, 0);
            }
        }

        // 等未收敛线程写完共享标志后再统一检查。已完成的线程也继续参加后续批次的搬运和同步。
        cg::sync(cta);

        if (1 == converged_all_threads) {
            break;
        }

        cg::sync(cta);
    }

    // write data back to global memory
    cg::sync(cta);

    if (gtid < num_intervals) {
        // intervals converged so left and right interval limit are both identical
        // and identical to the eigenvalue
        // 结果原位覆盖左端点。第 0 项约为 -1.80186284，g_pos[0] 仍是 37。
        // 主机用 left_one[0] 写入 eigenvals[36]，不会再从 g_right 取一次平均。
        g_left[gtid] = left;
    }
}

#endif // #ifndef _BISECT_KERNEL_LARGE_ONEI_H_

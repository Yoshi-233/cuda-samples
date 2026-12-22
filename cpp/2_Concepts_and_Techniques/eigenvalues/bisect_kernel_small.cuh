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

/* Determine eigenvalues for small symmetric, tridiagonal matrix */

#ifndef _BISECT_KERNEL_SMALL_H_
#define _BISECT_KERNEL_SMALL_H_

#include <cooperative_groups.h>

namespace cg = cooperative_groups;

// includes, project
#include "config.h"
#include "util.h"

// additional kernel
#include "bisect_util.cu"

////////////////////////////////////////////////////////////////////////////////
//! Bisection to find eigenvalues of a real, symmetric, and tridiagonal matrix
//! @param  g_d  diagonal elements in global memory
//! @param  g_s  superdiagonal elements in global elements (stored so that the
//!              element *(g_s - 1) can be accessed an equals 0
//! @param  n   size of matrix
//! @param  lg  lower bound of input interval (e.g. Gerschgorin interval)
//! @param  ug  upper bound of input interval (e.g. Gerschgorin interval)
//! @param  lg_eig_count  number of eigenvalues that are smaller than \a lg
//! @param  lu_eig_count  number of eigenvalues that are smaller than \a lu
//! @param  epsilon  desired accuracy of eigenvalues to compute
////////////////////////////////////////////////////////////////////////////////
// 四阶示例的执行主线。初始只有区间 0，三轮之后四个槽各含一个特征值，继续缩小到要求的精度。
// 用 C(x) 表示整条数轴上小于 x 的特征值个数。每个未收敛的活跃线程处理一个区间，
// 顺序遍历矩阵计算 C(mid)。同一轮不同区间可以并行。首轮各线程的分工见下方加载步骤。
__global__ void bisectKernel(float             *g_d,
                             float             *g_s,
                             const unsigned int n,
                             float             *g_left,
                             float             *g_right,
                             unsigned int      *g_left_count,
                             unsigned int      *g_right_count,
                             const float        lg,
                             const float        ug,
                             const unsigned int lg_eig_count,
                             const unsigned int ug_eig_count,
                             float              epsilon)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // intervals (store left and right because the subdivision tree is in general
    // not dense
    // 同一个槽的左端、右端和两个累计计数分存在四张表的相同下标。线程 t 每轮先读第 t 项。
    // 下面这两个 float 数组还会临时用作矩阵缓存。读写角色切换之前，必须先让全块完成上一种访问。
    __shared__ float s_left[MAX_THREADS_BLOCK_SMALL_MATRIX];
    __shared__ float s_right[MAX_THREADS_BLOCK_SMALL_MATRIX];

    // number of eigenvalues that are smaller than s_left / s_right
    // (correspondence is realized via indices)
    __shared__ unsigned int s_left_count[MAX_THREADS_BLOCK_SMALL_MATRIX];
    __shared__ unsigned int s_right_count[MAX_THREADS_BLOCK_SMALL_MATRIX];

    // helper for stream compaction
    // 每个线程最多产生两个非空子区间。第一个留在原位，只有第二个需要分配新槽。
    // 多留一格容纳开头的 0，使得一个前缀和既能提供追加下标，又能读出所有新增任务的总数。
    __shared__ unsigned int s_compaction_list[MAX_THREADS_BLOCK_SMALL_MATRIX + 1];

    // state variables for whole block
    // if 0 then compaction of second chunk of child intervals is not necessary
    // (because all intervals had exactly one non-dead child)
    __shared__ unsigned int compact_second_chunk;
    __shared__ unsigned int all_threads_converged;

    // number of currently active threads
    __shared__ unsigned int num_threads_active;

    // number of threads to use for stream compaction
    __shared__ unsigned int num_threads_compaction;

    // helper for exclusive scan
    // 例如第 3 轮标记 [1,0,0] 写在原数组下标 1～3。对移位指针做包含自身的前缀和，
    // 原数组头四项变成 [0,1,1,1]。原数组[t] 表示排在 t 之前的新增数，原数组[3] 表示总数。
    unsigned int *s_compaction_list_exc = s_compaction_list + 1;

    // variables for currently processed interval
    // left and right limit of active interval
    // 每个线程都有自己的边界、计数和中点。保存到局部变量后，才能把共享表借给计数函数。
    float        left        = 0.0f;
    float        right       = 0.0f;
    unsigned int left_count  = 0;
    unsigned int right_count = 0;
    // midpoint of active interval
    float mid = 0.0f;
    // number of eigenvalues smaller then mid
    unsigned int mid_count = 0;
    // affected from compaction
    unsigned int is_active_second = 0;

    s_compaction_list[threadIdx.x] = 0;
    s_left[threadIdx.x]            = 0;
    s_right[threadIdx.x]           = 0;
    s_left_count[threadIdx.x]      = 0;
    s_right_count[threadIdx.x]     = 0;

    cg::sync(cta);

    // set up initial configuration
    // 四阶实测的初始区间约为 [-1.769053, 2.269942)，两端计数为 0 和 4。
    // num_threads_active 表示目前有几个区间槽。启动时的 512 个线程在整个循环期间都存在。
    if (0 == threadIdx.x) {
        s_left[0]        = lg;
        s_right[0]       = ug;
        s_left_count[0]  = lg_eig_count;
        s_right_count[0] = ug_eig_count;

        compact_second_chunk = 0;
        num_threads_active   = 1;

        num_threads_compaction = 1;
    }

    // for all active threads read intervals from the last level
    // the number of (worst case) active threads per level l is 2^l
    while (true) {
        // 每轮先假定大家都已收敛。同步之后，发现仍需细分的线程会在辅助函数里用 atomicExch 将标志置 0。
        all_threads_converged = 1;
        cg::sync(cta);

        is_active_second = 0;
        // 在 bisect_util.cu 中读取各自的槽。第一轮仅线程 0 取得区间并算出 M ≈ 0.250445。
        // 已合并端点的槽还要检查计数差，若含多个名次则需要继续拆开。
        subdivideActiveInterval(threadIdx.x,
                                s_left,
                                s_right,
                                s_left_count,
                                s_right_count,
                                num_threads_active,
                                left,
                                right,
                                left_count,
                                right_count,
                                mid,
                                all_threads_converged);

        // 等所有线程读完区间，并等需要继续的线程更新全块标志。要么整块一起退出，要么一起参加后面的同步。
        cg::sync(cta);

        // check if done
        if (1 == all_threads_converged) {
            break;
        }

        cg::sync(cta);

        // compute number of eigenvalues smaller than mid
        // use all threads for reading the necessary matrix data from global
        // memory
        // use s_left and s_right as scratch space for diagonal and
        // superdiagonal of matrix
        // s_left、s_right 在这里改作主对角线和带补位的斜线。线程 0～3 各搬一对，
        // 随后只有负责未收敛区间的线程逐行做计数。第一轮线程 0 得到 C(M)=2，左右各有 2 个值。
        mid_count = computeNumSmallerEigenvals(
            g_d, g_s, n, mid, threadIdx.x, num_threads_active, s_left, s_right, (left == right), cta);

        // 等最后一个计数线程读完矩阵，防止先算完的线程把下一轮的区间边界写到仍在读取的共享槽。
        cg::sync(cta);

        // store intervals
        // for all threads store the first child interval in a continuous chunk of
        // memory, and the second child interval -- if it exists -- in a second
        // chunk; it is likely that all threads reach convergence up to
        // \a epsilon at the same level; furthermore, for higher level most / all
        // threads will have only one child, storing the first child compactly will
        // (first) avoid to perform a compaction step on the first chunk, (second)
        // make it for higher levels (when all threads / intervals have
        // exactly one child)  unnecessary to perform a compaction of the second
        // chunk
        if (threadIdx.x < num_threads_active) {
            if (left != right) {
                // store intervals
                // 第 2 轮线程 0 的三个计数为 0、2、2，只留左半段。线程 1 的计数为 2、3、4，
                // 左右各 1 个，左半段留在槽 1，右半段记为待追加任务。中点计数 3 包含了区间左侧已有的 2 个。
                storeNonEmptyIntervals(threadIdx.x,
                                       num_threads_active,
                                       s_left,
                                       s_right,
                                       s_left_count,
                                       s_right_count,
                                       left,
                                       mid,
                                       right,
                                       left_count,
                                       mid_count,
                                       right_count,
                                       epsilon,
                                       compact_second_chunk,
                                       s_compaction_list_exc,
                                       is_active_second);
            }
            else {
                // 区间已经足够窄，仍要把暂存在局部变量里的结果写回，因为共享表刚才装过矩阵。
                // 四阶实测到第 20 轮只剩线程 1 需要求新中点，线程 0、2、3 沿用上一轮的结果。
                storeIntervalConverged(s_left,
                                       s_right,
                                       s_left_count,
                                       s_right_count,
                                       left,
                                       mid,
                                       right,
                                       left_count,
                                       mid_count,
                                       right_count,
                                       s_compaction_list_exc,
                                       compact_second_chunk,
                                       num_threads_active,
                                       is_active_second);
            }
        }

        // necessary so that compact_second_chunk is up-to-date
        // 在全块决定是否需要前缀和之前，等各线程写完标记及第一个保留的子区间。
        cg::sync(cta);

        // perform compaction of chunk where second children are stored
        // scan of (num_threads_active / 2) elements, thus at most
        // (num_threads_active / 4) threads are needed
        // 有新增任务才做 scan。第 3 轮已有 3 个槽，线程 0 将含两个值的区间一分为二，
        // 它之前没有新增任务，所以右半段写到 3+0=3。下一轮线程 3 负责 [-1.264179,-0.759304)。
        if (compact_second_chunk > 0) {
            createIndicesCompaction(s_compaction_list_exc, num_threads_compaction, cta);

            compactIntervals(s_left,
                             s_right,
                             s_left_count,
                             s_right_count,
                             mid,
                             right,
                             mid_count,
                             right_count,
                             s_compaction_list,
                             num_threads_active,
                             is_active_second);
        }

        // 等所有追加写入使用完旧的 num_threads_active，线程 0 才能更新下一轮的槽数。
        cg::sync(cta);

        if (0 == threadIdx.x) {
            // update number of active threads with result of reduction
            // 第 3 轮读取原数组[3]=1，活跃槽数从 3 增至 4。ceilPow2 为下一次树形前缀和准备长度。
            num_threads_active += s_compaction_list[num_threads_active];

            num_threads_compaction = ceilPow2(num_threads_active);

            compact_second_chunk = 0;
        }

        // 下一轮每个线程必须看到同一份区间总数和更新后的控制标志。
        cg::sync(cta);
    }

    cg::sync(cta);

    // write resulting intervals to global mem
    // for all threads write if they have been converged to an eigenvalue to
    // a separate array

    // at most n valid intervals
    // 四个已收敛的槽按线程号导出，名次顺序由左端计数决定。槽 3 的值约 -0.796332，
    // 它的左端计数为 1。回到 bisect_small.cu，CPU 执行 eigenvalues[1] = left[3]。
    if (threadIdx.x < n) {
        // intervals converged so left and right limit are identical
        g_left[threadIdx.x] = s_left[threadIdx.x];
        // left count is sufficient to have global order
        g_left_count[threadIdx.x] = s_left_count[threadIdx.x];
    }
}

#endif // #ifndef _BISECT_KERNEL_SMALL_H_

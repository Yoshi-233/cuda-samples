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

/* Utility / shared functionality for bisection kernels */

#ifndef _BISECT_UTIL_H_
#define _BISECT_UTIL_H_

// 此文件由各内核头文件直接包含。建议先看 computeNumSmallerEigenvals 与 storeNonEmptyIntervals，
// 再看 createIndicesCompaction 和 compactIntervals。大矩阵额外用分批读取的计数版本。
// 以下 C(x) 都表示小于 x 的特征值个数。L、M、R 分别表示一个区间的左端、中点和右端。
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

// includes, project
#include "config.h"
#include "util.h"

////////////////////////////////////////////////////////////////////////////////
//! Compute the next lower power of two of n
//! @param  n  number for which next higher power of two is sought
////////////////////////////////////////////////////////////////////////////////
__device__ inline int floorPow2(int n)
{
    // early out if already power of two
    if (0 == (n & (n - 1))) {
        return n;
    }

    int exp;
    frexp((float)n, &exp);
    return (1 << (exp - 1));
}

////////////////////////////////////////////////////////////////////////////////
//! Compute the next higher power of two of n
//! @param  n  number for which next higher power of two is sought
////////////////////////////////////////////////////////////////////////////////
__device__ inline int ceilPow2(int n)
{
    // early out if already power of two
    // 树形前缀和希望长度为 2 的幂。已有 3 个区间时得到 4，已有 4 个时仍为 4。
    // 默认大矩阵第 9 轮得到 354 个区间，向上取到 512，触发第一阶段停止细分。
    if (0 == (n & (n - 1))) {
        return n;
    }

    int exp;
    frexp((float)n, &exp);
    return (1 << exp);
}

////////////////////////////////////////////////////////////////////////////////
//! Compute midpoint of interval [\a left, \a right] avoiding overflow if
//! possible
//! @param left   left / lower limit of interval
//! @param right  right / upper limit of interval
////////////////////////////////////////////////////////////////////////////////
__device__ inline float computeMidpoint(const float left, const float right)
{
    float mid;

    // 同号时先求差，避免两个很大的同号数直接相加。异号时先求和，避免直接相减导致溢出。
    if (sign_f(left) == sign_f(right)) {
        mid = left + (right - left) * 0.5f;
    }
    else {
        mid = (left + right) * 0.5f;
    }

    return mid;
}

////////////////////////////////////////////////////////////////////////////////
//! Check if interval converged and store appropriately
//! @param  addr    address where to store the information of the interval
//! @param  s_left  shared memory storage for left interval limits
//! @param  s_right  shared memory storage for right interval limits
//! @param  s_left_count  shared memory storage for number of eigenvalues less
//!                       than left interval limits
//! @param  s_right_count  shared memory storage for number of eigenvalues less
//!                       than right interval limits
//! @param  left   lower limit of interval
//! @param  right  upper limit of interval
//! @param  left_count  eigenvalues less than \a left
//! @param  right_count  eigenvalues less than \a right
//! @param  precision  desired precision for eigenvalues
////////////////////////////////////////////////////////////////////////////////
template <class S, class T>
__device__ void storeInterval(unsigned int addr,
                              float       *s_left,
                              float       *s_right,
                              T           *s_left_count,
                              T           *s_right_count,
                              float        left,
                              float        right,
                              S            left_count,
                              S            right_count,
                              float        precision)
{
    // 近似值和名次分开保存。即使稍后把两端都写成同一个数，原来的计数差仍表示有几个名次待输出。
    s_left_count[addr]  = left_count;
    s_right_count[addr] = right_count;

    // check if interval converged
    // 宽度小于等于容差就把两端合并到中点。相对项取两端较大的绝对值乘 precision，
    // 再用 MIN_ABS_INTERVAL 给接近零的区间留一个最小绝对容差。计数差为 1 时也可能还要继续缩小。
    // 四阶第 19 轮线程 1 留下的宽度约 7.75e-6，容差约 6.22e-6，因此还需第 20 轮。
    float t0 = abs(right - left);
    float t1 = max(abs(left), abs(right)) * precision;

    if (t0 <= max(MIN_ABS_INTERVAL, t1)) {
        // compute mid point
        float lambda = computeMidpoint(left, right);

        // mark as converged
        s_left[addr]  = lambda;
        s_right[addr] = lambda;
    }
    else {
        // store current limits
        s_left[addr]  = left;
        s_right[addr] = right;
    }
}

////////////////////////////////////////////////////////////////////////////////
//! Compute number of eigenvalues that are smaller than x given a symmetric,
//! real, and tridiagonal matrix
//! @param  g_d  diagonal elements stored in global memory
//! @param  g_s  superdiagonal elements stored in global memory
//! @param  n    size of matrix
//! @param  x    value for which the number of eigenvalues that are smaller is
//!              seeked
//! @param  tid  thread identified (e.g. threadIdx.x or gtid)
//! @param  num_intervals_active  number of active intervals / threads that
//!                               currently process an interval
//! @param  s_d  scratch space to store diagonal entries of the tridiagonal
//!              matrix in shared memory
//! @param  s_s  scratch space to store superdiagonal entries of the tridiagonal
//!              matrix in shared memory
//! @param  converged  flag if the current thread is already converged (that
//!         is count does not have to be computed)
////////////////////////////////////////////////////////////////////////////////
// 计数的数学直觉。将矩阵减去 xI，所有特征值随之减去 x。原来小于 x 的值会变成负值。
// 对移位后的实对称三对角矩阵做消元，在本例主元有效时，负主元数给出负特征值数。
// delta 是消元主元。只数它的符号可以得到 C(x)，不必先求出特征值。
__device__ inline unsigned int computeNumSmallerEigenvals(float             *g_d,
                                                          float             *g_s,
                                                          const unsigned int n,
                                                          const float        x,
                                                          const unsigned int tid,
                                                          const unsigned int num_intervals_active,
                                                          float             *s_d,
                                                          float             *s_s,
                                                          unsigned int       converged,
                                                          cg::thread_block   cta)
{
    float        delta = 1.0f;
    unsigned int count = 0;

    // 等所有线程把上一轮的区间边界取走。s_d、s_s 指向调用者原先保存左右端点的两张共享表。
    cg::sync(cta);

    // read data into shared memory
    // 四阶例中线程 0～3 各加载一对。g_s 从原分配的第 1 项开始，所以线程 0 能安全地读前一项 0。
    // 线程 2 搬入 d[2] ≈ -0.198331 和 b[2] ≈ -0.795752。其余线程仍会参加块同步。
    if (threadIdx.x < n) {
        s_d[threadIdx.x] = *(g_d + threadIdx.x);
        s_s[threadIdx.x] = *(g_s + threadIdx.x - 1);
    }

    // 等本块所有搬运者写完。每个活跃的计数线程接下来会读整张表，包括其他线程刚写的行。
    cg::sync(cta);

    // perform loop only for active threads
    if ((tid < num_intervals_active) && (0 == converged)) {
        // perform (optimized) Gaussian elimination to determine the number
        // of eigenvalues that are smaller than n
        // 给定一个 x，下一行依赖前一行的 delta，所以一个线程顺序扫完 n 行。并行性来自多个不同的 x。
        // 四阶第一轮线程 0 取 x ≈ 0.250445，主元依次约为 -1.112289、0.964180、-1.105521、0.633957。
        // 只遇到两个负主元，C(x)=2。首行 s_s[0]=0，初始分母取 1 即可。
        for (unsigned int k = 0; k < n; ++k) {
            delta = s_d[k] - x - (s_s[k] * s_s[k]) / delta;
            count += (delta < 0) ? 1 : 0;
        }

    } // end if thread currently processing an interval

    return count;
}

////////////////////////////////////////////////////////////////////////////////
//! Compute number of eigenvalues that are smaller than x given a symmetric,
//! real, and tridiagonal matrix
//! @param  g_d  diagonal elements stored in global memory
//! @param  g_s  superdiagonal elements stored in global memory
//! @param  n    size of matrix
//! @param  x    value for which the number of eigenvalues that are smaller is
//!              seeked
//! @param  tid  thread identified (e.g. threadIdx.x or gtid)
//! @param  num_intervals_active  number of active intervals / threads that
//!                               currently process an interval
//! @param  s_d  scratch space to store diagonal entries of the tridiagonal
//!              matrix in shared memory
//! @param  s_s  scratch space to store superdiagonal entries of the tridiagonal
//!              matrix in shared memory
//! @param  converged  flag if the current thread is already converged (that
//!         is count does not have to be computed)
////////////////////////////////////////////////////////////////////////////////
__device__ inline unsigned int computeNumSmallerEigenvalsLarge(float             *g_d,
                                                               float             *g_s,
                                                               const unsigned int n,
                                                               const float        x,
                                                               const unsigned int tid,
                                                               const unsigned int num_intervals_active,
                                                               float             *s_d,
                                                               float             *s_s,
                                                               unsigned int       converged,
                                                               cg::thread_block   cta)
{
    // 每次调用针对一个中点 x 重新计数。两个变量放在分批循环外，保留刚刚处理完的最后一行状态。
    float        delta = 1.0f;
    unsigned int count = 0;

    unsigned int rem = n;

    // do until whole diagonal and superdiagonal has been loaded and processed
    // 大矩阵每次只在共享内存中放一批。2048 行、每块 256 线程，完整评估一个中点需连续读取 8 批。
    // 首轮线程 0 用 x ≈ 0.01449645，八批结束时 count 依次为 134、262、388、523、651、790、920、1049。
    for (unsigned int i = 0; i < n; i += blockDim.x) {
        // 第一批等区间被读走，后续批等上一批的最后一位读者用完共享数据，才允许原位覆盖。
        cg::sync(cta);

        // read new chunk of data into shared memory
        // 例如线程 7 先搬第 7 行，第二批 i=256 时搬第 263 行，两次都写到共享下标 7。
        // 加载用块内 threadIdx.x，判断区间归属用调用方传入的 tid。单值路径传来的 tid 是全局线程号。
        if ((i + threadIdx.x) < n) {
            s_d[threadIdx.x] = *(g_d + i + threadIdx.x);
            s_s[threadIdx.x] = *(g_s + i + threadIdx.x - 1);
        }

        // 等这批矩阵写全。即使某个线程没有分到区间，它也有可能刚刚提供了本批必需的一个元素。
        cg::sync(cta);

        // 这个大矩阵版本按 tid 判断是否执行递推，函数体没有再用形参 converged 过滤。
        // 调用者会跳过已收敛区间的更新。不要把小矩阵计数函数的分支条件直接套在这里。
        if (tid < num_intervals_active) {
            // perform (optimized) Gaussian elimination to determine the number
            // of eigenvalues that are smaller than n
            // 每个参与计数的线程都读本批所有有效行，末批不足一整块时用 rem 限制内层循环。
            // 下一批的第 0 项继续使用上一批最后一个 delta，跨批的依赖不会被切断。
            for (unsigned int k = 0; k < min(rem, blockDim.x); ++k) {
                delta = s_d[k] - x - (s_s[k] * s_s[k]) / delta;
                // delta = (abs( delta) < (1.0e-10)) ? -(1.0e-10) : delta;
                count += (delta < 0) ? 1 : 0;
            }

        } // end if thread currently processing an interval

        rem -= blockDim.x;
    }

    return count;
}

////////////////////////////////////////////////////////////////////////////////
//! Store all non-empty intervals resulting from the subdivision of the interval
//! currently processed by the thread
//! @param  addr  base address for storing intervals
//! @param  num_threads_active  number of threads / intervals in current sweep
//! @param  s_left  shared memory storage for left interval limits
//! @param  s_right  shared memory storage for right interval limits
//! @param  s_left_count  shared memory storage for number of eigenvalues less
//!                       than left interval limits
//! @param  s_right_count  shared memory storage for number of eigenvalues less
//!                       than right interval limits
//! @param  left   lower limit of interval
//! @param  mid    midpoint of interval
//! @param  right  upper limit of interval
//! @param  left_count  eigenvalues less than \a left
//! @param  mid_count  eigenvalues less than \a mid
//! @param  right_count  eigenvalues less than \a right
//! @param  precision  desired precision for eigenvalues
//! @param  compact_second_chunk  shared mem flag if second chunk is used and
//!                               ergo requires compaction
//! @param  s_compaction_list_exc  helper array for stream compaction,
//!                                s_compaction_list_exc[tid] = 1 when the
//!                                thread generated two child intervals
//! @is_active_interval  mark is thread has a second non-empty child interval
////////////////////////////////////////////////////////////////////////////////
template <class S, class T>
__device__ void storeNonEmptyIntervals(unsigned int       addr,
                                       const unsigned int num_threads_active,
                                       float             *s_left,
                                       float             *s_right,
                                       T                 *s_left_count,
                                       T                 *s_right_count,
                                       float              left,
                                       float              mid,
                                       float              right,
                                       const S            left_count,
                                       const S            mid_count,
                                       const S            right_count,
                                       float              precision,
                                       unsigned int      &compact_second_chunk,
                                       T                 *s_compaction_list_exc,
                                       unsigned int      &is_active_second)
{
    // check if both child intervals are valid
    // 左半段有 C(M)-C(L) 个值，右半段有 C(R)-C(M) 个。两边都有值时，左边留原位，
    // 右边暂存在该线程的 mid、right 和两个计数里，等前缀和分配写入位置。
    if ((left_count != mid_count) && (mid_count != right_count)) {
        // store the left interval
        storeInterval(addr, s_left, s_right, s_left_count, s_right_count, left, mid, left_count, mid_count, precision);

        // mark that a second interval has been generated, only stored after
        // stream compaction of second chunk
        // is_active_second 是线程自己的标记，数组项交给 scan，compact_second_chunk 是全块共用的开关。
        // 只要某个线程产生第二个子区间，就把开关原子地置 1。
        is_active_second                   = 1;
        s_compaction_list_exc[threadIdx.x] = 1;
        atomicExch(&compact_second_chunk, 1);
    }
    else {
        // only one non-empty child interval

        // mark that no second child
        is_active_second                   = 0;
        s_compaction_list_exc[threadIdx.x] = 0;

        // store the one valid child interval
        // 空半段直接舍弃。只有右边非空时也复用 addr，无需给唯一保留的区间另外找位置。
        if (left_count != mid_count) {
            storeInterval(
                addr, s_left, s_right, s_left_count, s_right_count, left, mid, left_count, mid_count, precision);
        }
        else {
            storeInterval(
                addr, s_left, s_right, s_left_count, s_right_count, mid, right, mid_count, right_count, precision);
        }
    }
}
////////////////////////////////////////////////////////////////////////////////
//! Create indices for compaction, that is process \a s_compaction_list_exc
//! which is 1 for intervals that generated a second child and 0 otherwise
//! and create for each of the non-zero elements the index where the new
//! interval belongs to in a compact representation of all generated second
//! childs
//! @param   s_compaction_list_exc  list containing the flags which threads
//!                                 generated two children
//! @param   num_threads_compaction number of threads to employ for compaction
////////////////////////////////////////////////////////////////////////////////
template <class T>
__device__ void
createIndicesCompaction(T *s_compaction_list_exc, unsigned int num_threads_compaction, cg::thread_block cta)
{
    unsigned int       offset = 1;
    const unsigned int tid    = threadIdx.x;

    // higher levels of scan tree
    // 树形上扫逐步汇总相邻范围。标记 [0,1,1,1] 在这一阶段依次变为 [0,1,1,2] 和 [0,1,1,3]。
    for (int d = (num_threads_compaction >> 1); d > 0; d >>= 1) {
        cg::sync(cta);

        if (tid < d) {
            unsigned int ai = offset * (2 * tid + 1) - 1;
            unsigned int bi = offset * (2 * tid + 2) - 1;

            s_compaction_list_exc[bi] = s_compaction_list_exc[bi] + s_compaction_list_exc[ai];
        }

        offset <<= 1;
    }

    // traverse down tree: first down to level 2 across
    // 再把缺少左边累计量的位置补齐。上例得到包含自身的前缀和 [0,1,2,3]。
    // 调用者把标记表放在原数组的第 1 项开始处，所以从原数组第 0 项读到的是 [0,0,1,2,3]。
    // 前四项给出各自之前的新增数，最后的 3 就是这轮追加的区间总数。
    for (int d = 2; d < num_threads_compaction; d <<= 1) {
        offset >>= 1;
        cg::sync(cta);

        if (tid < (d - 1)) {
            unsigned int ai = offset * (tid + 1) - 1;
            unsigned int bi = ai + (offset >> 1);

            s_compaction_list_exc[bi] = s_compaction_list_exc[bi] + s_compaction_list_exc[ai];
        }
    }

    cg::sync(cta);
}

///////////////////////////////////////////////////////////////////////////////
//! Perform stream compaction for second child intervals
//! @param  s_left  shared
//! @param  s_left  shared memory storage for left interval limits
//! @param  s_right  shared memory storage for right interval limits
//! @param  s_left_count  shared memory storage for number of eigenvalues less
//!                       than left interval limits
//! @param  s_right_count  shared memory storage for number of eigenvalues less
//!                       than right interval limits
//! @param  mid    midpoint of current interval (left of new interval)
//! @param  right  upper limit of interval
//! @param  mid_count  eigenvalues less than \a mid
//! @param  s_compaction_list  list containing the indices where the data has
//!         to be stored
//! @param  num_threads_active  number of active threads / intervals
//! @is_active_interval  mark is thread has a second non-empty child interval
///////////////////////////////////////////////////////////////////////////////
template <class T>
__device__ void compactIntervals(float       *s_left,
                                 float       *s_right,
                                 T           *s_left_count,
                                 T           *s_right_count,
                                 float        mid,
                                 float        right,
                                 unsigned int mid_count,
                                 unsigned int right_count,
                                 T           *s_compaction_list,
                                 unsigned int num_threads_active,
                                 unsigned int is_active_second)
{
    const unsigned int tid = threadIdx.x;

    // perform compaction / copy data for all threads where the second
    // child is not dead
    if ((tid < num_threads_active) && (1 == is_active_second)) {
        // 保留原有 num_threads_active 个槽，第二个子区间从它们后面依次追加。
        // 例如 4 个线程的标记 [1,0,1,1] 对应排他前缀和 [0,1,1,2]，线程 0、2、3 分别写槽 4、5、6。
        unsigned int addr_w = num_threads_active + s_compaction_list[tid];

        s_left[addr_w]        = mid;
        s_right[addr_w]       = right;
        s_left_count[addr_w]  = mid_count;
        s_right_count[addr_w] = right_count;
    }
}

///////////////////////////////////////////////////////////////////////////////
//! Store intervals that have already converged (w.r.t. the desired precision),
//! duplicating intervals that contain multiple eigenvalues
//! @param  s_left  shared memory storage for left interval limits
//! @param  s_right  shared memory storage for right interval limits
//! @param  s_left_count  shared memory storage for number of eigenvalues less
//!                       than left interval limits
//! @param  s_right_count  shared memory storage for number of eigenvalues less
//!                       than right interval limits
//! @param  left   lower limit of interval
//! @param  mid    midpoint of interval (updated if split is necessary)
//! @param  right  upper limit of interval
//! @param  left_count  eigenvalues less than \a left
//! @param  mid_count  eigenvalues less than \a mid
//! @param  right_count  eigenvalues less than \a right
//! @param  s_compaction_list_exc  helper array for stream compaction, updated
//!                                at tid if split is necessary
//! @param  compact_second_chunk  shared mem flag if second chunk is used and
//!                               ergo requires compaction
//! @param  num_threads_active  number of active threads / intervals
///////////////////////////////////////////////////////////////////////////////
template <class T, class S>
__device__ void storeIntervalConverged(float             *s_left,
                                       float             *s_right,
                                       T                 *s_left_count,
                                       T                 *s_right_count,
                                       float             &left,
                                       float             &mid,
                                       float             &right,
                                       S                 &left_count,
                                       S                 &mid_count,
                                       S                 &right_count,
                                       T                 *s_compaction_list_exc,
                                       unsigned int      &compact_second_chunk,
                                       const unsigned int num_threads_active)
{
    const unsigned int tid          = threadIdx.x;
    // 本重载通过额外位置记录第二个区间的计数。沿本例两个核函数的实参往下看，
    // 带有 is_active_second 的调用匹配下面另一个重载。
    const unsigned int multiplicity = right_count - left_count;

    // check multiplicity of eigenvalue
    if (1 == multiplicity) {
        // just re-store intervals, simple eigenvalue
        s_left[tid]        = left;
        s_right[tid]       = right;
        s_left_count[tid]  = left_count;
        s_right_count[tid] = right_count;

        // mark that no second child / clear
        s_right_count[tid + num_threads_active] = 0;
        s_compaction_list_exc[tid]              = 0;
    }
    else {
        // number of eigenvalues after the split less than mid
        mid_count = left_count + (multiplicity >> 1);

        // store left interval
        s_left[tid]        = left;
        s_right[tid]       = right;
        s_left_count[tid]  = left_count;
        s_right_count[tid] = mid_count;

        mid = left;

        // mark that second child interval exists
        s_right_count[tid + num_threads_active] = right_count;
        s_compaction_list_exc[tid]              = 1;
        compact_second_chunk                    = 1;
    }
}

template <class T, class S>
__device__ void storeIntervalConverged(float             *s_left,
                                       float             *s_right,
                                       T                 *s_left_count,
                                       T                 *s_right_count,
                                       float             &left,
                                       float             &mid,
                                       float             &right,
                                       S                 &left_count,
                                       S                 &mid_count,
                                       S                 &right_count,
                                       T                 *s_compaction_list_exc,
                                       unsigned int      &compact_second_chunk,
                                       const unsigned int num_threads_active,
                                       unsigned int      &is_active_second)
{
    const unsigned int tid          = threadIdx.x;
    // 两端被合并后，宽度已经不能表示里面有几个特征值，仍需看原来的计数差。
    // 若区间代表多个名次，可以把相同的近似值分别交给不同线程输出。
    const unsigned int multiplicity = right_count - left_count;

    // check multiplicity of eigenvalue
    if (1 == multiplicity) {
        // just re-store intervals, simple eigenvalue
        s_left[tid]        = left;
        s_right[tid]       = right;
        s_left_count[tid]  = left_count;
        s_right_count[tid] = right_count;

        // mark that no second child / clear
        is_active_second           = 0;
        s_compaction_list_exc[tid] = 0;
    }
    else {
        // number of eigenvalues after the split less than mid
        // 例如计数为 [8,12]，mid_count 取 10。两个子区间共用同一个近似值，
        // 名次分成第 9、10 小和第 11、12 小两组，后续再拆到每槽一个名次。
        mid_count = left_count + (multiplicity >> 1);

        // store left interval
        s_left[tid]        = left;
        s_right[tid]       = right;
        s_left_count[tid]  = left_count;
        s_right_count[tid] = mid_count;

        mid = left;

        // mark that second child interval exists
        is_active_second           = 1;
        s_compaction_list_exc[tid] = 1;
        compact_second_chunk       = 1;
    }
}

///////////////////////////////////////////////////////////////////////////////
//! Subdivide interval if active and not already converged
//! @param tid  id of thread
//! @param  s_left  shared memory storage for left interval limits
//! @param  s_right  shared memory storage for right interval limits
//! @param  s_left_count  shared memory storage for number of eigenvalues less
//!                       than left interval limits
//! @param  s_right_count  shared memory storage for number of eigenvalues less
//!                       than right interval limits
//! @param  num_threads_active  number of active threads in warp
//! @param  left   lower limit of interval
//! @param  right  upper limit of interval
//! @param  left_count  eigenvalues less than \a left
//! @param  right_count  eigenvalues less than \a right
//! @param  all_threads_converged  shared memory flag if all threads are
//!                                 converged
///////////////////////////////////////////////////////////////////////////////
template <class T>
__device__ void subdivideActiveInterval(const unsigned int tid,
                                        float             *s_left,
                                        float             *s_right,
                                        T                 *s_left_count,
                                        T                 *s_right_count,
                                        const unsigned int num_threads_active,
                                        float             &left,
                                        float             &right,
                                        unsigned int      &left_count,
                                        unsigned int      &right_count,
                                        float             &mid,
                                        unsigned int      &all_threads_converged)
{
    // for all active threads
    // 不同线程按槽号把边界及累计计数保存到私有变量，之后共享数组就可以暂时用于矩阵加载。
    if (tid < num_threads_active) {
        left        = s_left[tid];
        right       = s_right[tid];
        left_count  = s_left_count[tid];
        right_count = s_right_count[tid];

        // check if thread already converged
        // 调用前整块先把标志设为 1。只要某个区间还需计算中点或拆分名次，就把标志置为 0。
        // 调用者在块同步后统一判断是否退出，防止一部分线程走掉、其余线程还在等待同步。
        if (left != right) {
            mid = computeMidpoint(left, right);
            atomicExch(&all_threads_converged, 0);
        }
        else if ((right_count - left_count) > 1) {
            // mark as not converged if multiple eigenvalues enclosed
            // duplicate interval in storeIntervalsConverged()
            atomicExch(&all_threads_converged, 0);
        }

    } // end for all active threads
}

#endif // #ifndef _BISECT_UTIL_H_

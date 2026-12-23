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

/* Simple CPU implementation
 *  Depends on Boost.Interval
 */

#ifndef CPU_INTERVAL_H
#define CPU_INTERVAL_H

#ifndef __USE_ISOC99
#define __USE_ISOC99
#endif

// 主机参考实现使用本例附带的 Boost.Interval。对照 GPU 代码时，先看方程、停止条件、结果布局是否一致。
// 入口为 test_interval_newton_cpu，main 在 CUDA 计时结束、结果回读后才调用本文件里的求解器。
#include <boost/numeric/interval.hpp>
#include <iostream>
#include <vector>

#include "cuda_interval.h"
// #include <iomanip>

// 这两个开关在编译时决定 CPU 区间策略和求解方式。当前启用递归，GPU 的 --n 只选择设备端实现。
#define UNPROTECTED       0
#define USE_RECURSION_CPU 1

using boost::numeric::interval;
using namespace boost::numeric;

// CPU 结果沿用 GPU 的交错布局。传入线程号 t 时，第 k 个区间落在 buf[t+k×THREADS]。
// 这里的线程号是顺序循环里的方程编号，主机不需要真的创建 65536 个系统线程。
template <class T, int N, int THREADS> class global_stack_cpu
{
private:
    T  *buf;
    int free_index;

public:
    // buf should point to an allocated global buffer of size N * THREADS *
    // sizeof(T)
    global_stack_cpu(T *buf, int thread_id)
        : buf(buf)
        , free_index(thread_id)
    {
    }

    void push(T const &v)
    {
        buf[free_index] = v;
        free_index += THREADS;
    }
    T pop()
    {
        free_index -= THREADS;
        return buf[free_index];
    }
    bool full() { return free_index >= N * THREADS; }
    bool empty() { return free_index < THREADS; }
    int  size() { return free_index / THREADS; }
};

// The function F of which we want to find roots, defined on intervals
// Should typically depend on thread_id (indexing an array of coefficients...)
// 主机和设备都用 alpha = −t/65536。CPU 和 GPU 的区间类型不同，但代表同一个方程。
template <class I> I f_cpu(I const &x, int thread_id)
{
    typedef typename I::base_type T;
    T                             alpha = -T(thread_id) / T(THREADS);
    return square(x - I(1)) + I(alpha) * x;
}

// First derivative of F, also defined on intervals
template <class I> I fd_cpu(I const &x, int thread_id)
{
    typedef typename I::base_type T;
    T                             alpha = -T(thread_id) / T(THREADS);
    return I(2) * x + I(alpha - 2);
}

// Is this interval small enough to stop iterating?
// CPU 沿用相同的停止条件。两端点之差小或函数值范围窄就接收该段，未进一步证明其中一定含根。
// 例如线程 58 实测有三个候选，其中 [0.9204523714,0.9204541014] 不含解析根，CPU 与 GPU 都保留它。
template <class I> bool is_minimal_cpu(I const &x, int thread_id)
{
    typedef typename I::base_type T;
    T const                       epsilon_x = 1e-6f;
    T const                       epsilon_y = 1e-6f;
    return !empty(x) && (width(x) <= epsilon_x * abs(median(x)) || width(f_cpu(x, thread_id)) <= epsilon_y);
}

// In some cases, Newton iterations converge slowly.
// Bisecting the interval accelerates convergence.
template <class I> bool should_bisect_cpu(I const &x, I const &x1, I const &x2, typename I::base_type alpha)
{
    typedef typename I::base_type T;
    T                             wmax = alpha * width(x);
    return width(x1) > wmax || width(x2) > wmax;
}

int const DEPTH_WORK = 128;

// Main interval Newton loop.
// Keep refining a list of intervals stored in a stack.
// Always keep the next interval to work on in registers (avoids excessive
// spilling to local mem)
// 这是可选的非递归 CPU 版本，思路与优化版 GPU 类似。当前 USE_RECURSION_CPU = 1 时不会选到它。
template <class I, int THREADS, int DEPTH_RESULT>
void newton_interval_cpu(global_stack_cpu<I, DEPTH_RESULT, THREADS> &result, I const &ix0, int thread_id)
{
    typedef typename I::base_type T;

    T const alpha = .99f; // Threshold before switching to bisection

    // Intervals to be processed
    // 这里复用栈类，模板的跨度设为 1。work 是本方程独用的连续数组，和跨方程交错存放的结果表布局不同。
    I                                  local_buffer[DEPTH_WORK];
    global_stack_cpu<I, DEPTH_WORK, 1> work(local_buffer, 0);

    // We start with the whole domain
    I ix = ix0;

    while (true) {
        // Compute (x - F({x})/F'(ix)) inter ix
        // -> may yield 0, 1 or 2 intervals
        T x  = median(ix);
        I iq = f_cpu(I(x), thread_id);
        I id = fd_cpu(ix, thread_id);

        bool has_part2;
        I    part1, part2;
        part1 = division_part1(iq, id, has_part2);
        part1 = intersect(I(x) - part1, ix);

        if (has_part2) {
            part2 = division_part2(iq, id);
            part2 = intersect(I(x) - part2, ix);
        }

        // Do we have small-enough intervals?
        if (is_minimal_cpu(part1, thread_id)) {
            result.push(part1);
            part1 = I::empty();
        }

        if (has_part2 && is_minimal_cpu(part2, thread_id)) {
            result.push(part2);
            part2 = I::empty();
        }

        if (should_bisect_cpu(ix, part1, part2, alpha)) {
            // Not so good improvement
            // Switch to bisection method for this step
            part1     = I(ix.lower(), x);
            part2     = I(x, ix.upper());
            has_part2 = true;
        }

        if ((part1.lower() <= part1.upper()) && !empty(part1)) {
            // At least 1 solution
            // We will compute part1 next
            ix = part1;

            if (has_part2 && !empty(part2)) {
                // 2 solutions
                // Save the second solution for later
                work.push(part2);
            }
        }
        else if (has_part2 && !empty(part2)) {
            // 1 solution
            // Work on that next
            ix = part2;
        }
        else {
            // No solution
            // Do we still have work to do in the stack?
            if (work.empty()) // If not, we are done
                break;
            else
                ix = work.pop(); // Otherwise, pick an interval to work on
        }
    }
}

// 默认 CPU 路径。每层只处理一个区间，共用同一结果栈。达到停止条件后返回上一层继续处理其他分支。
template <class I, int THREADS, int DEPTH_RESULT>
void newton_interval_rec_cpu(global_stack_cpu<I, DEPTH_RESULT, THREADS> &result, I const &ix, int thread_id)
{
    typedef typename I::base_type T;
    T const                       alpha = .99f; // Threshold before switching to bisection

    if (is_minimal_cpu(ix, thread_id)) {
        result.push(ix);
        return;
    }

    // Compute (x - F({x})/F'(ix)) inter ix
    // -> may yield 0, 1 or 2 intervals
    // 取中点上的函数值和整段导数范围，沿用与设备端相同的区间牛顿更新和求交方法。
    T x  = median(ix);
    I iq = f_cpu(I(x), thread_id);
    I id = fd_cpu(ix, thread_id);

    bool has_part2;
    I    part1, part2;
    part1 = division_part1(iq, id, has_part2);
    part1 = intersect(I(x) - part1, ix);

    if (has_part2) {
        part2 = division_part2(iq, id);
        part2 = intersect(I(x) - part2, ix);
    }

    if (should_bisect_cpu(ix, part1, part2, alpha)) {
        // Not so good improvement
        // Switch to bisection method for this step
        part1     = I(ix.lower(), x);
        part2     = I(x, ix.upper());
        has_part2 = true;
    }

    // CPU 先处理 part1 再处理 part2，设备递归版先处理 part2。相同区间的写入顺序可能反过来。
    // 线程 32768 在本机 CPU 上先写包含 2 的区间，后写包含 0.5 的区间。
    if ((part1.lower() <= part1.upper()) && (!empty(part1))) {
        newton_interval_rec_cpu<I, THREADS, DEPTH_RESULT>(result, part1, thread_id);
    }

    if (has_part2 && !empty(part2)) {
        newton_interval_rec_cpu<I, THREADS, DEPTH_RESULT>(result, part2, thread_id);
    }
}

// 主机遍历全部方程。每个编号新建一个写游标，计算结束再记录该列有效区间的个数。
template <class I> void test_interval_newton_cpu(I *buffer, int *nresults, I i)
{
    typedef typename I::base_type T;

    // Intervals to return
    // std::vector<I> local_buffer(BLOCK_SIZE * GRID_SIZE * DEPTH_WORK);
    for (int thread_id = 0; thread_id != BLOCK_SIZE * GRID_SIZE; ++thread_id) {
        global_stack_cpu<I, DEPTH_RESULT, THREADS> result(buffer, thread_id);

#if USE_RECURSION_CPU
        newton_interval_rec_cpu<I, THREADS>(result, i, thread_id);
#else
        newton_interval_cpu<I, THREADS>(result, i, thread_id);
#endif
        nresults[thread_id] = result.size();
    }
}

// 用 Boost 的舍入和检查策略构造参考区间类型。原例也用 I_CPU 接收从 GPU 按字节复制回来的端点。
typedef interval<T, interval_lib::policies<interval_lib::rounded_math<T>, interval_lib::checking_base<T>>> Ibase;

#if UNPROTECTED
typedef interval_lib::unprotect<Ibase>::type I_CPU;
Ibase::traits_type::rounding                 rnd;
#else
typedef Ibase I_CPU;
#endif

// 对比下面的索引与上面的循环。原版只读取 h_nresults[0] 和结果表第 0 列。
// 即使线程 1 或 65535 的区间数量、端点出错，这个校验也可能通过。不能据此判定全部方程正确。
bool checkAgainstHost(int *h_nresults, int *h_nresults_cpu, I_CPU *h_result, I_CPU *h_result_cpu)
{
    std::cout << "\nCheck against Host computation...\n\n";
    int success  = 1;
    int success1 = 1;
    int success2 = 1;

    // 先核对候选个数，再逐项比较下界和上界，允许的绝对差都是 10⁻⁶。
    if (h_nresults_cpu[0] == h_nresults[0]) {
        for (int i = 0; i != h_nresults[0]; ++i) {
            TYPE diff1 = abs(h_result[THREADS * i + 0].lower() - h_result_cpu[THREADS * i + 0].lower());
            TYPE diff2 = abs(h_result[THREADS * i + 0].upper() - h_result_cpu[THREADS * i + 0].upper());

            if ((diff1 > 1.0e-6f) || (diff2 > 1.0e-6f)) {
                success1 = 0;
                break;
            }
        }

        // in case the two intervals are reversed
        // 换一种顺序再比较一遍。若有 n 项，GPU 的第 i 项与 CPU 的第 n−1−i 项配对。
        // 两种顺序只需有一种整列匹配。这个检查不处理任意排列，也不代替用解析根验证候选区间。
        for (int i = 0; i != h_nresults[0]; ++i) {
            TYPE diff1 =
                abs(h_result[THREADS * i + 0].lower() - h_result_cpu[THREADS * (h_nresults[0] - i - 1) + 0].lower());
            TYPE diff2 =
                abs(h_result[THREADS * i + 0].upper() - h_result_cpu[THREADS * (h_nresults[0] - i - 1) + 0].upper());

            if ((diff1 > 1.0e-6f) || (diff2 > 1.0e-6f)) {
                success2 = 0;
                break;
            }
        }

        // 结果返回 main，决定程序的退出码。学习笔记里对 65536 个方程的检查由单独的临时程序完成。
        success = success1 || success2;
    }
    else
        success = 0;

    return (bool)success;
}

#endif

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

#ifndef CUDA_INTERVAL_H
#define CUDA_INTERVAL_H

#include "cuda_interval_lib.h"
#include "interval.h"

// 推荐先找文件末尾的 test_interval_newton，看线程号怎样决定方程，再顺着 case 0 进入基础版。
// 同目录 interval.html 用数轴回放真实计算。步骤按出栈顺序从 1 开始，线程和数组下标从 0 开始。
// Stack in local memory. Managed independently for each thread.
// work 工作栈用来暂存本线程还要细分的候选，线程之间不共享。模板参数 T 在这里是区间类型。
// 基础版和优化版的 N 都为 128。一个双精度区间占 16 字节，buf 的逻辑容量为 2048 字节。
// 这是有动态下标的私有数组，实际如何使用寄存器和 local memory 取决于编译结果。
template <class T, int N> class local_stack
{
private:
    T   buf[N];
    int tos;

public:
    __device__ local_stack()
        : tos(-1)
    {
    }
    // tos 指向当前栈顶，初始 −1 代表空。第一次 push 先把 tos 加到 0 再写 buf[0]。
    // top 只访问栈顶，pop 返回当前值再把 tos 减一。push 本身不检查 full，容量由示例事先选定。
    __device__ T const &top() const { return buf[tos]; }
    __device__ T       &top() { return buf[tos]; }
    __device__ void     push(T const &v) { buf[++tos] = v; }
    __device__ T        pop() { return buf[tos--]; }
    __device__ bool     full() { return tos == (N - 1); }
    __device__ bool     empty() { return tos == -1; }
};

// Stacks in global memory.
// Same function as local_stack, but accessible from the host.
// Interleaved between threads by blocks of THREADS elements.
// Independent stack for each thread, no sharing of data between threads.
// result 结果栈只保存已经满足停止条件的区间。底层全局内存由 main 分配、回读并释放。
// 每个线程自己维护 free_index，即当前列下一个可写的位置。写入位置互不重叠，无须原子加或块同步。
template <class T, int N, int THREADS> class global_stack
{
private:
    T  *buf;
    int free_index;

public:
    // buf should point to an allocated global buffer of
    // size N * THREADS * sizeof(T)
    __device__ global_stack(T *buf, int thread_id)
        : buf(buf)
        , free_index(thread_id)
    {
    }

    // 把 buf 看作 128 行 × 65536 列。线程 t 的第 k 项写在 buf[k×65536+t]，k 从 0 开始。
    // 线程 32768 先写 32768，再写 98304。邻居线程 32769 对应 32769、98305。
    // 相邻线程写各自同一行时地址连续，有利于合并访存。各线程何时出结果仍可能不同。
    __device__ void push(T const &v)
    {
        buf[free_index] = v;
        free_index += THREADS;
    }
    __device__ T pop()
    {
        free_index -= THREADS;
        return buf[free_index];
    }
    __device__ bool full() { return free_index >= N * THREADS; }
    __device__ bool empty() { return free_index < THREADS; }
    // 两次 push 后 free_index = 32768 + 2×65536，整数除以 65536 得到 2，正好是有效结果的个数。
    __device__ int  size() { return free_index / THREADS; }
};

// The function F of which we want to find roots, defined on intervals
// Should typically depend on thread_id (indexing an array of coefficients...)
// 所有线程共用同一段代码和初始区间，系数 alpha 由全局编号决定。先转浮点数再除，保留小数部分。
// 线程 32768 的 alpha = −0.5，方程 (x−1)²−0.5x = (x−0.5)(x−2) 有两个不同的根。
// 线程 0 的 alpha = 0，方程 (x−1)² = 0 只有重根 1。两者很适合对照停止条件。
template <class T> __device__ interval_gpu<T> f(interval_gpu<T> const &x, int thread_id)
{
    typedef interval_gpu<T> I;
    T                       alpha = -T(thread_id) / T(THREADS);
    return square(x - I(1)) + I(alpha) * x;
}

// First derivative of F, also defined on intervals
// 导数为 2x+alpha−2。调用时传入整段区间，返回这段上导数的范围。线程 32768 对应 2x−2.5。
template <class T> __device__ interval_gpu<T> fd(interval_gpu<T> const &x, int thread_id)
{
    typedef interval_gpu<T> I;
    T                       alpha = -T(thread_id) / T(THREADS);
    return I(2) * x + I(alpha - 2);
}

// Is this interval small enough to stop iterating?
// 满足任意一个宽度条件就接收这个非空区间。前者控制 x 的相对宽度，后者控制函数值范围的绝对宽度。
// 函数值变化小不保证它能取到零。线程 0 的区间 [1.0001190758,1.0004466109] 完全高于根 1，
// 但函数值范围宽度约 1.85×10⁻⁷，仍满足第二项。在回放中点“多出的候选”可直接定位这一步。
template <class T> __device__ bool is_minimal(interval_gpu<T> const &x, int thread_id)
{
    T const epsilon_x = 1e-6f;
    T const epsilon_y = 1e-6f;
    return !empty(x) && (width(x) <= epsilon_x * abs(median(x)) || width(f(x, thread_id)) <= epsilon_y);
}

// In some cases, Newton iterations converge slowly.
// Bisecting the interval accelerates convergence.
template <class T>
// 这里的 alpha 是 0.99 左右的收缩门槛，与 f 中依赖线程号的系数分开理解。
// 只要一段非空候选仍比原宽度的 99% 更宽，就把本轮改为中点二分，避免反复做收效很小的更新。
__device__ bool should_bisect(interval_gpu<T> const &x, interval_gpu<T> const &x1, interval_gpu<T> const &x2, T alpha)
{
    T wmax = alpha * width(x);
    return (!empty(x1) && width(x1) > wmax) || (!empty(x2) && width(x2) > wmax);
}

// Main interval Newton loop.
// Keep refining a list of intervals stored in a stack.
// Always keep the next interval to work on in registers
// (avoids excessive spilling to local mem)
// --n=1 优化版。对照下面的基础版，重点看 ix 何时直接复用、什么时候才需要 work.push。
// 让下一轮的输入尽量留在当前变量里，可以减少工作栈读写。具体是否分配到寄存器由编译器决定。
template <class T, int THREADS, int DEPTH_RESULT>
__device__ void
newton_interval(global_stack<interval_gpu<T>, DEPTH_RESULT, THREADS> &result, interval_gpu<T> const &ix0, int thread_id)
{
    typedef interval_gpu<T> I;
    int const               DEPTH_WORK = 128;

    T const alpha = .99f; // Threshold before switching to bisection

    // Intervals to be processed
    local_stack<I, DEPTH_WORK> work;

    // We start with the whole domain
    // 初始区间直接赋给 ix，基础版则会先压栈再弹出。
    I ix = ix0;

    while (true) {
        // Compute (x - F({x})/F'(ix)) inter ix
        // -> may yield 0, 1 or 2 intervals
        // 和基础版一样，取中点的函数值除以整段导数范围。若得到两段商，分别更新并限制在原搜索区间内。
        T x  = median(ix);
        I iq = f(I(x), thread_id);
        I id = fd(ix, thread_id);

        bool has_part2;
        I    part1, part2 = I::empty();
        part1 = division_part1(iq, id, has_part2);
        part1 = intersect(I(x) - part1, ix);

        if (has_part2) {
            part2 = division_part2(iq, id);
            part2 = intersect(I(x) - part2, ix);
        }

        // Do we have small-enough intervals?
        // 先把收敛的分支写进结果表，再将它标记为空。后面只调度剩下的分支。
        // 这种写法减少了先把已完成区间压回工作栈、下一轮再弹出检查的开销。
        if (is_minimal(part1, thread_id)) {
            result.push(part1);
            part1 = I::empty();
        }

        if (has_part2 && is_minimal(part2, thread_id)) {
            result.push(part2);
            part2 = I::empty();
        }

        if (should_bisect(ix, part1, part2, alpha)) {
            // Not so good improvement
            // Switch to bisection method for this step
            part1     = I(ix.lower(), x);
            part2     = I(x, ix.upper());
            has_part2 = true;
        }

        // 两个分支都需要继续时，下一轮直接处理 part1，把 part2 暂存到栈中。
        // 线程 32768 在优化版先写覆盖 2 的区间，再写覆盖 0.5 的区间，和基础版顺序相反。
        if (!empty(part1)) {
            // At least 1 solution
            // We will compute part1 next
            ix = part1;

            if (has_part2 && !empty(part2)) {
                // 2 solutions
                // Save the second solution for later
                work.push(part2);
            }
        }
        // 只剩 part2 时让它直接成为下一轮输入，省去一次入栈和出栈。
        else if (has_part2 && !empty(part2)) {
            // 1 solution
            // Work on that next
            ix = part2;
        }
        else {
            // No solution
            // Do we still have work to do in the stack?
            // 当前路径没有剩余工作。先前还有分支就取回，否则才结束本线程。其他线程独立推进。
            if (work.empty()) // If not, we are done
                break;
            else
                ix = work.pop(); // Otherwise, pick an interval to work on
        }
    }
}

// Recursive implementation
// --n=2 递归版。通过设备函数调用栈保留待返回的位置，所有调用共享本线程的 result 引用。
// main 中的 cudaDeviceSetLimit(cudaLimitStackSize, 8192) 就与这种嵌套调用有关。
template <class T, int THREADS, int DEPTH_RESULT>
__device__ void newton_interval_rec(global_stack<interval_gpu<T>, DEPTH_RESULT, THREADS> &result,
                                    interval_gpu<T> const                                &ix,
                                    int                                                   thread_id)
{
    typedef interval_gpu<T> I;
    T const                 alpha = .99f; // Threshold before switching to bisection

    // 到达停止条件只结束这一次调用，返回上层后仍可能有另一个区间需要处理。
    if (is_minimal(ix, thread_id)) {
        result.push(ix);
        return;
    }

    // Compute (x - F({x})/F'(ix)) inter ix
    // -> may yield 0, 1 or 2 intervals
    T x  = median(ix);
    I iq = f(I(x), thread_id);
    I id = fd(ix, thread_id);

    bool has_part2;
    I    part1, part2 = I::empty();
    part1 = division_part1(iq, id, has_part2);
    part1 = intersect(I(x) - part1, ix);

    if (has_part2) {
        part2 = division_part2(iq, id);
        part2 = intersect(I(x) - part2, ix);
    }

    if (should_bisect(ix, part1, part2, alpha)) {
        // Not so good improvement
        // Switch to bisection method for this step
        part1     = I(ix.lower(), x);
        part2     = I(x, ix.upper());
        has_part2 = true;
    }

    // 先递归 part2，再递归 part1。对本例相当于基础版先压 part1 后压 part2 的后进先出顺序。
    if (has_part2 && !empty(part2)) {
        newton_interval_rec<T, THREADS, DEPTH_RESULT>(result, part2, thread_id);
    }

    if (!empty(part1)) {
        newton_interval_rec<T, THREADS, DEPTH_RESULT>(result, part1, thread_id);
    }
}

// Naive implementation, no attempt to keep the top of the stack in registers
// --n=0 基础版。一个线程在同一个 while 内完成一整棵搜索树，分叉时不会为子区间再启动核函数。
// 把下面的步骤和 interval.html 中的线程 32768 对照，第一次分叉和第一次找到候选是两件不同的事。
template <class T, int THREADS, int DEPTH_RESULT>
__device__ void newton_interval_naive(global_stack<interval_gpu<T>, DEPTH_RESULT, THREADS> &result,
                                      interval_gpu<T> const                                &ix0,
                                      int                                                   thread_id)
{
    typedef interval_gpu<T> I;
    int const               DEPTH_WORK = 128;
    T const                 alpha      = .99f; // Threshold before switching to bisection

    // Intervals to be processed
    // DEPTH_WORK 限制同时存放的待处理区间数。分支被取出后栈槽就能复用，整个搜索的步数可以超过这个数。
    local_stack<I, DEPTH_WORK> work;

    // We start with the whole domain
    // 先放入整个 [0.01,4]。所有线程的初始范围一致，后续根据各自的函数值和导数走不同路径。
    work.push(ix0);

    while (!work.empty()) {
        // 一次 pop 对应交互图的一步。这里取出的是栈顶区间的副本，旧栈项已移除。
        I ix = work.pop();

        // 区间足够小就直接写结果表，不再分叉。线程 32768 的第 7 步写 buffer[32768]，覆盖 0.5。
        // 第 12 步写 buffer[98304]，覆盖 2。这两次写入之间还处理了其他待收窄区间。
        if (is_minimal(ix, thread_id)) {
            result.push(ix);
        }
        else {
            // Compute (x - F({x})/F'(ix)) inter ix
            // -> may yield 0, 1 or 2 intervals
            // 设 ix 为当前区间，x 为它的中点。I(x) 只含中点，故 iq 近似是一个数，id 则覆盖整段的导数。
            // 第一次出栈时，线程 32768 得到 x ≈ 2.005、iq ≈ 0.007525、id ≈ [−2.48,5.5]。
            // id 跨过 0，商可能分裂为两段。division_part1 同时通过引用参数告诉调用者是否还有第二段。
            T x  = median(ix);
            I iq = f(I(x), thread_id);
            I id = fd(ix, thread_id);

            bool has_part2;
            I    part1, part2 = I::empty();
            // 先计算一段商，再从中点减去这段商，最后和原区间求交。变量 part1 会先后装这两个不同的量。
            // 第一段商约为 (−∞,−0.003034]，减完得到 [2.008034,+∞)，与原区间相交后只剩 [2.008034,4]。
            part1 = division_part1(iq, id, has_part2);
            part1 = intersect(I(x) - part1, ix);

            // 第二段商约为 [0.001368,+∞)，更新、求交后得到 part2 ≈ [0.01,2.003632]。
            // 此时两个解析根都在 part2 中。得到两段并不保证每段各含一个根，求解器还需继续筛选。
            if (has_part2) {
                part2 = division_part2(iq, id);
                part2 = intersect(I(x) - part2, ix);
            }

            // 如果区间收缩太少，用原区间的左右两半替代本轮候选。线程 32768 第一次分叉来自区间除法，未走此处二分。
            if (should_bisect(ix, part1, part2, alpha)) {
                // Not so good improvement
                // Switch to bisection method for this step
                part1     = I(ix.lower(), x);
                part2     = I(x, ix.upper());
                has_part2 = true;
            }

            // 先压 part1，后压 part2，下一轮优先处理 part2。求交为空的区间不再压栈。
            // 线程 32768 第 2 步分出 [1.340773,2.003632] 和 [0.01,0.803848]，此时才把 2 和 0.5 分开。
            // 第二步结束时栈中还有三段。第一步留下的 [2.008034,4] 在栈底，最后三步才轮到它，至第 15 步排空。
            if (!empty(part1)) {
                work.push(part1);
            }

            if (has_part2 && !empty(part2)) {
                work.push(part2);
            }
        }
    }
}

// 核函数从 interval.cu 的计时循环启动。一个线程对应一个方程，buffer 和 nresults 由所有线程分列写入。
// 用实际配置代入，块 512 的线程 0 得到全局编号 32768，块 1023 的线程 63 则得到 65535。
template <class T>
__global__ void
test_interval_newton(interval_gpu<T> *buffer, int *nresults, interval_gpu<T> i, int implementation_choice)
{
    int                     thread_id = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    typedef interval_gpu<T> I;

    // Intervals to return
    // 构造的是指向现有全局缓冲区的轻量对象，把写游标初始化为当前线程号。每次启动重新从第 0 行开始。
    global_stack<I, DEPTH_RESULT, THREADS> result(buffer, thread_id);

    // 所有线程收到同一个 implementation_choice。进入对应函数后，每个线程根据自己的数据决定循环次数和分支。
    switch (implementation_choice) {
    case 0:
        newton_interval_naive<T, THREADS>(result, i, thread_id);
        break;

    case 1:
        newton_interval<T, THREADS>(result, i, thread_id);
        break;

#if (__CUDA_ARCH__ >= 200)

    case 2:
        newton_interval_rec<T, THREADS>(result, i, thread_id);
        break;
#endif

    default:
        newton_interval_naive<T, THREADS>(result, i, thread_id);
    }

    // 回到核函数，把当前列的有效长度写回。线程 32768 写 2，线程 58 实测写 3。
    // 这一步只给出候选数量。CPU 可用 nresults[t] 和 buffer[k×THREADS+t] 取出线程 t 的全部有效项。
    nresults[thread_id] = result.size();
}

#endif

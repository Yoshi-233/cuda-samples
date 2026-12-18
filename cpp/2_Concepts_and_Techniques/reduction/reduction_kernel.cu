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

/*
    Parallel reduction kernels
*/

#ifndef _REDUCE_KERNEL_H_
#define _REDUCE_KERNEL_H_

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <stdio.h>

/**
 * 阅读顺序 · 同目录的 reduction.html 可以选择第 0～9 版单步演示。以下数组下标从 0 开始。
 * reduction.cpp 负责选输入和计时。本文件底部的主机函数 reduce 选一个核函数启动，每块交回一个局部和。
 * 新读者从 reduce0 开始，先问“谁执行加法”“读哪两项”“结果放在哪”。再比较下一版变动的部分。
 *
 * 0、1、2 用 1～8 比较线程分工和共享内存地址。3 把第一轮加法移到读输入时。
 * 4、5 对照共享内存循环和编译期展开。6 让同一批线程反复读取输入。7 每个 warp 先交一个结果。
 * 8、9 让 Cooperative Groups 负责组内归约，区别在于最后参加归约的组有多少个、每组有多少线程。
 */
namespace cg = cooperative_groups;

// Utility class used to avoid linker errors with extern
// unsized shared memory arrays with templated type
// 转换运算符让 T *sdata = SharedMemory<T>() 取得本块的动态共享内存首地址。
// 容量来自 <<<grid, block, smemSize>>> 的第三项，单位为字节。一个块一份，块结束时自动回收。
template <class T> struct SharedMemory
{
    __device__ inline operator T *()
    {
        extern __shared__ int __smem[];
        return (T *)__smem;
    }

    __device__ inline operator const T *() const
    {
        extern __shared__ int __smem[];
        return (T *)__smem;
    }
};

// specialize for double to avoid unaligned memory
// access compile errors
// double 通常要求 8 字节对齐。这个特化直接以 double 声明共享区，避免沿用 int 的对齐要求。
template <> struct SharedMemory<double>
{
    __device__ inline operator double *()
    {
        extern __shared__ double __smem_d[];
        return (double *)__smem_d;
    }

    __device__ inline operator const double *() const
    {
        extern __shared__ double __smem_d[];
        return (double *)__smem_d;
    }
};

/**
 * 第 7 版调用两次，先合并各 warp 的线程值，再合并共享内存中的 warp 局部和。
 * 以完整的 32 个 lane 为例，offset 依次为 16、8、4、2、1。沿 lane 0 的求和路径，每轮取本 warp 内
 * 更高编号线程在本轮开始时提供的值。归约结束只用 lane 0 的完整和，其他 lane 的返回值不必相同。
 *
 * 原版注意点（NVIDIA/cuda-samples#398）。mask 限定参与者，省略的第四个参数 width 仍为 32。
 * 例如 mask=0x0f 时，lane 0 在前 3 轮会读未参加的 lane 16、8、4。返回值未定义，不能依赖自动补零。
 * 本例的掩码从最低位连续置 1，参与数为 2 的幂。修复思路见 PR #479，用 width=__popc(mask)，
 * 从 width/2 开始，并把 width 传入 shuffle。只剩一个 lane 时无需交换。任意稀疏掩码不能照搬。
 */
template <class T> __device__ __forceinline__ T warpReduceSum(unsigned int mask, T mySum)
{
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        // PTX 的 shfl.sync.down.b32 传递数据，随后还需加法指令。下一轮要用本轮更新后的 mySum。
        mySum += __shfl_down_sync(mask, mySum, offset);
    }
    return mySum;
}

// 这里检查编译目标。T400 对应 SM 7.5，编译设备代码时 __CUDA_ARCH__ 为 750，使用上方通用版本。
#if __CUDA_ARCH__ >= 800
// Specialize warpReduceFunc for int inputs to use __reduce_add_sync intrinsic
// when on SM 8.0 or higher
template <> __device__ __forceinline__ int warpReduceSum<int>(unsigned int mask, int mySum)
{
    // 对 SM 8.0 及以上的 int 实例，一条 redux.sync.add.s32 表达组内整数归约。
    // 参与线程都得到和。当前源码的 float、double 仍调用上面的 shuffle 循环。指令条数不等于周期数。
    mySum = __reduce_add_sync(mask, mySum);
    return mySum;
}
#endif

/*
    Parallel sum reduction using shared memory
    - takes log(n) steps for n input elements
    - uses n threads
    - only works for power-of-2 arrays
*/

/* This reduction interleaves which threads are active by using the modulo
   operator.  This operator is very expensive on GPUs, and the interleaved
   inactivity means that no whole warps are active, which is also very
   inefficient */
/**
 * 第 0 版 · 先确定每轮有效的下标。用 1 个块、8 个线程，输入 1～8。
 * 步长 s     做加法的 tid     本轮结束后的 sdata[0..7]
 * 加载        全员搬运          1  2  3  4   5  6   7  8
 *  1         0 2 4 6           3  2  7  4  11  6  15  8
 *  2         0 4              10  2  7  4  26  6  15  8
 *  4         0                36  2  7  4  26  6  15  8
 * 不再参与的旧值仍留在原位置。7 次加法分成 3 层依赖，同层的加法可以并行。
 * 这里要求块大小适合逐轮对半分。总输入长度可以有尾项，最后一个块会补 0。
 */
template <class T> __global__ void reduce0(T *g_idata, T *g_odata, unsigned int n)
{
    // Handle to thread block group
    // cta 指当前线程块。sdata 的指针由每个线程取得，指向同一块内的同一片共享内存。
    cg::thread_block cta   = cg::this_thread_block();
    T               *sdata = SharedMemory<T>();

    // load shared mem
    // tid 在每块从 0 开始，i 在整张输入表中定位。每块 8 线程时，块 1 的线程 3 读全局下标 11。
    unsigned int tid = threadIdx.x;
    unsigned int i   = blockIdx.x * blockDim.x + threadIdx.x;

    // 例如 13 个数用两个 8 线程块。块 1 的线程 5～7 写入加法单位元 0，仍须参加下面所有块同步。
    sdata[tid] = (i < n) ? g_idata[i] : 0;

    // 全块等待初次写入。线程 0 马上会读线程 1 写入的格子。这个同步只管本块。
    cg::sync(cta);

    // do reduction in shared mem
    // 每轮把相距 s 的两个局部和合并为含 2*s 项的新和。只让每组的首线程写回，组内不会重复写。
    for (unsigned int s = 1; s < blockDim.x; s *= 2) {
        // modulo arithmetic is slow!
        if ((tid % (2 * s)) == 0) {
            // 跟踪线程 4。首轮 5 + 6 = 11，次轮读线程 6 先前算出的 15，得到 26。末轮线程 0 读取这个 26。
            sdata[tid] += sdata[tid + s];
        }

        // 屏障放在 if 外。第二轮线程 0 要读 sdata[2] 中的 7，必须等线程 2 完成 3 + 4。
        // 即使当轮不做加法，也要一起到达屏障。
        cg::sync(cta);
    }

    // write result for this block to global mem
    // 每块只写一项。若输入为 1～16，两个块各写 36 和 100，主机再组织一轮得到 136。
    if (tid == 0)
        g_odata[blockIdx.x] = sdata[0];
}

/* This version uses contiguous threads, but its interleaved
   addressing results in many shared memory bank conflicts.
*/
/**
 * 第 1 版 · 保持加法配对，改由连续线程执行。比较第 0 版相同的 sdata 表。
 * 第一轮 s=1 时，tid 0、1、2、3 依次更新下标 0、2、4、6。第二轮 tid 0、1 更新下标 0、4。
 * 例如线程 1 最初搬入 2，之后依次负责 3 + 4 = 7 和 11 + 15 = 26，装载和计算可以由不同线程负责。
 * 64 线程块首轮仍做 32 次加法。之前两个 warp 各有 16 个线程做加法，这一版集中在 warp 0。
 * warp 1 仍需参加同步。后续不足 32 项时，warp 0 也只有部分线程做加法。
 */
template <class T> __global__ void reduce1(T *g_idata, T *g_odata, unsigned int n)
{
    // Handle to thread block group
    cg::thread_block cta   = cg::this_thread_block();
    T               *sdata = SharedMemory<T>();

    // load shared mem
    unsigned int tid = threadIdx.x;
    unsigned int i   = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (i < n) ? g_idata[i] : 0;

    cg::sync(cta);

    // do reduction in shared mem
    for (unsigned int s = 1; s < blockDim.x; s *= 2) {
        // index 是共享内存的目标下标。超过块长度的线程跳过加法，避免了用 tid 取模来挑选线程。
        int index = 2 * s * tid;

        if (index < blockDim.x) {
            // 以 32 位 int、sdata[0] 位于 Bank 0 为例，Bank 编号是下标 % 32。
            // 64 线程块首轮读左操作数时，同一 warp 的线程 0 和 16 访问下标 0 和 32，落在同一 Bank 的不同字。
            // 硬件需要分批服务这一次请求。两者若读同一个字可广播。这种冲突影响吞吐量，和读写竞态不同。
            sdata[index] += sdata[index + s];
        }

        cg::sync(cta);
    }

    // write result for this block to global mem
    if (tid == 0)
        g_odata[blockIdx.x] = sdata[0];
}

/*
    This version uses sequential addressing -- no divergence or bank conflicts.
*/
/**
 * 第 2 版 · 让线程编号和同一次读取的地址都连续。每一轮将后半段加到前半段。
 * 1～8 先按 s=4 配对，得到 [1+5, 2+6, 3+7, 4+8] = [6, 8, 10, 12]。
 * s=2 得到 [16, 20]，s=1 得到 36。加法顺序改变，浮点输入末位可能与前两版不同。
 */
template <class T> __global__ void reduce2(T *g_idata, T *g_odata, unsigned int n)
{
    // Handle to thread block group
    cg::thread_block cta   = cg::this_thread_block();
    T               *sdata = SharedMemory<T>();

    // load shared mem
    unsigned int tid = threadIdx.x;
    unsigned int i   = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (i < n) ? g_idata[i] : 0;

    cg::sync(cta);

    // do reduction in shared mem
    // s >>= 1 对这里的无符号步长相当于除以 2。s < 32 后只有 warp 0 的一部分线程需要做加法。
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            // 64 线程块第一轮 s=32。warp 0 读左侧 0～31，再读右侧 32～63。每组读取各覆盖 32 个 Bank。
            // 线程 0 的两个下标 0 和 32 都映射到 Bank 0，但它们分属不同读取。判断冲突要横看同一条访存指令。
            // 不同 warp 各自发出请求，仍可能因共享硬件带宽而排队。
            sdata[tid] += sdata[tid + s];
        }

        cg::sync(cta);
    }

    // write result for this block to global mem
    if (tid == 0)
        g_odata[blockIdx.x] = sdata[0];
}

/*
    This version uses n/2 threads --
    it performs the first level of reduction when reading from global memory.
*/
/**
 * 第 3 版 · 读显存时先加一对。8 个数现在只启动 4 个线程，每个线程最多读 2 项。
 * 下标配对为 (0,4)、(1,5)、(2,6)、(3,7)，直接把 6、8、10、12 放入共享内存。
 * 与第 2 版相比，读取的原始元素总量相同，少了一轮写入和块同步。大数组还可能减少首轮块数。
 */
template <class T> __global__ void reduce3(T *g_idata, T *g_odata, unsigned int n)
{
    // Handle to thread block group
    cg::thread_block cta   = cg::this_thread_block();
    T               *sdata = SharedMemory<T>();

    // perform first level of reduction,
    // reading from global memory, writing to shared memory
    unsigned int tid = threadIdx.x;
    // 每块覆盖 2 * blockDim.x 项。块宽 4 时块 1 从 8 开始，线程 2 读下标 10 和 14，算出 11 + 15 = 26。
    // 同一 warp 的相邻线程第一次读相邻下标，第二次仍读相邻下标，有利于合并全局内存请求。
    unsigned int i   = blockIdx.x * (blockDim.x * 2) + threadIdx.x;

    // mySum 是每个线程私有的局部量，通常放在寄存器中。这里赋初值读的是全局内存。
    T mySum = (i < n) ? g_idata[i] : 0;

    // 第二项单独检查。n=7、每块 4 线程时，线程 3 有第一项 4，下标 7 越界，保留 4。总和为 28。
    if (i + blockDim.x < n)
        mySum += g_idata[i + blockDim.x];

    sdata[tid] = mySum;
    cg::sync(cta);

    // do reduction in shared mem
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            // 连续赋值从右往左。先把伙伴的局部和加进自己的 mySum，再把新值写到 sdata[tid] 给其他线程读。
            // 线程 1 在 s=2 时用 8 + 12 得到 20。同步后线程 0 在 s=1 时把自己的 16 与这个 20 合成 36。
            sdata[tid] = mySum = mySum + sdata[tid + s];
        }

        cg::sync(cta);
    }

    // write result for this block to global mem
    if (tid == 0)
        // 线程 0 自己已经持有完整的块和，可以直接写到显存。
        g_odata[blockIdx.x] = mySum;
}

/*
    This version uses the warp shuffle operation if available to reduce
    warp synchronization. When shuffle is not available the final warp's
    worth of work is unrolled to reduce looping overhead.

    See
   http://devblogs.nvidia.com/parallelforall/faster-parallel-reductions-kepler/
    for additional information about using shuffle to perform a reduction
    within a warp.

    Note, this kernel needs a minimum of 64*sizeof(T) bytes of shared memory.
    In other words if blockSize <= 32, allocate 64*sizeof(T) bytes.
    If blockSize > 32, allocate blockSize*sizeof(T) bytes.
*/
/**
 * 第 4 版 · 跨 warp 用共享内存，最后 32 个局部和在 warp 0 中通过 shuffle 合并。
 * 以下用一个 128 线程块、输入 1～256。第 0 号线程的计算过程可与 reduction.html 对照。
 * blockSize 是模板实参，blockDim.x 来自启动配置。下方主机的 switch 让两者匹配。
 * 阅读此版以及 5、6、8 版的 tiled_partition<32> 时，选至少 32 个线程且能整分为 32 线程组的块。
 */
template <class T, unsigned int blockSize> __global__ void reduce4(T *g_idata, T *g_odata, unsigned int n)
{
    // Handle to thread block group
    cg::thread_block cta   = cg::this_thread_block();
    T               *sdata = SharedMemory<T>();

    // perform first level of reduction,
    // reading from global memory, writing to shared memory
    unsigned int tid = threadIdx.x;
    unsigned int i   = blockIdx.x * (blockDim.x * 2) + threadIdx.x;

    // 线程 0 读 1 和 129，得到 130。线程 64 读 65 和 193，得到 258。先各自写入共享内存。
    T mySum = (i < n) ? g_idata[i] : 0;

    if (i + blockSize < n)
        mySum += g_idata[i + blockSize];

    sdata[tid] = mySum;
    cg::sync(cta);

    // do reduction in shared mem
    // 注意严格大于 32。128 线程只执行 s=64 一轮，保留 64 项。256 线程则先做 s=128 再做 s=64。
    for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            // s=64 时线程 0 用自己的 130 加上 sdata[64] 的 258，得到 388，再写 sdata[0]。
            // 读取 Bank 0 和写回 Bank 0 是不同指令。warp 0 同一次读的下标为 64～95，彼此分散在 32 个 Bank。
            sdata[tid] = mySum = mySum + sdata[tid + s];
        }

        // 线程 32 在这一轮算出 194 + 322 = 516。线程 0 需要等它写完，下一个阶段才可读 sdata[32]。
        cg::sync(cta);
    }

    // 将每 32 个相邻线程划为一组。下面用整个块内编号挑出第 0 组，组内编号则在每组从 0 重新开始。
    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

    if (cta.thread_rank() < 32) {
        // Fetch final intermediate sum from 2nd warp
        // 补上未在循环里执行的 s=32。这里要跨 warp 读取，线程 0 得到 388 + 516 = 904。
        // 块恰好有 32 线程时，只有一个 warp，跳过这一步。
        if (blockSize >= 64)
            mySum += sdata[tid + 32];
        // Reduce final warp using shuffle
        // shuffle 把本组更高编号线程在本轮开始时的 mySum 传过来。每轮更新的值供下一轮使用。
        // 线程 0 依次加上 1032、2064、4128、8256、16512，得到 1936、4000、8128、16384、32896。
        // 这五轮不再通过共享内存传值，因此不必让其余 warp 每轮都到达块屏障。
        for (int offset = tile32.size() / 2; offset > 0; offset /= 2) {
            mySum += tile32.shfl_down(mySum, offset);
        }
    }

    // write result for this block to global mem
    if (cta.thread_rank() == 0)
        g_odata[blockIdx.x] = mySum;
}

/*
    This version is completely unrolled, unless warp shuffle is available, then
    shuffle is used within a loop.  It uses a template parameter to achieve
    optimal code for any (power of 2) number of threads.  This requires a switch
    statement in the host code to handle all the different thread block sizes at
    compile time. When shuffle is available, it is used to reduce warp
   synchronization.

    Note, this kernel needs a minimum of 64*sizeof(T) bytes of shared memory.
    In other words if blockSize <= 32, allocate 64*sizeof(T) bytes.
    If blockSize > 32, allocate blockSize*sizeof(T) bytes.
*/
/**
 * 第 5 版 · 用编译期已知的 blockSize 手写展开第 4 版的 s > 32 循环，后面的 shuffle 写法保持不变。
 * 512 线程依次读 tid+256、tid+128、tid+64。128 线程只需 tid+64。
 * 以 int 为例，偏移 64 个元素就是偏移 256 字节。NVCC 13.2 针对 SM 7.5 生成的 PTX 中，
 * 原本随循环变化的读地址变成了带固定偏移的 ld.shared.u32。最终指令与性能还取决于目标架构。
 */
template <class T, unsigned int blockSize> __global__ void reduce5(T *g_idata, T *g_odata, unsigned int n)
{
    // Handle to thread block group
    cg::thread_block cta   = cg::this_thread_block();
    T               *sdata = SharedMemory<T>();

    // perform first level of reduction,
    // reading from global memory, writing to shared memory
    unsigned int tid = threadIdx.x;
    unsigned int i   = blockIdx.x * (blockSize * 2) + threadIdx.x;

    T mySum = (i < n) ? g_idata[i] : 0;

    if (i + blockSize < n)
        mySum += g_idata[i + blockSize];

    sdata[tid] = mySum;
    cg::sync(cta);

    // do reduction in shared mem
    // 在 reduce5<int, 128> 中，编译器能在编译阶段判断 128 >= 512 和 128 >= 256 均为假。
    if ((blockSize >= 512) && (tid < 256)) {
        sdata[tid] = mySum = mySum + sdata[tid + 256];
    }

    // 同步在 if 外。即使条件为假也要按源码经过它。实测 128 线程版本的 PTX 在这里保留了连续的屏障。
    cg::sync(cta);

    if ((blockSize >= 256) && (tid < 128)) {
        sdata[tid] = mySum = mySum + sdata[tid + 128];
    }

    cg::sync(cta);

    // blockSize >= 128 可以在编译时判断，tid < 64 要区分本块的不同线程。
    if ((blockSize >= 128) && (tid < 64)) {
        sdata[tid] = mySum = mySum + sdata[tid + 64];
    }

    cg::sync(cta);

    // 走到这里与第 4 版汇合。可跟踪同一个线程，对照 130 → 388 → 904 → 32896 的数值。
    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

    if (cta.thread_rank() < 32) {
        // Fetch final intermediate sum from 2nd warp
        if (blockSize >= 64)
            mySum += sdata[tid + 32];
        // Reduce final warp using shuffle
        for (int offset = tile32.size() / 2; offset > 0; offset /= 2) {
            mySum += tile32.shfl_down(mySum, offset);
        }
    }

    // write result for this block to global mem
    if (cta.thread_rank() == 0)
        g_odata[blockIdx.x] = mySum;
}

/*
    This version adds multiple elements per thread sequentially.  This reduces
   the overall cost of the algorithm while keeping the work complexity O(n) and
   the step complexity O(log n). (Brent's Theorem optimization)

    Note, this kernel needs a minimum of 64*sizeof(T) bytes of shared memory.
    In other words if blockSize <= 32, allocate 64*sizeof(T) bytes.
    If blockSize > 32, allocate blockSize*sizeof(T) bytes.
*/
/**
 * 第 6 版 · 在寄存器中循环累加，读完负责的所有输入才写共享内存。尝试输入 1～256，
 * 每块 32 线程、最多 2 块。第 5 版按 64 项一块，需要 4 块。第 6 版让 2 块各做两轮装载。
 * 块 0 读下标 0～63、128～191，块 1 读 64～127、192～255。首轮块和为 12352 和 20544。
 * 若要用原程序只看这次启动的配置，可用 -kernel=6 -n=256 -threads=32 -maxblocks=2 -cpufinal。
 */
template <class T, unsigned int blockSize, bool nIsPow2> __global__ void reduce6(T *g_idata, T *g_odata, unsigned int n)
{
    // Handle to thread block group
    cg::thread_block cta   = cg::this_thread_block();
    T               *sdata = SharedMemory<T>();

    // perform first level of reduction,
    // reading from global memory, writing to shared memory
    unsigned int tid      = threadIdx.x;
    // 最初是全网格的线程总数。下面每轮读两项的分支会把它改成全网格一轮覆盖的元素数。
    unsigned int gridSize = blockSize * gridDim.x;

    T mySum = 0;

    // we reduce multiple elements per thread.  The number is determined by the
    // number of active thread blocks (via gridDim).  More blocks will result
    // in a larger gridSize and therefore fewer elements per thread
    // nIsPow2 由主机的 isPow2(size) 选择模板实例，描述这一轮输入长度。块大小由另一个模板参数给出。
    if (nIsPow2) {
        unsigned int i = blockIdx.x * blockSize * 2 + threadIdx.x;
        // 2 块 × 32 线程 × 每线程 2 项 = 128 项。块内仍按两段连续地址取数，同时保证不同块不重叠。
        gridSize       = gridSize << 1;

        // 块 0 线程 0 取下标 (0,32)、(128,160)，依次累加 1、33、129、161，得 324。
        // 块 1 线程 0 取下标 (64,96)、(192,224)，累加 65、97、193、225，得 580。
        while (i < n) {
            mySum += g_idata[i];
            // ensure we don't read out of bounds -- this is optimized away for
            // powerOf2 sized arrays
            if ((i + blockSize) < n) {
                mySum += g_idata[i + blockSize];
            }
            // 同一个线程继续处理下一批。默认长度 2^24、64 块、每块 256 线程，步长 32768。
            // 每线程循环 512 次，共处理 1024 个元素，期间不需要块同步。
            i += gridSize;
        }
    }
    else {
        // 单项跨步路径沿用初始步长。n=250、2 块各 32 线程，块 0 的线程 0 读 0、64、128、192，得 388。
        // 块 1 的线程 31 只读 63、127、191。下一项 255 越界，循环结束，线程仍会到达下面的块同步。
        unsigned int i = blockIdx.x * blockSize + threadIdx.x;
        while (i < n) {
            mySum += g_idata[i];
            i += gridSize;
        }
    }

    // each thread puts its local sum into shared memory
    // 各线程可能循环不同次数。在这里一次性交出局部和，后面的块内归约沿用第 5 版。
    sdata[tid] = mySum;
    cg::sync(cta);

    // do reduction in shared mem
    if ((blockSize >= 512) && (tid < 256)) {
        sdata[tid] = mySum = mySum + sdata[tid + 256];
    }

    cg::sync(cta);

    if ((blockSize >= 256) && (tid < 128)) {
        sdata[tid] = mySum = mySum + sdata[tid + 128];
    }

    cg::sync(cta);

    if ((blockSize >= 128) && (tid < 64)) {
        sdata[tid] = mySum = mySum + sdata[tid + 64];
    }

    cg::sync(cta);

    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

    if (cta.thread_rank() < 32) {
        // Fetch final intermediate sum from 2nd warp
        if (blockSize >= 64)
            mySum += sdata[tid + 32];
        // Reduce final warp using shuffle
        for (int offset = tile32.size() / 2; offset > 0; offset /= 2) {
            mySum += tile32.shfl_down(mySum, offset);
        }
    }

    // write result for this block to global mem
    if (cta.thread_rank() == 0)
        g_odata[blockIdx.x] = mySum;
}

/**
 * 第 7 版 · 两层归约。第 6 版，每个线程在共享内存写一份局部和。这里每个 warp 只交出一份。
 * 一个 128 线程块读取 1～256，先得到 128 个私有的 mySum，再由 4 个 warp 分别归约。
 * 共享内存只传递 [5152, 7200, 9248, 11296]。最后由 warp 0 的前 4 个线程处理这 4 项。
 * const 表示不能通过 g_idata 修改输入。__restrict__ 给编译器访问约定，这里的输入和输出分开存放，
 * 写输出不会改变仍要读取的输入。调用者要保证这个约定成立。
 */
template <typename T, unsigned int blockSize, bool nIsPow2>
__global__ void reduce7(const T *__restrict__ g_idata, T *__restrict__ g_odata, unsigned int n)
{
    T *sdata = SharedMemory<T>();

    // perform first level of reduction,
    // reading from global memory, writing to shared memory
    unsigned int tid        = threadIdx.x;
    unsigned int gridSize   = blockSize * gridDim.x;
    // 对无符号数，& 31 等价于 % 32。这里分发的块大小要么是 32 的倍数，要么是小于 32 的 2 的幂。
    // 128 线程时右移 0 位，4 个 warp 各用 0xffffffff。8 线程时右移 24 位，低 8 位为 1。
    // 每位对应当前 warp 的一个 lane。不能用这套算法给任意 48 线程块中的两个 warp 同时生成正确掩码。
    unsigned int maskLength = (blockSize & 31); // 31 = warpSize-1
    maskLength              = (maskLength > 0) ? (32 - maskLength) : maskLength;
    const unsigned int mask = (0xffffffff) >> maskLength;

    T mySum = 0;

    // we reduce multiple elements per thread.  The number is determined by the
    // number of active thread blocks (via gridDim).  More blocks will result
    // in a larger gridSize and therefore fewer elements per thread
    // 读取方式沿用第 6 版。1 个块、128 线程时，线程 t 读下标 t 和 t+128，连续整数的局部和是 130+2*t。
    if (nIsPow2) {
        unsigned int i = blockIdx.x * blockSize * 2 + threadIdx.x;
        gridSize       = gridSize << 1;

        while (i < n) {
            mySum += g_idata[i];
            // ensure we don't read out of bounds -- this is optimized away for
            // powerOf2 sized arrays
            if ((i + blockSize) < n) {
                mySum += g_idata[i + blockSize];
            }
            i += gridSize;
        }
    }
    else {
        unsigned int i = blockIdx.x * blockSize + threadIdx.x;
        while (i < n) {
            mySum += g_idata[i];
            i += gridSize;
        }
    }

    // Reduce within warp using shuffle or reduce_add if T==int & CUDA_ARCH ==
    // SM 8.0
    // 全部 warp 分别执行这一步。warp 0 的 lane 0 在 T400 上走 shuffle，依次得到
    // 130 → 292 → 616 → 1264 → 2560 → 5152。若块小于一个 warp，留意文件开头的掩码说明。
    mySum = warpReduceSum<T>(mask, mySum);

    // each thread puts its local sum into shared memory
    // 准确地说，只有各 warp 的 lane 0 写入。tid % 32 是 lane 编号，tid / 32 是块内 warp 编号。
    // 线程 0、32、64、96 各写一项到 sdata[0..3]。线程 100 是 warp 3 的 lane 4，它参与计算但不写这里。
    if ((tid % warpSize) == 0) {
        sdata[tid / warpSize] = mySum;
    }

    // 全块等待 4 次写入完成。例如接下来线程 1 读取的 sdata[1] 来自线程 32，两者属于不同的 warp。
    __syncthreads();

    // 这里数的是有效的 warp 局部和。128 线程得到 4，块小于一个 warp 时也至少有 1 项。
    const unsigned int shmem_extent  = (blockSize / warpSize) > 0 ? (blockSize / warpSize) : 1;
    // 每个 warp 分别投票。tid 是整个块内的编号，只有 warp 0 的 lane 0～3 满足 tid < 4。
    // 因此 warp 0 内每个投票者都得到 0x0f，其余 warp 都得到 0。位图不会替未参与的 lane 补 0。
    const unsigned int ballot_result = __ballot_sync(mask, tid < shmem_extent);
    if (tid < shmem_extent) {
        mySum = sdata[tid];
        // Reduce final warp using shuffle or reduce_add if T==int & CUDA_ARCH ==
        // SM 8.0
        // 数学上 4 项只需两轮。5152 + 9248 = 14400，7200 + 11296 = 18496，最后得 32896。
        // 通用版本实际从偏移 16 开始。按文件开头的说明检查它和 ballot_result 的配合，区分实测与接口保证。
        mySum = warpReduceSum<T>(ballot_result, mySum);
    }

    // write result for this block to global mem
    if (tid == 0) {
        g_odata[blockIdx.x] = mySum;
    }
}

// Performs a reduction step and updates numTotal with how many are remaining
/**
 * 第 8、9 版共用的设备函数。每个组员传入自己的 in，cg::plus<T>() 指定加法，所有组员得到组和。
 * Group 决定归约范围，既可以是一个 32 线程 tile，也可以是覆盖多个 warp 的大组。
 * 在本机 CUDA 13.2 的 T400 路径上，单 warp tile 采用 shfl_xor 配对相加。硬件和类型匹配时，
 * 库还可以选择整数归约指令。调用方负责让组内成员共同执行这个集合操作。
 */
template <typename T, typename Group> __device__ T cg_reduce_n(T in, Group &threads)
{
    return cg::reduce(threads, in, cg::plus<T>());
}

/**
 * 第 8 版 · 先在共享内存折半，剩 32 项时交给第一个 tile 做 cg::reduce。
 * 示例参数仍是 1 个块、128 线程、1～256。对照第 9 版，重点跟踪线程 100 的 330 去了哪里。
 */
template <class T> __global__ void cg_reduce(T *g_idata, T *g_odata, unsigned int n)
{
    // Shared memory for intermediate steps
    T *sdata = SharedMemory<T>();
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // Handle to tile in thread block
    cg::thread_block_tile<32> tile = cg::tiled_partition<32>(cta);

    // 对于这个一维网格，ctaSize 即 blockDim.x，threadRank 即 threadIdx.x。tile 的组内编号每 32 个线程重新从 0 开始。
    unsigned int ctaSize     = cta.size();
    unsigned int numCtas     = gridDim.x;
    unsigned int threadRank  = cta.thread_rank();
    unsigned int threadIndex = (blockIdx.x * ctaSize) + threadRank;

    T threadVal = 0;
    {
        unsigned int i           = threadIndex;
        // 这里一直按全网格线程数单项跨步。步长 128 时，线程 100 读下标 100 和 228，写 sdata[100]=330。
        unsigned int indexStride = (numCtas * ctaSize);
        while (i < n) {
            threadVal += g_idata[i];
            i += indexStride;
        }
        sdata[threadRank] = threadVal;
    }

    // Wait for all tiles to finish and reduce within CTA
    {
        // tile.meta_group_size() 是本块有多少个 tile。ctaSteps 初值为 4，后面虽右移却不参与计算或控制。
        // 真正的步长是 ctaIndex。128 → 64 → 32，两轮都执行，因为这里包含等号。
        unsigned int ctaSteps = tile.meta_group_size();
        unsigned int ctaIndex = ctaSize >> 1;
        while (ctaIndex >= 32) {
            // 屏障放在每轮读之前。第一轮等输入写完，第二轮等上一轮写回。线程 36 会读取线程 100 的值。
            cta.sync();
            if (threadRank < ctaIndex) {
                // 步长 64 时，线程 36 得到 202 + 330 = 532。步长 32 时，线程 4 得到 404 + 532 = 936。
                // 同时线程 0 先得到 130 + 258 = 388，再与线程 32 的 516 合成 904。
                threadVal += sdata[threadRank + ctaIndex];
                sdata[threadRank] = threadVal;
            }
            ctaSteps >>= 1;
            ctaIndex >>= 1;
        }
    }

    // Shuffle redux instead of smem redux
    {
        cta.sync();
        // 第 0 个 tile 包含线程 0～31。整组一起求出 904 + 912 + ... + 1152 = 32896，最后只有线程 0 写显存。
        if (tile.meta_group_rank() == 0) {
            threadVal = cg_reduce_n(threadVal, tile);
        }
    }

    if (threadRank == 0)
        g_odata[blockIdx.x] = threadVal;
}

/**
 * 第 9 版 · 主机把本块分为两个等大的组。以 <int, 128, 64> 为例，一个组覆盖两个硬件 warp。
 * warp 仍有 32 个 lane。线程 100 的硬件 lane 编号是 4，64 线程组内编号是 36，所属组编号为 1。
 */
template <class T, size_t BlockSize, size_t MultiWarpGroupSize>
__global__ void multi_warp_cg_reduce(T *g_idata, T *g_odata, unsigned int n)
{
    // Shared memory for intermediate steps
    // sdata 是动态共享内存，两个 int 共 8 字节，用于保存两个组和。
    // scratch 是另行声明的静态共享内存，供库在组内跨 warp 通信、同步。两者都随块结束回收。
    T         *sdata = SharedMemory<T>();
    __shared__ cg::block_tile_memory<BlockSize> scratch;

    // Handle to thread block group
    // T400 的计算能力是 7.5。划分超过 32 个线程的 tile 时，将这块协作所需的临时空间交给库。
    auto cta = cg::this_thread_block(scratch);
    // Handle to multiWarpTile in thread block
    auto multiWarpTile = cg::tiled_partition<MultiWarpGroupSize>(cta);

    unsigned int gridSize  = BlockSize * gridDim.x;
    T            threadVal = 0;

    // we reduce multiple elements per thread.  The number is determined by the
    // number of active thread blocks (via gridDim).  More blocks will result
    // in a larger gridSize and therefore fewer elements per thread
    // 按运算符优先级等价于 !(n & (n - 1))。与第 6 版相同的两条读取路径，这次在设备端判断输入长度。
    int nIsPow2 = !(n & n - 1);
    if (nIsPow2) {
        unsigned int i = blockIdx.x * BlockSize * 2 + threadIdx.x;
        gridSize       = gridSize << 1;

        while (i < n) {
            threadVal += g_idata[i];
            // ensure we don't read out of bounds -- this is optimized away for
            // powerOf2 sized arrays
            if ((i + BlockSize) < n) {
                threadVal += g_idata[i + blockDim.x];
            }
            i += gridSize;
        }
    }
    else {
        unsigned int i = blockIdx.x * BlockSize + threadIdx.x;
        while (i < n) {
            threadVal += g_idata[i];
            i += gridSize;
        }
    }

    // 全组共同归约。第 0 组合并 5152 和 7200，得到 12352。第 1 组合并 9248 和 11296，得到 20544。
    // 线程 100 在调用前提供 330，返回后与线程 64 同样持有 20544。
    threadVal = cg_reduce_n(threadVal, multiWarpTile);

    // thread_rank() 在每组内从 0 开始。线程 0 和 64 分别写 sdata[0] 和 sdata[1]。
    if (multiWarpTile.thread_rank() == 0) {
        sdata[multiWarpTile.meta_group_rank()] = threadVal;
    }
    // 等待两组的代表都写完。若只同步第 0 组，线程 0 就无法保证看到线程 64 写入的组和。
    cg::sync(cta);

    // 这里判断整个块内的线程号。只剩线程 0 串行读取两项，写出 12352 + 20544 = 32896。
    if (threadIdx.x == 0) {
        threadVal = 0;
        for (int i = 0; i < multiWarpTile.meta_group_size(); i++) {
            threadVal += sdata[i];
        }
        g_odata[blockIdx.x] = threadVal;
    }
}

extern "C" bool isPow2(unsigned int x);

////////////////////////////////////////////////////////////////////////////////
// Wrapper function for kernel launch
////////////////////////////////////////////////////////////////////////////////
/**
 * 主机分发入口。reduction.cpp 先选 T、输入规模和版本，本函数把它们转换为一次具体的核函数启动。
 * dimGrid.x 是本轮块数，dimBlock.x 是每块线程数，smemSize 是每块额外动态共享内存的字节数。
 * 同一个 switch 只会走一个版本。下面的大量 case 让编译器为不同常量生成代码，运行时用 threads 选。
 */
template <class T> void reduce(int size, int threads, int blocks, int whichKernel, T *d_idata, T *d_odata)
{
    dim3 dimBlock(threads, 1, 1);
    dim3 dimGrid(blocks, 1, 1);

    // when there is only one warp per block, we need to allocate two warps
    // worth of shared memory so that we don't index shared memory out of bounds
    // 看实际表达式。默认预留 threads 个 T，threads <= 32 时预留 2 * threads 个 T。
    // 例如 8 线程的 reduce0<int> 启动时申请 64 字节，核函数实际访问前 8 个 int。第 7、9 版会改写这个值。
    int smemSize = (threads <= 32) ? 2 * threads * sizeof(T) : threads * sizeof(T);

    // as kernel 9 - multi_warp_cg_reduce cannot work for more than 64 threads
    // we choose to set kernel 7 for this purpose.
    // 上方英文注释把方向写反了。第 9 版要分成两组，每组至少 32 线程，少于 64 才回退到第 7 版。
    // 例如默认规模指定 -kernel=9，首轮 64 块各 256 线程，下一轮只需一块 32 线程，就会触发这里。
    if (threads < 64 && whichKernel == 9) {
        whichKernel = 7;
    }

    // choose which of the optimized versions of reduction to launch
    switch (whichKernel) {
    case 0:
        reduce0<T><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
        break;

    case 1:
        reduce1<T><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
        break;

    case 2:
        reduce2<T><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
        break;

    case 3:
        reduce3<T><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
        break;

    // 这里的 128 等常量作为模板实参传给内核，必须与实际启动的 dimBlock.x 匹配。4～6 版的分发表到 512。
    case 4:
        switch (threads) {
        case 512:
            reduce4<T, 512><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 256:
            reduce4<T, 256><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 128:
            reduce4<T, 128><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 64:
            reduce4<T, 64><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 32:
            reduce4<T, 32><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 16:
            reduce4<T, 16><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 8:
            reduce4<T, 8><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 4:
            reduce4<T, 4><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 2:
            reduce4<T, 2><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 1:
            reduce4<T, 1><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;
        }

        break;

    // 例如 threads=128 时选择 reduce5<T,128>。直接写 reduce5<T,threads> 不行，运行时变量不能充当这里的模板常量。
    case 5:
        switch (threads) {
        case 512:
            reduce5<T, 512><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 256:
            reduce5<T, 256><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 128:
            reduce5<T, 128><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 64:
            reduce5<T, 64><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 32:
            reduce5<T, 32><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 16:
            reduce5<T, 16><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 8:
            reduce5<T, 8><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 4:
            reduce5<T, 4><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 2:
            reduce5<T, 2><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 1:
            reduce5<T, 1><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;
        }

        break;

    // 根据本轮 size 选择 nIsPow2，下面两个 switch 分别实例化成对读取和单项跨步读取路径。
    case 6:
        if (isPow2(size)) {
            switch (threads) {
            case 512:
                reduce6<T, 512, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 256:
                reduce6<T, 256, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 128:
                reduce6<T, 128, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 64:
                reduce6<T, 64, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 32:
                reduce6<T, 32, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 16:
                reduce6<T, 16, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 8:
                reduce6<T, 8, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 4:
                reduce6<T, 4, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 2:
                reduce6<T, 2, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 1:
                reduce6<T, 1, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;
            }
        }
        else {
            switch (threads) {
            case 512:
                reduce6<T, 512, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 256:
                reduce6<T, 256, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 128:
                reduce6<T, 128, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 64:
                reduce6<T, 64, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 32:
                reduce6<T, 32, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 16:
                reduce6<T, 16, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 8:
                reduce6<T, 8, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 4:
                reduce6<T, 4, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 2:
                reduce6<T, 2, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 1:
                reduce6<T, 1, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;
            }
        }

        break;

    case 7:
        // For reduce7 kernel we require only blockSize/warpSize
        // number of elements in shared memory
        // 第 7 版只传递每个 warp 的局部和。128 线程实际写 4 项，公式预留 5 个 int 即 20 字节。
        // 加一也保证 1～16 线程时至少有一项。与第 6 版同样 128 线程申请 512 字节形成对照。
        smemSize = ((threads / 32) + 1) * sizeof(T);
        if (isPow2(size)) {
            switch (threads) {
            case 1024:
                reduce7<T, 1024, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;
            case 512:
                reduce7<T, 512, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 256:
                reduce7<T, 256, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 128:
                reduce7<T, 128, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 64:
                reduce7<T, 64, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 32:
                reduce7<T, 32, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 16:
                reduce7<T, 16, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 8:
                reduce7<T, 8, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 4:
                reduce7<T, 4, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 2:
                reduce7<T, 2, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 1:
                reduce7<T, 1, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;
            }
        }
        else {
            switch (threads) {
            case 1024:
                // 此处位于 isPow2(size) 为假的分支，原版却传了 true。1024 线程、2049 个 1 分到两块时，
                // 原版成对读取会写 [2048,1]，按其他规格的单项跨步应写 [1025,1024]。总和相同，任务分配不同。
                // PR #479 在独立修复分支将这个参数改为 false。
                reduce7<T, 1024, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;
            case 512:
                reduce7<T, 512, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 256:
                reduce7<T, 256, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 128:
                reduce7<T, 128, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 64:
                reduce7<T, 64, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 32:
                reduce7<T, 32, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 16:
                reduce7<T, 16, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 8:
                reduce7<T, 8, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 4:
                reduce7<T, 4, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 2:
                reduce7<T, 2, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;

            case 1:
                reduce7<T, 1, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
                break;
            }
        }

        break;
    case 8:
        // 第 8 版把每个线程的值都存入共享内存，最后由一个 32 线程 tile 归约。
        cg_reduce<T><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
        break;
    case 9:
        // 第 9 版的组数固定为 2，组宽随块大小变化。例如 128 / 2 = 64。以下动态内存只放两个组和。
        constexpr int numOfMultiWarpGroups = 2;
        smemSize                           = numOfMultiWarpGroups * sizeof(T);
        switch (threads) {
        case 1024:
            multi_warp_cg_reduce<T, 1024, 1024 / numOfMultiWarpGroups>
                <<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 512:
            multi_warp_cg_reduce<T, 512, 512 / numOfMultiWarpGroups>
                <<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 256:
            multi_warp_cg_reduce<T, 256, 256 / numOfMultiWarpGroups>
                <<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 128:
            multi_warp_cg_reduce<T, 128, 128 / numOfMultiWarpGroups>
                <<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 64:
            multi_warp_cg_reduce<T, 64, 64 / numOfMultiWarpGroups>
                <<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        default:
            printf("thread block size of < 64 is not supported for this kernel\n");
            break;
        }
        break;
    }
}

// Instantiate the reduction function for 3 types
// 主机调用处只能看到 reduction.h 中的模板声明。这里显式实例化三种类型，供链接器解析。
template void reduce<int>(int size, int threads, int blocks, int whichKernel, int *d_idata, int *d_odata);

template void reduce<float>(int size, int threads, int blocks, int whichKernel, float *d_idata, float *d_odata);

template void reduce<double>(int size, int threads, int blocks, int whichKernel, double *d_idata, double *d_odata);

#endif // #ifndef _REDUCE_KERNEL_H_

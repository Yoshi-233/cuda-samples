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
#include <cuda_runtime_api.h>

namespace cg = cooperative_groups;

/*
 * 先从下方 __global__ 的 reduceSinglePass 读起。它是普通启动的核函数，用一个计数器选出收尾块。
 * 第一阶段全体块各算一个局部和，第二阶段只有最后取号的块再调用一次 reduceBlock。
 * 对照 reductionMultiBlockCG，那里所有块都要在网格屏障处会合，最后由全局线程 0 串行相加。
 *
 * 下面的对照实验用 2 个块，每块 64 个线程，输入 g_idata[i] = i + 1，共 256 项。
 * 数组下标、块号、线程号、票号都从 0 开始。原例的 main 使用随机输入。
 * 打开同目录的 threadFenceReduction.html 可切换取号顺序，查看块 1 的 T37 和收尾块的 T1。
 */

/*
    Parallel sum reduction using shared memory
    - takes log(n) steps for n input elements
    - uses n/2 threads
    - only works for power-of-2 arrays

    This version adds multiple elements per thread sequentially.  This reduces
   the overall cost of the algorithm while keeping the work complexity O(n) and
   the step complexity O(log n). (Brent's Theorem optimization)

    See the CUDA SDK "reduction" sample for more information.
*/

/*
 * reduceBlock 只做块内求和。调用者让每个线程交出一个 mySum，最终完整的块和放在 sdata[0]。
 * volatile 修饰的是这个共享内存指针指向的 float。跨块传递局部和的 g_odata 是另一个数组。
 * volatile 本身不提供原子性或线程同步，轮与轮之间的交接靠下面的组同步。
 */
template <unsigned int blockSize>
__device__ void reduceBlock(volatile float *sdata, float mySum, const unsigned int tid, cg::thread_block cta)
{
    // 对照实验分为 T0～T31、T32～T63 两个组。每个线程写自己的位置，等同组写完再去读邻居。
    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);
    sdata[tid]                       = mySum;
    cg::sync(tile32);

    const int VEC = 32;
    // 对非负下标，取低 5 位相当于对 32 取余。T37 的 tid = 37，组内编号 vid = 5。
    const int vid = tid & (VEC - 1);

    float beta = mySum;
    float temp;

    /*
     * 分组内做 16、8、4、2、1 五轮加法。用 vid 决定是否参与，用 tid 定位本块的共享数组。
     * 块 1 的 T37 先交出 396。步长 16 时读 T53 的 428，写回 824。
     * 步长 8 时读 T45 上一轮算出的 856，写回 1680。步长 4 时 5 < 4 不成立，
     * T37 停止相加，T33 通过 33 + 4 读走这份 1680。T37 仍需参加余下的每次同步。
     */
    for (int i = VEC / 2; i > 0; i >>= 1) {
        if (vid < i) {
            temp = sdata[tid + i];
            beta += temp;
            sdata[tid] = beta;
        }
        // 下一轮的读者要等本轮写者完成。同步放在 if 外面，全组都要执行。
        cg::sync(tile32);
    }
    // 接下来 T0 会跨组读取位置 32，所以要从组内同步切换到整个线程块同步。
    cg::sync(cta);

    if (cta.thread_rank() == 0) {
        beta = 0;
        // 这棵归约树只在每组首项留下完整组和。64 线程时只取下标 0、32。
        // 块 0 得 3104 + 5152 = 8256，块 1 得 11296 + 13344 = 24640。
        for (int i = 0; i < blockDim.x; i += VEC) {
            beta += sdata[i];
        }
        sdata[0] = beta;
    }
    // 全块等 T0 合并完组和再返回。此处不会等别的块到达。
    cg::sync(cta);
}

template <unsigned int blockSize, bool nIsPow2>
__device__ void reduceBlocks(const float *g_idata, float *g_odata, unsigned int n, cg::thread_block cta)
{
    extern __shared__ float sdata[];

    // perform first level of reduction,
    // reading from global memory, writing to shared memory
    // 每块每轮负责 2 × blockSize 项。前半段每人取一项，再跨过 blockSize 取后半段对应项。
    // gridSize 的单位是输入元素，本轮所有块合计覆盖这么多项。它的值是全网格线程数的两倍。
    unsigned int tid      = threadIdx.x;
    unsigned int i        = blockIdx.x * (blockSize * 2) + threadIdx.x;
    unsigned int gridSize = blockSize * 2 * gridDim.x;
    float        mySum    = 0;

    // we reduce multiple elements per thread.  The number is determined by the
    // number of active thread blocks (via gridDim).  More blocks will result
    // in a larger gridSize and therefore fewer elements per thread
    /*
     * 块 1 的 T37 从 1 × (64 × 2) + 37 = 165 起步。两次读下标 165、229，值为 166、230。
     * mySum = 396，i 再加 256 得 421，退出。块 0 的 T37 读下标 37、101，得到 38 + 102 = 140。
     * 上节的跨步循环让同一个线程读相隔整个网格线程数的两项，本例两项相隔一个块的线程数。
     * 默认配置下 gridSize = 128 × 2 × 64 = 16384，每个线程执行 64 轮，累加 128 项。
     */
    while (i < n) {
        mySum += g_idata[i];

        // ensure we don't read out of bounds -- this is optimized away for powerOf2
        // sized arrays
        // 模板实参为 true 会跳过第二项的边界判断，要求每个有效起点都能配到第二项。
        // 例如 n = 256、blockSize = 64 满足这个条件。仅凭 n 是 2 的幂不能覆盖 n = 1 的特例。
        if (nIsPow2 || i + blockSize < n)
            mySum += g_idata[i + blockSize];

        i += gridSize;
    }

    // do reduction in shared mem
    reduceBlock<blockSize>(sdata, mySum, tid, cta);

    // write result for this block to global mem
    // 同名 sdata 在每个块都有独立的一份。由各块 T0 写入全局数组的不同位置，供后续阶段读取。
    // 对照实验中块 0 处理 1～128，块 1 处理 129～256。两项都写完后为 [8256, 24640]。
    if (tid == 0)
        g_odata[blockIdx.x] = sdata[0];
}

template <unsigned int blockSize, bool nIsPow2>
__global__ void reduceMultiPass(const float *g_idata, float *g_odata, unsigned int n)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // 多次启动路径到此只生成每块的局部和，交给同一流中的下一次启动或 CPU 合并。
    reduceBlocks<blockSize, nIsPow2>(g_idata, g_odata, n, cta);
}

// Global variable used by reduceSinglePass to count how many blocks have
// finished
// 设备端全局变量，同一上下文中本模块的各块共用。核函数结束后值仍可保留。
// 这里假设不同轮次不会重叠。若多个流并发做互不相关的归约，应给每次操作独立的计数器。
__device__ unsigned int retirementCount = 0;

cudaError_t setRetirementCount(int retCnt)
{
    // CPU 端调用。把 retCnt 的 4 字节拷到设备符号起点，偏移 0。返回值交给主程序检查。
    // 该符号已有存储空间，主机无需 cudaMalloc 或 cudaFree。
    return cudaMemcpyToSymbol(retirementCount, &retCnt, sizeof(unsigned int), 0, cudaMemcpyHostToDevice);
}

// This reduction kernel reduces an arbitrary size array in a single kernel
// invocation It does so by keeping track of how many blocks have finished.
// After each thread block completes the reduction of its own block of data, it
// "takes a ticket" by atomically incrementing a global counter.  If the ticket
// value is equal to the number of thread blocks, then the block holding the
// ticket knows that it is the last block to finish.  This last block is
// responsible for summing the results of all the other blocks.
//
// In order for this to work, we must be sure that before a block takes a
// ticket, all of its memory transactions have completed.  This is what
// __threadfence() does -- it blocks until the results of all outstanding memory
// transactions within the calling thread are visible to all other threads.
//
// For more details on the reduction algorithm (notably the multi-pass
// approach), see the "reduction" sample in the CUDA SDK.
/*
 * 先看实际返回值。atomicInc 返回加一之前的旧值，从 0 开始发票。
 * 第 N 个登记的块拿到 N - 1，此时计数器的值才是 N。这里的“最后”指原子操作的顺序。
 * 已取号的块可以先结束，无须占着 SM 等还没调度的块。整个网格没有集合点。
 */
template <unsigned int blockSize, bool nIsPow2>
__global__ void reduceSinglePass(const float *g_idata, float *g_odata, unsigned int n)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    //
    // PHASE 1: Process all inputs assigned to this block
    //

    // 跟住块 1 的 T0。它在 reduceBlocks 末尾写 g_odata[1] = 24640，返回这里后还要负责取号。
    reduceBlocks<blockSize, nIsPow2>(g_idata, g_odata, n, cta);

    //
    // PHASE 2: Last block finished will process all partial sums
    //

    // 若只有一块，第一阶段已经把总和写到 g_odata[0]，直接结束即可。
    if (gridDim.x > 1) {
        const unsigned int      tid = threadIdx.x;
        // 每块各有一个 amLast，只有本块 T0 写，本块全体线程读。它与所有块共用的计数器作用域不同。
        __shared__ bool         amLast;
        // smem 和 reduceBlocks 中的 sdata 都从本块的动态共享内存起点开始。
        // 前一轮的块和已写入全局内存，收尾时可以复用这 64 × 4 = 256 字节，无须再分配一份。
        extern float __shared__ smem[];

        // wait until all outstanding memory instructions in this thread are
        // finished
        /*
         * 这里每个线程都执行栅栏。沿块 1 的 T0 看，关键的两次操作落在不同地址上。
         *   先写 g_odata[1] = 24640  →  __threadfence()  →  再更新 retirementCount。
         * 如果完成标记先被观察到，收尾块就有可能把旧的 g_odata[1] 读走。
         * 这个栅栏对调用线程的访存施加设备范围的顺序约束。块 1 的 T0 可以先走，不用等块 0。
         *
         * 类比 Arm，关注访存次序时可以联想 DMB。DSB 另有指定范围内的操作完成要求。
         * T400 每个 SM 有自己的 L1，多个 SM 共用片上 L2，显存 GDDR 又是另一层。
         * 两个地址都在全局内存空间。源码无法指定它们各自停在哪一级，也不能推出栅栏会把
         * 所有缓存刷回 GDDR。sm_75 上本例的 PTX membar.gl 对应 SASS 中的 MEMBAR.SC.GPU。
         *
         * 写端的顺序和读端取得新值要分开检查。传统 atomicInc 对计数器做 relaxed 原子操作，
         * 仅靠前置栅栏和取号，不能推出读端具备 acquire 语义。这里 g_odata 是普通全局指针。
         * 笔记的对照实验让每块 T0 改用设备级 fetch_add(1, cuda::memory_order_acq_rel)，
         * 借同一计数器接续各块的发布与接收，再用下方块同步把结果交给收尾块的其他线程。
         */
        __threadfence();

        // Thread 0 takes a ticket
        if (tid == 0) {
            // 对同一个计数器做原子读改写。旧值 >= 第二个参数时写 0，否则写 旧值 + 1。
            // 上限传 2 时，第一次返回 0 并写 1，第二次返回 1 并写 2。这两次都没有自动回绕。
            unsigned int ticket = atomicInc(&retirementCount, gridDim.x);
            // If the ticket ID is equal to the number of blocks, we are the last
            // block!
            // 块 1 先取号，块 0 就拿到 1 并收尾。把次序调换，收尾的就变成块 1。
            amLast = (ticket == gridDim.x - 1);
        }

        // T1～T63 必须等本块 T0 写好 amLast。之后全块选同一条分支，才能一起参加下一次 reduceBlock。
        // 例如块 1 的 amLast 为 false，它的 64 个线程到这里完成交接后就能退出。
        cg::sync(cta);

        // The last block sums the results of all other blocks
        if (amLast) {
            // 收尾块全体线程重新分工。输入长度变为块数，每个局部和只算一次，包含本块自己的那份。
            // 假设块 0 最后取号，块 0 的 T1 现在读的是块 1 的 T0 留下的 g_odata[1]。
            int   i     = tid;
            float mySum = 0;

            // 两块时 T0 读 8256，T1 读 24640，T2～T63 不进循环，保留初值 0。
            // 若有 130 个块且每块 64 个线程，收尾块的 T1 依次读下标 1、65、129。
            while (i < gridDim.x) {
                mySum += g_odata[i];
                i += blockSize;
            }

            // 两个组分别算出 32896 和 0。两组的 64 个线程都要参加同步，包括没有读到数据的线程。
            reduceBlock<blockSize>(smem, mySum, tid, cta);

            if (tid == 0) {
                // 所有局部和都已读完，现在才能覆盖第 0 项。最终数组为 [32896, 24640]。
                // 即便是块 1 收尾，也写下标 0。CPU 按约定只取这个位置。
                g_odata[0] = smem[0];

                // reset retirement count so that next run succeeds
                // 此时计数为 2，由收尾块的 T0 主动清零。下一次串行启动可重新从票号 0 开始。
                retirementCount = 0;
            }
        }
    }
}

// 仅对正数使用。x & (x - 1) 清除最低的一个置位，2 的幂的二进制中只有一个 1。这里传 0 也会返回 true。
bool isPow2(unsigned int x) { return ((x & (x - 1)) == 0); }

////////////////////////////////////////////////////////////////////////////////
// Wrapper function for kernel launch
////////////////////////////////////////////////////////////////////////////////
/*
 * 从主机调用一次 reduce，只完成一轮。blocks 决定输出多少个局部和，何时继续由 benchmarkReduce 决定。
 * threads 决定实际启动的块大小，也得和核函数模板的 blockSize 相同。size 决定第二次读取是否要判界。
 * 两个封装的 switch 都只列了 1、2、4、…、512。原版若实际传入 1024 或 96，不会匹配任何启动语句。
 * 还要留意小块。上面的 tiled_partition<32> 要求父组能整分为 32 线程组，少于 32 线程时不满足，
 * 多预留一点共享内存也不能补齐组员。独立修复和测试记录见 notes/knowledge.md。
 */
extern "C" void reduce(int size, int threads, int blocks, float *d_idata, float *d_odata)
{
    dim3 dimBlock(threads, 1, 1);
    dim3 dimGrid(blocks, 1, 1);
    // 第三个启动参数的单位为字节，每块各有一份。多次启动版本对不超过 32 线程的块预留双倍空间。
    int  smemSize = (threads <= 32) ? 2 * threads * sizeof(float) : threads * sizeof(float);

    // choose which of the optimized versions of reduction to launch
    if (isPow2(size)) {
        switch (threads) {
        case 512:
            reduceMultiPass<512, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 256:
            reduceMultiPass<256, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 128:
            reduceMultiPass<128, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 64:
            reduceMultiPass<64, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 32:
            reduceMultiPass<32, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 16:
            reduceMultiPass<16, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 8:
            reduceMultiPass<8, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 4:
            reduceMultiPass<4, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 2:
            reduceMultiPass<2, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 1:
            reduceMultiPass<1, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;
        }
    }
    else {
        switch (threads) {
        case 512:
            reduceMultiPass<512, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 256:
            reduceMultiPass<256, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 128:
            reduceMultiPass<128, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 64:
            reduceMultiPass<64, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 32:
            reduceMultiPass<32, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 16:
            reduceMultiPass<16, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 8:
            reduceMultiPass<8, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 4:
            reduceMultiPass<4, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 2:
            reduceMultiPass<2, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 1:
            reduceMultiPass<1, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;
        }
    }
}

// 这个同名函数跑在 CPU 上，接收 5 个参数。带尖括号的核函数跑在 GPU 上，只接收两个指针和长度。
// CPU 负责选择模板特化和启动配置。核函数异步提交到默认流，返回此处时 GPU 可能还在计算。
extern "C" void reduceSinglePass(int size, int threads, int blocks, float *d_idata, float *d_odata)
{
    dim3 dimBlock(threads, 1, 1);
    dim3 dimGrid(blocks, 1, 1);
    int  smemSize = threads * sizeof(float);

    // choose which of the optimized versions of reduction to launch
    if (isPow2(size)) {
        switch (threads) {
        case 512:
            reduceSinglePass<512, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 256:
            reduceSinglePass<256, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 128:
            reduceSinglePass<128, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 64:
            // 算例走这里。256 是 2 的幂，启动 <<<2, 64, 256>>>，最后取号的块在这一次启动内完成收尾。
            reduceSinglePass<64, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 32:
            reduceSinglePass<32, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 16:
            reduceSinglePass<16, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 8:
            reduceSinglePass<8, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 4:
            reduceSinglePass<4, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 2:
            reduceSinglePass<2, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 1:
            reduceSinglePass<1, true><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;
        }
    }
    else {
        switch (threads) {
        case 512:
            reduceSinglePass<512, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 256:
            reduceSinglePass<256, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 128:
            reduceSinglePass<128, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 64:
            // 改成 n = 250、maxThreads = 64 时只启动一块。T58 第二轮读下标 186 时仍有效，
            // 第二项下标 250 已越界，由 false 版本跳过。
            reduceSinglePass<64, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 32:
            reduceSinglePass<32, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 16:
            reduceSinglePass<16, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 8:
            reduceSinglePass<8, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 4:
            reduceSinglePass<4, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 2:
            reduceSinglePass<2, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;

        case 1:
            reduceSinglePass<1, false><<<dimGrid, dimBlock, smemSize>>>(d_idata, d_odata, size);
            break;
        }
    }
}

#endif // #ifndef _REDUCE_KERNEL_H_

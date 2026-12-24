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

/**
 * Matrix multiplication: C = A * B.
 *
 * This sample demonstrates implements matrix multiplication which makes use of
 * shared memory to ensure data reuse, the matrix multiplication is done using
 * tiling approach.
 * With compute capability 8.0 or higher the CUDA kernels involved uses
 * asynchronously copy data from global to shared memory; a.k.a., async-copy.
 * This sample has been written for clarity of exposition to illustrate various
 * CUDA programming principles, not with the goal of providing the most
 * performant generic kernel for matrix multiplication.
 */

// 读这八个版本时，先选一个输出 C[18][19]，每次只换一种搬运方法。下标从 0 开始。
// 可以在编辑器里搜索下列函数名，对照同目录 globalToShmemAsyncCopy.html 的三幅图。
//   第一讲　MatrixMulNaive (6) → MatrixMulAsyncCopySingleStage (5)。搬完自己的一格后，为什么还要等全块？
//   第二讲　MatrixMulAsyncCopyMultiStage (4)。四对共享数组能容纳几段，什么时候可以覆盖第 0 段？
//   第三讲　先看 7、1、0、2 号怎样一次搬四个 float，再看 3 号怎样单独分出一个 warp 搬数据。
// 主机调用顺序为 main → MatrixMultiply → 由 -kernel 选中的一个核函数。每次运行只选择一种实现。
// 矩阵都按行主序存储。线程写成 (x, y)，矩阵写成 [行][列]。wA、wB 和数组下标的单位都是 float 元素。
// System includes
#include <assert.h>
#include <stdio.h>

// CUDA runtime
#include <cuda/pipeline>
#include <cuda_runtime.h>

// __CUDA_ARCH__ 由编译设备代码时的目标决定。2 号使用的块级屏障及其函数体在这里要求目标至少为 7.0。
#if __CUDA_ARCH__ >= 700
#include <cuda/barrier>
#endif
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

// Helper functions and utilities to work with CUDA
#include <helper_cuda.h>
#include <helper_functions.h>

// 编号与下面的 kernelNames、两处 switch 一一对应。省略 -kernel 选 0 号，第一次读建议手动选 6 号。
// 比较时分开看三个问题。谁搬数据？一次搬几个 float？谁负责确认数据已就绪、旧数据已读完？
enum kernels {
    AsyncCopyMultiStageLargeChunk  = 0,
    AsyncCopyLargeChunk            = 1,
    AsyncCopyLargeChunkAWBarrier   = 2,
    AsyncCopyMultiStageSharedState = 3,
    AsyncCopyMultiStage            = 4,
    AsyncCopySingleStage           = 5,
    Naive                          = 6,
    NaiveLargeChunk                = 7
};

const char *kernelNames[] = {"AsyncCopyMultiStageLargeChunk",
                             "AsyncCopyLargeChunk",
                             "AsyncCopyLargeChunkAWBarrier",
                             "AsyncCopyMultiStageSharedState",
                             "AsyncCopyMultiStage",
                             "AsyncCopySingleStage",
                             "Naive",
                             "NaiveLargeChunk"};

// 普通块有 16 × 16 = 256 个线程。3 号额外使用 32 个生产者，每个块仍只写 16 × 16 个结果。
constexpr int blockSize = 16;

// 【第三讲 · 宽拷贝 3】0 号是默认入口。先读 1 号的四元素拷贝，再读 4 号的四槽预取，最后回来看组合。
// 每行由 4 个线程搬，每个线程从每张表搬 4 个数，共享内存有 4 对表。这三个 4 分别描述分工、拷贝宽度、缓存的段数。
// Multi Stage memcpy_async pipeline with large chunk copy
template <int BLOCK_SIZE>
__global__ void MatrixMulAsyncCopyMultiStageLargeChunk(float *__restrict__ C,
                                                       const float *__restrict__ A,
                                                       const float *__restrict__ B,
                                                       int wA,
                                                       int wB)
{
    // Requires BLOCK_SIZE % 4 == 0

    // Multi-stage pipeline version
    constexpr size_t maxPipelineStages = 4;

    // Declaration of the shared memory array As used to
    // store the sub-matrix of A for each stage
    // 每个块有四对 16 × 16 的表。alignas 让每对表的首地址满足 float4 对齐。每一槽的 A、B 要配同一段。
    __shared__ alignas(alignof(float4)) float As[maxPipelineStages][BLOCK_SIZE][BLOCK_SIZE];

    // Declaration of the shared memory array Bs used to
    // store the sub-matrix of B for each stage
    __shared__ alignas(alignof(float4)) float Bs[maxPipelineStages][BLOCK_SIZE][BLOCK_SIZE];

    float Csub = 0.0;

    // Index of the first sub-matrix of A processed by the block
    const int aBegin = wA * (BLOCK_SIZE)*blockIdx.y;

    // Index of the last sub-matrix of A processed by the block
    const int aEnd = aBegin + wA - 1;

    // Step size used to iterate through the sub-matrices of A
    int aStep = BLOCK_SIZE;

    // Index of the first sub-matrix of B processed by the block
    const int bBegin = BLOCK_SIZE * blockIdx.x;

    // Step size used to iterate through the sub-matrices of B
    int bStep = BLOCK_SIZE * wB;

    // (3, 2) 的 t4x = 12，一次负责第 2 行的 12～15 列。x ≥ 4 的线程跳过下面的实际拷贝，仍要算自己的输出。
    const int  t4x    = threadIdx.x * 4;
    const auto shape4 = cuda::aligned_size_t<alignof(float4)>(sizeof(float4));

    cuda::pipeline<cuda::thread_scope_thread> pipe = cuda::make_pipeline();

    // Loop over all the sub-matrices of A and B
    // required to compute the block sub-matrix
    // i 表示当前要算的段，iStage 表示下一次预取的候选段。两组变量在外层循环开始时只初始化一次。
    for (int a = aBegin, b = bBegin, i = 0, aStage = aBegin, bStage = bBegin, iStage = 0; a <= aEnd;
         a += aStep, b += bStep, ++i) {
        // Load the matrices from device memory to shared memory; each thread loads
        // one element of each matrix
        // 和 4 号一样，首轮 <= 允许候选段 0～4。如果有 5 段，段 4 会再次写槽 0，此时段 0 还没开始算。
        for (; aStage <= a + aStep * maxPipelineStages; aStage += aStep, bStage += bStep, ++iStage) {
            // 这里 acquire、commit 位于 if 外。即使当前线程不搬或候选段已越界，它也会走到提交位置。
            pipe.producer_acquire();
            if (aStage <= aEnd && t4x < BLOCK_SIZE) {
                // Rotating buffer
                const int j = iStage % maxPipelineStages;
                cuda::memcpy_async(&As[j][threadIdx.y][t4x], &A[aStage + wA * threadIdx.y + t4x], shape4, pipe);
                // 再单独检查 B 的起点。应使用 bStage + wB × threadIdx.y + t4x。此处沿用 A 的地址公式，和 1 号同类。
                // 两种问题可分开验证。用随列变化的 B 检查寻址，用逐段递增的 A 和全 1 的 B 检查槽复用。
                cuda::memcpy_async(&Bs[j][threadIdx.y][t4x], &B[aStage + wA * threadIdx.y + t4x], shape4, pipe);
            }
            pipe.producer_commit();
        }

        // 先等自己的阶段，再让全块会合。该等待不能修正源地址，也无法找回已经被下一段覆盖的数。
        pipe.consumer_wait();
        // Synchronize to make sure the matrices are loaded
        __syncthreads();

        // Rotating buffer
        // 写入用 iStage % 4，计算用 i % 4。轮转只确定放在哪一格，何时能覆盖还要看读者是否全部用完。
        const int j = i % maxPipelineStages;

// Multiply the two matrices together;
// each thread computes one element
// of the block sub-matrix
#pragma unroll
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            Csub += As[j][threadIdx.y][k] * Bs[j][k][threadIdx.x];
        }
        // 这个 release 只作用于本线程。即使限制首轮最多写四槽，下一轮预取仍可能覆盖其他 warp 正在读的旧槽。
        // 下方英文只考虑了紧接着要算的槽与写槽不同。可对照 3 号共享流水线如何等所有消费者释放。
        pipe.consumer_release();

        // Don't have to synchronize because maxPipelineStages is greater than one
        // therefore next iteration is loading to a different buffer.
    }

    // Write the block sub-matrix to device memory;
    // each thread writes four element
    // 每人计算一项 Csub，最终只写一个 float。这里的 four 适用于前面的输入拷贝宽度。
    int c                                 = wB * BLOCK_SIZE * blockIdx.y + BLOCK_SIZE * blockIdx.x;
    C[c + wB * threadIdx.y + threadIdx.x] = Csub;
}

// 【第三讲 · 宽拷贝 2】1 号把 7 号的 float4 赋值改成 5 号的线程级异步拷贝。仍然只有一对共享小表。
// Single Stage memcpy_async pipeline with Large copy chunk (float4)
template <int BLOCK_SIZE>
__global__ void MatrixMulAsyncCopyLargeChunk(float *__restrict__ C,
                                             const float *__restrict__ A,
                                             const float *__restrict__ B,
                                             int wA,
                                             int wB)
{
    // Requires BLOCK_SIZE % 4 == 0

    // Declaration of the shared memory array As used to
    // store the sub-matrix of A
    __shared__ alignas(alignof(float4)) float As[BLOCK_SIZE][BLOCK_SIZE];

    // Declaration of the shared memory array Bs used to
    // store the sub-matrix of B
    __shared__ alignas(alignof(float4)) float Bs[BLOCK_SIZE][BLOCK_SIZE];

    // Index of the first sub-matrix of A processed by the block
    int aBegin = wA * BLOCK_SIZE * blockIdx.y;

    // Index of the last sub-matrix of A processed by the block
    int aEnd = aBegin + wA - 1;

    // Step size used to iterate through the sub-matrices of A
    int aStep = BLOCK_SIZE;

    // Index of the first sub-matrix of B processed by the block
    int bBegin = BLOCK_SIZE * blockIdx.x;

    // Step size used to iterate through the sub-matrices of B
    int bStep = BLOCK_SIZE * wB;

    // Single-stage pipeline version
    float Csub = 0.0;

    // shape4 同时给出长度 16 字节和地址对齐保证。每个源地址也必须满足对齐，强转指针本身不能保证这一点。
    const int                                 t4x    = threadIdx.x * 4;
    const auto                                shape4 = cuda::aligned_size_t<alignof(float4)>(sizeof(float4));
    cuda::pipeline<cuda::thread_scope_thread> pipe   = cuda::make_pipeline();

    // Loop over all the sub-matrices of A and B
    // required to compute the block sub-matrix
    for (int a = aBegin, b = bBegin; a <= aEnd; a += aStep, b += bStep) {
        // Load the matrices from device memory to shared memory;
        // a subset of threads loads a contiguous chunk of elements.

        // Previously, per-thread:
        // As[ty][tx] = A[a + wA * ty + tx];
        // Bs[ty][tx] = B[b + wB * ty + tx];

        // Now, one fourth of the threads load four elements of each matrix
        // 只有 x < 4 的线程取得阶段、发起两次拷贝并等待自己的批次。其余线程直接去下方的块同步点。
        if (t4x < BLOCK_SIZE) {
            pipe.producer_acquire();

            cuda::memcpy_async(&As[threadIdx.y][t4x], &A[a + wA * threadIdx.y + t4x], shape4, pipe);
            // 与 7 号相同的寻址问题。B 应从 b + wB × threadIdx.y + t4x 开始。异步拷贝只执行传入的地址和长度。
            cuda::memcpy_async(&Bs[threadIdx.y][t4x], &B[a + wA * threadIdx.y + t4x], shape4, pipe);

            pipe.producer_commit();
            pipe.consumer_wait();
        }

        // Synchronize to make sure the matrices are loaded
        // 到这里 64 名搬运者都完成了各自的等待。x = 11 的线程虽然没搬数据，仍会读取 As[y][k] 和 Bs[k][11]。
        __syncthreads();

// Multiply the two matrices together;
// each thread computes one element
// of the block sub-matrix
#pragma unroll
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            Csub += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        // 本次工具包在线程级特化中将 release 实现为空操作。下一次块同步才保护所有线程对本轮数据的读取。
        pipe.consumer_release();

        // Synchronize to make sure that the preceding
        // computation is done before overwriting the
        // shared memory sub-matrix buffers As and Bs in the next iteration.
        __syncthreads();
    }

    // Write the block sub-matrix to device memory;
    // each thread writes four element
    // 下方写回类型是 float。前面的四元素宽度用于加载 A、B，每个输出线程只写一个 Csub。
    int c                                 = wB * BLOCK_SIZE * blockIdx.y + BLOCK_SIZE * blockIdx.x;
    C[c + wB * threadIdx.y + threadIdx.x] = Csub;
}

// 【第三讲 · 屏障】2 号把拷贝关联到整个块共用的 bar。对比 1 号的个人等待，再看 3 号的多槽分工。
// Single Stage memcpy_async pipeline with Large copy chunk (float4) using
// arrive-wait barrier
template <int BLOCK_SIZE>
__global__ void MatrixMulAsyncCopyLargeChunkAWBarrier(float *__restrict__ C,
                                                      const float *__restrict__ A,
                                                      const float *__restrict__ B,
                                                      int wA,
                                                      int wB)
{
#if __CUDA_ARCH__ >= 700
#pragma diag_suppress static_var_with_dynamic_init
    // Requires BLOCK_SIZE % 4 == 0

    // bar 和 As、Bs 一样属于本块。一个阶段要等本块的所有参与者到达，并等关联到该阶段的拷贝完成。
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;

    // Declaration of the shared memory array As used to
    // store the sub-matrix of A
    __shared__ alignas(alignof(float4)) float As[BLOCK_SIZE][BLOCK_SIZE];

    // Declaration of the shared memory array Bs used to
    // store the sub-matrix of B
    __shared__ alignas(alignof(float4)) float Bs[BLOCK_SIZE][BLOCK_SIZE];

    // 注意二维块的 x == 0 选中了 (0, 0) 到 (0, 15) 共 16 个线程，会重复初始化同一个对象。
    // 只需由 (0, 0) 初始化一次。预期到达数仍是 16 × 16 = 256，下面的块同步仍要由所有线程执行。
    if (threadIdx.x == 0) {
        init(&bar, blockDim.x * blockDim.y);
    }
    // 让所有参与者在第一次使用 bar 之前看到初始化结果。这个同步不能消除多个线程同时初始化的问题。
    __syncthreads();

    // Index of the first sub-matrix of A processed by the block
    int aBegin = wA * BLOCK_SIZE * blockIdx.y;

    // Index of the last sub-matrix of A processed by the block
    int aEnd = aBegin + wA - 1;

    // Step size used to iterate through the sub-matrices of A
    int aStep = BLOCK_SIZE;

    // Index of the first sub-matrix of B processed by the block
    int bBegin = BLOCK_SIZE * blockIdx.x;

    // Step size used to iterate through the sub-matrices of B
    int bStep = BLOCK_SIZE * wB;

    float Csub = 0.0;

    const int t4x = threadIdx.x * 4;

    // Loop over all the sub-matrices of A and B
    // required to compute the block sub-matrix
    for (int a = aBegin, b = bBegin; a <= aEnd; a += aStep, b += bStep) {
        // Load the matrices from device memory to shared memory;
        // a subset of threads loads a contiguous chunk of elements.

        // Now, one fourth of the threads load four elements of each matrix
        if (t4x < BLOCK_SIZE) {
            float4 *const       A4s = reinterpret_cast<float4 *>(&As[threadIdx.y][t4x]);
            float4 *const       B4s = reinterpret_cast<float4 *>(&Bs[threadIdx.y][t4x]);
            const float4 *const A4  = reinterpret_cast<const float4 *>(&A[a + wA * threadIdx.y + t4x]);
            // 原版 B4 的偏移同 7 号。B 的起点应取 b、跨行用 wB。初始化屏障与选择源地址要分开核对。
            const float4 *const B4  = reinterpret_cast<const float4 *>(&B[a + wA * threadIdx.y + t4x]);

            // 64 名搬运者每人发起两次 16 字节拷贝，都绑定到 bar 的当前阶段。API 负责跟踪这些拷贝，
            // 初始化的到达数只计线程，不能把 128 次拷贝再手工加到 256 上。
            cuda::memcpy_async(A4s, A4, sizeof(float4), bar);
            cuda::memcpy_async(B4s, B4, sizeof(float4), bar);
        }

        // Synchronize to make sure the matrices are loaded
        // 第一次 arrive_and_wait 由 256 个线程一起执行。满员且关联拷贝完成，所有线程才能读取两张表。
        bar.arrive_and_wait();

// Multiply the two matrices together;
// each thread computes one element
// of the block sub-matrix
#pragma unroll
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            Csub += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        // Synchronize to make sure that the preceding
        // computation is done before overwriting the
        // shared memory sub-matrix buffers As and Bs in the next iteration.
        // 第二次已是下一个阶段。等所有人读完本段，再覆盖小表。两次等待都必须放在搬运分支之外。
        bar.arrive_and_wait();
    }

    // Write the block sub-matrix to device memory;
    // each thread writes four element
    // 每个线程写一个标量。若要看生产者如何和计算线程分开执行，继续读 3 号的 thread_role。
    int c                                 = wB * BLOCK_SIZE * blockIdx.y + BLOCK_SIZE * blockIdx.x;
    C[c + wB * threadIdx.y + threadIdx.x] = Csub;
#endif
}

// 【第一讲 2】5 号保留 6 号的坐标、点积和两次块同步。只看一轮中的两次异步拷贝。
// 应用中常见的例子是若干线程先把一块图像搬进共享内存，其他线程再从邻域取样。关键是跨线程复用。
// Single Stage memcpy_async pipeline with float copy
template <int BLOCK_SIZE>
__global__ void MatrixMulAsyncCopySingleStage(float *C, const float *A, const float *B, int wA, int wB)
{
    // Declaration of the shared memory array As used to
    // store the sub-matrix of A
    __shared__ float As[BLOCK_SIZE][BLOCK_SIZE];

    // Declaration of the shared memory array Bs used to
    // store the sub-matrix of B
    __shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];

    // Index of the first sub-matrix of A processed by the block
    int aBegin = wA * BLOCK_SIZE * blockIdx.y;

    // Index of the last sub-matrix of A processed by the block
    int aEnd = aBegin + wA - 1;

    // Step size used to iterate through the sub-matrices of A
    int aStep = BLOCK_SIZE;

    // Index of the first sub-matrix of B processed by the block
    int bBegin = BLOCK_SIZE * blockIdx.x;

    // Step size used to iterate through the sub-matrices of B
    int bStep = BLOCK_SIZE * wB;

    // Single-stage pipeline version
    float Csub = 0.0;

    // pipe 是当前线程自己的流水线，记录它提交的批次。共享数组是整个块的，二者作用域不同。
    // shape1 说明本次拷贝 4 字节，源和目标满足 4 字节对齐。它表达调用者的保证，不会替调用者调整地址。
    cuda::pipeline<cuda::thread_scope_thread> pipe   = cuda::make_pipeline();
    const auto                                shape1 = cuda::aligned_size_t<alignof(float)>(sizeof(float));

    // Loop over all the sub-matrices of A and B
    // required to compute the block sub-matrix
    for (int a = aBegin, b = bBegin; a <= aEnd; a += aStep, b += bStep) {
        // Load the matrices from device memory to shared memory; each thread loads
        // one element of each matrix
        {
            // 开始准备一个阶段。实际拷贝方向是设备全局内存 → 本块共享内存，与主机用的 cudaMemcpyAsync 分开看。
            pipe.producer_acquire();

            // 参数依次是目标地址、源地址、长度及对齐保证、跟踪这次操作的流水线。
            // 以 (3, 2) 的第 0 轮为例，将 A[23043] 和 B[2579] 分别送到 As[2][3]、Bs[2][3]。
            cuda::memcpy_async(&As[threadIdx.y][threadIdx.x], &A[a + wA * threadIdx.y + threadIdx.x], shape1, pipe);
            cuda::memcpy_async(&Bs[threadIdx.y][threadIdx.x], &B[b + wB * threadIdx.y + threadIdx.x], shape1, pipe);

            // 两次拷贝合并成一个提交批次。提交后还要等待，不能仅凭函数已返回就使用结果。
            pipe.producer_commit();
        }

        // 先等自己的批次。线程 (3, 2) 确认了两个 [2][3]，还不知道另一个 warp 的 (3, 5) 有没有写好 Bs[5][3]。
        pipe.consumer_wait();
        // Synchronize to make sure the matrices are loaded
        // 每个线程都先做完各自的 wait，再在这里会合。这样才能安全读取别的线程填写的元素。
        // 这一版只有一对表，提交后立即等。想提前搬下一段，需要给正在计算的这一段另留空间。
        __syncthreads();

// Multiply the two matrices together;
// each thread computes one element
// of the block sub-matrix
        // (3, 2) 的线性编号为 35。k = 5 时，读编号 37 提供的 A[23045] 和编号 83 提供的 B[6419]。
        // 第 t 轮对应全局点积下标 16 × t + k。固定 t = 0，在图里对比 k = 3 和 k = 5 的来源。
#pragma unroll
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            Csub += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        // Synchronize to make sure that the preceding
        // computation is done before overwriting the
        // shared memory sub-matrix buffers As and Bs in the next iteration.
        // 等所有读取结束，下一轮才可覆盖。这里没有显式 consumer_release()。在本次 CUDA 13.2 头文件里，
        // 线程级特化的 acquire 和 release 为空操作。3 号使用共享状态，必须由消费者明确释放槽位。
        __syncthreads();
    }

    // Write the block sub-matrix to device memory;
    // each thread writes four element
    // 本核函数每个线程写一个 float。上方英文中的 four 与实际赋值不符。
    // T400 实验中 5、6 号的 C[23059] 都是 2688.01294，数学值为 1280 × 2.1 = 2688。差值来自浮点累加。
    int c                                 = wB * BLOCK_SIZE * blockIdx.y + BLOCK_SIZE * blockIdx.x;
    C[c + wB * threadIdx.y + threadIdx.x] = Csub;
}

// 【第二讲】4 号尝试在计算当前段的同时提前搬后面的段。先区分「段」和「槽」。
// 段号指沿 K 的第几组 16 项。槽号指这一段暂存在共享内存的哪个位置。段会前进，槽会循环复用。
// 同目录演示的第二讲用 A[32 × 80]、B[80 × 48]。块和线程仍为 (1, 1)、(3, 2)，现在写 C[883]。
// Multi Stage memcpy_async thread_scope_thread pipeline with single-element
// async-copy
template <int BLOCK_SIZE>
__global__ void MatrixMulAsyncCopyMultiStage(float *__restrict__ C,
                                             const float *__restrict__ A,
                                             const float *__restrict__ B,
                                             int wA,
                                             int wB)
{
    // Multi-stage pipeline version
    // 槽 j 由 As[j] 和 Bs[j] 组成。4 槽 × 2 张表 × 16 × 16 个 float = 8192 字节。
    // 能同时保留当前段和后面三段。这里的 4 由共享数组长度决定，线程级 pipe 并不知道数组有几层。
    constexpr size_t maxPipelineStages = 4;

    // Declaration of the shared memory array As used to
    // store the sub-matrix of A for each stage
    __shared__ float As[maxPipelineStages][BLOCK_SIZE][BLOCK_SIZE];

    // Declaration of the shared memory array Bs used to
    // store the sub-matrix of B for each stage
    __shared__ float Bs[maxPipelineStages][BLOCK_SIZE][BLOCK_SIZE];

    float Csub = 0.0;

    // Index of the first sub-matrix of A processed by the block
    const int aBegin = wA * BLOCK_SIZE * blockIdx.y;

    // Index of the last sub-matrix of A processed by the block
    const int aEnd = aBegin + wA - 1;

    // Step size used to iterate through the sub-matrices of A
    int aStep = BLOCK_SIZE;

    // Index of the first sub-matrix of B processed by the block
    const int bBegin = BLOCK_SIZE * blockIdx.x;

    // Step size used to iterate through the sub-matrices of B
    int bStep = BLOCK_SIZE * wB;

    // 每个线程仍然自己发起拷贝，自己等待，自己计算。共享数组上的跨线程依赖还要靠块同步。
    cuda::pipeline<cuda::thread_scope_thread> pipe   = cuda::make_pipeline();
    const auto                                shape1 = cuda::aligned_size_t<alignof(float)>(sizeof(float));

    // Loop over all the sub-matrices of A and B
    // required to compute the block sub-matrix
    // 外层用 i 记录要计算的段。内层用 iStage 记录下一个候选预取段，退出内层后保留它的值。
    // 五段实验中 aBegin = 1280，aEnd = 1359，bBegin = 16。aStage 每段加 16，bStage 每段加 768。
    // 外层的 b 也向前走，下面真正用于读取 B 的是 bStage。
    for (int a = aBegin, b = bBegin, i = 0, aStage = aBegin, bStage = bBegin, iStage = 0; a <= aEnd;
         a += aStep, b += bStep, ++i) {
        // Load the matrices from device memory to shared memory; each thread loads
        // one element of each matrix

        // 注意原版的 <=。i = 0 时上界 1280 + 16 × 4 = 1344，包含 1280、1296、1312、1328、1344 五个起点。
        // 内层的 aStage <= aEnd 只检查矩阵边界，1344 仍有效。于是前五段依次写槽 0、1、2、3、0。
        // 第 0 段还没被使用，第 4 段就已经获准覆盖同一个槽。对照实验将这条预取循环的 <= 改为 <。
        for (; aStage <= a + aStep * maxPipelineStages; aStage += aStep, bStage += bStep, ++iStage) {
            if (aStage <= aEnd) {
                // Rotating buffer
                // 写槽看 iStage。这里的 j 只在这个 if 内生效。读槽要等到下方重新用 i 算 j。
                const int j = iStage % maxPipelineStages;

                pipe.producer_acquire();

                // (3, 2) 写入各槽的 [2][3]。段 0 的两个源下标为 1443、115，段 4 为 1507、3187。
                // aStage 和 bStage 分别指向自己的矩阵，B 要用 wB = 48 跨行。
                cuda::memcpy_async(
                    &As[j][threadIdx.y][threadIdx.x], &A[aStage + wA * threadIdx.y + threadIdx.x], shape1, pipe);
                cuda::memcpy_async(
                    &Bs[j][threadIdx.y][threadIdx.x], &B[bStage + wB * threadIdx.y + threadIdx.x], shape1, pipe);

                pipe.producer_commit();
            }
        }
        // 等待本线程最早尚未消费的批次，随后等全块都准备好。等待无法恢复此前已被覆盖的数据。
        pipe.consumer_wait();

        // Synchronize to make sure the matrices are loaded
        __syncthreads();

        // 读槽看 i。五段实验令 A 每段依次全为 1、2、3、4、5，B 全为 1。
        // T400 上原版读到段 4、1、2、3、4，Csub 依次为 80、112、160、224、304。
        // 按 0、1、2、3、4 读的正确累计为 16、48、96、160、240。默认常量输入看不出这个差异。
        const int j = i % maxPipelineStages;

        // Multiply the two matrices together;
        // each thread computes one element
        // of the block sub-matrix
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            Csub += As[j][threadIdx.y][k] * Bs[j][k][threadIdx.x];
        }

        // 还有第二个问题。即使首轮只预取 0～3，下一轮仍会在计算段 1 前向槽 0 写段 4。
        // 本线程释放自己的阶段时，别的 warp 可能仍在读段 0。下方英文只比较了本轮写槽和读槽。
        // 独立修复在仍有有效预取时增加一次全块同步，保护上一轮的读取。此处保留学习分支原始逻辑。
        pipe.consumer_release();
        // Don't have to synchronize because maxPipelineStages is greater than one
        // therefore next iteration is loading to a different buffer.
    }

    // Write the block sub-matrix to device memory;
    // each thread writes four element
    // 最终每个线程只写一个 Csub。对照 3 号的 producer_acquire，看看谁能知道其他消费者已读完。
    int c                                 = wB * BLOCK_SIZE * blockIdx.y + BLOCK_SIZE * blockIdx.x;
    C[c + wB * threadIdx.y + threadIdx.x] = Csub;
}

// 【第三讲 · 分工】3 号给同一块的生产者和消费者一份共享状态。每个槽的可写、可读条件由双方共同维护。
// 查看 MatrixMultiply 里单独的启动配置。16 × 18 = 288 个线程，比常规块多整整一个 warp。
// Multi Stage shared state memcpy_async pipeline thread_scope_block
// with parititioned producer & consumer, here we've 1 warp as producer
// group which issues memcpy_async operations and rest all warps are part of
// consumer group which perform gemm computation on the loaded matrices by
// producer.
template <int BLOCK_SIZE_X>
__global__ void MatrixMulAsyncCopyMultiStageSharedState(float *__restrict__ C,
                                                        const float *__restrict__ A,
                                                        const float *__restrict__ B,
                                                        int wA,
                                                        int wB)
{
    // Multi-stage pipeline version
    constexpr size_t maxPipelineStages = 4;

    // Declaration of the shared memory array As used to
    // store the sub-matrix of A for each stage
    // 每个槽仍然只存 16 × 16 的 A 和 B。多出来的两行是参与搬运的线程，输出矩阵和小表都没有加高。
    __shared__ float As[maxPipelineStages][BLOCK_SIZE_X][BLOCK_SIZE_X];

    // Declaration of the shared memory array Bs used to
    // store the sub-matrix of B for each stage
    __shared__ float Bs[maxPipelineStages][BLOCK_SIZE_X][BLOCK_SIZE_X];

    float Csub = 0.0;

    // Index of the first sub-matrix of A processed by the block
    const int aBegin = wA * BLOCK_SIZE_X * blockIdx.y;

    // Index of the last sub-matrix of A processed by the block
    const int aEnd = aBegin + wA - 1;

    // Step size used to iterate through the sub-matrices of A
    constexpr int aStep = BLOCK_SIZE_X;

    // Index of the first sub-matrix of B processed by the block
    const int bBegin = BLOCK_SIZE_X * blockIdx.x;

    // Step size used to iterate through the sub-matrices of B
    int bStep = BLOCK_SIZE_X * wB;

    // cta 表示整个线程块。每个线程在同一次集体构造中带上自己的角色，并引用下面同一个 shared_state。
    auto cta = cg::this_thread_block();

    const auto shape1 = cuda::aligned_size_t<alignof(float)>(sizeof(float));
    // 四阶段的共享状态用来协调谁能读写。真正的矩阵值放在上面的 As 和 Bs 中。
    __shared__ cuda::pipeline_shared_state<cuda::thread_scope_block, maxPipelineStages> shared_state;
    constexpr int consumer_row_count = BLOCK_SIZE_X;

    // 线性线程号 = y × 16 + x。y = 0～15 的 256 个线程构成 warp 0～7，专门负责计算。
    // y = 16、17 的 32 个线程构成 warp 8，专门搬数据。分支按完整的 warp 划分。
    const auto thread_role =
        (cta.thread_index().y < consumer_row_count) ? cuda::pipeline_role::consumer : cuda::pipeline_role::producer;
    auto pipe = cuda::make_pipeline(cta, &shared_state, thread_role);

    // Loop over all the sub-matrices of A and B
    // required to compute the block sub-matrix
    for (int a = aBegin, b = bBegin, i = 0, aStage = aBegin, bStage = bBegin, iStage = 0; a <= aEnd;
         a += aStep, b += bStep, ++i) {
        if (threadIdx.y >= consumer_row_count) {
            // this is a whole producer warp because threadIdx.y >= 16 where 16 ==
            // consumer_row_count,
            // which loads the matrices from device memory to shared memory;
            // 这里也包含第 5 个候选段。与 4 号相比，关键区别在 producer_acquire 能等待同一块中的消费者。
            for (; aStage <= a + aStep * maxPipelineStages; aStage += aStep, bStage += bStep, ++iStage) {
                if (aStage <= aEnd) {
                    // Rotating buffer
                    const int j          = iStage % maxPipelineStages;
                    const int strideRows = (blockDim.y - consumer_row_count);
                    // 前四个槽装满后，第五次申请必须等槽 0 的所有消费者释放。此时另外 8 个 warp 可以继续算段 0。
                    // 这个等待来自共享流水线，单独做 iStage % 4 只会算出数组下标。
                    pipe.producer_acquire();
                    // 步长 18 − 16 = 2。y = 16 负责偶数行，y = 17 负责奇数行。x 始终是要搬的小表列号。
                    // 每人搬 8 行，每行各取 A、B 的一个 float。32 × 8 × 2 × 4 = 2048 字节，正好填满一对表。
                    for (int rowId = threadIdx.y - consumer_row_count; rowId < BLOCK_SIZE_X; rowId += strideRows) {
                        cuda::memcpy_async(
                            &As[j][rowId][threadIdx.x], &A[aStage + wA * rowId + threadIdx.x], shape1, pipe);
                        cuda::memcpy_async(
                            &Bs[j][rowId][threadIdx.x], &B[bStage + wB * rowId + threadIdx.x], shape1, pipe);
                    }
                    // 生产者提交本阶段。全部生产者都提交且相应拷贝完成后，才能把这一槽交给消费者。
                    pipe.producer_commit();
                }
            }
        }
        else {
            // this is a whole set of consumer group because threadIdx.y <
            // consumer_row_count where consumer_row_count == 16,
            // which computes gemm operation on matrices loaded in shared memory by
            // producer warp.
            // 消费者只追踪自己的计算进度 i。生产者可以提前发出多个阶段，两边通过槽位状态协调。
            const int j = i % maxPipelineStages;
            // Synchronize consumer group to make sure the matrices are loaded by
            // producer group.
            // 等当前槽就绪。固定消费者 (3, 2)，k = 5 时要用 As[j][2][5] 和 Bs[j][5][3]。
            // 第一个由 (5, 16) 搬入，第二个由 (3, 17) 搬入。它们分别负责偶数行 2 和奇数行 5。
            pipe.consumer_wait();
// Multiply the two matrices together;
// each thread computes one element
// of the block sub-matrix
#pragma unroll
            for (int k = 0; k < BLOCK_SIZE_X; ++k) {
                Csub += As[j][threadIdx.y][k] * Bs[j][k][threadIdx.x];
            }
            // 当前线程用完这一槽。全部 256 个消费者都释放之后，生产者才能复用它。
            // 这里不能只在消费者分支里加一次全块 __syncthreads()，另一个 warp 走的是生产者分支。
            pipe.consumer_release();
        }
    }

    // Write the block sub-matrix to device memory;
    // each thread writes four element
    // 只有前 16 行的线程各写一个输出。后两行的线程不参与写 C，因而也不会多写两行。
    if (threadIdx.y < consumer_row_count) {
        const int c                           = wB * BLOCK_SIZE_X * blockIdx.y + BLOCK_SIZE_X * blockIdx.x;
        C[c + wB * threadIdx.y + threadIdx.x] = Csub;
    }
}

// 【第一讲 1】从 6 号常规分块乘法开始。先看一个块，再看一个线程，最后看它向谁借数据。
// 固定默认矩阵边长 1280、blockIdx = (1, 1)、threadIdx = (3, 2)。块的左上角是 C[16][16]。
// 目标行是 16 + 2 = 18，目标列是 16 + 3 = 19。这个线程负责从头到尾算完一个点积。
/**
 * Matrix multiplication (CUDA Kernel) on the device: C = A * B
 * wA is A's width and wB is B's width
 */
template <int BLOCK_SIZE> __global__ void MatrixMulNaive(float *C, float *A, float *B, int wA, int wB)
{
    // Declaration of the shared memory array As used to
    // store the sub-matrix of A
    // 每个块只有一对 As、Bs，合计 2 × 16 × 16 × 4 = 2048 字节，块内所有线程可见。
    // 数组随块的执行结束而释放。循环换段时地址不变，里面存放的 A、B 元素会改变。
    __shared__ float As[BLOCK_SIZE][BLOCK_SIZE];

    // Declaration of the shared memory array Bs used to
    // store the sub-matrix of B
    __shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];

    // Index of the first sub-matrix of A processed by the block
    // aBegin 是本块在 A 中要读的第一行的行首，16 × 1280 = 20480。线程自己的行偏移还没加进来。
    int aBegin = wA * BLOCK_SIZE * blockIdx.y;

    // Index of the last sub-matrix of A processed by the block
    // aEnd = 21759 是这行最后一个元素的下标。循环只让段起点 a 依次取 20480、20496、…、21744。
    int aEnd = aBegin + wA - 1;

    // Step size used to iterate through the sub-matrices of A
    // A 向右跨 16 列，所以 a 每次加 16。B 从本块对应的第 16 列开始，向下跨 16 行，所以 b 加 16 × 1280。
    int aStep = BLOCK_SIZE;

    // Index of the first sub-matrix of B processed by the block
    int bBegin = BLOCK_SIZE * blockIdx.x;

    // Step size used to iterate through the sub-matrices of B
    int bStep = BLOCK_SIZE * wB;

    // Csub is used to store the element of the block sub-matrix
    // that is computed by the thread
    // 每个线程都有自己的 Csub，初始清零一次。80 轮各累加 16 项，总计 1280 项。
    float Csub = 0;

    // Loop over all the sub-matrices of A and B
    // required to compute the block sub-matrix
    for (int a = aBegin, b = bBegin; a <= aEnd; a += aStep, b += bStep) {
        // Load the matrices from device memory
        // to shared memory; each thread loads
        // one element of each matrix
        // 第 0 轮，(3, 2) 写 As[2][3] = A[18][3] = A[23043]，Bs[2][3] = B[2][19] = B[2579]。
        // 第 1 轮，仍写这两格，源变为 A[18][19]、B[18][19]。两者下标恰好同为 23059，基地址各自独立。
        As[threadIdx.y][threadIdx.x] = A[a + wA * threadIdx.y + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[b + wB * threadIdx.y + threadIdx.x];

        // Synchronize to make sure the matrices are loaded
        // 第一次块同步保护接下来的跨线程读。每人在两张表上各写一格，等整块的两张表都填好后才能取整行和整列。
        __syncthreads();

// Multiply the two matrices together;
// each thread computes one element
// of the block sub-matrix
        // (3, 2) 在 k = 5 读 As[2][5] 和 Bs[5][3]。前者由 (5, 2) 写入，后者由 (3, 5) 写入。
        // 第 0 轮对应 A[18][5] × B[5][19]，第 1 轮对应 A[18][21] × B[21][19]。
        // 一个线程沿 k 累加自己的结果，其他线程同时算各自的 C。unroll 允许展开这 16 次乘加。
#pragma unroll
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            Csub += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        // Synchronize to make sure that the preceding
        // computation is done before loading two new
        // sub-matrices of A and B in the next iteration
        // 第二次块同步保护本轮最后的读。若 (3, 5) 先写下一轮 Bs[5][3]，(3, 2) 就可能读到另一段的 B。
        __syncthreads();
    }

    // Write the block sub-matrix to device memory;
    // each thread writes one element
    // c 仍是输出块左上角。加上 2 行和 3 列，写入 C[18 × 1280 + 19]，即 C[23059]。
    // 读到这里，先分清自己写的两格与 k = 5 时实际读的两格。再跳到 5 号，比较中间的搬运和等待。
    int c                                 = wB * BLOCK_SIZE * blockIdx.y + BLOCK_SIZE * blockIdx.x;
    C[c + wB * threadIdx.y + threadIdx.x] = Csub;
}

// 【第三讲 · 宽拷贝 1】先看 7 号。与 6 号相比，只让每行前四个线程搬数据，所有线程照常计算。
// 沿用五段实验，A 为 32 × 80，B 为 80 × 48。块 (1, 1) 的线程 (3, 2) 仍写 C[18][19]。
template <int BLOCK_SIZE> __global__ void MatrixMulNaiveLargeChunk(float *C, float *A, float *B, int wA, int wB)
{
    // Declaration of the shared memory array As used to
    // store the sub-matrix of A
    // 一个 float4 覆盖连续 4 个 float，占 16 字节。alignas 保证数组起点对齐。
    // 每行 16 个 float 跨 64 字节，行内取数起点也是 4 个 float 的倍数，因而目标地址保持 16 字节对齐。
    __shared__ alignas(alignof(float4)) float As[BLOCK_SIZE][BLOCK_SIZE];

    // Declaration of the shared memory array Bs used to
    // store the sub-matrix of B
    __shared__ alignas(alignof(float4)) float Bs[BLOCK_SIZE][BLOCK_SIZE];

    // t4x 只用来定位搬运起点。x = 0、1、2、3 分别搬列 0～3、4～7、8～11、12～15。
    // 同一线程算哪一列仍由原始 x 决定。例如 x = 3 搬 12～15，算列 3。
    int t4x = threadIdx.x * 4;

    // Index of the first sub-matrix of A processed by the block
    int aBegin = wA * BLOCK_SIZE * blockIdx.y;

    // Index of the last sub-matrix of A processed by the block
    int aEnd = aBegin + wA - 1;

    // Step size used to iterate through the sub-matrices of A
    int aStep = BLOCK_SIZE;

    // Index of the first sub-matrix of B processed by the block
    int bBegin = BLOCK_SIZE * blockIdx.x;

    // Step size used to iterate through the sub-matrices of B
    int bStep = BLOCK_SIZE * wB;

    // Csub is used to store the element of the block sub-matrix
    // that is computed by the thread
    float Csub = 0;

    // Loop over all the sub-matrices of A and B
    // required to compute the block sub-matrix
    for (int a = aBegin, b = bBegin; a <= aEnd; a += aStep, b += bStep) {
        // Load the matrices from device memory
        // to shared memory;

        // One fourth of the threads load four elements of each matrix
        // 16 行 × 每行 4 人 = 64 个搬运者。每人各搬一组 A 和 B，一段仍是 64 × 2 × 16 = 2048 字节。
        if (t4x < BLOCK_SIZE) {
            // A4s、B4s 指向共享内存，A4、B4 指向显存。转换指针只改变访问类型，下面的解引用赋值才复制数据。
            float4 *const       A4s = reinterpret_cast<float4 *>(&As[threadIdx.y][t4x]);
            float4 *const       B4s = reinterpret_cast<float4 *>(&Bs[threadIdx.y][t4x]);
            const float4 *const A4  = reinterpret_cast<float4 *>(&A[a + wA * threadIdx.y + t4x]);
            // 注意 B 的寻址。段 0 时 (3, 2) 期望读 B[b + wB × 2 + 12]，下标 16 + 96 + 12 = 124。
            // 原版用了 A 的起点和行宽，实际读 B[1280 + 160 + 12] 即 B[1452]。方阵同宽也不能保证 a 等于 b。
            // 若 A 的元素总数更大，沿用 A 的下标还可能超出 B 的范围。这里保留原语句供对照。
            const float4 *const B4  = reinterpret_cast<float4 *>(&B[a + wA * threadIdx.y + t4x]);
            *A4s                    = *A4;
            *B4s                    = *B4;
        }

        // Synchronize to make sure the matrices are loaded
        // 没有参与搬运的 192 个线程也必须到达这里。一旦两张表填好，256 个线程都可以从中读取。
        __syncthreads();

// Multiply the two matrices together;
// each thread computes one element
// of the block sub-matrix
        // (3, 2) 算 k = 5 时，As[2][5] 由 (1, 2) 搬，Bs[5][3] 由 (0, 5) 搬。
        // 后者应取 B[5][19] 即 B[259]，原版却取 B[1683] 即 B[35][3]。要把本次乘法的输入与自己搬的 B[1452] 分开看。
#pragma unroll
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            Csub += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        // Synchronize to make sure that the preceding
        // computation is done before loading two new
        // sub-matrices of A and B in the next iteration
        // 先等全部 256 人读完，再由 64 人覆盖同一对表。每人仍写一个结果，包括从未搬过数据的线程。
        __syncthreads();
    }

    // Write the block sub-matrix to device memory;
    // each thread writes one element
    // 列标记实验中 A 全为 1，B 仅第 16～31 列为 1。目标列 19 的 80 项本应都取到 1。
    // 原版五段实际命中 5、5、6、5、5 次，C[883] 只有 26。默认 B 为常量，读错列也可能显示 PASS。
    int c                                 = wB * BLOCK_SIZE * blockIdx.y + BLOCK_SIZE * blockIdx.x;
    C[c + wB * threadIdx.y + threadIdx.x] = Csub;
}

// 主机辅助函数，size 以元素计。用相同的数填满矩阵，方便估算单个点积，但很难发现读错行列。
void ConstantInit(float *data, int size, float val)
{
    for (int i = 0; i < size; ++i) {
        data[i] = val;
    }
}

/**
 * Run matrix multiplication using CUDA
 */
// 【主机端】main 将矩阵尺寸和核函数编号交给这里，依次执行分配、初始化、预热、计时、回读和校验。
int MatrixMultiply(int argc, char **argv, const dim3 &dimsA, const dim3 &dimsB, kernels kernel_number)
{
    // Allocate host memory for matrices A and B
    // size_A 数元素，mem_size_A 数字节。默认 1280 × 1280 个 float 占 6553600 字节。
    // cudaMallocHost 经指针的地址写回锁页主机内存的地址，h_A、h_B、h_C 都在最后由 cudaFreeHost 释放。
    unsigned int size_A     = dimsA.x * dimsA.y;
    unsigned int mem_size_A = sizeof(float) * size_A;
    float       *h_A;
    checkCudaErrors(cudaMallocHost(&h_A, mem_size_A));
    unsigned int size_B     = dimsB.x * dimsB.y;
    unsigned int mem_size_B = sizeof(float) * size_B;
    float       *h_B;
    checkCudaErrors(cudaMallocHost(&h_B, mem_size_B));
    cudaStream_t stream;

    // Initialize host memory
    // 默认每个点积的数学结果为 1280 × 1 × 2.1 = 2688。交互图里的段标记和列标记来自单独实验。
    // 只传 -wA、-hA、-wB、-hB 可以改变形状，输入值仍由这里的 ConstantInit 决定。
    const float valB = 2.10f;
    ConstantInit(h_A, size_A, 1.0f);
    ConstantInit(h_B, size_B, valB);

    // Allocate device memory
    float *d_A, *d_B, *d_C;

    // Allocate host matrix C
    // dimsC.x 取 B 的列数，dimsC.y 取 A 的行数。比如 A 有 32 行 80 列、B 有 80 行 48 列，C 就有 32 行 48 列。
    dim3         dimsC(dimsB.x, dimsA.y, 1);
    unsigned int mem_size_C = dimsC.x * dimsC.y * sizeof(float);
    float       *h_C;
    checkCudaErrors(cudaMallocHost(&h_C, mem_size_C));

    if (h_C == NULL) {
        fprintf(stderr, "Failed to allocate host matrix C!\n");
        exit(EXIT_FAILURE);
    }

    // 三个 d_ 指向设备全局内存。核函数收到的是设备地址，块内 As、Bs 则由核函数的 __shared__ 声明提供。
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&d_A), mem_size_A));
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&d_B), mem_size_B));
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&d_C), mem_size_C));
    // Allocate CUDA events that we'll use for timing
    cudaEvent_t start, stop;
    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));

    // 此处是主机向一条 CUDA 流提交任务。同一流里先拷 A、B，清零 C，再启动预热核函数。
    // 核函数内部的 cuda::memcpy_async 发生在 GPU 上，从全局内存搬到块内共享内存，另有自己的等待机制。
    checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // copy host memory to device
    checkCudaErrors(cudaMemcpyAsync(d_A, h_A, mem_size_A, cudaMemcpyHostToDevice, stream));
    checkCudaErrors(cudaMemcpyAsync(d_B, h_B, mem_size_B, cudaMemcpyHostToDevice, stream));
    checkCudaErrors(cudaMemsetAsync(d_C, 0, mem_size_C, stream));

    // Setup execution parameters
    // 默认网格 (80, 80)，每块 16 × 16。整数除法舍去不足一块的边，核函数也没有为不足 16 的点积尾段补零。
    dim3 threads(blockSize, blockSize);
    dim3 grid(dimsB.x / threads.x, dimsA.y / threads.y);

    // Here the block size is 16x18, where first 16 rows are consumer thread group
    // and last 2 rows (1 warp) is producer thread group
    // 3 号每块 16 × 18，但仅前 16 行产生输出，所以 grid 的高度仍除以 16。若除以 18 会漏算输出行。
    dim3 threadsSharedStateKernel(blockSize, blockSize + 2, 1);
    dim3 gridSharedStateKernel(dimsB.x / threadsSharedStateKernel.x, dimsA.y / threadsSharedStateKernel.x);

    printf("Running kernel = %d - %s\n", kernel_number, kernelNames[kernel_number]);
    // Create and start timer
    printf("Computing result using CUDA Kernel...\n");

    // Performs warmup operation using matrixMul CUDA kernel
    // 第一次 switch 只预热选中的版本。启动参数的 0 表示没有额外申请动态共享内存，As、Bs 的尺寸在编译时固定。
    switch (kernel_number) {
    case AsyncCopyMultiStageLargeChunk:
    default:
        MatrixMulAsyncCopyMultiStageLargeChunk<blockSize>
            <<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
        break;
    case AsyncCopyLargeChunk:
        MatrixMulAsyncCopyLargeChunk<blockSize><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
        break;
    case AsyncCopyLargeChunkAWBarrier:
        MatrixMulAsyncCopyLargeChunkAWBarrier<blockSize><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
        break;
    case AsyncCopyMultiStageSharedState:
        MatrixMulAsyncCopyMultiStageSharedState<blockSize>
            <<<gridSharedStateKernel, threadsSharedStateKernel, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
        break;
    case AsyncCopyMultiStage:
        MatrixMulAsyncCopyMultiStage<blockSize><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
        break;
    case AsyncCopySingleStage:
        MatrixMulAsyncCopySingleStage<blockSize><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
        break;
    case Naive:
        MatrixMulNaive<blockSize><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
        break;
    case NaiveLargeChunk:
        MatrixMulNaiveLargeChunk<blockSize><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
        break;
    }

    printf("done\n");
    // 打印 done 只表示 CPU 已完成提交。这里才等该流中的预热和输入准备都结束。
    checkCudaErrors(cudaStreamSynchronize(stream));

    // Execute the kernel
    int nIter = 100;

    // Record the start event
    // 在同一条流记录 start，后面的 100 次核函数重复计算同一个 C，预热和最后一次回读都在计时区间外。
    checkCudaErrors(cudaEventRecord(start, stream));

    for (int j = 0; j < nIter; j++) {
        switch (kernel_number) {
        case AsyncCopyMultiStageLargeChunk:
        default:
            MatrixMulAsyncCopyMultiStageLargeChunk<blockSize>
                <<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
            break;
        case AsyncCopyLargeChunk:
            MatrixMulAsyncCopyLargeChunk<blockSize><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
            break;
        case AsyncCopyLargeChunkAWBarrier:
            MatrixMulAsyncCopyLargeChunkAWBarrier<blockSize>
                <<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
            break;
        case AsyncCopyMultiStageSharedState:
            MatrixMulAsyncCopyMultiStageSharedState<blockSize>
                <<<gridSharedStateKernel, threadsSharedStateKernel, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
            break;
        case AsyncCopyMultiStage:
            MatrixMulAsyncCopyMultiStage<blockSize><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
            break;
        case AsyncCopySingleStage:
            MatrixMulAsyncCopySingleStage<blockSize><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
            break;
        case Naive:
            MatrixMulNaive<blockSize><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
            break;
        case NaiveLargeChunk:
            MatrixMulNaiveLargeChunk<blockSize><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
            break;
        }
    }

    // Record the stop event
    // stop 排在第 100 次运行后。主机等它完成，再把两个事件之间的时间读到 msecTotal，单位为毫秒。
    checkCudaErrors(cudaEventRecord(stop, stream));

    // Wait for the stop event to complete
    checkCudaErrors(cudaEventSynchronize(stop));

    float msecTotal = 0.0f;
    checkCudaErrors(cudaEventElapsedTime(&msecTotal, start, stop));

    // Compute and print the performance
    // 每个输出做 wA 次乘加，按一乘一加计两次浮点运算。默认一次为 2 × 1280³ = 4194304000 次。
    // 平均毫秒除以 1000 得到秒，运算量除以秒数再除以 10⁹ 得 GFLOP/s。相同规模还要先核对计算结果。
    float  msecPerMatrixMul = msecTotal / nIter;
    double flopsPerMatrixMul =
        2.0 * static_cast<double>(dimsA.x) * static_cast<double>(dimsA.y) * static_cast<double>(dimsB.x);
    double gigaFlops = (flopsPerMatrixMul * 1.0e-9f) / (msecPerMatrixMul / 1000.0f);
    // 这里打印的是普通块的 16 × 16。3 号也会显示 256，但实际启动 288 个线程，其中 32 个只搬运。
    printf("Performance= %.2f GFlop/s, Time= %.3f msec, Size= %.0f Ops,"
           " WorkgroupSize= %u threads/block\n",
           gigaFlops,
           msecPerMatrixMul,
           flopsPerMatrixMul,
           threads.x * threads.y);

    // Copy result from device to host
    // CPU 要访问 h_C，必须等这次设备到主机的拷贝完成。先前等到 stop 只说明计时范围内的工作完成了。
    checkCudaErrors(cudaMemcpyAsync(h_C, d_C, mem_size_C, cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));

    printf("Checking computed result for correctness: ");
    bool correct = true;

    // test relative error by the formula
    // |<x, y>_cpu - <x,y>_gpu|/<|x|, |y|>  < eps
    double eps = 1.e-6; // machine zero

    // 这里逐个检查 |GPU 值 − wA × valB| / |GPU 值| / wA。该判据针对本例固定的非零常量输入。
    // PASS 只说明这组输入通过了检查。非均匀输入要用对应的 CPU 点积作参考，才能发现取错列或读错段。
    for (int i = 0; i < static_cast<int>(dimsC.x * dimsC.y); i++) {
        double abs_err    = fabs(h_C[i] - (dimsA.x * valB));
        double dot_length = dimsA.x;
        double abs_val    = fabs(h_C[i]);
        double rel_err    = abs_err / abs_val / dot_length;

        if (rel_err > eps) {
            printf("Error! Matrix[%05d]=%.8f, ref=%.8f error term is > %E\n", i, h_C[i], dimsA.x * valB, eps);
            correct = false;
        }
    }

    printf("%s\n", correct ? "Result = PASS" : "Result = FAIL");

    // Clean up memory
    // 主机锁页内存用 cudaFreeHost，显存用 cudaFree，事件用 cudaEventDestroy。
    // 原例未显式销毁 stream。若把这段代码放进长驻进程反复调用，最后一次同步后应配对调用 cudaStreamDestroy。
    checkCudaErrors(cudaFreeHost(h_A));
    checkCudaErrors(cudaFreeHost(h_B));
    checkCudaErrors(cudaFreeHost(h_C));
    checkCudaErrors(cudaFree(d_A));
    checkCudaErrors(cudaFree(d_B));
    checkCudaErrors(cudaFree(d_C));
    checkCudaErrors(cudaEventDestroy(start));
    checkCudaErrors(cudaEventDestroy(stop));
    printf("\nNOTE: The CUDA Samples are not meant for performance "
           "measurements. Results may vary when GPU Boost is enabled.\n");

    if (correct) {
        return EXIT_SUCCESS;
    }
    else {
        return EXIT_FAILURE;
    }
}

// 【入口】先看 -kernel=6，再按文件开头的顺序切换。构建命令见同目录 CMakeLists.txt。
// 例如在仓库根目录运行 ./build/globalToShmemAsyncCopy/globalToShmemAsyncCopy -kernel=5 -hA=32 -wA=80 -hB=80 -wB=48
int main(int argc, char **argv)
{
    printf("[globalToShmemAsyncCopy] - Starting...\n");

    if (checkCmdLineFlag(argc, (const char **)argv, "help") || checkCmdLineFlag(argc, (const char **)argv, "?")) {
        printf("Usage -device=n (n >= 0 for deviceID)\n");
        printf("      -wA=WidthA -hA=HeightA (Width x Height of Matrix A)\n");
        printf("      -wB=WidthB -hB=HeightB (Width x Height of Matrix B)\n");
        printf("      -kernel=kernel_number (0 - AsyncCopyMultiStageLargeChunk; 1 - "
               "AsyncCopyLargeChunk)\n");
        printf("                            (2 - AsyncCopyLargeChunkAWBarrier; 3 - "
               "AsyncCopyMultiStageSharedState)\n");
        printf("                            (4 - AsyncCopyMultiStage; 5 - "
               "AsyncCopySingleStage; 6 - Naive without memcpy_async)\n");
        printf("                            (7 - NaiveLargeChunk without "
               "memcpy_async)\n");
        printf("  Note: Outer matrix dimensions of A & B matrices must be equal.\n");

        exit(EXIT_SUCCESS);
    }

    // This will pick the best possible CUDA capable device, otherwise
    // override the device ID based on input provided at the command line
    int dev = findCudaDevice(argc, (const char **)argv);

    // matrixBlock = 32 只参与计算默认尺寸，10 × 4 × 32 = 1280。核函数实际使用前面定义的 blockSize = 16。
    // dim3 在这里保存宽、高、深。命令行只覆盖传入的分量，矩阵内存稍后在 MatrixMultiply 中分配。
    int  matrixBlock = 32;
    dim3 dimsA(10 * 4 * matrixBlock, 10 * 4 * matrixBlock, 1);
    dim3 dimsB(10 * 4 * matrixBlock, 10 * 4 * matrixBlock, 1);

    // width of Matrix A
    if (checkCmdLineFlag(argc, (const char **)argv, "wA")) {
        dimsA.x = getCmdLineArgumentInt(argc, (const char **)argv, "wA");
    }

    // height of Matrix A
    if (checkCmdLineFlag(argc, (const char **)argv, "hA")) {
        dimsA.y = getCmdLineArgumentInt(argc, (const char **)argv, "hA");
    }

    // width of Matrix B
    if (checkCmdLineFlag(argc, (const char **)argv, "wB")) {
        dimsB.x = getCmdLineArgumentInt(argc, (const char **)argv, "wB");
    }

    // height of Matrix B
    if (checkCmdLineFlag(argc, (const char **)argv, "hB")) {
        dimsB.y = getCmdLineArgumentInt(argc, (const char **)argv, "hB");
    }

    // 相乘要求 A 的列数等于 B 的行数，也就是点积长度一致。自定义行数、列数与点积长度都应是 16 的正整数倍。
    if (dimsA.x != dimsB.y) {
        printf("Error: outer matrix dimensions must be equal. (%d != %d)\n", dimsA.x, dimsB.y);
        exit(EXIT_FAILURE);
    }

    kernels selected_kernel = AsyncCopyMultiStageLargeChunk;

    // kernel to run - default (AsyncCopyMultiStageLargeChunk == 0)
    if (checkCmdLineFlag(argc, (const char **)argv, "kernel")) {
        int kernel_number = getCmdLineArgumentInt(argc, (const char **)argv, "kernel");
        // 实际有 0～7 八个合法编号。原版只检查了上界，且报错文字漏写 7。传负数可能使 kernelNames 下标越界。
        if (kernel_number < 8) {
            selected_kernel = (kernels)kernel_number;
        }
        else {
            printf("Error: kernel number should be between 0 to 6, you have entered "
                   "%d\n",
                   kernel_number);
            exit(EXIT_FAILURE);
        }
    }

    // 运行门槛是计算能力 7.0。T400 为 7.5，可以运行。其中 5 号在本次编译中使用普通加载和共享存储。
    // 针对 compute_80 生成的 PTX 才在 5 号中观察到 cp.async。比较两份编译结果的方法见 notes/knowledge.md。
    int major = 0;
    checkCudaErrors(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    if (major < 7) {
        printf("globalToShmemAsyncCopy requires SM 7.0 or higher.  Exiting...\n");
        exit(EXIT_WAIVED);
    }

    printf("MatrixA(%d,%d), MatrixB(%d,%d)\n", dimsA.x, dimsA.y, dimsB.x, dimsB.y);

    // 调用返回 EXIT_SUCCESS 或 EXIT_FAILURE，main 将校验结论作为进程退出状态。
    int matrix_result = MatrixMultiply(argc, argv, dimsA, dimsB, selected_kernel);

    exit(matrix_result);
}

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

#include <cooperative_groups.h>

namespace cg = cooperative_groups;

///////////////////////////////////////////////////////////////////////////////
// On G80-class hardware 24-bit multiplication takes 4 clocks per warp
// (the same as for floating point  multiplication and addition),
// whereas full 32-bit multiplication takes 16 clocks per warp.
// So if integer multiplication operands are  guaranteed to fit into 24 bits
// (always lie within [-8M, 8M - 1] range in signed case),
// explicit 24-bit multiplication is preferred for performance.
///////////////////////////////////////////////////////////////////////////////
// 上面的时钟数针对早期 G80。这里 IMUL 只用于算行首，默认参数下可直接按 4096 × vec 来读。
// __mul24 使用两个操作数的低 24 位做有符号乘法。扩大数据规模时要重新检查操作数与结果的范围。
#define IMUL(a, b) __mul24(a, b)

///////////////////////////////////////////////////////////////////////////////
// Calculate scalar products of VectorN vectors of ElementN elements on GPU
// Parameters restrictions:
// 1) ElementN is strongly preferred to be a multiple of warp size to
//    meet alignment constraints of memory coalescing.
// 2) ACCUM_N must be a power of two.
///////////////////////////////////////////////////////////////////////////////
/*
 * 从 scalarProd.cu 的 scalarProdGPU<<<128, 256>>> 进来。先分清三层循环各自在数什么。
 *
 *   vec     选哪一对向量       每次加 gridDim.x  = 128 个块
 *   iAccum  写共享数组的哪一格   每次加 blockDim.x = 256 个线程
 *   pos     取 A、B 的哪一项    每次加 ACCUM_N    = 1024 个累加位置
 *
 * 一行 4096 个乘积先分到 1024 个位置，每格加 4 项。256 个线程各填 4 格，
 * 所以每个线程每行算 4 × 4 = 16 个乘积。最后整个块把 1024 个局部和合成一个点积。
 */
#define ACCUM_N 1024
__global__ void scalarProdGPU(float *d_C, float *d_A, float *d_B, int vectorN, int elementN)
{
    // Handle to thread block group
    // cta 包含当前块的全部线程。下文 cg::sync(cta) 的等待范围也只到这个块。
    cg::thread_block cta = cg::this_thread_block();
    // Accumulators cache
    // 每个块各有一份 1024 × sizeof(float) = 4 KiB 的静态共享内存，处理下一行时复用。
    __shared__ float accumResult[ACCUM_N];

    ////////////////////////////////////////////////////////////////////////////
    // Cycle through every pair of vectors,
    // taking into account that vector counts can be different
    // from total number of thread blocks
    ////////////////////////////////////////////////////////////////////////////
    // 同一块的线程使用相同的 vec。块 0 处理行 0、128，块 1 处理行 1、129，块 127 处理行 127、255。
    // 以块 1 为例，第三次 vec = 257 已越过上界 256，整个块退出循环。
    for (int vec = blockIdx.x; vec < vectorN; vec += gridDim.x) {
        // 行、列下标都从 0 开始。行 vec、列 j 在两个数组中的元素下标都是 vec × elementN + j。
        // 行 1 的范围为 [4096, 8192)，最后一项为 8191。vectorEnd 指向下一行的起点。
        int vectorBase = IMUL(elementN, vec);
        int vectorEnd  = vectorBase + elementN;

        ////////////////////////////////////////////////////////////////////////
        // Each accumulator cycles through vectors with
        // stride equal to number of total number of accumulators ACCUM_N
        // At this stage ACCUM_N is only preferred be a multiple of warp size
        // to meet memory coalescing alignment constraints.
        ////////////////////////////////////////////////////////////////////////
        /*
         * 固定块 1、线程 T37（threadIdx.x = 37）、行 1。T37 每次给 iAccum 加 256。
         * 表中每个 pos 都要从 A 和 B 各读一个 float，把乘积累加到这一格的 sum 里。
         *
         *   iAccum     pos 第 1 次    第 2 次    第 3 次    第 4 次
         *       37          4133       5157       6181       7205
         *      293          4389       5413       6437       7461
         *      549          4645       5669       6693       7717
         *      805          4901       5925       6949       7973
         *
         * 横着读一行，每次 pos 加 1024。第 5 次会超出本行，所以写出这一格。
         * 竖着看第一列，37 + 4 × 256 = 1061 已超出共享数组，所以 T37 一共填 4 格。
         * 下面用便于手算的输入跟踪数值。设第 v 行的 A 全为 v + 1、B 全为 1，行 1 每个乘积都是 2。
         */
        for (int iAccum = threadIdx.x; iAccum < ACCUM_N; iAccum += blockDim.x) {
            // sum 是线程私有的。写完位置 37，换到 293 时从 0 重新开始，前一个 8 留在共享内存里。
            float sum = 0;

            // 位置 37 从 4096 + 37 = 4133 起步。单看 T37 每次跳 1024，按同一条读指令看，
            // 同一 warp 的 T32～T63 依次读 4128～4159，下一次读 5152～5183，有利于合并访存。
            for (int pos = vectorBase + iAccum; pos < vectorEnd; pos += ACCUM_N)
                sum += d_A[pos] * d_B[pos];

            // 行 1 每格有 4 个 2×1，T37 写出四个 8。原例使用随机输入，各格的值通常会不同。
            // 每格都有唯一的写入线程，例如 293 % 256 = 37。若这一格没有有效输入，也会写入 0。
            accumResult[iAccum] = sum;
        }

        ////////////////////////////////////////////////////////////////////////
        // Perform tree-like reduction of accumulators' results.
        // ACCUM_N has to be power of two at this stage
        ////////////////////////////////////////////////////////////////////////
        /*
         * 每轮把后半段加到前半段，stride 从 512 一直减半到 1。1024 是 2 的幂，
         * 每次都能两两配对。用上面的行 1 跟踪 T37 和其他线程怎样交接。
         *
         *   stride   执行线程    共享内存中的加法                         写回值
         *      512      T37      [37] += [549]， [293] += [805]          16、16
         *      256      T37      [37] += [293]                          32
         *      128      T37      [37] += [165]                          64
         *       64      T37      [37] += [101]                         128
         *       32      T5       [5]  += [37]                          256
         *
         * stride = 32 时，T37 的起始下标已经超过 31，T5 通过 5 + 32 读走它的局部和。
         * 接着 T5 在步长 16、8 时继续累加，步长 4 时 T1 读位置 5，步长 1 时 T0 读位置 1。
         */
        for (int stride = ACCUM_N / 2; stride > 0; stride >>= 1) {
            // 第一次等 1024 格全部填完，以后每次等上一轮写回完成。例如 T5 必须等 T37 写完 128。
            // 即使某个线程这轮没有加法可做，它也要和全块一起到达这里。
            cg::sync(cta);

            // 第一轮有 512 次加法，每个线程做两次。第二轮每人一次，后续只有前 stride 个线程做加法。
            for (int iAccum = threadIdx.x; iAccum < stride; iAccum += blockDim.x)
                accumResult[iAccum] += accumResult[stride + iAccum];
        }

        // 最后一轮 T0 还要读位置 1。全块先等它读完并写好位置 0，T1 才能在下一行复用位置 1。
        cg::sync(cta);

        // 位置 0 的读出和下一行对它的覆盖都由 T0 负责。每个 vec 只归一个块，无需跨块再求和。
        // 对照输入下，块 1 先写 C[1] = 4096 × 2 = 8192，再处理行 129，写 C[129] = 4096 × 130 = 532480。
        if (threadIdx.x == 0)
            d_C[vec] = accumResult[0];
    }
}

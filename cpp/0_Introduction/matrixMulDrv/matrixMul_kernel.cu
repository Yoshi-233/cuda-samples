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

/* Matrix multiplication: C = A * B.
 * Device code.
 */

#ifndef _MATRIXMUL_KERNEL_H_
#define _MATRIXMUL_KERNEL_H_

#include <stdio.h>

// AS(ty, k) 就是 As[ty][k]，BS(k, tx) 就是 Bs[k][tx]。第一个下标是行，第二个下标是列。
#define AS(i, j) As[i][j]
#define BS(i, j) Bs[i][j]

////////////////////////////////////////////////////////////////////////////////
//! Matrix multiplication on the device: C = A * B
//! wA is A's width and wB is B's width
////////////////////////////////////////////////////////////////////////////////
/*
 * 从文件末尾的 matrixMul_bs32_64bit 进入 matrixMul<32, size_t>。可配合仓库中的离线图
 * notes/diagrams/matrixMulDrv.html 阅读。矩阵位置写成 [行][列]，块和线程坐标写成 (x, y)，均从 0 开始。
 *
 * 先回忆最普通的矩阵乘法。固定输出行 row 和列 col，沿点积方向取 p = 0 ... wA - 1。
 * 每一步取 A[row][p] 和 B[p][col] 相乘并累加。这里 A、B、C 在显存里都是按行连续存放的一维数组。
 * 若 A 为 192 × 128，B 为 128 × 128，则每个 C 元素有 128 项乘积。一个线程负责完整的一个点积。
 *
 * 再把 128 项拆成四轮，每轮 32 项。用 t 表示从 0 开始的轮号，p = t * block_size + k。
 * 一个块负责 C 的一个 32 × 32 区域。每轮 A 取块行 by、块列 t，B 取块行 t、块列 bx。
 * 这两个输入块的乘积贡献给同一个输出块。外层循环移动输入位置，输出位置始终不变。
 */
template <int block_size, typename size_type>
__device__ void matrixMul(float *C, float *A, float *B, size_type wA, size_type wB)
{
    // Block index
    // 跟踪块 (1, 1)，它负责 C 的行 32～63、列 32～63。所有线程使用相同的 bx、by。
    size_type bx = blockIdx.x;
    size_type by = blockIdx.y;

    // Thread index
    // 要算 C[39][35]，列 35 对应 tx = 35 % 32 = 3，行 39 对应 ty = 39 % 32 = 7。
    // 从线程反推元素时，row = by * block_size + ty，col = bx * block_size + tx。
    size_type tx = threadIdx.x;
    size_type ty = threadIdx.y;

    // Index of the first sub-matrix of A processed by the block
    // aBegin 是本块第一轮 A 子矩阵左上角的元素下标。A[32][0] 对应 32 × 128 = 4096。
    // 同一块内的线程要再加自己的行列偏移。下面对 float 指针做下标运算，单位是元素，不能再乘 4。
    size_type aBegin = wA * block_size * by;

    // Index of the last sub-matrix of A processed by the block
    // aEnd = 4223 对应 A[32][127]，是循环上界。按 32 递增时，最后一次真正用到的起点是 4192。
    size_type aEnd = aBegin + wA - 1;

    // Step size used to iterate through the sub-matrices of A
    // 在同一行向右移动一个小块，越过 32 列，地址增加 32 个 float。
    size_type aStep = block_size;

    // Index of the first sub-matrix of B processed by the block
    // B 从第 0 行开始，列起点由 bx 决定。bx = 1 时从 B[0][32] 开始，只有 bx = 0 时才从 B[0][0] 开始。
    size_type bBegin = block_size * bx;

    // Step size used to iterate through the sub-matrices of B
    // 在同一列向下移动一个小块，越过 32 个整行，地址增加 32 × 128 = 4096 个 float。
    size_type bStep = block_size * wB;

    // Csub is used to store the element of the block sub-matrix
    // that is computed by the thread
    // Csub 是当前线程自己的累加器，放在外层循环前只清零一次。原例每轮增加约 0.32，四轮合计约 1.28。
    float Csub = 0;

    // Loop over all the sub-matrices of A and B
    // required to compute the block sub-matrix
    /*
     * 块 (1, 1) 的四轮位置。a 和 b 都指向本轮子矩阵左上角。最后一列给出线程 (3, 7) 正在累加的项。
     *
     *   t      a     A 的左上角       b     B 的左上角      A[39][p] × B[p][35] 中的 p
     *   0    4096    A[32][0]        32    B[0][32]                 0～31
     *   1    4128    A[32][32]     4128    B[32][32]               32～63
     *   2    4160    A[32][64]     8224    B[64][32]               64～95
     *   3    4192    A[32][96]    12320    B[96][32]               96～127
     *
     * 下一次 a = 4224，超过 aEnd。每一轮都用相同的 tx、ty 在新输入块中取数。
     */
    for (size_type a = aBegin, b = bBegin; a <= aEnd; a += aStep, b += bStep) {
        // Declaration of the shared memory array As used to
        // store the sub-matrix of A
        // block_size 是模板常量。两张表按块分配，同一块的 1024 个线程共享，别的块有自己的表。
        // 两表共占 2 × 32 × 32 × 4 = 8192 字节静态共享内存。每轮复用，未引用启动时额外申请的动态区。
        __shared__ float As[block_size][block_size];

        // Declaration of the shared memory array Bs used to
        // store the sub-matrix of B
        __shared__ float Bs[block_size][block_size];

        // Load the matrices from device memory
        // to shared memory; each thread loads
        // one element of each matrix
        // 每个线程从 A、B 各搬一个数，分别写入 As[ty][tx] 和 Bs[ty][tx]。块内没有两个线程写同一个格子。
        // 第一轮，线程 (3, 7) 把 A[4096 + 7 × 128 + 3] 即 A[39][3] 搬入 As[7][3]，
        // 把 B[32 + 7 × 128 + 3] 即 B[7][35] 搬入 Bs[7][3]。这两个数的点积下标不同，不能直接配对。
        AS(ty, tx) = A[a + wA * ty + tx];
        BS(ty, tx) = B[b + wB * ty + tx];

        // Synchronize to make sure the matrices are loaded
        // 第一道屏障保护“本轮写完再读”。本块所有线程到达后，才能读取别的线程刚放进共享内存的数。
        // 各线程不必同时完成加载。屏障保证它们进入乘加阶段时，两张表都已填好。
        __syncthreads();

        // Multiply the two matrices together;
        // each thread computes one element
        // of the block sub-matrix
        /*
         * 固定 As 的行 ty，让列 k 变化。固定 Bs 的列 tx，让行 k 变化。
         * As 的同一行供 32 个不同 tx 复用，Bs 的同一列供 32 个不同 ty 复用。
         * 每个线程沿 k 累加自己的点积，块内 1024 个线程各自负责不同的输出元素。
         *
         * 看第二轮 t = 1，取局部 k = 5，即全局 p = 32 + 5 = 37。
         *   线程 (5, 7) 将 A[39][37] 搬入 As[7][5]，显存中的元素下标为 5029。
         *   线程 (3, 5) 将 B[37][35] 搬入 Bs[5][3]，显存中的元素下标为 4771。
         *   线程 (3, 7) 读这两格，给自己的 Csub 加上 A[39][37] × B[37][35]。
         *
         * 对照实验只把上述两个输入设为 2 和 3，其余全为 0。线程 (3, 7) 本轮亲自搬入的两个数都是 0，
         * 却能通过共享内存读到 2 和 3。此时它的 Csub 变成 6，后两轮加的都是 0。
         * block_size 在编译时已知，允许编译器展开下面的循环。展开后仍要把各项累加到同一份 Csub。
         */
#pragma unroll

        for (size_type k = 0; k < block_size; ++k)
            Csub += AS(ty, k) * BS(k, tx);

        // Synchronize to make sure that the preceding
        // computation is done before loading two new
        // sub-matrices of A and B in the next iteration
        // 第二道屏障保护“本轮读完再覆盖”。下一轮的 a、b 会变，写入的 As[ty][tx] 和 Bs[ty][tx] 却没变。
        // 若线程 (3, 5) 提前写入下一轮的 Bs[5][3]，还在当前轮的线程 (3, 7) 就可能读到错误的乘数。
        __syncthreads();
    }

    // Write the block sub-matrix to device memory;
    // each thread writes one element
    // WC == WB，所以 C 每行也有 wB 个元素。块 (1, 1) 的左上角是 C[32][32]，c = 4128。
    // 线程 (3, 7) 最后写入 4128 + 128 × 7 + 3 = 5027，等于 39 × 128 + 35，距 d_C 首地址 20108 字节。
    // 原例在这里写入约 1.28。对照实验中全矩阵只有这一项是 6。四轮结束后每个线程只写一次，互不冲突。
    size_type c         = wB * block_size * by + block_size * bx;
    C[c + wB * ty + tx] = Csub;
}

// C wrappers around our template kernel
// 这三个 __global__ 函数是主机可启动的入口，extern "C" 保留可供 cuModuleGetFunction 查找的符号名。
// 它们分别调用同一 __device__ 模板的三个实例。64bit 对应本次构建中的 size_t，矩阵元素仍为 float。
// 主机传入的块形状必须与选中的模板匹配。例如选中 bs32 时，两个方向都要有 32 个线程才能填满两张表。
extern "C" __global__ void matrixMul_bs8_64bit(float *C, float *A, float *B, size_t wA, size_t wB)
{
    matrixMul<8, size_t>(C, A, B, wA, wB);
}
extern "C" __global__ void matrixMul_bs16_64bit(float *C, float *A, float *B, size_t wA, size_t wB)
{
    matrixMul<16, size_t>(C, A, B, wA, wB);
}
extern "C" __global__ void matrixMul_bs32_64bit(float *C, float *A, float *B, size_t wA, size_t wB)
{
    matrixMul<32, size_t>(C, A, B, wA, wB);
}

#endif // #ifndef _MATRIXMUL_KERNEL_H_

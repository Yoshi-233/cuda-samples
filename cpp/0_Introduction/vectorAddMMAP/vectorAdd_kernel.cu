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

/* Vector addition: C = A + B.
 *
 * This sample is a very basic sample that implements element by element
 * vector addition. It is the same as the sample illustrating Chapter 3
 * of the programming guide with some additions like error checking.
 *
 */

// Device code
/*
 * 入口和上一例 vectorAddDrv 相同。主机端已经把多段物理显存映射到连续的虚拟地址，
 * 所以 A、B、C 各自只需一个首地址。GPU 按虚拟地址找到对应的物理存储，线程照常用下标访问。
 *
 * 假设把 N 增大到 1048576，每个向量恰好 4 MiB，每段 2 MiB 可存放 524288 个 float。
 * 两个紧邻的元素就会跨段。块号、线程号、元素下标均从 0 开始。
 *
 *   blockIdx.x   threadIdx.x     i        距 A 首地址的字节偏移      对应的物理分配
 *       2047          255       524287       2097148                 第一段最后 4 字节
 *       2048            0       524288       2097152                 第二段最初 4 字节
 *
 * 在同一张 T400 上用临时副本分两次分配并映射，这两个元素均通过校验。若在满足互访条件的双卡上
 * 把两段分别放到 GPU 0 和 GPU 1，GPU 0 上第 2048 号块的 0 号线程将访问 GPU 1 的显存。双卡情形是推算。
 */
extern "C" __global__ void VecAdd_kernel(const float *A, const float *B, float *C, int N)
{
    // 回到原样例，N = 50000。最后一块编号 195，线程 79 的 i = 195 × 256 + 79 = 49999。
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    // 线程 79 从 A、B 各自首地址后 199996 字节处读取一个 float，把和写到 C 的相同偏移。
    // 本次单卡回读到 A[49999] ≈ 0.649626732，B[49999] ≈ 0.307642996，C[49999] ≈ 0.957269728。
    // 线程 80 的 i = 50000。虽然映射区还有空间，但有效数据已经结束，剩下的 176 个线程均跳过。
    if (i < N)
        C[i] = A[i] + B[i];
}

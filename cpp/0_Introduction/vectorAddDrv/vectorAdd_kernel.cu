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
 * 对照 vectorAddDrv.cpp 里的 cuModuleGetFunction。extern "C" 让驱动能按 "VecAdd_kernel" 查找入口。
 * 主机端的 args 传参和正确打包的 extra 传参最终都要匹配下面四个形参的顺序、大小和对齐要求。
 * 在本例的 64 位环境中，A、B、C 分别取自参数区的字节偏移 0、8、16，N 从偏移 24 取 4 字节。
 * GPU 线程直接使用这三个设备地址和整数 50000，无需解析主机端的 args 或 extra 配置数组。
 */
extern "C" __global__ void VecAdd_kernel(const float *A, const float *B, float *C, int N)
{
    // 196 个块，每块 256 个线程。最后一块编号 195，线程 79 的 i = 195 × 256 + 79 = 49999。
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    // i 以 float 为单位。线程 79 从 A、B 首地址各偏移 49999 × 4 = 199996 字节读数，
    // 把和写到 C 的同一偏移。这里的偏移定位数组元素，和主机端打包参数时的 offset 用途不同。
    // 同一块的线程 80 得到 i = 50000，和后面的 175 个线程一起跳过读写。
    if (i < N)
        C[i] = A[i] + B[i];
}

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

////////////////////////////////////////////////////////////////////////////
// Calculate scalar products of VectorN vectors of ElementN elements on CPU.
// Straight accumulation in double precision.
////////////////////////////////////////////////////////////////////////////
// 与 scalarProd.cu 中的声明使用相同的 C 链接方式。main 传入主机端的 h_C_CPU、h_A、h_B。
// 读这一版可以先把点积公式和数组下标对上，再去 scalarProd_kernel.cuh 看同一行如何分给 256 个线程。
extern "C" void scalarProdCPU(float *h_C, float *h_A, float *h_B, int vectorN, int elementN)
{
    // 每次循环完整处理一对向量。默认 vec 依次取 0～255，每一轮只产生一个标量。
    for (int vec = 0; vec < vectorN; vec++) {
        // 下标从 0 开始。行 1、列 37 对应下标 1 × 4096 + 37 = 4133，两个输入都用同一个下标。
        int vectorBase = elementN * vec;
        int vectorEnd  = vectorBase + elementN;

        // 每换一行都清零。乘法的两个操作数是 float，乘积加入 double 累加器，整行算完再转回 float。
        double sum = 0;

        // 行 1 按 4096、4097、…、8191 顺序逐项相加。GPU 上的 T37 只处理其中 16 项。
        for (int pos = vectorBase; pos < vectorEnd; pos++)
            sum += h_A[pos] * h_B[pos];

        // 例如行 1 的 A 全为 2、B 全为 1 时，h_C[1] = 4096 × 2 = 8192。
        h_C[vec] = (float)sum;
    }
}

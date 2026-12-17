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


////////////////////////////////////////////////////////////////////////////////
// export C interface
extern "C" void computeGold(float *, const float *, const float *, unsigned int, unsigned int, unsigned int);

////////////////////////////////////////////////////////////////////////////////
//! Compute reference data set
//! C = A * B
//! @param C          reference data, computed but preallocated
//! @param A          matrix A as provided to device
//! @param B          matrix B as provided to device
//! @param hA         height of matrix A
//! @param wB         width of matrix B
////////////////////////////////////////////////////////////////////////////////
// main 已分配好主机上的 reference 数组，作为这里的 C 传入。读取的 A、B 与拷入 GPU 的输入相同。
// 外层两重循环枚举 192 × 128 个输出。GPU 会把这一对行列下标分给一个线程，CPU 在这里依次计算。
// 以块 (1, 1) 的线程 (3, 7) 为例，行 i = 1 × 32 + 7 = 39，列 j = 1 × 32 + 3 = 35。
void computeGold(float *C, const float *A, const float *B, unsigned int hA, unsigned int wA, unsigned int wB)
{
    for (unsigned int i = 0; i < hA; ++i)
        for (unsigned int j = 0; j < wB; ++j) {
            // 每个输出重新清零一次。这里把两个 float 输入分别转为 double 后做乘加，最后才转回 float。
            // 对照 sm75/matrixMul_bs32_32bit.sass，可看到本次 GPU 的 FFMA 用单精度逐项累加。
            double sum = 0;

            // CPU 的 k 直接走 0 到 127，相当于 GPU 的全局点积下标 p = 32 × 轮号 + 块内 k。
            // 例如 CPU 的 k = 37，对应 GPU 第二轮的 k = 5。可在同目录 matrixMulDynlinkJIT.html 对照。
            for (unsigned int k = 0; k < wA; ++k) {
                // A[39][37] → A[39 × 128 + 37] = A[5029]，k 增 1 时沿这一行向右走 1 个 float。
                double a = A[i * wA + k];
                // B[37][35] → B[37 × 128 + 35] = B[4771]，k 增 1 时沿这一列向下走 128 个 float。
                double b = B[k * wB + j];
                sum += a * b;
            }

            // 本例写入 reference[5027] 的值约为 26.44959259。回到 main 后，会对全部 24576 个输出求均方误差。
            C[i * wB + j] = (float)sum;
        }
}

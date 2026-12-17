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

#ifndef _MATRIXMUL_H_
#define _MATRIXMUL_H_

// Matrix dimensions
// (chosen as multiples of the thread block size for simplicity)
/*
 * 回到 matrixMulDrv.cpp 的 runTest 看这些宏的使用位置。预处理器把 WA 展开为 (4 * block_size)，
 * 其中 block_size 取的是 initCUDA 写回的局部变量。尺寸要等主机端选好核函数后才确定。
 *
 * W 是宽度（列数），H 是高度（行数）。本次 T400 选中边长 32。下表按“行数 × 列数”书写。
 *   A   HA × WA = 192 × 128      分成 6 行、4 列小块
 *   B   HB × WB = 128 × 128      分成 4 行、4 列小块
 *   C   HC × WC = 192 × 128      分成 6 行、4 列小块
 *
 * A 每行有 WA 个数，B 每列有 HB 个数。要逐项配对，必须有 WA == HB。
 * 每选 A 的一行、B 的一列，就能算出 C 的一项，因此 HC == HA，WC == WB。
 * 如果改选边长 16，A 和 C 都变成 96 × 64，B 变成 64 × 64。块数和点积的分段数仍然相同。
 * 本例的三个维度都是块边长的整数倍。若换成任意尺寸，还要处理不完整的边缘块和最后一段点积。
 */
#define WA (4 * block_size) // Matrix A width
#define HA (6 * block_size) // Matrix A height
#define WB (4 * block_size) // Matrix B width
#define HB WA               // Matrix B height
#define WC WB               // Matrix C width
#define HC HA               // Matrix C height

#endif // _MATRIXMUL_H_

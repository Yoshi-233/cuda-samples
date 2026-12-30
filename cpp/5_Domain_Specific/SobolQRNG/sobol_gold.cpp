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
 * Portions Copyright (c) 2009 Mike Giles, Oxford University. All rights
 * reserved.
 * Portions Copyright (c) 2008 Frances Y. Kuo and Stephen Joe. All rights
 * reserved.
 *
 * Sobol Quasi-random Number Generator example
 *
 * Based on CUDA code submitted by Mike Giles, Oxford University, United Kingdom
 * http://people.maths.ox.ac.uk/~gilesm/
 *
 * and C code developed by Stephen Joe, University of Waikato, New Zealand
 * and Frances Kuo, University of New South Wales, Australia
 * http://web.maths.unsw.edu.au/~fkuo/sobol/
 *
 * For theoretical background see:
 *
 * P. Bratley and B.L. Fox.
 * Implementing Sobol's quasirandom sequence generator
 * http://portal.acm.org/citation.cfm?id=42288
 * ACM Trans. on Math. Software, 14(1):88-100, 1988
 *
 * S. Joe and F. Kuo.
 * Remark on algorithm 659: implementing Sobol's quasirandom sequence generator.
 * http://portal.acm.org/citation.cfm?id=641879
 * ACM Trans. on Math. Software, 29(1):49-57, 2003
 */

#include "sobol_gold.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sobol.h"
#include "sobol_primitives.h"

#define k_2powneg32 2.3283064E-10F

// Windows does not provide ffs (find first set) so here is a
// fairly simple implementation.
// WIN32 is defined on 32 and 64 bit Windows
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
int ffs(const unsigned int &i)
{
    unsigned int v = i;
    unsigned int count;

    if (!v) {
        count = 0;
    }
    else {
        count = 2;

        if ((v & 0xffff) == 0) {
            v >>= 16;
            count += 16;
        }

        if ((v & 0xff) == 0) {
            v >>= 8;
            count += 8;
        }

        if ((v & 0xf) == 0) {
            v >>= 4;
            count += 4;
        }

        if ((v & 0x3) == 0) {
            v >>= 2;
            count += 2;
        }

        count -= v & 0x1;
    }

    return count;
}
#endif

// Create the direction numbers, based on the primitive polynomials.
// 一维一行，每行有 32 个方向数。第 0 维依次为 0x80000000、0x40000000、0x20000000……
// 按 2 的负 32 次方缩放后分别对应 1/2、1/4、1/8。后面的维度从数据表取各自的初值。
void initSobolDirectionVectors(int n_dimensions, unsigned int *directions)
{
    unsigned int *v = directions;

    for (int dim = 0; dim < n_dimensions; dim++) {
        // First dimension is a special case
        if (dim == 0) {
            for (int i = 0; i < n_directions; i++) {
                // All m's are 1
                v[i] = 1 << (31 - i);
            }
        }
        else {
            // 例取 dim=2，即表中编号 3 的维度，degree=2、m={1,3}。
            // 前两项为 1 左移 31 位和 3 左移 30 位，即 0x80000000 与 0xc0000000。
            int d = sobol_primitives[dim].degree;

            // The first direction numbers (up to the degree of the polynomial)
            // are simply v[i] = m[i] / 2^i (stored in Q0.32 format)
            for (int i = 0; i < d; i++) {
                v[i] = sobol_primitives[dim].m[i] << (31 - i);
            }

            // The remaining direction numbers are computed as described in
            // the Bratley and Fox paper.
            // v[i] = a[1]v[i-1] ^ a[2]v[i-2] ^ ... ^ a[v-1]v[i-d+1] ^ v[i-d] ^
            // v[i-d]/2^d
            // 初值只给出前 d 项，其余项由前面已有的方向数递推。下一维的起始指针一次跳过 32 项。
            for (int i = d; i < n_directions; i++) {
                // First do the v[i-d] ^ v[i-d]/2^d part
                v[i] = v[i - d] ^ (v[i - d] >> d);

                // Now do the a[1]v[i-1] ^ a[2]v[i-2] ^ ... part
                // Note that the coefficients a[] are zero or one and for compactness in
                // the input tables they are stored as bits of a single integer. To
                // extract the relevant bit we use right shift and mask with 1.
                // For example, for a 10 degree polynomial there are ten useful bits in
                // a, so to get a[2] we need to right shift 7 times (to get the 8th bit
                // into the LSB) and then mask with 1.
                for (int j = 1; j < d; j++) {
                    v[i] ^= (((sobol_primitives[dim].a >> (d - 1 - j)) & 1) * v[i - j]);
                }
            }
        }

        v += n_directions;
    }
}

// Reference model for generating Sobol numbers on the host
// 先跟第 0 维。X 初始为 0，第 1 项翻转 v[0] 得 0.5，第 2 项再异或 v[1] 得 0.75，
// 第 3 项再异或 v[0] 得 0.25。每维重新从 0 开始，输出下标为 d*n_vectors+i。
void sobolCPU(int n_vectors, int n_dimensions, unsigned int *directions, float *output)
{
    unsigned int *v = directions;

    for (int d = 0; d < n_dimensions; d++) {
        unsigned int X = 0;
        // x[0] is zero (in all dimensions)
        output[n_vectors * d] = 0.0;

        for (int i = 1; i < n_vectors; i++) {
            // x[i] = x[i-1] ^ v[c]
            //  where c is the index of the rightmost zero bit in i
            //  minus 1 (since C arrays count from zero)
            // In the Bratley and Fox paper this is equation (**)
            // ffs 从最低位起返回首个 1 的位置，位置从 1 开始数。取反让它定位上一个编号的最低零位，
            // 再减 1 才成为 C 数组下标。例如 i=2 时上一个编号是二进制 01，此处选方向数下标 1。
            X ^= v[ffs(~(i - 1)) - 1];
            output[i + n_vectors * d] = (float)X * k_2powneg32;
        }

        v += n_directions;
    }
}

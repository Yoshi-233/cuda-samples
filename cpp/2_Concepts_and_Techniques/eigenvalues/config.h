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

/* Global configuration parameter */

#ifndef _CONFIG_H_
#define _CONFIG_H_

// should be power of two
// 大矩阵的三次启动都用 256 线程/块。分批加载一次最多读 256 行，2048 行需要 8 批。
// 在多值区间的分组阶段，256 还限制一组最终可展开的特征值总数。
#define MAX_THREADS_BLOCK 256

// 第一个常量是选择算法的阶数上限，第二个是单块启动的线程数及共享数组的容量。
// 例如 4 阶矩阵仍启动 512 个线程，第一轮只有线程 0 持有区间，线程 0～3 协作读取矩阵。
#define MAX_SMALL_MATRIX               512
#define MAX_THREADS_BLOCK_SMALL_MATRIX 512

// 接近零的端点会让相对容差变得极小。storeInterval 取这个绝对宽度与相对容差的较大者。
#define MIN_ABS_INTERVAL 5.0e-37

#endif // #ifndef _CONFIG_H_

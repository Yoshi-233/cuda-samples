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
 * 从 simpleDrvRuntime.cpp 的 cuModuleGetFunction 跳到这里，对照字符串 "VecAdd_kernel"。
 * extern "C" 让导出的入口使用 C 链接名，便于按原名查找。__global__ 表示这是 GPU 核函数。
 * CMake 在构建时用 nvcc -fatbin 打包它。主程序取得 CUfunction 句柄后才用 cuLaunchKernel 启动。
 *
 * 对照主机端的 void *args[] = {&d_A, &d_B, &d_C, &N}。
 * 启动时驱动取出 d_A、d_B、d_C 的设备地址值和整数 50000，按顺序传入 A、B、C、N。
 * A 和 B 只读，C 接收结果。三个数组都能用下标访问，线程无需解引用主机端的 args。
 */
extern "C" __global__ void VecAdd_kernel(const float *A, const float *B, float *C, int N)
{
    // 下标从 0 开始。196 个块编号为 0～195，每块 256 个线程编号为 0～255。
    // 最后一块的起点是 195 × 256 = 49920。线程 79 得到 49999，线程 80 得到 50000。
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    /*
     * 最后一块的线程 0～79 处理最后 80 个元素，80～255 共 176 个线程跳过下面的读写。
     * 以线程 79 为例，三个 float 数组的元素偏移都是 49999 × 4 = 199996 字节。
     * 读 A[49999] 和 B[49999]，相加后只写 C[49999]，刚好占用各数组的最后 4 字节。
     * 本次在 T400 上用临时副本回读到 0.649626732 + 0.307642996 ≈ 0.957269728。
     * 输入由 CPU 的 rand() 产生，换环境时具体数值可能不同。各线程独立写入，无须块内同步。
     *
     * 另用 nvcc -ptx 查看同一段代码时，可以找到两条 ld.global.f32、一条 add.f32 和一条
     * st.global.f32，分别对应两次读、一次加法和一次写。这是 PTX 虚拟指令层面的观察。
     */
    if (i < N)
        C[i] = A[i] + B[i];
}

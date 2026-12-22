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
 * Demonstration of inline PTX (assembly language) usage in CUDA kernels
 */

// System includes
#include <assert.h>
#include <stdio.h>

// CUDA runtime
#include <cuda_runtime.h>

// helper functions and utilities to work with CUDA
#include <helper_cuda.h>
#include <helper_functions.h>

/*
 * 先看 sequence_gpu 如何决定写入位置和写入值，再对照 sequence_cpu，最后看 main 的启动配置。
 * elemID 是整个数组的下标，决定写到哪儿。laneid 是当前线程在 warp 内的编号，决定写进去什么。
 * 同目录的 inlinePTX.html 可以固定一个数组下标，在每块 256 和 250 个线程之间切换。
 *
 * 例子中的下标从 0 开始。以一维块内的线程 100 为例，warp 0 包含线程 0～31，
 * warp 3 包含线程 96～127，所以线程 100 在自己的 warp 里排在 100 - 96 = 4 号位置。
 */
__global__ void sequence_gpu(int *d_ptr, int length)
{
    // 原例每块 256 个线程。块 1 的线程 7 负责 elemID = 1 × 256 + 7 = 263。
    int elemID = blockIdx.x * blockDim.x + threadIdx.x;

    // 共启动 1024 个线程，只有下标 0～999 有效。最后一个 warp 中只有前 8 个线程写入数组。
    if (elemID < length) {
        unsigned int laneid;
        // This command gets the lane ID within the current warp
        /*
         * 这条内联汇编从 PTX 的只读特殊寄存器 %laneid 取得本线程在 warp 中的位置，取值 0～31。
         *   mov.u32        按 32 位无符号整数传送数据，目的操作数在前，源操作数在后。
         *   %0             引用第 0 个操作数，即冒号后面绑定到 C++ 变量 laneid 的输出。
         *   %%laneid       模板里用 %% 表示一个字面量 %，交给 PTX 汇编器时就成了 %laneid。
         *   "=r"(laneid)   = 表示只写输出，r 要求 32 位整数寄存器，结果交给 C++ 变量 laneid。
         *                  指令直接读取特殊寄存器，所以没有额外的 C++ 输入操作数。
         *
         * 同一核函数在 T400 上的编译结果（CUDA 13.2，sm_75），寄存器号码可能随编译选项变化。
         *   PTX    mov.u32 %r6, %laneid;     将结果写入虚拟寄存器 %r6。
         *   SASS   S2R R5, SR_LANEID;        从特殊寄存器读到通用寄存器 R5。
         *   SASS   STG.E.SYS [R2], R5;       对应下面的数组赋值，按算出的全局内存地址写入 R5 的值。
         * %0 只是操作数占位符，不能据此推断最终使用哪一个寄存器。
         */
        asm("mov.u32 %0, %%laneid;" : "=r"(laneid));
        // 块 1 的线程 7 位于该块的第一个 warp，laneid = 7。写 d_ptr[263]，距数组起点 263 × 4 = 1052 字节。
        d_ptr[elemID] = laneid;
    }
}


void sequence_cpu(int *h_ptr, int length)
{
    /*
     * 每个块都从自己的 warp 0 开始分组。原例中 256 = 8 × 32，故全局下标和块内下标除以 32 的余数相同。
     * 例如下标 263，CPU 算 263 % 32 = 7，GPU 读的是块 1 中线程 7 的 laneid，结果一致。
     *
     * 在临时程序中只改启动参数，每块用 250 个线程，仍处理 1000 项。T400 实测如下。
     *   全局下标     块号    块内线程号    GPU 读取的 laneid    原 CPU 公式
     *     249          0         249              25                  25
     *     250          1           0               0                  26
     *     263          1          13              13                   7
     * 块 0 最后一个 warp 只有 26 个线程。块 1 的第一个线程另起一个 warp，从 lane 0 开始。
     * 若要支持任意一维块大小 B，CPU 可按 (elemID % B) % 32 先恢复块内下标，再算 warp 内位置。
     * 这里保留原例的校验公式。额外实验逐项统计了 750 处差异，原例的比较循环则在首个不匹配处停止。
     */
    for (int elemID = 0; elemID < length; elemID++) {
        h_ptr[elemID] = elemID % 32;
    }
}

int main(int argc, char **argv)
{
    printf("CUDA inline PTX assembler sample\n");

    const int N = 1000;

    int dev = findCudaDevice(argc, (const char **)argv);

    if (dev == -1) {
        return EXIT_FAILURE;
    }

    // 三个数组各存 1000 个 int，即 4000 字节。d_ptr 在 GPU 上，由核函数直接生成结果，无需先拷入输入。
    int *d_ptr;
    checkCudaErrors(cudaMalloc(&d_ptr, N * sizeof(int)));

    // h_ptr 在主机锁页内存中，存 CPU 计算的参考值。稍后的 h_d_ptr 存从 GPU 拷回的结果。
    int *h_ptr;
    checkCudaErrors(cudaMallocHost(&h_ptr, N * sizeof(int)));

    // 用整数除法向上取整，(1000 + 256 - 1) / 256 = 4 个块，每块 8 个 warp。
    // 最后一个块从下标 768 开始，线程 231 写 d_ptr[999] = 7，线程 232～255 被边界判断挡住。
    dim3 cudaBlockSize(256, 1, 1);
    dim3 cudaGridSize((N + cudaBlockSize.x - 1) / cudaBlockSize.x, 1, 1);
    sequence_gpu<<<cudaGridSize, cudaBlockSize>>>(d_ptr, N);
    // 先检查启动错误，再让 CPU 等待设备完成。若执行中发生错误，同步调用也可能返回错误码。
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());

    sequence_cpu(h_ptr, N);

    int *h_d_ptr;
    checkCudaErrors(cudaMallocHost(&h_d_ptr, N * sizeof(int)));
    checkCudaErrors(cudaMemcpy(h_d_ptr, d_ptr, N * sizeof(int), cudaMemcpyDeviceToHost));

    // 拷回后两个主机数组都可由 CPU 直接读取。原例数组的内容为 0～31 重复 31 轮，末尾再写 0～7。
    bool bValid = true;

    for (int i = 0; i < N && bValid; i++) {
        if (h_ptr[i] != h_d_ptr[i]) {
            bValid = false;
        }
    }

    printf("Test %s.\n", bValid ? "Successful" : "Failed");

    // 显存由 cudaFree 释放。两个 cudaMallocHost 分配的主机数组用 cudaFreeHost 释放。
    checkCudaErrors(cudaFree(d_ptr));
    checkCudaErrors(cudaFreeHost(h_ptr));
    checkCudaErrors(cudaFreeHost(h_d_ptr));

    return bValid ? EXIT_SUCCESS : EXIT_FAILURE;
}

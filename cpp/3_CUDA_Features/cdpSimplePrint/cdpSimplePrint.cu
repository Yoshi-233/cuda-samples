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

#include <cstdio>
#include <cstdlib>
#include <helper_cuda.h>
#include <helper_string.h>
#include <iostream>

////////////////////////////////////////////////////////////////////////////////
// Variable on the GPU used to generate unique identifiers of blocks.
////////////////////////////////////////////////////////////////////////////////
// 【从 main 的 <<<2, 2>>> 开始看】每个网格都从 blockIdx.x = 0 重新编号。
// 为了从整棵启动树中认出某个块，这里再给每块发一个全局唯一的编号，供这次演示打印。
__device__ int g_uids = 0;

////////////////////////////////////////////////////////////////////////////////
// Print a simple message to signal the block which is currently executing.
////////////////////////////////////////////////////////////////////////////////
// thread 和 parent_uid 是发起这次启动的父线程、父块的编号。threadIdx.x 则属于正在打印的子块。
__device__ void print_info(int depth, int thread, int uid, int parent_uid)
{
    // 每个块的两个线程都进函数，只有其中的线程 0 打印。因此数日志行数得到块数。
    if (threadIdx.x == 0) {
        if (depth == 0)
            printf("BLOCK %d launched by the host\n", uid);
        else {
            // 每深入一层多写三个字符，再以零结尾。第一层子块的 depth = 1，只缩进一格。
            char buffer[32];

            for (int i = 0; i < depth; ++i) {
                buffer[3 * i + 0] = '|';
                buffer[3 * i + 1] = ' ';
                buffer[3 * i + 2] = ' ';
            }

            buffer[3 * depth] = '\0';
            // 例如父块 0 的线程 1 启动两个子块。它们打印的 thread 都是 1，各自的 uid 不同。
            printf("%sBLOCK %d launched by thread %d of block %d\n", buffer, uid, thread, parent_uid);
        }
    }

    // 两个线程在这里会合后才返回。本块线程 1 也要等线程 0 调完 printf，其他块的打印顺序仍不确定。
    __syncthreads();
}

////////////////////////////////////////////////////////////////////////////////
// The kernel using CUDA dynamic parallelism.
//
// It generates a unique identifier for each block. Prints the information
// about that block. Finally, if the 'max_depth' has not been reached, the
// block launches new blocks directly from the GPU.
////////////////////////////////////////////////////////////////////////////////
// 【一层如何长出下一层】每个线程都有自己的 depth 副本。s_uid 则由同一块的两个线程共用。
__global__ void cdp_kernel(int max_depth, int depth, int thread, int parent_uid)
{
    // We create a unique ID per block. Thread 0 does that and shares the value
    // with the other threads.
    __shared__ int s_uid;

    if (threadIdx.x == 0) {
        // atomicAdd 返回加一前的值。一次只让本块的线程 0 领号，其他块也能安全地从同一个计数器领号。
        s_uid = atomicAdd(&g_uids, 1);
    }

    // 这一次同步保护 s_uid 的写后读。若线程 1 抢先读到旧值，传给下一层的父块号就可能出错。
    __syncthreads();

    // We print the ID of the block and information about its parent.
    // 到这里本块两个线程的 s_uid 一致。先输出本层，再决定要不要生成孩子。
    print_info(depth, thread, s_uid, parent_uid);

    // We launch new blocks if we haven't reached the max_depth yet.
    // 先递增再判断。默认 max_depth = 2，深度 0 打印后可以启动孩子，深度 1 打印后就返回。
    if (++depth >= max_depth) {
        return;
    }

    // 这里所有没到深度上限的线程都会执行启动语句。每个线程发起的是一整个网格，含 2 块 × 2 线程。
    // 跟踪 uid = 0 的线程 1，传给子网格的四个实参依次是 (2, 1, 1, 0)。
    // 最后一个参数复制 s_uid 的值。子块有自己的共享内存，没拿到父块共享变量的地址。
    // 在本次生成的 PTX 里能看到准备参数区、写四个 int、调用设备端启动入口这三个步骤。
    cdp_kernel<<<gridDim.x, blockDim.x>>>(max_depth, depth, threadIdx.x, s_uid);
}

////////////////////////////////////////////////////////////////////////////////
// Main entry point.
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    printf("starting Simple Print (CUDA Dynamic Parallelism)\n");

    // Parse a few command-line arguments.
    // 默认含根层共两层。想多看一层可传 -depth=3，预期打印 2 + 8 + 32 = 42 个块。
    int max_depth = 2;

    if (checkCmdLineFlag(argc, (const char **)argv, "help") || checkCmdLineFlag(argc, (const char **)argv, "h")) {
        printf("Usage: %s depth=<max_depth>\t(where max_depth is a value between 1 "
               "and 8).\n",
               argv[0]);
        exit(EXIT_SUCCESS);
    }

    if (checkCmdLineFlag(argc, (const char **)argv, "depth")) {
        max_depth = getCmdLineArgumentInt(argc, (const char **)argv, "depth");

        if (max_depth < 1 || max_depth > 8) {
            printf("depth parameter has to be between 1 and 8\n");
            exit(EXIT_FAILURE);
        }
    }

    // Find/set the device.
    int            device = -1;
    cudaDeviceProp deviceProp;
    device = findCudaDevice(argc, (const char **)argv);
    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, device));

    if (!(deviceProp.major > 3 || (deviceProp.major == 3 && deviceProp.minor >= 5))) {
        printf("GPU %d - %s  does not support CUDA Dynamic Parallelism\n Exiting.", device, deviceProp.name);
        exit(EXIT_WAIVED);
    }

    // Print a message describing what the sample does.
    printf("*********************************************************************"
           "******\n");
    printf("The CPU launches 2 blocks of 2 threads each. On the device each thread "
           "will\n");
    printf("launch 2 blocks of 2 threads each. The GPU we will do that "
           "recursively\n");
    printf("until it reaches max_depth=%d\n\n", max_depth);
    printf("In total 2");
    // 主机先算出预期块数，便于核对后面的真实输出。sum 的初值已经包括 CPU 启动的 2 个根块。
    int num_blocks = 2, sum = 2;

    for (int i = 1; i < max_depth; ++i) {
        // 每个父块有 2 个发起者，每个发起者再启动 2 个块，所以块数逐层乘 4。
        num_blocks *= 4;
        printf("+%d", num_blocks);
        sum += num_blocks;
    }

    printf("=%d blocks are launched!!! (%d from the GPU)\n", sum, sum - 2);
    printf("************************************************************************"
           "***\n\n");

    // Launch the kernel from the CPU.
    printf("Launching cdp_kernel() with CUDA Dynamic Parallelism:\n\n");
    // CPU 只发出这一次启动。默认根层 4 个线程又发出 4 次启动，合计 5 个网格、10 个块。
    cdp_kernel<<<2, 2>>>(max_depth, 0, 0, -1);
    // 先查启动时立即能发现的错误。此时不能推断子网格已经执行完。
    checkCudaErrors(cudaGetLastError());

    // Finalize.
    // 主机在此等待，包括根网格启动的后代。最后按缩进和父块号还原关系，别靠打印先后猜调度顺序。
    checkCudaErrors(cudaDeviceSynchronize());

    exit(EXIT_SUCCESS);
}

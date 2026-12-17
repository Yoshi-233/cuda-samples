/* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
 * Sums a large vector across every GPU in the system.
 *
 * The input is split into one slice per GPU, each with its own stream, so the H2D copy,
 * reduction kernel, and D2H copy run concurrently across devices. cub::BlockReduce reduces
 * within each thread block; the host then adds the per-block values into a per-GPU total and
 * combines those into the final sum, checked against a CPU reference. CUDA events time the
 * GPU phase.
 */

// System includes
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

// CUDA runtime
#include <cuda_runtime.h>

// CCCL / CUB block-wide reduction
#include <cub/cub.cuh>

// Everything one GPU needs: its slice of the input, its buffers, and its stream
/*
 * 从 main 开始读。CPU 上的 plan[i] 保存第 i 张卡的任务，dataN 以 float 元素为单位。
 * 顺着这张卡自己的 stream 看一次数据流，箭头两端的数组在 main 中分别申请。
 *
 *   CPU 锁页内存         GPU i 显存                      CPU 锁页内存
 *   h_Data   ──上传──►   d_Data ──块内求和──► d_Sum ──回传──► h_Sum_from_device
 *   dataN 个数           dataN 个数          32 个数          32 个数
 *
 * 双卡时例子中的数字均按源码推算。用浏览器打开同目录的 simpleMultiGPU.html，
 * 可以观察把等待操作移到提交循环里，会怎样影响另一张卡开始工作的时机。
 */
struct TGPUplan
{
    int          dataN;             // elements assigned to this GPU
    float       *h_Data;            // pinned input slice
    float       *d_Data;            // the slice, on the device
    float       *d_Sum;             // one partial sum per block
    float       *h_Sum_from_device; // those partial sums, copied back
    cudaStream_t stream;            // orders this GPU's copies and kernel
};

// Data configuration
// 所有卡合计 33554432 个 float，共 128 MiB。下面用两张卡各分到 64 MiB 来跟踪。
constexpr int DATA_N = 1048576 * 32;

// Reduction launch configuration
// 每张卡各启动一个网格，32 个块，每块 256 个线程。每张卡有 8192 个逻辑线程。
constexpr int BLOCK_N  = 32;  // thread blocks launched per GPU
constexpr int THREAD_N = 256; // threads per block

// Per-block reduction kernel.
// Threads walk the input in a grid-stride loop, then cub::BlockReduce combines their totals.
// Thread 0 writes one partial sum per block (BLOCK_N values total); the host
// adds those up to obtain this GPU's final sum.
__global__ static void reduceKernel(float *d_Result, const float *d_Input, int N)
{
    // using 给 CUB 的块内归约类型起别名。模板里的线程数 256 要和启动时的块大小对应。
    using BlockReduce = cub::BlockReduce<float, THREAD_N>;
    // TempStorage 是该类型定义的临时存储类型。每个块各有一份共享内存供本块线程协作。
    __shared__ typename BlockReduce::TempStorage temp_storage;

    // 看 GPU 0 的块 3、块内线程 5。下标从 0 开始，tid = 3 × 256 + 5 = 773。
    const int tid     = blockIdx.x * blockDim.x + threadIdx.x;
    // 一轮覆盖整个网格的 32 × 256 = 8192 个位置。每个线程各自维护一个局部和 sum。
    const int threadN = gridDim.x * blockDim.x;
    float     sum     = 0;

    /*
     * 网格跨步循环（grid-stride loop）。N 只算当前卡的 16777216 个输入。
     *   第 0 轮    线程 773 读 d_Input[773]，   线程 774 读 d_Input[774]。
     *   第 1 轮    线程 773 读 d_Input[8965]，  线程 774 读 d_Input[8966]。
     *   第 2047 轮 线程 773 读 d_Input[16769797]，再加 8192 就超出 N，结束循环。
     * 同一轮里相邻线程读连续地址，有利于合并访存。双卡时每个线程恰好累加 2048 项。
     * GPU 1 也从本地的下标 0 开始。传入的 d_Input 已经指向另一份数据，无须另加卡号偏移。
     */
    for (int pos = tid; pos < N; pos += threadN)
        sum += d_Input[pos];

    // Reduce the per-thread partial sums across the block (result valid in thread 0)
    // 256 个线程共同调用 Sum，每个线程交出自己的 sum。这个块共合并 256 × 2048 项。
    // 只有块内 0 号线程拿到有效的块总和，因此要在集体归约之后再判断 threadIdx.x。
    sum = BlockReduce(temp_storage).Sum(sum);

    // 块 3 的线程 5 贡献了数据，由同块线程 0 写 d_Result[3]。各块写不同位置，无需原子加。
    if (threadIdx.x == 0)
        d_Result[blockIdx.x] = sum;
}

int main()
{
    printf("Starting simpleMultiGPU\n");

    int deviceCount = 0;
    // 返回值是 CUDA 状态码，可见的设备数通过指针写入 deviceCount。
    cudaGetDeviceCount(&deviceCount);

    printf("CUDA-capable device count: %i\n", deviceCount);

    // This sample needs at least two GPUs to show work running on several devices at once
    // 单卡时这里会成功退出，后面的分配、求和和校验都没有执行。
    if (deviceCount < 2) {
        printf("Two or more CUDA-capable devices are required. Exiting.\n");
        return EXIT_SUCCESS;
    }

    printf("Generating input data...\n\n");

    // 两个 vector 按实际卡数创建。plan[i] 管理资源，h_SumGPU[i] 保存 CPU 汇总出的单卡结果。
    std::vector<TGPUplan> plan(deviceCount);
    std::vector<float>    h_SumGPU(deviceCount); // one result per GPU

    // Subdividing input data across GPUs
    // Get data sizes for each GPU
    // 这里只确定每张卡分到多少项。双卡时每张卡分到 33554432 / 2 = 16777216 项。
    for (int i = 0; i < deviceCount; i++) {
        plan[i].dataN = DATA_N / deviceCount;
    }

    // Take into account "odd" data sizes
    // 余下的元素给前几张卡各补一个。若有三张卡，三份依次为 11184811、11184811、11184810。
    for (int i = 0; i < DATA_N % deviceCount; i++) {
        plan[i].dataN++;
    }

    // Create streams for issuing GPU command asynchronously and allocate memory
    // (GPU and System page-locked)
    for (int i = 0; i < deviceCount; i++) {
        // 为当前 CPU 线程选卡。随后创建的流和分配的设备显存都属于 GPU i。
        cudaSetDevice(i);
        cudaStreamCreate(&plan[i].stream);

        // 双卡时每张卡的输入占 64 MiB。每块输出一个 float，d_Sum 只需 32 × 4 = 128 字节。
        cudaMalloc(&plan[i].d_Data, plan[i].dataN * sizeof(float));
        cudaMalloc(&plan[i].d_Sum, BLOCK_N * sizeof(float));
        // CPU 端也准备两个缓冲区。锁页内存让后面的主机与设备间拷贝可以异步进行。
        cudaMallocHost(&plan[i].h_Sum_from_device, BLOCK_N * sizeof(float));
        cudaMallocHost(&plan[i].h_Data, plan[i].dataN * sizeof(float));

        // 直接在各自的输入区生成 [0, 1] 内的随机数。转成 float 后再除，保留小数部分。
        for (int j = 0; j < plan[i].dataN; j++) {
            plan[i].h_Data[j] = (float)rand() / (float)RAND_MAX;
        }
    }

    // Start timing and compute on GPU(s)
    printf("Computing with %d GPUs...\n", deviceCount);
    // Time the multi-GPU work with CUDA events (recorded on device 0)
    // 上个循环结束时当前设备是最后一张卡。切回 GPU 0，在同一设备上创建计时所需的两个事件。
    cudaEvent_t start, stop;
    cudaSetDevice(0);
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    // 省略流参数表示记录在 GPU 0 的默认流。分配内存和生成随机输入都在计时之前。
    cudaEventRecord(start);

    // Queue every GPU's copy-in, kernel and copy-out before waiting on any of them,
    // so the devices run concurrently instead of one after another
    /*
     * 第一轮循环只提交任务。同一张卡的三个操作在同一条流里，严格按上传、计算、回传执行。
     * CPU 先给 GPU 0 排好三项工作，就可以切到 GPU 1 继续提交。cudaSetDevice 本身不会
     * 等上一张卡算完，各卡也无需互读显存，因此两张卡的工作有机会同时进行。
     */
    for (int i = 0; i < deviceCount; i++) {
        // & 表示 C++ 引用，gpu 是 plan[i] 的别名。启动核函数时，当前设备要与流所属设备一致。
        TGPUplan &gpu = plan[i];
        cudaSetDevice(i);

        // Copy input data from CPU
        // 双卡时每次上传本卡的 64 MiB 输入。同流中的核函数会等这次上传完成再读 d_Data。
        cudaMemcpyAsync(gpu.d_Data, gpu.h_Data, gpu.dataN * sizeof(float), cudaMemcpyHostToDevice, gpu.stream);

        // Launch Kernel
        // 进入 reduceKernel。d_Sum 接收 32 个块的部分和，d_Data 提供输入，dataN 是本卡元素数。
        reduceKernel<<<BLOCK_N, THREAD_N, 0, gpu.stream>>>(gpu.d_Sum, gpu.d_Data, gpu.dataN);

        // Read back GPU results
        // 排在核函数之后，只回传 128 字节。调用返回时 CPU 还不能假定这块主机内存已写完。
        cudaMemcpyAsync(gpu.h_Sum_from_device, gpu.d_Sum, BLOCK_N * sizeof(float), cudaMemcpyDeviceToHost, gpu.stream);
    }

    // Process GPU results
    // 第二轮才逐卡等待。如果在第一轮每次提交完就等待，GPU 1 要到 GPU 0 回传完才能收到任务。
    for (int i = 0; i < deviceCount; i++) {
        cudaSetDevice(i);

        // Wait for all operations to finish
        // CPU 等本卡流中的回传完成，保护下面对 h_Sum_from_device 的读取。其他卡可以继续工作。
        cudaStreamSynchronize(plan[i].stream);

        // Finalize GPU reduction for current subvector
        // 每换一张卡就把局部和清零。这个循环在 CPU 上执行，把本卡的 32 个数合成一个数。
        float sum = 0;

        for (int j = 0; j < BLOCK_N; j++) {
            sum += plan[i].h_Sum_from_device[j];
        }

        h_SumGPU[i] = sum;

        // Free up this GPU's resources. h_Data stays alive for the CPU check below.
        // 回传结果已用完，释放锁页结果区、两块显存和流。保留 h_Data 给最后的 CPU 校验。
        cudaFreeHost(plan[i].h_Sum_from_device);
        cudaFree(plan[i].d_Sum);
        cudaFree(plan[i].d_Data);
        cudaStreamDestroy(plan[i].stream);
    }

    float sumGPU = 0;

    // CPU 再跨卡求和。双卡时 sumGPU = h_SumGPU[0] + h_SumGPU[1]。
    for (int i = 0; i < deviceCount; i++) {
        sumGPU += h_SumGPU[i];
    }

    /*
     * stop 也记录在 GPU 0 的默认流。其他卡的完成由上面的逐流等待保证。
     * CPU 汇总和资源释放都发生在提交 stop 之前，可能拉长两次事件之间的时间。
     * 因此下面的毫秒数反映这一整段流程，不能当作单个 reduceKernel 的执行时间。
     */
    cudaSetDevice(0);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpuTime = 0;
    cudaEventElapsedTime(&gpuTime, start, stop);
    printf("  GPU Processing time: %f (ms)\n\n", gpuTime);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // Compute on Host CPU
    printf("Computing with Host CPU...\n\n");

    // CPU 用 double 顺序累加全部原始输入。GPU 路径使用 float，且加法顺序不同，可能有舍入差异。
    double sumCPU = 0;

    for (int i = 0; i < deviceCount; i++) {
        for (int j = 0; j < plan[i].dataN; j++) {
            sumCPU += plan[i].h_Data[j];
        }
    }

    // Compare GPU and CPU results
    printf("Comparing GPU and Host CPU results...\n");
    // 用两条路径的绝对差除以 CPU 参考值的绝对值，得到相对误差。
    const double diff = fabs(sumCPU - sumGPU) / fabs(sumCPU);
    printf("  GPU sum: %f\n  CPU sum: %f\n", sumGPU, sumCPU);
    printf("  Relative difference: %E \n\n", diff);

    // Cleanup and shutdown
    // CPU 校验完成，最后释放每张卡对应的锁页输入区。两个 vector 在离开 main 时自动析构。
    for (int i = 0; i < deviceCount; i++) {
        cudaFreeHost(plan[i].h_Data);
    }

    // 只有走到这里，退出码才反映求和校验的结果。相对误差须小于 0.00001。
    return (diff < 1e-5) ? EXIT_SUCCESS : EXIT_FAILURE;
}

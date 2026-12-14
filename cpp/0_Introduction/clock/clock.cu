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
 * This example shows how to use the clock function to measure the performance
 * of block of threads of a kernel accurately. Blocks are executed in parallel
 * and out of order. Since there's no synchronization mechanism between blocks,
 * we measure the clock once for each block. The clock samples are written to
 * device memory.
 */

/*
 * 阅读顺序建议从 main 里初始化 input 的循环开始，看到 <<<NUM_BLOCKS, NUM_THREADS>>> 时，
 * 进入 timedReduction 跟踪 block 3，最后回到 main 看 CPU 如何配对两次 clock() 的读数。
 *
 *   算什么    64 个块各自对同一份输入求最小值。每块 256 个线程，每个线程拿 2 个数。
 *   记什么    每块的 0 号线程读两次所在 SM 的时钟计数器。64 个块得到 64 对读数。
 *   打印什么  CPU 算出每块两次读数之间平均经过多少个周期。下文的计时数字都用来演算。
 */

// System includes
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

// CUDA runtime
#include <cuda_runtime.h>

// CUB for block-scope reduction
// CUB 是 NVIDIA 的 CUDA 并行算法库。这里用它把一个块内所有线程手里的数合并成一个最小值。
#include <cub/cub.cuh>

#define NUM_BLOCKS  64
#define NUM_THREADS 256

// This kernel computes a standard parallel reduction and evaluates the
// time it takes to do that for each block. The timing results are stored
// in device memory.
__global__ static void timedReduction(const float *input, float *output, clock_t *timer)
{
    // tid 是块内线程号 0～255，bid 是块号 0～63。每个块都有自己的 0 号线程。
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    /*
     * clock() 在设备端读取当前 SM 的周期计数器，SM 每经过一个时钟周期，计数器就加 1。
     * 同一块的 0 号线程负责两次采样，差值的单位是周期。不同 SM 的计数器不能假设有相同的起点，
     * 因此只在同一个块内配对。比如 block 3 先把起始值写入 timer[3]，假设读到 40000。
     *
     * 起点处没有全块同步。其他 warp 可能在 0 号线程采样前就开始读 input。
     * 两次采样之间，即使这个线程在等数据、等同步或 SM 正在调度其他 warp，计数器也在走。
     */
    if (tid == 0)
        timer[bid] = clock();

    // Each thread loads 2 elements and reduces them to a local min.
    /*
     * 每个线程都有自己的 thread_data[2]。这两次赋值先把数据取回来，比较发生在下面的 Reduce 中。
     * blockDim.x = 256。第一次读数组的前半段，第二次读后半段。每次读取时相邻线程访问相邻地址，
     * 例如第一个 warp 先读 input[0..31]，再读 input[256..287]，有利于合并访存。
     *
     *   tid      thread_data[0]      thread_data[1]      两者较小值（按 main 的初值）
     *     0         input[0]            input[256]                0
     *     1         input[1]            input[257]                1
     *   100         input[100]          input[356]              100
     *   255         input[255]          input[511]              255
     *
     * 两个下标都没用 bid。block 3 和 block 0 的 100 号线程读到的都是 100 和 356。
     * 这就是为什么 64 个块共用 512 个输入元素就够了。各块只在写结果和计时读数时用 bid 区分位置。
     */
    float thread_data[2];
    thread_data[0] = input[tid];
    thread_data[1] = input[tid + blockDim.x];

    // Block-wide min-reduction using CUB. Default constructor allocates
    // shared memory internally via PrivateStorage().
    // using 给 cub::BlockReduce<float, 256> 起一个类型别名。float 是元素类型，256 是块内线程数，
    // 要和启动时的 blockDim.x 一致。每线程的元素数 2 则由下面传入的数组类型推导出来。
    using BlockReduce = cub::BlockReduce<float, NUM_THREADS>;
    /*
     * 把下一行拆成三部分读。
     *   BlockReduce()   构造临时对象。默认构造函数通过 PrivateStorage() 取得本块的静态共享内存。
     *                   各线程的 thread_data 独立，CUB 用来交换中间结果的空间由全块共享。
     *   .Reduce(...)    全块 256 个线程一起调用。第一个参数是当前线程贡献的两个数。
     *   第二个参数      一个 lambda。[] 表示不捕获外部变量，__device__ 表示在 GPU 上执行。
     *                   每次合并两个 float 时，fminf(a, b) 返回较小值。换成 a + b 就做求和归约。
     *
     * 对照 simpleAWBarrier 里的手写归约。以下按 CUDA 13.2 所带 CUB 的默认实现跟一遍 block 3。
     *
     * 1. 线程内先比较，512 个数变成 256 个。数组版 Reduce 先调用 cub::ThreadReduce。
     *    例如 100 号线程得到 fminf(100, 356) = 100。各线程的局部最小值依次是 0、1、...、255。
     *
     * 2. 每个 warp 的 32 个线程再归约，256 个数变成 8 个。每组的 lane 0 把结果写入共享内存。
     *    warp 编号        0       1       2       3        4         5         6         7
     *    块内线程号     0..31  32..63  64..95  96..127  128..159  160..191  192..223  224..255
     *    组内最小值       0      32      64      96       128       160       192       224
     *    100 号线程属于 warp 3，lane = 100 - 96 = 4。这一组由 96 号线程把 96 写入 warp_aggregates[3]。
     *
     * 3. CUB 内部先做一次块内同步，等各组写完。块内 0 号线程拿着自己的组结果 0，
     *    依次和其余 7 个组的最小值比较，得到全块的最小值 0。换一套输入后，最小值可以来自任意线程。
     */
    float block_min = BlockReduce().Reduce(thread_data, [] __device__(float a, float b) { return fminf(a, b); });

    // Only thread 0 holds the valid aggregate.
    // 虽然每个线程都有一个名为 block_min 的局部变量，CUB 只保证 0 号线程的返回值是全块结果。
    // 因此只有写回放在 if 里，不能把上面的集体归约也移进去。block 3 写 output[3] = 0.0f。
    if (tid == 0)
        output[bid] = block_min;

    // CUB 内部的同步保护各 warp 之间的数据交接。这里的同步让已经写完 output[bid] 的 0 号线程
    // 等到本块其余线程都结束归约并到达这里，再读取结束值。其他 63 个块无需在此会合。
    __syncthreads();

    // gridDim.x = 64，跳过前 64 个起始读数。block 3 的结束值写在 timer[3 + 64]。
    // 假设 timer[67] = 41300，则本块经过 41300 - 40000 = 1300 个周期。
    if (tid == 0)
        timer[bid + gridDim.x] = clock();
}

// Start the main CUDA Sample here
int main(int argc, char **argv)
{
    printf("CUDA Clock sample\n");

    // Select device 0 as the active GPU
    int devID = 0;
    cudaSetDevice(devID);

    // Query compute capability (major.minor) and number of SMs on the device
    // 这三个值只用于打印设备信息。以 T400 为例，计算能力为 7.5，SM 有 6 个。
    // 下面仍启动 64 个块，硬件会根据可用资源调度它们，块号也不代表执行的先后顺序。
    int major = 0, minor = 0, smCount = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, devID);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, devID);
    cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, devID);

    // Print device info
    printf("GPU Device %d: with compute capability %d.%d and Number of SMs %d\n\n", devID, major, minor, smCount);

    // Device pointers for input data, per-block minimum output, and clock timestamps
    /*
     * 三个指针稍后由 cudaMalloc 写入设备地址，分别对应核函数形参 input、output 和 timer。
     *   dinput     256 × 2 = 512 个 float。所有块读取同一份数据。
     *   doutput     64 × 1 =  64 个 float。每块写一个最小值。
     *   dtimer      64 × 2 = 128 个 clock_t。前半段存开始值，后半段存结束值。
     */
    float   *dinput  = NULL;
    float   *doutput = NULL;
    clock_t *dtimer  = NULL;

    // main 里的 timer 和 input 是 CPU 数组，和核函数里同名的设备指针分属两处内存。
    clock_t timer[NUM_BLOCKS * 2];
    float   input[NUM_THREADS * 2];

    // 初值从 0.0f 递增到 511.0f。按此输入推算，64 个块各自求出的最小值都是 0.0f。
    for (int i = 0; i < NUM_THREADS * 2; i++) {
        input[i] = (float)i;
    }

    cudaMalloc((void **)&dinput, sizeof(float) * NUM_THREADS * 2);
    cudaMalloc((void **)&doutput, sizeof(float) * NUM_BLOCKS);
    cudaMalloc((void **)&dtimer, sizeof(clock_t) * NUM_BLOCKS * 2);

    cudaMemcpy(dinput, input, sizeof(float) * NUM_THREADS * 2, cudaMemcpyHostToDevice);

    // 64 个块 × 每块 256 个线程 = 16384 个线程。每块有 256 / 32 = 8 个 warp。
    // 这里省略了动态共享内存大小和流参数，使用 0 字节动态共享内存和默认流。
    timedReduction<<<NUM_BLOCKS, NUM_THREADS>>>(dinput, doutput, dtimer);

    // 拷回操作排在同一默认流的核函数之后。设备到主机的 cudaMemcpy 返回成功时，CPU 就可以读 timer。
    // 本例只拷回 128 个计时读数。doutput 随后直接释放，程序没有打印或校验那 64 个最小值。
    cudaMemcpy(timer, dtimer, sizeof(clock_t) * NUM_BLOCKS * 2, cudaMemcpyDeviceToHost);

    cudaFree(dinput);
    cudaFree(doutput);
    cudaFree(dtimer);

    long double avgElapsedClocks = 0;

    /*
     * CPU 把同一个块的结束值减去起始值，再把 64 个差值相加。两个下标相差一个 NUM_BLOCKS。
     *    i =  0    timer[64]  - timer[0]
     *    i =  3    timer[67]  - timer[3]    按上例，这一项加 1300
     *    i = 63    timer[127] - timer[63]
     * clock() 读取 32 位周期计数。这里假定计数没有跨过回绕点。减完再转 long double 只影响后续累加，
     * 无法补回计数器回绕造成的差值错误。测更长的区间可用 clock64() 并相应改用 64 位存储。
     */
    for (int i = 0; i < NUM_BLOCKS; i++) {
        avgElapsedClocks += (long double)(timer[i + NUM_BLOCKS] - timer[i]);
    }

    // 假设合计 86400 个周期，平均就是 86400 / 64 = 1350 个周期。%Lf 对应 long double。
    // 若 SM 频率稳定在 1.5 GHz，1350 / (1.5 × 10^9) 秒约为 0.9 微秒。实际频率可能变化。
    // 不同块的执行时间可以重叠，不能用平均值乘 64 推算整个核函数的耗时。
    // 要测流中整个核函数经过了多少毫秒，可参考 matrixMul，在启动前后各记录一个 CUDA 事件。
    avgElapsedClocks = avgElapsedClocks / NUM_BLOCKS;
    printf("Average clocks/block = %Lf\n", avgElapsedClocks);

    return EXIT_SUCCESS;
}

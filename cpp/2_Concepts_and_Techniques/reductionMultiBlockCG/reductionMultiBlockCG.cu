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
  Parallel reduction

  This sample shows how to perform a reduction operation on an array of values
  to produce a single value in a single kernel (as opposed to two or more
  kernel calls as shown in the "reduction" CUDA Sample).  Single-pass
  reduction requires Cooperative Groups.

  Reductions are a very common computation in parallel algorithms.  Any time
  an array of values needs to be reduced to a single value using a binary
  associative operator, a reduction can be used.  Example applications include
  statistics computations such as mean and standard deviation, and image
  processing applications such as finding the total luminance of an
  image.

  This code performs sum reductions, but any associative operator such as
  min() or max() could also be used.

  It assumes the input size is a power of 2.

  COMMAND LINE ARGUMENTS

  "--n=<N>"         :Specify the number of elements to reduce (default 33554432)
  "--threads=<N>"   :Specify the number of threads per block (default 128)
  "--maxblocks=<N>" :Specify the maximum number of thread blocks to launch
 (kernel 6 only, default 64)
*/

/*
 * 一次核函数启动完成整张网格的求和。先读 reduceSinglePassMultiBlockCG 的最后两个 if，
 * 看每块的线程 0 写了什么、全局线程 0 又读了什么。再回到 reduceBlock 追踪一个块的局部和。
 * 最后从 main 进入 runTest，看主机怎样选择能一起驻留的块数，并调用 cudaLaunchCooperativeKernel。
 *
 * 本文区分两组数据，块号、线程号和元素下标都从 0 开始。
 *   原程序在 T400 上的实测配置    6 个块 × 1024 个线程，输入 33554432 个随机 float。
 *   便于手算的对照实验            2 个块 × 64 个线程，输入 g_idata[i] = i + 1，共 256 项。
 * 对照实验由临时程序直接调用下方的启动函数。上方英文说明中的默认线程数和块数与当前实现有出入，
 * 尤其是 --threads，详见 getNumBlocksAndThreads。运行原例时以输出的 numThreads、numBlocks 为准。
 * 用浏览器打开同目录的 reductionMultiBlockCG.html，切换线程或让两个块先后到达网格同步点。
 *
 * 类似的分阶段计算还包括统计图像总亮度后调整曝光、向量求模后归一化。
 * 把多个阶段放在同一个核函数里可以省去再次启动的开销，也要考虑驻留限制和同步耗时。
 */

// includes, system
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// includes, project
#include <cuda_runtime.h>
#include <helper_cuda.h>
#include <helper_functions.h>

const char *sSDKsample = "reductionMultiBlockCG";

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime_api.h>

namespace cg = cooperative_groups;

/*
  Parallel sum reduction using shared memory
  - takes log(n) steps for n input elements
  - uses n/2 threads
  - only works for power-of-2 arrays

  This version adds multiple elements per thread sequentially. This reduces the
  overall cost of the algorithm while keeping the work complexity O(n) and the
  step complexity O(log n).
  (Brent's Theorem optimization)

  See the CUDA SDK "reduction" sample for more information.
*/

/*
 * 本块的全部线程从核函数一起进入这个设备函数，沿用调用方传来的共享数组。
 * 进入时 sdata[tid] 保存线程自己的和，返回时 sdata[0] 保存整个块的和。
 * 先让每 32 个线程并行求和，再让本块的 T0 串行合并各组的结果。
 */
__device__ void reduceBlock(double *sdata, const cg::thread_block &cta)
{
    // tid 始终是块内编号。64 线程的块分成两组，T37 在第 1 组，组内编号为 37 % 32 = 5。
    const unsigned int        tid    = cta.thread_rank();
    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

    /*
     * 每个线程交出自己的 double，cg::plus<double>() 指定加法。每个组员都会拿到本组总和，
     * 并用它覆盖自己的 sdata[tid]。以块 1 的第二组为例，先看核函数里两次跨步读取的结果。
     *
     *   线程         第一次读到的值     第二次读到的值    进入 reduce 前    写回共享内存
     *   T32               97                225              322              11296
     *   T37              102                230              332              11296
     *   T63              128                256              384              11296
     *
     * 32 个局部和是 322、324、…、384。等差求和得到 (322 + 384) × 32 / 2 = 11296。
     * 归约后位置 32～63 各存一份 11296。位置 0～31 同理，各存一份第一组的 9248。
     */
    sdata[tid] = cg::reduce(tile32, sdata[tid], cg::plus<double>());
    // T0 在第一组，却要读第二组的 sdata[32]。这里等整个块写完，单独同步第一组无法保证这次读取。
    cg::sync(cta);

    double beta = 0.0;
    if (cta.thread_rank() == 0) {
        beta = 0;
        // 每次跳 32，每组只取一份。若依次读取所有位置，同一组的结果就会重复累计 32 次。
        // 对照实验只读 0、32。T400 默认每块 1024 个线程，读 0、32、…、992，共 32 个数。
        for (int i = 0; i < blockDim.x; i += tile32.size()) {
            beta += sdata[i];
        }
        // 块 0 的 T0 算出 5152 + 7200 = 12352。块 1 的 T0 算出 9248 + 11296 = 20544。
        sdata[0] = beta;
    }
    // 全块在 T0 写完本块总和后一起返回。本例随后由同一个 T0 把它写入全局内存。
    cg::sync(cta);
}

// This reduction kernel reduces an arbitrary size array in a single kernel
// invocation
//
// For more details on the reduction algorithm (notably the multi-pass
// approach), see the "reduction" sample in the CUDA SDK.
extern "C" __global__ void reduceSinglePassMultiBlockCG(const float *g_idata, float *g_odata, unsigned int n)
{
    // Handle to thread block group
    // 一维启动时，block.thread_rank() 等于 threadIdx.x，grid.thread_rank() 是全局唯一编号。
    // 块 1 的 T0 在块内是 0，在整个对照网格中是 64。两个 if 正是利用了这个差别。
    cg::thread_block block = cg::this_thread_block();
    cg::grid_group   grid  = cg::this_grid();

    // 每个块独享一份动态共享内存，长度由启动时的 smemSize 决定，每个线程占一个 double。
    // 两个块都能写自己的 sdata[37]，跨块交接要用后面的全局数组 g_odata。
    extern double __shared__ sdata[];

    // Stride over grid and add the values to a shared memory buffer
    // 没有分到输入的线程保留 0，仍参与之后的分组、归约与同步。
    sdata[block.thread_rank()] = 0;

    /*
     * 全局编号决定起点，整个网格的线程数决定步长。共享内存下标始终用块内编号。
     * 对照实验的步长为 2 × 64 = 128，数组下标 i 对应的输入值为 i + 1。
     *
     *   块 1 的 T37 从 1 × 64 + 37 = 101 开始，读 101 和 229，得到 102 + 230 = 332。
     *   下一次 i = 357，超过最后一个下标 255，退出。块 1 的 sdata[37] 此时是 332。
     *   块 0 的 T37 读 37 和 165，得到 38 + 166 = 204，写入块 0 的 sdata[37]。
     *
     * T400 默认步长为 6 × 1024 = 6144。33554432 = 5461 × 6144 + 2048，
     * 所以前 2048 个全局线程各读 5462 项，其余各读 5461 项。
     */
    for (int i = grid.thread_rank(); i < n; i += grid.size()) {
        sdata[block.thread_rank()] += g_idata[i];
    }

    // 当前块在此结束各线程的独立累加。此时其他块可以还在读取输入。
    cg::sync(block);

    // Reduce each block (called once per block)
    // 本块所有线程参加，reduceBlock 内部按组求和，再由本块 T0 合并。
    reduceBlock(sdata, block);
    // Write out the result to global memory
    // 每块各有一个线程满足条件。sdata[0] 是 double，赋给 g_odata 时转成 float。
    // 块 0 的 T0 写 g_odata[0] = 12352，块 1 的 T0 写 g_odata[1] = 20544，先后顺序任意。
    if (block.thread_rank() == 0) {
        g_odata[blockIdx.x] = sdata[0];
    }
    /*
     * 关键的跨块同步。哪怕块 0 先写完，它的 T0 也得等块 1 写完才能读取 g_odata[1]。
     * 网格内所有线程都到达后，同步前的写入对同步后的组员可见。这里没有搬数据或执行加法。
     * 对照实验中 128 个线程都要到达，不能把这句放到上面的 if 中只让两个 T0 调用。
     * 换成 cg::sync(block) 或 __syncthreads() 只能等本块，无法保证另一个块已经写完。
     */
    cg::sync(grid);

    // 整个网格只有块 0 的 T0 满足条件。g_odata[0] 已有块 0 的和，故从下标 1 开始。
    // 对照实验中 [12352, 20544] 变成 [32896, 20544]，首项等于 1 + … + 256。
    // T400 默认有 6 个块，这个线程只需再做 5 次 float 加法。循环变量 block 表示块号。
    if (grid.thread_rank() == 0) {
        for (int block = 1; block < gridDim.x; block++) {
            g_odata[0] += g_odata[block];
        }
    }
    // 核函数到此结束。对照 simpleAWBarrier，那里所有块还要用总和做归一化，因此还要再同步一次。
}

////////////////////////////////////////////////////////////////////////////////
// Wrapper function for kernel launch
////////////////////////////////////////////////////////////////////////////////
void call_reduceSinglePassMultiBlockCG(int size, int threads, int numBlocks, float *d_idata, float *d_odata)
{
    // smemSize 的单位是字节，按一个块计算。每块 64 个线程时为 512 字节，1024 个线程时为 8 KiB。
    int   smemSize     = threads * sizeof(double);
    // 按核函数形参的顺序放入主机变量的地址。运行时从这些地址取出两个设备指针值和一个元素数。
    // &d_idata 指向保存设备指针的主机变量，数组数据本身已经由 runTest 拷到了设备上。
    void *kernelArgs[] = {
        (void *)&d_idata,
        (void *)&d_odata,
        (void *)&size,
    };

    dim3 dimBlock(threads, 1, 1);
    dim3 dimGrid(numBlocks, 1, 1);

    // 核函数内要让所有块在 grid 上会合，因此使用协作启动。六项依次为函数地址、网格形状、
    // 块形状、参数地址数组、每块动态共享内存字节数、流。NULL 选用默认流。
    cudaLaunchCooperativeKernel((void *)reduceSinglePassMultiBlockCG, dimGrid, dimBlock, kernelArgs, smemSize, NULL);
    // check if kernel execution generated an error
    // 这里检查启动错误。主机等 GPU 算完的位置在调用方 benchmarkReduce 中。
    getLastCudaError("Kernel execution failed");
}

////////////////////////////////////////////////////////////////////////////////
// declaration, forward
bool runTest(int argc, char **argv, int device);

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    cudaDeviceProp deviceProp = {0};
    int            dev;

    printf("%s Starting...\n\n", sSDKsample);

    dev = findCudaDevice(argc, (const char **)argv);
    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, dev));
    // 第一步检查设备能力。不支持协作启动就跳过示例。支持时，runTest 还要按具体核函数计算容量。
    if (!deviceProp.cooperativeLaunch) {
        printf("\nSelected GPU (%d) does not support Cooperative Kernel Launch, "
               "Waiving the run\n",
               dev);
        exit(EXIT_WAIVED);
    }

    bool bTestPassed = false;
    bTestPassed      = runTest(argc, argv, dev);

    exit(bTestPassed ? EXIT_SUCCESS : EXIT_FAILURE);
}

////////////////////////////////////////////////////////////////////////////////
//! Compute sum reduction on CPU
//! We use Kahan summation for an accurate sum of large arrays.
//! http://en.wikipedia.org/wiki/Kahan_summation_algorithm
//!
//! @param data       pointer to input data
//! @param size       number of input data elements
////////////////////////////////////////////////////////////////////////////////
template <class T> T reduceCPU(T *data, int size)
{
    // CPU 参考值使用 Kahan 补偿求和。runTest 传入 float 数组，先取第 0 项，循环从 1 开始。
    T sum = data[0];
    T c   = (T)0.0;

    for (int i = 1; i < size; i++) {
        // t - sum 是这次相加实际保留下来的增量。它与 y 的差记入 c，在处理下一项时扣掉。
        T y = data[i] - c;
        T t = sum + y;
        c   = (t - sum) - y;
        sum = t;
    }

    return sum;
}

// 对范围内的正数向上取整到 2 的幂，例如 37 变成 64。当前启动路径没有调用此函数。
unsigned int nextPow2(unsigned int x)
{
    --x;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return ++x;
}

////////////////////////////////////////////////////////////////////////////////
// Compute the number of threads and blocks to use for the reduction
// We set threads / block to the minimum of maxThreads and n/2.
////////////////////////////////////////////////////////////////////////////////
void getNumBlocksAndThreads(int n, int maxBlocks, int maxThreads, int &blocks, int &threads)
{
    // 注意 reduceBlock 用 tiled_partition<32> 划分完整的 32 线程组。这里 n == 1 的特殊路径
    // 只启动一个线程，无法组成这样的组。学习时用上面的默认规模或 256 项对照实验。
    if (n == 1) {
        threads = 1;
        blocks  = 1;
    }
    else {
        // 对 n > 1，两个输出依次是达到建议占用率所需的最小网格块数、建议的每块线程数。
        // 这里采用接口默认值，未传入 maxThreads，也未计入每个线程的动态共享内存。
        // 所以 --threads=64 虽被解析，本机仍选了 1024。实际驻留上限要看 runTest 的第二次查询。
        checkCudaErrors(cudaOccupancyMaxPotentialBlockSize(&blocks, &threads, reduceSinglePassMultiBlockCG));
    }

    // --maxblocks 是上限。例如建议 6 块而用户限制为 2 时保留 2，输入由跨步循环继续覆盖。
    blocks = min(maxBlocks, blocks);
}

////////////////////////////////////////////////////////////////////////////////
// This function performs a reduction of the input data multiple times and
// measures the average reduction time.
////////////////////////////////////////////////////////////////////////////////
float benchmarkReduce(int                 n,
                      int                 numThreads,
                      int                 numBlocks,
                      int                 maxThreads,
                      int                 maxBlocks,
                      int                 testIterations,
                      StopWatchInterface *timer,
                      float              *h_odata,
                      float              *d_idata,
                      float              *d_odata)
{
    float       gpu_result = 0;
    cudaError_t error;

    printf("\nLaunching %s kernel\n", "SinglePass Multi Block Cooperative Groups");
    // 每轮求和只启动一次核函数。默认重复 100 轮，对同一批输入重新求和，取平均耗时。
    for (int i = 0; i < testIterations; ++i) {
        gpu_result = 0;
        sdkStartTimer(&timer);
        call_reduceSinglePassMultiBlockCG(n, numThreads, numBlocks, d_idata, d_odata);
        // CPU 等设备先前提交的工作结束才停止计时。核函数里的 cg::sync(grid) 则是 GPU 线程互相等待。
        cudaDeviceSynchronize();
        sdkStopTimer(&timer);
    }

    // copy final sum from device to host
    // 只在最后一轮结束后回读。d_odata 有 numBlocks 项，首项已是总和，所以只拷贝一个 float。
    // 对照实验中 [32896, 20544] 只取 32896，直接写入主机变量 gpu_result。
    error = cudaMemcpy(&gpu_result, d_odata, sizeof(float), cudaMemcpyDeviceToHost);
    checkCudaErrors(error);

    return gpu_result;
}

////////////////////////////////////////////////////////////////////////////////
// The main function which runs the reduction test.
////////////////////////////////////////////////////////////////////////////////
bool runTest(int argc, char **argv, int device)
{
    // --n 指定元素数。默认 2 的 25 次方个 float，输入占 33554432 × 4 字节，即 128 MiB。
    int  size        = 1 << 25; // number of elements to reduce
    bool bTestPassed = false;

    if (checkCmdLineFlag(argc, (const char **)argv, "n")) {
        size = getCmdLineArgumentInt(argc, (const char **)argv, "n");
    }

    printf("%d elements\n", size);

    // Set the device to be used
    cudaDeviceProp prop = {0};
    checkCudaErrors(cudaSetDevice(device));
    checkCudaErrors(cudaGetDeviceProperties(&prop, device));

    // create random input data on CPU
    unsigned int bytes = size * sizeof(float);

    float *h_idata = (float *)malloc(bytes);

    for (int i = 0; i < size; i++) {
        // Keep the numbers small so we don't get truncation error in the sum
        // 取随机整数的低 8 位，再除以 RAND_MAX，生成较小的非负数。1～256 是另做对照时的输入。
        h_idata[i] = (rand() & 0xFF) / (float)RAND_MAX;
    }

    // Determine the launch configuration (threads, blocks)
    int maxThreads = 0;
    int maxBlocks  = 0;

    // 读到的 maxThreads 会传给 getNumBlocksAndThreads，但原例选块大小时没有用上它。
    if (checkCmdLineFlag(argc, (const char **)argv, "threads")) {
        maxThreads = getCmdLineArgumentInt(argc, (const char **)argv, "threads");
    }
    else {
        maxThreads = prop.maxThreadsPerBlock;
    }

    if (checkCmdLineFlag(argc, (const char **)argv, "maxblocks")) {
        maxBlocks = getCmdLineArgumentInt(argc, (const char **)argv, "maxblocks");
    }
    else {
        // 没指定块数上限时按线程容量粗估。T400 有 6 个 SM，每个 SM 最多驻留 1024 个线程，
        // 设备允许的最大块也有 1024 个线程，代入得 6 × (1024 / 1024) = 6。
        maxBlocks = prop.multiProcessorCount * (prop.maxThreadsPerMultiProcessor / prop.maxThreadsPerBlock);
    }

    int numBlocks  = 0;
    int numThreads = 0;
    getNumBlocksAndThreads(size, maxBlocks, maxThreads, numBlocks, numThreads);

    // We calculate the occupancy to know how many block can actually fit on the
    // GPU
    // 第二步用实际的线程数和动态共享内存大小查询每个 SM 能同时驻留多少个这样的块。
    // 这里的 numThreads * sizeof(double) 必须与启动时传给核函数的 smemSize 一致。
    int numBlocksPerSm = 0;
    checkCudaErrors(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &numBlocksPerSm, reduceSinglePassMultiBlockCG, numThreads, numThreads * sizeof(double)));

    int numSms = prop.multiProcessorCount;
    /*
     * 普通网格可以分批执行。若先驻留的块占满资源，又在等待尚未获得资源的块，就无法继续。
     * 协作启动要求整个网格满足同时驻留的容量限制，超过上限会导致启动失败。
     * 本机每块 1024 个线程、8 KiB 动态共享内存，查得每个 SM 最多 1 块，合计 1 × 6 = 6 块。
     * 这是该配置下的结果。换核函数或块大小后，同一个 SM 可以容纳多个块，需要重新查询。
     */
    if (numBlocks > numBlocksPerSm * numSms) {
        numBlocks = numBlocksPerSm * numSms;
    }
    printf("numThreads: %d\n", numThreads);
    printf("numBlocks: %d\n", numBlocks);

    // allocate mem for the result on host side
    // 原例为 h_odata 分配了空间并传给 benchmarkReduce。实际回读目标是局部变量 gpu_result。
    float *h_odata = (float *)malloc(numBlocks * sizeof(float));

    // allocate device memory and data
    float *d_idata = NULL;
    float *d_odata = NULL;

    // 输入按元素数分配。输出先存每个块的局部和，T400 默认只需 6 个 float，即 24 字节。
    checkCudaErrors(cudaMalloc((void **)&d_idata, bytes));
    checkCudaErrors(cudaMalloc((void **)&d_odata, numBlocks * sizeof(float)));

    // copy data directly to device memory
    checkCudaErrors(cudaMemcpy(d_idata, h_idata, bytes, cudaMemcpyHostToDevice));
    // 这一行又把输入的前 numBlocks 项拷到输出。每块都会在网格同步前覆盖自己的位置，
    // 算法不依赖这些初值。若 size 小于 numBlocks，这次拷贝请求的长度会超出主机输入数组。
    checkCudaErrors(cudaMemcpy(d_odata, h_idata, numBlocks * sizeof(float), cudaMemcpyHostToDevice));

    int testIterations = 100;

    StopWatchInterface *timer = 0;
    sdkCreateTimer(&timer);

    float gpu_result = 0;

    gpu_result = benchmarkReduce(
        size, numThreads, numBlocks, maxThreads, maxBlocks, testIterations, timer, h_odata, d_idata, d_odata);

    // 平均耗时包含启动和设备同步。带宽按输入字节数除以耗时折算，未计入中间结果的读写。
    // 本机 int 与 float 都是 4 字节。用毫秒换算成十进制 GB/s 时，分母再乘 10 的 6 次方。
    float reduceTime = sdkGetAverageTimerValue(&timer);
    printf("Average time: %f ms\n", reduceTime);
    printf("Bandwidth:    %f GB/s\n\n", (size * sizeof(int)) / (reduceTime * 1.0e6));

    // compute reference solution
    float cpu_result = reduceCPU<float>(h_idata, size);
    printf("GPU result = %0.12f\n", gpu_result);
    printf("CPU result = %0.12f\n", cpu_result);

    // CPU 用 float 补偿求和，GPU 在块内用 double、块间用 float。加法顺序和精度不同，
    // 这里比较绝对误差，阈值随输入元素数增长。runTest 将判定结果交回 main 决定进程退出码。
    double threshold = 1e-8 * size;
    double diff      = abs((double)gpu_result - (double)cpu_result);
    bTestPassed      = (diff < threshold);

    // cleanup
    // 输入、输出缓冲区都由 runTest 持有，最后统一释放。动态共享内存的生命周期随线程块结束。
    sdkDeleteTimer(&timer);

    free(h_idata);
    free(h_odata);
    cudaFree(d_idata);
    cudaFree(d_odata);

    return bTestPassed;
}

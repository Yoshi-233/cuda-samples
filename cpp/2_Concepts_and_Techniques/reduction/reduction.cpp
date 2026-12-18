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
    to produce a single value.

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

    "--shmoo":         Test performance for 1 to 32M elements with each of the 7
   different kernels
    "--n=<N>":         Specify the number of elements to reduce (default
   1048576)
    "--threads=<N>":   Specify the number of threads per block (default 128)
    "--kernel=<N>":    Specify which kernel to run (0-6, default 6)
    "--maxblocks=<N>": Specify the maximum number of thread blocks to launch
   (kernel 6 only, default 64)
    "--cpufinal":      Read back the per-block results and do final sum of block
   sums on CPU (default false)
    "--cputhresh=<N>": The threshold of number of blocks sums below which to
   perform a CPU final reduction (default 1)
    "-type=<T>":       The datatype for the reduction, where T is "int",
   "float", or "double" (default int)
*/

// CUDA Runtime
/**
 * 学习路线 · 这一组文件把一段数组合成一个总和。
 * 先用同目录 reduction.html 演示 1～8，再翻到 reduction_kernel.cu 的 reduce0。核函数每块只交出一个数。
 * 接着从本文件的 main → runTest → getNumBlocksAndThreads → benchmarkReduce 看谁把各块的结果合起来。
 * reduction.h 声明的 reduce<T> 是主机分发函数，实现在 .cu 文件末尾。每次调用只选择一种算法。
 *
 * 上方英文参数说明写的是早期版本。当前默认值以 runTest 为准，普通模式支持 0～9，默认 7。
 * 从仓库根目录运行已构建的示例
 *   ./build/reduction/reduction -n=16 -threads=8 -kernel=0
 *   ./build/reduction/reduction -n=256 -threads=128 -kernel=7 -type=int
 * 输入由 rand() 生成。示例输出看 CPU 与 GPU 是否相等，图解使用连续整数，便于手算每一步。
 */
#include <cuda_runtime.h>

// Utilities and system includes
#include <algorithm>
#include <helper_cuda.h>
#include <helper_functions.h>

// includes, project
#include "reduction.h"

enum ReduceType { REDUCE_INT, REDUCE_FLOAT, REDUCE_DOUBLE };

////////////////////////////////////////////////////////////////////////////////
// declaration, forward
template <class T> bool runTest(int argc, char **argv, ReduceType datatype);

// shmoo 扫描时用这个常量限制输出规模。它与单个 Block 的最大线程数是两个概念。
#define MAX_BLOCK_DIM_SIZE 65535

#ifdef WIN32
#define strcasecmp strcmpi
#endif

// 对于正数 x，x & (x - 1) 会消去最低的 1。8 & 7 = 0，10 & 9 = 8。
// 此写法对 0 也返回 true，本例按 n > 0 阅读。extern "C" 与 .cu 里的声明约定相同的链接名。
extern "C" bool isPow2(unsigned int x) { return ((x & (x - 1)) == 0); }

const char *getReduceTypeString(const ReduceType type)
{
    switch (type) {
    case REDUCE_INT:
        return "int";
    case REDUCE_FLOAT:
        return "float";
    case REDUCE_DOUBLE:
        return "double";
    default:
        return "unknown";
    }
}

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    printf("%s Starting...\n\n", argv[0]);

    // -type=float 等选项决定 C++ 模板实例。未填写或传入不支持的名字时使用 int。
    char *typeInput = 0;
    getCmdLineArgumentString(argc, (const char **)argv, "type", &typeInput);

    ReduceType datatype = REDUCE_INT;

    if (0 != typeInput) {
        if (!strcasecmp(typeInput, "float")) {
            datatype = REDUCE_FLOAT;
        }
        else if (!strcasecmp(typeInput, "double")) {
            datatype = REDUCE_DOUBLE;
        }
        else if (strcasecmp(typeInput, "int")) {
            printf("Type %s is not recognized. Using default type int.\n\n", typeInput);
        }
    }

    cudaDeviceProp deviceProp;
    int            dev;

    // 根据命令行或默认规则选卡。这里查询设备名称，后面还会用同一张卡的网格与线程限制。
    dev = findCudaDevice(argc, (const char **)argv);

    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, dev));

    printf("Using Device %d: %s\n\n", dev, deviceProp.name);
    checkCudaErrors(cudaSetDevice(dev));

    printf("Reducing array of type %s\n\n", getReduceTypeString(datatype));

    bool bResult = false;

    // datatype 是运行时枚举，T 决定每项的字节数、核函数和 CPU 参考值的类型。
    switch (datatype) {
    default:
    case REDUCE_INT:
        bResult = runTest<int>(argc, argv, datatype);
        break;

    case REDUCE_FLOAT:
        bResult = runTest<float>(argc, argv, datatype);
        break;

    case REDUCE_DOUBLE:
        bResult = runTest<double>(argc, argv, datatype);
        break;
    }

    // 普通模式看这一行以及两端的结果。main 走到结尾会隐式返回 0，单看进程退出码会漏掉数值校验失败。
    printf(bResult ? "Test passed\n" : "Test failed!\n");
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
    // 检查时从同一份原始数据重新求和。这里会读 data[0]，因此不能用空数组做测试。
    T sum = data[0];
    T c   = (T)0.0;

    for (int i = 1; i < size; i++) {
        // Kahan 补偿求和。t 经过浮点舍入，(t - sum) 是这次实际加进去的量。
        // c 记下它与 y 的差，下一轮用 data[i] - c 补偿。整数模式在不溢出时 c 始终为 0。
        T y = data[i] - c;
        T t = sum + y;
        c   = (t - sum) - y;
        sum = t;
    }

    return sum;
}

/**
 * 把正数向上取整到 2 的幂，以便块内每轮对半分。以 5 为例，只画最低四位。
 * 5 → 减一得到 0100 → 或上右移 1 位得到 0110 → 或上右移 2 位得到 0111 → 加一得到 1000。
 * 先减一能让 8 这样的输入最后仍然得到 8。这里依次右移 1、2、4、8、16 位，覆盖 32 位整数。
 */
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

#ifndef MIN
#define MIN(x, y) ((x < y) ? x : y)
#endif

////////////////////////////////////////////////////////////////////////////////
// Compute the number of threads and blocks to use for the given reduction
// kernel For the kernels >= 3, we set threads / block to the minimum of
// maxThreads and n/2. For kernels < 3, we set to the minimum of maxThreads and
// n.  For kernel 6, we observe the maximum specified number of blocks, because
// each thread in that kernel can process a variable number of elements.
////////////////////////////////////////////////////////////////////////////////
/**
 * 计算这一次启动的形状。blocks 和 threads 是引用输出，maxThreads 是上限。
 * 后续每轮的 n 都会变小，所以 benchmarkReduce 会再次调用本函数。
 * 例子按正的元素数量、受支持的 2 的幂线程数和正的阈值推演，命令行没有替我们验证所有边界。
 */
void getNumBlocksAndThreads(int whichKernel, int n, int maxBlocks, int maxThreads, int &blocks, int &threads)
{
    // get device capability, to avoid block/grid size exceed the upper bound
    cudaDeviceProp prop;
    int            device;
    checkCudaErrors(cudaGetDevice(&device));
    checkCudaErrors(cudaGetDeviceProperties(&prop, device));

    // 0～2 版每个线程读取一个元素。向上取整让最后不足一块的元素也有线程搬运。
    // 例如 n=13、上限 8，得到 2 块，每块 8 线程，最后 3 个线程向共享内存写 0。
    if (whichKernel < 3) {
        threads = (n < maxThreads) ? nextPow2(n) : maxThreads;
        blocks  = (n + threads - 1) / threads;
    }
    else {
        // 从第 3 版起按每线程两项估算启动规模。n=7 时 (7+1)/2=4，n=9 时需 5 个再向上取到 8。
        // 第 6～9 版中的单项跨步路径会循环访问剩余输入，因此也可以沿用这个估算。
        threads = (n < maxThreads * 2) ? nextPow2((n + 1) / 2) : maxThreads;
        blocks  = (n + (threads * 2 - 1)) / (threads * 2);
    }

    // 这里检查整体规模和 grid.x。自定义 -threads 时还要对照 .cu 中各版本支持的模板规格。
    if ((float)threads * blocks > (float)prop.maxGridSize[0] * prop.maxThreadsPerBlock) {
        printf("n is too large, please choose a smaller number!\n");
    }

    if (blocks > prop.maxGridSize[0]) {
        printf("Grid size <%d> exceeds the device capability <%d>, set block size as "
               "%d (original %d)\n",
               blocks,
               prop.maxGridSize[0],
               threads * 2,
               threads);

        blocks /= 2;
        threads *= 2;
    }

    // 6～9 版允许重复使用同一批线程。默认 n=2^24，256 线程每块，初算 32768 块。
    // 第 5 版保留 32768 块，第 6～9 版取 min(64, 32768)。限制块数后，单个线程需要多读几轮。
    if (whichKernel >= 6) {
        blocks = MIN(maxBlocks, blocks);
    }
}

////////////////////////////////////////////////////////////////////////////////
// This function performs a reduction of the input data multiple times and
// measures the average reduction time.
////////////////////////////////////////////////////////////////////////////////
/**
 * 一次计时迭代从原数组重新求和。外层 testIterations 控制重复测量，内层 while 合并同一次求和的局部结果。
 * 例如输入 1～16、-kernel=0 -threads=8。第一次启动的两个块写出 [36, 100]，接下来有两种收尾方法。
 *   GPU 收尾时，2 个局部和再启动 1 块 2 线程，得到 136。
 *   -cpufinal 时，主机读回这两个数，CPU 完成 36 + 100。
 * 这里没有跨块屏障。一次核函数结束后，同一默认流上的拷贝和下一次启动按提交顺序消费结果。
 */
template <class T>
T benchmarkReduce(int                 n,
                  int                 numThreads,
                  int                 numBlocks,
                  int                 maxThreads,
                  int                 maxBlocks,
                  int                 whichKernel,
                  int                 testIterations,
                  bool                cpuFinalReduction,
                  int                 cpuFinalThreshold,
                  StopWatchInterface *timer,
                  T                  *h_odata,
                  T                  *d_idata,
                  T                  *d_odata)
{
    T    gpu_result   = 0;
    bool needReadBack = true;

    // 首轮的输出最多，按 numBlocks 个 T 预留中间输入区。申请一次，所有计时迭代复用，退出时释放。
    T *d_intermediateSums;
    checkCudaErrors(cudaMalloc((void **)&d_intermediateSums, sizeof(T) * numBlocks));

    for (int i = 0; i < testIterations; ++i) {
        gpu_result = 0;

        // 主机先等当前设备上此前提交的工作完成，排除第一次预热。SDK 计时器在 CPU 侧开始计时。
        cudaDeviceSynchronize();
        sdkStartTimer(&timer);

        // execute the kernel
        // d_idata 一直保留原数组。各块独立向 d_odata[blockIdx.x] 写入本轮的局部和。
        reduce<T>(n, numThreads, numBlocks, whichKernel, d_idata, d_odata);

        // check if kernel execution generated an error
        // 检查启动错误。核函数启动对主机是异步的，执行期错误还可能在之后的同步或拷贝处才报告。
        getLastCudaError("Kernel execution failed");

        if (cpuFinalReduction) {
            // sum partial sums from each block on CPU
            // copy result from device to host
            // 这个分支每次迭代都要拷回 numBlocks 个结果，回传和 CPU 加法都落在计时范围内。
            checkCudaErrors(cudaMemcpy(h_odata, d_odata, numBlocks * sizeof(T), cudaMemcpyDeviceToHost));

            for (int i = 0; i < numBlocks; i++) {
                gpu_result += h_odata[i];
            }

            needReadBack = false;
        }
        else {
            // sum partial block sums on GPU
            // 这里的 s 是“还剩多少个局部和”。核函数循环里同名的 s 表示加法两端的下标距离。
            int s      = numBlocks;
            int kernel = whichKernel;

            // 默认阈值 1。第 5 版的默认规模依次剩 32768、64、1 项。第 7 版从 64 项直接合为 1 项。
            // 若指定 -cputhresh=64，剩余数量恰好为 64 时停止启动新核函数，进入下面的 CPU 合并分支。
            while (s > cpuFinalThreshold) {
                int threads = 0, blocks = 0;
                getNumBlocksAndThreads(kernel, s, maxBlocks, maxThreads, blocks, threads);
                // D2D 只在设备内复制 s 项。分开输入和输出，让较早写回的块不会覆盖其他块还没读的输入。
                // 每轮都可以复用 d_odata，从下标 0 开始写入更短的一组结果。
                checkCudaErrors(cudaMemcpy(d_intermediateSums, d_odata, s * sizeof(T), cudaMemcpyDeviceToDevice));
                reduce<T>(s, threads, blocks, kernel, d_intermediateSums, d_odata);

                // 更新下一轮仍需处理的元素数。0～2 版按每块 threads 项计算，其余按 2 * threads 项计算。
                if (kernel < 3) {
                    s = (s + threads - 1) / threads;
                }
                else {
                    s = (s + (threads * 2 - 1)) / (threads * 2);
                }
            }

            // 阈值允许提前结束且还有多项时，CPU 在本次计时内完成求和。needReadBack=false 避免稍后重复回读。
            if (s > 1) {
                // copy result from device to host
                checkCudaErrors(cudaMemcpy(h_odata, d_odata, s * sizeof(T), cudaMemcpyDeviceToHost));

                for (int i = 0; i < s; i++) {
                    gpu_result += h_odata[i];
                }

                needReadBack = false;
            }
        }

        // 等 GPU 完成这一次归约的所有阶段再停表。这里包含启动、跨轮 D2D 和等待的开销。
        cudaDeviceSynchronize();
        sdkStopTimer(&timer);
    }

    // GPU 已合并为一项时，所有计时结束后只回读最后一次的标量。重复 100 次也只返回一次求和结果。
    if (needReadBack) {
        // copy final sum from device to host
        checkCudaErrors(cudaMemcpy(&gpu_result, d_odata, sizeof(T), cudaMemcpyDeviceToHost));
    }
    checkCudaErrors(cudaFree(d_intermediateSums));
    return gpu_result;
}

////////////////////////////////////////////////////////////////////////////////
// This function calls benchmarkReduce multiple times for a range of array sizes
// and prints a report in CSV (comma-separated value) format that can be used
// for generating a "shmoo" plot showing the performance for each kernel
// variation over a wide range of input sizes.
////////////////////////////////////////////////////////////////////////////////
/**
 * -shmoo 走批量测时路径。当前循环 kernel < 8，覆盖编号 0～7。沿列看输入长度，沿行看实现。
 * 每个单元格都复用同一批随机数据的前 i 个元素，单位为毫秒。这里没有逐项执行 reduceCPU 校验。
 * 只想比较某两个版本的正确性时，分别用 -kernel 和 -n 走 runTest 的普通路径。
 */
template <class T> void shmoo(int minN, int maxN, int maxThreads, int maxBlocks, ReduceType datatype)
{
    // create random input data on CPU
    unsigned int bytes = maxN * sizeof(T);

    T *h_idata = (T *)malloc(bytes);

    for (int i = 0; i < maxN; i++) {
        // Keep the numbers small so we don't get truncation error in the sum
        if (datatype == REDUCE_INT) {
            h_idata[i] = (T)(rand() & 0xFF);
        }
        else {
            h_idata[i] = (rand() & 0xFF) / (T)RAND_MAX;
        }
    }

    // 按扫描的最大长度准备缓冲区，输出容量还受这个示例设定的 MAX_BLOCK_DIM_SIZE 限制。
    int maxNumBlocks = MIN(maxN / maxThreads, MAX_BLOCK_DIM_SIZE);

    // allocate mem for the result on host side
    T *h_odata = (T *)malloc(maxNumBlocks * sizeof(T));

    // allocate device memory and data
    T *d_idata = NULL;
    T *d_odata = NULL;

    checkCudaErrors(cudaMalloc((void **)&d_idata, bytes));
    checkCudaErrors(cudaMalloc((void **)&d_odata, maxNumBlocks * sizeof(T)));

    // copy data directly to device memory
    checkCudaErrors(cudaMemcpy(d_idata, h_idata, bytes, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_odata, h_idata, maxNumBlocks * sizeof(T), cudaMemcpyHostToDevice));

    // warm-up
    // 先让这些核函数各启动一次，减少首次使用对计时的影响。预热结果不会参与后面的校验或计时。
    for (int kernel = 0; kernel < 8; kernel++) {
        reduce<T>(maxN, maxThreads, maxNumBlocks, kernel, d_idata, d_odata);
    }

    int testIterations = 100;

    StopWatchInterface *timer = 0;
    sdkCreateTimer(&timer);

    // print headers
    printf("Time in milliseconds for various numbers of elements for each "
           "kernel\n\n\n");
    printf("Kernel");

    for (int i = minN; i <= maxN; i *= 2) {
        printf(", %d", i);
    }

    for (int kernel = 0; kernel < 8; kernel++) {
        printf("\n%d", kernel);

        for (int i = minN; i <= maxN; i *= 2) {
            // 换长度时清空计时器。每组单独重算启动参数，取该组 100 次归约的平均时间。
            sdkResetTimer(&timer);
            int numBlocks  = 0;
            int numThreads = 0;
            getNumBlocksAndThreads(kernel, i, maxBlocks, maxThreads, numBlocks, numThreads);

            float reduceTime;

            if (numBlocks <= MAX_BLOCK_DIM_SIZE) {
                benchmarkReduce(i,
                                numThreads,
                                numBlocks,
                                maxThreads,
                                maxBlocks,
                                kernel,
                                testIterations,
                                false,
                                1,
                                timer,
                                h_odata,
                                d_idata,
                                d_odata);
                reduceTime = sdkGetAverageTimerValue(&timer);
            }
            else {
                // 这一格因块数超限而跳过，-1 是标记值。
                reduceTime = -1.0;
            }

            printf(", %.5f", reduceTime);
        }
    }

    // cleanup
    sdkDeleteTimer(&timer);
    free(h_idata);
    free(h_odata);

    checkCudaErrors(cudaFree(d_idata));
    checkCudaErrors(cudaFree(d_odata));
}

////////////////////////////////////////////////////////////////////////////////
// The main function which runs the reduction test.
////////////////////////////////////////////////////////////////////////////////
/**
 * 主机主线。先看默认值和覆盖参数，再依次看内存准备、预热、benchmarkReduce 和 reduceCPU。
 * -n 指元素个数，-threads 指块内线程数上限，输出的 Workgroup 才是首轮实际每块线程数。
 * 例如 -n=8 的第 2 版实际用 8 个线程，第 3 版只用 4 个，两版都读取 8 个输入元素。
 */
template <class T> bool runTest(int argc, char **argv, ReduceType datatype)
{
    // 2^24 = 16,777,216 项。若 T 为 int，光输入就是 64 MiB。默认算法 7，首轮最多 64 块。
    int  size              = 1 << 24; // number of elements to reduce
    int  maxThreads        = 256;     // number of threads per block
    int  whichKernel       = 7;
    int  maxBlocks         = 64;
    bool cpuFinalReduction = false;
    int  cpuFinalThreshold = 1;

    if (checkCmdLineFlag(argc, (const char **)argv, "n")) {
        size = getCmdLineArgumentInt(argc, (const char **)argv, "n");
    }

    if (checkCmdLineFlag(argc, (const char **)argv, "threads")) {
        maxThreads = getCmdLineArgumentInt(argc, (const char **)argv, "threads");
    }

    if (checkCmdLineFlag(argc, (const char **)argv, "kernel")) {
        whichKernel = getCmdLineArgumentInt(argc, (const char **)argv, "kernel");
    }

    if (checkCmdLineFlag(argc, (const char **)argv, "maxblocks")) {
        maxBlocks = getCmdLineArgumentInt(argc, (const char **)argv, "maxblocks");
    }

    printf("%d elements\n", size);
    printf("%d threads (max)\n", maxThreads);

    // -cpufinal 直接让 CPU 收尾。省略它时，-cputhresh 指定剩余多少项以内交回 CPU，默认归约到 1 项。
    cpuFinalReduction = checkCmdLineFlag(argc, (const char **)argv, "cpufinal");

    if (checkCmdLineFlag(argc, (const char **)argv, "cputhresh")) {
        cpuFinalThreshold = getCmdLineArgumentInt(argc, (const char **)argv, "cputhresh");
    }

    bool runShmoo = checkCmdLineFlag(argc, (const char **)argv, "shmoo");

    if (runShmoo) {
        shmoo<T>(1, 33554432, maxThreads, maxBlocks, datatype);
    }
    else {
        // create random input data on CPU
        // 申请字节数要乘 sizeof(T)。h_ 前缀表示主机内存，d_ 前缀表示设备内存。
        unsigned int bytes = size * sizeof(T);

        T *h_idata = (T *)malloc(bytes);

        // int 取随机整数低 8 位，浮点路径还会除以 RAND_MAX。
        // T400 测试环境中前 8 项为 103、198、105、115、81、255、74、236，总和 1167。
        // 其他环境的 rand() 序列可能不同。把 1～8 换进算法才会得到图中的 36。
        for (int i = 0; i < size; i++) {
            // Keep the numbers small so we don't get truncation error in the sum
            if (datatype == REDUCE_INT) {
                h_idata[i] = (T)(rand() & 0xFF);
            }
            else {
                h_idata[i] = (rand() & 0xFF) / (T)RAND_MAX;
            }
        }

        int numBlocks  = 0;
        int numThreads = 0;
        getNumBlocksAndThreads(whichKernel, size, maxBlocks, maxThreads, numBlocks, numThreads);

        // 首轮只有一个块时它已经写出了总和，不需要为合并局部和再启动核函数。
        if (numBlocks == 1) {
            cpuFinalThreshold = 1;
        }

        // allocate mem for the result on host side
        // 每块只产出一个数。h_odata 用于 CPU 收尾，d_odata 既存首轮结果也供后续各轮复用。
        T *h_odata = (T *)malloc(numBlocks * sizeof(T));

        printf("%d blocks\n\n", numBlocks);

        // allocate device memory and data
        T *d_idata = NULL;
        T *d_odata = NULL;

        checkCudaErrors(cudaMalloc((void **)&d_idata, bytes));
        checkCudaErrors(cudaMalloc((void **)&d_odata, numBlocks * sizeof(T)));

        // copy data directly to device memory
        // 把输入传到显存。第二次拷贝只是初始化输出缓冲区，核函数会覆盖各块的输出位置。
        checkCudaErrors(cudaMemcpy(d_idata, h_idata, bytes, cudaMemcpyHostToDevice));
        checkCudaErrors(cudaMemcpy(d_odata, h_idata, numBlocks * sizeof(T), cudaMemcpyHostToDevice));

        // warm-up
        // 预热只做一次首轮启动。benchmarkReduce 首次开始计时前会同步，预热不计入 100 次平均值。
        reduce<T>(size, numThreads, numBlocks, whichKernel, d_idata, d_odata);

        int testIterations = 100;

        StopWatchInterface *timer = 0;
        sdkCreateTimer(&timer);

        T gpu_result = 0;

        gpu_result = benchmarkReduce<T>(size,
                                        numThreads,
                                        numBlocks,
                                        maxThreads,
                                        maxBlocks,
                                        whichKernel,
                                        testIterations,
                                        cpuFinalReduction,
                                        cpuFinalThreshold,
                                        timer,
                                        h_odata,
                                        d_idata,
                                        d_odata);

        // SDK 时钟读数是毫秒，乘 10^-3 转成秒。下方用原输入字节数 / 平均秒数 / 10^9 得到有效 GB/s。
        // 它反映本例计时范围内处理原数组的速率。共享内存访问、局部和的 D2D 等流量没有加进分子。
        double reduceTime = sdkGetAverageTimerValue(&timer) * 1e-3;
        printf("Reduction, Throughput = %.4f GB/s, Time = %.5f s, Size = %u Elements, "
               "NumDevsUsed = %d, Workgroup = %u\n",
               1.0e-9 * ((double)bytes) / reduceTime,
               reduceTime,
               size,
               1,
               numThreads);

        // compute reference solution
        // CPU 使用原输入求参考值，耗时不计入上面的性能数字。比较 int 时须注意总和能否用 int 表示。
        T cpu_result = reduceCPU<T>(h_idata, size);

        int    precision = 0;
        double threshold = 0;
        double diff      = 0;

        if (datatype == REDUCE_INT) {
            printf("\nGPU result = %d\n", (int)gpu_result);
            printf("CPU result = %d\n\n", (int)cpu_result);
        }
        else {
            // 浮点加法改变括号顺序可能改变舍入结果。精度控制打印位数，threshold 则按元素数放大绝对误差容限。
            if (datatype == REDUCE_FLOAT) {
                precision = 8;
                threshold = 1e-8 * size;
            }
            else {
                precision = 12;
                threshold = 1e-12 * size;
            }

            printf("\nGPU result = %.*f\n", precision, (double)gpu_result);
            printf("CPU result = %.*f\n\n", precision, (double)cpu_result);

            diff = fabs((double)gpu_result - (double)cpu_result);
        }

        // cleanup
        // 计时器由 SDK 销毁。malloc 配 free，cudaMalloc 配 cudaFree。中间设备缓冲区已在 benchmarkReduce 中释放。
        sdkDeleteTimer(&timer);
        free(h_idata);
        free(h_odata);

        checkCudaErrors(cudaFree(d_idata));
        checkCudaErrors(cudaFree(d_odata));

        // 整数直接判等，浮点数比较两端之差的绝对值。同一次计算的加法顺序可以不同。
        if (datatype == REDUCE_INT) {
            return (gpu_result == cpu_result);
        }
        else {
            return (diff < threshold);
        }
    }

    // shmoo 只生成时间表，走到这里返回 true。它没有把表中每一格与 CPU 参考结果对照。
    return true;
}

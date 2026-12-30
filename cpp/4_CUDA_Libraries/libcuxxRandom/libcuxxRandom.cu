/* Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

/* This sample demonstrates the random-number facilities added to libcu++
 * in CCCL 3.3: <cuda/std/random> now offers host- and device-compatible
 * implementations of the standard C++ distributions (uniform, normal,
 * Poisson, Bernoulli, ...), and backports the C++26 Philox counter-based
 * engines. <cuda/random> adds cuda::pcg64 as an NVIDIA extension (the
 * same generator NumPy uses by default).
 *
 * A kernel draws many samples from four different distributions on each
 * thread and the host computes empirical summary statistics, comparing
 * them to the theoretical mean / variance / probability.
 */

/* Includes, system */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

/* Includes, cuda */
#include <cuda_runtime.h>
#include <helper_cuda.h>

// 先看 main 决定规模，再进入 sample_kernel 跟踪线程 2 的前两轮。最后看 CPU 如何汇总全部线程的结果。
// 同目录 libcuxxRandom.html 可切换 1 个块与 64 个块，对照相同线程的样本值、写入下标和四张直方图。
/* Includes, cccl */
// <cuda/random> 提供 CUDA 扩展 pcg64，<cuda/std/random> 提供标准库风格的分布及 Philox 引擎。
#include <cuda/random>
#include <cuda/std/random>

// 两个 256 的含义不同。前者决定每块的线程数，后者决定每个线程执行多少轮，每轮给四路输出各写一项。
#define THREADS_PER_BLOCK  256
#define SAMPLES_PER_THREAD 256

/* Per-thread kernel: seed a PCG engine, draw samples from four
 * distributions, and also pull Philox output through a Bernoulli dist
 * to show that distributions work with any engine. */
// 引擎产生伪随机整数序列，分布对象利用它抽取目标样本。引擎和分布都属于当前线程，跨轮次保留状态。
__global__ void sample_kernel(unsigned long long base_seed,
                              int                num_samples_per_thread,
                              float             *uniform_out,
                              float             *normal_out,
                              int               *poisson_out,
                              int               *bernoulli_out)
{
    // 默认 gridDim.x=64，blockDim.x=256，总线程数 16384。块 0 的线程 2 全局编号为 2。
    const int tid           = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_threads = gridDim.x * blockDim.x;

    // 种子取基础值加全局编号。线程 2 的种子为 0xC0FFEE02，块 1 的线程 2 则要再加 256。
    // 临时实验让首块所有线程用同一对种子和同一调用顺序，256 个线程逐轮抽到了相同的四元组。
    // 加 tid 避免了这种直接重复。仅凭不同种子不能证明各条序列严格独立，实际划分方法还取决于算法要求。
    cuda::pcg64 rng(base_seed + static_cast<unsigned long long>(tid));

    // 均匀分布在 [0,1) 的等宽区间取值概率相同，例如蒙特卡洛估计圆周率时的横、纵坐标。
    cuda::std::uniform_real_distribution<float> uniform_dist(0.0f, 1.0f);
    // 正态分布的两个参数是均值和标准差。这里允许负数，可用作近似高斯读出噪声的基础样本。
    cuda::std::normal_distribution<float>       normal_dist(0.0f, 1.0f);
    // 泊松分布给出非负整数计数。平均到达次数为 4，不要求每次都得到 4，可用于简化的光子到达模拟。
    cuda::std::poisson_distribution<int>        poisson_dist(4.0);
    // 伯努利分布以 0.25 的概率返回 true，适合生成随机掩码。单个线程的四次抽样未必刚好出现一次 true。
    cuda::std::bernoulli_distribution           bernoulli_dist(0.25);

    // 这个引擎单独给伯努利分布使用。线程 2 取 0xC0FFEE00+17+2=0xC0FFEE13，17 是本例选的偏移。
    cuda::std::philox4x32 philox(static_cast<cuda::std::uint32_t>(base_seed + 17u + tid));

    // 引擎和分布在循环外构造。若每一轮都用同一颗种子重新初始化所有对象，序列会从头开始。
    for (int i = 0; i < num_samples_per_thread; ++i) {
        // 把每个输出看成 256 行、16384 列。行号是 i，列号是 tid，线程 2 依次写 2、16386、32770，末轮写 4177922。
        // 对同一轮的同一条写指令，连续线程访问连续元素，便于合并访存。若改成 tid×256+i，相邻线程相隔 1024 字节。
        // 两个不同的 (i,tid) 不会写到同一格，也不需要读其他线程的结果，循环内无需块级同步。
        const int idx      = i * total_threads + tid;
        // T400、CCCL 3.3.3 上线程 2 实测，依次为均匀、正态、泊松、伯努利，浮点显示六位小数。
        // i=0  idx=2       {0.171602, -1.180200, 4, 0}
        // i=1  idx=16386   {0.491071,  0.463207, 2, 0}
        // 前三行依次使用同一个 rng。改变调用顺序或加一次抽样，后续 PCG64 的取数位置就可能改变。
        uniform_out[idx]   = uniform_dist(rng);
        // 这个版本的正态分布成对生成样本，返回第一个并缓存第二个。线程 2 的前四轮仅为正态采样
        // 调用 PCG64 的次数为 2、0、6、0。第 1 轮直接返回缓存的 0.463207，第 2 轮经历重试。
        normal_out[idx]    = normal_dist(rng);
        // 当前参数 4 小于 10，库在这个分支中可能连续抽取多个均匀数。一次分布调用与一次引擎调用要分开统计。
        poisson_out[idx]   = poisson_dist(rng);
        // 这里用条件表达式把布尔值写成 1 或 0。与前三路分开使用 Philox，便于独立观察这一路。
        bernoulli_out[idx] = bernoulli_dist(philox) ? 1 : 0;
    }
}

// CPU 汇总一整路样本。GPU 负责抽样，样本均值和方差是主机代码统计的。
template <typename T>
static void summarize(const std::vector<T> &samples, double expected_mean, double expected_var, const char *label)
{
    const size_t n   = samples.size();
    double       sum = 0.0;
    for (const auto v : samples)
        sum += static_cast<double>(v);
    // 第一遍求均值。第二遍累加每个值与均值之差的平方，用 double 累加，最后除以 n-1 得到样本方差。
    const double mean = sum / static_cast<double>(n);
    double       sq   = 0.0;
    for (const auto v : samples) {
        const double d = static_cast<double>(v) - mean;
        sq += d * d;
    }
    const double var = sq / static_cast<double>(n - 1);
    // 打印中的 exp 表示理论参考值。显示四位小数，看到 0.0000 也可能是接近零的小数舍入后的结果。
    printf("%-24s n=%zu  mean=%.4f (exp %.4f)   var=%.4f (exp %.4f)\n",
           label,
           n,
           mean,
           expected_mean,
           var,
           expected_var);
}

// 每个输出只能是 0 或 1。求和恰好得到成功次数，除以总数就是 1 的样本比例。
static void summarize_bernoulli(const std::vector<int> &samples, double expected_p)
{
    long long ones = 0;
    for (int v : samples)
        ones += v;
    const double p = static_cast<double>(ones) / static_cast<double>(samples.size());
    printf("%-24s n=%zu  p(1)=%.4f (exp %.4f)\n", "bernoulli(0.25):", samples.size(), p, expected_p);
}

int main(int argc, char **argv)
{
    // 在仓库根目录直接运行 ./build/libcuxxRandom/libcuxxRandom，或在命令后加 --blocks 1。
    // 参数名和数字分开写。改为单块后线程 2 的第 1 轮仍得到同样四个值，但写入下标变成 1×256+2=258。
    int num_blocks = 64;
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "--blocks") == 0)
            num_blocks = atoi(argv[i + 1]);
    }
    if (num_blocks <= 0)
        num_blocks = 1;

    int devID = findCudaDevice(argc, (const char **)argv);
    cudaDeviceProp props;
    checkCudaErrors(cudaGetDeviceProperties(&props, devID));
    printf("Device: %s (Compute Capability %d.%d)\n\n", props.name, props.major, props.minor);

    // 默认每种分布各有 64×256×256=4194304 个结果。先转换到 size_t，再计算元素总数和分配字节数。
    const int    total_threads = num_blocks * THREADS_PER_BLOCK;
    const size_t n             = static_cast<size_t>(total_threads) * SAMPLES_PER_THREAD;
    printf("Drawing %zu samples per distribution (%d blocks x %d threads x %d samples/thread)\n\n",
           n,
           num_blocks,
           THREADS_PER_BLOCK,
           SAMPLES_PER_THREAD);

    // 两个 float 数组、两个 int 数组，在这里每个元素都是 4 字节。每路 16 MiB，四路设备输出共 64 MiB。
    float *d_uniform   = nullptr;
    float *d_normal    = nullptr;
    int   *d_poisson   = nullptr;
    int   *d_bernoulli = nullptr;
    checkCudaErrors(cudaMalloc(&d_uniform, n * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_normal, n * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_poisson, n * sizeof(int)));
    checkCudaErrors(cudaMalloc(&d_bernoulli, n * sizeof(int)));

    // 固定种子便于在相同版本、相同线程编号和相同调用顺序下复现实验。这里每次启动都会重新构造各线程的引擎。
    const unsigned long long seed = 0xC0FFEE00ULL;
    sample_kernel<<<num_blocks, THREADS_PER_BLOCK>>>(
        seed, SAMPLES_PER_THREAD, d_uniform, d_normal, d_poisson, d_bernoulli);
    // 先检查启动错误，再让主机等待设备完成，确保后续统计使用的四个输出数组都已写好。
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());

    std::vector<float> uniform(n), normal(n);
    std::vector<int>   poisson(n), bernoulli(n);
    checkCudaErrors(cudaMemcpy(uniform.data(), d_uniform, n * sizeof(float), cudaMemcpyDeviceToHost));
    checkCudaErrors(cudaMemcpy(normal.data(), d_normal, n * sizeof(float), cudaMemcpyDeviceToHost));
    checkCudaErrors(cudaMemcpy(poisson.data(), d_poisson, n * sizeof(int), cudaMemcpyDeviceToHost));
    checkCudaErrors(cudaMemcpy(bernoulli.data(), d_bernoulli, n * sizeof(int), cudaMemcpyDeviceToHost));

    // 默认配置 T400 实测均值和样本方差：均匀约 0.5001、0.0834，正态约 0.0000、0.9999，泊松约 4.0004、4.0025。
    summarize(uniform, /*mean=*/0.5, /*var=*/1.0 / 12.0, "uniform(0,1):");
    summarize(normal, /*mean=*/0.0, /*var=*/1.0, "normal(0,1):");
    summarize(poisson, /*mean=*/4.0, /*var=*/4.0, "poisson(lambda=4):");
    // 这次 4194304 项里有 1050657 个 1，占约 25.05%。不同样本量会带来统计波动。
    summarize_bernoulli(bernoulli, /*p=*/0.25);

    printf("\nEngines exercised: cuda::pcg64 (NumPy-compatible) and cuda::std::philox4x32 (C++26)\n");

    // 四块设备内存由调用者逐个释放，CPU 上的四个 vector 离开作用域时自行释放。
    checkCudaErrors(cudaFree(d_uniform));
    checkCudaErrors(cudaFree(d_normal));
    checkCudaErrors(cudaFree(d_poisson));
    checkCudaErrors(cudaFree(d_bernoulli));

    // Done 表示流程执行完毕。原例只打印理论值和统计结果，没有依据偏差设置失败条件。
    printf("Done\n");
    return EXIT_SUCCESS;
}

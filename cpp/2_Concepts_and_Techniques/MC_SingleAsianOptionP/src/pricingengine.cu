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

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <numeric>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

#include "../inc/pricingengine.h"

namespace cg = cooperative_groups;
#include <curand_kernel.h>

#include "../inc/asianoption.h"
#include "../inc/cudasharedmem.h"

using std::string;
using std::vector;

// 对照估算 π 的例子看，一个样本从二维点变成了一条完整的价格路径，样本贡献从 0 或 1 变成了到期收益。
// 可以先找 PricingEngine::operator() 末尾的三次启动，再依次读 initRNG、generatePaths、computeValue。
// 示例目录里的 MC_SingleAsianOptionP.html 能回放线程 1281 实际生成的 8 条路径，图中只在显示时舍入数值。
// RNG init kernel
__global__ void initRNG(curandState *const rngStates, const unsigned int seed)
{
    // Determine thread ID
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialise the RNG
    // 默认 seed = 1234。tid 用作子序列号，偏移量为 0，每个线程初始化一份状态，之后可以接着模拟多条路径。
    curand_init(seed, tid, 0, &rngStates[tid]);
}

// curand_normal 生成标准正态变量 Z。drift + diffusion × Z 是这一步的对数收益，取指数得到正的价格倍数。
// 倍数为 1.02 表示价格上涨 2%，0.99 表示下跌 1%。传入状态的引用使下一次调用能从更新后的位置继续取数。
__device__ inline float getPathStep(float &drift, float &diffusion, curandState &state)
{
    return expf(drift + diffusion * curand_normal(&state));
}
// 双精度分支使用对应的正态数接口和指数函数。多出的小数位不能消除有限路径数造成的采样波动。
__device__ inline double getPathStep(double &drift, double &diffusion, curandState &state)
{
    return exp(drift + diffusion * curand_normal_double(&state));
}

// Path generation kernel
template <typename Real>
__global__ void generatePaths(Real *const                    paths,
                              curandState *const             rngStates,
                              const AsianOption<Real> *const option,
                              const unsigned int             numSims,
                              const unsigned int             numTimesteps)
{
    // Determine thread ID
    unsigned int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int step = gridDim.x * blockDim.x;

    // Compute parameters
    // 在这个几何布朗运动模型里，漂移项按 dt 缩放，随机扰动的标准差按 sqrt(dt) 缩放。
    // 默认 r = 0.03、sigma = 0.20、dt = 1/261。一步的漂移约 0.00003831，扰动系数约 0.01238。
    Real drift     = (option->r - static_cast<Real>(0.5) * option->sigma * option->sigma) * option->dt;
    Real diffusion = option->sigma * sqrt(option->dt);

    // Initialise the RNG
    // CPU 之前已启动 initRNG。此处每个线程从显存读出自己的状态，局部副本在外层循环的所有路径间连续推进。
    curandState localState = rngStates[tid];

    // 外层 i 是路径号。T400 默认 step = 97 × 128 = 12416，100000 = 8 × 12416 + 672。
    // 块 10 的线程 1 即 tid = 1281，处理 1281、13697、26113、38529、50945、63361、75777、88193。
    // 不同路径可以分给不同线程。同一路径的下一天依赖前一天的价格，下面的 t 循环由该线程按顺序执行。
    for (unsigned int i = tid; i < numSims; i += step) {
        // Shift the output pointer
        // 可以把 paths 看成 87 行 × 100000 列，行号为观测下标 t，列号为路径号 i。这里先指到第 0 行第 i 列。
        Real *output = paths + i;

        // Simulate the path
        // 每条路径都重新从倍率 1 出发，初始价是 spot × 1。随机状态在外层继续推进，避免换路径时重放相同的涨跌。
        Real s = static_cast<Real>(1);

        // 先乘再写，所以 t = 0 存的是第 1 天结束时相对初始价的累计倍数，初始价 40 本身不占一个观测位置。
        // output 每轮前进 numSims 个元素，即下移一行。线程 1281 先写 1281、101281、201281，最后写 8601281。
        // 同一个 t 上，线程 1282 就写在它旁边。这种布局让相邻线程的全局内存访问连续。
        for (unsigned int t = 0; t < numTimesteps; t++, output += numSims) {
            // 举例，前两天分别乘 1.02、0.99，s 从 1 变到 1.02，再变到 1.0098。第二天价格为 40 × 1.0098 = 40.392。
            s *= getPathStep(drift, diffusion, localState);
            // 实测路径 1281 前三次保存的 s 约为 1.022378、1.015856、1.011557。读回第一项乘以 40，得到约 40.8951。
            *output = s;
        }
    }
}

template <typename Real> __device__ Real reduce_sum(Real in, cg::thread_block cta)
{
    // inc/cudasharedmem.h 按 Real 选择动态共享内存数组。保存的是每线程的收益和，float、double 分别占 4、8 字节。
    SharedMemory<Real> sdata;

    // Perform first level of reduction:
    // - Write to shared memory
    unsigned int ltid = threadIdx.x;

    // 先把每个线程的部分和放在自己的槽里。第一次同步后才能去读其他线程刚写入的值。
    sdata[ltid] = in;
    cg::sync(cta);

    // Do reduction in shared mem
    // 默认从步长 64 折半到 1。每轮末尾所有线程都同步，确保下一轮能读到本轮已经相加的结果。
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (ltid < s) {
            sdata[ltid] += sdata[ltid + s];
        }

        cg::sync(cta);
    }

    return sdata[0];
}

// Valuation kernel
template <typename Real>
__global__ void computeValue(Real *const                    values,
                             const Real *const              paths,
                             const AsianOption<Real> *const option,
                             const unsigned int             numSims,
                             const unsigned int             numTimesteps)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // Determine thread ID
    unsigned int bid  = blockIdx.x;
    unsigned int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int step = gridDim.x * blockDim.x;

    // sumPayoffs 在路径循环外，只清零一次。下面的 avg 每换一条路径都重置，因为每条路径要分别计算收益。
    Real sumPayoffs = static_cast<Real>(0);

    for (unsigned int i = tid; i < numSims; i += step) {
        // Shift the input pointer
        // 读取路径 i 时沿用写入时的布局。path 跳过一整行取下一天，读的是 paths[t × numSims + i]。
        const Real *path = paths + i;
        // Compute the arithmetic average
        Real avg = static_cast<Real>(0);

        // 核函数之间靠同一流的执行顺序衔接，读这里的 d_paths 时，前一个核函数已完成所有路径写入。
        for (unsigned int t = 0; t < numTimesteps; t++, path += numSims) {
            avg += *path;
        }

        // 先把累计倍数相加，再乘初始价并除以观测次数，得到这一条路径的算术平均价格。
        // 例如路径 1281 的末日价约 49.8490，87 次均价约 44.8029。这里使用后者，默认 Call 的收益约为 9.8029。
        avg = avg * option->spot / numTimesteps;
        // Compute the payoff
        Real payoff = avg - option->strike;

        // 默认 Call 看均价高出执行价多少。Put 在取最大值之前把差值反过来，改为看执行价高出均价多少。
        if (option->type == AsianOption<Real>::Put) {
            payoff = -payoff;
        }

        // 先逐条路径取 max，再在路径之间求平均。这个截断阻止一条路径的负差值冲掉另一条的正收益。
        // 同一线程接下来的路径 13697、26113，末日价约 32.9265、31.0369，都低于执行价 35。
        // 但均价约为 34.7728、37.3781，所以收益分别为 0、2.3781。两条收益的平均值约 1.1891。
        // 如果提前把这两条均价合并再减 35，只得到约 1.0755，算的就不是示例要求的结果了。
        payoff = max(static_cast<Real>(0), payoff);
        // Accumulate payoff locally
        // 默认单精度下，线程 1281 的 8 条路径收益加起来约为 28.75639。这里还没有做跨路径平均或折现。
        sumPayoffs += payoff;
    }

    // Reduce within the block
    // 每块把所有线程的局部和相加，块 10 实测约 5358.13。只有块内线程 0 负责写入 values[10]。
    sumPayoffs = reduce_sum<Real>(sumPayoffs, cta);

    // Store the result
    if (threadIdx.x == 0) {
        values[bid] = sumPayoffs;
    }
}

template <typename Real>
PricingEngine<Real>::PricingEngine(unsigned int numSims,
                                   unsigned int device,
                                   unsigned int threadBlockSize,
                                   unsigned int seed)
    : m_numSims(numSims)
    , m_device(device)
    , m_threadBlockSize(threadBlockSize)
    , m_seed(seed)
{
}

// test.cpp 的 pricer(option) 进入这里。option 是 CPU 端对象的引用，最后通过 option.value 将结果交回调用方。
template <typename Real> void PricingEngine<Real>::operator()(AsianOption<Real> &option)
{
    cudaError_t               cudaResult = cudaSuccess;
    struct cudaDeviceProp     deviceProperties;
    struct cudaFuncAttributes funcAttributes;

    // Get device properties
    cudaResult = cudaGetDeviceProperties(&deviceProperties, m_device);

    if (cudaResult != cudaSuccess) {
        string msg("Could not get device properties: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Check precision is valid
    unsigned int deviceVersion = deviceProperties.major * 10 + deviceProperties.minor;

    if (typeid(Real) == typeid(double) && deviceVersion < 13) {
        throw std::runtime_error("Device does not have double precision support");
    }

    // Attach to GPU
    cudaResult = cudaSetDevice(m_device);

    if (cudaResult != cudaSuccess) {
        string msg("Could not set CUDA device: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Determine how to divide the work between cores
    dim3 block;
    dim3 grid;
    block.x = m_threadBlockSize;
    grid.x  = (m_numSims + m_threadBlockSize - 1) / m_threadBlockSize;

    // Aim to launch around ten or more times as many blocks as there
    // are multiprocessors on the target device.
    unsigned int blocksPerSM = 10;
    unsigned int numSMs      = deviceProperties.multiProcessorCount;

    // 本机 6 个 SM。默认的 782 个块依次右移为 391、195、97，三个核函数用相同的网格和块长。
    while (grid.x > 2 * blocksPerSM * numSMs) {
        grid.x >>= 1;
    }

    // Get initRNG function properties and check the maximum block size
    // 下面分别查询三个核函数的资源限制。相同块长要对初始化、路径模拟和收益归约三个阶段都合法。
    cudaResult = cudaFuncGetAttributes(&funcAttributes, initRNG);

    if (cudaResult != cudaSuccess) {
        string msg("Could not get function attributes: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    if (block.x > (unsigned int)funcAttributes.maxThreadsPerBlock) {
        throw std::runtime_error("Block X dimension is too large for initRNG kernel");
    }

    // Get generatePaths function properties and check the maximum block size
    cudaResult = cudaFuncGetAttributes(&funcAttributes, generatePaths<Real>);

    if (cudaResult != cudaSuccess) {
        string msg("Could not get function attributes: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    if (block.x > (unsigned int)funcAttributes.maxThreadsPerBlock) {
        throw std::runtime_error("Block X dimension is too large for generatePaths kernel");
    }

    // Get computeValue function properties and check the maximum block size
    cudaResult = cudaFuncGetAttributes(&funcAttributes, computeValue<Real>);

    if (cudaResult != cudaSuccess) {
        string msg("Could not get function attributes: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    if (block.x > (unsigned int)funcAttributes.maxThreadsPerBlock) {
        throw std::runtime_error("Block X dimension is too large for computeValue kernel");
    }

    // Setup problem on GPU
    // d_option 是所有路径共用的一份参数副本。GPU 读取 spot、strike 等输入，最终的 value 在 CPU 上计算。
    AsianOption<Real> *d_option = 0;
    cudaResult                  = cudaMalloc((void **)&d_option, sizeof(AsianOption<Real>));

    if (cudaResult != cudaSuccess) {
        string msg("Could not allocate memory on device for option data: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    cudaResult = cudaMemcpy(d_option, &option, sizeof(AsianOption<Real>), cudaMemcpyHostToDevice);

    if (cudaResult != cudaSuccess) {
        string msg("Could not copy data to device: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Allocate memory for paths
    Real *d_paths      = 0;
    // 步数取期限除以单步时间再转成整数。默认 (1/3) / (1/261) 得到 87，若自定义期限需注意截断。
    int   numTimesteps = static_cast<int>(option.tenor / option.dt);
    // 默认存 100000 × 87 = 8700000 个累计倍数，单精度 34800000 字节，双精度 69600000 字节。
    // 保留整条路径便于后续复用。若业务只需要本例的均价，也可以考虑模拟时就累加，省下这张大表的写入和回读。
    cudaResult         = cudaMalloc((void **)&d_paths, m_numSims * numTimesteps * sizeof(Real));

    if (cudaResult != cudaSuccess) {
        string msg("Could not allocate memory on device for paths: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Allocate memory for RNG states
    curandState *d_rngStates = 0;
    // RNG 状态按线程分配，默认 12416 份。每个线程会连续使用同一份局部状态，不用为每个观测位置分配状态。
    cudaResult               = cudaMalloc((void **)&d_rngStates, grid.x * block.x * sizeof(curandState));

    if (cudaResult != cudaSuccess) {
        string msg("Could not allocate memory on device for RNG state: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Allocate memory for result
    Real *d_values = 0;
    // 结果按块分配，默认只留 97 个小计。CPU 不需要知道每条路径的具体价格就能完成最后的平均。
    cudaResult     = cudaMalloc((void **)&d_values, grid.x * sizeof(Real));

    if (cudaResult != cudaSuccess) {
        string msg("Could not allocate memory on device for partial results: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Initialise RNG
    // 三次启动在同一默认流中按顺序执行。第一步写状态，第二步读状态并写路径，第三步读路径并写块小计。
    initRNG<<<grid, block>>>(d_rngStates, m_seed);

    // Generate paths
    generatePaths<Real><<<grid, block>>>(d_paths, d_rngStates, d_option, m_numSims, numTimesteps);

    // Compute value
    // 第三个启动参数为每块预留动态共享内存。128 个 float 需要 512 字节，换成 double 则需要 1024 字节。
    computeValue<<<grid, block, block.x * sizeof(Real)>>>(d_values, d_paths, d_option, m_numSims, numTimesteps);

    // Copy partial results back
    vector<Real> values(grid.x);
    // 设备到主机的同步拷贝成功返回后，CPU 才读取这 97 个数。单精度拷回 388 字节，双精度拷回 776 字节。
    cudaResult = cudaMemcpy(&values[0], d_values, grid.x * sizeof(Real), cudaMemcpyDeviceToHost);

    if (cudaResult != cudaSuccess) {
        string msg("Could not copy partial results to host: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Complete sum-reduction on host
    // 用 Real 类型的 0 开始求和，保留浮点部分。若改用整数 0，std::accumulate 会按整数累加，导致小数丢失。
    option.value = std::accumulate(values.begin(), values.end(), static_cast<Real>(0));

    // Compute the mean
    // 第二次平均针对所有路径的收益。分母为 100000，包含收益为 0 的路径。默认单精度实测平均收益约 5.223544。
    option.value /= m_numSims;

    // Discount to present value
    // 结果从到期时刻折算到当前时刻。年利率 0.03 乘期限 1/3 得到 0.01，5.223544 × exp(-0.01) 约为 5.17157。
    option.value *= exp(-option.r * option.tenor);

    // Cleanup
    // 正常路径依次释放参数副本、整张路径表、线程状态和块小计。主机上的 option.value 已经保存好，返回后仍有效。
    if (d_option) {
        cudaFree(d_option);
        d_option = 0;
    }

    if (d_paths) {
        cudaFree(d_paths);
        d_paths = 0;
    }

    if (d_rngStates) {
        cudaFree(d_rngStates);
        d_rngStates = 0;
    }

    if (d_values) {
        cudaFree(d_values);
        d_values = 0;
    }
}

// Explicit template instantiation
template class PricingEngine<float>;
template class PricingEngine<double>;

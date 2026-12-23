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

// 本例用伪随机点估计 π。先看 computeValue 中一个点怎样记分，回到 initRNG 看点从哪里来，
// 再读 PiEstimator::operator() 看 CPU 怎样分配工作、发起两个核函数、合计每块命中数。
// 上一级目录的 MC_EstimatePiInlineP.html 可回放落点、256 个种子的误差和 1281 号线程。
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <numeric>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

#include "../inc/piestimator.h"

namespace cg = cooperative_groups;
// 这里直接在设备函数里调用 cuRAND。Inline 指随用随生成，P 表示伪随机。
// 主机只需给每个线程留一份生成器状态，无需提前为全部 N 个点分配 x、y 两个数组。
#include <curand_kernel.h>

using std::string;
using std::vector;

// RNG init kernel
// 一个线程初始化一份属于自己的状态。两个核函数使用相同的网格和块尺寸，
// 所以 computeValue 中相同的全局 tid 可以取回这里写好的那一份。
__global__ void initRNG(curandState *const rngStates, const unsigned int seed)
{
    // Determine thread ID
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialise the RNG
    // 四个参数依次是种子、子序列号、在该子序列中的起始偏移、存放状态的设备地址。
    // 本例的 curandState 对应 XORWOW。固定 seed=1234 方便复现，用 tid 选不同子序列。
    // 若所有线程都从同一个 (seed, 0, 0) 开始，就会重复相同的点，名义样本数再多也缺乏新信息。
    curand_init(seed, tid, 0, &rngStates[tid]);
}

// 调用方传入本线程命中数，返回整个块的命中数。归约用的是整数，单、双精度路径共用这段代码。
__device__ unsigned int reduce_sum(unsigned int in, cg::thread_block cta)
{
    // 每块独享一段动态共享内存。启动参数给出字节数，默认 128 × sizeof(unsigned int) = 512。
    extern __shared__ unsigned int sdata[];

    // Perform first level of reduction:
    // - Write to shared memory
    unsigned int ltid = threadIdx.x;

    // 线程 1281 在第 10 号块的局部下标是 1，实测它写 sdata[1] = 7。写完后所有线程会合，
    // 保证后面第一次相加时已经能安全读取同块其他线程的槽位。
    sdata[ltid] = in;
    cg::sync(cta);

    // Do reduction in shared mem
    // 默认块长 128，步长依次为 64、32、16、8、4、2、1。步长 64 时，局部线程 1
    // 累加槽位 1 与 65。步长 1 时，局部线程 0 合并槽位 0 和 1，得到整块结果。
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (ltid < s) {
            sdata[ltid] += sdata[ltid + s];
        }

        // 即使 ltid >= s 不做加法，也要到达同步点。下一轮会读其他线程刚写完的部分和。
        cg::sync(cta);
    }

    return sdata[0];
}

// 这里的 x 和 y 是输出引用，state 也按引用传入，连续两次抽样和后续循环都在推进同一份状态。
// 单精度 curand_uniform 的范围为 (0,1]。讨论面积和期望时用连续均匀分布近似这些离散浮点值。
__device__ inline void getPoint(float &x, float &y, curandState &state)
{
    x = curand_uniform(&state);
    y = curand_uniform(&state);
}
// Real=double 时由重载选择双精度接口。本次使用的 XORWOW 实现每个 double 消耗两次底层输出，
// 每个 float 消耗一次。相同种子下坐标序列也可能不同，不能用一次估计的误差判断两种精度的优劣。
__device__ inline void getPoint(double &x, double &y, curandState &state)
{
    x = curand_uniform_double(&state);
    y = curand_uniform_double(&state);
}

// Estimator kernel
// 理想模型中，从单位正方形独立均匀取 (x,y)。半径 1 的四分之一圆面积占比为 p = π/4。
// 每个点的分数 H 只有 0 或 1，E[H] = p。N 次分数相加得到命中数 K，最后用 4K/N 估计 π。
// 推广到渲染时可以把分数换成光照贡献。若按非均匀密度采样，积分的样本贡献还需按密度加权。
template <typename Real>
__global__ void computeValue(unsigned int *const results, curandState *const rngStates, const unsigned int numSims)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // Determine thread ID
    // bid 决定把块结果写到哪里，tid 选择本线程的随机数状态，step 是本次网格启动的总线程数。
    // 以默认参数和 6 个 SM 的 T400 为例，块 10 内的线程 1 对应 tid = 10×128+1 = 1281。
    unsigned int bid  = blockIdx.x;
    unsigned int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int step = gridDim.x * blockDim.x;

    // Initialise the RNG
    // 先从显存读取一次状态，再用线程私有副本生成多个点。实际放寄存器还是局部内存由编译器决定。
    // 本核函数没有把推进后的 localState 写回。若原封不动地再启动一次，就会从同一初态重复采样。
    curandState localState = rngStates[tid];

    // Count the number of points which lie inside the unit quarter-circle
    unsigned int pointsInside = 0;

    // 步长 97×128 = 12416。i 是全局样本编号，控制循环次数，坐标本身由 localState 生成。
    // 100000 = 8×12416 + 672，所以线程 0～671 各取 9 个点，其余线程各取 8 个点。
    // 671 + 8×12416 = 99999，刚好是最后一个合法样本。换成线程 672 就达到上界 100000。
    for (unsigned int i = tid; i < numSims; i += step) {
        Real x;
        Real y;
        // 默认单精度、种子 1234 时，线程 1281 实测处理的 i 为
        // 1281、13697、26113、38529、50945、63361、75777、88193。
        // 下一次 i=100609 已越界。第一次 (0.177691, 0.295131) 命中，第二次
        // (0.359970, 0.961131) 未命中，其余六次都命中，循环结束时 pointsInside = 7。
        getPoint(x, y, localState);
        Real l2norm2 = x * x + y * y;

        // 直接比较距离平方和半径平方，省去 sqrt。源码用严格小于，浮点计算恰好为 1 时记 0。
        // 这里不依赖 π 的已知值，PI 常量只在主机测试里用于比较误差。
        if (l2norm2 < static_cast<Real>(1)) {
            pointsInside++;
        }
    }

    // Reduce within the block
    // 各线程先独立计数。虽然循环次数可能不同，退出循环之后所有线程都会参加同一次块内归约。
    // 调用前 pointsInside 表示个人贡献，返回后表示整块总和。第 10 号块从 128 份计数合出 809。
    pointsInside = reduce_sum(pointsInside, cta);

    // Store the result
    // 每块只有局部线程 0 写一个槽位。块 10 的这个线程是全局 1280 号，负责写 results[10] = 809。
    // 全局 1281 号虽然贡献了 7 次命中，却无需自己写回。各块写不同下标，无需跨块原子加。
    if (threadIdx.x == 0) {
        results[bid] = pointsInside;
    }
}

// 构造时只保存配置。test.cpp 中创建 estimator 后，再执行 estimator() 才会走下面的计算流程。
template <typename Real>
PiEstimator<Real>::PiEstimator(unsigned int numSims,
                               unsigned int device,
                               unsigned int threadBlockSize,
                               unsigned int seed)
    : m_numSims(numSims)
    , m_device(device)
    , m_threadBlockSize(threadBlockSize)
    , m_seed(seed)
{
}

// CPU 端的一次完整估计。查询设备 → 选网格 → 准备状态和块结果 → 发起 GPU 计算 → 汇总并释放显存。
template <typename Real> Real PiEstimator<Real>::operator()()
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
    if (typeid(Real) == typeid(double)
        && (deviceProperties.major < 1 || (deviceProperties.major == 1 && deviceProperties.minor < 3))) {
        throw std::runtime_error("Device does not have double precision support");
    }

    // Attach to GPU
    // 选定设备后，后续的显存分配与核函数启动使用这张卡。numSMs 会影响最终启动规模。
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
    // 先假设一线程只负责一个样本，向上取整。N=100000、每块 128 线程，初始需要 782 块。
    grid.x  = (m_numSims + m_threadBlockSize - 1) / m_threadBlockSize;

    // Aim to launch around ten or more times as many blocks as there
    // are multiprocessors on the target device.
    unsigned int blocksPerSM = 10;
    unsigned int numSMs      = deviceProperties.multiProcessorCount;

    // T400 有 6 个 SM，阈值 2×10×6 = 120。整数右移依次得到 391、195、97，至此停止。
    // 这是选取整个网格块数的经验规则。不能据此推断每个 SM 同时驻留 10 个块。
    // 缩小网格节省了状态空间，未覆盖完的样本由 computeValue 的跨步循环接着处理。
    while (grid.x > 2 * blocksPerSM * numSMs) {
        grid.x >>= 1;
    }

    // Get initRNG function properties and check the maximum block size
    // 分别查两个核函数，因为它们对线程块大小的限制可能不同。主机还会检查设备的维度上限。
    cudaResult = cudaFuncGetAttributes(&funcAttributes, initRNG);

    if (cudaResult != cudaSuccess) {
        string msg("Could not get function attributes: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    if (block.x > (unsigned int)funcAttributes.maxThreadsPerBlock) {
        throw std::runtime_error("Block X dimension is too large for initRNG kernel");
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

    // Check the dimensions are valid
    if (block.x > (unsigned int)deviceProperties.maxThreadsDim[0]) {
        throw std::runtime_error("Block X dimension is too large for device");
    }

    if (grid.x > (unsigned int)deviceProperties.maxGridSize[0]) {
        throw std::runtime_error("Grid X dimension is too large for device");
    }

    // Allocate memory for RNG states
    curandState *d_rngStates = 0;
    // 状态数等于网格线程数。这里实测 sizeof(curandState)=48，12416 份共用 595968 字节。
    // 即使样本数多于线程数，线程仍然复用自己的状态，不会为每个样本多开一份。
    cudaResult               = cudaMalloc((void **)&d_rngStates, grid.x * block.x * sizeof(curandState));

    if (cudaResult != cudaSuccess) {
        string msg("Could not allocate memory on device for RNG states: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Allocate memory for result
    // Each thread block will produce one result
    unsigned int *d_results = 0;
    // 每个块只需要一个计数器，默认 97 份共 388 字节。核函数会覆盖所有槽位，故无需提前清零。
    cudaResult              = cudaMalloc((void **)&d_results, grid.x * sizeof(unsigned int));

    if (cudaResult != cudaSuccess) {
        string msg("Could not allocate memory on device for partial results: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Initialise RNG
    // 两个核函数都提交到当前默认流。先完成状态初始化，再读取状态采样。CPU 可以连续提交，
    // 不用在两个启动之间做设备级同步。拆到不同流时必须重新建立这次写入到读取的依赖。
    initRNG<<<grid, block>>>(d_rngStates, m_seed);

    // Count the points inside unit quarter-circle
    // 第三个启动参数只为每块的 reduce_sum 提供动态共享内存，字节数随块长变化。
    computeValue<Real><<<grid, block, block.x * sizeof(unsigned int)>>>(d_results, d_rngStates, m_numSims);

    // Copy partial results back
    // 在当前流完成计算后，把 97 份计数同步拷回 CPU。返回时主机端可以直接读取 results。
    vector<unsigned int> results(grid.x);
    cudaResult = cudaMemcpy(&results[0], d_results, grid.x * sizeof(unsigned int), cudaMemcpyDeviceToHost);

    if (cudaResult != cudaSuccess) {
        string msg("Could not copy partial results to host: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Complete sum-reduction on host
    // 初值 0 使 accumulate 在此按 int 相加，命中数至多为命令行允许的 1000 万，当前范围内足够。
    // 先合计所有点的命中数，再除以所有点的数量。若对每个线程各自的命中率做等权平均，
    // 处理 8 个点和处理 9 个点的线程会得到相同权重，单个样本的权重反而不同。
    Real value = static_cast<Real>(std::accumulate(results.begin(), results.end(), 0));

    // Determine the proportion of points inside the quarter-circle,
    // i.e. the area of the unit quarter-circle
    // 先转 Real 再除，保留小数。T400 默认单精度合计 78438 次命中，面积比约为 0.78438。
    value /= m_numSims;

    // Value is currently an estimate of the area of a unit quarter-circle, so we
    // can scale to a full circle by multiplying by four. Now since the area of a
    // circle is pi * r^2, and r is one, the value will be an estimate for the
    // value of pi.
    // 把四分之一圆面积乘 4，得到 3.137520。独立均匀模型下，单次判断的方差是 p(1−p)，
    // 估计值的标准差为 4√(p(1−p)/N)。样本量乘 4 时典型波动减半，单次误差仍可能变大。
    value *= 4;

    // Cleanup
    // 正常返回路径在这里归还两笔设备分配。主机端 vector 由作用域管理，调用者只接收一个标量。
    if (d_rngStates) {
        cudaFree(d_rngStates);
        d_rngStates = 0;
    }

    if (d_results) {
        cudaFree(d_results);
        d_results = 0;
    }

    return value;
}

// Explicit template instantiation
template class PiEstimator<float>;
template class PiEstimator<double>;

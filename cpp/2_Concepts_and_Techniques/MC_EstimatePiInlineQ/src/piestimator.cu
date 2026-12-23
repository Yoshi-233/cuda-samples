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

#include "../inc/piestimator.h"

namespace cg = cooperative_groups;
#include <curand.h>
#include <curand_kernel.h>

#include "../inc/cudasharedmem.h"

using std::string;
using std::vector;

// 阅读顺序建议先看下方 PiEstimator::operator() 启动了哪两个核函数，再回到 initRNG 和 computeValue。
// 在示例目录打开 MC_EstimatePiInlineQ.html，切换线程 671、672，观察哪个 Sobol 序号没有用到。
// Helper templates to support float and double in same code
// TYPE_IS 在两个类型相同时匹配下面的特化。IF 根据这个布尔值选类型，编译时就能确定状态和方向向量的位宽。
template <typename L, typename R> struct TYPE_IS
{
    static const bool test = false;
};
template <typename L> struct TYPE_IS<L, L>
{
    static const bool test = true;
};
template <bool, class L, class R> struct IF
{
    typedef R type;
};
template <class L, class R> struct IF<true, L, R>
{
    typedef L type;
};

// RNG init kernel
// Q 代表准随机。这里用确定的 Sobol 序列覆盖单位正方形。第 k 个二维点需要第 0 维和第 1 维各取第 k 项。
// 每一维有一组生成坐标的方向向量，同一维的规则供所有线程使用。每个线程另存两份会随采样推进的状态。
template <typename rngState_t, typename rngDirectionVectors_t>
__global__ void
initRNG(rngState_t *const rngStates, rngDirectionVectors_t *const rngDirections, unsigned int numDrawsPerDirection)
{
    // Determine thread ID
    // 下面按 T400 默认的 97 个块、每块 128 个线程讲解。所有下标从 0 开始，step = 12416。
    unsigned int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int step = gridDim.x * blockDim.x;

    // Determine offset to avoid overlapping sub-sequences
    // numDrawsPerDirection 是每个维度总共要取的数，等于点数 N。每个线程要处理的点数最多为 ceil(N / step)。
    // 整数除法会向下取整，所以分子先加 step - 1。N = 100000 时每段长 9，线程 0 从 0 开始，线程 1 从 9 开始。
    // 给每个线程预留上限可以防止两段重叠，但有些线程只用 8 个序号。下面的循环决定实际用量。
    unsigned int offset = tid * ((numDrawsPerDirection + step - 1) / step);

    // Initialise the RNG
    // 这个 curand_init 重载接收方向向量、起始序号和状态写入地址。这里没有伪随机生成器的 seed 参数。
    // 以块 10 内的线程 1 为例，tid = 1281，两维起点都是 1281 × 9 = 11529。
    // rngStates[1281] 管 x，rngStates[13697] 管 y。后一个下标加 step 是为了隔开两组状态，坐标序号仍然相同。
    curand_init(rngDirections[0], offset, &rngStates[tid]);
    curand_init(rngDirections[1], offset, &rngStates[tid + step]);
}

__device__ unsigned int reduce_sum(unsigned int in, cg::thread_block cta)
{
    // 每块各有一份动态共享内存，默认能装 128 个无符号整数。此处累加圆内点数，和坐标的浮点精度无关。
    extern __shared__ unsigned int sdata[];

    // Perform first level of reduction:
    // - Write to shared memory
    unsigned int ltid = threadIdx.x;

    // 每个线程先放入自己的计数。第一次同步确保所有槽都已写好，随后别的线程才能来读。
    sdata[ltid] = in;
    cg::sync(cta);

    // Do reduction in shared mem
    // 默认按 64、32、16、8、4、2、1 折半相加。每轮加法后全块都要同步，下一轮才可读取刚得到的部分和。
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (ltid < s) {
            sdata[ltid] += sdata[ltid + s];
        }

        cg::sync(cta);
    }

    return sdata[0];
}

// 每次各推进一次，两维始终对齐。若只额外取一个 x，下一次就会把不同序号的 x 和 y 拼成一个点。
// 这里的 inline 是 C++ 函数说明符。示例名中的 Inline 说的是采样地点，点在计算核函数里现取现用。
__device__ inline void getPoint(float &x, float &y, curandStateSobol32 &state1, curandStateSobol32 &state2)
{
    x = curand_uniform(&state1);
    y = curand_uniform(&state2);
}
// 双精度版使用 Sobol64 的两份状态，下面的圆内判定和块内求和方式保持不变。
__device__ inline void getPoint(double &x, double &y, curandStateSobol64 &state1, curandStateSobol64 &state2)
{
    x = curand_uniform_double(&state1);
    y = curand_uniform_double(&state2);
}

// Estimator kernel
template <typename Real, typename rngState_t>
__global__ void computeValue(unsigned int *const results, rngState_t *const rngStates, const unsigned int numSims)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // Determine thread ID
    unsigned int bid  = blockIdx.x;
    unsigned int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int step = gridDim.x * blockDim.x;

    // Initialise the RNG
    // 从显存取出本线程的两个初态，后面通过引用更新局部副本。函数结束时没有把新状态写回去。
    // 若再用原数组启动一次相同配置的 computeValue，会从原起点再次采样。
    rngState_t localState1 = rngStates[tid];
    rngState_t localState2 = rngStates[tid + step];

    // Count the number of points which lie inside the unit quarter-circle
    unsigned int pointsInside = 0;

    // 对第 j 轮，i = tid + j × step 决定是否还有工作。实际使用的 Sobol 序号 k = offset + j。
    // 例如 tid = 1281 时，i 依次为 1281、13697、26113、38529、50945、63361、75777、88193。
    // 同时 k 只从 11529 递增到 11536。批量版 MC_EstimatePiQ 直接按 i 取数组，访问的是另一组序号。
    // 100000 = 8 × 12416 + 672。线程 671 的第 9 个 i 是 99999，线程 672 的第 9 个 i 已达到 100000。
    // 因此线程 672 只用 k = 6048～6055。线程 673 从 6057 开始，留下的 6056 没有参与本次统计。
    for (unsigned int i = tid; i < numSims; i += step) {
        Real x;
        Real y;
        // T400 默认单精度下，线程 1281 第一对约为 (0.694763, 0.859192)，平方和大于 1，本轮贡献 0。
        getPoint(x, y, localState1, localState2);
        // 单位圆半径为 1，直接比较距离平方即可。坐标都在第一象限，严格小于号将圆弧上的点排除在外。
        Real l2norm2 = x * x + y * y;

        if (l2norm2 < static_cast<Real>(1)) {
            pointsInside++;
        }
    }

    // Reduce within the block
    // 各线程处理的点数可能不同，先累加命中次数，最终统一除以总点数，避免等权平均各线程的命中率。
    pointsInside = reduce_sum(pointsInside, cta);

    // Store the result
    // 归约结束后，每块只让块内线程 0 写一次。块 10 的结果在 results[10]，里面包含线程 1281 的贡献。
    if (threadIdx.x == 0) {
        results[bid] = pointsInside;
    }
}

template <typename Real>
PiEstimator<Real>::PiEstimator(unsigned int numSims, unsigned int device, unsigned int threadBlockSize)
    : m_numSims(numSims)
    , m_device(device)
    , m_threadBlockSize(threadBlockSize)
{
}

// test.cpp 里的 estimator() 从这里进入。构造函数只保存参数，这里才选择设备、分配显存和启动计算。
template <typename Real> Real PiEstimator<Real>::operator()()
{
    cudaError_t               cudaResult = cudaSuccess;
    struct cudaDeviceProp     deviceProperties;
    struct cudaFuncAttributes funcAttributes;

    // Determine type of generator to use (32- or 64-bit)
    // float 配 Sobol32，double 配 Sobol64。两个别名分别给状态数组和方向向量数组使用。
    typedef
        typename IF<TYPE_IS<Real, double>::test, curandStateSobol64_t, curandStateSobol32_t>::type curandStateSobol_sz;
    typedef typename IF<TYPE_IS<Real, double>::test, curandDirectionVectors64_t, curandDirectionVectors32_t>::type
        curandDirectionVectors_sz;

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

    // T400 有 6 个 SM，阈值为 2 × 10 × 6 = 120。块数从 ceil(100000/128) = 782 依次缩为 391、195、97。
    // 这是整个网格的分工策略。更换 GPU 或块长可能改变 step 和每段的长度，进而改变跳过哪些 Sobol 序号。
    while (grid.x > 2 * blocksPerSM * numSMs) {
        grid.x >>= 1;
    }

    // Get initRNG function properties and check the maximum block size
    // 两个核函数使用的资源不同，分别确认所选模板实例能否支持要求的块长。
    cudaResult = cudaFuncGetAttributes(&funcAttributes, initRNG<curandStateSobol_sz, curandDirectionVectors_sz>);

    if (cudaResult != cudaSuccess) {
        string msg("Could not get function attributes: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    if (block.x > (unsigned int)funcAttributes.maxThreadsPerBlock) {
        throw std::runtime_error("Block X dimension is too large for initRNG kernel");
    }

    // Get computeValue function properties and check the maximum block size
    cudaResult = cudaFuncGetAttributes(&funcAttributes, computeValue<Real, curandStateSobol_sz>);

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

    // Allocate memory for RNG states and direction vectors
    curandStateSobol_sz       *d_rngStates     = 0;
    curandDirectionVectors_sz *d_rngDirections = 0;
    // 状态数取决于线程数。按本机 cuRAND 头文件的 Sobol32 状态大小 140 字节，默认共 2 × 12416 × 140 字节。
    // 这里省去了整批坐标数组，但状态本身也占显存。比较两种实现时要把状态和方向向量都计入。
    cudaResult = cudaMalloc((void **)&d_rngStates, 2 * grid.x * block.x * sizeof(curandStateSobol_sz));

    if (cudaResult != cudaSuccess) {
        string msg("Could not allocate memory on device for RNG states: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // 方向向量按维度分配，全网格只复制两组。本机单精度每组 32 个 32 位数，共 2 × 128 字节。
    cudaResult = cudaMalloc((void **)&d_rngDirections, 2 * sizeof(curandDirectionVectors_sz));

    if (cudaResult != cudaSuccess) {
        string msg("Could not allocate memory on device for RNG direction vectors: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Allocate memory for result
    // Each thread block will produce one result
    unsigned int *d_results = 0;
    // 结果按块分配。默认只需 97 × 4 = 388 字节，无须把全部坐标拷回 CPU。
    cudaResult              = cudaMalloc((void **)&d_results, grid.x * sizeof(unsigned int));

    if (cudaResult != cudaSuccess) {
        string msg("Could not allocate memory on device for partial results: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Generate direction vectors on the host and copy to the device
    if (typeid(Real) == typeid(float)) {
        curandDirectionVectors32_t *rngDirections;
        // 主机接口把 cuRAND 提供的方向向量表地址写进 rngDirections，返回值 curandResult 是状态码。
        // JOEKUO6 指定方向向量表。这里只取表的前两组，下面用 cudaMemcpy 把它们送到已分配的设备数组。
        curandStatus_t curandResult = curandGetDirectionVectors32(&rngDirections, CURAND_DIRECTION_VECTORS_32_JOEKUO6);

        if (curandResult != CURAND_STATUS_SUCCESS) {
            string msg("Could not get direction vectors for quasi-random number "
                       "generator: ");
            msg += curandResult;
            throw std::runtime_error(msg);
        }

        cudaResult =
            cudaMemcpy(d_rngDirections, rngDirections, 2 * sizeof(curandDirectionVectors32_t), cudaMemcpyHostToDevice);

        if (cudaResult != cudaSuccess) {
            string msg("Could not copy direction vectors to device: ");
            msg += cudaGetErrorString(cudaResult);
            throw std::runtime_error(msg);
        }
    }
    else if (typeid(Real) == typeid(double)) {
        curandDirectionVectors64_t *rngDirections;
        // 双精度要成套切换到 64 位方向向量，复制时也按对应类型计算字节数。
        curandStatus_t curandResult = curandGetDirectionVectors64(&rngDirections, CURAND_DIRECTION_VECTORS_64_JOEKUO6);

        if (curandResult != CURAND_STATUS_SUCCESS) {
            string msg("Could not get direction vectors for quasi-random number "
                       "generator: ");
            msg += curandResult;
            throw std::runtime_error(msg);
        }

        cudaResult =
            cudaMemcpy(d_rngDirections, rngDirections, 2 * sizeof(curandDirectionVectors64_t), cudaMemcpyHostToDevice);

        if (cudaResult != cudaSuccess) {
            string msg("Could not copy direction vectors to device: ");
            msg += cudaGetErrorString(cudaResult);
            throw std::runtime_error(msg);
        }
    }
    else {
        string msg("Could not get direction vectors for random number generator of "
                   "specified type");
        throw std::runtime_error(msg);
    }

    // Initialise RNG
    // 两次启动都走同一默认流。initRNG 先写完两组状态，computeValue 才能读取，主机中间不用额外同步。
    initRNG<<<grid, block>>>(d_rngStates, d_rngDirections, m_numSims);

    // Count the points inside unit quarter-circle
    // 第三个启动参数按块给 reduce_sum 预留 128 × 4 = 512 字节，两个 Sobol 状态数组另在全局内存里。
    computeValue<Real><<<grid, block, block.x * sizeof(unsigned int)>>>(d_results, d_rngStates, m_numSims);

    // Copy partial results back
    vector<unsigned int> results(grid.x);
    // 这次设备到主机的同步拷贝返回成功后，CPU 才读取 97 份结果。原例只回读计数。
    cudaResult = cudaMemcpy(&results[0], d_results, grid.x * sizeof(unsigned int), cudaMemcpyDeviceToHost);

    if (cudaResult != cudaSuccess) {
        string msg("Could not copy partial results to host: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Complete sum-reduction on host
    // T400 默认实测命中 78631 次，批量 Q 命中 78546 次。逐点对照发现前 100000 个序号中有 10439 个被跳过，
    // 另取了同样多的后续点。跳过的一组命中 8116 次，补入的一组命中 8201 次，净多 85 次。
    Real value = static_cast<Real>(std::accumulate(results.begin(), results.end(), 0));

    // Determine the proportion of points inside the quarter-circle,
    // i.e. the area of the unit quarter-circle
    // 即使分段留有空位，真正处理的仍是 100000 个点。78631 / 100000 × 4 = 3.145240。
    // 对照运行 --sims=100352，本机变成 98 × 128 个线程，每个正好取 8 个点。两版用遍相同序号，都得到 3.141901。
    value /= m_numSims;

    // Value is currently an estimate of the area of a unit quarter-circle, so we
    // can scale to a full circle by multiplying by four. Now since the area of a
    // circle is pi * r^2, and r is one, the value will be an estimate for the
    // value of pi.
    value *= 4;

    // Cleanup
    // 正常返回前释放本函数申请的三块显存。CPU 端的 results 随 vector 析构而释放。
    if (d_rngStates) {
        cudaFree(d_rngStates);
        d_rngStates = 0;
    }

    if (d_rngDirections) {
        cudaFree(d_rngDirections);
        d_rngDirections = 0;
    }

    if (d_results) {
        cudaFree(d_results);
        d_results = 0;
    }

    return value;
}

// Explicit template instantiation
// 显式实例化两个精度，test.cpp 里创建对应类型的估计器时就能链接到本文件的实现。
template class PiEstimator<float>;
template class PiEstimator<double>;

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

using std::string;
using std::vector;

// 本例的 P 表示伪随机。先读 PiEstimator::operator() 中创建生成器、设置种子、批量生成坐标这三步，
// 再读 computeValue 如何把显存中的 2N 个数配成 N 个点。分布对照见相邻目录 MC_EstimatePiInlineQ 的同名 HTML。
__device__ unsigned int reduce_sum(unsigned int in, cg::thread_block cta)
{
    // 每块动态共享内存存放各线程的命中次数。默认每块有 128 个槽，和随机数生成器的状态分开。
    extern __shared__ unsigned int sdata[];

    // Perform first level of reduction:
    // - Write to shared memory
    unsigned int ltid = threadIdx.x;

    // 块内编号 ltid 选共享内存槽。第一次同步保证所有线程写完自己的命中数，才允许互相读取。
    sdata[ltid] = in;
    cg::sync(cta);

    // Do reduction in shared mem
    // 步长从 64 折半到 1。每轮同步在 if 外，暂时不做加法的线程也必须参加，保护下一轮的读操作。
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (ltid < s) {
            sdata[ltid] += sdata[ltid + s];
        }

        cg::sync(cta);
    }

    return sdata[0];
}

// Estimator kernel
template <typename Real>
// 批量 P 和批量 Q 共用相同的计算思路。这里看不到 curand_init，核函数只消费库已经生成的坐标。
__global__ void computeValue(unsigned int *const results, const Real *const points, const unsigned int numSims)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // Determine thread ID
    unsigned int bid  = blockIdx.x;
    unsigned int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int step = gridDim.x * blockDim.x;

    // Shift the input/output pointers
    // 生成器给出 2N 个均匀分布的标量，本核函数规定前 N 个作 x，后 N 个作 y。
    // 内存依次为 x0、x1、…、x99999、y0、y1、…、y99999。指针加 N 前进 N 个 Real 元素。
    // T400 默认配置下，块 10 的线程 1 对应 tid = 1281，第一轮读 points[1281] 和 points[101281]。
    // 线程 1282 则读 1282 和 101282。同一次 x 读取和同一次 y 读取各自都能让相邻线程访问连续地址。
    const Real *pointx = points + tid;
    const Real *pointy = pointx + numSims;

    // Count the number of points which lie inside the unit quarter-circle
    unsigned int pointsInside = 0;

    // 每轮两个指针都前进 step = 97 × 128 = 12416。线程 1281 第二轮读 13697 和 113697，始终相隔 N。
    // 该线程处理 8 个点，最后一次 i = 88193。下一个 i = 100609 超出范围，不再解引用。
    for (unsigned int i = tid; i < numSims; i += step, pointx += step, pointy += step) {
        // 默认单精度实测第一对约为 (0.177691, 0.046411)，平方和小于 1，计数加一。
        // 相同种子的 InlineP 在线程 1281 连取两次，第一对约为 (0.177691, 0.295131)。坐标配对顺序也会影响结果。
        Real x       = *pointx;
        Real y       = *pointy;
        Real l2norm2 = x * x + y * y;

        if (l2norm2 < static_cast<Real>(1)) {
            pointsInside++;
        }
    }

    // Reduce within the block
    // 每线程先累计自己的整数命中数，整块再折半相加。块内线程 0 将块 10 的总数写到 results[10]。
    pointsInside = reduce_sum(pointsInside, cta);

    // Store the result
    if (threadIdx.x == 0) {
        results[bid] = pointsInside;
    }
}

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

// test.cpp 调用 estimator() 进入这里。CPU 负责组织批量生成和计算，坐标一直留在 GPU 上。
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

    // 本机 6 个 SM，网格块数从 782 缩为 391、195、97。总线程数决定谁读取哪个 i，坐标的排列已经由生成步骤确定。
    while (grid.x > 2 * blocksPerSM * numSMs) {
        grid.x >>= 1;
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

    // Allocate memory for points
    // Each simulation has two random numbers to give X and Y coordinate
    Real *d_points = 0;
    // m_numSims 按点计数，cudaMalloc 按字节计数。十万个点需要二十万个标量，float 占 800000 字节，double 占两倍。
    cudaResult     = cudaMalloc((void **)&d_points, 2 * m_numSims * sizeof(Real));

    if (cudaResult != cudaSuccess) {
        string msg("Could not allocate memory on device for random numbers: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Allocate memory for result
    // Each thread block will produce one result
    unsigned int *d_results = 0;
    cudaResult              = cudaMalloc((void **)&d_results, grid.x * sizeof(unsigned int));

    if (cudaResult != cudaSuccess) {
        string msg("Could not allocate memory on device for partial results: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Generate random points in unit square
    curandStatus_t    curandResult;
    curandGenerator_t prng;
    // 主机调用 curandCreateGenerator，通过 &prng 得到生成器句柄。这个版本使用 GPU 生成数据。
    // CURAND_RNG_PSEUDO_DEFAULT 选择默认伪随机生成器。库函数返回 curandStatus_t，和 CUDA Runtime 的错误码类型不同。
    curandResult = curandCreateGenerator(&prng, CURAND_RNG_PSEUDO_DEFAULT);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        string msg("Could not create pseudo-random number generator: ");
        msg += curandResult;
        throw std::runtime_error(msg);
    }

    // 默认 seed = 1234。在固定生成器、排列、精度、长度等条件下可复现实验。序列的分配由库负责。
    curandResult = curandSetPseudoRandomGeneratorSeed(prng, m_seed);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        string msg("Could not set seed for pseudo-random number generator: ");
        msg += curandResult;
        throw std::runtime_error(msg);
    }

    // 第三个参数是要生成的标量个数。目标指针已经指向显存，GPU 直接写入 d_points，无须先在主机填满再拷入。
    if (typeid(Real) == typeid(float)) {
        // 单精度均匀分布在 (0, 1]。下方 double 分支换用与目标数组元素类型匹配的接口。
        curandResult = curandGenerateUniform(prng, (float *)d_points, 2 * m_numSims);
    }
    else if (typeid(Real) == typeid(double)) {
        curandResult = curandGenerateUniformDouble(prng, (double *)d_points, 2 * m_numSims);
    }
    else {
        string msg("Could not generate random numbers of specified type");
        throw std::runtime_error(msg);
    }

    if (curandResult != CURAND_STATUS_SUCCESS) {
        string msg("Could not generate pseudo-random numbers: ");
        msg += curandResult;
        throw std::runtime_error(msg);
    }

    // 生成器由 cuRAND 管理，输出数组由调用者分配。销毁生成器后，d_points 仍可交给 computeValue 读取。
    curandResult = curandDestroyGenerator(prng);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        string msg("Could not destroy pseudo-random number generator: ");
        msg += curandResult;
        throw std::runtime_error(msg);
    }

    // Count the points inside unit quarter-circle
    // 本例生成和消费都用默认流，后者按顺序等前者写完。若分到不同流，要保证生成完成后再读。
    // 第三个启动参数只为块内归约提供动态共享内存，128 个 unsigned int 共 512 字节。
    computeValue<Real><<<grid, block, block.x * sizeof(unsigned int)>>>(d_results, d_points, m_numSims);

    // Copy partial results back
    vector<unsigned int> results(grid.x);
    // CPU 只取回 97 个块计数，共 388 字节。单个点贡献 0 或 1，所以这些小计足够求出总命中率。
    cudaResult = cudaMemcpy(&results[0], d_results, grid.x * sizeof(unsigned int), cudaMemcpyDeviceToHost);

    if (cudaResult != cudaSuccess) {
        string msg("Could not copy partial results to host: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Complete sum-reduction on host
    // T400 默认单精度有 78408 个点命中，4 × 78408 / 100000 = 3.136320。相同 N 的双精度实测为 3.137160。
    Real value = static_cast<Real>(std::accumulate(results.begin(), results.end(), 0));

    // Determine the proportion of points inside the quarter-circle,
    // i.e. the area of the unit quarter-circle
    // 先转成 Real 再做除法，避免整数除法截掉小数。四分之一圆面积除以单位正方形面积约等于命中率。
    value /= m_numSims;

    // Value is currently an estimate of the area of a unit quarter-circle, so we
    // can scale to a full circle by multiplying by four. Now since the area of a
    // circle is pi * r^2, and r is one, the value will be an estimate for the
    // value of pi.
    value *= 4;

    // Cleanup
    // 正常返回前释放两个 cudaMalloc 得到的数组。前面的 curandDestroyGenerator 不负责释放它们。
    if (d_points) {
        cudaFree(d_points);
        d_points = 0;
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

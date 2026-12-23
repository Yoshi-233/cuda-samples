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

// 本例可以对照 MC_EstimatePiP 看生成器类型，也可以对照 MC_EstimatePiInlineQ 看同一条 Sobol 序列如何分工。
// 复习时打开相邻目录 MC_EstimatePiInlineQ 中的同名 HTML，先比较 64 个点，再切换总点数观察两种 Q 的命中数。
__device__ unsigned int reduce_sum(unsigned int in, cg::thread_block cta)
{
    // 即使使用双精度坐标，每个线程的命中次数仍是整数，动态共享内存按 unsigned int 分配。
    extern __shared__ unsigned int sdata[];

    // Perform first level of reduction:
    // - Write to shared memory
    unsigned int ltid = threadIdx.x;

    // 每线程先写自己的计数，等全块写完才开始配对。步长从块长的一半逐次减半，默认 128 个线程做 7 轮。
    sdata[ltid] = in;
    cg::sync(cta);

    // Do reduction in shared mem
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (ltid < s) {
            sdata[ltid] += sdata[ltid + s];
        }

        // 上一轮写出的部分和将成为下一轮的输入。全块都经过同步点，避免快线程读到旧值。
        cg::sync(cta);
    }

    return sdata[0];
}

// Estimator kernel
template <typename Real>
// 批量生成后，每个 i 已经对应一个确定的二维点。核函数只负责读取、判断是否在圆内并合计。
__global__ void computeValue(unsigned int *const results, const Real *const points, const unsigned int numSims)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // Determine thread ID
    unsigned int bid  = blockIdx.x;
    unsigned int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int step = gridDim.x * blockDim.x;

    // Shift the input/output pointers
    // 默认的二维 Sobol 排列按维度分成两段。第 i 个点为 (points[i], points[N+i])，两个维度的序号相同。
    // 例如 N = 100000 时，前四对近似为 (0, 0)、(0.5, 0.5)、(0.75, 0.25)、(0.25, 0.75)。
    // 若误读成 points[2*i] 和 points[2*i+1]，开头就会把两个 x 坐标拼到一起，破坏二维点的配对。
    const Real *pointx = points + tid;
    const Real *pointy = pointx + numSims;

    // Count the number of points which lie inside the unit quarter-circle
    unsigned int pointsInside = 0;

    // T400 默认 step = 97 × 128 = 12416。块 10 的线程 1 先取 i = 1281，再取 13697、26113，直到 88193。
    // 相邻线程在同一轮读连续的 x 和连续的 y。两指针一起前进，始终相隔 numSims 个元素。
    for (unsigned int i = tid; i < numSims; i += step, pointx += step, pointy += step) {
        // 线程 1281 先读 1281 和 101281，约为 (0.507324, 0.624512)，落在圆内。这里直接取 Sobol 序号 1281。
        // InlineQ 给同一个线程预留从 1281 × 9 = 11529 开始的连续序号，第一对坐标不同，落在圆外。
        Real x       = *pointx;
        Real y       = *pointy;
        Real l2norm2 = x * x + y * y;

        if (l2norm2 < static_cast<Real>(1)) {
            pointsInside++;
        }
    }

    // Reduce within the block
    // 先求每块命中数，再让线程 0 写一个结果。网格不同会改变分工，批量版仍会读取 i = 0 到 N-1 的每个点。
    pointsInside = reduce_sum(pointsInside, cta);

    // Store the result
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

// 从 test.cpp 的 estimator() 进入。重点看下方生成器创建、二维设置、按维度排列和 generate 调用。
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

    // T400 默认 6 个 SM，块数从 782 缩为 391、195、97。网格步长只用来分配后面的读操作。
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
    // 按二维点数 N 申请 2N 个 Real。默认 N = 100000，单精度坐标占用 800000 字节。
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
    curandGenerator_t qrng;

    // 根据 Real 选择 Sobol32 或 Sobol64。这里用未经扰乱的 Sobol 序列，所用的两个分支都不设置伪随机种子。
    // 主机接口通过 &qrng 写回设备生成器句柄。每步检查返回的 curandStatus_t，再使用相应的配置。
    if (typeid(Real) == typeid(float)) {
        curandResult = curandCreateGenerator(&qrng, CURAND_RNG_QUASI_SOBOL32);
    }
    else if (typeid(Real) == typeid(double)) {
        curandResult = curandCreateGenerator(&qrng, CURAND_RNG_QUASI_SOBOL64);
    }
    else {
        string msg("Could not create random number generator of specified type");
        throw std::runtime_error(msg);
    }

    if (curandResult != CURAND_STATUS_SUCCESS) {
        string msg("Could not create quasi-random number generator: ");
        msg += curandResult;
        throw std::runtime_error(msg);
    }

    // 每个样本有 x、y 两个维度。这里的 2 决定如何形成一个样本，与 CUDA 网格有几维无关。
    curandResult = curandSetQuasiRandomGeneratorDimensions(qrng, 2);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        string msg("Could not set number of dimensions for quasi-random number "
                   "generator: ");
        msg += curandResult;
        throw std::runtime_error(msg);
    }

    // 默认顺序把维度 0 的 N 个值连续写在前半段，再写维度 1 的 N 个值。上方两个指针正好按这个约定读取。
    curandResult = curandSetGeneratorOrdering(qrng, CURAND_ORDERING_QUASI_DEFAULT);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        string msg("Could not set order for quasi-random number generator: ");
        msg += curandResult;
        throw std::runtime_error(msg);
    }

    // 长度单位为标量个数，必须能被维度数整除。2 × 100000 个值恰好组成 100000 对坐标。
    // 在本次回读中把单位正方形划为 8 × 8 格，前 64 对每格 1 个，前 256 对每格 4 个。
    // 这体现了低差异序列的空间覆盖特性。有限样本的估计误差还取决于这些点和圆弧的相对位置。
    if (typeid(Real) == typeid(float)) {
        curandResult = curandGenerateUniform(qrng, (float *)d_points, 2 * m_numSims);
    }
    else if (typeid(Real) == typeid(double)) {
        curandResult = curandGenerateUniformDouble(qrng, (double *)d_points, 2 * m_numSims);
    }
    else {
        string msg("Could not generate random numbers of specified type");
        throw std::runtime_error(msg);
    }

    if (curandResult != CURAND_STATUS_SUCCESS) {
        string msg("Could not generate quasi-random numbers: ");
        msg += curandResult;
        throw std::runtime_error(msg);
    }

    // 生成器用完即可销毁。已生成的坐标保存在调用者的 d_points 里，等核函数读完再由调用者释放。
    curandResult = curandDestroyGenerator(qrng);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        string msg("Could not destroy quasi-random number generator: ");
        msg += curandResult;
        throw std::runtime_error(msg);
    }

    // Count the points inside unit quarter-circle
    // 生成和消费都提交到默认流。每块另给 reduce_sum 预留 128 × 4 = 512 字节，坐标仍从全局内存读取。
    computeValue<Real><<<grid, block, block.x * sizeof(unsigned int)>>>(d_results, d_points, m_numSims);

    // Copy partial results back
    vector<unsigned int> results(grid.x);
    // 默认取回 97 个整数，共 388 字节。CPU 等这次设备到主机的拷贝完成再做最后的求和。
    cudaResult = cudaMemcpy(&results[0], d_results, grid.x * sizeof(unsigned int), cudaMemcpyDeviceToHost);

    if (cudaResult != cudaSuccess) {
        string msg("Could not copy partial results to host: ");
        msg += cudaGetErrorString(cudaResult);
        throw std::runtime_error(msg);
    }

    // Complete sum-reduction on host
    // 默认 N = 100000，两种精度均实测命中 78546 次，得到 3.141840。InlineQ 的分段留有空位，命中数多了 85。
    // 本机换成 --sims=100352，线程数为 12544，InlineQ 每段刚好用满 8 个序号。两版命中数都为 78824。
    // 两版此时处理相同的点集，即使每个线程的访问顺序不同，整数计数相加也会一致。
    Real value = static_cast<Real>(std::accumulate(results.begin(), results.end(), 0));

    // Determine the proportion of points inside the quarter-circle,
    // i.e. the area of the unit quarter-circle
    value /= m_numSims;

    // Value is currently an estimate of the area of a unit quarter-circle, so we
    // can scale to a full circle by multiplying by four. Now since the area of a
    // circle is pi * r^2, and r is one, the value will be an estimate for the
    // value of pi.
    value *= 4;

    // Cleanup
    // 正常返回前释放整批坐标和各块的小计，最终只把一个 Real 返回给 Test<Real>::operator()。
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

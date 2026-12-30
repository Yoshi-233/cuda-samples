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

// Utilities and System includes

// Includes
#include "rng.h"

#include <curand.h>
#include <sstream>
#include <stdexcept>

// Shared Library Test Functions
#include <helper_cuda.h>
#include <helper_timer.h>

// 【路线】先看 randomFog.cpp 的 createCube，再读下面的 getNextU01 与 generateBatch，最后回来看初始化。
// 可打开同目录 randomFog.html，固定第 2 号点，切换生成器、维数和读取方式。所有数组下标从 0 开始。
const unsigned int RNG::s_maxQrngDimensions = 20000;

// main 传入 (12345, 1, 100000)。第二个参数只配置两种 Sobol 序列，第三个参数按 float 个数计。
RNG::RNG(unsigned long prngSeed, unsigned int qrngDimensions, unsigned int nSamples)
    : m_prngSeed(prngSeed)
    , m_qrngDimensions(qrngDimensions)
    , m_nSamplesBatchTarget(nSamples)
    // 先令剩余量为 0，第一次要数据时再生成整批。绘制循环每次旋转已有顶点时无需再次生成。
    , m_nSamplesRemaining(0)
{
    using std::invalid_argument;
    using std::runtime_error;
    using std::string;

    // 这里限制非零种子是封装类自己的选择。Sobol 的维数与 XORWOW 的种子是两套参数。
    if (m_prngSeed == 0) {
        throw invalid_argument("PRNG seed must be non-zero");
    }

    if (m_qrngDimensions == 0) {
        throw invalid_argument("QRNG dimensions must be non-zero");
    }

    if (m_nSamplesBatchTarget == 0) {
        throw invalid_argument("RNG batch size must be non-zero");
    }

    // 下方按完整的维度组向下取整。批容量至少有 20000，保证即使选到允许的最大维数也能容纳一组。
    // 实际判断是小于，恰好等于 20000 也能通过这一项。
    if (m_nSamplesBatchTarget < s_maxQrngDimensions) {
        throw invalid_argument("RNG batch size must be greater than RNG::s_maxQrngDimensions");
    }

    curandStatus_t curandResult;
    cudaError_t    cudaResult;

    // Allocate sample array in host mem
    // CPU 端普通内存。默认一次申请 100000 × 4 = 400000 字节，供 getNextU01 快速逐个取数。
    m_h_samples = (float *)malloc(m_nSamplesBatchTarget * sizeof(float));

    if (m_h_samples == NULL) {
        throw runtime_error("Could not allocate host memory for RNG::m_h_samples");
    }

    // Allocate sample array in device mem
    // GPU 端分配同样大小的缓冲区，生成器每次把结果写到这里。切换生成器或维数沿用这两块存储。
    cudaResult = cudaMalloc((void **)&m_d_samples, m_nSamplesBatchTarget * sizeof(float));

    if (cudaResult != cudaSuccess) {
        string msg("Could not allocate device memory for RNG::m_d_samples: ");
        msg += cudaGetErrorString(cudaResult);
        throw runtime_error(msg);
    }

    // Create the Random Number Generators
    // 【三个句柄】curandCreateGenerator 返回状态码，通过第一个参数输出句柄。这里都选在 GPU 上生成的主机 API。
    // XORWOW 用种子决定一条可重现的伪随机序列。固定相同配置利于复测，重新绘制未必会回到序列起点。
    curandResult = curandCreateGenerator(&m_prng, CURAND_RNG_PSEUDO_XORWOW);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        string msg("Could not create pseudo-random number generator: ");
        msg += curandResult;
        throw runtime_error(msg);
    }

    // Sobol 用低差异序列让样本较均匀地覆盖多维区域。要一起用的几个坐标应取自同一个多维样本。
    curandResult = curandCreateGenerator(&m_qrng, CURAND_RNG_QUASI_SOBOL32);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        string msg("Could not create quasi-random number generator: ");
        msg += curandResult;
        throw runtime_error(msg);
    }

    // 扰乱版调整 Sobol 点的位置，仍按维度组织输出。选它不会把 12345 传给 Sobol，也不会每帧自动重新随机。
    curandResult = curandCreateGenerator(&m_sqrng, CURAND_RNG_QUASI_SCRAMBLED_SOBOL32);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        string msg("Could not create scrambled quasi-random number generator: ");
        msg += curandResult;
        throw runtime_error(msg);
    }

    // Setup initial parameters
    // 【原例的构造顺序】resetSeed 内部也调用 setBatchSize，后者要比较 m_pCurrent 和 &m_prng。
    // 原代码在下面才给 m_pCurrent 赋值，普通 new 路径会提前读到未初始化的成员。初始维数为 1 时，两种公式
    // 恰好都得到 100000，单看默认生成结果很难察觉。先选定 XORWOW 再调用 resetSeed 即可避免该读取。
    resetSeed();
    updateDimensions();
    setBatchSize();

    // Set default RNG to be pseudo-random (XORWOW)
    // 这里保存的是句柄成员的地址。generateBatch 用 *m_pCurrent 取出库要的句柄，切换时无需重建生成器。
    m_pCurrent = &m_prng;
}

// 正常退出由 randomFog.cpp 的 cleanup 删除 RNG。先销毁三个生成器，显存交给 cudaFree，主机数组交给 free。
RNG::~RNG()
{
    curandDestroyGenerator(m_prng);
    curandDestroyGenerator(m_qrng);
    curandDestroyGenerator(m_sqrng);

    if (m_d_samples) {
        cudaFree(m_d_samples);
    }

    if (m_h_samples) {
        free(m_h_samples);
    }
}

// 【一批只进来一次】getNextU01 发现没有可用值才调这里。主机调用 cuRAND，线程启动和状态更新由库管理。
void RNG::generateBatch(void)
{
    using std::runtime_error;
    using std::string;

    cudaError_t    cudaResult;
    curandStatus_t curandResult;

    // Generate random numbers
    // 第二个参数指向设备内存，第三个参数是标量数量。成功时返回 CURAND_STATUS_SUCCESS，样本写在 (0,1] 内。
    // 若当前为三维 Sobol，就提交 99999 个 float。返回的顺序为第 0 维的所有值，再第 1 维，最后第 2 维。
    curandResult = curandGenerateUniform(*m_pCurrent, m_d_samples, m_nSamplesBatchActual);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        string msg("Could not generate random numbers: ");
        msg += curandResult;
        throw runtime_error(msg);
    }

    // Copy random numbers to host
    // 本例使用默认流。拷回要等先前生成完成，DeviceToHost 的同步拷贝返回后，CPU 才能读到整批。
    // 注意长度改成字节。三维时拷回 99999 × 4 = 399996 字节，容量里最后一个 float 不属于这一批。
    cudaResult = cudaMemcpy(m_h_samples, m_d_samples, m_nSamplesBatchActual * sizeof(float), cudaMemcpyDeviceToHost);

    if (cudaResult != cudaSuccess) {
        string msg("Could not copy random numbers to host: ");
        msg += cudaGetErrorString(cudaResult);
        throw runtime_error(msg);
    }
}

// 【逐个取数】这是 CPU 普通成员函数。循环里调用三次，通常只是从同一个主机数组读三个值。
float RNG::getNextU01(void)
{
    // 首次取数或上批用完才生成下一批。把实际数量写入 m_nSamplesRemaining，接下来立刻消费本批第一个值。
    if (m_nSamplesRemaining == 0) {
        generateBatch();
        m_nSamplesRemaining = m_nSamplesBatchActual;
    }

    // XORWOW 直接按当前数组的顺序使用。以没有跳过样本的立方体为例，第 2 号点读本批下标 6、7、8。
    if (m_pCurrent == &m_prng) {
        // 后缀 -- 先把旧值用于减法，再减 1。第一次为 100000−100000=0，返回后剩 99999。
        // 若每点取 3 个数，点 33333 的 X 来自第一批下标 99999，Y、Z 来自第二批下标 0、1。
        return m_h_samples[m_nSamplesBatchActual - m_nSamplesRemaining--];
    }
    else {
        // 【关键】对 Sobol，index 是本批第几次取数，从 0 开始。它还需要换算成按维度分段存放的内存下标。
        // 设维数 D=3、目标 100000。实际一次有 99999 项，每维 S=33333 项。用一张 3 行 × 33333 列的表来看，
        // 同一行是同一维，不同列代表不同点。cuRAND 按整行写入，getNextU01 按整列读出。
        unsigned int index         = m_nSamplesBatchActual - m_nSamplesRemaining--;
        // 行 0　X0 X1 X2 …　物理下标     0～33332
        // 行 1　Y0 Y1 Y2 …　物理下标 33333～66665
        // 行 2　Z0 Z1 Z2 …　物理下标 66666～99998
        unsigned int samplesPerDim = m_nSamplesBatchActual / m_qrngDimensions;
        // 余数选行，乘 S 得到这一维的起点。整数商给出这一维里的第几个样本。没有实际转置或拷贝数组。
        unsigned int dimOffset     = (index % m_qrngDimensions) * samplesPerDim;
        // 第 2 号点的 Y 对应 index=7，维号 7%3=1，样本号 7/3=2。物理下标为 1×33333+2=33335。
        unsigned int drawOffset    = index / m_qrngDimensions;
        // 依次取 index=6、7、8，实际读 2、33335、66668。普通 Sobol 首批实测为 (0.75,0.25,0.25)。
        // 回到 createCube，映射成坐标 (0.5,−0.5,−0.5)。如果把 6、7、8 当物理下标，读到的全是第 0 维。
        // 当 D=1 时余数恒为 0，直接顺序读取。将一维序列每三个相邻值组成一点，与直接取三维样本的分布不同。
        return m_h_samples[dimOffset + drawOffset];
    }
}

void RNG::getInfoString(std::string &msg)
{
    using std::stringstream;

    stringstream ss;

    // drawText 会显示生成器名称。XORWOW 显示种子，两个 Sobol 显示当前维数，和几何形状分开看。
    if (m_pCurrent == &m_prng) {
        ss << "XORWOW (seed=" << m_prngSeed << ")";
    }
    else if (m_pCurrent == &m_qrng) {
        ss << "Sobol (dimensions=" << m_qrngDimensions << ")";
    }
    else if (m_pCurrent == &m_sqrng) {
        ss << "Scrambled Sobol (dimensions=" << m_qrngDimensions << ")";
    }
    else {
        ss << "Invalid RNG";
    }

    msg.assign(ss.str());
}

// x、c、v 三个按键只改变正在使用的句柄并重算批量大小。切换本身不把生成器的内部偏移归零。
void RNG::selectRng(RNG::RngType type)
{
    switch (type) {
    case Quasi:
        m_pCurrent = &m_qrng;
        break;

    case ScrambledQuasi:
        m_pCurrent = &m_sqrng;
        break;

    case Pseudo:
    default:
        m_pCurrent = &m_prng;
        break;
    }

    // 重算可用量会丢掉当前批还没读取的尾部。下次再切回来时，可能已从上一批之后继续。
    setBatchSize();
}

void RNG::resetSeed(void)
{
    using std::runtime_error;

    curandStatus_t curandResult;
    // r 键重设 XORWOW 的种子及偏移。不论当前使用谁，这里的目标句柄都是 m_prng。
    curandResult = curandSetPseudoRandomGeneratorSeed(m_prng, m_prngSeed);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        std::string msg("Could not set pseudo-random number generator seed: ");
        msg += curandResult;
        throw runtime_error(msg);
    }

    // 要重现开头的点，既要让生成器回到起点，也要清空已缓存的旧样本，形状与跳过数量也要一致。
    curandResult = curandSetGeneratorOffset(m_prng, 0);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        std::string msg("Could not set pseudo-random number generator offset: ");
        msg += curandResult;
        throw runtime_error(msg);
    }

    setBatchSize();
}

void RNG::resetDimensions(void)
{
    // 左方括号键将准随机维数直接恢复为 1。右方括号键才是逐次加 1。
    m_qrngDimensions = 1;
    updateDimensions();
    setBatchSize();
}

void RNG::incrementDimensions(void)
{
    // 从 20000 再加 1 时回到 1。修改维数后会同时重置两个 Sobol 的偏移和主机侧可用量。
    if (++m_qrngDimensions > s_maxQrngDimensions) {
        m_qrngDimensions = 1;
    }

    updateDimensions();
    setBatchSize();
}

void RNG::updateDimensions(void)
{
    using std::runtime_error;

    curandStatus_t curandResult;
    // 两种 Sobol 都用相同的维数。它决定一组准随机样本有多少分量，不会替应用决定要画立方体还是球体。
    curandResult = curandSetQuasiRandomGeneratorDimensions(m_qrng, m_qrngDimensions);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        std::string msg("Could not set quasi-random number generator dimensions: ");
        msg += curandResult;
        throw runtime_error(msg);
    }

    // 把普通 Sobol 从头开始。下方对扰乱版同样设置维数与偏移。
    curandResult = curandSetGeneratorOffset(m_qrng, 0);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        std::string msg("Could not set quasi-random number generator offset: ");
        msg += curandResult;
        throw runtime_error(msg);
    }

    curandResult = curandSetQuasiRandomGeneratorDimensions(m_sqrng, m_qrngDimensions);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        std::string msg("Could not set scrambled quasi-random number generator dimensions: ");
        msg += curandResult;
        throw runtime_error(msg);
    }

    curandResult = curandSetGeneratorOffset(m_sqrng, 0);

    if (curandResult != CURAND_STATUS_SUCCESS) {
        std::string msg("Could not set scrambled quasi-random number generator offset: ");
        msg += curandResult;
        throw runtime_error(msg);
    }
}

// 【为什么向下取整】cuRAND 准随机生成时要求总数是维数的整数倍，每一维才能分到相同数量。
void RNG::setBatchSize(void)
{
    if (m_pCurrent == &m_prng) {
        // 选中 XORWOW 时不需要按 Sobol 维数对齐，目标容量 100000 可以整批使用。
        m_nSamplesBatchActual = m_nSamplesBatchTarget;
    }
    else {
        // D=2 时得到 100000，每维 50000 个。D=3 时 100000/3 截断为 33333，再乘 3 得 99999。
        // 20 万个立方体点在无跳过时消耗 60 万个数。三维 Sobol 六批只够 199998 个点，还需第七批的前两组。
        m_nSamplesBatchActual = (m_nSamplesBatchTarget / m_qrngDimensions) * m_qrngDimensions;
    }

    // 这里只让缓存失效，生成动作留给下一次 getNextU01。它既没有释放数组，也没有设置生成器的内部偏移。
    m_nSamplesRemaining = 0;
}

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

///////////////////////////////////////////////////////////////////////////////
#include <cufft.h>
#include <math_constants.h>

// Round a / b to nearest higher integer value
// 【阅读路线】oceanFFT.cpp 的 runCuda 调用文件末尾三个包装函数。中间穿插一次 cuFFT，前后坐标含义会变。
// 固定看 blockIdx=(16,16)、threadIdx=(1,0)。每次启动都能找到这个逻辑坐标的线程，不要求是同一个物理线程。
int cuda_iDivUp(int a, int b) { return (a + (b - 1)) / b; }

// complex math functions
// 用 float2 存复数，x 是实部，y 是虚部。共轭只翻转虚部的符号。
__device__ float2 conjugate(float2 arg) { return make_float2(arg.x, -arg.y); }

// e^(iθ) = cosθ + i sinθ，乘上这个复数就能旋转相位，保持该项的幅值。
__device__ float2 complex_exp(float arg) { return make_float2(cosf(arg), sinf(arg)); }

__device__ float2 complex_add(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }

__device__ float2 complex_mult(float2 ab, float2 cd)
{
    // (a+bi)(c+di) 的实部是 ac−bd，虚部是 ad+bc。这里的 x、y 对应复数的实部与虚部。
    return make_float2(ab.x * cd.x - ab.y * cd.y, ab.x * cd.y + ab.y * cd.x);
}

// generate wave heightfield at time t based on initial heightfield and
// dispersion relationship
// 【第一步，频域】每个线程负责一个波矢。它随时间改变一个频率分量，该分量可以影响整片海面。
__global__ void generateSpectrumKernel(float2      *h0,
                                       float2      *ht,
                                       unsigned int in_width,
                                       unsigned int out_width,
                                       unsigned int out_height,
                                       float        t,
                                       float        patchSize)
{
    // block 为 8 × 8。跟踪的线程得到 x=16×8+1=129，y=16×8+0=128。下标从 0 开始。
    unsigned int x         = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y         = blockIdx.y * blockDim.y + threadIdx.y;
    // 初始谱行距 in_width=260。正向项 h0[128×260+129] = h0[33409]。
    unsigned int in_index  = y * in_width + x;
    // 零频在 (128,128)，关于它对称得到 (256−129,256−128)=(127,128)，读 h0[33407]。
    // 对照 x=0 的情况，镜像列是 256。CPU 为此生成到 256 列、256 行，含两个端点。
    unsigned int in_mindex = (out_height - y) * in_width + (out_width - x); // mirrored
    // 当前谱紧排，行距 out_width=256。写 ht[128×256+129]=ht[32897]，不要沿用初始谱的行距。
    unsigned int out_index = y * out_width + x;

    // calculate wave vector
    float2 k;
    // k 指波变化的方向和空间快慢。本例宽高相等，两个轴各减 128。目标点为 k=(2π/100,0)。
    k.x = (-(int)out_width / 2.0f + x) * (2.0f * CUDART_PI_F / patchSize);
    k.y = (-(int)out_width / 2.0f + y) * (2.0f * CUDART_PI_F / patchSize);

    // calculate dispersion w(k)
    // 色散关系把空间波数换成时间角频率。此处 |k|≈0.062832，w≈0.7851 弧度/秒，周期约 8 秒。
    float k_len = sqrtf(k.x * k.x + k.y * k.y);
    float w     = sqrtf(9.81f * k_len);

    if ((x < out_width) && (y < out_height)) {
        // 分别读取两份初始系数。两个 h0 是独立抽样的，下面组合出来的当前谱才在内部正负频率间形成共轭配对。
        float2 h0_k  = h0[in_index];
        float2 h0_mk = h0[in_mindex];

        // output frequency-space complex values
        // t=0 时两项的相位因子都为 1。一次实测 h0(k)≈0.010551−0.018572i，h0(−k)≈−0.003811−0.013816i。
        // 第二项先取共轭，所以和约为 0.006741−0.004757i。后续只改变 t，无需存储前一帧的高度或速度。
        // 波矢互为相反数的内部频点在逆变换中成对贡献实值。下标 0 的边界还涉及另存的端点 256，
        // 不能假设这里输出的整个离散谱严格共轭对称，也不能把逆变换后的虚部都当成精确的 0。
        ht[out_index] =
            complex_add(complex_mult(h0_k, complex_exp(w * t)), complex_mult(conjugate(h0_mk), complex_exp(-w * t)));
        // ht[out_index] = h0_k;
    }
}

// update height map values based on output of FFT
// 【第二步，空间域】调用此核函数前，cuFFT 已在原地址完成二维逆变换。这里一条线程对应网格的一个顶点。
__global__ void updateHeightmapKernel(float *heightMap, float2 *ht, unsigned int width)
{
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    // 同样的 i=32897 现在代表第 128 行第 129 列的空间样本。它来自全部频率的叠加。
    // 可以试着在 t=0 只保留初始谱 (127,128)、(129,128)。频谱中心 ht[32896] 为 0，
    // 逆变换后中心却得到 −2 × 0.006740547 ≈ −0.013481094。改变一个频率可以影响整张高度图。
    unsigned int i = y * width + x;

    // cos(pi * (m1 + m2))
    // 生成频谱时把零频放在中心，FFT 的常规次序从角点开始。两轴各平移半个频带，在空间域多出 (−1)^(x+y)。
    // 再乘一次同样的符号即可抵消。只留中心项时，未经修正会正负交替，修正后才是一张等高平面。
    float sign_correction = ((x + y) & 0x01) ? -1.0f : 1.0f;

    // 图形路径取实部。实测 t=0 时 ht[32897].x≈−0.01082786，129+128 是奇数，写入的高度约为 +0.01082786。
    heightMap[i] = ht[i].x * sign_correction;
}

// update height map values based on output of FFT
// 【测试分支】仅 autoTest=true 时选这里。坐标与奇偶修正和上面一致，最后一行改为读取虚部。
__global__ void updateHeightmapKernel_y(float *heightMap, float2 *ht, unsigned int width)
{
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int i = y * width + x;

    // cos(pi * (m1 + m2))
    float sign_correction = ((x + y) & 0x01) ? -1.0f : 1.0f;

    // 同一次输入得到的虚部约为 +0.00000347，符号修正后约为 −0.00000347。对照图形路径时先核实这一行。
    heightMap[i] = ht[i].y * sign_correction;
}

// generate slope by partial differences in spatial domain
// 【第三步，邻域】前一个核函数已经完成整张高度图的写入，现在可以跨线程块读取相邻高度。
__global__ void calculateSlopeKernel(float *h, float2 *slopeOut, unsigned int width, unsigned int height)
{
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int i = y * width + x;

    // 四条边只要缺一个邻居，两个分量都保留 0。这里既没有单侧差分，也没有循环取另一侧的边界。
    float2 slope = make_float2(0.0f, 0.0f);

    if ((x > 0) && (y > 0) && (x < width - 1) && (y < height - 1)) {
        // x 表示列。读 h[32898]−h[32896]，约 0.00026819−0.01964049 = −0.01937230。
        slope.x = h[i + 1] - h[i - 1];
        // y 表示行，在 GL 水平面上对应 z 轴。读 h[33153]−h[32641]，约 −0.00083982−0.02121871 = −0.02205853。
        slope.y = h[i + width] - h[i - width];
    }

    // 写入两项高度差，仍未除以采样间距。data/ocean.vert 会把水平跨度与缩放后的高度差拼成切向量再求法线。
    slopeOut[i] = slope;
}

// wrapper functions
// 【回到主机】三个包装函数让 .cpp 只需传指针、尺寸和时间，CUDA 的启动语法留在这个编译单元。
extern "C" void cudaGenerateSpectrumKernel(float2      *d_h0,
                                           float2      *d_ht,
                                           unsigned int in_width,
                                           unsigned int out_width,
                                           unsigned int out_height,
                                           float        animTime,
                                           float        patchSize)
{
    // 8 × 8 = 64 个线程一块，向上取整得到 32 × 32 个块，刚好覆盖 65536 个频点。
    dim3 block(8, 8, 1);
    dim3 grid(cuda_iDivUp(out_width, block.x), cuda_iDivUp(out_height, block.y), 1);
    // 返回主机后 runCuda 调用 cufftExecC2C。这里没有在核函数里调用 FFT，也不需要每个线程手工遍历所有波。
    generateSpectrumKernel<<<grid, block>>>(d_h0, d_ht, in_width, out_width, out_height, animTime, patchSize);
}

extern "C" void
cudaUpdateHeightmapKernel(float *d_heightMap, float2 *d_ht, unsigned int width, unsigned int height, bool autoTest)
{
    // 向上取整只解决覆盖范围。取高度和算坡度的核函数没检查多出来的线程，依赖当前尺寸恰好被 8 整除。
    dim3 block(8, 8, 1);
    dim3 grid(cuda_iDivUp(width, block.x), cuda_iDivUp(height, block.y), 1);
    // runCudaTest 传 true 取 .y，runCuda 传 false 取 .x。此分支在主机选择启动哪个核函数。
    if (autoTest) {
        updateHeightmapKernel_y<<<grid, block>>>(d_heightMap, d_ht, width);
    }
    else {
        updateHeightmapKernel<<<grid, block>>>(d_heightMap, d_ht, width);
    }
}

extern "C" void cudaCalculateSlopeKernel(float *hptr, float2 *slopeOut, unsigned int width, unsigned int height)
{
    // 这里仍是同一个默认流，先前高度图的写入先完成。块内 __syncthreads() 无法单独提供这种跨块依赖。
    dim3 block(8, 8, 1);
    dim3 grid2(cuda_iDivUp(width, block.x), cuda_iDivUp(height, block.y), 1);
    calculateSlopeKernel<<<grid2, block>>>(hptr, slopeOut, width, height);
}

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
 * This sample implements a conjugate gradient solver on multiple GPU using
 * Unified Memory optimized prefetching and usage hints.
 *
 */

// includes, system
#include <cuda_runtime.h>
#include <iostream>
#include <map>
#include <set>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <utility>

// Utilities and system includes
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <helper_cuda.h>      // helper function CUDA error checking and initialization
#include <helper_functions.h> // helper for shared functions common to CUDA Samples

namespace cg = cooperative_groups;

const char *sSDKname = "conjugateGradientMultiDeviceCG";

// 【阅读顺序】先读 PeerGroup 的编号和同步，再跟 multiGpuConjugateGradient 的第一行跨卡读取，最后看 main 分配和启动。
// 同目录 conjugateGradientMultiDeviceCG.html 可以选行号、单步观察 1 字节标志、切换点积和查看首轮同步对照。
// 原例要求两张卡。本次只有一张 T400，原例返回 EXIT_WAIVED。以下 T = 6144 取自该卡的资源查询。
// 双卡分工按两张相同配置推演，数值来自在单卡分阶段执行两组任务的对照。所有行号、线程号、rank 均从 0 开始。
#define ENABLE_CPU_DEBUG_CODE 0
#define THREADS_PER_BLOCK     512

// 【两层点积结果】每张设备上的这个 __device__ 变量各有一份，供本卡所有块原子累加。
// 核函数参数 dot_result 则指向两卡共用的一个托管 double。每卡只让一个线程把本卡的和加进去。
__device__ double grid_dot_result = 0.0;

/* genTridiag: generate a random tridiagonal symmetric matrix */
// 【复习 CSR】三对角对称矩阵。第 i 行的系数存在 val[I[i]..I[i+1])，相同下标的 J 给出向量列号。
void genTridiag(int *I, int *J, float *val, int N, int nz)
{
    I[0] = 0, J[0] = 0, J[1] = 1;
    val[0] = (float)rand() / RAND_MAX + 10.0f;
    val[1] = (float)rand() / RAND_MAX;
    int start;

    for (int i = 1; i < N; i++) {
        if (i > 1) {
            I[i] = I[i - 1] + 3;
        }
        else {
            I[1] = 2;
        }

        start        = (i - 1) * 3 + 2;
        J[start]     = i - 1;
        J[start + 1] = i;

        if (i < N - 1) {
            J[start + 2] = i + 1;
        }

        // 复用上一行右侧的系数保证对称。内部行的三个列号为 i-1、i、i+1，所以分区边界会读邻卡负责的元素。
        val[start]     = val[start - 1];
        val[start + 1] = (float)rand() / RAND_MAX + 10.0f;

        if (i < N - 1) {
            val[start + 2] = (float)rand() / RAND_MAX;
        }
    }

    // I[N] 作为最后一行的结束位置。I 需要 N+1 个元素，J 与 val 各需要 nz 个元素。
    I[N] = nz;
}

// I - contains location of the given non-zero element in the row of the matrix
// J - contains location of the given non-zero element in the column of the
// matrix val - contains values of the given non-zero elements of the matrix
// inputVecX - input vector to be multiplied
// outputVecY - resultant vector
// 下面到 cpuConjugateGrad 是可选的 CPU 串行对照。默认不开，最后独立检查 A*x 与右端向量的代码仍会执行。
void cpuSpMV(int *I, int *J, float *val, int nnz, int num_rows, float alpha, float *inputVecX, float *outputVecY)
{
    for (int i = 0; i < num_rows; i++) {
        int num_elems_this_row = I[i + 1] - I[i];

        float output = 0.0;
        for (int j = 0; j < num_elems_this_row; j++) {
            output += alpha * val[I[i] + j] * inputVecX[J[I[i] + j]];
        }
        outputVecY[i] = output;
    }

    return;
}

float dotProduct(float *vecA, float *vecB, int size)
{
    float result = 0.0;

    for (int i = 0; i < size; i++) {
        result = result + (vecA[i] * vecB[i]);
    }

    return result;
}

void scaleVector(float *vec, float alpha, int size)
{
    for (int i = 0; i < size; i++) {
        vec[i] = alpha * vec[i];
    }
}

void saxpy(float *x, float *y, float a, int size)
{
    for (int i = 0; i < size; i++) {
        y[i] = a * x[i] + y[i];
    }
}

void cpuConjugateGrad(int *I, int *J, float *val, float *x, float *Ax, float *p, float *r, int nnz, int N, float tol)
{
    int max_iter = 10000;

    float alpha   = 1.0;
    float alpham1 = -1.0;
    float r0      = 0.0, b, a, na;

    cpuSpMV(I, J, val, nnz, N, alpha, x, Ax);
    saxpy(Ax, r, alpham1, N);

    float r1 = dotProduct(r, r, N);

    int k = 1;

    // 第 1 轮 p=r，第 2 轮起 p=r+b*p。GPU 版把缩放与加法合在一个循环里，点积多出跨卡汇总。
    while (r1 > tol * tol && k <= max_iter) {
        if (k > 1) {
            b = r1 / r0;
            scaleVector(p, b, N);

            saxpy(r, p, alpha, N);
        }
        else {
            for (int i = 0; i < N; i++)
                p[i] = r[i];
        }

        cpuSpMV(I, J, val, nnz, N, alpha, p, Ax);

        float dot = dotProduct(p, Ax, N);
        a         = r1 / dot;

        saxpy(p, x, a, N);
        na = -a;
        saxpy(Ax, r, na, N);

        r0 = r1;
        r1 = dotProduct(r, r, N);

        printf("\nCPU code iteration = %3d, residual = %e\n", k, sqrt(r1));
        k++;
    }
}

// Data filled on CPU needed for MultiGPU operations.
// 【每卡收到什么】这个结构体按值传入核函数。numDevices 相同、deviceRank 各异，指针都指向同一份主机标志表。
struct MultiDeviceData
{
    // 有 D 张参与卡就分配 D-1 个字节。rank 0 负责协调，其他每张卡有一格，rank 1 使用下标 0。
    unsigned char *hostMemoryArrivedList;
    unsigned int   numDevices;
    // 它表示在选中设备中的次序。例如选中了物理设备 1 和 3，启动时传入的 rank 依次是 0 和 1。
    unsigned int   deviceRank;
};

// Class used for coordination of multiple devices.
// 【跨卡协作】这是示例自己写的 C++ 类。grid 只覆盖本卡的协作网格。跨卡编号、跨卡等待都由这个类补上。
class PeerGroup
{
    const MultiDeviceData &data;
    const cg::grid_group  &grid;

    __device__ unsigned char load_arrived(unsigned char *arrived) const
    {
// 按目标 GPU 的计算能力选择编译分支。较早架构走 volatile，本次编译的 SM 7.5 走下面的 PTX。
#if __CUDA_ARCH__ < 700
        return *(volatile unsigned char *)arrived;
#else
        unsigned int result;
        // 读 1 字节标志，.sys 的作用域跨设备。acquire 读到对方 release 写入的值后，后续访问受这次同步约束。
        // %1 来自 64 位地址操作数，%0 是接收结果的 32 位寄存器。实际内存访问宽度由 u8 指定。
        asm volatile("ld.acquire.sys.global.u8 %0, [%1];" : "=r"(result) : "l"(arrived) : "memory");
        return result;
#endif
    }

    __device__ void store_arrived(unsigned char *arrived, unsigned char val) const
    {
#if __CUDA_ARCH__ < 700
        *(volatile unsigned char *)arrived = val;
#else
        unsigned int reg_val = val;
        // release 把本线程此前的操作排在发布标志之前。memory 约束告知编译器这段汇编会涉及内存访问。
        asm volatile("st.release.sys.global.u8 [%1], %0;" ::"r"(reg_val) "l"(arrived) : "memory");

        // Avoids compiler warnings from unused variable val.
        (void)(reg_val = reg_val);
#endif
    }

public:
    __device__ PeerGroup(const MultiDeviceData &data, const cg::grid_group &grid)
        : data(data)
        , grid(grid) {};

    // 【步长】两张卡使用相同的网格大小 T，跨卡总线程数为 2*T。按 T=6144 算，每次递增 12288。
    __device__ unsigned int size() const { return data.numDevices * grid.size(); }

    // 【起点】每卡的 grid.thread_rank() 均从 0 开始。加上 rank*T 后，两个本地线程 2 分别从第 2 和 6146 行开始。
    __device__ unsigned int thread_rank() const { return data.deviceRank * grid.size() + grid.thread_rank(); }

    // 【两卡的屏障】按“卡内集合 → 各卡代表通信 → 卡内放行”读。所有参与线程都要经过对应的同步点。
    __device__ void sync() const
    {
        // ① 先等本卡所有块完成上个阶段，之后本卡代表才能对外表示“本卡已到齐”。
        grid.sync();

        // One thread from each grid participates in the sync.
        // 此处按本地编号选代表，每卡各有一个。换成 peer_group.thread_rank()==0 则两张卡合起来只有一个线程能进入。
        if (grid.thread_rank() == 0) {
            if (data.deviceRank == 0) {
                // Leader grid waits for others to join and then releases them.
                // Other GPUs can arrive in any order, so the leader have to wait for
                // all others.
                // ② rank 0 的代表轮询。两卡时只看第 0 格，初值为 0，必须读到 1 才说明 rank 1 已到达。
                for (int i = 0; i < data.numDevices - 1; i++) {
                    while (load_arrived(&data.hostMemoryArrivedList[i]) == 0)
                        ;
                }
                // ③ 每张参与卡都到达后，rank 0 将其标志写回 0，作为本次放行信号。此时 0 还可以供下一次集合复用。
                for (int i = 0; i < data.numDevices - 1; i++) {
                    store_arrived(&data.hostMemoryArrivedList[i], 0);
                }
                // 这是协调线程执行的系统范围内存栅栏。等另一张卡到达的动作由上面的循环完成。
                __threadfence_system();
            }
            else {
                // Other grids note their arrival and wait to be released.
                // rank 1 的代表先写 1，再等协调卡写回 0。这个分支允许 rank 1 先到，先到的一方会等另一方。
                store_arrived(&data.hostMemoryArrivedList[data.deviceRank - 1], 1);
                while (load_arrived(&data.hostMemoryArrivedList[data.deviceRank - 1]) == 1)
                    ;
            }
        }

        // ④ 本卡其他线程等代表完成握手。若缺少这次卡内同步，其他线程可能在代表还在等待时去读下一阶段的数据。
        grid.sync();
    }
};

__device__ void gpuSpMV(int             *I,
                        int             *J,
                        float           *val,
                        int              nnz,
                        int              num_rows,
                        float            alpha,
                        float           *inputVecX,
                        float           *outputVecY,
                        const PeerGroup &peer_group)
{
    // 【按行交错】一张卡一次负责 T 行，两卡交替。第 6143 行由 rank 0 的块 11、线程 511 处理，再次循环到 18431 行。
    for (int i = peer_group.thread_rank(); i < num_rows; i += peer_group.size()) {
        // 第 6143 行在 CSR 中占 [18428,18431)，J 对应 6142、6143、6144。最后一个输入由 rank 1 的本地线程 0 写。
        int row_elem           = I[i];
        int next_row_elem      = I[i + 1];
        int num_elems_this_row = next_row_elem - row_elem;

        float output = 0.0;
        for (int j = 0; j < num_elems_this_row; j++) {
            // 第 2 轮用 p 做输入时，三个系数约为 0.052962、10.882829、0.203780，对应 p 约为 0.048433、0.033235、0.058895。
            output += alpha * val[row_elem + j] * inputVecX[J[row_elem + j]];
        }

        // 这一行只有本线程写。单卡分阶段对照得到 Ax[6143] ≈ 0.3762531。迭代期间 Ax 这个缓冲区存的是 A*p。
        outputVecY[i] = output;
    }
}

__device__ void gpuSaxpy(float *x, float *y, float a, int size, const PeerGroup &peer_group)
{
    // 相同下标始终由同一个逻辑线程负责。缩放与向量加法只用到本下标，矩阵乘法会读到别的下标。
    for (int i = peer_group.thread_rank(); i < size; i += peer_group.size()) {
        y[i] = a * x[i] + y[i];
    }
}

__device__ void
gpuDotProduct(float *vecA, float *vecB, int size, const cg::thread_block &cta, const PeerGroup &peer_group)
{
    // 【沿用上一例】512 线程分为 16 个 Warp。动态共享内存每块申请 17 个 double，tmp[0..15] 各存一个 Warp 的和。
    extern __shared__ double tmp[];

    double temp_sum = 0.0;

    // 每轮覆盖 12288 项。N = 1706 × 12288 + 8192，多出的 8192 项分给 rank 0 的全部线程和 rank 1 的前 2048 个线程。
    for (int i = peer_group.thread_rank(); i < size; i += peer_group.size()) {
        temp_sum += (double)(vecA[i] * vecB[i]);
    }

    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

    // 第一次 r·r 中若初始化正确，每个乘积均为 1。rank 0 的每个 Warp 得 32 × 1707 = 54624。
    temp_sum = cg::reduce(tile32, temp_sum, cg::plus<double>());

    if (tile32.thread_rank() == 0) {
        tmp[tile32.meta_group_rank()] = temp_sum;
    }

    // 等 16 个 Warp 的 lane 0 都写完自己的槽，Warp 0 再把这 16 个和与 16 个零做一次归约。
    cg::sync(cta);

    if (tile32.meta_group_rank() == 0) {
        temp_sum = tile32.thread_rank() < tile32.meta_group_size() ? tmp[tile32.thread_rank()] : 0.0;
        temp_sum = cg::reduce(tile32, temp_sum, cg::plus<double>());

        if (tile32.thread_rank() == 0) {
            // 每块一次设备范围的原子加。rank 0 的 12 个块各加 873984。rank 1 的前 4 块各加 873984，后 8 块各加 873472。
            // 累加到本卡的 grid_dot_result 后返回，跨卡汇总由调用者执行。原子加本身不会等待其他块都完成。
            atomicAdd(&grid_dot_result, temp_sum);
        }
    }
}

__device__ void gpuCopyVector(float *srcA, float *destB, int size, const PeerGroup &peer_group)
{
    // 只有首轮没有旧的搜索方向，直接按相同的交错分工把 r 复制给 p。
    for (int i = peer_group.thread_rank(); i < size; i += peer_group.size()) {
        destB[i] = srcA[i];
    }
}

__device__ void gpuScaleVectorAndSaxpy(float *x, float *y, float a, float scale, int size, const PeerGroup &peer_group)
{
    // 第 2 轮起，代入 a=1、scale=b 后一次遍历得到 p[i]=r[i]+b*p[i]。
    for (int i = peer_group.thread_rank(); i < size; i += peer_group.size()) {
        y[i] = a * x[i] + scale * y[i];
    }
}

// 【每卡一次协作启动】沿用上一例的 CG 公式。看清 cta、grid 和 peer_group 三个范围，以及哪个线程有权写哪个变量。
extern "C" __global__ void multiGpuConjugateGradient(int            *I,
                                                     int            *J,
                                                     float          *val,
                                                     float          *x,
                                                     float          *Ax,
                                                     float          *p,
                                                     float          *r,
                                                     double         *dot_result,
                                                     int             nnz,
                                                     int             N,
                                                     float           tol,
                                                     MultiDeviceData multi_device_data)
{
    cg::thread_block cta  = cg::this_thread_block();
    cg::grid_group   grid = cg::this_grid();
    // 对每个线程，grid.thread_rank() 是卡内编号，peer_group.thread_rank() 是所有参与卡中的唯一编号。
    PeerGroup        peer_group(multi_device_data, grid);

    const int max_iter = 10000;

    float alpha   = 1.0;
    float alpham1 = -1.0;
    float r0      = 0.0, r1, b, a, na;

    // 与单卡版不同，这里由 GPU 分段初始化 r 和 x。本卡写完自己的 x 不代表相邻分段已经就绪。
    for (int i = peer_group.thread_rank(); i < N; i += peer_group.size()) {
        r[i] = 1.0;
        x[i] = 0.0;
    }

    // 【首轮同步问题】保留上游原行供对照。这里仅等本卡，但下面的 A*x 在分界行会读邻卡初始化的 x。
    // 例如 rank 0 读 x[6144] 前，rank 1 可能还没有写 0。跨卡依赖应由 peer_group.sync() 保护，见 NVIDIA/cuda-samples PR #515。
    cg::sync(grid);

    // 若 x 全部为 0，A*x 应全为 0。对照实验先将 x 填 1 表示旧值，延后 rank 1 初始化，Ax[6143] 就可能约为 0.203780。
    gpuSpMV(I, J, val, nnz, N, alpha, x, Ax, peer_group);

    cg::sync(grid);

    // r 初值为 1，用 r -= Ax 得到残差。若首次乘法用了错误输入，这个偏差会进入以后的残差递推。
    gpuSaxpy(Ax, r, alpham1, N, peer_group);

    cg::sync(grid);

    gpuDotProduct(r, r, N, cta, peer_group);

    // 先等本卡所有块执行完原子加。此时本卡的代表可以读取完整的 grid_dot_result，另一张卡有自己的副本。
    cg::sync(grid);

    // grid 的 0 号线程每张卡各一个。各加一次，得到 10487808 + 10483712 = 20971520，这是正确初始化下的第一次 r·r。
    if (grid.thread_rank() == 0) {
        // atomicAdd_system 在满足系统范围原子条件时协调不同设备对同一份托管 double 的更新。
        atomicAdd_system(dot_result, grid_dot_result);
        // 只清掉本卡的部分和，下次求点积从 0 开始。刚提交的跨卡总和仍留在 *dot_result。
        grid_dot_result = 0.0;
    }
    // 等每张卡都提交完部分和。否则先到的一方可能只读到本卡的值。
    peer_group.sync();

    // 每个线程将同一个 double 总和读入自己的 float 变量，用相同的 r1 和 k 判断是否继续。
    r1 = *dot_result;

    int k = 1;
    while (r1 > tol * tol && k <= max_iter) {
        if (k > 1) {
            // 分阶段对照第 2 轮，b 约为 39630.82 / 20971520 ≈ 0.001889745。
            b = r1 / r0;
            gpuScaleVectorAndSaxpy(r, p, alpha, b, N, peer_group);
        }
        else {
            gpuCopyVector(r, p, N, peer_group);
        }

        // 【每轮跨卡 1/6】等两卡写完方向 p，允许第 6143 行使用新 p[6144]。也确保大家都读过上次的残差平方和。
        peer_group.sync();

        gpuSpMV(I, J, val, nnz, N, alpha, p, Ax, peer_group);

        // 这里按跨卡编号选 0，只有 rank 0 的本地线程 0 清零。它不需要修改另一张卡的 grid_dot_result。
        if (peer_group.thread_rank() == 0) {
            *dot_result = 0.0;
        }
        // 【2/6】所有 Ax 就绪，共用的点积槽已清零。随后两卡分别计算 p·Ax 的本卡部分。
        peer_group.sync();

        gpuDotProduct(p, Ax, N, cta, peer_group);

        // 本卡的块完成归约后，每卡代表才可取走本卡部分和。这里仍只等本卡。
        cg::sync(grid);

        if (grid.thread_rank() == 0) {
            atomicAdd_system(dot_result, grid_dot_result);
            grid_dot_result = 0.0;
        }
        // 【3/6】等两次系统范围原子加都已完成，才允许各线程把 *dot_result 当分母。第 1 轮分母约 241173244.72。
        peer_group.sync();

        // 分阶段对照第 1 轮 a ≈ 0.08695625，第 2 轮 a ≈ 0.09249506。x 和 r 的更新各自按同样的行分工。
        a = r1 / *dot_result;

        gpuSaxpy(p, x, a, N, peer_group);

        na = -a;

        gpuSaxpy(Ax, r, na, N, peer_group);

        r0 = r1;

        // 【4/6】所有线程用完旧分母并完成向量更新，允许全局唯一的 0 号线程复用同一个地址。
        peer_group.sync();

        if (peer_group.thread_rank() == 0) {
            *dot_result = 0.0;
        }

        // 【5/6】等清零完成，接下来将新残差平方和写入这一地址，防止先加上的数又被清掉。
        peer_group.sync();

        gpuDotProduct(r, r, N, cta, peer_group);

        cg::sync(grid);

        if (grid.thread_rank() == 0) {
            atomicAdd_system(dot_result, grid_dot_result);
            grid_dot_result = 0.0;
        }
        // 【6/6】两卡都已贡献新的 r·r。所有线程读到相同的残差平方和，再判断是否进入下一轮。
        peer_group.sync();

        r1 = *dot_result;
        k++;
    }
}

// Map of device version to device number
// 【选卡】键是计算能力 (major, minor)，值是 CUDA 设备编号。这里按计算能力分组，同组的型号和 SM 数量仍可能不同。
std::multimap<std::pair<int, int>, int> getIdenticalGPUs()
{
    int numGpus = 0;
    checkCudaErrors(cudaGetDeviceCount(&numGpus));

    std::multimap<std::pair<int, int>, int> identicalGpus;

    for (int i = 0; i < numGpus; i++) {
        cudaDeviceProp deviceProp;
        checkCudaErrors(cudaGetDeviceProperties(&deviceProp, i));

        // Filter unsupported devices
        // cooperativeLaunch 供每张卡做协作启动，concurrentManagedAccess 用于并发访问托管内存。先检查这两项再入组。
        if (deviceProp.cooperativeLaunch && deviceProp.concurrentManagedAccess) {
            identicalGpus.emplace(std::make_pair(deviceProp.major, deviceProp.minor), i);
        }
        printf("GPU Device %d: \"%s\" with compute capability %d.%d\n",
               i,
               deviceProp.name,
               deviceProp.major,
               deviceProp.minor);
    }

    return identicalGpus;
}

int main(int argc, char **argv)
{
    // 当前程序固定选两张卡。PeerGroup 的标志循环按更多卡写，改常量时还要重新检查选卡逻辑和设备间连接。
    constexpr size_t kNumGpusRequired = 2;
    int              N = 0, nz = 0, *I = NULL, *J = NULL;
    float           *val = NULL;
    const float      tol = 1e-5f;
    float           *x;
    float            rhs = 1.0;
    float            r1;
    float           *r, *p, *Ax;

    printf("Starting [%s]...\n", sSDKname);
    auto gpusByArch = getIdenticalGPUs();

    auto it  = gpusByArch.begin();
    auto end = gpusByArch.end();

    auto bestFit = std::make_pair(it, it);
    // use std::distance to find the largest number of GPUs amongst architectures
    auto distance = [](decltype(bestFit) p) { return std::distance(p.first, p.second); };

    // Read each unique key/pair element in order
    // multimap 按键升序遍历。优先选合格设备数量最多的组，数量相同时用后遇到的较高计算能力组。
    for (; it != end; it = gpusByArch.upper_bound(it->first)) {
        // first and second are iterators bounded within the architecture group
        auto testFit = gpusByArch.equal_range(it->first);
        // Always use devices with highest architecture version or whichever has the
        // most devices available
        if (distance(bestFit) <= distance(testFit))
            bestFit = testFit;
    }

    // 本机仅一张 T400，原程序在这里以 EXIT_WAIVED（2）结束。未进入下面的分配和跨卡运行阶段。
    if (distance(bestFit) < kNumGpusRequired) {
        printf("No two or more GPUs with same architecture capable of "
               "concurrentManagedAccess found. "
               "\nWaiving the sample\n");
        exit(EXIT_WAIVED);
    }

    std::set<int> bestFitDeviceIds;

    // Check & select peer-to-peer access capable GPU devices as enabling p2p
    // access between participating GPUs gives better performance.
    for (auto itr = bestFit.first; itr != bestFit.second; itr++) {
        int deviceId = itr->second;
        checkCudaErrors(cudaSetDevice(deviceId));

        std::for_each(itr, bestFit.second, [&deviceId, &bestFitDeviceIds, &kNumGpusRequired](decltype(*itr) mapPair) {
            if (deviceId != mapPair.second) {
                int access = 0;
                // 先询问 deviceId 能否直接访问候选设备。这个查询有方向，返回的 access 表示能力，下面再实际启用。
                checkCudaErrors(cudaDeviceCanAccessPeer(&access, deviceId, mapPair.second));
                printf("Device=%d %s Access Peer Device=%d\n", deviceId, access ? "CAN" : "CANNOT", mapPair.second);
                if (access && bestFitDeviceIds.size() < kNumGpusRequired) {
                    bestFitDeviceIds.emplace(deviceId);
                    bestFitDeviceIds.emplace(mapPair.second);
                }
                else {
                    printf("Ignoring device %i (max devices exceeded)\n", mapPair.second);
                }
            }
        });

        if (bestFitDeviceIds.size() >= kNumGpusRequired) {
            printf("Selected p2p capable devices - ");
            for (auto devicesItr = bestFitDeviceIds.begin(); devicesItr != bestFitDeviceIds.end(); devicesItr++) {
                printf("deviceId = %d  ", *devicesItr);
            }
            printf("\n");
            break;
        }
    }

    // if bestFitDeviceIds.size() == 0 it means the GPUs in system are not p2p
    // capable, hence we add it without p2p capability check.
    // 找不到可用的 P2P 组合时，原例仍选同组的两张卡。共享的是统一内存地址，数据实际访问路径取决于平台。
    if (!bestFitDeviceIds.size()) {
        printf("Devices involved are not p2p capable.. selecting %zu of them\n", kNumGpusRequired);
        std::for_each(
            bestFit.first, bestFit.second, [&bestFitDeviceIds, &kNumGpusRequired](decltype(*bestFit.first) mapPair) {
                if (bestFitDeviceIds.size() < kNumGpusRequired) {
                    bestFitDeviceIds.emplace(mapPair.second);
                }
                else {
                    printf("Ignoring device %i (max devices exceeded)\n", mapPair.second);
                }
                // Insert the sequence into the deviceIds set
            });
    }
    else {
        // perform cudaDeviceEnablePeerAccess in both directions for all
        // participating devices.
        for (auto p1_itr = bestFitDeviceIds.begin(); p1_itr != bestFitDeviceIds.end(); p1_itr++) {
            checkCudaErrors(cudaSetDevice(*p1_itr));
            for (auto p2_itr = bestFitDeviceIds.begin(); p2_itr != bestFitDeviceIds.end(); p2_itr++) {
                if (*p1_itr != *p2_itr) {
                    // 设置当前设备后，允许它访问另一设备的内存。外层调换当前设备，尝试把两个方向都打开。
                    checkCudaErrors(cudaDeviceEnablePeerAccess(*p2_itr, 0));
                    checkCudaErrors(cudaSetDevice(*p1_itr));
                }
            }
        }
    }

    /* Generate a random tridiagonal symmetric matrix in CSR format */
    // N=20971520，nz=3*N-2=62914558。一个长度 N 的 float 向量为 80 MiB。这里的 N 固定，与单卡版不同。
    N  = 10485760 * 2;
    nz = (N - 2) * 3 + 4;

    // 两卡使用同一组托管地址。每次分工由 peer_group 的起点和步长决定，cudaMallocManaged 本身不做行号划分。
    checkCudaErrors(cudaMallocManaged((void **)&I, sizeof(int) * (N + 1)));
    checkCudaErrors(cudaMallocManaged((void **)&J, sizeof(int) * nz));
    checkCudaErrors(cudaMallocManaged((void **)&val, sizeof(float) * nz));

    float *val_cpu = (float *)malloc(sizeof(float) * nz);

    // CPU 生成矩阵。val_cpu 保留一份主机系数，最后用它独立检查解。I、J 也供核函数和主机验算使用。
    genTridiag(I, J, val_cpu, N, nz);

    memcpy(val, val_cpu, sizeof(float) * nz);
    cudaMemLocation deviceLoc;
    deviceLoc.type = cudaMemLocationTypeDevice;
    deviceLoc.id   = 0; // Device location with initial device 0
    // I、J、val 在计算中只读，ReadMostly 允许驱动视情况建立只读副本。这个提示忽略位置参数，不会让数据独占设备 0。
    checkCudaErrors(cudaMemAdvise(I, sizeof(int) * (N + 1), cudaMemAdviseSetReadMostly, deviceLoc));
    checkCudaErrors(cudaMemAdvise(J, sizeof(int) * nz, cudaMemAdviseSetReadMostly, deviceLoc));
    checkCudaErrors(cudaMemAdvise(val, sizeof(float) * nz, cudaMemAdviseSetReadMostly, deviceLoc));

    checkCudaErrors(cudaMallocManaged((void **)&x, sizeof(float) * N));

    double *dot_result;
    // 两卡最终点积共用 8 字节。注意区分这里的托管 double 与文件开头的每设备变量。
    checkCudaErrors(cudaMallocManaged((void **)&dot_result, sizeof(double)));

    checkCudaErrors(cudaMemset(dot_result, 0, sizeof(double)));

    // temp memory for ConjugateGradient
    checkCudaErrors(cudaMallocManaged((void **)&r, N * sizeof(float)));
    checkCudaErrors(cudaMallocManaged((void **)&p, N * sizeof(float)));
    checkCudaErrors(cudaMallocManaged((void **)&Ax, N * sizeof(float)));

    std::cout << "\nRunning on GPUs = " << kNumGpusRequired << std::endl;
    cudaStream_t nStreams[kNumGpusRequired];

    // 与单卡例一样，每块预留 136 字节动态共享内存。它属于一个块，跨卡同步用的是后面另外申请的主机标志。
    int  sMemSize       = sizeof(double) * ((THREADS_PER_BLOCK / 32) + 1);
    int  numBlocksPerSm = INT_MAX;
    int  numThreads     = THREADS_PER_BLOCK;
    int  numSms         = INT_MAX;
    auto deviceId       = bestFitDeviceIds.begin();

    // set numSms & numBlocksPerSm to be lowest of 2 devices
    while (deviceId != bestFitDeviceIds.end()) {
        cudaDeviceProp deviceProp;
        checkCudaErrors(cudaSetDevice(*deviceId));
        checkCudaErrors(cudaGetDeviceProperties(&deviceProp, *deviceId));

        int numBlocksPerSm_current = 0;
        // 用这一版核函数、512 个线程和 136 字节查询每个 SM 最大同时驻留块数。单卡查询到 T400 的结果为 2。
        checkCudaErrors(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &numBlocksPerSm_current, multiGpuConjugateGradient, numThreads, sMemSize));

        // 两张设备分别查询，取最小的每 SM 块数和最小的 SM 数。这样两卡网格同样大且都能满足各自的协作启动限制。
        if (numBlocksPerSm > numBlocksPerSm_current) {
            numBlocksPerSm = numBlocksPerSm_current;
        }
        if (numSms > deviceProp.multiProcessorCount) {
            numSms = deviceProp.multiProcessorCount;
        }
        deviceId++;
    }

    if (!numBlocksPerSm) {
        printf("Max active blocks per SM is returned as 0.\n Hence, Waiving the "
               "sample\n");
        exit(EXIT_WAIVED);
    }

    int device_count       = 0;
    // 以下用 T 表示 totalThreadsPerGPU。以两张相同配置推演，T=6×2×512=6144。PeerGroup 的编号依赖相同的 T。
    int totalThreadsPerGPU = numSms * numBlocksPerSm * THREADS_PER_BLOCK;
    deviceId               = bestFitDeviceIds.begin();
    while (deviceId != bestFitDeviceIds.end()) {
        checkCudaErrors(cudaSetDevice(*deviceId));
        // 每卡建一个流，先在各自的流中排入本卡预取，稍后把本卡的核函数排在后面。
        checkCudaErrors(cudaStreamCreate(&nStreams[device_count]));

        // 取整得到 1706 组完整的两卡区间。末尾 8192 项未逐段设置下面的向量提示，但核函数 i<N 仍会处理它们。
        int perGPUIter = N / (totalThreadsPerGPU * kNumGpusRequired);
        // rank 0 从下标 0 开始，rank 1 从下标 T 开始。offset 是元素数，传给 cudaMemAdvise 的长度是字节数。
        int offset_Ax  = device_count * totalThreadsPerGPU;
        int offset_r   = device_count * totalThreadsPerGPU;
        int offset_p   = device_count * totalThreadsPerGPU;
        int offset_x   = device_count * totalThreadsPerGPU;

        // Create device location with specific device ID
        cudaMemLocation deviceLoc;
        deviceLoc.type = cudaMemLocationTypeDevice;
        deviceLoc.id   = *deviceId;
        // 将只读的矩阵数据分别预取到两张卡。此处 I 请求的是 N 个 int，实际分配了 N+1 个，仍可通过托管地址访问 I[N]。
        checkCudaErrors(cudaMemPrefetchAsync(I, sizeof(int) * N, deviceLoc, 0, nStreams[device_count]));
        checkCudaErrors(cudaMemPrefetchAsync(val, sizeof(float) * nz, deviceLoc, 0, nStreams[device_count]));
        checkCudaErrors(cudaMemPrefetchAsync(J, sizeof(float) * nz, deviceLoc, 0, nStreams[device_count]));

        if (offset_Ax <= N) {
            for (int i = 0; i < perGPUIter; i++) {
                // PreferredLocation 指定本段优先驻留在哪张卡，不强制迁移或独占。每段是 T 个 float，例中为 24 KiB。
                cudaMemAdvise(
                    Ax + offset_Ax, sizeof(float) * totalThreadsPerGPU, cudaMemAdviseSetPreferredLocation, deviceLoc);
                cudaMemAdvise(
                    r + offset_r, sizeof(float) * totalThreadsPerGPU, cudaMemAdviseSetPreferredLocation, deviceLoc);
                cudaMemAdvise(
                    x + offset_x, sizeof(float) * totalThreadsPerGPU, cudaMemAdviseSetPreferredLocation, deviceLoc);
                cudaMemAdvise(
                    p + offset_p, sizeof(float) * totalThreadsPerGPU, cudaMemAdviseSetPreferredLocation, deviceLoc);

                // AccessedBy 提示相应设备会访问该段，让运行时尽量预先准备映射。它也不等价于数据已搬完。
                cudaMemAdvise(
                    Ax + offset_Ax, sizeof(float) * totalThreadsPerGPU, cudaMemAdviseSetAccessedBy, deviceLoc);
                cudaMemAdvise(r + offset_r, sizeof(float) * totalThreadsPerGPU, cudaMemAdviseSetAccessedBy, deviceLoc);
                cudaMemAdvise(p + offset_p, sizeof(float) * totalThreadsPerGPU, cudaMemAdviseSetAccessedBy, deviceLoc);
                cudaMemAdvise(x + offset_x, sizeof(float) * totalThreadsPerGPU, cudaMemAdviseSetAccessedBy, deviceLoc);

                // 与核函数网格步长一致，每次跳过两卡各自的一段。rank 0 对应 0、12288、24576…，rank 1 对应 6144、18432、30720…
                offset_Ax += totalThreadsPerGPU * kNumGpusRequired;
                offset_r += totalThreadsPerGPU * kNumGpusRequired;
                offset_p += totalThreadsPerGPU * kNumGpusRequired;
                offset_x += totalThreadsPerGPU * kNumGpusRequired;

                if (offset_Ax >= N) {
                    break;
                }
            }
        }

        device_count++;
        deviceId++;
    }

#if ENABLE_CPU_DEBUG_CODE
    float *Ax_cpu = (float *)malloc(sizeof(float) * N);
    float *r_cpu  = (float *)malloc(sizeof(float) * N);
    float *p_cpu  = (float *)malloc(sizeof(float) * N);
    float *x_cpu  = (float *)malloc(sizeof(float) * N);

    for (int i = 0; i < N; i++) {
        r_cpu[i]  = 1.0;
        Ax_cpu[i] = x_cpu[i] = 0.0;
    }
#endif

    printf("Total threads per GPU = %d numBlocksPerSm  = %d\n",
           numSms * numBlocksPerSm * THREADS_PER_BLOCK,
           numBlocksPerSm);
    dim3 dimGrid(numSms * numBlocksPerSm, 1, 1), dimBlock(THREADS_PER_BLOCK, 1, 1);

    // Structure used for cross-grid synchronization.
    MultiDeviceData multi_device_data;
    // 两张卡只需一个字节。cudaHostAllocPortable 申请各上下文都能识别的锁页主机内存。本例通过该指针进行设备端握手。
    checkCudaErrors(cudaHostAlloc(&multi_device_data.hostMemoryArrivedList,
                                  (kNumGpusRequired - 1) * sizeof(*multi_device_data.hostMemoryArrivedList),
                                  cudaHostAllocPortable));
    // 初始置 0。CPU 准备好这张表后，反复写 1 和写回 0 的是两卡的代表线程。
    memset(multi_device_data.hostMemoryArrivedList,
           0,
           (kNumGpusRequired - 1) * sizeof(*multi_device_data.hostMemoryArrivedList));
    multi_device_data.numDevices = kNumGpusRequired;
    multi_device_data.deviceRank = 0;

    // 启动接口接收实参变量的地址。最后一个结构体按值传递，因此两次启动各自取得当时的 rank，表指针的值相同。
    void *kernelArgs[] = {
        (void *)&I,
        (void *)&J,
        (void *)&val,
        (void *)&x,
        (void *)&Ax,
        (void *)&p,
        (void *)&r,
        (void *)&dot_result,
        (void *)&nz,
        (void *)&N,
        (void *)&tol,
        (void *)&multi_device_data,
    };

    printf("Launching kernel\n");

    deviceId     = bestFitDeviceIds.begin();
    device_count = 0;
    // 【先全部发出】逐卡设为当前设备并各提交一次，使用本卡自己的流。若发出第一张卡后立刻同步，它可能一直等未启动的另一张卡。
    while (deviceId != bestFitDeviceIds.end()) {
        checkCudaErrors(cudaSetDevice(*deviceId));
        checkCudaErrors(cudaLaunchCooperativeKernel(
            (void *)multiGpuConjugateGradient, dimGrid, dimBlock, kernelArgs, sMemSize, nStreams[device_count++]));
        // 第一次调用传入 rank 0，返回后递增，第二次传入 rank 1。设备上的第一份结构体不会跟着改变。
        multi_device_data.deviceRank++;
        deviceId++;
    }

    // Synchronize all kernel streams across all devices before prefetching to host.
    // This ensures GPU writes are fully visible before page migration begins.
    deviceId     = bestFitDeviceIds.begin();
    device_count = 0;
    // 【再分别等待】两卡的任务均已提交。现在 CPU 逐一等各卡对应的流结束，然后才能将结果预取回主机。
    while (deviceId != bestFitDeviceIds.end()) {
        checkCudaErrors(cudaSetDevice(*deviceId));
        checkCudaErrors(cudaStreamSynchronize(nStreams[device_count++]));
        deviceId++;
    }

    cudaMemLocation hostLoc;
    hostLoc.type = cudaMemLocationTypeHost;
    // 等两条计算流后，在当前设备的默认流上再排入 x 和 dot_result 的主机预取。下面的设备同步也等这次预取完成。
    checkCudaErrors(cudaMemPrefetchAsync(x, sizeof(float) * N, hostLoc, 0));
    checkCudaErrors(cudaMemPrefetchAsync(dot_result, sizeof(double), hostLoc, 0));
    // Ensure the async prefetch of x/dot_result on the null stream completes before
    // CPU access. cudaStreamSynchronize only covers the kernel streams, not the null stream.
    checkCudaErrors(cudaDeviceSynchronize());

    r1 = (float)*dot_result;

    printf("GPU Final, residual = %e \n  ", sqrt(r1));

#if ENABLE_CPU_DEBUG_CODE
    cpuConjugateGrad(I, J, val, x_cpu, Ax_cpu, p_cpu, r_cpu, nz, N, tol);
#endif

    float rsum, diff, err = 0.0;

    // 逐行重算 A*x 与右端 1 的最大绝对差，独立于循环内递推的残差。初始化有问题时，两项检查可能给出不同结论。
    for (int i = 0; i < N; i++) {
        rsum = 0.0;

        for (int j = I[i]; j < I[i + 1]; j++) {
            rsum += val_cpu[j] * x[J[j]];
        }

        diff = fabs(rsum - rhs);

        if (diff > err) {
            err = diff;
        }
    }

    // 主机锁页表用 cudaFreeHost，托管数组和标量用 cudaFree，普通 malloc 对应 free。原例未显式销毁各卡的流。
    checkCudaErrors(cudaFreeHost(multi_device_data.hostMemoryArrivedList));
    checkCudaErrors(cudaFree(I));
    checkCudaErrors(cudaFree(J));
    checkCudaErrors(cudaFree(val));
    checkCudaErrors(cudaFree(x));
    checkCudaErrors(cudaFree(r));
    checkCudaErrors(cudaFree(p));
    checkCudaErrors(cudaFree(Ax));
    checkCudaErrors(cudaFree(dot_result));
    free(val_cpu);

#if ENABLE_CPU_DEBUG_CODE
    free(Ax_cpu);
    free(r_cpu);
    free(p_cpu);
    free(x_cpu);
#endif

    // err 在这里打印，最终是否通过使用 sqrt(r1) 与 tol 的比较。复习时应对照这两个数值。
    printf("Test Summary:  Error amount = %f \n", err);
    fprintf(stdout, "&&&& conjugateGradientMultiDeviceCG %s\n", (sqrt(r1) < tol) ? "PASSED" : "FAILED");
    exit((sqrt(r1) < tol) ? EXIT_SUCCESS : EXIT_FAILURE);
}

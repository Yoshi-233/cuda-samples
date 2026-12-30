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
 * This sample implements a conjugate gradient solver on GPU using
 * Multi Block Cooperative Groups, also uses Unified Memory.
 *
 */

// includes, system
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Utilities and system includes
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <helper_cuda.h>      // helper function CUDA error checking and initialization
#include <helper_functions.h> // helper for shared functions common to CUDA Samples

namespace cg = cooperative_groups;

const char *sSDKname = "conjugateGradientMultiBlockCG";

// 【阅读顺序】先找 gpuConjugateGradient 的 while，接着看 main 末尾怎样协作启动，再跟 gpuDotProduct 的结果。
// 同目录 conjugateGradientMultiBlockCG.html 可以选线程、核对跨块读取，并查看每轮 6 次网格同步。
// 本例沿用上一例的稀疏方程。现在 CPU 提交一个协作核函数，GPU 线程自己决定是否再做一轮。
#define ENABLE_CPU_DEBUG_CODE 0
// 每块 512 线程。以下实测来自 T400，6 个 SM、每个 SM 最多驻留 2 块，实际以查询结果为准。
#define THREADS_PER_BLOCK     512

/* genTridiag: generate a random tridiagonal symmetric matrix */
// 【矩阵数据】与前一例相同。第 i 行的存储区间为 [I[i], I[i+1])，J 存列号，val 存系数。
void genTridiag(int *I, int *J, float *val, int N, int nz)
{
    I[0] = 0, J[0] = 0, J[1] = 1;
    val[0] = static_cast<float>(rand()) / RAND_MAX + 10.0f;
    val[1] = static_cast<float>(rand()) / RAND_MAX;
    int start;

    for (int i = 1; i < N; i++) {
        if (i > 1) {
            I[i] = I[i - 1] + 3;
        }
        else {
            I[1] = 2;
        }

        // 例如第 2 行从下标 5 开始。下标 5、6、7 对应第 1、2、3 列。所有下标从 0 开始。
        start        = (i - 1) * 3 + 2;
        J[start]     = i - 1;
        J[start + 1] = i;

        if (i < N - 1) {
            J[start + 2] = i + 1;
        }

        // 沿用上一行的右邻系数，使上下两条次对角线对称。主对角至少为 10，两侧系数各不超过 1。
        val[start]     = val[start - 1];
        val[start + 1] = static_cast<float>(rand()) / RAND_MAX + 10.0f;

        if (i < N - 1) {
            val[start + 2] = static_cast<float>(rand()) / RAND_MAX;
        }
    }

    // 额外的一项给出最后一行的右边界。所有行都可以按同一套循环访问。
    I[N] = nz;
}

// I - contains location of the given non-zero element in the row of the matrix
// J - contains location of the given non-zero element in the column of the
// matrix val - contains values of the given non-zero elements of the matrix
// inputVecX - input vector to be multiplied
// outputVecY - resultant vector
// 【CPU 对照】这些普通 C++ 函数由 cpuConjugateGrad 使用。默认开关是 0，主机仍会在最后独立验算 Ax。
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

// 乘法的两个输入是 float，结果再加到 double 上。GPU 版本将这些乘积分给多个线程，求和顺序会改变。
double dotProduct(float *vecA, float *vecB, int size)
{
    double result = 0.0;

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

// 想复习数学步骤可以先读这版串行循环。r1、r0 表示新旧残差平方和，a 是步长，b 是方向系数。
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

    while (r1 > tol * tol && k <= max_iter) {
        if (k > 1) {
            b = r1 / r0;
            // CPU 分两次走完整条向量，先 p = b*p，再 p = r+p。GPU 版的 gpuScaleVectorAndSaxpy 用一次遍历完成。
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

// 【GPU 上的行分工】本文件的 __device__ 辅助函数由已在运行的线程直接调用，无需 CPU 逐步再次启动。
__device__ void gpuSpMV(int                  *I,
                        int                  *J,
                        float                *val,
                        int                   nnz,
                        int                   num_rows,
                        float                 alpha,
                        float                *inputVecX,
                        float                *outputVecY,
                        cg::thread_block     &cta,
                        const cg::grid_group &grid)
{
    // 本例 grid 是一维。i 从 blockIdx.x * 512 + threadIdx.x 开始，每次跳过整个网格的 6144 个线程。
    // 块 0 的线程 2 计算第 2、6146、12290、…、1044482 行，各行内部只有少数几个乘积需要累加。
    for (int i = grid.thread_rank(); i < num_rows; i += grid.size()) {
        // 以第 511 行为例，I[511] = 1532、I[512] = 1535。三项下标为 1532、1533、1534。
        int row_elem           = I[i];
        int next_row_elem      = I[i + 1];
        int num_elems_this_row = next_row_elem - row_elem;

        float output = 0.0;
        // 这行的三个乘积由同一个线程依次累加。多个线程同时处理不同行，inputVecX 的下标取自 J。
        for (int j = 0; j < num_elems_this_row; j++) {
            // I or J or val arrays - can be put in shared memory
            // as the access is random and reused in next calls of gpuSpMV function.
            // 当输入是 p 时，第 511 行需要 p[510]、p[511]、p[512]。最后一项由块 1 的线程 0 更新。
            // 所以调用者在写好 p 后必须先完成跨块同步。本次第 2 轮用新的 p[512] ≈ 0.06067678，得 Ax[511] ≈ -0.32944435。
            output += alpha * val[row_elem + j] * inputVecX[J[row_elem + j]];
        }

        // 输出只写自己的行。这块名叫 Ax 的缓冲区在初始化时存 A*x，进入迭代后复用来存 q = A*p。
        outputVecY[i] = output;
    }
}

// 【向量更新】相当于上一例的 SAXPY。每个线程只读写自己负责的下标，最后把新值留在 y 中。
__device__ void gpuSaxpy(float *x, float *y, float a, int size, const cg::grid_group &grid)
{
    for (int i = grid.thread_rank(); i < size; i += grid.size()) {
        y[i] = a * x[i] + y[i];
    }
}

// 【点积的四层求和】用初始 r·r 举例。r 全是 1，便于检查每个线程、每个 Warp、每个块究竟处理了多少项。
__device__ void gpuDotProduct(float                  *vecA,
                              float                  *vecB,
                              double                 *result,
                              int                     size,
                              const cg::thread_block &cta,
                              const cg::grid_group   &grid)
{
    // 每个块独享一份动态共享内存。主机预留 17 个 double，下面只访问 tmp[0..15]，每个 Warp 一格。
    extern __shared__ double tmp[];

    // ① 每个线程用私有的 temp_sum 累积。1048576 = 6144 × 170 + 4096，前 4096 个线程多处理一项。
    double temp_sum = 0.0;
    // 所以全局线程 0～4095 各累加 171 项，4096～6143 各累加 170 项。线程 2 的首次部分和为 171。
    for (int i = grid.thread_rank(); i < size; i += grid.size()) {
        // 先用 float 相乘，再把乘积转为 double 累加。若规模缩到 4，没分到数据的线程也要带着 0 参加后续归约。
        temp_sum += static_cast<double>(vecA[i] * vecB[i]);
    }

    // ② 每块切成 16 个大小为 32 的组。thread_rank 是组内编号，meta_group_rank 是本组在块里的编号。
    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

    // 同一组的 32 个线程分别贡献自己的部分和，都得到该组总和。块 0 的每组得到 32 × 171 = 5472。
    temp_sum = cg::reduce(tile32, temp_sum, cg::plus<double>());

    // 每组只让 lane 0 写一次。例如块 0 中，Warp 2 的线程 64 负责写 tmp[2] = 5472，稍后由线程 2 读走。
    if (tile32.thread_rank() == 0) {
        tmp[tile32.meta_group_rank()] = temp_sum;
    }

    // ③ 等本块 16 个 Warp 把各自的部分和写完。下一步会跨 Warp 读共享内存，所以只同步单个 Warp 不够。
    cg::sync(cta);

    // 只让 Warp 0 做第二次归约。其他 Warp 不进这个分支，稍后仍要和本块及其他块一起经过网格同步。
    if (tile32.meta_group_rank() == 0) {
        // lane 0～15 分别读 tmp[0..15]，lane 16～31 提供 0。因此块 0 的线程 2 此时读的是 Warp 2 的总和。
        temp_sum = tile32.thread_rank() < tile32.meta_group_size() ? tmp[tile32.thread_rank()] : 0.0;
        // 块 0～7 各得到 16 × 5472 = 87552。块 8～11 的每组有 5440，每块合计 87040。
        temp_sum = cg::reduce(tile32, temp_sum, cg::plus<double>());

        if (tile32.thread_rank() == 0) {
            // ④ 每块只有线程 0 执行一次全局原子加。12 个块合计 8 × 87552 + 4 × 87040 = 1048576。
            // 原子加保护对同一地址的更新，调用者还要等所有块都加完，才能把最终和作为下一步的输入。
            atomicAdd(result, temp_sum);
        }
    }
}

// 第一轮 p = r，用一份独立的向量保存方向。接下来更新 r 时还会用到 p。
__device__ void gpuCopyVector(float *srcA, float *destB, int size, const cg::grid_group &grid)
{
    for (int i = grid.thread_rank(); i < size; i += grid.size()) {
        destB[i] = srcA[i];
    }
}

// 从第二轮开始，把上一例的 Sscal 和 Saxpy 合并成一遍。调用处 x 指残差 r、y 指方向 p。
__device__ void
gpuScaleVectorAndSaxpy(const float *x, float *y, float a, float scale, int size, const cg::grid_group &grid)
{
    for (int i = grid.thread_rank(); i < size; i += grid.size()) {
        // 代入 a = alpha = 1、scale = b，得到 p[i] = r[i] + b * p[i]。同一下标的旧 p 读完就能覆盖。
        // 四行对照第 2 轮，p[2] = -1/23 + (1/529) × 1 = -22/529。省去了一次中间结果写回和重新读取。
        y[i] = a * x[i] + scale * y[i];
    }
}

// 【求解器入口】__launch_bounds__(512) 告诉编译器这个核函数的块大小上限。实际启动规模由 main 决定。
// __launch_bounds__ keeps one full block resident: under -G, register inflation can drop
// occupancy to 0 blocks/SM, zeroing the cooperative grid and failing the launch (Blackwell sm_110+).
extern "C" __global__ void __launch_bounds__(THREADS_PER_BLOCK) gpuConjugateGradient(int    *I,
                                                int    *J,
                                                float  *val,
                                                float  *x,
                                                float  *Ax,
                                                float  *p,
                                                float  *r,
                                                double *dot_result,
                                                int     nnz,
                                                int     N,
                                                float   tol)
{
    // cta 的范围是自己的块，grid 包含本次协作启动的全部块。块内共享表和所有块都要访问的 dot_result 分属不同范围。
    cg::thread_block cta  = cg::this_thread_block();
    cg::grid_group   grid = cg::this_grid();

    int max_iter = 10000;

    float alpha   = 1.0;
    float alpham1 = -1.0;
    // 这些标量和下面的 k 都是线程私有变量。各线程在同步后读取相同的全局点积，按同样的步骤得出相同的判断。
    float r0      = 0.0, r1, b, a, na;

    // 【进入循环前】x 全零，r 暂存全 1 的右端向量。先算 Ax，再做 r -= Ax，最后求 r·r。
    gpuSpMV(I, J, val, nnz, N, alpha, x, Ax, cta, grid);

    // 等初始化的 Ax 写完再读。此处连续两个函数按相同下标分工，原例统一按阶段设置网格屏障。
    cg::sync(grid);

    gpuSaxpy(Ax, r, alpham1, N, grid);

    // 让初始残差更新全部完成，接着各线程按步长读取自己的分量，参与第一次点积。
    cg::sync(grid);

    // 主机已将 *dot_result 初始化为 0。每块的原子加都针对这一份 double，后面多次复用该地址。
    gpuDotProduct(r, r, dot_result, N, cta, grid);

    // 等所有块都把各自的部分和加完，才允许任何线程读取点积。默认输入首次读到的值是 1048576。
    cg::sync(grid);

    // 全局累加器是 double，本地 r1 是 float，赋值会转换精度。r1 直接和 tol² 比较，打印才开方。
    r1 = *dot_result;

    int k = 1;
    // 【本轮循环】整个协作网格运行同一个 while。即使某个线程没有元素，也要照常参加网格同步。
    while (r1 > tol * tol && k <= max_iter) {
        if (k > 1) {
            // 上轮结束时保存过 r0。原规模第 2 轮 b ≈ 1980.1451 / 1048576 ≈ 0.001888414。
            b = r1 / r0;
            // 本机第 2 轮线程 2 读 r[2] ≈ -0.03547284、旧 p[2] = 1，写出 p[2] ≈ -0.03358443。
            gpuScaleVectorAndSaxpy(r, p, alpha, b, N, grid);
        }
        else {
            // 第 1 轮没有历史方向，直接复制。这个分支和上一例单独执行第一轮的作用一致。
            gpuCopyVector(r, p, N, grid);
        }

        // 【同步 1/6】全网格等 p 更新完。块 0 的线程 511 下一步读 p[512]，必须等块 1 的线程 0 写完它。
        cg::sync(grid);

        // 第 2 轮线程 2 用 CSR 的第 2 行和新方向做乘加，得到 Ax[2] ≈ -0.39423087。
        gpuSpMV(I, J, val, nnz, N, alpha, p, Ax, cta, grid);

        // 当前 Ax = A*p 的乘法不使用全局点积槽。上轮的残差平方和已被各线程读到私有 r1，可复用这个地址。
        if (threadIdx.x == 0 && blockIdx.x == 0)
            *dot_result = 0.0;

        // 【同步 2/6】等所有块写完 Ax，也等全局线程 0 清完 dot_result。随后各块从 0 开始累加 p·Ax。
        cg::sync(grid);

        // 第 1 轮的 p·Ax 在四行对照中是 11 + 12 + 12 + 11 = 46。原规模第 1 轮约为 12058322.285。
        gpuDotProduct(p, Ax, dot_result, N, cta, grid);

        // 【同步 3/6】所有块的 atomicAdd 都完成后，各线程才用同一个 p·Ax 求步长。
        cg::sync(grid);

        // 现在每个线程都可以本地做除法。四行例第 1 轮 a = 4/46 = 2/23，原规模第 2 轮 a ≈ 0.09250715。
        a = r1 / *dot_result;

        // 用同一份 p 和 Ax 更新 x 与 r。两次操作写到不同向量，后一次不读取刚更新的 x，中间无需全网格等待。
        gpuSaxpy(p, x, a, N, grid);
        na = -a;
        // 原规模第 2 轮线程 2 得到 x[2] ≈ 0.08385190，r[2] ≈ 0.00099634。
        gpuSaxpy(Ax, r, na, N, grid);

        // 每个线程把自己读到的旧平方和保存到 r0，为下一轮计算 b 做准备。
        r0 = r1;

        // 【同步 4/6】等所有线程用完 p·Ax 并完成向量更新。否则快线程可能先清零，慢线程还在读取除数。
        cg::sync(grid);
        // 同一块显存下一步改存 r·r。只让全局线程 0 清零，避免多个普通写入同时竞争同一个地址。
        if (threadIdx.x == 0 && blockIdx.x == 0)
            *dot_result = 0.0;

        // 【同步 5/6】等清零完成再开始下一次原子累加，避免后到的清零抹掉某些块刚加上的部分和。
        cg::sync(grid);

        // 第 2 个点积是更新后的 r·r，决定本轮是否已经达到精度要求。
        gpuDotProduct(r, r, dot_result, N, cta, grid);

        // 【同步 6/6】等各块加完点积再读。若线程看到不同的残差，可能导致一部分继续循环、其他线程退出。
        cg::sync(grid);

        // 各线程读同一个数，k 一起增加。若继续迭代，下一轮同步 1 也保证这次读取早于下次清零。
        r1 = *dot_result;
        k++;
    }
}

bool areAlmostEqual(float a, float b, float maxRelDiff)
{
    float diff    = fabsf(a - b);
    float abs_a   = fabsf(a);
    float abs_b   = fabsf(b);
    float largest = abs_a > abs_b ? abs_a : abs_b;

    if (diff <= largest * maxRelDiff) {
        return true;
    }
    else {
        printf("maxRelDiff = %.8e\n", maxRelDiff);
        printf("diff %.8e > largest * maxRelDiff %.8e therefore %.8e and %.8e are not "
               "same\n",
               diff,
               largest * maxRelDiff,
               a,
               b);
        return false;
    }
}

// 【主机端】建议从 GPU 主循环回到这里，重点看能力检查、启动配置、主机何时可读结果。
int main(int argc, char **argv)
{
    int         N = 0, nz = 0, *I = NULL, *J = NULL;
    float      *val = NULL;
    const float tol = 1e-5f;
    float      *x;
    float      *rhs;
    float       r1;
    float      *r, *p, *Ax;
    cudaEvent_t start, stop;

    printf("Starting [%s]...\n", sSDKname);

    // This will pick the best possible CUDA capable device
    cudaDeviceProp deviceProp;
    int            devID = findCudaDevice(argc, (const char **)argv);
    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, devID));

    // 需要统一内存。CPU 直接填写 CSR 和向量，GPU 访问同一批托管地址。数据的物理驻留位置可改变。
    if (!deviceProp.managedMemory) {
        // This sample requires being run on a device that supports Unified Memory
        fprintf(stderr, "Unified Memory not supported on this device\n");
        exit(EXIT_WAIVED);
    }

    // This sample requires being run on a device that supports Cooperative Kernel
    // Launch
    // 用到 cg::sync(grid) 的核函数需要设备支持协作启动，且启动时要限制网格规模。
    if (!deviceProp.cooperativeLaunch) {
        printf("\nSelected GPU (%d) does not support Cooperative Kernel Launch, "
               "Waiving the run\n",
               devID);
        exit(EXIT_WAIVED);
    }

    // Statistics about the GPU device
    printf("> GPU device has %d Multi-Processors, SM %d.%d compute capabilities\n\n",
           deviceProp.multiProcessorCount,
           deviceProp.major,
           deviceProp.minor);

    /* Generate a random tridiagonal symmetric matrix in CSR format */
    // 默认仍为 1048576 行和 3145726 个存储项，和上一例的输入生成方式相同。
    N  = 1048576;
    nz = (N - 2) * 3 + 4;

    cudaMallocManaged(reinterpret_cast<void **>(&I), sizeof(int) * (N + 1));
    cudaMallocManaged(reinterpret_cast<void **>(&J), sizeof(int) * nz);
    cudaMallocManaged(reinterpret_cast<void **>(&val), sizeof(float) * nz);

    genTridiag(I, J, val, N, nz);

    cudaMallocManaged(reinterpret_cast<void **>(&x), sizeof(float) * N);
    cudaMallocManaged(reinterpret_cast<void **>(&rhs), sizeof(float) * N);

    double *dot_result;

    // 全网格共用一个 8 字节的点积结果。主机清一次零，进入每轮后由全局线程 0 负责后续清零。
    cudaMallocManaged(reinterpret_cast<void **>(&dot_result), sizeof(double));

    *dot_result = 0.0;

    // temp memory for CG
    checkCudaErrors(cudaMallocManaged(reinterpret_cast<void **>(&r), N * sizeof(float)));
    checkCudaErrors(cudaMallocManaged(reinterpret_cast<void **>(&p), N * sizeof(float)));
    checkCudaErrors(cudaMallocManaged(reinterpret_cast<void **>(&Ax), N * sizeof(float)));

    cudaDeviceSynchronize();

    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));

// 开关默认为 0，不执行额外的串行求解。后面的 CSR 验算不受这个开关影响。
#if ENABLE_CPU_DEBUG_CODE
    float *Ax_cpu = reinterpret_cast<float *>(malloc(sizeof(float) * N));
    float *r_cpu  = reinterpret_cast<float *>(malloc(sizeof(float) * N));
    float *p_cpu  = reinterpret_cast<float *>(malloc(sizeof(float) * N));
    float *x_cpu  = reinterpret_cast<float *>(malloc(sizeof(float) * N));

    for (int i = 0; i < N; i++) {
        r_cpu[i]  = 1.0;
        Ax_cpu[i] = x_cpu[i] = 0.0;
    }

#endif

    for (int i = 0; i < N; i++) {
        // rhs 保留原始右端向量，r 在 GPU 迭代时不断更新。最后 CPU 用 rhs 验算，不能拿变化后的 r 代替它。
        r[i] = rhs[i] = 1.0;
        x[i]          = 0.0;
    }

    // 参数表中各项是实参变量的地址。例如 &x 让启动接口取到指针值，核函数里的 x 仍是 float*。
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
    };

    // 每块 512/32 = 16 个 Warp。这里申请 (16 + 1) × 8 = 136 字节，归约实际使用 128 字节。
    int sMemSize       = sizeof(double) * ((THREADS_PER_BLOCK / 32) + 1);
    int numBlocksPerSm = 0;
    int numThreads     = THREADS_PER_BLOCK;

    // 输入具体核函数、每块线程数、每块动态共享内存字节数，查询一个 SM 在这些资源条件下最多能驻留多少块。
    checkCudaErrors(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocksPerSm, gpuConjugateGradient, numThreads, sMemSize));

    int  numSms = deviceProp.multiProcessorCount;
    // 本机 6 个 SM × 每个最多 2 块 = 12 块，共 6144 个线程。用网格步长循环覆盖百万行，保持协作网格规模可驻留。
    dim3 dimGrid(numSms * numBlocksPerSm, 1, 1), dimBlock(THREADS_PER_BLOCK, 1, 1);
    checkCudaErrors(cudaEventRecord(start, 0));
    checkCudaErrors(
        // 一次启动涵盖初始化、全部迭代和停止判断。最后的 NULL 选择默认流，前后两个事件包住整次执行。
        cudaLaunchCooperativeKernel((void *)gpuConjugateGradient, dimGrid, dimBlock, kernelArgs, sMemSize, NULL));
    checkCudaErrors(cudaEventRecord(stop, 0));
    // CPU 等设备完成后再读托管结果。循环里由 GPU 自行等待其他块，主机不用逐轮拷回一个标量。
    checkCudaErrors(cudaDeviceSynchronize());

    float time;
    // 这里的事件耗时可能包含托管内存的迁移等成本。不能仅凭一次计时判断比上一例更快。
    checkCudaErrors(cudaEventElapsedTime(&time, start, stop));

    // 此时 *dot_result 保存最后一次 r·r，原例不打印轮数。跟踪副本观测到 8 轮，四行对照为 2 轮。
    r1 = *dot_result;

    printf("GPU Final, residual = %e, kernel execution time = %f ms\n", sqrt(r1), time);

#if ENABLE_CPU_DEBUG_CODE
    cpuConjugateGrad(I, J, val, x_cpu, Ax_cpu, p_cpu, r_cpu, nz, N, tol);
#endif

    float rsum, diff, err = 0.0;

    // CPU 用 CSR 逐行重算 A*x，与原始 rhs 比较，取最大绝对差。复用同一套行、列下标规则。
    for (int i = 0; i < N; i++) {
        rsum = 0.0;

        for (int j = I[i]; j < I[i + 1]; j++) {
            rsum += val[j] * x[J[j]];
        }

        diff = fabs(rsum - rhs[i]);

        if (diff > err) {
            err = diff;
        }
    }

    // 主机确认 GPU 所有工作和验算都结束后，用 cudaFree 释放托管内存，用 cudaEventDestroy 销毁计时事件。
    checkCudaErrors(cudaFree(I));
    checkCudaErrors(cudaFree(J));
    checkCudaErrors(cudaFree(val));
    checkCudaErrors(cudaFree(x));
    checkCudaErrors(cudaFree(rhs));
    checkCudaErrors(cudaFree(r));
    checkCudaErrors(cudaFree(p));
    checkCudaErrors(cudaFree(Ax));
    checkCudaErrors(cudaFree(dot_result));
    checkCudaErrors(cudaEventDestroy(start));
    checkCudaErrors(cudaEventDestroy(stop));

#if ENABLE_CPU_DEBUG_CODE
    free(Ax_cpu);
    free(r_cpu);
    free(p_cpu);
    free(x_cpu);
#endif

    // %f 默认六位小数，实测约 3.58e-7 的最大绝对差会显示成 0.000000。下方 PASSED 检查的是残差二范数。
    printf("Test Summary:  Error amount = %f \n", err);
    fprintf(stdout, "&&&& conjugateGradientMultiBlockCG %s\n", (sqrt(r1) < tol) ? "PASSED" : "FAILED");
    exit((sqrt(r1) < tol) ? EXIT_SUCCESS : EXIT_FAILURE);
}

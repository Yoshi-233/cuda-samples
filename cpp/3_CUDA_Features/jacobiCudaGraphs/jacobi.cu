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
#include <helper_cuda.h>
#include <vector>

#include "jacobi.h"

namespace cg = cooperative_groups;

// 阅读路线可以从文件末尾的 JacobiMethodGpu 入手，认清每一轮谁读、谁写，再看下面的 JacobiMethod。
// 接着比较模式 0 修改一个节点和模式 1 重新捕获整图。两个模式都只把一轮中的三项操作交给图。
// 打开同目录的 jacobiCudaGraphs.html，可以逐轮查看参数方向和结果，还能模拟第 2 轮漏更新。
// 8 Rows of square-matrix A processed by each CTA.
// This can be max 32 and only power of 2 (i.e., 2/4/8/16/32).
// CTA 就是线程块。8 是每块负责的行数。计算一行时 256 个线程全部参与，最后才由前 8 个线程各写一个结果。
#define ROWS_PER_CTA 8

// 计算能力 6.0 及以上可直接对 double 使用原生 atomicAdd，T400 走这条路径。
// 下面的旧架构兼容代码按位读取旧 double，用 atomicCAS 尝试替换。期间若有别的线程改过值，就重算再试。
// 用整数位模式判断是否成功，可以避免浮点 NaN 与自身比较不相等造成的死循环。
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
#else
__device__ double atomicAdd(double *address, double val)
{
    unsigned long long int *address_as_ull = (unsigned long long int *)address;
    unsigned long long int  old            = *address_as_ull, assumed;

    do {
        assumed = old;
        old     = atomicCAS(address_as_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));

        // Note: uses integer comparison to avoid hang in case of NaN (since NaN !=
        // NaN)
    } while (assumed != old);

    return __longlong_as_double(old);
}
#endif

// 一次启动只算一轮。核函数内部始终从 x 读取上一轮结果，把这一轮的新值写进 x_new。
// 这两个形参实际指向哪一份设备数组由调用方决定。第 4 项是输入地址，第 5 项是输出地址。
// sum 指向设备端的一个 double，所有块把本轮改动量加到这里。conv_threshold 留给主机端判断。
static __global__ void
JacobiMethod(const float *A, const double *b, const float conv_threshold, double *x, double *x_new, double *sum)
{
    // Handle to thread block group
    cg::thread_block  cta = cg::this_thread_block();
    // 每个块有独立的共享内存。x_shared 的 512 个 double 占 4096 字节，本块的 8 行反复使用这份旧解。
    // b_shared 的 9 个 double 占 72 字节，暂存 8 行的右端值，随后逐步减掉各行点积。两者大小编译期已知。
    __shared__ double x_shared[N_ROWS]; // N_ROWS == n
    __shared__ double b_shared[ROWS_PER_CTA + 1];

    // 用 Block 1 的线程 3 跟踪一次（下标从 0 开始）。块内 256 个线程按步长 256 合作搬完 512 项。
    // 线程 3 负责 x[3] 和 x[259]，线程 11 负责 x[11] 和 x[267]。每个块都需要整条向量。
    for (int i = threadIdx.x; i < N_ROWS; i += blockDim.x) {
        x_shared[i] = x[i];
    }

    // 前 8 个线程各搬一行的 b。Block 1 覆盖行 8～15，线程 3 得到 i = 3 + 1 × 8 = 11。
    // 本块的共享槽依次是 8、0、1、2、3、4、5、6。线程 3 把 b[11] = 1024 写进 b_shared[2]。
    // 循环体结束时 k 加 8，下一次检查已不满足 k < 8，因此每个参与线程最多搬一次。
    if (threadIdx.x < ROWS_PER_CTA) {
        int k = threadIdx.x;
        for (int i = k + (blockIdx.x * ROWS_PER_CTA); (k < ROWS_PER_CTA) && (i < N_ROWS);
             k += ROWS_PER_CTA, i += ROWS_PER_CTA) {
            b_shared[i % (ROWS_PER_CTA + 1)] = b[i];
        }
    }

    // 第一次同步等整块写完 x_shared 和 b_shared。其他线程随后要参与每行的计算及对同一槽的原子扣减。
    cg::sync(cta);

    // 256 个线程划成 8 个 32 线程小组。每个 warp 内部独立归约，再由各自的 lane 0 合并到共享槽。
    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

    // 这里的局部 k 表示本块第几行，与主机的迭代轮次无关。Block 1 的每个线程依次参与第 8～15 行。
    // 每行 512 项拆成 256 份，每个线程负责两列。每次换行都会将局部部分和重新清零。
    for (int k = 0, i = blockIdx.x * ROWS_PER_CTA; (k < ROWS_PER_CTA) && (i < N_ROWS); k++, i++) {
        double rowThreadSum = 0.0;
        // 算第 11 行时，行首偏移为 11 × 512 = 5632。线程 3 的两项是
        // A[5635] × x_shared[3] + A[5891] × x_shared[259]，两个系数均为 1。
        // 对角项 A[5643] × x_shared[11] 由线程 11 计算，系数为 513。
        for (int j = threadIdx.x; j < N_ROWS; j += blockDim.x) {
            rowThreadSum += (A[i * N_ROWS + j] * x_shared[j]);
        }

        // 依次从后方相距 16、8、4、2、1 个 lane 的线程取值相加。最终只使用每个 warp 的 lane 0。
        // 一个 warp 得到 32 × 2 = 64 项的和，8 个 warp 刚好覆盖一行的 512 项。
        for (int offset = tile32.size() / 2; offset > 0; offset /= 2) {
            rowThreadSum += tile32.shfl_down(rowThreadSum, offset);
        }

        // 块内线程 0、32、…、224 都会更新第 11 行对应的槽 2。atomicAdd 加负数，把各自的部分和扣掉。
        // 8 次更新的先后可以不同，原子操作保证不会互相覆盖。连续 8 行使用不同槽，无需在每行末尾加块屏障。
        if (tile32.thread_rank() == 0) {
            atomicAdd(&b_shared[i % (ROWS_PER_CTA + 1)], -rowThreadSum);
        }
    }

    // 第二次同步保护下面的读取。单次 atomicAdd 只能保证本次修改完整，不能保证最后一个 warp 也已扣完。
    // 等全块到达后，槽 2 才保存完整的 b[11] 减去第 11 行点积。
    cg::sync(cta);

    // 下面只有前 8 个线程负责最后的写回和归约。注意把分组和使用小组分开理解。
    // tiled_partition<8>(cta) 是以全块为父组的集体操作，按接口约定 256 个线程都要参与分组。
    // 原例把分组放进了 if。实际开发可把分组移到 if 前，再让第一个完整的小组做下面的运算。
    // 本例保留原写法，独立修复见 NVIDIA/cuda-samples PR #501。
    if (threadIdx.x < ROWS_PER_CTA) {
        cg::thread_block_tile<ROWS_PER_CTA> tile8    = cg::tiled_partition<ROWS_PER_CTA>(cta);
        double                              temp_sum = 0.0;

        int k = threadIdx.x;

        for (int i = k + (blockIdx.x * ROWS_PER_CTA); (k < ROWS_PER_CTA) && (i < N_ROWS);
             k += ROWS_PER_CTA, i += ROWS_PER_CTA) {
            // 此时线程 3 负责行 11，取出共享槽 2 的差额，除以 A[5643] = 513 得到修正量。
            // 第 1 轮 512 项输入均为 0，dx = 1024 / 513 ≈ 1.996101365。
            // 第 2 轮输入约为 1.996101365，dx ≈ −1.988319293，更新后约为 0.007782072。
            double dx = b_shared[i % (ROWS_PER_CTA + 1)];
            dx /= A[i * N_ROWS + i];

            // 线程 3 之前搬的是列 3 和 259，这里使用的是线程 11 搬入的 x_shared[11]。
            // 本行始终写核函数的 x_new[11]，对应第 1 轮的 d_x_new[11] 或第 2 轮的 d_x[11]。
            x_new[i] = (x_shared[i] + dx);
            temp_sum += fabs(dx);
        }

        // 只汇总改动的大小，避免正负抵消。按 4、2、1 三步把 8 行的 |dx| 加到组内第 0 个线程。
        // 每块对全局 sum 只做一次原子加。没有有效行的尾部块跳过写回，贡献 0。
        for (int offset = tile8.size() / 2; offset > 0; offset /= 2) {
            temp_sum += tile8.shfl_down(temp_sum, offset);
        }

        if (tile8.thread_rank() == 0) {
            atomicAdd(sum, temp_sum);
        }
    }
}

// 达到停止条件后额外启动一次 finalError。迭代时检查 Σ|dx|，这里改为检查最新解的 Σ|x[i] − 1|。
// 调用方已再次清零累加器。精确答案全为 1 是这个测试输入的性质，普通线性系统未必已知答案。
// Thread block size for finalError kernel should be multiple of 32
static __global__ void finalError(double *x, double *g_sum)
{
    // Handle to thread block group
    cg::thread_block         cta = cg::this_thread_block();
    // 由启动参数提供动态共享内存。每块 256 个线程有 8 个 warp，调用方预留 (8 + 1) × 8 = 72 字节。
    // 下文只用下标 0～7，每个 warp 的 lane 0 写入一个部分和。
    extern __shared__ double warpSum[];
    double                   sum = 0.0;

    // 此时网格改为 512 / 256 + 1 = 3 个块，循环步长为 768。
    // 块 0 检查分量 0～255，块 1 检查 256～511。块 2 的起始下标已经越界，贡献为零。
    int globalThreadId = blockIdx.x * blockDim.x + threadIdx.x;

    for (int i = globalThreadId; i < N_ROWS; i += blockDim.x * gridDim.x) {
        double d = x[i] - 1.0;
        sum += fabs(d);
    }

    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

    for (int offset = tile32.size() / 2; offset > 0; offset /= 2) {
        sum += tile32.shfl_down(sum, offset);
    }

    if (tile32.thread_rank() == 0) {
        warpSum[threadIdx.x / warpSize] = sum;
    }

    // 让所有 warp 先写好各自的部分和，再由 warp 0 读取。前 8 个 lane 各取一个和，其余 24 个保持零。
    cg::sync(cta);

    double blockSum = 0.0;
    if (threadIdx.x < (blockDim.x / warpSize)) {
        blockSum = warpSum[threadIdx.x];
    }

    // 第一次归约在各 warp 内进行，第二次只要 warp 0 参加。每块最后由线程 0 累加到设备端 g_sum。
    if (threadIdx.x < 32) {
        for (int offset = tile32.size() / 2; offset > 0; offset /= 2) {
            blockSum += tile32.shfl_down(blockSum, offset);
        }
        if (tile32.thread_rank() == 0) {
            atomicAdd(g_sum, blockSum);
        }
    }
}

// 模式 0，手动创建图，保留核函数节点句柄。每轮只有解向量的输入、输出指针需要互换。
// 适用于变化位置明确的流程。例如多级图像处理管线中，只有一个核函数需要切换本帧输入地址。
// 图内只有 memsetNode → jacobiKernelNode → memcpyNode。循环、选参数和判断收敛都由 CPU 负责。
double JacobiMethodGpuCudaGraphExecKernelSetParams(const float  *A,
                                                   const double *b,
                                                   const float   conv_threshold,
                                                   const int     max_iter,
                                                   double       *x,
                                                   double       *x_new,
                                                   cudaStream_t  stream)
{
    // CTA size
    dim3 nthreads(256, 1, 1);
    // grid size
    dim3            nblocks((N_ROWS / ROWS_PER_CTA) + 2, 1, 1);
    // graph 保存节点和边。graphExec 是从这份定义创建的可执行实例，稍后交给 cudaGraphLaunch。
    cudaGraph_t     graph;
    cudaGraphExec_t graphExec = NULL;

    // sum 是主机上的局部变量，d_sum 指向设备上单独分配的 8 字节。图的首尾两项负责清零和读回。
    // 每轮读回完成后 CPU 才检查 sum，主机变量在整个迭代期间都有效。
    double  sum   = 0.0;
    double *d_sum = NULL;
    checkCudaErrors(cudaMalloc(&d_sum, sizeof(double)));

    std::vector<cudaGraphNode_t> nodeDependencies;
    cudaGraphNode_t              memcpyNode, jacobiKernelNode, memsetNode;
    cudaMemcpy3DParms            memcpyParams = {0};
    cudaMemsetParams             memsetParams = {0};

    // 前一轮的总量必须清掉，否则本轮的原子加会累积到旧值上。
    // 清零节点按元素指定宽高。elementSize 可选 1、2、4 字节，这里用 4 × 2 × 1 覆盖一个 double。
    // 写入的位全为零，d_sum 的类型仍是 double *。这一步只写内存，不做浮点转换。
    memsetParams.dst   = (void *)d_sum;
    memsetParams.value = 0;
    memsetParams.pitch = 0;
    // elementSize can be max 4 bytes, so we take sizeof(float) and width=2
    memsetParams.elementSize = sizeof(float);
    memsetParams.width       = 2;
    memsetParams.height      = 1;

    // 第一个节点没有前驱。把它的句柄放入临时列表，下一步添加的计算节点必须等清零结束。
    checkCudaErrors(cudaGraphCreate(&graph, 0));
    checkCudaErrors(cudaGraphAddMemsetNode(&memsetNode, graph, NULL, 0, &memsetParams));
    nodeDependencies.push_back(memsetNode);

    // 两套参数共用一个计算节点。func 选择核函数，gridDim、blockDim 对应 66 个块和每块 256 个线程。
    // JacobiMethod 中的两个共享数组大小固定，所以这里额外请求的动态共享内存为 0 字节。
    cudaKernelNodeParams NodeParams0, NodeParams1;
    NodeParams0.func           = (void *)JacobiMethod;
    NodeParams0.gridDim        = nblocks;
    NodeParams0.blockDim       = nthreads;
    NodeParams0.sharedMemBytes = 0;
    // kernelArgs0 是主机端的参数地址表。每项给出存放实参值的位置，顺序和 JacobiMethod 的形参一致。
    // &conv_threshold 指向保存 0.01f 的位置，&x 指向保存设备指针的主机变量。
    // 假设 &x 为 0x1000，x 保存 0x80000000，CUDA 从前者取到后者，核函数形参仍是 double *。
    // 本组的第 4、5 项依次取 x 和 x_new，即读 d_x、写 d_x_new。
    void *kernelArgs0[6]       = {
        (void *)&A, (void *)&b, (void *)&conv_threshold, (void *)&x, (void *)&x_new, (void *)&d_sum};
    NodeParams0.kernelParams = kernelArgs0;
    NodeParams0.extra        = NULL;

    // 返回的 jacobiKernelNode 以后用来定位实例中需要修改的计算节点。建图时先用第 0 套参数。
    checkCudaErrors(cudaGraphAddKernelNode(
        &jacobiKernelNode, graph, nodeDependencies.data(), nodeDependencies.size(), &NodeParams0));

    // 清空的只是 CPU 临时列表，已经建立的清零 → 计算这条边仍在。
    // 下一个节点只需直接等待计算，清零的依赖可沿着前一条边传递。
    nodeDependencies.clear();
    nodeDependencies.push_back(jacobiKernelNode);

    // 虽然接口使用三维拷贝描述，本例的源和目的都是线性内存，起点偏移均为零。
    // 源是设备端 d_sum，目的为主机端 &sum。两端均用指针时，extent 的宽度是字节数，这里只拷回 8 字节。
    memcpyParams.srcArray = NULL;
    memcpyParams.srcPos   = make_cudaPos(0, 0, 0);
    memcpyParams.srcPtr   = make_cudaPitchedPtr(d_sum, sizeof(double), 1, 1);
    memcpyParams.dstArray = NULL;
    memcpyParams.dstPos   = make_cudaPos(0, 0, 0);
    memcpyParams.dstPtr   = make_cudaPitchedPtr(&sum, sizeof(double), 1, 1);
    memcpyParams.extent   = make_cudaExtent(sizeof(double), 1, 1);
    memcpyParams.kind     = cudaMemcpyDeviceToHost;

    checkCudaErrors(
        cudaGraphAddMemcpyNode(&memcpyNode, graph, nodeDependencies.data(), nodeDependencies.size(), &memcpyParams));

    // 至此已有 3 个节点、2 条边。在循环外实例化一次。创建实例不会立即执行一轮迭代。
    checkCudaErrors(cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0));

    // 第二套参数不会再添加节点。对照 kernelArgs0，只有第 4、5 项交换了位置。
    NodeParams1.func           = (void *)JacobiMethod;
    NodeParams1.gridDim        = nblocks;
    NodeParams1.blockDim       = nthreads;
    NodeParams1.sharedMemBytes = 0;
    // 第 2 轮 k = 1。核函数内的 x 从 d_x_new 读第 1 轮的解，形参 x_new 则指向 d_x。
    // 这里没有复制两份 4 KiB 的数组，只调换了两个设备地址的传参顺序。
    void *kernelArgs1[6]       = {
        (void *)&A, (void *)&b, (void *)&conv_threshold, (void *)&x_new, (void *)&x, (void *)&d_sum};
    NodeParams1.kernelParams = kernelArgs1;
    NodeParams1.extra        = NULL;

    int k = 0;
    for (k = 0; k < max_iter; k++) {
        // 依次指定可执行实例、原图中的节点句柄和完整的新参数。成功时只影响这个实例之后的启动。
        // 原图仍记录第 0 套参数，已经提交的任务也不变。即使 k = 0 已采用第 0 套，示例也显式设置一次。
        // T400 上本例共运行 2954 轮，建图和实例化各 1 次，设置参数和启动图各 2954 次。
        checkCudaErrors(cudaGraphExecKernelNodeSetParams(
            graphExec, jacobiKernelNode, ((k & 1) == 0) ? &NodeParams0 : &NodeParams1));
        // 一次启动提交本轮清零、计算和读回。CPU 要等本流的读回结束，才能决定是否继续。
        // 若第 2 轮漏掉上面的设置，仍从全零的 d_x 读取，d_x_new[11] 又被写成 1.996101365。
        checkCudaErrors(cudaGraphLaunch(graphExec, stream));
        checkCudaErrors(cudaStreamSynchronize(stream));

        // 达到阈值后单独提交校验。第 2954 轮的 k = 2953，刚刚写完的是 x，所以进入下面的 else。
        // 此时重新使用同一个 d_sum 和 sum，最终打印的数值是解的总误差。
        if (sum <= conv_threshold) {
            checkCudaErrors(cudaMemsetAsync(d_sum, 0, sizeof(double), stream));
            nblocks.x            = (N_ROWS / nthreads.x) + 1;
            size_t sharedMemSize = ((nthreads.x / 32) + 1) * sizeof(double);
            if ((k & 1) == 0) {
                finalError<<<nblocks, nthreads, sharedMemSize, stream>>>(x_new, d_sum);
            }
            else {
                finalError<<<nblocks, nthreads, sharedMemSize, stream>>>(x, d_sum);
            }

            checkCudaErrors(cudaMemcpyAsync(&sum, d_sum, sizeof(double), cudaMemcpyDeviceToHost, stream));
            checkCudaErrors(cudaStreamSynchronize(stream));
            printf("GPU iterations : %d\n", k + 1);
            printf("GPU error : %.3e\n", sum);
            break;
        }
    }

    // d_sum 由当前函数申请并释放。原例成功路径未显式销毁图对象。
    // 复用此写法时要保留原图供节点句柄定位，最后一次更新完成且不再使用后，对实例和图分别调用
    // cudaGraphExecDestroy 和 cudaGraphDestroy。释放 d_sum 本身不会销毁这两个对象。
    checkCudaErrors(cudaFree(d_sum));
    return sum;
}

// 模式 1，每轮重新捕获图定义，尝试把新参数更新到已有实例。
// 当某个库调用内部启动了许多核函数，逐个维护节点句柄不方便时，可以录下这段调用再尝试整图更新。
// 本例仍然只捕获清零、JacobiMethod 和 8 字节读回，便于和模式 0 对照。
double JacobiMethodGpuCudaGraphExecUpdate(const float  *A,
                                          const double *b,
                                          const float   conv_threshold,
                                          const int     max_iter,
                                          double       *x,
                                          double       *x_new,
                                          cudaStream_t  stream)
{
    // CTA size
    dim3 nthreads(256, 1, 1);
    // grid size
    dim3            nblocks((N_ROWS / ROWS_PER_CTA) + 2, 1, 1);
    // graph 每轮接收一次新定义。graphExec 初始为空，只要后续更新成功就一直复用同一个实例。
    cudaGraph_t     graph;
    cudaGraphExec_t graphExec = NULL;

    double  sum = 0.0;
    double *d_sum;
    checkCudaErrors(cudaMalloc(&d_sum, sizeof(double)));

    int k = 0;
    for (k = 0; k < max_iter; k++) {
        // BeginCapture 在循环内。这条流接下来的三项操作被记录成图，真正执行要等后面的 Launch。
        // Global 限制捕获期间可能干扰捕获的 API 调用，不会把所有流上的工作自动收进本图。
        checkCudaErrors(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        checkCudaErrors(cudaMemsetAsync(d_sum, 0, sizeof(double), stream));
        // CPU 在录制时根据 k 选择一条启动语句，所以每次捕获的图都只有一个计算节点。
        // 这里的 if 在主机侧求值，图中没有条件节点，也没有把 2954 轮全部放进同一张图。
        if ((k & 1) == 0) {
            JacobiMethod<<<nblocks, nthreads, 0, stream>>>(A, b, conv_threshold, x, x_new, d_sum);
        }
        else {
            JacobiMethod<<<nblocks, nthreads, 0, stream>>>(A, b, conv_threshold, x_new, x, d_sum);
        }
        checkCudaErrors(cudaMemcpyAsync(&sum, d_sum, sizeof(double), cudaMemcpyDeviceToHost, stream));
        // 结束捕获后 graph 已记录本轮输入和输出。此时 graphExec 仍是上一轮的实例，第一轮则为 NULL。
        checkCudaErrors(cudaStreamEndCapture(stream, &graph));

        // 第 1 轮 k = 0 需要先实例化。第 2 轮 k = 1 起，改用新定义更新原实例，不必每轮重新实例化。
        if (graphExec == NULL) {
            checkCudaErrors(cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0));
        }
        else {
            // 整图更新要求拓扑一致，节点和依赖能按顺序配对，还要满足各类节点的更新限制。
            // 这里使用四参数 C++ 接口。前两个参数是旧实例和新图，NULL 表示不取出错节点。
            // updateResult_out 给出更新的具体结果，函数本身还会返回 cudaError_t，两者要分开看。
            cudaGraphExecUpdateResult updateResult_out;
            checkCudaErrors(cudaGraphExecUpdate(graphExec, graph, NULL, &updateResult_out));
            // 下面的设计意图是更新不兼容时销毁旧实例并重建。注意前面 checkCudaErrors 的退出行为。
            // CUDA 13.2 临时实验在第 2 轮多加一个空节点，更新结果为 cudaGraphExecUpdateErrorTopologyChanged（2），
            // 返回码为 cudaErrorGraphExecUpdateFailure（910）。宏在上面就退出了，这次没能执行下面的回退。
            // 业务代码需要先识别可回退的失败，再单独处理其他错误。本例正常交换指针时更新成功。
            if (updateResult_out != cudaGraphExecUpdateSuccess) {
                if (graphExec != NULL) {
                    checkCudaErrors(cudaGraphExecDestroy(graphExec));
                }
                printf("k = %d graph update failed with error - %d\n", k, updateResult_out);
                checkCudaErrors(cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0));
            }
        }
        // 新图录对了也要让实例接收更新。临时跳过第 2 轮的 Update，graph 已记录 d_x_new → d_x，
        // 实际启动的实例仍执行 d_x → d_x_new。读回发现 d_x[11] 为 0，正常更新时约为 0.007782072。
        // 默认输入实测捕获 2954 次，实例化 1 次，成功更新 2953 次，启动图 2954 次。
        // 工程中每轮的新图定义在完成实例化或更新、不再需要它后即可销毁，避免下次捕获时丢失旧句柄。
        checkCudaErrors(cudaGraphLaunch(graphExec, stream));
        checkCudaErrors(cudaStreamSynchronize(stream));

        // 同步确保 sum 已经从设备读回。退出条件和最后的误差计算留在图外，逻辑和普通版相同。
        if (sum <= conv_threshold) {
            checkCudaErrors(cudaMemsetAsync(d_sum, 0, sizeof(double), stream));
            nblocks.x            = (N_ROWS / nthreads.x) + 1;
            size_t sharedMemSize = ((nthreads.x / 32) + 1) * sizeof(double);
            if ((k & 1) == 0) {
                finalError<<<nblocks, nthreads, sharedMemSize, stream>>>(x_new, d_sum);
            }
            else {
                finalError<<<nblocks, nthreads, sharedMemSize, stream>>>(x, d_sum);
            }

            checkCudaErrors(cudaMemcpyAsync(&sum, d_sum, sizeof(double), cudaMemcpyDeviceToHost, stream));
            checkCudaErrors(cudaStreamSynchronize(stream));
            printf("GPU iterations : %d\n", k + 1);
            printf("GPU error : %.3e\n", sum);
            break;
        }
    }

    // 原例这里只释放了设备端的标量。最后一次启动完成、不再复用实例时，还应显式销毁 graphExec。
    checkCudaErrors(cudaFree(d_sum));
    return sum;
}

// 模式 2，直接提交的对照组。先把每轮三项操作读清楚，再去文件上方找两种图模式的对应节点。
// 形参 x 和 x_new 在这个主机函数中始终分别保存 d_x 和 d_x_new。变化的是启动核函数时的实参顺序。
double JacobiMethodGpu(const float  *A,
                       const double *b,
                       const float   conv_threshold,
                       const int     max_iter,
                       double       *x,
                       double       *x_new,
                       cudaStream_t  stream)
{
    // CTA size
    // 512 / 8 + 2 = 66 个块，每块 256 线程。块 0～63 正好覆盖 512 行。
    // 块 64、65 仍会搬运旧解并参加块内同步，行条件 i < N_ROWS 不成立，不写输出，向 sum 贡献零。
    dim3 nthreads(256, 1, 1);
    // grid size
    dim3 nblocks((N_ROWS / ROWS_PER_CTA) + 2, 1, 1);

    double  sum = 0.0;
    // 四个输入输出数组由 main 管理。这里只额外申请一个 double，让所有块累加本轮的改动量。
    double *d_sum;
    checkCudaErrors(cudaMalloc(&d_sum, sizeof(double)));
    int k = 0;

    for (k = 0; k < max_iter; k++) {
        // 操作 1。每轮清零同一个 8 字节累加器，后面同流的 JacobiMethod 要等这次写入结束。
        checkCudaErrors(cudaMemsetAsync(d_sum, 0, sizeof(double), stream));
        // 操作 2。第 1 轮 k = 0 读 x、写 x_new。第 2 轮 k = 1 读 x_new、写 x。第 3 轮又换回来。
        // 这样所有块都读同一份完整的旧解。只靠块内同步无法防止某块覆盖其他块尚未读过的数据。
        if ((k & 1) == 0) {
            JacobiMethod<<<nblocks, nthreads, 0, stream>>>(A, b, conv_threshold, x, x_new, d_sum);
        }
        else {
            JacobiMethod<<<nblocks, nthreads, 0, stream>>>(A, b, conv_threshold, x_new, x, d_sum);
        }
        // 操作 3。只拷回一个 double，512 项解仍在设备端。CPU 等待这条流，确保三项操作都已完成再读 sum。
        // 下一轮的启动方向和是否继续由主机决定。这一段循环在两种图版本中也仍然存在。
        checkCudaErrors(cudaMemcpyAsync(&sum, d_sum, sizeof(double), cudaMemcpyDeviceToHost, stream));
        checkCudaErrors(cudaStreamSynchronize(stream));

        // T400 上第 2953 轮 Σ|dx| ≈ 0.010034320，仍大于阈值。第 2954 轮约为 0.009995200，才进入校验。
        // 清零后改算 Σ|最新的 x[i] − 1|。核函数换成 finalError，网格改为 3 块，每块动态共享内存 72 字节。
        if (sum <= conv_threshold) {
            checkCudaErrors(cudaMemsetAsync(d_sum, 0, sizeof(double), stream));
            nblocks.x            = (N_ROWS / nthreads.x) + 1;
            size_t sharedMemSize = ((nthreads.x / 32) + 1) * sizeof(double);
            // 找刚刚写完的那个输出。偶数 k 取 x_new，奇数 k 取 x。默认最后一轮为奇数 k = 2953。
            // 此时 d_x[11] 约为 0.999990258，d_x_new[11] 仍是第 2953 轮的 1.000009780。
            if ((k & 1) == 0) {
                finalError<<<nblocks, nthreads, sharedMemSize, stream>>>(x_new, d_sum);
            }
            else {
                finalError<<<nblocks, nthreads, sharedMemSize, stream>>>(x, d_sum);
            }

            // 等本次读回完成后，sum 的含义已经换成总误差，打印约 4.988e-03。主机用它和 CPU 参考结果比较。
            checkCudaErrors(cudaMemcpyAsync(&sum, d_sum, sizeof(double), cudaMemcpyDeviceToHost, stream));
            checkCudaErrors(cudaStreamSynchronize(stream));
            printf("GPU iterations : %d\n", k + 1);
            printf("GPU error : %.3e\n", sum);
            break;
        }
    }

    // 三个版本均在收敛分支中计算最终误差。若改动输入导致跑满 max_iter 都没达标，
    // 返回的 sum 仍是最后一轮的改动总量。复用代码时需要区分是否收敛。
    checkCudaErrors(cudaFree(d_sum));
    return sum;
}

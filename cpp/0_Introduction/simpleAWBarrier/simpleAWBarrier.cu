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
 * simpleAWBarrier 中的 AW 指 Arrive 和 Wait。读这份示例时，沿着一个数追踪它从哪里来、交给谁。
 * 主机从 main 进入 runNormVecByDotProductAWBarrier，配置资源后只启动一次核函数。
 * GPU 从 normVecByDotProductAWBarrier 开始执行，遇到 reduceBlockData 再回到下面这个辅助函数。
 *
 * 本机实测用 NVIDIA T400（SM 7.5）和 CUDA 13.2。以下数值对应这次启动，换设备时块数和块大小可能不同。
 *   输入    A、B 各有 10,000,000 个元素，全部为 2.0。每对元素的乘积都是 4.0。
 *   启动    6 个 block × 每块 1024 个线程 = 6144 个线程，每块分成 32 个 warp。
 *   计算    每个线程累加一部分乘积 → 每个 warp 求和 → 每个 block 求和 → 由 block 0 求总和并开平方。
 *   输出    6 个 block 都用同一个除数 sqrt(40,000,000) 去更新各自负责的 A、B 元素。
 *
 * 可以先跟着 block 0 的 0 号线程看第一遍，再跟着 32 号线程看一次跨 warp 的数据交接。
 * 这里 block、线程和数组下标都从 0 开始。
 */

// Includes, system
#include <stdio.h>

// Includes CUDA
#include <cooperative_groups.h>
#include <cuda/barrier>
#include <cuda_runtime.h>

// Utilities and timing functions
#include <helper_functions.h> // includes cuda.h and cuda_runtime_api.h

// CUDA helper functions
#include <helper_cuda.h> // helper functions for CUDA error check

// cg 是 cooperative_groups 的命名空间别名。下文用它获取整个 grid、当前 block 和 32 线程小组。
namespace cg = cooperative_groups;

/*
 * __CUDA_ARCH__ 由编译器在编译设备代码时定义。以 SM 7.5 为编译目标时值为 750，满足 >= 700。
 * main 还会在运行时检查实际选中的 GPU。编译时选择代码和运行时检查设备是两步。
 *
 * reduceBlockData 把一个 block 的各个 threadSum 合成一个 double。__device__ 函数由已有的 GPU
 * 线程调用，不会创建新线程。这里要求整个 block 一起调用，因为块内屏障要等全块的线程到达。
 *
 * 模板参数 writeSquareRoot 在编译时确定，两个调用点共用同一套求和逻辑。
 *   <false>    每个 block 各算一次，把块内总和写到 partialResults[blockIdx.x]。
 *   <true>     只有 block 0 再算一次，把所有块的总和开平方，写回 partialResults[0]。
 *
 * 四个参数各自从哪里来？
 *   barrier      引用当前 block 共享的屏障对象，由核函数中本块的 0 号线程初始化。
 *   tile32       引用当前线程所属的 32 线程小组。本例每个小组对应一个 warp。
 *   threadSum    引用调用线程私有的累加变量。函数内的 += 会修改这个线程的原变量，其他线程各自独立。
 *   result       指向全局内存中一个 double 的地址，最后只让整个 block 的 0 号线程写入。
 */
#if __CUDA_ARCH__ >= 700
template <bool writeSquareRoot>
__device__ void reduceBlockData(cuda::barrier<cuda::thread_scope_block> &barrier,
                                cg::thread_block_tile<32>               &tile32,
                                double                                  &threadSum,
                                double                                  *result)
{
    /*
     * tmp 使用启动时为每个 block 指定的动态共享内存。所有线程看见本块的同一张表，不同块各有一张。
     * 这里每个 warp 只交一个部分和。1024 / 32 = 32 个 warp，实际用 tmp[0]～tmp[31]。
     * 主机为每块预留了 33 个 double，最后一格在当前代码里没有读写。
     */
    extern __shared__ double tmp[];

    /*
     * 第一层归约，32 个 warp 各自求和。lane 是线程在当前 warp 里的编号，范围为 0～31。
     * tile32.shfl_down(threadSum, offset) 让 lane k 取到同一轮加法前 lane k + offset 持有的值。
     * 取值通过 warp 内的数据交换完成，无需先写入 tmp。随后 += 只修改调用线程自己的 threadSum。
     * 若 k + offset 越过小组末尾，取回的是自己的值。最终只使用 lane 0 汇总出的完整结果。
     *
     * 先把问题缩小到 8 个线程，假设初值依次为 1～8。只列出下一轮还要使用的部分和。
     *   offset = 4    1+5=6    2+6=8    3+7=10    4+8=12
     *   offset = 2    6+10=16  8+12=20
     *   offset = 1    16+20=36
     * 后一轮拿到的是上一轮的部分和。所有 lane 都执行每一轮 shuffle，不能只让 lane 0 调用。
     *
     * 回到第一次调用的 block 0。这个块中每个线程先算出 6512，跟踪 warp 0 的 lane 0。
     *   offset       读取的 lane        该 lane 当前的值        lane 0 相加后
     *     16              16                  6512                  13024
     *      8               8                 13024                  26048
     *      4               4                 26048                  52096
     *      2               2                 52096                 104192
     *      1               1                104192                 208384
     * 5 轮后，lane 0 得到 32 × 6512 = 208384。#pragma unroll 提示编译器展开这个固定轮数的循环。
     */
#pragma unroll
    for (int offset = tile32.size() / 2; offset > 0; offset /= 2) {
        threadSum += tile32.shfl_down(threadSum, offset);
    }
    /*
     * thread_rank() == 0 选出每个 warp 的第一个线程，共 32 个写入者。
     * meta_group_rank() 是这个 warp 在 block 里的编号，正好用作 tmp 的下标。
     *   块内线程号      warp 编号      lane       写入位置
     *       0               0           0          tmp[0]
     *       1               0           1          跳过写入
     *      32               1           0          tmp[1]
     *      64               2           0          tmp[2]
     *     992              31           0          tmp[31]
     * 每个 warp 内的 32 个线程一起算出结果，只有 lane 0 写入。各个 warp 写的下标互不重叠。
     */
    if (tile32.thread_rank() == 0) {
        tmp[tile32.meta_group_rank()] = threadSum;
    }

    /*
     * Arrive 报告“我已完成屏障前的工作”。本块 1024 个线程每人到达一次，预期到达计数从 1024 减到 0。
     * 虽然只有 32 个线程写了 tmp，所有线程都要报告到达，所以这两行必须放在上面的 if 外面。
     * arrive() 无需等其他人到齐就能返回。每个线程得到一个 token，用来标识这次到达所属的屏障阶段。
     */
    auto token = barrier.arrive();

    /*
     * Wait 用 std::move(token) 将本次到达凭证交给 wait，等 token 对应的阶段完成。
     * 若到达数已满足，wait 可以直接通过。最后一次到达使本阶段完成，屏障自动为下一阶段重置计数。
     * 例如 warp 0 的 1 号线程接下来要读 tmp[1]，它必须看见 warp 1 的 32 号线程刚写入的值。
     * 只在 warp 0 内同步无法保证这一点。这里 arrive 与 wait 紧挨着，起到一次块内同步的作用。
     * 分成两步还允许在二者之间做不依赖其他线程结果的工作。
     */
    barrier.wait(std::move(token));

    // The warp 0 will perform last round of reduction
    // 第二层归约。meta_group_rank() == 0 选出第一个 warp 的全部线程，即块内 0～31 号。
    if (tile32.meta_group_rank() == 0) {
        /*
         * meta_group_size() 是本块分成的小组数。每个 lane 只读一格，beta 是该线程私有的部分和。
         *   1024 线程/块    有 32 个 warp，lane 0～31 各读 tmp[0]～tmp[31]，正好一一对应。
         *    256 线程/块    只有 8 个 warp，lane 0～7 读 tmp[0]～tmp[7]，其余 24 个 lane 用 0 补齐。
         * 补 0 既避免读取无效位置，也让所有 32 个 lane 一起参与下面的 shuffle。
         */
        double beta = tile32.thread_rank() < tile32.meta_group_size() ? tmp[tile32.thread_rank()] : 0.0;

        /*
         * 同样的 5 轮加法，这次合并 32 个 warp 的结果。第一次调用时，block 0 的 lane 0 依次得到
         *   208384 → 416768 → 833536 → 1667072 → 3334144 → 6668288
         * 最后一个值等于 32 × 208384，也就是本块全部 1024 个线程贡献的总和。
         */
#pragma unroll
        for (int offset = tile32.size() / 2; offset > 0; offset /= 2) {
            beta += tile32.shfl_down(beta, offset);
        }

        // 外层限定 warp 0，内层再限定 lane 0。整个块只有一个线程写 *result，无需对同一地址做原子累加。
        if (tile32.thread_rank() == 0) {
            // <true> 写 sqrt(40000000)，<false> 写各块自己的 beta。具体写到哪里由调用者传入的地址决定。
            if (writeSquareRoot)
                *result = sqrt(beta);
            else
                *result = beta;
        }
    }
}
#endif

/*
 * GPU 入口。vecA 和 vecB 指向两个显存数组，size 是每个数组的元素个数。
 * partialResults 先保存每个 block 的点积部分和，最后复用第 0 格保存共同的除数。
 * 函数按原地更新的方式执行，所有线程最后把计算结果写回自己负责的 vecA、vecB 元素。
 */
__global__ void normVecByDotProductAWBarrier(float *vecA, float *vecB, double *partialResults, int size)
{
#if __CUDA_ARCH__ >= 700
// 原示例用下一行抑制静态变量动态初始化的诊断。CUDA 13.2 编译本例时会提示未识别该 pragma。
#pragma diag_suppress static_var_with_dynamic_init
    /*
     * ① 同一个线程有三种编号。cta（Cooperative Thread Array）表示当前线程块，grid 表示整次启动的网格。
     *    tiled_partition<32> 把当前块按线性线程编号每 32 人分一组，返回调用线程所在的那一组。
     *
     * 举例，blockIdx.x = 2，threadIdx.x = 100。以下按本例的一维网格计算，编号均从 0 开始。
     *   grid.thread_rank()          2 × 1024 + 100 = 2148    在整个 grid 中的编号
     *   grid.size()                 6 × 1024 = 6144          整个 grid 的线程数
     *   cta.thread_rank()           100                      在本块中的编号
     *   cta.size()                  1024                     每块的线程数
     *   tile32.thread_rank()        100 % 32 = 4             在小组中的编号，即 lane
     *   tile32.size()               32                       小组有多少个线程
     *   tile32.meta_group_rank()    100 / 32 = 3             在本块的第 3 号小组
     *   tile32.meta_group_size()    1024 / 32 = 32           本块有多少个小组
     * 最后两个 size 恰好都为 32。若改成 256 个线程一块，组内仍有 32 人，但小组数变为 8。
     */
    cg::thread_block cta  = cg::this_thread_block();
    cg::grid_group   grid = cg::this_grid();
    ;
    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

    /*
     * ② 每个 block 有自己的一份 barrier。thread_scope_block 指定同步作用域。
     *    这是静态共享内存对象，和 reduceBlockData 里使用动态共享内存的 tmp 分开计算。
     *    每块只让 0 号线程执行一次初始化。第二个参数是预期到达次数，本例每轮要收到 1024 次 arrive。
     */
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;

    if (threadIdx.x == 0) {
        init(&barrier, blockDim.x);
    }

    // 其余线程必须等本块的 0 号线程完成 init 才能使用 barrier。这里的块内同步相当于 __syncthreads()。
    cg::sync(cta);

    /*
     * ③ 网格跨步循环（grid-stride loop）。每个线程有自己的 threadSum，处理间隔为 grid.size() 的元素。
     *    这里 6144 个线程分担 1000 万对元素。第一轮各取一个连续下标，下一轮各自向后走 6144。
     *      全局 0 号     0、6144、12288、18432、…、9996288
     *      全局 1 号     1、6145、12289、18433、…、9996289
     *      全局 32 号    32、6176、12320、18464、…、9996320
     *
     *    10000000 = 6144 × 1627 + 3712。完成 1627 轮后还剩 3712 个元素，编号小的线程各多算一次。
     *      全局 0～3711       各处理 1628 对，threadSum = 1628 × 4 = 6512。
     *      全局 3712～6143    各处理 1627 对，threadSum = 1627 × 4 = 6508。
     *    括号里的乘法先用 float 计算，再把乘积转为 double 累加。此处每一项都是 2 × 2 = 4。
     */
    double threadSum = 0.0;
    for (int i = grid.thread_rank(); i < size; i += grid.size()) {
        threadSum += (double)(vecA[i] * vecB[i]);
    }

    // Each thread block performs reduction of partial dotProducts and writes to
    // global mem.
    /*
     * ④ 第一次调用 <false>。6 个块各自把 1024 个 threadSum 合成一个部分和，暂时不开平方。
     *    &partialResults[blockIdx.x] 把本块负责的那一格地址交给 result。以块 0 为例，
     *    每线程 6512 → 每个 warp 的 lane 0 得到 208384 → 块内 0 号线程写入 6668288。
     *
     *    6 个块的实测结果如下。全局编号 3712 正好是块 3 的块内 640 号，故只有块 3 有两种初值。
     *      块号     块内各线程的贡献                      写入的全局内存
     *        0      1024 × 6512                         partialResults[0] = 6668288
     *        1      1024 × 6512                         partialResults[1] = 6668288
     *        2      1024 × 6512                         partialResults[2] = 6668288
     *        3       640 × 6512 + 384 × 6508            partialResults[3] = 6666752
     *        4      1024 × 6508                         partialResults[4] = 6664192
     *        5      1024 × 6508                         partialResults[5] = 6664192
     */
    reduceBlockData<false>(barrier, tile32, threadSum, &partialResults[blockIdx.x]);

    // 第一次网格同步。块 0 随后要读全部 6 格，必须等其他块写完。块 0 自己的 barrier 等不到其他块。
    cg::sync(grid);

    // One block performs the final summation of partial dot products
    // of all the thread blocks and writes the sqrt of final dot product.
    if (blockIdx.x == 0) {
        /*
         * ⑤ 只有块 0 的 1024 个线程进入。threadSum 刚才已被第一轮归约修改，先清零再读取各块的结果。
         *    此时 gridDim.x = 6 是块数，grid.size() = 6144 是线程总数，循环上界必须用前者。
         *    i 从块内线程号开始，每次加 cta.size() = 1024，所以只有 0～5 号各读一格。
         *      线程 0～5     依次读到 6668288、6668288、6668288、6666752、6664192、6664192。
         *      线程 6～1023  没有进入 for，保留 0，仍要参加下面的块内归约和屏障同步。
         */
        threadSum = 0.0;
        for (int i = cta.thread_rank(); i < gridDim.x; i += cta.size()) {
            threadSum += partialResults[i];
        }
        /*
         * 第二次调用 <true>，复用块 0 的屏障和 tmp。只有 warp 0 的前 6 个 lane 带着非零值。
         *   第一层   lane 0 依次得到 6668288、6668288、13332480、20000768、40000000。
         *            tmp[0] = 40000000，tmp[1]～tmp[31] 都由对应的 warp 写为 0。
         *   第二层   warp 0 汇总 tmp，得到 beta = 40000000。现在才计算 sqrt(beta) = 6324.555320337。
         * 到写回时，原先的 6 个部分和已全部读完并完成归约，可以安全地用最终除数覆盖 partialResults[0]。
         */
        reduceBlockData<true>(barrier, tile32, threadSum, &partialResults[0]);
    }

    /*
     * ⑥ 第二次网格同步。块 1～5 跳过了上面的 if，在此等待块 0 发布最终除数。
     *    同步放在 if 外面，确保 6 个块都参与。如果省去这次同步，其他块可能读到先前的部分和 6668288。
     */
    cg::sync(grid);

    const double finalValue = partialResults[0];

    // Perform normalization of vecA & vecB.
    /*
     * ⑦ 按第一次循环相同的起点和步长写回。全局 0 号线程负责 0、6144、12288 等下标。
     *    本例 A 和 B 完全相同，所以 sqrt(A·B) 同时等于它们的二范数。2 / 6324.555320337 ≈ 0.0003162278。
     *    若换成不同向量，共用 sqrt(A·B) 一般不能让两个向量分别变成单位向量。
     */
    for (int i = grid.thread_rank(); i < size; i += grid.size()) {
        vecA[i] = (float)vecA[i] / finalValue;
        vecB[i] = (float)vecB[i] / finalValue;
    }
#endif
}

int runNormVecByDotProductAWBarrier(int argc, char **argv, int deviceId);

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    printf("%s starting...\n", argv[0]);

    // This will pick the best possible CUDA capable device
    int dev = findCudaDevice(argc, (const char **)argv);

    // 主机先做两项检查。第一项查询计算能力主版本号，本例要求 >= 7。T400 的计算能力为 7.5，major = 7。
    int major = 0;
    checkCudaErrors(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));

    // Arrive-Wait Barrier require a GPU of Volta (SM7X) architecture or higher.
    if (major < 7) {
        printf("simpleAWBarrier requires SM 7.0 or higher.  Exiting...\n");
        exit(EXIT_WAIVED);
    }

    /*
     * 第二项检查设备是否支持协作式启动。核函数里有两处 cg::sync(grid)，需要让不同块在同一核函数中会合。
     * 只在 warp 内做 shuffle 或在 block 内用屏障，本身并不要求这种启动方式。
     * cudaDeviceGetAttribute 的返回值说明查询是否成功，checkCudaErrors 检查它。
     * 查询到的属性通过第一个参数写回。T400 上 supportsCooperativeLaunch = 1。
     * 查询成功也可能得到 0，此时样例用 EXIT_WAIVED 跳过测试。
     */
    int supportsCooperativeLaunch = 0;
    checkCudaErrors(cudaDeviceGetAttribute(&supportsCooperativeLaunch, cudaDevAttrCooperativeLaunch, dev));

    if (!supportsCooperativeLaunch) {
        printf("\nSelected GPU (%d) does not support Cooperative Kernel Launch, "
               "Waiving the run\n",
               dev);
        exit(EXIT_WAIVED);
    }

    int testResult = runNormVecByDotProductAWBarrier(argc, argv, dev);

    printf("%s completed, returned %s\n", argv[0], testResult ? "OK" : "ERROR!");
    exit(testResult ? EXIT_SUCCESS : EXIT_FAILURE);
}

int runNormVecByDotProductAWBarrier(int argc, char **argv, int deviceId)
{
    // vecA、vecB 在主机上，d_vecA、d_vecB 在显存中。d_partialResults 需要等确定块数后才知道分配多大。
    float  *vecA, *d_vecA;
    float  *vecB, *d_vecB;
    double *d_partialResults;
    int     size = 10000000;

    // 每个数组有 1000 万个 float，占 40000000 字节。cudaMallocHost 分配锁页主机内存，供异步传输使用。
    checkCudaErrors(cudaMallocHost(&vecA, sizeof(float) * size));
    checkCudaErrors(cudaMallocHost(&vecB, sizeof(float) * size));

    checkCudaErrors(cudaMalloc(&d_vecA, sizeof(float) * size));
    checkCudaErrors(cudaMalloc(&d_vecB, sizeof(float) * size));

    // 固定输入便于手算。每一项是 2 × 2 = 4，所以 A·B = 10000000 × 4 = 40000000。
    float baseVal = 2.0;
    for (int i = 0; i < size; i++) {
        vecA[i] = vecB[i] = baseVal;
    }

    /*
     * 两次拷入、协作式核函数、一次拷回都排进同一个 stream，按提交顺序执行。
     * cudaStreamNonBlocking 控制此流与传统默认流之间的隐式同步，流内的先后关系仍然保留。
     * CPU 提交两次拷入后可以继续计算启动配置，此时无需先等数据拷完。
     */
    cudaStream_t stream;
    checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    checkCudaErrors(cudaMemcpyAsync(d_vecA, vecA, sizeof(float) * size, cudaMemcpyHostToDevice, stream));
    checkCudaErrors(cudaMemcpyAsync(d_vecB, vecB, sizeof(float) * size, cudaMemcpyHostToDevice, stream));

    // Kernel configuration, where a one-dimensional
    // grid and one-dimensional blocks are configured.
    /*
     * 先问“每个 block 用多少线程合适”。cudaOccupancyMaxPotentialBlockSize 根据核函数的资源需求，
     * 推荐能让每个 SM 同时驻留尽量多 warp 的块大小，并给出达到这一理论占用率所需的最少块数。
     *   &minGridSize    第一次查询得到 6 个块。下面会根据真实的动态共享内存用量重新赋值。
     *   &blockSize      推荐每块 1024 个线程。一维布局为 (1024, 1, 1)，在硬件上分成 32 个 warp。
     *   核函数地址      用来分析这段设备代码占用的资源。查询本身不会启动核函数。
     *   0               先按每块使用 0 字节动态共享内存估算，得到块大小后才能套用下面的公式。
     *   size            对候选块大小设置上限。这里传 10000000，仍然受设备和核函数的线程数限制。
     * 占用率衡量一个 SM 上活跃 warp 数与上限的比例。推荐配置不保证实测耗时最短。
     */
    int minGridSize = 0, blockSize = 0;
    checkCudaErrors(
        cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, (void *)normVecByDotProductAWBarrier, 0, size));

    /*
     * tmp 为每个 warp 存一个 double。第一个 32 是每个 warp 的线程数，1024 / 32 得到本块的 warp 数。
     * (32 + 1) × 8 = 264 字节/块。+1 额外预留一格，当前算法只访问前 32 格，CUDA 没有要求必须加 1。
     * 此行只计算字节数。实际启动时通过 smemSize 指定每个块需要的动态共享内存，不含静态的 barrier。
     */
    int smemSize = ((blockSize / 32) + 1) * sizeof(double);

    /*
     * 再问“按这个块大小和共享内存用量，一个 SM 最多能同时驻留几个块”。
     * SM 是 GPU 上执行线程的硬件单元，一个 block 的线程在同一个 SM 上执行。
     * 单个 SM 能同时容纳多少个块，取决于线程数、寄存器和共享内存等资源。T400 上用此核函数查询得到
     *   每块 1024 个线程    32 个 warp    264 字节动态共享内存    每个 SM 最多驻留 1 个块
     *   每块  256 个线程     8 个 warp     72 字节动态共享内存    每个 SM 最多驻留 4 个块
     * 本次实际启动采用第一行。即使多个块同驻一个 SM，每块的 tmp 也各自独立。
     */
    int numBlocksPerSm = 0;
    checkCudaErrors(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &numBlocksPerSm, normVecByDotProductAWBarrier, blockSize, smemSize));

    // T400 的 SM 总数为 6。这个硬件属性与上面针对具体核函数和启动配置计算出的 numBlocksPerSm 含义不同。
    int multiProcessorCount = 0;
    checkCudaErrors(cudaDeviceGetAttribute(&multiProcessorCount, cudaDevAttrMultiProcessorCount, deviceId));

    /*
     * 协作式启动要让所有块都能参加网格同步，网格不能超过设备同时容纳这些块的上限。
     * 这里把 minGridSize 改为这个上限，6 个 SM × 每个 SM 1 个块 = 6 个块，共 6144 个线程。
     * 1000 万个元素由这些线程跨步处理。协作式启动的块数过多时，可能返回 cudaErrorCooperativeLaunchTooLarge。
     */
    minGridSize = multiProcessorCount * numBlocksPerSm;
    // 单个块内部用 tmp 保存每个 warp 的结果。整个网格用 d_partialResults 保存每个块的结果，共 6 × 8 = 48 字节。
    checkCudaErrors(cudaMalloc(&d_partialResults, minGridSize * sizeof(double)));

    printf("Launching normVecByDotProductAWBarrier kernel with numBlocks = %d "
           "blockSize = %d\n",
           minGridSize,
           blockSize);

    dim3 dimGrid(minGridSize, 1, 1), dimBlock(blockSize, 1, 1);

    /*
     * kernelArgs 按核函数形参顺序列出主机端各个实参变量的地址。运行时从这些位置复制参数值。
     *   数组项             主机端变量的地址         核函数收到的值
     *   kernelArgs[0]       &d_vecA                 vecA 指向设备数组 A
     *   kernelArgs[1]       &d_vecB                 vecB 指向设备数组 B
     *   kernelArgs[2]       &d_partialResults       partialResults 指向设备端的 6 个 double
     *   kernelArgs[3]       &size                   int 值 10000000
     * 例如 d_vecA 本身存着显存地址，&d_vecA 指向主机上保存这个地址的变量。传参只复制指针值，
     * 不会再次拷贝 1000 万个 float。最后一个参数同样要取地址，核函数接收的仍然是 int。
     */
    void *kernelArgs[] = {(void *)&d_vecA, (void *)&d_vecB, (void *)&d_partialResults, (void *)&size};

    /*
     * cudaLaunchCooperativeKernel 的六个参数依次为核函数地址、网格形状、块形状、参数地址数组、
     * 每块动态共享内存字节数和流。本例使用 (6,1,1)、(1024,1,1)、264 字节以及前面拷入数据的流。
     * 核函数要做网格级同步，因此这里采用协作式启动。启动调用成功只说明已提交，CPU 还不能直接读结果。
     */
    checkCudaErrors(cudaLaunchCooperativeKernel(
        (void *)normVecByDotProductAWBarrier, dimGrid, dimBlock, kernelArgs, smemSize, stream));

    /*
     * 核函数同时更新 A、B，示例只把 A 拷回主机。cudaStreamSynchronize 让当前 CPU 线程等待这条流
     * 之前提交的工作完成，包括最后的拷回。它不会要求其他 CPU 线程或无依赖的 GPU 流也停下来。
     * 与 cg::sync(grid) 区分开，后者发生在 GPU 核函数内部，负责不同 block 之间的数据交接。
     */
    checkCudaErrors(cudaMemcpyAsync(vecA, d_vecA, sizeof(float) * size, cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));

    // 预期每个元素约为 2 / sqrt(40000000) = 0.0003162278。这里只检查 A，原判断也只检查偏大的单侧误差。
    float        expectedResult = (baseVal / sqrt(size * baseVal * baseVal));
    unsigned int matches        = 0;
    for (int i = 0; i < size; i++) {
        if ((vecA[i] - expectedResult) > 0.00001) {
            printf("mismatch at i = %d\n", i);
            break;
        }
        else {
            matches++;
        }
    }

    printf("Result = %s\n", matches == size ? "PASSED" : "FAILED");
    // cudaMalloc 的设备内存用 cudaFree 释放，cudaMallocHost 的锁页主机内存用 cudaFreeHost 释放。
    checkCudaErrors(cudaFree(d_vecA));
    checkCudaErrors(cudaFree(d_vecB));
    checkCudaErrors(cudaFree(d_partialResults));

    checkCudaErrors(cudaFreeHost(vecA));
    checkCudaErrors(cudaFreeHost(vecB));
    return matches == size;
}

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
 * 先从 main → runTest 看主机如何设置窗口，再回到 kernCacheSegmentTest 跟踪一次读写。
 * GPU 的多个 SM 共用 L2 缓存。一半线程反复访问小数组 data，另一半访问更大的数组 trash。
 * 两者都能进入 L2。当缓存空间紧张时，怎样让硬件优先保留 data，减少反复从显存读取的次数？
 *
 *   cudaDeviceSetLimit      请求给优先保留的数据预留多少 L2 空间。
 *   cudaStreamSetAttribute  指定这条流后续访问哪一段显存时采用哪种策略。
 *   kernCacheSegmentTest    交错访问两个数组，制造缓存竞争。它没有测量实际的 L2 命中率。
 *
 * 本机 T400 的 L2 为 512 KiB，可预留容量为 0，程序会在 runTest 里提前退出。
 * 下文用 512 KiB 演算数组长度和线程下标，便于手算。实际启动时要以支持该特性的 GPU 参数为准。
 */

// includes, system
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// includes CUDA
#include <cuda_runtime.h>

// includes, project
#include <helper_cuda.h>
#include <helper_functions.h> // helper functions for SDK examples

////////////////////////////////////////////////////////////////////////////////
// declaration, forward
void runTest(int argc, char **argv);

/*
 * CPU 上的辅助函数，只返回一份填好初值的结构体。此时尚未修改任何流，也没分配缓存。
 * base_ptr 和 num_bytes 一起确定地址范围。把长度为 0 的窗口设置到流上可以禁用该窗口。
 * 这里的 Normal、Streaming 是这个函数给出的初值。runTest 随后会覆盖它们，再提交给 CUDA。
 */
cudaAccessPolicyWindow initAccessPolicyWindow(void)
{
    cudaAccessPolicyWindow accessPolicyWindow = {0};
    accessPolicyWindow.base_ptr               = (void *)0;
    accessPolicyWindow.num_bytes              = 0;
    accessPolicyWindow.hitRatio               = 0.f;
    accessPolicyWindow.hitProp                = cudaAccessPropertyNormal;
    accessPolicyWindow.missProp               = cudaAccessPropertyStreaming;
    return accessPolicyWindow;
}

////////////////////////////////////////////////////////////////////////////////
//! Simple test kernel for device functionality
//! @param data  input data in global memory
//! @param dataSize  input data size
//! @param bigData  input bigData in global memory
//! @param bigDataSize  input bigData size
//! @param hitcount how many data access are done within block
////////////////////////////////////////////////////////////////////////////////
static __global__ void kernCacheSegmentTest(int *data, int dataSize, int *trash, int bigDataSize, int hitCount)
{
    // 每个 block 有自己的一份 hit，供本块 32 × 32 = 1024 个线程累加。两个全局数组则由所有块共用。
    __shared__ unsigned int hit;
    /*
     * 本例 grid.y = 1，所以 row = threadIdx.y，col = 32 × blockIdx.x + threadIdx.x。
     * 代入原式，tID = 32 × (threadIdx.y + blockIdx.x) + threadIdx.x。
     *   block (0, 0) 的线程 (2, 0) 得到 0 × 32 + 2 = 2。
     *   block (0, 0) 的线程 (0, 1) 和 block (1, 0) 的线程 (0, 0) 都得到 32。
     * 这里用 tID 决定奇偶分支和伪随机数种子。它可能重复，不能直接拿来给全网格的线程分配唯一输出。
     */
    int                     row    = blockIdx.y * blockDim.y + threadIdx.y;
    int                     col    = blockIdx.x * blockDim.x + threadIdx.x;
    int                     tID    = row * blockDim.y + col;
    // 每个线程各自保存一个 32 位无符号状态。初值只在进入 while 前赋一次，以后沿用上一轮的结果。
    uint32_t                psRand = tID;

    // 所有线程都把本块同一个 hit 原子地写成 0。等全块都完成清零，才允许任何线程开始计数。
    // 否则晚到的线程可能把其他线程刚刚累加的次数又清掉。
    atomicExch(&hit, 0);
    __syncthreads();
    /*
     * 主机传入的 0xAFFFF = 720895，是全块共用的循环次数目标。若平均分配，每个线程约做 704 轮。
     * 判断和加一分成了两步。多个线程都可能在接近上限时进入循环，最终计数可能超过目标。
     * 这里用普通读检查 hit，同时有线程原子更新它。需要严格并发计数时，还要处理读写之间的竞争。
     */
    while (hit < hitCount) {
        /*
         * xorshift32 用移位和按位异或改变访问位置。x ^= y 等价于 x = x ^ y。
         * 每一步都用上一步的新值，超出 32 位的高位丢弃。跟踪 block (0, 0) 中两个线程的第一轮。
         *   线程坐标      初始值      异或左移 13 位      异或右移 17 位      异或左移 5 位
         *    (1, 0)          1              8193                8193              270369
         *    (2, 0)          2             16386               16386              540738
         * 例如 2 << 13 得到 16384，2 ^ 16384 得到 16386。16386 >> 17 为 0，第二步保持不变。
         * 下一轮 (2, 0) 从 540738 开始，三步后得到 134253570。种子为 0 时则始终得到 0。
         */
        psRand ^= psRand << 13;
        psRand ^= psRand >> 17;
        psRand ^= psRand << 5;

        // 再构造一个读下标。以上两例在转为 int 后分别得到 -270368 和 -540736，取反后得到正数。
        // psRand 是无符号数，减法先按无符号规则进行。不能把这几行当作通用的绝对值函数，
        // 例如 int 的最小负数取反会超出 int 的范围。
        int idx = tID - psRand;
        if (idx < 0) {
            idx = -idx;
        }

        /*
         * 假设 dataSize = 32768，bigDataSize = 524288。% 的除数是数组元素个数，下标从 0 开始。
         * 为了看清一次读改写，以下只代入主机填好的初值，暂时假设其他线程还没改过这两个位置。
         *
         * 偶数 tID = 2，访问窗口内的 data，初值 data[j] = j。
         *   540738 % 32768 = 16450，540736 % 32768 = 16448。
         *   读 data[16450] 和 data[16448]，把 16450 + 16448 = 32898 写回 data[16450]。
         *   下一轮 psRand 已改变，读写位置变为 data[3074]，另一个读下标是 3072。
         *
         * 奇数 tID = 1，访问窗口外的 trash，初值 trash[j] = 524287 - j。
         *   270369 和 270368 都小于 524288，取余后下标不变。
         *   读 trash[270369] 和 trash[270368]，把 253918 + 253919 = 507837 写回 trash[270369]。
         *
         * 不同线程可能读写同一地址，下面两个数组的读改写都没有原子保护。上面的数值只说明寻址，
         * 实际并发执行有数据竞争，不能将单线程算出的结果当作整个核函数的预期输出。
         */
        if ((tID % 2) == 0) {
            data[psRand % dataSize] = data[psRand % dataSize] + data[idx % dataSize];
        }
        else {
            trash[psRand % bigDataSize] = trash[psRand % bigDataSize] + trash[idx % bigDataSize];
        }

        // 每个线程走完一个分支只给 hit 加 1。这个操作只保护计数器，既不保护数组，也不统计 L2 命中。
        atomicAdd(&hit, 1);
    }
}
////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv) { runTest(argc, argv); }

////////////////////////////////////////////////////////////////////////////////
//! Run a simple test for CUDA
////////////////////////////////////////////////////////////////////////////////
void runTest(int argc, char **argv)
{
    // 先认清三样东西。streamAttrID 选择属性，streamAttrValue 携带属性值，
    // accessPolicyWindow 是我们单独填写的窗口，填好后再复制给 streamAttrValue。
    bool                   bTestResult = true;
    cudaAccessPolicyWindow accessPolicyWindow;
    cudaDeviceProp         deviceProp;
    cudaStreamAttrValue    streamAttrValue;
    cudaStream_t           stream;
    cudaStreamAttrID       streamAttrID;
    dim3                   threads(32, 32);
    int                   *dataDevicePointer;
    int                   *dataHostPointer;
    int                    dataSize;
    int                   *bigDataDevicePointer;
    int                   *bigDataHostPointer;
    int                    bigDataSize;
    StopWatchInterface    *timer = 0;

    printf("%s Starting...\n\n", argv[0]);

    // use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    int devID = findCudaDevice(argc, (const char **)argv);
    sdkCreateTimer(&timer);
    // 这是主机端计时器。起点在设备查询之前，终点在释放数组之后。
    sdkStartTimer(&timer);
    // Get device properties
    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, devID));
    // maxGridSize[1] 是网格 y 维的上限。作者把这个数用作 blocks.x，第二个参数 1 才是 blocks.y。
    // 假设该上限为 65535，整个网格就有 65535 × 1024 = 67107840 个逻辑线程，分批在各 SM 上执行。
    dim3 blocks(deviceProp.maxGridSize[1], 1);

    // Make sure device the l2 optimization
    // 计算能力 8.0 起支持控制 L2 持久性。先检查当前设备实际报告的可预留上限。
    // T400 的计算能力为 7.5，有普通 L2 缓存，但此字段为 0，所以会打印提示，返回 EXIT_WAIVED (2)。
    if (deviceProp.persistingL2CacheMaxSize == 0) {
        printf("Waiving execution as device %d does not support persisting L2 "
               "Caching\n",
               devID);
        exit(EXIT_WAIVED);
    }

    // Create stream to assiocate with window
    checkCudaErrors(cudaStreamCreate(&stream));

    // Set the amount of l2 cache that will be persisting to maximum the device
    // can support
    /*
     * 第一步，决定留多少空间。deviceProp 里三个容量都以字节为单位，含义不同。
     *   l2CacheSize                 整个 L2 缓存的容量。下面用它计算两个测试数组的大小。
     *   persistingL2CacheMaxSize    最多能给优先保留的数据预留多少 L2 空间。本例直接请求这个上限。
     *   accessPolicyMaxWindowSize   单个访问策略窗口最多能覆盖多大的全局内存地址范围。
     *
     * 如果 L2 共 4 MiB，可预留上限为 3 MiB，这次调用就请求 3 MiB。实际设置可用 cudaDeviceGetLimit 查询。
     * 同时运行的多个流会共享这部分容量。优先保留的数据没用满时，普通访问仍可利用剩余空间。
     * 此时还没有指定要保留哪个数组。这个调用也不会把数据预先搬入 L2。
     */
    checkCudaErrors(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, deviceProp.persistingL2CacheMaxSize));

    // Stream attribute to set
    streamAttrID = cudaStreamAttributeAccessPolicyWindow;

    // Default window
    // 这两次调用各返回一份结构体。第一份稍后会被第二份填好的窗口整体覆盖。
    streamAttrValue.accessPolicyWindow = initAccessPolicyWindow();
    accessPolicyWindow                 = initAccessPolicyWindow();

    // Allocate size of both buffers
    /*
     * 用 512 KiB = 524288 字节的 L2 演算，sizeof(int) = 4。除完得到元素数，分配和拷贝时再换算成字节。
     *   bigDataSize = (524288 × 4) / 4 = 524288 个 int，占 2 MiB，核函数中叫 trash。
     *   dataSize    = (524288 / 4) / 4 =  32768 个 int，占 128 KiB，核函数中叫 data。
     * 两组线程数量相同，小数组只有大数组的 1/16。小数组里的位置有更多机会被重复访问。
     */
    bigDataSize = (deviceProp.l2CacheSize * 4) / sizeof(int);
    dataSize    = (deviceProp.l2CacheSize / 4) / sizeof(int);

    // Allocate data
    // CPU 先在两块锁页主机内存中填写初值，小数组正序，大数组倒序。
    checkCudaErrors(cudaMallocHost(&dataHostPointer, dataSize * sizeof(int)));
    checkCudaErrors(cudaMallocHost(&bigDataHostPointer, bigDataSize * sizeof(int)));

    // 循环按大数组的长度运行。i 达到 dataSize 后，只能继续写大数组。
    // 令 j = bigDataSize - i - 1，反推得 bigDataHostPointer[j] = bigDataSize - 1 - j。
    for (int i = 0; i < bigDataSize; ++i) {
        if (i < dataSize) {
            dataHostPointer[i] = i;
        }

        bigDataHostPointer[bigDataSize - i - 1] = i;
    }

    // GPU 上另有两个数组。把两次拷入排进同一条流，接下来给小数组的设备地址设置策略。
    checkCudaErrors(cudaMalloc((void **)&dataDevicePointer, dataSize * sizeof(int)));
    checkCudaErrors(cudaMalloc((void **)&bigDataDevicePointer, bigDataSize * sizeof(int)));
    checkCudaErrors(
        cudaMemcpyAsync(dataDevicePointer, dataHostPointer, dataSize * sizeof(int), cudaMemcpyHostToDevice, stream));
    checkCudaErrors(cudaMemcpyAsync(
        bigDataDevicePointer, bigDataHostPointer, bigDataSize * sizeof(int), cudaMemcpyHostToDevice, stream));

    // Make a window for the buffer of interest
    /*
     * 第二步，选中哪段地址。窗口从 dataDevicePointer 开始，覆盖整个小数组，终点不包含在内。
     * 假设首地址为 0x80000000，长度为 32768 × 4 = 131072 字节，窗口就是 [0x80000000, 0x80020000)。
     * 线程 tID = 2 第一轮读的 data[16450] 位于首地址后 16450 × 4 字节，即 0x80010108，落在窗口内。
     * trash 是另外分配的数组，落在这个窗口之外。换成更大的数组时，应先核对 accessPolicyMaxWindowSize。
     */
    accessPolicyWindow.base_ptr        = (void *)dataDevicePointer;
    accessPolicyWindow.num_bytes       = dataSize * sizeof(int);
    /*
     * 第三步，窗口内的地址怎样分配策略？硬件将窗口划分为若干段，再按 hitRatio 分配两种访问属性。
     *   hitRatio   用 hitProp 的比例，取值 0 到 1。1.f 就是浮点数 1.0f。
     *   hitProp    被选中部分的策略。Persisting 表示在 L2 预留区域中优先保留，仍可能被淘汰。
     *   missProp   窗口内剩余部分的策略。Normal 恢复普通优先级，Streaming 让数据更容易被淘汰。
     *              missProp 只能选 Normal 或 Streaming。窗口外的 trash 不归这个字段管。
     *
     * 只改 hitRatio，保持下面的 hitProp 和 missProp 不变，仍用 128 KiB 的窗口举例。
     *   hitRatio       Persisting       Normal
     *     1.00           128 KiB          0 KiB     本例，整个 data 都请求优先保留
     *     0.75         约 96 KiB       约 32 KiB
     *     0.50         约 64 KiB       约 64 KiB     哪些段被选中由硬件决定，未必是数组的前半段
     *     0.00             0 KiB        128 KiB
     *
     * 这里的 hitRatio 和实际 L2 命中率是两个概念。假设第一次读 data[16450] 时 L2 里还没有它，
     * 这次读取仍然适用 Persisting。后续请求到达 L2 时，若能在那里取到数据，才算一次 L2 命中。
     * 即使 hitRatio = 1，也不会预加载或锁住整个数组。
     *
     * 为什么要允许小于 1？假设另一个程序的窗口有 4 MiB，可预留空间只有 2 MiB。
     * 如果 4 MiB 全都请求优先保留，缓存行可能互相挤掉。把比例调到 0.5，可让约 2 MiB 获得优先级。
     * 这只是调优的起点，其他流也可能使用预留区域，最终要比较实际耗时。
     */
    accessPolicyWindow.hitRatio        = 1.f;
    accessPolicyWindow.hitProp         = cudaAccessPropertyPersisting;
    accessPolicyWindow.missProp        = cudaAccessPropertyNormal;
    streamAttrValue.accessPolicyWindow = accessPolicyWindow;

    // Assign window to stream
    // 第四步，把配置提交到 stream。只改上面的局部变量不会改变流的行为。
    // 之后在这条流上启动的核函数访问窗口内的地址时，硬件才按指定的策略处理。
    checkCudaErrors(cudaStreamSetAttribute(stream, streamAttrID, &streamAttrValue));

    // Demote any previous persisting lines
    // 为什么刚设置完就 reset？上面设置的是后续访问规则，这里将当前上下文中已有的持久缓存行恢复为普通优先级。
    // 这不会清零 data，也不会取消刚才的流窗口。要禁用窗口，可把 num_bytes 设为 0 后重新设置流属性。
    checkCudaErrors(cudaCtxResetPersistingL2Cache());

    // 第一次同步让调用它的 CPU 线程等两次拷入完成。同流本身也保证后续核函数排在拷入之后。
    // 启动参数里的 0 表示每块额外的动态共享内存为 0 字节。hit 已经在核函数中静态声明。
    checkCudaErrors(cudaStreamSynchronize(stream));
    kernCacheSegmentTest<<<blocks, threads, 0, stream>>>(
        dataDevicePointer, dataSize, bigDataDevicePointer, bigDataSize, 0xAFFFF);

    // 第二次同步等核函数结束，再检查 CUDA 错误并释放数组。这里没有把计算结果拷回 CPU。
    checkCudaErrors(cudaStreamSynchronize(stream));
    // check if kernel execution generated and error
    getLastCudaError("Kernel execution failed");

    // Free memory
    checkCudaErrors(cudaFreeHost(dataHostPointer));
    checkCudaErrors(cudaFreeHost(bigDataHostPointer));
    checkCudaErrors(cudaFree(dataDevicePointer));
    checkCudaErrors(cudaFree(bigDataDevicePointer));

    /*
     * Processing time 还包含设备查询、分配、CPU 填数、拷贝、同步和释放等开销。
     * bTestResult 从头到尾都为 true。正常退出只能说明示例走完了执行路径，程序没有校验数组，
     * 也没有与关闭窗口的情况对比。要判断是否加速，应固定输入和启动配置，分别计时同一个核函数。
     *
     * 把这个例子用到哪里？
     *   图像查表    16 位灰度图做亮度校正，output[i] = lut[input[i]]。同一张表有 65536 个
     *               unsigned short，共 128 KiB。每张 3840 × 2160 的图要查 8294400 次表。
     *               可以给 lut 设置窗口，像本例的 data 一样优先保留。每帧更换的输入图像留在窗口外。
     *   矩阵乘法    连续算 A1 × B、A2 × B、A3 × B，每次都要读 B。若大小合适，可给 B 设置窗口。
     *               matrixMul 里的共享数组只服务于本块，L2 中的 B 还可能被其他块和后续核函数用到。
     *   模型推理    如果下一层马上读取上一层的输出，保留这部分中间数据有机会减少重复访问显存。
     *               例如 TensorRT 可以通过执行上下文的 setPersistentCacheLimit 设置激活数据的缓存上限。
     */
    sdkStopTimer(&timer);
    printf("Processing time: %f (ms)\n", sdkGetTimerValue(&timer));
    sdkDeleteTimer(&timer);

    exit(bTestResult ? EXIT_SUCCESS : EXIT_FAILURE);
}

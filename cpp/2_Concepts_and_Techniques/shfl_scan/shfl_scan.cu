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

// Shuffle intrinsics CUDA Sample
// This sample demonstrates the use of the shuffle intrinsic
// First, a simple example of a prefix sum using the shuffle to
// perform a scan operation is provided.
// Secondly, a more involved example of computing an integral image
// using the shuffle intrinsic is provided, where the shuffle
// scan operation and shuffle xor operations are used

#include <cuda_runtime.h>
#include <helper_cuda.h>
#include <helper_functions.h>
#include <stdio.h>

#include "shfl_integral_image.cuh"

/*
 * 建议先看 main 的两次测试，再从启动位置跟进核函数。下标均从 0 开始。
 *
 *   shuffle_simple_test          65536 个 1 → 一维包含式前缀和 1、2、…、65536。
 *   shuffle_integral_image_test  1920 × 1080 个字节 → 先求每行前缀和，再沿列累加成积分图。
 *
 * 打开同目录的 shfl_scan.html 可以逐轮查看。先选一维下标 293，再跟踪图像像素 (597, 2)。
 * 两次都能看到线程 37，但一维里它处理一个 int，行扫描里它一次处理 16 个像素。
 */

// Scan using shfl - takes log2(n) steps
// This function demonstrates basic use of the shuffle intrinsic, __shfl_up,
// to perform a scan operation across a block.
// First, it performs a scan (prefix sum in this case) inside a warp
// Then to continue the scan operation across the block,
// each warp's sum is placed into shared memory.  A single warp
// then performs a shuffle scan on that shared memory.  The results
// are then uniformly added to each warp's threads.
// This pyramid type approach is continued by placing each block's
// final sum in global memory and prefix summing that via another kernel call,
// then uniformly adding across the input data via the uniform_add<<<>>> kernel.

__global__ void shfl_scan_test(int *data, int width, int *partial_sums = NULL)
{
    // 两次启动都用 256 个线程一块，每块 8 个 warp。第三个启动配置参数给 sums 留 8 × 4 = 32 字节。
    // 同一块共享这 8 个 int，其他块看不到。跨块的结果由调用方提供的显存数组 partial_sums 保存。
    extern __shared__ int sums[];
    // 例子跟踪块 1 的线程 37。id = 256 + 37 = 293，lane_id = 5，warp_id = 1。
    // 块大小是 32 的整数倍，所以这里用全局 id 或 threadIdx.x 对 32 取余都会得到 5。
    int                   id      = ((blockIdx.x * blockDim.x) + threadIdx.x);
    int                   lane_id = id % warpSize;
    // determine a warp_id within a block
    int warp_id = threadIdx.x / warpSize;

    // Below is the basic structure of using a shfl instruction
    // for a scan.
    // Record "value" as a variable - we accumulate it along the way
    // value 属于当前线程。第一次启动读原始输入 1，第二次启动读上一步算出的块和 256。
    int value = data[id];

    // Now accumulate in log steps up the chain
    // compute sums, with another thread's value who is
    // distance delta away (i).  Note
    // those threads where the thread 'i' away would have
    // been out of bounds of the warp are unaffected.  This
    // creates the scan sum.

    /*
     * 同一个 warp 的 32 个线程都执行 shuffle。mask 的每一位指定参与的 lane，width 在这里是 32。
     * 每轮先交换这一轮加法之前的 value，再由满足条件的线程加上 n。取数不能跨 warp。
     * 当 lane_id < i 时，shfl_up 返回调用者自己的值，if 会阻止它把自己重复加一遍。
     *
     * 假设输入全为 1，以下 T 编号都在同一个块内。T37 属于从 T32 开始的 warp。
     *   偏移 i    T37 从谁取数       加完覆盖的线程       value
     *     1       T36 的 1           T36～T37               2
     *     2       T35 的 2           T34～T37               4
     *     4       T33 的 2           T32～T37               6
     * 为什么第三轮只加 2？T33 的 lane 是 1，偏移 2 时就没再加，仍然只含 T32、T33。
     * 偏移 8、16、32 时 lane 5 都跳过加法。循环写了 <= width，最后一轮没有 lane 能加。
     */
#pragma unroll
    for (int i = 1; i <= width; i *= 2) {
        unsigned int mask = 0xffffffff;
        int          n    = __shfl_up_sync(mask, value, i, width);

        if (lane_id >= i)
            value += n;
    }

    // value now holds the scan value for the individual thread
    // next sum the largest values for each warp

    // write the sum of the warp to smem
    // 每个线程都算出了自己的前缀和，只有 lane 31 的前缀覆盖完整 warp。
    // 块内线程 31、63、…、255 各写一个槽位。这次每格恰好是 32，因为输入是 32 个 1。
    // 若输入为 1～32，第一个 warp 的末线程写出的就是 528。判断条件只决定谁来写。
    if (threadIdx.x % warpSize == warpSize - 1) {
        sums[warp_id] = value;
    }

    // 让 warp 0 的读操作等到本块全部 8 个 warp 写完。
    __syncthreads();

    //
    // scan sum the warp sums
    // the same shfl scan operation, but performed on warp sums
    //
    // 只用 warp 0 的前 8 个 lane，把 8 个 warp 的和当作长度为 8 的新数组。
    // mask = (1 << 8) - 1 = 0xff，width = 8。分支中的参与线程与掩码的低 8 位对应。
    // 经过偏移 1、2、4，sums 变成 [32, 64, 96, 128, 160, 192, 224, 256]。偏移 8 无人累加。
    if (warp_id == 0 && lane_id < (blockDim.x / warpSize)) {
        int warp_sum = sums[lane_id];

        int mask = (1 << (blockDim.x / warpSize)) - 1;
        for (int i = 1; i <= (blockDim.x / warpSize); i *= 2) {
            int n = __shfl_up_sync(mask, warp_sum, i, (blockDim.x / warpSize));

            if (lane_id >= i)
                warp_sum += n;
        }

        sums[lane_id] = warp_sum;
    }

    // 其余 warp 在这里等这 8 个线程写回累计和。上一次同步只保护了对原始 warp 和的读取。
    __syncthreads();

    // perform a uniform add across warps in the block
    // read neighbouring warp's sum and add it to threads value
    int blockSum = 0;

    // 取前一个 warp 的累计值，恰好排除自己。warp 0 前面没有数据，偏移量保留为 0。
    // T37 先算出 warp 内的 6，再加 sums[0] 的 32，得到块内的 38。
    if (warp_id > 0) {
        blockSum = sums[warp_id - 1];
    }

    value += blockSum;

    // Now write out our result
    data[id] = value;

    // last thread has sum, write write out the block's sum
    // 第一次启动时 T255 的值是 32 + 224 = 256。每块仅它写一次全局数组。
    // 第二次启动省略第三个实参，结果已通过上面的 data[id] 原地写回，跳过这里。
    if (partial_sums != NULL && threadIdx.x == blockDim.x - 1) {
        partial_sums[blockIdx.x] = value;
    }
}

// Uniform add: add partial sums array
__global__ void uniform_add(int *data, int *partial_sums, int len)
{
    // 调用时只移动了 data 的起点。此处块 b 对应原块 b+1，恰好要加累计到原块 b 的和。
    // 原下标 293 → 新下标 37 → 新块 0 的 T37。原下标 549 → 新下标 293 → 新块 1 的 T37。
    __shared__ int buf;
    int            id = ((blockIdx.x * blockDim.x) + threadIdx.x);

    // 本例精确启动 255 × 256 个线程，id 只到 65279。传入的 len 仍是原长度 65536。
    // 这个判断不能直接用于任意尾块。若按剩余元素数量传参，合法下标必须严格小于该数量。
    if (id > len)
        return;

    if (threadIdx.x == 0) {
        buf = partial_sums[blockIdx.x];
    }

    // 等 T0 写完本块共享的单个 int，再让全块使用同一个偏移量。
    // 新块 0 的 T37 写回 38 + 256 = 294，新块 1 的 T37 写回 38 + 512 = 550。
    __syncthreads();
    data[id] += buf;
}

static unsigned int iDivUp(unsigned int dividend, unsigned int divisor)
{
    // 正整数除法向上取整。只计算需要多少组，不能替核函数处理最后一组的越界访问。
    return ((dividend % divisor) == 0) ? (dividend / divisor) : (dividend / divisor + 1);
}

// This function verifies the shuffle scan result, for the simple
// prefix sum case.
bool CPUverify(int *h_data, int *h_result, int n_elements)
{
    // cpu verify
    // CPU 从左往右原地累加，h_data 从输入变成参考答案。h_result 保存 GPU 拷回来的结果。
    for (int i = 0; i < n_elements - 1; i++) {
        h_data[i + 1] = h_data[i] + h_data[i + 1];
    }

    // 原例用带符号差的总和判断。若两个位置分别多 1、少 1，它们会抵消，diff 为 0 仍可能有错。
    int diff = 0;

    for (int i = 0; i < n_elements; i++) {
        diff += h_data[i] - h_result[i];
    }

    printf("CPU verify result diff (GPUvsCPU) = %d\n", diff);
    bool bTestResult = false;

    if (diff == 0)
        bTestResult = true;

    StopWatchInterface *hTimer = NULL;
    sdkCreateTimer(&hTimer);
    sdkResetTimer(&hTimer);
    sdkStartTimer(&hTimer);

    // 上面的通过与否已经确定。下面是独立计时，原例没有在每轮恢复输入。
    // 继续对前缀和求前缀和会很快超出 int 范围，带符号整数溢出在 C++ 中属于未定义行为。
    for (int j = 0; j < 100; j++)
        for (int i = 0; i < n_elements - 1; i++) {
            h_data[i + 1] = h_data[i] + h_data[i + 1];
        }

    sdkStopTimer(&hTimer);
    double cput = sdkGetTimerValue(&hTimer);
    printf("CPU sum (naive) took %f ms\n", cput / 100);
    return bTestResult;
}

// this verifies the row scan result for synthetic data of all 1's
unsigned int verifyDataRowSums(unsigned int *h_image, int w, int h)
{
    // 这里检查的是第一遍的行前缀。每行从头数，列 i 含 i+1 个 1，与行号 j 无关。
    // 例如下标 2 × 1920 + 597 应为 598。这里把逐项绝对误差相加。
    unsigned int diff = 0;

    for (int j = 0; j < h; j++) {
        for (int i = 0; i < w; i++) {
            int gold = i + 1;
            diff += abs(static_cast<int>(gold) - static_cast<int>(h_image[j * w + i]));
        }
    }

    return diff;
}

bool shuffle_simple_test(int argc, char **argv)
{
    // h_data 保存主机输入，h_result 接收所有前缀，h_partial_sums 接收每个块末尾的累计值。
    // 三个主机数组均使用锁页内存。GPU 在 d_data 上原地计算，另用 d_partial_sums 传递块和。
    int      *h_data, *h_partial_sums, *h_result;
    int      *d_data, *d_partial_sums;
    const int n_elements  = 65536;
    int       sz          = sizeof(int) * n_elements;
    int       cuda_device = 0;

    printf("Starting shfl_scan\n");

    // use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    cuda_device = findCudaDevice(argc, (const char **)argv);

    cudaDeviceProp deviceProp;
    checkCudaErrors(cudaGetDevice(&cuda_device));

    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, cuda_device));

    printf("> Detected Compute SM %d.%d hardware with %d multi-processors\n",
           deviceProp.major,
           deviceProp.minor,
           deviceProp.multiProcessorCount);

    // __shfl intrinsic needs SM 3.0 or higher
    if (deviceProp.major < 3) {
        printf("> __shfl() intrinsic requires device SM 3.0+\n");
        printf("> Waiving test.\n");
        exit(EXIT_WAIVED);
    }

    checkCudaErrors(cudaMallocHost(reinterpret_cast<void **>(&h_data), sizeof(int) * n_elements));
    checkCudaErrors(cudaMallocHost(reinterpret_cast<void **>(&h_result), sizeof(int) * n_elements));

    // initialize data:
    printf("Computing Simple Sum test\n");
    printf("---------------------------------------------------\n");

    printf("Initialize test data [1, 1, 1...]\n");

    // 容易把输入和输出看反。输入全为 1，包含当前项的前缀和才是 1、2、3、…、65536。
    for (int i = 0; i < n_elements; i++) {
        h_data[i] = 1;
    }

    // 共 65536 / 256 = 256 个块。每块给 8 个 warp 留 32 字节共享内存。
    // 整个网格只需一个 256 项的显存数组存块和，共 1024 字节。
    int blockSize     = 256;
    int gridSize      = n_elements / blockSize;
    int nWarps        = blockSize / 32;
    int shmem_sz      = nWarps * sizeof(int);
    int n_partialSums = n_elements / blockSize;
    int partial_sz    = n_partialSums * sizeof(int);

    printf("Scan summation for %d elements, %d partial sums\n", n_elements, n_elements / blockSize);

    // 第二次启动正好用一个块处理全部 256 个块和。若将来块和多到需要多个块，
    // 还得继续合并这些块之间的偏移量，仅扩大 p_gridSize 无法得到全局前缀和。
    int p_blockSize = min(n_partialSums, blockSize);
    int p_gridSize  = iDivUp(n_partialSums, p_blockSize);
    printf("Partial summing %d elements with %d blocks of size %d\n", n_partialSums, p_gridSize, p_blockSize);

    // initialize a timer
    cudaEvent_t start, stop;
    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));
    float et  = 0;
    float inc = 0;

    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&d_data), sz));
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&d_partial_sums), partial_sz));
    checkCudaErrors(cudaMemset(d_partial_sums, 0, partial_sz));

    checkCudaErrors(cudaMallocHost(reinterpret_cast<void **>(&h_partial_sums), partial_sz));
    checkCudaErrors(cudaMemcpy(d_data, h_data, sz, cudaMemcpyHostToDevice));

    // 三次启动按同一默认流的顺序执行。后一次可以读取前一次写入的显存，不需要每次都让 CPU 等待。
    // 两个事件之间只包含这三次启动。输入拷贝、结果回读与 CPU 校验都在计时区间外。
    checkCudaErrors(cudaEventRecord(start, 0));
    // ① 各块独立扫描。每块的 d_data 均为 1～256，d_partial_sums 为 256、256、…、256。
    shfl_scan_test<<<gridSize, blockSize, shmem_sz>>>(d_data, 32, d_partial_sums);
    // ② 对块和原地扫描。d_partial_sums 变成 256、512、768、…、65536，d_data 保持不变。
    shfl_scan_test<<<p_gridSize, p_blockSize, shmem_sz>>>(d_partial_sums, 32);
    // ③ 原块 0 已是最终答案。跳过它的 256 项，剩下 255 个块分别加上前面所有块的和。
    uniform_add<<<gridSize - 1, blockSize>>>(d_data + blockSize, d_partial_sums, n_elements);
    checkCudaErrors(cudaEventRecord(stop, 0));
    checkCudaErrors(cudaEventSynchronize(stop));
    checkCudaErrors(cudaEventElapsedTime(&inc, start, stop));
    et += inc;

    checkCudaErrors(cudaMemcpy(h_result, d_data, sz, cudaMemcpyDeviceToHost));
    checkCudaErrors(cudaMemcpy(h_partial_sums, d_partial_sums, partial_sz, cudaMemcpyDeviceToHost));

    // Test Sum 取自第二次启动的最后一项。第三次启动的任务是补齐每个位置，只看总和无法检查它。
    // et 以毫秒计。先除以 1000 得到秒，再用输入元素个数除以秒数、除以一百万，得到百万项/秒。
    printf("Test Sum: %d\n", h_partial_sums[n_partialSums - 1]);
    printf("Time (ms): %f\n", et);
    printf("%d elements scanned in %f ms -> %f MegaElements/s\n",
           n_elements,
           et,
           n_elements / (et / 1000.0f) / 1000000.0f);

    bool bTestResult = CPUverify(h_data, h_result, n_elements);

    // cudaMallocHost 对应 cudaFreeHost，cudaMalloc 对应 cudaFree。两次测试各自创建的计时事件
    // 在原例中没有显式销毁。若把测试放进长期运行的循环，结束计时后应配对调用 cudaEventDestroy。
    checkCudaErrors(cudaFreeHost(h_data));
    checkCudaErrors(cudaFreeHost(h_result));
    checkCudaErrors(cudaFreeHost(h_partial_sums));
    checkCudaErrors(cudaFree(d_data));
    checkCudaErrors(cudaFree(d_partial_sums));

    return bTestResult;
}

// This function tests creation of an integral image using
// synthetic data, of size 1920x1080 pixels greyscale.
/*
 * 积分图 I(x, y) 是从左上角 (0, 0) 到 (x, y) 的闭矩形内所有像素之和。
 * 本例原图全为 1。先横向求和得到 x+1，再纵向求和得到 (x+1) × (y+1)。
 * 例如 (597, 2) 的行前缀是 598，最终覆盖 598 列、3 行，得到 1794。
 *
 * 实际用途是反复查询窗口内的和，例如计算方框滤波的均值。只读四个角就能求任意闭矩形的和。
 * [x0, x1] × [y0, y1] 的和 = I(x1,y1) - I(x0-1,y1) - I(x1,y0-1) + I(x0-1,y0-1)。
 * 上方和左侧被减去的部分有重叠，所以把左上角加回来。遇到负下标按 0 处理，不能越界读。
 */
bool shuffle_integral_image_test()
{
    char         *d_data;
    unsigned int *h_image;
    unsigned int *d_integral_image;
    int           w          = 1920;
    int           h          = 1080;
    int           n_elements = w * h;
    // sz 以字节计，表示一整张 32 位输出图的大小。输入每个像素只有一个字节。
    int           sz         = sizeof(unsigned int) * n_elements;

    printf("\nComputing Integral Image Test on size %d x %d synthetic data\n", w, h);
    printf("---------------------------------------------------\n");
    checkCudaErrors(cudaMallocHost(reinterpret_cast<void **>(&h_image), sz));
    // fill test "image" with synthetic 1's data
    // 这里先清零主机回读区。真正的全 1 输入在下面用 cudaMemset 直接生成在显存中。
    memset(h_image, 0, sz);

    // each thread handles 16 values, use 1 block/row
    // 每个线程读一个 16 字节的 uint4，即 16 个灰度像素。1920 / 16 = 120 个线程一行。
    // 1080 个块各管一行。头文件里写死了行跨度和分组方式，不能只改 w、h 就支持任意尺寸。
    int blockSize = iDivUp(w, 16);
    // launch 1 block / row
    int gridSize = h;

    // Create a synthetic image for testing
    // 读代码时区分实际申请量和有效数据量。n_elements = 2073600，sz = 8294400 字节。
    // d_data 有效输入 2073600 字节，原例分配 8294400 字节。按字节填 1 后每个 uint 为 0x01010101。
    // d_integral_image 有效输出 8294400 字节，原例分配 33177600 字节。下面仅清零、回读有效部分。
    // 两者均多分配了空间。指针转换只改变访问单位，不会复制数据，也不会自动改变行跨度。
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&d_data), sz));
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&d_integral_image), n_elements * sizeof(int) * 4));
    checkCudaErrors(cudaMemset(d_data, 1, sz));
    checkCudaErrors(cudaMemset(d_integral_image, 0, sz));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float        et = 0;
    unsigned int err;

    // Execute scan line prefix sum kernel, and time it
    // 输入输出都用 uint4*，但输入的每个向量包含 16 个字节像素，输出的每个向量包含 4 个整数结果。
    // 行起点分别按 120 和 480 个向量递增。两个核函数的定义都在 shfl_integral_image.cuh。
    cudaEventRecord(start);
    shfl_intimage_rows<<<gridSize, blockSize>>>(reinterpret_cast<uint4 *>(d_data),
                                                reinterpret_cast<uint4 *>(d_integral_image));
    cudaEventRecord(stop);
    checkCudaErrors(cudaEventSynchronize(stop));
    checkCudaErrors(cudaEventElapsedTime(&et, start, stop));
    printf("Method: Fast  Time (GPU Timer): %f ms ", et);

    // verify the scan line results
    checkCudaErrors(cudaMemcpy(h_image, d_integral_image, sz, cudaMemcpyDeviceToHost));
    err = verifyDataRowSums(h_image, w, h);
    printf("Diff = %d\n", err);

    // Execute column prefix sum kernel and time it
    // 60 个块各负责固定的 32 列。块内有 8 个 warp，每次读 8 行，向下移动 135 次。
    // 这次以 unsigned int 为单位，在同一块显存里把行前缀变成矩形和。两个阶段分别计时。
    dim3 blockSz(32, 8);
    dim3 testGrid(w / blockSz.x, 1);

    cudaEventRecord(start);
    shfl_vertical_shfl<<<testGrid, blockSz>>>((unsigned int *)d_integral_image, w, h);
    cudaEventRecord(stop);
    checkCudaErrors(cudaEventSynchronize(stop));
    checkCudaErrors(cudaEventElapsedTime(&et, start, stop));
    printf("Method: Vertical Scan  Time (GPU Timer): %f ms ", et);

    // Verify the column results
    checkCudaErrors(cudaMemcpy(h_image, d_integral_image, sz, cudaMemcpyDeviceToHost));
    printf("\n");

    // 下标 2073599 是像素 (1919, 1079)，覆盖整幅图，所以预期是 2073600。
    // 原例最后只根据右下角返回成功或失败。行扫描的 err 只打印，其他像素的列结果未逐个核对。
    int finalSum = h_image[w * h - 1];
    printf("CheckSum: %d, (expect %dx%d=%d)\n", finalSum, w, h, w * h);

    checkCudaErrors(cudaFree(d_data));
    checkCudaErrors(cudaFree(d_integral_image));
    checkCudaErrors(cudaFreeHost(h_image));
    // verify final sum: if the final value in the corner is the same as the size
    // of the buffer (all 1's) then the integral image was generated successfully
    return (finalSum == w * h) ? true : false;
}

int main(int argc, char *argv[])
{
    // Initialization.  The shuffle intrinsic is not available on SM < 3.0
    // so waive the test if the hardware is not present.
    int cuda_device = 0;

    printf("Starting shfl_scan\n");

    // use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    cuda_device = findCudaDevice(argc, (const char **)argv);

    cudaDeviceProp deviceProp;
    checkCudaErrors(cudaGetDevice(&cuda_device));

    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, cuda_device));

    printf("> Detected Compute SM %d.%d hardware with %d multi-processors\n",
           deviceProp.major,
           deviceProp.minor,
           deviceProp.multiProcessorCount);

    // __shfl intrinsic needs SM 3.0 or higher
    if (deviceProp.major < 3) {
        printf("> __shfl() intrinsic requires device SM 3.0+\n");
        printf("> Waiving test.\n");
        exit(EXIT_WAIVED);
    }

    // 两次测试分别分配并释放数据，第二次不依赖第一次的输出。两者都返回 true，程序才成功退出。
    bool bTestResult = true;
    bool simpleTest  = shuffle_simple_test(argc, argv);
    bool intTest     = shuffle_integral_image_test();

    bTestResult = simpleTest & intTest;

    exit((bTestResult) ? EXIT_SUCCESS : EXIT_FAILURE);
}

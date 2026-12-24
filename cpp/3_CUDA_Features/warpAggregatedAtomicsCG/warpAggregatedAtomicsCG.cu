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

#include <stdio.h>
// includes, project
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>
#include <helper_cuda.h>
#include <helper_functions.h>

// 阅读时可以先打开同目录的 warpAggregatedAtomicsCG.html，点选线程，对照下面三条互相独立的路径。
// 第一讲从 main 进入 filter_arr，跟踪 lane 6 如何获得一个紧凑的输出下标。
// 第二讲先看 mapToBuckets 如何收集每类的原下标，再看 calculateMaxInEachBuckets 如何求每类的最大值。
// 两讲都用同一个 warp 的课堂输入。原下标 0～7 存放 0、3、0、2、4、0、1、2，余下 24 项为 0。
// 这里的 lane 表示 warp 内的线程编号，rank 表示当前组内的编号，两者都从 0 开始。
namespace cg = cooperative_groups;

// 原程序实际处理 1000 万个 int，每块 512 个线程。上面的 32 项是单独用来跟踪分组的固定输入。
#define NUM_ELEMS             10000000
#define NUM_THREADS_PER_BLOCK 512

// warp-aggregated atomic increment
// counter 指向设备端的同一个全局计数器。每个非空活跃组由一个成员申请连续区间，其他成员共享起点。
// 返回值是当前线程独占的输出下标。这个函数不分配显存，输出数组已在 main 中一次性申请好。
__device__ int atomicAggInc(int *counter)
{
    // 只有通过 src[i] > 0 的线程才调用本函数。这里取得同一 warp 在此刻一起执行的活跃线程。
    // 在课堂用例中，lane 1、3、4、6、7 形成一组，size 为 5，组内 rank 依次为 0、1、2、3、4。
    // 没有通过的 lane 0 不在组里。实际运行时同一 warp 的通过者也可能分批到达，按本次得到的组计算。
    cg::coalesced_group active = cg::coalesced_threads();

    // leader does the update
    // res 是各线程自己的局部变量。先假定其他组已预留 100 个位置，当前 *counter 为 100。
    int res = 0;
    if (active.thread_rank() == 0) {
        // 只有组长 lane 1 执行这次全局原子加。计数器变为 105，但 atomicAdd 返回更新前的 100。
        // 这次为全组预留了 100～104。下一组最早从 105 开始，当前组各成员此时还没有写 dst。
        res = atomicAdd(counter, active.size());
    }

    // broadcast result
    // 所有成员一起执行广播。第二个参数 0 选择组内 rank 为 0 的成员，在本例中对应原 lane 1。
    // 广播之前各成员的 res 分别为 100、0、0、0、0，广播后都变成 100。重新读全局计数器会看到已推进的值。
    res = active.shfl(res, 0);

    // each thread computes its own value
    // lane 6 排在 lane 1、3、4 后面，返回 100 + 3 = 103。若加原 lane 号得到 106，就越过了本组区间。
    // 当 32 个线程都通过且组成一组时，一次加 32 就可分出 100～131。全零时根本不会进入此函数。
    return res + active.thread_rank();
}

// 过滤后的值紧挨着写入 dst。多个组先后取得位置的顺序不固定，不能保证输出保持原数组的相对顺序。
// 如需稳定过滤，可为每项生成 0/1 保留标记，对标记做排他前缀和，得到每一项前面有几个元素会被保留。
__global__ void filter_arr(int *dst, int *nres, const int *src, int n)
{
    int id = threadIdx.x + blockIdx.x * blockDim.x;

    // 本次步长为 19532 × 512 = 10000384，比输入长。每个有效线程只处理一项，多出来的线程跳过循环。
    for (int i = id; i < n; i += gridDim.x * blockDim.x) {
        // 先判断，再在分支内组队。课堂用例只有 5 个线程通过条件，输出中不会为被过滤的 0 留出空位。
        if (src[i] > 0)
            // 课堂输入中的 lane 6 将 src[6] 的值 1 写到 dst[103]。整个组写到 100～104 的值是 3、2、4、1、2。
            // 若另一组先申请 3 个位置，本组起点就变成 103，lane 6 仍是组内第 3 号，改写 dst[106]。
            dst[atomicAggInc(nres)] = src[i];
    }
}

// warp-aggregated atomic multi bucket increment
// 以下两种按整数标签分组的写法需要计算能力至少 7.0。编译设备代码时由 __CUDA_ARCH__ 选择可用路径。
#if __CUDA_ARCH__ >= 700
// 这次 counter 是含 5 个 int 的数组。不同桶使用不同地址，同一桶在不同 warp 中仍共享同一个计数器。
__device__ int atomicAggIncMulti(const int bucket, int *counter)
{
    cg::coalesced_group active = cg::coalesced_threads();
    // group all threads with same bucket value.
    // binary_partition 只按真假分组。labeled_partition 让同一父组中标签相同的成员获得同一个子组。
    // 每个线程传自己的 bucket 并取回自己所属的组。即便 lane 3 和 7 不相邻，它们的标签都是 2，也会组成一组。
    // 课堂输入中桶 0 收到 lane 0、2、5、8～31 共 27 项。桶 1、3、4 分别只有 lane 6、1、4。
    // lane 6 在过滤时的 rank 为 3，这里独自组成桶 1 的子组，rank 变为 0。原来的线程编号没有变。
    auto labeledGroup = cg::labeled_partition(active, bucket);

    int res = 0;
    // 每个非空标签组都有自己的组长。在上面的一个 warp 中，五个组长分别更新五个位置，共执行五次原子加。
    if (labeledGroup.thread_rank() == 0) {
        // 桶 2 的组长 lane 3 一次申请两个下标。若桶空，计数器从 20000000 变到 20000002，返回 20000000。
        res = atomicAdd(&counter[bucket], labeledGroup.size());
    }

    // broadcast result
    // 只在同一个子组里广播。桶 2 的 lane 7 从 lane 3 取起点，桶 1 的 lane 6 从自己取起点。
    res = labeledGroup.shfl(res, 0);

    // each thread computes its own value
    // 组内 rank 从 0 连续递增。lane 3 和 7 分别得到 20000000、20000001，若已有 3 项则两者各向后移 3。
    return res + labeledGroup.thread_rank();
}
#endif

// Places individual value indices into its corresponding buckets.
// 想象 srcArr[i] 是像素 i 的类别。这个核函数要列出每一类有哪些像素，写的是原始像素下标。
__global__ void
mapToBuckets(const int *srcArr, int *indicesBuckets, int *bucketCounters, const int srcSize, const int numOfBuckets)
{
#if __CUDA_ARCH__ >= 700
    // 只使用全网格的线性编号与步长，没有跨块同步。主机可直接用 <<<...>>> 启动核函数。
    cg::grid_group grid = cg::this_grid();

    // 19531 × 512 = 9999872。还差 128 项，全局编号 0～127 的线程会再循环一次。
    // 例如线程 0 先读 srcArr[0]，再读 srcArr[9999872]。两轮标签可能不同，需要重新分组。
    for (int i = grid.thread_rank(); i < srcSize; i += grid.size()) {
        // 本例标签由 rand() % 5 生成，范围为 0～4，0 也参与分桶。换成外部有符号输入时还需检查负值。
        const int bucket = srcArr[i];
        if (bucket < numOfBuckets) {
            // 左边用新领的绝对下标定位，右边的 i 是原下标。桶 2 为空时，前两格分别存 3 和 7，不能都填成 2。
            // 例如 indicesBuckets[20000001] = 7，以后可用 7 回到源数组，找到这个标签对应的其他信息。
            indicesBuckets[atomicAggIncMulti(bucket, bucketCounters)] = i;
        }
    }
#endif
}

// CPU 与 GPU 各读同一批标签的主机副本和设备副本，分别统计每个桶的项数。两个输入指针由 main 持有。
int mapIndicesToBuckets(int *h_srcArr, int *d_srcArr, int numOfBuckets)
{
    int *d_indicesBuckets, *d_bucketCounters;
    int *cpuBucketCounters = new int[numOfBuckets];
    int *h_bucketCounters  = new int[numOfBuckets];

    // CPU 累加的是每桶数量，从 0 开始。用于初始化设备计数器的 h_bucketCounters 存放各桶的绝对起点。
    memset(cpuBucketCounters, 0, sizeof(int) * numOfBuckets);
    // Initialize each bucket counters.
    for (int i = 0; i < numOfBuckets; i++) {
        // 五个起点依次是 0、10000000、20000000、30000000、40000000。偏移以 int 元素为单位。
        h_bucketCounters[i] = i * NUM_ELEMS;
    }

    // 同一段显存划为五段，每段最多容纳全部 1000 万个下标。这样所有元素都属于一个桶时也能写下。
    // 为简化寻址，索引数组共预留 5 × 10000000 × 4 = 200000000 字节。五个计数器另占 20 字节。
    checkCudaErrors(cudaMalloc(&d_indicesBuckets, sizeof(int) * NUM_ELEMS * numOfBuckets));
    checkCudaErrors(cudaMalloc(&d_bucketCounters, sizeof(int) * numOfBuckets));

    // 把五个起点写到设备。索引数组只有已分配区间会被使用，未使用的部分不需要初始化。
    checkCudaErrors(cudaMemcpy(d_bucketCounters, h_bucketCounters, sizeof(int) * numOfBuckets, cudaMemcpyHostToDevice));

    dim3 dimBlock(NUM_THREADS_PER_BLOCK, 1, 1);
    // 这里采用向下取整，末尾的 128 个元素由核函数里的步长循环覆盖。与前面过滤时多开一个块的做法不同。
    dim3 dimGrid((NUM_ELEMS / NUM_THREADS_PER_BLOCK), 1, 1);

    mapToBuckets<<<dimGrid, dimBlock>>>(d_srcArr, d_indicesBuckets, d_bucketCounters, NUM_ELEMS, numOfBuckets);

    // 拷回的是五个更新后的位置。原例没有把索引数组拷回来，单凭这五个数还不能确认每个原下标都写对了。
    checkCudaErrors(cudaMemcpy(h_bucketCounters, d_bucketCounters, sizeof(int) * numOfBuckets, cudaMemcpyDeviceToHost));

    // CPU 顺序遍历输入，直接给对应桶计数。所有输入恰好各计一次，所以每一桶都相等就能保证总数也相等。
    for (int i = 0; i < NUM_ELEMS; i++) {
        cpuBucketCounters[h_srcArr[i]]++;
    }

    bool allMatch   = true;
    int  finalElems = 0;
    for (int i = 0; i < numOfBuckets; i++) {
        // 末尾的绝对位置减去起点才是项数。课堂桶 2 的 20000002 − 20000000 = 2。
        // 全量对照程序里桶 2 的末尾为 21999008，实际有 1999008 项。具体随机序列随运行库而变。
        finalElems += (h_bucketCounters[i] - i * NUM_ELEMS);
        if (cpuBucketCounters[i] != (h_bucketCounters[i] - i * NUM_ELEMS)) {
            allMatch = false;
            break;
        }
    }

    // 阅读原例时留意这里的条件。循环遇到首个错误就退出，finalElems 只累计到当前桶。
    // 若把错误结果模拟为全部 1000 万项都在桶 0，首桶已经累计到总数，即使不匹配也会漏报。
    // 原版从这里返回前还缺少对两个 new[] 数组和两块设备内存的释放。独立修复见 NVIDIA/cuda-samples PR #502。
    if (!allMatch && finalElems != NUM_ELEMS) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

// Warp-aggregated atomic Max in multi bucket
#if __CUDA_ARCH__ >= 700
// 这条路径只求每类的最大值。形参 counter 在这里指向 bucketsMax，每一格保存一个最大值。
__device__ void atomicAggMaxMulti(const int bucket, int *counter, const int valueForMax)
{
    cg::coalesced_group active = cg::coalesced_threads();
    // group all threads with same bucket value.
    // 仍按 bucket 分组，参与比较的数值来自另一份数组。标签相同的两个线程完全可以提供不同的数值。
    auto labeledGroup = cg::labeled_partition(active, bucket);

    // cg::greater<int>() 返回两个输入中较大的整数。这里把组内的求和归约换成了取最大值。
    // 例如桶 2 的 lane 3、7 分别提供 12 和 90，完成组内归约后，两名成员的 maxValueInGroup 都是 90。
    const int maxValueInGroup = cg::reduce(labeledGroup, valueForMax, cg::greater<int>());

    // lane 7 提供了最大值，但执行原子更新的是组长 lane 3。选组长看组内 rank，取最大值看成员提供的数。
    if (labeledGroup.thread_rank() == 0) {
        // 其他 warp 也可能处理桶 2。atomicMax 在全局地址上比较并更新，已有 60 就改为 90，已有 99 则保留 99。
        // 这里忽略返回的旧值。成员无需领取各自下标，组长提交一次结果就够了，不用再广播起点。
        atomicMax(&counter[bucket], maxValueInGroup);
    }
}
#endif

// Performs max calculation in each buckets.
// 对同一像素 i，srcArr[i] 可以表示类别，valueInBuckets[i] 可以表示亮度。每个类别最后只保留一个最大值。
__global__ void calculateMaxInEachBuckets(const int *srcArr,
                                          const int *valueInBuckets,
                                          int       *bucketsMax,
                                          const int  srcSize,
                                          const int  numOfBuckets)
{
#if __CUDA_ARCH__ >= 700
    cg::grid_group grid = cg::this_grid();

    // 直接遍历原数组，通过 i 读取标签和数值。前一个核函数收集的 indicesBuckets 不参与这个计算。
    for (int i = grid.thread_rank(); i < srcSize; i += grid.size()) {
        const int bucket = srcArr[i];
        if (bucket < numOfBuckets) {
            // 课堂输入里 i = 7，桶号为 2，参与比较的值为 90。分桶核函数写下标 7，这里则把 90 交给子组归约。
            atomicAggMaxMulti(bucket, bucketsMax, valueInBuckets[i]);
        }
    }
#endif
}

// 主机准备数值数组与两份按桶保存的最大值。h_srcArr 和 d_srcArr 仍然借用 main 中的原始标签。
int calculateMaxInBuckets(int *h_srcArr, int *d_srcArr, int numOfBuckets)
{
    int *d_valueInBuckets, *d_bucketsMax;
    int *h_valueInBuckets = new int[NUM_ELEMS];
    int *cpuBucketsMax    = new int[numOfBuckets];
    int *h_bucketsMax     = new int[numOfBuckets];

    // rand() 只产生非负数，因此本例 CPU 和 GPU 都能从 0 开始。如果允许全负输入，可考虑从 INT_MIN 开始，
    // 并另外约定没有成员的桶如何表示，避免把空桶和最大值恰为初值的非空桶混淆。
    memset(cpuBucketsMax, 0, sizeof(int) * numOfBuckets);

    // Here we create values which is assumed to correspond to each
    // buckets of srcArr at same array index.
    // 实际输入由 rand() 生成。课堂演示为方便核对，给下标 0～7 配了 11、7、36、12、25、8、42、90，余下 24 项为 0。
    for (int i = 0; i < NUM_ELEMS; i++) {
        h_valueInBuckets[i] = rand();
    }

    // 每个原下标都有一个参与比较的值，设备端输入需要 4000 万字节。五个桶的最大值一共只需要 20 字节。
    checkCudaErrors(cudaMalloc(&d_valueInBuckets, sizeof(int) * NUM_ELEMS));
    checkCudaErrors(cudaMalloc(&d_bucketsMax, sizeof(int) * numOfBuckets));

    checkCudaErrors(cudaMemset(d_bucketsMax, 0, sizeof(int) * numOfBuckets));
    checkCudaErrors(cudaMemcpy(d_valueInBuckets, h_valueInBuckets, sizeof(int) * NUM_ELEMS, cudaMemcpyHostToDevice));

    dim3 dimBlock(NUM_THREADS_PER_BLOCK, 1, 1);
    // 与分桶时相同，启动 19531 个块，每块 512 个线程，由步长循环处理最后 128 项。
    dim3 dimGrid((NUM_ELEMS / NUM_THREADS_PER_BLOCK), 1, 1);

    calculateMaxInEachBuckets<<<dimGrid, dimBlock>>>(d_srcArr, d_valueInBuckets, d_bucketsMax, NUM_ELEMS, numOfBuckets);

    // 核函数在前，主机读回在后。只拷回每个桶的最终值，下面 CPU 使用同一份输入独立计算参考值。
    checkCudaErrors(cudaMemcpy(h_bucketsMax, d_bucketsMax, sizeof(int) * numOfBuckets, cudaMemcpyDeviceToHost));

    // 课堂输入中，桶 0 的候选包括 11、36、8 和 24 个 0。五个桶的预期最大值依次是 36、42、90、7、25。
    for (int i = 0; i < NUM_ELEMS; i++) {
        if (cpuBucketsMax[h_srcArr[i]] < h_valueInBuckets[i]) {
            cpuBucketsMax[h_srcArr[i]] = h_valueInBuckets[i];
        }
    }

    bool allMatch   = true;
    // 保留原例写法。此处 finalElems 一直是 0，下面应关注的是五个最大值是否全部匹配。
    int  finalElems = 0;
    for (int i = 0; i < numOfBuckets; i++) {
        if (cpuBucketsMax[i] != h_bucketsMax[i]) {
            allMatch = false;
            printf("CPU i=%d  max = %d mismatches GPU max = %d\n", i, cpuBucketsMax[i], h_bucketsMax[i]);
            break;
        }
    }
    if (allMatch) {
        printf("CPU max matches GPU max\n");
    }

    // 在 CPU 比对完毕后释放本函数申请的三份主机数组和两份设备数组。原始标签留给 main 统一释放。
    delete[] h_valueInBuckets;
    delete[] cpuBucketsMax;
    delete[] h_bucketsMax;
    checkCudaErrors(cudaFree(d_valueInBuckets));
    checkCudaErrors(cudaFree(d_bucketsMax));

    // NUM_ELEMS 为正数，所以这里的第二个条件恒真，最终由 allMatch 决定结果。PR #502 也简化了这项判断。
    if (!allMatch && finalElems != NUM_ELEMS) {
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

// 三项测试共用同一份输入。过滤保留大于 0 的值，分桶收集原下标，求最大值则另配一份数值数组。
int main(int argc, char **argv)
{
    int *data_to_filter, *filtered_data, nres = 0;
    int *d_data_to_filter, *d_filtered_data, *d_nres;

    // 五个类别编号为 0～4。过滤时 0 被丢弃，在后面两项测试中 0 是完全合法的桶号。
    int numOfBuckets = 5;

    data_to_filter = reinterpret_cast<int *>(malloc(sizeof(int) * NUM_ELEMS));

    // Generate input data.
    // 在主机生成 1000 万项。随机序列取决于 C 运行库，课堂演示里的固定数组用来单独推演索引变化。
    for (int i = 0; i < NUM_ELEMS; i++) {
        data_to_filter[i] = rand() % numOfBuckets;
    }

    int devId = findCudaDevice(argc, (const char **)argv);

    // 设备输入和过滤输出各预留 4000 万字节。最坏情况下所有元素都通过，不能用预估通过率决定输出容量。
    checkCudaErrors(cudaMalloc(&d_data_to_filter, sizeof(int) * NUM_ELEMS));
    checkCudaErrors(cudaMalloc(&d_filtered_data, sizeof(int) * NUM_ELEMS));
    // d_nres 指向设备端一个 int，所有组共同维护。主机变量 nres 只在后面拷回时获得这次过滤的数量。
    checkCudaErrors(cudaMalloc(&d_nres, sizeof(int)));

    checkCudaErrors(cudaMemcpy(d_data_to_filter, data_to_filter, sizeof(int) * NUM_ELEMS, cudaMemcpyHostToDevice));
    // 每次独立过滤从 0 开始。演示中的 100 用来模拟其他组已经占用了前 100 个位置。
    checkCudaErrors(cudaMemset(d_nres, 0, sizeof(int)));

    dim3 dimBlock(NUM_THREADS_PER_BLOCK, 1, 1);
    // 这里整数除法后加 1，得到 19532 个块。最后一块只有前 128 个线程有数据，其余 384 个不进入循环。
    dim3 dimGrid((NUM_ELEMS / NUM_THREADS_PER_BLOCK) + 1, 1, 1);

    // CPU 把任务发给默认流。执行期间计数器表示已经预留了多少位置，不能据此推断这些位置已全部写完。
    filter_arr<<<dimGrid, dimBlock>>>(d_filtered_data, d_nres, d_data_to_filter, NUM_ELEMS);

    // 同一默认流上的设备到主机拷贝排在过滤之后。此调用返回时 CPU 可以用最终计数分配输出空间。
    checkCudaErrors(cudaMemcpy(&nres, d_nres, sizeof(int), cudaMemcpyDeviceToHost));

    // 只为有效结果申请主机内存，下面也只拷回 nres 个 int。本次 T400 临时对照中 nres 为 8001536。
    filtered_data = reinterpret_cast<int *>(malloc(sizeof(int) * nres));

    checkCudaErrors(cudaMemcpy(filtered_data, d_filtered_data, sizeof(int) * nres, cudaMemcpyDeviceToHost));

    int *host_filtered_data = reinterpret_cast<int *>(malloc(sizeof(int) * NUM_ELEMS));

    // Generate host output with host filtering code.
    // CPU 顺序遍历，直接用自增前的 host_flt_count 作为下标。GPU 各组可以按不同顺序申请区间。
    // 若只关心保留了哪些值，可再检查 1～4 每种值出现的次数。逐位置比对会把合法的组间换序也当成错误。
    int host_flt_count = 0;
    for (int i = 0; i < NUM_ELEMS; i++) {
        if (data_to_filter[i] > 0) {
            host_filtered_data[host_flt_count++] = data_to_filter[i];
        }
    }

    // 主机运行时读取计算能力主版本。T400 为 7.5，major 得到 7，可以运行后面两个依赖标签分组的核函数。
    int major = 0;
    checkCudaErrors(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, devId));

    int mapIndicesToBucketsStatus   = EXIT_SUCCESS;
    int calculateMaxInBucketsStatus = EXIT_SUCCESS;
    // atomicAggIncMulti & atomicAggMaxMulti require a GPU of Volta (SM7X) architecture or higher,
    // so that it can take advantage of the new MATCH capability of Volta hardware
    // 两次传入的都是 data_to_filter 与 d_data_to_filter。先做过滤不会把原始标签改掉。
    // 低于 7.0 的设备会跳过这两项，状态沿用 EXIT_SUCCESS，因此阅读最终输出时还要看实际执行了哪些路径。
    if (major >= 7) {
        mapIndicesToBucketsStatus   = mapIndicesToBuckets(data_to_filter, d_data_to_filter, numOfBuckets);
        calculateMaxInBucketsStatus = calculateMaxInBuckets(data_to_filter, d_data_to_filter, numOfBuckets);
    }

    // 过滤部分只比较 CPU 与 GPU 的保留数量。单独的临时测试还核对了每个有效下标只写一次，且输出值正确。
    // 原例只在这里打印 PASSED 或 FAILED。main 正常走到末尾会返回 0，自动测试还需将失败传给进程退出码。
    printf("\nWarp Aggregated Atomics %s \n",
           (host_flt_count == nres) && (mapIndicesToBucketsStatus == EXIT_SUCCESS)
                   && (calculateMaxInBucketsStatus == EXIT_SUCCESS)
               ? "PASSED"
               : "FAILED");

    // 这里释放 main 自己持有的三个设备指针和三个主机指针。分桶函数内部申请的临时数组需要在那里单独释放。
    checkCudaErrors(cudaFree(d_data_to_filter));
    checkCudaErrors(cudaFree(d_filtered_data));
    checkCudaErrors(cudaFree(d_nres));
    free(data_to_filter);
    free(filtered_data);
    free(host_filtered_data);
}

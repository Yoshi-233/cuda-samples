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

#include <algorithm>
#include <helper_cuda.h>
#include <limits.h>
#include <thrust/copy.h>
#include <thrust/detail/type_traits.h>
#include <thrust/device_vector.h>
#include <thrust/generate.h>
#include <thrust/host_vector.h>
#include <thrust/random.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <time.h>

/*
 * 读这一例时先看 testSort 里两个排序调用，再回来看 h_values 从哪里来、排序后又用在哪里。
 * Thrust 的调用方式和 C++ 标准库相似。这里传给排序函数的是 device_vector 的迭代器，
 * 所以由 CUDA 后端在 GPU 上排序。主程序只提供数据和范围，库内部负责选择算法和启动核函数。
 *
 * 课堂用的 6 个整数来自单独的对照实验，所有下标从 0 开始。原程序传 -n=6 仍会生成随机数。
 * 同目录的 radixSortThrust.html 可以逐项追踪原下标，观察两个相同的键怎样对应到不同粒子。
 * 想看真实应用，接着读 ../particles/particleSystem.cpp 中的 ParticleSystem::update。
 */
template <typename T, bool floatKeys> bool testSort(int argc, char **argv)
{
    // T 决定键的存储类型，floatKeys 决定按哪种分布生成输入。两种模式的原下标都用 unsigned int。
    int cmdVal;
    int keybits = 32;

    // 默认 2^20 项。-keysonly 只排键，省略它就让每个键携带一个值，这个值在本例中是原始下标。
    unsigned int numElements = 1048576;
    bool         keysOnly    = checkCmdLineFlag(argc, (const char **)argv, "keysonly");
    bool         quiet       = checkCmdLineFlag(argc, (const char **)argv, "quiet");

    if (checkCmdLineFlag(argc, (const char **)argv, "n")) {
        cmdVal      = getCmdLineArgumentInt(argc, (const char **)argv, "n");
        numElements = cmdVal;

        if (cmdVal < 0) {
            printf("Error: elements must be > 0, elements=%d is invalid\n", cmdVal);
            exit(EXIT_SUCCESS);
        }
    }

    // 注意区分日志和实际操作。原例只检查并打印 keybits，没有截掉高位，也没有把它传给排序函数。
    // 例如传 -keybits=8，下面的整数分布仍使用 0 到 UINT_MAX，键的存储类型也仍是 32 位。
    if (checkCmdLineFlag(argc, (const char **)argv, "keybits")) {
        cmdVal  = getCmdLineArgumentInt(argc, (const char **)argv, "keybits");
        keybits = cmdVal;

        if (keybits <= 0) {
            printf("Error: keybits must be > 0, keybits=%d is invalid\n", keybits);
            exit(EXIT_SUCCESS);
        }
    }

    // 重复次数用于测平均耗时。默认规模重复 100 次，达到 2^24 项后改为 10 次。
    // -iterations 可以覆盖这个值。原例后面要除以它，运行时应传正数。
    unsigned int numIterations = (numElements >= 16777216) ? 10 : 100;

    if (checkCmdLineFlag(argc, (const char **)argv, "iterations")) {
        cmdVal        = getCmdLineArgumentInt(argc, (const char **)argv, "iterations");
        numIterations = cmdVal;
    }

    if (checkCmdLineFlag(argc, (const char **)argv, "help")) {
        printf("Command line:\nradixSortThrust [-option]\n");
        printf("Valid options:\n");
        printf("-n=<N>        : number of elements to sort\n");
        printf("-keybits=bits : keybits must be > 0\n");
        printf("-keysonly     : only sort an array of keys (default sorts key-value "
               "pairs)\n");
        printf("-float        : use 32-bit float keys (default is 32-bit unsigned "
               "int)\n");
        printf("-quiet        : Output only the number of elements and the time to "
               "sort\n");
        printf("-help         : Output a help message\n");
        exit(EXIT_SUCCESS);
    }

    if (!quiet)
        printf("\nSorting %d %d-bit %s keys %s\n\n",
               numElements,
               keybits,
               floatKeys ? "float" : "unsigned int",
               keysOnly ? "(only)" : "and values");

    int deviceID = -1;

    if (cudaSuccess == cudaGetDevice(&deviceID)) {
        cudaDeviceProp devprop;
        cudaGetDeviceProperties(&devprop, deviceID);
        // 这里粗估显存需求。一个 32 位数组默认占 4 MiB，只排键按 2 份估计为 8 MiB，
        // 键值对按 4 份估计为 16 MiB。totalGlobalMem 是设备总容量，实际空闲量和库的临时空间可能不同。
        unsigned int totalMem = (keysOnly ? 2 : 4) * numElements * sizeof(T);

        if (devprop.totalGlobalMem < totalMem) {
            printf("Error: insufficient amount of memory to sort %d elements.\n", numElements);
            printf("%d bytes needed, %d bytes available\n", (int)totalMem, (int)devprop.totalGlobalMem);
            exit(EXIT_SUCCESS);
        }
    }

    // host_vector 像 std::vector 一样管理主机内存。h_keys 保留原始输入，h_keysSorted 专门接收排序结果。
    // h_values 初始为空，键值对模式才给它分配 numElements 项。稍后同一个容器还要接收重排后的下标。
    thrust::host_vector<T>            h_keys(numElements);
    thrust::host_vector<T>            h_keysSorted(numElements);
    thrust::host_vector<unsigned int> h_values;

    if (!keysOnly)
        h_values = thrust::host_vector<unsigned int>(numElements);

    // Fill up with some random data
    // 随机数只在计时循环外生成一次。浮点分支使用 [0, 1) 的分布，整数分支使用无符号整数的全范围。
    thrust::default_random_engine rng(clock());

    if (floatKeys) {
        thrust::uniform_real_distribution<float> u01(0, 1);

        for (int i = 0; i < (int)numElements; i++)
            h_keys[i] = u01(rng);
    }
    else {
        thrust::uniform_int_distribution<unsigned int> u(0, UINT_MAX);

        for (int i = 0; i < (int)numElements; i++)
            h_keys[i] = u(rng);
    }

    /*
     * sequence 在主机上生成 0、1、…、n-1，等价于逐项执行 h_values[i] = i。
     *   原始下标 i      0   1   2   3   4   5
     *   h_keys[i]       3   1   3   2   1   0
     *   h_values[i]     0   1   2   3   4   5
     * 同一列是一对数据。原位置 1 和 4 的键都为 1，配上原下标后就可以区分它们。
     * Value 的含义由调用者决定，sort_by_key 不会自动生成这组下标。
     */
    if (!keysOnly)
        thrust::sequence(h_values.begin(), h_values.end());

    // Copy data onto the GPU
    // 这两句只构造空的设备容器。真正的主机到设备拷贝在循环中的赋值处发生。
    thrust::device_vector<T>            d_keys;
    thrust::device_vector<unsigned int> d_values;

    // run multiple iterations to compute an average sort time
    // 两个事件在循环外创建，重复使用。每轮先恢复原始输入，再用默认流上的事件测一次排序。
    cudaEvent_t start_event, stop_event;
    checkCudaErrors(cudaEventCreate(&start_event));
    checkCudaErrors(cudaEventCreate(&stop_event));

    float totalTime = 0;

    for (unsigned int i = 0; i < numIterations; i++) {
        // reset data before sort
        // 第一次赋值会把设备容器调整到所需长度并拷入数据，后续相同长度的赋值可复用已有空间。
        // 必须同时恢复键和原下标。若只重置键，第二轮就会拿到上一轮已经移动过的原下标。
        d_keys = h_keys;

        if (!keysOnly)
            d_values = h_values;

        // 0 表示默认流。输入拷贝排在起点前，最终结果的回传在计时循环外。
        checkCudaErrors(cudaEventRecord(start_event, 0));

        /*
         * 两个接口都返回 void，结果直接写回所传的范围。库可以在内部使用额外的临时存储。
         *
         * sort 只处理 [begin, end) 的键。end 指向最后一项之后，6 项的有效下标为 0～5。
         * sort_by_key 按键升序排列，把同样的重排应用到值。元素数已经是 keys.end() - keys.begin()，
         * 所以第三个参数只给出值的起点，调用者要保证从这里开始至少有相同数量的可写元素。
         *
         *   排序前的配对   (3,0) (1,1) (3,2) (2,3) (1,4) (0,5)
         *   排序后的配对   (0,5) (1,1) (1,4) (2,3) (3,0) (3,2)    本机对照实验的结果
         *   新位置 j          0     1     2     3     4     5
         *
         * 读新位置 2，d_keys[2] 为 1，d_values[2] 为 4，说明这个 1 来自原位置 4。
         * 下标数组的查询方向是“新位置 → 原位置”。要找原粒子 4 现在在哪，得找值为 4 的那一项。
         * 相同键的相对顺序由 sort_by_key 接口留给实现决定。业务需要保持原顺序时用 stable_sort_by_key。
         *
         * 为什么文件名里有 RadixSort？在本机 CUDA 13.2 的 Thrust 3.2 中，这两种数值键配上默认比较器，
         * CUDA 后端的 smart_sort 会选 CUB 的 DeviceRadixSort，分别用 SortKeys 和 SortPairs。
         * 可以沿 Toolkit 的 include/cccl/thrust/system/cuda/detail/sort.h 继续读。换类型或比较器可能换算法。
         * 具体看 can_use_primitive_sort 对键类型和比较器类型的判断。若传入自定义比较对象，
         * 即使内部写的仍是 a < b，只要类型不在它识别的范围内，这个版本也会走归并排序分支。
         * 对照 ../sortingNetworks/bitonicSort.cu，那里明确指定双调网络，把很多定长短数组分开排。
         * 这里一次 sort_by_key 对整个迭代器范围排序，库无法自行推断哪些位置是业务上的分组边界。
         *
         * 回忆 histogram 和 scan。用另一个 4 项算例，每轮只取一个二进制位，先看低位，再看高位。
         *   原始顺序         3  1  2  0    二进制 11 01 10 00
         *   低位分桶         2  0 |3  1            10 00|11 01
         *   高位分桶         0  1 |2  3            00 01|10 11
         * 低位为 0 的有两项，为 1 的也有两项。对计数 [2, 2] 做排他前缀和得到桶起点 [0, 2]。
         * 同一桶内按当前次序写入，高位分桶时才会保留前一轮排好的低位。上面只讲原理，
         * 实际库可以一次处理多位，不能从这两轮推断 GPU 启动几次或每个线程具体负责哪一项。
         */
        if (keysOnly)
            thrust::sort(d_keys.begin(), d_keys.end());
        else
            thrust::sort_by_key(d_keys.begin(), d_keys.end(), d_values.begin());

        // stop 排在本轮排序之后。主机等待事件完成，再读取两个事件之间的毫秒数。
        checkCudaErrors(cudaEventRecord(stop_event, 0));
        checkCudaErrors(cudaEventSynchronize(stop_event));

        float time = 0;
        checkCudaErrors(cudaEventElapsedTime(&time, start_event, stop_event));
        totalTime += time;
    }

    // totalTime 此前为累计毫秒数。除以 1000 和迭代次数后，变量里保存的是每轮平均秒数。
    // 吞吐量按每秒处理多少百万个元素计算，键值对模式每对算一个元素。它和显存带宽 GB/s 的单位不同。
    totalTime /= (1.0e3f * numIterations);
    printf("radixSortThrust, Throughput = %.4f MElements/s, Time = %.5f s, Size = "
           "%u elements\n",
           1.0e-6f * numElements / totalTime,
           totalTime,
           numElements);

    getLastCudaError("after radixsort");

    // Get results back to host for correctness checking
    // 所有轮次使用相同输入，只回传最后一轮。thrust::copy 根据设备和主机迭代器确定拷贝方向。
    // 原始键仍在 h_keys 中。h_values 从这一步起存放新位置对应的原下标，本例为 [5, 1, 4, 3, 0, 2]。
    thrust::copy(d_keys.begin(), d_keys.end(), h_keysSorted.begin());

    if (!keysOnly)
        thrust::copy(d_values.begin(), d_values.end(), h_values.begin());

    getLastCudaError("copying results to host memory");

    // Check results
    // is_sorted 在 CPU 上检查 h_keysSorted 是否非递减。即使原下标被错误地重复使用，键仍可能有序。
    // 若要验证键值对应关系，还应检查下标均在范围内、每个下标恰好出现一次，且
    // h_keysSorted[j] == h_keys[h_values[j]]。例如 j = 2 时，比较的是 h_keysSorted[2] 和 h_keys[4]。
    // 若把 [5, 1, 4, 3, 0, 2] 错写成 [5, 1, 1, 3, 0, 2]，两处键都是 1，逐项比键也查不出丢了粒子 4。
    bool bTestResult = thrust::is_sorted(h_keysSorted.begin(), h_keysSorted.end());

    // CUDA 事件需要显式销毁。局部 host_vector 和 device_vector 正常离开作用域时自动释放各自的存储。
    checkCudaErrors(cudaEventDestroy(start_event));
    checkCudaErrors(cudaEventDestroy(stop_event));

    if (!bTestResult && !quiet) {
        return false;
    }

    return bTestResult;
}

int main(int argc, char **argv)
{
    // Start logs
    printf("%s Starting...\n\n", argv[0]);

    findCudaDevice(argc, (const char **)argv);

    bool bTestResult = false;

    // main 先选 GPU，再从两份模板实例中选一份。-float 选择键的类型，-keysonly 独立决定是否携带值。
    if (checkCmdLineFlag(argc, (const char **)argv, "float"))
        bTestResult = testSort<float, true>(argc, argv);
    else
        bTestResult = testSort<unsigned int, false>(argc, argv);

    // 原版只打印校验结论。main 正常走到末尾隐式返回 0，脚本仅看退出码会漏掉打印出来的失败。
    printf(bTestResult ? "Test passed\n" : "Test failed!\n");
}

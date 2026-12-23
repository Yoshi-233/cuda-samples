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

/* Example of program using the interval_gpu<T> template class and operators:
 * Search for roots of a function using an interval Newton method.
 *
 * Use the command-line argument "--n=<N>" to select which GPU implementation to
 * use,
 * otherwise the naive implementation will be used by default.
 * 0: the naive implementation
 * 1: the optimized implementation
 * 2: the recursive implementation
 *
 */

// 学习路线可从 cuda_interval.h 的 f、fd 看起，再回到 main 查看搜索区间和启动配置。
// 进入 test_interval_newton 后先跟踪基础版 newton_interval_naive，再比较优化版和递归版。
// 同目录 interval.html 可逐步回放四个真实线程的工作栈、候选区间与最终写入顺序。
const static char *sSDKsample = "Interval Computing";

#include <iostream>
#include <stdio.h>

#include "cpu_interval.h"
#include "cuda_interval.h"
#include "helper_cuda.h"
#include "interval.h"

int main(int argc, char *argv[])
{
    // 在构建目录运行 ./interval --n=0、--n=1、--n=2，分别选择基础版、优化版、递归版。
    // n 选择实现，方程数量由 interval.h 中的 GRID_SIZE 和 BLOCK_SIZE 决定。
    int implementation_choice = 0;

    printf("[%s]  starting ...\n\n", sSDKsample);

    if (checkCmdLineFlag(argc, (const char **)argv, "n")) {
        implementation_choice = getCmdLineArgumentInt(argc, (const char **)argv, "n");
    }

    // Pick the best GPU available, or if the developer selects one at the command
    // line
    int            devID = findCudaDevice(argc, (const char **)argv);
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, devID);
    printf("> GPU Device has Compute Capabilities SM %d.%d\n\n", deviceProp.major, deviceProp.minor);

    // 这个 switch 只打印实现名称。运行哪一条求解路径由 GPU 核函数内的 switch 决定，两处默认都选基础版。
    switch (implementation_choice) {
    case 0:
        printf("GPU naive implementation\n");
        break;

    case 1:
        printf("GPU optimized implementation\n");
        break;

    case 2:
        printf("GPU recursive implementation (requires Compute SM 2.0+)\n");
        break;

    default:
        printf("GPU naive implementation\n");
    }

    // d_result 存每个方程的候选区间。d_nresults[t] 存线程 t 实际写入的数量。
    // h_nresults 用于接收设备端的计数，稍后的 h_nresults_cpu 另存 CPU 参考结果。
    interval_gpu<T> *d_result;
    int             *d_nresults;
    int             *h_nresults = new int[THREADS];
    cudaEvent_t      start, stop;

    CHECKED_CALL(cudaSetDevice(devID));
    // 每个候选含两个 double，65536×128×16 = 134217728 字节，即 128 MiB。
    // 计数数组另占 65536×4 = 262144 字节，即 256 KiB。容量按最坏预留量分配，实际有效项少得多。
    CHECKED_CALL(cudaMalloc((void **)&d_result, THREADS * DEPTH_RESULT * sizeof(*d_result)));
    CHECKED_CALL(cudaMalloc((void **)&d_nresults, THREADS * sizeof(*d_nresults)));
    CHECKED_CALL(cudaEventCreate(&start));
    CHECKED_CALL(cudaEventCreate(&stop));

    // We need L1 cache to store the stack (only applicable to sm_20 and higher)
    // 工作栈属于各线程私有数据，动态下标访问的数组可能放进局部内存（local memory）。
    // 这里表达优先使用 L1 的缓存偏好，实际配置依赖架构，也不能保证整个栈都在 L1 中。
    CHECKED_CALL(cudaFuncSetCacheConfig(test_interval_newton<T>, cudaFuncCachePreferL1));

    // Increase the stack size large enough for the non-inlined and recursive
    // function calls (only applicable to sm_20 and higher)
    // 给每个 GPU 线程请求 8192 字节的设备函数调用栈上限，递归版会用它保留尚未返回的调用。
    // 手写的 work 数组和 cudaMalloc 得到的 d_result 各有独立的容量设置，不由这里的 8192 决定。
    CHECKED_CALL(cudaDeviceSetLimit(cudaLimitStackSize, 8192));

    // 每个线程都从同一个 [0.01,4] 出发，方程系数随线程号改变。区间按值传给核函数，只含两个端点。
    // 0.01f 先按 float 表示，再转为 double，所以调试时会看到下界约为 0.00999999977648。
    interval_gpu<T> i(0.01f, 4.0f);
    std::cout << "Searching for roots in [" << i.lower() << ", " << i.upper() << "]...\n";

    // 两个事件都记录在默认流，夹住 100 次相同的网格启动。每一次都重新从初始区间求解，
    // 复用同一块结果内存并覆盖对应列，最终只回读最后一次启动的计数及有效结果。
    CHECKED_CALL(cudaEventRecord(start, 0));

    for (int it = 0; it < NUM_RUNS; ++it) {
        // 例如块 512 的线程 0 对应编号 512×64+0 = 32768，负责求 (x−1)²−0.5x = 0 的根。
        test_interval_newton<T><<<GRID_SIZE, BLOCK_SIZE>>>(d_result, d_nresults, i, implementation_choice);
        // 紧接启动检查参数等错误，后面的 cudaDeviceSynchronize 再等待此前设备工作完成。
        CHECKED_CALL(cudaGetLastError());
    }

    CHECKED_CALL(cudaEventRecord(stop, 0));
    CHECKED_CALL(cudaDeviceSynchronize());

    // 整张表按字节拷回，示例依赖当前 I_CPU 和 interval_gpu<T> 的两个端点布局兼容。
    // 这里没有逐项调用类型转换。读取线程 t 的第 k 项时必须满足 k < h_nresults[t]。
    I_CPU *h_result = new I_CPU[THREADS * DEPTH_RESULT];
    CHECKED_CALL(cudaMemcpy(h_result, d_result, THREADS * DEPTH_RESULT * sizeof(*d_result), cudaMemcpyDeviceToHost));
    CHECKED_CALL(cudaMemcpy(h_nresults, d_nresults, THREADS * sizeof(*d_nresults), cudaMemcpyDeviceToHost));

    // 只显示线程 0。它的方程为 (x−1)² = 0，解析根只有 1。Found 统计候选区间个数。
    // 基础版实测有两个候选，第二个完全大于 1，原因见 cuda_interval.h 的 is_minimal。
    std::cout << "Found " << h_nresults[0] << " intervals that may contain the root(s)\n";
    std::cout.precision(15);

    // 循环变量 i 现在表示候选序号。对线程 0，前两个下标为 0、65536。
    // 想跟踪线程 32768 时，计数和表的列号都要换成 32768，前两个下标为 32768、98304。
    for (int i = 0; i != h_nresults[0]; ++i) {
        std::cout << " i[" << i << "] ="
                  << " [" << h_result[THREADS * i + 0].lower() << ", " << h_result[THREADS * i + 0].upper() << "]\n";
    }

    float time;
    // 事件间隔以毫秒返回，文件中两个事件的位置决定了计时范围，后面的主机回读和 CPU 求解不在其中。
    CHECKED_CALL(cudaEventElapsedTime(&time, start, stop));
    std::cout << "Number of equations solved: " << THREADS << "\n";
    // 注意原版的单位。毫秒乘 1000000 得纳秒，末尾标签却是 us。若要显示微秒应乘 1000。
    // 例如总计 379.3 ms，除以 65536×100 约为 0.05788 微秒/方程。这是批量总时间分摊到每个方程的值，
    // 线程间有大量并行，不能把这个数当成一条线程从启动到完成的实际延迟。
    std::cout << "Time per equation: " << 1000000.0f * (time / (float)(THREADS)) / NUM_RUNS << " us\n";

    // 结果已回到主机，此后只用主机数组。事件用 cudaEventDestroy 销毁，设备数组与 cudaFree 配对。
    CHECKED_CALL(cudaEventDestroy(start));
    CHECKED_CALL(cudaEventDestroy(stop));
    CHECKED_CALL(cudaFree(d_result));
    CHECKED_CALL(cudaFree(d_nresults));

    // Compute the results using a CPU implementation based on the Boost library
    // CPU 端用 Boost 区间类型，初始范围和 GPU 相同。默认走递归路径，顺序遍历所有方程一次。
    I_CPU  i_cpu(0.01f, 4.0f);
    I_CPU *h_result_cpu   = new I_CPU[THREADS * DEPTH_RESULT];
    int   *h_nresults_cpu = new int[THREADS];
    test_interval_newton_cpu<I_CPU>(h_result_cpu, h_nresults_cpu, i_cpu);

    // Compare the CPU and GPU results
    // 原版 checkAgainstHost 只比较线程 0，允许同序或逆序。它无法检测其他线程的结果损坏。
    // CPU 和 GPU 还共用相同的停止判据，端点吻合与区间内确实含根是两个独立问题。
    bool bTestResult = checkAgainstHost(h_nresults, h_nresults_cpu, h_result, h_result_cpu);

    // 分别释放 GPU 回读副本和 CPU 参考数组。进程退出码只反映上面实际执行的检查。
    delete[] h_result_cpu;
    delete[] h_nresults_cpu;
    delete[] h_result;
    delete[] h_nresults;

    exit(bTestResult ? EXIT_SUCCESS : EXIT_FAILURE);
}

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

#include <cstdio>
#include <helper_cuda.h>
#include <helper_string.h>
#include <iostream>

// 【阅读顺序】run_qsort 启动根任务 → cdp_simple_quicksort 分区 → selection_sort 收尾。
#define MAX_DEPTH      16
// 宏名容易误导。这里比较的是右下标减左下标，命中阈值后执行的是选择排序。
#define INSERTION_SORT 32

////////////////////////////////////////////////////////////////////////////////
// Selection sort used when depth gets too big or the number of elements drops
// below a threshold.
////////////////////////////////////////////////////////////////////////////////
// 处理闭区间 [left, right]。同一个线程依次选出剩余部分的最小值，把它交换到当前下标 i。
__device__ void selection_sort(unsigned int *data, int left, int right)
{
    for (int i = left; i <= right; ++i) {
        unsigned min_val = data[i];
        int      min_idx = i;

        // Find the smallest value in the range [left, right].
        // 第 i 趟开始时，前面的 [left, i) 已经排好，候选最小值先取 data[i]。
        for (int j = i + 1; j <= right; ++j) {
            unsigned val_j = data[j];

            if (val_j < min_val) {
                min_idx = j;
                min_val = val_j;
            }
        }

        // Swap the values.
        // 例子中的 [41, 67] 共 27 个数。第一趟在 55 找到 26，和 41 的 30 交换。
        if (i != min_idx) {
            data[min_idx] = data[i];
            data[i]       = min_val;
        }
    }
}

////////////////////////////////////////////////////////////////////////////////
// Very basic quicksort algorithm, recursively launching the next level.
////////////////////////////////////////////////////////////////////////////////
// 本例每次启动只有一个线程。它串行完成一段分区，再把互不重叠的子段交给不同的子网格。
__global__ void cdp_simple_quicksort(unsigned int *data, int left, int right, int depth)
{
    // If we're too deep or there are few elements left, we use an insertion
    // sort...
    // 因为两端都包含在内，长度 = right - left + 1。长度 33 就直接收尾，长度 34 仍可能分区。
    // 即使每轮分得很偏，递归到深度 16 也改用本线程排序，限制子网格启动的层数。
    if (depth >= MAX_DEPTH || right - left <= INSERTION_SORT) {
        selection_sort(data, left, right);
        return;
    }

    // 两个指针都指向同一块显存。下面跟踪本机种子 2047、128 个数时，根网格处理的 [0, 127]。
    unsigned int *lptr  = data + left;
    unsigned int *rptr  = data + right;
    // 取下标 (0 + 127) / 2 = 63 处的值 25 做副本。即使第 16 次交换把 25 移到 28，副本仍是 25。
    unsigned int  pivot = data[(left + right) / 2];

    // Do the partitioning.
    // 目标是把较小和较大的值分开，两侧的内部顺序交给后续任务处理。
    while (lptr <= rptr) {
        // Find the next left- and right-hand values to swap
        unsigned int lval = *lptr;
        unsigned int rval = *rptr;

        // Move the left pointer as long as the pointed element is smaller than the
        // pivot.
        // 第一趟左边 data[0] = 126 已经 >= 25，指针停在下标 0。
        while (lval < pivot) {
            lptr++;
            lval = *lptr;
        }

        // Move the right pointer as long as the pointed element is larger than the
        // pivot.
        // 右边先跳过 127 的 59 和 126 的 106，在 125 的 15 处停下。
        while (rval > pivot) {
            rptr--;
            rval = *rptr;
        }

        // If the swap points are valid, do the swap!
        // 两边的值已保存在局部变量里。先把 15 写到 0，再把 126 写到 125，指针分别移到 1 和 124。
        // 遇到两个相等的值也会移动指针，保证下一趟处理范围缩小。
        if (lptr <= rptr) {
            *lptr++ = rval;
            *rptr-- = lval;
        }
    }

    // Now the recursive part
    // 指针减去 data 得到元素下标。根分区结束时右指针停在 40，左指针停在 41。
    // nright 表示左子段的最右端，nleft 表示右子段的最左端。别把两个边界看反了。
    int nright = rptr - data;
    int nleft  = lptr - data;

    // Launch a new block to sort the left part.
    // [0, 40] 有 41 个元素，仍需排序。只有一个或没有元素时无需再启动。
    if (left < (rptr - data)) {
        cudaStream_t s;
        // 两个子段分别用设备端创建的流。两次启动之间没有数据依赖，可以并发，实际调度由硬件决定。
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        // 父线程在启动前已经写完分区。子网格看得见这些全局写入，无需在主机和设备间搬运子数组。
        cdp_simple_quicksort<<<1, 1, 0, s>>>(data, left, nright, depth + 1);
        // 销毁流不会取消已排队的工作。CPU 在 run_qsort 的同步点等整个启动树完成。
        cudaStreamDestroy(s);
    }

    // Launch a new block to sort the right part.
    // 右子段是 [41, 127]，以 51 分成 [41, 67]、[68, 127]。前一段直接选择排序。
    if ((lptr - data) < right) {
        cudaStream_t s1;
        cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
        // 传入的仍是 data 的原始基址，左右界都是相对于它的绝对下标，深度则各自加一。
        cdp_simple_quicksort<<<1, 1, 0, s1>>>(data, nleft, right, depth + 1);
        cudaStreamDestroy(s1);
    }
}

////////////////////////////////////////////////////////////////////////////////
// Call the quicksort kernel from the host.
////////////////////////////////////////////////////////////////////////////////
void run_qsort(unsigned int *data, unsigned int nitems)
{
    // Prepare CDP for the max depth 'MAX_DEPTH'.

    // Launch on device
    // 主机只决定根区间。128 个元素的最后一个合法下标是 127。
    int left  = 0;
    int right = nitems - 1;
    std::cout << "Launching kernel on the GPU" << std::endl;
    // <<<1, 1>>> 是一个块、一个线程。并行机会来自各个独立的子区间，不能按数组长度推算启动线程数。
    cdp_simple_quicksort<<<1, 1>>>(data, left, right, 0);
    // 根网格的完成包括嵌套启动的后代。同步返回成功后，CPU 才能安全地取回最终数组。
    checkCudaErrors(cudaDeviceSynchronize());
}

////////////////////////////////////////////////////////////////////////////////
// Initialize data on the host.
////////////////////////////////////////////////////////////////////////////////
void initialize_data(unsigned int *dst, unsigned int nitems)
{
    // Fixed seed for illustration
    // 固定种子方便在相同的 C 运行库下复现。不同平台的 rand() 实现可能产生不同序列。
    srand(2047);

    // Fill dst with random values
    for (unsigned i = 0; i < nitems; i++)
        dst[i] = rand() % nitems;
}

////////////////////////////////////////////////////////////////////////////////
// Verify the results.
////////////////////////////////////////////////////////////////////////////////
void check_results(int n, unsigned int *results_d)
{
    unsigned int *results_h = new unsigned[n];
    checkCudaErrors(cudaMemcpy(results_h, results_d, n * sizeof(unsigned), cudaMemcpyDeviceToHost));

    // 这里检查相邻元素有没有逆序，允许相等。若还要验证元素一个都没丢，可另和 CPU 排序结果逐项对照。
    for (int i = 1; i < n; ++i)
        if (results_h[i - 1] > results_h[i]) {
            std::cout << "Invalid item[" << i - 1 << "]: " << results_h[i - 1] << " greater than " << results_h[i]
                      << std::endl;
            exit(EXIT_FAILURE);
        }

    std::cout << "OK" << std::endl;
    delete[] results_h;
}

////////////////////////////////////////////////////////////////////////////////
// Main entry point.
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    // 默认 128 个数。本机额外跟踪时记录到 7 次分区和 8 次选择排序，原程序只打印输入选项和校验结果。
    int  num_items = 128;
    bool verbose   = false;

    if (checkCmdLineFlag(argc, (const char **)argv, "help") || checkCmdLineFlag(argc, (const char **)argv, "h")) {
        std::cerr << "Usage: " << argv[0]
                  << " num_items=<num_items>\twhere num_items is the number of "
                     "items to sort"
                  << std::endl;
        exit(EXIT_SUCCESS);
    }

    // 本分支的单字母选项可写成 -v=1 显示输入，便于核对第一轮选出的基准值。
    if (checkCmdLineFlag(argc, (const char **)argv, "v")) {
        verbose = true;
    }

    if (checkCmdLineFlag(argc, (const char **)argv, "num_items")) {
        num_items = getCmdLineArgumentInt(argc, (const char **)argv, "num_items");

        if (num_items < 1) {
            std::cerr << "ERROR: num_items has to be greater than 1" << std::endl;
            exit(EXIT_FAILURE);
        }
    }

    // Find/set device and get device properties
    int            device = -1;
    cudaDeviceProp deviceProp;
    device = findCudaDevice(argc, (const char **)argv);
    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, device));

    if (!(deviceProp.major > 3 || (deviceProp.major == 3 && deviceProp.minor >= 5))) {
        printf("GPU %d - %s  does not support CUDA Dynamic Parallelism\n Exiting.", device, deviceProp.name);
        exit(EXIT_WAIVED);
    }

    // Create input data
    unsigned int *h_data = 0;
    unsigned int *d_data = 0;

    // Allocate CPU memory and initialize data.
    std::cout << "Initializing data:" << std::endl;
    h_data = (unsigned int *)malloc(num_items * sizeof(unsigned int));
    initialize_data(h_data, num_items);

    if (verbose) {
        for (int i = 0; i < num_items; i++)
            std::cout << "Data [" << i << "]: " << h_data[i] << std::endl;
    }

    // Allocate GPU memory.
    // 只申请一份设备数组。递归传递指针和下标，所有交换都原地写回这份数组。
    checkCudaErrors(cudaMalloc((void **)&d_data, num_items * sizeof(unsigned int)));
    checkCudaErrors(cudaMemcpy(d_data, h_data, num_items * sizeof(unsigned int), cudaMemcpyHostToDevice));

    // Execute
    std::cout << "Running quicksort on " << num_items << " elements" << std::endl;
    run_qsort(d_data, num_items);

    // Check result
    std::cout << "Validating results: ";
    // 这里会把结果拷回主机检查。临时校验数组在 check_results 内释放，原始输入与显存由 main 释放。
    check_results(num_items, d_data);

    free(h_data);
    checkCudaErrors(cudaFree(d_data));

    exit(EXIT_SUCCESS);
}

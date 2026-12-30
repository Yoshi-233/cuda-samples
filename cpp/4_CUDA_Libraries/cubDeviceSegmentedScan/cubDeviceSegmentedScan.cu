/* Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

/* This sample demonstrates cub::DeviceSegmentedScan, added in CCCL 3.3.
 * Two operations are shown: ExclusiveSegmentedSum across three independent
 * segments, and InclusiveSegmentedScan with a custom binary operator
 * (running maximum via cuda::maximum<>). Each is verified against a
 * host reference implementation.
 */

/* Includes, system */
#include <algorithm>
#include <limits>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

/* Includes, cuda */
#include <cuda_runtime.h>
#include <helper_cuda.h>

// 阅读顺序：先从 main 看两个测试，再按同一个下标对照 GPU 调用和 host_ 开头的 CPU 参考。
// 同目录 cubDeviceSegmentedScan.html 可移动两条分界线。选中下标 6，再把第二条边界从 5 移到 6。
/* Includes, cccl */
#include <cub/device/device_segmented_scan.cuh>
#include <cuda/functional>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

template <typename T>
static void print_vec(const char *label, const std::vector<T> &v)
{
    printf("  %-24s{", label);
    for (size_t i = 0; i < v.size(); ++i)
        printf(" %d", static_cast<int>(v[i]));
    printf(" }\n");
}

// Exclusive 的“排他”针对当前位置。每段重新从 0 开始，只输出本段中排在自己之前的和。
static std::vector<int> host_exclusive_segmented_sum(const std::vector<int> &input, const std::vector<size_t> &offsets)
{
    std::vector<int> out(input.size(), 0);
    // 长度为 4 的边界表可以取 3 对相邻下标。用半开区间 [begin, end)，下一段恰好从 end 开始。
    for (size_t s = 0; s + 1 < offsets.size(); ++s) {
        // running 在外层循环里清零。移到循环外就会把前一段的总和带进下一段。
        int running = 0;
        for (size_t i = offsets[s]; i < offsets[s + 1]; ++i) {
            // 末段输入为 6、7、8。先写 0 再加 6，接着写 6 再加 7，最后写 13 再加 8。
            // 处理完的总和为 21，最后一个输出却是 13。若这些数是分块产生的候选框数，
            // 最后一块从位置 13 起写 8 项，占用 [13,21)。多帧共用缓冲区时还应加上本帧的基址。
            out[i] = running;
            running += input[i];
        }
    }
    return out;
}

// Inclusive 的“包含”表示先合并当前位置的输入，再写结果。这里合并操作也从加法换成了最大值。
static std::vector<int> host_inclusive_segmented_max(const std::vector<int> &input, const std::vector<size_t> &offsets)
{
    std::vector<int> out(input.size(), 0);
    for (size_t s = 0; s + 1 < offsets.size(); ++s) {
        // 每段用 int 最小值作为比较起点。如果用 0，段首为 -5、-2 时会错误地输出 0、0。
        int running = std::numeric_limits<int>::min();
        for (size_t i = offsets[s]; i < offsets[s + 1]; ++i) {
            // 例如区间 [3,5) 的输入为 5、2。第一次先得到 5，下一次 max(5,2) 仍为 5。
            running = std::max(running, input[i]);
            out[i]  = running;
        }
    }
    return out;
}

static bool run_exclusive_segmented_sum()
{
    /* 3 segments: [1,2,3] [4,5] [6,7,8] -> [0,1,3] [0,4] [0,6,13]. */
    // 三个 device_vector 都管理设备存储。d_offsets 存的是元素下标，单位与 d_in 的下标一致。
    thrust::device_vector<int>    d_in      = {1, 2, 3, 4, 5, 6, 7, 8};
    thrust::device_vector<size_t> d_offsets = {0, 3, 5, 8};
    thrust::device_vector<int>    d_out(d_in.size());

    // 两个迭代器从同一张表的相邻位置开始读取。+1 让起点向后跨过一个 size_t，表中数值保持不变。
    // 段 s                0       1       2
    // begin_offsets[s]   0       3       5
    // end_offsets[s]     3       5       8
    // 有效下标           0～2    3～4    5～7
    // 末尾的 8 仅用作右边界。num_segments 应传 3，传 4 会让 end_offsets[3] 读到表外。
    const auto num_segments  = d_offsets.size() - 1;
    auto       begin_offsets = d_offsets.begin();
    auto       end_offsets   = d_offsets.begin() + 1;

    // 第一次调用的 nullptr 占用的是工作空间指针的位置。CUB 通过 temp_bytes 回填所需字节数。
    size_t temp_bytes = 0;
    checkCudaErrors(cub::DeviceSegmentedScan::ExclusiveSegmentedSum(
        nullptr, temp_bytes, d_in.begin(), d_out.begin(), begin_offsets, end_offsets, num_segments));
    // char 占 1 字节，元素数直接采用查询结果。T400、CCCL 3.3.3 上两项测试各查到 1 字节，
    // 这不代表块内只用了 1 字节共享内存。这里只统计调用方需要准备的全局临时空间。
    thrust::device_vector<char> temp(temp_bytes);
    // 第二次传入设备地址。后面依次为容量、输入和输出的起点、各段起点和终点的迭代器、段数。
    // 这组输入用每段独立的加法前缀，初值为 0。每段可并行计算，不要求像 CPU 那样逐项串行相加。
    checkCudaErrors(cub::DeviceSegmentedScan::ExclusiveSegmentedSum(thrust::raw_pointer_cast(temp.data()),
                                                                    temp_bytes,
                                                                    d_in.begin(),
                                                                    d_out.begin(),
                                                                    begin_offsets,
                                                                    end_offsets,
                                                                    num_segments));
    // CPU 等当前设备此前提交的工作完成后再读回。局部向量离开函数时释放，临时空间能覆盖整个运算。
    checkCudaErrors(cudaDeviceSynchronize());

    // 分别把输入、边界和 GPU 结果复制到主机。独立跑一次串行参考，比较所有位置，不能只比较每段的末项。
    std::vector<int>    h_in(d_in.begin(), d_in.end());
    std::vector<size_t> h_off(d_offsets.begin(), d_offsets.end());
    std::vector<int>    got(d_out.begin(), d_out.end());
    std::vector<int>    expected = host_exclusive_segmented_sum(h_in, h_off);

    printf("cub::DeviceSegmentedScan::ExclusiveSegmentedSum\n");
    print_vec("input:", h_in);
    printf("  %-24s{", "offsets:");
    for (auto o : h_off)
        printf(" %zu", o);
    printf(" }\n");
    print_vec("got:", got);
    print_vec("expected:", expected);
    // 结果为 {0,1,3, 0,4, 0,6,13}。注意下标 3 和 5 都回到了 0。
    const bool ok = got == expected;
    printf("  %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool run_inclusive_segmented_max()
{
    /* Same three segments, but compute running max per segment. */
    // 保留同一份分段方案，换成另一组输入，便于看出遇到较小元素时 running max 会维持不变。
    thrust::device_vector<int>    d_in      = {3, 1, 4, 5, 2, 9, 7, 8};
    thrust::device_vector<size_t> d_offsets = {0, 3, 5, 8};
    thrust::device_vector<int>    d_out(d_in.size());

    const auto num_segments  = d_offsets.size() - 1;
    auto       begin_offsets = d_offsets.begin();
    auto       end_offsets   = d_offsets.begin() + 1;

    // max_op 决定两个局部结果怎样合并。最大值满足结合律，适合把长段分给多个线程处理后再合并。
    // GPU 这一重载从每段第一个有效元素开始，调用处不用另外传 CPU 参考里的最小整数。
    auto max_op = [] __host__ __device__(int a, int b) -> int { return cuda::maximum<>{}(a, b); };

    // 这里要对新操作重新查询。实际工作中若想复用缓冲区，应取各次查询的最大值，并避免同时占用。
    size_t temp_bytes = 0;
    checkCudaErrors(cub::DeviceSegmentedScan::InclusiveSegmentedScan(
        nullptr, temp_bytes, d_in.begin(), d_out.begin(), begin_offsets, end_offsets, num_segments, max_op));
    thrust::device_vector<char> temp(temp_bytes);
    // 临时跟踪版中每段一个块，每块 128 个线程。块 2 加载后线程 0 的局部有效值是 {9,7,8}，
    // 扫描后变成 {9,9,9}，由整块协作写回 d_out[5..7]。具体加载和重排分工会随实现或设备变化。
    checkCudaErrors(cub::DeviceSegmentedScan::InclusiveSegmentedScan(thrust::raw_pointer_cast(temp.data()),
                                                                     temp_bytes,
                                                                     d_in.begin(),
                                                                     d_out.begin(),
                                                                     begin_offsets,
                                                                     end_offsets,
                                                                     num_segments,
                                                                     max_op));
    checkCudaErrors(cudaDeviceSynchronize());

    std::vector<int>    h_in(d_in.begin(), d_in.end());
    std::vector<size_t> h_off(d_offsets.begin(), d_offsets.end());
    std::vector<int>    got(d_out.begin(), d_out.end());
    // 原例段首的 5 和 9 恰好也是全局新高。即使把全部输入当一段，最大值输出仍可能完全相同。
    // 对照：把 {0,3,5,8} 改为 {0,3,6,8}，9 归到上一段。下标 6 成为段首，最大值从 9 变为 7。
    // 若第一个求和测试也这样移动边界，同一下标的排他前缀和就从 6 变成 0。
    std::vector<int>    expected = host_inclusive_segmented_max(h_in, h_off);

    printf("cub::DeviceSegmentedScan::InclusiveSegmentedScan (running max)\n");
    print_vec("input:", h_in);
    printf("  %-24s{", "offsets:");
    for (auto o : h_off)
        printf(" %zu", o);
    printf(" }\n");
    print_vec("got:", got);
    print_vec("expected:", expected);
    const bool ok = got == expected;
    printf("  %s\n", ok ? "OK" : "FAIL");
    return ok;
}

int main(int argc, char **argv)
{
    int devID = findCudaDevice(argc, (const char **)argv);
    cudaDeviceProp props;
    checkCudaErrors(cudaGetDeviceProperties(&props, devID));
    printf("Device: %s (Compute Capability %d.%d)\n\n", props.name, props.major, props.minor);

    // 布尔值使用 &= 累积。即使前一次比较返回 false，后一个测试也会执行，便于分别定位差异。
    bool ok = true;
    ok &= run_exclusive_segmented_sum();
    printf("\n");
    ok &= run_inclusive_segmented_max();

    printf("\n%s\n", ok ? "Done" : "FAILED");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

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

/* This sample demonstrates the three device-wide search algorithms
 * introduced in CCCL 3.3: cub::DeviceFind::FindIf for predicate search,
 * and cub::DeviceFind::LowerBound / UpperBound for parallel binary
 * search. Results are verified against std::find_if, std::lower_bound,
 * and std::upper_bound on the host.
 */

/*
 * 阅读顺序从 main 的三个小测试开始。可用同目录 cubDeviceFind.html 切换输入，观察下标。
 *   run_find_if       在任意顺序的输入中找第一个满足条件的位置。
 *   run_lower_bound   在同一个升序表中，分别为多个查询值找插入位置。
 *   run_upper_bound   用一对边界圈出所有重复的元素。
 *
 * 下标从 0 开始。三个接口各有两个结果要看。函数返回 cudaError_t，供 checkCudaErrors
 * 检查调用状态。GPU 把搜索得到的下标写进输出数组。搜索成功执行也可以没有匹配项。
 * 本文件没有手写 <<<...>>>，CUB 在内部选择并启动核函数。CCCL 3.3.3 的入口在
 * cub/cub/device/device_find.cuh，构建时如何选择这套头文件见同目录 CMakeLists.txt。
 */

/* Includes, system */
#include <algorithm>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

/* Includes, cuda */
#include <cuda_runtime.h>
#include <helper_cuda.h>

/* Includes, cccl */
#include <cub/device/device_find.cuh>
#include <cuda/std/functional>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

/* Predicate used with cub::DeviceFind::FindIf. */
// 谓词是一个能像函数一样调用的对象。构造 predicate{9} 后，predicate(10) 就是 10 > 9。
// __host__ __device__ 使这段判断在两端都可用。下方 CPU 对照另用相同条件的 lambda。
struct is_greater_than_t
{
    int threshold;
    __host__ __device__ bool operator()(int value) const { return value > threshold; }
};

static bool run_find_if()
{
    /* Input: 0, 1, ..., 15.  Predicate: value > 9.  Expected index: 10. */
    // 输入是 16 个设备端 int，结果只需一个 int。即使有 6 个值大于 9，也只取最小的命中下标。
    // 这里用主机循环给设备向量逐个赋值，便于观察小数组。大批量连续编号可用 thrust::sequence。
    const int                  num_items = 16;
    thrust::device_vector<int> d_in(num_items);
    for (int i = 0; i < num_items; ++i)
        d_in[i] = i;
    thrust::device_vector<int> d_out(1);
    is_greater_than_t          predicate{9};

    // 第一次调用只查询临时存储的大小。传 nullptr 的是工作空间，输入和输出仍然传有效迭代器。
    // temp_bytes 是主机端的 size_t，CUB 按引用回填字节数。用 -77 预填 d_out[0] 做过对照，
    // 查询结束后仍为 -77，此时不能把输出中的值当成搜索结果。
    size_t temp_bytes = 0;
    checkCudaErrors(
        cub::DeviceFind::FindIf(nullptr, temp_bytes, d_in.begin(), d_out.begin(), predicate, num_items));
    // 在 T400、CCCL 3.3.3 上，这组参数查到 511 字节。该版本为一个位置变量计算空间，
    // 按 256 字节向上取整，再给首地址对齐预留最多 255 字节。换实现时仍应采用查询结果。
    // device_vector<char> 每个元素正好 1 字节，负责在设备上分配这块临时空间。
    thrust::device_vector<char> temp(temp_bytes);
    // 第二次才提交搜索。raw_pointer_cast 取出 temp 的原始设备指针，存储仍归 temp 管理。
    // 后四项分别为输入起点、写入下标的位置、判断条件、输入元素总数。省略流参数即使用默认流。
    // 本次临时跟踪中，块 0 的线程 9 读到 9，条件为假，线程 10 读到 10，条件为真。
    // “第一个”按输入顺序定义。别依赖线程恰好与下标同号，或哪个线程先完成判断。
    checkCudaErrors(cub::DeviceFind::FindIf(thrust::raw_pointer_cast(temp.data()),
                                            temp_bytes,
                                            d_in.begin(),
                                            d_out.begin(),
                                            predicate,
                                            num_items));
    // 主机线程等当前设备此前提交的工作完成，再取结果。temp 必须一直有效到搜索用完它。
    // 连续处理同规模图像时可以把查询、分配放到循环外。同一块空间应在上一次使用结束后再复用。
    checkCudaErrors(cudaDeviceSynchronize());

    // 这里下标和数值碰巧都是 10。换成五块图像的亮度 {48, 212, 75, 240, 50} 就能分清。
    //   条件 > 200，得到下标 1，d_in[1] 才是 212。后面的 240 也命中，但下标更大。
    //   条件 > 250，得到长度 5。用结果取元素前先检查 got < num_items，不能读取 d_in[5]。
    const int got = d_out[0];

    // 把输入复制到主机，在 CPU 上独立查找。迭代器减去 begin() 就是距首元素的个数。
    // 找不到时 host_it 等于 end()，相减得到长度，和 FindIf 的无匹配约定一致。
    thrust::host_vector<int> h_in       = d_in;
    auto                     host_it    = std::find_if(h_in.begin(), h_in.end(),
                                   [&](int v) { return v > predicate.threshold; });
    const int                expected   = static_cast<int>(host_it - h_in.begin());

    printf("cub::DeviceFind::FindIf(value > %d) over [0..%d)\n", predicate.threshold, num_items);
    printf("  got index = %d, expected = %d  %s\n", got, expected, (got == expected ? "OK" : "FAIL"));
    // 退出函数时局部向量自动释放各自管理的存储。不要再对 temp.data() 调用 cudaFree。
    return got == expected;
}

static bool run_lower_bound()
{
    /* Sorted range: [0, 2, 4, 6, 8].  Values to locate: [1, 3, 5, 7]. */
    // d_range 是供所有查询共用的有序表。d_values 是一批独立查询，查询顺序决定输出顺序。
    // 表长是 5，查询有 4 项，故 d_out 也要 4 个位置。每个输出都是 d_range 中的下标。
    thrust::device_vector<int> d_range  = {0, 2, 4, 6, 8};
    thrust::device_vector<int> d_values = {1, 3, 5, 7};
    thrust::device_vector<int> d_out(d_values.size());

    // cuda::std::less{} 对应从小到大排列。LowerBound 找第一个“不小于查询值”的位置。
    // 两对 begin() 和 size() 依次描述有序表、查询数组。长度单位是元素，temp_bytes 单位是字节。
    // 这版 LowerBound 和 UpperBound 内部用 DeviceFor::ForEachN，每个查询与对应输出位置配对。
    // 本例两种边界查询都只要求 1 字节，仍需区分传空指针查大小和传实际指针执行两个步骤。
    size_t temp_bytes = 0;
    checkCudaErrors(cub::DeviceFind::LowerBound(nullptr,
                                                temp_bytes,
                                                d_range.begin(),
                                                static_cast<int>(d_range.size()),
                                                d_values.begin(),
                                                static_cast<int>(d_values.size()),
                                                d_out.begin(),
                                                cuda::std::less{}));
    thrust::device_vector<char> temp(temp_bytes);
    // 跟踪第 3 个查询 d_values[2] = 5。二分查找的候选范围采用左闭右开区间。
    //   [0,5) 读下标 2 的 4，4 < 5，排除下标 0～2。
    //   [3,5) 读下标 4 的 8，8 >= 5，把右边界收至 4。
    //   [3,4) 读下标 3 的 6，6 >= 5，左右边界相遇在 3，写 d_out[2] = 3。
    // 因此查 {1,3,5,7} 输出 {1,2,3,4}。即使没有相等元素，也能得到保持升序的插入位置。
    checkCudaErrors(cub::DeviceFind::LowerBound(thrust::raw_pointer_cast(temp.data()),
                                                temp_bytes,
                                                d_range.begin(),
                                                static_cast<int>(d_range.size()),
                                                d_values.begin(),
                                                static_cast<int>(d_values.size()),
                                                d_out.begin(),
                                                cuda::std::less{}));
    checkCudaErrors(cudaDeviceSynchronize());

    // GPU 一次接收整批查询。下面的 CPU 循环逐项重算，比较同一查询 i 对应的两个下标。
    thrust::host_vector<int> h_range  = d_range;
    thrust::host_vector<int> h_values = d_values;
    thrust::host_vector<int> got      = d_out;
    std::vector<int>         expected(h_values.size());
    for (size_t i = 0; i < h_values.size(); ++i) {
        expected[i] = static_cast<int>(
            std::lower_bound(h_range.begin(), h_range.end(), h_values[i]) - h_range.begin());
    }

    bool ok = true;
    printf("cub::DeviceFind::LowerBound\n");
    printf("  range   = { 0, 2, 4, 6, 8 }\n");
    printf("  values  = { 1, 3, 5, 7 }\n");
    printf("  got     = {");
    for (size_t i = 0; i < got.size(); ++i) {
        printf(" %d", got[i]);
        if (got[i] != expected[i])
            ok = false;
    }
    printf(" }\n  expect  = {");
    for (size_t i = 0; i < expected.size(); ++i)
        printf(" %d", expected[i]);
    printf(" }  %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool run_upper_bound()
{
    /* Range with duplicates so LowerBound and UpperBound differ on values
     * that appear in the range. */
    // 下标         0   1   2   3   4   5   6
    // d_range      0   2   2   4   6   8   end
    // 查 2             LB      UB
    // d_values 中的两个 2 是两次独立的查询。每次都查完整张表，结果都为 [1,3)。
    // d_lb 保存 {1,1}，d_ub 保存 {3,3}。相等的元素在下标 1 和 2，共 3 - 1 = 2 个。
    thrust::device_vector<int> d_range  = {0, 2, 2, 4, 6, 8};
    thrust::device_vector<int> d_values = {2, 2};
    thrust::device_vector<int> d_lb(d_values.size());
    thrust::device_vector<int> d_ub(d_values.size());

    // 下界找第一个 >= 2 的位置。遇到相等项仍需确认左边是否还有更早的 2。
    size_t temp_bytes_lb = 0;
    checkCudaErrors(cub::DeviceFind::LowerBound(nullptr,
                                                temp_bytes_lb,
                                                d_range.begin(),
                                                static_cast<int>(d_range.size()),
                                                d_values.begin(),
                                                static_cast<int>(d_values.size()),
                                                d_lb.begin(),
                                                cuda::std::less{}));
    thrust::device_vector<char> temp_lb(temp_bytes_lb);
    checkCudaErrors(cub::DeviceFind::LowerBound(thrust::raw_pointer_cast(temp_lb.data()),
                                                temp_bytes_lb,
                                                d_range.begin(),
                                                static_cast<int>(d_range.size()),
                                                d_values.begin(),
                                                static_cast<int>(d_values.size()),
                                                d_lb.begin(),
                                                cuda::std::less{}));

    // 上界找第一个 > 2 的位置。遇到相等项继续往右，所以两份 2 都被跨过，指向下标 3 的 4。
    // 查 3 得 [3,3)，查 9 得 [6,6)，两者都表示没有相等项。6 是表长，不能当作元素下标。
    // 查最大值 8 得 [5,6)。即使上界等于表长，也可能有命中。是否命中看下界是否小于上界。
    size_t temp_bytes_ub = 0;
    checkCudaErrors(cub::DeviceFind::UpperBound(nullptr,
                                                temp_bytes_ub,
                                                d_range.begin(),
                                                static_cast<int>(d_range.size()),
                                                d_values.begin(),
                                                static_cast<int>(d_values.size()),
                                                d_ub.begin(),
                                                cuda::std::less{}));
    thrust::device_vector<char> temp_ub(temp_bytes_ub);
    checkCudaErrors(cub::DeviceFind::UpperBound(thrust::raw_pointer_cast(temp_ub.data()),
                                                temp_bytes_ub,
                                                d_range.begin(),
                                                static_cast<int>(d_range.size()),
                                                d_values.begin(),
                                                static_cast<int>(d_values.size()),
                                                d_ub.begin(),
                                                cuda::std::less{}));
    // 两个算法都用默认流，分别写 d_lb 和 d_ub。等两项工作完成后再把两组结果读回主机。
    // 这里各有一份临时空间。若按同一条流顺序执行，也可以按两个查询字节数的较大值准备一份。
    checkCudaErrors(cudaDeviceSynchronize());

    thrust::host_vector<int> h_range  = d_range;
    thrust::host_vector<int> h_values = d_values;
    thrust::host_vector<int> got_lb   = d_lb;
    thrust::host_vector<int> got_ub   = d_ub;
    std::vector<int>         exp_lb(h_values.size());
    std::vector<int>         exp_ub(h_values.size());
    // 相机帧时间戳若按升序存放，取时间区间 [t0,t1) 可以使用 [LB(t0),LB(t1))。
    // 若还要包含所有恰好等于 t1 的帧，右端换成 UB(t1)。两个端点都可直接用作循环边界。
    for (size_t i = 0; i < h_values.size(); ++i) {
        exp_lb[i] =
            static_cast<int>(std::lower_bound(h_range.begin(), h_range.end(), h_values[i]) - h_range.begin());
        exp_ub[i] =
            static_cast<int>(std::upper_bound(h_range.begin(), h_range.end(), h_values[i]) - h_range.begin());
    }

    bool ok = true;
    printf("cub::DeviceFind::UpperBound (with duplicates in range)\n");
    printf("  range   = { 0, 2, 2, 4, 6, 8 }\n");
    printf("  values  = { 2, 2 }\n");
    printf("  lb      = {");
    for (size_t i = 0; i < got_lb.size(); ++i) {
        printf(" %d", got_lb[i]);
        if (got_lb[i] != exp_lb[i])
            ok = false;
    }
    printf(" }  expected = {");
    for (size_t i = 0; i < exp_lb.size(); ++i)
        printf(" %d", exp_lb[i]);
    printf(" }\n  ub      = {");
    for (size_t i = 0; i < got_ub.size(); ++i) {
        printf(" %d", got_ub[i]);
        if (got_ub[i] != exp_ub[i])
            ok = false;
    }
    printf(" }  expected = {");
    for (size_t i = 0; i < exp_ub.size(); ++i)
        printf(" %d", exp_ub[i]);
    printf(" }  %s\n", ok ? "OK" : "FAIL");
    return ok;
}

int main(int argc, char **argv)
{
    int devID = findCudaDevice(argc, (const char **)argv);
    cudaDeviceProp props;
    checkCudaErrors(cudaGetDeviceProperties(&props, devID));
    printf("Device: %s (Compute Capability %d.%d)\n\n", props.name, props.major, props.minor);

    // 三项分别检查条件查找、批量下界、重复值的两个边界。布尔值用 &= 累计校验结果，
    // 即使前面某项对照失败返回 false，后续测试也会被调用。CUDA 调用出错另由 checkCudaErrors 处理。
    bool ok = true;
    ok &= run_find_if();
    printf("\n");
    ok &= run_lower_bound();
    printf("\n");
    ok &= run_upper_bound();

    printf("\n%s\n", ok ? "Done" : "FAILED");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

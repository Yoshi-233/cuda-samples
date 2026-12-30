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

/* This sample demonstrates cub::DeviceTransform in its N-input/M-output
 * form (extended in CCCL 3.3). A single device-wide call reads from
 * N input sequences and writes to M output sequences, driven by a
 * user-provided op that returns a tuple of M values. Two cases are
 * shown: N=3 -> 1 and N=2 -> 2. Results are verified against a host
 * reference.
 */

/* Includes, system */
#include <stdio.h>
#include <stdlib.h>
#include <vector>

/* Includes, cuda */
#include <cuda_runtime.h>
#include <helper_cuda.h>

// 阅读顺序：main 先测试 3 路输入写 1 路输出，再测试 2 路输入写 2 路输出。
// 在同目录 cubDeviceTransform.html 选中一列，比较改成负小数与交换输出迭代器两个实验。
/* Includes, cccl */
#include <cub/device/device_transform.cuh>
#include <cuda/iterator>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

// 上一例 Scan 需要前面的元素，这里每次只用同一列 i。3 → 1 说的是每个位置有几路数据，
// a.size() 才是要处理的位置数。4 个位置各产生一个 int，最后仍有 4 个结果。
static bool run_n_to_one_transform()
{
    /* result[i] = (a[i] + b[i]) * c[i], with c = counting_iterator<int>(100). */
    // 两个设备向量实际存放 int 和 float 数据。组合输入时保留各自的类型和存储位置。
    thrust::device_vector<int>   a        = {0, -2, 5, 3};
    thrust::device_vector<float> b        = {5.2f, 3.1f, -1.1f, 3.0f};
    // 这是按下标生成数值的迭代器。counting[i] 等价于 100 + i，因此依次得到 100、101、102、103。
    // 它不需要第三个设备数组。即使先处理下标 2，也能直接得到 102，无需等待其他线程递增计数器。
    auto                         counting = cuda::counting_iterator<int>{100};
    thrust::device_vector<int>   result(a.size());

    // [] 表示没有捕获外部变量。输入迭代器的顺序决定 x、y、z 来自哪一路。两个执行空间都能调用 op。
    auto op = [] __host__ __device__(int x, float y, int z) -> int {
        // T400 跟踪版里，块 0 的线程 2 取到 (5, -1.1f, 102)。先按 float 运算，乘积约 397.800018，
        // 在 int 可表示的范围内向零截断为 397。若将 b[1] 换成 0.5f，(-2 + 0.5) × 101 = -151.5，得到 -151。
        return static_cast<int>((x + y) * z);
    };

    // 参数依次是输入迭代器元组、输出迭代器、每路处理的元素数、逐元素操作。所有序列都要足够长。
    // 可以按 result[i] = op(a[i], b[i], counting[i]) 理解。每个位置的和只在表达式里用到一次，
    // 无需先写出 a+b 的临时数组再启动一轮乘法。这里直接提交，无需用户先查询工作空间。
    checkCudaErrors(cub::DeviceTransform::Transform(
        cuda::std::tuple{a.begin(), b.begin(), counting}, result.begin(), a.size(), op));
    // Transform 返回 CUDA 状态，计算值已经指定写入 result。省略流参数时使用默认流，此处 CPU 等设备完成。
    checkCudaErrors(cudaDeviceSynchronize());

    // 在主机侧分别接收输入和 GPU 输出。CPU 重新按公式计算，结果为 {520,111,397,618}。
    thrust::host_vector<int>   ha  = a;
    thrust::host_vector<float> hb  = b;
    thrust::host_vector<int>   got = result;
    std::vector<int>           expected(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        // 先把 100+i 转为 int，保持与设备端 z 相同的类型。不要先把 x+y 转成整数，那会提早丢掉小数部分。
        expected[i] = static_cast<int>((ha[i] + hb[i]) * static_cast<int>(100 + i));
    }

    bool ok = true;
    printf("cub::DeviceTransform::Transform (N=3 inputs -> 1 output)\n");
    printf("  result = (a + b) * c with c = counting_iterator(100)\n");
    printf("  got      = {");
    for (size_t i = 0; i < got.size(); ++i) {
        printf(" %d", got[i]);
        if (got[i] != expected[i])
            ok = false;
    }
    printf(" }\n  expected = {");
    for (size_t i = 0; i < expected.size(); ++i)
        printf(" %d", expected[i]);
    printf(" }  %s\n", ok ? "OK" : "FAIL");
    return ok;
}

// 第二个测试换了一组数组。固定 i 看三处元组：输入的两个起点、op 算出的两个值、输出的两个起点。
static bool run_n_to_m_transform()
{
    /* (sum[i], diff[i]) = (a[i] + b[i], a[i] - b[i]) in one pass. */
    // sum 和 diff 分别申请自己的 5 个 int。两个向量独立存在，函数返回时由各自的析构函数释放设备存储。
    thrust::device_vector<int> a = {1, 5, 10, 7, 3};
    thrust::device_vector<int> b = {4, 2, 8, 1, 9};
    thrust::device_vector<int> sum(a.size());
    thrust::device_vector<int> diff(a.size());

    // 同一份输入只取一次，计算两个结果。下标 2 传入 (10,8)，返回临时值 {18,2}。
    auto op = [] __host__ __device__(int x, int y) -> cuda::std::tuple<int, int> {
        return {x + y, x - y};
    };

    // 第一个输入提供 x，第二个提供 y。返回值的第 0 项写给 sum[i]，第 1 项写给 diff[i]。
    // CCCL 3.3.3 内部用 zip_iterator 组合两条输出，同一个下标就能对应两个实际写入位置。
    // 若仅把输出改成 {diff.begin(), sum.begin()}，两路类型依然匹配，但 18 会进 diff[2]，2 会进 sum[2]。
    // 迭代器的顺序决定归属，变量名不参与匹配。同样的模式可同时输出校正后的像素与原像素的饱和标志。
    checkCudaErrors(cub::DeviceTransform::Transform(cuda::std::tuple{a.begin(), b.begin()},
                                                    cuda::std::tuple{sum.begin(), diff.begin()},
                                                    a.size(),
                                                    op));
    checkCudaErrors(cudaDeviceSynchronize());

    // 正常输出 sum = {5,7,18,8,12}，diff = {-3,3,2,6,-6}。这里分别拷回两个数组做独立校验。
    thrust::host_vector<int> ha = a, hb = b, got_sum = sum, got_diff = diff;
    std::vector<int>         exp_sum(a.size()), exp_diff(a.size());
    // 两个核函数的临时跟踪都观察到块 0 有 256 个线程。此处用 i 表示逻辑下标，不能假定所有规模都一线程一项。
    for (size_t i = 0; i < a.size(); ++i) {
        exp_sum[i]  = ha[i] + hb[i];
        exp_diff[i] = ha[i] - hb[i];
    }

    bool ok = true;
    printf("cub::DeviceTransform::Transform (N=2 inputs -> M=2 outputs)\n");
    printf("  op returns cuda::std::tuple{a + b, a - b}\n");
    // 若分别启动加法和减法，两次都读取 a、b，按每个位置估算共读写 6 个 int。
    // 本例按表达式只需读 2 个、写 2 个。逻辑读写量从 24 字节降为 16 字节，实际带宽还与缓存和调度有关。
    printf("  sum  = {");
    for (size_t i = 0; i < got_sum.size(); ++i) {
        printf(" %d", got_sum[i]);
        if (got_sum[i] != exp_sum[i])
            ok = false;
    }
    printf(" }  expected = {");
    for (auto v : exp_sum)
        printf(" %d", v);
    printf(" }\n  diff = {");
    for (size_t i = 0; i < got_diff.size(); ++i) {
        printf(" %d", got_diff[i]);
        if (got_diff[i] != exp_diff[i])
            ok = false;
    }
    printf(" }  expected = {");
    for (auto v : exp_diff)
        printf(" %d", v);
    printf(" }  %s\n", ok ? "OK" : "FAIL");
    return ok;
}

int main(int argc, char **argv)
{
    int devID = findCudaDevice(argc, (const char **)argv);
    cudaDeviceProp props;
    checkCudaErrors(cudaGetDeviceProperties(&props, devID));
    printf("Device: %s (Compute Capability %d.%d)\n\n", props.name, props.major, props.minor);

    // 两次测试相互独立，&= 汇总校验结果。先看一个下标从哪里读、返回什么、落到哪一路，再看整行输出。
    bool ok = true;
    ok &= run_n_to_one_transform();
    printf("\n");
    ok &= run_n_to_m_transform();

    printf("\n%s\n", ok ? "Done" : "FAILED");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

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
 * 建议从下方 main 开始读。这个文件在 CPU 上准备数据和验算，三个核函数都在 simpleVote_kernel.cuh。
 *
 *   测试 1   genVoteTestPattern → VoteAnyKernel1 → checkResultsVoteAnyKernel1
 *   测试 2   复用测试 1 的输入  → VoteAllKernel2 → checkResultsVoteAllKernel2
 *   测试 3   将结果数组清零    → VoteAnyKernel3 → checkResultsVoteAnyKernel3
 *
 * 刚开始可以先把核函数看成一个写数组的步骤。前两项跟着 32、33 号线程走，第三项跟着 50 号走。
 * 核函数通过设备指针写出结果。CPU 拷回数组后，才调用返回 int 错误数的普通 C++ 校验函数。
 * 完整的输入输出表、实际应用和自测题见仓库里的 notes/simpleVoteIntrinsics.md。
 */

// System includes
#include <assert.h>
#include <stdio.h>

// CUDA runtime
#include <cuda_runtime.h>

// helper functions and utilities to work with CUDA
#include <helper_cuda.h>
#include <helper_functions.h>

#ifndef MAX
#define MAX(a, b) (a > b ? a : b)
#endif

static const char *sSDKsample = "[simpleVoteIntrinsics]\0";

////////////////////////////////////////////////////////////////////////////////
// Global types and parameters
////////////////////////////////////////////////////////////////////////////////
// 前两项用 4 个完整 warp 测试四种输入。每个 warp 32 个线程，每次启动一个含 128 个线程的块。
#define VOTE_DATA_GROUP 4

////////////////////////////////////////////////////////////////////////////////
// CUDA Voting Kernel functions
////////////////////////////////////////////////////////////////////////////////
#include "simpleVote_kernel.cuh"

// Generate the test pattern for Tests 1 and 2
/*
 * 在 CPU 上调用 genVoteTestPattern(h_input, 128)。VOTE_PATTERN 指向 h_input 的第一个元素，
 * size 是 unsigned int 的个数。下面四段循环刚好填完 [0, 128)，每 32 个元素对应一个 warp。
 * 读循环时注意右端不包含在内，例如 [32, 64) 包含下标 32～63。
 *
 *   下标            输入举例                             非零个数
 *     0～31         0, 0, 0, 0, ... , 0                      0
 *    32～63         0, 33, 0, 35, ... , 0, 63               16
 *    64～95         64, 0, 66, 0, ... , 94, 0               16
 *    96～127        每个元素都是 0xffffffff                  32
 * 相邻两组混合数据把奇偶位置对调。可以验证只要真假分布相同，换一批线程投真也不影响 any 和 all。
 */
void genVoteTestPattern(unsigned int *VOTE_PATTERN, int size)
{
    // For testing VOTE.Any (all of these threads will return 0)
    // 128 / 4 = 32。第一组全是 0，两个核函数对这组给出的结果也都是 0。
    for (int i = 0; i < size / 4; i++) {
        VOTE_PATTERN[i] = 0x00000000;
    }

    // For testing VOTE.Any (1/2 these threads will return 1)
    /*
     * 2 × 128 / 8 = 32，4 × 128 / 8 = 64。按位与 0x01 只留下最低一位，用它判断奇偶。
     *   i = 32    二进制 00100000 与 00000001 得 0，三目运算符选右边，写入 0。
     *   i = 33    二进制 00100001 与 00000001 得 1，三目运算符选左边，写入 i，也就是 33。
     * 上面英文里的“一半”指输入有一半为真。真正执行 any 后，32～63 号全部得到 1。
     */
    for (int i = 2 * size / 8; i < 4 * size / 8; i++) {
        VOTE_PATTERN[i] = (i & 0x01) ? i : 0;
    }

    // For testing VOTE.all (1/2 of these threads will return 0)
    // [64, 96) 交换三目运算符的两个分支。偶数号写入自身，奇数号写入 0。输入一半为假，all 全部为 0。
    for (int i = 2 * size / 4; i < 3 * size / 4; i++) {
        VOTE_PATTERN[i] = (i & 0x01) ? 0 : i;
    }

    // For testing VOTE.all (all of these threads will return 1)
    // [96, 128) 写入 32 位无符号数 4294967295。它在这里是非零输入，传给核函数投票时按真处理。
    for (int i = 3 * size / 4; i < 4 * size / 4; i++) {
        VOTE_PATTERN[i] = 0xffffffff;
    }
}

/*
 * 先认清两个校验工具的返回约定。它们都可以用于 any 和 all，编号 1、2 分别表示两种期望。
 *   checkErrors1    期望这一段全是 0，所以总和应该为 0。
 *   checkErrors2    期望这一段全是 1，所以 32 个元素的总和应该为 32。
 * 它们检查的是 GPU 写回的 h_result，原始输入 h_input 中的 33、35 等数值不参与这里的求和。
 * 每次调用检查一个 warp，成功返回 0，发现错误返回 1。voteType 仅用于失败时打印测试名。
 */
int checkErrors1(unsigned int *h_result, int start, int end, int warp_size, const char *voteType)
{
    int i, sum = 0;

    for (sum = 0, i = start; i < end; i++) {
        sum += h_result[i];
    }

    // 例如检查 [0, 32)，32 个 0 相加仍是 0。若混入两个 1，sum = 2，会打印这一组的所有值。
    if (sum > 0) {
        printf("\t<%s>[%d - %d] = ", voteType, start, end - 1);

        for (i = start; i < end; i++) {
            printf("%d", h_result[i]);
        }

        printf("%d values FAILED\n", sum);
    }

    // 即使有两个元素错了，(2 > 0) 转为 int 也只返回 1，表示一个区间未通过。
    return (sum > 0);
}

int checkErrors2(unsigned int *h_result, int start, int end, int warp_size, const char *voteType)
{
    int i, sum = 0;

    for (sum = 0, i = start; i < end; i++) {
        sum += h_result[i];
    }

    // 例如测试 1 的 [32, 64) 应有 32 个 1。若其中一个变成 0，sum = 31，与 warp_size = 32 不符。
    // 这利用了本例的 0/1 输出和每段恰好 32 个元素的前提。对一般整数数组，仅看总和无法判断每个值。
    if (sum != warp_size) {
        printf("\t<%s>[%d - %d] = ", voteType, start, end - 1);

        for (i = start; i < end; i++) {
            printf("%d", h_result[i]);
        }

        printf(" - FAILED\n");
    }

    return (sum != warp_size);
}

// Verification code for Kernel #1
int checkResultsVoteAnyKernel1(unsigned int *h_result, int size, int warp_size)
{
    int error_count = 0;

    /*
     * main 传入 size = 128，warp_size = 32。前两项校验用宏和 warp_size 算边界，没有直接用 size。
     * 相邻边界相差 VOTE_DATA_GROUP × warp_size / 4 = 4 × 32 / 4 = 32。
     *
     *   h_result 区间     预期                 调用              sum    返回值
     *   [ 0,  32)         全 0                checkErrors1        0       0
     *   [32,  64)         全 1                checkErrors2       32       0
     *   [64,  96)         全 1                checkErrors2       32       0
     *   [96, 128)         全 1                checkErrors2       32       0
     * 第一个 warp 没有真票，后三个各有至少一张真票。共 96 个 1，校验错误数是 0。
     */
    error_count += checkErrors1(h_result, 0, VOTE_DATA_GROUP * warp_size / 4, warp_size, "Vote.Any");
    error_count += checkErrors2(
        h_result, VOTE_DATA_GROUP * warp_size / 4, 2 * VOTE_DATA_GROUP * warp_size / 4, warp_size, "Vote.Any");
    error_count += checkErrors2(
        h_result, 2 * VOTE_DATA_GROUP * warp_size / 4, 3 * VOTE_DATA_GROUP * warp_size / 4, warp_size, "Vote.Any");
    error_count += checkErrors2(
        h_result, 3 * VOTE_DATA_GROUP * warp_size / 4, 4 * VOTE_DATA_GROUP * warp_size / 4, warp_size, "Vote.Any");

    printf((error_count == 0) ? "\tOK\n" : "\tERROR\n");
    return error_count;
}

// Verification code for Kernel #2
int checkResultsVoteAllKernel2(unsigned int *h_result, int size, int warp_size)
{
    int error_count = 0;

    /*
     * 第二次拷回后，同一个 h_result 中已经是 all 的结果。只有最后一组满足全部输入非零。
     *   [0, 32)、[32, 64)、[64, 96)    都调用 checkErrors1，三个 sum 都是 0。
     *   [96, 128)                     调用 checkErrors2，sum = 32。
     * 特别看 h_result[33]。虽然 h_input[33] = 33，组内却有 h_input[32] = 0。
     * 第一次在下标 33 检查到的是 1，这一次必须是 0。两次的校验都能通过。
     */
    error_count += checkErrors1(h_result, 0, VOTE_DATA_GROUP * warp_size / 4, warp_size, "Vote.All");
    error_count += checkErrors1(
        h_result, VOTE_DATA_GROUP * warp_size / 4, 2 * VOTE_DATA_GROUP * warp_size / 4, warp_size, "Vote.All");
    error_count += checkErrors1(
        h_result, 2 * VOTE_DATA_GROUP * warp_size / 4, 3 * VOTE_DATA_GROUP * warp_size / 4, warp_size, "Vote.All");
    error_count += checkErrors2(
        h_result, 3 * VOTE_DATA_GROUP * warp_size / 4, 4 * VOTE_DATA_GROUP * warp_size / 4, warp_size, "Vote.All");

    printf((error_count == 0) ? "\tOK\n" : "\tERROR\n");
    return error_count;
}

// Verification code for Kernel #3
/*
 * 这里的 size = 96 是线程数，hinfo 有 96 × 3 = 288 个 bool。现在逐个检查元素，每错一格就计一次。
 * GPU 按 i = 3 × tx + 列号 写入。CPU 反过来读，i / 3 能还原线程号，i % 3 决定 switch 走哪一列。
 *
 *   i % 3    内容        哪个线程开始为真    该线程的行首下标    该列首个真值下标
 *     0      any              32                 96              96 + 0 = 96
 *     1      自己的条件       48                144             144 + 1 = 145
 *     2      all              64                192             192 + 2 = 194
 *
 * 为什么下面可以直接比较行首 96、144、192？switch 已经选定列，每次只有对应列才执行比较。
 * 例如 i = 144 走 case 0，i = 145 才走 case 1，两者都属于 48 号线程。
 * 这些阈值对应本例恰好 3 个 warp、判断条件为 tx >= 48 的布局，改测试规模时还需重新推导。
 */
int checkResultsVoteAnyKernel3(bool *hinfo, int size)
{
    int i, error_count = 0;

    for (i = 0; i < size * 3; i++) {
        switch (i % 3) {
        case 0:

            // First warp should be all zeros.
            // 50 号的第 0 列。150 % 3 = 0，150 >= 96 为真，和 hinfo[150] 的 1 一致。
            if (hinfo[i] != (i >= size * 1)) {
                error_count++;
            }

            break;

        case 1:

            // First warp and half of second should be all zeros.
            // 50 号的第 1 列。151 % 3 = 1，151 >= 144 为真，和 hinfo[151] 的 1 一致。
            if (hinfo[i] != (i >= size * 3 / 2)) {
                error_count++;
            }

            break;

        case 2:

            // First two warps should be all zeros.
            // 50 号的第 2 列。152 % 3 = 2，152 >= 192 为假，和 hinfo[152] 的 0 一致。
            if (hinfo[i] != (i >= size * 2)) {
                error_count++;
            }

            break;
        }
    }

    printf((error_count == 0) ? "\tOK\n" : "\tERROR\n");
    return error_count;
}

int main(int argc, char **argv)
{
    /*
     * ① 先看数据往哪走。h_ 由 CPU 读写，d_ 交给 GPU。这里只声明指针，实际分配在下面。
     *    测试 1、2    h_input → d_input → 核函数 → d_result → h_result → CPU 按组求和校验
     *    测试 3       hinfo 清零 → dinfo → 核函数按三列写入 → hinfo → CPU 逐个 bool 校验
     */
    unsigned int *h_input, *h_result;
    unsigned int *d_input, *d_result;

    bool *dinfo = NULL, *hinfo = NULL;
    // 三项测试各有一个计数器，初值都是 0。它们记录结果与预期的差异，CUDA API 的错误由另一套检查处理。
    int   error_count[3] = {0, 0, 0};

    cudaDeviceProp deviceProp;
    int            devID, warp_size = 32;

    printf("%s\n", sSDKsample);

    // This will pick the best possible CUDA capable device
    // findCudaDevice 是 Common/helper_cuda.h 的辅助函数。可用 -device=0 指定设备，也可以交给它选择。
    devID = findCudaDevice(argc, (const char **)argv);

    // cudaGetDeviceProperties 把属性写入 deviceProp。checkCudaErrors 检查调用状态，失败会打印位置并退出。
    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, devID));

    // Statistics about the GPU device
    // 例如 T400 输出 6 个 SM、计算能力 7.5。这是设备信息。下面使用的 warp_size 已在上面设为 32。
    printf("> GPU device has %d Multi-Processors, SM %d.%d compute capabilities\n\n",
           deviceProp.multiProcessorCount,
           deviceProp.major,
           deviceProp.minor);

    /*
     * ② 在主机和设备上各准备一对输入、输出缓冲区，前两项共用。每个数组有 4 × 32 = 128 个 unsigned int。
     *    本例每个 unsigned int 占 4 字节，每个数组占 512 字节。主机共 1024 字节，设备共 1024 字节。
     *    malloc 直接返回主机指针。cudaMalloc 返回状态，通过 &d_input、&d_result 写回设备地址。
     *    这里的 reinterpret_cast<void **> 将指针变量的地址转换成接口接收的类型。
     */
    h_input  = (unsigned int *)malloc(VOTE_DATA_GROUP * warp_size * sizeof(unsigned int));
    h_result = (unsigned int *)malloc(VOTE_DATA_GROUP * warp_size * sizeof(unsigned int));
    checkCudaErrors(
        cudaMalloc(reinterpret_cast<void **>(&d_input), VOTE_DATA_GROUP * warp_size * sizeof(unsigned int)));
    checkCudaErrors(
        cudaMalloc(reinterpret_cast<void **>(&d_result), VOTE_DATA_GROUP * warp_size * sizeof(unsigned int)));
    // 生成函数接收元素个数 128，拷贝接口接收字节数 512。只拷一次输入，两个核函数都只读 d_input。
    genVoteTestPattern(h_input, VOTE_DATA_GROUP * warp_size);
    checkCudaErrors(
        cudaMemcpy(d_input, h_input, VOTE_DATA_GROUP * warp_size * sizeof(unsigned int), cudaMemcpyHostToDevice));

    // Start of Vote Any Test Kernel #1
    // ③ 测试 any。大括号让 gridBlock 和 threadBlock 只在本次启动范围内有效，下一项可以使用相同变量名。
    printf("[VOTE Kernel Test 1/3]\n");
    printf("\tRunning <<Vote.Any>> kernel1 ...\n");
    {
        // CPU 等待之前提交到当前设备的工作完成。这里是示例划分测试的做法，同一流内本来就有执行顺序。
        checkCudaErrors(cudaDeviceSynchronize());
        // dim3 省略 z 时默认为 1。grid 为 (1,1,1)，block 为 (128,1,1)，共 4 个独立投票的 warp。
        dim3 gridBlock(1, 1);
        dim3 threadBlock(VOTE_DATA_GROUP * warp_size, 1);
        // 等价于 VoteAnyKernel1<<<1, 128>>>(d_input, d_result, 128)。最后的 128 是传给核函数的 size。
        VoteAnyKernel1<<<gridBlock, threadBlock>>>(d_input, d_result, VOTE_DATA_GROUP * warp_size);
        // 启动通常相对 CPU 异步。getLastCudaError 调用 cudaGetLastError 检查启动等错误，不等待计算结束。
        getLastCudaError("VoteAnyKernel() execution failed\n");
        // 这次同步等待核函数完成，也能报告执行期间的异步错误。结果是否符合预期还要靠下面的校验。
        checkCudaErrors(cudaDeviceSynchronize());
    }
    // 把 512 字节拷回主机。h_result[0..31] 都是 0，h_result[32..127] 都是 1。
    checkCudaErrors(
        cudaMemcpy(h_result, d_result, VOTE_DATA_GROUP * warp_size * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    // 四段分别求和得到 0、32、32、32。校验函数打印 OK 并返回 0，error_count[0] 仍为 0。
    error_count[0] += checkResultsVoteAnyKernel1(h_result, VOTE_DATA_GROUP * warp_size, warp_size);

    // Start of Vote All Test Kernel #2
    /*
     * ④ 测试 all。第一次的 h_result 已经校验完，d_input 保留着原始输入。
     *    第二个核函数为每个下标写入一个新结果，所以可以直接覆盖 d_result，无需事先清零。
     *    如果还想逐项比较两次输出，需要在第二次拷回之前保存第一次的 h_result。
     */
    printf("\n[VOTE Kernel Test 2/3]\n");
    printf("\tRunning <<Vote.All>> kernel2 ...\n");
    {
        checkCudaErrors(cudaDeviceSynchronize());
        dim3 gridBlock(1, 1);
        dim3 threadBlock(VOTE_DATA_GROUP * warp_size, 1);
        VoteAllKernel2<<<gridBlock, threadBlock>>>(d_input, d_result, VOTE_DATA_GROUP * warp_size);
        getLastCudaError("VoteAllKernel() execution failed\n");
        checkCudaErrors(cudaDeviceSynchronize());
    }
    checkCudaErrors(
        cudaMemcpy(h_result, d_result, VOTE_DATA_GROUP * warp_size * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    // 现在 h_result[0..95] 都是 0，h_result[96..127] 都是 1。四段的和为 0、0、0、32，校验返回 0。
    error_count[1] += checkResultsVoteAllKernel2(h_result, VOTE_DATA_GROUP * warp_size, warp_size);

    // Second Vote Kernel Test #3 (both Any/All)
    /*
     * ⑤ 同时看 any、当前线程自己的条件、all。第三次不再读取 d_input，条件来自线程编号 tx >= 48。
     *    32 线程/warp × 3 个 warp × 每线程 3 个 bool = 288 个 bool，线程编号只有 0～95。
     *    calloc(元素数, 每个元素的字节数) 将主机缓冲区清零，cudaMemcpy 再把零拷到显存。
     *    这一步很关键。核函数只在 all 为真时写第三列，其他行的第三列必须预先为 false。
     *    这里保留原样例的写法。实际开发中还应检查这些分配和拷贝的返回值。
     */
    hinfo = reinterpret_cast<bool *>(calloc(warp_size * 3 * 3, sizeof(bool)));
    cudaMalloc(reinterpret_cast<void **>(&dinfo), warp_size * 3 * 3 * sizeof(bool));
    cudaMemcpy(dinfo, hinfo, warp_size * 3 * 3 * sizeof(bool), cudaMemcpyHostToDevice);

    printf("\n[VOTE Kernel Test 3/3]\n");
    printf("\tRunning <<Vote.Any>> kernel3 ...\n");
    {
        checkCudaErrors(cudaDeviceSynchronize());
        // <<<1, 96>>> 指定启动规模。圆括号里的第二个参数传 32，供核函数算出阈值 32 × 3 / 2 = 48。
        VoteAnyKernel3<<<1, warp_size * 3>>>(dinfo, warp_size);
        checkCudaErrors(cudaDeviceSynchronize());
    }

    // 每三个相邻元素属于一个线程。32 号对应 [1,0,0]，50 号对应 [1,1,0]，64 号对应 [1,1,1]。
    cudaMemcpy(hinfo, dinfo, warp_size * 3 * 3 * sizeof(bool), cudaMemcpyDeviceToHost);

    // 这里传线程数 96，函数内部会再乘 3 检查 288 个元素。若误传 288 就会越界。
    error_count[2] = checkResultsVoteAnyKernel3(hinfo, warp_size * 3);

    // Now free these resources for Test #1,2
    // ⑥ cudaMalloc 配 cudaFree，malloc 和 calloc 配 free。测试 1、2 共用的缓冲区各释放一次。
    checkCudaErrors(cudaFree(d_input));
    checkCudaErrors(cudaFree(d_result));
    free(h_input);
    free(h_result);

    // Free resources from Test #3
    free(hinfo);
    cudaFree(dinfo);

    printf("\tShutting down...\n");

    // 每项校验各打印一次 OK 或 ERROR。三项都通过时 error_count = {0, 0, 0}，进程向系统返回成功。
    return (error_count[0] == 0 && error_count[1] == 0 && error_count[2] == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}

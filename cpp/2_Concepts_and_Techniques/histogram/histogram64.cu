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

#include <assert.h>
#include <cooperative_groups.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace cg = cooperative_groups;
#include <helper_cuda.h>

#include "histogram_common.h"

/*
 * 入口在文件末尾的 histogram64。先看它怎样选择块数，再跟 histogram64Kernel 和 mergeHistogram64Kernel。
 * 每个阶段都按相同的桶号合并，桶号 b 代表输入字节 4b、4b+1、4b+2、4b+3。
 *
 * 下面跟踪默认输入中的桶 14，即值 56～59。用同目录的 histogram.html 可以逐步核对。
 *   块 0 的 T0 首次读入 16 个字节       59、57 各命中一次，自己的字节计数器为 2。
 *   T0 走完整个跨步循环                 其余 14 次读取又命中 5 次，计数器为 7。
 *   块 0 的 T14 合并 64 个线程的计数    d_PartialHistograms[14] = 247。
 *   第二个核函数的块 14 合并 4370 张表   d_Histogram[14] = 1047900。
 * 这些值来自本机 srand(2009) 生成的 64 MiB 数据。换 rand 实现可能改变频数，地址计算规则不变。
 */

////////////////////////////////////////////////////////////////////////////////
// GPU-specific common definitions
////////////////////////////////////////////////////////////////////////////////
// Data type used for input data fetches
// 一个 uint4 由四个 32 位无符号整数组成。每个分量装 4 个字节，所以一次取回 16 个输入样本。
typedef uint4 data_t;

// May change on future hardware, so better parametrize the code
#define SHARED_MEMORY_BANKS 16

////////////////////////////////////////////////////////////////////////////////
// Main computation pass: compute gridDim.x partial histograms
////////////////////////////////////////////////////////////////////////////////
// Count a byte into shared-memory storage
inline __device__ void addByte(uchar *s_ThreadBase, uint data)
{
    // 到这里 data 已是桶号 0～63。s_ThreadBase 已经包含当前线程在桶内的偏移 threadPos。
    // 完整字节下标 = 桶号 × 64 + threadPos。每个桶有 64 个独立计数器，各线程只改自己的那一格。
    // 即使两个线程同时收到 59，它们也写不同字节，因此这里可以直接 ++。计数阶段结束后才合并。
    s_ThreadBase[UMUL(data, HISTOGRAM64_THREADBLOCK_SIZE)]++;
}

// Count four bytes of a word
inline __device__ void addWord(uchar *s_ThreadBase, uint data)
{
    // Only higher 6 bits of each byte matter, as this is a 64-bin histogram
    // 第 k 个字节先右移 8k + 2 位，再与 0x3F 做按位与。每个字节都贡献一次，只保留高 6 位作桶号。
    // 例如 data.x = 0xB57E153B。低字节 0x3B = 59，59 >> 2 = 14。四次分别更新桶 14、5、31、45。
    addByte(s_ThreadBase, (data >> 2) & 0x3FU);
    addByte(s_ThreadBase, (data >> 10) & 0x3FU);
    addByte(s_ThreadBase, (data >> 18) & 0x3FU);
    addByte(s_ThreadBase, (data >> 26) & 0x3FU);
}

__global__ void histogram64Kernel(uint *d_PartialHistograms, data_t *d_Data, uint dataCount)
{
    // Handle to thread block group
    // cta 代表当前块的 64 个线程。下面两次 cg::sync(cta) 都只同步这个块。
    cg::thread_block cta = cg::this_thread_block();
    // Encode thread index in order to avoid bank conflicts in s_Hist[] access:
    // each group of SHARED_MEMORY_BANKS threads accesses consecutive shared
    // memory banks
    // and the same bytes [0..3] within the banks
    // Because of this permutation block size should be a multiple of 4 *
    // SHARED_MEMORY_BANKS
    /*
     * 统计时每个线程只改自己的计数器，合并时每个线程读一整桶。把共享数组想成 64 行 × 64 列，每行对应一个桶，
     * 行内 64 个字节重排后仍一一对应 64 个线程。threadPos 决定当前线程使用一行里的哪一个字节。
     *
     * 代入 SHARED_MEMORY_BANKS=16，令 t = threadIdx.x，范围为 0～63。
     *   t & ~63         这六位以外全是 0，所以第一项恒为 0。
     *   (t & 15) << 2   低 4 位选一行内的第几个 32 位字，乘 4 得到该字的起始字节。
     *   (t & 48) >> 4   第 4、5 位移到最低位，选这个字里的第 0～3 个字节。
     * 合起来等于 (t % 16) × 4 + t / 16。例如 T37 的二进制为 10 0101，重排成 0101 10，即 22。
     *
     *   线程           T0   T1   T15   T16   T32   T37   T48   T63
     *   threadPos       0    4    60     1     2    22     3    63
     *   桶 14 字节号  896  900   956   897   898   918   899   959
     *
     * 例如 T0～T15 在同一桶内依次使用 16 个相邻字的第 0 字节，T16～T31 使用各字的第 1 字节。
     * 原例按 16 个 Bank 排列。T400 有 32 个 Bank，假设首字位于 Bank 0，可用 (字节号 / 4) % 32
     * 推算 Bank 号。是否发生冲突还要看同一个 warp 同一条访存指令访问的字地址。
     */
    const uint threadPos = ((threadIdx.x & ~(SHARED_MEMORY_BANKS * 4 - 1)) << 0)
                         | ((threadIdx.x & (SHARED_MEMORY_BANKS - 1)) << 2)
                         | ((threadIdx.x & (SHARED_MEMORY_BANKS * 3)) >> 4);

    // Per-thread histogram storage
    // 每块共 4096 字节。每个线程逻辑上拥有 64 个计数器，相邻两个桶的计数器在内存中相距 64 字节。
    // 例如 T37 的基址是 s_Hist + 22，桶 0、1、14 对应 s_Hist[22]、[86]、[918]。
    __shared__ uchar s_Hist[HISTOGRAM64_THREADBLOCK_SIZE * HISTOGRAM64_BIN_COUNT];
    uchar           *s_ThreadBase = s_Hist + threadPos;

// Initialize shared memory (writing 32-bit words)
    // 清零时改为按 uint 寻址，64 个线程每轮各写 4 字节，16 轮刚好覆盖 4096 字节。
    // 例如 T0 依次清零第 0、64、128、…、960 号 uint。此时同一个线程清的字节可以属于别的线程。
#pragma unroll

    for (uint i = 0; i < (HISTOGRAM64_BIN_COUNT / 4); i++) {
        ((uint *)s_Hist)[threadIdx.x + i * HISTOGRAM64_THREADBLOCK_SIZE] = 0;
    }

    // Read data from global memory and submit to the shared-memory histogram
    // Since histogram counters are byte-sized, every single thread can't do more
    // than 255 submission
    // 第一次同步让全块清零结束后才开始计数，避免一个线程的清零覆盖其他线程刚加的 1。
    cg::sync(cta);

    /*
     * pos 和 dataCount 的单位都是 uint4。pos 初值是全局线程号，每轮加整个网格的线程数。
     * 默认有 4194304 个 uint4，步长为 4370 × 64 = 279680 个 uint4，即 4474880 字节。
     * 块 0 的 T0 先读下标 0，随后读 279680、559360、…、3915520，共 15 次。
     * 一旦 pos >= dataCount 就退出读取循环，仍然要参加后面的块同步。
     *
     * 以 T0 的第一轮为例，按字节列出四个分量，最后一列是每次 addWord 完成后的 s_Hist[896]。
     *     x   59、 21、126、181     1     命中 59
     *     y  165、211、 57、169     2     命中 57
     *     z  234、141、 30、189     2
     *     w   76、112、243、213     2
     * 后续按相同的步长继续读取。本机输入在第 4、5、6、8、11 轮各再命中一次，轮次从 0 开始。
     */
    for (uint pos = UMAD(blockIdx.x, blockDim.x, threadIdx.x); pos < dataCount; pos += UMUL(blockDim.x, gridDim.x)) {
        data_t data = d_Data[pos];
        addWord(s_ThreadBase, data.x);
        addWord(s_ThreadBase, data.y);
        addWord(s_ThreadBase, data.z);
        addWord(s_ThreadBase, data.w);
    }

    // Accumulate per-thread histograms into per-block and write to global memory
    // 第二次同步等全块完成计数。此后每个线程都会读取由其他线程写入的计数器。
    // 同一个 T14 此前负责自己的 64 个桶，现在负责合并所有线程的第 14 号桶。
    cg::sync(cta);

    if (threadIdx.x < HISTOGRAM64_BIN_COUNT) {
        // s_HistBase 指向整行开头。T14 的行基址是 s_Hist + 14 × 64，即 s_Hist + 896。
        uchar *s_HistBase = s_Hist + UMUL(threadIdx.x, HISTOGRAM64_THREADBLOCK_SIZE);

        // 线程从各自不同的 4 字节组起读。用 uint 累加，整块最多有 64 × 240 = 15360 次贡献。
        // T14 从 4 × (14 & 15) = 56 开始。T0 和 T16 的起始偏移相同，但它们读的是各自不同的桶。
        uint sum = 0;
        uint pos = 4 * (threadIdx.x & (SHARED_MEMORY_BANKS - 1));

#pragma unroll

        // 64 是 2 的幂，(pos + 4) & 63 等价于 (pos + 4) % 64。
        // T14 读偏移 56～59、60～63、0～3、…、52～55。16 轮恰好访问全部 64 格，每格一次。
        // 块 0 的首组 5 + 1 + 3 + 3 = 12。第三组读到偏移 0 时才加上 T0 的 7。
        for (uint i = 0; i < (HISTOGRAM64_THREADBLOCK_SIZE / 4); i++) {
            sum += s_HistBase[pos + 0] + s_HistBase[pos + 1] + s_HistBase[pos + 2] + s_HistBase[pos + 3];
            pos = (pos + 4) & (HISTOGRAM64_THREADBLOCK_SIZE - 1);
        }

        // 显存里的二维表按 [块号][桶号] 展开。块 0 的 T14 写下标 14 的 247，块 1 的 T14 写下标 78 的 210。
        // 各块各写自己的行，块内每个桶也只有一个写入者。全部行写好后由下一个核函数合并。
        d_PartialHistograms[blockIdx.x * HISTOGRAM64_BIN_COUNT + threadIdx.x] = sum;
    }
}

////////////////////////////////////////////////////////////////////////////////
// Merge histogram64() output
// Run one threadblock per bin; each threadbock adds up the same bin counter
// from every partial histogram. Reads are uncoalesced, but mergeHistogram64
// takes only a fraction of total processing time
////////////////////////////////////////////////////////////////////////////////
#define MERGE_THREADBLOCK_SIZE 256

__global__ void mergeHistogram64Kernel(uint *d_Histogram, uint *d_PartialHistograms, uint histogramCount)
{
    // 这里的 blockIdx.x 已切换为桶号。启动 64 个块，每个块的 256 个线程共同求一个桶的总次数。
    // 例如块 14 只读上一阶段每行的第 14 项。data 暂存 256 个 uint，每块 1024 字节。
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    __shared__ uint  data[MERGE_THREADBLOCK_SIZE];

    uint sum = 0;

    // 先在线程内部合并间隔 256 行的贡献。4370 = 17 × 256 + 18，所以 T0～T17 各读 18 项，其他线程读 17 项。
    // 块 14 的 T0 读局部表的行 0、256、512、…、4352，首项下标 14，第二项下标 16398。
    // 同一轮相邻线程读的行相邻，显存地址相距 64 个 uint，即 256 字节。
    for (uint i = threadIdx.x; i < histogramCount; i += MERGE_THREADBLOCK_SIZE) {
        sum += d_PartialHistograms[blockIdx.x + i * HISTOGRAM64_BIN_COUNT];
    }

    data[threadIdx.x] = sum;

    // 复习 reduction 的对半归约。第一次同步等 256 个线程填好 data，后续同步等上一轮写完。
    // 即使某线程这一轮不用做加法，也要和本块其他线程一起到达下一轮的 cg::sync。
    // 根据本机输入重放块 14 的 data[0]，可在 histogram.html 中逐轮核对。
    //   stride     初始     128      64      32      16       8       4       2        1
    //   data[0]    4167    8293   16448   32784   65546  131650  261931  523912  1047900
    for (uint stride = MERGE_THREADBLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        cg::sync(cta);

        if (threadIdx.x < stride) {
            data[threadIdx.x] += data[threadIdx.x + stride];
        }
    }

    // 最后一轮只有 T0 更新 data[0]，随后仍由 T0 写出，不再需要其他线程读取它。
    if (threadIdx.x == 0) {
        d_Histogram[blockIdx.x] = data[0];
    }
}

////////////////////////////////////////////////////////////////////////////////
// CPU interface to GPU histogram calculator
////////////////////////////////////////////////////////////////////////////////
// histogram64kernel() intermediate results buffer
// MAX_PARTIAL_HISTOGRAM64_COUNT == 32768 and HISTOGRAM64_THREADBLOCK_SIZE == 64
// amounts to max. 480MB of input data
// 预留 32768 行 × 64 个桶 × 4 字节 = 8388608 字节，即 8 MiB 中间显存。
// 每行最多对应 15360 个输入字节，所以输入上限为 32768 × 15360 = 503316480 字节，即 480 MiB。
// 这是当前固定容量的限制。默认只用前 4370 行，后续归约按实际行数读取，不会把剩余空间算进去。
static const uint MAX_PARTIAL_HISTOGRAM64_COUNT = 32768;
// 文件内的 static 指针与 histogram256.cu 中的同名指针彼此独立。多次调用复用这块中间显存。
static uint      *d_PartialHistograms;

// Internal memory allocation
extern "C" void initHistogram64(void)
{
    // 断言检查线程数是否满足上面的字节重排约束。每次运行第一阶段都会覆盖本次需要的所有行。
    assert(HISTOGRAM64_THREADBLOCK_SIZE % (4 * SHARED_MEMORY_BANKS) == 0);
    checkCudaErrors(cudaMalloc((void **)&d_PartialHistograms,
                               MAX_PARTIAL_HISTOGRAM64_COUNT * HISTOGRAM64_BIN_COUNT * sizeof(uint)));
}

// Internal memory deallocation
// main 在计时、回读和比较完成后调用一次。输入 d_Data 与最终输出 d_Histogram 留给 main 管理。
extern "C" void closeHistogram64(void) { checkCudaErrors(cudaFree(d_PartialHistograms)); }

// Round a / b to nearest higher integer value
inline uint iDivUp(uint a, uint b) { return (a % b != 0) ? (a / b + 1) : (a / b); }

// Snap a to nearest lower multiple of b
inline uint iSnapDown(uint a, uint b) { return a - a % b; }

extern "C" void histogram64(uint *d_Histogram, void *d_Data, uint byteCount)
{
    /*
     * 为什么同时向下、向上取整？
     *   ① 每个局部计数器是 uchar，最大为 255。最坏情况下，一个线程读到的所有字节都落在同一个桶。
     *   ② 一次读一个 uint4，共 16 字节。iSnapDown(255,16) = 255 - 15 = 240，
     *      所以每个线程最多读 15 轮。第 16 轮可能把同一计数器加到 256 而回绕。
     *   ③ 一个块最多负责 64 × 240 = 15360 字节。默认字节数 = 4369 × 15360 + 1024，
     *      iDivUp 向上取整得到 4370 个块。内核按全网格步长分配任务，实际每线程读 14 或 15 轮。
     */
    const uint histogramCount = iDivUp(byteCount, HISTOGRAM64_THREADBLOCK_SIZE * iSnapDown(255, sizeof(data_t)));

    // 前者要求恰好能分成完整 uint4，后者要求局部表数量不超过预留行数。
    // 原例只用 assert 检查，定义 NDEBUG 时两条检查会被移除。main 的默认数据量满足两项约束。
    assert(byteCount % sizeof(data_t) == 0);
    assert(histogramCount <= MAX_PARTIAL_HISTOGRAM64_COUNT);

    // 默认第一遍 <<<4370, 64>>>，第三个函数参数传 67108864 / 16 = 4194304 个 uint4。
    histogram64Kernel<<<histogramCount, HISTOGRAM64_THREADBLOCK_SIZE>>>(
        d_PartialHistograms, (data_t *)d_Data, byteCount / sizeof(data_t));
    getLastCudaError("histogram64Kernel() execution failed\n");

    // 第二遍 <<<64, 256>>>。两个核函数都在同一默认流，第二遍会等第一遍结束，能看到全部局部表。
    // getLastCudaError 检查启动错误。CPU 等待实际计算完成和读取输出的位置在 main.cpp。
    mergeHistogram64Kernel<<<HISTOGRAM64_BIN_COUNT, MERGE_THREADBLOCK_SIZE>>>(
        d_Histogram, d_PartialHistograms, histogramCount);
    getLastCudaError("mergeHistogram64() execution failed\n");
}

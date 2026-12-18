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

namespace cg = cooperative_groups;
#include <helper_cuda.h>

#include "scan_common.h"

/**
 * 阅读顺序（同目录 scan.html 可逐步演算，所有下标从 0 开始）
 *   1. 先看 scan1Inclusive 在四线程组中的两轮读写，再看 scan1Exclusive 为什么减去 idata。
 *   2. scan4Inclusive 先在各线程内部求和，再用上一步给每个线程找起点。scan4Exclusive 交回四个结果。
 *   3. scanExclusiveShared 把每线程四项写回。短数组到此结束，长数组还需要下面两个核函数。
 *   4. scanExclusiveShared2 求每个块的起点，uniformUpdate 把起点加回。主机启动代码在文件末尾。
 *
 * 贯穿全例的等式。某项的排他前缀和 = 本线程内它前面的和 + 本块同一数组中前面线程的和
 *                                  + 同一数组中前面所有块的和。遇到下一个独立数组就从 0 重新计算。
 */
// All three kernels run 512 threads per workgroup
// Must be a power of two
// 上面的 512 是旧注释。当前三个核函数均为每块 256 个线程。第一、三步每线程读写一个 uint4，
// 因此每块覆盖 256 × 4 = 1024 个 uint。第二步每线程处理一个块和，单位发生了变化。
#define THREADBLOCK_SIZE 256

////////////////////////////////////////////////////////////////////////////////
// Basic scan codelets
////////////////////////////////////////////////////////////////////////////////
// Naive inclusive scan: O(N * log2(N)) operations
// Allocate 2 * 'size' local memory, initialize the first half
// with 'size' zeros avoiding if(pos >= offset) condition evaluation
// and saving instructions
/**
 * 块内的标量前缀和。idata 是本线程带来的一个值，s_Data 指向本块共享内存，cta 代表整个线程块。
 * size 在这里表示每个独立扫描组的线程数。一个块可以同时处理多组，彼此的部分和不能串到下一组。
 * 返回值包含当前线程的输入。对照 reduction，扫描要为每个位置保留结果。
 *
 * 给四个相邻线程分别传入 1、2、3、4，size = 4。每轮都读取上一轮的值，下面每列对应一个线程。
 *                         T0   T1   T2   T3
 *   原始输入               1    2    3    4
 *   offset = 1            1    3    5    7    T2 读 3 和 2，得到 5
 *   offset = 2            1    3    6   10    T2 读 5 和 1，得到 6
 *   减去自身（排他）       0    1    3    6    在 scan1Exclusive 中完成
 *
 * 这组小数用于单独理解本函数。真正从 scan4Inclusive 调用时，每个 idata 已经是四项之和。
 */
inline __device__ uint scan1Inclusive(uint idata, volatile uint *s_Data, uint size, cg::thread_block cta)
{
    // size 为 2 的幂，所以 tid & (size - 1) 等于 tid % size，表示自己在组内的编号 r。
    // 把 tid 写成 g * size + r，则初始 pos = g * (2 * size) + r。每组占两段，一段填零，一段放值。
    // size=4 时，T0～T3 初始 pos=0～3，T4～T7 初始 pos=8～11。两组互不覆盖。
    uint pos    = 2 * threadIdx.x - (threadIdx.x & (size - 1));
    // 先写本组的零区，再向右移动 size 个 uint 写入数据。以第一组为例，
    // 下标       0 1 2 3 | 4 5 6 7
    // 初始内容   0 0 0 0 | 1 2 3 4
    // T0 的数据在 [4]。向左 1 或 2 格会读 [3] 或 [2] 的 0，无需逐项判断是否越过组首。
    s_Data[pos] = 0;
    pos += size;
    s_Data[pos] = idata;

    // 左移一位让 offset 依次取 1、2、4……每轮最多能覆盖的项数翻倍。size=4 做 2 轮，256 做 8 轮。
    // size=1 时循环一次也不进，返回 idata，外层减掉自身就得到起点 0。
    for (uint offset = 1; offset < size; offset <<= 1) {
        // 第一次块同步等所有线程写完初始化值，之后每轮等上一轮的写回。volatile 无法替代线程间同步。
        cg::sync(cta);
        // 先把两项之和放进线程私有的 t。第一轮 T2 的 pos=6，读 [6] 的 3 和 [5] 的 2。
        uint t = s_Data[pos] + s_Data[pos - offset];
        // 第二次块同步保护本轮尚未完成的读取。若 T1 提前把 [5] 从 2 改成 3，T2 可能错误地算出 3+3。
        // 所有线程都读完旧值后才允许写回。即使一个块里有多组，调用 cg::sync(cta) 的仍是整个块。
        cg::sync(cta);
        s_Data[pos] = t;
    }

    // 最后写入的位置由本线程自己读取。函数返回的是这个位置的前缀和，下一步由调用者决定是否去掉自身。
    return s_Data[pos];
}

/**
 * 包含自身的前缀和减去当前输入，就只剩同组内排在自己前面的和。
 * 例如 T2 的输入为 3，包含自身得到 6，排除自身得到 6 - 3 = 3。idata 按值传入，原值仍可用。
 */
inline __device__ uint scan1Exclusive(uint idata, volatile uint *s_Data, uint size, cg::thread_block cta)
{
    return scan1Inclusive(idata, s_Data, size, cta) - idata;
}

/**
 * 一次处理四项。这里的 size 按 uint 计，下面传给 scan1Exclusive 时再除以 4。
 * 以连续整数 1～16 为一个数组，前四个线程各处理一个 uint4。下表对照每个线程的输入和中间结果。
 *        输入 x y z w      线程内部的包含式前缀和     w 的排他前缀和 oval
 *   T0    1  2  3  4          1  3  6 10                  0
 *   T1    5  6  7  8          5 11 18 26                 10
 *   T2    9 10 11 12          9 19 30 42                 36
 *   T3   13 14 15 16         13 27 42 58                 78
 */
inline __device__ uint4 scan4Inclusive(uint4 idata4, volatile uint *s_Data, uint size, cg::thread_block cta)
{
    // Level-0 inclusive scan
    // 同一线程内部的三次加法有前后依赖，多个线程可以并行处理各自的四项。w 变成本线程四项之和。
    idata4.y += idata4.x;
    idata4.z += idata4.y;
    idata4.w += idata4.z;

    // Level-1 exclusive scan
    // 只把每个线程的 w 交给组内扫描。每个线程交出一个标量，组大小为 16 / 4 = 4。
    // 四个 w 从 [10,26,42,58] 经偏移 1 变为 [10,36,68,100]，再经偏移 2 得到 [10,36,78,136]。
    // 减去各自的 w 得 [0,10,36,78]。T2 的 oval=78-42=36，正好是前面 T0、T1 一共 8 项的和。
    uint oval = scan1Exclusive(idata4.w, s_Data, size / 4, cta);

    // 同一个线程的 x、y、z、w 都要补上本组中前面线程的贡献。T2 得到 [45,55,66,78]。
    idata4.x += oval;
    idata4.y += oval;
    idata4.z += oval;
    idata4.w += oval;

    return idata4;
}

// Exclusive vector scan: the array to be scanned is stored
// in local thread memory scope as uint4
/**
 * scan4Inclusive 拿到 idata4 的副本，当前函数仍保留四个原始值。
 * T2 用 [45,55,66,78] 分别减去 [9,10,11,12]，得到 [36,45,55,66]，写回输出数组下标 8～11。
 * 前面减去 w 是为了求整个线程的起点。这里减去每个分量，是为了逐项排除当前输入。
 */
inline __device__ uint4 scan4Exclusive(uint4 idata4, volatile uint *s_Data, uint size, cg::thread_block cta)
{
    uint4 odata4 = scan4Inclusive(idata4, s_Data, size, cta);
    odata4.x -= idata4.x;
    odata4.y -= idata4.y;
    odata4.z -= idata4.z;
    odata4.w -= idata4.w;
    return odata4;
}

////////////////////////////////////////////////////////////////////////////////
// Scan kernels
////////////////////////////////////////////////////////////////////////////////
/**
 * 短数组的唯一一次启动，也是长数组的第一步。每个块独立处理 1024 个 uint。
 * 短数组长度 16 时，块里有 64 个互不影响的数组。长数组长度 2048 时，每块只计算自己这 1024 项，
 * 所以传给本核函数的 size 是 1024，稍后还要补上同一数组中前面所有块的和。
 */
__global__ void scanExclusiveShared(uint4 *d_Dst, uint4 *d_Src, uint size)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // 每块 512 个 uint，合计 2048 字节。每线程负责零区和数据区的各一格，供 scan1Inclusive 使用。
    // 这是静态共享内存。同一块内的线程共用，其他块有独立副本，块执行结束后自动回收。
    __shared__ uint  s_Data[2 * THREADBLOCK_SIZE];

    // 这里 pos 是全局 uint4 下标。块 0 的 T2 读下标 2 的向量，对应标量下标 8～11。
    // 块 1 的 T0 得到 pos=256，对应标量下标 1024～1027。不要和 scan1Inclusive 的共享内存 pos 混用。
    uint pos = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data
    // d_Src 从 cudaMalloc 返回的对齐地址开始，每个 uint4 包含相邻四项。主机已保证第一步的每个块填满。
    uint4 idata4 = d_Src[pos];

    // Calculate exclusive scan
    uint4 odata4 = scan4Exclusive(idata4, s_Data, size, cta);

    // Write back
    // 输入 1～2048 时，块 0 的开头为 [0,1,3,6]，块 1 的开头为 [0,1025,2051,3078]。
    // 块 1 的第一个 0 是本块的正确局部结果。最终它还要加上 1～1024 的和 524800。
    d_Dst[pos] = odata4;
}

// Exclusive scan of top elements of bottom-level scans (4 * THREADBLOCK_SIZE)
/**
 * 长数组第二步。一个线程代表第一步的一个块。先恢复该块的总和，再对块和做分组排他扫描。
 * 这里的 N 是第一步的总块数，arrayLength 是一个独立数组占的块数。输入 1～2048 时二者都为 2。
 * 若是两个长度 2048 的数组，N=4，arrayLength 仍为 2，扫描要在第 2 号块重新从 0 开始。
 */
__global__ void scanExclusiveShared2(uint *d_Buf, uint *d_Dst, uint *d_Src, uint N, uint arrayLength)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    __shared__ uint  s_Data[2 * THREADBLOCK_SIZE];

    // Skip loads and stores for inactive threads of last threadblock (pos >= N)
    // 本函数的 d_Src 和 d_Dst 都按单个 uint 访问。pos 对应上一轮的块编号，末项下标为 (pos+1)*1024-1。
    uint pos = blockIdx.x * blockDim.x + threadIdx.x;

    // Load top elements
    // Convert results of bottom-level scan back to inclusive
    // 先让所有线程的 idata 为 0。处理一个长度 2048 的数组时，T0、T1 读取有效数据，
    // 其余 254 个线程不访问这两个全局数组，保留 0 并一起进入后面的块同步。
    uint idata = 0;

    // 第一步做的是排他前缀和，末项没有包含自身。取出末项的输出与原输入相加就能恢复整个块的和。
    // T0 读下标 1023，得到 523776 + 1024 = 524800。T1 读下标 2047，得到 1571328 + 2048 = 1573376。
    // 这就是第一步必须保留原输入的原因。每个块只需读这两个数就能恢复总和。
    if (pos < N)
        idata = d_Dst[(4 * THREADBLOCK_SIZE) - 1 + (4 * THREADBLOCK_SIZE) * pos]
              + d_Src[(4 * THREADBLOCK_SIZE) - 1 + (4 * THREADBLOCK_SIZE) * pos];

    // Compute
    // [524800,1573376] 先得到包含自身的 [524800,2098176]，再减各自原值，得到 [0,524800]。
    // scan1Exclusive 中会同步整个 cta。把这个调用放在 if (pos < N) 外面，确保全块一起参加。
    uint odata = scan1Exclusive(idata, s_Data, arrayLength, cta);

    // Avoid out-of-bound access
    if (pos < N) {
        // d_Buf 存每个块应补的偏移量。用连续整数 1～4096 实测，两个长度 2048 的数组得到
        // [0,524800,0,2621952]。一个长度 4096 的数组得到 [0,524800,2098176,4720128]。
        d_Buf[pos] = odata;
    }
}

// Final step of large-array scan: combine basic inclusive scan with exclusive
// scan of top elements of input arrays
/**
 * 长数组第三步。对照第一步的 scan4Exclusive，d_Data 中保存的仍是各块局部的排他前缀和。
 * 最终结果 = 本块局部排他前缀和 + 同一个独立数组内排在本块之前的所有块和。
 * d_Buffer 是第二步写出的 d_Buf。d_Data 是第一步写出的 d_Dst，这一步在原位置更新结果。
 */
__global__ void uniformUpdate(uint4 *d_Data, uint *d_Buffer)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // 每个块只需要一个偏移量。这里的 buf 是本块共享的一个 uint，和显存中存放整批偏移的 d_Buffer 分开。
    __shared__ uint  buf;
    uint             pos = blockIdx.x * blockDim.x + threadIdx.x;

    // 每块只让 T0 从显存读一次。例子中块 0 的 buf=0，块 1 的 buf=524800。
    if (threadIdx.x == 0) {
        buf = d_Buffer[blockIdx.x];
    }

    // 全块等待本块 T0 写好 buf。随后同一 warp 的线程读取同一个共享内存字可以广播。
    // 块间依赖由三次核函数在同一条流中顺序执行来保证。这里的同步只覆盖当前块。
    cg::sync(cta);

    // 跟踪块 1 的 T0。pos=1*256+0=256，d_Data[256] 对应原始 uint 下标 1024～1027。
    // 从第一步读到 [0,1025,2051,3078]。在四项上分别加 524800，得到 [524800,525825,526851,527878]。
    uint4 data4 = d_Data[pos];
    data4.x += buf;
    data4.y += buf;
    data4.z += buf;
    data4.w += buf;
    // 每个线程写自己负责的一个 uint4。用 1～2048 核对最后一项，排除自身得到 1～2047 的和 2096128。
    d_Data[pos] = data4;
}

////////////////////////////////////////////////////////////////////////////////
// Interface function
////////////////////////////////////////////////////////////////////////////////
// Derived as 32768 (max power-of-two gridDim.x) * 4 * THREADBLOCK_SIZE
// Due to scanExclusiveShared<<<>>>() 1D block addressing
// 上方的推导对应旧块大小。当前整批上限是 2^26 个 uint，按每块 1024 项计算，最多 65536 个块。
// 这个上限由本示例设定。单个独立数组的长度还要看下面两组常量。
extern "C" const uint MAX_BATCH_ELEMENTS   = 64 * 1048576;
extern "C" const uint MIN_SHORT_ARRAY_SIZE = 4;
extern "C" const uint MAX_SHORT_ARRAY_SIZE = 4 * THREADBLOCK_SIZE;
// 短数组最大 1024，下一档 2 的幂是 2048。长数组第二步每线程处理一个块和，每组最多 256 个和，
// 因此每个独立数组最多容纳 256 × 1024 = 262144 项。更长的数组还需要继续合并更高一层的偏移量。
extern "C" const uint MIN_LARGE_ARRAY_SIZE = 8 * THREADBLOCK_SIZE;
extern "C" const uint MAX_LARGE_ARRAY_SIZE = 4 * THREADBLOCK_SIZE * THREADBLOCK_SIZE;

// Internal exclusive scan buffer
// 主机端保留一份设备指针。第二步将块偏移量写到这片显存，第三步读出。各次扫描复用同一缓冲区。
static uint *d_Buf;

extern "C" void initScan(void)
{
    // 按整批上限预留 65536 个 uint，共 262144 字节（256 KiB）。cudaMalloc 通过 &d_Buf 写回设备地址。
    checkCudaErrors(cudaMalloc((void **)&d_Buf, (MAX_BATCH_ELEMENTS / (4 * THREADBLOCK_SIZE)) * sizeof(uint)));
}

// 主机确认所有测试完成后释放临时显存。原输入和输出缓冲区归 main 管理。
extern "C" void closeScan(void) { checkCudaErrors(cudaFree(d_Buf)); }

/**
 * 把 L 写成 2^log2L × 奇数。每右移一位就去掉一个因子 2，返回剩余因子，通过引用传出指数。
 * 16 → 8 → 4 → 2 → 1，返回 1，log2L=4。12 → 6 → 3，返回 3，log2L=2。
 * 两个启动接口都要求余下因子为 1。L=0 单独返回 0，防止一直右移 0。
 */
static uint factorRadix2(uint &log2L, uint L)
{
    if (!L) {
        log2L = 0;
        return 0;
    }
    else {
        for (log2L = 0; (L & 1) == 0; L >>= 1, log2L++)
            ;

        return L;
    }
}

// 向上取整除法。第二步每块最多处理 256 个块和，2 项只用 1 个块，257 项需要 2 个块。
static uint iDivUp(uint dividend, uint divisor)
{
    return ((dividend % divisor) == 0) ? (dividend / divisor) : (dividend / divisor + 1);
}

/**
 * 短数组只需一次启动。条件包括正的批量、合法的数组长度、整批不超限且能恰好填满所有块。
 * 下面的 assert 在定义 NDEBUG 后会被移除，调用者需要自行保证参数合法。
 */
extern "C" size_t scanExclusiveShort(uint *d_Dst, uint *d_Src, uint batchSize, uint arrayLength)
{
    // Check power-of-two factorization
    uint log2L;
    uint factorizationRemainder = factorRadix2(log2L, arrayLength);
    assert(factorizationRemainder == 1);

    // Check supported size range
    assert((arrayLength >= MIN_SHORT_ARRAY_SIZE) && (arrayLength <= MAX_SHORT_ARRAY_SIZE));

    // Check total batch size limit
    assert((batchSize * arrayLength) <= MAX_BATCH_ELEMENTS);

    // 每块 256 个线程各读一个 uint4，核函数里没有对尾部做边界判断。所以整批项数必须是 1024 的倍数。
    // 每组长度取 4～1024 间的 2 的幂，组与组的边界天然落在 uint4 之间，不会有短数组横跨两个块。
    // Check all threadblocks to be fully packed with data
    assert((batchSize * arrayLength) % (4 * THREADBLOCK_SIZE) == 0);

    // 示例调用 batchSize=64、arrayLength=16，启动 1 块 256 线程。每 4 个线程一起处理 16 项。
    // T4 的输入从下标 16 开始。长度 16 时它是新组的首线程，长度 32 时它还要加上前 16 项的和。
    // 指针转换只改变索引的元素单位，输入输出仍是 main 申请的那两块显存。
    scanExclusiveShared<<<(batchSize * arrayLength) / (4 * THREADBLOCK_SIZE), THREADBLOCK_SIZE>>>(
        (uint4 *)d_Dst, (uint4 *)d_Src, arrayLength);
    // 检查启动错误。核函数执行期间的错误还可能在后面的 cudaDeviceSynchronize 或回读时报告。
    getLastCudaError("scanExclusiveShared() execution FAILED\n");

    // 这里返回 256 供主机打印 Workgroup。主机拿到这个值时，显存结果可能仍在计算。
    return THREADBLOCK_SIZE;
}

/**
 * 长数组主机入口。先看一个长度 2048 的数组，第一步和第三步各用 2 块，中间只用 1 块。
 * 三个核函数都提交到同一默认流，后一步开始时前一步的显存结果已经就绪，主机可以连续发起三次启动。
 * 各次启动都有独立的块和共享内存。跨核函数保留的是 d_Src、d_Dst 和 d_Buf 指向的显存。
 */
extern "C" size_t scanExclusiveLarge(uint *d_Dst, uint *d_Src, uint batchSize, uint arrayLength)
{
    // Check power-of-two factorization
    uint log2L;
    uint factorizationRemainder = factorRadix2(log2L, arrayLength);
    assert(factorizationRemainder == 1);

    // Check supported size range
    assert((arrayLength >= MIN_LARGE_ARRAY_SIZE) && (arrayLength <= MAX_LARGE_ARRAY_SIZE));

    // Check total batch size limit
    assert((batchSize * arrayLength) <= MAX_BATCH_ELEMENTS);

    // ① 第一遍依然使用短数组核函数。传入的 size 固定为 1024，块 0、1 各自在本块开头从 0 起算。
    // 主机 main 的真实批量为 6815744 项。长度 2048 时有 3328 个数组，每个占 2 块，共 6656 块。
    scanExclusiveShared<<<(batchSize * arrayLength) / (4 * THREADBLOCK_SIZE), THREADBLOCK_SIZE>>>(
        (uint4 *)d_Dst, (uint4 *)d_Src, 4 * THREADBLOCK_SIZE);
    getLastCudaError("scanExclusiveShared() execution FAILED\n");

    // Not all threadblocks need to be packed with input data:
    // inactive threads of highest threadblock just don't do global reads and
    // writes
    // ② 每线程处理第一步的一个块和。小例子 iDivUp(2,256)=1，原例 iDivUp(6656,256)=26。
    // 下面最后两个参数分别是整批块和数量与每组块和数量。原例长度 2048 时传入 6656 和 2。
    // 每组占 2～256 个线程且组宽为 2 的幂，所以一组块和能完整放进一个 256 线程块内。
    const uint blockCount2 = iDivUp((batchSize * arrayLength) / (4 * THREADBLOCK_SIZE), THREADBLOCK_SIZE);
    scanExclusiveShared2<<<blockCount2, THREADBLOCK_SIZE>>>((uint *)d_Buf,
                                                            (uint *)d_Dst,
                                                            (uint *)d_Src,
                                                            (batchSize * arrayLength) / (4 * THREADBLOCK_SIZE),
                                                            arrayLength / (4 * THREADBLOCK_SIZE));
    getLastCudaError("scanExclusiveShared2() execution FAILED\n");

    // ③ 恢复第一步的网格布局，让每个块把自己的 d_Buf[blockIdx.x] 加回本块 1024 个标量。
    // 例如两个 2048 项的数组，第一步的块 2 是新数组的首块，第二步已将它的偏移重新置为 0。
    uniformUpdate<<<(batchSize * arrayLength) / (4 * THREADBLOCK_SIZE), THREADBLOCK_SIZE>>>((uint4 *)d_Dst,
                                                                                            (uint *)d_Buf);
    getLastCudaError("uniformUpdate() execution FAILED\n");

    return THREADBLOCK_SIZE;
}

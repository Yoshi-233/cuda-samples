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

// 阅读起点　先找到 simple_wmma_gemm 函数定义上方的第一讲。简版排在分块版之后，适合先读。
// 同目录 cudaTensorCoreGemm.html 可以离线打开。三讲都跟踪 D[18][19]，一次只看一个带编号的小节。
//   第一讲　简版。先看一行乘一列，再看一个 warp 怎样一起完成一小块结果。图中选“找到 warp”。
//   第二讲　分块版。回到 main 的 SHMEM_SZ，再进 compute_gemm，跟着 C[18][19] 找到它的累加器。
//   第三讲　从 warp_ptr 往下读。跟着 A[18][5]、B[5][19] 走到一次乘加，最后跟着 276 写回 D。
// 阅读顺序与源码排版分开。真正运行时 main 根据设备属性选择一个核函数，两条路径不会前后各算一次。
// 所有坐标从 0 开始。矩阵形状写成行数 × 列数，元素写成 [行][列]，线程坐标写成 (x, y)。
// 第二条复习路线　离线打开同目录 cudaTensorCoreGemm.webgl.html。按源码行号单步看搬运、计算和写回。
// 图中的默认大块是 33，跟踪 D[146][147]。切到 0 即可对照原先三讲中的 D[18][19]。
// 两个例子在大块内都是 [18][19]。用下标找位置，用课堂数据算数值，原例的随机输入另算。
// 读到宏时可以在图里搜索名称，查看默认值、单位、定义行和使用位置。Ctrl+G 可在 VS Code 跳到指定行。
// CUDA sample demonstrating a GEMM computation using the Warp Matrix Multiply
// and Accumulate API introduced in CUDA 9.

// In this program, the compute_gemm kernel computes the result of a matrix
// multiplication and addition: D = alpha * A * B + beta * C. The dimensions of
// both C and D matrices are M_GLOBAL x N_GLOBAL. The A matrix is M_GLOBAL x
// K_GLOBAL (row-major), the B matrix is K_GLOBAL x N_GLOBAL (column-major). In
// that kernel, each CTA computes one 128 x 128 tile of the resulting matrix per
// iteration. When the tile is computed, the CTA stores it to the global memory
// and begins a new iteration, selecting a new 128 x 128 tile to compute.
// Each CTA consists of eight warps. For the 128 x 128 tile, each warp computes
// eight 16 x 16 subtiles, organized in a 2 x 4 two-dimensional array. Warps
// compute the 16 x 16 subtiles using nvcuda::wmma::mma_sync operations by
// moving through the K_GLOBAL dimension of the A and B matrices and
// accumulating the intermediate result in the local thread state.

// There are a number of simple optimizations used in the algorithm:
// - The CTA copies the 128 x 128 tile of the C matrix from the global memory to
//   shared memory. After that is done, each warp loads the C matrix fragments
//   from shared memory, thus avoiding a random global memory access.
// - On each internal iteration, the CTA copies a portion of the A and B
//   matrices from global memory to shared memory. After that, all warps in the
//   CTA reuse the A and B data from shared memory, thus reducing the number of
//   data copies from global memory.
// - The portions of the A and B matrices are stored in shared memory with an
//   additional padding (skew) to reduce the number of shared memory access bank
//   conflicts.
//   (See a detailed explanation near the SKEW_HALF macro definition.)
// - When the CTA finishes computing the tiles of the resulting matrix, each
//   warp stores its subtiles to shared memory. The CTA then copies the shared
//   memory contents to global memory, again avoiding redundant random global
//   memory  accesses.
// - Note that the CTA tile size is chosen to maximize the GPU register
//   utilization, but carefully enough to avoid local memory use.

#include <assert.h>
#include <cuda.h>
// mma.h 提供 nvcuda::wmma 下的片段类型和矩阵操作。下文用 wmma:: 访问这些接口。
#include <mma.h>
#include <stdio.h>

// helper functions and utilities to work with CUDA
#include <helper_cuda.h>
#include <helper_functions.h>

// Externally configurable parameters.

// 默认关闭 CPU 对照。要启用可在编译时定义 CPU_DEBUG=1。它会增加输出拷回、主机内存和一次完整 CPU 乘法。
#ifndef CPU_DEBUG
// Set this to 1 to verify the correctness of the GPU-computed matrix.
#define CPU_DEBUG 0
#endif

// 该宏在编译时选择每次搬入多少个 K 方向的小块。main 在运行时另外决定能否启动分块版。
#ifndef SHARED_MEMORY_LIMIT_64K
// Set this to 0 to use more than 64 Kb of shared memory to cache data, to
// improve the performance of the computations on GPU.
// Note that you need a GPU that can have more than 64 Kb of shared memory
// per multiprocessor.
// 1 表示按 64 KiB 预算编译，选择 CHUNK_K = 4。改成 0 后选择 8，需要 72 KiB。
// 这个开关不会主动分配共享内存。实际字节数要看 main 的 SHMEM_SZ 和启动配置的第三项。
#define SHARED_MEMORY_LIMIT_64K 1
#endif

// GPU configuration.

// 一个 warp 内有 32 个 lane，从 0 数到 31。4096 / 128 也等于 32，它数的是整张输出每行有几个大块。
#define WARP_SIZE 32

// MMA matrix tile dimensions.

// 这组 M、N、K 只描述一次矩阵乘加的形状。A 片段有 M 行 K 列，B 有 K 行 N 列，结果有 M 行 N 列。
// 下面的 WMMA_M、WMMA_N、WMMA_K 在简版中使用。本例两组数值都是 16。
// 分块版中，M、N 对应单次乘加输出的行数和列数，K 表示每个点积本次要累加的项数。
// 搬 C、D 的循环也用 K 作为横带高度，这是因为本例 M = N = K = 16。换形状时要重新核对。
#define M 16
#define N 16
#define K 16

// 简版用 WMMA_M、WMMA_N、WMMA_K 声明片段。前两个决定一次放多少个结果，最后一个决定点积循环步长。
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

// GEMM configuration.

// 每个方向排 256 个小块，默认整张矩阵的三个维度都是 16 × 256 = 4096。
// 第一讲的 32 × 80 乘 80 × 48 只作为给简版单独传参的实验，不能把小尺寸直接套到分块版的循环里。
// M_TILES 沿输出向下数，N_TILES 沿输出向右数，K_TILES 数的是沿 A 的列或 B 的行共有几段。单位都是小块。
// 只看 D，每个方向有 256 个 16 元素宽的小块，也就是 32 个 128 元素宽的大块。
#define M_TILES 256
#define N_TILES 256
#define K_TILES 256

// 全局量的单位换回单个元素。M_GLOBAL × K_GLOBAL 是 A，K_GLOBAL × N_GLOBAL 是 B。
// C 和 D 都为 M_GLOBAL × N_GLOBAL。K_GLOBAL 既是点积总长度，也是 A 的行跨度和 B 的列跨度。
#define M_GLOBAL (M * M_TILES)
#define N_GLOBAL (N * N_TILES)
#define K_GLOBAL (K * K_TILES)

// C 和 D 按行主序读写。A、B 的布局分别在 matrix_a、matrix_b 的片段类型里指定。
#define C_LAYOUT wmma::mem_row_major

// Implementation constants.

// 以下常量用于 compute_gemm。CTA 就是一个线程块。一个块有 8 × 32 = 256 个线程，按一维编号。
// WARPS_PER_BLOCK 是每个线程块的 warp 数。THREADS_PER_BLOCK 是 <<<...>>> 的第二项。
// 这里每块只有 256 个线程，不用为 128 × 128 个输出各建一个线程。每个线程在本机持有 64 个累加值。
#define WARPS_PER_BLOCK   8
#define THREADS_PER_BLOCK (WARP_SIZE * WARPS_PER_BLOCK)

// CHUNK_K 的单位是长度为 16 的片段。默认值 4 让一个块沿 K 方向一次搬 64 项，分 4 步计算。
// 若取 8，就要搬 128 项。把下方每行的 16 个填充位置也算进去，两张输入表共需 72 KiB，超过 64 KiB。
#if SHARED_MEMORY_LIMIT_64K
// With only 64 Kb shared memory available, we can fit two 8-tile chunks of
// the A and B matrix data, that are 16 * 16 * 8 * 8 * 2 = 32 Kb each
// (i.e. two 8x8 arrays of tiles of 16x16 half-typed elements per CTA).
// But we cannot account the 8 Kb total skew overhead, without which the
// performance would be severely impacted. So we choose to reduce the chunk size
// in half, i.e. the amount of A and B matrix data we cache in shared memory.
// Accordingly, this doubles the number of outer iterations across the global K
// dimension, which only slightly impacts the performance.
#define CHUNK_K 4
#else
// 另一分支每行搬 128 个 half。每行需 16 个 lane，一轮 2 行，共 16 轮。下文的逐线程例子都按默认分支推导。
#define CHUNK_K 8
#endif

// 默认每行有效部分 4 × 16 个 half，占 128 字节。一个 lane 搬一个 int4，即 16 字节，保存 8 个 half 的原始位。
// 一个 warp 共搬 32 × 16 = 512 字节，一轮覆盖 4 行，每行由 8 个 lane 分工。填充位置不从显存搬入。
// CHUNK_LINE_BYTES 只算有效的 half，行尾为错开相邻行起始 bank 而留出的空间不参与拷贝。
// WARP_COPY_BYTES 按每个线程复制一次 int4 算。两者相除得到 CHUNK_COPY_LINES_PER_WARP。
// CHUNK_COPY_LINE_LANES 表示一条连续数据占几个 lane。32 / 4 = 8，所以 laneId / 8 选组、% 8 选组内位置。
#define CHUNK_LINE_BYTES          (CHUNK_K * K * sizeof(half))
#define WARP_COPY_BYTES           (WARP_SIZE * sizeof(int4))
#define CHUNK_COPY_LINES_PER_WARP (WARP_COPY_BYTES / CHUNK_LINE_BYTES)
#define CHUNK_COPY_LINE_LANES     (WARP_SIZE / CHUNK_COPY_LINES_PER_WARP)

// 记住向右和向下两个方向。ROW 表示沿一行向右排，所以它决定列数。COL 表示沿一列向下排，决定行数。
// 沿水平方向排 2 个 warp，每个 warp 排 4 个片段。沿竖直方向排 4 个 warp，每个 warp 排 2 个片段。
#define BLOCK_ROW_WARPS 2
#define BLOCK_COL_WARPS 4

#define WARP_ROW_TILES 4
#define WARP_COL_TILES 2

// 一张输出片段为 16 × 16。一个 warp 的输出为 32 × 64。一个块每轮输出 (4 × 32) × (2 × 64) = 128 × 128。
// 沿一行向右的 4 × 2 = 8 是 BLOCK_ROW_TILES，沿一列向下的 2 × 4 = 8 是 BLOCK_COL_TILES。
// 这两个 8 决定每轮处理 64 个小块。WARPS_PER_BLOCK 也等于 8，含义是同一块里有几组线程。
#define BLOCK_ROW_TILES (WARP_ROW_TILES * BLOCK_ROW_WARPS)
#define BLOCK_COL_TILES (WARP_COL_TILES * BLOCK_COL_WARPS)

// 这里的步长用于 C 和 D，单位为 float。显存跨行加 4096，共享内存跨行加 128，向右换一个 warp 加 64。
#define GLOBAL_MEM_STRIDE N_GLOBAL

// SHMEM_STRIDE = 16 × 8。SHMEM_OFFSET = 16 × 4 只负责向右切换计算区。
// 搬 A、B 时会换成 half 视图，此处的 128 和 64 不能拿去充当那个视图的行跨度。
#define SHMEM_STRIDE (N * BLOCK_ROW_TILES)
#define SHMEM_OFFSET (N * WARP_ROW_TILES)

// The macro below is used to shift rows of the A matrix and columns of the B matrix
// in shared memory to minimize possible bank conflicts.
// Before performing the nvcuda::wmma::mma_sync operation, the warp must load the matrix
// data using the nvcuda::wmma::load_matrix_sync operation. Although the memory access pattern
// is not specified for that function, each lane in the warp can read one or multiple matrix
// elements from different matrix rows or columns.
// For shared memory, such access can result in bank conflicts if different rows / columns
// of the matrix map to the same bank. By shifting each row and column by a few bytes, we
// make sure that they map to different banks, thus reducing the number of possible bank
// conflicts.
// The number of 16 two-byte "half" elements is chosen as the minimum possible shift because
// we must keep each row and column 256-bit aligned, as required by nvcuda::wmma::load_matrix_sync.
// 第三讲再看这里。每行 64 个 half 的行首相距 128 字节，即 32 个 32 位字。32 个 bank 正好循环一圈。
// 加 16 个 half 后，步长变成 160 字节，即 40 个字。若第 0 行从相对 bank 0 开始，后面依次是 8、16、24、0。
// 额外的 32 字节保留了片段起点的 256 位对齐。该偏移能错开部分行首，冲突还取决于同一条指令的实际访问。
// 每 4 字节换到下一个 bank，一个 bank 能容纳许多字。若起点在 bank 0，half 下标除以 2 取整再对 32 取余即为编号。
// 下标 0、1 对应 bank 0，2、3 对应 bank 1，62、63 对应 bank 31。下标 64 重新回到 bank 0。
// SKEW_HALF 的 16 个空位恰好占 8 个字。下一行从下标 80 开始，(80 / 2) % 32 = 8。
// 例如 shmem[18][5] 的 half 下标是 1445，相对 bank 为 722 % 32 = 18。bank 编号由地址决定，和 laneId 分开算。
#define SKEW_HALF 16

// 先提交启动表达式，再用 cudaGetLastError 检查错误状态。这里没有等待内核执行完毕，
// 运行中的错误还可能在后面的同步或回读处报告。原例只在 compute_gemm 的启动处用了这个宏。
#define checkKernelErrors(expr)                                                               \
    do {                                                                                      \
        expr;                                                                                 \
                                                                                              \
        cudaError_t __err = cudaGetLastError();                                               \
        if (__err != cudaSuccess) {                                                           \
            printf("Line %d: '%s' failed: %s\n", __LINE__, #expr, cudaGetErrorString(__err)); \
            abort();                                                                          \
        }                                                                                     \
    } while (0)

using namespace nvcuda;

// CPU 在 main 已分配好的三块内存中填入 0、1、2。交互图为便于手算使用另一组有规律的输入。
__host__ void init_host_matrices(half *a, half *b, float *c)
{
    for (int i = 0; i < M_GLOBAL; i++) {
        for (int j = 0; j < K_GLOBAL; j++) {
            // 这里 i 是 A 的行，j 是点积方向的位置 p。相邻两个 j 连续存放。
            a[i * K_GLOBAL + j] = (half)(rand() % 3);
        }
    }

    for (int i = 0; i < N_GLOBAL; i++) {
        for (int j = 0; j < K_GLOBAL; j++) {
            // 这里 i 换成 B 的列，j 仍是 p。B[p][i] 放在 b[i × K_GLOBAL + p]，沿同一列的 p 连续。
            b[i * K_GLOBAL + j] = (half)(rand() % 3);
        }
    }

    for (int t = 0; t < M_GLOBAL * N_GLOBAL; t++) {
        c[t] = static_cast<float>(rand() % 3);
    }
}

// 【2.2】先划分任务。以 block_pos = 0 为例，本轮输出覆盖行 0～127、列 0～127。
// 同目录交互图第二讲可以在 C 和 D 的同一坐标上切换搬运和计算分工。这里继续跟踪 [18][19]。
__global__ void compute_gemm(const half *A, const half *B, const float *C, float *D, float alpha, float beta)
{
    // 启动时分给每个块的动态共享内存。A、B 阶段按每行 80 个 half 寻址。第 0～63 列放数据，64～79 列留空。
    // C、D 阶段从同一基址改按每行 128 个 float 寻址。强转只改变指针步长，不把旧数据做数值转换。
    // 共享内存随这个线程块一起释放。块还活着时，block_pos 循环会多次复用它。
    extern __shared__ half shmem[][CHUNK_K * K + SKEW_HALF];

    // Warp and lane identification.
    // 本版只有一维线程。线程 36 拆成 warp 1 的 lane 4，线程 9 则是 warp 0 的 lane 9。
    // 固定一个线程看，warpId 不随阶段变化。固定一个矩阵坐标看，先后访问它的线程却可以不同。
    // 例如线程 36 在搬运时负责局部 [18][19]，在乘加时它和 warp 1 的其他线程一起负责列 64～127。
    const unsigned int warpId = threadIdx.x / WARP_SIZE;
    const unsigned int laneId = threadIdx.x % WARP_SIZE;

    // Offset in shared memory from which the B matrix is stored.
    // A 用前 128 行，B 的每一列横放在后 128 行中的一行。B 的局部第 19 列对应共享行 128 + 19 = 147。
    const size_t shmem_idx_b_off = BLOCK_COL_TILES * M;

    // This pointer is used to access the C and D matrix tiles this warp computes.
    // 【2.3】先看从同一基址算出的两个指针。shmem_warp_tile_ptr 用于计算。warp w 的左上角为 [(w / 2) × 32][(w % 2) × 64]。
    //   warp 0　行  0～31，列 0～63     warp 1　行  0～31，列 64～127
    //   warp 2　行 32～63，列 0～63     warp 3　行 32～63，列 64～127
    //   warp 4、5 负责行 64～95，warp 6、7 负责行 96～127。目标 [18][19] 属于左上角的 warp 0。
    // 把指针拆成二维坐标。计算起点的行是 (w / 2) × 32，列是 (w % 2) × 64。要向下走一行就跨过 128 个 float。
    // warp 1 计算从 [0][64] 开始，下面的搬运却从 [16][0] 开始。两个指针共享同一基址，没有另分配两张表。
    float *shmem_warp_tile_ptr =
        (float *)&shmem[0][0] + (warpId / 2) * SHMEM_STRIDE * K * 2 + (warpId % 2) * SHMEM_OFFSET;

    // This pointer is used to stream the C and D matrices block-wide tile to and
    // from shared memory.
    // shmem_warp_stream_ptr 用于连续搬运 C、D。这里 stream 是数据指针名的一部分，与 cudaStream_t 无关。
    // warp w 负责完整的 16 行，起始行 16 × w，横跨全部 128 列。同一个 [18][19] 这时归 warp 1。
    // 为什么要换分工？按完整行搬便于相邻 lane 连续读写，按矩形计算便于同一 warp 重用 A 的行和 B 的列。
    float *shmem_warp_stream_ptr = (float *)&shmem[0][0] + warpId * SHMEM_STRIDE * K;

    // Adjust the beta scaler, as it'll be multiplied by alpha at the end of
    // each tile computation. Technically this is not generally correct (may
    // result in a loss of precision). Zero still needs to be specially handled
    // though.
    // 先把传入的 β 变成 β / α，函数内后面使用的 beta 就是这个新值。示例 α = 1.1，β = 1.2。
    // 数学上 α × (AB + βC / α) = αAB + βC。要求 α 非零，浮点舍入也可能与简版的先乘后加不同。
    beta /= alpha;

    // Each CTA slides along the 128 x 128 tiles from the top left corner of the
    // matrix to the right and down, and selects the next tile to compute. Once
    // there's no such tile, all warps in this CTA exit.
    // 【2.4】分清线程块编号和它本轮处理的输出位置。4096 / 128 = 32，一共 32 × 32 = 1024 个位置。
    // gridDim.x = 6 时，0 号线程块依次处理 0、6、12、18、24、30、36……。6 个块各做 171 或 170 轮。
    // 为什么 blockIdx.x = 0 会先做位置 0、再做位置 6？这里 gridDim.x = 6，每个线程块隔 6 个位置取下一份任务。
    // 六个线程块反复取任务就能覆盖整张 32 × 32 的大块网格。位置 33 由线程块 3 在第 6 次循环处理。
    // 这个 for 省略了中间的条件表达式。每轮先算左上角，下方的 if 检查是否越界，越界就用 break 退出。
    for (unsigned int block_pos = blockIdx.x;; block_pos += gridDim.x) {
        // block_tile_i、block_tile_j 以 16 × 16 的小块为单位。大块每边有 8 个小块，所以 i = (位置 / 32) × 8，
        // j = (位置 % 32) × 8。位置 33 对应 (8, 8)，再乘 16 得到全局左上角 [128][128]。
        // 只换坐标单位，没有改变显存布局。下面两个量指向本轮 8 × 8 张小表中左上角那张的全局小块坐标。
        // 若只想要大块行列，直接用 (block_pos / 32, block_pos % 32)。位置 0 和 6 的商都是 0，余数却是 0 和 6。
        //   位置 6  → 大块 (0, 6) → 小块 (0, 48) → 首元素 [0][768]。
        //   位置 33 → 大块 (1, 1) → 小块 (8, 8)  → 首元素 [128][128]。
        // 用原式拆一次。33 × 8 = 264，除以每行 256 个小块，商 1 还要乘大块高度 8，余数 8 已经是小块列号。
        // 下标单位依次变成大块、小块、元素，1 × 128 和 8 × 16 指向同一个位置。此处还没取任何元素。
        const unsigned int block_tile_i = ((block_pos * BLOCK_ROW_TILES) / N_TILES) * (BLOCK_COL_TILES);
        const unsigned int block_tile_j = (block_pos * BLOCK_ROW_TILES) % N_TILES;

        // Stop when there are no more D matrix tiles to compute in this CTA.
        // 到第 256 个小块行时，起始行已经是 4096。整个块使用相同条件退出，不会留下部分线程继续等块同步。
        if (block_tile_i >= M_TILES) {
            break;
        }

        // This warp's pointer to the C matrix data to copy memory from to shared
        // memory.
        // 【2.5】跟一次实际搬运。位置 0 的 warp 1 从 C 第 16 行开始，gmem_idx = 16 × 4096 = 65536。
        // 共享内存中这个 warp 从 float 下标 16 × 128 = 2048 开始。两个地址的跨行步长不同。
        // 位置 33 的 warp 1 怎样找到显存起点？先按 16 行为一排来数，这个 warp 比大块起点低一排。
        //   行 = (block_tile_i + warpId) × M = (8 + 1) × 16 = 144，也等于 1 × 128 + 1 × 16。
        //   列 = block_tile_j × N = 8 × 16 = 128。8 个 warp 搬的每条横带都覆盖完整 128 列，所以列不加 warpId。
        //   gmem_idx = 144 × 4096 + 128 = 589952，单位为 float。Warp 内的 32 个线程先得到相同的行首指针。
        // 在本块自己的共享内存中仍从 [16][0] 开始。大块偏移只在显存一侧相加，和把图像的一个区域拷到独立缓冲区一样。
        const size_t gmem_idx                 = (block_tile_i + warpId) * M * GLOBAL_MEM_STRIDE + block_tile_j * N;
        const float *src_gmem_warp_stream_ptr = &C[gmem_idx];

        // Stream multiple C tiles to shared memory.
        // 这一层的 i 每次加 1，向下移动一个元素行。#pragma unroll 请求编译器展开固定循环，不会多启动线程。
#pragma unroll
        for (int i = 0; i < K; i++) {
            // 一个 int4 搬 16 字节，恰好容纳 4 个 float 的原始位。32 个 lane 各搬 4 个，合起来刚好一行 128 个。
            // copy_t 是 int4 的别名。先用 float* 加上行偏移，再转成 int4*，此时 +1 前进 16 字节。
            // 可以按 dst4[laneId] = src4[laneId] 来读。复制时保留原始位，四个浮点数的数值没有转成整数。
            typedef int4 copy_t;

            // 线程 36 的 laneId = 4。i = 2 时来到第 18 行，转为 copy_t* 后加 4 就跳过 16 个 float。
            // 从 C[65536 + 2 × 4096 + 16] 起连续读 73744～73747，写进共享内存 2048 + 2 × 128 + 16 = 2320 起的四格。
            // 目标 C[18][19] 是这组的最后一个，显存下标 73747，共享下标 2323。
            // 换到位置 33，线程 36 仍在 i = 2 时读写列偏移 4 × 4 = 16。这是本行中一组四个 float 的起点。
            //   显存从 589952 + 2 × 4096 + 16 = 598160 读到 598163，最后一个是 C[146][147]。
            //   共享从 2048 + 2 × 128 + 16 = 2320 写到 2323，最后一个是局部 [18][19]。
            // 每个线程搬 16 次，每次 4 个 float，256 × 16 × 4 恰好填满 128 × 128。不同 warp 可以先后到达屏障。
            *((copy_t *)(shmem_warp_stream_ptr + SHMEM_STRIDE * i) + laneId) =
                *((copy_t *)(src_gmem_warp_stream_ptr + GLOBAL_MEM_STRIDE * i) + laneId);
        }

        // 等 8 个 warp 都写好自己的 16 行。下面 warp 0 会读刚才 warp 1 写的第 18 行，所以只同步 warp 0 不够。
        __syncthreads();

        // These fragments will accumulate the result of A and B matrix fragment
        // multiplications along the K_GLOBAL dimension.
        // 【2.6】拆开这一条声明。先遮住变量名后面的两个方括号，只读左边的类型。
        //   wmma::fragment     每个线程持有局部片段，32 个线程合起来表示一张小表。
        //   wmma::accumulator  它负责保存旧和并接收下一次乘加结果。第一讲的 acc_frag 也是这个角色。
        //   M, N, K, float     一次乘加的形状为 16 × 16 × 16，每张输出小表有 16 × 16 个 float。
        // 现在看右边。c[2][4] 表示一个 warp 排了两行、四列，共八张这样的小表。大写 C 是显存指针。
        //   c[0][0]  c[0][1]  c[0][2]  c[0][3]    对应本 warp 的第  0～15 行
        //   c[1][0]  c[1][1]  c[1][2]  c[1][3]    对应本 warp 的第 16～31 行
        // 注意两层坐标。warp 0 的 c[1][1] 选中行 16～31、列 16～31 的一整张表。目标 [18][19] 在表内是 [2][3]。
        // 先分清选表和选元素。此刻只声明了局部片段，下一段才把 C 的值读进去。
        // 8 张表组成的矩形有 32 行、64 列。上排四张读到的 C 来自一个搬运 warp，下排四张来自下一个。
        // 例如 warp 0 只取 warp 0、1 各自横带的左半边。右半边给 warp 1 计算。数据留在原位，读取分工变了。
        wmma::fragment<wmma::accumulator, M, N, K, float> c[WARP_COL_TILES][WARP_ROW_TILES];

        // Load the C matrix tiles into fragments from shared memory.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
                // warp 0 的 i = 1、j = 1，得到小表首地址 16 × 128 + 16 = 2064。表内目标再加 2 × 128 + 3 = 259。
                // 2064 + 259 = 2323，和线程 36 写入的地址一致。跨行使用整张共享表的行宽 128，不能用片段宽度 16。
                // 与刚才的搬运循环比较。这里 i 加 1 就下移整整 16 行，j 加 1 就右移整整 16 列。
                // 对于位置 33，全局 [146][147] 减去 [128][128] 得 [18][19]，再减去小表原点 [16][16] 得 [2][3]。
                //   搬运方找到 (1 × 16 + 2) × 128 + (4 × 4 + 3) = 2323。
                //   计算方找到 (1 × 16 + 2) × 128 + (1 × 16 + 3) = 2323。相同的两个 1 在这里分别选片段行和列。
                const float *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * K + j * N;

                // 一次把这一张表装进 c[i][j]。本次标号实验中，warp 0 的 lane 9 在 c[1][1].x[1] 读到了 73747。
                // 73747 是实验特地填入的显存下标标记。换成数值实验时，同一坐标的输入 C 是 10。
                wmma::load_matrix_sync(c[i][j], tile_ptr, SHMEM_STRIDE, C_LAYOUT);
            }
        }

        // 等全块把 C 全部读进片段。从此原共享内存的 C 可以被 A、B 覆盖，已装入的局部值仍保留在各线程中。
        __syncthreads();

        // Scale the C matrix.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
#pragma unroll
                // i、j 选小表，t 遍历当前线程在这张表里持有的元素。本机每张累加器片段每线程有 8 个 float。
                // 共 8 张表，每线程保存 64 个累计值。此数只统计累加器，编译器还要给指针、输入片段等分配寄存器。
                for (int t = 0; t < c[i][j].num_elements; t++) {
                    // C[18][19] = 10 时，初值约为 10 × (1.2 / 1.1) = 10.909091。此后在这个数上累加 A × B。
                    // 第二讲可以停在这里。记住目标从线程 36 的连续搬运进入了 warp 0 的 c[1][1]。
                    // 只在开始处理这个输出大块时放入一次 βC / α。c 在 tile_k 和 k_step 两层循环外声明，
                    // 后面 256 次更新沿用这个初值。若每批重新初始化 c，就会丢掉先前的点积。
                    c[i][j].x[t] *= beta;
                }
            }
        }

        // 【3.1】本节沿点积方向移动，用 p 表示第几项。先固定 block_pos = 0，不动输出的行和列。
        // 目标 D[18][19] 需要 A[18][p] × B[p][19]。先找 p = 5 这两个输入分别由谁搬。
        // Select what warp copies what matrix to shared memory.
        // Warps 0-3 copy the A matrix, warps 4-7 copy the B matrix.
        // 下面按搬运对象分工。每个 warp 连续负责 2 × 16 = 32 行 A 或 32 列 B。warpId % 4 选其中的第几组。
        //   warp 0、1、2、3 分别搬 A 的行 0～31、32～63、64～95、96～127。
        //   warp 4、5、6、7 分别搬 B 的列 0～31、32～63、64～95、96～127。
        // A 的一行和 B 的一列都有 4096 个连续的 half。比如 warp 5 从 B 第 32 列的起点 B + 32 × 4096 开始。
        // 这里只决定谁搬输入。装完之后，8 个 warp 都按第二讲的矩形区域计算。
        // 沿用位置 33。warp 0 从 A 的第 128 行开始，warp 4 从 B 的第 128 列开始。两边的偏移都是 128 × 4096。
        // 求 D[146][147] 时，对于第 p 项，A 访问 146 × 4096 + p，B 访问 147 × 4096 + p。
        // 行号和列号都换成了全局坐标，p 仍从 0 开始。同一个 warp_ptr 在本 warp 中相同，下一步 lane_ptr 才分开。
        const half *warp_ptr = (warpId < 4) ? (&A[block_tile_i * M * K_GLOBAL] + M * K_GLOBAL * (warpId % 4) * 2)
                                            : (&B[block_tile_j * N * K_GLOBAL] + N * K_GLOBAL * (warpId % 4) * 2);

        // Go through the global K dimension by a fixed step at a time.
        // 【3.2】tile_k 数的是 16 项的小段。每次前进 CHUNK_K = 4 段，所以每批有 4 × 16 = 64 项。
        //   tile_k =   0   本批 p =    0～63     A 取 128 行 × 64 列，B 取 64 行 × 128 列
        //   tile_k =   4   本批 p =   64～127    两个输入都沿点积方向前进 64 项
        //   tile_k = 252   本批 p = 4032～4095   一共 64 批
        // 每批从显存读入两张表共 32 KiB 有效数据，另有 8 KiB 行尾填充留在共享内存中。
#pragma unroll
        for (int tile_k = 0; tile_k < K_TILES; tile_k += CHUNK_K) {
            // Copy slices of the A and B matrices to shared memory.
            // The first half of the warps in the CTA copy the A matrix, the rest copy
            // the B matrix.
            // shmem_idx 先定位每个 warp 负责的第一条共享内存行。warp 0 从 0 开始，warp 4 从 128 开始。
            // 这里的 shmem_idx 是二维数组的行号。起点依次是 0、32、64、96 和 128、160、192、224。
            // B 的共享行号为 128 + 块内列号。位置 33 时 128 + 19 正巧等于 B 的全局列号 147，位置 0 时两者是 147 和 19。
            size_t shmem_idx = warpId < (WARPS_PER_BLOCK / 2)
                                 ? (M * (warpId % (WARPS_PER_BLOCK / 2)) * 2)
                                 : (N * (warpId % (WARPS_PER_BLOCK / 2)) * 2 + shmem_idx_b_off);

            // First half of the warp copies the first row / column of the matrix,
            // the second half of the warp copies the next.
            // 【3.3】相邻两段英文注释所说的半个 warp 一行对应 CHUNK_K = 8。默认 CHUNK_K = 4 时每行只需 8 个 lane。
            //   laneId / 8 选本轮的第几行。0～7、8～15、16～23、24～31 分别对应行偏移 0、1、2、3。
            //   laneId % 8 选行内第几个 int4。先按 half* 加 tile_k × 16 和行偏移，再转成 int4*，此后加 1 跨 8 个 half。
            // 例如 lane 17 先到本轮的第 2 行，再前进 8 个 half，负责本批的局部第 8～15 项。
            // 这两行只计算源指针。位置 33，warp 0，tile_k = 0，取 lane 17 看清除法和余数。
            //   warp_ptr 指向 A[128][0]。17 / 8 = 2，先用 half* 跳过 2 × 4096 个元素，到 A[130][0]。
            //   强转后 17 % 8 = 1，向右跨过一个 int4，即 8 个 half，最终指向 A[130][8]，下标 532488。
            //   若 tile_k = 4，这个线程从 A[130][72] 开始。tile_k × 16 和组内的 8 项偏移分别计算。
            // 声明 int4 *lane_ptr 中的星号表示指针类型。下面赋值右边的 *lane_ptr 才会读取这一组数据。
            int4 *lane_ptr = (int4 *)(warp_ptr + tile_k * K + (laneId / CHUNK_COPY_LINE_LANES) * K_GLOBAL)
                           + (laneId % CHUNK_COPY_LINE_LANES);

            // Shift the second half of the warp to the next row / column in the
            // shared memory.
            // 共享行也加同一个组号。warp 0 的 lane 16 从行 2 开始，warp 4 的 lane 24 从行 128 + 3 = 131 开始。
            // 同一组的 8 个 lane 得到相同的目标行号。lane 17 的目标是第 2 行，下面赋值左边再选列 8～15。
            shmem_idx += laneId / CHUNK_COPY_LINE_LANES;

            // 每个 warp 一轮搬 4 行，32 行要搬 8 轮。这里的 i 是搬运次数，与后面选 c[i][j] 的 i 作用域不同。
            //   线程 16  = warp 0 的 lane 16。依次负责 A 的行 2、6、10、14、18、22、26、30。
            //   线程 152 = warp 4 的 lane 24。依次负责 B 的列 3、7、11、15、19、23、27、31。
            // 这两个线程都在 i = 4 时轮到目标行或列，组内编号都是 0，均搬本批的前 8 项。
#pragma unroll
            // 循环上限在默认配置下为 ((32 / 2) / 4) × 2 = 8。位置 33 的线程 17 每次都搬 8～15 列。
            //   显存 A 行号依次为 130、134、138、142、146、150、154、158。
            //   共享内存行号依次为   2、  6、 10、 14、 18、 22、 26、 30。
            // i = 4 时同组的线程 16 搬 A[146][0～7]，线程 17 搬 A[146][8～15]。两组八项正好组成一次 WMMA 所需的一行。
            for (int i = 0; i < ((WARP_SIZE / 2) / CHUNK_COPY_LINES_PER_WARP) * 2; i++) {
                // Copy 16 bytes at once in each lane.
                // 第一批取 p = 5。一次拷贝已包含下标 0～7 的八项，所以目标就在这次搬入的第 5 号位置。
                //   A[18][5] 来自 A[18 × 4096 + 5] = A[73733]，写入 shmem[18][5]，half 下标 18 × 80 + 5 = 1445。
                //   B[5][19] 来自 B[19 × 4096 + 5] = B[77829]，写入 shmem[147][5]，half 下标 147 × 80 + 5 = 11765。
                // 这里的 80 是 64 个有效位置加 SKEW_HALF 的 16 个填充位置。相邻两行的起点相差 80 个 half。
                // 把复制拆成两端看。位置 33 的线程 17 第一次从 half 下标 532488 读取，写入 2 × 80 + 8 = 168 开始的八个位置。
                // 显存按 4096 跳，目标按 80 跳。行尾填充的 16 个 half 不写也不参与点积，不能把这些位置当成补零数据。
                *((int4 *)&shmem[shmem_idx][0] + (laneId % CHUNK_COPY_LINE_LANES)) = *lane_ptr;

                // Advance the global memory pointer and the shared memory index.
                // 前进时先转回 half*，因而加 4 × 4096 就是跨过 A 的四行或 B 的四列。共享内存只需把行号加 4。
                // 先转回 half*，因为 K_GLOBAL 的单位是 half 元素。若直接给 int4* 加同样的数，偏移会放大 8 倍。
                // 每轮跳 4 行的原因是四组线程已各搬一行。lane 17 从 A[130][8] 到 A[134][8]，目标从 [2][8] 到 [6][8]。
                lane_ptr = (int4 *)((half *)lane_ptr + K_GLOBAL * CHUNK_COPY_LINES_PER_WARP);
                shmem_idx += CHUNK_COPY_LINES_PER_WARP;
            }

            // 等整个块写好这一批 A、B。比如 warp 0 接下来同时要读自己搬的 A 和 warp 4、5 搬的 B。
            __syncthreads();

            // Compute a grid of C matrix tiles in each warp.
            // 【3.4】k_step 在这一批内取 0、1、2、3，对应共享列起点 0、16、32、48。一个步骤消费 16 项。
            // 若用 q 表示这 16 项内的位置，全局 p = (tile_k + k_step) × 16 + q。源码由一次 WMMA 完成这段乘加。
            // 例子 p = 53 对应 (0 + 3) × 16 + 5，p = 69 对应 (4 + 0) × 16 + 5。
#pragma unroll
            // 不要把三个循环混在一起。block_pos 选输出大块，tile_k 选一批 64 项，k_step 在这批内选 16 项。
            // 沿用位置 33，D[146][147] 的行和列始终不动。A 沿第 146 行向右取，B 沿第 147 列向下取。
            for (int k_step = 0; k_step < CHUNK_K; k_step++) {
                // 每步换新的输入 a[2]、b[4]。输出 c[2][4] 在 tile_k 循环外声明，因此下一步还会继续累加。
                //   a[0] 对应本 warp 的上 16 行，a[1] 对应下 16 行。
                //   b[0]～b[3] 分别对应从左到右的四组输出列，每组 16 列。每张输入片段的形状都是 16 × 16。
                wmma::fragment<wmma::matrix_a, M, N, K, half, wmma::row_major> a[WARP_COL_TILES];
                wmma::fragment<wmma::matrix_b, M, N, K, half, wmma::col_major> b[WARP_ROW_TILES];

#pragma unroll
                for (int i = 0; i < WARP_COL_TILES; i++) {
                    // 一个 warp 行内的左右两个 warp 共用同一批 A。warp 0、1 的 a[0] 从共享行 0 开始，a[1] 从行 16 开始。
                    // warpId / 2 只挑选 4 排中的哪一排。warp 0 与 1 用同一批 A，加载到各自独立的 fragment。
                    // 先用 i 选上、下半区，再用 k_step 选点积段。例如 i = 1、k_step = 2，warp 0 从 [16][32] 读取 16 × 16。
                    size_t      shmem_idx_a = (warpId / 2) * M * 2 + (i * M);
                    const half *tile_ptr    = &shmem[shmem_idx_a][k_step * K];

                    // A 行主序，下一行的起点要跨 80 个 half。这里传入包含填充的行跨度，即便本步只取一行里的 16 个数。
                    wmma::load_matrix_sync(a[i], tile_ptr, K * CHUNK_K + SKEW_HALF);

#pragma unroll
                    for (int j = 0; j < WARP_ROW_TILES; j++) {
                        // 【3.5】只在 i = 0 时装入 B。留意右花括号的位置，只有 B 的载入受条件控制，乘加每次都执行。
                        //   i = 0　先装 a[0]。j 每变一次，装一张 b[j]，马上更新上排的 c[0][j]。
                        //   i = 1　再装 a[1]。四张 b[j] 仍在本步的局部片段里，可以直接更新下排的 c[1][j]。
                        if (i == 0) {
                            // Load the B matrix fragment once, because it is going to be
                            // reused against the other A matrix fragments.
                            // B 的每一列横放成共享内存的一行。偶数 warp 用前 64 列，奇数 warp 用后 64 列。
                            // warp 0 的 b[0]～b[3] 起始共享行分别是 128、144、160、176。warp 2、4、6 也能复用这批数据。
                            // 128 跳过整个 A，64 × (warpId % 2) 选左右两组 B，16 × j 选该组中的第几张表。
                            // 虽然 B 以一列为单位横放在 shmem 中，b[j] 的 col_major 仍将这 16 条连续数据解释为 B 的 16 列。
                            size_t      shmem_idx_b = shmem_idx_b_off + (WARP_ROW_TILES * N) * (warpId % 2) + (j * N);
                            const half *tile_ptr    = &shmem[shmem_idx_b][k_step * K];

                            // 片段 b[j] 声明为 col_major。相邻两列 B 的起点在共享内存中相差 80 个 half。
                            wmma::load_matrix_sync(b[j], tile_ptr, K * CHUNK_K + SKEW_HALF);
                        }

                        // 把这条语句按本步的执行顺序排成两行。每张 a 用 4 次，每张 b 用 2 次，6 次片段载入支持 8 次矩阵乘加。
                        //   a[0] 依次配 b[0]、b[1]、b[2]、b[3]    更新 c[0][0]、c[0][1]、c[0][2]、c[0][3]
                        //   a[1] 依次配 b[0]、b[1]、b[2]、b[3]    更新 c[1][0]、c[1][1]、c[1][2]、c[1][3]
                        // 跟到第 6 次，即 i = 1、j = 1。第一步从 shmem[16][0] 和 shmem[144][0] 开始取两张表。
                        // 目标局部 [2][3] 在 q = 5 用 shmem[16 + 2][5] × shmem[144 + 3][5]，正好是线程 16 和 152 搬来的两个数。
                        // 这个位置每步更新一次，64 批 × 4 步共更新 256 次。整个 warp 的八张表在本轮大块中共做 2048 次 WMMA。
                        // 位置 33，目标在第 6 次的表内 [2][3]。第一步取 A[146][0～15]、B[0～15][147]。
                        //   A 的前八项由线程 16 搬，后八项由 17 搬。B 的两段来自线程 152、153。
                        //   q = 5 用 shmem[18][5] × shmem[147][5]，q = 9 用 [18][9] × [147][9]。
                        //   搬运线程只决定数据从哪里来。整个 warp 一起做一次 16 × 16 × 16 乘加，更新 256 个输出。
                        // 第 4 个参数提供旧和，第 1 个参数接收新和。if (i == 0) 的右花括号在上面，第二排四次乘加照常执行。
                        wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
                    }
                }
            }

            // 【3.6】四个 k_step 都只读当前这批共享数据，步与步之间没有覆盖。换批之前才需要等所有 warp 读完。
            // p = 69 时线程 16、152 改读 A[73797]、B[77893]，仍写 shmem[18][5]、shmem[147][5]。
            // 若提前覆盖，慢 warp 应读到的 A[18][5] = 1 就可能变成 A[18][69] = 5。最后一批也要等，因为下一步要改写 D。
            // 大块 33 也复用共享下标。课堂输入中 A[146][5] = 3，下一批的 A[146][69] = 7，两个都写到 [18][5]。
            // 这里保护最后一次读取。下一批写完还需要上方的同步，才能放心使用新的 7。
            __syncthreads();
        }

        // 【3.7】跟着数值写回。现在把第一讲的五段输入放到 4096 方阵中，p ≥ 80 的乘积设为零，C 仍填 10。
        // 目标从 10.909091 开始，前四步分别加 16、32、48、64，第一批后约为 170.909088。
        // 第二批第一步再加 80，得到约 250.909088。其余 251 步的乘积都是零。这个数值例子和默认随机输入分开看。
        // Store the D fragments to shared memory.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
#pragma unroll
                // Uniform, point-wise transformations of ALL fragment elements by ALL
                // threads in the warp are well-defined even though element indices
                // within fragment storage are not defined.
                // 全 warp 对所有局部元素统一乘 α。目标约 250.909088 × 1.1，本次 float 结果为 276。
                // 若换成交互图中的正负整数输入，最后一步仍有非零贡献，累计从 −37 变成 −50，可用来核对末批寻址。
                // 大块 33 按同样规则推算另一格。p < 80 时 A[r][p] = 1 + r % 3 + p / 16，B[p][c] = 1 + (c + 1) % 4，除法取整。
                // D[146][147] 对应 A 的五段值 3、4、5、6、7，B 都为 1，各段贡献为 48、64、80、96、112。
                // 初值约 10.909091，点积 400，最后得到 1.1 × 400 + 1.2 × 10 = 452。实际程序使用随机数，答案并不固定。
                for (int t = 0; t < c[i][j].num_elements; t++)
                    c[i][j].x[t] *= alpha;

                // 重新按每行 128 个 float 使用共享内存。warp 0 的 c[1][1] 又从 2064 开始，目标落在 2064 + 2 × 128 + 3 = 2323。
                float *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * K + j * N;

                // 先让各 warp 按自己计算的矩形写回。store_matrix_sync 按行主序重排分散在各 lane 的元素，写出完整小表。
                wmma::store_matrix_sync(tile_ptr, c[i][j], SHMEM_STRIDE, C_LAYOUT);
            }
        }

        // 等全块都把 D 写到共享内存。稍后 warp 1 会从行 18 读出刚才由 warp 0 写好的 276。
        __syncthreads();

        // Now that shared memory contains all the D tiles, stream them to global
        // memory.
        // 切回整行搬运。gmem_idx 与最初读 C 时相同，基地址换成了输出 D。
        float *dst_gmem_warp_stream_ptr = &D[gmem_idx];

#pragma unroll
        for (int i = 0; i < K; i++) {
            // 线程 36 再次在 i = 2、laneId = 4 时读取共享 float 下标 2320～2323，依次为 540、804、1068、276。
            // 这里 int4 一次搬 4 个 float。写入 D[73744～73747]，最后一项就是 D[18][19] = 276。
            // 同一逻辑坐标在第一讲小实验中是 18 × 48 + 19 = 883，在这里是 18 × 4096 + 19 = 73747。
            // 位置 33 的目标也在共享下标 2323。线程 36 在 i = 2 时取出 2320～2323，写入 D[598160～598163]。
            // 其中最后一格 D[146][147] 是 452。计算时用矩形划分，写回显存时由 8 个 warp 各搬 16 整行。
            *((int4 *)(dst_gmem_warp_stream_ptr + GLOBAL_MEM_STRIDE * i) + laneId) =
                *((int4 *)(shmem_warp_stream_ptr + SHMEM_STRIDE * i) + laneId);
        }

        // 最后等所有线程读完这块共享内存中的 D。否则先进入下一轮的 warp 可能提前搬入新 C，覆盖别人尚未读出的值。
        // 例如本机 0 号块接下来处理位置 6，左上角变为 [0][768]。该同步只约束本块，与其他块的进度无关。
        // T400 例子中，处理位置 33 的线程块 3 下一轮去位置 39。共享内存的局部指针和 64 KiB 缓冲区都能继续用。
        __syncthreads();
    }
}

// 【1.1】先算一个输出。这个函数用矩阵 A、B 和 C 算出 D。第一步只看 D[18][19]。
// 课堂例子有 32 个 token，每个 token 有 80 个输入特征，要算 48 个输出特征。
//   A 是 32 × 80。A[18][p] 是第 18 行输入的第 p 个特征。
//   B 是 80 × 48。B[p][19] 是这个特征对第 19 列输出的权重。
//   C 和 D 都是 32 × 48。C 提供已有数值，D 接收结果。大写 C 在这份 GPU 代码里始终是输入。
// 输入行 18 和输出列 19 固定。把 p 从 0 走到 79 就得到 80 对相乘的数。
//   sum = A[18][0] × B[0][19] + A[18][1] × B[1][19] + … + A[18][79] × B[79][19]
//   D[18][19] = α × sum + β × C[18][19]。α 和 β 是两个系数。
// 先停在这里。能在这两行里找到 A 的第 18 行、B 的第 19 列，以及只出现一次的 C，就读完了这一小节。
// Performs an MxNxK GEMM (C=alpha*A*B + beta*C) assuming:
//  1) Matrices are packed in memory.
//  2) M, N and K are multiples of 16.
//  3) Neither A nor B are transposed.
// Note: This is a less performant version of the compute_gemm kernel. It is
// designed for
//       demonstration purposes only to show the CUDA WMMA API use without
//       relying on availability of the shared memory.
// 下方的 a、b、c、d 是四块设备内存的首地址。m_ld、n_ld、k_ld 在课堂实验中依次为 32、48、80。
// 上方英文公式把结果也叫 C。以实际写回为准，函数末尾将结果存入 d，调用者仍可使用原来的 c。
__global__ void
simple_wmma_gemm(half *a, half *b, float *c, float *d, int m_ld, int n_ld, int k_ld, float alpha, float beta)
{
    // Leading dimensions. Packed with no transpositions.
    // 【1.2】行主序和列主序如何找地址？这里的 ld 是相邻两行或两列起点的元素间距。
    // A 按行存，每行 80 个 half。A[18][5] 的下标为 18 × 80 + 5 = 1445。
    // B 按列存，每列 80 个 half。B[5][19] 的下标为 19 × 80 + 5 = 1525。
    // 若线性层权重 W 按行存成 48 × 80，W[19][5] 也在 1525。用列主序 B 表示 W 的转置可直接读这份内存。
    // C、D 按行存，每行 48 个 float。D[18][19] 在 18 × 48 + 19 = 883。指针加下标时不再乘字节数。
    int lda = k_ld;
    int ldb = k_ld;
    int ldc = n_ld;

    // Tile using a 2D grid
    // 【1.3】先找到负责这块输出的 warp。main 的简版配置是 blockDim = (128, 4)，x 方向先排满。
    // 看 block (0, 0) 的线程 (41, 1)。线性编号 1 × 128 + 41 = 169，块内 warp 号为 5，lane 为 9。
    // 和它同一 warp 的 32 个线程都在 y = 1，x 从 32 到 63，所以这里得到同一对 warpM = 1、warpN = 1。
    // 本例用 x 方向选输出块行、y 方向选输出块列。把 warpM 和 warpN 分别乘以 16，得到左上角 [16][16]。
    // 这个 warp 共同写 D 的 16～31 行、16～31 列。目标在小块内的坐标为 [18 − 16][19 − 16] = [2][3]。
    int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    int warpN = (blockIdx.y * blockDim.y + threadIdx.y);

    // Declare the fragments
    // 【1.4】先按角色读这四个 fragment。每个线程持有自己的局部数据，全 warp 的数据合起来描述一张小矩阵。
    // 前两个声明指定输入角色、一次乘加的 M/N/K、元素类型、存储布局。加载时按布局解释源地址。
    // a_frag 装 16 行输入中的一段，b_frag 装 16 列权重中的一段。输入均为 half，下面的累计结果用 float。
    // 为什么几个 warp 使用同名的 a_frag 不会互相覆盖？这些局部对象属于各自的线程，32 个线程合起来表示一张表。
    // 例如简版小实验的 warp 4 和 5 分别负责行 0～15 和 16～31，都用 B 的列 16～31。
    // 它们共享只读的 B 输入地址，但各自加载和持有片段。下一轮覆盖自己用完的输入，旧和留在 acc_frag 中。
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::col_major> b_frag;
    // accumulator 表示能接收 16 × 16 个输出的累加器片段。模板中的 K 决定每次点积取多少项。
    // acc_frag 保存目前为止的 AB 部分和，跨过整个 i 循环。c_frag 最后才装 C，并接收加权后的 D。
    // 两个声明的类型相同，分工由使用它们的语句决定。声明本身没有读显存，也没有把数值清零。
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float>              acc_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float>              c_frag;

    // 只在进入循环前清零一次。若每段都清零，最后只会留下末尾 16 项。局部片段退出作用域后无需手动释放。
    wmma::fill_fragment(acc_frag, 0.0f);

    // Loop over k
    // 【1.5】先只读 i = 0。每次沿点积方向取 16 项，例子里 i 依次是 0、16、32、48、64。
    // 固定 A 的起始行 16 和 B 的起始列 16，让 A 的起始列与 B 的起始行一起前进。
    for (int i = 0; i < k_ld; i += WMMA_K) {
        int aCol = i;
        int aRow = warpM * WMMA_M;
        int bCol = warpN * N;
        int bRow = i;

        // Bounds checking
        // 这里检查的是小块左上角。小实验只启用 2 × 3 个有效 warp，其余 10 个整组跳过。
        // m、n、k 需要是 16 的倍数。即使小块左上角没越界，剩余的行或列也必须能容下整块。
        if (aRow < m_ld && aCol < k_ld && bRow < k_ld && bCol < n_ld) {
            // Load the inputs
            // 每次调用都让整个 warp 按同一块首地址、同一跨度加载。结果写入第一个参数指定的片段。
            // i = 0 时传 a + 16 × 80 和 b + 16 × 80。偏移恰好都是 1280，起点分别是 A[16][0] 与 B[0][16]。
            // 目标的局部坐标为 [2][3]。段内 k = 5 时，实际配对的是 a[1280 + 2 × 80 + 5] 和 b[1280 + 3 × 80 + 5]。
            // 把 1280 和最终的 1445、1525 分开看。传入的是整张小表的起点，后两者才是这一个乘积用到的下标。
            // 所谓“自动取 16 × 16”需要三件事一起成立。片段类型给出形状和布局，指针给出起点，lda、ldb 给出跨行或跨列的步长。
            // 各 lane 按约定传同一个起点，不在这里额外加 laneId。函数不会替调用者检查尺寸或填补越界位置。
            wmma::load_matrix_sync(a_frag, a + aCol + aRow * lda, lda);
            wmma::load_matrix_sync(b_frag, b + bRow + bCol * ldb, ldb);

            // Perform the matrix multiplication
            // 【1.6】按“新和 = A 片段 × B 片段 + 旧和”读四个参数。第 4 个提供旧和，第 1 个接收新和。
            // 两处都写 acc_frag，就能保留前几段的结果。一次调用更新 16 × 16 个位置，每个位置累加 16 项。
            // 整组都调用这个接口，不能只挑负责某个输出的 lane 进入。这里的 sync 只涉及当前 warp。
            // 课堂输入中 A 第 18 行分五段，段内依次全为 1、2、3、4、5，B 第 19 列全为 1。
            //   i          0    16    32    48    64
            //   本段增加  16    32    48    64    80
            //   累计      16    48    96   160   240
            // 先只看前两次。16 个 1 × 1 得 16，接着 16 个 2 × 1 得 32。同一位置先存 16，再存 16 + 32 = 48。
            // 课堂 K = 80 时共走五段。一次调用更新整张表的 256 个元素，每个元素再加 16 项。
            // 五次后数学上完成 (16 × 80) 乘 (80 × 16)。A、B 每次只取一段，整个输出片段保持 16 × 16。
            wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        }
    }

    // Load in the current value of c, scale it by beta, and add this our result
    // scaled by alpha
    // 【1.7】所有段都乘完后再取 C。这里只处理目标输出小块一次，βC 也只加一次。
    int cCol = warpN * WMMA_N;
    int cRow = warpM * WMMA_M;

    if (cRow < m_ld && cCol < n_ld) {
        // C[16][16] 的起点是 16 × 48 + 16 = 784，局部 [2][3] 对应 784 + 2 × 48 + 3 = 883。
        // 累加器的类型里没有指定内存布局，所以读 C 和写 D 都显式传入 mem_row_major。
        // WMMA 载入和存储要求起点 32 字节对齐。这里的 half 跨度为 8 的倍数，float 跨度为 4 的倍数。
        wmma::load_matrix_sync(c_frag, c + cCol + cRow * ldc, ldc, wmma::mem_row_major);

        // 这里的 i 已经换了含义。它遍历当前线程手里的片段元素。两个同类型累加器的对应元素做同一个运算。
        // 本次 T400 上 c_frag.num_elements 为 8，即每个线程处理 8 个 float。A、B 片段的本地元素数可能不同。
        // 课堂输入 C[18][19] = 10，α = 1.1，β = 1.2，该位置得到 1.1 × 240 + 1.2 × 10 = 276。
        // T400 的标号实验中，lane 9 的 x[1] 恰好对应下标 883。整组共同执行了乘加，lane 9 只是持有这份结果。
        // 片段内部次序依实现而定。若操作依赖行列，应先按已知布局存出来，再按坐标访问，避免写死 lane 或 x 下标。
        // 8 指本次实验中每线程在一张累加器里持有的 float 个数。整个 warp 仍是 32 个线程。输入片段的局部数量要单独看。
        // T400 的这次编译里 a_frag 和 b_frag 每线程都是 16 个 half。不能用 256 / 32 推断任意片段的存储布局。
        for (int i = 0; i < c_frag.num_elements; i++) {
            c_frag.x[i] = alpha * acc_frag.x[i] + beta * c_frag.x[i];
        }

        // Store the output
        // 全 warp 一起把 16 × 16 的结果写回 d。上面的逐项缩放只改了 c_frag，显存里的 c 仍保留原值。
        // 第一次读到 D[883] 就可以停。想对照普通循环，接着看 matMultiplyOnHost。分块版从 main 的 SHMEM_SZ 另起。
        // 以 D[18][19] 为例，给定小表起点 16 × 48 + 16 = 784 和行跨度 48，表内 [2][3] 便对应 784 + 2 × 48 + 3 = 883。
        // store_matrix_sync 会按指定布局写回，调用方只需要知道整张小表的坐标，无须查某个 lane 的 x 下标。
        wmma::store_matrix_sync(d + cCol + cRow * ldc, c_frag, ldc, wmma::mem_row_major);
    }
    // 选读底层指令时，可从 mma_sync 追到 PTX 的 wmma.mma。在一个只保留一次乘加的 sm_75 实验中，
    // 编译器为它生成了 4 条 HMMA.1688.F32 机器指令。这个数只对应当时的编译目标和实验程序。
}

// 【CPU 对照】启用 CPU_DEBUG 后，main 把原始 C 复制到 result_host，并把这份副本作为这里的 C 传入。
// 循环中的 i 是行、j 是列、k 是点积中的位置。可直接固定 i = 18、j = 19 对照简版的一次输出。
__host__ void matMultiplyOnHost(half  *A,
                                half  *B,
                                float *C,
                                float  alpha,
                                float  beta,
                                int    numARows,
                                int    numAColumns,
                                int    numBRows,
                                int    numBColumns,
                                int    numCRows,
                                int    numCColumns)
{
    for (int i = 0; i < numCRows; i++) {
        for (int j = 0; j < numCColumns; j++) {
            float temp = 0.0;

            for (int k = 0; k < numAColumns; k++) {
                // A 沿行、B 沿列。k = 5 时分别取下标 1445、1525。这里将 half 转为 float 后在 CPU 逐项相乘累加。
                temp += (float)A[i * numAColumns + k] * (float)B[j * numBRows + k];
            }

            // 这里覆盖的是主机副本。GPU 路径则用独立的 D 接收结果。两者最终都按行主序比较。
            C[i * numCColumns + j] = temp * alpha + beta * C[i * numCColumns + j];
        }
    }
}

// 【运行入口】在仓库根目录执行 ./build/cudaTensorCoreGemm/cudaTensorCoreGemm，构建命令在同目录 CMakeLists.txt。
// 读日志时先看矩阵尺寸，再确认实际选择的核函数。默认程序没有传入课堂尺寸或切换核函数的命令行参数。
int main(int argc, char **argv)
{
    printf("Initializing...\n");

    // 选卡后读取设备属性。dev 是设备编号，deviceProp 是 CPU 上接收属性的结构体。后面会读架构、SM 数量和共享内存。
    int dev = findCudaDevice(argc, (const char **)argv);

    cudaDeviceProp deviceProp;
    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, dev));

    // Tensor cores require a GPU of Volta (SM7X) architecture or higher.
    // 本例要求计算能力至少 7.0。T400 报告 7.5，可通过此检查。是否进入分块版由稍后的共享内存判断决定。
    if (deviceProp.major < 7) {
        printf("cudaTensorCoreGemm requires SM 7.0 or higher to use Tensor "
               "Cores.  Exiting...\n");
        exit(EXIT_WAIVED);
    }

    // 日志中每个 4096 都来自 16 × 256。M_GLOBAL 是输出行数，N_GLOBAL 是输出列数，K_GLOBAL 是每次点积的总长度。
    printf("M: %d (%d x %d)\n", M_GLOBAL, M, M_TILES);
    printf("N: %d (%d x %d)\n", N_GLOBAL, N, N_TILES);
    printf("K: %d (%d x %d)\n", K_GLOBAL, K, K_TILES);

    half  *A_h = NULL;
    half  *B_h = NULL;
    float *C_h = NULL;
#if CPU_DEBUG
    float *result_hD   = NULL;
    float *result_host = NULL;
#endif

    // 普通主机内存中 A_h、B_h 各占 4096² × 2 = 32 MiB，C_h 占 64 MiB。CPU_DEBUG 另外开两个 64 MiB 的对照数组。
    A_h = (half *)malloc(sizeof(half) * M_GLOBAL * K_GLOBAL);
    B_h = (half *)malloc(sizeof(half) * K_GLOBAL * N_GLOBAL);
    C_h = (float *)malloc(sizeof(float) * M_GLOBAL * N_GLOBAL);
#if CPU_DEBUG
    result_hD   = (float *)malloc(sizeof(float) * M_GLOBAL * N_GLOBAL);
    result_host = (float *)malloc(sizeof(float) * M_GLOBAL * N_GLOBAL);
#endif

    half  *A = NULL;
    half  *B = NULL;
    float *C = NULL;
    float *D = NULL;

    // cudaMalloc 通过指针的地址写回设备地址。显存里 A、B 各 32 MiB，C、D 各 64 MiB，四块合计 192 MiB。
    // D 只用于接收最后的结果。每块的动态共享内存由启动参数指定，独立于这四次显存分配。
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&A), sizeof(half) * M_GLOBAL * K_GLOBAL));
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&B), sizeof(half) * N_GLOBAL * K_GLOBAL));
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&C), sizeof(float) * M_GLOBAL * N_GLOBAL));
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&D), sizeof(float) * M_GLOBAL * N_GLOBAL));

    // 这里按字节检查四个基地址是否为 128 的倍数。每次形成子块指针时还要保证偏移也满足相应操作的对齐要求。
    assert(((unsigned long long)A) % 128 == 0);
    assert(((unsigned long long)B) % 128 == 0);
    assert(((unsigned long long)C) % 128 == 0);
    assert(((unsigned long long)D) % 128 == 0);

    init_host_matrices(A_h, B_h, C_h);

    printf("Preparing data for GPU...\n");

    // 先传 A、B、C 的内容，再把 D 清零。下面才记录 start，因此这些初始化操作不在事件计时区间内。
    checkCudaErrors(cudaMemcpy(A, A_h, sizeof(half) * M_GLOBAL * K_GLOBAL, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(B, B_h, sizeof(half) * N_GLOBAL * K_GLOBAL, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(C, C_h, sizeof(float) * M_GLOBAL * N_GLOBAL, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemset(D, 0, sizeof(float) * M_GLOBAL * N_GLOBAL));

    // 【2.1】从简版回到这里。以下都用官方 4096 方阵。先只看同一块共享内存分三次给谁用。
    //   搬入 C　128 行 × 128 列 × 4 字节 = 65536 字节。所有 warp 把 C 读进局部累加器后，原位置可复用。
    //   搬 A、B　两张表各 128 行，每行 64 个数据加 16 个填充，共 2 × 128 × 80 × 2 = 40960 字节。
    //   写出 D　乘加全部结束后重新按 128 × 128 个 float 使用，仍需 65536 字节。
    // 三个阶段依次复用同一地址，所以取最大值 64 KiB。先记住用途会变，稍后再定位每个同步点。
    enum {
        // Compute the right amount of shared memory to request.
        // We need shared memory to hold per-CTA C and D matrix tiles, and to cache
        // per-CTA chunks
        // of the A and B matrices. Therefore, the right amount to request is the
        // maximum of those
        // two numbers.
        // MAX 选两种容量中较大的一种。SHMEM_SZ 是枚举常量，单位为字节，C 和 D 分时使用同一区域。
        // 64 KiB 预算下输入实占 40 KiB，若改用 CHUNK_K = 8 则需要 72 KiB，是否能启动还取决于设备限制。
        SHMEM_SZ = MAX(sizeof(half) * (BLOCK_COL_TILES * M) * (CHUNK_K * K + SKEW_HALF) * 2,
                       M * (BLOCK_ROW_WARPS * WARP_ROW_TILES) * N * (BLOCK_COL_WARPS * WARP_COL_TILES) * sizeof(float))
    };

    printf("Required shared memory size: %lu Kb\n", SHMEM_SZ / 1024UL);

    // 简版最后算 αAB + βC。分块版先把 βC / α 放进累加器，累加 AB 后再统一乘 α。
    const float alpha = 1.1f;
    const float beta  = 1.2f;

    cudaEvent_t start, stop;

    // 事件记录在默认流上。start 之后还有选分支和启动准备，stop 之前在调试模式下还会回读 D。
    // 原例只运行选中的路径一次。比较两个实现时要另做预热、同输入校验与多次计时。
    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));
    checkCudaErrors(cudaEventRecord(start));

    // If enough shared memory available on the GPU use high performant kernel
    // 这里比较的是一个 SM 的共享内存总量。T400 的 65536 字节恰好够，因此实测进入 compute_gemm。
    // 移植时也要看单块允许的上限以及静态共享内存开销。设置属性或启动失败不会自动改走下面的 else。
    if (deviceProp.sharedMemPerMultiprocessor >= SHMEM_SZ) {
        printf("Computing... using high performance kernel compute_gemm \n");

        // 本机单块默认上限为 48 KiB。先给本核函数申请使用最多 65536 字节动态共享内存的许可。
        // 下方第三个启动参数才指定本次每块用 65536 字节。前两个参数分别是块数与每块线程数。
        checkCudaErrors(cudaFuncSetAttribute(compute_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, SHMEM_SZ));
        // T400 有 6 个 SM，这里启动 6 个块，每块 256 个线程。块和 SM 没有固定的编号绑定。
        // 整张输出有 1024 个大块，接下来到 compute_gemm 的 block_pos 看 6 个线程块怎样分完它们。
        checkKernelErrors(
            (compute_gemm<<<deviceProp.multiProcessorCount, THREADS_PER_BLOCK, SHMEM_SZ>>>(A, B, C, D, alpha, beta)));
#if CPU_DEBUG
        checkCudaErrors(cudaMemcpy(result_hD, D, sizeof(float) * M_GLOBAL * N_GLOBAL, cudaMemcpyDeviceToHost));
#endif
    }
    else {
        // 共享内存判断未通过时才走简版。两条路径都用 WMMA，简版直接从显存装入片段，未显式搭建共享内存缓存。
        dim3 gridDim;
        dim3 blockDim;

        // blockDim.x must be a multple of warpSize
        // 128x4 means we have 16 warps and a block computes a 64x64 output tile
        // 简版每块 128 × 4 = 512 个线程。x 方向每 32 人负责 16 行，y 方向每个取值负责 16 列。
        // 一块最多覆盖 64 行 × 64 列。这里的 grid.x 沿输出行方向，grid.y 沿输出列方向。
        blockDim.x = 128;
        blockDim.y = 4;

        // 4096 × 4096 时网格为 64 × 64。32 × 48 的课堂输出只需一个块，边缘无效的 warp 在函数内整组跳过。
        gridDim.x = (M_GLOBAL + (WMMA_M * blockDim.x / 32 - 1)) / (WMMA_M * blockDim.x / 32);
        gridDim.y = (N_GLOBAL + WMMA_N * blockDim.y - 1) / (WMMA_N * blockDim.y);

        printf("Computing... using simple_wmma_gemm kernel\n");
        // 对照 simple_wmma_gemm 的形参。三个整数依次为总行数、总列数、点积总长度，最后才是两项缩放系数。
        simple_wmma_gemm<<<gridDim, blockDim>>>(A, B, C, D, M_GLOBAL, N_GLOBAL, K_GLOBAL, alpha, beta);
#if CPU_DEBUG
        checkCudaErrors(cudaMemcpy(result_hD, D, sizeof(float) * M_GLOBAL * N_GLOBAL, cudaMemcpyDeviceToHost));
#endif
    }

    // stop 排在所选分支之后。CPU 等待它完成才能读取两事件之间的时长，不必等待无依赖的其他流。
    checkCudaErrors(cudaEventRecord(stop));
    checkCudaErrors(cudaEventSynchronize(stop));

#if CPU_DEBUG
    printf("Verifying correctness of the computations...\n");

    // result_hD 接收 GPU 输出，result_host 从原 C 的副本开始在 CPU 上原地更新。CPU 计算在 stop 之后执行。
    memcpy(result_host, C_h, sizeof(float) * M_GLOBAL * N_GLOBAL);

    matMultiplyOnHost(A_h, B_h, result_host, alpha, beta, M_GLOBAL, K_GLOBAL, K_GLOBAL, N_GLOBAL, M_GLOBAL, N_GLOBAL);

    // 按元素比较绝对误差是否超过 0.1。此处仅打印超限项，未把不匹配传给最后的返回值。
    // 未打开 CPU_DEBUG 时没有这一步，看到 Time 和 TFLOPS 只能说明程序走到了计时输出处。
    for (int i = 0; i < N_GLOBAL * M_GLOBAL; i++) {
        if (fabs(result_hD[i] - result_host[i]) > 0.1f)
            printf("mismatch i=%d result_hD=%f result_host=%f\n", i, result_hD[i], result_host[i]);
    }
    free(result_hD);
    free(result_host);
#endif

    float milliseconds = 0;

    // 事件给出毫秒。按每个输出完成 K_GLOBAL 次乘加、一次乘加算两次浮点运算，主项为 2 × 4096³ = 137438953472。
    // 将运算量除以秒数再除以 10¹² 得 TFLOP/s。这是整次调用区间的平均值，不能直接当作 Tensor Core 的硬件峰值。
    checkCudaErrors(cudaEventElapsedTime(&milliseconds, start, stop));

    printf("Time: %f ms\n", milliseconds);
    printf("TFLOPS: %.2f\n",
           static_cast<double>((static_cast<double>(M_GLOBAL) * N_GLOBAL * K_GLOBAL * 2) / (milliseconds / 1000.))
               / 1e12);

    // 普通主机数组用 free，四个显存数组用 cudaFree。原例未显式销毁 start、stop。
    // 若将此函数放进长驻进程重复调用，取得时长后还应分别调用 cudaEventDestroy。
    free(A_h);
    free(B_h);
    free(C_h);
    checkCudaErrors(cudaFree(reinterpret_cast<void *>(A)));
    checkCudaErrors(cudaFree(reinterpret_cast<void *>(B)));
    checkCudaErrors(cudaFree(reinterpret_cast<void *>(C)));
    checkCudaErrors(cudaFree(reinterpret_cast<void *>(D)));

    return 0;
}

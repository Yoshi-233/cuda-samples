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

// 阅读顺序　先看 main 如何选核函数，再读 simple_wmma_tf32gemm，最后用同一项对照两种共享内存版本。
// 本例跟踪 D[146][147]，下标从 0 开始。把点积的第 p 项记作 A[146][p] × B[p][147]，先取 p = 5。
// 同目录 tf32TensorCoreGemm.html 可切换 p、复制轮次和 CHUNK_K，也可观察一次输入舍入对点积的影响。
//
// 前面 FP16、BF16、FP64、UINT8 和这里的 TF32 示例，在支持相应精度的 GPU 上都通过 WMMA 使用 Tensor Core。
// 包括名称带 simple 的版本。它们省去了程序员显式管理的共享内存分块，仍有整个 warp 共同执行的矩阵乘加。
// 本例的变化在输入精度。A、B 以 float 存储，片段装入后转成 TF32 精度，累加器和 C、D 保持 float。
// 例如神经网络的线性层可以保留 FP32 缓冲区，在误差允许时选这种计算方式。每个输入依然占 4 字节。
// CUDA sample demonstrating a tf32 (E8M10) GEMM computation using the Warp Matrix Multiply
// and Accumulate API introduced in CUDA 11.0.

// In this program, the compute_gemm kernel computes the result of a matrix multiplication
// and addition: D = alpha * A * B + beta * C. The dimensions of both C and D matrices
// are M_GLOBAL x N_GLOBAL. The A matrix is M_GLOBAL x K_GLOBAL (row-major), the B matrix
// is K_GLOBAL x N_GLOBAL (column-major).
// In that kernel, each CTA computes one 128 x 128 tile of the resulting matrix
// per iteration. When the tile is computed, the CTA stores it to the global memory
// and begins a new iteration, selecting a new 128 x 128 tile to compute.
// Each CTA consists of eight warps. For the 128 x 128 tile, each warp computes eight
// 16 x 16 subtiles, organized in a 2 x 4 two-dimensional array.
// Warps compute the 16 x 16 subtiles using nvcuda::wmma::mma_sync operations by
// moving through the K_GLOBAL dimension of the A and B matrices and accumulating
// the intermediate result in the local thread state.

// There are a number of simple optimizations used in the algorithm:
// - The CTA copies the 128 x 128 tile of the C matrix from the global memory to
//   shared memory. After that is done, each warp loads the C matrix fragments from
//   shared memory, thus avoiding a random global memory access.
// - On each internal iteration, the CTA copies a portion of the A and B matrices from
//   global memory to shared memory. After that, all warps in the CTA reuse the A and B
//   data from shared memory, thus reducing the number of data copies from global memory.
// - The portions of the A and B matrices are stored in shared memory with an additional
//   padding (skew) to reduce the number of shared memory access bank conflicts.
//   (See a detailed explanation near the SKEW_FLOAT macro definition.)
// - When the CTA finishes computing the tiles of the resulting matrix, each warp stores
//   its subtiles to shared memory. The CTA then copies the shared memory contents to
//   global memory, again avoiding redundant random global memory accesses.
// - Note that the CTA tile size is chosen to maximize the GPU register utilization,
//   but carefully enough to avoid local memory use.

#include <assert.h>
#include <cuda.h>
// cuda/pipeline 管理异步复制的提交和等待。mma.h 提供 nvcuda::wmma 的片段类型和矩阵操作。
// wmma 是命名空间。load_matrix_sync 和 store_matrix_sync 搬数据，__float_to_tf32 转输入精度，
// mma_sync 才表达 D = A × B + C 的矩阵乘加。不能仅凭一个 wmma:: 前缀判断执行了哪种硬件指令。
#include <cuda/pipeline>
#include <mma.h>
#include <stdio.h>

// helper functions and utilities to work with CUDA
#include <helper_cuda.h>
#include <helper_functions.h>

// Externally configurable parameters.

// CPU_DEBUG 默认关闭。设为 1 会拷回 D，用 CPU 的普通 float 三重循环核对，计算量约为 2750 亿次乘加。
#ifndef CPU_DEBUG
// Set this to 1 to verify the correctness of the GPU-computed matrix.
#define CPU_DEBUG 0
#endif

// 本例默认值 0 允许每个 block 申请 72 KiB。设为 1 会缩短每批点积范围，使共享内存需求降到 64 KiB。
// 这是编译期选择。运行时如何选核函数还取决于 main 中的设备属性判断和 -kernel 参数。
#ifndef SHARED_MEMORY_LIMIT_64K
// Set this to 0 to use more than 64 Kb of shared memory to cache data, to
// improve the performance of the computations on GPU.
// Note that you need a GPU that can have more than 64 Kb of shared memory
// per multiprocessor.
#define SHARED_MEMORY_LIMIT_64K 0
#endif

// GPU configuration.

#define WARP_SIZE 32

// MMA matrix tile dimensions.

// M、N 是一个 WMMA 输出片段的行数与列数，K 是本次乘加对每个输出贡献的乘积数。
// 一次 warp 级操作把 A 的 16 × 8 与 B 的 8 × 16 相乘并累加到 16 × 16 的片段。K = 8 只缩短了点积方向。
#define M 16
#define N 16
#define K 8

// GEMM configuration.

// 三种小块数都是 512，乘上各自的 M、N、K 得到 8192、8192、4096。注意这里 A、B 已经是矩形。
// A 按行存，A[r][p] 的元素下标为 r × 4096 + p。B 按列存，B[p][c] 的元素下标为 c × 4096 + p。
// C 和 D 按行存，元素下标为 r × 8192 + c。以上下标都以 float 为单位，换算字节偏移要乘 4。
#define M_TILES 512
#define N_TILES 512
#define K_TILES 512

#define M_GLOBAL (M * M_TILES)
#define N_GLOBAL (N * N_TILES)
#define K_GLOBAL (K * K_TILES)

#define C_LAYOUT wmma::mem_row_major

// Implementation constants.

// 两个分块核函数都启动一维的 256 线程块，每块 8 个 warp。简版的线程块在 main 中单独定义。
#define WARPS_PER_BLOCK   8
#define THREADS_PER_BLOCK (WARP_SIZE * WARPS_PER_BLOCK)

// CHUNK_K 用 WMMA 的 K 片段计数。默认 8 个片段覆盖 8 × 8 = 64 项，4096 项一共分 64 批。
// 限制到 64 KiB 时，CHUNK_K = 4，每批 32 项，分 128 批。两种配置每个输出都做 512 步 WMMA。
#if SHARED_MEMORY_LIMIT_64K
// With only 64 Kb shared memory available, we can fit two 8-tile chunks of
// the A and B matrix data, that is (M = 16) * (K = 8) * 8 * (CHUNK_K = 8)
// * sizeof(float) = 32 Kb each.
// (i.e. two 8x8 arrays of tiles of 16x8 float-typed elements per CTA).
// But we cannot account the 8 Kb total skew overhead, without which the performance
// would be severely impacted. So we choose to reduce the chunk size in half,
// i.e. the amount of A and B matrix data we cache in shared memory.
// Accordingly, this doubles the number of outer iterations across the global K
// dimension, which only slightly impacts the performance.
#define CHUNK_K 4
#else
#define CHUNK_K 8
#endif

// 一条指本批中 A 一行或 B 一列沿 p 连续的那一段。默认每条 64 × 4 = 256 字节。
// 每个 lane 复制 16 字节，即 4 个 float。一个 warp 一轮复制 512 字节，可搬 2 条，每条用 16 个 lane。
// CHUNK_K = 4 时每条只有 128 字节，一轮搬 4 条，每条用 8 个 lane。下面按默认宏推算。
#define CHUNK_LINE_BYTES          (CHUNK_K * K * sizeof(float))
#define WARP_COPY_BYTES           (WARP_SIZE * sizeof(int4))
#define CHUNK_COPY_LINES_PER_WARP (WARP_COPY_BYTES / CHUNK_LINE_BYTES)
#define CHUNK_COPY_LINE_LANES     (WARP_SIZE / CHUNK_COPY_LINES_PER_WARP)

// 沿一行向右排 2 个 warp，沿一列向下排 4 个。每个 warp 负责 2 行 × 4 列的 16 × 16 片段，
// 合成 32 行 × 64 列的矩形。一个 block 一次负责 128 × 128 个输出，横纵各有 8 个小块。
#define BLOCK_ROW_WARPS 2
#define BLOCK_COL_WARPS 4

#define WARP_ROW_TILES 4
#define WARP_COL_TILES 2

#define BLOCK_ROW_TILES (WARP_ROW_TILES * BLOCK_ROW_WARPS)
#define BLOCK_COL_TILES (WARP_COL_TILES * BLOCK_COL_WARPS)

// 这三个常量用来定位 C、D。显存行跨度为 8192，共享行跨度为 128，左右相邻的计算 warp 相隔 64 列。
// A、B 相邻两条的显存跨度是 K_GLOBAL = 4096，共享跨度为 CHUNK_K × K + SKEW_FLOAT = 72。
#define GLOBAL_MEM_STRIDE N_GLOBAL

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
// The number of 8 four-byte "float" elements is chosen as the minimum possible shift because
// we must keep each row and column 256-bit aligned, as required by nvcuda::wmma::load_matrix_sync.
// A、B 的共享行尾留 8 个 float，跨度变为 72 × 4 = 288 字节，仍是 32 字节的整数倍。
// 按每 4 字节一个 bank 编号、每 32 个 bank 循环，行首相对编号从 0、0、0 改成 0、8、16、24、0、…。
// 实际冲突还要看同一条指令下各个 lane 的访问。行尾 8 项不从显存复制，也不参加乘加。
#define SKEW_FLOAT 8

// 包住核函数启动，立即检查 cudaGetLastError。异步执行中的错误还可能在后面的同步调用中报告。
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

// 0 号和 1 号都显式缓存 C、A、B，并通过共享内存写回 D。0 号用异步复制搬入，1 号用普通向量读写。
// 2 号从显存直接装载片段。三者的乘数精度、累加类型和数学目标相同，运算次序有区别。
enum kernels {
    tf32mma_shmem_gemm_async_copy = 0, // tf32 MMA shmem using kernel with async_copy
    tf32mma_shmem_gemm            = 1, // tf32 MMA shmem using kernel normal copy (without async_copy).
    simple_tf32mma_gemm           = 2  // tf32 MMA non-shmem using simple kernel.
};

const char *kernelNames[] = {"compute_tf32gemm_async_copy", "compute_tf32gemm", "simple_wmma_tf32gemm"};

using namespace nvcuda;

// 主机直接生成 0.0f、1.0f 和 2.0f。它们都能用 TF32 精确表示，难以用这组数据观察输入转换的误差。
// 可在同目录的交互图中另取 x = 1 + 2⁻¹²，对照 x × 1 + 1 × (−1) 的结果。该算例不改变这里的随机输入。
__host__ void init_host_matrices(float *a, float *b, float *c)
{
    for (int i = 0; i < M_GLOBAL; i++) {
        for (int j = 0; j < K_GLOBAL; j++) {
            a[i * K_GLOBAL + j] = (float)(rand() % 3);
        }
    }

    for (int i = 0; i < N_GLOBAL; i++) {
        for (int j = 0; j < K_GLOBAL; j++) {
            // B 的外层 i 是列号，内层 j 是行号。连续的 4096 个 float 对应同一列，便于和 A 的一行同时沿 p 前进。
            b[i * K_GLOBAL + j] = (float)(rand() % 3);
        }
    }

    for (int t = 0; t < M_GLOBAL * N_GLOBAL; t++) {
        c[t] = (float)(rand() % 3);
    }
}

// 【1 号　普通复制】与 0 号一起读。重点对照同一段 16 字节在两种写法中如何确定起点。
// 这里使用 int4 进行等宽搬运，保留 4 个 float 的位模式。没有把浮点数逐个转换成整数。
__global__ void compute_tf32gemm(const float *A, const float *B, const float *C, float *D, float alpha, float beta)
{
#if __CUDA_ARCH__ >= 800
    // 动态共享内存按阶段复用。缓存 A、B 时每条按 72 个 float 寻址，缓存 C、D 时用指针手算 128 列。
    // __CUDA_ARCH__ 是编译设备代码时的目标架构。main 还会在运行时检查实际设备。
    extern __shared__ float shmem[][CHUNK_K * K + SKEW_FLOAT];

    // Warp and lane identification.
    const unsigned int warpId = threadIdx.x / WARP_SIZE;
    const unsigned int laneId = threadIdx.x % WARP_SIZE;

    // Offset in shared memory from which the B matrix is stored.
    // 共享行 0～127 放 A 的 128 行，行 128～255 放 B 的 128 列。两者的第二维都是点积下标在本批的偏移。
    const size_t shmem_idx_b_off = BLOCK_COL_TILES * M;

    // This pointer is used to access the C and D matrix tiles this warp computes.
    // 计算按矩形划分，warp w 从局部 [(w / 2) × 32][(w % 2) × 64] 开始，目标 [18][19] 属于 warp 0。
    float *shmem_warp_tile_ptr = (float *)&shmem[0][0] + (warpId / BLOCK_ROW_WARPS) * SHMEM_STRIDE * N * BLOCK_ROW_WARPS
                               + (warpId % BLOCK_ROW_WARPS) * SHMEM_OFFSET;

    // This pointer is used to stream the C and D matrices block-wide tile to and from shared memory.
    // 搬 C、D 时每个 warp 负责 16 个完整行，目标由 warp 1 搬。stream 是这个指针名的一部分，与 CUDA 流无关。
    float *shmem_warp_stream_ptr = (float *)&shmem[0][0] + warpId * SHMEM_STRIDE * N;

    // Adjust the beta scaler, as it'll be multiplied by alpha at the end of
    // each tile computation. Technically this is not generally correct (may result
    // in a loss of precision). Zero still needs to be specially handled though.
    // 想把 C 直接当作累加器的初值，先乘 β / α，最后整体乘 α。默认 β / α = 1.2f / 1.1f，约为 1.090909。
    // 这里是浮点除法，和 IMMA 中的整数除法不同。有限精度下可能有舍入差，α = 0 时也不能使用这种推法。
    beta /= alpha;

    // Each CTA slides along the 128 x 128 tiles from the top left corner of the matrix to the
    // right and down, and selects the next tile to compute. Once there's no such tile,
    // all warps in this CTA exit.
    // 一行有 8192 / 128 = 64 个大块。D[146][147] 在大块 (1,1)，block_pos = 65。坐标换算详见 0 号。
    for (unsigned int block_pos = blockIdx.x;; block_pos += gridDim.x) {
        const unsigned int block_tile_i = ((block_pos * BLOCK_ROW_TILES) / N_TILES) * (BLOCK_COL_TILES);
        const unsigned int block_tile_j = (block_pos * BLOCK_COL_TILES) % N_TILES;

        // Stop when there are no more D matrix tiles to compute in this CTA.
        if (block_tile_i >= M_TILES) {
            break;
        }

        // This warp's pointer to the C matrix data to copy memory from to shared memory.
        const size_t gmem_idx                 = (block_tile_i + warpId) * M * GLOBAL_MEM_STRIDE + block_tile_j * N;
        const float *src_gmem_warp_stream_ptr = &C[gmem_idx];

        // Stream multiple C tiles to shared memory.
        // 每个 lane 先以 float* 定位行首，再按 int4* 加 laneId。lane 4从本行第 16 列起搬 4 项。
        // 32 个 lane 刚好搬完 128 列，循环 16 行。8 个 warp 合计填满 128 × 128 个 float。
#pragma unroll
        for (int i = 0; i < N; i++) {
            *((int4 *)(shmem_warp_stream_ptr + SHMEM_STRIDE * i) + laneId) =
                *((int4 *)(src_gmem_warp_stream_ptr + GLOBAL_MEM_STRIDE * i) + laneId);
        }

        // 等全块写完 C。计算矩形可能跨过两个搬运 warp 的分界线，warp 0 随后要读到 warp 1 写入的数据。
        __syncthreads();

        // These fragments will accumulate the result of A and B matrix fragment multiplications
        // along the K_GLOBAL dimension.
        // 每个 warp 持有 2 × 4 张 FP32 累加器片段。声明在分批循环外，才能保留前面各批的部分和。
        wmma::fragment<wmma::accumulator, M, N, K, float> c[WARP_COL_TILES][WARP_ROW_TILES];

        // Load the C matrix tiles into fragments from shared memory.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
                const float *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * N + j * N;

                wmma::load_matrix_sync(c[i][j], tile_ptr, SHMEM_STRIDE, C_LAYOUT);
            }
        }

        // 等所有 warp 把 C 读进片段，才允许 A、B 覆盖同一片共享内存。下面缩放只读写各线程的片段成员。
        __syncthreads();

        // Scale the C matrix.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
#pragma unroll
                for (int t = 0; t < c[i][j].num_elements; t++) {
                    c[i][j].x[t] *= beta;
                }
            }
        }

        // Select what warp copies what matrix to shared memory.
        // Warps 0-3 copy the A matrix, warps 4-7 copy the B matrix.
        // warp 0～3 各负责 A 的 32 行，warp 4～7 各负责 B 的 32 列。对于大块 65，warp 0 和 4 都从全局编号 128 开始。
        const float *warp_ptr =
            (warpId < (WARPS_PER_BLOCK / 2))
                ? (&A[block_tile_i * M * K_GLOBAL] + M * K_GLOBAL * (warpId % (WARPS_PER_BLOCK / 2)) * 2)
                : (&B[block_tile_j * N * K_GLOBAL] + N * K_GLOBAL * (warpId % (WARPS_PER_BLOCK / 2)) * 2);

        // Go through the global K dimension by a fixed step at a time.
        // tile_k 的单位为 8 项。取 0、8、16、…、504，对应 p 的批起点 0、64、128、…、4032。
#pragma unroll
        for (int tile_k = 0; tile_k < K_TILES; tile_k += CHUNK_K) {
            // Copy slices of the A and B matrices to shared memory.
            // The first half of the warps in the CTA copy the A matrix, the rest copy the B matrix.
            size_t shmem_idx = warpId < (WARPS_PER_BLOCK / 2)
                                 ? (M * (warpId % (WARPS_PER_BLOCK / 2)) * 2)
                                 : (N * (warpId % (WARPS_PER_BLOCK / 2)) * 2 + shmem_idx_b_off);

            // First half of the warp copies the first row / column of the matrix,
            // the second half of the warp copies the next.
            // lane_ptr 只加批起点与组内行偏移，暂时指向该条的开头。lane 1 与 lane 17 分处两组，
            // 分别选第 0 和第 1 条。两者都要到下面的 int4 读写位置才加上组内偏移。
            const float *lane_ptr = (warp_ptr + tile_k * K + (laneId / CHUNK_COPY_LINE_LANES) * K_GLOBAL);

            // Shift the second half of the warp to the next row / column in the shared memory.
            shmem_idx += laneId / CHUNK_COPY_LINE_LANES;

#pragma unroll
            for (int i = 0; i < ((WARP_SIZE / 2) / CHUNK_COPY_LINES_PER_WARP) * 2; i++) {
                // Copy 16 bytes at once in each lane.
                // 默认 laneId % 16 为 1 时，指针在转成 int4* 后加 1，前进 16 字节，取本条的 4～7 号 float。
                // 异步版则在计算 float* 时直接加 4。比较两处 lane_ptr 要把复制语句中的偏移也算进去。
                *((int4 *)&shmem[shmem_idx][0] + (laneId % CHUNK_COPY_LINE_LANES)) =
                    *((int4 *)lane_ptr + (laneId % CHUNK_COPY_LINE_LANES));

                // Advance the global memory pointer and the shared memory index.
                // 下一轮跨 2 行 A 或 2 列 B。显存加 8192 个 float，共享行号加 2，实际跨 144 个 float。
                lane_ptr = lane_ptr + K_GLOBAL * CHUNK_COPY_LINES_PER_WARP;
                shmem_idx += CHUNK_COPY_LINES_PER_WARP;
            }

            // 先等本批 A、B 写完，再让所有计算 warp 读取。普通复制没有需要另外等待的 pipeline。
            __syncthreads();

            // Compute a grid of C matrix tiles in each warp.
            // 一批做 8 步，每步取 8 项。A 的两个片段分别覆盖上下 16 行，B 的四个片段分别覆盖左右四组 16 列。
#pragma unroll
            for (int k_step = 0; k_step < CHUNK_K; k_step++) {
                wmma::fragment<wmma::matrix_a, M, N, K, wmma::precision::tf32, wmma::row_major> a[WARP_COL_TILES];
                wmma::fragment<wmma::matrix_b, M, N, K, wmma::precision::tf32, wmma::col_major> b[WARP_ROW_TILES];

#pragma unroll
                for (int i = 0; i < WARP_COL_TILES; i++) {
                    size_t       shmem_idx_a = (warpId / BLOCK_ROW_WARPS) * M * BLOCK_ROW_WARPS + (i * M);
                    const float *tile_ptr    = &shmem[shmem_idx_a][k_step * K];

                    // 第三个参数按元素给出两条之间的真实跨度 72。第一条中只读当前步骤的 8 项，跳到下一条仍需跨 72。
                    wmma::load_matrix_sync(a[i], tile_ptr, K * CHUNK_K + SKEW_FLOAT);
#pragma unroll
                    for (int t = 0; t < a[i].num_elements; t++) {
                        // 各线程只改自己的片段副本。共享内存中的 float 保持原样，其他 warp 读到的仍是原始输入。
                        a[i].x[t] = wmma::__float_to_tf32(a[i].x[t]);
                    }
#pragma unroll
                    for (int j = 0; j < WARP_ROW_TILES; j++) {
                        // 同一步内，上下两排输出共用 B 的四张片段。i = 0 时加载并转换，i = 1 时直接重用。
                        if (i == 0) {
                            // Load the B matrix fragment once, because it is going to be reused
                            // against the other A matrix fragments.
                            size_t       shmem_idx_b = shmem_idx_b_off + (WARP_ROW_TILES * N) * (warpId % 2) + (j * N);
                            const float *tile_ptr    = &shmem[shmem_idx_b][k_step * K];

                            wmma::load_matrix_sync(b[j], tile_ptr, K * CHUNK_K + SKEW_FLOAT);
#pragma unroll
                            for (int t = 0; t < b[j].num_elements; t++) {
                                b[j].x[t] = wmma::__float_to_tf32(b[j].x[t]);
                            }
                        }

                        // warp 的 32 个线程协作执行 Tensor Core 乘加，c[i][j] 同时是旧的加数和新的目的片段。
                        wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
                    }
                }
            }

            // 全块读完本批再覆盖。最后一批之后共享内存还要交还给 D，所以最后一次同步也有用。
            __syncthreads();
        }

        // Store the D fragments to shared memory.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
#pragma unroll
                // Uniform, point-wise transformations of ALL fragment elements by ALL threads in the
                // warp are well-defined even though element indices within fragment storage are not defined.
                // 把 α 乘回包含全部点积和 (β / α) × C 的累加器，随后整个 warp 将结果按行放到共享内存。
                for (int t = 0; t < c[i][j].num_elements; t++)
                    c[i][j].x[t] *= alpha;

                float *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * N + j * N;

                wmma::store_matrix_sync(tile_ptr, c[i][j], SHMEM_STRIDE, C_LAYOUT);
            }
        }

        // 等所有计算矩形写完，再由负责连续整行的 warp 把 D 搬到显存。
        __syncthreads();

        // Now that shared memory contains all the D tiles, stream them to global memory.
        float *dst_gmem_warp_stream_ptr = &D[gmem_idx];

#pragma unroll
        for (int i = 0; i < N; i++) {
            *((int4 *)(dst_gmem_warp_stream_ptr + GLOBAL_MEM_STRIDE * i) + laneId) =
                *((int4 *)(shmem_warp_stream_ptr + SHMEM_STRIDE * i) + laneId);
        }

        // 等所有 warp 读走 D，下一轮 block_pos 才能用新一块 C 覆盖这片空间。
        __syncthreads();
    }
#endif
}

// 【0 号　默认异步复制】沿 D[146][147] 走一遍。先跟 C，接着跟 p = 5 这对输入，最后跟 D。
// 复制循环的 i 表示轮次，计算循环的 i 表示上下两排片段。它们是不同的局部变量。
__global__ void
compute_tf32gemm_async_copy(const float *A, const float *B, const float *C, float *D, const float alpha, float beta)
{
#if __CUDA_ARCH__ >= 800
    // 共享内存由启动参数 SHMEM_SZ 指定。C 搬入、A 和 B 分批缓存、D 搬出，三个阶段共用同一块存储。
    extern __shared__ float shmem[][CHUNK_K * K + SKEW_FLOAT];

    // Warp and lane identification.
    // 线程号 = warpId × 32 + laneId。线程 1 和 145 搬本例跟踪的 A、B，线程 36 搬 C、D。
    // 这个编号只描述搬运分工。不能据此反推某个矩阵元素最终存在哪个线程的片段成员中。
    const unsigned int warpId = threadIdx.x / WARP_SIZE;
    const unsigned int laneId = threadIdx.x % WARP_SIZE;

    // This pointer is used to access the C and D matrix tiles this warp computes.
    // 计算时一排放两个 warp，每个宽 64、高 32。warp 0 覆盖局部行 0～31、列 0～63。
    // 其 c[1][1] 从局部 [16][16] 开始，目标 [18][19] 落在这张小表的 [2][3]。
    float *shmem_warp_tile_ptr = (float *)&shmem[0][0] + (warpId / BLOCK_ROW_WARPS) * SHMEM_STRIDE * N * BLOCK_ROW_WARPS
                               + (warpId % BLOCK_ROW_WARPS) * SHMEM_OFFSET;

    // This pointer is used to stream the C and D matrices block-wide tile to and from shared memory.
    // 搬 C、D 时一排给一个 warp，warp 1 负责局部 16～31 行的全部 128 列，基址为 16 × 128 = 2048。
    float *shmem_warp_stream_ptr = (float *)&shmem[0][0] + warpId * SHMEM_STRIDE * N;

    // Offset in shared memory from which the B matrix is stored.
    constexpr size_t shmem_idx_b_off = BLOCK_COL_TILES * M;

    // Adjust the beta scaler, as it'll be multiplied by alpha at the end of
    // each tile computation. Technically this is not generally correct (may result
    // in a loss of precision). Zero still needs to be specially handled though.
    // 先把比例改成 β / α，用 (β / α) × C 初始化累加器。最后再统一乘 α。这一变形要求 α 非零。
    beta /= alpha;

    // 每个线程有自己的 pipeline。shape4 表示源和目的地址满足 float4 对齐，复制长度为 16 字节。
    // 传入的是 float*，所以偏移要用 float 的个数。左移 2 位相当于乘 4，正好跳过一组 4 个 float。
    // 这里每批提交完就等待，随后才用这一批计算。没有额外一块缓冲区同时预取下一批 A、B。
    cuda::pipeline<cuda::thread_scope_thread> pipe       = cuda::make_pipeline();
    const auto                                shape4     = cuda::aligned_size_t<alignof(float4)>(sizeof(float4));
    constexpr int                             loadStride = 2; // load 4 floats, so left-shift by 2.

    // Each CTA slides along the 128 x 128 tiles from the top left corner of the matrix to the
    // right and down, and selects the next tile to compute. Once there's no such tile,
    // all warps in this CTA exit.
    // 【1　从大矩阵找到输出块】大块坐标为 (146 / 128, 147 / 128) = (1, 1)，每行 64 块，故位置为 65。
    // block_pos 是任务编号。一个 CUDA 线程块可以按 gridDim.x 为步长，先后处理多个这样的任务。
    for (unsigned int block_pos = blockIdx.x;; block_pos += gridDim.x) {
        // block_tile_i = (65 × 8 / 512) × 8 = 8，block_tile_j = (65 × 8) % 512 = 8。
        // 单位为 16 × 16 小块。左上角为 [8 × 16][8 × 16] = [128][128]，目标减去它得到局部 [18][19]。
        const unsigned int block_tile_i = ((block_pos * BLOCK_ROW_TILES) / N_TILES) * (BLOCK_COL_TILES);
        const unsigned int block_tile_j = (block_pos * BLOCK_COL_TILES) % N_TILES;

        // Stop when there are no more D matrix tiles to compute in this CTA.
        if (block_tile_i >= M_TILES) {
            break;
        }

        // This warp's pointer to the C matrix data to copy memory from to shared memory.
        // 【2　搬入 C】warp 1 从全局第 (8 + 1) × 16 = 144 行、第 8 × 16 = 128 列开始。
        // gmem_idx = 144 × 8192 + 128 = 1179776。这里和下面的共享下标均以 float 为单位。
        const size_t gmem_idx                 = (block_tile_i + warpId) * M * GLOBAL_MEM_STRIDE + block_tile_j * N;
        const float *src_gmem_warp_stream_ptr = &C[gmem_idx];

        // Stream multiple C tiles to shared memory.
        // 本循环每轮搬 1 个完整行。线程 36 是 warp 1 的 lane 4，列偏移 4 << 2 = 16。
        // i = 2 时，它把 C[146][144～147] 从显存下标 1179776 + 2 × 8192 + 16 = 1196176 起的 4 项，
        // 搬到共享下标 2048 + 2 × 128 + 16 = 2320 起的 4 项。最后一项就是目标 C[146][147]。
#pragma unroll
        for (int i = 0; i < N; i++) {
            // acquire 准备提交，memcpy_async 描述本次复制，commit 提交这一批。提交后不能假定数据已经可读。
            pipe.producer_acquire();
            cuda::memcpy_async(&shmem_warp_stream_ptr[(SHMEM_STRIDE * i) + (laneId << loadStride)],
                               &src_gmem_warp_stream_ptr[(GLOBAL_MEM_STRIDE * i) + (laneId << loadStride)],
                               shape4,
                               pipe);
            pipe.producer_commit();
        }
        // Now wait for all the above issued 8 batches to complete.
        // 这里按上方循环上界 N = 16 计数，每个线程实际执行 16 次 commit。英文的 8 与当前代码不符。
        // wait_prior<0> 等此前提交的复制全部完成。再做块同步，warp 0 才能安全读取 warp 1 搬来的 C。
        cuda::pipeline_consumer_wait_prior<0>(pipe);
        __syncthreads();

        // These fragments will accumulate the result of A and B matrix fragment multiplications
        // along the K_GLOBAL dimension.
        // c 的每个元素都是一整张 16 × 16 的 FP32 累加器片段。C 无须经过 __float_to_tf32。
        wmma::fragment<wmma::accumulator, M, N, K, float> c[WARP_COL_TILES][WARP_ROW_TILES];

        // Load the C matrix tiles into fragments from shared memory.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
                const float *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * N + j * N;

                // warp 0 在 i = 1、j = 1 时从共享下标 16 × 128 + 16 = 2064 开始装入。
                // 片段内的 [2][3] 对应 2064 + 2 × 128 + 3 = 2323，正是线程 36 写入的第四项。
                wmma::load_matrix_sync(c[i][j], tile_ptr, SHMEM_STRIDE, C_LAYOUT);
                // Scale the C matrix.
#pragma unroll
                for (int t = 0; t < c[i][j].num_elements; t++) {
                    c[i][j].x[t] *= beta;
                }
            }
        }
        // consumer_release 表示消费阶段结束。还要全块会合，保证各 warp 都已读完 C，才能覆盖共享内存。
        pipe.consumer_release();

        // sync here so that shared memory can then be used for loading A & B matrices.
        __syncthreads();

        // Select what warp copies what matrix to shared memory.
        // Warps 0-3 copy the A matrix, warps 4-7 copy the B matrix.
        // 【3　切换为 A、B 布局】每个 warp 负责 32 条。大块 65 中，warp 0～3 从 A 第 128、160、192、224 行开始，
        // warp 4～7 从 B 第 128、160、192、224 列开始。B 按列存，连续内存沿着它的行号 p 增长。
        const float *warp_ptr =
            (warpId < (WARPS_PER_BLOCK / 2))
                ? (&A[block_tile_i * M * K_GLOBAL] + M * K_GLOBAL * (warpId % (WARPS_PER_BLOCK / 2)) * 2)
                : (&B[block_tile_j * N * K_GLOBAL] + N * K_GLOBAL * (warpId % (WARPS_PER_BLOCK / 2)) * 2);

        // 默认每轮 2 条，32 / 2 = 16 轮。laneLoadElem = (laneId % 16) × 4，stridePerLaneCopy = laneId / 16。
        // 线程 1 是 warp 0 的 lane 1，负责 A 每对行中的前一行，偏移 4，取 4～7 号 float。
        // 线程 145 是 warp 4 的 lane 17，负责 B 每对列中的后一列，偏移同为 4。两者都能搬到 p = 5。
        constexpr int chunksPerLane     = ((WARP_SIZE / 2) / CHUNK_COPY_LINES_PER_WARP) * 2;
        const int     laneLoadElem      = (laneId % CHUNK_COPY_LINE_LANES) << loadStride;
        const int     stridePerLaneCopy = (laneId / CHUNK_COPY_LINE_LANES);
        // Go through the global K dimension by a fixed step at a time.
        // tile_k 每加 8，批起点就前进 8 × 8 = 64 项。首批取 p = 0～63，下一批取 64～127，直到 4095。
        // 下面三个变量的单位分别是 WMMA 片段数 tile_k、片段宽度 K、组内元素偏移 laneLoadElem。
#pragma unroll
        for (int tile_k = 0; tile_k < K_TILES; tile_k += CHUNK_K) {
            // Copy slices of the A and B matrices to shared memory.
            // The first half of the warps in the CTA copy the A matrix, the rest copy the B matrix.
            // As for tf32 MMA  M == N we use M for warp 4-7 + shmem_idx_b_off.
            // A 沿用行号 0～127，B 的每一列在共享内存中连续放一条，起始行号再加 shmem_idx_b_off = 128。
            // warp 0 和 4 的起始共享行号分别为 0、128。先按 lane 所属组加 0 或 1，再由复制循环每轮加 2。
            size_t shmem_idx =
                (M * (warpId % (WARPS_PER_BLOCK / 2)) * 2) + ((warpId / (WARPS_PER_BLOCK / 2)) * shmem_idx_b_off);
            // First half of the warp copies the first row / column of the matrix,
            // the second half of the warp copies the next.
            // lane_ptr 到这里仅算出地址。首批的线程 1 指向 A[128][4]，线程 145 指向 B[4][129]。
            // 1 号普通版把最后的 +4 留到复制语句，用 int4* 加 1 表示。0 号这里已经加上，复制时不要重复计算。
            const float *lane_ptr = (warp_ptr + tile_k * K + stridePerLaneCopy * K_GLOBAL + laneLoadElem);

            // Shift the second half of the warp to the next row / column in the shared memory.
            shmem_idx += stridePerLaneCopy;

            // 局部行 18 = 9 × 2 + 0，局部列 19 = 9 × 2 + 1。所以两个线程都在 i = 9 时搬到要跟踪的数据。
            // 线程 1 读 A[146][4～7]，写 shmem[18][4～7]。线程 145 读 B[4～7][147]，写 shmem[147][4～7]。
#pragma unroll
            for (int i = 0; i < chunksPerLane; i++) {
                // Copy 16 bytes at once in each lane.
                pipe.producer_acquire();
                // p = 5 是这 4 项中的第二项。A 的显存下标 146 × 4096 + 5 = 598021，共享下标 18 × 72 + 5 = 1301。
                // B 的显存下标 147 × 4096 + 5 = 602117，共享下标 (128 + 19) × 72 + 5 = 10589。
                // 对比 IMMA，两边的显存元素下标相同，因为点积长度同为 4096。这里每项 4 字节，字节偏移会放大 4 倍。
                cuda::memcpy_async(&shmem[shmem_idx][laneLoadElem], lane_ptr, shape4, pipe);
                pipe.producer_commit();

                // Advance the global memory pointer and the shared memory index.
                // 本次地址已提交，可以修改线程自己的指针变量。下一轮跨 2 × 4096 个 float，即 32768 字节。
                // 共享行号加 2，跨 2 × 72 个 float，即 576 字节。i = 10 时去搬 A 第 148 行和 B 第 149 列。
                lane_ptr = lane_ptr + K_GLOBAL * CHUNK_COPY_LINES_PER_WARP;
                shmem_idx += CHUNK_COPY_LINES_PER_WARP;
            }

            // 先等此前提交的复制完成，再等整个 block 的线程到齐。warp 0 计算时会用到 warp 4 搬来的 B。
            // 只等待自己发出的复制，无法保证其他 warp 都已写好。
            cuda::pipeline_consumer_wait_prior<0>(pipe);
            __syncthreads();

            // Compute a grid of C matrix tiles in each warp.
            // 【4　沿点积分步计算】p = tile_k × 8 + k_step × 8 + 片段内下标。每一批做 8 步。
            // p = 5 在首批第 0 步，p = 13 在首批第 1 步，p = 69 在下一批第 0 步，三者的片段内下标均为 5。
            // 每个输出累计 64 批 × 8 步 × 8 项 = 4096 项。换步时重新取 a、b，外层的 c 一直保留。
#pragma unroll
            for (int k_step = 0; k_step < CHUNK_K; k_step++) {
                wmma::fragment<wmma::matrix_a, M, N, K, wmma::precision::tf32, wmma::row_major> a[WARP_COL_TILES];
                wmma::fragment<wmma::matrix_b, M, N, K, wmma::precision::tf32, wmma::col_major> b[WARP_ROW_TILES];

#pragma unroll
                for (int i = 0; i < WARP_COL_TILES; i++) {
                    size_t       shmem_idx_a = (warpId / BLOCK_ROW_WARPS) * M * BLOCK_ROW_WARPS + (i * M);
                    const float *tile_ptr    = &shmem[shmem_idx_a][k_step * K];

                    // warp 0 在首批第 0 步取 a[1] 时，从 shmem[16][0] 以行跨度 72 装入 16 × 8。
                    // 其中 [2][5] 对应 shmem[18][5]，即线程 1 搬来的 A[146][5]。这里的逻辑坐标独立于线程局部的 x[t]。
                    wmma::load_matrix_sync(a[i], tile_ptr, K * CHUNK_K + SKEW_FLOAT);

                    // 每个线程转换自己持有的 A 片段成员。显存、共享内存中的 float 都没有被改写。
#pragma unroll
                    for (int t = 0; t < a[i].num_elements; t++) {
                        a[i].x[t] = wmma::__float_to_tf32(a[i].x[t]);
                    }
#pragma unroll
                    for (int j = 0; j < WARP_ROW_TILES; j++) {
                        // 先用 i = 0 装入并转换 b[0～3]，与上面 16 行 A 配对。到 i = 1 时，同一组 B 与下面 16 行 A 配对。
                        // 分支条件 i 在整个 warp 中一致，所有 lane 都会一起进入或跳过这次装载。
                        if (i == 0) {
                            // Load the B matrix fragment once, because it is going to be reused
                            // against the other A matrix fragments.
                            size_t       shmem_idx_b = shmem_idx_b_off + (WARP_ROW_TILES * N) * (warpId % 2) + (j * N);
                            const float *tile_ptr    = &shmem[shmem_idx_b][k_step * K];

                            // 同一步的 b[1] 从 shmem[128 + 16][0] 按列主序装入 8 × 16。B 的片段坐标 [5][3]，
                            // 对应共享 [144 + 3][5]，正是线程 145 搬来的 B[5][147]。同样要先转成 TF32 精度。
                            wmma::load_matrix_sync(b[j], tile_ptr, K * CHUNK_K + SKEW_FLOAT);
#pragma unroll
                            for (int t = 0; t < b[j].num_elements; t++) {
                                b[j].x[t] = wmma::__float_to_tf32(b[j].x[t]);
                            }
                        }

                        // i = 1、j = 1 时，warp 0 把 a[1] 与 b[1] 的乘积累加到 c[1][1]。
                        // 对其中 [2][3]，这一步加入 p = 0～7 的 8 个乘积，刚才的 [2][5] × [5][3] 只是其中一项。
                        // 一次调用同时更新整张 16 × 16 表。具体使用哪些机器指令由编译器和目标架构决定。
                        wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
                    }
                }
            }
            pipe.consumer_release();
            // 等所有 warp 用完这一批。p = 69 会复用 p = 5 的两个共享位置，不能在别的 warp 读完前覆盖。
            // 最后一批结束后，接下来写入 D 的线程也要等所有输入读取完成。
            __syncthreads();
        }

        // Store the D fragments to shared memory.
        // 【5　写回 D】先乘回 α，再按 C、D 的行跨度 128 把矩形写进共享内存。
        // warp 0 把 c[1][1] 的 [2][3] 放回共享下标 2323。这里没有再把输出转为 TF32。
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
#pragma unroll
                // Uniform, point-wise transformations of ALL fragment elements by ALL threads in the
                // warp are well-defined even though element indices within fragment storage are not defined.
                for (int t = 0; t < c[i][j].num_elements; t++)
                    c[i][j].x[t] *= alpha;

                float *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * N + j * N;

                wmma::store_matrix_sync(tile_ptr, c[i][j], SHMEM_STRIDE, C_LAYOUT);
            }
        }

        // 等所有计算 warp 写完，接下来才可以换成整行分工。
        __syncthreads();

        // Now that shared memory contains all the D tiles, stream them to global memory.
        float *dst_gmem_warp_stream_ptr = &D[gmem_idx];

        // 线程 36 在 i = 2 读共享下标 2320～2323，写回显存下标 1196176～1196179。
        // 最后一项在 D[146][147]。float4 和上面的 int4 每次都搬 16 字节，此处是普通向量写回。
#pragma unroll
        for (int i = 0; i < N; i++) {
            *((float4 *)(dst_gmem_warp_stream_ptr + GLOBAL_MEM_STRIDE * i) + laneId) =
                *((float4 *)(shmem_warp_stream_ptr + SHMEM_STRIDE * i) + laneId);
        }

        // 等这一块 D 完全搬走，才允许下一轮 block_pos 复用共享内存装 C。
        __syncthreads();
    }
#endif
}

// Performs an MxNxK tf32 GEMM (C=alpha*A*B + beta*C) assuming:
//  1) Matrices are packed in memory.
//  2) M, N and K are multiples of 16, 16 and 8 respectively.
//  3) A is row major, B is column major matrix.
// Note: This is a less performant version of the compute_tf32gemm kernel. It is designed for
//       demonstration purposes only to show the CUDA WMMA API use without relying on
//       availability of the shared memory.
// 【2 号　建议先读这里】A、B、C、D 的参数都是 float*。顺着加载、转换、乘加、合并系数、写回这五步读。
// 和 0、1 号一样，simple 版本也用 Tensor Core。每个 warp 只管一张输出片段，不显式申请共享内存。
__global__ void
simple_wmma_tf32gemm(float *a, float *b, float *c, float *d, int m_ld, int n_ld, int k_ld, float alpha, float beta)
{
#if __CUDA_ARCH__ >= 800
    // Leading dimensions. Packed with no transpositions.
    // A 按行，B 按列，沿 p 都连续，每换一行 A 或一列 B 都跨 4096 个 float。
    // C、D 按行，换一行跨 8192 个 float。这里写的是紧密存储的跨度，有额外行尾填充时要使用真实跨度。
    int lda = k_ld;
    int ldb = k_ld;
    int ldc = n_ld;

    // Tile using a 2D grid
    // 按 main 的 blockDim = (128, 4)，同一个 y 下有 4 个 warp。warpM、warpN 分别是输出小块的行号和列号。
    // D[146][147] 落在 (9,9)，由 block (2,2) 里 y = 1、x = 32～63 的线程共同计算。
    // 左上角 [144][144]，目标在片段内是 [2][3]。这里直接按 16 分块，无须先找 128 × 128 的大块。
    int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    int warpN = (blockIdx.y * blockDim.y + threadIdx.y);

    // Declare the fragments
    // precision::tf32 描述乘法输入精度。load_matrix_sync 仍接收 float 指针，转换要在下面显式完成。
    // a_frag 为 16 × 8，b_frag 为 8 × 16，acc_frag 与 c_frag 都是 16 × 16 的 float 片段。
    // 整个 warp 共同持有每张片段。不要把 .x[t] 当成完整矩阵按行展开后的第 t 项。
    wmma::fragment<wmma::matrix_a, M, N, K, wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, M, N, K, wmma::precision::tf32, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, M, N, K, float>                               acc_frag;
    wmma::fragment<wmma::accumulator, M, N, K, float>                               c_frag;

    // 从零开始求点积。与 0、1 号不同，简版到求和完成后才把 C 引入。
    wmma::fill_fragment(acc_frag, 0.0f);

    // Loop over k
    // i 在这里直接按元素计数，取 0、8、16、…、4088，共 512 步。每步每个输出加入 8 项。
    // 等价于分块版中的 i = tile_k × K + k_step × K。
    for (int i = 0; i < k_ld; i += K) {
        int aCol = i;
        int aRow = warpM * M;

        // int bCol = i;
        // int bRow = warpN * N;
        // 看生效的两行。B 的逻辑行号为 i，起始列为 warpN × 16。B 按列主序存储，所以列号乘 ldb。
        int bCol = warpN * N;
        int bRow = i;

        // Bounds checking
        // 这里只检查片段左上角。M、N、K 的全局长度分别为 16、16、8 的整数倍，整个片段都落在矩阵内。
        if (aRow < m_ld && aCol < k_ld && bRow < k_ld && bCol < n_ld) {
            // Load the inputs
            // 第 0 步从 A[144][0] 和 B[0][144] 装入。前者覆盖行 144～159、列 0～7，后者覆盖行 0～7、列 144～159。
            // 两个指针分别相对 A、B 跨 144 × 4096 = 589824 个 float。此时仍保留原输入值。
            wmma::load_matrix_sync(a_frag, a + aCol + aRow * lda, lda);
            wmma::load_matrix_sync(b_frag, b + bRow + bCol * ldb, ldb);

            // 【精度变化发生在这里】__float_to_tf32 的形参和返回类型都是 float，返回的数值具有 TF32 精度，
            // 用于后面的 Tensor Core 乘法。各线程遍历自己持有的 num_elements 项，一起完成整个片段的转换。
            // 以 Ampere 为例，FP32 有 8 位指数、23 位显式尾数，TF32 有 8 位指数、10 位显式尾数。两者的数量级范围相近。
            // 取 x = 1 + 2⁻¹² = 1.000244140625。在 [1,2) 内按 2⁻¹⁰ 的间隔就近舍入，x 变成 1。
            // 这里改变了片段的数值精度。四个设备数组仍按 sizeof(float) 分配，不会把元素打包成 19 位存储。
#pragma unroll
            for (int t = 0; t < a_frag.num_elements; t++) {
                a_frag.x[t] = wmma::__float_to_tf32(a_frag.x[t]);
            }

            // B 同样转换。取一行 [x, 1, 0, …] 与一列 [1, −1, 0, …]，其余项全零，只看点积。
            // 用原输入可得 2⁻¹²。把 x 舍入为 1 后，点积变为 0，FP32 累加无法恢复输入阶段已经丢失的差值。
#pragma unroll
            for (int t = 0; t < b_frag.num_elements; t++) {
                b_frag.x[t] = wmma::__float_to_tf32(b_frag.x[t]);
            }
            // Perform the matrix multiplication
            // 这里才执行 warp 级矩阵乘加。第 4 个实参给出旧的部分和，第 1 个接收更新后的部分和。
            // 首步中 A 片段的 [2][5] 与 B 片段的 [5][3] 贡献给 [2][3]。后面 511 步继续累加同一位置。
            wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        }
    }

    // Load in the current value of c, scale it by beta, and add this our result scaled by alpha
    int cCol = warpN * N;
    int cRow = warpM * M;

    if (cRow < m_ld && cCol < n_ld) {
        // 从 C[144][144] 开始取原始 FP32 数据，按行跨度 ldc = 8192 读取，无须转换成 TF32。
        wmma::load_matrix_sync(c_frag, c + cCol + cRow * ldc, ldc, wmma::mem_row_major);

        // 两个片段类型相同且布局对应。对所有成员统一计算 α × 点积 + β × C，无须先找出 [2][3] 归哪个线程。
        for (int i = 0; i < c_frag.num_elements; i++) {
            c_frag.x[i] = alpha * acc_frag.x[i] + beta * c_frag.x[i];
        }

        // Store the output
        // 整个 warp 按行写回 D，目标落到 146 × 8192 + 147 = 1196179 号 float。简版无须经过共享内存转交。
        wmma::store_matrix_sync(d + cCol + cRow * ldc, c_frag, ldc, wmma::mem_row_major);
    }
#endif
}

// 【CPU 参考】仅在 CPU_DEBUG 打开时调用。主机直接用原始 float 输入和普通三重循环，未模拟 TF32 舍入。
// C 指向 main 传入的副本，结果就地覆盖该副本。
__host__ void matMultiplyOnHost(float *A,
                                float *B,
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
                // 令 i = 146、j = 147、k = 5，A 下标为 598021，B 下标为 602117，正好对应 0 号核函数跟踪的两个输入。
                temp += A[i * numAColumns + k] * B[j * numBRows + k];
            }

            // 这里与简版一样，点积结束后才合并 α、β。两个共享内存版本先缩放 C，浮点运算顺序不同。
            C[i * numCColumns + j] = temp * alpha + beta * C[i * numCColumns + j];
        }
    }
}

// 【主机入口】检查架构，分配并初始化矩阵，算共享内存预算，选择一个核函数，最后计时和清理。
int main(int argc, char **argv)
{
    printf("Initializing...\n");

    int dev = findCudaDevice(argc, (const char **)argv);

    cudaDeviceProp deviceProp;
    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, dev));

    // Tensor cores require a GPU of Volta (SM8X) architecture or higher.
    // 以实际判断为准。SM 8.0 对应 Ampere，Volta 为 SM 7.0。前面的 FP16 示例已经能使用 Tensor Core，
    // 这里额外需要 TF32 支持。计算能力 7.5 的 T400 会在此处走 EXIT_WAIVED，连简版也不会启动。
    if (deviceProp.major < 8) {
        printf("tf32TensorCoreGemm requires requires SM 8.0 or higher to use Tensor Cores.  Exiting...\n");
        exit(EXIT_WAIVED);
    }

    printf("M: %d (%d x %d)\n", M_GLOBAL, M, M_TILES);
    printf("N: %d (%d x %d)\n", N_GLOBAL, N, N_TILES);
    printf("K: %d (%d x %d)\n", K_GLOBAL, K, K_TILES);

    float *A_h = NULL;
    float *B_h = NULL;
    float *C_h = NULL;
#if CPU_DEBUG
    float *result_hD   = NULL;
    float *result_host = NULL;
#endif

    // CPU 先准备 A、B、C。打开 CPU_DEBUG 时再准备两个与 D 等大的数组，分别保存 GPU 返回值和 CPU 参考值。
    A_h = (float *)malloc(sizeof(float) * M_GLOBAL * K_GLOBAL);
    B_h = (float *)malloc(sizeof(float) * K_GLOBAL * N_GLOBAL);
    C_h = (float *)malloc(sizeof(float) * M_GLOBAL * N_GLOBAL);
#if CPU_DEBUG
    result_hD   = (float *)malloc(sizeof(float) * M_GLOBAL * N_GLOBAL);
    result_host = (float *)malloc(sizeof(float) * M_GLOBAL * N_GLOBAL);
#endif

    float *A = NULL;
    float *B = NULL;
    float *C = NULL;
    float *D = NULL;

    // A 为 8192 × 4096，B 为 4096 × 8192，各占 128 MiB。C、D 都是 8192 方阵，各占 256 MiB。
    // 只计这四个设备数组，合计 768 MiB。TF32 在本例中改变乘法精度，显存容量仍按每元素 4 字节核算。
    checkCudaErrors(cudaMalloc((void **)&A, sizeof(float) * M_GLOBAL * K_GLOBAL));
    checkCudaErrors(cudaMalloc((void **)&B, sizeof(float) * N_GLOBAL * K_GLOBAL));
    checkCudaErrors(cudaMalloc((void **)&C, sizeof(float) * M_GLOBAL * N_GLOBAL));
    checkCudaErrors(cudaMalloc((void **)&D, sizeof(float) * M_GLOBAL * N_GLOBAL));

    // 检查设备数组的首地址是否按 128 字节对齐。实际复制地址还要结合行跨度和 lane 偏移检查。
    assert(((unsigned long long)A) % 128 == 0);
    assert(((unsigned long long)B) % 128 == 0);
    assert(((unsigned long long)C) % 128 == 0);
    assert(((unsigned long long)D) % 128 == 0);

    init_host_matrices(A_h, B_h, C_h);

    printf("Preparing data for GPU...\n");

    // 输入拷贝与 D 的清零都在 start 之前。三个版本使用同一组输入，C 只读，结果另存到 D。
    checkCudaErrors(cudaMemcpy(A, A_h, sizeof(float) * M_GLOBAL * K_GLOBAL, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(B, B_h, sizeof(float) * N_GLOBAL * K_GLOBAL, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(C, C_h, sizeof(float) * M_GLOBAL * N_GLOBAL, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemset(D, 0, sizeof(float) * M_GLOBAL * N_GLOBAL));

    // 默认 A、B 同时缓存需要 2 × 128 × (64 + 8) × 4 = 73728 字节，即 72 KiB。
    // C 搬入与 D 写回各需要 128 × 128 × 4 = 64 KiB。三个阶段复用同一片存储，取最大值得 72 KiB。
    // 若 CHUNK_K = 4，A、B 合计仅 40 KiB，但 C、D 的需求不变，因此仍要为每个 block 申请 64 KiB。
    enum {
        // Compute the right amount of shared memory to request.
        // We need shared memory to hold per-CTA C and D matrix tiles, and to cache per-CTA chunks
        // of the A and B matrices. Therefore, the right amount to request is the maximum of those
        // two numbers.
        SHMEM_SZ = MAX(sizeof(float) * (BLOCK_COL_TILES * M) * (CHUNK_K * K + SKEW_FLOAT) * 2,
                       M * (BLOCK_ROW_WARPS * WARP_ROW_TILES) * N * (BLOCK_COL_WARPS * WARP_COL_TILES) * sizeof(float))
    };

    printf("Required shared memory size: %lu Kb\n", SHMEM_SZ / 1024UL);

    // 数学目标为 D = 1.1 × AB + 1.2 × C。系数和累加器使用 float，只有 A、B 的乘法输入转成 TF32。
    const float alpha = 1.1f;
    const float beta  = 1.2f;

    cudaEvent_t start, stop;

    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));
    checkCudaErrors(cudaEventRecord(start));

    // kernel to run - default (tf32mma_shmem_gemm_async_copy == 0)
    // 默认请求 0 号异步复制。-kernel=1 选普通复制，-kernel=2 选简版。一次运行只会启动其中一个版本。
    kernels selected_kernel = tf32mma_shmem_gemm_async_copy;

    if (checkCmdLineFlag(argc, (const char **)argv, "kernel")) {
        int kernel_number = getCmdLineArgumentInt(argc, (const char **)argv, "kernel");
        if (kernel_number < 3) {
            selected_kernel = (kernels)kernel_number;
        }
        else {
            printf("Error: kernel number should be between 0 to 2, you have entered %d\n", kernel_number);
            exit(EXIT_FAILURE);
        }
    }

    // If enough shared memory available on the GPU use high performant kernel
    // 这里初筛每个 SM 的共享内存总量。若不足，或用户指定 2 号，就进入下面的简版。
    // 单个 block 还受设备单块动态共享内存上限约束。设置属性或启动失败会报错，没有自动重试其他版本的逻辑。
    if ((deviceProp.sharedMemPerMultiprocessor >= SHMEM_SZ) && (selected_kernel != simple_tf32mma_gemm)) {
        printf("Computing using high performance kernel = %d - %s\n", selected_kernel, kernelNames[selected_kernel]);

        switch (selected_kernel) {
        case tf32mma_shmem_gemm_async_copy:
        default:
            // cudaFuncSetAttribute 设置这个核函数允许使用的动态共享内存上限。启动时第三项 SHMEM_SZ 指定实际字节数。
            // 网格发出 2 × SM 数量个 block，每块 256 个线程。这个乘 2 不能保证每个 SM 同时驻留两个 block。
            // 4096 个输出大块靠各 block 中的 block_pos 循环遍历。
            checkCudaErrors(cudaFuncSetAttribute(
                compute_tf32gemm_async_copy, cudaFuncAttributeMaxDynamicSharedMemorySize, SHMEM_SZ));
            checkKernelErrors(
                (compute_tf32gemm_async_copy<<<deviceProp.multiProcessorCount * 2, THREADS_PER_BLOCK, SHMEM_SZ>>>(
                    A, B, C, D, alpha, beta)));
            break;
        case tf32mma_shmem_gemm:
            // 1 号沿用同样的网格、线程块和共享内存大小，只把搬入过程换成普通向量读写。
            checkCudaErrors(
                cudaFuncSetAttribute(compute_tf32gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, SHMEM_SZ));
            checkKernelErrors((compute_tf32gemm<<<deviceProp.multiProcessorCount * 2, THREADS_PER_BLOCK, SHMEM_SZ>>>(
                A, B, C, D, alpha, beta)));
            break;
        }
#if CPU_DEBUG
        checkCudaErrors(cudaMemcpy(result_hD, D, sizeof(float) * M_GLOBAL * N_GLOBAL, cudaMemcpyDeviceToHost));
#endif
    }
    else {
        dim3 gridDim;
        dim3 blockDim;

        // blockDim.x must be a multple of warpSize
        // 128x4 means we have 16 warps and a block computes a 64x64 output tile
        // 简版每个 block 是 128 × 4 = 512 个线程，分成 4 × 4 个 warp。每个 warp 产出一张 16 × 16 小表。
        // 一个 block 覆盖 64 × 64 个输出，所以 gridDim = (128,128)。本次启动不申请动态共享内存。
        blockDim.x = 128;
        blockDim.y = 4;

        gridDim.x = (M_GLOBAL + (M * blockDim.x / 32 - 1)) / (M * blockDim.x / 32);
        gridDim.y = (N_GLOBAL + N * blockDim.y - 1) / (N * blockDim.y);

        printf("Computing... using simple_wmma_gemm kernel\n");
        simple_wmma_tf32gemm<<<gridDim, blockDim>>>(A, B, C, D, M_GLOBAL, N_GLOBAL, K_GLOBAL, alpha, beta);
#if CPU_DEBUG
        checkCudaErrors(cudaMemcpy(result_hD, D, sizeof(float) * M_GLOBAL * N_GLOBAL, cudaMemcpyDeviceToHost));
#endif
    }

    // stop 在所选核函数之后记录，CPU 等待它完成。CPU_DEBUG 打开时，分支内把 D 拷回主机也在计时范围内。
    // 事件从选核函数前就已开始记录，包含其间可能的空闲时间。这个数字不能单独反映 Tensor Core 指令耗时。
    checkCudaErrors(cudaEventRecord(stop));
    checkCudaErrors(cudaEventSynchronize(stop));

#if CPU_DEBUG
    printf("Verifying correctness of the computations...\n");

    memcpy(result_host, C_h, sizeof(float) * M_GLOBAL * N_GLOBAL);

    matMultiplyOnHost(A_h, B_h, result_host, alpha, beta, M_GLOBAL, K_GLOBAL, K_GLOBAL, N_GLOBAL, M_GLOBAL, N_GLOBAL);

    // 用绝对误差阈值 0.1 比较。若出现差异，用 i / 8192 和 i % 8192 还原行列。原例打印差异后仍返回 0。
    // 上面的教学点积相差约 0.000244，小于打印阈值。看不到 mismatch 不能证明精度完全相同。
    for (int i = 0; i < N_GLOBAL * M_GLOBAL; i++) {
        if (fabs(result_hD[i] - result_host[i]) > 0.1f) {
            printf("mismatch i=%d result_hD=%f result_host=%f\n", i, result_hD[i], result_host[i]);
        }
    }
    free(result_hD);
    free(result_host);
#endif

    float milliseconds = 0;

    checkCudaErrors(cudaEventElapsedTime(&milliseconds, start, stop));

    // 按一次乘法和一次加法计 2 FLOP，2 × 8192 × 8192 × 4096 = 549755813888 FLOP。
    // 用这个数除以秒数再除以 10¹² 得 TFLOPS。它是按矩阵尺寸估算的吞吐量，未单独计入缩放和格式转换。
    printf("Time: %f ms\n", milliseconds);
    printf("TFLOPS: %.2f\n", (((double)M_GLOBAL * N_GLOBAL * K_GLOBAL * 2) / (milliseconds / 1000.)) / 1e12);

    // 主机 malloc 用 free 释放，设备 cudaMalloc 用 cudaFree 释放。共享内存随 block 结束自动失效。
    // 本例直接退出，若复用这段代码持续计时，可在读出时长后用 cudaEventDestroy 显式释放两个事件。
    free(A_h);
    free(B_h);
    free(C_h);
    checkCudaErrors(cudaFree((void *)A));
    checkCudaErrors(cudaFree((void *)B));
    checkCudaErrors(cudaFree((void *)C));
    checkCudaErrors(cudaFree((void *)D));

    return 0;
}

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


// 阅读顺序　先看 main 选择哪个版本，再看【3 号】的一次双精度乘加。熟悉 WMMA 后，
// 重点对照【0 号】每个线程传入的地址与【1 号】整组传入的地址。【2 号】保留普通复制供比较。
// 同目录 dmmaTensorCoreGemm.html 能切换点积下标、搬运轮次和 CHUNK_K，核对线程与组的分工。
//
// 全程跟踪 D[146][147] = α × Σ A[146][p] × B[p][147] + β × C[146][147]，所有下标从 0 开始。
// 先找 p = 5 的一对数。A 按行存，B 按列存，C、D 按行存。下文数值按默认宏推算，显存偏移以 double 为单位。
// 这类双精度 GEMM 可用于数值计算。例如分块 LU 分解更新剩余子矩阵 A22 ← A22 − L21 × U12 时，
// 把 L21、U12、原来的 A22 当成三个输入，取 α = −1、β = 1 即可。main 另设了演示用的系数。
// CUDA sample demonstrating a Double precision GEMM computation using the Warp
//  Matrix Multiply and Accumulate API introduced in CUDA 11.0.

// In this program, the compute_dgemm kernel computes the result of a matrix multiplication
// and addition: D = alpha * A * B + beta * C. The dimensions of both C and D matrices
// are M_GLOBAL x N_GLOBAL. The A matrix is M_GLOBAL x K_GLOBAL (row-major), the B matrix
// is K_GLOBAL x N_GLOBAL (column-major).
// In that kernel, each CTA computes one 64 x 64 tile of the resulting matrix
// per iteration. When the tile is computed, the CTA stores it to the global memory
// and begins a new iteration, selecting a new 64 x 64 tile to compute.
// Each CTA consists of eight warps. For the 64 x 64 tile, each warp computes eight
// 8 x 8 subtiles, organized in a 2 x 4 two-dimensional array.
// Warps compute the 8 x 8 subtiles using nvcuda::wmma::mma_sync operations by
// moving through the K_GLOBAL dimension of the A and B matrices and accumulating
// the intermediate result in the local thread state.

// There are a number of simple optimizations used in the algorithm:
// - The CTA copies the 64 x 64 tile of the C matrix from the global memory to
//   shared memory. After that is done, each warp loads the C matrix fragments from
//   shared memory, thus avoiding a random global memory access.
// - On each internal iteration, the CTA copies a portion of the A and B matrices from
//   global memory to shared memory. After that, all warps in the CTA reuse the A and B
//   data from shared memory, thus reducing the number of data copies from global memory.
// - The portions of the A and B matrices are stored in shared memory with an additional
//   padding (skew) to reduce the number of shared memory access bank conflicts.
//   (See a detailed explanation near the SKEW_DOUBLE macro definition.)
// - When the CTA finishes computing the tiles of the resulting matrix, each warp stores
//   its subtiles to shared memory. The CTA then copies the shared memory contents to
//   global memory, again avoiding redundant random global memory accesses.
// - Note that the CTA tile size is chosen to maximize the GPU register utilization,
//   but carefully enough to avoid local memory use.

#include <assert.h>
// cooperative_groups 提供线程分组和集体复制，cuda/pipeline 用于逐线程异步复制。
// 四个版本最终都用 mma.h 中的 warp 矩阵接口。比较它们时，先找从显存到片段之间经过哪些步骤。
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cuda.h>
#include <cuda/barrier>
#include <cuda/pipeline>
#include <cuda/std/type_traits>
#include <mma.h>
#include <stdio.h>

// helper functions and utilities to work with CUDA
#include <helper_cuda.h>
#include <helper_functions.h>

// Externally configurable parameters.

// 默认关闭 CPU 校验。设为 1 会把 D 拷回主机，对照一次完整的 8192 × 8192 × 4096 三重循环。
#ifndef CPU_DEBUG
// Set this to 1 to verify the correctness of the GPU-computed matrix.
#define CPU_DEBUG 0
#endif

// 默认取 0，选择 CHUNK_K = 16，每个 block 需要 68 KiB。改为 1 会选 8，实际申请量降到 36 KiB。
// 这是编译时的分批选择。运行时 main 还要检查计算能力与可用共享内存。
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

// 本例的 FP64 WMMA 形状按 M、N、K 排列。32 个线程共同计算 A[8×4] × B[4×8]，累加到 8×8。
// 每次更新 64 个输出，每个输出加入 4 个乘积。前一个 BF16 例子的三个数都是 16，这里要分清 K。
#define M 8
#define N 8
#define K 4

// GEMM configuration.

// 每个方向上有 1024 个 WMMA 小块。A 为 8192×4096，B 为 4096×8192，C 和 D 为 8192×8192。
// A 相邻两行以及 B 相邻两列的起点间隔均为 4096 个 double。C、D 相邻两行的间隔为 8192 个。
#define M_TILES 1024
#define N_TILES 1024
#define K_TILES 1024

#define M_GLOBAL (M * M_TILES)
#define N_GLOBAL (N * N_TILES)
#define K_GLOBAL (K * K_TILES)

#define C_LAYOUT wmma::mem_row_major

// Implementation constants.

// 0、1、2 号使用 8 个 warp，共 256 个线程。3 号简版的二维线程块由 main 中的 else 单独设置。
#define WARPS_PER_BLOCK   8
#define THREADS_PER_BLOCK (WARP_SIZE * WARPS_PER_BLOCK)

// 每批沿点积方向取 CHUNK_K 个长度为 K 的片段。默认 16 × 4 = 64 项，4096 项共 64 批。
// 若限制到 64 KiB，则每批 8 × 4 = 32 项，共 128 批。完整点积要加入的乘积数量相同。
#if SHARED_MEMORY_LIMIT_64K
// With only 64 Kb shared memory available, we can fit 8x16-tile chunks of each
// the A and B matrix data, that are (M = 8) * (K = 4) * 8 * (CHUNK_K = 16) * sizeof(double) = 32 Kb each
// But we cannot account the 4 Kb total skew overhead, without which the performance
// would be severely impacted. So we choose to reduce the chunk size in half,
// i.e. the amount of A and B matrix data we cache in shared memory.
// Accordingly, this doubles the number of outer iterations across the global K
// dimension, which only slightly impacts the performance.
#define CHUNK_K 8
#else
#define CHUNK_K 16
#endif

// 把 A 的一行或 B 的一列中本批沿 p 连续的部分称为一条。每个 lane 一次搬 16 字节，恰好 2 个 double。
// 默认一条 64 × 8 = 512 字节，warp 一轮共搬 32 × 16 = 512 字节，故一轮 1 条，每条 32 个 lane。
// CHUNK_K = 8 时一条只有 256 字节，warp 分两组，一轮搬 2 条，每条 16 个 lane。行尾填充不参与复制。
#define CHUNK_LINE_BYTES          (CHUNK_K * K * sizeof(double))
#define WARP_COPY_BYTES           (WARP_SIZE * sizeof(int4))
#define CHUNK_COPY_LINES_PER_WARP (WARP_COPY_BYTES / CHUNK_LINE_BYTES)
#define CHUNK_COPY_LINE_LANES     (WARP_SIZE / CHUNK_COPY_LINES_PER_WARP)

// ROW 表示沿一行向右排，COL 表示沿一列向下排。按行数 × 列数写，块内排 4 × 2 个 warp。
// 每个 warp 算 2 × 4 张 8 × 8 小表，覆盖 16 行、32 列。一个线程块每次完成 64 × 64 个输出。
#define BLOCK_ROW_WARPS 2
#define BLOCK_COL_WARPS 4

#define WARP_ROW_TILES 4
#define WARP_COL_TILES 2

#define BLOCK_ROW_TILES (WARP_ROW_TILES * BLOCK_ROW_WARPS)
#define BLOCK_COL_TILES (WARP_COL_TILES * BLOCK_COL_WARPS)

// 以下三个跨度专门给 C、D 使用，单位是 double。显存换行加 8192，共享内存换行加 64。
// 同一排右边的计算 warp 比左边的起点多 32 列。A、B 的共享内存跨度还要计入填充。
#define GLOBAL_MEM_STRIDE N_GLOBAL

#define SHMEM_STRIDE (N * BLOCK_ROW_TILES)
#define SHMEM_OFFSET (N * WARP_ROW_TILES)

// 默认在 64 个有效 double 后留出 4 个位置。一行跨 68 × 8 = 544 字节，仍是 32 字节的整数倍。
// 按 32 个 bank、每个字 4 字节循环编号，一个 double 跨两个字。下一行首字的相对 bank
// 前进 544 / 4 % 32 = 8，依次为 0、8、16、24、0。填充可错开行首，实际冲突取决于 warp 的访问方式。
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
// The number of 4 eight-byte "double" elements is chosen as the minimum possible shift because
// we must keep each row and column 256-bit aligned, as required by nvcuda::wmma::load_matrix_sync.
#define SKEW_DOUBLE 4

// 启动后用 cudaGetLastError 检查提交错误。核函数执行期的异步错误也可能到后续同步时才报告。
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

// -kernel=0 由各线程各自算地址，1 用 Cooperative Groups 集体复制，2 用普通 int4 赋值。
// 这三种共享内存版本的计算布局相同。3 让一个 warp 从显存直接装片段，便于单独理解矩阵乘法。
enum kernels {
    dmma_shmem_gemm_async_copy    = 0, // DMMA shmem using kernel with async_copy
    dmma_shmem_gemm_cg_async_copy = 1, // DMMA shmem using kernel with cooperative groups async_copy
    dmma_shmem_gemm               = 2, // DMMA shmem using kernel normal copy (without async_copy).
    simple_dmma_gemm              = 3  // DMMA non-shmem using simple kernel.
};

const char *kernelNames[] = {"compute_dgemm_async_copy",
                             "compute_dgemm_cg_async_copy",
                             "compute_dgemm",
                             "simple_wmma_gemm"};

using namespace nvcuda;
namespace cg = cooperative_groups;

// 主机生成三个输入。rand() % 3 只给出 0、1、2，可精确存成 double，适合核对数据路径。
// 想评估双精度对误差的影响，还需要有代表性的小数输入和误差指标。
__host__ void init_host_matrices(double *a, double *b, double *c)
{
    for (int i = 0; i < M_GLOBAL; i++) {
        for (int j = 0; j < K_GLOBAL; j++) {
            a[i * K_GLOBAL + j] = (double)(rand() % 3);
        }
    }

    // 这里 i 遍历 B 的列，j 遍历该列内的行。b[147 × 4096 + 5] 对应 B[5][147]。
    for (int i = 0; i < N_GLOBAL; i++) {
        for (int j = 0; j < K_GLOBAL; j++) {
            b[i * K_GLOBAL + j] = (double)(rand() % 3);
        }
    }

    for (int t = 0; t < M_GLOBAL * N_GLOBAL; t++) {
        c[t] = (double)(rand() % 3);
    }
}

// 【2 号　普通复制】用作基准读法。先用 int4 搬 C 到共享内存，由 warp 装入累加器，
// 接着循环搬 A、B 并乘加，最后经共享内存写回 D。对照 0 号看谁加条内偏移、谁等复制完成。
__global__ void compute_dgemm(const double *A, const double *B, const double *C, double *D, double alpha, double beta)
{
#if __CUDA_ARCH__ >= 800
    // 这片动态共享内存分阶段复用。A、B 同时存放时按每行 68 个 double 寻址，C 或 D 按每行 64 个寻址。
    extern __shared__ double shmem[][CHUNK_K * K + SKEW_DOUBLE];

    // Warp and lane identification.
    const unsigned int warpId = threadIdx.x / WARP_SIZE;
    const unsigned int laneId = threadIdx.x % WARP_SIZE;

    // Offset in shared memory from which the B matrix is stored.
    // 共享行 0～63 存 A 的 64 行，64～127 存 B 的 64 列。第二维都沿 p 增长。
    const size_t shmem_idx_b_off = BLOCK_COL_TILES * M;


    // This pointer is used to access the C and D matrix tiles this warp computes.
    // 计算按矩形分工，warp w 从块内 [(w / 2) × 16][(w % 2) × 32] 开始。
    double *shmem_warp_tile_ptr = (double *)&shmem[0][0]
                                + (warpId / BLOCK_ROW_WARPS) * SHMEM_STRIDE * N * BLOCK_ROW_WARPS
                                + (warpId % BLOCK_ROW_WARPS) * SHMEM_OFFSET;

    // This pointer is used to stream the C and D matrices block-wide tile to and from shared memory.
    // 搬 C、D 改为每个 warp 搬 8 个完整行，从块内 [w × 8][0] 开始。两种指针都以 double 为单位。
    double *shmem_warp_stream_ptr = (double *)&shmem[0][0] + warpId * SHMEM_STRIDE * N;

    // Adjust the beta scaler, as it'll be multiplied by alpha at the end of
    // each tile computation. Technically this is not generally correct (may result
    // in a loss of precision). Zero still needs to be specially handled though.
    // 本例 α 非零。先把 (β / α) × C 放入累加器，再累加 AB，最后一起乘 α。浮点舍入顺序会随之变化。
    beta /= alpha;

    // Each CTA slides along the 64 x 64 tiles from the top left corner of the matrix to the
    // right and down, and selects the next tile to compute. Once there's no such tile,
    // all warps in this CTA exit.
    // 每行有 8192 / 64 = 128 个大块。用线性编号换成左上角 8 × 8 小块的坐标，再乘 8 得元素坐标。
    // 一个线程块完成当前大块后按 gridDim.x 跳到下一个编号，直到行方向超出输出范围。
    for (unsigned int block_pos = blockIdx.x;; block_pos += gridDim.x) {
        const unsigned int block_tile_i = ((block_pos * BLOCK_ROW_TILES) / N_TILES) * (BLOCK_COL_TILES);
        const unsigned int block_tile_j = (block_pos * BLOCK_COL_TILES) % N_TILES;

        // Stop when there are no more D matrix tiles to compute in this CTA.
        if (block_tile_i >= M_TILES) {
            break;
        }

        // This warp's pointer to the C matrix data to copy memory from to shared memory.
        // 先求本 warp 搬运的起始行，再乘显存行跨度并加上大块的起始列。C 和 D 的相对偏移相同。
        const size_t  gmem_idx                 = (block_tile_i + warpId) * M * GLOBAL_MEM_STRIDE + block_tile_j * N;
        const double *src_gmem_warp_stream_ptr = &C[gmem_idx];

        // Stream multiple C tiles to shared memory.
        // 一次 int4 赋值原样复制 16 字节，即两个 double 的位模式。每轮 32 个 lane 覆盖连续的 64 列。
#pragma unroll
        for (int i = 0; i < N; i++) {
            *((int4 *)(shmem_warp_stream_ptr + SHMEM_STRIDE * i) + laneId) =
                *((int4 *)(src_gmem_warp_stream_ptr + GLOBAL_MEM_STRIDE * i) + laneId);
        }

        // 全块写完 C，才能改用计算分工读取其他 warp 搬来的部分。
        __syncthreads();

        // These fragments will accumulate the result of A and B matrix fragment multiplications
        // along the K_GLOBAL dimension.
        // c[2][4] 是一个 warp 的 8 个累加器片段。i 选择上下两排，j 选择从左到右的四列。
        wmma::fragment<wmma::accumulator, M, N, K, double> c[WARP_COL_TILES][WARP_ROW_TILES];

        // Load the C matrix tiles into fragments from shared memory.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
                const double *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * N + j * N;

                wmma::load_matrix_sync(c[i][j], tile_ptr, SHMEM_STRIDE, C_LAYOUT);
            }
        }

        // 全块已把 C 读入片段，随后缩放的是各线程持有的局部值，原共享内存可以交给 A 和 B。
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
        // warp 0～3 各负责 A 的 16 行，warp 4～7 各负责 B 的 16 列，warp_ptr 先指向各自范围的 p = 0。
        const double *warp_ptr =
            (warpId < (WARPS_PER_BLOCK / 2))
                ? (&A[block_tile_i * M * K_GLOBAL] + M * K_GLOBAL * (warpId % (WARPS_PER_BLOCK / 2)) * 2)
                : (&B[block_tile_j * N * K_GLOBAL] + N * K_GLOBAL * (warpId % (WARPS_PER_BLOCK / 2)) * 2);

        // Go through the global K dimension by a fixed step at a time.
#pragma unroll
        for (int tile_k = 0; tile_k < K_TILES; tile_k += CHUNK_K) {
            // Copy slices of the A and B matrices to shared memory.
            // The first half of the warps in the CTA copy the A matrix, the rest copy the B matrix.
            size_t shmem_idx = warpId < (WARPS_PER_BLOCK / 2)
                                 ? (M * (warpId % (WARPS_PER_BLOCK / 2)) * 2)
                                 : (N * (warpId % (WARPS_PER_BLOCK / 2)) * 2 + shmem_idx_b_off);

            // First half of the warp copies the first row / column of the matrix,
            // the second half of the warp copies the next.
            // 默认 laneId / 32 恒为 0，整 warp 搬同一条。上面的半个 warp 一条只在 CHUNK_K = 8 时成立。
            // 此处 lane_ptr 先停在条首，具体线程在条内的偏移由后面的 int4 指针加法给出。
            const double *lane_ptr = warp_ptr + tile_k * K + (laneId / CHUNK_COPY_LINE_LANES) * K_GLOBAL;

            // Shift the second half of the warp to the next row / column in the shared memory.
            shmem_idx += laneId / CHUNK_COPY_LINE_LANES;

#pragma unroll
            for (int i = 0; i < ((WARP_SIZE / 2) / CHUNK_COPY_LINES_PER_WARP); i++) {
                // Copy 16 bytes at once in each lane.
                // lane 2 将 int4 指针加 2，跳过 32 字节，正好取本条下标 4、5 两项。
                *((int4 *)&shmem[shmem_idx][0] + (laneId % CHUNK_COPY_LINE_LANES)) =
                    *((int4 *)lane_ptr + (laneId % CHUNK_COPY_LINE_LANES));

                // Advance the global memory pointer and the shared memory index.
                // 默认每次去下一条。显存跨 4096 个 double，共享行号加 1，由第二维自动换算成 68 个 double。
                lane_ptr = lane_ptr + K_GLOBAL * CHUNK_COPY_LINES_PER_WARP;
                shmem_idx += CHUNK_COPY_LINES_PER_WARP;
            }

            // 等所有 warp 写完本批 A、B 后，每个计算 warp 都可以读取所需的行和列。
            __syncthreads();

            // Compute a grid of C matrix tiles in each warp.
            // 每步依次读两张 A 和四张 B，配成八次乘加。WMMA 的地址跨距含填充，传 68，实际每步只用 4 项。
#pragma unroll
            for (int k_step = 0; k_step < CHUNK_K; k_step++) {
                wmma::fragment<wmma::matrix_a, M, N, K, double, wmma::row_major> a[WARP_COL_TILES];
                wmma::fragment<wmma::matrix_b, M, N, K, double, wmma::col_major> b[WARP_ROW_TILES];

#pragma unroll
                for (int i = 0; i < WARP_COL_TILES; i++) {
                    size_t        shmem_idx_a = (warpId / 2) * M * 2 + (i * M);
                    const double *tile_ptr    = &shmem[shmem_idx_a][k_step * K];

                    wmma::load_matrix_sync(a[i], tile_ptr, K * CHUNK_K + SKEW_DOUBLE);

#pragma unroll
                    for (int j = 0; j < WARP_ROW_TILES; j++) {
                        // 上排 i = 0 依次装入 b[0～3]，下排 i = 1 换 A 的行，继续使用同一组 B 的列。
                        if (i == 0) {
                            // Load the B matrix fragment once, because it is going to be reused
                            // against the other A matrix fragments.
                            size_t        shmem_idx_b = shmem_idx_b_off + (WARP_ROW_TILES * N) * (warpId % 2) + (j * N);
                            const double *tile_ptr    = &shmem[shmem_idx_b][k_step * K];

                            wmma::load_matrix_sync(b[j], tile_ptr, K * CHUNK_K + SKEW_DOUBLE);
                        }

                        wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
                    }
                }
            }

            // 所有 warp 都读完这一批，新一批 A、B 或最后的 D 才能覆盖相同位置。
            __syncthreads();
        }

        // 在片段中统一乘回 α，再按计算区域写出 8 张小表，C、D 视图用 64 个 double 的行跨度。
        // Store the D fragments to shared memory.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
                // Uniform, point-wise transformations of ALL fragment elements by ALL threads in the
                // warp are well-defined even though element indices within fragment storage are not defined.
#pragma unroll
                for (int t = 0; t < c[i][j].num_elements; t++)
                    c[i][j].x[t] *= alpha;

                double *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * N + j * N;

                wmma::store_matrix_sync(tile_ptr, c[i][j], SHMEM_STRIDE, C_LAYOUT);
            }
        }

        // 整块写完 D 后才能按完整行读走。
        __syncthreads();

        // Now that shared memory contains all the D tiles, stream them to global memory.
        double *dst_gmem_warp_stream_ptr = &D[gmem_idx];

#pragma unroll
        for (int i = 0; i < N; i++) {
            *((int4 *)(dst_gmem_warp_stream_ptr + GLOBAL_MEM_STRIDE * i) + laneId) =
                *((int4 *)(shmem_warp_stream_ptr + SHMEM_STRIDE * i) + laneId);
        }

        // 等所有 warp 取走当前 D 的数据，再允许下一轮 block_pos 写入 C。
        __syncthreads();
    }
#endif
}

// 【0 号　默认的逐线程异步复制】固定观察 D[146][147]。先用线程 73 跟踪 C、D，
// 再用线程 34 和 162 跟踪 p = 5 的 A、B，最后看 warp 2 怎样把这些数合进同一张 8 × 8 小表。
// 这里是 GPU 内部从显存到块内共享内存的复制。main 中主机与设备间的传输在启动前已经提交。
__global__ void
compute_dgemm_async_copy(const double *A, const double *B, const double *C, double *D, double alpha, double beta)
{
#if __CUDA_ARCH__ >= 800
    // 启动时每块传入 SHMEM_SZ 字节。此声明让 shmem[r][q] 按 r × 68 + q 寻址。
    // 若从 &shmem[0][0] 改用 double* 访问 C、D，代码会显式指定每行跨度 64。
    extern __shared__ double shmem[][CHUNK_K * K + SKEW_DOUBLE];

    // Warp and lane identification.
    // 一维块内的 threadIdx.x = 32 × warpId + laneId。例如线程 73 是 warp 2 的 lane 9。
    const unsigned int warpId = threadIdx.x / WARP_SIZE;
    const unsigned int laneId = threadIdx.x % WARP_SIZE;

    // Offset in shared memory from which the B matrix is stored.
    // 前 64 行留给 A，B 的逻辑第 c 列存成共享行 64 + c（c 为大块内部列号）。
    constexpr size_t shmem_idx_b_off = BLOCK_COL_TILES * M;

    // This pointer is used to access the C and D matrix tiles this warp computes.
    // 【0.1　先选区域】目标在大块内为 [18][19]。计算时 warp 2 覆盖行 16～31、列 0～31。
    double *shmem_warp_tile_ptr = &shmem[0][0] + (warpId / BLOCK_ROW_WARPS) * SHMEM_STRIDE * N * BLOCK_ROW_WARPS
                                + (warpId % BLOCK_ROW_WARPS) * SHMEM_OFFSET;

    // This pointer is used to stream the C and D matrices block-wide tile to and from shared memory.
    // 搬 C、D 时 warp 2 覆盖行 16～23、列 0～63。两次恰好都包含目标，分工却不同。
    // 例如局部 [18][40] 由 warp 2 搬、warp 3 算。这里的 stream 是指针名称的一部分。
    double *shmem_warp_stream_ptr = &shmem[0][0] + warpId * SHMEM_STRIDE * N;

    // Adjust the beta scaler, as it'll be multiplied by alpha at the end of
    // each tile computation. Technically this is not generally correct (may result
    // in a loss of precision). Zero still needs to be specially handled though.
    // 此后局部 beta 已变为原来的 β / α。主机传入 1.1f、1.2f 扩展成的 double，α 非零。
    beta /= alpha;

    // thread_scope_thread 表示每个线程使用自己的逻辑流水线。复制的目标仍在全块共享的 shmem 里。
    // 邻居读取我的数据前还要有跨线程的同步。1 号会改用线程组集体复制。
    cuda::pipeline<cuda::thread_scope_thread> pipe = cuda::make_pipeline();

    // shape2 声明一次复制 sizeof(double2) = 16 字节，并承诺满足 16 字节对齐。它不会自动修正地址。
    // 这里指针是 double*，一份 16 字节对应 2 项，左移 1 位。前一例每份 16 字节对应 8 个 BF16，左移 3 位。
    const auto    shape2     = cuda::aligned_size_t<alignof(double2)>(sizeof(double2));
    constexpr int loadStride = 1; // load 2 double, left-shift by 1.

    // Each CTA slides along the 64 x 64 tiles from the top left corner of the matrix to the
    // right and down, and selects the next tile to compute. Once there's no such tile,
    // all warps in this CTA exit.
    // 【0.2　大块坐标】146 / 64 = 2，147 / 64 = 2，故 block_pos = 2 × 128 + 2 = 258。
    // block_tile_i、j 以 8 × 8 小块为单位，均为 16。乘 8 才得到首元素 [128][128]。
    // 和 BF16 例子的 65 对比，同一个全局位置现在落在更小的大块里，大块编号随每行的块数改变。
    for (unsigned int block_pos = blockIdx.x;; block_pos += gridDim.x) {
        const unsigned int block_tile_i = ((block_pos * BLOCK_ROW_TILES) / N_TILES) * (BLOCK_COL_TILES);
        const unsigned int block_tile_j = (block_pos * BLOCK_COL_TILES) % N_TILES;

        // Stop when there are no more D matrix tiles to compute in this CTA.
        if (block_tile_i >= M_TILES) {
            break;
        }

        // This warp's pointer to the C matrix data to copy memory from to shared memory.
        // 【0.3　线程 73 搬 C】warp 2 从第 (16 + 2) × 8 = 144 行、第 16 × 8 = 128 列开始。
        // gmem_idx = 144 × 8192 + 128 = 1179776，共享起点为第 16 行，double 下标 1024。
        const size_t  gmem_idx                 = (block_tile_i + warpId) * M * GLOBAL_MEM_STRIDE + block_tile_j * N;
        const double *src_gmem_warp_stream_ptr = &C[gmem_idx];

        // Stream multiple C tiles to shared memory.
        // i 从 0 到 7。线程 73 的 lane 9 在每行加 9 × 2 = 18，i = 2 时读 C[146][146～147]。
        // 源下标从 1179776 + 2 × 8192 + 18 = 1196178 开始，目的从 1024 + 2 × 64 + 18 = 1170 开始。
        // 因此第二个 double 正好是 C[146][147]，进入共享下标 1171。
#pragma unroll
        for (int i = 0; i < N; i++) {
            // acquire 准备一组请求。memcpy_async 接收目的地址、源地址、长度和对齐信息、流水线。
            // commit 提交本轮复制。允许继续提交下一行，此时不能直接假定共享内存里的值已经可读。
            pipe.producer_acquire();
            cuda::memcpy_async(&shmem_warp_stream_ptr[(SHMEM_STRIDE * i) + (laneId << loadStride)],
                               &src_gmem_warp_stream_ptr[(GLOBAL_MEM_STRIDE * i) + (laneId << loadStride)],
                               shape2,
                               pipe);

            pipe.producer_commit();
        }
        // Now wait for all the above issued 8 batches to complete.
        // 每个线程已提交 8 次。<0> 表示不留下待完成的组，随后全块会合，让其他 warp 也能读到这些数据。
        cuda::pipeline_consumer_wait_prior<0>(pipe);
        __syncthreads();

        // These fragments will accumulate the result of A and B matrix fragment multiplications
        // along the K_GLOBAL dimension.
        // 【0.4　初始化累加器】整个 warp 合作维护 2 × 4 张 8 × 8 的 double 小表，c 的生存期跨过所有 K 批次。
        wmma::fragment<wmma::accumulator, M, N, K, double> c[WARP_COL_TILES][WARP_ROW_TILES];

        // Load the C matrix tiles into fragments from shared memory.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
                // warp 2 选 c[0][2]，起点在共享 [16][16]，下标 1040。片段内 [2][3] 就是 1040 + 2 × 64 + 3 = 1171。
                // 这里 i、j 选计算用的小表，前面的 i 选要搬的完整行。片段的 [2][3] 不能直接当作线程私有的 x[t] 下标。
                const double *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * N + j * N;

                wmma::load_matrix_sync(c[i][j], tile_ptr, SHMEM_STRIDE, C_LAYOUT);
                // Scale the C matrix.
#pragma unroll
                for (int t = 0; t < c[i][j].num_elements; t++) {
                    c[i][j].x[t] *= beta;
                }
            }
        }

        // release 表示结束这个消费阶段。共享内存仍存在，须等全块都用完 C 后才可覆盖。
        pipe.consumer_release();
        // sync here so that shared memory can then be used for loading A & B matrices.
        __syncthreads();

        // Select what warp copies what matrix to shared memory.
        // Warps 0-3 copy the A matrix, warps 4-7 copy the B matrix.
        // 【0.5　谁搬 A 与 B】对位置 258，warp 0～3 的 A 起始行依次是 128、144、160、176。
        // warp 4～7 的 B 起始列同样为 128、144、160、176。warp_ptr 先指向本 warp 负责范围中 p = 0 的位置。
        const double *warp_ptr =
            (warpId < (WARPS_PER_BLOCK / 2))
                ? (&A[block_tile_i * M * K_GLOBAL] + M * K_GLOBAL * (warpId % (WARPS_PER_BLOCK / 2)) * 2)
                : (&B[block_tile_j * N * K_GLOBAL] + N * K_GLOBAL * (warpId % (WARPS_PER_BLOCK / 2)) * 2);

        // 默认 32 个 lane 搬一条，stridePerLaneCopy = laneId / 32 = 0，每个 warp 搬 16 条要 16 轮。
        // laneLoadElem 选条内的两个元素。lane 2 从偏移 4 开始，覆盖下标 4、5。若 CHUNK_K = 8，
        // 每组改为 16 个 lane，stridePerLaneCopy 取 0 或 1，8 轮即可搬完相同数量的行或列。
        const int     stridePerLaneCopy = (laneId / CHUNK_COPY_LINE_LANES);
        constexpr int chunksPerLane     = ((WARP_SIZE / 2) / CHUNK_COPY_LINES_PER_WARP);
        const int     laneLoadElem      = (laneId % CHUNK_COPY_LINE_LANES) << loadStride;

        // 【0.6　沿点积换批】tile_k 是以 4 项为单位的片段号，依次为 0、16、…、1008。
        // 首项 p = tile_k × 4，第一批覆盖 0～63，下一批覆盖 64～127。每次换批都重新从 warp_ptr 算源地址。
        // Go through the global K dimension by a fixed step at a time.
#pragma unroll
        for (int tile_k = 0; tile_k < K_TILES; tile_k += CHUNK_K) {
            // Copy slices of the A and B matrices to shared memory.
            // The first half of the warps in the CTA copy the A matrix, the rest copy the B matrix.
            // As for DMMA  M == N we use M for warp 4-7 + shmem_idx_b_off.
            // 先按 warp 选共享行。warp 1 从 16 开始，warp 5 从 64 + 16 = 80 开始。
            size_t shmem_idx =
                (M * (warpId % (WARPS_PER_BLOCK / 2)) * 2) + (shmem_idx_b_off * (warpId / (WARPS_PER_BLOCK / 2)));

            // First half of the warp copies the first row / column of the matrix,
            // the second half of the warp copies the next.
            // 默认配置整 warp 搬同一条。上面的英文描述对应每个 warp 一轮搬两条的配置。
            // 第一批线程 34 属于 warp 1 的 lane 2，从 A[144][4] 开始。线程 162 属于 warp 5 的 lane 2，
            // 从 B[4][144] 开始。两者的 laneLoadElem 都是 4。此处只算地址，到 memcpy_async 才请求复制。
            const double *lane_ptr = warp_ptr + tile_k * K + stridePerLaneCopy * K_GLOBAL + laneLoadElem;

            // Shift the second half of the warp to the next row / column in the shared memory.
            shmem_idx += stridePerLaneCopy;
            // 【0.7　每一轮只向下换 A 的行或向右换 B 的列】目标点积下标 p = 5。
            // 线程 34 在 i = 2 读 A[146][4～5]，源偏移 598020～598021，写 shmem[18][4～5]。
            // 线程 162 在 i = 3 读 B[4～5][147]，源偏移 602116～602117，写 shmem[83][4～5]。
            // 同一项乘积的两个输入可以在不同复制轮次到达，后面要等本批完成再一起读。
#pragma unroll
            for (int i = 0; i < chunksPerLane; i++) {
                // Copy 16 bytes at once in each lane.
                pipe.producer_acquire();

                // 目的地址也加 laneLoadElem。p = 5 对应两个共享下标 18 × 68 + 5 = 1229 和 83 × 68 + 5 = 5649。
                cuda::memcpy_async(&shmem[shmem_idx][laneLoadElem], lane_ptr, shape2, pipe);

                pipe.producer_commit();

                // Advance the global memory pointer and the shared memory index.
                // 提交时已经传入本轮的地址，改局部指针不会改变先前的请求。显存每轮加 4096 个 double，即 32768 字节。
                // 共享行号加 1，对应 68 个 double，即 544 字节。本条内部仍选 4、5 两项，p 不随这两行变化。
                // 例如 i 从 2 变 3，线程 34 去 A[147][4～5]，线程 162 从 B 的第 146 列推进到目标第 147 列。
                lane_ptr = lane_ptr + K_GLOBAL * CHUNK_COPY_LINES_PER_WARP;
                shmem_idx += CHUNK_COPY_LINES_PER_WARP;
            }

            // 第一层等待保证此前提交的异步复制完成。第二层让 256 个线程会合，warp 2 才能读 warp 1 和 5 的数据。
            // 这里每批搬完再算，只有一份 A、B 缓冲。连续提交多次复制不等于正在计算时已预取下一批。
            cuda::pipeline_consumer_wait_prior<0>(pipe);
            __syncthreads();

            // Compute a grid of C matrix tiles in each warp.
            // 【0.8　乘加】p = tile_k × 4 + k_step × 4 + 段内下标。p = 5 落在第一批的 k_step = 1，段内下标 1。
            // 每批 16 步，每步 4 项。固定一个输出共经过 64 × 16 = 1024 次更新，累积 4096 项。
#pragma unroll
            for (int k_step = 0; k_step < CHUNK_K; k_step++) {
                wmma::fragment<wmma::matrix_a, M, N, K, double, wmma::row_major> a[WARP_COL_TILES];
                wmma::fragment<wmma::matrix_b, M, N, K, double, wmma::col_major> b[WARP_ROW_TILES];
#pragma unroll
                for (int i = 0; i < WARP_COL_TILES; i++) {
                    // warp 2 的 a[0] 在本步从 shmem[16][4] 开始。A[146][5] 是片段 [2][1]，位于 shmem[18][5]。
                    size_t        shmem_idx_a = (warpId / 2) * M * 2 + (i * M);
                    const double *tile_ptr    = &shmem[shmem_idx_a][k_step * K];

                    wmma::load_matrix_sync(a[i], tile_ptr, K * CHUNK_K + SKEW_DOUBLE);
#pragma unroll
                    for (int j = 0; j < WARP_ROW_TILES; j++) {
                        // i = 0 时把四个 b[j] 各读一次。i = 1 换成 a[1]，仍在计算相同的输出列，直接复用这些 b[j]。
                        if (i == 0) {
                            // Load the B matrix fragment once, because it is going to be reused
                            // against the other A matrix fragments.
                            // warp 2 的 b[2] 起点为 shmem[64 + 16][4]。B 按列存，逻辑片段 [1][3] 位于 shmem[83][5]。
                            // 传给 load_matrix_sync 的跨度是 68 个 double，包含 4 个填充位置。
                            size_t        shmem_idx_b = shmem_idx_b_off + (WARP_ROW_TILES * N) * (warpId % 2) + (j * N);
                            const double *tile_ptr    = &shmem[shmem_idx_b][k_step * K];

                            wmma::load_matrix_sync(b[j], tile_ptr, K * CHUNK_K + SKEW_DOUBLE);
                        }
                        // i = 0、j = 2 时，整 warp 共同执行 a[0] × b[2] 并更新 c[0][2]。
                        // 刚才两项 [2][1] 与 [1][3] 的乘积贡献给 [2][3]，其余 3 项也在这次矩阵乘加中一起加入。
                        wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
                    }
                }
            }
            // 等全块读完旧数据。下一批 p = 69 与 p = 5 的共享下标相同，显存下标各增加 64。
            // 最后一批也要同步，因为接下来会把这片共享内存改作 D。
            pipe.consumer_release();
            __syncthreads();
        }

        // 【0.9　写回】局部值此时为 AB + (β / α) × C。所有线程把自己的每个局部值乘回 α，
        // warp 再按片段布局存入 D 的共享区域。warp 2 将目标写回共享下标 1171。
        // Store the D fragments to shared memory.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
                // Uniform, point-wise transformations of ALL fragment elements by ALL threads in the
                // warp are well-defined even though element indices within fragment storage are not defined.
#pragma unroll
                for (int t = 0; t < c[i][j].num_elements; t++)
                    c[i][j].x[t] *= alpha;

                double *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * N + j * N;

                wmma::store_matrix_sync(tile_ptr, c[i][j], SHMEM_STRIDE, C_LAYOUT);
            }
        }

        // 等 8 个 warp 完成按矩形存放的 D，随后按整行读取。
        __syncthreads();

        // Now that shared memory contains all the D tiles, stream them to global memory.
        double *dst_gmem_warp_stream_ptr = &D[gmem_idx];

        // 线程 73 在 i = 2 取 1170、1171，写到 D 的 1196178、1196179。后一项是 D[146][147]。
        // 写回方向用普通的 int4 赋值。即使搬入使用异步复制，这里也没有调用流水线。
#pragma unroll
        for (int i = 0; i < N; i++) {
            *((int4 *)(dst_gmem_warp_stream_ptr + GLOBAL_MEM_STRIDE * i) + laneId) =
                *((int4 *)(shmem_warp_stream_ptr + SHMEM_STRIDE * i) + laneId);
        }

        // 等所有线程取走本块的 D，下一轮才能用 C 覆盖。
        __syncthreads();
    }
#endif
}

// 【1 号　Cooperative Groups 集体复制】与 0 号用同样的分块和片段。重点看地址参数的归属。
// 0 号各线程分别提交 16 字节。这里组内成员共同调用 cg::memcpy_async，给定这一组要复制的完整范围。
// 组内参数要一致，调用应由全组参加。具体如何把工作分给各个 lane 由接口实现处理。
__global__ void
compute_dgemm_cg_async_copy(const double *A, const double *B, const double *C, double *D, double alpha, double beta)
{
#if __CUDA_ARCH__ >= 800
    extern __shared__ double shmem[][CHUNK_K * K + SKEW_DOUBLE];
    // cta 包含本块 256 个线程。tile32 按连续的 32 个线程分组，用于每行固定 64 个 double 的 C。
    auto                     cta    = cg::this_thread_block();
    auto                     tile32 = cg::tiled_partition<32>(cta);

    // A、B 每批宽度可变。默认 tileChunkCopySize = 32 / 1 = 32。CHUNK_K = 8 时变为 32 / 2 = 16。
    // 这解释了为什么保留两个分组。C 的行宽不随 CHUNK_K 变化，tile32 始终为 32。
    constexpr int tileChunkCopySize = WARP_SIZE / CHUNK_COPY_LINES_PER_WARP;
    auto          tileChunkCopy     = cg::tiled_partition<tileChunkCopySize>(cta);

    // Warp and lane identification.
    const unsigned int warpId = threadIdx.x / WARP_SIZE;
    const unsigned int laneId = threadIdx.x % WARP_SIZE;

    // Offset in shared memory from which the B matrix is stored.
    constexpr size_t shmem_idx_b_off = BLOCK_COL_TILES * M;

    // This pointer is used to access the C and D matrix tiles this warp computes.
    // tile_ptr 所在矩形由 warp 的计算分工决定。下面的 stream_ptr 负责连续整行的搬运。
    double *shmem_warp_tile_ptr =
        (double *)&shmem[0][0] + (warpId / 2) * SHMEM_STRIDE * N * 2 + (warpId % 2) * SHMEM_OFFSET;

    // This pointer is used to stream the C and D matrices block-wide tile to and from shared memory.
    double *shmem_warp_stream_ptr = (double *)&shmem[0][0] + warpId * SHMEM_STRIDE * N;

    // Adjust the beta scaler, as it'll be multiplied by alpha at the end of
    // each tile computation. Technically this is not generally correct (may result
    // in a loss of precision). Zero still needs to be specially handled though.
    beta /= alpha;

    // Each CTA slides along the 64 x 64 tiles from the top left corner of the matrix to the
    // right and down, and selects the next tile to compute. Once there's no such tile,
    // all warps in this CTA exit.
    // 和 0 号一样，D[146][147] 落在大块 258。每个大块从新的 C 开始，不沿用上一次的累加值。
    for (unsigned int block_pos = blockIdx.x;; block_pos += gridDim.x) {
        const unsigned int block_tile_i = ((block_pos * BLOCK_ROW_TILES) / N_TILES) * (BLOCK_COL_TILES);
        const unsigned int block_tile_j = (block_pos * BLOCK_COL_TILES) % N_TILES;

        // Stop when there are no more D matrix tiles to compute in this CTA.
        if (block_tile_i >= M_TILES) {
            break;
        }

        // This warp's pointer to the C matrix data to copy memory from to shared memory.
        const size_t  gmem_idx                 = (block_tile_i + warpId) * M * GLOBAL_MEM_STRIDE + block_tile_j * N;
        const double *src_gmem_warp_stream_ptr = &C[gmem_idx];

        // Stream multiple C tiles to shared memory.
#pragma unroll
        for (int i = 0; i < N; i++) {
            // warp 2 在 i = 2 时全组传相同的 C[146][128] 与共享下标 1152，覆盖 64 列。
            // 目标在这段内偏移 19 个 double。0 号要靠 lane 9 的单独地址选中它，这里传整行起点即可。
            auto dst_ptr = &shmem_warp_stream_ptr[(SHMEM_STRIDE * i)];
            auto src_ptr = &src_gmem_warp_stream_ptr[(GLOBAL_MEM_STRIDE * i)];
            // 最后一个参数给整组的总字节数 32 × 16 = 512。该次集体调用一共复制一行。
            cg::memcpy_async(
                tile32, dst_ptr, src_ptr, cuda::aligned_size_t<alignof(double2)>{tile32.size() * sizeof(double2)});
        }

        // 每个 tile32 只搬了部分行，随后的计算会跨组读 C。让整个 cta 等复制完成并会合。
        cg::wait(cta);

        // These fragments will accumulate the result of A and B matrix fragment multiplications
        // along the K_GLOBAL dimension.
        wmma::fragment<wmma::accumulator, M, N, K, double> c[WARP_COL_TILES][WARP_ROW_TILES];

        // Load the C matrix tiles into fragments from shared memory.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
                const double *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * N + j * N;
                wmma::load_matrix_sync(c[i][j], tile_ptr, SHMEM_STRIDE, C_LAYOUT);
            }
        }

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

        // sync here so that shared memory can then be used for loading A & B matrices.
        // 这里新的风险是覆盖。块内所有 warp 都要先把 C 读入片段，才可改用 A、B 的共享布局。
        cg::wait(cta);
        // Select what warp copies what matrix to shared memory.
        // Warps 0-3 copy the A matrix, warps 4-7 copy the B matrix.
        // 每个 warp 仍管 16 条。A 的起点按全局行选，B 的起点按全局列选。
        const double *warp_ptr =
            (warpId < 4) ? (&A[block_tile_i * M * K_GLOBAL] + M * K_GLOBAL * (warpId % (WARPS_PER_BLOCK / 2)) * 2)
                         : (&B[block_tile_j * N * K_GLOBAL] + N * K_GLOBAL * (warpId % (WARPS_PER_BLOCK / 2)) * 2);

        // 默认同一 warp 的 stridePerLaneCopy 都是 0。切至 16 人组后，两组分别为 0、1，指向相邻两条。
        const int     stridePerLaneCopy = (laneId / CHUNK_COPY_LINE_LANES);
        constexpr int chunksPerLane     = ((WARP_SIZE / 2) / CHUNK_COPY_LINES_PER_WARP);
        // Go through the global K dimension by a fixed step at a time.
#pragma unroll
        for (int tile_k = 0; tile_k < K_TILES; tile_k += CHUNK_K) {
            // Copy slices of the A and B matrices to shared memory.
            // The first half of the warps in the CTA copy the A matrix, the rest copy the B matrix.
            // As for DMMA  M == N we use M for warp 4-7 + shmem_idx_b_off.
            size_t shmem_idx =
                (M * (warpId % (WARPS_PER_BLOCK / 2)) * 2) + (shmem_idx_b_off * (warpId / (WARPS_PER_BLOCK / 2)));

            // First half of the warp copies the first row / column of the matrix,
            // the second half of the warp copies the next.
            // 【关键区别】与 0 号的 lane_ptr 对照，这里省掉了 + laneLoadElem。此变量实际指向组要搬的整条起点。
            // laneId 只参与选组。若组内各线程又各加一个条内偏移，就不再共同描述同一个范围。
            auto lane_ptr = warp_ptr + tile_k * K + stridePerLaneCopy * K_GLOBAL;

            // Shift the second half of the warp to the next row / column in the shared memory.
            shmem_idx += stridePerLaneCopy;

#pragma unroll
            for (int i = 0; i < chunksPerLane; i++) {
                // Copy 16 bytes at once in each lane.
                // 默认第一批，warp 1 在 i = 2 时传 A[146][0] 和 shmem[18][0]，
                // warp 5 在 i = 3 时传 B[0][147] 和 shmem[83][0]。两个目标都在各自范围中偏移 5 个 double。
                auto dst_ptr = &shmem[shmem_idx][0];
                auto src_ptr = lane_ptr;

                // tileChunkCopy 选参加复制的组。dst_ptr 与 src_ptr 给出目的和源起点。总长度按字节传入。
                // 默认一组 512 字节。改成半 warp 后每组 256 字节，两个组分别处理两条，整 warp 一轮仍合计 512 字节。
                cg::memcpy_async(tileChunkCopy,
                                 dst_ptr,
                                 src_ptr,
                                 cuda::aligned_size_t<alignof(double2)>{tileChunkCopySize * sizeof(double2)});

                // Advance the global memory pointer and the shared memory index.
                // 默认向下一条移动，源指针跨 4096 个 double，共享行号加 1，仍指向各自条首。
                // 若一轮搬两条，同一组下轮则跨两条，源指针加 8192 个 double，共享行号加 2。
                lane_ptr = lane_ptr + K_GLOBAL * CHUNK_COPY_LINES_PER_WARP;
                shmem_idx += CHUNK_COPY_LINES_PER_WARP;
            }
            // 等待范围覆盖全块。warp 2 需要 warp 1 搬来的 A 和 warp 5 搬来的 B，不能只等本组。
            cg::wait(cta);

            // Compute a grid of C matrix tiles in each warp.
            // 计算与 0 号相同。此时不需要知道哪个线程具体搬了 p = 5，只需知道它落在 [18][5] 和 [83][5]。
#pragma unroll
            for (int k_step = 0; k_step < CHUNK_K; k_step++) {
                wmma::fragment<wmma::matrix_a, M, N, K, double, wmma::row_major> a[WARP_COL_TILES];
                wmma::fragment<wmma::matrix_b, M, N, K, double, wmma::col_major> b[WARP_ROW_TILES];

#pragma unroll
                for (int i = 0; i < WARP_COL_TILES; i++) {
                    size_t        shmem_idx_a = (warpId / 2) * M * 2 + (i * M);
                    const double *tile_ptr    = &shmem[shmem_idx_a][k_step * K];

                    wmma::load_matrix_sync(a[i], tile_ptr, K * CHUNK_K + SKEW_DOUBLE);

#pragma unroll
                    for (int j = 0; j < WARP_ROW_TILES; j++) {
                        if (i == 0) {
                            // Load the B matrix fragment once, because it is going to be reused
                            // against the other A matrix fragments.
                            size_t        shmem_idx_b = shmem_idx_b_off + (WARP_ROW_TILES * N) * (warpId % 2) + (j * N);
                            const double *tile_ptr    = &shmem[shmem_idx_b][k_step * K];

                            wmma::load_matrix_sync(b[j], tile_ptr, K * CHUNK_K + SKEW_DOUBLE);
                        }

                        // warp 2 的 c[0][2] 仍接收 a[0] × b[2]。复制 API 的选择不会改变矩阵坐标。
                        wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
                    }
                }
            }
            // cg::wait(cta) 保护前面的异步写入，当前 cg::sync(cta) 等大家读完，防止下一批提前覆盖。
            cg::sync(cta);
        }

        // Store the D fragments to shared memory.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
                // Uniform, point-wise transformations of ALL fragment elements by ALL threads in the
                // warp are well-defined even though element indices within fragment storage are not defined.
#pragma unroll
                for (int t = 0; t < c[i][j].num_elements; t++)
                    c[i][j].x[t] *= alpha;

                double *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * N + j * N;

                wmma::store_matrix_sync(tile_ptr, c[i][j], SHMEM_STRIDE, C_LAYOUT);
            }
        }

        // 所有 warp 已存好各自算出的结果，再按完整行读出。这里没有待完成的异步写入。
        cg::sync(cta);

        // Now that shared memory contains all the D tiles, stream them to global memory.
        double *dst_gmem_warp_stream_ptr = &D[gmem_idx];

#pragma unroll
        for (int i = 0; i < N; i++) {
            // 写回仍按 laneId 分配，每个线程用 int4 传两个 double。这里的地址要重新加上条内偏移。
            *((int4 *)(dst_gmem_warp_stream_ptr + GLOBAL_MEM_STRIDE * i) + laneId) =
                *((int4 *)(shmem_warp_stream_ptr + SHMEM_STRIDE * i) + laneId);
        }
        // 等本块把当前 D 读取完毕，再允许下一轮搬入 C。
        cg::sync(cta);
    }
#endif
}

// Performs an MxNxK DGEMM (C=alpha*A*B + beta*C) assuming:
//  1) Matrices are packed in memory.
//  2) M, N and K are multiples of 8, 8 and 4 respectively.
//  3) A is row major, B is column major matrix.
// Note: This is a less performant version of the compute_dgemm kernel. It is designed for
//       demonstration purposes only to show the CUDA WMMA API use without relying on
//       availability of the shared memory.
// 【3 号　简版】先用这个版本看 FP64 的 8 × 8 × 4。一个 warp 直接从显存读 A、B，
// 循环 1024 次累加完整点积，之后读 C、合并系数并写到另一块数组 D。全程无需显式申请共享内存。
__global__ void
simple_wmma_gemm(double *a, double *b, double *c, double *d, int m_ld, int n_ld, int k_ld, double alpha, double beta)
{
#if __CUDA_ARCH__ >= 800
    // Leading dimensions. Packed with no transpositions.
    // lda = 4096 是 A 的行跨度，ldb = 4096 是 B 的列跨度，ldc = 8192 是 C、D 的行跨度，单位均为 double。
    int lda = k_ld;
    int ldb = k_ld;
    int ldc = n_ld;

    // Tile using a 2D grid
    // 这里 warpM、warpN 是 8 × 8 输出小块在整张矩阵中的行列号。D[146][147] 对应 (18,18)。
    // 简版启动块为 (128,4)，block (4,4) 内 threadIdx.y = 2、threadIdx.x = 64～95 这 32 个线程合作计算它。
    // 输出覆盖行 144～151 和列 144～151，目标在小块内为 [2][3]。
    int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    int warpN = (blockIdx.y * blockDim.y + threadIdx.y);

    // Declare the fragments
    // 整个 warp 的 a_frag 是 8 × 4，b_frag 是 4 × 8，acc_frag 和 c_frag 各为 8 × 8。四者都用 double。
    // 不依赖某个元素具体属于哪一个 lane。WMMA 在装入和写回时处理逻辑矩阵与线程局部存储之间的对应关系。
    wmma::fragment<wmma::matrix_a, M, N, K, double, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, M, N, K, double, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, M, N, K, double>               acc_frag;
    wmma::fragment<wmma::accumulator, M, N, K, double>               c_frag;

    // 把点积初值置为 0。这里的 0.0f 可以精确转为 double，累加器类型由 fragment 模板指定。
    wmma::fill_fragment(acc_frag, 0.0f);

    // Loop over k
    // i 按 4 步进，依次为 0、4、8、…、4092。每次都给这 64 个输出各加入 4 项。
    for (int i = 0; i < k_ld; i += K) {
        int aCol = i;
        int aRow = warpM * M;

        int bCol = warpN * N;
        int bRow = i;

        // Bounds checking
        // 这里检查小块起点。末尾片段是否完整依赖调用方保证 M、N、K 的全局尺寸分别是 8、8、4 的倍数。
        if (aRow < m_ld && aCol < k_ld && bRow < k_ld && bCol < n_ld) {
            // Load the inputs
            // i = 4 时 A 从 A[144][4] 读，B 从 B[4][144] 读。两个起点相对各自数组的偏移恰好都是 589828。
            // 目标分别取 A 片段 [2][1] 和 B 片段 [1][3]。回到全局坐标即 A[146][5] 和 B[5][147]。
            wmma::load_matrix_sync(a_frag, a + aCol + aRow * lda, lda);
            wmma::load_matrix_sync(b_frag, b + bRow + bCol * ldb, ldb);

            // Perform the matrix multiplication
            // 第 4 个参数给出旧和，第 1 个参数接收新和。上一轮的 0～3 项保留，当前加入 4～7 项。
            wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        }
    }

    // Load in the current value of c, scale it by beta, and add this our result scaled by alpha
    int cCol = warpN * N;
    int cRow = warpM * M;

    if (cRow < m_ld && cCol < n_ld) {
        // 简版最后才读 C。两个同类型累加器的局部元素按相同的 i 配对，直接算 α × AB + β × C。
        // 无需先除以 α，因此与前面三个版本的运算顺序不同。
        wmma::load_matrix_sync(c_frag, c + cCol + cRow * ldc, ldc, wmma::mem_row_major);

        for (int i = 0; i < c_frag.num_elements; i++) {
            c_frag.x[i] = alpha * acc_frag.x[i] + beta * c_frag.x[i];
        }

        // Store the output
        // 整个 warp 按行写回 D。块内 [2][3] 最终位于 146 × 8192 + 147 = 1196179。
        wmma::store_matrix_sync(d + cCol + cRow * ldc, c_frag, ldc, wmma::mem_row_major);
    }
#endif
}

// 【CPU 校验】main 传入 C 的一份副本作为这里的 C，计算后在原处保存参考结果。
// 矩阵、局部和都是 double，注意函数的两个标量形参却是 float。改用高精度系数时也要核对这里的转换。
__host__ void matMultiplyOnHost(double *A,
                                double *B,
                                double *C,
                                float   alpha,
                                float   beta,
                                int     numARows,
                                int     numAColumns,
                                int     numBRows,
                                int     numBColumns,
                                int     numCRows,
                                int     numCColumns)
{
    for (int i = 0; i < numCRows; i++) {
        for (int j = 0; j < numCColumns; j++) {
            double temp = 0.0;

            for (int k = 0; k < numAColumns; k++) {
                // B matrix is column major. A matrix is row major.
                // 令 i = 146、j = 147、k = 5，两个输入偏移为 146 × 4096 + 5 = 598021 和 147 × 4096 + 5 = 602117。
                // 核对 warp 的搬运公式时，可先写这个直接的三重循环，再倒推哪些线程必须把数据送到哪些共享位置。
                temp += A[i * numAColumns + k] * B[j * numBRows + k];
            }

            C[i * numCColumns + j] = temp * alpha + beta * C[i * numCColumns + j];
        }
    }
}

// 【阅读入口】先看设备要求、实际的共享内存预算与 selected_kernel，再跳转到对应核函数。
// 四个版本共用 A、B、C 和 D。0、1、2 比较搬入路径，3 用最直接的方式展示双精度 WMMA。
int main(int argc, char **argv)
{
    printf("Initializing...\n");

    int dev = findCudaDevice(argc, (const char **)argv);

    cudaDeviceProp deviceProp;
    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, dev));

    // Double precision Tensor cores require a GPU of Ampere (SM8X) architecture or higher.
    // 本程序用主版本号检查计算能力是否至少为 8.0。设备代码还有 __CUDA_ARCH__ >= 800 的编译条件。
    // T400 的计算能力为 7.5，会在选择核函数前跳过。普通 double 运算与本例的 FP64 WMMA 要分开看。
    if (deviceProp.major < 8) {
        printf("dmmaTensorCoreGemm requires SM 8.0 or higher.  Exiting...\n");
        exit(EXIT_WAIVED);
    }

    printf("M: %d (%d x %d)\n", M_GLOBAL, M, M_TILES);
    printf("N: %d (%d x %d)\n", N_GLOBAL, N, N_TILES);
    printf("K: %d (%d x %d)\n", K_GLOBAL, K, K_TILES);

    // 后缀 _h 表示主机数组。CPU_DEBUG 开启时再分配两份输出大小的数组，分别接收 GPU 与 CPU 的结果。
    double *A_h = NULL;
    double *B_h = NULL;
    double *C_h = NULL;
#if CPU_DEBUG
    double *result_hD   = NULL;
    double *result_host = NULL;
#endif

    A_h = (double *)malloc(sizeof(double) * M_GLOBAL * K_GLOBAL);
    B_h = (double *)malloc(sizeof(double) * K_GLOBAL * N_GLOBAL);
    C_h = (double *)malloc(sizeof(double) * M_GLOBAL * N_GLOBAL);
#if CPU_DEBUG
    result_hD   = (double *)malloc(sizeof(double) * M_GLOBAL * N_GLOBAL);
    result_host = (double *)malloc(sizeof(double) * M_GLOBAL * N_GLOBAL);
#endif

    double *A = NULL;
    double *B = NULL;
    double *C = NULL;
    double *D = NULL;

    // 显存里 A、B 各有 8192 × 4096 个 double，各占 256 MiB。C、D 各有 8192² 个 double，各占 512 MiB。
    // 四个设备数组合计 1536 MiB，即 1.5 GiB，尚未包含上下文等开销。cudaMalloc 的大小参数单位是字节。
    checkCudaErrors(cudaMalloc((void **)&A, sizeof(double) * M_GLOBAL * K_GLOBAL));
    checkCudaErrors(cudaMalloc((void **)&B, sizeof(double) * N_GLOBAL * K_GLOBAL));
    checkCudaErrors(cudaMalloc((void **)&C, sizeof(double) * M_GLOBAL * N_GLOBAL));
    checkCudaErrors(cudaMalloc((void **)&D, sizeof(double) * M_GLOBAL * N_GLOBAL));

    // 断言只检查数组基地址。后续复制的源和目的子地址能否满足 16 字节对齐，还要看偏移。
    assert(((unsigned long long)A) % 128 == 0);
    assert(((unsigned long long)B) % 128 == 0);
    assert(((unsigned long long)C) % 128 == 0);
    assert(((unsigned long long)D) % 128 == 0);

    init_host_matrices(A_h, B_h, C_h);

    printf("Preparing data for GPU...\n");

    // 先从主机传三份输入到显存，另给 D 清零。后面核函数里的异步搬入发生在显存和共享内存之间。
    checkCudaErrors(cudaMemcpy(A, A_h, sizeof(double) * M_GLOBAL * K_GLOBAL, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(B, B_h, sizeof(double) * N_GLOBAL * K_GLOBAL, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(C, C_h, sizeof(double) * M_GLOBAL * N_GLOBAL, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemset(D, 0, sizeof(double) * M_GLOBAL * N_GLOBAL));

    // 【每个 block 的动态共享内存预算】默认 A 与 B 同时缓存，需 2 × 64 × (64 + 4) × 8 = 69632 字节，合 68 KiB。
    // C 和 D 各需 64 × 64 × 8 = 32768 字节，合 32 KiB。在不同阶段复用同一片空间，因此取较大的 68 KiB。
    // 若 CHUNK_K = 8，A 与 B 合计 2 × 64 × (32 + 4) × 8 = 36 KiB，仍大于 C 或 D，最终申请 36 KiB。
    enum {
        // Compute the right amount of shared memory to request.
        // We need shared memory to hold per-CTA C and D matrix tiles, and to cache per-CTA chunks
        // of the A and B matrices. Therefore, the right amount to request is the maximum of those
        // two numbers.
        SHMEM_SZ = MAX(sizeof(double) * (BLOCK_COL_TILES * M) * (CHUNK_K * K + SKEW_DOUBLE) * 2,
                       M * (BLOCK_ROW_WARPS * WARP_ROW_TILES) * N * (BLOCK_COL_WARPS * WARP_COL_TILES) * sizeof(double))
    };

    printf("Required shared memory size: %lu Kb\n", SHMEM_SZ / 1024UL);

    // 这里 1.1f、1.2f 带 f 后缀，先按 float 舍入再转成 double。它们与直接写双精度字面量的值略有差异。
    const double alpha = 1.1f;
    const double beta  = 1.2f;

    cudaEvent_t start, stop;

    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));
    checkCudaErrors(cudaEventRecord(start));

    // 默认请求 0 号。有效选项为 -kernel=0、1、2、3。原例只检查上界，负数可能让 kernelNames 下标越界。
    kernels selected_kernel = dmma_shmem_gemm_async_copy;

    // kernel to run - default (dmma_shmem_gemm_async_copy == 0)
    if (checkCmdLineFlag(argc, (const char **)argv, "kernel")) {
        int kernel_number = getCmdLineArgumentInt(argc, (const char **)argv, "kernel");
        if (kernel_number < 4) {
            selected_kernel = (kernels)kernel_number;
        }
        else {
            printf("Error: kernel number should be between 0 to 3, you have entered %d\n", kernel_number);
            exit(EXIT_FAILURE);
        }
    }

    // If enough shared memory available on the GPU use high performant kernel
    // 代码先比较每个 SM 的共享内存总量。若不足或指定 3，则走简版。单块动态共享内存上限还须满足申请量。
    // 设置 cudaFuncAttributeMaxDynamicSharedMemorySize 表示该核函数可申请的上限，启动的第 3 个参数指定实际字节数。
    if ((deviceProp.sharedMemPerMultiprocessor >= SHMEM_SZ) && (selected_kernel != simple_dmma_gemm)) {
        printf("Computing using high performance kernel = %d - %s\n", selected_kernel, kernelNames[selected_kernel]);

        switch (selected_kernel) {
        // 0、1 号的总块数取 SM 数的 3 倍，2 号取 2 倍。它们都用 256 个线程处理一个 64 × 64 大块。
        // 这里给出的是全网格块数，具体能同时驻留多少块还取决于寄存器、共享内存等资源。
        case dmma_shmem_gemm_async_copy:
        default:
            checkCudaErrors(
                cudaFuncSetAttribute(compute_dgemm_async_copy, cudaFuncAttributeMaxDynamicSharedMemorySize, SHMEM_SZ));
            checkKernelErrors(
                (compute_dgemm_async_copy<<<deviceProp.multiProcessorCount * 3, THREADS_PER_BLOCK, SHMEM_SZ>>>(
                    A, B, C, D, alpha, beta)));
            break;
        case dmma_shmem_gemm_cg_async_copy:
            checkCudaErrors(cudaFuncSetAttribute(
                compute_dgemm_cg_async_copy, cudaFuncAttributeMaxDynamicSharedMemorySize, SHMEM_SZ));
            checkKernelErrors(
                (compute_dgemm_cg_async_copy<<<deviceProp.multiProcessorCount * 3, THREADS_PER_BLOCK, SHMEM_SZ>>>(
                    A, B, C, D, alpha, beta)));
            break;
        case dmma_shmem_gemm:
            checkCudaErrors(cudaFuncSetAttribute(compute_dgemm, cudaFuncAttributeMaxDynamicSharedMemorySize, SHMEM_SZ));
            checkKernelErrors((compute_dgemm<<<deviceProp.multiProcessorCount * 2, THREADS_PER_BLOCK, SHMEM_SZ>>>(
                A, B, C, D, alpha, beta)));
            break;
        }

#if CPU_DEBUG
        checkCudaErrors(cudaMemcpy(result_hD, D, sizeof(double) * M_GLOBAL * N_GLOBAL, cudaMemcpyDeviceToHost));
#endif
    }
    else {
        dim3 gridDim;
        dim3 blockDim;

        // blockDim.x must be a multple of warpSize
        // 128x4 means we have 16 warps and a block computes a 64x64 output tile
        // 按本文件的 M = N = 8 重新计算。每块 128 × 4 个线程，对应 4 × 4 个 warp，每个算一张 8 × 8 小表。
        // 因此简版每块输出 32 × 32，gridDim 为 (256,256)。上面英文的 64 × 64 适用于每个 warp 算 16 × 16 的情况。
        blockDim.x = 128;
        blockDim.y = 4;

        gridDim.x = (M_GLOBAL + (M * blockDim.x / 32 - 1)) / (M * blockDim.x / 32);
        gridDim.y = (N_GLOBAL + N * blockDim.y - 1) / (N * blockDim.y);

        printf("Computing... using simple_wmma_gemm kernel\n");
        simple_wmma_gemm<<<gridDim, blockDim>>>(A, B, C, D, M_GLOBAL, N_GLOBAL, K_GLOBAL, alpha, beta);
#if CPU_DEBUG
        checkCudaErrors(cudaMemcpy(result_hD, D, sizeof(double) * M_GLOBAL * N_GLOBAL, cudaMemcpyDeviceToHost));
#endif
    }

    // CPU 等默认流到达 stop。计时区间从选分支之前开始，CPU_DEBUG 打开时还包括 D 回传，下面的 CPU 参考计算在区间外。
    checkCudaErrors(cudaEventRecord(stop));
    checkCudaErrors(cudaEventSynchronize(stop));

#if CPU_DEBUG
    printf("Verifying correctness of the computations...\n");

    memcpy(result_host, C_h, sizeof(double) * M_GLOBAL * N_GLOBAL);

    matMultiplyOnHost(A_h, B_h, result_host, alpha, beta, M_GLOBAL, K_GLOBAL, K_GLOBAL, N_GLOBAL, M_GLOBAL, N_GLOBAL);

    // 逐项检查绝对误差。超过 0.1 就打印首个不一致的位置并停止，number_of_matches 是此前的匹配数。
    // 可用 i / 8192 与 i % 8192 恢复行列。默认关闭校验，且此处即使发现差异也不改变最后的返回值。
    size_t number_of_matches = 0;
    for (int i = 0; i < N_GLOBAL * M_GLOBAL; i++) {
        if (fabs(result_hD[i] - result_host[i]) > 0.1f) {
            printf("mismatch i=%d result_hD=%f result_host=%f\n", i, result_hD[i], result_host[i]);
            break;
        }
        else {
            number_of_matches++;
        }
    }
    printf("number_of_matches = %zu out of = %d \n", number_of_matches, N_GLOBAL * M_GLOBAL);
    free(result_hD);
    free(result_host);
#endif

    float milliseconds = 0;

    // 用 2 × M_GLOBAL × N_GLOBAL × K_GLOBAL 估算主体运算量，一乘一加计两次，耗时从毫秒换算为秒。
    // 这里每次只运行选中的一个核函数。比较实现时还需注意启动块数差异、预热、重复测量和数值正确性。
    checkCudaErrors(cudaEventElapsedTime(&milliseconds, start, stop));

    printf("Time: %f ms\n", milliseconds);
    printf("FP64 TFLOPS: %.2f\n", (((double)M_GLOBAL * N_GLOBAL * K_GLOBAL * 2) / (milliseconds / 1000.)) / 1e12);

    // 主机 malloc 配 free，设备 cudaMalloc 配 cudaFree。共享内存随各自的线程块退出而失效。
    // 示例退出前没有显式销毁两个事件，长期运行的程序可在计时结束后分别调用 cudaEventDestroy。
    free(A_h);
    free(B_h);
    free(C_h);
    checkCudaErrors(cudaFree((void *)A));
    checkCudaErrors(cudaFree((void *)B));
    checkCudaErrors(cudaFree((void *)C));
    checkCudaErrors(cudaFree((void *)D));

    return 0;
}

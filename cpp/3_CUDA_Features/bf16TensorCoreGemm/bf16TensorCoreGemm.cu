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

// 阅读顺序　先看 main 里的设备检查和 0、1、2 三个分支，再找【0 号】跟一遍异步搬运。
// 刚读完 cudaTensorCoreGemm 的话，重点对照 CHUNK_K、lane_ptr、producer_commit 和两次等待。
// 同目录 bf16TensorCoreGemm.html 可以切换每批宽度和点积下标，核对下面的线程号与地址。
//
// 下标从 0 开始。全程跟踪 D[146][147] = α × Σ A[146][p] × B[p][147] + β × C[146][147]。
// p 从 0 走到 8191。先找 p = 5 的两个输入，再看 p = 69、133，分清换片段和换一批数据。
// 以下数值按默认宏静态推算。A 按行连续，B 按列连续，C、D 按行连续。
// CUDA sample demonstrating a __nv_bfloat16 (E8M7) GEMM computation using the Warp Matrix Multiply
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
//   (See a detailed explanation near the SKEW_BF16 macro definition.)
// - When the CTA finishes computing the tiles of the resulting matrix, each warp stores
//   its subtiles to shared memory. The CTA then copies the shared memory contents to
//   global memory, again avoiding redundant random global memory accesses.
// - Note that the CTA tile size is chosen to maximize the GPU register utilization,
//   but carefully enough to avoid local memory use.

#include <assert.h>
#include <cuda.h>
// cuda/pipeline 用于核函数内部的异步复制，cuda_bf16.h 提供 BF16 类型与转换，mma.h 提供 WMMA。
// BF16 与 FP16 都占 2 字节。按符号位、指数位、显式小数位拆开，分别为 1+8+7 和 1+5+10。
// BF16 指数位和 FP32 一样多，适合训练时数值跨度大的激活或梯度。代价是同一数量级上相邻值更稀。
// 例如按最近值舍入，1.001 存成 BF16 会变成 1，存成 FP16 约为 1.00097656。这里用 float 累加
// 可减小后续求和的舍入影响，但无法恢复 A、B 在存成 BF16 时丢掉的小数。
#include <cuda/pipeline>
#include <cuda_bf16.h>
#include <mma.h>
#include <stdio.h>

// helper functions and utilities to work with CUDA
#include <helper_cuda.h>
#include <helper_functions.h>

// Externally configurable parameters.

// CPU_DEBUG 为 0 时只计时。设为 1 会拷回 D，再用 CPU 做完整的三重循环，8192³ 次乘加开销很大。
#ifndef CPU_DEBUG
// Set this to 1 to verify the correctness of the GPU-computed matrix.
#define CPU_DEBUG 0
#endif

// 这里默认取 0，允许申请超过 64 KiB 的块内共享内存。由此选中 CHUNK_K = 8。
// 上一个 FP16 示例默认取 4 段。两者搬运分工不同，原因在这里的编译期选择，两种元素都是 2 字节。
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

// 一次 warp 级 mma_sync 用 A 的 M×K 乘 B 的 K×N，加到 M×N 的累加器。
// M、N、K 恰好都为 16。K 是本次加入点积的长度，完整点积长度要看 K_GLOBAL。
#define M 16
#define N 16
#define K 16

// GEMM configuration.

// 每个方向有 512 个小块，每块 16 个元素，所以 M_GLOBAL、N_GLOBAL、K_GLOBAL 均为 8192。
#define M_TILES 512
#define N_TILES 512
#define K_TILES 512

#define M_GLOBAL (M * M_TILES)
#define N_GLOBAL (N * N_TILES)
#define K_GLOBAL (K * K_TILES)

#define C_LAYOUT wmma::mem_row_major

// Implementation constants.

// 0、1 号每个线程块有 8 个 warp，共 256 个线程。2 号的二维启动配置在 main 的 else 中另算。
#define WARPS_PER_BLOCK   8
#define THREADS_PER_BLOCK (WARP_SIZE * WARPS_PER_BLOCK)

// 一次把 A 的 128 行和 B 的 128 列各取一段放进共享内存。每段包含 CHUNK_K 个长度为 K 的片段。
// CHUNK_K = 8 时每段 128 项，沿 K 共搬 64 批。若限制到 64 KiB，每段改取 64 项，共搬 128 批。
// 两种配置的总点积长度相同，分批大小影响每次共享内存占用、搬运分工和块同步次数。
#if SHARED_MEMORY_LIMIT_64K
// With only 64 Kb shared memory available, we can fit two 8-tile chunks of
// the A and B matrix data, that is (M = 16) * (K = 16) * 8 * (CHUNK_K = 8)
// * sizeof(__nv_bfloat16) = 32 Kb each.
// (i.e. two 8x8 arrays of tiles of 16x16 __nv_bfloat16-typed elements per CTA).
// But we cannot account the 8 Kb total skew overhead, without which the performance
// would be severely impacted. So we choose to reduce the chunk size in half,
// i.e. the amount of A and B matrix data we cache in shared memory.
// Accordingly, this doubles the number of outer iterations across the global K
// dimension, which only slightly impacts the performance.
#define CHUNK_K 4
#else
#define CHUNK_K 8
#endif

// 把 A 的一行或 B 的一列中本批连续的部分叫作一条。只复制有效数据，行尾的填充不从显存搬。
// 默认每条 128 × 2 = 256 字节。每个 lane 搬 16 字节，一个 warp 一轮合计 32 × 16 = 512 字节。
// 所以一轮搬 512 / 256 = 2 条，每条需要 32 / 2 = 16 个 lane。每个 lane 负责 8 个 BF16。
// 若 CHUNK_K = 4，则每条 128 字节，一轮 4 条，每条 8 个 lane，和前一个 FP16 示例的默认值相同。
#define CHUNK_LINE_BYTES          (CHUNK_K * K * sizeof(__nv_bfloat16))
#define WARP_COPY_BYTES           (WARP_SIZE * sizeof(int4))
#define CHUNK_COPY_LINES_PER_WARP (WARP_COPY_BYTES / CHUNK_LINE_BYTES)
#define CHUNK_COPY_LINE_LANES     (WARP_SIZE / CHUNK_COPY_LINES_PER_WARP)

// ROW 沿一行向右数，COL 沿一列向下数。按“行数 × 列数”看输出，大块内排 4 × 2 个 warp，
// 每个 warp 排 2 × 4 个 16 × 16 小块。即 warp 算 32 × 64，整个 block 每次算 128 × 128。
#define BLOCK_ROW_WARPS 2
#define BLOCK_COL_WARPS 4

#define WARP_ROW_TILES 4
#define WARP_COL_TILES 2

#define BLOCK_ROW_TILES (WARP_ROW_TILES * BLOCK_ROW_WARPS)
#define BLOCK_COL_TILES (WARP_COL_TILES * BLOCK_COL_WARPS)

// 以下三个跨度用于 C、D，单位均为 float。显存跨行加 8192，共享内存跨行加 128，
// 同一排中右边的 warp 比左边的起点多 64 列。A、B 的共享内存行跨度另算。
#define GLOBAL_MEM_STRIDE N_GLOBAL

#define SHMEM_STRIDE (N * BLOCK_ROW_TILES)
#define SHMEM_OFFSET (N * WARP_ROW_TILES)

// 共享内存里每条再留 SKEW_BF16 = 16 个 BF16，行跨度从 128 增至 144，字节数从 256 增至 288。
// 按每 4 字节一个字、32 个 bank 循环编号，下标 2t 和 2t+1 的 BF16 同属一个字。以数组首字为相对 bank 0，
// 第 r 行第 q 项的相对 bank = ((r × 144 + q) / 2) % 32，除法取整。行首依次为 0、8、16、24、0。
// 不填充时行首全为 0。多出的 32 字节保持行首对齐，并错开相邻行。实际冲突要看同一 warp
// 同一次共享内存访问中各个 lane 取哪些字，不能只看两个元素的 bank 编号就下结论。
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
// The number of 16 two-byte "__nv_bfloat16" elements is chosen as the minimum possible shift because
// we must keep each row and column 256-bit aligned, as required by nvcuda::wmma::load_matrix_sync.
#define SKEW_BF16 16

// 这个宏先执行启动表达式，再用 cudaGetLastError 检查启动错误。执行期间的异步错误可能在后续同步时报告。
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

// 从 main 中的 -kernel=0、1、2 选择。0 和 1 共用分块方案，适合对照异步与普通复制。
// 2 让 warp 直接从显存装入片段，读它时留意下面标出的 B 小块起点。
enum kernels {
    bf16mma_shmem_gemm_async_copy = 0, // __nv_bfloat16 MMA shmem using kernel with async_copy
    bf16mma_shmem_gemm            = 1, // __nv_bfloat16 MMA shmem using kernel normal copy (without async_copy).
    simple_bf16mma_gemm           = 2  // __nv_bfloat16 MMA non-shmem using simple kernel.
};

const char *kernelNames[] = {"compute_bf16gemm_async_copy", "compute_bf16gemm", "simple_wmma_bf16gemm"};

using namespace nvcuda;

// 输入在 CPU 上生成。rand() % 3 只有 0、1、2，三者可精确存成 BF16。
// 本例能展示混合精度的数据路径。若要比较 BF16 与 FP16 的舍入误差，还需要带小数或较大幅值的输入。
__host__ void init_host_matrices(__nv_bfloat16 *a, __nv_bfloat16 *b, float *c)
{
    for (int i = 0; i < M_GLOBAL; i++) {
        for (int j = 0; j < K_GLOBAL; j++) {
            a[i * K_GLOBAL + j] = (__nv_bfloat16)(float)(rand() % 3);
        }
    }

    // 此处 i 是 B 的列号，j 是点积下标。b[i * K_GLOBAL + j] 对应逻辑 B[j][i]。
    // 例如 B[5][147] 位于 b[147 × 8192 + 5]，从该处再向后一个元素就是 B[6][147]。
    for (int i = 0; i < N_GLOBAL; i++) {
        for (int j = 0; j < K_GLOBAL; j++) {
            b[i * K_GLOBAL + j] = (__nv_bfloat16)(float)(rand() % 3);
        }
    }

    for (int t = 0; t < M_GLOBAL * N_GLOBAL; t++) {
        c[t] = (float)(rand() % 3);
    }
}

// 【1 号】先用普通复制复习分块。对照下方 0 号时，重点看复制语句两侧的地址与等待方式。
// 每块依次用同一片动态共享内存存放 C、成对的 A 和 B、最后的 D。读完 C 后，累加值保留在 warp 的 c 片段中。
__global__ void
compute_bf16gemm(const __nv_bfloat16 *A, const __nv_bfloat16 *B, const float *C, float *D, float alpha, float beta)
{
#if __CUDA_ARCH__ >= 800
    // 启动参数决定实际字节数。这里声明第二维，编译器才能按每行 144 个 BF16 计算 shmem[r][q]。
    extern __shared__ __nv_bfloat16 shmem[][CHUNK_K * K + SKEW_BF16];

    // Warp and lane identification.
    const unsigned int warpId = threadIdx.x / WARP_SIZE;
    const unsigned int laneId = threadIdx.x % WARP_SIZE;

    // Offset in shared memory from which the B matrix is stored.
    // 前 128 行放 A 的 128 行，后 128 行放 B 的 128 列。两边的第二维都沿点积方向 p 连续。
    const size_t shmem_idx_b_off = BLOCK_COL_TILES * M;

    // This pointer is used to access the C and D matrix tiles this warp computes.
    // 计算区左上角在块内的 [(warpId / 2) × 32][(warpId % 2) × 64]。强转后指针按 float 前进。
    float *shmem_warp_tile_ptr = (float *)&shmem[0][0] + (warpId / BLOCK_ROW_WARPS) * SHMEM_STRIDE * N * BLOCK_ROW_WARPS
                               + (warpId % BLOCK_ROW_WARPS) * SHMEM_OFFSET;

    // This pointer is used to stream the C and D matrices block-wide tile to and from shared memory.
    // 搬运时改为每个 warp 连搬 16 行，每行 128 列。两个指针从同一个共享内存基址算起。
    float *shmem_warp_stream_ptr = (float *)&shmem[0][0] + warpId * SHMEM_STRIDE * N;

    // Adjust the beta scaler, as it'll be multiplied by alpha at the end of
    // each tile computation. Technically this is not generally correct (may result
    // in a loss of precision). Zero still needs to be specially handled though.
    // 本例 α 非零。先把 (β / α) × C 装进累加器，最后再一起乘 α。浮点运算顺序会影响舍入。
    beta /= alpha;

    // Each CTA slides along the 128 x 128 tiles from the top left corner of the matrix to the
    // right and down, and selects the next tile to compute. Once there's no such tile,
    // all warps in this CTA exit.
    // 每行有 8192 / 128 = 64 个输出大块。位置 65 落在大块 (1, 1)，左上角小块 (8, 8)，首元素 [128][128]。
    // block_pos 按 gridDim.x 跳到下一项。同一个线程块在整个核函数里可以先后负责多个大块。
    for (unsigned int block_pos = blockIdx.x;; block_pos += gridDim.x) {
        const unsigned int block_tile_i = ((block_pos * BLOCK_ROW_TILES) / N_TILES) * (BLOCK_COL_TILES);
        const unsigned int block_tile_j = (block_pos * BLOCK_COL_TILES) % N_TILES;

        // Stop when there are no more D matrix tiles to compute in this CTA.
        if (block_tile_i >= M_TILES) {
            break;
        }

        // This warp's pointer to the C matrix data to copy memory from to shared memory.
        // warpId × M 是本 warp 搬运条带的行偏移。行号乘 8192 再加列号，才是 C 中的 float 下标。
        const size_t gmem_idx                 = (block_tile_i + warpId) * M * GLOBAL_MEM_STRIDE + block_tile_j * N;
        const float *src_gmem_warp_stream_ptr = &C[gmem_idx];

        // Stream multiple C tiles to shared memory.
        // 每个 lane 用 int4 传 16 字节原始位，对应 4 个 float，32 个 lane 合起来是一行。
#pragma unroll
        for (int i = 0; i < N; i++) {
            *((int4 *)(shmem_warp_stream_ptr + SHMEM_STRIDE * i) + laneId) =
                *((int4 *)(src_gmem_warp_stream_ptr + GLOBAL_MEM_STRIDE * i) + laneId);
        }

        // 等 8 个 warp 把 C 写完整。接下来读某个元素的 warp 可能和写入它的 warp 不同。
        __syncthreads();

        // These fragments will accumulate the result of A and B matrix fragment multiplications
        // along the K_GLOBAL dimension.
        // 每个 warp 负责 2 × 4 张 16 × 16 的 float 累加器。整个 warp 共同持有每张片段。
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

        // 等全块读完 C。下一次写共享内存会把这些字节改作 A、B 的缓存。缩放只访问局部片段。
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
        // 每个搬运 warp 管 32 条。A 各行按 K_GLOBAL 隔开，B 各列也按 K_GLOBAL 隔开。
        const __nv_bfloat16 *warp_ptr =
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
            // 这里先把指针定位到本批第一项。lane 0～15 选第一条，16～31 选第二条。条内偏移在下面加。
            const __nv_bfloat16 *lane_ptr = (warp_ptr + tile_k * K + (laneId / CHUNK_COPY_LINE_LANES) * K_GLOBAL);

            // Shift the second half of the warp to the next row / column in the shared memory.
            shmem_idx += laneId / CHUNK_COPY_LINE_LANES;

            // 一轮 2 条，搬完 32 条要 16 轮。lane 固定在条内的位置，下一轮去同一组的下两条。
#pragma unroll
            for (int i = 0; i < ((WARP_SIZE / 2) / CHUNK_COPY_LINES_PER_WARP) * 2; i++) {
                // Copy 16 bytes at once in each lane.
                // 转成 int4* 后加 1 前进 16 字节，即 8 个 BF16。右侧取数，左侧写入共享内存。
                // 0 号在计算 lane_ptr 时已经用 BF16 为单位加过这段偏移，因此复制语句里不能再加一次。
                *((int4 *)&shmem[shmem_idx][0] + (laneId % CHUNK_COPY_LINE_LANES)) =
                    *((int4 *)lane_ptr + (laneId % CHUNK_COPY_LINE_LANES));

                // Advance the global memory pointer and the shared memory index.
                lane_ptr = lane_ptr + K_GLOBAL * CHUNK_COPY_LINES_PER_WARP;
                shmem_idx += CHUNK_COPY_LINES_PER_WARP;
            }

            // 全块把本批 A 和 B 写完，才可交给 8 个 warp 按计算分工读取。
            __syncthreads();

            // Compute a grid of C matrix tiles in each warp.
#pragma unroll
            // 本批 8 步，每步 16 项。A 行主序，B 列主序，两者的共享内存跨距都是 144 个 BF16。
            for (int k_step = 0; k_step < CHUNK_K; k_step++) {
                wmma::fragment<wmma::matrix_a, M, N, K, __nv_bfloat16, wmma::row_major> a[WARP_COL_TILES];
                wmma::fragment<wmma::matrix_b, M, N, K, __nv_bfloat16, wmma::col_major> b[WARP_ROW_TILES];

#pragma unroll
                for (int i = 0; i < WARP_COL_TILES; i++) {
                    size_t               shmem_idx_a = (warpId / BLOCK_ROW_WARPS) * M * BLOCK_ROW_WARPS + (i * M);
                    const __nv_bfloat16 *tile_ptr    = &shmem[shmem_idx_a][k_step * K];

                    wmma::load_matrix_sync(a[i], tile_ptr, K * CHUNK_K + SKEW_BF16);

#pragma unroll
                    for (int j = 0; j < WARP_ROW_TILES; j++) {
                        // i = 0 时依次加载四个 b[j] 并乘加。i = 1 换了 A 的行，仍用同一批 B 的列。
                        if (i == 0) {
                            // Load the B matrix fragment once, because it is going to be reused
                            // against the other A matrix fragments.
                            size_t shmem_idx_b = shmem_idx_b_off + (WARP_ROW_TILES * N) * (warpId % 2) + (j * N);
                            const __nv_bfloat16 *tile_ptr = &shmem[shmem_idx_b][k_step * K];

                            wmma::load_matrix_sync(b[j], tile_ptr, K * CHUNK_K + SKEW_BF16);
                        }

                        wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
                    }
                }
            }

            // 等全块读完旧 A、B。下一批 A、B 或最后的 D 会写回同一片内存。
            __syncthreads();
        }

        // 乘回 α 后按计算区域把 8 张片段存到共享内存，重新以 float 为单位、每行跨 128 项。
        // Store the D fragments to shared memory.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
#pragma unroll
                // Uniform, point-wise transformations of ALL fragment elements by ALL threads in the
                // warp are well-defined even though element indices within fragment storage are not defined.
                for (int t = 0; t < c[i][j].num_elements; t++)
                    c[i][j].x[t] *= alpha;

                float *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * K + j * N;

                wmma::store_matrix_sync(tile_ptr, c[i][j], SHMEM_STRIDE, C_LAYOUT);
            }
        }

        // 等所有计算区域都已写完，才能按整行读出 D。
        __syncthreads();

        // Now that shared memory contains all the D tiles, stream them to global memory.
        float *dst_gmem_warp_stream_ptr = &D[gmem_idx];

#pragma unroll
        for (int i = 0; i < N; i++) {
            *((float4 *)(dst_gmem_warp_stream_ptr + GLOBAL_MEM_STRIDE * i) + laneId) =
                *((float4 *)(shmem_warp_stream_ptr + SHMEM_STRIDE * i) + laneId);
        }

        // 等全块把 D 读走，再进入下一个 block_pos 搬 C，避免覆盖尚未写回的结果。
        __syncthreads();
    }
#endif
}

// 【0 号 · 默认路径】按 C 搬入 → 初始化 c → 分批搬 A、B 并乘加 → 写回 D 的顺序阅读。
// 和 1 号相比，显存到共享内存的两处搬入都用 cuda::memcpy_async。满足条件时硬件可直接搬运，
// 省掉先将数据读入通用寄存器再写共享内存的中转。这里是在设备端由线程发起复制，
// 和 main 中 CPU 把 A_h 等数组传到显卡上的 cudaMemcpy 属于两段不同的数据传输。
__global__ void compute_bf16gemm_async_copy(const __nv_bfloat16 *A,
                                            const __nv_bfloat16 *B,
                                            const float         *C,
                                            float               *D,
                                            float                alpha,
                                            float                beta)
{
#if __CUDA_ARCH__ >= 800
    // 同一片共享内存有两种行跨度。放 C 或 D 时每行 128 个 float，放 A 和 B 时每行 144 个 BF16。
    // 切换指针类型只改变寻址单位，数据由后续搬运重新写入。每个线程块都有独立的共享内存。
    extern __shared__ __nv_bfloat16 shmem[][CHUNK_K * K + SKEW_BF16];

    // Warp and lane identification.
    // 块内线程 36 分解成 warp 1、lane 4。线程 144 分解成 warp 4、lane 16。
    const unsigned int warpId = threadIdx.x / WARP_SIZE;
    const unsigned int laneId = threadIdx.x % WARP_SIZE;

    // Offset in shared memory from which the B matrix is stored.
    // B 的共享起始行是 8 × 16 = 128。逻辑 B 的列存成共享内存里的一行，行内连续放 p。
    constexpr size_t shmem_idx_b_off = BLOCK_COL_TILES * M;

    // This pointer is used to access the C and D matrix tiles this warp computes.
    // 【0.1　两种分工】目标在大块内的 [18][19]。计算时 warp 0 覆盖行 0～31、列 0～63，包含它。
    float *shmem_warp_tile_ptr = (float *)&shmem[0][0] + (warpId / BLOCK_ROW_WARPS) * SHMEM_STRIDE * N * BLOCK_ROW_WARPS
                               + (warpId % BLOCK_ROW_WARPS) * SHMEM_OFFSET;

    // This pointer is used to stream the C and D matrices block-wide tile to and from shared memory.
    // 搬 C、D 时 warp 1 覆盖行 16～31、列 0～127，也包含它。stream 在这里指整行读写用的指针。
    float *shmem_warp_stream_ptr = (float *)&shmem[0][0] + warpId * SHMEM_STRIDE * N;

    // Adjust the beta scaler, as it'll be multiplied by alpha at the end of
    // each tile computation. Technically this is not generally correct (may result
    // in a loss of precision). Zero still needs to be specially handled though.
    // 先记住原 β 是 1.2f。此行之后局部变量 beta 存的是 1.2f / 1.1f，最后只把 α 乘回一次。
    beta /= alpha;

    // 每个线程创建自己的逻辑流水线。acquire 准备提交一组复制，commit 提交这一组，稍后再等完成。
    // shape4 用 sizeof(float4) 指定复制 16 字节，并承诺源、目的地址满足 16 字节对齐。它不会转换数据。
    // 同一个 shape4 搬 C 时是 4 个 float，搬 A、B 时是 8 个 BF16。指针以元素为单位，所以分别左移 2 位和 3 位。
    cuda::pipeline<cuda::thread_scope_thread> pipe       = cuda::make_pipeline();
    const auto                                shape4     = cuda::aligned_size_t<alignof(float4)>(sizeof(float4));
    constexpr int                             loadStride = 2; // load 4 floats, left-shift by 2.

    // Each CTA slides along the 128 x 128 tiles from the top left corner of the matrix to the
    // right and down, and selects the next tile to compute. Once there's no such tile,
    // all warps in this CTA exit.
    // 大矩阵每行有 64 个 128 × 128 大块。D[146][147] 对应大块 (146 / 128, 147 / 128) = (1, 1)，
    // 线性编号为 1 × 64 + 1 = 65。前一个 4096 方阵中同一坐标的编号是 33，这里每行的大块数翻倍了。
    // block_tile_i、j 是左上角小块在整张 512 × 512 小块网格里的坐标，均为 8。乘 16 才是元素坐标 128。
    for (unsigned int block_pos = blockIdx.x;; block_pos += gridDim.x) {
        const unsigned int block_tile_i = ((block_pos * BLOCK_ROW_TILES) / N_TILES) * (BLOCK_COL_TILES);
        const unsigned int block_tile_j = (block_pos * BLOCK_COL_TILES) % N_TILES;

        // Stop when there are no more D matrix tiles to compute in this CTA.
        if (block_tile_i >= M_TILES) {
            break;
        }

        // This warp's pointer to the C matrix data to copy memory from to shared memory.
        // 【0.2　从 C 到共享内存】warp 1 从全局第 (8 + 1) × 16 = 144 行、第 8 × 16 = 128 列开始搬。
        // gmem_idx = 144 × 8192 + 128 = 1179776。共享内存中的条带起点是第 16 行，float 下标 2048。
        const size_t gmem_idx                 = (block_tile_i + warpId) * M * GLOBAL_MEM_STRIDE + block_tile_j * N;
        const float *src_gmem_warp_stream_ptr = &C[gmem_idx];

        // Stream multiple C tiles to shared memory.
        // i 从 0 到 15，每轮一个 warp 搬完整一行。lane 4 的条内偏移是 4 << 2 = 16。
        // 到 i = 2，线程 36 读显存下标 1179776 + 2 × 8192 + 16 = 1196176 起的 4 个 float，
        // 写到共享下标 2048 + 2 × 128 + 16 = 2320 起的 4 个 float。第 4 项就是 C[146][147] → 2323。
#pragma unroll
        for (int i = 0; i < N; i++) {
            pipe.producer_acquire();

            // 四个参数依次给出目的地址、源地址、带对齐承诺的字节数、记录本次复制的流水线。
            cuda::memcpy_async(&shmem_warp_stream_ptr[(SHMEM_STRIDE * i) + (laneId << loadStride)],
                               &src_gmem_warp_stream_ptr[(GLOBAL_MEM_STRIDE * i) + (laneId << loadStride)],
                               shape4,
                               pipe);

            // 提交后线程可以继续计算下一行的地址。此时不能据此判断刚才的 16 字节已经可以读取。
            pipe.producer_commit();
        }

        // Now wait for all the above issued 8 batches to complete.
        // 按这里的循环上界 N = 16，每个线程执行 16 次 commit。上面英文里的 8 与当前循环次数不符。
        // <0> 表示此前提交的组没有一组可以留着不等。然后所有线程在块屏障会合。
        // 以 2323 为例，线程 36 先等自己的复制完成，warp 0 在块同步之后才可以放心读它写的 C。
        cuda::pipeline_consumer_wait_prior<0>(pipe);
        __syncthreads();

        // These fragments will accumulate the result of A and B matrix fragment multiplications
        // along the K_GLOBAL dimension.
        // 【0.3　从共享内存到累加器】一个 warp 用 c[2][4] 保存 8 张片段。下标 i、j 选小块，和搬运循环的 i 无关。
        wmma::fragment<wmma::accumulator, M, N, K, float> c[WARP_COL_TILES][WARP_ROW_TILES];

        // Load the C matrix tiles into fragments from shared memory.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
                // warp 0 的 c[1][1] 从共享 [16][16] 开始，float 下标 2064。
                // 目标在片段内为 [2][3]，即 2064 + 2 × 128 + 3 = 2323，刚好接上线程 36 写的值。
                const float *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * N + j * N;

                wmma::load_matrix_sync(c[i][j], tile_ptr, SHMEM_STRIDE, C_LAYOUT);
                // Scale the C matrix.
#pragma unroll
                // 各线程遍历自己持有的 x[t]，统一乘 β / α。片段坐标 [2][3] 不能直接当作 x 的下标。
                for (int t = 0; t < c[i][j].num_elements; t++) {
                    c[i][j].x[t] *= beta;
                }
            }
        }

        // release 表示消费阶段结束，不释放 shmem。还要等全块都读完 C，才能用 A、B 覆盖这片空间。
        pipe.consumer_release();

        // sync here so that shared memory can then be used for loading A & B matrices.
        __syncthreads();
        // Select what warp copies what matrix to shared memory.
        // Warps 0-3 copy the A matrix, warps 4-7 copy the B matrix.
        // 【0.4　分配 A 的行和 B 的列】大块 65 中，warp 0～3 各搬 A 的 32 行，起始行依次为 128、160、192、224。
        // warp 4～7 同样分 B 的 128 列，起始列依次为 128、160、192、224。warp_ptr 先指向各自范围的 p = 0。
        const __nv_bfloat16 *warp_ptr =
            (warpId < (WARPS_PER_BLOCK / 2))
                ? (&A[block_tile_i * M * K_GLOBAL] + M * K_GLOBAL * (warpId % (WARPS_PER_BLOCK / 2)) * 2)
                : (&B[block_tile_j * N * K_GLOBAL] + N * K_GLOBAL * (warpId % (WARPS_PER_BLOCK / 2)) * 2);

        // 默认一轮搬两条，每个 warp 负责 32 条，所以每个 lane 执行 16 轮复制。
        // laneId / 16 选本轮哪一条。laneId % 16 选这条中的第几组，乘 8 后得到条内 BF16 元素偏移。
        // 例如 lane 0 和 16 都搬 p = 0～7，前者搬本轮第一条，后者搬第二条。lane 17 搬第二条的 p = 8～15。
        // 将 CHUNK_K 改成 4 后，除数变为 8，一轮能搬 4 条，此时不能再按前后半个 warp 来划分。
        constexpr int chunksPerLane     = ((WARP_SIZE / 2) / CHUNK_COPY_LINES_PER_WARP) * 2;
        constexpr int loadStrideBfloat8 = 3; // load 8 bfloats, left-shift by 3.
        const int     laneLoadElem      = (laneId % CHUNK_COPY_LINE_LANES) << loadStrideBfloat8;
        const int     stridePerLaneCopy = (laneId / CHUNK_COPY_LINE_LANES);

        // 【0.5　找一批数据】tile_k 的单位是长度为 16 的 K 片段，取值 0、8、16、…、504，共 64 批。
        // 本批首项的全局 p = tile_k × 16。第一批覆盖 p = 0～127，第二批从 p = 128 开始。
        // Go through the global K dimension by a fixed step at a time.
#pragma unroll
        for (int tile_k = 0; tile_k < K_TILES; tile_k += CHUNK_K) {
            // Copy slices of the A and B matrices to shared memory.
            // The first half of the warps in the CTA copy the A matrix, the rest copy the B matrix.
            // As for bf16 MMA  M == N we use M for warp 4-7 + shmem_idx_b_off.
            // 先按 warp 分出共享起始行 0、32、64、96 和 128、160、192、224，再按 lane 加 0 或 1。
            size_t shmem_idx =
                (M * (warpId % (WARPS_PER_BLOCK / 2)) * 2) + ((warpId / (WARPS_PER_BLOCK / 2)) * shmem_idx_b_off);

            // First half of the warp copies the first row / column of the matrix,
            // the second half of the warp copies the next.
            // lane_ptr 只算源地址。依次加上本批的 p 起点、本轮所选行或列的跨度、条内的 8 项组偏移。
            // 以第一批为例，线程 0 从 A[128][0] 开始，线程 144 是 warp 4 的 lane 16，从 B[0][129] 开始。
            // 这里已经算入 laneLoadElem。1 号普通版把这部分留到 int4 赋值时才加。
            const __nv_bfloat16 *lane_ptr = warp_ptr + tile_k * K + stridePerLaneCopy * K_GLOBAL + laneLoadElem;

            // Shift the second half of the warp to the next row / column in the shared memory.
            shmem_idx += stridePerLaneCopy;

            // 【0.6　跟踪一次复制的地址变化】固定 p = 5，它是所搬 8 项里下标为 5 的一项。两条路线都在 i = 9 搬到目标。
            // 线程 0 负责 A 的行 128、130、…、146、…、158。线程 144 负责 B 的列 129、131、…、147、…、159。
            // 第 10 轮 (i = 9) 线程 0 读 A[146][0～7]，写 shmem[18][0～7]。目标是 146 × 8192 + 5 = 1196037。
            // 同一轮线程 144 读 B[0～7][147]，写 shmem[147][0～7]。目标是 147 × 8192 + 5 = 1204229。
            // 共享下标分别为 18 × 144 + 5 = 2597 和 (128 + 19) × 144 + 5 = 21173，单位均为 BF16。
#pragma unroll
            for (int i = 0; i < chunksPerLane; i++) {
                // Copy 16 bytes at once in each lane.
                pipe.producer_acquire();
                // 到这里才发起 16 字节复制。commit 提交本轮请求，源和目的地址已传入，可以推进局部指针。
                cuda::memcpy_async(&shmem[shmem_idx][laneLoadElem], lane_ptr, shape4, pipe);
                pipe.producer_commit();
                // Advance the global memory pointer and the shared memory index.
                // 显存指针加 8192 × 2 = 16384 个 BF16，即 32768 字节。共享行号加 2，跨 2 × 144 个 BF16，即 576 字节。
                // i 从 9 到 10，线程 0 去搬 A[148][0～7]，线程 144 去搬 B[0～7][149]。这一步没有沿 p 前进。
                lane_ptr = lane_ptr + K_GLOBAL * CHUNK_COPY_LINES_PER_WARP;
                shmem_idx += CHUNK_COPY_LINES_PER_WARP;
            }
            // 线程先等已提交的复制，再用 __syncthreads 等全块到齐。warp 0 的乘法还要用 warp 4 搬来的 B。
            // 这里只用一片 A、B 缓冲，每批搬完才算，算完才提交下一批。异步复制允许连续发出多次搬运，
            // 不能由此推断下一批的搬运已经与当前这批的矩阵乘法重叠。
            cuda::pipeline_consumer_wait_prior<0>(pipe);
            __syncthreads();

            // Compute a grid of C matrix tiles in each warp.
            // 【0.7　哪些循环换了数据】一批 128 项拆成 8 次 k_step，段内的 16 项由一次 warp 级乘加一起处理。
            // p = tile_k × 16 + k_step × 16 + 段内下标。p = 5、69 在同一批，分别落在第 0、4 步。
            // p = 133 属于下一批，tile_k = 8、k_step = 0，沿用 p = 5 的两个共享位置，换成显存中的新数据。
#pragma unroll
            for (int k_step = 0; k_step < CHUNK_K; k_step++) {
                wmma::fragment<wmma::matrix_a, M, N, K, __nv_bfloat16, wmma::row_major> a[WARP_COL_TILES];
                wmma::fragment<wmma::matrix_b, M, N, K, __nv_bfloat16, wmma::col_major> b[WARP_ROW_TILES];

#pragma unroll
                for (int i = 0; i < WARP_COL_TILES; i++) {
                    // warp 0 在 k_step = 0、i = 1 时，从 shmem[16][0] 起装入 A 的 16 行。
                    // 目标 A[146][5] 在这张小表的 [2][5]。跨行步长 144 包含填充，WMMA 只取有效的 16 × 16。
                    size_t               shmem_idx_a = (warpId / BLOCK_ROW_WARPS) * M * BLOCK_ROW_WARPS + (i * M);
                    const __nv_bfloat16 *tile_ptr    = &shmem[shmem_idx_a][k_step * K];

                    wmma::load_matrix_sync(a[i], tile_ptr, K * CHUNK_K + SKEW_BF16);

#pragma unroll
                    for (int j = 0; j < WARP_ROW_TILES; j++) {
                        // i = 0 时已为 j = 0～3 依次装入 b[j]，i = 1 只换 A。warp 0 的 b[1] 从 shmem[144][0] 起。
                        // B 按列装入。逻辑小表的 [5][3] 在共享内存中是 [144 + 3][5]，对应全局 B[5][147]。
                        if (i == 0) {
                            // Load the B matrix fragment once, because it is going to be reused
                            // against the other A matrix fragments.
                            size_t shmem_idx_b = shmem_idx_b_off + (WARP_ROW_TILES * N) * (warpId % 2) + (j * N);
                            const __nv_bfloat16 *tile_ptr = &shmem[shmem_idx_b][k_step * K];

                            wmma::load_matrix_sync(b[j], tile_ptr, K * CHUNK_K + SKEW_BF16);
                        }

                        // warp 0 的全部 32 个线程一起更新 c[1][1] 时，上述两项的乘积加到其中的 [2][3]。
                        // 一次调用更新 16 × 16 个输出，每个加入 16 项。固定一个输出，64 批 × 8 步 × 16 项 = 8192 项。
                        // a、b 每步更新。c 声明在 tile_k 循环外，换批时保留之前的累加结果。
                        wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
                    }
                }
            }

            // 这一处等全块读完旧 A、B 才允许覆盖。最后一批也要等，因为下一步会把同一片空间改作 D。
            pipe.consumer_release();
            __syncthreads();
        }

        // 【0.8　从片段回到 D】每个累加值现在是 AB + (β / α) × C。统一乘 α 得到目标结果，按行存回共享内存。
        // Store the D fragments to shared memory.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
#pragma unroll
                // Uniform, point-wise transformations of ALL fragment elements by ALL threads in the
                // warp are well-defined even though element indices within fragment storage are not defined.
                for (int t = 0; t < c[i][j].num_elements; t++)
                    c[i][j].x[t] *= alpha;

                // 这里的 K 恰好也为 16。计算输出片段的纵向偏移按一张输出小块的行数理解，换形状时要重新核对。
                float *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * K + j * N;

                wmma::store_matrix_sync(tile_ptr, c[i][j], SHMEM_STRIDE, C_LAYOUT);
            }
        }

        // 等所有 warp 按矩形写完 D，再让负责整行搬运的 warp 读取。
        __syncthreads();

        // Now that shared memory contains all the D tiles, stream them to global memory.
        float *dst_gmem_warp_stream_ptr = &D[gmem_idx];

        // warp 0 把目标放在共享 float 下标 2323。线程 36 在 i = 2 取 2320～2323，写 D[1196176～1196179]。
        // 其中最后一项就是 D[146][147]。写回仍用普通 int4 赋值，每次 16 字节。
#pragma unroll
        for (int i = 0; i < N; i++) {
            *((int4 *)(dst_gmem_warp_stream_ptr + GLOBAL_MEM_STRIDE * i) + laneId) =
                *((int4 *)(shmem_warp_stream_ptr + SHMEM_STRIDE * i) + laneId);
        }

        // 等本块所有线程读完共享中的 D，才可开始下一个大块的 C。退出核函数后无需手动释放块内共享内存。
        __syncthreads();
    }
#endif
}

// Performs an MxNxK bf16 GEMM (C=alpha*A*B + beta*C) assuming:
//  1) Matrices are packed in memory.
//  2) M, N and K are multiples of 16, 16 and 16 respectively.
//  3) A is row major, B is column major matrix.
// Note: This is a less performant version of the compute_bf16gemm kernel. It is designed for
//       demonstration purposes only to show the CUDA WMMA API use without relying on
//       availability of the shared memory.
// 【2 号】一个 warp 直接从显存加载 A、B 的小块，算一个 16 × 16 输出。这里不申请动态共享内存。
// 建议先看片段类型，再用 matMultiplyOnHost 的公式核对 B 的起点。可选 B 的块行号与块列号不同的例子。
__global__ void simple_wmma_bf16gemm(__nv_bfloat16 *a,
                                     __nv_bfloat16 *b,
                                     float         *c,
                                     float         *d,
                                     int            m_ld,
                                     int            n_ld,
                                     int            k_ld,
                                     float          alpha,
                                     float          beta)
{
#if __CUDA_ARCH__ >= 800
    // Leading dimensions. Packed with no transpositions.
    // lda 和 ldb 均跨 8192 个 BF16，前者跨 A 的一行、后者跨 B 的一列。ldc 跨 8192 个 float。
    int lda = k_ld;
    int ldb = k_ld;
    int ldc = n_ld;

    // Tile using a 2D grid
    // warpM、warpN 是输出小块的行、列号。D[146][147] 位于 (9, 9) 号小块，块内坐标 [2][3]。
    // 简版的 block (2, 2) 中，threadIdx.y = 1 且 threadIdx.x = 32～63 的 32 个线程合作计算它。
    int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    int warpN = (blockIdx.y * blockDim.y + threadIdx.y);

    // Declare the fragments
    // A、B 片段保存 BF16，acc_frag 和 c_frag 是 float。前者从零累加 AB，后者最后装入 C 再合并结果。
    wmma::fragment<wmma::matrix_a, M, N, K, __nv_bfloat16, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, M, N, K, __nv_bfloat16, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, M, N, K, float>                       acc_frag;
    wmma::fragment<wmma::accumulator, M, N, K, float>                       c_frag;

    wmma::fill_fragment(acc_frag, 0.0f);

    // Loop over k
    // i 是沿点积方向的元素下标，每次加 16。理想的两个起点分别是 A[warpM × 16][i] 和 B[i][warpN × 16]。
    for (int i = 0; i < k_ld; i += K) {
        int aCol = i;
        int aRow = warpM * M;

        // 核对原例的寻址。下面按列主序加载 b + bRow + bCol × ldb，但这两行给出的起点是 B[warpN × 16][i]。
        // 例如 warpN = 9、i = 0，CPU 公式要求从 B[0][144] 开始，偏移 1179648。当前从 B[144][0] 开始，偏移 144。
        // 于是 D[146][147] 的 p = 5 这一项读到 B[149][3]，预期是 B[5][147]。交换的是小块起点，块内仍按列读。
        // 8192 方阵中两者都在范围内，边界检查发现不了。0、1 号有各自的 B 搬运公式。上游可对照 NVIDIA/cuda-samples#506。
        int bCol = i;
        int bRow = warpN * N;

        // Bounds checking
        if (aRow < m_ld && aCol < k_ld && bRow < k_ld && bCol < n_ld) {
            // Load the inputs
            wmma::load_matrix_sync(a_frag, a + aCol + aRow * lda, lda);
            wmma::load_matrix_sync(b_frag, b + bRow + bCol * ldb, ldb);

            // Perform the matrix multiplication
            // 每次把新的 16 项加到 acc_frag 的旧值上。整个 warp 必须一起执行这次矩阵乘加。
            wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        }
    }

    // Load in the current value of c, scale it by beta, and add this our result scaled by alpha
    int cCol = warpN * N;
    int cRow = warpM * M;

    if (cRow < m_ld && cCol < n_ld) {
        // 简版在点积算完后才读 C。两个 float 片段布局相同，各线程把对应的局部元素配对，再由 warp 共同写回 D。
        wmma::load_matrix_sync(c_frag, c + cCol + cRow * ldc, ldc, wmma::mem_row_major);

        for (int i = 0; i < c_frag.num_elements; i++) {
            c_frag.x[i] = alpha * acc_frag.x[i] + beta * c_frag.x[i];
        }

        // Store the output
        wmma::store_matrix_sync(d + cCol + cRow * ldc, c_frag, ldc, wmma::mem_row_major);
    }
#endif
}

// 【CPU 参照】只在 CPU_DEBUG 开启时调用。main 先复制一份输入 C，再把这份副本作为这里的 C。
// 函数原地覆盖副本，原始 C_h 仍保存输入。A、B 读到的是已经舍入过的 BF16，转回 float 后再计算。
__host__ void matMultiplyOnHost(__nv_bfloat16 *A,
                                __nv_bfloat16 *B,
                                float         *C,
                                float          alpha,
                                float          beta,
                                int            numARows,
                                int            numAColumns,
                                int            numBRows,
                                int            numBColumns,
                                int            numCRows,
                                int            numCColumns)
{
    for (int i = 0; i < numCRows; i++) {
        for (int j = 0; j < numCColumns; j++) {
            float temp = 0.0;

            for (int k = 0; k < numAColumns; k++) {
                // 例如 i = 146、j = 147、k = 5。A 的偏移为 1196037，B 的偏移为 1204229。
                // 对照 0 号搬运的两个源地址可以核对布局。调试时只看是否越界，无法发现所有行列颠倒问题。
                temp += (float)A[i * numAColumns + k] * (float)B[j * numBRows + k];
            }

            C[i * numCColumns + j] = temp * alpha + beta * C[i * numCColumns + j];
        }
    }
}

// 【阅读入口】先看能否运行、每个块申请多少共享内存、最后选择哪个核函数。默认走 0 号异步复制。
// 所有版本都算 D = αAB + βC，A、B 为 BF16，C、D 和累加器为 FP32。核函数使用设备指针。
int main(int argc, char **argv)
{
    printf("Initializing...\n");

    int dev = findCudaDevice(argc, (const char **)argv);

    cudaDeviceProp deviceProp;
    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, dev));

    // Tensor cores require a GPU of Volta (SM8X) architecture or higher.
    // 判断以代码为准。这里要求计算能力至少 8.0（Ampere 起），上面英文把 Volta 和 SM 8.x 混写了。
    // 设备端还用 __CUDA_ARCH__ >= 800 控制编译。T400 为 7.5，会在这里跳过，选择简版也无法绕过这项要求。
    if (deviceProp.major < 8) {
        printf("bf16TensorCoreGemm requires requires SM 8.0 or higher to use Tensor Cores.  Exiting...\n");
        exit(EXIT_WAIVED);
    }

    printf("M: %d (%d x %d)\n", M_GLOBAL, M, M_TILES);
    printf("N: %d (%d x %d)\n", N_GLOBAL, N, N_TILES);
    printf("K: %d (%d x %d)\n", K_GLOBAL, K, K_TILES);

    // 带 _h 的三个数组属于主机。调试时 result_hD 接收 GPU 结果，result_host 用作 CPU 参考。
    __nv_bfloat16 *A_h = NULL;
    __nv_bfloat16 *B_h = NULL;
    float         *C_h = NULL;
#if CPU_DEBUG
    float *result_hD   = NULL;
    float *result_host = NULL;
#endif

    A_h = (__nv_bfloat16 *)malloc(sizeof(__nv_bfloat16) * M_GLOBAL * K_GLOBAL);
    B_h = (__nv_bfloat16 *)malloc(sizeof(__nv_bfloat16) * K_GLOBAL * N_GLOBAL);
    C_h = (float *)malloc(sizeof(float) * M_GLOBAL * N_GLOBAL);
#if CPU_DEBUG
    result_hD   = (float *)malloc(sizeof(float) * M_GLOBAL * N_GLOBAL);
    result_host = (float *)malloc(sizeof(float) * M_GLOBAL * N_GLOBAL);
#endif

    __nv_bfloat16 *A = NULL;
    __nv_bfloat16 *B = NULL;
    float         *C = NULL;
    float         *D = NULL;

    // cudaMalloc 返回显存地址，长度以字节为单位。8192² 个元素，A、B 各 128 MiB，C、D 各 256 MiB。
    // 四个设备数组合计 768 MiB，不含主机副本、CUDA 上下文和其他开销。
    checkCudaErrors(cudaMalloc((void **)&A, sizeof(__nv_bfloat16) * M_GLOBAL * K_GLOBAL));
    checkCudaErrors(cudaMalloc((void **)&B, sizeof(__nv_bfloat16) * N_GLOBAL * K_GLOBAL));
    checkCudaErrors(cudaMalloc((void **)&C, sizeof(float) * M_GLOBAL * N_GLOBAL));
    checkCudaErrors(cudaMalloc((void **)&D, sizeof(float) * M_GLOBAL * N_GLOBAL));

    // 检查四个数组的基地址是否为 128 字节对齐。后续每个子块地址还取决于行跨度和列偏移。
    assert(((unsigned long long)A) % 128 == 0);
    assert(((unsigned long long)B) % 128 == 0);
    assert(((unsigned long long)C) % 128 == 0);
    assert(((unsigned long long)D) % 128 == 0);

    init_host_matrices(A_h, B_h, C_h);

    printf("Preparing data for GPU...\n");

    // 这三次是主机到显存的整矩阵复制，计时开始前完成。C 是输入，D 是另一个输出数组。
    checkCudaErrors(cudaMemcpy(A, A_h, sizeof(__nv_bfloat16) * M_GLOBAL * K_GLOBAL, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(B, B_h, sizeof(__nv_bfloat16) * N_GLOBAL * K_GLOBAL, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(C, C_h, sizeof(float) * M_GLOBAL * N_GLOBAL, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemset(D, 0, sizeof(float) * M_GLOBAL * N_GLOBAL));

    // 【共享内存预算】SHMEM_SZ 是每个 block 启动时请求的字节数，按不同阶段的最大需求复用。
    // A 与 B 必须同时存在。默认合计 2 × 128 × (128 + 16) × 2 = 73728 字节，即 72 KiB。
    // C 和 D 前后各占 128 × 128 × 4 = 65536 字节，即 64 KiB。最终申请 max(72, 64) = 72 KiB。
    // 若 CHUNK_K = 4，A 和 B 合计 40 KiB，仍要为 C、D 留出 64 KiB。
    enum {
        // Compute the right amount of shared memory to request.
        // We need shared memory to hold per-CTA C and D matrix tiles, and to cache per-CTA chunks
        // of the A and B matrices. Therefore, the right amount to request is the maximum of those
        // two numbers.
        SHMEM_SZ = MAX(sizeof(__nv_bfloat16) * (BLOCK_COL_TILES * M) * (CHUNK_K * K + SKEW_BF16) * 2,
                       M * (BLOCK_ROW_WARPS * WARP_ROW_TILES) * N * (BLOCK_COL_WARPS * WARP_COL_TILES) * sizeof(float))
    };

    printf("Required shared memory size: %lu Kb\n", SHMEM_SZ / 1024UL);

    const float alpha = 1.1f;
    const float beta  = 1.2f;

    // 同一默认流上的两个事件标出计时区间。这里仅提交一次核函数，start 记录在选分支和设置属性之前。
    cudaEvent_t start, stop;

    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));
    checkCudaErrors(cudaEventRecord(start));

    // kernel to run - default (b16mma_shmem_gemm_async_copy == 0)
    kernels selected_kernel = bf16mma_shmem_gemm_async_copy;

    // 有效选项为 -kernel=0（异步）、-kernel=1（普通）和 -kernel=2（简版）。原例只检查上界，
    // 传负数可能让后面的 kernelNames 越界。复习时对照打印出来的实际分支。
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
    // 原例先比较每个 SM 的共享内存总量，不足时或明确选 2 时进 else。单个 block 能否申请这么多，
    // 还要满足设备的单块动态共享内存上限。下面设置属性以及实际启动时都可能报告错误。
    if ((deviceProp.sharedMemPerMultiprocessor >= SHMEM_SZ) && (selected_kernel != simple_bf16mma_gemm)) {
        printf("Computing using high performance kernel = %d - %s\n", selected_kernel, kernelNames[selected_kernel]);

        switch (selected_kernel) {
        case bf16mma_shmem_gemm_async_copy:
        default:
            // cudaFuncSetAttribute 为这个核函数设置可申请的动态共享内存上限。启动配置第三项才指定每块用量。
            // gridDim.x = 2 × SM 数是总共启动多少块，不能据此推断每个 SM 同时驻留两个块。
            // 每块有 256 个线程，靠 block_pos += gridDim.x 遍历总计 64 × 64 个输出大块。
            checkCudaErrors(cudaFuncSetAttribute(
                compute_bf16gemm_async_copy, cudaFuncAttributeMaxDynamicSharedMemorySize, SHMEM_SZ));
            checkKernelErrors(
                (compute_bf16gemm_async_copy<<<deviceProp.multiProcessorCount * 2, THREADS_PER_BLOCK, SHMEM_SZ>>>(
                    A, B, C, D, alpha, beta)));
            break;
        case bf16mma_shmem_gemm:
            // 和 0 号使用相同的启动规模及动态共享内存预算。读普通版时可直接定位到 int4 复制与块同步。
            checkCudaErrors(
                cudaFuncSetAttribute(compute_bf16gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, SHMEM_SZ));
            checkKernelErrors((compute_bf16gemm<<<deviceProp.multiProcessorCount * 2, THREADS_PER_BLOCK, SHMEM_SZ>>>(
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
        // 2 号每块 (128, 4) 有 16 个 warp，沿两个方向各排 4 个 16 × 16 输出片段，覆盖 64 × 64。
        // 默认 gridDim 为 (128, 128)。这里没有传第三个启动参数，也没有显式的共享内存搬运。
        blockDim.x = 128;
        blockDim.y = 4;

        gridDim.x = (M_GLOBAL + (M * blockDim.x / 32 - 1)) / (M * blockDim.x / 32);
        gridDim.y = (N_GLOBAL + N * blockDim.y - 1) / (N * blockDim.y);

        printf("Computing... using simple_wmma_gemm kernel\n");
        simple_wmma_bf16gemm<<<gridDim, blockDim>>>(A, B, C, D, M_GLOBAL, N_GLOBAL, K_GLOBAL, alpha, beta);
#if CPU_DEBUG
        checkCudaErrors(cudaMemcpy(result_hD, D, sizeof(float) * M_GLOBAL * N_GLOBAL, cudaMemcpyDeviceToHost));
#endif
    }

    // CPU 在 cudaEventSynchronize 等默认流到达 stop。CPU_DEBUG = 1 时，前面的 D 回传也落入计时区间。
    checkCudaErrors(cudaEventRecord(stop));
    checkCudaErrors(cudaEventSynchronize(stop));

#if CPU_DEBUG
    printf("Verifying correctness of the computations...\n");

    // CPU 的三重循环在 stop 之后。按绝对误差 0.1 逐项打印超差下标，按 i / N_GLOBAL 和 i % N_GLOBAL 还原行列。
    // 出现 mismatch 只打印信息，main 末尾仍返回 0。默认 CPU_DEBUG = 0 时没做这项比较。
    memcpy(result_host, C_h, sizeof(float) * M_GLOBAL * N_GLOBAL);

    matMultiplyOnHost(A_h, B_h, result_host, alpha, beta, M_GLOBAL, K_GLOBAL, K_GLOBAL, N_GLOBAL, M_GLOBAL, N_GLOBAL);

    for (int i = 0; i < N_GLOBAL * M_GLOBAL; i++) {
        if (fabs(result_hD[i] - result_host[i]) > 0.1f) {
            printf("mismatch i=%d result_hD=%f result_host=%f\n", i, result_hD[i], result_host[i]);
        }
    }
    free(result_hD);
    free(result_host);
#endif

    float milliseconds = 0;

    // 毫秒除以 1000 得秒。一乘一加计 2 次运算，按 2 × 8192³ 除以秒数再除以 10¹² 得到有效 TFLOP/s。
    // 这个口径只算矩阵乘法的主体。单次样例的计时不足以判断某种精度或搬运方案在实际负载下更快。
    checkCudaErrors(cudaEventElapsedTime(&milliseconds, start, stop));

    printf("Time: %f ms\n", milliseconds);
    printf("TFLOPS: %.2f\n", (((double)M_GLOBAL * N_GLOBAL * K_GLOBAL * 2) / (milliseconds / 1000.)) / 1e12);

    // 主机 malloc 对应 free，设备 cudaMalloc 对应 cudaFree。shmem 随各自的线程块结束而失效。
    // 本示例退出前没有显式销毁两个计时事件。长期运行的程序用完后可用 cudaEventDestroy 分别释放。
    free(A_h);
    free(B_h);
    free(C_h);
    checkCudaErrors(cudaFree((void *)A));
    checkCudaErrors(cudaFree((void *)B));
    checkCudaErrors(cudaFree((void *)C));
    checkCudaErrors(cudaFree((void *)D));

    return 0;
}

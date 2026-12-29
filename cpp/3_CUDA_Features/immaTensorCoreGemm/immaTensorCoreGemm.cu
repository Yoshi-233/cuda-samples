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

// 阅读顺序　先看 main 里的类型、系数与启动条件，再看 simple_wmma_gemm_imma 的一次整数乘加。
// 读过前几种精度后，可直接跳到 compute_gemm_imma 的【3】和【4】，重点看每条要几个 lane、指针按什么单位移动。
// 同目录 immaTensorCoreGemm.html 可以切换点积下标与分批大小，也可以代入不同的 α、β 检查整数除法。
//
// 目标为 D[146][147] = α × Σ A[146][p] × B[p][147] + β × C[146][147]。下标从 0 开始。
// p 从 0 到 4095。先跟 p = 5 的一项，再追到整张 16 × 16 片段的写回。以下数值按默认宏推算。
// A、B 每项占 1 字节，沿 p 连续存放。C、D 和累加器每项占 4 字节。同一条 int4 复制能搬 16 个输入或 4 个输出。
// CUDA sample demonstrating a integer GEMM computation using the Warp Matrix
// Multiply and Accumulate API.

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
// matrices from
//   global memory to shared memory. After that, all warps in the CTA reuse the
//   A and B data from shared memory, thus reducing the number of data copies
//   from global memory.
// - The portions of the A and B matrices are stored in shared memory with an
// additional
//   padding (skew) to reduce the number of shared memory access bank conflicts.
//   (See a detailed explanation near the SKEW_HALF macro definition.)
// - When the CTA finishes computing the tiles of the resulting matrix, each
// warp stores
//   its subtiles to shared memory. The CTA then copies the shared memory
//   contents to global memory, again avoiding redundant random global memory
//   accesses.
// - Note that the CTA tile size is chosen to maximize the GPU register
// utilization,
//   but carefully enough to avoid local memory use.

#include <assert.h>
#include <cuda.h>
// mma.h 提供 WMMA。这里用 uint8_t 乘数和 int 累加器。IMMA 对应整数量化推理中的矩阵乘加环节。
// 实际模型还要处理缩放因子、零点、舍入和饱和等问题。本程序直接生成小整数，没有实现完整量化流程。
#include <mma.h>
#include <stdio.h>

// helper functions and utilities to work with CUDA
#include <helper_cuda.h>
#include <helper_functions.h>

// Externally configurable parameters.

// 默认只做计时。设为 1 会把 GPU 的 D 拷回主机，执行 4096³ 次 CPU 乘加并逐项比较整数结果。
#ifndef CPU_DEBUG
// Set this to 1 to verify the correctness of the GPU-computed matrix.
#define CPU_DEBUG 0
#endif

// 编译期默认把块内共享内存预算限制在 64 KiB，选 CHUNK_K = 8。设为 0 时选 16，预算为 72 KiB。
// 这里改变的是一次缓存多少个点积项。完整的点积长度由 K_GLOBAL 决定。
#ifndef SHARED_MEMORY_LIMIT_64K
// Set this to 0 to use more than 64 Kb of shared memory to cache data, to
// improve the performance of the computations on GPU.
// Note that you need a GPU that can have more than 64 Kb of shared memory
// per multiprocessor.
#define SHARED_MEMORY_LIMIT_64K 1
#endif

// GPU configuration.

#define WARP_SIZE 32

// MMA matrix tile dimensions.

// 分块版使用 M、N、K，简版使用 WMMA_M、WMMA_N、WMMA_K。这里两组恰好都是 16 × 16 × 16。
// 一个 warp 共同执行一次 mma_sync，给 16 × 16 个输出各加入 16 个乘积。
#define M 16
#define N 16
#define K 16

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

// GEMM configuration.

// 每个方向都有 256 个小块，乘上 16 后，A、B、C、D 都是 4096 方阵。读代码时仍要区分行和列。
// A 用下标 r × K_GLOBAL + p，B 按列存，逻辑 B[p][c] 用 c × K_GLOBAL + p。C、D 用 r × N_GLOBAL + c。
#define M_TILES 256
#define N_TILES 256
#define K_TILES 256

#define M_GLOBAL (M * M_TILES)
#define N_GLOBAL (N * N_TILES)
#define K_GLOBAL (K * K_TILES)

#define C_LAYOUT wmma::mem_row_major

// Implementation constants.

// 分块版一个 block 有 8 个 warp，共 256 个线程。简版另在 main 中启动二维线程块。
#define WARPS_PER_BLOCK   8
#define THREADS_PER_BLOCK (WARP_SIZE * WARPS_PER_BLOCK)

// 默认每批取 8 个长度为 16 的 K 片段，即 128 项，完整点积共 32 批。另一配置每批 256 项，共 16 批。
// 核算下面英文描述时注意 uint8_t 占 1 字节。默认 A、B 有效数据各占 16 KiB，合计 32 KiB。
// 若取 16 个片段，A、B 才各占 32 KiB，加行尾填充后共 72 KiB。最终预算见 main 中的 SHMEM_SZ。
#if SHARED_MEMORY_LIMIT_64K
// With only 64 Kb shared memory available, we can fit two 8-tile chunks of
// the A and B matrix data, that are 16 * 16 * 8 * 8 * 2 = 32 Kb each
// (i.e. two 8x8 arrays of tiles of 16x16 uint8_t-typed elements per CTA).
// But we cannot account the 8 Kb total skew overhead, without which the
// performance would be severely impacted. So we choose to reduce the chunk size
// in half, i.e. the amount of A and B matrix data we cache in shared memory.
// Accordingly, this doubles the number of outer iterations across the global K
// dimension, which only slightly impacts the performance.
#define CHUNK_K 8
#else
#define CHUNK_K 16
#endif

// 一条指 A 的一行或 B 的一列中本批连续的部分。默认 8 × 16 × 1 = 128 字节。
// CUDA 的 int4 是四个 32 位 int 拼成的 16 字节向量，与模型量化里每个数占 4 位的 INT4 分开理解。
// 一个 warp 一轮合计搬 32 × 16 = 512 字节，所以一轮搬 4 条，每条用 8 个 lane。每个 lane 搬 16 个 uint8_t。
#define CHUNK_LINE_BYTES          (CHUNK_K * K * sizeof(uint8_t))
#define WARP_COPY_BYTES           (WARP_SIZE * sizeof(int4))
#define CHUNK_COPY_LINES_PER_WARP (WARP_COPY_BYTES / CHUNK_LINE_BYTES)
#define CHUNK_COPY_LINE_LANES     (WARP_SIZE / CHUNK_COPY_LINES_PER_WARP)

// 沿一行向右排 2 个 warp，沿一列向下排 4 个。一个 warp 算 2 行 × 4 列的片段，每个片段 16 × 16。
// 所以每个 warp 负责 32 行 × 64 列，一个 block 一次处理 128 行 × 128 列。
#define BLOCK_ROW_WARPS 2
#define BLOCK_COL_WARPS 4

#define WARP_ROW_TILES 4
#define WARP_COL_TILES 2

#define BLOCK_ROW_TILES (WARP_ROW_TILES * BLOCK_ROW_WARPS)
#define BLOCK_COL_TILES (WARP_COL_TILES * BLOCK_COL_WARPS)

// 下面的步长用于 C、D，单位为 int。显存跨行加 4096，共享内存跨行加 128。
// 同一排的两个计算 warp 横向相差 64 列。A、B 的共享内存另按 uint8_t 寻址。
#define GLOBAL_MEM_STRIDE N_GLOBAL

#define SHMEM_STRIDE (N * BLOCK_ROW_TILES)
#define SHMEM_OFFSET (N * WARP_ROW_TILES)

// 文件开头提及的填充在这里叫 SKEW_UINT8。默认每行存 128 个有效字节，末尾留 32 字节，行跨度为 160。
// 按每个 32 位字 4 字节、32 个 bank 循环编号，行首相对 bank 每行增加 (160 / 4) % 32 = 8。
// 从相对 bank 0 开始，行首依次为 0、8、16、24、0。多出的 32 字节保持行首对齐，也错开了相邻行。
// 判断冲突仍要检查同一次 warp 访问中各个 lane 取哪些字。填充不参与点积，也不需要从显存加载。
// The macro below is used to shift rows of the A matrix and columns of the B
// matrix in shared memory to minimize possible bank conflicts. Before
// performing the nvcuda::wmma::mma_sync operation, the warp must load the
// matrix data using the nvcuda::wmma::load_matrix_sync operation. Although the
// memory access pattern is not specified for that function, each lane in the
// warp can read one or multiple matrix elements from different matrix rows or
// columns. For shared memory, such access can result in bank conflicts if
// different rows / columns of the matrix map to the same bank. By shifting each
// row and column by a few bytes, we make sure that they map to different banks,
// thus reducing the number of possible bank conflicts. The number of 32
// one-byte "uint8_t" elements is chosen as the minimum possible shift because
// we must keep each row and column 256-bit aligned, as required by
// nvcuda::wmma::load_matrix_sync.
#define SKEW_UINT8 32

// 检查启动后 cudaGetLastError 报告的错误。执行中发生的异步错误还可能在后续同步时报告。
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

// 【输入是怎样得到的】三个数组都在 CPU 端初始化，rand() % 3 只生成 0、1、2。
// 若要把本例和推理中的量化联系起来，可另举一组数据。取零点 0、两个缩放因子均为 0.1，暂令 C = 0。
// 浮点向量 [0.2, 0.5, 0.8] 和 [0.3, 0.6, 0.2] 可量化为 [2, 5, 8] 和 [3, 6, 2]。
// 整数点积 2 × 3 + 5 × 6 + 8 × 2 = 52，恢复原单位得 52 × 0.1 × 0.1 = 0.52。
// 这个课堂例子特意取可整除的数。实际量化可能损失精度，非零零点还要扣除偏移。这里没有执行这些转换。
__host__ void init_host_matrices(uint8_t *a, uint8_t *b, int *c)
{
    for (int i = 0; i < M_GLOBAL; i++) {
        for (int j = 0; j < K_GLOBAL; j++) {
            a[i * K_GLOBAL + j] = (uint8_t)(rand() % 3);
        }
    }

    // 这里 i 是 B 的列号，j 是点积下标。b[147 × 4096 + 5] 对应 B[5][147]，下一个字节是 B[6][147]。
    for (int i = 0; i < N_GLOBAL; i++) {
        for (int j = 0; j < K_GLOBAL; j++) {
            b[i * K_GLOBAL + j] = (uint8_t)(rand() % 3);
        }
    }

    for (int t = 0; t < M_GLOBAL * N_GLOBAL; t++) {
        c[t] = (rand() % 3);
    }
}

// 【分块版】先把 C 装入 int 累加器。随后分批缓存 A 与 B，所有 warp 复用它们进行乘加。
// 最终把结果经共享内存写入 D。重点看每次重新使用这片共享空间之前，谁必须先读完旧数据。
__global__ void compute_gemm_imma(const uint8_t *A, const uint8_t *B, const int *C, int *D, int alpha, int beta)
{
    // 同一块动态共享内存由本 block 独享。按二维 shmem 访问 A、B 时，每行跨 160 个 uint8_t。
    // 把首地址转成 int* 访问 C、D 时，另按每行 128 个 int，即 512 字节来计算。强转本身不做数值转换。
    extern __shared__ uint8_t shmem[][CHUNK_K * K + SKEW_UINT8];

    // Warp and lane identification.
    // 一维块内 threadIdx.x = warpId × 32 + laneId。后面会用线程 16、152 搬输入，用线程 36 搬 C、D。
    const unsigned int warpId = threadIdx.x / WARP_SIZE;
    const unsigned int laneId = threadIdx.x % WARP_SIZE;

    // Offset in shared memory from which the B matrix is stored.
    // 共享行 0～127 存 A 的 128 行，128～255 存 B 的 128 列。每条数据的第二维都沿 p 连续。
    const size_t shmem_idx_b_off = BLOCK_COL_TILES * M;

    // This pointer is used to access the C and D matrix tiles this warp computes.
    // 【1　同一个位置的两种分工】计算区域的左上角是块内 [(warpId / 2) × 32][(warpId % 2) × 64]。
    // 局部 [18][19] 在 warp 0 的计算区域内。这里 K = M = 16，纵向偏移从输出片段高度来理解。
    int *shmem_warp_tile_ptr = (int *)&shmem[0][0] + (warpId / 2) * SHMEM_STRIDE * K * 2 + (warpId % 2) * SHMEM_OFFSET;

    // This pointer is used to stream the C and D matrices block-wide tile to and
    // from shared memory.
    // 搬运时每个 warp 连续搬 16 个完整行。局部第 18 行由 warp 1 负责。stream 是指针名的一部分。
    // 两种分工从同一个共享基址算地址，经块同步把数据从搬运者交给计算者。
    int *shmem_warp_stream_ptr = (int *)&shmem[0][0] + warpId * SHMEM_STRIDE * K;

    // Adjust the beta scaler, as it'll be multiplied by alpha at the end of
    // each tile computation. Technically this is not generally correct (may
    // result in a loss of precision). Zero still needs to be specially handled
    // though.
    // 这里的 α、β 都是 int。代码先算 β / α，用它缩放 C，累加完再把 α 乘回去。
    // 默认 α = β = 1，没有余数。若 α = 2、β = 1，整数除法得 0，即使 C 非零也会丢掉这一项。
    // 例如点积为 52、C = 3，简版和 CPU 得 2 × 52 + 3 = 107，这里会得到 104。α = 0 还会引起除零。
    // 复用这种变形时必须确认整除条件和中间值范围。后面的简版直接在最后合并两个系数。
    beta /= alpha;

    // Each CTA slides along the 128 x 128 tiles from the top left corner of the
    // matrix to the right and down, and selects the next tile to compute. Once
    // there's no such tile, all warps in this CTA exit.
    // 【2　从 D[146][147] 找 C】每行有 4096 / 128 = 32 个输出大块。目标大块为 (1,1)，block_pos = 33。
    // block_tile_i 和 j 是整张矩阵中左上角小块的行列号，均为 8。乘 16 得到左上角元素 [128][128]。
    // 目标的局部坐标是 [18][19]。同一线程块通过 block_pos += gridDim.x 先后处理不同的大块。
    for (unsigned int block_pos = blockIdx.x;; block_pos += gridDim.x) {
        const unsigned int block_tile_i = ((block_pos * BLOCK_ROW_TILES) / N_TILES) * (BLOCK_COL_TILES);
        const unsigned int block_tile_j = (block_pos * BLOCK_COL_TILES) % N_TILES;

        // Stop when there are no more D matrix tiles to compute in this CTA.
        if (block_tile_i >= M_TILES) {
            break;
        }

        // This warp's pointer to the C matrix data to copy memory from to shared
        // memory.
        // warp 1 从第 (8 + 1) × 16 = 144 行、第 8 × 16 = 128 列搬 C。gmem_idx = 144 × 4096 + 128 = 589952。
        // 共享条带起始下标为 16 × 128 = 2048。两侧指针此时均按 int 寻址。
        const size_t gmem_idx                 = (block_tile_i + warpId) * M * GLOBAL_MEM_STRIDE + block_tile_j * N;
        const int   *src_gmem_warp_stream_ptr = &C[gmem_idx];

        // Stream multiple C tiles to shared memory.
        // 线程 36 是 warp 1 的 lane 4。转换成 int4* 后加 4 相当于前进 16 个 int，每次覆盖连续 4 列。
        // i = 2 时读取显存 589952 + 2 × 4096 + 16 = 598160 起的 4 个 int，写入共享 2048 + 2 × 128 + 16 = 2320 起的 4 个 int。
        // 最后一项就是 C[146][147]，从下标 598163 送到 2323。
#pragma unroll
        for (int i = 0; i < K; i++) {
            typedef int4 copy_t;

            *((copy_t *)(shmem_warp_stream_ptr + SHMEM_STRIDE * i) + laneId) =
                *((copy_t *)(src_gmem_warp_stream_ptr + GLOBAL_MEM_STRIDE * i) + laneId);
        }

        // 等整个 block 的 C 写完，warp 0 才能读到 warp 1 搬来的元素。
        __syncthreads();

        // These fragments will accumulate the result of A and B matrix fragment
        // multiplications along the K_GLOBAL dimension.
        // c[2][4] 对应一个 warp 的 8 个 int 累加器片段。255 × 255 = 65025，已经超过 uint8_t 的上限。
        // 若 4096 项都取最大值，点积为 266342400，能放入 int32。另加 C、再乘系数时仍要单独检查范围。
        // 累加器声明在 tile_k 循环外，同一大块换批时会保留已经算好的部分和。
        wmma::fragment<wmma::accumulator, M, N, K, int> c[WARP_COL_TILES][WARP_ROW_TILES];

        // Load the C matrix tiles into fragments from shared memory.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
                // warp 0 的 c[1][1] 从共享 [16][16] 开始，下标 2064。片段内 [2][3] 对应 2064 + 2 × 128 + 3 = 2323。
                // 此时 i、j 选择小块，前面搬运循环的 i 选择整行。片段坐标不能直接当成某个线程的 x[t] 下标。
                const int *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * K + j * N;

                wmma::load_matrix_sync(c[i][j], tile_ptr, SHMEM_STRIDE, C_LAYOUT);
            }
        }

        // 等全块把 C 读进各自的片段，才能用 A、B 覆盖这片共享内存。缩放只访问片段中的局部数据。
        __syncthreads();

        // Scale the C matrix.
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
#pragma unroll
                for (int t = 0; t < c[i][j].num_elements; t++) {
                    // 此时 beta 存的是整数商。默认值为 1，C 作为初值只加入一次。
                    c[i][j].x[t] *= beta;
                }
            }
        }

        // Select what warp copies what matrix to shared memory.
        // Warps 0-3 copy the A matrix, warps 4-7 copy the B matrix.
        // 【3　从显存搬 A、B】位置 33 的 warp 0～3 每个搬 A 的 32 行，起始行依次是 128、160、192、224。
        // warp 4～7 各搬 B 的 32 列，起始列同样是 128、160、192、224。warp_ptr 先指向各自范围中 p = 0 的位置。
        const uint8_t *warp_ptr = (warpId < 4) ? (&A[block_tile_i * M * K_GLOBAL] + M * K_GLOBAL * (warpId % 4) * 2)
                                               : (&B[block_tile_j * N * K_GLOBAL] + N * K_GLOBAL * (warpId % 4) * 2);

        // Go through the global K dimension by a fixed step at a time.
        // tile_k 以 16 项为单位。默认取 0、8、16、…、248，共 32 批。第一批覆盖 p = 0～127，第二批从 128 开始。
        // 每批重新定位显存源地址，使用同一片共享空间。下面复制循环的 i 只在本批内部换行或换列。
#pragma unroll
        for (int tile_k = 0; tile_k < K_TILES; tile_k += CHUNK_K) {
            // Copy slices of the A and B matrices to shared memory.
            // The first half of the warps in the CTA copy the A matrix, the rest copy
            // the B matrix.
            // warp 0 的 A 从共享行 0 开始，warp 4 的 B 从共享行 128 开始。下一步按 lane 分组再加偏移。
            size_t shmem_idx = warpId < (WARPS_PER_BLOCK / 2)
                                 ? (M * (warpId % (WARPS_PER_BLOCK / 2)) * 2)
                                 : (N * (warpId % (WARPS_PER_BLOCK / 2)) * 2 + shmem_idx_b_off);

            // First half of the warp copies the first row / column of the matrix,
            // the second half of the warp copies the next.
            // 【4　把一条表达式分成三个单位】默认每个 warp 分成四组，lane 0～7、8～15、16～23、24～31。
            // 上面的半个 warp 一条适用于 CHUNK_K = 16，默认 CHUNK_K = 8 时一个 warp 一轮搬四条。
            // 先用 uint8_t* 加 tile_k × 16，定位本批的首项。再加 (laneId / 8) × 4096，选择组负责的行或列。
            // 最后转为 int4*，加 laneId % 8。这里每加 1 跨 16 字节，决定本条中哪 16 项归当前 lane。
            // 例如 lane 17 选第 2 组，组内编号为 1，取本条下标 16～31。lane_ptr 到这里仅算出地址。
            int4 *lane_ptr = (int4 *)(warp_ptr + tile_k * K + (laneId / CHUNK_COPY_LINE_LANES) * K_GLOBAL)
                           + (laneId % CHUNK_COPY_LINE_LANES);

            // Shift the second half of the warp to the next row / column in the
            // shared memory.
            // 共享内存也按 laneId / 8 选一条。A 第 18 行和 B 第 19 列是大块内的局部坐标。
            // 18 = 4 × 4 + 2，19 = 4 × 4 + 3。两者都在复制轮次 i = 4，分别落在组 2、组 3。
            shmem_idx += laneId / CHUNK_COPY_LINE_LANES;

            // 每个 warp 负责 32 条，一轮搬 4 条，共 8 轮。跟 p = 5，它落在条内的第 0 段 0～15。
            // 线程 16 为 warp 0 的 lane 16，搬 A 的行 130、134、138、142、146、150、154、158。
            // 线程 152 为 warp 4 的 lane 24，搬 B 的列 131、135、139、143、147、151、155、159。
#pragma unroll
            for (int i = 0; i < ((WARP_SIZE / 2) / CHUNK_COPY_LINES_PER_WARP) * 2; i++) {
                // Copy 16 bytes at once in each lane.
                // 这里才通过 *lane_ptr 取出 16 字节，写入共享内存。i = 4 时两条路线分别为
                // 线程 16　A[146][0～15] → shmem[18][0～15]，p = 5 的字节偏移从 598021 变为 18 × 160 + 5 = 2885。
                // 线程 152　B[0～15][147] → shmem[147][0～15]，偏移从 602117 变为 (128 + 19) × 160 + 5 = 23525。
                *((int4 *)&shmem[shmem_idx][0] + (laneId % CHUNK_COPY_LINE_LANES)) = *lane_ptr;

                // Advance the global memory pointer and the shared memory index.
                // lane_ptr 原为 int4*。先转回 uint8_t*，再加 4096 × 4 = 16384 字节，最后转回 int4* 供下次复制。
                // 若直接在 int4* 上加 16384，会跳过 262144 字节，步长放大 16 倍。共享行号加 4，只跨 4 × 160 = 640 字节。
                // i 从 4 变 5 时，线程 16 去读 A 第 150 行，线程 152 去读 B 第 151 列，仍然各取 p = 0～15。
                lane_ptr = (int4 *)((uint8_t *)lane_ptr + K_GLOBAL * CHUNK_COPY_LINES_PER_WARP);
                shmem_idx += CHUNK_COPY_LINES_PER_WARP;
            }

            // 等全块把本批 A、B 写完。接下来 warp 0 既要读自己搬的 A，也要读 warp 4 搬的 B。
            __syncthreads();

            // Compute a grid of C matrix tiles in each warp.
            // 【5　从 UINT8 到 INT32】每批分成 8 步。p = tile_k × 16 + k_step × 16 + 段内下标。
            // p = 5 在第 0 批、第 0 步。p = 21 同批换成第 1 步。p = 133 要换批，tile_k = 8，k_step 回到 0。
            // 对一个输出，32 批 × 8 步 × 16 项 = 4096 项。每一步的输入片段更新，整数累加器继续保留。
#pragma unroll
            for (int k_step = 0; k_step < CHUNK_K; k_step++) {
                wmma::fragment<wmma::matrix_a, M, N, K, uint8_t, wmma::row_major> a[WARP_COL_TILES];
                wmma::fragment<wmma::matrix_b, M, N, K, uint8_t, wmma::col_major> b[WARP_ROW_TILES];

#pragma unroll
                for (int i = 0; i < WARP_COL_TILES; i++) {
                    // 第一批第 0 步，warp 0 的 a[1] 从 shmem[16][0] 读一张 16 × 16 表。
                    // A[146][5] 在这张表内是 [2][5]。传入的跨行步长 160 包含填充，实际只读取有效输入。
                    size_t         shmem_idx_a = (warpId / 2) * M * 2 + (i * M);
                    const uint8_t *tile_ptr    = &shmem[shmem_idx_a][k_step * K];

                    wmma::load_matrix_sync(a[i], tile_ptr, K * CHUNK_K + SKEW_UINT8);

#pragma unroll
                    for (int j = 0; j < WARP_ROW_TILES; j++) {
                        // i = 0 时依次装入四张 b[j]。i = 1 改算下一组 16 行，输出列没有变，同一步的四张 B 可直接复用。
                        if (i == 0) {
                            // Load the B matrix fragment once, because it is going to be
                            // reused against the other A matrix fragments.
                            // warp 0 的 b[1] 在第 0 步从 shmem[128 + 16][0] 开始。B 按列装入，
                            // 片段 [5][3] 对应共享 [144 + 3][5]，即线程 152 搬入的 B[5][147]。
                            size_t shmem_idx_b      = shmem_idx_b_off + (WARP_ROW_TILES * N) * (warpId % 2) + (j * N);
                            const uint8_t *tile_ptr = &shmem[shmem_idx_b][k_step * K];

                            wmma::load_matrix_sync(b[j], tile_ptr, K * CHUNK_K + SKEW_UINT8);
                        }

                        // 对 i = 1、j = 1，warp 0 的 32 个线程共同更新 c[1][1] 的 256 个 int 结果。
                        // a[1] 的 [2][5] 与 b[1] 的 [5][3] 贡献给片段内 [2][3]。同一次调用还加入本步其余 15 个乘积。
                        wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
                    }
                }
            }

            // 等所有 warp 用完本批数据。下一批 p = 133 会复用 p = 5 的共享位置，不能提前覆盖。
            // 最后一批也需要这次同步，因为接下来同一片内存又会被改写成 D。
            __syncthreads();
        }

        // Store the D fragments to shared memory.
        // 【6　写回 D】每个线程把自己持有的局部累加值乘回 α，再由整个 warp 按行写出 16 × 16 小表。
        // 共享内存重新按 int 寻址，行跨度 128。warp 0 把目标放回下标 2323。
#pragma unroll
        for (int i = 0; i < WARP_COL_TILES; i++) {
#pragma unroll
            for (int j = 0; j < WARP_ROW_TILES; j++) {
#pragma unroll
                // Uniform, point-wise transformations of ALL fragment elements by ALL
                // threads in the warp are well-defined even though element indices
                // within fragment storage are not defined.
                for (int t = 0; t < c[i][j].num_elements; t++)
                    c[i][j].x[t] *= alpha;

                int *tile_ptr = shmem_warp_tile_ptr + i * SHMEM_STRIDE * K + j * N;

                wmma::store_matrix_sync(tile_ptr, c[i][j], SHMEM_STRIDE, C_LAYOUT);
            }
        }

        // 整块写完所有计算矩形后，才能按完整行搬出 D。
        __syncthreads();

        // Now that shared memory contains all the D tiles, stream them to global
        // memory.
        int *dst_gmem_warp_stream_ptr = &D[gmem_idx];

        // 线程 36 在 i = 2 取共享下标 2320～2323 的 4 个 int，写到 D 的 598160～598163。
        // 最后一项就是 D[146][147]。这里的 int4 搬 4 个 int，与搬 A 或 B 时的 16 个字节总量相同。
#pragma unroll
        for (int i = 0; i < K; i++) {
            *((int4 *)(dst_gmem_warp_stream_ptr + GLOBAL_MEM_STRIDE * i) + laneId) =
                *((int4 *)(shmem_warp_stream_ptr + SHMEM_STRIDE * i) + laneId);
        }

        // 等当前 D 的数据全部从共享内存读走，下一轮 block_pos 才能用 C 覆盖这些位置。
        __syncthreads();
    }
}

// Performs an MxNxK GEMM (C=alpha*A*B + beta*C) assuming:
//  1) Matrices are packed in memory.
//  2) M, N and K are multiples of 16.
//  3) Neither A nor B are transposed.
// Note: This is a less performant version of the compute_gemm_imma kernel. It
// is designed for
//       demonstration purposes only to show the CUDA WMMA API use without
//       relying on availability of the shared memory.
// 【简版】先看每个 warp 如何直接从显存装片段、累加、合并系数并写回。没有显式的块内共享缓存。
// 一个 warp 只算一个 16 × 16 输出小块。这个版本在 main 的共享内存判断不满足时使用。
__global__ void simple_wmma_gemm_imma(const uint8_t *a,
                                      const uint8_t *b,
                                      const int     *c,
                                      int           *d,
                                      int            m_ld,
                                      int            n_ld,
                                      int            k_ld,
                                      int            alpha,
                                      int            beta)
{
    // Leading dimensions. Packed with no transpositions.
    // lda 是 A 的行跨度，ldb 是 B 的列跨度，ldc 是 C、D 的行跨度，单位均为各自的元素。
    // 本例三者都为 4096。若改为非方阵，紧密行主序 A 的跨度应取 k_ld，原例这里写 m_ld 依赖 M = K。
    int lda = m_ld;
    int ldb = k_ld;
    int ldc = n_ld;

    // Tile using a 2D grid
    // D[146][147] 在全局小块 (9,9)，该块左上角 [144][144]，片段内坐标 [2][3]。
    // 按 main 的块形状，block (2,2) 内 threadIdx.y = 1 且 threadIdx.x = 32～63 的 32 个线程共同计算它。
    int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    int warpN = (blockIdx.y * blockDim.y + threadIdx.y);

    // Declare the fragments
    // 前两个片段保存无符号 8 位输入，后两个片段使用 32 位有符号整数。acc_frag 从零累加点积，
    // c_frag 到最后才装入 C。fill_fragment 里的 0.0f 可精确转成整数 0，累加器类型由模板确定。
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, uint8_t, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, uint8_t, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, int>                   acc_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, int>                   c_frag;

    wmma::fill_fragment(acc_frag, 0.0f);

    // Loop over k
    // 每次沿点积方向加 16，依次为 0、16、…、4080。一个 warp 调用 256 次 mma_sync 算完整张小表。
    for (int i = 0; i < k_ld; i += WMMA_K) {
        int aCol = i;
        int aRow = warpM * WMMA_M;

        // 这里变量名容易看反，要结合下方的实际地址看。bCol 存的是沿点积方向的行号 i，bRow 存的是输出列起点。
        // b + bCol + bRow × ldb 对应逻辑 B[i][warpN × 16]。第一步从 B[0][144] 读，和列主序布局相符。
        // 下方边界条件却按变量名检查，方阵时 k_ld 与 n_ld 相等。推广到矩形时应按逻辑行与 K、逻辑列与 N 分别比较。
        int bCol = i;
        int bRow = warpN * WMMA_N;

        // Bounds checking
        if (aRow < m_ld && aCol < k_ld && bRow < k_ld && bCol < n_ld) {
            // Load the inputs
            // i = 0 时 A 从 A[144][0] 开始，B 从 B[0][144] 开始。首地址相对各自数组的偏移相同，基址不同。
            // 在片段内，目标的一项取 A[2][5] 和 B[5][3]。
            wmma::load_matrix_sync(a_frag, a + aCol + aRow * lda, lda);
            wmma::load_matrix_sync(b_frag, b + bCol + bRow * ldb, ldb);

            // Perform the matrix multiplication
            // 第四个参数是旧累加值，第一个参数接收新值，所有线程共同更新片段。
            wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        }
    }

    // Load in the current value of c, scale it by beta, and add this our result
    // scaled by alpha
    int cCol = warpN * WMMA_N;
    int cRow = warpM * WMMA_M;

    if (cRow < m_ld && cCol < n_ld) {
        wmma::load_matrix_sync(c_frag, c + cCol + cRow * ldc, ldc, wmma::mem_row_major);

        // 直接对两个同形状的 int 片段逐项做 α × AB + β × C。这里没有提前做 β / α，便于对照分块版的整除条件。
        for (int i = 0; i < c_frag.num_elements; i++) {
            c_frag.x[i] = alpha * acc_frag.x[i] + beta * c_frag.x[i];
        }

        // Store the output
        // 由 warp 按行布局写回 D，不需要先确定哪一个线程持有 [2][3]。
        wmma::store_matrix_sync(d + cCol + cRow * ldc, c_frag, ldc, wmma::mem_row_major);
    }
}

// 【CPU 参考】用普通三重循环直接按数学定义算，传入的 C 是原输入的副本，函数把结果写回这份副本。
__host__ void matMultiplyOnHost(uint8_t *A,
                                uint8_t *B,
                                int     *C,
                                int      alpha,
                                int      beta,
                                int      numARows,
                                int      numAColumns,
                                int      numBRows,
                                int      numBColumns,
                                int      numCRows,
                                int      numCColumns)
{
    for (int i = 0; i < numCRows; i++) {
        for (int j = 0; j < numCColumns; j++) {
            int temp = 0;

            for (int k = 0; k < numAColumns; k++) {
                // 跟踪 i = 146、j = 147、k = 5。A 的偏移为 146 × 4096 + 5 = 598021，B 为 147 × 4096 + 5 = 602117。
                // 两个 uint8_t 参与该 C++ 表达式时先提升为 int，再相乘并累加。可对照分块版的两个输入字节。
                temp += A[i * numAColumns + k] * B[j * numBRows + k];
            }

            // 这里在点积结束后才合并 α、β。C 的下标为 146 × 4096 + 147 = 598163，单位是 int。
            C[i * numCColumns + j] = temp * alpha + beta * C[i * numCColumns + j];
        }
    }
}

// 【阅读入口】先看 3 件事。A、B 用哪种类型，C、D 和累加器用哪种类型，主机怎样选择核函数。
// 这里演示 D = αAB + βC 的整数运算。主机选分块版或简版，二者会读相同的设备数组并把结果写入 D。
int main(int argc, char **argv)
{
    printf("Initializing...\n");

    int dev = findCudaDevice(argc, (const char **)argv);

    cudaDeviceProp deviceProp;
    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, dev));

    // Tensor cores require a GPU of Volta (SM72) architecture or higher.
    // 本例按计算能力至少 7.2 筛选设备。T400 报告 7.5，可以通过这项检查。检查本身不验证性能和结果。
    if (deviceProp.major < 7 || (deviceProp.major <= 7 && deviceProp.minor < 2)) {
        printf("immaTensorCoreGemm requires SM 7.2 or higher to use Tensor Cores.  "
               "Exiting...\n");
        exit(EXIT_WAIVED);
    }

    printf("M: %d (%d x %d)\n", M_GLOBAL, M, M_TILES);
    printf("N: %d (%d x %d)\n", N_GLOBAL, N, N_TILES);
    printf("K: %d (%d x %d)\n", K_GLOBAL, K, K_TILES);

    // 后缀 _h 表示主机输入。A、B 无符号，范围为 0～255。C 与输出 D 都按 int 处理。
    // 开启 CPU_DEBUG 后 result_hD 接收 GPU 的 D，result_host 从 C 的副本开始计算参考结果。
    uint8_t *A_h = NULL;
    uint8_t *B_h = NULL;
    int     *C_h = NULL;
#if CPU_DEBUG
    int *result_hD   = NULL;
    int *result_host = NULL;
#endif

    A_h = (uint8_t *)malloc(sizeof(uint8_t) * M_GLOBAL * K_GLOBAL);
    B_h = (uint8_t *)malloc(sizeof(uint8_t) * K_GLOBAL * N_GLOBAL);
    C_h = (int *)malloc(sizeof(int) * M_GLOBAL * N_GLOBAL);
#if CPU_DEBUG
    result_hD   = (int *)malloc(sizeof(int) * M_GLOBAL * N_GLOBAL);
    result_host = (int *)malloc(sizeof(int) * M_GLOBAL * N_GLOBAL);
#endif

    uint8_t *A = NULL;
    uint8_t *B = NULL;
    int     *C = NULL;
    int     *D = NULL;

    // cudaMalloc 通过指针变量的地址返回设备指针，大小按字节传入。4096² 个元素，A、B 各占 16 MiB，
    // C、D 各占 64 MiB，四个设备数组共占 160 MiB。这里没有把主机副本、上下文等额外开销算进去。
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&A), sizeof(uint8_t) * M_GLOBAL * K_GLOBAL));
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&B), sizeof(uint8_t) * N_GLOBAL * K_GLOBAL));
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&C), sizeof(int) * M_GLOBAL * N_GLOBAL));
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&D), sizeof(int) * M_GLOBAL * N_GLOBAL));

    // 检查数组首地址是否按 128 字节对齐。后续 int4 复制的地址还由行跨度、批起点和 lane 的偏移共同决定。
    assert(((unsigned long long)A) % 128 == 0);
    assert(((unsigned long long)B) % 128 == 0);
    assert(((unsigned long long)C) % 128 == 0);
    assert(((unsigned long long)D) % 128 == 0);

    init_host_matrices(A_h, B_h, C_h);

    // A、B、C 分别从主机拷到显存。输入 C 保持不变，输出 D 另行清零。这几次传输在计时区间之前。
    checkCudaErrors(cudaMemcpy(A, A_h, sizeof(uint8_t) * M_GLOBAL * K_GLOBAL, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(B, B_h, sizeof(uint8_t) * N_GLOBAL * K_GLOBAL, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(C, C_h, sizeof(int) * M_GLOBAL * N_GLOBAL, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemset(D, 0, sizeof(int) * M_GLOBAL * N_GLOBAL));

    printf("Preparing data for GPU...\n");

    assert(((unsigned long long)A) % 128 == 0);
    assert(((unsigned long long)B) % 128 == 0);
    assert(((unsigned long long)C) % 128 == 0);
    assert(((unsigned long long)D) % 128 == 0);

    // 【按阶段计算共享内存】默认 CHUNK_K = 8，A、B 要同时存在，共 2 × 128 × (128 + 32) × 1 = 40960 字节。
    // C 搬入和 D 写回各需 128 × 128 × 4 = 65536 字节。三段时间复用同一片空间，所以申请 max(40,64) = 64 KiB。
    // 改用 CHUNK_K = 16 时，每条有效数据扩大到 256 字节，A、B 共 2 × 128 × (256 + 32) = 72 KiB。
    enum {
        // Compute the right amount of shared memory to request.
        // We need shared memory to hold per-CTA C and D matrix tiles, and to cache
        // per-CTA chunks
        // of the A and B matrices. Therefore, the right amount to request is the
        // maximum of those
        // two numbers.
        SHMEM_SZ = MAX(sizeof(uint8_t) * (BLOCK_COL_TILES * M) * (CHUNK_K * K + SKEW_UINT8) * 2,
                       M * (BLOCK_ROW_WARPS * WARP_ROW_TILES) * N * (BLOCK_COL_WARPS * WARP_COL_TILES) * sizeof(int))
    };

    printf("Required shared memory size: %lu Kb\n", SHMEM_SZ / 1024UL);

    // α 和 β 是 GEMM 的整数系数。这里都为 1，D = AB + C。它们和量化过程中把浮点数映射到整数的 scale 有不同用途。
    // 按当前 0～2 输入估计，每项最大为 2 × 2，点积加 C 最大为 4096 × 4 + 2 = 16386。
    int alpha = 1;
    int beta  = 1;

    cudaEvent_t start, stop;

    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));
    checkCudaErrors(cudaEventRecord(start));

    // If enough shared memory available on the GPU use high performant kernel
    // 主机通过每个 SM 的共享内存总量选择分支。单块还须满足该设备的动态共享内存上限。
    // 本例没有 -kernel 选项。分块版每块 256 个线程，网格块数取 SM 数，借助 block_pos 循环遍历 32 × 32 个大块。
    if (deviceProp.sharedMemPerMultiprocessor >= SHMEM_SZ) {
        printf("Computing... using high performance kernel compute_gemm_imma \n");

        // 先为 compute_gemm_imma 设置允许的动态共享内存上限，启动时的第三个参数再指定每块实际申请的字节数。
        checkCudaErrors(cudaFuncSetAttribute(compute_gemm_imma, cudaFuncAttributeMaxDynamicSharedMemorySize, SHMEM_SZ));
        checkKernelErrors((compute_gemm_imma<<<deviceProp.multiProcessorCount, THREADS_PER_BLOCK, SHMEM_SZ>>>(
            A, B, C, D, alpha, beta)));
#if CPU_DEBUG
        checkCudaErrors(cudaMemcpy(result_hD, D, sizeof(int) * M_GLOBAL * N_GLOBAL, cudaMemcpyDeviceToHost));
#endif
    }
    else {
        dim3 gridDim;
        dim3 blockDim;

        // blockDim.x must be a multiple of warpSize
        // 128x4 means we have 16 warps and a block computes a 64x64 output tile
        // 简版每个 block 是 (128,4)，512 个线程排成 4 × 4 个 warp。每个 warp 算 16 × 16，
        // 每个 block 覆盖 64 × 64 个输出。默认网格是 (64,64)，没有显式分配动态共享内存。
        blockDim.x = 128;
        blockDim.y = 4;

        gridDim.x = (M_GLOBAL + (WMMA_M * blockDim.x / 32 - 1)) / (WMMA_M * blockDim.x / 32);
        gridDim.y = (N_GLOBAL + WMMA_N * blockDim.y - 1) / (WMMA_N * blockDim.y);

        printf("Computing... using simple_wmma_gemm_imma kernel\n");
        simple_wmma_gemm_imma<<<gridDim, blockDim>>>(A, B, C, D, M_GLOBAL, N_GLOBAL, K_GLOBAL, alpha, beta);
#if CPU_DEBUG
        checkCudaErrors(cudaMemcpy(result_hD, D, sizeof(int) * M_GLOBAL * N_GLOBAL, cudaMemcpyDeviceToHost));
#endif
    }

    // CPU 在 cudaEventSynchronize 等默认流到达 stop。计时从选分支前开始，CPU_DEBUG 开启时还包含 D 的回传。
    checkCudaErrors(cudaEventRecord(stop));
    checkCudaErrors(cudaEventSynchronize(stop));

#if CPU_DEBUG
    printf("Verifying correctness of the computations...\n");

    // CPU 计算在 stop 之后。这里检查整数结果是否完全相等。若出现 mismatch，用 i / 4096、i % 4096 还原行列。
    // 原例只打印差异，最后仍返回 EXIT_SUCCESS。默认 CPU_DEBUG = 0 时没有做这一项验证。
    memcpy(result_host, C_h, sizeof(int) * M_GLOBAL * N_GLOBAL);

    matMultiplyOnHost(A_h, B_h, result_host, alpha, beta, M_GLOBAL, K_GLOBAL, K_GLOBAL, N_GLOBAL, M_GLOBAL, N_GLOBAL);

    for (int i = 0; i < N_GLOBAL * M_GLOBAL; i++) {
        if (abs(result_hD[i] - result_host[i]) > 0) {
            printf("mismatch i=%d result_hD=%d result_host=%d\n", i, result_hD[i], result_host[i]);
        }
    }
    free(result_host);
    free(result_hD);
#endif

    float milliseconds = 0;

    // 一乘一加计两次整数运算。用 2 × 4096³ 除以秒数，再除以 10¹² 得到 TOPS。
    // 事件只围住一次启动及其附近操作。该数字不包含模型量化、反量化，也不能代表端到端推理吞吐量。
    checkCudaErrors(cudaEventElapsedTime(&milliseconds, start, stop));

    printf("Time: %f ms\n", milliseconds);
    printf("TOPS: %.2f\n", (((double)M_GLOBAL * N_GLOBAL * K_GLOBAL * 2) / (milliseconds / 1000.)) / 1e12);

    // 主机 malloc 对应 free，设备 cudaMalloc 对应 cudaFree。共享内存随各自的线程块结束失效。
    // 本例退出前没有显式销毁计时事件。长时间运行的程序可在计时结束后分别调用 cudaEventDestroy。
    free(A_h);
    free(B_h);
    free(C_h);
    checkCudaErrors(cudaFree(reinterpret_cast<void *>(A)));
    checkCudaErrors(cudaFree(reinterpret_cast<void *>(B)));
    checkCudaErrors(cudaFree(reinterpret_cast<void *>(C)));
    checkCudaErrors(cudaFree(reinterpret_cast<void *>(D)));

    return EXIT_SUCCESS;
}

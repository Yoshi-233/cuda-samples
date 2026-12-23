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

////////////////////////////////////////////////////////////////////////////////
//   0 1 2 3 4 5 6 7
// 0 + . . . . . . .
// 1 . . . . . . . .
// 2 . . . . . . . .
// 3 . . . * . . . .
// 4 . . . . . . . .
// 5 . . . . . . . .
// 6 . . . . . . . .
// 7 . . . . . . . .
//
// * - Base point for every thread, + - pixel around which ColorDistance is
// computed
// The idea behind this method:
// - Every thread in a 8x8 block computes just one ColorDistance
// - It is saved in the weights array that is shared across the threads
// - Threads are synced
// - For every pixel inside the block weights are considered to be constants
////////////////////////////////////////////////////////////////////////////////
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

// 先把这个 8×8 的块看作一张权重表，再把它看作 64 个不同的输出像素。
// 普通 NLM 让每个线程独立计算 49 个权重。NLM2 取块内 (3,3) 作为参考点，
// 让 64 个线程各算一项，随后把同一张表平移到各自的输出位置。这样会产生近似误差。
// 同目录 imageDenoising.html 第 2 讲可以固定下标 28，切换输出线程观察取色位置。
__global__ void NLM2(TColor *dst, int imageW, int imageH, float Noise, float lerpC, cudaTextureObject_t texImage)
{
    // Handle to thread block group
    // cta 表示当前整个线程块（Cooperative Thread Array）。它包含两个 warp 共 64 个线程。
    // 下方 cg::sync(cta) 等待的就是本块的参与线程。其他块使用各自的共享数组，不需要互相等待。
    cg::thread_block cta = cg::this_thread_block();

    // Weights cache
    // 每个块分配 64 个 float，共 256 字节，按行存放。一个元素只保存一个权重，不存 RGB。
    __shared__ float fWeights[BLOCKDIM_X * BLOCKDIM_Y];

    // 以 blockIdx = (27,27) 为例，输出区域横纵下标都是 216～223。ix、iy 因线程而异。
    // 线程 (3,3) 负责 (219,219)，线程 (4,3) 负责 (220,219)，线程 (0,0) 负责 (216,216)。
    const int ix = blockDim.x * blockIdx.x + threadIdx.x;
    const int iy = blockDim.y * blockIdx.y + threadIdx.y;
    // Add half of a texel to always address exact texel centers
    const float x  = (float)ix + 0.5f;
    const float y  = (float)iy + 0.5f;
    // 全块共用参考纹理坐标 (219.5,219.5)。半径为 3，所以选块内 (3,3)，不取四个中间像素的平均。
    // cy 的行跨度在原例中也写成了 blockDim.x，当前 x、y 都是 8。若改成长方形块，要重新核对。
    const float cx = blockDim.x * blockIdx.x + NLM_WINDOW_RADIUS + 0.5f;
    const float cy = blockDim.x * blockIdx.y + NLM_WINDOW_RADIUS + 0.5f;

    // 原图 320×408 可被 8 整除，所有块都能写满 64 项。若直接换成非整块尺寸，
    // 边缘线程可能跳过写表和块同步，有效线程却仍要读全部 64 项。仅向上取整网格不能解决这个问题。
    if (ix < imageW && iy < imageH) {
        // Find color distance from current texel to the center of NLM window
        float weight = 0;

        // 第一阶段，每个线程只为一个相对位置算权重。两张 7×7 图块都按偏移 (m,n) 采样。
        // 以线程 (4,3) 为例，第一张的中心是全块参考点 (219,219)，第二张的中心是自己的 (220,219)。
        // 这正是上一讲给右邻打分的 49 对颜色，累加得到约 5.491565。
        for (float n = -NLM_BLOCK_RADIUS; n <= NLM_BLOCK_RADIUS; n++)
            for (float m = -NLM_BLOCK_RADIUS; m <= NLM_BLOCK_RADIUS; m++)
                weight += vecLen(tex2D<float4>(texImage, cx + m, cy + n), tex2D<float4>(texImage, x + m, y + n));

        // Geometric distance from current texel to the center of NLM window
        // 几何距离也相对参考点。线程 (4,3) 的偏移 (4−3,3−3) = (1,0)，距离平方为 1。
        float dist = (threadIdx.x - NLM_WINDOW_RADIUS) * (threadIdx.x - NLM_WINDOW_RADIUS)
                   + (threadIdx.y - NLM_WINDOW_RADIUS) * (threadIdx.y - NLM_WINDOW_RADIUS);

        // Derive final weight from color and geometric distance
        // 默认参数下，右邻得到 exp(−5.491565/1.45² − 1/49) ≈ 0.071911。
        // 参考线程 (3,3) 自己和自己比较，两种距离都是零，权重为 1。
        weight = __expf(-(weight * Noise + dist * INV_NLM_WINDOW_AREA));

        // Write the result to shared memory
        // 线程 (3,3) 写 fWeights[27] = 1，线程 (4,3) 写 fWeights[28] ≈ 0.071911。
        // 写入时每个下标只有一个线程负责。表的下标从 0 开始，线程 (7,7) 写最后的第 63 项。
        fWeights[threadIdx.y * BLOCKDIM_X + threadIdx.x] = weight;
        // Wait until all the weights are ready
        // warp 0 写下标 0～31，warp 1 写下标 32～63。即使写入位置互不重叠，下一步每个线程都要读整张表。
        // 这里先等本块写完，确保两个 warp 的数据彼此可见。之后没有下一轮更新共享表，故无须第二道屏障。
        cg::sync(cta);

        // Normalized counter for the NLM weight threshold
        float fCount = 0;
        // Total sum of pixel weights
        float sumWeights = 0;
        // Result accumulator
        float3 clr = {0, 0, 0};

        // 第二阶段，每个线程的 idx 都从 0 开始。外层 i、内层 j 都从 −3 到 +4，恰好 8×8 项。
        // idx = (i+3)×8 + (j+3)。下标 0 代表 (−3,−3)，27 代表自己，28 代表右邻，63 代表 (+4,+4)。
        // 注意比较一张图块仍用 7×7 对 RGB。这里扩大的是混色的候选窗口，比普通 NLM 多一行一列共 15 项。
        int idx = 0;

        // Cycle through NLM window, surrounding (x, y) texel
        for (float i = -NLM_WINDOW_RADIUS; i <= NLM_WINDOW_RADIUS + 1; i++)
            for (float j = -NLM_WINDOW_RADIUS; j <= NLM_WINDOW_RADIUS + 1; j++) {
                // Load precomputed weight
                // 各线程在相同的 (j,i) 偏移上使用同一个权重。idx++ 先读当前项，再移到下一项。
                float weightIJ = fWeights[idx++];

                // Accumulate (x + j, y + i) texel color with computed weight
                // 关键是取色以自己的 (x,y) 为中心。读 fWeights[28] 时，(j,i) = (1,0)。
                // 线程 (3,3) 取 (220,219) 的 (172,137,59)，线程 (0,0) 取 (217,216) 的 (136,113,136)。
                // 线程 (4,3) 虽然写了第 28 项，轮到自己用这项时也要再向右取 (221,219)。
                // 如果线程 (0,0) 按自己的邻域为右邻打分，权重约 0.021592。这里复用 0.071911，近似就发生在这一步。
                float4 clrIJ = tex2D<float4>(texImage, x + j, y + i);
                clr.x += clrIJ.x * weightIJ;
                clr.y += clrIJ.y * weightIJ;
                clr.z += clrIJ.z * weightIJ;

                // Sum of weights for color normalization to [0..1] range
                sumWeights += weightIJ;

                // Update weight counter, if NLM weight for current window texel
                // exceeds the weight threshold
                // 头文件仍定义 INV_NLM_WINDOW_AREA = 1/49。即使这里遍历 64 项，通过一次也只增加 1/49。
                // 因而 fCount 可以大于 1。块 (27,27) 有 8 个权重大于 0.10，fCount 约为 8/49 = 0.163265。
                fCount += (weightIJ > NLM_WEIGHT_THRESHOLD) ? INV_NLM_WINDOW_AREA : 0;
            }

        // Normalize result color by sum of weights
        // 全块的权重和相同，约 4.646516。各线程累加的颜色不同，归一化结果也会不同。
        // 按 0～255 算，线程 (0,0) 的右邻为红色累加值贡献 136×0.071911 ≈ 9.780，最终红色均值约 183.614。
        sumWeights = 1.0f / sumWeights;
        clr.x *= sumWeights;
        clr.y *= sumWeights;
        clr.z *= sumWeights;

        // Choose LERP quotient basing on how many texels
        // within the NLM window exceeded the weight threshold
        // 当前块所有线程选中相同的混色比例，保留 20% 原色。这个近似在跨越明暗分界时可能很明显。
        // 例如块 (8,28) 的亮点 (71,229) 自己算 64 项时仅一项过门槛，换用暗处 (67,227) 的表则有 26 项。
        // 该点原色为 (255,181,101)，普通 NLM 输出 (253,179,100)，本核函数输出 (124,100,58)。
        float lerpQ = (fCount > NLM_LERP_THRESHOLD) ? lerpC : 1.0f - lerpC;

        // Write final result to global memory
        // 回到块 (27,27)，线程 (0,0) 得到 R ≈ 0.8×183.614 + 0.2×159 = 178.691。
        // 写回 dst[69336] 的 RGB 为 (178,139,106)，参考线程 (3,3) 写回 dst[70299] 的是 (183,142,92)。
        float4 clr00          = tex2D<float4>(texImage, x, y);
        clr.x                 = lerpf(clr.x, clr00.x, lerpQ);
        clr.y                 = lerpf(clr.y, clr00.y, lerpQ);
        clr.z                 = lerpf(clr.z, clr00.z, lerpQ);
        dst[imageW * iy + ix] = make_color(clr.x, clr.y, clr.z, 0);
    }
}

// 从主机 case 3 进入。每个完整块的图块比较从 64×49×49 对 RGB 降到 64×49 对。
// 混色项数却从 64×49 增至 64×64，另有共享内存读写及同步。比较次数之比不能直接当作加速比。
extern "C" void cuda_NLM2(TColor *d_dst, int imageW, int imageH, float Noise, float LerpC, cudaTextureObject_t texImage)
{
    dim3 threads(BLOCKDIM_X, BLOCKDIM_Y);
    dim3 grid(iDivUp(imageW, BLOCKDIM_X), iDivUp(imageH, BLOCKDIM_Y));

    NLM2<<<grid, threads>>>(d_dst, imageW, imageH, Noise, LerpC, texImage);
}

////////////////////////////////////////////////////////////////////////////////
// Stripped NLM2 kernel, only highlighting areas with different LERP directions
////////////////////////////////////////////////////////////////////////////////
// 诊断模式希望显示正常路径如何选择 lerpQ。全块复用同一张表，所以整个 8×8 块呈现同一种颜色。
// 这里保留原版循环，阅读时特别对照下方比较图块的范围与正常 NLM2 的差异。
__global__ void NLM2diag(TColor *dst, int imageW, int imageH, float Noise, float LerpC, cudaTextureObject_t texImage)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();

    // Weights cache
    __shared__ float fWeights[BLOCKDIM_X * BLOCKDIM_Y];

    const int ix = blockDim.x * blockIdx.x + threadIdx.x;
    const int iy = blockDim.y * blockIdx.y + threadIdx.y;
    // Add half of a texel to always address exact texel centers
    const float x  = (float)ix + 0.5f;
    const float y  = (float)iy + 0.5f;
    const float cx = blockDim.x * blockIdx.x + NLM_WINDOW_RADIUS + 0.5f;
    const float cy = blockDim.x * blockIdx.y + NLM_WINDOW_RADIUS + 0.5f;

    if (ix < imageW && iy < imageH) {
        // Find color distance from current texel to the center of NLM window
        float weight = 0;

        // 此处两个上界都多了 1，每个权重会比较 8×8 对 RGB，正常版比较 7×7 对。
        // 默认参数下，块 (8,28) 用这套条件只有 3 项过门槛，而正常版有 26 项，诊断图可能误报。
        // 需要区分这里的 BLOCK_RADIUS 和下面遍历 64 项权重时的 WINDOW_RADIUS。
        for (float n = -NLM_BLOCK_RADIUS; n <= NLM_BLOCK_RADIUS + 1; n++)
            for (float m = -NLM_BLOCK_RADIUS; m <= NLM_BLOCK_RADIUS + 1; m++)
                weight += vecLen(tex2D<float4>(texImage, cx + m, cy + n), tex2D<float4>(texImage, x + m, y + n));

        // Geometric distance from current texel to the center of NLM window
        float dist = (threadIdx.x - NLM_WINDOW_RADIUS) * (threadIdx.x - NLM_WINDOW_RADIUS)
                   + (threadIdx.y - NLM_WINDOW_RADIUS) * (threadIdx.y - NLM_WINDOW_RADIUS);

        // Derive final weight from color and geometric distance
        weight = __expf(-(weight * Noise + dist * INV_NLM_WINDOW_AREA));

        // Write the result to shared memory
        fWeights[threadIdx.y * BLOCKDIM_X + threadIdx.x] = weight;
        // Wait until all the weights are ready
        cg::sync(cta);

        // Normalized counter for the NLM weight threshold
        float fCount = 0;
        int   idx    = 0;

        // Cycle through NLM window, surrounding (x, y) texel
        // 遍历已经写好的 64 项做计数，这里的 +1 与正常 NLM2 一致，不能和上面的图块循环一起去掉。
        for (float n = -NLM_WINDOW_RADIUS; n <= NLM_WINDOW_RADIUS + 1; n++)
            for (float m = -NLM_WINDOW_RADIUS; m <= NLM_WINDOW_RADIUS + 1; m++) {
                // Load precomputed weight
                float weightIJ = fWeights[idx++];

                // Update weight counter, if NLM weight for current window texel
                // exceeds the weight threshold
                fCount += (weightIJ > NLM_WEIGHT_THRESHOLD) ? INV_NLM_WINDOW_AREA : 0;
            }

        // Choose LERP quotient basing on how many texels
        // within the NLM window exceeded the weight threshold
        // 1 写红，0 写蓝。上面提到的块实际显示蓝色，正常版却会走保留 20% 原色的分支。
        float lerpQ = (fCount > NLM_LERP_THRESHOLD) ? 1.0f : 0.0f;

        // Write final result to global memory
        dst[imageW * iy + ix] = make_color(lerpQ, 0, (1.0f - lerpQ), 0);
    };
}

extern "C" void
cuda_NLM2diag(TColor *d_dst, int imageW, int imageH, float Noise, float LerpC, cudaTextureObject_t texImage)
{
    dim3 threads(BLOCKDIM_X, BLOCKDIM_Y);
    dim3 grid(iDivUp(imageW, BLOCKDIM_X), iDivUp(imageH, BLOCKDIM_Y));

    NLM2diag<<<grid, threads>>>(d_dst, imageW, imageH, Noise, LerpC, texImage);
}

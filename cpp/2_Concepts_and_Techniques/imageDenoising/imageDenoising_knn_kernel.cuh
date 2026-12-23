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
// KNN kernel
////////////////////////////////////////////////////////////////////////////////
// KNN 这一版在固定的 7×7 窗口内连续加权，不做排序，也没有选前 K 名的操作。
// 当前线程独立写一个输出像素。读同目录 imageDenoising.html 第 1 讲可对照右邻和上邻的实际 RGB。
__global__ void KNN(TColor *dst, int imageW, int imageH, float Noise, float lerpC, cudaTextureObject_t texImage)
{
    const int ix = blockDim.x * blockIdx.x + threadIdx.x;
    const int iy = blockDim.y * blockIdx.y + threadIdx.y;
    // Add half of a texel to always address exact texel centers
    const float x = (float)ix + 0.5f;
    const float y = (float)iy + 0.5f;

    // 线程 (3,3) 在块 (27,27) 中负责 (219,219)，从纹理中心 (219.5,219.5) 读取原色。
    // 先保留 clr00，既用于与候选比较，又会在结尾混回输出。clr、sumWeights 和 fCount 都是线程私有的。
    if (ix < imageW && iy < imageH) {
        // Normalized counter for the weight threshold
        float fCount = 0;
        // Total sum of pixel weights
        float sumWeights = 0;
        // Result accumulator
        float3 clr = {0, 0, 0};
        // Center of the KNN window
        float4 clr00 = tex2D<float4>(texImage, x, y);

        // Cycle through KNN window, surrounding (x, y) texel
        // i 沿 y，j 沿 x。两个端点都算进去，每轴 7 个候选，共 49 个，包含自己。
        // 这张图内存中 y 随显示方向向上递增，(j,i) = (1,0) 取右邻，(0,1) 取上邻。
        for (float i = -KNN_WINDOW_RADIUS; i <= KNN_WINDOW_RADIUS; i++)
            for (float j = -KNN_WINDOW_RADIUS; j <= KNN_WINDOW_RADIUS; j++) {
                float4 clrIJ      = tex2D<float4>(texImage, x + j, y + i);
                // 原色 (167,133,53)，右邻 (172,137,59)，上邻 (167,136,123)。
                // 右邻颜色距离 77/255² ≈ 0.001184，上邻为 4909/255² ≈ 0.075494。
                float  distanceIJ = vecLen(clr00, clrIJ);

                // Derive final weight from color distance
                // 主机传入 Noise = 1/(0.32²)。这两个邻居离中心都只有一格，所以空间项都是 1/49。
                // 代入后，右邻权重约 0.968533，上邻约 0.468765。自己与自己比较时两种距离都为零，权重为 1。
                float weightIJ = __expf(-(distanceIJ * Noise + (i * i + j * j) * INV_KNN_WINDOW_AREA));

                // Accumulate (x + j, y + i) texel color with computed weight
                // 每个候选按同一个权重分别贡献 R、G、B。权重越大，颜色在最后均值中占比越高。
                // 例如右邻最终占 0.968533/16.947773 ≈ 5.71%，不能把原始权重直接当作混色百分比。
                clr.x += clrIJ.x * weightIJ;
                clr.y += clrIJ.y * weightIJ;
                clr.z += clrIJ.z * weightIJ;

                // Sum of weights for color normalization to [0..1] range
                sumWeights += weightIJ;

                // Update weight counter, if KNN weight for current window texel
                // exceeds the weight threshold
                // 即使未通过 0.02，前面的颜色和权重也已经累加。这里单独记录较相似的候选占比。
                fCount += (weightIJ > KNN_WEIGHT_THRESHOLD) ? INV_KNN_WINDOW_AREA : 0;
            }

        // Normalize result color by sum of weights
        // 把 sumWeights 原地改成倒数，用三次乘法得到加权均值。本例换回字节范围约 (178.518,137.640,92.156)。
        sumWeights = 1.0f / sumWeights;
        clr.x *= sumWeights;
        clr.y *= sumWeights;
        clr.z *= sumWeights;

        // Choose LERP quotient basing on how many texels
        // within the KNN window exceeded the weight threshold
        // (219,219) 有 46 项超过 0.02，46/49 > 0.79，于是取 lerpC = 0.2。
        // 若只有 38 项通过，则 38/49 < 0.79，混回 80% 原色，以保留更多原图细节。
        float lerpQ = (fCount > KNN_LERP_THRESHOLD) ? lerpC : 1.0f - lerpC;

        // Write final result to global memory
        // 均值占 80%，原色占 20%。例如 R ≈ 0.8×178.518 + 0.2×167 = 176.214，写回 RGB (176,136,84)。
        clr.x                 = lerpf(clr.x, clr00.x, lerpQ);
        clr.y                 = lerpf(clr.y, clr00.y, lerpQ);
        clr.z                 = lerpf(clr.z, clr00.z, lerpQ);
        dst[imageW * iy + ix] = make_color(clr.x, clr.y, clr.z, 0);
    };
}

// runImageFilters 的 case 1 在普通模式下调用这里。图 320×408，块 8×8，网格 40×51。
extern "C" void cuda_KNN(TColor *d_dst, int imageW, int imageH, float Noise, float lerpC, cudaTextureObject_t texImage)
{
    dim3 threads(BLOCKDIM_X, BLOCKDIM_Y);
    dim3 grid(iDivUp(imageW, BLOCKDIM_X), iDivUp(imageH, BLOCKDIM_Y));

    KNN<<<grid, threads>>>(d_dst, imageW, imageH, Noise, lerpC, texImage);
}

////////////////////////////////////////////////////////////////////////////////
// Stripped KNN kernel, only highlighting areas with different LERP directions
////////////////////////////////////////////////////////////////////////////////
// 窗口按 * 后走诊断核函数，重复候选打分和计数，省去颜色求和。
// 用红色标记普通路径会选 lerpC 的像素，用蓝色标记会选 1−lerpC 的像素。
__global__ void KNNdiag(TColor *dst, int imageW, int imageH, float Noise, float lerpC, cudaTextureObject_t texImage)
{
    const int ix = blockDim.x * blockIdx.x + threadIdx.x;
    const int iy = blockDim.y * blockIdx.y + threadIdx.y;
    // Add half of a texel to always address exact texel centers
    const float x = (float)ix + 0.5f;
    const float y = (float)iy + 0.5f;

    if (ix < imageW && iy < imageH) {
        // Normalized counter for the weight threshold
        float fCount = 0;
        // Center of the KNN window
        float4 clr00 = tex2D<float4>(texImage, x, y);

        // Cycle through KNN window, surrounding (x, y) texel
        for (float i = -KNN_WINDOW_RADIUS; i <= KNN_WINDOW_RADIUS; i++)
            for (float j = -KNN_WINDOW_RADIUS; j <= KNN_WINDOW_RADIUS; j++) {
                float4 clrIJ      = tex2D<float4>(texImage, x + j, y + i);
                float  distanceIJ = vecLen(clr00, clrIJ);

                // Derive final weight from color and geometric distance
                float weightIJ = __expf(-(distanceIJ * Noise + (i * i + j * j) * INV_KNN_WINDOW_AREA));

                // Update weight counter, if KNN weight for current window texel
                // exceeds the weight threshold
                fCount += (weightIJ > KNN_WEIGHT_THRESHOLD) ? INV_KNN_WINDOW_AREA : 0.0f;
            }

        // Choose LERP quotient basing on how many texels
        // within the KNN window exceeded the weight threshold
        // 这里的 1 和 0 直接编码为红、蓝两个通道的开关。正常混色才使用传进来的 lerpC。
        float lerpQ = (fCount > KNN_LERP_THRESHOLD) ? 1.0f : 0;

        // Write final result to global memory
        dst[imageW * iy + ix] = make_color(lerpQ, 0, (1.0f - lerpQ), 0);
    };
}

extern "C" void
cuda_KNNdiag(TColor *d_dst, int imageW, int imageH, float Noise, float lerpC, cudaTextureObject_t texImage)
{
    dim3 threads(BLOCKDIM_X, BLOCKDIM_Y);
    dim3 grid(iDivUp(imageW, BLOCKDIM_X), iDivUp(imageH, BLOCKDIM_Y));

    KNNdiag<<<grid, threads>>>(d_dst, imageW, imageH, Noise, lerpC, texImage);
}

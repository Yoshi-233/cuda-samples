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
// NLM kernel
////////////////////////////////////////////////////////////////////////////////
// NLM（非局部均值）把像素附近的一小片纹理也纳入相似度比较。以输出像素 (219,219) 为例，
// 只比中心颜色，右邻比上邻更相似。改成比较图块，上邻的权重反而更大。
// 可在同目录 imageDenoising.html 中点选右邻与上邻，再点图块中的某一对位置核对数值。
__global__ void NLM(TColor *dst, int imageW, int imageH, float Noise, float lerpC, cudaTextureObject_t texImage)
{
    // 沿用 KNN 的一线程一像素布局。块 (27,27) 的线程 (3,3) 得到 ix = iy = 219，采样中心为 (219.5,219.5)。
    const int ix = blockDim.x * blockIdx.x + threadIdx.x;
    const int iy = blockDim.y * blockIdx.y + threadIdx.y;
    // Add half of a texel to always address exact texel centers
    const float x = (float)ix + 0.5f;
    const float y = (float)iy + 0.5f;

    if (ix < imageW && iy < imageH) {
        // Normalized counter for the NLM weight threshold
        // 三个量分开看。fCount 为足够相似的候选占比，sumWeights 为所有权重之和，clr 累加加权后的颜色。
        float fCount = 0;
        // Total sum of pixel weights
        float sumWeights = 0;
        // Result accumulator
        float3 clr = {0, 0, 0};

        // Cycle through NLM window, surrounding (x, y) texel
        // 外层 (j,i) 选择候选中心，范围各为 −3 到 +3，共 49 个候选，含中心本身。
        // 假设 (j,i) = (1,0)，候选为右邻 (220,219)。每换一个候选都要把下面的 weightIJ 清零。
        for (float i = -NLM_WINDOW_RADIUS; i <= NLM_WINDOW_RADIUS; i++)
            for (float j = -NLM_WINDOW_RADIUS; j <= NLM_WINDOW_RADIUS; j++) {
                // Find color distance from (x, y) to (x + j, y + i)
                float weightIJ = 0;

                // 内层 (m,n) 在两张 7×7 图块上同步移动，相同偏移处的颜色两两比较。每个候选累加 49 次。
                // 当 (m,n) = (0,0)，右邻和原像素只相差 (5,4,6)，差值平方和为 77。
                // 当 (m,n) = (−2,1)，两次读取落在 (218,220) 和 (217,220)，分别是 (252,186,177)
                // 与 (112,124,98)。这一对就贡献 (140²+62²+79²)/255² = 29685/255²。
                // 两层半径之和为 6，所有采样点最多落在 13×13 个位置中，多次读取会重叠。
                for (float n = -NLM_BLOCK_RADIUS; n <= NLM_BLOCK_RADIUS; n++)
                    for (float m = -NLM_BLOCK_RADIUS; m <= NLM_BLOCK_RADIUS; m++)
                        weightIJ += vecLen(tex2D<float4>(texImage, x + j + m, y + i + n),
                                           tex2D<float4>(texImage, x + m, y + n));

                // Derive final weight from color and geometric distance
                // 到这里，weightIJ 仍是图块差值平方和。右邻约 357089/255² = 5.491565，上邻只有 2.847075。
                // 两者空间项都是 1/49，Noise = 1/(1.45²)。经过指数映射后，右邻权重约 0.071911，上邻约 0.252954。
                // 与 KNN 对照，比较对象改变，两个候选的排序也反过来了。
                weightIJ = __expf(-(weightIJ * Noise + (i * i + j * j) * INV_NLM_WINDOW_AREA));

                // Accumulate (x + j, y + i) texel color with computed weight
                // 49 对 RGB 用于算出一个权重。这个权重只乘候选的中心颜色 clrIJ。
                // 即使 0.071911 小于 0.10，右邻仍占最终加权均值约 0.071911/4.129010 = 1.74%。
                float4 clrIJ = tex2D<float4>(texImage, x + j, y + i);
                clr.x += clrIJ.x * weightIJ;
                clr.y += clrIJ.y * weightIJ;
                clr.z += clrIJ.z * weightIJ;

                // Sum of weights for color normalization to [0..1] range
                sumWeights += weightIJ;

                // Update weight counter, if NLM weight for current window texel
                // exceeds the weight threshold
                // 权重门槛只控制此处是否多记 1/49。一次输出比较 49×49 对 RGB，最终只累加 49 份候选颜色。
                fCount += (weightIJ > NLM_WEIGHT_THRESHOLD) ? INV_NLM_WINDOW_AREA : 0;
            }

        // Normalize result color by sum of weights
        // (219,219) 的权重和约 4.129010。取倒数后，各通道乘它得到均值，按 0～255 约为 (186.395,142.951,101.676)。
        sumWeights = 1.0f / sumWeights;
        clr.x *= sumWeights;
        clr.y *= sumWeights;
        clr.z *= sumWeights;

        // Choose LERP quotient basing on how many texels
        // within the NLM window exceeded the weight threshold
        // 本例 7 项权重大于 0.10，7/49 > 0.10，混回 20% 原色。
        // 另一个样点 (195,347) 只有中心通过，1/49 < 0.10，保留 80% 原色。两种情况都可在交互图中复现。
        float lerpQ = (fCount > NLM_LERP_THRESHOLD) ? lerpC : 1.0f - lerpC;

        // Write final result to global memory
        // clr00 是未经降噪的原色。R 约为 0.8×186.395 + 0.2×167 = 182.516。
        // 最终 make_color 截去小数，线程将 RGB (182,140,91) 写到 dst[219×320+219]。
        float4 clr00          = tex2D<float4>(texImage, x, y);
        clr.x                 = lerpf(clr.x, clr00.x, lerpQ);
        clr.y                 = lerpf(clr.y, clr00.y, lerpQ);
        clr.z                 = lerpf(clr.z, clr00.z, lerpQ);
        dst[imageW * iy + ix] = make_color(clr.x, clr.y, clr.z, 0);
    }
}

// 主机 runImageFilters 在 case 2 且关闭诊断时调用本函数。线程数与 KNN 相同，
// 但一个完整块要比较 64×49×49 = 153664 对 RGB。接着读 NLM2 看如何跨线程复用权重。
extern "C" void cuda_NLM(TColor *d_dst, int imageW, int imageH, float Noise, float lerpC, cudaTextureObject_t texImage)
{
    dim3 threads(BLOCKDIM_X, BLOCKDIM_Y);
    dim3 grid(iDivUp(imageW, BLOCKDIM_X), iDivUp(imageH, BLOCKDIM_Y));

    NLM<<<grid, threads>>>(d_dst, imageW, imageH, Noise, lerpC, texImage);
}

////////////////////////////////////////////////////////////////////////////////
// Stripped NLM kernel, only highlighting areas with different LERP directions
////////////////////////////////////////////////////////////////////////////////
// NLMdiag 沿用普通 NLM 的候选范围和图块范围。省掉颜色加权、归一化及混色，
// 只重做影响分支的计算，用于在窗口中查看哪些像素选中哪种混色比例。
__global__ void
NLMdiag(TColor *dst, unsigned int imageW, unsigned int imageH, float Noise, float lerpC, cudaTextureObject_t texImage)
{
    const int ix = blockDim.x * blockIdx.x + threadIdx.x;
    const int iy = blockDim.y * blockIdx.y + threadIdx.y;
    // Add half of a texel to always address exact texel centers
    const float x = (float)ix + 0.5f;
    const float y = (float)iy + 0.5f;

    if (ix < imageW && iy < imageH) {
        // Normalized counter for the weight threshold
        float fCount = 0;

        // Cycle through NLM window, surrounding (x, y) texel
        for (float i = -NLM_WINDOW_RADIUS; i <= NLM_WINDOW_RADIUS; i++)
            for (float j = -NLM_WINDOW_RADIUS; j <= NLM_WINDOW_RADIUS; j++) {
                // Find color distance between (x, y) and (x + j, y + i)
                float weightIJ = 0;

                for (float n = -NLM_BLOCK_RADIUS; n <= NLM_BLOCK_RADIUS; n++)
                    for (float m = -NLM_BLOCK_RADIUS; m <= NLM_BLOCK_RADIUS; m++)
                        weightIJ += vecLen(tex2D<float4>(texImage, x + j + m, y + i + n),
                                           tex2D<float4>(texImage, x + m, y + n));

                // Derive final weight from color and geometric distance
                weightIJ = __expf(-(weightIJ * Noise + (i * i + j * j) * INV_NLM_WINDOW_AREA));

                // Increase the weight threshold counter
                fCount += (weightIJ > NLM_WEIGHT_THRESHOLD) ? INV_NLM_WINDOW_AREA : 0;
            }

        // Choose LERP quotient basing on how many texels
        // within the NLM window exceeded the LERP threshold
        // (219,219) 的 7 项通过，写红色。(195,347) 只有 1 项通过，写蓝色。这里的 1 和 0 是颜色开关。
        float lerpQ = (fCount > NLM_LERP_THRESHOLD) ? 1.0f : 0;

        // Write final result to global memory
        dst[imageW * iy + ix] = make_color(lerpQ, 0, (1.0f - lerpQ), 0);
    };
}

extern "C" void
cuda_NLMdiag(TColor *d_dst, int imageW, int imageH, float Noise, float lerpC, cudaTextureObject_t texImage)
{
    dim3 threads(BLOCKDIM_X, BLOCKDIM_Y);
    dim3 grid(iDivUp(imageW, BLOCKDIM_X), iDivUp(imageH, BLOCKDIM_Y));

    NLMdiag<<<grid, threads>>>(d_dst, imageW, imageH, Noise, lerpC, texImage);
}

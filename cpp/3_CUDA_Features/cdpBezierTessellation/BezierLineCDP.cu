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

#include <cuda_runtime_api.h>
#include <helper_cuda.h>
#include <stdio.h>
#include <string.h>

// 【阅读顺序】main 生成 256 段曲线 → 每个父线程估计一段需要多少个点 → 子线程各算一个点。
// 同目录 HTML 可以拖动控制点，默认跟踪本机输入中的曲线 82 和子线程 4。下标均从 0 开始。
__forceinline__ __device__ float2 operator+(float2 a, float2 b)
{
    float2 c;
    c.x = a.x + b.x;
    c.y = a.y + b.y;
    return c;
}

__forceinline__ __device__ float2 operator-(float2 a, float2 b)
{
    float2 c;
    c.x = a.x - b.x;
    c.y = a.y - b.y;
    return c;
}

// 这里只需支持标量 × 二维向量，例如权重 0.5 同时乘控制点的 x、y 坐标。
__forceinline__ __device__ float2 operator*(float a, float2 b)
{
    float2 c;
    c.x = a * b.x;
    c.y = a * b.y;
    return c;
}

__forceinline__ __device__ float length(float2 a) { return sqrtf(a.x * a.x + a.y * a.y); }

// 每段最多取 32 个顶点。两端都要算在内，32 个点按顺序连接成 31 条线段。
#define MAX_TESSELLATION 32
struct BezierLine
{
    // CP[0]、CP[2] 是曲线两端，CP[1] 控制弯曲的形状，曲线一般不会经过 CP[1]。
    float2  CP[3];
    // 每段单独保存输出首地址和顶点数。相邻两段虽然共用接头坐标，仍会各自保存一个端点。
    float2 *vertexPos;
    int     nVertices;
};

// 【子网格】同一网格收到同一个曲线号 lidx。这里的 idx 才是这条曲线里的顶点下标。
__global__ void computeBezierLinePositions(int lidx, BezierLine *bLines, int nTessPoints)
{
    int idx = threadIdx.x + blockDim.x * blockIdx.x;

    // 曲线 82 取 9 个点，只有线程 0～8 进入。线程 9～31 不写数组，因此只需申请 9 个点的空间。
    if (idx < nTessPoints) {
        // 除以点数减一才能同时取到 u = 0 和 1。线程 4 得 4 / 8 = 0.5，等分 u 一般不等分弧长。
        float u   = (float)idx / (float)(nTessPoints - 1);
        float omu = 1.0f - u;

        float B3u[3];

        // 三项权重相加为 1。线程 4 的权重依次是 0.25、0.5、0.25，位置恰在端点中点与 CP[1] 的中间。
        B3u[0] = omu * omu;
        B3u[1] = 2.0f * u * omu;
        B3u[2] = u * u;

        float2 position = {0, 0};

        // 每个线程自己累加三次，读取相同的控制点。各自的 u 和 position 属于线程私有变量。
        for (int i = 0; i < 3; i++) {
            position = position + B3u[i] * bLines[lidx].CP[i];
        }

        // T400 上这次得到 bLines[82].vertexPos[4] ≈ (0.4240842, 0.7115822)。其他线程写其他顶点。
        bLines[lidx].vertexPos[idx] = position;
    }
}

// 【父网格】每个有效的父线程计算一整段曲线的细分程度，并独立发起一次子网格启动。
__global__ void computeBezierLinesCDP(BezierLine *bLines, int nLines)
{
    // 块 1 的线程 18 对应 1 × 64 + 18 = 82。下面只看 bLines[82]。
    int lidx = threadIdx.x + blockDim.x * blockIdx.x;

    if (lidx < nLines) {
        // 令 M 是端点连线的中点。取控制点 CP[1] 到 M 的距离除以端点间距，本段约 0.48330 / 0.81347。
        // 这个经验指标也会受控制点沿直线移动的影响。端点重合时分母为零，实际处理外部输入时需另做判断。
        float curvature = length(bLines[lidx].CP[1] - 0.5f * (bLines[lidx].CP[0] + bLines[lidx].CP[2]))
                        / length(bLines[lidx].CP[2] - bLines[lidx].CP[0]);
        // 0.59411 × 16 ≈ 9.506，转换到 int 先截为 9，再限制在 4～32。下限保证计算 u 时分母非零。
        int nTessPoints = min(max((int)(curvature * 16.0f), 4), MAX_TESSELLATION);

        // 首次进入时主机已把指针置空。本例只算一次，非空分支没有按新的细分程度重新分配。
        if (bLines[lidx].vertexPos == NULL) {
            bLines[lidx].nVertices = nTessPoints;
            // 这是 GPU 线程在设备堆上申请内存，本段 9 × sizeof(float2) = 72 字节。地址写回设备端结构体。
            cudaMalloc((void **)&bLines[lidx].vertexPos, nTessPoints * sizeof(float2));
        }

        // ceil(9 / 32.0f) = 1。在目前的上下限内，每条曲线都只启动 1 块、32 个线程。
        computeBezierLinePositions<<<ceilf((float)bLines[lidx].nVertices / 32.0f), 32>>>(
            lidx, bLines, bLines[lidx].nVertices);
    }
}

// 【回收】设备上的每一个释放线程对应一条曲线，与上面的设备端 cudaMalloc 配对。
__global__ void freeVertexMem(BezierLine *bLines, int nLines)
{
    int lidx = threadIdx.x + blockDim.x * blockIdx.x;

    if (lidx < nLines)
        cudaFree(bLines[lidx].vertexPos);
}

unsigned int checkCapableSM35Device(int argc, char **argv)
{
    // Get device properties
    cudaDeviceProp properties;
    int            device_count = 0, device = -1;

    if (checkCmdLineFlag(argc, (const char **)argv, "device")) {
        device = getCmdLineArgumentInt(argc, (const char **)argv, "device");

        cudaDeviceProp properties;
        checkCudaErrors(cudaGetDeviceProperties(&properties, device));

        if (properties.major > 3 || (properties.major == 3 && properties.minor >= 5)) {
            printf("Running on GPU  %d (%s)\n", device, properties.name);
        }
        else {
            printf("cdpBezierTessellation requires GPU devices with compute SM 3.5 or "
                   "higher.");
            printf("Current GPU device has compute SM %d.%d. Exiting...\n", properties.major, properties.minor);
            return EXIT_FAILURE;
        }
    }
    else {
        checkCudaErrors(cudaGetDeviceCount(&device_count));

        for (int i = 0; i < device_count; ++i) {
            checkCudaErrors(cudaGetDeviceProperties(&properties, i));

            if (properties.major > 3 || (properties.major == 3 && properties.minor >= 5)) {
                device = i;
                printf("Running on GPU %d (%s)\n", i, properties.name);
                break;
            }

            printf("GPU %d %s does not support CUDA Dynamic Parallelism\n", i, properties.name);
        }
    }
    if (device == -1) {
        fprintf(stderr,
                "cdpBezierTessellation requires GPU devices with compute SM 3.5 or "
                "higher.  Exiting...\n");
        return EXIT_WAIVED;
    }

    return EXIT_SUCCESS;
}

// 主机准备的 256 个结构体先只有控制点和空指针。顶点数组稍后才按各曲线的实际需求申请。
#define N_LINES   256
#define BLOCK_DIM 64
int main(int argc, char **argv)
{
    BezierLine *bLines_h = new BezierLine[N_LINES];

    float2 last = {0, 0};

    for (int i = 0; i < N_LINES; i++) {
        // 复用上段末端，保证位置连续。两段各自的中间控制点独立产生，所以接头处的切线方向可能不同。
        bLines_h[i].CP[0] = last;

        for (int j = 1; j < 3; j++) {
            bLines_h[i].CP[j].x = (float)rand() / (float)RAND_MAX;
            bLines_h[i].CP[j].y = (float)rand() / (float)RAND_MAX;
        }

        last                  = bLines_h[i].CP[2];
        bLines_h[i].vertexPos = NULL;
        bLines_h[i].nVertices = 0;
    }

    unsigned int sm35Ret = checkCapableSM35Device(argc, argv);
    if (sm35Ret != EXIT_SUCCESS) {
        exit(sm35Ret);
    }

    BezierLine *bLines_d;
    // 主机调用 cudaMalloc 申请的是结构体数组，这时还没有申请任何曲线的顶点数组。
    checkCudaErrors(cudaMalloc((void **)&bLines_d, N_LINES * sizeof(BezierLine)));
    checkCudaErrors(cudaMemcpy(bLines_d, bLines_h, N_LINES * sizeof(BezierLine), cudaMemcpyHostToDevice));
    printf("Computing Bezier Lines (CUDA Dynamic Parallelism Version) ... ");
    // 根网格启动 4 块 × 64 线程，共发起 256 个子网格。本次跟踪版汇总得到 3941 个顶点。
    computeBezierLinesCDP<<<(unsigned int)ceil((float)N_LINES / (float)BLOCK_DIM), BLOCK_DIM>>>(bLines_d, N_LINES);
    // 这条主机打印紧跟异步启动，不能用它判断 GPU 已完成。本例在绘图位置仅留下注释。
    printf("Done!\n");

    // Do something to draw the lines here

    // 此次清理与计算在同一流中，只有上一个父网格连同全部子网格完成，才轮到 freeVertexMem 执行。
    freeVertexMem<<<(unsigned int)ceil((float)N_LINES / (float)BLOCK_DIM), BLOCK_DIM>>>(bLines_d, N_LINES);
    // 每条曲线的顶点由上一个核函数释放。结构体数组由主机按各自的分配方式释放。
    checkCudaErrors(cudaFree(bLines_d));
    delete[] bLines_h;

    exit(EXIT_SUCCESS);
}

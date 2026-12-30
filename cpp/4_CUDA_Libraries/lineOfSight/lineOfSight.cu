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

// This sample is an implementation of a simple line-of-sight algorithm:
// Given a height map and a ray originating at some observation point,
// it computes all the points along the ray that are visible from the
// observation point.
// It is based on the description made in "Guy E. Blelloch.  Vector models
// for data-parallel computing. MIT Press, 1990" and uses open source CUDA
// Thrust Library

// 【阅读路线】先把山地沿观察方向切成一条起伏的剖面。每个采样点有自己的仰角，
// 视线能否到达它，取决于前方有没有点挡得更高。困惑时先看同目录 lineOfSight.html 的 8 点侧视图。
// ① 看 runTest 怎样定义观察点和采样方向。② 看 lineOfSight_gold 怎样从近到远维护最高仰角。
// ③ 回到 runTest 的计时循环，顺着 angles → scannedAngles → visibilities 读三个阶段。
// 下标均从 0 开始。文中的 271、272 是默认地形上的样本下标，8 点小图只用于手算。
#ifdef _WIN32
#define NOMINMAX
#endif

// includes, system
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// includes, project
#include <helper_cuda.h>
#include <helper_functions.h>
#include <helper_math.h>

// includes, library
// Thrust 负责主机/设备向量、扫描和拷贝。两个核函数自己写，跨线程的前缀最大值交给库。
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/scan.h>

////////////////////////////////////////////////////////////////////////////////
// declaration, types

// Boolean
// 结果每项用一个 unsigned char 存 0 或 1。9999 个采样点就有 9999 字节的标记。
typedef unsigned char Bool;
enum { False = 0, True = 1 };

// 2D height field
// width 是一行的元素数。height 是指向一整张主机高度图的指针，每个 float 存一个地形高度 z。
struct HeightField
{
    int    width;
    float *height;
};

// Ray
// origin=(x,y,z) 是眼睛在三维空间里的位置。dir=(dx,dy) 只指定在地图平面上朝哪里取样。
// length 存走几步，oneOverLength 是步数倒数。计算仰角用的实际水平距离还要另外算。
struct Ray
{
    float3 origin;
    float2 dir;
    int    length;
    float  oneOverLength;
};

////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////
// declaration, forward
int                        runTest(int argc, char **argv);
__global__ void            computeAngles_kernel(const Ray, float *, cudaTextureObject_t);
__global__ void            computeVisibilities_kernel(const float *, const float *, int, Bool *);
void                       lineOfSight_gold(const HeightField, const Ray, Bool *);
__device__ __host__ float2 getLocation(const Ray, int);
__device__ __host__ float  getAngle(const Ray, float2, float);

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    // runTest 返回 CPU 与 GPU 全部可见性标记是否一致。原样例只打印平均耗时和检查结果。
    int res = runTest(argc, argv);

    if (res != 1) {
        printf("Test failed!\n");
        exit(EXIT_FAILURE);
    }

    printf("Test passed\n");
    exit(EXIT_SUCCESS);
}

////////////////////////////////////////////////////////////////////////////////
//! Run a line-of-sight test for CUDA
////////////////////////////////////////////////////////////////////////////////
int runTest(int argc, char **argv)
{
    ////////////////////////////////////////////////////////////////////////////
    // Device initialization

    printf("[%s] - Starting...\n", argv[0]);

    // use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    findCudaDevice(argc, (const char **)argv);

    ////////////////////////////////////////////////////////////////////////////
    // Timer

    // Create
    StopWatchInterface *timer;
    sdkCreateTimer(&timer);

    // Number of iterations to get accurate timing
    // 重复处理同一条射线 100 次，用总时间除以次数。一次迭代内有两个自写内核和一次库扫描。
    uint numIterations = 100;

    ////////////////////////////////////////////////////////////////////////////
    // Height field

    HeightField heightField;

    // Allocate in host memory
    // 【1.1】10000 列 × 100 行，共 100 万个高度，主机数组占 4000000 字节。
    // 高度图上能取 100 万个位置，本次只研究从左上角到右下角这一个方向。
    int2 dim          = make_int2(10000, 100);
    heightField.width = dim.x;
    thrust::host_vector<float> height(dim.x * dim.y);
    // HeightField 只是借用 host_vector 持有的存储。直到用完 CPU 参考结果都不能让该指针悬空。
    heightField.height = (float *)&height[0];

    //
    // Fill in with an arbitrary sine surface
    // 正弦函数生成高低起伏的测试地形，后面可换成实际测得的高程值。掌握存取位置即可。
    for (int x = 0; x < dim.x; ++x)
        for (int y = 0; y < dim.y; ++y) {
            float amp    = 0.1f * (x + y);
            float period = 2.0f + amp;
            // 行主序下标 y × 10000 + x。例如第 2 行第 273 列在 height[20273]，第一个元素是 [0]。
            *(heightField.height + dim.x * y + x) =
                amp * (sinf(sqrtf((float)(x * x + y * y)) * 2.0f * 3.1416f / period) + 1.0f);
        }

    // Allocate CUDA array in device memory
    // 【1.2】一个纹素只有一个 32 位 float 通道。cudaMallocArray 这里的宽高按元素数传 10000、100。
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
    cudaArray            *heightFieldArray;
    checkCudaErrors(cudaMallocArray(&heightFieldArray, &channelDesc, dim.x, dim.y));

    // Initialize device memory
    // 两个 0 是目标起始偏移。源行跨度和每行拷贝量都按字节传入，即 10000×4=40000，连续拷 100 行。
    checkCudaErrors(cudaMemcpy2DToArray(heightFieldArray,
                                        0,
                                        0,
                                        heightField.height,
                                        dim.x * sizeof(float),
                                        dim.x * sizeof(float),
                                        dim.y,
                                        cudaMemcpyHostToDevice));

    cudaTextureObject_t heightFieldTex;
    cudaResourceDesc    texRes;
    memset(&texRes, 0, sizeof(cudaResourceDesc));

    // 资源描述符回答「从哪里读」，指向刚复制好的 CUDA 数组。纹理描述符回答「按何种规则采样」。
    texRes.resType         = cudaResourceTypeArray;
    texRes.res.array.array = heightFieldArray;

    cudaTextureDesc texDescr;
    memset(&texDescr, 0, sizeof(cudaTextureDesc));
    // 不做 [0,1] 归一化。Point 模式用 floor(x)、floor(y) 选一个纹素，Clamp 把超出范围的坐标限制在边缘。
    // 例如 (273, 2.702970) 读第 2 行第 273 列的 float 高度。它没有把第 2、3 行做线性混合。
    texDescr.normalizedCoords = false;
    texDescr.filterMode       = cudaFilterModePoint;
    texDescr.addressMode[0]   = cudaAddressModeClamp;
    texDescr.addressMode[1]   = cudaAddressModeClamp;
    texDescr.readMode         = cudaReadModeElementType;

    // 生成纹理对象句柄，传给 computeAngles_kernel 读取。整个计时循环都复用这个对象和它引用的数组。
    checkCudaErrors(cudaCreateTextureObject(&heightFieldTex, &texRes, &texDescr, NULL));

    //////////////////////////////////////////////////////////////////////////////
    // Ray (starts at origin and traverses the height field diagonally)

    // 【1.3】地图起点 (0,0)，眼睛高度 2。向对角 (9999,99) 走，平面位移向量的两个分量相差 101 倍。
    // 把这段位移分成 max(9999,99)=9999 步。按实数算，每步 x 增加 1，y 增加 1/101。
    // 起点是观察者，不作为待判断的点。样本 i 对应第 i+1 步，最后一个 i=9998 对应第 9999 步。
    Ray ray;
    ray.origin        = make_float3(0, 0, 2.0f);
    int2 dir          = make_int2(dim.x - 1, dim.y - 1);
    ray.dir           = make_float2((float)dir.x, (float)dir.y);
    ray.length        = max(abs(dir.x), abs(dir.y));
    ray.oneOverLength = 1.0f / ray.length;

    //////////////////////////////////////////////////////////////////////////////
    // View angles

    // Allocate view angles for each point along the ray
    // 【2】三个等长的设备数组。angles[i] 是当前点仰角，scannedAngles[i] 是下标 0 到 i 的最大仰角。
    // 每个角度数组 9999 × 4 = 39996 字节，元素单位是弧度。判断阶段还需要原角度，因此另开数组存前缀。
    thrust::device_vector<float> d_angles(ray.length);

    // Allocate result of max-scan operation on the array of view angles
    thrust::device_vector<float> d_scannedAngles(ray.length);

    //////////////////////////////////////////////////////////////////////////////
    // Visibility results

    // Allocate visibility results for each point along the ray
    // GPU 在 d_visibilities 写标记，拷回 h_visibilities。CPU 直接写 h_visibilitiesRef。三者下标一一对应。
    thrust::device_vector<Bool> d_visibilities(ray.length);
    thrust::host_vector<Bool>   h_visibilities(ray.length);
    thrust::host_vector<Bool>   h_visibilitiesRef(ray.length);

    //////////////////////////////////////////////////////////////////////////////
    // Reference solution
    // 建议先跳到 lineOfSight_gold，理解串行循环里唯一跨步传递的状态 angleMax，然后再读下面的 GPU 拆法。
    lineOfSight_gold(heightField, ray, (Bool *)&h_visibilitiesRef[0]);

    //////////////////////////////////////////////////////////////////////////////
    // Device solution

    // Enlarge the per-thread device stack: under -G the CUB warpspeed inclusive_scan is not inlined and its deep call chain overflows the default 1KB stack.
    // 给每个 GPU 线程申请的栈大小上限以字节计。此处请求 8192 字节，供调试构建中的深调用链使用。
    // 它和每个 block 的共享内存、9999 个角的输入输出数组分别管理。
    checkCudaErrors(cudaDeviceSetLimit(cudaLimitStackSize, 8192));

    // Execution configuration
    // 两个自写内核各自启动 40 个 block，每块 256 线程，一共 10240 个线程槽位。Thrust 自行选择扫描配置。
    // 前 39 块覆盖 0～9983。块 39 的线程 0～14 处理末尾 15 个点，其余 241 个线程由边界判断挡住。
    dim3 block(256);
    dim3 grid((uint)ceil(ray.length / (double)block.x));

    // Compute device solution
    printf("Line of sight\n");
    // 计时从这里开始，生成地形、上传高度和 CPU 参考计算都已完成。下面循环变量 i 只是第几轮测量。
    sdkStartTimer(&timer);

    for (uint i = 0; i < numIterations; ++i) {
        // Compute view angle for each point along the ray
        // 【3.1】一个线程算一个点的仰角。raw_pointer_cast 取出 vector 管理的设备内存地址，没有拷贝整张表。
        // 跟踪 i=272。blockIdx.x=1，threadIdx.x=16，写 d_angles[272]。这一步不用等 271 号点先算完。
        computeAngles_kernel<<<grid, block>>>(ray, thrust::raw_pointer_cast(&d_angles[0]), heightFieldTex);
        getLastCudaError("Kernel execution failed");

        // Perform a max-scan operation on the array of view angles
        // 【3.2】输入是设备向量的 [begin,end)，结果从 d_scannedAngles.begin() 起连续写入。
        // inclusive 表示每个前缀包含当前项。maximum<float> 把以前学过的前缀和中的「+」换成 max。
        // 例如仰角依次为 10°、30°、20°、40°，输出依次为 10°、30°、30°、40°，保留了四个位置的答案。
        // max 可以结合，库能并行处理多段，再合并较早区段的最大值。越过 block 边界时仍看得到所有较近的点。
        // 这一轮的顺序是先写完 angles，再扫描，最后由下一个内核读两张表。这里沿用默认流的执行顺序。
        thrust::inclusive_scan(d_angles.begin(), d_angles.end(), d_scannedAngles.begin(), thrust::maximum<float>());
        getLastCudaError("Kernel execution failed");

        // Compute visibility results based on the array of view angles
        // and its scanned version
        // 【3.3】第二个内核复用第一步的下标规则。逻辑上的 272 号线程读取两张表的第 272 项，写一个字节的标记。
        // 两次发射之间靠设备数组传值，不能指望前一次的寄存器或共享内存仍然有效。
        computeVisibilities_kernel<<<grid, block>>>(thrust::raw_pointer_cast(&d_angles[0]),
                                                    thrust::raw_pointer_cast(&d_scannedAngles[0]),
                                                    ray.length,
                                                    thrust::raw_pointer_cast(&d_visibilities[0]));
        getLastCudaError("Kernel execution failed");
    }

    // CPU 在此等此前的设备工作完成再停表。平均值含整轮调用和等待开销，结果回拷和 CPU 校验在计时之外。
    cudaDeviceSynchronize();
    sdkStopTimer(&timer);
    getLastCudaError("Kernel execution failed");

    // Copy visibility results back to the host
    // 拷回的是最后一轮的 9999 个标记。原例不会打印每项角度，也不会把中间两张角度表传回 CPU。
    thrust::copy(d_visibilities.begin(), d_visibilities.end(), h_visibilities.begin());

    // Compare device visibility results against reference results
    // epsilon 和 threshold 都为 0，要求每个标记都相同。T400 上默认地形两端一致，另行回读统计出 54 个可见点。
    bool res = compareData(thrust::raw_pointer_cast(&h_visibilitiesRef[0]),
                           thrust::raw_pointer_cast(&h_visibilities[0]),
                           ray.length,
                           0.0f,
                           0.0f);
    printf("Average time: %f ms\n\n", sdkGetTimerValue(&timer) / numIterations);
    sdkResetTimer(&timer);

    // Cleanup memory
    // 此处释放底层数组。若把流程改为长期复用的函数，应在最后一次使用完成后先销毁纹理对象，
    // 再释放数组，并配对删除 sdk 计时器。原例中各 Thrust 向量会在离开函数时自动释放。
    checkCudaErrors(cudaFreeArray(heightFieldArray));
    return res;
}

////////////////////////////////////////////////////////////////////////////////
//! Compute view angles for each point along the ray
//! @param ray         ray
//! @param angles      view angles
////////////////////////////////////////////////////////////////////////////////
// 【4.1】线程只看自己这一格。取 i=272，位置与高度是两种量，不能直接把高度当成角度比较。
__global__ void computeAngles_kernel(const Ray ray, float *angles, cudaTextureObject_t HeightFieldTex)
{
    uint i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < ray.length) {
        // 第 273 步，step=273/9999。T400 实测 location≈(273,2.70297027)，跳过第 0 步也避免了水平距离为 0。
        float2 location = getLocation(ray, i + 1);
        // 点采样读 (列 273, 行 2)，对应主机 height[20273]，高度约 54.988972。高度用离散格，距离仍用连续坐标。
        float  height   = tex2D<float>(HeightFieldTex, location.x, location.y);
        // 水平距离约 273.013367，高差约 52.988972，atan 得 0.191705793 弧度，约 10.983933°。
        float  angle    = getAngle(ray, location, height);
        // 写入的是自己的角。当前线程无须遍历前面的 272 个点，后续由 Thrust 统一算出各自的前缀最大值。
        angles[i]       = angle;
    }
}

////////////////////////////////////////////////////////////////////////////////
//! Compute visibility for each point along the ray
//! @param angles          view angles
//! @param scannedAngles   max-scanned view angles
//! @param numAngles       number of view angles
//! @param visibilities    boolean array indicating the visibility of each point
//!                        along the ray
////////////////////////////////////////////////////////////////////////////////
__global__ void
// 【4.2】这里每个线程只需比较两个数。理解为什么比较仰角，可以把前面最高视线向远处延长。
computeVisibilities_kernel(const float *angles, const float *scannedAngles, int numAngles, Bool *visibilities)
{
    uint i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numAngles) {
        // 实测 i=271 的高度约 54.797897，仰角 10.984546°。i=272 虽然高了约 0.191，但也离眼睛更远。
        // 到 i=272 的距离，前一条视线已升到约 54.992，高于此点的 54.989，所以标记为 0。
        // 对有限角而言，包含式最大值一定 ≥ 当前角。因此下面的 <= 只在二者相等时成立。
        // 有两种相等。刚创下新高时两端都判可见。若只追平先前最高角，这里的 GPU 判可见，CPU 参考判遮挡。
        // 只把 <= 改成 < 会让所有有限输入都判为 0。要和 CPU 一致，应比较 angles[i] > scannedAngles[i-1]，
        // 并对 i=0 单独使用初始角 -π/2。学习分支保留原式，同目录图中有共线样例和修复对照。
        visibilities[i] = scannedAngles[i] <= angles[i];
    }
}

////////////////////////////////////////////////////////////////////////////////
//! Compute reference data set
//! @param heightField     height field
//! @param ray             ray
//! @param visibilities    boolean array indicating the visibility of each point
//!                        along the ray
////////////////////////////////////////////////////////////////////////////////
// 【先读这段 CPU 参考】从最近走到最远，angleMax 只记此前所有采样点中的最高仰角。
void lineOfSight_gold(const HeightField heightField, const Ray ray, Bool *visibilities)
{
    // asin(-1)=-π/2，即 -90°。允许低于眼睛的地形被看到。若从 0° 开始，负仰角的点都会直接被排除。
    float angleMax = asinf(-1.0f);

    for (int i = 0; i < ray.length; ++i) {
        // i 是结果下标，i+1 是沿射线已经走了几步。两端共用 getLocation、getAngle，取高方式分别为主机数组和纹理。
        float2 location = getLocation(ray, i + 1);
        // 对范围内坐标先向下取整，使用 width × 行 + 列。计算的是元素下标，指针加法已按 float 的大小前进。
        float  height   = *(heightField.height + heightField.width * (int)floorf(location.y) + (int)floorf(location.x));
        float  angle    = getAngle(ray, location, height);

        // 进 if 前的 angleMax 对应前一个位置的前缀最大值。比较成功才更新，若相等则执行 else。
        // 手算一条水平射线，眼高 2。第 3 步高 6，仰角 atan(4/3)。第 6 步高 10，仰角 atan(8/6)，
        // 两点和眼睛恰好在同一直线上。若中间没有更高仰角，CPU 判第 6 步不可见，原 GPU 判可见。
        if (angle > angleMax) {
            angleMax        = angle;
            visibilities[i] = True;
        }
        else {
            visibilities[i] = False;
        }
    }
}

////////////////////////////////////////////////////////////////////////////////
//! Compute the 2D coordinates of the point located at i steps from the origin
//! of the ray
//! @param ray      ray
//! @param i        integer offset along the ray
////////////////////////////////////////////////////////////////////////////////
// 【5.1】这里形参 i 是从 1 开始的步数。先算已走比例，平面位移乘这个比例，再加起点的 x、y。
__device__ __host__ float2 getLocation(const Ray ray, int i)
{
    // 用 float 计算时有舍入。例如 T400 上第 1319 步的 x 约为 1318.99988，floor 后会读第 1318 列。
    // 要复盘某个点的纹素坐标，按实际计算结果取整，不能总把步数直接当列号。
    float step = i * ray.oneOverLength;
    return make_float2(ray.origin.x, ray.origin.y) + ray.dir * step;
}

////////////////////////////////////////////////////////////////////////////////
//! Compute the angle of view between a 3D point and the origin of the ray
//! @param ray        ray
//! @param location   2D coordinates of the input point
//! @param height     height of the input point
////////////////////////////////////////////////////////////////////////////////
// 【5.2】把三维问题放进一张侧视图。横轴是水平距离，纵轴是地形高度。观察点是 (0,2)。
__device__ __host__ float getAngle(const Ray ray, float2 location, float height)
{
    // length(float2) 在 Common/helper_math.h 中计算 sqrt(dx²+dy²)，这里只用地图平面上的两个分量。
    float2 dir = location - make_float2(ray.origin.x, ray.origin.y);
    // 斜率是高差除以水平距离，atanf 返回有符号的仰角，单位为弧度。低于观察者时角度为负。
    // 只比较先后顺序时，正距离下可从斜率理解结果。原代码实际比较的是经过浮点运算得到的仰角。
    return atanf((height - ray.origin.z) / length(dir));
}

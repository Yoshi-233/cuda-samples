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

/*
  FFT-based Ocean simulation
  based on original code by Yury Uralsky and Calvin Lin

  This sample demonstrates how to use CUFFT to synthesize and
  render an ocean surface in real-time.

  See Jerry Tessendorf's Siggraph course notes for more details:
  http://tessendorf.org/reports.html

  It also serves as an example of how to generate multiple vertex
  buffer streams from CUDA and render them using GLSL shaders.
*/

#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
#define WINDOWS_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

// includes for OpenGL
#include <helper_gl.h>

// includes
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <helper_cuda.h>
#include <helper_functions.h>
#include <math.h>
#include <math_constants.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) || defined(MACOSX)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <GLUT/glut.h>
#else
#include <GL/freeglut.h>
#endif

#include <rendercheck_gl.h>

// 【阅读路线】先读 runCuda 的一帧，再回看 runGraphicsTest 的一次性准备。配图见同目录 oceanFFT.html。
// 跟踪 (x,y) = (129,128)，下标从 0 开始。逆 FFT 前看“哪一种波”，之后看“海面哪一点”。
// 最后读 display → data/ocean.vert → data/ocean.frag，分清顶点属性和光栅化后像素的颜色。
const char *sSDKsample = "CUDA FFT Ocean Simulation";

// 这两个参数只给文件比较用。单个 float 的绝对误差要小于 0.10，超限元素比例要小于 15%。
// 本例两个参考文件中绝对值最大的数约为 0.09819、0.03284。仅凭这两项比较，连全零输出也能过。
#define MAX_EPSILON   0.10f
#define THRESHOLD     0.15f
#define REFRESH_DELAY 10 // ms

////////////////////////////////////////////////////////////////////////////////
// constants
// 窗口有 512 × 512 个像素。下面的 256 × 256 是网格顶点数，和窗口分辨率各自独立。
unsigned int windowW = 512, windowH = 512;

// cuFFT 只变换 256 行 × 256 列。初始谱另用 260 列 × 257 行，行距按 float2 的个数计。
// generate_h0 填下标 0～256，允许核函数取镜像 256−0。每行还剩 257～259 三个位置不用。
const unsigned int meshSize  = 256;
const unsigned int spectrumW = meshSize + 4;
const unsigned int spectrumH = meshSize + 1;

const int frameCompare = 4;

// OpenGL vertex buffers
// GL 对象名、CUDA 注册句柄、映射指针有三种用途。GL 用 GLuint 绑定缓冲区，CUDA 用注册句柄做映射，
// 核函数再通过本轮取回的 g_hptr、g_sptr 写数据。静态位置和索引只由 GL 端准备。
GLuint                       posVertexBuffer;
GLuint                       heightVertexBuffer, slopeVertexBuffer;
struct cudaGraphicsResource *cuda_posVB_resource, *cuda_heightVB_resource,
    *cuda_slopeVB_resource; // handles OpenGL-CUDA exchange

GLuint indexBuffer;
GLuint shaderProg;
char  *vertShaderPath = 0, *fragShaderPath = 0;

// mouse controls
int   mouseOldX, mouseOldY;
int   mouseButtons = 0;
float rotateX = 20.0f, rotateY = 0.0f;
float translateX = 0.0f, translateY = 0.0f, translateZ = -2.0f;

bool animate     = true;
bool drawPoints  = false;
bool wireFrame   = false;
bool g_hasDouble = false;

// FFT data
// fftPlan 描述要重复执行的变换。d_h0 始终是初始频谱，h_h0 是它在 CPU 上的来源。
// d_ht 每帧先装当前频谱，再由 cuFFT 原地改写为空间域复数。下一帧仍可从 d_h0 和新时间重新生成。
cufftHandle fftPlan;
float2     *d_h0    = 0; // heightfield at time 0
float2     *h_h0    = 0;
float2     *d_ht    = 0; // heightfield at time t
float2     *d_slope = 0;

// pointers to device object
// 交互模式的两个指针只在对应 map 与 unmap 之间供 CUDA 使用。-qatest 中则指向 cudaMalloc 的独立显存。
float  *g_hptr = NULL;
float2 *g_sptr = NULL;

// simulation parameters
// 模拟区域边长 100，风向 π/3 即 60°。绘制时另把水平坐标映到 [−1,1]，两处的单位不同。
const float g         = 9.81f; // gravitational constant
const float A         = 1e-7f; // wave scale factor
const float patchSize = 100;   // patch size
float       windSpeed = 100.0f;
float       windDir   = CUDART_PI_F / 3.0f;
float       dirDepend = 0.07f;

StopWatchInterface *timer         = NULL;
// 计时器给出毫秒。animationRate 的负号决定相位推进方向，经过 250 ms 就给 animTime 加上 −0.25。
float               animTime      = 0.0f;
float               prevTime      = 0.0f;
float               animationRate = -0.001f;

// Auto-Verification Code
const int    frameCheckNumber = 4;
int          fpsCount         = 0; // FPS count for averaging
int          fpsLimit         = 1; // FPS limit for sampling
unsigned int frameCount       = 0;
unsigned int g_TotalErrors    = 0;

////////////////////////////////////////////////////////////////////////////////
// kernels
// #include <oceanFFT_kernel.cu>

// 普通 C++ 文件调用这三个主机函数。在 oceanFFT_kernel.cu 文件末尾找同名定义，看它们如何启动核函数。
// extern "C" 用于约定链接名。真正的 GPU 入口是包装函数内部带 <<<grid, block>>> 的调用。
extern "C" void cudaGenerateSpectrumKernel(float2      *d_h0,
                                           float2      *d_ht,
                                           unsigned int in_width,
                                           unsigned int out_width,
                                           unsigned int out_height,
                                           float        animTime,
                                           float        patchSize);

extern "C" void
cudaUpdateHeightmapKernel(float *d_heightMap, float2 *d_ht, unsigned int width, unsigned int height, bool autoTest);

extern "C" void cudaCalculateSlopeKernel(float *h, float2 *slopeOut, unsigned int width, unsigned int height);

////////////////////////////////////////////////////////////////////////////////
// forward declarations
void runAutoTest(int argc, char **argv);
void runGraphicsTest(int argc, char **argv);

// GL functionality
bool   initGL(int *argc, char **argv);
void   createVBO(GLuint *vbo, int size);
void   deleteVBO(GLuint *vbo);
void   createMeshIndexBuffer(GLuint *id, int w, int h);
void   createMeshPositionVBO(GLuint *id, int w, int h);
GLuint loadGLSLProgram(const char *vertFileName, const char *fragFileName);

// rendering callbacks
void display();
void keyboard(unsigned char key, int x, int y);
void mouse(int button, int state, int x, int y);
void motion(int x, int y);
void reshape(int w, int h);
void timerEvent(int value);

// Cuda functionality
void runCuda();
void runCudaTest(char *exec_path);
void generate_h0(float2 *h0);

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    printf("NOTE: The CUDA Samples are not meant for performance measurements. "
           "Results may vary when GPU Boost is enabled.\n\n");

    // check for command line arguments
    // 【入口】带 -qatest 时走一次无窗口计算和文件比较，默认走 GLUT 显示循环。两条路径取的复数分量不同。
    if (checkCmdLineFlag(argc, (const char **)argv, "qatest")) {
        animate  = false;
        fpsLimit = frameCheckNumber;
        runAutoTest(argc, argv);
    }
    else {
        printf("[%s]\n\n"
               "Left mouse button          - rotate\n"
               "Middle mouse button        - pan\n"
               "Right mouse button         - zoom\n"
               "'w' key                    - toggle wireframe\n",
               sSDKsample);

        runGraphicsTest(argc, argv);
    }

    exit(EXIT_SUCCESS);
}

////////////////////////////////////////////////////////////////////////////////
//! Run test
////////////////////////////////////////////////////////////////////////////////
// 【测试分支】不创建 OpenGL 上下文。用设备显存模拟输出缓冲区，animTime 保持初值 0。
void runAutoTest(int argc, char **argv)
{
    printf("%s Starting...\n\n", argv[0]);

    // Cuda init
    int dev = findCudaDevice(argc, (const char **)argv);

    cudaDeviceProp deviceProp;
    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, dev));
    printf("Compute capability %d.%d\n", deviceProp.major, deviceProp.minor);

    // create FFT plan
    // C2C 表示单精度复数进、复数出。成功后通过 &fftPlan 拿到计划，正变换或逆变换到执行时才指定。
    checkCudaErrors(cufftPlan2d(&fftPlan, meshSize, meshSize, CUFFT_C2C));

    // allocate memory
    // 初始谱申请 260 × 257 × 8 = 534560 字节。只上传一次，后续按相同行距寻址。
    int spectrumSize = spectrumW * spectrumH * sizeof(float2);
    checkCudaErrors(cudaMalloc((void **)&d_h0, spectrumSize));
    h_h0 = (float2 *)malloc(spectrumSize);
    generate_h0(h_h0);
    checkCudaErrors(cudaMemcpy(d_h0, h_h0, spectrumSize, cudaMemcpyHostToDevice));

    // 这里一个 float2 是两个 float，共 8 字节。紧排的 d_ht 为 256 × 256 × 8 = 524288 字节。
    int outputSize = meshSize * meshSize * sizeof(float2);
    checkCudaErrors(cudaMalloc((void **)&d_ht, outputSize));
    checkCudaErrors(cudaMalloc((void **)&d_slope, outputSize));

    sdkCreateTimer(&timer);
    sdkStartTimer(&timer);
    prevTime = sdkGetTimerValue(&timer);

    // g_hptr、g_sptr 在 runCudaTest 内申请和释放。此处负责回收本函数分配的对象和 cuFFT 计划。
    runCudaTest(argv[0]);

    checkCudaErrors(cudaFree(d_ht));
    checkCudaErrors(cudaFree(d_slope));
    checkCudaErrors(cudaFree(d_h0));
    checkCudaErrors(cufftDestroy(fftPlan));
    free(h_h0);

    // 两次文件比较分别累计错误。即使返回成功，也没有覆盖 VBO 注册、顶点变换和片元着色。
    exit(g_TotalErrors == 0 ? EXIT_SUCCESS : EXIT_FAILURE);
}

////////////////////////////////////////////////////////////////////////////////
//! Run test
////////////////////////////////////////////////////////////////////////////////
// 【一次性准备】GL 创建缓冲区 → CUDA 注册动态属性 → 预填第一帧 → GLUT 按事件重复调用 display。
void runGraphicsTest(int argc, char **argv)
{
#if defined(__linux__)
    setenv("DISPLAY", ":0", 0);
#endif

    printf("[%s] ", sSDKsample);
    printf("\n");

    // 图形路径不接受显式 -device。互操作要求所选 CUDA 设备与当前 GL 上下文的资源兼容。
    if (checkCmdLineFlag(argc, (const char **)argv, "device")) {
        printf("[%s]\n", argv[0]);
        printf("   Does not explicitly support -device=n in OpenGL mode\n");
        printf("   To use -device=n, the sample must be running w/o OpenGL\n\n");
        printf(" > %s -device=n -qatest\n", argv[0]);
        printf("exiting...\n");

        exit(EXIT_SUCCESS);
    }

    // First initialize OpenGL context, so we can properly set the GL for CUDA.
    // This is necessary in order to achieve optimal performance with OpenGL/CUDA
    // interop.
    // 先创建窗口和 GL 上下文，编译、链接 GLSL。后面创建 VBO、注册给 CUDA 都需要正确的上下文。
    if (false == initGL(&argc, argv)) {
        return;
    }

    findCudaDevice(argc, (const char **)argv);

    // create FFT plan
    // 计划在循环外建立一次。后续 runCuda 反复执行它，输入和输出都指定同一块 d_ht。
    checkCudaErrors(cufftPlan2d(&fftPlan, meshSize, meshSize, CUFFT_C2C));

    // allocate memory
    int spectrumSize = spectrumW * spectrumH * sizeof(float2);
    checkCudaErrors(cudaMalloc((void **)&d_h0, spectrumSize));
    h_h0 = (float2 *)malloc(spectrumSize);
    // CPU 只随机一次。固定一套初始振幅和相位，下一帧按时间更新，才能看到连续传播的波。
    generate_h0(h_h0);
    checkCudaErrors(cudaMemcpy(d_h0, h_h0, spectrumSize, cudaMemcpyHostToDevice));

    // d_ht 给频谱和逆变换共用。本例也分配了 d_slope，但下面实际写坡度时用的是映射出的 g_sptr。
    int outputSize = meshSize * meshSize * sizeof(float2);
    checkCudaErrors(cudaMalloc((void **)&d_ht, outputSize));
    checkCudaErrors(cudaMalloc((void **)&d_slope, outputSize));

    sdkCreateTimer(&timer);
    sdkStartTimer(&timer);
    prevTime = sdkGetTimerValue(&timer);

    // create vertex buffers and register with CUDA
    // 每顶点一个 float 高度，合计 262144 字节。GL 创建存储，注册后返回供 CUDA 识别它的资源句柄。
    // WriteDiscard 表示 CUDA 无需保留上一轮内容，将完整覆盖缓冲区。注册只需一次，映射按帧做。
    createVBO(&heightVertexBuffer, meshSize * meshSize * sizeof(float));
    checkCudaErrors(
        cudaGraphicsGLRegisterBuffer(&cuda_heightVB_resource, heightVertexBuffer, cudaGraphicsMapFlagsWriteDiscard));

    // 每顶点两个 float 分别记录沿列、沿行的高度差，合计 524288 字节。缓冲区里还没有三维法线。
    createVBO(&slopeVertexBuffer, outputSize);
    checkCudaErrors(
        cudaGraphicsGLRegisterBuffer(&cuda_slopeVB_resource, slopeVertexBuffer, cudaGraphicsMapFlagsWriteDiscard));

    // create vertex and index buffer for mesh
    // 静态位置只给 x、z 和初始 y=0。顶点连成哪些三角形也固定下来，之后只改高度、坡度。
    createMeshPositionVBO(&posVertexBuffer, meshSize, meshSize);
    createMeshIndexBuffer(&indexBuffer, meshSize, meshSize);

    // 先填好两份动态属性。即使之后暂停动画，display 也有一套完整的顶点数据可以画。
    runCuda();

    // register callbacks
    // 下面只是登记回调。timerEvent 调整时间并请求重绘，GLUT 进入 display 后才更新数据、提交绘制。
    glutDisplayFunc(display);
    glutKeyboardFunc(keyboard);
    glutMouseFunc(mouse);
    glutMotionFunc(motion);
    glutReshapeFunc(reshape);
    glutTimerFunc(REFRESH_DELAY, timerEvent, 0);

    // start rendering mainloop
    glutMainLoop();
}

// 【初始谱】随机数来自主机 C 库。跨平台的 rand 序列可能不同，复习时重点对照下标和计算关系。
float urand() { return rand() / (float)RAND_MAX; }

// Generates Gaussian random number with mean 0 and standard deviation 1.
float gauss()
{
    float u1 = urand();
    float u2 = urand();

    // Box–Muller 变换里有 log(u1)。先给 u1 一个正下限，避免随机数取到 0 时算出无穷大。
    if (u1 < 1e-6f) {
        u1 = 1e-6f;
    }

    return sqrtf(-2 * logf(u1)) * cosf(2 * CUDART_PI_F * u2);
}

// Phillips spectrum
// (Kx, Ky) - normalized wave vector
// Vdir - wind angle in radians
// V - wind speed
// A - constant
// Phillips 谱给定某个波矢的功率权重。传入的是沿海面两个方向的波数，返回值还要开方才能缩放振幅。
float phillips(float Kx, float Ky, float Vdir, float V, float A, float dir_depend)
{
    float k_squared = Kx * Kx + Ky * Ky;

    // 中心 (128,128) 对应零频。单独置零可跳过除以零，也去掉了会将整张高度图一起抬起的直流项。
    if (k_squared == 0.0f) {
        return 0.0f;
    }

    // largest possible wave from constant wind of velocity v
    // 风速决定长度尺度 L。单位波矢与单位风向点乘，沿风向为 1，垂直为 0，逆风向为 −1。
    float L = V * V / g;

    float k_x     = Kx / sqrtf(k_squared);
    float k_y     = Ky / sqrtf(k_squared);
    float w_dot_k = k_x * cosf(Vdir) + k_y * sinf(Vdir);

    // 指数项压低过长的波，分母使很短的波衰减。点积平方使沿风向的波比横风的强。
    float phillips = A * expf(-1.0f / (k_squared * L * L)) / (k_squared * k_squared) * w_dot_k * w_dot_k;

    // filter out waves moving opposite to wind
    // 平方会丢掉方向的正负。这里再将逆风的功率乘 0.07，后面振幅所受的比例是 sqrt(0.07)。
    if (w_dot_k < 0.0f) {
        phillips *= dir_depend;
    }

    // damp out waves with very small length w << l
    // float w = L / 10000;
    // phillips *= expf(-k_squared * w * w);

    return phillips;
}

// Generate base heightfield in frequency space
void generate_h0(float2 *h0)
{
    // 注意两层都是 <=。例如 x=0 的镜像列为 256，必须先在 CPU 上生成，GPU 才能读取。
    for (unsigned int y = 0; y <= meshSize; y++) {
        for (unsigned int x = 0; x <= meshSize; x++) {
            // 一格对应 2π/100。列 129、行 128 代表 k=(2π/100,0)，横跨整个区域一个周期，沿行方向保持不变。
            float kx = (-(int)meshSize / 2.0f + x) * (2.0f * CUDART_PI_F / patchSize);
            float ky = (-(int)meshSize / 2.0f + y) * (2.0f * CUDART_PI_F / patchSize);

            // 开方把功率变成振幅尺度。下方实部和虚部各用一次独立的高斯抽样，乘 1/√2 分摊功率。
            float P = sqrtf(phillips(kx, ky, windDir, windSpeed, A, dirDepend));

            if (kx == 0.0f && ky == 0.0f) {
                P = 0.0f;
            }

            // float Er = urand()*2.0f-1.0f;
            // float Ei = urand()*2.0f-1.0f;
            float Er = gauss();
            float Ei = gauss();

            float h0_re = Er * P * CUDART_SQRT_HALF_F;
            float h0_im = Ei * P * CUDART_SQRT_HALF_F;

            // 初始谱按 260 跨行。这里 (129,128) 写到 33409，它的镜像 (127,128) 写到 33407。
            int i   = y * spectrumW + x;
            h0[i].x = h0_re;
            h0[i].y = h0_im;
        }
    }
}

////////////////////////////////////////////////////////////////////////////////
//! Run the Cuda kernels
////////////////////////////////////////////////////////////////////////////////
// 【每帧主线】看清三次 CUDA 核函数和中间一次 cuFFT。固定的 GL 网格在 display 才与这些结果配对。
// 本例都按默认流顺序提交。GPU 先写频谱，逆变换结束后才取实部，再从完整高度图读邻居。
void runCuda()
{
    size_t num_bytes;

    // generate wave spectrum in frequency domain
    // ① 传入行距 260，输出宽高都是 256。核函数按相位生成这一刻的所有波，写出 65536 个复数。
    cudaGenerateSpectrumKernel(d_h0, d_ht, spectrumW, meshSize, meshSize, animTime, patchSize);

    // execute inverse FFT to convert to spatial domain
    // ② 同一个 d_ht 既作输入又作输出。变换前 d_ht[32897] 是频率分量，变换后它是空间采样值。
    // 空间中每个点都叠加全部频率。cuFFT 的逆变换不自动除以 256²，和默认会归一化的 ifft2 对照时要乘回 65536。
    checkCudaErrors(cufftExecC2C(fftPlan, d_ht, d_ht, CUFFT_INVERSE));

    // update heightmap values in vertex buffer
    // ③ 映射一份 GL 资源到流 0。此前图形操作对该资源的使用先结束，随后 CUDA 才能安全地覆盖它。
    checkCudaErrors(cudaGraphicsMapResources(1, &cuda_heightVB_resource, 0));
    // 每次映射后重新取设备指针和本次可用字节数，返回的地址可能改变。这里 num_bytes 应能容纳 65536 个 float。
    checkCudaErrors(cudaGraphicsResourceGetMappedPointer((void **)&g_hptr, &num_bytes, cuda_heightVB_resource));

    // false 选择实部，再按行列奇偶修正符号。写入的就是稍后 GL 将读取的高度 VBO，无需逐帧搬回 CPU。
    cudaUpdateHeightmapKernel(g_hptr, d_ht, meshSize, meshSize, false);

    // calculate slope for shading
    // ④ 坡度写入另一份 VBO。高度此时仍要保持映射，因为下个核函数还要从 g_hptr 读取四个邻居。
    checkCudaErrors(cudaGraphicsMapResources(1, &cuda_slopeVB_resource, 0));
    checkCudaErrors(cudaGraphicsResourceGetMappedPointer((void **)&g_sptr, &num_bytes, cuda_slopeVB_resource));

    // 输出为 float2 的原始高度差。沿列读 i±1，沿行读 i±256，最外一圈置为 (0,0)。
    cudaCalculateSlopeKernel(g_hptr, g_sptr, meshSize, meshSize);

    // ⑤ 两份资源都交还给 GL。在这条流里排在解除映射前的 CUDA 写入完成后，后续绘制才会使用它们。
    // 旧地址即便还留在全局变量里也不能继续解引用。下次 map 再取新指针，释放存储由 GL 负责。
    checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_heightVB_resource, 0));
    checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_slopeVB_resource, 0));
}

// 【对照 runCuda】这里省去 GL 互操作。两个输出都由 CUDA 分配，在函数尾部 cudaFree。
void runCudaTest(char *exec_path)
{
    checkCudaErrors(cudaMalloc((void **)&g_hptr, meshSize * meshSize * sizeof(float)));
    checkCudaErrors(cudaMalloc((void **)&g_sptr, meshSize * meshSize * sizeof(float2)));

    // generate wave spectrum in frequency domain
    cudaGenerateSpectrumKernel(d_h0, d_ht, spectrumW, meshSize, meshSize, animTime, patchSize);

    // execute inverse FFT to convert to spatial domain
    checkCudaErrors(cufftExecC2C(fftPlan, d_ht, d_ht, CUFFT_INVERSE));

    // update heightmap values
    // true 走 updateHeightmapKernel_y，选虚部。图形路径传 false 走实部，两者后面的坡度输入也随之不同。
    cudaUpdateHeightmapKernel(g_hptr, d_ht, meshSize, meshSize, true);

    {
        float *hptr = (float *)malloc(meshSize * meshSize * sizeof(float));
        // 同步拷回 65536 个 float。最后一个参数指定从 GPU 到 CPU，sdkDumpBin 的长度单位是字节。
        cudaMemcpy((void *)hptr, (void *)g_hptr, meshSize * meshSize * sizeof(float), cudaMemcpyDeviceToHost);
        sdkDumpBin((void *)hptr, meshSize * meshSize * sizeof(float), "spatialDomain.bin");

        // 文件比较按 float 个数传参。参考数据来自 data 目录，实际数据写在运行目录。阈值见文件开头。
        if (!sdkCompareBin2BinFloat(
                "spatialDomain.bin", "ref_spatialDomain.bin", meshSize * meshSize, MAX_EPSILON, THRESHOLD, exec_path)) {
            g_TotalErrors++;
        }

        free(hptr);
    }

    // calculate slope for shading
    // 这里仍对四邻域做差，只是输入来自测试分支。没有执行任何 GLSL 光照计算。
    cudaCalculateSlopeKernel(g_hptr, g_sptr, meshSize, meshSize);

    {
        float2 *sptr = (float2 *)malloc(meshSize * meshSize * sizeof(float2));
        cudaMemcpy((void *)sptr, (void *)g_sptr, meshSize * meshSize * sizeof(float2), cudaMemcpyDeviceToHost);
        sdkDumpBin(sptr, meshSize * meshSize * sizeof(float2), "slopeShading.bin");

        // 每个 float2 拆成两个标量比较，所以 nelements 是 131072。这里不对二维向量求长度。
        if (!sdkCompareBin2BinFloat("slopeShading.bin",
                                    "ref_slopeShading.bin",
                                    meshSize * meshSize * 2,
                                    MAX_EPSILON,
                                    THRESHOLD,
                                    exec_path)) {
            g_TotalErrors++;
        }

        free(sptr);
    }

    checkCudaErrors(cudaFree(g_hptr));
    checkCudaErrors(cudaFree(g_sptr));
}

// void computeFPS()
//{
//    frameCount++;
//    fpsCount++;
//
//    if (fpsCount == fpsLimit) {
//        fpsCount = 0;
//    }
//}

////////////////////////////////////////////////////////////////////////////////
//! Display callback
////////////////////////////////////////////////////////////////////////////////
// 【一帧的绘制】先让 CUDA 更新两组属性，再让 GL 用同一个顶点索引读取位置、高度、坡度。
void display()
{
    // run CUDA kernel to generate vertex positions
    // 空格暂停后跳过 runCuda，GL 仍能按新的相机角度重画最近一帧。
    if (animate) {
        runCuda();
    }

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    // set view matrix
    // 兼容管线的模型视图矩阵按 T × Rx × Ry 组成，作用到列向量时从右读起。初始沿 Z 平移 −2，俯仰 20°。
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glTranslatef(translateX, translateY, translateZ);
    glRotatef(rotateX, 1.0, 0.0, 0.0);
    glRotatef(rotateY, 0.0, 1.0, 0.0);

    // render from the vbo
    // glVertexPointer 记录当前绑定的 VBO 及格式。4 个 float 对应 gl_Vertex，末尾的 0 是缓冲区内字节偏移。
    glBindBuffer(GL_ARRAY_BUFFER, posVertexBuffer);
    glVertexPointer(4, GL_FLOAT, 0, 0);
    glEnableClientState(GL_VERTEX_ARRAY);

    // GL_TEXTURE0 在此选择第 0 组顶点纹理坐标数组。每顶点 1 个 float 送入 gl_MultiTexCoord0.x，存的是高度。
    // 这里借用旧版 GL 的属性通道传数值，顶点着色器里直接读，不需要 sampler 或 UV 查图。
    glBindBuffer(GL_ARRAY_BUFFER, heightVertexBuffer);
    glClientActiveTexture(GL_TEXTURE0);
    glTexCoordPointer(1, GL_FLOAT, 0, 0);
    glEnableClientState(GL_TEXTURE_COORD_ARRAY);

    // 第 1 组每顶点 2 个 float，送入 gl_MultiTexCoord1.xy。32897 号顶点的高度字节偏移为 131588，坡度为 263176。
    glBindBuffer(GL_ARRAY_BUFFER, slopeVertexBuffer);
    glClientActiveTexture(GL_TEXTURE1);
    glTexCoordPointer(2, GL_FLOAT, 0, 0);
    glEnableClientState(GL_TEXTURE_COORD_ARRAY);

    // 使 initGL 链接好的程序生效。uniform 对本次绘制共用，顶点属性则随索引改变。
    glUseProgram(shaderProg);

    // Set default uniform variables parameters for the vertex shader
    GLuint uniHeightScale, uniChopiness, uniSize;

    uniHeightScale = glGetUniformLocation(shaderProg, "heightScale");
    // 高度缩放同时参与顶点位移和法线计算。实测例中高度 0.01082786，顶点 y 约为 0.00541393。
    glUniform1f(uniHeightScale, 0.5f);

    // 读着色器里的有效语句。chopiness 没有参与计算，shallowColor 只在被注释掉的 mix 中出现。
    // 链接器可以裁掉它们。此时 glGetUniformLocation 返回 −1，对该位置调用 glUniform 不改变着色结果。
    uniChopiness = glGetUniformLocation(shaderProg, "chopiness");
    glUniform1f(uniChopiness, 1.0f);

    uniSize = glGetUniformLocation(shaderProg, "size");
    glUniform2f(uniSize, (float)meshSize, (float)meshSize);

    // Set default uniform variables parameters for the pixel shader
    GLuint uniDeepColor, uniShallowColor, uniSkyColor, uniLightDir;

    uniDeepColor = glGetUniformLocation(shaderProg, "deepColor");
    // 片元用深蓝色乘漫反射项，再加白色天空乘菲涅耳项。lightDir=(0,1,0) 表示从上方照来。
    glUniform4f(uniDeepColor, 0.0f, 0.1f, 0.4f, 1.0f);

    uniShallowColor = glGetUniformLocation(shaderProg, "shallowColor");
    glUniform4f(uniShallowColor, 0.1f, 0.3f, 0.3f, 1.0f);

    uniSkyColor = glGetUniformLocation(shaderProg, "skyColor");
    glUniform4f(uniSkyColor, 1.0f, 1.0f, 1.0f, 1.0f);

    uniLightDir = glGetUniformLocation(shaderProg, "lightDir");
    glUniform3f(uniLightDir, 0.0f, 1.0f, 0.0f);
    // end of uniform settings

    glColor3f(1.0, 1.0, 1.0);

    // 点模式只看 65536 个独立顶点。默认用索引串成三角形带，按 w 可切换线框。
    if (drawPoints) {
        glDrawArrays(GL_POINTS, 0, meshSize * meshSize);
    }
    else {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBuffer);

        glPolygonMode(GL_FRONT_AND_BACK, wireFrame ? GL_LINE : GL_FILL);
        // 第二个参数是读取的索引数 (2 × 256 + 2) × 255 = 131070。排除换行用的退化三角形，共 2 × 255² 个有效三角形。
        glDrawElements(GL_TRIANGLE_STRIP, ((meshSize * 2) + 2) * (meshSize - 1), GL_UNSIGNED_INT, 0);
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
    }

    glDisableClientState(GL_VERTEX_ARRAY);
    glClientActiveTexture(GL_TEXTURE0);
    glDisableClientState(GL_TEXTURE_COORD_ARRAY);
    glClientActiveTexture(GL_TEXTURE1);
    glDisableClientState(GL_TEXTURE_COORD_ARRAY);

    glUseProgram(0);

    // 把画好的后缓冲交给窗口系统显示。下一帧由重绘事件驱动。
    glutSwapBuffers();

    // computeFPS();
}

void timerEvent(int value)
{
    float time = sdkGetTimerValue(&timer);

    if (animate) {
        // 使用实际经过的毫秒数推进相位。10 ms 是申请定时回调的间隔，不保证每帧正好花 10 ms。
        animTime += (time - prevTime) * animationRate;
    }

    // 请求重绘，然后重新安排一次定时回调。暂停时也更新 prevTime，恢复后不会一次补上暂停的全部时间。
    glutPostRedisplay();
    prevTime = time;

    glutTimerFunc(REFRESH_DELAY, timerEvent, 0);
}

void cleanup()
{
    sdkDeleteTimer(&timer);
    // 先注销 CUDA 对两个 VBO 的访问，再由 GL 删除缓冲区。这里不对映射得到的 g_hptr、g_sptr 调用 cudaFree。
    checkCudaErrors(cudaGraphicsUnregisterResource(cuda_heightVB_resource));
    checkCudaErrors(cudaGraphicsUnregisterResource(cuda_slopeVB_resource));

    deleteVBO(&posVertexBuffer);
    deleteVBO(&heightVertexBuffer);
    deleteVBO(&slopeVertexBuffer);

    // 普通显存、主机数组和 cuFFT 计划各自用对应的释放接口。
    checkCudaErrors(cudaFree(d_h0));
    checkCudaErrors(cudaFree(d_slope));
    checkCudaErrors(cudaFree(d_ht));
    free(h_h0);
    cufftDestroy(fftPlan);
}

////////////////////////////////////////////////////////////////////////////////
//! Keyboard events handler
////////////////////////////////////////////////////////////////////////////////
// Esc 走 cleanup 后退出。w 切换线框，p 切换点，空格暂停或恢复时间推进。
void keyboard(unsigned char key, int /*x*/, int /*y*/)
{
    switch (key) {
    case (27):
        cleanup();
        exit(EXIT_SUCCESS);

    case 'w':
        wireFrame = !wireFrame;
        break;

    case 'p':
        drawPoints = !drawPoints;
        break;

    case ' ':
        animate = !animate;
        break;
    }
}

////////////////////////////////////////////////////////////////////////////////
//! Mouse event handlers
////////////////////////////////////////////////////////////////////////////////
void mouse(int button, int state, int x, int y)
{
    // 用按键编号生成位标志，移动回调按 1、2、4 分别处理左、中、右键。
    if (state == GLUT_DOWN) {
        mouseButtons |= 1 << button;
    }
    else if (state == GLUT_UP) {
        mouseButtons = 0;
    }

    mouseOldX = x;
    mouseOldY = y;
    glutPostRedisplay();
}

void motion(int x, int y)
{
    float dx, dy;
    dx = (float)(x - mouseOldX);
    dy = (float)(y - mouseOldY);

    // 左键拖动改旋转，中键改平移，右键改远近。它们只改变观察方式，不重新生成初始频谱。
    if (mouseButtons == 1) {
        rotateX += dy * 0.2f;
        rotateY += dx * 0.2f;
    }
    else if (mouseButtons == 2) {
        translateX += dx * 0.01f;
        translateY -= dy * 0.01f;
    }
    else if (mouseButtons == 4) {
        translateZ += dy * 0.01f;
    }

    mouseOldX = x;
    mouseOldY = y;
}

void reshape(int w, int h)
{
    glViewport(0, 0, w, h);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    // 透视投影垂直视角 60°，宽高比随窗口变化，近远裁剪面为 0.1 和 10。网格密度保持 256 × 256。
    gluPerspective(60.0, (double)w / (double)h, 0.1, 10.0);

    windowW = w;
    windowH = h;
}

////////////////////////////////////////////////////////////////////////////////
//! Initialize GL
////////////////////////////////////////////////////////////////////////////////
bool initGL(int *argc, char **argv)
{
    // Create GL context
    glutInit(argc, argv);
    // 请求颜色、深度和双缓冲。GLUT 创建上下文后才能检查扩展和编译着色器。
    glutInitDisplayMode(GLUT_RGBA | GLUT_DOUBLE | GLUT_DEPTH);
    glutInitWindowSize(windowW, windowH);
    glutCreateWindow("CUDA FFT Ocean Simulation");

    // 运行时从 data 下找两个文本文件。它们由 GL 驱动编译，和 nvcc 处理的 oceanFFT_kernel.cu 分开。
    vertShaderPath = sdkFindFilePath("ocean.vert", argv[0]);
    fragShaderPath = sdkFindFilePath("ocean.frag", argv[0]);

    if (vertShaderPath == NULL || fragShaderPath == NULL) {
        fprintf(stderr, "Error unable to find GLSL vertex and fragment shaders!\n");
        exit(EXIT_FAILURE);
    }

    // initialize necessary OpenGL extensions

    if (!isGLVersionSupported(2, 0)) {
        fprintf(stderr, "ERROR: Support for necessary OpenGL extensions missing.");
        fflush(stderr);
        return false;
    }

    if (!areGLExtensionsSupported("GL_ARB_vertex_buffer_object GL_ARB_pixel_buffer_object")) {
        fprintf(stderr, "Error: failed to get minimal extensions for demo\n");
        fprintf(stderr, "This sample requires:\n");
        fprintf(stderr, "  OpenGL version 1.5\n");
        fprintf(stderr, "  GL_ARB_vertex_buffer_object\n");
        fprintf(stderr, "  GL_ARB_pixel_buffer_object\n");
        cleanup();
        exit(EXIT_FAILURE);
    }

    // default initialization
    glClearColor(0.0, 0.0, 0.0, 1.0);
    // 波峰可能遮住更远的海面。开启深度测试后，同一像素取能通过测试的片元。
    glEnable(GL_DEPTH_TEST);

    // load shader
    shaderProg = loadGLSLProgram(vertShaderPath, fragShaderPath);

    SDK_CHECK_ERROR_GL();
    return true;
}

////////////////////////////////////////////////////////////////////////////////
//! Create VBO
////////////////////////////////////////////////////////////////////////////////
void createVBO(GLuint *vbo, int size)
{
    // create buffer object
    glGenBuffers(1, vbo);
    glBindBuffer(GL_ARRAY_BUFFER, *vbo);
    // size 按字节计。数据指针为 0 表示先分配存储，后面再填。GL_DYNAMIC_DRAW 是给 GL 的使用提示。
    glBufferData(GL_ARRAY_BUFFER, size, 0, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    SDK_CHECK_ERROR_GL();
}

////////////////////////////////////////////////////////////////////////////////
//! Delete VBO
////////////////////////////////////////////////////////////////////////////////
void deleteVBO(GLuint *vbo)
{
    glDeleteBuffers(1, vbo);
    *vbo = 0;
}

// create index buffer for rendering quad mesh
void createMeshIndexBuffer(GLuint *id, int w, int h)
{
    // 每对相邻行交替取上下两个顶点，再追加两个索引用于衔接，共有 h−1 组。
    int size = ((w * 2) + 2) * (h - 1) * sizeof(GLuint);

    // create index buffer
    glGenBuffers(1, id);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, *id);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, size, 0, GL_STATIC_DRAW);

    // fill with indices for rendering mesh as triangle strips
    // glMapBuffer 返回 CPU 填写索引的地址。与每帧 cudaGraphicsMapResources 让 GPU 核函数写动态属性分开看。
    GLuint *indices = (GLuint *)glMapBuffer(GL_ELEMENT_ARRAY_BUFFER, GL_WRITE_ONLY);

    if (!indices) {
        return;
    }

    // 前几个索引是 0、256、1、257。滑动取连续三个索引，就能覆盖第一个网格小方格的两个三角形。
    for (int y = 0; y < h - 1; y++) {
        for (int x = 0; x < w; x++) {
            *indices++ = y * w + x;
            *indices++ = (y + 1) * w + x;
        }

        // start new strip with degenerate triangle
        // 第一组结尾为 …255、511、511、256，下一组从 256、512 开始。重复点产生零面积三角形，避免跨行拉出斜面。
        *indices++ = (y + 1) * w + (w - 1);
        *indices++ = (y + 1) * w;
    }

    glUnmapBuffer(GL_ELEMENT_ARRAY_BUFFER);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
}

// create fixed vertex buffer to store mesh vertices
void createMeshPositionVBO(GLuint *id, int w, int h)
{
    createVBO(id, w * h * 4 * sizeof(float));

    glBindBuffer(GL_ARRAY_BUFFER, *id);
    float *pos = (float *)glMapBuffer(GL_ARRAY_BUFFER, GL_WRITE_ONLY);

    if (!pos) {
        return;
    }

    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            // x 随列增加，z 随行增加。两端点都要覆盖，所以用 255 作分母。y 在顶点着色器中替换成实际位移。
            // (129,128) 写入 (约 0.011765, 0, 约 0.003922, 1)，对应一维顶点号 128 × 256 + 129 = 32897。
            float u = x / (float)(w - 1);
            float v = y / (float)(h - 1);
            *pos++  = u * 2.0f - 1.0f;
            *pos++  = 0.0f;
            *pos++  = v * 2.0f - 1.0f;
            *pos++  = 1.0f;
        }
    }

    glUnmapBuffer(GL_ARRAY_BUFFER);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

// Attach shader to a program
int attachShader(GLuint prg, GLenum type, const char *name)
{
    GLuint shader;
    FILE  *fp;
    int    size, compiled;
    char  *src;

    fp = fopen(name, "rb");

    if (!fp) {
        return 0;
    }

    // 以二进制方式读完整个 GLSL 源文件。glShaderSource 显式接收字节数，缓冲区末尾不要求额外的字符串终止符。
    fseek(fp, 0, SEEK_END);
    size = ftell(fp);
    src  = (char *)malloc(size);

    fseek(fp, 0, SEEK_SET);
    fread(src, sizeof(char), size, fp);
    fclose(fp);

    shader = glCreateShader(type);
    glShaderSource(shader, 1, (const char **)&src, (const GLint *)&size);
    // 先逐个阶段编译并检查状态。编译错误看 shader 日志，阶段之间的接口问题还需看链接结果。
    glCompileShader(shader);
    glGetShaderiv(shader, GL_COMPILE_STATUS, (GLint *)&compiled);

    if (!compiled) {
        char log[2048];
        int  len;

        glGetShaderInfoLog(shader, 2048, (GLsizei *)&len, log);
        printf("Info log: %s\n", log);
        glDeleteShader(shader);
        return 0;
    }

    free(src);

    // 附加后标记删除，已附加的着色器在仍被程序引用时保持有效。成功路径已释放 CPU 源码缓冲区。
    glAttachShader(prg, shader);
    glDeleteShader(shader);

    return 1;
}

// Create shader program from vertex shader and fragment shader files
GLuint loadGLSLProgram(const char *vertFileName, const char *fragFileName)
{
    GLint  linked;
    GLuint program;

    // 分别附加顶点和片元着色器，再链接成一个供 display 使用的 program。
    program = glCreateProgram();

    if (!attachShader(program, GL_VERTEX_SHADER, vertFileName)) {
        glDeleteProgram(program);
        fprintf(stderr, "Couldn't attach vertex shader from file %s\n", vertFileName);
        return 0;
    }

    if (!attachShader(program, GL_FRAGMENT_SHADER, fragFileName)) {
        glDeleteProgram(program);
        fprintf(stderr, "Couldn't attach fragment shader from file %s\n", fragFileName);
        return 0;
    }

    // 两个阶段通过同名、同类型的 varying 传递观察空间位置、观察空间法线和世界空间法线。
    glLinkProgram(program);
    glGetProgramiv(program, GL_LINK_STATUS, &linked);

    if (!linked) {
        glDeleteProgram(program);
        char temp[256];
        glGetProgramInfoLog(program, 256, 0, temp);
        fprintf(stderr, "Failed to link program: %s\n", temp);
        return 0;
    }

    return program;
}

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
 * This sample demonstrates two adaptive image denoising techniques:
 * KNN and NLM, based on computation of both geometric and color distance
 * between texels. While both techniques are already implemented in the
 * DirectX SDK using shaders, massively speeded up variation
 * of the latter technique, taking advantage of shared memory, is implemented
 * in addition to DirectX counterparts.
 * See supplied whitepaper for more explanations.
 */

// 阅读路线可从 runImageFilters 开始，先选算法，再看谁提供 d_dst。
// 带 -file 时，main → runAutoTest → runImageFilters → 拷回 CPU 保存一张 PPM。
// 窗口模式下，main 创建资源并注册 GLUT 回调。每次重绘由 displayFunc 映射 PBO、调用同一个
// runImageFilters，再把 PBO 里的像素交给 GL。原图、权重和各中间结果可在同目录 imageDenoising.html 对照。
// OpenGL Graphics includes
#include <helper_gl.h>
#if defined(__APPLE__) || defined(MACOSX)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <GLUT/glut.h>
#else
#include <GL/freeglut.h>
#endif

// CUDA utilities and system includes
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

// Includes
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "imageDenoising.h"

// includes, project
#include <helper_cuda.h>      // includes for cuda error checking and initialization
#include <helper_functions.h> // includes for helper utility functions

const char *sSDKsample = "CUDA ImageDenoising";

// 命令行 -kernel 接受下标 0～3。窗口按键为 1～4，两边依次对应直通、KNN、NLM、NLM2。
const char *filterMode[] = {"Passthrough", "KNN method", "NLM method", "Quick NLM(NLM2) method", NULL};

// Define the files that are to be save and the reference images for validation
const char *sOriginal[] = {"image_passthru.ppm", "image_knn.ppm", "image_nlm.ppm", "image_nlm2.ppm", NULL};

// 本版 runAutoTest 只保存用户指定的输出文件，没有用这张参考表自动逐像素比较。
const char *sReference[] = {"ref_passthru.ppm", "ref_knn.ppm", "ref_nlm.ppm", "ref_nlm2.ppm", NULL};

////////////////////////////////////////////////////////////////////////////////
// Global data handlers and parameters
////////////////////////////////////////////////////////////////////////////////
// OpenGL PBO and texture "names"
GLuint                       gl_PBO, gl_Tex;
struct cudaGraphicsResource *cuda_pbo_resource; // handles OpenGL-CUDA exchange
// Source image on the host side
uchar4 *h_Src;
int     imageW, imageH;
GLuint  shader;

////////////////////////////////////////////////////////////////////////////////
// Main program
////////////////////////////////////////////////////////////////////////////////
int                 g_Kernel = 0;
bool                g_FPS    = false;
bool                g_Diag   = false;
StopWatchInterface *timer    = NULL;

// Algorithms global parameters
const float  noiseStep = 0.025f;
const float  lerpStep  = 0.025f;
// 面板里的噪声参数进入 runImageFilters 后要先取平方的倒数。参数为正时，调大它会减轻
// 同一颜色差异造成的权重衰减。lerpC = 0.2 表示相似项足够多时保留 20% 原色，另一分支保留 80%。
static float knnNoise  = 0.32f;
static float nlmNoise  = 1.45f;
static float lerpC     = 0.2f;

const int frameN       = 24;
int       frameCounter = 0;

#define BUFFER_DATA(i) ((char *)0 + i)

// Auto-Verification Code
const int    frameCheckNumber = 4;
int          fpsCount         = 0; // FPS count for averaging
int          fpsLimit         = 1; // FPS limit for sampling
unsigned int frameCount       = 0;
unsigned int g_TotalErrors    = 0;

int   *pArgc = NULL;
char **pArgv = NULL;

#define MAX_EPSILON_ERROR 5
#define REFRESH_DELAY     10 // ms

void cleanup();

void computeFPS()
{
    frameCount++;
    fpsCount++;

    if (fpsCount == fpsLimit) {
        char  fps[256];
        float ifps = 1.f / (sdkGetAverageTimerValue(&timer) / 1000.f);
        sprintf(fps, "<%s>: %3.1f fps", filterMode[g_Kernel], ifps);

        glutSetWindowTitle(fps);
        fpsCount = 0;

        // fpsLimit = (int)MAX(ifps, 1.f);
        sdkResetTimer(&timer);
    }
}

// 两个入口都把可写的设备地址 d_dst 交给这里。源图只读，始终由 texImage 采样。
// 切换算法仍从同一张带噪图出发。g_Diag 选择红蓝诊断版或正常混色版，直通模式忽略这个开关。
void runImageFilters(TColor *d_dst)
{
    switch (g_Kernel) {
    case 0:
        // 每个线程采样自己的原像素并写回。用于核对读图、坐标、通道顺序和输出流程。
        cuda_Copy(d_dst, imageW, imageH, texImage);
        break;

    case 1:
        if (!g_Diag) {
            // KNN 对一个候选只比一对 RGB，进入 imageDenoising_knn_kernel.cuh 的 cuda_KNN。
            cuda_KNN(d_dst, imageW, imageH, 1.0f / (knnNoise * knnNoise), lerpC, texImage);
        }
        else {
            cuda_KNNdiag(d_dst, imageW, imageH, 1.0f / (knnNoise * knnNoise), lerpC, texImage);
        }

        break;

    case 2:
        if (!g_Diag) {
            // NLM 对一个候选比较两张 7×7 图块。每个输出独立计算 49 个权重，默认 Noise = 1/1.45²。
            cuda_NLM(d_dst, imageW, imageH, 1.0f / (nlmNoise * nlmNoise), lerpC, texImage);
        }
        else {
            cuda_NLMdiag(d_dst, imageW, imageH, 1.0f / (nlmNoise * nlmNoise), lerpC, texImage);
        }

        break;

    case 3:
        if (!g_Diag) {
            // NLM2 在 8×8 块中共同生成 64 项权重。读 imageDenoising_nlm2_kernel.cuh 时先看写表，再看同步后的取色。
            cuda_NLM2(d_dst, imageW, imageH, 1.0f / (nlmNoise * nlmNoise), lerpC, texImage);
        }
        else {
            // 原例诊断版计算单个权重的图块范围与正常版不同。块 (8,28) 会出现分类差异，详见 NLM2diag。
            cuda_NLM2diag(d_dst, imageW, imageH, 1.0f / (nlmNoise * nlmNoise), lerpC, texImage);
        }

        break;
    }

    // 这里检查本次启动是否报告错误。主机返回时 GPU 可能仍在运行，输出何时可用由两个入口分别处理。
    getLastCudaError("Filtering kernel execution failed.\n");
}

// GLUT 重绘回调。一帧的输入是 CUDA 纹理 texImage，暂存结果的是 GL 像素缓冲区 gl_PBO，
// 真正贴到屏幕上的是 GL 纹理 gl_Tex。三个对象分工不同，CUDA 只需要映射中间的 PBO。
void displayFunc(void)
{
    sdkStartTimer(&timer);
    TColor *d_dst = NULL;
    size_t  num_bytes;

    if (frameCounter++ == 0) {
        sdkResetTimer(&timer);
    }

    // 初始化只注册一次，每帧都要映射。1 表示一个资源，末尾 0 表示默认流。
    // 映射会协调此前 GL 对资源的使用和后续 CUDA 工作。映射期间不能同时让 GL 使用这个 PBO。
    checkCudaErrors(cudaGraphicsMapResources(1, &cuda_pbo_resource, 0));
    getLastCudaError("cudaGraphicsMapResources failed");
    // 返回本次映射的设备地址以及可用字节数。320×408 个 TColor 占 522240 字节。
    // d_dst 在本次映射期间有效，下一帧要重新取，不能对它调用 cudaFree。
    checkCudaErrors(cudaGraphicsResourceGetMappedPointer((void **)&d_dst, &num_bytes, cuda_pbo_resource));
    getLastCudaError("cudaGraphicsResourceGetMappedPointer failed");

    // 核函数直接写入本帧 PBO。比如块 (27,27) 的线程 (3,3) 写第 70299 个像素，下标从 0 开始。
    runImageFilters(d_dst);

    // 解除映射与前面的核函数使用同一条流。先前 CUDA 写入完成后，后续 GL 才能使用结果，无须整帧绕回 CPU。
    checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_pbo_resource, 0));

    // Common display code path
    {
        glClear(GL_COLOR_BUFFER_BIT);

        // initOpenGLBuffers 已经绑定 gl_Tex 和 GL_PIXEL_UNPACK_BUFFER_ARB。
        // 最后一个参数 BUFFER_DATA(0) 表示从当前 PBO 的第 0 字节读取。GL_RGBA + GL_UNSIGNED_BYTE
        // 每像素占 4 字节。这里更新既有纹理的第 0 级，起点 (0,0)，宽高为整幅图。
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, imageW, imageH, GL_RGBA, GL_UNSIGNED_BYTE, BUFFER_DATA(0));
        // 三个顶点 (−1,−1)、(3,−1)、(−1,3) 构成一个覆盖视口的大三角形。
        // 顶点对应纹理坐标 (0,0)、(2,0)、(0,2)。裁剪后可见区域 x、y 均在 [−1,1]，
        // 插值得到的 u、v 落在 [0,1]，恰好铺满一张图。这样只需画一个三角形。
        glBegin(GL_TRIANGLES);
        glTexCoord2f(0, 0);
        glVertex2f(-1, -1);
        glTexCoord2f(2, 0);
        glVertex2f(+3, -1);
        glTexCoord2f(0, 2);
        glVertex2f(-1, +3);
        glEnd();
        // glFinish 等待先前的 GL 命令完成。此处帧计时还涉及 CUDA/GL 交接、纹理更新和绘制，与单测核函数耗时不同。
        glFinish();
    }

    if (frameCounter == frameN) {
        frameCounter = 0;

        if (g_FPS) {
            printf("FPS: %3.1f\n", frameN / (sdkGetTimerValue(&timer) * 0.001));
            g_FPS = false;
        }
    }

    // 双缓冲窗口交换前后台缓冲，呈现刚刚在后台缓冲画出的这一帧。
    glutSwapBuffers();
    glutReportErrors();

    sdkStopTimer(&timer);

    computeFPS();
}

void timerEvent(int value)
{
    if (glutGetWindow()) {
        // 计时回调请求重绘并安排下一次回调。REFRESH_DELAY 为 10 毫秒，实际帧率还受滤波与绘制耗时影响。
        glutPostRedisplay();
        glutTimerFunc(REFRESH_DELAY, timerEvent, 0);
    }
}

// 按键回调只改模式或参数。下一次 displayFunc 才根据新状态选择对应核函数。
void keyboard(unsigned char k, int /*x*/, int /*y*/)
{
    switch (k) {
    case 27:
    case 'q':
    case 'Q':
#if defined(__APPLE__) || defined(MACOSX)
        exit(EXIT_SUCCESS);
#else
        glutDestroyWindow(glutGetWindow());
        return;
#endif

    case '1':
        printf("Passthrough.\n");
        g_Kernel = 0;
        break;

    case '2':
        printf("KNN method \n");
        g_Kernel = 1;
        break;

    case '3':
        printf("NLM method\n");
        g_Kernel = 2;
        break;

    case '4':
        printf("Quick NLM(NLM2) method\n");
        g_Kernel = 3;
        break;

    case '*':
        // 这里先打印旧状态对应的文字，下一行才翻转 g_Diag。后续实际模式以翻转后的布尔值为准。
        printf(g_Diag ? "LERP highlighting mode.\n" : "Normal mode.\n");
        g_Diag = !g_Diag;
        break;

    // n/N 同时调整两种噪声参数，步长 0.025。此处没有给它们设下限，要注意传进算法前还会取平方的倒数。
    case 'n':
        printf("Decrease noise level.\n");
        knnNoise -= noiseStep;
        nlmNoise -= noiseStep;
        break;

    case 'N':
        printf("Increase noise level.\n");
        knnNoise += noiseStep;
        nlmNoise += noiseStep;
        break;

    // l/L 改变的是原色混回比例的参数，约束在 [0,1]。按 ? 可查看这三个参数的当前值。
    case 'l':
        printf("Decrease LERP quotient.\n");
        lerpC = MAX(lerpC - lerpStep, 0.0f);
        break;

    case 'L':
        printf("Increase LERP quotient.\n");
        lerpC = MIN(lerpC + lerpStep, 1.0f);
        break;

    case 'f':
    case 'F':
        g_FPS = true;
        break;

    case '?':
        printf("lerpC = %5.5f\n", lerpC);
        printf("knnNoise = %5.5f\n", knnNoise);
        printf("nlmNoise = %5.5f\n", nlmNoise);
        break;
    }
}

int initGL(int *argc, char **argv)
{
    printf("Initializing GLUT...\n");
    glutInit(argc, argv);
    glutInitDisplayMode(GLUT_RGBA | GLUT_DOUBLE);
    glutInitWindowSize(imageW, imageH);
    glutInitWindowPosition(512 - imageW / 2, 384 - imageH / 2);
    glutCreateWindow(argv[0]);
    // 先注册重绘、按键和计时回调。main 准备好图形资源并进入 glutMainLoop 后，GLUT 才会调度它们。
    glutDisplayFunc(displayFunc);
    glutKeyboardFunc(keyboard);
    glutTimerFunc(REFRESH_DELAY, timerEvent, 0);
    printf("OpenGL window created.\n");

#if defined(__APPLE__) || defined(MACOSX)
    atexit(cleanup);
#else
    glutCloseFunc(cleanup);
#endif

    if (!isGLVersionSupported(1, 5)
        || !areGLExtensionsSupported("GL_ARB_vertex_buffer_object GL_ARB_pixel_buffer_object")) {
        fprintf(stderr, "Error: failed to get minimal extensions for demo\n");
        fprintf(stderr, "This sample requires:\n");
        fprintf(stderr, "  OpenGL version 1.5\n");
        fprintf(stderr, "  GL_ARB_vertex_buffer_object\n");
        fprintf(stderr, "  GL_ARB_pixel_buffer_object\n");
        fflush(stderr);
        return false;
    }

    return 0;
}

// shader for displaying floating-point texture
// 这是旧式 ARB 片段程序，TEX 指令对纹理单元 0 的二维纹理采样。图像降噪由前面的 CUDA 完成。
static const char *shader_code = "!!ARBfp1.0\n"
                                 "TEX result.color, fragment.texcoord, texture[0], 2D; \n"
                                 "END";

GLuint compileASMShader(GLenum program_type, const char *code)
{
    GLuint program_id;
    glGenProgramsARB(1, &program_id);
    glBindProgramARB(program_type, program_id);
    glProgramStringARB(program_type, GL_PROGRAM_FORMAT_ASCII_ARB, (GLsizei)strlen(code), (GLubyte *)code);

    GLint error_pos;
    glGetIntegerv(GL_PROGRAM_ERROR_POSITION_ARB, &error_pos);

    if (error_pos != -1) {
        const GLubyte *error_string;
        error_string = glGetString(GL_PROGRAM_ERROR_STRING_ARB);
        fprintf(stderr, "Program error at position: %d\n%s\n", (int)error_pos, error_string);
        return 0;
    }

    return program_id;
}

// GL 上下文创建后执行一次。先创建用于显示的纹理，再创建供 CUDA 写入、供 GL 上传像素的 PBO。
// 两个对象都按原图大小分配。此时还没有执行任何一帧滤波。
void initOpenGLBuffers()
{
    printf("Creating GL texture...\n");
    glEnable(GL_TEXTURE_2D);
    glGenTextures(1, &gl_Tex);
    glBindTexture(GL_TEXTURE_2D, gl_Tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    // 这里先用 CPU 上的 h_Src 建立 RGBA8 纹理。下面绑定 PBO 后，每帧更新改为从缓冲区偏移 0 取数据。
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, imageW, imageH, 0, GL_RGBA, GL_UNSIGNED_BYTE, h_Src);
    printf("Texture created.\n");

    printf("Creating PBO...\n");
    glGenBuffers(1, &gl_PBO);
    // UNPACK 表明此缓冲区作为上传像素的数据源。每像素 4 字节，后面的 glTexSubImage2D 沿用这个绑定。
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, gl_PBO);
    glBufferData(GL_PIXEL_UNPACK_BUFFER_ARB, imageW * imageH * 4, h_Src, GL_STREAM_COPY);
    // While a PBO is registered to CUDA, it can't be used
    // as the destination for OpenGL drawing calls.
    // But in our particular case OpenGL is only used
    // to display the content of the PBO, specified by CUDA kernels,
    // so we need to register/unregister it only once.
    // DEPRECATED: checkCudaErrors(cudaGLRegisterBufferObject(gl_PBO) );
    // 把 GL 的缓冲区名称注册成 CUDA 图形资源句柄。WriteDiscard 表示后续 CUDA 会覆盖整个缓冲区，不需要旧内容。
    checkCudaErrors(cudaGraphicsGLRegisterBuffer(&cuda_pbo_resource, gl_PBO, cudaGraphicsMapFlagsWriteDiscard));
    GLenum gl_error = glGetError();

    if (gl_error != GL_NO_ERROR) {
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
        char tmpStr[512];
        // NOTE: "%s(%i) : " allows Visual Studio to directly jump to the file at
        // the right line when the user double clicks on the error line in the
        // Output pane. Like any compile error.
        sprintf_s(tmpStr, 255, "\n%s(%i) : GL Error : %s\n\n", __FILE__, __LINE__, gluErrorString(gl_error));
        OutputDebugString(tmpStr);
#endif
        fprintf(stderr, "GL Error in file '%s' in line %d :\n", __FILE__, __LINE__);
        fprintf(stderr, "%s\n", gluErrorString(gl_error));
        exit(EXIT_FAILURE);
    }

    printf("PBO created.\n");

    // load shader program
    shader = compileASMShader(GL_FRAGMENT_PROGRAM_ARB, shader_code);
}

// 窗口关闭时释放 CPU 原图、CUDA 数组，注销图形资源。逐帧调用的 Unmap 结束一次映射，Unregister 结束注册关系。
void cleanup()
{
    free(h_Src);
    checkCudaErrors(CUDA_FreeArray());
    checkCudaErrors(cudaGraphicsUnregisterResource(cuda_pbo_resource));

    glDeleteProgramsARB(1, &shader);

    sdkDeleteTimer(&timer);
}

// 适合没有显示器的环境。在构建目录运行 ./imageDenoising -kernel=2 -file=out_nlm.ppm。
// 这里的 filename 指输出文件，输入仍取自下面固定查找的 portrait_noise.bmp。
void runAutoTest(int argc, char **argv, const char *filename, int kernel_param)
{
    printf("[%s] - (automated testing w/ readback)\n", sSDKsample);

    int devID = findCudaDevice(argc, (const char **)argv);

    // First load the image, so we know what the size of the image (imageW and
    // imageH)
    printf("Allocating host and CUDA memory and loading image file...\n");
    const char *image_path = sdkFindFilePath("portrait_noise.bmp", argv[0]);

    if (image_path == NULL) {
        printf("imageDenoisingGL was unable to find and load image file "
               "<portrait_noise.bmp>.\nExiting...\n");
        exit(EXIT_FAILURE);
    }

    // LoadBMPFile 回填 CPU 指针与图像尺寸。CUDA_MallocArray 再把数据拷进 CUDA 数组并创建 texImage。
    LoadBMPFile(&h_Src, &imageW, &imageH, image_path);
    printf("Data init done.\n");

    checkCudaErrors(CUDA_MallocArray(&h_Src, imageW, imageH));

    TColor        *d_dst = NULL;
    unsigned char *h_dst = NULL;
    // 此分支自己申请 d_dst，后面与 cudaFree 配对。h_dst 是接收回读结果的 CPU 缓冲区。
    // 每像素一个 32 位 TColor，单行 1280 字节，共 408 行。
    checkCudaErrors(cudaMalloc((void **)&d_dst, imageW * imageH * sizeof(TColor)));
    h_dst = (unsigned char *)malloc(imageH * imageW * 4);

    {
        g_Kernel = kernel_param;
        printf("[AutoTest]: %s <%s>\n", sSDKsample, filterMode[g_Kernel]);

        runImageFilters(d_dst);

        // 等待设备完成此前工作，随后按连续 RGBA 字节拷回。sdkSavePPM4ub 取其中 RGB 写入 PPM。
        checkCudaErrors(cudaDeviceSynchronize());

        checkCudaErrors(cudaMemcpy(h_dst, d_dst, imageW * imageH * sizeof(TColor), cudaMemcpyDeviceToHost));
        sdkSavePPM4ub(filename, h_dst, imageW, imageH);
    }

    // GPU 已不再读取纹理，释放底层数组。主机两块 malloc 内存和设备输出分别按各自的分配方式释放。
    checkCudaErrors(CUDA_FreeArray());
    free(h_Src);

    checkCudaErrors(cudaFree(d_dst));
    free(h_dst);

    printf("\n[%s] -> Kernel %d, Saved: %s\n", sSDKsample, kernel_param, filename);

    // 此路径没有把输出和 ref_*.ppm 做比较。Saved 表示走到保存流程，想验证结果还需比较实际像素。
    exit(g_TotalErrors == 0 ? EXIT_SUCCESS : EXIT_FAILURE);
}

int main(int argc, char **argv)
{
    char *dump_file = NULL;

#if defined(__linux__)
    setenv("DISPLAY", ":0", 0);
#endif

    pArgc = &argc;
    pArgv = argv;

    printf("%s Starting...\n\n", sSDKsample);

    // 分支由 -file 决定。只指定 -kernel 并不会进入无窗口流程。
    // 指定 -file 但省略 -kernel 时，默认选择 1 即 KNN。runAutoTest 结束时退出，后面的 GLUT 循环不会执行。
    if (checkCmdLineFlag(argc, (const char **)argv, "file")) {
        getCmdLineArgumentString(argc, (const char **)argv, "file", (char **)&dump_file);

        int kernel = 1;

        if (checkCmdLineFlag(argc, (const char **)argv, "kernel")) {
            kernel = getCmdLineArgumentInt(argc, (const char **)argv, "kernel");
        }

        runAutoTest(argc, argv, dump_file, kernel);
    }
    else {
        printf("[%s]\n", sSDKsample);

        // use command-line specified CUDA device, otherwise use device with highest
        // Gflops/s
        if (checkCmdLineFlag(argc, (const char **)argv, "device")) {
            printf("[%s]\n", argv[0]);
            printf("   Does not explicitly support -device=n in OpenGL mode\n");
            printf("   To use -device=n, the sample must be running w/o OpenGL\n\n");
            printf(" > %s -device=n -qatest\n", argv[0]);
            printf("exiting...\n");
            exit(EXIT_SUCCESS);
        }

        // First load the image, so we know what the size of the image (imageW and
        // imageH)
        printf("Allocating host and CUDA memory and loading image file...\n");
        const char *image_path = sdkFindFilePath("portrait_noise.bmp", argv[0]);

        if (image_path == NULL) {
            printf("imageDenoisingGL was unable to find and load image file "
                   "<portrait_noise.bmp>.\nExiting...\n");
            exit(EXIT_FAILURE);
        }

        // 保留 CPU 原图，它既用来填充只读 CUDA 数组，也用来初始化 GL 纹理和 PBO。
        LoadBMPFile(&h_Src, &imageW, &imageH, image_path);
        printf("Data init done.\n");

        // 先建立 GL 上下文，再选择 CUDA 设备并创建两边资源。CUDA 与 GL 互操作需要使用兼容的设备和上下文。
        initGL(&argc, argv);
        findCudaDevice(argc, (const char **)argv);

        checkCudaErrors(CUDA_MallocArray(&h_Src, imageW, imageH));

        initOpenGLBuffers();
    }

    printf("Starting GLUT main loop...\n");
    printf("Press [1] to view noisy image\n");
    printf("Press [2] to view image restored with knn filter\n");
    printf("Press [3] to view image restored with nlm filter\n");
    printf("Press [4] to view image restored with modified nlm filter\n");
    printf("Press [*] to view smooth/edgy areas [RED/BLUE] Ct's when a filter is "
           "active\n");
    printf("Press [f] to print frame rate\n");
    printf("Press [?] to print Noise and Lerp Ct's\n");
    printf("Press [q] to exit\n");

    sdkCreateTimer(&timer);
    sdkStartTimer(&timer);

    // 此后由事件驱动。要跟踪一帧，从 displayFunc → runImageFilters → cuda_* → 核函数，再回到 displayFunc。
    glutMainLoop();
}

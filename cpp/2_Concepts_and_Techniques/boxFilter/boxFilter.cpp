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
  Image box filtering example

  This sample uses CUDA to perform a simple box filter on an image
  and uses OpenGL to display the results.

  It processes rows and columns of the image in parallel.

  The box filter is implemented such that it has a constant cost,
  regardless of the filter width.

  Press '=' to increment the filter radius, '-' to decrease it

  Version 1.1 - modified to process 8-bit RGBA images
*/

/*
 * 主程序复习路线。先看 main 如何按参数选路径，再跟一次 runSingleTest。
 *   loadImageData 读取 teapot1024.ppm，尺寸由文件决定。
 *   initCuda(true) 分配线性缓冲 d_temp，并到 boxFilter_kernel.cu 创建输入纹理。
 *   boxFilterRGBA 启动两次核函数，横向产生中间图，纵向产生最终图。
 *   runSingleTest 把结果拷回主机存盘比图。display 则直接让 CUDA 写已映射的 PBO。
 *
 * 课堂上用来手算的 8×8 浮点数组见 boxFilter_cpu.cpp 和同目录 boxFilter.html。
 * 茶壶图实际走 RGBA 路径，可打开交互图的“warp 访存”看 32 个线程在同一步访问哪里。
 */
// OpenGL Graphics includes
#include <helper_gl.h>
#if defined(__APPLE__) || defined(__MACOSX)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <GLUT/glut.h>
#ifndef glutCloseFunc
#define glutCloseFunc glutWMCloseFunc
#endif
#else
#include <GL/freeglut.h>
#endif

// CUDA utilities and system includes
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

// Helper functions
#include <helper_cuda.h>      // CUDA device initialization helper functions
#include <helper_functions.h> // CUDA SDK Helper functions

#define MAX_EPSILON_ERROR 5.0f
#define REFRESH_DELAY     10 // ms

const static char *sSDKsample = "CUDA Iterative Box Filter";

// Define the files that are to be save and the reference images for validation
const char *sOriginal[] = {"teapot1024_14.ppm", "teapot1024_22.ppm", NULL};

const char *sReference[] = {"ref_14.ppm", "ref_22.ppm", NULL};

// -file 指定用于校验的参考图。程序读取的原始图片一直是下面这张茶壶图。
const char   *image_filename = "teapot1024.ppm";
// 一次迭代包含完整的横向和纵向两步。半径 14 表示每个方向的窗口长度都是 2×14+1=29。
// 若给 29×29 个位置逐项求和，每个中心要考虑 841 项。本例把两个方向分开，各自复用上一个窗口的和。
int           iterations     = 1;
int           filter_radius  = 14;
// 每块 64 个线程，默认图宽和高均为 1024，所以两个方向都是 16 个块。
int           nthreads       = 64;
unsigned int  width, height;
// h_img 在主机，d_temp 在设备。一个 unsigned int 装一个 RGBA8 像素，整张图占 1024×1024×4 字节。
// d_temp 在一轮的两个核函数之间传递结果。跨轮的 d_tempArray 是 .cu 文件里的另一个对象。
unsigned int *h_img  = NULL;
unsigned int *d_temp = NULL;

// pbo 是 GL 的像素缓冲对象名，cuda_pbo_resource 是 CUDA 注册后得到的句柄。
// texid 是要画到窗口上的 GL 纹理，和用于读取原始输入的 CUDA 纹理对象分别管理。
GLuint                       pbo;               // OpenGL pixel buffer object
struct cudaGraphicsResource *cuda_pbo_resource; // handles OpenGL-CUDA exchange
GLuint                       texid;             // Texture
GLuint                       shader;

// timer 记录显示一帧花的时间，kernel_timer 供基准测试统计计算阶段。
StopWatchInterface *timer = NULL, *kernel_timer = NULL;

// Auto-Verification Code
int          fpsCount       = 0; // FPS count for averaging
int          fpsLimit       = 8; // FPS limit for sampling
int          g_Index        = 0;
int          g_nFilterSign  = 1;
float        avgFPS         = 0.0f;
unsigned int frameCount     = 0;
unsigned int g_TotalErrors  = 0;
bool         g_bInteractive = false;

int   *pArgc = NULL;
char **pArgv = NULL;

extern "C" int  runSingleTest(char *ref_file, char *exec_path);
extern "C" int  runBenchmark();
extern "C" void loadImageData(int argc, char **argv);
// computeGold 在 boxFilter_cpu.cpp 里实现单通道对照。当前的 PPM 校验直接使用文件中的参考图。
extern "C" void computeGold(float *id, float *od, int w, int h, int n);

// These are CUDA functions to handle allocation and launching the kernels
// extern "C" 让这里的声明与 .cu 中定义的主机函数使用相同的链接名。核函数的 <<<...>>> 启动放在 .cu 里。
extern "C" void   initTexture(int width, int height, void *pImage, bool useRGBA);
extern "C" void   freeTextures();
extern "C" double boxFilter(float              *d_temp,
                            float              *d_dest,
                            int                 width,
                            int                 height,
                            int                 radius,
                            int                 iterations,
                            int                 nthreads,
                            StopWatchInterface *timer);

// 本例的三个运行入口实际都调用这个 RGBA 版本。第一个指针保存横向结果，第二个指针接收最终图。
// 函数返回值以秒为单位供 runBenchmark 使用，调用者从第二个参数访问图像数据。
extern "C" double boxFilterRGBA(unsigned int       *d_temp,
                                unsigned int       *d_dest,
                                int                 width,
                                int                 height,
                                int                 radius,
                                int                 iterations,
                                int                 nthreads,
                                StopWatchInterface *timer);

// This varies the filter radius, so we can see automatic animation
void varySigma()
{
    // 自动演示时，半径逐帧增大或减小，到 0、64 两端就反向。按 A 可暂停半径变化。
    filter_radius += g_nFilterSign;

    if (filter_radius > 64) {
        filter_radius = 64; // clamp to 64 and then negate sign
        g_nFilterSign = -1;
    }
    else if (filter_radius < 0) {
        filter_radius = 0;
        g_nFilterSign = 1;
    }
}

// Calculate the Frames per second and print in the title bar
void computeFPS()
{
    frameCount++;
    fpsCount++;

    if (fpsCount == fpsLimit) {
        // 平均一帧耗时由毫秒换算为秒，再取倒数。包含映射、滤波、绘制及交换缓冲的主机侧计时。
        avgFPS   = 1.0f / (sdkGetAverageTimerValue(&timer) / 1000.0f);
        fpsCount = 0;
        fpsLimit = (int)MAX(avgFPS, 1.0f);
        sdkResetTimer(&timer);
    }

    char fps[256];
    sprintf(fps,
            "CUDA Rolling Box Filter <Animation=%s> (radius=%d, passes=%d): "
            "%3.1f fps",
            (!g_bInteractive ? "ON" : "OFF"),
            filter_radius,
            iterations,
            avgFPS);
    glutSetWindowTitle(fps);

    // 标题显示刚画完的参数，然后才为下一帧调整半径。g_bInteractive 为 true 时改由键盘控制。
    if (!g_bInteractive) {
        varySigma();
    }
}

// display results using OpenGL
/*
 * 窗口路径复用了 FunctionPointers 的 PBO 交接方式。每帧由 GLUT 回调本函数。
 * 原始 CUDA 纹理 → 横向核函数 → d_temp → 纵向核函数 → 映射的 PBO
 * 解除映射后，OpenGL 从 PBO 更新显示纹理，再把纹理贴到覆盖窗口的四边形上。
 */
void display()
{
    sdkStartTimer(&timer);

    // execute filter, writing results to pbo
    unsigned int *d_result;

    // 映射 1 项注册资源。最后的 0 选默认流，先前提交的 GL 工作要在随后该流的 CUDA 工作开始前完成。
    checkCudaErrors(cudaGraphicsMapResources(1, &cuda_pbo_resource, 0));
    size_t num_bytes;
    // d_result 接收这次映射的设备地址，num_bytes 接收可访问的字节数。映射地址可能逐帧变化。
    // 本帧 CUDA 直接使用这个输出地址，无需先把整张图拷回 CPU。
    checkCudaErrors(cudaGraphicsResourceGetMappedPointer((void **)&d_result, &num_bytes, cuda_pbo_resource));
    // 和自动测试走同一个主机入口。d_temp 跨帧复用，本帧结果写入 PBO 所对应的设备地址。
    boxFilterRGBA(d_temp, d_result, width, height, filter_radius, iterations, nthreads, kernel_timer);

    // 解除映射让后续 GL 操作在默认流此前的工作完成后再访问缓冲。此后不能继续使用旧的
    // d_result，也不能对它调用 cudaFree。PBO 最终由 cleanup 注销并交还给 OpenGL 删除。
    checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_pbo_resource, 0));

    // OpenGL display code path
    {
        glClear(GL_COLOR_BUFFER_BIT);

        // load texture from pbo
        // GL_PIXEL_UNPACK_BUFFER 提供源像素，texid 是要更新的目标纹理。
        // 绑定 PBO 后 glTexSubImage2D 的最后一个 0 表示从缓冲内字节偏移 0 开始读取。
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, pbo);
        glBindTexture(GL_TEXTURE_2D, texid);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, 0);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, 0);

        // fragment program is required to display floating point texture
        // 启用下方 shader_code 定义的片段程序。这里显示的是 RGBA8 纹理，滤波已在 CUDA 中算完。
        glBindProgramARB(GL_FRAGMENT_PROGRAM_ARB, shader);
        glEnable(GL_FRAGMENT_PROGRAM_ARB);
        glDisable(GL_DEPTH_TEST);

        // reshape 把 [0,1]×[0,1] 的顶点范围投影到整个窗口。每次 glTexCoord2f 设置下一顶点的 UV，
        // 所以左下角 (0,0) 对应 UV (0,0)，右上角 (1,1) 对应 UV (1,1)。
        glBegin(GL_QUADS);
        {
            glTexCoord2f(0.0f, 0.0f);
            glVertex2f(0.0f, 0.0f);
            glTexCoord2f(1.0f, 0.0f);
            glVertex2f(1.0f, 0.0f);
            glTexCoord2f(1.0f, 1.0f);
            glVertex2f(1.0f, 1.0f);
            glTexCoord2f(0.0f, 1.0f);
            glVertex2f(0.0f, 1.0f);
        }
        glEnd();
        glBindTexture(GL_TEXTURE_2D, 0);
        glDisable(GL_FRAGMENT_PROGRAM_ARB);
    }

    // 双缓冲交换前后台画面，再结束这帧的计时。
    glutSwapBuffers();
    glutReportErrors();

    sdkStopTimer(&timer);

    computeFPS();
}

// Keyboard callback function for OpenGL (GLUT)
// A 切换自动与手动。+ / - 控制一轮中每个方向的半径，] / [ 控制做几轮完整滤波。
void keyboard(unsigned char key, int /*x*/, int /*y*/)
{
    switch (key) {
    case 27:
#if defined(__APPLE__) || defined(MACOSX)
        exit(EXIT_SUCCESS);
#else
        glutDestroyWindow(glutGetWindow());
        return;
#endif
        break;

    case 'a':
    case 'A':
        g_bInteractive = !g_bInteractive;
        printf("> Animation is %s\n", !g_bInteractive ? "ON" : "OFF");
        break;

    case '=':
    case '+':
        // 这里仅按图像宽高限制半径。纵向核函数手动处理顶边，会访问第 2*r 行，
        // 因此还要满足 2*r < height。默认值与自动动画的 0～64 范围都满足这个条件。
        if (filter_radius < (int)width - 1 && filter_radius < (int)height - 1) {
            filter_radius++;
        }

        break;

    case '-':
        if (filter_radius > 1) {
            filter_radius--;
        }

        break;

    case ']':
        // 切到多轮时可对照 boxFilterRGBA 中的首轮选图条件，原例在本机可能直接出现全黑图像。
        iterations++;
        break;

    case '[':
        if (iterations > 1) {
            iterations--;
        }

        break;

    default:
        break;
    }

    printf("radius = %d, iterations = %d\n", filter_radius, iterations);
}

// Timer Event so we can refresh the display
void timerEvent(int value)
{
    if (glutGetWindow()) {
        // 请求下一次重绘，再登记一次定时器。REFRESH_DELAY 是回调请求间隔，不能据此保证固定帧率。
        glutPostRedisplay();
        glutTimerFunc(REFRESH_DELAY, timerEvent, 0);
    }
}

// Resizing the window
void reshape(int x, int y)
{
    // 改窗口只改变显示区域，滤波用的 width、height 仍由原图决定。
    glViewport(0, 0, x, y);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0.0, 1.0, 0.0, 1.0, 0.0, 1.0);
}

void initCuda(bool useRGBA)
{
    // 这里单独分配 4 MiB 连续显存，专门给横向核函数写、纵向核函数读。
    checkCudaErrors(cudaMalloc((void **)&d_temp, (width * height * sizeof(unsigned int))));

    // Refer to boxFilter_kernel.cu for implementation
    // 接着到 .cu，把主机 h_img 上传到 d_array，并创建引用数组的纹理对象。三个入口传入的 useRGBA 都为 true。
    initTexture(width, height, h_img, useRGBA);

    sdkCreateTimer(&timer);
    sdkCreateTimer(&kernel_timer);
}

void cleanup()
{
    sdkDeleteTimer(&timer);
    sdkDeleteTimer(&kernel_timer);

    // 窗口退出时，主机图像用 free，线性显存用 cudaFree。下面的 freeTextures 另行清理纹理对象和 CUDA 数组。
    if (h_img) {
        free(h_img);
        h_img = NULL;
    }

    if (d_temp) {
        cudaFree(d_temp);
        d_temp = NULL;
    }

    // Refer to boxFilter_kernel.cu for implementation
    freeTextures();

    // 先注销互操作资源，再由 GL 删除缓冲、纹理和片段程序。无窗口路径直接退出，不进入这段窗口回调。
    cudaGraphicsUnregisterResource(cuda_pbo_resource);

    glDeleteBuffers(1, &pbo);
    glDeleteTextures(1, &texid);
    glDeleteProgramsARB(1, &shader);
}

// shader for displaying floating-point texture
// 这是早期的 ARB 片段程序文本。TEX 用当前片段的纹理坐标采样第 0 个纹理单元，把结果作为颜色输出。
static const char *shader_code = "!!ARBfp1.0\n"
                                 "TEX result.color, fragment.texcoord, texture[0], 2D; \n"
                                 "END";

GLuint compileASMShader(GLenum program_type, const char *code)
{
    GLuint program_id;
    glGenProgramsARB(1, &program_id);
    glBindProgramARB(program_type, program_id);
    // 把文本提交给 GL，随后检查错误位置。-1 表示没有报告程序字符串错误。
    glProgramStringARB(program_type, GL_PROGRAM_FORMAT_ASCII_ARB, (GLsizei)strlen(code), (GLubyte *)code);

    GLint error_pos;
    glGetIntegerv(GL_PROGRAM_ERROR_POSITION_ARB, &error_pos);

    if (error_pos != -1) {
        const GLubyte *error_string;
        error_string = glGetString(GL_PROGRAM_ERROR_STRING_ARB);
        printf("Program error at position: %d\n%s\n", (int)error_pos, error_string);
        return 0;
    }

    return program_id;
}

// This is where we create the OpenGL PBOs, FBOs, and texture resources
void initGLResources()
{
    // create pixel buffer object
    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, pbo);
    // 每个像素四个 GLubyte，PBO 的容量与整幅图匹配。传 h_img 提供初始值，CUDA 每帧覆盖输出。
    glBufferData(GL_PIXEL_UNPACK_BUFFER_ARB, width * height * sizeof(GLubyte) * 4, h_img, GL_STREAM_DRAW_ARB);

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, 0);

    // 初始化时注册一次。WriteDiscard 表示 CUDA 会写满缓冲，无需保留上次内容。读取原图另走输入纹理。
    checkCudaErrors(cudaGraphicsGLRegisterBuffer(&cuda_pbo_resource, pbo, cudaGraphicsMapFlagsWriteDiscard));

    // create texture for display
    glGenTextures(1, &texid);
    glBindTexture(GL_TEXTURE_2D, texid);
    // PBO 先前已经解绑，此时最后一个 NULL 仅分配 RGBA8 存储。显示时按 GL_NEAREST 采样。
    // 这里的 GL 采样设置和 CUDA 计算时使用的 cudaFilterModeLinear 相互独立。
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glBindTexture(GL_TEXTURE_2D, 0);

    // load shader program
    shader = compileASMShader(GL_FRAGMENT_PROGRAM_ARB, shader_code);
}

void initGL(int *argc, char **argv)
{
    // initialize GLUT
    glutInit(argc, argv);
    glutInitDisplayMode(GLUT_RGBA | GLUT_DOUBLE);
    // 初始窗口 768×768，原图仍有 1024×1024 个像素。下面登记函数指针，事件循环开始后再执行各回调。
    glutInitWindowSize(768, 768);
    glutCreateWindow("CUDA Rolling Box Filter");
    glutDisplayFunc(display);

    glutKeyboardFunc(keyboard);
    glutReshapeFunc(reshape);
    glutTimerFunc(REFRESH_DELAY, timerEvent, 0);

    if (!isGLVersionSupported(2, 0)
        || !areGLExtensionsSupported("GL_ARB_vertex_buffer_object GL_ARB_pixel_buffer_object")) {
        printf("Error: failed to get minimal extensions for demo\n");
        printf("This sample requires:\n");
        printf("  OpenGL version 2.0\n");
        printf("  GL_ARB_vertex_buffer_object\n");
        printf("  GL_ARB_pixel_buffer_object\n");
        exit(EXIT_FAILURE);
    }
}

////////////////////////////////////////////////////////////////////////////////
//! Run a simple benchmark test for CUDA
////////////////////////////////////////////////////////////////////////////////
// 性能测试只统计运行时间，没有回读图像验证。要检查图像内容，跟到下面的 runSingleTest。
int runBenchmark()
{
    printf("[runBenchmark]: [%s]\n", sSDKsample);

    initCuda(true);

    unsigned int *d_result;
    checkCudaErrors(cudaMalloc((void **)&d_result, width * height * sizeof(unsigned int)));

    // warm-up
    // 注意这里及计时循环都把 d_temp 同时传给两个指针形参。虽然上面分配了 d_result，
    // 基准测试并未用它接收输出。纵向滑动会覆盖后面还需移出的值，不能拿这条路径的图像当正确性依据。
    boxFilterRGBA(d_temp, d_temp, width, height, filter_radius, iterations, nthreads, kernel_timer);
    checkCudaErrors(cudaDeviceSynchronize());

    // 预热完成后启动主机计时器。boxFilterRGBA 在每次计算前重置这个运行中的计时器并读取耗时。
    sdkStartTimer(&kernel_timer);
    // Start round-trip timer and process iCycles loops on the GPU
    // 强制每次调用做一轮横向加纵向。iCycles=150 表示独立计时 150 次，
    // 每次从原始纹理开始读取。和用上一轮的结果继续滤波 150 次含义不同。
    iterations                = 1; // standard 1-pass filtering
    const int iCycles         = 150;
    double    dProcessingTime = 0.0;
    printf("\nRunning BoxFilterGPU for %d cycles...\n\n", iCycles);

    for (int i = 0; i < iCycles; i++) {
        dProcessingTime +=
            boxFilterRGBA(d_temp, d_temp, width, height, filter_radius, iterations, nthreads, kernel_timer);
    }

    // check if kernel execution generated an error and sync host
    getLastCudaError("Error: boxFilterRGBA Kernel execution FAILED");
    checkCudaErrors(cudaDeviceSynchronize());
    sdkStopTimer(&kernel_timer);

    // Get average computation time
    // dProcessingTime 先累加函数返回的秒数，再除以 150 得到平均一次完整滤波的秒数。
    dProcessingTime /= (double)iCycles;

    // log testname, throughput, timing and config info to sample and master logs
    // width×height 是一张图的输出像素数。乘 1e-6 再除以平均秒数，得到每秒百万个输出像素。
    // 例如一次耗时 0.002 秒，1024×1024 对应约 524.29 MPixels/s。这里是换算示例。
    printf("boxFilter-texture, Throughput = %.4f M RGBA Pixels/s, Time = %.5f s, "
           "Size = %u RGBA Pixels, NumDevsUsed = %u, Workgroup = %u\n",
           (1.0e-6 * width * height) / dProcessingTime,
           dProcessingTime,
           (width * height),
           1,
           nthreads);
    printf("\n");

    return 0;
}

// This test specifies a single test (where you specify radius and/or
// iterations)
/*
 * 无窗口校验的入口。想复习真实的数据流，先沿这条路径跟踪一张图。
 * 以 -radius=14 -passes=1 -file=data/ref_14.ppm 为例。
 *   主机原图 h_img → CUDA 数组 → 横向读取纹理，写 d_temp
 *   纵向读 d_temp → 写 d_result → 拷回主机 h_result → 保存 teapot1024_14.ppm
 * 用相同参数的参考图校验。附带的 ref_14.ppm 和 ref_22.ppm 分别对应两个半径的单轮结果。
 */
int runSingleTest(char *ref_file, char *exec_path)
{
    int  nTotalErrors = 0;
    char dump_file[256];

    printf("[runSingleTest]: [%s]\n", sSDKsample);

    // 先分配 d_temp 和纹理资源。这里没有 GL 窗口，因此需要自己另外分配最终输出显存。
    initCuda(true);

    unsigned int *d_result;
    // h_result 和 d_result 各占 4 MiB，前者由 CPU 使用，后者由 GPU 写入。
    unsigned int *h_result = (unsigned int *)malloc(width * height * sizeof(unsigned int));
    checkCudaErrors(cudaMalloc((void **)&d_result, width * height * sizeof(unsigned int)));

    // run the sample radius
    {
        printf("%s (radius=%d) (passes=%d) ", sSDKsample, filter_radius, iterations);
        // 进入 .cu 时 d_result 对应形参 d_dest。以 (782,132) 为例，数组下标为 132×1024+782=135950。
        // 单轮、半径 14 时，原图 RGB (135,126,90)，横向输出 (134,127,93)，纵向结果 (105,100,73)。
        boxFilterRGBA(d_temp, d_result, width, height, filter_radius, iterations, nthreads, kernel_timer);

        // check if kernel execution generated an error
        // 检查启动状态，并等待先前的设备工作完成。boxFilterRGBA 内部也在每轮纵向计算后同步。
        getLastCudaError("Error: boxFilterRGBA Kernel execution FAILED");
        checkCudaErrors(cudaDeviceSynchronize());

        // readback the results to system memory
        // 按整幅图的字节数从设备复制到主机。接下来保存和比较使用的都是主机数据。
        cudaMemcpy((unsigned char *)h_result,
                   (unsigned char *)d_result,
                   width * height * sizeof(unsigned int),
                   cudaMemcpyDeviceToHost);

        // 输出文件名只包含半径，同半径不同轮数会写到同名文件。做多轮对照时需要区分各轮输出。
        sprintf(dump_file, "teapot1024_%02d.ppm", filter_radius);

        sdkSavePPM4ub((const char *)dump_file, (unsigned char *)h_result, width, height);

        // sdkComparePPM 按误差容限判断。样例打印 Image is Matching 只说明通过阈值检查。
        // 额外逐字节比较也确认了半径 14 和 22 的单轮输出与各自的参考图完全一致。
        if (!sdkComparePPM(dump_file, sdkFindFilePath(ref_file, exec_path), MAX_EPSILON_ERROR, 0.15f, false)) {
            printf("Image is Different ");
            nTotalErrors++;
        }
        else {
            printf("Image is Matching ");
        }

        printf(" <%s>\n", ref_file);
    }
    printf("\n");

    // 本函数分配的一对结果缓冲在这里分别释放，返回错误计数交给 main 决定退出状态。
    free(h_result);
    checkCudaErrors(cudaFree(d_result));

    return nTotalErrors;
}

void loadImageData(int argc, char **argv)
{
    // load image (needed so we can get the width and height before we create the
    // window
    char *image_path = NULL;

    if (argc >= 1) {
        // 利用可执行文件路径查找随构建复制的 data/teapot1024.ppm，-file 选项只影响后面的参考图。
        image_path = sdkFindFilePath(image_filename, argv[0]);
    }

    if (image_path == 0) {
        printf("Error finding image file '%s'\n", image_filename);
        exit(EXIT_FAILURE);
    }

    // 把 PPM 装进四字节像素缓冲 h_img，同时得到文件的真实宽高。每个颜色通道占一个字节。
    sdkLoadPPM4(image_path, (unsigned char **)&h_img, &width, &height);

    if (!h_img) {
        printf("Error opening file '%s'\n", image_path);
        exit(EXIT_FAILURE);
    }

    printf("Loaded '%s', %d x %d pixels\n", image_path, width, height);
}

void printHelp()
{
    printf("boxFilter usage\n");
    printf("    -threads=n (specify the # of of threads to use)\n");
    printf("    -radius=n  (specify the filter radius n to use)\n");
    printf("    -passes=n  (specify the number of passes n to use)\n");
    printf("    -file=name (specify reference file for comparison)\n");
}

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
// 先看分支条件。-benchmark 优先，其次是带 -radius 或 -passes 的无窗口校验，其余进入 GL 演示。
int main(int argc, char **argv)
{
    int   devID    = 0;
    char *ref_file = NULL;

#if defined(__linux__)
    setenv("DISPLAY", ":0", 0);
#endif

    pArgc = &argc;
    pArgv = argv;

    // start logs
    printf("%s Starting...\n\n", argv[0]);

    if (checkCmdLineFlag(argc, (const char **)argv, "help")) {
        printHelp();
        exit(EXIT_SUCCESS);
    }

    // use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    if (argc > 1) {
        // -threads 控制每个块的线程数。当前启动代码用整数除法计算网格，
        // 因此线程数应为合法正值并整除图宽和图高。默认 1024/64=16 个块。
        if (checkCmdLineFlag(argc, (const char **)argv, "threads")) {
            nthreads = getCmdLineArgumentInt(argc, (const char **)argv, "threads");
        }

        // -radius 改变横向和纵向各自的采样半径。-passes 控制完整二维滤波次数。
        if (checkCmdLineFlag(argc, (const char **)argv, "radius")) {
            filter_radius = getCmdLineArgumentInt(argc, (const char **)argv, "radius");
        }

        if (checkCmdLineFlag(argc, (const char **)argv, "passes")) {
            iterations = getCmdLineArgumentInt(argc, (const char **)argv, "passes");
        }

        if (checkCmdLineFlag(argc, (const char **)argv, "file")) {
            getCmdLineArgumentString(argc, (const char **)argv, "file", (char **)&ref_file);
        }
    }

    // load image to process
    // 先读原图获得宽高，再选 CUDA 设备。三条路径都通过 initCuda(true) 使用 RGBA 版本。
    loadImageData(argc, argv);
    devID = findCudaDevice(argc, (const char **)argv);

    if (checkCmdLineFlag(argc, (const char **)argv, "benchmark")) {
        // This is a separate mode of the sample, where we are benchmark the kernels
        // for performance
        // Running CUDA kernels (boxfilter) in Benchmarking mode
        g_TotalErrors += runBenchmark();
        exit(g_TotalErrors == 0 ? EXIT_SUCCESS : EXIT_FAILURE);
    }
    // 只写 -file 不会进入校验分支。请同时指定半径或轮数，并提供匹配的参考图。
    else if (checkCmdLineFlag(argc, (const char **)argv, "radius")
             || checkCmdLineFlag(argc, (const char **)argv, "passes")) {
        // This overrides the default mode.  Users can specify the radius used by
        // the filter kernel
        g_TotalErrors += runSingleTest(ref_file, argv[0]);
        exit(g_TotalErrors == 0 ? EXIT_SUCCESS : EXIT_FAILURE);
    }
    else {
        // Default mode running with OpenGL visualization and in automatic mode
        // the output automatically changes animation
        printf("\n");

        // 先创建 GL 上下文，再准备 CUDA 输入和 GL 输出资源。注册 PBO 时对象必须已经创建。
        initGL(&argc, argv);

        initCuda(true);
        initGLResources();

// sets the callback function so it will call cleanup upon exit
#if defined(__APPLE__) || defined(MACOSX)
        atexit(cleanup);
#else
        glutCloseFunc(cleanup);
#endif

        printf("Running Standard Demonstration with GLUT loop...\n\n");
        printf("Press '+' and '-' to change filter width\n"
               "Press ']' and '[' to change number of iterations\n"
               "Press 'a' or  'A' to change animation ON/OFF\n\n");

        // Main OpenGL loop that will run visualization for every vsync
        // GLUT 按事件调用 display、keyboard、reshape 和 timerEvent，关窗时再走 cleanup。
        glutMainLoop();
    }
}

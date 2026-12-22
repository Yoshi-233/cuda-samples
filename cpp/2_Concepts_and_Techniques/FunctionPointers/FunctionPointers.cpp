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
 * 复习时可以沿两条路径读这两个文件，像素坐标从 0 开始。
 *
 * 1. 先看数据如何准备。main → loadDefaultImage → initializeData
 *    在 FunctionPointers_kernels.cu 里，setupTexture 负责输入图，
 *    setupFunctionTables 准备 GPU 可以调用的函数。两者都只需在这里做一次。
 *
 * 2. 再选一条输出路径。带 -file 进入 runAutoTest，结果在 d_result 里，拷回 CPU 比图。
 *    不带参数进入 GLUT 事件循环。keyboard 改模式和函数编号，display 按当前状态画一帧。
 *    输出写进 OpenGL 的像素缓冲对象 PBO，随后 OpenGL 从 PBO 更新自己的显示纹理。
 *
 * 两条路径都调用同一个 sobelFilter。想只看 CUDA 算法，可以先跟 runAutoTest，
 * 再到 .cu 看 sobelFilter → SobelTex → ComputeSobel / ComputeBox → 可选的 Threshold。
 * 配合同目录 FunctionPointers.html，选 (391, 66) 再按 P、B，观察结果如何从 200 变为 255、0。
 */
// OpenGL Graphics includes
#include <helper_gl.h>
#if defined(__APPLE__) || defined(MACOSX)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <GLUT/glut.h>
#ifndef glutCloseFunc
#define glutCloseFunc glutWMCloseFunc
#endif
#else
#include <GL/freeglut.h>
#endif

// Includes
#include <cuda_gl_interop.h>  // CUDA OpenGL interop
#include <cuda_runtime.h>     // CUDA Runtime
#include <helper_cuda.h>      // includes for CUDA initialization and error checking
#include <helper_functions.h> // helper functions for timing, string parsing
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "FunctionPointers_kernels.h"

#define EXIT_WAIVED 2

//
// Cuda example code that implements the Sobel edge detection
// filter. This code works for 8-bit monochrome images.
//
// Use the '-' and '=' keys to change the scale factor.
//
// Other keys:
// I: display image
// T: display Sobel Edge Detection (computed solely with texture)
// S: display Sobel Edge Detection (computed with texture and shared memory)

void cleanup(void);
void initializeData(char *file);

#define MAX_EPSILON_ERROR 5.0f

static const char *sSDKsample = "CUDA Function Pointers (SobelFilter)";

// 标题只显示核函数的取数方式。按 B 切换到均值后，标题中的 Sobel 字样仍会保留。
const char *filterMode[] = {"No Filtering", "Sobel Texture", "Sobel SMEM+Texture", NULL};

static int wWidth   = 512; // Window width
static int wHeight  = 512; // Window height
static int imWidth  = 0;   // Image width
static int imHeight = 0;   // Image height
// 初始组合 (0, 1) 为 Sobel + 跳过阈值。blockOp 里的 block 指周围 3×3 的像素邻域。
// 它和稍后启动核函数时决定多少线程一组的 CUDA thread block 是两个概念。
static int blockOp  = 0;
static int pointOp  = 1;

// Code to handle Auto verification
const int           frameCheckNumber = 4;
int                 fpsCount         = 0; // FPS count for averaging
int                 fpsLimit         = 8; // FPS limit for sampling
unsigned int        frameCount       = 0;
StopWatchInterface *timer            = NULL;
unsigned int        g_Bpp;

int g_TotalErrors = 0;

int   *pArgc = NULL;
char **pArgv = NULL;

bool g_bQAReadback = false;

// Display Data
// 同一个输出缓冲区有两种标识。pbo_buffer 是 GL 对象名，cuda_pbo_resource 是注册后得到的
// CUDA 互操作句柄。真正传给核函数的可写地址 data，要等每一帧映射完成后才能取到。
static GLuint                pbo_buffer = 0;    // Front and back CA buffers
struct cudaGraphicsResource *cuda_pbo_resource; // CUDA Graphics Resource (to transfer PBO)

// 还要分清两张纹理。.cu 的 tex 用来读原始茶壶图，这里的 texid 用来画滤波结果。
// pixels 是加载文件用的主机内存，显示时不会把每帧的结果经由 pixels 再传回 GPU。
static GLuint         texid      = 0;    // Texture for display
unsigned char        *pixels     = NULL; // Image pixel data on the host
float                 imageScale = 1.f;  // Image exposure
// 全局变量按零初始化，对应 SOBELDISPLAY_IMAGE。刚打开窗口先显示原图，按 T 或 S 开始滤波。
enum SobelDisplayMode g_SobelDisplayMode;

#define OFFSET(i)     ((char *)NULL + (i))
#define MAX(a, b)     ((a > b) ? a : b)
#define REFRESH_DELAY 10 // ms

void computeFPS()
{
    frameCount++;
    fpsCount++;

    if (fpsCount == fpsLimit) {
        char  fps[256];
        // 计时覆盖 display 的映射、滤波、绘制及交换缓冲等主机侧耗时。平均毫秒数除以 1000
        // 得到每帧秒数，取倒数换算成 FPS。例如 20 ms 对应约 50 FPS，不能拿它当纯核函数耗时。
        float ifps = 1.f / (sdkGetAverageTimerValue(&timer) / 1000.f);
        sprintf(fps, "FunctionPointers [CUDA Edge Detection] (%s): %3.1f fps", filterMode[g_SobelDisplayMode], ifps);

        glutSetWindowTitle(fps);
        fpsCount = 0;

        fpsLimit = (int)MAX(ifps, 1.f);
        sdkResetTimer(&timer);
    }
}

// This is the normal display path
/*
 * 跟一帧的数据流。初始化时注册过一次 pbo_buffer，下面每帧只映射、使用、解除映射。
 * CUDA 输入      tex → 只读的原图数组，按键改变计算方式，原图保留。
 * CUDA 输出      data → 本次映射的 PBO，默认灰度图每行 512 字节。
 * OpenGL 显示    PBO → glTexSubImage2D 更新 texid → 采样 texid 画四边形。
 * 因此连续按 B、P 时，每帧都是从原图重新算，上一帧的结果不会作为下一帧的输入。
 */
void display(void)
{
    sdkStartTimer(&timer);

    // Sobel operation
    Pixel *data = NULL;

    // map PBO to get CUDA device pointer
    // 1 表示映射一项资源，第二个参数指向这项句柄，最后的 0 表示默认流。
    // 映射前已提交的 GL 工作完成后，此流中随后提交的 CUDA 工作才能开始。
    // 从映射到解除映射期间，GL 不能再同时访问这个 PBO。
    checkCudaErrors(cudaGraphicsMapResources(1, &cuda_pbo_resource, 0));
    size_t num_bytes;
    // 这个 API 返回 cudaError_t，checkCudaErrors 检查调用状态。真正要用的两个值由参数带回。
    // &data 让 API 把设备首地址写进本地的 Pixel * 变量，(void **) 对应接口要求的输出类型。
    // &num_bytes 接收本次可访问的字节数。默认 PBO 申请了 512 × 512 × 1 = 262144 字节。
    // 这里只是查询当前映射的地址和范围，没有把图像拷贝到 CPU。下一次映射的地址可能改变。
    checkCudaErrors(cudaGraphicsResourceGetMappedPointer((void **)&data, &num_bytes, cuda_pbo_resource));
    // printf("CUDA mapped PBO: May access %ld bytes\n", num_bytes);

    // 以 T 模式为例，data 作为 .cu 中的 odata 传给 SobelTex。块 66 的线程 7 第二次循环
    // 把灰度值写到 data[66 * 512 + 391]，相对于 PBO 起点的偏移为 34183 字节。
    sobelFilter(data, imWidth, imHeight, g_SobelDisplayMode, imageScale, blockOp, pointOp);
    // sobelFilter 在默认流启动核函数。解除映射保证同一流中已提交的 CUDA 工作完成后，
    // 后续 GL 操作才开始。到这里 data 的使用期结束，不能缓存给下一帧，也不用 cudaFree(data)。
    // 如果以后将核函数移到独立流，要让映射、写入和解除映射在该流中有序，或另建事件依赖。
    checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_pbo_resource, 0));

    glClear(GL_COLOR_BUFFER_BIT);

    // 先选目标纹理 texid，再绑定提供像素的 GL_PIXEL_UNPACK_BUFFER。
    // 此时 OFFSET(0) 是 PBO 内的字节偏移 0。更新 mip 第 0 层，从纹理 (0, 0) 起覆盖整幅图。
    // GL_LUMINANCE + GL_UNSIGNED_BYTE 对应每像素一个灰度字节。解绑只改变绑定状态，PBO 仍在。
    glBindTexture(GL_TEXTURE_2D, texid);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo_buffer);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, imWidth, imHeight, GL_LUMINANCE, GL_UNSIGNED_BYTE, OFFSET(0));
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    // 这里的 GL_LINEAR 只控制画面缩放时怎样采样显示纹理。CUDA 计算时的采样方式由
    // setupTexture 里的 cudaTextureDesc 决定，两份状态彼此独立。
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_TEXTURE_2D);
    glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);

    // reshape 将 [0,1] × [0,1] 的顶点范围映射到整个视口。旧式立即模式下，glVertex
    // 提交顶点时取当时的纹理坐标。注意本例的书写顺序，第一行 glVertex 沿用之前的状态，
    // 后面的 glTexCoord2f(0, 0) 才给下一个 glVertex2f(0, 1) 设置 UV。
    glBegin(GL_QUADS);
    glVertex2f(0, 0);
    glTexCoord2f(0, 0);
    glVertex2f(0, 1);
    glTexCoord2f(1, 0);
    glVertex2f(1, 1);
    glTexCoord2f(1, 1);
    glVertex2f(1, 0);
    glTexCoord2f(0, 1);
    glEnd();
    glBindTexture(GL_TEXTURE_2D, 0);

    // 窗口使用双缓冲。上面画到后台缓冲，交换后才能在窗口里看到这一帧。
    glutSwapBuffers();

    sdkStopTimer(&timer);
    computeFPS();
}

void timerEvent(int value)
{
    if (glutGetWindow()) {
        // 请求 GLUT 在事件循环中重绘，再预约一次定时器。10 ms 是回调间隔请求，实际帧率还取决于绘制耗时。
        glutPostRedisplay();
        glutTimerFunc(REFRESH_DELAY, timerEvent, 0);
    }
}

/*
 * 键盘回调在 CPU 上运行，只修改下一帧会读取的状态。以下按启动后的顺序连续按键，
 * 取 teapot512.pgm 的 (391, 66)，保持 imageScale = 1，数值是写入 PBO 的灰度。
 *
 * 按键     mode      blockOp     pointOp     计算                         灰度
 * I        原图         0           1        直接取中心像素                 54
 * T        纹理         0           1        Sobel，跳过阈值              200
 * P        纹理         0           0        Sobel，200 > 150             255
 * B        纹理         1           0        均值，38 <= 150                0
 * P        纹理         1           1        均值，跳过阈值                 38
 * S        共享内存     1           1        改变取数方式，仍算均值          38
 *
 * I、T、S 只改核函数。回到 I 会绕过滤波，之前的 B、P 选择仍保留。
 */
void keyboard(unsigned char key, int /*x*/, int /*y*/)
{
    char temp[256];

    switch (key) {
    case 27:
#if defined(__APPLE__) || defined(MACOSX)
        exit(EXIT_SUCCESS);
#else
        glutDestroyWindow(glutGetWindow());
        return;
#endif
        break;

    // 缩放发生在比较阈值之前。例如 Sobel 强度 200 乘 0.5 后得到 100，再开阈值就会输出黑色。
    case '-':
        imageScale -= 0.1f;
        printf("brightness = %4.2f\n", imageScale);
        break;

    case '=':
        imageScale += 0.1f;
        printf("brightness = %4.2f\n", imageScale);
        break;

    case 'i':
    case 'I':
        g_SobelDisplayMode = SOBELDISPLAY_IMAGE;
        sprintf(temp, "Function Pointers [CUDA Edge Detection] (%s)", filterMode[g_SobelDisplayMode]);
        glutSetWindowTitle(temp);
        break;

    case 's':
    case 'S':
        g_SobelDisplayMode = SOBELDISPLAY_SOBELSHARED;
        sprintf(temp, "Function Pointers [CUDA Edge Detection] (%s)", filterMode[g_SobelDisplayMode]);
        glutSetWindowTitle(temp);
        break;

    case 't':
    case 'T':
        g_SobelDisplayMode = SOBELDISPLAY_SOBELTEX;
        sprintf(temp, "Function Pointers [CUDA Edge Detection] (%s)", filterMode[g_SobelDisplayMode]);
        glutSetWindowTitle(temp);
        break;

    // 两个选择各有 2 项，所以加 1 再取模就能来回切换。B 改 GPU 查表所用的整数下标。
    case 'b':
    case 'B':
        blockOp = (blockOp + 1) % LAST_BLOCK_FILTER;
        break;

    // P 改主机表下标。下一帧 sobelFilter 在 CPU 上取出 Threshold 的设备地址或空指针。
    case 'p':
    case 'P':
        pointOp = (pointOp + 1) % LAST_POINT_FILTER;
        break;

    default:
        break;
    }
}

void reshape(int x, int y)
{
    // 窗口尺寸决定 viewport，原图尺寸 imWidth / imHeight 仍由文件决定。拖大窗口不会增加 CUDA 的工作量。
    glViewport(0, 0, x, y);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, 1, 0, 1, 0, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

void cleanup(void)
{
    // 关闭窗口时先注销 CUDA 对 PBO 的注册，再由 GL 删除 PBO 和显示纹理。
    // deleteTexture 对应另一路输入，清理 .cu 中的 CUDA 数组和纹理对象。两边的资源各自释放。
    cudaGraphicsUnregisterResource(cuda_pbo_resource);

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glDeleteBuffers(1, &pbo_buffer);
    glDeleteTextures(1, &texid);
    deleteTexture();

    sdkDeleteTimer(&timer);
}

void initializeData(char *file)
{
    GLint        bsize;
    unsigned int w, h;
    size_t       file_length = strlen(file);

    // loadDefaultImage 固定传入 teapot512.pgm。这里按行读入 512×512 个灰度字节。
    // 下面的 PPM 分支能装入四通道数据，但本例核函数读写的是单通道灰度，以下数值都按 PGM 推演。
    if (!strcmp(&file[file_length - 3], "pgm")) {
        if (sdkLoadPGM<unsigned char>(file, &pixels, &w, &h) != true) {
            printf("Failed to load PGM image file: %s\n", file);
            exit(EXIT_FAILURE);
        }

        g_Bpp = 1;
    }
    else if (!strcmp(&file[file_length - 3], "ppm")) {
        if (sdkLoadPPM4(file, &pixels, &w, &h) != true) {
            printf("Failed to load PPM image file: %s\n", file);
            exit(EXIT_FAILURE);
        }

        g_Bpp = 4;
    }
    else {
        exit(EXIT_FAILURE);
    }

    imWidth  = (int)w;
    imHeight = (int)h;
    // 进入 .cu，把主机 pixels 复制到 GPU 的 CUDA 数组，并创建绑定到该数组的纹理对象 tex。
    setupTexture(imWidth, imHeight, pixels, g_Bpp);

    // copy function pointer tables to host side for later use
    // 此时已经选好 CUDA 设备。取出三个设备函数的地址，建立两张表，后续每帧只改变选择。
    setupFunctionTables();

    // 输入已经独立保存在 GPU 数组中。清空主机缓冲只是为了给下方的 GL 缓冲提供初值，
    // 不会把 tex 读到的茶壶擦掉。无窗口路径到此就能返回 runAutoTest。
    memset(pixels, 0x0, g_Bpp * sizeof(Pixel) * imWidth * imHeight);

    if (!g_bQAReadback) {
        // use OpenGL Path
        // glGenBuffers 取得对象名，glBufferData 才分配存储并填入初值。
        // 绑定到 UNPACK 是为了让 GL 稍后把它当作更新显示纹理时的像素来源。
        glGenBuffers(1, &pbo_buffer);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo_buffer);
        glBufferData(GL_PIXEL_UNPACK_BUFFER, g_Bpp * sizeof(Pixel) * imWidth * imHeight, pixels, GL_STREAM_DRAW);

        // 查询实际缓冲大小与期望的 262144 字节比较，避免后续核函数按整幅图写入过小的缓冲。
        glGetBufferParameteriv(GL_PIXEL_UNPACK_BUFFER, GL_BUFFER_SIZE, &bsize);

        if ((GLuint)bsize != (g_Bpp * sizeof(Pixel) * imWidth * imHeight)) {
            printf("Buffer object (%d) has incorrect size (%d).\n", (unsigned)pbo_buffer, (unsigned)bsize);
            exit(EXIT_FAILURE);
        }

        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

        // register this buffer object with CUDA
        // 注册一次，句柄由 cuda_pbo_resource 带回。WriteDiscard 表示 CUDA 将覆盖整个输出缓冲，
        // 无需读取或保留旧内容。原图另存在 tex 中，因此这个用法与每帧重新计算整幅图相符。
        checkCudaErrors(cudaGraphicsGLRegisterBuffer(&cuda_pbo_resource, pbo_buffer, cudaGraphicsMapFlagsWriteDiscard));

        // 另外创建显示纹理。PBO 已解绑，最后的 NULL 表示此时只分配纹理存储。
        // 第一帧的实际数据来自 display 里的 glTexSubImage2D。
        glGenTextures(1, &texid);
        glBindTexture(GL_TEXTURE_2D, texid);
        glTexImage2D(GL_TEXTURE_2D,
                     0,
                     ((g_Bpp == 1) ? GL_LUMINANCE : GL_BGRA),
                     imWidth,
                     imHeight,
                     0,
                     GL_LUMINANCE,
                     GL_UNSIGNED_BYTE,
                     NULL);
        glBindTexture(GL_TEXTURE_2D, 0);

        // 按 1 字节对齐像素行，避免 GL 自动给奇数宽度的灰度行补齐到 4 字节。
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
    }
}

void loadDefaultImage(char *loc_exec)
{
    printf("Reading image: teapot512.pgm\n");
    const char *image_filename = "teapot512.pgm";
    char       *image_path     = sdkFindFilePath(image_filename, loc_exec);

    if (image_path == NULL) {
        printf("Failed to read image file: <%s>\n", image_filename);
        exit(EXIT_FAILURE);
    }

    // image_path 是查找文件时产生的路径字符串。initializeData 读完文件后即可释放它。
    initializeData(image_path);
    free(image_path);
}

void initGL(int *argc, char **argv)
{
    glutInit(argc, argv);
    glutInitDisplayMode(GLUT_RGBA | GLUT_DOUBLE);
    glutInitWindowSize(wWidth, wHeight);
    glutCreateWindow("Function Pointers [CUDA Edge Detection]n");

    if (!isGLVersionSupported(1, 5)
        || !areGLExtensionsSupported("GL_ARB_vertex_buffer_object GL_ARB_pixel_buffer_object")) {
        fprintf(stderr, "Error: failed to get minimal extensions for demo\n");
        fprintf(stderr, "This sample requires:\n");
        fprintf(stderr, "  OpenGL version 1.5\n");
        fprintf(stderr, "  GL_ARB_vertex_buffer_object\n");
        fprintf(stderr, "  GL_ARB_pixel_buffer_object\n");

        exit(EXIT_WAIVED);
    }
}

void runAutoTest(int argc, char *argv[])
{
    printf("[%s] (automated testing w/ readback)\n", sSDKsample);
    // 这条路径不建窗口。先选 CUDA 设备，再准备与显示模式相同的输入纹理和两张函数表。
    int devID = findCudaDevice(argc, (const char **)argv);

    loadDefaultImage(argv[0]);

    Pixel *d_result;
    // 普通 cudaMalloc 得到单独的输出显存。与 display 的 data 不同，这里的地址由本函数负责 cudaFree。
    checkCudaErrors(cudaMalloc((void **)&d_result, imWidth * imHeight * sizeof(Pixel)));

    char *ref_file = NULL;
    char  dump_file[256];

    // -mode 选择核函数，-file 指定用于比对的参考图，输入始终是 teapot512.pgm。
    // 模式 0、1、2 依次配 ref_orig.pgm、ref_tex.pgm、ref_shared.pgm。
    // 这里没有键盘回调，blockOp 和 pointOp 保持初值，模式 1、2 比较的是未经阈值处理的 Sobel。
    int mode = 0;
    mode     = getCmdLineArgumentInt(argc, (const char **)argv, "mode");
    getCmdLineArgumentString(argc, (const char **)argv, "file", &ref_file);

    switch (mode) {
    case 0:
        g_SobelDisplayMode = SOBELDISPLAY_IMAGE;
        sprintf(dump_file, "teapot512_orig.pgm");
        break;

    case 1:
        g_SobelDisplayMode = SOBELDISPLAY_SOBELTEX;
        sprintf(dump_file, "teapot512_tex.pgm");
        break;

    case 2:
        g_SobelDisplayMode = SOBELDISPLAY_SOBELSHARED;
        sprintf(dump_file, "teapot512_shared.pgm");
        break;

    default:
        printf("Invalid Filter Mode File\n");
        exit(EXIT_FAILURE);
        break;
    }

    printf("AutoTest: %s <%s>\n", sSDKsample, filterMode[g_SobelDisplayMode]);
    // 和窗口路径唯一需要换掉的输出参数是首地址。这里写 d_result，窗口路径写映射的 PBO。
    sobelFilter(d_result, imWidth, imHeight, g_SobelDisplayMode, imageScale, blockOp, pointOp);
    // 主机在这里等设备完成先前提交的工作，并检查可能延迟报告的执行错误，然后回读图像。
    checkCudaErrors(cudaDeviceSynchronize());

    unsigned char *h_result = (unsigned char *)malloc(imWidth * imHeight * sizeof(Pixel));
    checkCudaErrors(cudaMemcpy(h_result, d_result, imWidth * imHeight * sizeof(Pixel), cudaMemcpyDeviceToHost));
    sdkSavePGM(dump_file, h_result, imWidth, imHeight);

    // 按示例的像素误差和允许比例判定。Test passed 只说明满足容差，要求逐字节一致还需另做比较。
    if (!sdkComparePGM(dump_file, sdkFindFilePath(ref_file, argv[0]), MAX_EPSILON_ERROR, 0.15f, false)) {
        g_TotalErrors++;
    }

    // d_result 由 CUDA 分配，h_result 由主机 malloc 分配，使用各自对应的释放接口。
    // 该路径在打印测试结论后直接 exit，不会走窗口关闭回调 cleanup。
    checkCudaErrors(cudaFree(d_result));
    free(h_result);

    if (g_TotalErrors != 0) {
        printf("Test failed!\n");
        exit(EXIT_FAILURE);
    }

    printf("Test passed!\n");
    exit(EXIT_SUCCESS);
}

int main(int argc, char **argv)
{
    pArgc = &argc;
    pArgv = argv;

#if defined(__linux__)
    setenv("DISPLAY", ":0", 0);
#endif

    printf("%s Starting...\n\n", argv[0]);

    if (checkCmdLineFlag(argc, (const char **)argv, "help")) {
        printf("\nUsage: FunctionPointers (SobelFilter) <options>\n");
        printf("\t\t-mode=n (0=original, 1=texture, 2=smem + texture)\n");
        printf("\t\t-file=ref_orig.pgm (ref_tex.pgm, ref_shared.pgm)\n\n");

        exit(EXIT_WAIVED);
    }

    // 决定是否进入无窗口测试的是 -file。只写 -mode=1 仍会进入下面的窗口路径。
    // 例如在可执行文件所在目录运行 ./FunctionPointers -mode=1 -file=ref_tex.pgm。
    if (checkCmdLineFlag(argc, (const char **)argv, "file")) {
        g_bQAReadback = true;
        runAutoTest(argc, argv);
    }

    // use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    if (checkCmdLineFlag(argc, (const char **)argv, "device")) {
        printf("   This SDK does not explicitly support -device=n when running with "
               "OpenGL.\n");
        printf("   When specifying -device=n (n=0,1,2,....) the sample must not use "
               "OpenGL.\n");
        printf("   See details below to run without OpenGL:\n\n");
        printf(" > %s -device=n\n\n", argv[0]);
        printf("exiting...\n");

        exit(EXIT_WAIVED);
    }

    if (!g_bQAReadback) {
        // First initialize OpenGL context, so we can properly set the GL for CUDA.
        // This is necessary in order to achieve optimal performance with
        // OpenGL/CUDA interop.
        // 交互路径先创建窗口和 GL 上下文，再选择 CUDA 设备。后面注册 PBO 时需要两边能互操作。
        initGL(&argc, argv);

        int dev = findCudaDevice(argc, (const char **)argv);

        sdkCreateTimer(&timer);
        sdkResetTimer(&timer);

        // 这里把三个 CPU 函数的地址交给 GLUT，等事件到来才会调用。与 .cu 里保存的设备函数指针
        // 作个对照，GLUT 调用 display，GPU 线程在核函数内调用 ComputeSobel 或 ComputeBox。
        glutDisplayFunc(display);
        glutKeyboardFunc(keyboard);
        glutReshapeFunc(reshape);

        // 此时还没进入事件循环。先把输入、函数表、GL 输出缓冲和显示纹理都准备好。
        loadDefaultImage(argv[0]);

        // If code is not printing the USage, then we execute this path.
        printf("I: display Image (no filtering)\n");
        printf("T: display Sobel Edge Detection (Using Texture)\n");
        printf("S: display Sobel Edge Detection (Using SMEM+Texture)\n");
        printf("Use the '-' and '=' keys to change the brightness.\n");
        printf("b: switch block filter operation (Mean/Sobel)\n");
        printf("p: switch point filter operation (Threshold ON/OFF)\n");
        fflush(stdout);

#if defined(__APPLE__) || defined(MACOSX)
        atexit(cleanup);
#else
        glutCloseFunc(cleanup);
#endif

        // 定时器请求重绘 → display 映射并滤波 → OpenGL 显示。一帧结束后由 GLUT 等待下一次事件。
        glutTimerFunc(REFRESH_DELAY, timerEvent, 0);
        glutMainLoop();
    }
}

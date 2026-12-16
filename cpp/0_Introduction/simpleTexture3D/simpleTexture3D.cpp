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
  3D texture sample

  This sample loads a 3D volume from disk and displays slices through it
  using 3D texture lookups.
*/

/*
 * 先分清输入和输出，再跟着一帧画面读。这里的 3D 指输入体数据，窗口每次显示其中一张二维切片。
 *
 *   Bucky.raw → CPU 的 h_volume → GPU 的 d_volumeArray（32 × 32 × 32 个体素）
 *                                         ↓ tex3D 在深度 w 采样
 *   窗口前缓冲 ← 后缓冲 ← glDrawPixels ← PBO（512 × 512 个像素，CUDA 通过 d_output 写入）
 *
 * 两个文件一起看。下方标记 (.cu) 的函数定义在 simpleTexture3D_kernel.cu。
 *   初始化    main → initGL → initGLBuffers → loadVolumeData → initCuda (.cu)
 *   画一帧    GLUT 调用 display → render → render_kernel (.cu) → 启动 d_render (.cu)
 *             回到 render 解除映射，回到 display 绘制像素、交换前后缓冲。
 *   换切片    idle 或 keyboard 修改 w → glutPostRedisplay 请求下一次 display
 *   关闭窗口  cleanup → cleanupCuda (.cu)
 * 指定 -file 时走另一条路径，直接看 loadVolumeData 和 runAutoTest。交互图见下方 render。
 */

#include <helper_gl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) || defined(MACOSX)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <GLUT/glut.h>
#ifndef glutCloseFunc
#define glutCloseFunc glutWMCloseFunc
#endif
#else
#include <GL/freeglut.h>
#endif

// includes, cuda
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>
#include <vector_types.h>

// CUDA utilities and system includes
#include <helper_cuda.h>
#include <helper_functions.h>
#include <vector_types.h>

typedef unsigned int  uint;
typedef unsigned char uchar;

#define MAX_EPSILON_ERROR 5.0f
#define THRESHOLD         0.15f

const char *sSDKsample = "simpleTexture3D";

// 输入体数据没有文件头。程序约定每行 32 个 uchar，每层 32 行，共 32 层，合计 32768 字节。
const char      *volumeFilename = "Bucky.raw";
const cudaExtent volumeSize     = make_cudaExtent(32, 32, 32);

// 输出图片有 512 × 512 个像素。每块 16 × 16 个线程，网格 32 × 32 个块，合计 262144 个线程。
// 每个线程负责一个输出像素。同一帧所有线程共用深度 w，所以网格只需沿 x、y 两个方向展开。
const uint width = 512, height = 512;
const dim3 blockSize(16, 16, 1);
const dim3 gridSize(width / blockSize.x, height / blockSize.y);

// w 是归一化深度。默认线性过滤时，0.5 落在编号 15、16 的两层体素中心之间。所有下标从 0 开始。
float w = 0.5; // texture coordinate in z

// 交互模式下，同一个像素缓冲对象（PBO）有三种访问方式。
//   pbo                OpenGL 的缓冲区名称，用于绑定和删除。
//   cuda_pbo_resource  向 CUDA 注册后取得的资源句柄，用于每帧映射、解除映射和最后注销。
//   d_output           本次映射得到的设备指针，仅在映射期间可供 CUDA 使用。
GLuint                       pbo;               // OpenGL pixel buffer object
struct cudaGraphicsResource *cuda_pbo_resource; // CUDA Graphics Resource (to transfer PBO)

bool linearFiltering = true;
bool animate         = true;

StopWatchInterface *timer = NULL;

// 自动测试不创建 PBO，改由 cudaMalloc 分配 d_output。两种路径写入相同格式，释放方式各不相同。
uint *d_output = NULL;

// Auto-Verification Code
const int    frameCheckNumber  = 4;
int          fpsCount          = 0; // FPS count for averaging
int          fpsLimit          = 1; // FPS limit for sampling
int          g_Index           = 0;
unsigned int frameCount        = 0;
unsigned int g_TotalErrors     = 0;
volatile int g_GraphicsMapFlag = 0;

int   *pArgc = NULL;
char **pArgv = NULL;

#ifndef MAX
#define MAX(a, b) ((a > b) ? a : b)
#endif

/*
 * CMakeLists.txt 的 add_executable 把 .cpp 和 .cu 编译并链接成同一个程序。
 * 这里声明的都是 CPU 调用的函数。cleanup 在本文件定义，下面另外四个函数在 .cu 中定义。
 * extern "C" 指定 C 语言链接方式，声明和定义要匹配。cleanupCuda 两边都使用 C++ 链接。
 * 真正的 GPU 入口是 .cu 里的 __global__ 函数 d_render，由 render_kernel 用 <<<...>>> 启动。
 */
extern "C" void cleanup();
extern "C" void setTextureFilterMode(bool bLinearFilter);
extern "C" void initCuda(const uchar *h_volume, cudaExtent volumeSize);
extern "C" void render_kernel(dim3 gridSize, dim3 blockSize, uint *d_output, uint imageW, uint imageH, float w);
extern void     cleanupCuda();

void loadVolumeData(char *exec_path);

void computeFPS()
{
    frameCount++;
    fpsCount++;

    if (fpsCount == fpsLimit) {
        char  fps[256];
        // 平均每帧 10 ms 时，1 / (10 / 1000) = 100 FPS。display 的计时还包括映射和 GL 显示调用。
        float ifps = 1.f / (sdkGetAverageTimerValue(&timer) / 1000.f);
        sprintf(fps, "%s: %3.1f fps", sSDKsample, ifps);

        glutSetWindowTitle(fps);
        fpsCount = 0;

        // 例如刚测得 100 FPS，就再积累约 100 帧更新标题。fpsLimit 控制统计间隔，不限制绘制速度。
        fpsLimit = ftoi(MAX(1.0f, ifps));
        sdkResetTimer(&timer);
    }
}

// render image using CUDA
void render()
{
    // map PBO to get CUDA device pointer
    // ① initGLBuffers 只注册一次，这里每帧映射一次。参数 1 表示一个资源，末尾的 0 表示默认流。
    // Map 保证先前提交的图形操作完成后，后续 CUDA 工作才在这个流中开始。
    // 映射期间 OpenGL 不能访问这个 PBO。g_GraphicsMapFlag 供退出时检查，本身不提供同步。
    g_GraphicsMapFlag++;
    checkCudaErrors(cudaGraphicsMapResources(1, &cuda_pbo_resource, 0));
    size_t num_bytes;
    // ② 取回设备指针和可访问的字节数。本例 PBO 有 1 MiB，每次映射的地址可能变化，必须重新获取。
    checkCudaErrors(cudaGraphicsResourceGetMappedPointer((void **)&d_output, &num_bytes, cuda_pbo_resource));
    // printf("CUDA mapped PBO: May access %ld bytes\n", num_bytes);

    // call CUDA kernel, writing results to PBO
    // ③ 跳到 .cu 的 render_kernel，再进 d_render。可对照 ../../../notes/diagrams/simpleTexture3D.html。
    render_kernel(gridSize, blockSize, d_output, width, height, w);

    // 核函数启动是异步的。这里检查启动错误，CUDA 与 OpenGL 的访问顺序由下面的 Unmap 保证。
    getLastCudaError("render_kernel failed");

    if (g_GraphicsMapFlag) {
        // ④ d_render 和 Unmap 使用同一个默认流。该流在 Unmap 之前的写入会先于后续图形工作完成，
        // 所以 display 可以接着用 GL 读取 PBO。解除映射后，CUDA 不能继续使用刚才的 d_output。
        checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_pbo_resource, 0));
        g_GraphicsMapFlag--;
    }
}

// display results using OpenGL (called by GLUT)
void display()
{
    // GLUT 需要重绘窗口时调用这里。先由 render 填好 PBO，再把像素画到窗口的后缓冲。
    sdkStartTimer(&timer);

    render();

    // display results
    // 清除的是窗口绘制目标的颜色，刚才 CUDA 写好的 PBO 仍然保留着。
    glClear(GL_COLOR_BUFFER_BIT);

    // draw image from PBO
    // 这里绘制一张平面图片，关闭深度测试。结合 reshape 设置的正交投影，光栅起点 (0, 0)
    // 对应窗口左下角。默认像素缩放下，PBO 第 0 行画在底部，后续行向上排列。
    glDisable(GL_DEPTH_TEST);
    glRasterPos2i(0, 0);
    /*
     * 绑定 UNPACK 缓冲区后，glDrawPixels 的最后一个参数 0 表示从 PBO 的字节偏移 0 开始读。
     * GL_RGBA 指定四个分量的顺序，GL_UNSIGNED_BYTE 指定每个分量占 1 字节。一个像素共 4 字节。
     * 例如 w = 0.5 时，d_render 向 d_output[65664] 写入整数 99，即 0x00000063。
     * 小端存储下从偏移 65664 × 4 = 262656 开始依次读到 63 00 00 00（十六进制），
     * GL 得到 RGBA = (99, 0, 0, 0)。本例没有开启 Alpha 混合，因此能看到红色，亮度随体素值变化。
     */
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, pbo);
    glDrawPixels(width, height, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    // 解除 GL 绑定，保留 PBO 供下一帧使用。这一步与前面 CUDA 的 Unmap 分别管理两套 API 的状态。
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, 0);

    // PBO 提供像素，绘制结果在后缓冲。交换窗口的前后缓冲后，刚画好的这一帧才用于显示。
    glutSwapBuffers();
    glutReportErrors();

    sdkStopTimer(&timer);
    computeFPS();
}

void idle()
{
    if (animate) {
        // 空闲时把采样面沿 z 轴移动 0.01 × 32 = 0.32 个体素间距。越过 1 后由纹理的 Wrap 回绕。
        // glutPostRedisplay 只标记需要重绘，GLUT 稍后调度 display，多次请求可能合并。
        w += 0.01f;
        glutPostRedisplay();
    }
}

void keyboard(unsigned char key, int x, int y)
{
    // x、y 是按键时的鼠标位置，本例只看 key。按 Esc（27）关闭窗口，触发 main 注册的清理逻辑。
    switch (key) {
    case 27:
#if defined(__APPLE__) || defined(MACOSX)
        exit(EXIT_SUCCESS);
        glutDestroyWindow(glutGetWindow());
        return;
#else
        glutDestroyWindow(glutGetWindow());
        return;
#endif

    // 先按空格暂停自动移动，用 + 或 = 向前、- 向后移动切片，可停在同一深度观察两种过滤方式。
    case '=':
    case '+':
        w += 0.01f;
        break;

    case '-':
        w -= 0.01f;
        break;

    case 'f':
        // 进入 .cu 的 setTextureFilterMode。保留 GPU 上的三维数组，换一个使用不同采样规则的纹理对象。
        linearFiltering = !linearFiltering;
        setTextureFilterMode(linearFiltering);
        break;

    case ' ':
        animate = !animate;
        break;

    default:
        break;
    }

    glutPostRedisplay();
}

void reshape(int x, int y)
{
    // GLUT 初次设置窗口或改变窗口尺寸时调用。这里的 x、y 分别是新窗口的宽、高，单位为像素。
    glViewport(0, 0, x, y);

    // 固定功能管线先选模型视图矩阵，再加载单位矩阵，不额外移动物体或相机。
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    // 再选投影矩阵。glOrtho 依次接收左、右、下、上、近、远六个边界。
    // 这里 (0, 0) 经正交投影到达 NDC 的 (-1, -1)，再由视口映射到窗口左下角。
    // 窗口变化只会更新视口和矩阵。glDrawPixels 仍画 512 × 512 个像素，PBO 大小也不变。
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0.0, 1.0, 0.0, 1.0, 0.0, 1.0);
}

void cleanup()
{
    // 交互模式退出时才走到这里。按 CUDA 解除映射 → 注销注册 → OpenGL 删除缓冲的顺序收尾。
    sdkDeleteTimer(&timer);

    // add extra check to unmap the resource before unregistering it
    if (g_GraphicsMapFlag) {
        checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_pbo_resource, 0));
        g_GraphicsMapFlag--;
    }

    // unregister this buffer object from CUDA C
    // Unregister 解除 CUDA 与 PBO 的关联。PBO 由 GL 分配，交给 glDeleteBuffers 释放。
    // d_output 只是本次映射返回的地址，这条路径不能对它调用 cudaFree。
    checkCudaErrors(cudaGraphicsUnregisterResource(cuda_pbo_resource));
    glDeleteBuffers(1, &pbo);
    // 最后进入 simpleTexture3D_kernel.cu 的 cleanupCuda，释放用于采样的纹理对象和三维数组。
    cleanupCuda();
}

void initGLBuffers()
{
    // create pixel buffer object
    // initGL 已建立 OpenGL 上下文。先取得一个缓冲区名称，再把它绑定到像素传输目标。
    // 从 GL 的角度看，UNPACK 从缓冲区取像素用于绘制，PACK 则把读回的像素放进缓冲区。
    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, pbo);
    // 真正分配存储空间。512 × 512 × 4 = 1048576 字节，RGBA 各占 1 字节。
    // 数据指针 0 表示不提供初始像素，GL_STREAM_DRAW_ARB 是给 GL 驱动的使用提示。
    glBufferData(GL_PIXEL_UNPACK_BUFFER_ARB, width * height * sizeof(GLubyte) * 4, 0, GL_STREAM_DRAW_ARB);
    // 绑定名称 0 只是解绑，后续 render 还要反复使用这个缓冲区。
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, 0);

    // register this buffer object with CUDA
    // 让 CUDA 认识这个 GL 缓冲区，通过第一个参数返回资源句柄。WriteDiscard 表明 CUDA 会整帧覆盖，
    // 不依赖上一帧内容。注册不返回可写指针，每帧 render 里要先映射，再获取 d_output。
    // 这样 GPU 生成的图片可以直接交给 GL，省去每帧拷回 CPU 再上传的往返。
    checkCudaErrors(cudaGraphicsGLRegisterBuffer(&cuda_pbo_resource, pbo, cudaGraphicsMapFlagsWriteDiscard));
}

// Load raw data from disk
uchar *loadRawFile(const char *filename, size_t size)
{
    FILE *fp = fopen(filename, "rb");

    if (!fp) {
        fprintf(stderr, "Error opening file '%s'\n", filename);
        return 0;
    }

    // 从文件头开始读 size 个单字节元素，read 记录实际读到的字节数。调用者 loadVolumeData 负责 free。
    uchar *data = (uchar *)malloc(size);
    size_t read = fread(data, 1, size, fp);
    fclose(fp);

    printf("Read '%s', %zu bytes\n", filename, read);

    return data;
}

void initGL(int *argc, char **argv)
{
    // initialize GLUT callback functions
    // GLUT 管窗口和输入事件，OpenGL 执行绘制。双缓冲让上一帧显示时，下一帧可以在后缓冲绘制。
    glutInit(argc, argv);
    glutInitDisplayMode(GLUT_RGB | GLUT_DOUBLE);
    glutInitWindowSize(width, height);
    glutCreateWindow("CUDA 3D texture");
    // 这里传的是函数指针。注册结束后回到 main，等 glutMainLoop 开始处理事件才调用相应函数。
    // 重绘 → display，按键 → keyboard，窗口尺寸变化 → reshape，空闲 → idle。
    glutDisplayFunc(display);
    glutKeyboardFunc(keyboard);
    glutReshapeFunc(reshape);
    glutIdleFunc(idle);

    // 后面的 initGLBuffers 和 glDrawPixels 依赖像素缓冲对象，先确认当前上下文支持它。
    if (!isGLVersionSupported(2, 0) || !areGLExtensionsSupported("GL_ARB_pixel_buffer_object")) {
        fprintf(stderr, "Required OpenGL extensions are missing.");
        exit(EXIT_FAILURE);
    }
}

void runAutoTest(const char *ref_file, char *exec_path)
{
    // -file 指定的是参考结果。此路径跳过窗口和 PBO，用 cudaMalloc 申请同样大小的独立输出显存。
    checkCudaErrors(cudaMalloc((void **)&d_output, width * height * sizeof(GLubyte) * 4));

    // render the volumeData
    // 复用交互模式的 .cu 入口。没有 idle 更新 w，这里只在初始深度 0.5 计算一张切片。
    render_kernel(gridSize, blockSize, d_output, width, height, w);

    // 没有 GL 接手，CPU 等本次计算完成后，把结果拷回并写入 simpleTexture3D.bin。
    checkCudaErrors(cudaDeviceSynchronize());
    getLastCudaError("render_kernel failed");

    void *h_output = malloc(width * height * sizeof(GLubyte) * 4);
    checkCudaErrors(cudaMemcpy(h_output, d_output, width * height * sizeof(GLubyte) * 4, cudaMemcpyDeviceToHost));
    sdkDumpBin(h_output, width * height * sizeof(GLubyte) * 4, "simpleTexture3D.bin");

    // 注意 Common/helper_image.h 中这个辅助函数把每 4 字节按 float 读取，而核函数写的是 uint。
    // 例如整数 99 的位模式 0x00000063 按 float 解读会非常接近 0。这里的 5.0f 不能解释成
    // 允许红色通道相差 5 级。要核对单个像素，直接查看参考文件对应偏移处的 RGBA 字节。
    bool bTestResult = sdkCompareBin2BinFloat("simpleTexture3D.bin",
                                              sdkFindFilePath(ref_file, exec_path),
                                              width * height,
                                              MAX_EPSILON_ERROR,
                                              THRESHOLD,
                                              exec_path);

    // 这条路径的 d_output 由本函数申请，配对使用 cudaFree。随后直接 exit，不进入 GLUT 事件循环。
    checkCudaErrors(cudaFree(d_output));
    free(h_output);

    sdkStopTimer(&timer);
    sdkDeleteTimer(&timer);

    exit(bTestResult ? EXIT_SUCCESS : EXIT_FAILURE);
}

void loadVolumeData(char *exec_path)
{
    // load volume data
    // 两条路径都从 Bucky.raw 读取体数据。-file 不改变这里的输入文件名。
    const char *path = sdkFindFilePath(volumeFilename, exec_path);

    if (path == NULL) {
        fprintf(stderr, "Error unable to find 3D Volume file: '%s'\n", volumeFilename);
        exit(EXIT_FAILURE);
    }

    // 一个体素占 1 字节，文件中 x 变化最快。坐标 (x, y, z) 对应 h_volume[z × 1024 + y × 32 + x]。
    size_t size     = volumeSize.width * volumeSize.height * volumeSize.depth;
    uchar *h_volume = loadRawFile(path, size);

    // 跨文件调用 .cu 的 initCuda。体数据只上传一次，后面改变 w 即可观察不同切片。
    initCuda(h_volume, volumeSize);
    sdkCreateTimer(&timer);

    // initCuda 内的主机到设备拷贝已完成对这块主机内存的读取，释放它不影响 d_volumeArray。
    free(h_volume);
}

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    pArgc = &argc;
    pArgv = argv;

    char *ref_file = NULL;

#if defined(__linux__)
    // 最后一个参数为 0，已有 DISPLAY 设置会保留。只在没有设置时尝试使用本机的 :0 显示服务。
    setenv("DISPLAY", ":0", 0);
#endif

    printf("%s Starting...\n\n", sSDKsample);

    if (checkCmdLineFlag(argc, (const char **)argv, "file")) {
        fpsLimit = frameCheckNumber;
        getCmdLineArgumentString(argc, (const char **)argv, "file", &ref_file);
    }

    // use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    findCudaDevice(argc, (const char **)argv);

    // 有参考文件时直接跑一次自动测试。默认交互模式按下面的顺序创建窗口、输出缓冲和输入纹理。
    if (ref_file) {
        loadVolumeData(argv[0]);
        runAutoTest(ref_file, argv[0]);
    }
    else {
        initGL(&argc, argv);

        // OpenGL buffers
        initGLBuffers();

        loadVolumeData(argv[0]);
    }

    printf("Press space to toggle animation\n"
           "Press '+' and '-' to change displayed slice\n");

#if defined(__APPLE__) || defined(MACOSX)
    atexit(cleanup);
#else
    glutCloseFunc(cleanup);
#endif

    // GLUT 开始分派事件。先跟踪一次 display → render → .cu 的 render_kernel → d_render。
    // 想看下一帧为何变化，再读 idle 和 keyboard。关闭窗口时看 cleanup → .cu 的 cleanupCuda。
    glutMainLoop();

    exit(EXIT_SUCCESS);
}

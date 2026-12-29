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
  Bindless Texture/Surface

  This sample generates a few 2D textures and uses cudaTextureObjects to
  perform pseudo virtual texturing for display. One 2D texture stores
  references to other textures.
  Furthermore use of mip mapping is shown using both cudaTextureObjects
  and cudaSurfaceObjects.

  Look into the bindlessTexture_kernel.cu file for most relevant code.
*/

// 配合本目录 bindlessTexture.html 复习。先看 bindlessTexture_kernel.cu 的 d_render，跟完一个像素，
// 再回到这里的 main，看看那两次纹理读取用的资源何时创建、最后由谁显示或校验。
// 【1】main 选路径 → loadImageData 读图 → .cu 的 initAtlasAndImages 生成各层和 4 × 4 句柄表。
// 【2】每帧 display → render → .cu 的 renderAtlasImage → d_render → 回到 display 用 OpenGL 显示。
// 【3】带 -file 时 runAutoTest 直接调同一个 renderAtlasImage，输出到普通显存，拷回 CPU 比较。
#include <helper_gl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#if defined(__APPLE__) || defined(MACOSX)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <GLUT/glut.h>
#ifndef glutCloseFunc
#define glutCloseFunc glutWMCloseFunc
#endif
#else
#include <GL/freeglut.h>
#endif

#include <cuda_gl_interop.h>
#include <helper_functions.h>

#include "bindlessTexture.h"

#define MAX_EPSILON_ERROR 5.0f
#define THRESHOLD         0.15f

const char *sSDKsample = "CUDA bindlessTexture";

// 这三张图在 data 目录里。后文把数组下标 0、1、2 对应的纹理句柄简称为 H0、H1、H2。
// H0 花朵和 H1 人物均为 600 × 450，H2 海绵为 640 × 480。它们各自保留原分辨率和多级纹理。
const char *imageFilenames[] = {
    "flower.ppm",
    "person.ppm",
    "sponge.ppm",
};

// 分清三种尺度。atlasSize 描述二维的句柄表，一共 16 个 uint2。windowSize 描述输出像素数。
// 512 / 4 = 128，所以一个表项负责 128 × 128 个输出像素。这里的 0 表示二维资源。
// 每个线程块只处理 16 × 16 像素。一个表项覆盖 8 × 8 个块，整张输出由 32 × 32 个块完成。
const cudaExtent atlasSize = make_cudaExtent(4, 4, 0);
const dim3       windowSize(512, 512);
const dim3       windowBlockSize(16, 16, 1);
const dim3       windowGridSize(windowSize.x / windowBlockSize.x, windowSize.y / windowBlockSize.y);

// 默认的无窗口测试只画一帧，LOD 为 0.5。开启层间线性过滤后，取第 0、1 层各一半。
// 窗口模式的 idle 回调会不断调节它。场景中常见的用法是远处小物体使用更低分辨率的层来减少走样。
float lod = 0.5; // texture mip map level

// pbo 是 OpenGL 缓冲对象的名字。cuda_pbo_resource 是注册该缓冲区后得到的 CUDA 互操作资源。
// 后面还要映射，才能得到本帧给核函数写的 d_output 指针。这三个值承担不同职责。
GLuint                       pbo;                      // OpenGL pixel buffer object
struct cudaGraphicsResource *cuda_pbo_resource = NULL; // CUDA Graphics Resource (to transfer PBO)

bool animate = true;

StopWatchInterface *timer = NULL;

// 窗口路径每帧从映射得到这个地址，解绑后不再用旧地址。无窗口路径自己 cudaMalloc，最后 cudaFree。
// 这里按 uint* 声明，.cu 端按 uchar4* 写入，每像素都是 4 字节。两端声明的指针类型实际不同，
// extern "C" 只约定语言链接。工程中应让声明和定义共用一个头文件，明确每个像素的通道类型。
uint *d_output = NULL;

// Auto-Verification Code
const int    frameCheckNumber = 4;
int          fpsCount         = 0; // FPS count for averaging
int          fpsLimit         = 1; // FPS limit for sampling
int          g_Index          = 0;
unsigned int frameCount       = 0;
unsigned int g_TotalErrors    = 0;

int   *pArgc = NULL;
char **pArgv = NULL;

// 这四个主机函数在 bindlessTexture_kernel.cu 中定义。只有 renderAtlasImage 内的 <<<...>>>
// 会启动最终的绘制核函数。CPU 先把网格、块、输出地址、宽高和 LOD 传给这个普通函数。
extern "C" void initAtlasAndImages(const Image *images, size_t numImages, cudaExtent atlasSize);
extern "C" void deinitAtlasAndImages();
extern "C" void randomizeAtlas();
extern "C" void renderAtlasImage(dim3 gridSize, dim3 blockSize, uint *d_output, uint imageW, uint imageH, float lod);

void computeFPS()
{
    frameCount++;
    fpsCount++;

    // SDK 计时器包住 display 的一帧，毫秒除以 1000 变成秒，取倒数后在窗口标题显示 FPS。
    // 它还包含映射、解映射与 OpenGL 提交等开销，无法单独代表一次纹理采样的时间。
    if (fpsCount == fpsLimit) {
        char  fps[256];
        float ifps = 1.f / (sdkGetAverageTimerValue(&timer) / 1000.f);
        sprintf(fps, "%s: %3.1f fps", sSDKsample, ifps);

        glutSetWindowTitle(fps);
        fpsCount = 0;

        fpsLimit = (int)MAX(1.0f, ifps);
        sdkResetTimer(&timer);
    }
}

// render image using CUDA
// 【2.1】GLUT 调用 display，display 进入这里。PBO 只需注册一次，每次 CUDA 使用它时映射一次。
// 下面这段期间由 CUDA 访问 PBO。解除映射后再让 OpenGL 使用，不能让双方同时读写映射中的资源。
void render()
{
    // map PBO to get CUDA device pointer
    // 1 是本次映射的资源个数，最后的 0 是默认流。映射保证之前提交的图形工作先完成，
    // 之后这个流里的 CUDA 工作才能访问该缓冲区。该保证针对访问顺序，不要求 CPU 每帧额外做全设备同步。
    checkCudaErrors(cudaGraphicsMapResources(1, &cuda_pbo_resource, 0));
    size_t num_bytes;
    // 取得设备指针和可访问字节数。这里请求的 PBO 容量是 512 × 512 × 4 = 1048576 字节。
    // 指针可能随每次映射变化，所以每帧都获取一次。这个调用没有把整帧像素复制到 CPU。
    checkCudaErrors(cudaGraphicsResourceGetMappedPointer((void **)&d_output, &num_bytes, cuda_pbo_resource));

    // call CUDA kernel, writing results to PBO
    // 跟进 .cu 中同名的主机函数。它整理 lod，补上 atlasImage.textureObject，才提交 d_render。
    // 核函数用同一个 d_output 写 RGBA。例如 (300,160) 写入下标 82220，起始字节偏移 328880。
    // 核函数启动是异步的，这个 C++ 函数返回时，GPU 未必已经写完。
    renderAtlasImage(windowGridSize, windowBlockSize, d_output, windowSize.x, windowSize.y, lod);

    getLastCudaError("render_kernel failed");

    // 默认流里此前提交的 CUDA 工作完成后，后续 OpenGL 绘制才能读这些像素。
    // 解除映射结束本次访问，PBO 本身仍然存在。这里不调用 cudaFree，下一帧再映射。
    checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_pbo_resource, 0));
}

// display results using OpenGL (called by GLUT)
void display()
{
    sdkStartTimer(&timer);

    // 【2.2】render 返回后再从同一个 PBO 取像素。glClear 清的是当前颜色缓冲区，PBO 中的结果仍在。
    render();

    // display results
    glClear(GL_COLOR_BUFFER_BIT);

    // draw image from PBO
    glDisable(GL_DEPTH_TEST);
    // reshape 把正交范围设为 [0,1] × [0,1]，光栅位置 (0,0) 落在视口左下方。
    // glDrawPixels 从低行号向上画。核函数读取内容图时使用 1-v，对应 PPM 通常从上向下保存行的约定。
    glRasterPos2i(0, 0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, pbo);
    // 已绑定 GL_PIXEL_UNPACK_BUFFER，最后的 0 表示从 PBO 的字节偏移 0 开始读。
    // GL_RGBA、GL_UNSIGNED_BYTE 对应 uchar4 的四个字节。这里走旧式像素绘制，无需画带纹理的四边形。
    glDrawPixels(windowSize.x, windowSize.y, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, 0);

    // GLUT_DOUBLE 创建双缓冲窗口。交换前后缓冲区显示本帧，PBO 只给绘制命令提供像素。
    glutSwapBuffers();
    glutReportErrors();

    sdkStopTimer(&timer);
    computeFPS();
}

void idle()
{
    if (animate) {
        // 每次空闲回调把参数加 0.02 并请求重绘。真正的采样级别在 renderAtlasImage 内折返。
        // 例如最高层为 9 时，输入 8、9、10 分别采样 8、9、8，能看见由清晰到模糊再恢复的过程。
        lod += 0.02f;
        glutPostRedisplay();
    }
}

void keyboard(unsigned char key, int x, int y)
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

    case '=':
    case '+':
        // 加减键每次调整四分之一级。用空格暂停动画后调节，便于单独观察层间插值。
        lod += 0.25f;
        break;

    case '-':
        lod -= 0.25f;
        break;

    case 'r':
        // 只改 16 个 uint2 的句柄表，共 128 字节有效数据。三张原图和各层纹理全部复用。
        // 在固定 LOD 0.5 的临时对照中，首次换表让 (300,160) 从 H0 变成 H1，RGB 从 (167,134,1)
        // 变为 (252,204,191)。这是同一位置换图的效果，交互窗口中 LOD 还可能同时变化。
        randomizeAtlas();
        break;

    case ' ':
        // 空格既切换动画状态又把 LOD 清零。从第 0 层开始观察时要留意这个副作用。
        animate = !animate;
        lod     = 0.0f;
        break;

    default:
        break;
    }

    glutPostRedisplay();
}

void reshape(int x, int y)
{
    // 随窗口重设视口和投影。这里没有更改 windowSize 或重新分配 PBO，CUDA 仍输出 512 × 512。
    glViewport(0, 0, x, y);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0.0, 1.0, 0.0, 1.0, 0.0, 1.0);
}

// Global cleanup function
// Shared by both GL and non-GL code paths
void cleanup()
{
    sdkDeleteTimer(&timer);

    // unregister this buffer object from CUDA C
    if (cuda_pbo_resource) {
        // 先解除 CUDA 对 PBO 的注册，再由创建它的 OpenGL 删除对象。每帧的 unmap 只结束一次映射。
        cudaGraphicsUnregisterResource(cuda_pbo_resource);
        glDeleteBuffers(1, &pbo);
    }
}

void cleanup_all()
{
    cleanup();
    deinitAtlasAndImages();
}

// 【1.1】窗口创建完才有当前 OpenGL 上下文。这里只建一次像素缓冲，随后在多帧间复用。
void initGLBuffers()
{
    // create pixel buffer object
    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, pbo);
    // 第二个参数是总字节数，第三个 0 表示分配时不上传初始内容。本例所有输出像素都会由 CUDA 写入。
    glBufferData(GL_PIXEL_UNPACK_BUFFER_ARB, windowSize.x * windowSize.y * sizeof(GLubyte) * 4, 0, GL_STREAM_DRAW_ARB);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, 0);

    // register this buffer object with CUDA
    // 注册后得到互操作资源句柄。WriteDiscard 表达 CUDA 无需读旧内容、会覆盖整个缓冲区的访问意图。
    // 这项承诺适合每帧覆盖全部像素的 d_render。若改成只更新局部且要保留旧像素，需要重新考虑注册方式。
    checkCudaErrors(cudaGraphicsGLRegisterBuffer(&cuda_pbo_resource, pbo, cudaGraphicsMapFlagsWriteDiscard));
}

// Load raw data from disk
// 本分支原例的 runAutoTest 通过 sdkCompareBin2BinFloat 读文件，未调用这个辅助函数。
uchar *loadRawFile(const char *filename, size_t size)
{
    FILE *fp = fopen(filename, "rb");

    if (!fp) {
        fprintf(stderr, "Error opening file '%s'\n", filename);
        return 0;
    }

    uchar *data = (uchar *)malloc(size);
    size_t read = fread(data, 1, size, fp);
    fclose(fp);

    printf("Read '%s', %zu bytes\n", filename, read);

    return data;
}

void initGL(int *argc, char **argv)
{
    // initialize GLUT callback functions
    glutInit(argc, argv);
    glutInitDisplayMode(GLUT_RGB | GLUT_DOUBLE);
    glutInitWindowSize(windowSize.x, windowSize.y);
    glutCreateWindow(sSDKsample);
    // 注册的是回调入口，此处没有实际绘制。main 最后的 glutMainLoop 分派绘制、键盘、窗口和空闲事件。
    glutDisplayFunc(display);
    glutKeyboardFunc(keyboard);
    glutReshapeFunc(reshape);
    glutIdleFunc(idle);

    if (!isGLVersionSupported(2, 0) || !areGLExtensionsSupported("GL_ARB_pixel_buffer_object")) {
        fprintf(stderr, "Required OpenGL extensions are missing.");
        exit(EXIT_FAILURE);
    }
}

// 【3】带 -file=ref_bindlessTexture.bin 时从 main 进入。这里绕过窗口和 PBO，便于在没有显示器时核对。
// 构建时仍需满足 CMakeLists.txt 对 OpenGL 和 GLUT 的依赖，两条路径编译在同一个程序里。
void runAutoTest(const char *ref_file, char *exec_path)
{
    size_t windowBytes = windowSize.x * windowSize.y * sizeof(GLubyte) * 4;

    // 为本次测试独立分配 1 MiB 显存。传入 renderAtlasImage 的指针来源变了，网格与两次采样逻辑不变。
    checkCudaErrors(cudaMalloc((void **)&d_output, windowBytes));

    // render the volumeData
    renderAtlasImage(windowGridSize, windowBlockSize, d_output, windowSize.x, windowSize.y, lod);

    // CPU 在这里等已提交的设备工作完成，再把 RGBA 原始字节拷回并写到 bindlessTexture.bin。
    // 文件没有图像头，(300,160) 在文件中的偏移为 (160 × 512 + 300) × 4 = 328880 字节。
    checkCudaErrors(cudaDeviceSynchronize());
    getLastCudaError("render_kernel failed");

    void *h_output = malloc(windowBytes);
    checkCudaErrors(cudaMemcpy(h_output, d_output, windowBytes, cudaMemcpyDeviceToHost));
    sdkDumpBin(h_output, (unsigned int)windowBytes, "bindlessTexture.bin");

    // 注意校验的数据类型。d_render 写的是 uchar4，这个助手按 float 读取相同的四个字节。
    // sdkLoadPPM4 把第四个通道补 0。在本次小端设备的主机输出中，A7 86 01 00 对应 RGB (167,134,1)，
    // 按 float 的位模式 0x000186A7 解释却接近零。即使与全零文件比较也很容易落入 5.0 的容差。
    // 本次原例与全零参考图的 262144 个像素全部不同，仍打印 OK。可靠检查要匹配选图布局，再按通道比较。
    // 独立修复见 NVIDIA/cuda-samples PR #510。学习分支保留这条原始调用，便于对照 Common/helper_image.h。
    bool bTestResult = sdkCompareBin2BinFloat("bindlessTexture.bin",
                                              sdkFindFilePath(ref_file, exec_path),
                                              windowSize.x * windowSize.y,
                                              MAX_EPSILON_ERROR,
                                              THRESHOLD,
                                              exec_path);

    // 测试路径自行释放输出显存、CPU 副本和纹理资源。下面的 exit 直接结束进程，不进入 GLUT 事件循环。
    checkCudaErrors(cudaFree(d_output));
    free(h_output);
    deinitAtlasAndImages();

    sdkStopTimer(&timer);
    sdkDeleteTimer(&timer);

    exit(bTestResult ? EXIT_SUCCESS : EXIT_FAILURE);
}

// 【1.2】按 imageFilenames 的次序读三张 PPM。此时 images 是 CPU 侧的临时描述集合。
void loadImageData(const char *exe_path)
{
    std::vector<Image> images;

    for (size_t i = 0; i < sizeof(imageFilenames) / sizeof(imageFilenames[0]); i++) {
        unsigned int imgWidth    = 0;
        unsigned int imgHeight   = 0;
        uchar       *imgData     = NULL;
        const char  *imgPath     = 0;
        const char  *imgFilename = imageFilenames[i];

        if (exe_path) {
            imgPath = sdkFindFilePath(imgFilename, exe_path);
        }

        if (imgPath == 0) {
            printf("Error finding image file '%s'\n", imgFilename);
            exit(EXIT_FAILURE);
        }

        // 助手把每个 RGB 像素扩展成 4 字节并返回主机地址、宽、高。第四个分量填 0，未经归一化。
        // 例如花朵图每行有 600 × 4 = 2400 字节。后面由纹理读取模式把各分量映射到 [0,1]。
        sdkLoadPPM4(imgPath, (unsigned char **)&imgData, &imgWidth, &imgHeight);

        if (!imgData) {
            printf("Error opening file '%s'\n", imgPath);
            exit(EXIT_FAILURE);
        }

        printf("Loaded '%s', %d x %d pixels\n", imgPath, imgWidth, imgHeight);

        checkHost(imgWidth > 1);
        checkHost(imgHeight > 1);

        // 这里只填写二维尺寸和主机地址。push_back 复制 Image 描述，其中的指针仍指向同一份像素。
        Image img;
        img.size   = make_cudaExtent(imgWidth, imgHeight, 0);
        img.h_data = imgData;
        images.push_back(img);
    }

    // 转到 .cu。先把三份像素上传至各自的第 0 层，逐级缩小，创建三个可采样的对象，再填句柄表。
    // 注意本例没有把 images[i].h_data 赋给 contentImages[i].h_data。核对资源释放时要区分这两组对象。
    // 原例的主机像素在上传后缺少对应的 free，临时 vector 析构只销毁描述，不会代为释放裸指针。
    initAtlasAndImages(&images[0], images.size(), atlasSize);
}

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
// 【1】先看是否传入 -file，它指定的是输出参考文件。输入的三张 PPM 由上方 imageFilenames 固定。
int main(int argc, char **argv)
{
    sdkCreateTimer(&timer);

    pArgc = &argc;
    pArgv = argv;

    char *ref_file = NULL;

#if defined(__linux__)
    setenv("DISPLAY", ":0", 0);
#endif

    printf("%s Starting...\n\n", sSDKsample);

    if (checkCmdLineFlag(argc, (const char **)argv, "file")) {
        fpsLimit = frameCheckNumber;
        getCmdLineArgumentString(argc, (const char **)argv, "file", &ref_file);
    }

    // 在同一套 rand 实现中用固定种子便于复现。不同平台的 C 库不保证生成相同序列。
    // 本次 Linux 原例与仓库参考图有 9 格选中了不同的原图，恰好影响 9 × 128 × 128 = 147456 个像素。
    srand(15234);

    // use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    findCudaDevice(argc, (const char **)argv);

    // 交互模式需要图形上下文、窗口和 PBO。做互操作还要保证所用 CUDA 设备与图形上下文兼容。
    if (!ref_file) {
        initGL(&argc, argv);

        // OpenGL buffers
        initGLBuffers();
    }

    if (!checkCudaCapabilities(3, 0)) {
        cleanup();

        exit(EXIT_WAIVED);
    }

    // 两条路径都要初始化内容纹理和句柄表。真正调用 renderAtlasImage 的地方有两个，
    // 带参考文件时在 runAutoTest 中调用一次，窗口模式则由 GLUT 的 display 经 render 每帧调用。
    loadImageData(argv[0]);

    if (ref_file) {
        runAutoTest(ref_file, argv[0]);
    }

    printf("Press space to toggle animation\n"
           "Press '+' and '-' to change lod level\n"
           "Press 'r' to randomize virtual atlas\n");

#if defined(__APPLE__) || defined(MACOSX)
    atexit(cleanup_all);
#else
    glutCloseFunc(cleanup_all);
#endif

    // 从这里开始按事件执行。静态阅读时跳回 display，再进入 render 和 .cu 里的 renderAtlasImage。
    glutMainLoop();
}

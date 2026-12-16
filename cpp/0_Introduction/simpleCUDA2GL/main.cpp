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
 * 建议先从 display() 里相邻的两次调用读起。先看一帧，再回头找各个资源在哪里创建。
 *
 *   生成  generateCUDAImage → simpleCUDA2GL.cu 的 launch_cudaProcess → GPU 上的 cudaProcess
 *   交接  返回 generateCUDAImage，按下面的编译分支更新纹理 tex_cudaResult
 *   显示  返回 display → displayImage 画带纹理的四边形 → glutSwapBuffers 交换前后缓冲
 *
 *   定义 USE_TEXSUBIMAGE2D（默认）  CUDA 写映射后的 PBO → GL 用 glTexSubImage2D 更新纹理
 *   未定义时                      CUDA 写线性显存 → CUDA 映射 GL 纹理并用 cudaMemcpyToArray 拷入
 *   #ifdef 只检查宏是否定义，把值写成 0 仍走默认分支。下方 Apple 分支也会定义这个宏。
 * 两条路径的常规显示都省去了每帧拷回 CPU 再上传的步骤，仍各有一次纹理更新。
 * 对照上一例 simpleTexture3D，那里直接用 glDrawPixels 画 PBO 里的像素。这里得到一张可采样的
 * 二维纹理，例如可把 CUDA 处理过的相机画面贴在三维场景中的屏幕模型上。
 * 离线推演见仓库根目录 notes/diagrams/simpleCUDA2GL.html，默认跟踪像素 (37, 10)。
 */

// USE_TEXSUBIMAGE2D uses glTexSubImage2D() to update the final result
// commenting it will make the sample use the other way :
// map a texture in CUDA and blit the result into it
#define USE_TEXSUBIMAGE2D

#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
#define WINDOWS_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#pragma warning(disable : 4996)
#endif

// OpenGL Graphics includes
#include <helper_gl.h>
#if defined(__APPLE__) || defined(MACOSX)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <GLUT/glut.h>
// Sorry for Apple : unsigned int sampler is not available to you, yet...
// Let's switch to the use of PBO and glTexSubImage
#define USE_TEXSUBIMAGE2D
#else
#include <GL/freeglut.h>
#endif

// CUDA includes
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

// CUDA utilities and system includes
#include <helper_cuda.h>
#include <helper_functions.h>
#include <rendercheck_gl.h>

// Shared Library Test Functions
#define MAX_EPSILON   10
#define REFRESH_DELAY 10 // ms

const char *sSDKname = "simpleCUDA2GL";

unsigned int g_TotalErrors = 0;

// CheckFBO/BackBuffer class objects
CheckRender *g_CheckRender = NULL;

////////////////////////////////////////////////////////////////////////////////
// constants / global variables
// 窗口尺寸决定绘制区域，图像尺寸决定纹理大小和 CUDA 网格。拖动窗口只会改变前两个值。
unsigned int window_width      = 512;
unsigned int window_height     = 512;
unsigned int image_width       = 512;
unsigned int image_height      = 512;
int          iGLUTWindowHandle = 0; // handle to the GLUT window

// pbo and fbo variables
#ifdef USE_TEXSUBIMAGE2D
// 同一块像素缓冲区（PBO），GL 用 pbo_dest 绑定，CUDA 用注册句柄映射，再取本帧的设备指针。
GLuint                       pbo_dest;
struct cudaGraphicsResource *cuda_pbo_dest_resource;
#else
// cuda_dest_resource 虽然名字带 resource，类型却是普通设备指针。它指向核函数的输出。
// cuda_tex_result_resource 才是注册 GL 纹理得到的句柄。shDrawTex 是显示这张整数纹理的 GLSL 程序。
unsigned int                *cuda_dest_resource;
GLuint                       shDrawTex; // draws a texture
struct cudaGraphicsResource *cuda_tex_result_resource;
#endif

GLuint                       fbo_source;
struct cudaGraphicsResource *cuda_tex_screen_resource;

unsigned int size_tex_data;
unsigned int num_texels;
unsigned int num_values;

// (offscreen) render target fbo variables
// 沿着 displayImage(tex_cudaResult) 找实际被采样的纹理。本帧没有向 fbo_source 或 tex_screen 绘制。
GLuint tex_screen;     // where we render the image
GLuint tex_cudaResult; // where we will copy the CUDA result

char *ref_file    = NULL;
bool  enable_cuda = true;

int   *pArgc = NULL;
char **pArgv = NULL;

// Timer
static int          fpsCount = 0;
static int          fpsLimit = 1;
StopWatchInterface *timer    = NULL;

// 这里的编译提示使用另一个宏。要确认实际格式，请看 createTextureDst 中的 glTexImage2D。
#ifndef USE_TEXTURE_RGBA8UI
#pragma message("Note: Using Texture fmt GL_RGBA16F_ARB")
#else
// NOTE: the current issue with regular RGBA8 internal format of textures
// is that HW stores them as BGRA8. Therefore CUDA will see BGRA where users
// expected RGBA8. To prevent this issue, the driver team decided to prevent
// this to happen
// instead, use RGBA8UI which required the additional work of scaling the
// fragment shader
// output from 0-1 to 0-255. This is why we have some GLSL code, in this case
#pragma message("Note: Using Texture RGBA8UI + GLSL for rendering")
#endif
GLuint shDraw;

////////////////////////////////////////////////////////////////////////////////
// CMake 将两个文件链接到一起。这个 CPU 函数定义在 simpleCUDA2GL.cu 末尾，负责启动核函数。
extern "C" void launch_cudaProcess(dim3 grid, dim3 block, int sbytes, unsigned int *g_odata, int imgw);

// Forward declarations
void runStdProgram(int argc, char **argv);
void FreeResource();
void Cleanup(int iExitCode);

// GL functionality
bool initGL(int *argc, char **argv);

#ifdef USE_TEXSUBIMAGE2D
void createPBO(GLuint *pbo, struct cudaGraphicsResource **pbo_resource);
void deletePBO(GLuint *pbo);
#endif

void createTextureDst(GLuint *tex_cudaResult, unsigned int size_x, unsigned int size_y);
void deleteTexture(GLuint *tex);

// rendering callbacks
void display();
void idle();
void keyboard(unsigned char key, int x, int y);
void reshape(int w, int h);
void mainMenu(int i);

#ifdef USE_TEXSUBIMAGE2D
////////////////////////////////////////////////////////////////////////////////
//! Create PBO
////////////////////////////////////////////////////////////////////////////////
void createPBO(GLuint *pbo, struct cudaGraphicsResource **pbo_resource)
{
    // set up vertex data parameter
    // 512 × 512 = 262144 个像素，每个像素 4 个 GLubyte，共 1048576 字节（1 MiB）。
    num_texels    = image_width * image_height;
    num_values    = num_texels * 4;
    size_tex_data = sizeof(GLubyte) * num_values;
    void *data    = malloc(size_tex_data);

    // create buffer object
    // glGenBuffers 生成名称，glBufferData 建立存储。这里只借 GL_ARRAY_BUFFER 绑定它，
    // 到了 generateCUDAImage 会把同一对象绑定到 GL_PIXEL_UNPACK_BUFFER，作为纹理的数据源。
    // data 是一次性的主机缓冲区，free(data) 不释放 GL 存储。第一帧 CUDA 会覆盖所有像素。
    glGenBuffers(1, pbo);
    glBindBuffer(GL_ARRAY_BUFFER, *pbo);
    glBufferData(GL_ARRAY_BUFFER, size_tex_data, data, GL_DYNAMIC_DRAW);
    free(data);

    glBindBuffer(GL_ARRAY_BUFFER, 0);

    // register this buffer object with CUDA
    // 初始化时注册一次，写回 *pbo_resource。每帧只做映射和解除映射，退出时再注销。
    checkCudaErrors(cudaGraphicsGLRegisterBuffer(pbo_resource, *pbo, cudaGraphicsMapFlagsNone));

    SDK_CHECK_ERROR_GL();
}

void deletePBO(GLuint *pbo)
{
    glDeleteBuffers(1, pbo);
    SDK_CHECK_ERROR_GL();
    *pbo = 0;
}
#endif

const GLenum fbo_targets[] = {GL_COLOR_ATTACHMENT0_EXT,
                              GL_COLOR_ATTACHMENT1_EXT,
                              GL_COLOR_ATTACHMENT2_EXT,
                              GL_COLOR_ATTACHMENT3_EXT};

#ifndef USE_TEXSUBIMAGE2D
/*
 * 下面两个字符串由 initGLBuffers 编译、链接成 shDrawTex，在 displayImage 中启用。
 * 顶点着色器直接用 gl_Vertex 作为裁剪坐标，没有乘固定管线设置的投影矩阵。
 * 例如 glVertex3f(-1, -1, 0.5) 补上 w = 1，得到 (-1, -1, 0.5, 1)，除以 w 后仍在左下角。
 *
 * glTexCoord2f(u, v) 为当前顶点提供第 0 组纹理坐标，顶点着色器从 gl_MultiTexCoord0.xy
 * 取出这两个分量，传给 gl_TexCoord[0].xy。这里的 [0] 选第 0 组坐标，四个顶点各有自己的 UV。
 * 光栅化时 GL 根据顶点之间的位置插值，片段着色器拿到的就是当前片段的 UV。
 */
static const char *glsl_drawtex_vertshader_src = "void main(void)\n"
                                                 "{\n"
                                                 "	gl_Position = gl_Vertex;\n"
                                                 "	gl_TexCoord[0].xy = gl_MultiTexCoord0.xy;\n"
                                                 "}\n";

// texImage 决定采哪张纹理，gl_TexCoord[0].xy 决定采哪里。两者可以独立指定。
// usampler2D 读取无符号整数。蓝色像素先读到 (0, 0, 100, 0)，转为 vec4 后除以 255，
// 输出约 (0, 0, 0.392157, 0)。默认分支的 GL_RGBA8 在采样时已完成相同的归一化。
static const char *glsl_drawtex_fragshader_src = "#version 130\n"
                                                 "uniform usampler2D texImage;\n"
                                                 "void main()\n"
                                                 "{\n"
                                                 "   vec4 c = texture(texImage, gl_TexCoord[0].xy);\n"
                                                 "	gl_FragColor = c / 255.0;\n"
                                                 "}\n";
#endif

// 这段另行编译为 shDraw。本例显示整数纹理时启用的是上面的 shDrawTex。
static const char *glsl_draw_fragshader_src =
// WARNING: seems like the gl_FragColor doesn't want to output >1 colors...
// you need version 1.3 so you can define a uvec4 output...
// but MacOSX complains about not supporting 1.3 !!
// for now, the mode where we use RGBA8UI may not work properly for Apple : only
// RGBA16F works (default)
#if defined(__APPLE__) || defined(MACOSX)
    "void main()\n"
    "{"
    "  gl_FragColor = vec4(gl_Color * 255.0);\n"
    "}\n";
#else
    "#version 130\n"
    "out uvec4 FragColor;\n"
    "void main()\n"
    "{"
    "  FragColor = uvec4(gl_Color.xyz * 255.0, 255.0);\n"
    "}\n";
#endif

// copy image and process using CUDA
void generateCUDAImage()
{
    // run the Cuda kernel
    // 两个分支只需给核函数一段可按 unsigned int 下标写入的线性空间，每个像素占一个元素。
    unsigned int *out_data;

#ifdef USE_TEXSUBIMAGE2D
    // 映射 1 个资源，最后的 0 指默认流。先前的 GL 操作完成后，流中后续的 CUDA 工作才能开始。
    // 映射期间 GL 不再访问这个 PBO。每次映射后重新取指针，地址可能变化。
    checkCudaErrors(cudaGraphicsMapResources(1, &cuda_pbo_dest_resource, 0));
    size_t num_bytes;
    // API 返回错误码给 checkCudaErrors，两个输出参数分别接收设备地址和可访问字节数（这里为 1 MiB）。
    checkCudaErrors(cudaGraphicsResourceGetMappedPointer((void **)&out_data, &num_bytes, cuda_pbo_dest_resource));
// printf("CUDA mapped pointer of pbo_out: May access %ld bytes, expected %d\n",
// num_bytes, size_tex_data);
#else
    // initCUDABuffers 已经用 cudaMalloc 分配了显存。这里仅复制指针，稍后才映射目标纹理。
    out_data = cuda_dest_resource;
#endif
    // calculate grid size
    // 32 × 32 个块，每块 16 × 16 个线程，共 262144 个线程。默认宽高都是 16 的整数倍。
    // 网格用整数除法，核函数也没有边界判断。改成非整倍数时须一起处理网格和边缘线程。
    dim3 block(16, 16, 1);
    // dim3 block(16, 16, 1);
    dim3 grid(image_width / block.x, image_height / block.y, 1);
    // execute CUDA kernel
    // 从这里跳到 simpleCUDA2GL.cu。0 表示每块额外申请 0 字节，image_width 是每行的像素数。
    // 块 (2, 0) 的线程 (5, 10) 写出 out_data[5157]。CPU 从包装函数返回时，GPU 可能还在计算。
    launch_cudaProcess(grid, block, 0, out_data, image_width);

// CUDA generated data in cuda memory or in a mapped PBO made of BGRA 8 bits
// 2 solutions, here :
// - use glTexSubImage2D(), there is the potential to loose performance in
// possible hidden conversion
// - map the texture and blit the result thanks to CUDA API
#ifdef USE_TEXSUBIMAGE2D
    // 核函数和 Unmap 使用同一默认流。Unmap 保证流中之前的写入先于后续 GL 读取完成。
    // 到此 out_data 的本次使用期结束。不能 cudaFree(out_data)，缓冲区归 GL 管理。
    checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_pbo_dest_resource, 0));
    // UNPACK 选定像素来源 pbo_dest。PACK 用于反方向的读回，例如 glReadPixels。
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, pbo_dest);

    // 绑定目标纹理。更新第 0 级，从纹理坐标 (0, 0) 开始，覆盖整个 512 × 512 区域。
    // 此时绑定了 UNPACK 缓冲区，末尾的 NULL 是 PBO 内的起始字节偏移 0。
    // 例如从字节 20628 读到 00 00 64 00，按 GL_RGBA 和 GL_UNSIGNED_BYTE 写入纹素 (37, 10)。
    glBindTexture(GL_TEXTURE_2D, tex_cudaResult);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, image_width, image_height, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    SDK_CHECK_ERROR_GL();
    glBindBuffer(GL_PIXEL_PACK_BUFFER_ARB, 0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, 0);
#else
    // We want to copy cuda_dest_resource data to the texture
    // map buffer objects to get CUDA device pointers
    // 本分支映射的是 createTextureDst 注册的 GL 图像。Map 及取句柄本身还没有拷贝核函数的结果。
    cudaArray *texture_ptr;
    checkCudaErrors(cudaGraphicsMapResources(1, &cuda_tex_result_resource, 0));
    // 两个 0 分别选数组层 0 和原始分辨率的 mipmap 第 0 级。texture_ptr 是访问该子资源的
    // CUDA 数组句柄，仅在本次映射期间有效。不能像 out_data 那样用 [5157] 解引用。
    checkCudaErrors(cudaGraphicsSubResourceGetMappedArray(&texture_ptr, cuda_tex_result_resource, 0, 0));

    int num_texels    = image_width * image_height;
    int num_values    = num_texels * 4;
    int size_tex_data = sizeof(GLubyte) * num_values;
    // 这一步才移动数据。目标横向偏移为 0 字节、纵向偏移为 0 行，从 cuda_dest_resource
    // 拷贝整张图的 1 MiB。cudaMemcpyDeviceToDevice 表示两端都在设备上，CPU 无须接收像素。
    // 默认流保证先写完再拷贝。cudaMemcpyToArray 已弃用，新代码可用 cudaMemcpy2DToArray
    // 明确给出本例的源行跨度和每行拷贝宽度（均为 2048 字节），以及行数 512。
    checkCudaErrors(cudaMemcpyToArray(texture_ptr, 0, 0, cuda_dest_resource, size_tex_data, cudaMemcpyDeviceToDevice));

    // 解除映射后，后续 GL 绘制能读取这次更新的纹理。GL 拥有纹理，不能 cudaFreeArray(texture_ptr)。
    checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_tex_result_resource, 0));
#endif
}

// display image to the screen as textured quad
void displayImage(GLuint texture)
{
    // display 传入 tex_cudaResult。关掉深度测试和光照，固定管线下用纹理颜色直接替换顶点颜色。
    glBindTexture(GL_TEXTURE_2D, texture);
    glEnable(GL_TEXTURE_2D);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_LIGHTING);
    glTexEnvf(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);

    /*
     * 默认分支的顶点如何落在窗口左下角？
     *   模型坐标 → ModelView → 相机坐标 → Projection → 裁剪坐标 → 除以 w → NDC → 视口 → 窗口。
     *   glPushMatrix 保存 initGL 设置的投影。载入单位矩阵后，glOrtho 的六个参数依次是
     *   left、right、bottom、top、near、far。本例正交投影只把 z 取反，ModelView 也是单位矩阵。
     *   左下顶点经过投影得到 (-1, -1, -0.5, 1)，w = 1，透视除法后 NDC 为 (-1, -1, -0.5)。
     *   默认视口下，窗口 x = (NDC.x + 1) × 512 / 2，y 同理。(-1, -1) 到达窗口边界 (0, 0)，
     *   NDC 中心 (0, 0) 则到达 (256, 256)。左下第一个像素的中心在 (0.5, 0.5)。
     *   映射纹理分支的顶点着色器直接输出裁剪坐标，z 为 +0.5。两个分支的 x、y 相同。
     */
    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadIdentity();
    glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glViewport(0, 0, window_width, window_height);

// if the texture is a 8 bits UI, scale the fetch with a GLSL shader
#ifndef USE_TEXSUBIMAGE2D
    // 启用整数纹理的着色器。id 是 uniform 在此程序中的位置，glUniform1i 写入的 0 选纹理单元 0。
    // 该单元绑定了上面的 texture。纹理对象名、纹理单元编号和 gl_TexCoord 的坐标组编号各有用途。
    glUseProgram(shDrawTex);
    GLint id = glGetUniformLocation(shDrawTex, "texImage");
    glUniform1i(id, 0); // texture unit 0 to "texImage"
    SDK_CHECK_ERROR_GL();
#endif

    /*
     * glTexCoord2f 先设置当前 UV，紧跟的 glVertex3f 提交带有这组 UV 的顶点。
     * 四对调用依次提交左下、右下、右上、左上四个角。下面只画顶点的 x、y。
     *
     *   (-1, 1) 配 UV(0, 1) ┌─────────────────────┐ (1, 1) 配 UV(1, 1)
     *                       │  中心 UV(0.5, 0.5)  │
     *  (-1, -1) 配 UV(0, 0) └─────────────────────┘ (1, -1) 配 UV(1, 0)
     *
     * 顶点位置决定四边形画在哪里，UV 决定各个角贴哪部分纹理。第一对调用把 UV 原点贴在左下角。
     * 默认窗口和纹理等大。窗口像素 (37, 10) 的中心插值得到 UV (37.5/512, 10.5/512)，
     * GL_NEAREST 恰好取到 CUDA 写的纹素 (37, 10)。若仅将四个 v 都改成 1-v，四边形位置不变，
     * 同一个窗口像素将读到纹素 (37, 501)，蓝色变为紫色。可在离线图中切换验证。
     */
    glBegin(GL_QUADS);
    glTexCoord2f(0.0, 0.0);
    glVertex3f(-1.0, -1.0, 0.5);
    glTexCoord2f(1.0, 0.0);
    glVertex3f(1.0, -1.0, 0.5);
    glTexCoord2f(1.0, 1.0);
    glVertex3f(1.0, 1.0, 0.5);
    glTexCoord2f(0.0, 1.0);
    glVertex3f(-1.0, 1.0, 0.5);
    glEnd();

    // 取回绘制前保存的投影矩阵。整数纹理分支还要结束本次着色器程序的使用。
    glMatrixMode(GL_PROJECTION);
    glPopMatrix();

    glDisable(GL_TEXTURE_2D);

#ifndef USE_TEXSUBIMAGE2D
    glUseProgram(0);
#endif
    SDK_CHECK_ERROR_GL();
}

////////////////////////////////////////////////////////////////////////////////
//! Display callback
////////////////////////////////////////////////////////////////////////////////
void display()
{
    sdkStartTimer(&timer);

    // 一帧的两个阶段。先生成并更新纹理，再把纹理贴到覆盖整个窗口的四边形上。
    if (enable_cuda) {
        generateCUDAImage();
        displayImage(tex_cudaResult);
    }

    // NOTE: I needed to add this call so the timing is consistent.
    // Need to investigate why
    // CPU 在计时结束前等待当前设备上先前提交的 CUDA 工作。CUDA 与 GL 的交接已由 Map/Unmap 保证。
    // 计时包含主机调用开销。这里不能保证 GL 已完成绘制，交换缓冲和读回校验也都在计时区间外。
    cudaDeviceSynchronize();
    sdkStopTimer(&timer);

    // flip backbuffer
    // GLUT_DOUBLE 创建的前后缓冲负责显示与绘制。PBO 是更新纹理的数据来源，和这两个缓冲用途不同。
    glutSwapBuffers();

    // If specified, Check rendering against reference,
    if (ref_file && g_CheckRender && g_CheckRender->IsQAReadback()) {
        static int pass = 0;

        // 指定 -file 后，跳过第一次 display 的校验，第二次才把画面读回 CPU 与参考图比较。
        // savePPM 的 true 让 Common/rendercheck_gl.h 反转行序。窗口从下数第 10 行对应
        // PPM 从上数第 511 - 10 = 501 行（均从 0 开始）。这次翻行只影响保存的文件。
        if (pass > 0) {
            g_CheckRender->readback(window_width, window_height);
            char currentOutputPPM[256];
            sprintf(currentOutputPPM, "kilt.ppm");
            g_CheckRender->savePPM(currentOutputPPM, true, NULL);

            if (!g_CheckRender->PPMvsPPM(currentOutputPPM, sdkFindFilePath(ref_file, pArgv[0]), MAX_EPSILON, 0.30f)) {
                g_TotalErrors++;
            }

            Cleanup((g_TotalErrors == 0) ? EXIT_SUCCESS : EXIT_FAILURE);
        }

        pass++;
    }

    // Update fps counter, fps/title display and log
    // 标题里的 fps 按计时区间的平均毫秒数换算，未计入两次重绘之间 GLUT 等待事件的时间。
    if (++fpsCount == fpsLimit) {
        char  cTitle[256];
        float fps = 1000.0f / sdkGetAverageTimerValue(&timer);
        sprintf(cTitle, "CUDA GL Post Processing (%d x %d): %.1f fps", window_width, window_height, fps);
        glutSetWindowTitle(cTitle);
        // printf("%s\n", cTitle);
        fpsCount = 0;
        fpsLimit = (int)((fps > 1.0f) ? fps : 1.0f);
        sdkResetTimer(&timer);
    }
}

void timerEvent(int value)
{
    // 请求 GLUT 在事件循环中重绘，再约定 10 ms 后触发下一次定时回调。实际间隔受事件处理影响。
    glutPostRedisplay();
    glutTimerFunc(REFRESH_DELAY, timerEvent, 0);
}

////////////////////////////////////////////////////////////////////////////////
//! Keyboard events handler
////////////////////////////////////////////////////////////////////////////////
void keyboard(unsigned char key, int /*x*/, int /*y*/)
{
    switch (key) {
    case (27):
        Cleanup(EXIT_SUCCESS);
        break;

    case ' ':
        // 空格只切换 display 中是否生成和绘制图像。两种资源交换方式由编译期的宏决定。
        enable_cuda ^= 1;
#ifdef USE_TEXTURE_RGBA8UI

        if (enable_cuda) {
            glClearColorIuiEXT(128, 128, 128, 255);
        }
        else {
            glClearColor(0.5, 0.5, 0.5, 1.0);
        }

#endif
        break;
    }
}

void reshape(int w, int h)
{
    // 下一次 displayImage 用新的视口缩放四边形。CUDA 仍计算 512 × 512，窗口和纹素可能不再一一对应。
    window_width  = w;
    window_height = h;
}

void mainMenu(int i) { keyboard((unsigned char)i, 0, 0); }

////////////////////////////////////////////////////////////////////////////////
//!
////////////////////////////////////////////////////////////////////////////////
void createTextureDst(GLuint *tex_cudaResult, unsigned int size_x, unsigned int size_y)
{
    // create a texture
    glGenTextures(1, tex_cudaResult);
    glBindTexture(GL_TEXTURE_2D, *tex_cudaResult);

    // set basic parameters
    // S、T 对应纹理的 u、v 方向。越界时取边缘，缩小和放大都选最近的一个纹素。
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

#ifdef USE_TEXSUBIMAGE2D
    // 初始化时没有绑定 UNPACK 缓冲区，NULL 只要求分配第 0 级存储，不提供初始像素。
    // 之后每帧调用 glTexSubImage2D 时已经绑定 PBO，同样的 NULL 就表示从缓冲区开头读取。
    // GL_RGBA8 每通道存 8 位无符号归一化数。采样时 100 对应 100/255，约 0.392157。
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, size_x, size_y, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    SDK_CHECK_ERROR_GL();
#else
    // UI 表示无符号整数。每通道仍占 8 位，usampler2D 读到 100 后由片段着色器手动除以 255。
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8UI_EXT, size_x, size_y, 0, GL_RGBA_INTEGER_EXT, GL_UNSIGNED_BYTE, NULL);
    SDK_CHECK_ERROR_GL();
    // register this texture with CUDA
    // RegisterImage 注册这张 GL 纹理，写回 cuda_tex_result_resource。WriteDiscard 表明 CUDA
    // 会完整覆盖这一级纹理，不读取上一帧的数据。这里仅有第 0 级，每帧都更新整个区域。
    checkCudaErrors(cudaGraphicsGLRegisterImage(
        &cuda_tex_result_resource, *tex_cudaResult, GL_TEXTURE_2D, cudaGraphicsMapFlagsWriteDiscard));
#endif
}

////////////////////////////////////////////////////////////////////////////////
//!
////////////////////////////////////////////////////////////////////////////////
void deleteTexture(GLuint *tex)
{
    glDeleteTextures(1, tex);
    SDK_CHECK_ERROR_GL();

    *tex = 0;
}

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    // 两种显示路径都需要 GL 上下文。即使传了 -file，也要先画出画面才能比对参考图。
#if defined(__linux__)
    char *Xstatus = getenv("DISPLAY");
    if (Xstatus == NULL) {
        printf("Waiving execution as X server is not running\n");
        exit(EXIT_WAIVED);
    }
    setenv("DISPLAY", ":0", 0);
#endif

    printf("%s Starting...\n\n", argv[0]);

    if (checkCmdLineFlag(argc, (const char **)argv, "file")) {
        getCmdLineArgumentString(argc, (const char **)argv, "file", &ref_file);
    }

    pArgc = &argc;
    pArgv = argv;

    // use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    if (checkCmdLineFlag(argc, (const char **)argv, "device")) {
        printf("[%s]\n", argv[0]);
        printf("   Does not explicitly support -device=n\n");
        printf("   This sample requires OpenGL.  Only -file=<reference> are "
               "supported\n");
        printf("exiting...\n");
        exit(EXIT_WAIVED);
    }

    if (ref_file) {
        printf("(Test with OpenGL verification)\n");
        runStdProgram(argc, argv);
    }
    else {
        printf("(Interactive OpenGL Demo)\n");
        runStdProgram(argc, argv);
    }

    exit(EXIT_SUCCESS);
}

////////////////////////////////////////////////////////////////////////////////
//!
////////////////////////////////////////////////////////////////////////////////
void FreeResource()
{
    sdkDeleteTimer(&timer);

// unregister this buffer object with CUDA
//    checkCudaErrors(cudaGraphicsUnregisterResource(cuda_tex_screen_resource));
#ifdef USE_TEXSUBIMAGE2D
    // 每帧 Unmap 只结束当次访问。退出时还要注销注册关系，最后由 GL 删除缓冲区。
    checkCudaErrors(cudaGraphicsUnregisterResource(cuda_pbo_dest_resource));
    deletePBO(&pbo_dest);
#else
    // cudaFree 只释放 initCUDABuffers 分配的线性显存。原例此分支没有显式注销已注册的纹理。
    // 完整的清理顺序还应在删除 tex_cudaResult 之前调用 cudaGraphicsUnregisterResource(cuda_tex_result_resource)。
    cudaFree(cuda_dest_resource);
#endif
    deleteTexture(&tex_screen);
    deleteTexture(&tex_cudaResult);

    if (iGLUTWindowHandle) {
        glutDestroyWindow(iGLUTWindowHandle);
    }

    // finalize logs and leave
    printf("simpleCUDA2GL Exiting...\n");
}

void Cleanup(int iExitCode)
{
    FreeResource();
    printf("PPM Images are %s\n", (iExitCode == EXIT_SUCCESS) ? "Matching" : "Not Matching");
    exit(iExitCode);
}

////////////////////////////////////////////////////////////////////////////////
//!
////////////////////////////////////////////////////////////////////////////////
GLuint compileGLSLprogram(const char *vertex_shader_src, const char *fragment_shader_src)
{
    // v、f 是顶点和片段着色器对象。分别编译、检查并附加到 p，链接后用 glUseProgram(p) 启用。
    GLuint v, f, p = 0;

    p = glCreateProgram();

    if (vertex_shader_src) {
        v = glCreateShader(GL_VERTEX_SHADER);
        glShaderSource(v, 1, &vertex_shader_src, NULL);
        glCompileShader(v);

        // check if shader compiled
        GLint compiled = 0;
        glGetShaderiv(v, GL_COMPILE_STATUS, &compiled);

        if (!compiled) {
            // #ifdef NV_REPORT_COMPILE_ERRORS
            char temp[256] = "";
            glGetShaderInfoLog(v, 256, NULL, temp);
            printf("Vtx Compile failed:\n%s\n", temp);
            // #endif
            glDeleteShader(v);
            return 0;
        }
        else {
            glAttachShader(p, v);
        }
    }

    if (fragment_shader_src) {
        f = glCreateShader(GL_FRAGMENT_SHADER);
        glShaderSource(f, 1, &fragment_shader_src, NULL);
        glCompileShader(f);

        // check if shader compiled
        GLint compiled = 0;
        glGetShaderiv(f, GL_COMPILE_STATUS, &compiled);

        if (!compiled) {
            // #ifdef NV_REPORT_COMPILE_ERRORS
            char temp[256] = "";
            glGetShaderInfoLog(f, 256, NULL, temp);
            printf("frag Compile failed:\n%s\n", temp);
            // #endif
            glDeleteShader(f);
            return 0;
        }
        else {
            glAttachShader(p, f);
        }
    }

    glLinkProgram(p);

    // 下方读的是程序日志长度。判断链接是否成功应查询 GL_LINK_STATUS，日志也可能只含警告。
    int infologLength = 0;
    int charsWritten  = 0;

    glGetProgramiv(p, GL_INFO_LOG_LENGTH, (GLint *)&infologLength);

    if (infologLength > 0) {
        char *infoLog = (char *)malloc(infologLength);
        glGetProgramInfoLog(p, infologLength, (GLsizei *)&charsWritten, infoLog);
        printf("Shader compilation error: %s\n", infoLog);
        free(infoLog);
    }

    return p;
}

////////////////////////////////////////////////////////////////////////////////
//! Allocate the "render target" of CUDA
////////////////////////////////////////////////////////////////////////////////
#ifndef USE_TEXSUBIMAGE2D
void initCUDABuffers()
{
    // set up vertex data parameter
    // 仅映射纹理分支需要这块独立的 1 MiB 线性显存，供核函数按 y * imgw + x 写入。
    // 若要像 simpleSurfaceWrite 一样直接写入映射数组，需以支持 Surface 写入的标志注册图像，
    // 再用映射得到的数组创建 Surface 对象，让核函数改用 surf2Dwrite。本例先写线性显存再拷贝。
    num_texels    = image_width * image_height;
    num_values    = num_texels * 4;
    size_tex_data = sizeof(GLubyte) * num_values;
    checkCudaErrors(cudaMalloc((void **)&cuda_dest_resource, size_tex_data));
    // checkCudaErrors(cudaHostAlloc((void**)&cuda_dest_resource, size_tex_data,
    // ));
}
#endif

////////////////////////////////////////////////////////////////////////////////
//!
////////////////////////////////////////////////////////////////////////////////
void initGLBuffers()
{
// create pbo
#ifdef USE_TEXSUBIMAGE2D
    createPBO(&pbo_dest, &cuda_pbo_dest_resource);
#endif
    // create texture that will receive the result of CUDA
    createTextureDst(&tex_cudaResult, image_width, image_height);
    // load shader programs
    shDraw = compileGLSLprogram(NULL, glsl_draw_fragshader_src);

#ifndef USE_TEXSUBIMAGE2D
    shDrawTex = compileGLSLprogram(glsl_drawtex_vertshader_src, glsl_drawtex_fragshader_src);
#endif
    SDK_CHECK_ERROR_GL();
}

////////////////////////////////////////////////////////////////////////////////
//! Run standard demo loop with or without GL verification
////////////////////////////////////////////////////////////////////////////////
void runStdProgram(int argc, char **argv)
{
    // 先建 GL 上下文，再选 CUDA 设备。多 GPU 时要注意，findCudaDevice 按算力选卡，未检查 GL 用的是哪张卡。
    // First initialize OpenGL context, so we can properly set the GL for CUDA.
    // This is necessary in order to achieve optimal performance with OpenGL/CUDA
    // interop.
    if (false == initGL(&argc, argv)) {
        return;
    }

    // Now initialize CUDA context (GL context has been created already)
    findCudaDevice(argc, (const char **)argv);

    sdkCreateTimer(&timer);
    sdkResetTimer(&timer);

    // register callbacks
    // 这里把回调函数地址交给 GLUT。下方完成资源初始化、进入 glutMainLoop 后才会回调 display。
    glutDisplayFunc(display);
    glutKeyboardFunc(keyboard);
    glutReshapeFunc(reshape);
    glutTimerFunc(REFRESH_DELAY, timerEvent, 0);

    // create menu
    glutCreateMenu(mainMenu);
    glutAddMenuEntry("Quit (esc)", '\033');
    glutAttachMenu(GLUT_RIGHT_BUTTON);

    // 默认分支创建 PBO 和二维纹理。另一分支注册整数纹理、编译 shDrawTex，再单独申请 CUDA 显存。
    initGLBuffers();
#ifndef USE_TEXSUBIMAGE2D
    initCUDABuffers();
#endif

    // Creating the Auto-Validation Code
    if (ref_file) {
        g_CheckRender = new CheckBackBuffer(window_width, window_height, 4);
        g_CheckRender->setPixelFormat(GL_RGBA);
        g_CheckRender->setExecPath(argv[0]);
        g_CheckRender->EnableQAReadback(true);
    }

    printf("\n"
           "\tControls\n"
           "\t(right click mouse button for Menu)\n"
           "\t[esc] - Quit\n\n");

    // start rendering mainloop
    glutMainLoop();

    // Normally unused return path
    Cleanup(EXIT_SUCCESS);
}

////////////////////////////////////////////////////////////////////////////////
//! Initialize GL
////////////////////////////////////////////////////////////////////////////////
bool initGL(int *argc, char **argv)
{
    // Create GL context
    glutInit(argc, argv);
    glutInitDisplayMode(GLUT_RGBA | GLUT_ALPHA | GLUT_DOUBLE | GLUT_DEPTH);
    glutInitWindowSize(window_width, window_height);
    iGLUTWindowHandle = glutCreateWindow("CUDA OpenGL post-processing");

    // initialize necessary OpenGL extensions
    if (!isGLVersionSupported(2, 0)
        || !areGLExtensionsSupported("GL_ARB_pixel_buffer_object "
                                     "GL_EXT_framebuffer_object")) {
        printf("ERROR: Support for necessary OpenGL extensions missing.");
        fflush(stderr);
        return false;
    }

// default initialization
#ifndef USE_TEXTURE_RGBA8UI
    glClearColor(0.5, 0.5, 0.5, 1.0);
#else
    glClearColorIuiEXT(128, 128, 128, 255);
#endif
    glDisable(GL_DEPTH_TEST);

    // viewport
    glViewport(0, 0, window_width, window_height);

    // projection
    // 这里初始化透视投影。画全屏四边形时 displayImage 会临时换成正交投影，结束后再恢复。
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluPerspective(60.0, (GLfloat)window_width / (GLfloat)window_height, 0.1f, 10.0f);

    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);

    glEnable(GL_LIGHT0);
    float red[]   = {1.0f, 0.1f, 0.1f, 1.0f};
    float white[] = {1.0f, 1.0f, 1.0f, 1.0f};
    glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE, red);
    glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, white);
    glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 60.0f);

    SDK_CHECK_ERROR_GL();

    return true;
}

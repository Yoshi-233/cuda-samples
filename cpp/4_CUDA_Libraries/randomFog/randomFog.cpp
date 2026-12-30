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

// OpenGL Graphics includes
#include <helper_gl.h>
#if defined(__APPLE__) || defined(MACOSX)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <GLUT/glut.h>
#else
#include <GL/freeglut.h>
#endif

// CUDA Library Headers
#include <cuda_gl_interop.h>
#include <curand.h>

// CUDA utilities and system includes
#include <helper_cuda.h>
#include <rendercheck_gl.h>

// System includes
#include <iomanip>
#include <math.h>
#include <sstream>
#include <stdexcept>

// Includes
#include "rng.h"

// standard utility and system includes
#include <helper_timer.h>

// SDK information
static const char *printfFile = "randomFog.txt";

// RNG instance
// 【阅读路线】main 构造 RNG → createCube 的一个点 → rng.cpp 的 getNextU01 和 generateBatch → createSphere。
// 最后看下面的 glVertexPointer 与 drawPoints。打开同目录 randomFog.html，可固定点号对照三种生成器。
// 名字里的 Fog 指密集点云的外观。实际画的是 GL_POINTS，重点是观察取样分布，没有计算雾的散射或透射率。
RNG *g_pRng = NULL;

// CheckRender instance (for QA)
CheckRender *g_pCheckRender = NULL;

// Simple struct which contains the position and color of a vertex
// 一个点按 x、y、z、r、g、b 依次存 6 个浮点数，本次 sizeof(SVertex)=24。前三个是坐标，后三个是颜色。
struct SVertex
{
    GLfloat x, y, z;
    GLfloat r, g, b;
};

// Data for the vertices
// 这是主机端顶点数组。GPU 通过 cuRAND 批量生成 U，CPU 拿到 U 后做几何变换并填写此数组。
SVertex *g_pVertices = NULL;
// g_nVertices 是最多能画多少个点，g_nVerticesPopulated 是本次生成和绘制的点数，末尾另留六个轴端点。
int      g_nVertices;          // Size of the vertex array
int      g_nVerticesPopulated; // Number currently populated

// Control the randomness
// 这些计数表示取出后丢弃多少个标量，也会消耗缓存。立方体依次在 X、Y、Z 后跳过，对球体则要看具体顺序。
int nSkip1 = 0; // Number of samples to discard between x,y
int nSkip2 = 0; // Number of samples to discard between y,z
int nSkip3 = 0; // Number of samples to discard between z,x

// Control the display
enum Shape_t { Sphere, SphericalShell, Cube, Plane };
// 初次启动生成实心球。先看 createCube，能把取数顺序和几何变换分开。按 b 可切换到立方体。
Shape_t g_currentShape = Sphere;
bool    g_bShowAxes    = true;
bool    g_bTenXZoom    = false;
bool    g_bAutoRotate  = true;
int     g_lastShapeX   = 1024;
int     g_lastShapeY   = 1024;
float   g_xRotated     = 0.0f;
float   g_yRotated     = 0.0f;

const float PI = 3.14159265359f;

// 【最直观的入口】CPU 每次循环生成一个顶点。这里没有显式 CUDA 线程号，GPU 内部线程的安排由 cuRAND 负责。
void createCube(void)
{
    int startVertex = 0;

    // 每次从第 0 个点开始覆盖。点号从 0 计，零跳过时点 i 对应本次取数的第 3i、3i+1、3i+2 项。
    for (int i = startVertex; i < g_nVerticesPopulated; i++) {
        // getNextU01 返回 (0,1] 内的均匀样本。2U−1 将坐标映到边长为 2 的立方体，极小的正数经 float 舍入也可能得到 −1。
        // 例子从三维普通 Sobol 的起点开始。点 2 读第 6、7、8 项。原始数组按维度分段，X 来自下标 2，值 0.75 → 0.5。
        g_pVertices[i].x = (g_pRng->getNextU01() - .5f) * 2;

        // nSkip1=1 时会消耗 X 之后那个数。此时后两个坐标与下一点的起始位置都变了，不能再机械地套用 3i。
        for (int j = 0; j < nSkip1; j++) {
            g_pRng->getNextU01();
        }

        // 继续上面的零跳过示例，Y 来自第二段下标 33333+2=33335，值 0.25 → −0.5。
        g_pVertices[i].y = (g_pRng->getNextU01() - .5f) * 2;

        for (int j = 0; j < nSkip2; j++) {
            g_pRng->getNextU01();
        }

        // Z 来自第三段下标 66666+2=66668，值 0.25 → −0.5。最终顶点 2 的位置为 (0.5,−0.5,−0.5)。
        g_pVertices[i].z = (g_pRng->getNextU01() - .5f) * 2;

        // nSkip3 控制 Z 与下一点 X 之间的间隔。取一个立方体点总共消耗 3+nSkip1+nSkip2+nSkip3 个标量。
        for (int j = 0; j < nSkip3; j++) {
            g_pRng->getNextU01();
        }

        // 所有样本都画成白点。点与点之间哪里密、哪里疏，来自坐标的分布。
        g_pVertices[i].r = 1.0f;
        g_pVertices[i].g = 1.0f;
        g_pVertices[i].b = 1.0f;
    }
}

// 平面只需两个坐标，适合用二维 Sobol。若设置三维却每点只消费两项，连续顶点会跨多维样本拼接。
void createPlane(void)
{
    int startVertex = 0;

    for (int i = startVertex; i < g_nVerticesPopulated; i++) {
        g_pVertices[i].x = (g_pRng->getNextU01() - .5f) * 2;

        for (int j = 0; j < nSkip1; j++) {
            g_pRng->getNextU01();
        }

        g_pVertices[i].y = (g_pRng->getNextU01() - .5f) * 2;

        for (int j = 0; j < nSkip2; j++) {
            g_pRng->getNextU01();
        }

        // 固定 Z=0，无须再抽取第三个数。零跳过时 20 万个点共消费 40 万个 float。
        g_pVertices[i].z = 0.0f;

        g_pVertices[i].r = 1.0f;
        g_pVertices[i].g = 1.0f;
        g_pVertices[i].b = 1.0f;
    }
}

// 【默认形状】实心球和球壳共用此函数。实心球依次取半径、方位角和纬度所需的三个 U，球壳只取后两个。
void createSphere(void)
{
    int startVertex = 0;

    for (int i = startVertex; i < g_nVerticesPopulated; i++) {
        float r;
        float rho;
        float theta;

        // 等体积取样的要点是半径 r 以内的概率等于 r³。半径 0.5 的内球仅占总体积 1/8，不能让一半的点都挤在里面。
        if (g_currentShape == Sphere) {
            // 令 U 均匀，取 r=U^(1/3)。这样 r≤0.5 等价于 U≤0.125。默认 20 万个点期望约 25000 个在内球。
            r = g_pRng->getNextU01();
            // 默认 XORWOW，种子 12345。T400 实测第一个 U≈0.298899，得到 r≈0.668613。半径不直接等于第一个 U。
            r = powf(r, 1.f / 3.f);

            // 实心球先在半径后执行 nSkip3。球壳固定 r=1，连同这里的跳过步骤一起省去。
            for (int j = 0; j < nSkip3; j++) {
                g_pRng->getNextU01();
            }
        }
        else {
            // 每个点离球心同样远，旋转时能看到球壳。表面点沿视线投影到平面后边缘更密是正常现象。
            r = 1.0f;
        }

        // 方位角绕 Z 轴转一圈。实测第二个 U≈0.728137，rho≈4.575018 弧度。
        rho = g_pRng->getNextU01() * PI * 2.0f;

        for (int j = 0; j < nSkip1; j++) {
            g_pRng->getNextU01();
        }

        // 先让单位球面上的高度 sin(theta) 均匀落在 −1 到 1 之间，再取反正弦得到纬度。
        // 球面上等高度的横向窄带面积相同。若直接把纬度均分，两极附近更小的带会分到过多样本。
        theta = (g_pRng->getNextU01() * 2.0f) - 1.0f;
        // 第三个 U≈0.116624，sin(theta)≈−0.766753，theta≈−0.873767 弧度。
        theta = asin(theta);

        for (int j = 0; j < nSkip2; j++) {
            g_pRng->getNextU01();
        }

        // r×cos(theta) 是 XY 平面上的投影半径，用 rho 分解成 X 和 Y。这里 theta 在 [−π/2,π/2] 内。
        g_pVertices[i].x = r * fabs(cos(theta)) * cos(rho);
        g_pVertices[i].y = r * fabs(cos(theta)) * sin(rho);
        // Z 直接用半径乘纬度正弦。首点坐标约 (−0.058776,−0.425168,−0.512661)，可从 randomFog.bin 的前三项核对。
        g_pVertices[i].z = r * sin(theta);

        g_pVertices[i].r = 1.0f;
        g_pVertices[i].g = 1.0f;
        g_pVertices[i].b = 1.0f;
    }
}

// 六个轴端点占用数组最后六项，依次是 Z、Y、X 各两个端点。即使减少显示点数，端点的下标也不变。
void createAxes(void)
{
    // z axis:
    g_pVertices[200000].x = 0.0f;
    g_pVertices[200000].y = 0.0f;
    g_pVertices[200000].z = -1.5f;
    g_pVertices[200001].x = 0.0f;
    g_pVertices[200001].y = 0.0f;
    g_pVertices[200001].z = 1.5f;
    g_pVertices[200000].r = 1.0f;
    g_pVertices[200000].g = 0.0f;
    g_pVertices[200000].b = 0.0f;
    g_pVertices[200001].r = 0.0f;
    g_pVertices[200001].g = 1.0f;
    g_pVertices[200001].b = 1.0f;
    // y axis:
    g_pVertices[200002].x = 0.0f;
    g_pVertices[200002].y = -1.5f;
    g_pVertices[200002].z = 0.0f;
    g_pVertices[200003].x = 0.0f;
    g_pVertices[200003].y = 1.5f;
    g_pVertices[200003].z = 0.0f;
    g_pVertices[200002].r = 0.0f;
    g_pVertices[200002].g = 1.0f;
    g_pVertices[200002].b = 0.0f;
    g_pVertices[200003].r = 1.0f;
    g_pVertices[200003].g = 0.0f;
    g_pVertices[200003].b = 1.0f;
    // x axis:
    g_pVertices[200004].x = -1.5f;
    g_pVertices[200004].y = 0.0f;
    g_pVertices[200004].z = 0.0f;
    g_pVertices[200005].x = 1.5f;
    g_pVertices[200005].y = 0.0f;
    g_pVertices[200005].z = 0.0f;
    g_pVertices[200004].r = 0.0f;
    g_pVertices[200004].g = 0.0f;
    g_pVertices[200004].b = 1.0f;
    g_pVertices[200005].r = 1.0f;
    g_pVertices[200005].g = 1.0f;
    g_pVertices[200005].b = 0.0f;
}

void drawPoints(void)
{
    if (g_bShowAxes) {
        // glDrawArrays 的第二个参数是首顶点编号，第三个是顶点数。每次从尾部取两个点画一根轴。
        glDrawArrays(GL_LINE_STRIP, 200000, 2);
        glDrawArrays(GL_LINE_STRIP, 200002, 2);
        glDrawArrays(GL_LINE_STRIP, 200004, 2);
    }

    // 每个样本各画一个点，起点 0，共 g_nVerticesPopulated 个。显示时不会把相邻点连接成三角形。
    glDrawArrays(GL_POINTS, 0, g_nVerticesPopulated);
}

void drawText(void)
{
    using std::string;
    using std::stringstream;

    // 临时保存模型视图矩阵，用单位矩阵放置文字，最后恢复，标签不会跟随点云旋转。
    glPushMatrix();
    glLoadIdentity();
    glRasterPos2f(-1.2f, 1.2f);

    string       infoString;
    stringstream ss;
    // 屏幕标签列出当前生成器、种子或维数、跳过的数量和点数。普通 Sobol 与扰乱版共享维数设置。
    g_pRng->getInfoString(infoString);
    ss << " skip1=" << nSkip1;
    ss << " skip2=" << nSkip2;
    ss << " skip3=" << nSkip3;
    ss << " points=" << g_nVerticesPopulated;
    infoString.append(ss.str());

    for (unsigned int i = 0; i < infoString.size(); i++) {
        glutBitmapCharacter(GLUT_BITMAP_HELVETICA_12, infoString[i]);
    }

    glPopMatrix();
}

void reshape(int x, int y)
{
    float xScale;
    float yScale;

    g_lastShapeX = x;
    g_lastShapeY = y;

    // Check if shape is visible
    if (x == 0 || y == 0) {
        return;
    }

    // Set a new projection matrix
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();

    // 窗口较长的那个方向按宽高比扩大可见范围，保持球在屏幕上不会被压成椭圆。
    // Adjust fit
    if (y > x) {
        xScale = 1.0f;
        yScale = (float)y / x;
    }
    else {
        xScale = (float)x / y;
        yScale = 1.0f;
    }

    // Angle of view:40 degrees
    // Near clipping plane distance: 10.0 (default)
    // Far clipping plane distance: 10.0 (default)
    // 下面实际用正交投影。切换 10 倍放大时，水平和竖直范围都缩为原来的 1/10，不改变点的半径公式。
    if (g_bTenXZoom) {
        glOrtho(-.15f * xScale, .15f * xScale, -.15f * yScale, .15f * yScale, -5.0f, 5.0f);
    }
    else {
        glOrtho(-1.5f * xScale, 1.5f * xScale, -1.5f * yScale, 1.5f * yScale, -10.0f, 10.0f);
    }

    // Use the whole window for rendering
    glViewport(0, 0, x, y);
    glMatrixMode(GL_MODELVIEW);
}

void display(void)
{
    glClear(GL_COLOR_BUFFER_BIT);
    glLoadIdentity();
    // 平移和旋转改变观察结果。drawPoints 读取当前的顶点数组，单独重画不会再调用 cuRAND。
    glTranslatef(0.0f, 0.0f, -4.0f);
    glRotatef(g_yRotated, 0.0f, 1.0f, 0.0f);
    glRotatef(g_xRotated, 1.0f, 0.0f, 0.0f);
    drawPoints();
    drawText();
    glFlush();
    glutSwapBuffers();
}

void idle(void)
{
    // 空闲回调按次数累计两个旋转角度。调用 display 而非 reCreate，所以旋转中的同一个点始终有原来的坐标。
    if (g_bAutoRotate) {
        g_yRotated += 0.1f;

        if (g_yRotated >= 360.0f) {
            g_yRotated -= 360.0f;
        }

        g_xRotated += 0.05f;

        if (g_xRotated >= 360.0f) {
            g_xRotated -= 360.0f;
        }

        display();
    }
}

// reCreate 会继续向 RNG 要数，重填整个点集，再调用 display。只改相机时可与上方的 idle 对照。
void reCreate(void)
{
    switch (g_currentShape) {
    case Sphere:
    case SphericalShell:
        createSphere();
        break;

    case Cube:
        createCube();
        break;

    default:
        createPlane();
    }

    display();
}

void cleanup(int code)
{
    // delete 触发 rng.cpp 中的析构函数，销毁生成器并释放主机、设备两份样本缓存。
    if (g_pRng) {
        delete g_pRng;
        g_pRng = NULL;
    }

    if (g_pVertices) {
        // 这份顶点存储来自 new[]，与 RNG 的 malloc 和 cudaMalloc 两块内存分别释放。
        delete[] g_pVertices;
        g_pVertices = NULL;
    }

    if (g_pCheckRender) {
        delete g_pCheckRender;
        g_pCheckRender = NULL;
    }

    exit(code);
}

void glutClose() { cleanup(EXIT_SUCCESS); }

void keyboard(unsigned char key, int x, int y)
{
    switch (key) {
    // s、e、b、p 分别生成实心球、球壳、立方体、平面。换形状默认从当前取数位置继续。
    // Select shape
    case 's':
    case 'S':
        g_currentShape = Sphere;
        createSphere();
        display();
        break;

    case 'e':
    case 'E':
        g_currentShape = SphericalShell;
        createSphere();
        display();
        break;

    case 'b':
    case 'B':
        g_currentShape = Cube;
        createCube();
        display();
        break;

    case 'p':
    case 'P':
        g_currentShape = Plane;
        createPlane();
        display();
        break;

    // a 暂停或恢复自动旋转。i 与逗号调 X 角，j 与 l 调 Y 角。手动旋转只重画已有点集。
    // Rotation
    case 'a':
    case 'A':
        g_bAutoRotate = !g_bAutoRotate;
        break;

    case 'i':
    case 'I':
        g_xRotated -= 1.0f;

        if (g_xRotated <= 0.0f) {
            g_xRotated += 360.0f;
        }

        display();
        break;

    case ',':
        g_xRotated += 1.0f;

        if (g_xRotated >= 360.0f) {
            g_xRotated -= 360.0f;
        }

        display();
        break;

    case 'j':
    case 'J':
        g_yRotated -= 1.0f;

        if (g_yRotated <= 0.0f) {
            g_yRotated += 360.0f;
        }

        display();
        break;

    case 'l':
    case 'L':
        g_yRotated += 1.0f;

        if (g_yRotated >= 360.0f) {
            g_yRotated -= 360.0f;
        }

        display();
        break;

    // Zoom
    // t 调整正交投影，z 切换坐标轴。这里两者还会调用 reCreate，所以即使只改显示也会消耗新样本。
    case 't':
    case 'T':
        g_bTenXZoom = !g_bTenXZoom;
        reshape(g_lastShapeX, g_lastShapeY);
        reCreate();
        break;

    // Axes
    case 'z':
    case 'Z':
        g_bShowAxes = !g_bShowAxes;
        reCreate();
        break;

    // RNG
    // x 选择 XORWOW，c 选择普通 Sobol，v 选择扰乱版。选择生成器会丢弃缓存中的剩余项，不等于重设起点。
    case 'x':
    case 'X':
        g_pRng->selectRng(RNG::Pseudo);
        reCreate();
        break;

    // 可依次按 a、b、c、[、]、]。先暂停，切到立方体和普通 Sobol，再从一维切到二维、三维观察分布。
    case 'c':
    case 'C':
        g_pRng->selectRng(RNG::Quasi);
        reCreate();
        break;

    case 'v':
    case 'V':
        g_pRng->selectRng(RNG::ScrambledQuasi);
        reCreate();
        break;

    case 'r':
    case 'R':
        // r 只重置 XORWOW，不负责重设 Sobol。若要复现首批立方体，可先按 b、x，再按 r。
        g_pRng->resetSeed();
        reCreate();
        break;

    case ']':
        // 右方括号每次加一维。画球壳或平面时每点用两个 U，立方体或实心球用三个，均假设未设置跳过。
        g_pRng->incrementDimensions();
        reCreate();
        break;

    case '[':
        // 左方括号键恢复到一维，两种 Sobol 的序列偏移都会归零。维数与当前形状是两项独立设置。
        g_pRng->resetDimensions();
        reCreate();
        break;

    // 按 1、2、3 增加相应跳过数量，感叹号清零。跳过会改变分量配对，切换前后要同时留意维数。
    case '1':
        nSkip1++;
        reCreate();
        break;

    case '2':
        nSkip2++;
        reCreate();
        break;

    case '3':
        nSkip3++;
        reCreate();
        break;

    case '!':
        nSkip1 = 0;
        nSkip2 = 0;
        nSkip3 = 0;
        reCreate();
        break;

    // Number of vertices
    // 每次按加减键改变 8000 个显示点，上限为 200000，下限为 8000。这里重新生成整个点集。
    case '+':
        g_nVerticesPopulated += 8000;

        if (g_nVerticesPopulated > g_nVertices) {
            g_nVerticesPopulated = g_nVertices;
        }

        reCreate();
        break;

    case '-':
        g_nVerticesPopulated -= 8000;

        if (g_nVerticesPopulated < 8000) {
            g_nVerticesPopulated = 8000;
        }

        reCreate();
        break;

    // Quit
    case 27:
    case 'q':
    case 'Q':
#if defined(__APPLE__) || defined(MACOSX)
        exit(EXIT_SUCCESS);
#else
        glutDestroyWindow(glutGetWindow());
        return;
#endif
    }
}

// 查看快捷键时可对照 keyboard。帮助文字只列部分按键，三个跳过计数的操作见上方 switch。
void showHelp(void)
{
    using std::left;
    using std::setw;
    using std::stringstream;

    stringstream ss;

    ss << "\nRandom number visualization\n\n";
    ss << "On creation, randomFog generates 200,000 random coordinates in "
          "spherical coordinate space (radius, angle rho, angle theta) with "
          "curand's XORWOW algorithm. The coordinates are normalized for a "
          "uniform distribution through the sphere.\n\n";
    ss << "The X axis is drawn with blue in the negative direction and yellow "
          "positive.\n"
       << "The Y axis is drawn with green in the negative direction and magenta "
          "positive.\n"
       << "The Z axis is drawn with red in the negative direction and cyan "
          "positive.\n\n";
    ss << "The following keys can be used to control the output:\n\n";
    ss << left;
    ss << "\t" << setw(10) << "s"
       << "Generate a new set of random numbers and display as spherical "
          "coordinates (Sphere)\n";
    ss << "\t" << setw(10) << "e"
       << "Generate a new set of random numbers and display on a spherical "
          "surface (shEll)\n";
    ss << "\t" << setw(10) << "b"
       << "Generate a new set of random numbers and display as cartesian "
          "coordinates (cuBe/Box)\n";
    ss << "\t" << setw(10) << "p"
       << "Generate a new set of random numbers and display on a cartesian plane "
          "(Plane)\n\n";
    ss << "\t" << setw(10) << "i,l,j"
       << "Rotate the negative Z-axis up, right, down and left respectively\n";
    ss << "\t" << setw(10) << "a"
       << "Toggle auto-rotation\n";
    ss << "\t" << setw(10) << "t"
       << "Toggle 10x zoom\n";
    ss << "\t" << setw(10) << "z"
       << "Toggle axes display\n\n";
    ss << "\t" << setw(10) << "x"
       << "Select XORWOW generator (default)\n";
    ss << "\t" << setw(10) << "c"
       << "Select Sobol' generator\n";
    ss << "\t" << setw(10) << "v"
       << "Select scrambled Sobol' generator\n";
    ss << "\t" << setw(10) << "r"
       << "Reset XORWOW (i.e. reset to initial seed) and regenerate\n";
    ss << "\t" << setw(10) << "]"
       << "Increment the number of Sobol' dimensions and regenerate\n";
    ss << "\t" << setw(10) << "["
       << "Reset the number of Sobol' dimensions to 1 and regenerate\n\n";
    ss << "\t" << setw(10) << "+"
       << "Increment the number of displayed points by 8,000 (up to maximum "
          "200,000)\n";
    ss << "\t" << setw(10) << "-"
       << "Decrement the number of displayed points by 8,000 (down to minimum "
          "8,000)\n\n";
    ss << "\t" << setw(10) << "q/[ESC]"
       << "Quit the application.\n\n";
    puts(ss.str().c_str());
}

// 【程序入口】无窗口测试与交互显示共用 RNG 和 CPU 生成顶点的函数，选择分支后从下面的 new RNG 读起。
int main(int argc, char **argv)
{
    using std::runtime_error;

    try {
        bool bQA = false;

        // Open the log file
        printf("Random Fog\n");
        printf("==========\n\n");

        // Check QA mode
        if (checkCmdLineFlag(argc, (const char **)argv, "qatest")) {
            bQA = true;

            findCudaDevice(argc, (const char **)argv);

            // false 让检查对象按无 GL 模式工作。后面保存的是 CPU 顶点数组，测试时不用建立窗口或读取帧缓冲。
            g_pCheckRender = new CheckBackBuffer(g_lastShapeX, g_lastShapeY, 4, false);
        }
        else {
#if defined(__linux__)
            setenv("DISPLAY", ":0", 0);
#endif
            // Initialize GL
            // GLUT 创建窗口与 GL 上下文。虽然引入 cuda_gl_interop.h，本程序没有像 oceanFFT 那样把 VBO 注册给 CUDA。
            glutInit(&argc, argv);
            glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB);
            // TODO use width/height?
            glutInitWindowSize(1000, 1000);
            // Create a window with rendering context and everything else we need
            glutCreateWindow("Random Fog");

            if (!isGLVersionSupported(2, 0)) {
                fprintf(stderr, "This sample requires at least OpenGL 2.0\n");
                exit(EXIT_WAIVED);
            }

            // Select CUDA device with OpenGL interoperability
            findCudaDevice(argc, (const char **)argv);
        }

        // Create vertices
        // 分配 200006 个顶点，前 20 万个用于点云，余下六个留给坐标轴。默认每个顶点包含 24 字节。
        g_nVertices          = 200000;
        g_nVerticesPopulated = 200000;
        g_pVertices          = new SVertex[g_nVertices + 6];

        // Setup the random number generators
        // 参数依次为 XORWOW 种子 12345、Sobol 初始维数 1、每批最多 100000 个 float。构造结束后默认使用 XORWOW。
        // 此时尚未生成第一批样本。进入 createSphere，第一次调用 getNextU01 才会让 GPU 批量写显存。
        g_pRng = new RNG(12345, 1, 100000);
        printf("CURAND initialized\n");

        // Compute the initial vertices and indices, starting in spherical mode
        // 无跳过时实心球每个点需要三个数，200000 × 3 = 600000。默认一次生成 100000 个 float，共六批。
        createSphere();
        createAxes();

        showHelp();

        if (bQA) {
            g_pCheckRender->setExecPath(argv[0]);
            // 只写点云部分，不含坐标轴。200000 × 24 = 4800000 字节，按点交错保存 X、Y、Z、R、G、B。
            g_pCheckRender->dumpBin(g_pVertices, g_nVerticesPopulated * sizeof(SVertex), "randomFog.bin");

            // 文件比较按标量计，共 1200000 个 float。0.25 是单项绝对差的界限，0.35 是允许出错的比例上界。
            // 此路径只覆盖默认 XORWOW 实心球。它不检查 Sobol 的维度配对、GL 显示和按键切换。
            if (g_pCheckRender->compareBin2BinFloat("randomFog.bin",
                                                    "ref_randomFog.bin",
                                                    g_nVerticesPopulated * sizeof(SVertex) / sizeof(float),
                                                    0.25f,
                                                    0.35f)) {
                cleanup(EXIT_SUCCESS);
            }
            else {
                cleanup(EXIT_FAILURE);
            }
        }
        else {
            // As we do not yet use a depth buffer, we cannot fill our sphere
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
            // Enable the vertex array functionality:
            // 旧式 GL 客户端顶点数组，位置和颜色共用一份主机内存。坐标从字节 0 起，颜色从字节 12 起。
            glEnableClientState(GL_VERTEX_ARRAY);
            // Enable the color array functionality (so we can specify a color for
            // each vertex)
            glEnableClientState(GL_COLOR_ARRAY);
            // Pass the vertex pointer:
            // 步长 sizeof(SVertex)=24 字节。第 2 号点的位置位于字节 48～59，颜色位于 60～71。
            glVertexPointer(3, // 3 components per vertex (x,y,z)
                            GL_FLOAT,
                            sizeof(SVertex),
                            g_pVertices);
            // Pass the color pointer
            // 改变起始指针，保持同样的步长，GL 就能在每个点里分别找到三个颜色分量。
            glColorPointer(3, // 3 components per vertex (r,g,b)
                           GL_FLOAT,
                           sizeof(SVertex),
                           &g_pVertices[0].r); // Pointer to the first color
            // Point size for point mode
            glPointSize(1.0f);
            glLineWidth(2.0f);
            glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
            // Notify glut which messages we require:
            // GLUT 根据重绘、窗口变化、键盘和空闲事件回调上面的函数，主循环本身没有逐帧生成随机数。
            glutDisplayFunc(display);
            glutReshapeFunc(reshape);
            glutKeyboardFunc(keyboard);
            glutIdleFunc(idle);

#if defined(__APPLE__) || defined(MACOSX)
            atexit(glutClose);
#else
            glutCloseFunc(glutClose);
#endif

            // Let's get started!
            glutMainLoop();
        }
    }
    catch (runtime_error &e) {
        printf("runtime error (%s)\n", e.what());
    }

    exit(EXIT_SUCCESS);
}

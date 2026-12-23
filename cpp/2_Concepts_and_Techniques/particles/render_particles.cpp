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

#include <assert.h>
#include <math.h>
#include <stdio.h>

// OpenGL Graphics includes
#define HELPERGL_EXTERN_GL_FUNC_IMPLEMENTATION
#include <helper_gl.h>

#include "render_particles.h"
#include "shaders.h"

#ifndef M_PI
#define M_PI 3.1415926535897932384626433832795
#endif

// particles.cpp 创建好 OpenGL 上下文后才构造渲染器。_initGL 在构造时编译和链接程序一次。
// initParticleSystem 随后把这里的初始半径替换为模拟使用的 1/64，reshape 补齐窗口尺寸和视角。
ParticleRenderer::ParticleRenderer()
    : m_pos(0)
    , m_numParticles(0)
    , m_pointSize(1.0f)
    , m_particleRadius(0.125f * 0.5f)
    , m_program(0)
    , m_vbo(0)
    , m_colorVBO(0)
{
    _initGL();
}

ParticleRenderer::~ParticleRenderer() { m_pos = 0; }

void ParticleRenderer::setPositions(float *pos, int numParticles)
{
    m_pos          = pos;
    m_numParticles = numParticles;
}

// 每次 update 返回后，display 把位置 VBO 的 OpenGL 编号和粒子数记在这里。
// 参数 vbo 是一个整数句柄。这里只赋值，位置数据无需拷贝到主机再上传。
void ParticleRenderer::setVertexBuffer(unsigned int vbo, int numParticles)
{
    m_vbo          = vbo;
    m_numParticles = numParticles;
}

void ParticleRenderer::_drawPoints()
{
    // 没有绑定 VBO 时走旧式逐点调用，每条位置记录跨 4 个 float，glVertex3fv 只读前三项。
    if (!m_vbo) {
        glBegin(GL_POINTS);
        {
            int k = 0;

            for (int i = 0; i < m_numParticles; ++i) {
                glVertex3fv(&m_pos[k]);
                k += 4;
            }
        }
        glEnd();
    }
    else {
        // 实际窗口路径走这里。glVertexPointer 把此刻绑定的 m_vbo 记作顶点来源。
        // 4 个 GL_FLOAT 连续存放，步长 0 表示紧密排列，末尾 0 表示从缓冲区的字节偏移 0 开始。
        // 原编号 703 的位置从 703 × 16 = 11248 字节处读取，和它在排序副本中的下标 704 无关。
        glBindBuffer(GL_ARRAY_BUFFER, m_vbo);
        glVertexPointer(4, GL_FLOAT, 0, 0);
        glEnableClientState(GL_VERTEX_ARRAY);

        if (m_colorVBO) {
            // 随后绑定颜色 VBO 不会改掉前面记录的位置来源。glColorPointer 单独记录颜色来源，
            // 同一个顶点编号 i 同时取位置数组的第 i 项和颜色数组的第 i 项。
            glBindBuffer(GL_ARRAY_BUFFER, m_colorVBO);
            glColorPointer(4, GL_FLOAT, 0, 0);
            glEnableClientState(GL_COLOR_ARRAY);
        }

        // 一次提交从 0 开始的 16384 个点，每个点只提供一个顶点。小球轮廓在 shaders.cpp 中生成。
        glDrawArrays(GL_POINTS, 0, m_numParticles);

        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glDisableClientState(GL_VERTEX_ARRAY);
        glDisableClientState(GL_COLOR_ARRAY);
    }
}

void ParticleRenderer::display(DisplayMode mode /* = PARTICLE_POINTS */)
{
    switch (mode) {
    case PARTICLE_POINTS:
        // 按 p 可对比普通点。此分支使用固定点大小，省去球形片元着色。
        glColor3f(1, 1, 1);
        glPointSize(m_pointSize);
        _drawPoints();
        break;

    default:
    case PARTICLE_SPHERES:
        // 默认显示模式。让光栅化阶段为每个点生成局部纹理坐标，片元据此判断是否位于圆内。
        // GL_VERTEX_PROGRAM_POINT_SIZE 允许顶点着色器逐点设置 gl_PointSize。
        glEnable(GL_POINT_SPRITE_ARB);
        glTexEnvi(GL_POINT_SPRITE_ARB, GL_COORD_REPLACE_ARB, GL_TRUE);
        glEnable(GL_VERTEX_PROGRAM_POINT_SIZE);
        // 打开深度写入和深度测试。不同点能互相遮挡，单个点内部的亮暗变化来自法线。
        glDepthMask(GL_TRUE);
        glEnable(GL_DEPTH_TEST);

        // 选择链接好的程序。uniform 位置在这个 program 中查询，取值作用于接下来的一批点。
        glUseProgram(m_program);
        // 透视投影在竖直方向的像素尺度含 h / (2 tan(FOV/2))，球直径是 2r，两个 2 相消。
        // 这里把 h / tan(FOV/2) 传给顶点着色器，着色器再乘半径、除以球心距离来近似点的屏幕边长。
        glUniform1f(glGetUniformLocation(m_program, "pointScale"),
                    m_window_h / tanf(m_fov * 0.5f * (float)M_PI / 180.0f));
        glUniform1f(glGetUniformLocation(m_program, "pointRadius"), m_particleRadius);

        glColor3f(1, 1, 1);
        _drawPoints();

        // 本次粒子绘制完成，关闭此程序与点精灵，避免影响之后的界面或下一帧的线框。
        glUseProgram(0);
        glDisable(GL_POINT_SPRITE_ARB);
        break;
    }
}

GLuint ParticleRenderer::_compileProgram(const char *vsource, const char *fsource)
{
    // 创建两个独立的着色器对象，分别接收顶点和片元的 GLSL 源码。
    GLuint vertexShader   = glCreateShader(GL_VERTEX_SHADER);
    GLuint fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);

    // 每个阶段传 1 段源码，最后一个参数为 0，按字符串结尾确定长度。内容来自 shaders.cpp。
    glShaderSource(vertexShader, 1, &vsource, 0);
    glShaderSource(fragmentShader, 1, &fsource, 0);

    glCompileShader(vertexShader);
    glCompileShader(fragmentShader);

    GLuint program = glCreateProgram();

    glAttachShader(program, vertexShader);
    glAttachShader(program, fragmentShader);

    // 编译各阶段后再链接，得到 glUseProgram 绑定的程序。链接失败时下方打印 program 日志。
    // 排查某一段源码的语法问题还可以单独查询该 shader 的 GL_COMPILE_STATUS 和编译日志。
    glLinkProgram(program);

    // check if program linked
    GLint success = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &success);

    if (!success) {
        char temp[256];
        glGetProgramInfoLog(program, 256, 0, temp);
        printf("Failed to link program:\n%s\n", temp);
        glDeleteProgram(program);
        program = 0;
    }

    return program;
}

void ParticleRenderer::_initGL()
{
    // 从 shaders.h 引用两个字符串。_drawPoints 不需要每帧重新编译。
    m_program = _compileProgram(vertexShader, spherePixelShader);

#if !defined(__APPLE__) && !defined(MACOSX)
    glClampColorARB(GL_CLAMP_VERTEX_COLOR_ARB, GL_FALSE);
    glClampColorARB(GL_CLAMP_FRAGMENT_COLOR_ARB, GL_FALSE);
#endif
}

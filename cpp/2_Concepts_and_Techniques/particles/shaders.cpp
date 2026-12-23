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

// 阅读顺序建议从 render_particles.cpp 的 PARTICLE_SPHERES 分支跟到这里。
// STRINGIFY 的 #A 把括号内的记号转成 C++ 字符串，注释在字符串化之前就被预处理器去掉了。
// 运行时由 glShaderSource 提交给 OpenGL 驱动。这里的 main 是 GLSL 入口，和 CUDA 核函数分开编译。
// 同目录 particles.html 的“第二讲 · 着色”能切换方形点、圆形遮罩、法线和最终光照。
#define STRINGIFY(A) #A

// vertex shader
// 一个顶点代表一个球心。pointRadius 用世界坐标单位，pointScale 会随窗口高度和垂直视角更新。
// display 设置的半径与缩放系数对整批点生效。densityScale、densityOffset 在这版没有参与计算。
const char *vertexShader = STRINGIFY(uniform float pointRadius; // point size in world space
                                     uniform float pointScale;  // scale to calculate size in pixels
                                     uniform float densityScale;
                                     uniform float densityOffset;
                                     void          main() {
                                         // calculate window-space point size
                                         // 这里用 w = 1 表示一个位置，让它受平移影响。初始相机变换在 Z 方向平移 −3。
                                         // 第 50 步的 703 号球心约为 (−0.94815, −0.96299, −0.94159)，变换后 z 约为 −3.94159。
                                         vec3  posEye = vec3(gl_ModelViewMatrix * vec4(gl_Vertex.xyz, 1.0));
                                         float dist   = length(posEye);
                                         // dist 取观察空间向量长度，约 4.16683。窗口高 480、垂直视角 60° 时，pointScale 约为 831.38。
                                         // 点的屏幕边长约为 (1/64) × 831.38 / 4.16683 = 3.12 像素。相同半径的球，离相机越远越小。
                                         gl_PointSize = pointRadius * (pointScale / dist);

                                         // 开启点精灵的 GL_COORD_REPLACE_ARB 后，片元阶段会得到点覆盖区域内部的局部 UV。
                                         gl_TexCoord[0] = gl_MultiTexCoord0;
                                         // gl_Position 给出球心的齐次裁剪坐标。透视除法和视口变换由后续图形管线完成。
                                         gl_Position = gl_ModelViewProjectionMatrix * vec4(gl_Vertex.xyz, 1.0);

                                         // gl_Color 来自颜色 VBO 的同一原编号。空间排序只改变计算副本，颜色会一直跟着原来那颗球。
                                         gl_FrontColor = gl_Color;
                                     });

// pixel shader for rendering points as shaded spheres
// 把一个方形点画成球。每个片元用局部 UV 独立还原球面法线，无需球面三角网格或法线贴图。
// 这里的 N 描述朝向观察者的可见半球，碰撞函数里的 norm 则沿两个球心的连线。
const char *spherePixelShader = STRINGIFY(void main() {
    // 近似的单位光照方向，指向右上前方。朝这个方向的法线得到最大的漫反射系数。
    const vec3 lightDir = vec3(0.577, 0.577, 0.577);

    // calculate normal from texture coordinates
    vec3 N;
    // x = 2u − 1，y = 1 − 2v。左上 (0,0) 变成 (−1,+1)，中心 (0.5,0.5) 变成 (0,0)。
    // v 向下增加，法线的 y 向上增加，所以第二个分量的系数是 −2。
    N.xy      = gl_TexCoord[0].xy * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
    float mag = dot(N.xy, N.xy);

    // mag 是 x² + y²。UV = (0.9,0.1) 时 mag = 1.28，丢弃这个片元，背景颜色与原深度得以保留。
    if (mag > 1.0)
        discard; // kill pixels outside circle

    // 单位球满足 x² + y² + z² = 1。圆内取正根，UV = (0.75,0.25) 时 N 约为 (0.5,0.5,0.7071)。
    // N.z 只用于光照。这里没有写 gl_FragDepth，所以这个点内部的片元仍沿用点的深度。
    N.z = sqrt(1.0 - mag);

    // calculate lighting
    // Lambert 漫反射。背光处点积可能为负，截到 0。右上取样点约为 0.985，圆心只有 0.577。
    float diffuse = max(0.0, dot(lightDir, N));

    // 输出将顶点传来的 RGBA 全部乘以 diffuse。用约 100 像素宽的白点单独验证时，
    // T400 上圆心、右上、正下方 UV = (0.5,0.75) 的红色通道分别读到 147、251、54。
    gl_FragColor = gl_Color * diffuse;
});

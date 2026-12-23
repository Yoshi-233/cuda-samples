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

#ifndef PARTICLES_KERNEL_H
#define PARTICLES_KERNEL_H

#include "vector_types.h"
typedef unsigned int uint;

// simulation parameters
// 同一份布局同时用于主机 m_params 和设备常量 cudaParams。
// 构造函数在 particleSystem.cpp 中给出默认值，update 每步开始时通过 setParameters 上传。
struct SimParams
{
    // 红色光标球由鼠标控制，独立于小球数组。每个碰撞线程最后再和它检测一次。
    float3 colliderPos;
    float  colliderRadius;

    // 积分时先加 gravity × dt，再把整个速度乘以 globalDamping。小球半径还决定了格宽和绘制尺寸。
    float3 gravity;
    float  globalDamping;
    float  particleRadius;

    // 这里描述物理空间。默认每轴 64 格，共 64³ 格，左下后方的最小坐标为 (−1,−1,−1)。
    // cellSize 每轴是一个球的直径 1/32。CUDA 启动时的 gridDim、blockDim 另算。
    uint3  gridSize;
    uint   numCells;
    float3 worldOrigin;
    float3 cellSize;

    uint numBodies;
    // 当前排序方案用 cellEnd[h] − cellStart[h] 求实际占用量，不靠这个字段为每格划定固定容量。
    uint maxParticlesPerCell;

    // 前四个系数作用于已重叠的粒子对，依次控制弹力、相对运动的阻尼、切向剪切与吸引。
    // 最后的 boundaryDamping 作用于撞墙轴的速度。默认 −0.5 让对应分量反向且大小减半。
    float spring;
    float damping;
    float shear;
    float attraction;
    float boundaryDamping;
};

#endif

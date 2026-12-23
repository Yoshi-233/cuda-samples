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
 * CUDA particle system kernel code.
 */

#ifndef _PARTICLES_KERNEL_H_
#define _PARTICLES_KERNEL_H_

#include <cooperative_groups.h>
#include <math.h>
#include <stdio.h>

#include "thrust/device_ptr.h"
#include "thrust/for_each.h"
#include "thrust/iterator/zip_iterator.h"
#include "thrust/sort.h"

// for cuda::std::get
#include <cuda/std/utility>

namespace cg = cooperative_groups;
#include "helper_math.h"
#include "math_constants.h"
#include "particles_kernel.cuh"

// 本文件由 particleSystem_cuda.cu 包含。先读 integrate_functor → calcHashD，再回到包含它的文件
// 看 sortParticles，最后读这里的 reorderDataAndFindCellStartD → collideD → collideCell → collideSpheres。
// 同目录 particles.html 能逐项核对 703 号粒子在第 1、50、100 步的格号、排序下标和邻居。
// 下面出现的原编号、线程号、块号、排序下标都从 0 开始。具体数值来自默认参数和本次 T400 记录。
// simulation parameters in constant memory
// 同一次更新中的线程读取同一份模拟参数。主机用 cudaMemcpyToSymbol 更新，核函数只读。
__constant__ SimParams cudaParams;

struct integrate_functor
{
    float deltaTime;

    __host__ __device__ integrate_functor(float delta_time)
        : deltaTime(delta_time)
    {
    }

    // Thrust 把位置和速度指针组成 zip 迭代器。t 的两项都指向同一原编号的数据，可读也可写。
    // 先取出两个 float4，只把 xyz 交给三维向量运算。这里的 volatile 不能代替线程间同步。
    template <typename Tuple> __device__ void operator()(Tuple t)
    {
        volatile float4 posData = cuda::std::get<0>(t);
        volatile float4 velData = cuda::std::get<1>(t);
        float3          pos     = make_float3(posData.x, posData.y, posData.z);
        float3          vel     = make_float3(velData.x, velData.y, velData.z);

        // 半隐式欧拉积分先更新 v，再用新的 v 更新 p。第 1 步的 703 号初速度为 0，步长 0.5，
        // vy = (0 − 0.0003 × 0.5) × 1 = −0.00015。于是 y 约减少 0.000075，变为 −0.95317656。
        vel += cudaParams.gravity * deltaTime;
        vel *= cudaParams.globalDamping;

        // new position = old position + velocity * deltaTime
        pos += vel * deltaTime;

// set this to zero to disable collisions with cube sides
#if 1

        // 墙面在 ±1，球心需留出半径 r，所以允许范围是 [−1+r, 1−r]，默认 [−0.984375, 0.984375]。
        // 超过边界就把球心拉回去，并只对垂直墙面的速度分量乘 −0.5，切向分量原样保留。
        if (pos.x > 1.0f - cudaParams.particleRadius) {
            pos.x = 1.0f - cudaParams.particleRadius;
            vel.x *= cudaParams.boundaryDamping;
        }

        if (pos.x < -1.0f + cudaParams.particleRadius) {
            pos.x = -1.0f + cudaParams.particleRadius;
            vel.x *= cudaParams.boundaryDamping;
        }

        if (pos.y > 1.0f - cudaParams.particleRadius) {
            pos.y = 1.0f - cudaParams.particleRadius;
            vel.y *= cudaParams.boundaryDamping;
        }

        if (pos.z > 1.0f - cudaParams.particleRadius) {
            pos.z = 1.0f - cudaParams.particleRadius;
            vel.z *= cudaParams.boundaryDamping;
        }

        if (pos.z < -1.0f + cudaParams.particleRadius) {
            pos.z = -1.0f + cudaParams.particleRadius;
            vel.z *= cudaParams.boundaryDamping;
        }

#endif

        // 地板检查写在上面的 #if 之外。关掉那五面墙时，这一面仍然有效。
        if (pos.y < -1.0f + cudaParams.particleRadius) {
            pos.y = -1.0f + cudaParams.particleRadius;
            vel.y *= cudaParams.boundaryDamping;
        }

        // store new position and velocity
        // 通过迭代器把结果写回同一原编号，保留两个输入的 w。后续 calcHashD 读取更新后的球心。
        // 窗口模式中位置直接落在映射的 VBO 里，稍后的碰撞只改速度，影响下一步的位移。
        cuda::std::get<0>(t) = make_float4(pos, posData.w);
        cuda::std::get<1>(t) = make_float4(vel, velData.w);
    }
};

// calculate position in uniform grid
// 把连续的世界坐标变成整数格坐标。每轴先减原点，再除以格宽，向下取整。
// 第 1 步的 703 号约在 (−0.95326221, −0.95317656, −0.95311081)。
// (p + 1) × 32 ≈ (1.49561, 1.49835, 1.50045)，所以三维格坐标为 (1,1,1)。
__device__ int3 calcGridPos(float3 p)
{
    int3 gridPos;
    gridPos.x = floorf((p.x - cudaParams.worldOrigin.x) / cudaParams.cellSize.x);
    gridPos.y = floorf((p.y - cudaParams.worldOrigin.y) / cudaParams.cellSize.y);
    gridPos.z = floorf((p.z - cudaParams.worldOrigin.z) / cudaParams.cellSize.z);
    return gridPos;
}

// calculate address in grid from position (clamping to edges)
__device__ uint calcGridHash(int3 gridPos)
{
    // 这里实际采用按位回绕。每轴格数为 2 的幂时，保留低位等价于将格坐标按轴长取模。
    // 例如查边缘邻居时，−1 & 63 得到 63，64 & 63 得到 0。回绕的是查表下标。
    // 真实的球心已在积分阶段处理墙面反弹，下面算距离也仍然用两个球的世界坐标。
    gridPos.x = gridPos.x & (cudaParams.gridSize.x - 1); // wrap grid, assumes size is power of 2
    gridPos.y = gridPos.y & (cudaParams.gridSize.y - 1);
    gridPos.z = gridPos.z & (cudaParams.gridSize.z - 1);
    // 把三维格展平，x 变化最快。默认 hash = z × 4096 + y × 64 + x。
    // (1,1,1) 得到 4161。分别沿 x、y、z 正方向挪一格（未回绕时），格号加 1、64、4096。
    return __umul24(__umul24(gridPos.z, cudaParams.gridSize.y), cudaParams.gridSize.x)
         + __umul24(gridPos.y, cudaParams.gridSize.x) + gridPos.x;
}

// calculate grid hash value for each particle
__global__ void calcHashD(uint   *gridParticleHash,  // output
                          uint   *gridParticleIndex, // output
                          float4 *pos,               // input: positions
                          uint    numParticles)
{
    // 每个有效线程负责一颗粒子。默认每块 256 个线程，块 2 的线程 191 读 pos[703]。
    // 这里 __umul24 只使用两个因子的低 24 位，本例的块号、块大小和格子跨度都在范围内。
    uint index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;

    if (index >= numParticles)
        return;

    volatile float4 p = pos[index];

    // get address in grid
    int3 gridPos = calcGridPos(make_float3(p.x, p.y, p.z));
    uint hash    = calcGridHash(gridPos);

    // store grid hash and particle index
    // 对照 radixSortThrust 的两个数组。这里 index 是原粒子编号，hash 是它所在的网格单元编号。
    // 例如线程 4 读 pos[4] 算出单元 1，就在下标 4 写入键 1、值 4。第二行相当于现场生成 sequence。
    // 第 1 步，703 号写入 (4161, 703)。随后的 sortParticles 对键排序并同步挪动原编号。
    // 在第 50 步中，703 号仍在格 4161，这对键值却被排到了数组下标 704。
    gridParticleHash[index]  = hash;
    gridParticleIndex[index] = index;
}

// rearrange particle data into sorted order, and find the start of each cell
// in the sorted hash array
// 从这里开始 index 表示排序后的新位置。当前只有网格编号和原下标已经排好。
// 传入的 oldPos、oldVel 仍按粒子原下标排列，当前核函数负责生成排好序的两个输出数组。
__global__ void reorderDataAndFindCellStartD(uint   *cellStart,         // output: cell start index
                                             uint   *cellEnd,           // output: cell end index
                                             float4 *sortedPos,         // output: sorted positions
                                             float4 *sortedVel,         // output: sorted velocities
                                             uint   *gridParticleHash,  // input: sorted grid hashes
                                             uint   *gridParticleIndex, // input: sorted particle indices
                                             float4 *oldPos,            // input: sorted position array
                                             float4 *oldVel,            // input: sorted velocity array
                                             uint    numParticles)
{
    // Handle to thread block group
    cg::thread_block       cta = cg::this_thread_block();
    // 第三个启动参数提供 257 个 uint 的动态共享内存。每块独立一份，生命周期到该块执行结束。
    // 下标 1～256 放本块的格号，0 留给本块第一项的前驱。实际粒子的位置和速度留在显存里。
    extern __shared__ uint sharedHash[]; // blockSize + 1 elements
    uint                   index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;

    uint hash;

    // handle case when no. of particles not multiple of block size
    if (index < numParticles) {
        hash = gridParticleHash[index];

        // Load hash data into shared memory so that we can look
        // at neighboring particle's hash value without loading
        // two hash values per thread
        // 每个线程把自己的编号放到右边一格，等同步后读 sharedHash[threadIdx.x] 就是前一项的编号。
        // 以第 50 步为例，排序下标 704 属于块 2 的线程 192，它把 4161 写入 sharedHash[193]。
        // 同块线程 191 处理下标 703，把 4160 写入 sharedHash[192]。
        sharedHash[threadIdx.x + 1] = hash;

        if (index > 0 && threadIdx.x == 0) {
            // first thread in block must load neighbor particle hash
            // 换看第 1 步的排序下标 256。它是块 1 的线程 0，把自己的格号 598 放在 sharedHash[1]，
            // 又从已排序的全局数组补读 gridParticleHash[255] = 597 放在 sharedHash[0]。
            // 另一个块的共享内存对本块不可见。前一阶段已经排好序，无需等待块 0 的重排线程。
            sharedHash[0] = gridParticleHash[index - 1];
        }
    }

    // 本块要等邻居写完编号。最后一块里没有对应粒子的线程也必须到达这里，然后才能跳过下方读写。
    // 第 50 步的例子中，屏障保护的是线程 191 写 sharedHash[192]、线程 192 随后读它这对操作。
    cg::sync(cta);

    if (index < numParticles) {
        // If this particle has a different cell index to the previous
        // particle then it must be the first particle in the cell,
        // so store the index of this particle in the cell.
        // As it isn't the first particle, it must also be the cell end of
        // the previous particle's cell

        // 对照 [0, 1, 1, 2, 3, 3]。线程 1 首次遇到单元 1，写 cellStart[1] = 1。
        // 线程 3 发现从 1 变成 2，写 cellEnd[1] = 3。因此单元 1 的范围是 [1, 3)，只含新位置 1 和 2。
        // 第 50 步，对照连续四项（格号、原编号）。
        // 下标 703 → (4160,728)    下标 704 → (4161,703)
        // 下标 705 → (4161,729)    下标 706 → (4162,704)
        // 704 发现格号变化，给 4160 写尾、给 4161 写头。705 的前驱与自身同格，不改范围。
        // 706 发现下一段，给 4161 写尾。因此 [704,706) 只包含 704 和 705，原编号为 703 和 729。
        // 第一项由 index == 0 直接判定，逻辑或短路，不会读块 0 未填写的 sharedHash[0]。
        if (index == 0 || hash != sharedHash[threadIdx.x]) {
            cellStart[hash] = index;

            if (index > 0)
                cellEnd[sharedHash[threadIdx.x]] = index;
        }

        // 之后再没有线程能看到格号变化。由最后一个线程补上尾后位置，本例是 16384。
        if (index == numParticles - 1) {
            cellEnd[hash] = index + 1;
        }

        // Now use the sorted index to reorder the pos and vel data
        // 名字容易混淆。sortedIndex 是原数组的读取位置，index 是排序后数组的写入位置。
        // 若 gridParticleIndex 为 [5, 1, 4, 3, 0, 2]，全局线程 2 先取到 4，
        // 再把 oldPos[4]、oldVel[4] 分别写进 sortedPos[2]、sortedVel[2]。这两项都属于原粒子 4。
        // 第 50 步在这里得到 sortedIndex = gridParticleIndex[704] = 703。
        // 将 oldPos[703] 搬到 sortedPos[704]，速度同理。原数组顺序不变，渲染仍可按原编号取颜色。
        uint   sortedIndex = gridParticleIndex[index];
        float4 pos         = oldPos[sortedIndex];
        float4 vel         = oldVel[sortedIndex];

        sortedPos[index] = pos;
        sortedVel[index] = vel;
    }
}

// 粒子对的精确检测与响应。A 是当前线程负责的球，B 是一个候选邻居。
// 先看 particles.html 第二讲的 703 号和 729 号。这里返回 B 给 A 带来的增量，只返回一个 float3。
// 离散元法用重叠量近似接触压缩量。调用方把 force 直接加到速度上，未在这里再乘 dt 或除以质量。
// collide two spheres using DEM method
__device__ float3
collideSpheres(float3 posA, float3 posB, float3 velA, float3 velB, float radiusA, float radiusB, float attraction)
{
    // calculate relative position
    // 第 50 步 A 的位置约为 (−0.94815415,−0.96299034,−0.94159013)，
    // B 约为 (−0.95490670,−0.94039035,−0.95630509)。B 减 A 得到从 A 指向 B 的向量。
    float3 relPos = posB - posA;

    float dist        = length(relPos);
    float collideDist = radiusA + radiusB;

    float3 force = make_float3(0.0f);

    // 距离约 0.02780084，小于两球半径之和 0.03125，重叠量约 0.00344916。
    // 恰好相切或相距更远时直接返回零，吸引项也不会执行。
    if (dist < collideDist) {
        // 单位法线约为 (−0.242890,0.812925,−0.529299)，B 位于 A 的斜上方。
        // 这里假定两颗球心不同。跳过自己只能排除同一条记录，若两颗不同的球完全同心，原例没有处理除零。
        float3 norm = relPos / dist;

        // relative velocity
        // 两个速度均取自本轮积分后、任何粒子碰撞响应写回前的排序副本。
        float3 relVel = velB - velA;

        // relative tangential velocity
        // 点积给出沿球心连线的有符号相对速度。乘回单位法线得到法向分量，减掉它就剩切向滑动。
        // 此时点积约 +0.00039745，说明球心距离正在增大，但仍有重叠。tanVel.y 约为 −0.00129984。
        float3 tanVel = relVel - (dot(relVel, norm) * norm);

        // spring force
        // 弹力沿 −norm 将 A 推离 B。默认 spring = 0.5，这一对对 A 的 Y 分量贡献约 −0.00140195。
        force = -cudaParams.spring * (collideDist - dist) * norm;
        // dashpot (damping) force
        // 阻尼系数 0.02 乘完整的相对速度，Y 分量再加约 −0.00001953。积分用的 globalDamping 另算。
        force += cudaParams.damping * relVel;
        // tangential shear force
        // 剪切系数 0.1 只乘切向速度，Y 分量再加约 −0.00012998，减小表面相对滑动。
        force += cudaParams.shear * tanVel;
        // attraction
        // 默认 attraction = 0。四项合计，729 号令 703 号的 vy 约减少 0.00155147。
        force += attraction * relPos;
    }

    return force;
}

// collide a particle against all other particles in a given cell
// 一次调用只查一个格子。在这里及 collideD 内，形参 oldPos、oldVel 已是排序副本。
// 前面的重排核函数也使用了这两个形参名，那里收到的却是按原编号排列的输入。
__device__ float3 collideCell(int3    gridPos,
                              uint    index,
                              float3  pos,
                              float3  vel,
                              float4 *oldPos,
                              float4 *oldVel,
                              uint   *cellStart,
                              uint   *cellEnd)
{
    uint gridHash = calcGridHash(gridPos);

    // get start of bucket for this cell
    uint startIndex = cellStart[gridHash];

    float3 force = make_float3(0.0f);

    // 空格的起点是本轮写入的哨兵。只有非空格的 cellEnd 才可靠，先检查 start 再读 end。
    if (startIndex != 0xffffffff) // cell is not empty
    {
        // iterate over particles in this cell
        uint endIndex = cellEnd[gridHash];

        // 格 4161 的范围为 [704,706)。当前 index = 704 时跳过自己，只从 j = 705 读出 729 号。
        // 这里比较的是两个排序下标。若把 index 换成原编号 703，反而会把自己也送去做距离计算。
        for (uint j = startIndex; j < endIndex; j++) {
            if (j != index) // check not colliding with self
            {
                float3 pos2 = make_float3(oldPos[j]);
                float3 vel2 = make_float3(oldVel[j]);

                // collide two spheres
                force += collideSpheres(
                    pos, pos2, vel, vel2, cudaParams.particleRadius, cudaParams.particleRadius, cudaParams.attraction);
            }
        }
    }

    return force;
}

// 对应常见物理引擎中的三个步骤。分格、排序和查邻居做粗检测，球心距离做精检测，
// 重叠后才计算碰撞响应。这个等半径小球的实现适合 GPU 批量处理，同一思路也能在 CPU 上实现。
// 游戏物体的尺寸、形状往往不同，不一定只查 27 格。PhysX 也能用 CUDA 做粗检测和刚体求解。
// 这里的核函数由样例直接实现，未调用 PhysX。使用 GPU 绘制也不能据此断定物理计算运行在哪里。
__global__ void collideD(float4 *newVel,            // output: new velocity
                         float4 *oldPos,            // input: sorted positions
                         float4 *oldVel,            // input: sorted velocities
                         uint   *gridParticleIndex, // input: sorted particle indices
                         uint   *cellStart,
                         uint   *cellEnd,
                         uint    numParticles)
{
    // 碰撞核函数改用每块 64 个线程。第 50 步排序下标 704 由块 11 的线程 0 处理，
    // 它读取排序数组的第 704 项，最终写回原始速度数组的第 703 项。
    uint index = __mul24(blockIdx.x, blockDim.x) + threadIdx.x;

    if (index >= numParticles)
        return;

    // read particle data from sorted arrays
    float3 pos = make_float3(oldPos[index]);
    float3 vel = make_float3(oldVel[index]);

    // get address in grid
    int3 gridPos = calcGridPos(pos);

    // examine neighbouring cells
    float3 force = make_float3(0.0f);

    // 格宽等于小球直径。若某轴格坐标相差至少 2，球心沿该轴就至少隔一个直径，无法重叠。
    // 所以每轴只看 −1、0、+1 三种偏移，一共 27 格，包含自己所在的格。每格可空，也可有多颗球。
    // 703 号在第 1、50、100 步排除自己后各有 26、35、53 颗候选，实际满足距离条件的各有 3、4、11 颗。
    // 第 100 步的 754 号与它同格，球心却相距约 0.03607。立方体的体对角线比边长长。
    for (int z = -1; z <= 1; z++) {
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                int3 neighbourPos = gridPos + make_int3(x, y, z);
                force += collideCell(neighbourPos, index, pos, vel, oldPos, oldVel, cellStart, cellEnd);
            }
        }
    }

    // collide with cursor sphere
    // 光标大球半径为 0.2，单独检测一次。这里传给它的速度和吸引系数都是 0。
    // 第 50 步 703 号距它约 1.76724，大于 0.215625，没有新增贡献。
    force += collideSpheres(pos,
                            cudaParams.colliderPos,
                            vel,
                            make_float3(0.0f, 0.0f, 0.0f),
                            cudaParams.particleRadius,
                            cudaParams.colliderRadius,
                            0.0f);

    // write new velocity back to original unsorted location
    // 仍用同一张下标表。排序后的位置 2 属于原粒子 4，碰撞产生的新速度要写回 newVel[4]。
    // 第 50 步，677、729、1353、1405 号给 703 号带来的 Δvy 依次约为
    // +0.00205542、−0.00155147、+0.00167547、−0.00149739。加总约为 +0.00068203。
    // 线程 704 只写 newVel[703]，线程 705 反过来计算同一对球时只写 newVel[729]。
    // 两个线程读同一份排序快照，写不同原编号，所以既不会读到半更新的速度，也无需原子累加。
    uint originalIndex    = gridParticleIndex[index];
    // 碰撞前 vy 约为 −0.00152313，写回约 −0.00084110。速度仍为负，球下落得慢了一些。
    // 本步位置 y 已经是 −0.96299034。第 51 步才再次加重力并积分，得到 y 约 −0.96348590。
    newVel[originalIndex] = make_float4(vel + force, 0.0f);
}

#endif

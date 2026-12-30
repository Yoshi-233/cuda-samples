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

#include <helper_cuda.h>
#include <math.h>

#if defined(__APPLE__) || defined(MACOSX)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <GLUT/glut.h>
#else
#include <GL/freeglut.h>
#endif

// CUDA standard includes
#include <cooperative_groups.h>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

namespace cg = cooperative_groups;

#include "bodysystem.h"

__constant__ float  softeningSquared;
__constant__ double softeningSquared_fp64;

cudaError_t setSofteningSquared(float softeningSq)
{
    return cudaMemcpyToSymbol(softeningSquared, &softeningSq, sizeof(float), 0, cudaMemcpyHostToDevice);
}

cudaError_t setSofteningSquared(double softeningSq)
{
    return cudaMemcpyToSymbol(softeningSquared_fp64, &softeningSq, sizeof(double), 0, cudaMemcpyHostToDevice);
}

template <class T> struct SharedMemory
{
    __device__ inline operator T *()
    {
        extern __shared__ int __smem[];
        return (T *)__smem;
    }

    __device__ inline operator const T *() const
    {
        extern __shared__ int __smem[];
        return (T *)__smem;
    }
};

template <typename T> __device__ T rsqrt_T(T x) { return rsqrt(x); }

template <> __device__ float rsqrt_T<float>(float x) { return rsqrtf(x); }

template <> __device__ double rsqrt_T<double>(double x) { return rsqrt(x); }

// Macros to simplify shared memory addressing
#define SX(i) sharedPos[i + blockDim.x * threadIdx.y]
// This macro is only used when multithreadBodies is true (below)
#define SX_SUM(i, j) sharedPos[i + blockDim.x * j]

template <typename T> __device__ T getSofteningSquared() { return softeningSquared; }
template <> __device__ double      getSofteningSquared<double>() { return softeningSquared_fp64; }

template <typename T> struct DeviceData
{
    T           *dPos[2]; // mapped host pointers
    T           *dReadScratch;
    T           *dVel;
    cudaEvent_t  event;
    cudaStream_t stream;
    unsigned int offset;
    unsigned int numBodies;
};

// 只算源粒子 bj 对目标 bi 的一次贡献。方向取 bj-bi，bj.w 为源质量。
// 假设位移是 (3,4,0)、源质量为 2，忽略很小的软化项时，距离为 5，
// 对三个方向的增量约为 (3,4,0)×2/125，即 (0.048,0.064,0)。
template <typename T>
__device__ typename vec3<T>::Type
bodyBodyInteraction(typename vec3<T>::Type ai, typename vec4<T>::Type bi, typename vec4<T>::Type bj)
{
    typename vec3<T>::Type r;

    // r_ij  [3 FLOPS]
    r.x = bj.x - bi.x;
    r.y = bj.y - bi.y;
    r.z = bj.z - bi.z;

    // distSqr = dot(r_ij, r_ij) + EPS^2  [6 FLOPS]
    T distSqr = r.x * r.x + r.y * r.y + r.z * r.z;
    // 正的软化项限制极近距离的贡献，也让自己与自己配对时得到有限的距离倒数。
    // 自身位移为零，所以这一次累加仍为零，无需另写跳过自身的分支。
    distSqr += getSofteningSquared<T>();

    // invDistCube =1/distSqr^(3/2)  [4 FLOPS (2 mul, 1 sqrt, 1 inv)]
    T invDist     = rsqrt_T(distSqr);
    T invDistCube = invDist * invDist * invDist;

    // s = m_j * invDistCube [1 FLOP]
    T s = bj.w * invDistCube;

    // a_i =  a_i + s * r_ij [6 FLOPS]
    ai.x += r.x * s;
    ai.y += r.y * s;
    ai.z += r.z * s;

    return ai;
}

// 每线程固定一个目标 bodyPos 和一份局部累积 acc，每块共享一批源位置。
// 以单卡 4096 个粒子、块长 256 为例，块 1 线程 3 的目标是 259，整个循环共搬 16 批。
template <typename T>
__device__ typename vec3<T>::Type
computeBodyAccel(typename vec4<T>::Type bodyPos, typename vec4<T>::Type *positions, int numTiles, cg::thread_block cta)
{
    typename vec4<T>::Type *sharedPos = SharedMemory<typename vec4<T>::Type>();

    typename vec3<T>::Type acc = {0.0f, 0.0f, 0.0f};

    for (int tile = 0; tile < numTiles; tile++) {
        // 第 0 批它搬源 3，第 1 批搬源 259。搬运者只负责一个槽，计算时却要读遍共享数组的 256 个槽。
        sharedPos[threadIdx.x] = positions[tile * blockDim.x + threadIdx.x];

        // 第一次同步等源位置全部写好。256 个目标可以复用同一批 256 个源，完成 65536 次相互作用。
        cg::sync(cta);

// This is the "tile_calculation" from the GPUG3 article.
#pragma unroll 128

        for (unsigned int counter = 0; counter < blockDim.x; counter++) {
            acc = bodyBodyInteraction<T>(acc, bodyPos, sharedPos[counter]);
        }

        // 第二次同步等所有目标都用完这一批，防止先完成的线程在下一轮改写仍被读取的 sharedPos。
        cg::sync(cta);
    }

    return acc;
}

template <typename T>
__global__ void integrateBodies(typename vec4<T>::Type *__restrict__ newPos,
                                typename vec4<T>::Type *__restrict__ oldPos,
                                typename vec4<T>::Type *vel,
                                unsigned int            deviceOffset,
                                unsigned int            deviceNumBodies,
                                float                   deltaTime,
                                float                   damping,
                                int                     numTiles)
{
    // Handle to thread block group
    cg::thread_block cta   = cg::this_thread_block();
    int              index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= deviceNumBodies) {
        return;
    }

    // deviceOffset 是本卡目标段的起点。内层遍历源时仍从 oldPos 的第 0 项开始。
    typename vec4<T>::Type position = oldPos[deviceOffset + index];

    typename vec3<T>::Type accel = computeBodyAccel<T>(position, oldPos, numTiles, cta);

    // acceleration = force / mass;
    // new velocity = old velocity + acceleration * deltaTime
    // note we factor out the body's mass from the equation, here and in
    // bodyBodyInteraction
    // (because they cancel out).  Thus here force == acceleration
    // 先由加速度改速度，再乘阻尼，最后用更新后的速度推进位置。目标 259 写 newPos[259] 和 vel[259]。
    // 其他线程只读取它的旧位置，所以速度可以原地改，位置使用两份缓冲。
    typename vec4<T>::Type velocity = vel[deviceOffset + index];

    velocity.x += accel.x * deltaTime;
    velocity.y += accel.y * deltaTime;
    velocity.z += accel.z * deltaTime;

    velocity.x *= damping;
    velocity.y *= damping;
    velocity.z *= damping;

    // new position = old position + velocity * deltaTime
    position.x += velocity.x * deltaTime;
    position.y += velocity.y * deltaTime;
    position.z += velocity.z * deltaTime;

    // store new position and velocity
    newPos[deviceOffset + index] = position;
    vel[deviceOffset + index]    = velocity;
}

template <typename T>
void integrateNbodySystem(DeviceData<T>         *deviceData,
                          cudaGraphicsResource **pgres,
                          unsigned int           currentRead,
                          float                  deltaTime,
                          float                  damping,
                          unsigned int           numBodies,
                          unsigned int           numDevices,
                          int                    blockSize,
                          bool                   bUsePBO)
{
    if (bUsePBO) {
        if (numDevices > 1) {
            checkCudaErrors(cudaSetDevice(0));
        }

        // GL 路径把当前缓冲映射为只读，另一个只写新值。指针按本次映射获取，解除映射后交还给 GL。
        checkCudaErrors(cudaGraphicsResourceSetMapFlags(pgres[currentRead], cudaGraphicsMapFlagsReadOnly));
        checkCudaErrors(cudaGraphicsResourceSetMapFlags(pgres[1 - currentRead], cudaGraphicsMapFlagsWriteDiscard));
        checkCudaErrors(cudaGraphicsMapResources(2, pgres, deviceData[0].stream));
        size_t bytes;
        checkCudaErrors(cudaGraphicsResourceGetMappedPointer(
            (void **)&(deviceData[0].dPos[currentRead]), &bytes, pgres[currentRead]));
        checkCudaErrors(cudaGraphicsResourceGetMappedPointer(
            (void **)&(deviceData[0].dPos[1 - currentRead]), &bytes, pgres[1 - currentRead]));
        // Peer copies and non-owner writes use deviceData[0].dPos directly.
        // Those pointers are only valid after this map; other devices' streams
        // do not wait for it.
        checkCudaErrors(cudaStreamSynchronize(deviceData[0].stream));
    }

    for (unsigned int dev = 0; dev != numDevices; dev++) {
        if (numDevices > 1) {
            cudaSetDevice(dev);
        }

        // numBlocks 由本卡负责的目标数决定。numTiles 由所有设备合计的源数决定。
        // 每个槽存四个标量，块长 256 时 FP32 要 4096 字节，FP64 要 8192 字节。
        int numBlocks     = (deviceData[dev].numBodies + blockSize - 1) / blockSize;
        int numTiles      = (numBodies + blockSize - 1) / blockSize;
        int sharedMemSize = blockSize * 4 * sizeof(T); // 4 floats for pos
        // GPU0 owns both ping-pong position buffers and velocity. Always pass
        // this map's GPU0 pointers into the kernel so a non-owner never writes
        // through a pre-map alias. Local scratch is the only per-device buffer.
        T *readPos = deviceData[0].dPos[currentRead];

        // 需要本地副本的卡先复制整份旧位置，同一流随后启动计算。读指针可以本地化，
        // 写指针仍指向设备 0 的新位置和速度，各卡用不同 offset 避免覆盖。
        if (deviceData[dev].dReadScratch != nullptr) {
            checkCudaErrors(cudaMemcpyPeerAsync(deviceData[dev].dReadScratch,
                                                dev,
                                                deviceData[0].dPos[currentRead],
                                                0,
                                                numBodies * 4 * sizeof(T),
                                                deviceData[dev].stream));
            readPos = deviceData[dev].dReadScratch;
        }

        integrateBodies<T><<<numBlocks, blockSize, sharedMemSize, deviceData[dev].stream>>>(
            (typename vec4<T>::Type *)deviceData[0].dPos[1 - currentRead],
            (typename vec4<T>::Type *)readPos,
            (typename vec4<T>::Type *)deviceData[0].dVel,
            deviceData[dev].offset,
            deviceData[dev].numBodies,
            deltaTime,
            damping,
            numTiles);

        if (numDevices > 1) {
            checkCudaErrors(cudaEventRecord(deviceData[dev].event, deviceData[dev].stream));
        }

        // check if kernel invocation generated an error
        getLastCudaError("Kernel execution failed");
    }

    if (numDevices > 1) {
        // Single-GPU stays on the legacy default stream (see _initialize())
        // and keeps queuing kernels without a host wait here. Multi-GPU
        // kernels run on per-device non-blocking streams; wait so the next
        // step's peer copy and any PBO unmap see completed writes.
        // 每张卡在自己的流里记录完成事件。CPU 逐个等待，确保本步各段都结束后再交还 GL 或推进下一步。
        for (unsigned int dev = 0; dev < numDevices; dev++) {
            checkCudaErrors(cudaEventSynchronize(deviceData[dev].event));
        }
    }

    if (bUsePBO) {
        if (numDevices > 1) {
            checkCudaErrors(cudaSetDevice(0));
        }

        checkCudaErrors(cudaGraphicsUnmapResources(2, pgres, deviceData[0].stream));
        // GL (windowed display) may use the PBO as soon as update() returns.
        checkCudaErrors(cudaStreamSynchronize(deviceData[0].stream));
    }
}

// Explicit specializations needed to generate code
template void integrateNbodySystem<float>(DeviceData<float>     *deviceData,
                                          cudaGraphicsResource **pgres,
                                          unsigned int           currentRead,
                                          float                  deltaTime,
                                          float                  damping,
                                          unsigned int           numBodies,
                                          unsigned int           numDevices,
                                          int                    blockSize,
                                          bool                   bUsePBO);

template void integrateNbodySystem<double>(DeviceData<double>    *deviceData,
                                           cudaGraphicsResource **pgres,
                                           unsigned int           currentRead,
                                           float                  deltaTime,
                                           float                  damping,
                                           unsigned int           numBodies,
                                           unsigned int           numDevices,
                                           int                    blockSize,
                                           bool                   bUsePBO);

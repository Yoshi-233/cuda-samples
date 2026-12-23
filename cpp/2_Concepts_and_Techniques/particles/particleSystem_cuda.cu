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

// This file contains C wrappers around the some of the CUDA API and the
// kernel functions so that they can be called from "particleSystem.cpp"

#if defined(__APPLE__) || defined(MACOSX)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <GLUT/glut.h>
#else
#include <GL/freeglut.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>
#include <helper_cuda.h>
#include <helper_functions.h>
#include <string.h>

#include "particles_kernel_impl.cuh"
#include "thrust/device_ptr.h"
#include "thrust/for_each.h"
#include "thrust/iterator/zip_iterator.h"
#include "thrust/sort.h"

// 主机侧的 CUDA 封装。调用者见 particleSystem.cpp，实际设备代码见 particles_kernel_impl.cuh。
// 沿一次 update 阅读时，依次找 setParameters、integrateSystem、calcHash、sortParticles、
// reorderDataAndFindCellStart 和 collide。sortParticles 的定义在文件末尾。
extern "C"
{

    void cudaInit(int argc, char **argv)
    {
        int devID;

        // use command-line specified CUDA device, otherwise use device with highest
        // Gflops/s
        devID = findCudaDevice(argc, (const char **)argv);

        if (devID < 0) {
            printf("No CUDA Capable devices found, exiting...\n");
            exit(EXIT_SUCCESS);
        }
    }

    // size 是字节数。真正接收显存地址的是调用方的指针变量，所以传入它的地址 devPtr。
    void allocateArray(void **devPtr, size_t size) { checkCudaErrors(cudaMalloc(devPtr, size)); }

    void freeArray(void *devPtr) { checkCudaErrors(cudaFree(devPtr)); }

    void threadSync() { checkCudaErrors(cudaDeviceSynchronize()); }

    void copyArrayToDevice(void *device, const void *host, int offset, int size)
    {
        // 先转成按字节寻址的 char* 再加 offset。若从粒子 703 开始写，偏移为 703 × 4 × 4 字节。
        checkCudaErrors(cudaMemcpy((char *)device + offset, host, size, cudaMemcpyHostToDevice));
    }

    void registerGLBufferObject(uint vbo, struct cudaGraphicsResource **cuda_vbo_resource)
    {
        // vbo 是 GL 创建的缓冲区编号，CUDA 把注册所得的资源句柄写到调用者提供的地址。
        // 这里允许读写。每轮积分要读取旧位置，再原地写回，不能假定旧内容可以丢弃。
        checkCudaErrors(cudaGraphicsGLRegisterBuffer(cuda_vbo_resource, vbo, cudaGraphicsMapFlagsNone));
    }

    void unregisterGLBufferObject(struct cudaGraphicsResource *cuda_vbo_resource)
    {
        // 撤销注册关系后，VBO 仍由 OpenGL 管理。最终释放在 ParticleSystem::_finalize 的 glDeleteBuffers。
        checkCudaErrors(cudaGraphicsUnregisterResource(cuda_vbo_resource));
    }

    void *mapGLBufferObject(struct cudaGraphicsResource **cuda_vbo_resource)
    {
        void *ptr;
        // 映射列表中只有 1 个资源，末尾的 0 指默认流。映射前提交的图形工作要先于该流后续的 CUDA 工作完成。
        // 从映射到解除映射，OpenGL 不能同时使用这块资源。
        checkCudaErrors(cudaGraphicsMapResources(1, cuda_vbo_resource, 0));
        size_t num_bytes;
        // 将本次可用的设备地址和字节数分别写到 ptr、num_bytes。传入的是一个资源句柄，故解引用一次。
        // 默认位置 VBO 为 16384 × sizeof(float4) = 262144 字节。映射得到的指针可能随下次映射而改变。
        checkCudaErrors(cudaGraphicsResourceGetMappedPointer((void **)&ptr, &num_bytes, *cuda_vbo_resource));
        return ptr;
    }

    void unmapGLBufferObject(struct cudaGraphicsResource *cuda_vbo_resource)
    {
        // 该流先前的 CUDA 工作会在之后提交的图形工作开始前完成。解除映射后不能继续使用旧设备指针。
        // 这里把单个句柄的地址作为长度为 1 的列表传入。VBO 可继续绘制，下一次更新再映射。
        checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_vbo_resource, 0));
    }

    void copyArrayFromDevice(void *host, const void *device, struct cudaGraphicsResource **cuda_vbo_resource, int size)
    {
        // 判断的是外层指针。调用者要直接拷贝普通显存时需传空指针，传一个值为空的句柄的地址仍会进入映射分支。
        if (cuda_vbo_resource) {
            device = mapGLBufferObject(cuda_vbo_resource);
        }

        checkCudaErrors(cudaMemcpy(host, device, size, cudaMemcpyDeviceToHost));

        if (cuda_vbo_resource) {
            unmapGLBufferObject(*cuda_vbo_resource);
        }
    }

    void setParameters(SimParams *hostParams)
    {
        // 将主机结构体的当前值复制到设备端的 cudaParams 符号，后续积分、分格和碰撞读取同一组参数。
        // copy parameters to constant memory
        checkCudaErrors(cudaMemcpyToSymbol(cudaParams, hostParams, sizeof(SimParams)));
    }

    // Round a / b to nearest higher integer value
    uint iDivUp(uint a, uint b) { return (a % b != 0) ? (a / b + 1) : (a / b); }

    // compute grid and thread block size for a given number of elements
    void computeGridSize(uint n, uint blockSize, uint &numBlocks, uint &numThreads)
    // 正数 n 不足一块时缩小块大小，其余情况按块上限向上取整。默认 n = 16384，
    // 算格号与重排用 64 块 × 256 线程，碰撞则用 256 块 × 64 线程。
    {
        numThreads = min(blockSize, n);
        numBlocks  = iDivUp(n, numThreads);
    }

    void integrateSystem(float *pos, float *vel, float deltaTime, uint numParticles)
    {
        // 这里只包装已有设备指针。把 4 个连续 float 当成一条记录，d_pos4 + i 就是第 i 个球心。
        thrust::device_ptr<float4> d_pos4((float4 *)pos);
        thrust::device_ptr<float4> d_vel4((float4 *)vel);

        // zip 让第 i 次操作同时看到 pos[i] 和 vel[i] 的引用。for_each 遍历左闭右开区间 [0,numParticles)，
        // 在设备端调用 integrate_functor::operator()。函数对象保存步长，读写结果直接落回原数组。
        thrust::for_each(thrust::make_zip_iterator(d_pos4, d_vel4),
                         thrust::make_zip_iterator(d_pos4 + numParticles, d_vel4 + numParticles),
                         integrate_functor(deltaTime));
    }

    void calcHash(uint *gridParticleHash, uint *gridParticleIndex, float *pos, int numParticles)
    {
        uint numThreads, numBlocks;
        computeGridSize(numParticles, 256, numBlocks, numThreads);

        // execute the kernel
        // 对应 particles_kernel_impl.cuh 中的 calcHashD。每个有效线程按原粒子下标写一对键和值。
        // 这里只生成长度为 N 的两个整数数组。第 50 步的原编号 703 得到键 4161、值 703。
        calcHashD<<<numBlocks, numThreads>>>(gridParticleHash, gridParticleIndex, (float4 *)pos, numParticles);

        // 检查最近一次启动错误。这个检查不保证 GPU 已经跑完核函数。后续操作沿用默认流的顺序。
        // check if kernel invocation generated an error
        getLastCudaError("Kernel execution failed");
    }

    void reorderDataAndFindCellStart(uint  *cellStart,
                                     uint  *cellEnd,
                                     float *sortedPos,
                                     float *sortedVel,
                                     uint  *gridParticleHash,
                                     uint  *gridParticleIndex,
                                     float *oldPos,
                                     float *oldVel,
                                     uint   numParticles,
                                     uint   numCells)
    {
        uint numThreads, numBlocks;
        computeGridSize(numParticles, 256, numBlocks, numThreads);

        // set all cells to empty
        // 排序后只会为非空单元写入范围。先把每个单元的起点标为 0xffffffff，后面即可跳过空单元。
        // cudaMemset 按字节填充，低 8 位 0xff 重复四次得到 uint 的全 1。空格不会读取 cellEnd。
        // 默认 262144 格，起点表占 1 MiB。每步重置可清掉刚刚变空的格子的旧下标。
        checkCudaErrors(cudaMemset(cellStart, 0xffffffff, numCells * sizeof(uint)));

        // 每个线程在共享内存中放一个网格编号，额外的一项让块首线程带入上一块末尾的编号。
        // 每块 (256 + 1) × 4 = 1028 字节，作为第三个启动参数传给核函数，放入动态共享内存 sharedHash。
        // 块首线程从显存取前一项，其余线程通过本块共享内存取前一项。
        uint smemSize = sizeof(uint) * (numThreads + 1);
        reorderDataAndFindCellStartD<<<numBlocks, numThreads, smemSize>>>(cellStart,
                                                                          cellEnd,
                                                                          (float4 *)sortedPos,
                                                                          (float4 *)sortedVel,
                                                                          gridParticleHash,
                                                                          gridParticleIndex,
                                                                          (float4 *)oldPos,
                                                                          (float4 *)oldVel,
                                                                          numParticles);
        getLastCudaError("Kernel execution failed: reorderDataAndFindCellStartD");
    }

    void collide(float *newVel,
                 float *sortedPos,
                 float *sortedVel,
                 uint  *gridParticleIndex,
                 uint  *cellStart,
                 uint  *cellEnd,
                 uint   numParticles,
                 uint   numCells)
    {
        // thread per particle
        uint numThreads, numBlocks;
        computeGridSize(numParticles, 64, numBlocks, numThreads);

        // execute the kernel
        // 每个线程读取一个排序位置，遍历周围 27 格。sortedVel 是全体粒子的只读快照，
        // newVel 指向原顺序的 m_dVel。这样相邻线程可以独立写回而不互相覆盖输入。
        collideD<<<numBlocks, numThreads>>>((float4 *)newVel,
                                            (float4 *)sortedPos,
                                            (float4 *)sortedVel,
                                            gridParticleIndex,
                                            cellStart,
                                            cellEnd,
                                            numParticles);

        // check if kernel invocation generated an error
        getLastCudaError("Kernel execution failed");
    }

    void sortParticles(uint *dGridParticleHash, uint *dGridParticleIndex, uint numParticles)
    {
        /*
         * 和 radixSortThrust.cu 的 sort_by_key 用法相同。这里拿到的是已经分配好的设备指针，
         * 用 device_ptr 包装后，Thrust 能从迭代器类型识别设备端范围。包装本身不拷贝数据，也不接管释放。
         * 前两个参数圈出 numParticles 个键，第三个参数指向同样多的值。调用完成后，原数组已被重排。
         *
         * 代入 6 个粒子。网格编号 [3, 1, 3, 2, 1, 0]，粒子原下标 [0, 1, 2, 3, 4, 5]。
         * 一种有效输出是网格编号 [0, 1, 1, 2, 3, 3]，粒子原下标 [5, 1, 4, 3, 0, 2]。
         * 网格 1 的两个粒子现在相邻。下一个核函数以新位置 2 查到原粒子 4，再取它的位置和速度。
         */
        // 对照 particles.html 第 50 步，排序下标 704、705 的键同为 4161，值分别是 703、729。
        // 算法只依赖相同键连续，不要求同格内按原编号有序。下一步按值回到原数组取出两条 float4。
        thrust::sort_by_key(thrust::device_ptr<uint>(dGridParticleHash),
                            thrust::device_ptr<uint>(dGridParticleHash + numParticles),
                            thrust::device_ptr<uint>(dGridParticleIndex));
    }

} // extern "C"

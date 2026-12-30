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
This file contains simple wrapper functions that call the CUDA kernels
*/
#define HELPERGL_EXTERN_GL_FUNC_IMPLEMENTATION

// includes for OpenGL
#include <helper_gl.h>

// includes
#include <cstdio>
#include <cstdlib>
#include <cuda_gl_interop.h>
#include <helper_cuda.h>
#include <string.h>

#include "ParticleSystem.cuh"
#include "particles_kernel_device.cuh"
#include "thrust/device_ptr.h"
#include "thrust/for_each.h"
#include "thrust/iterator/zip_iterator.h"
#include "thrust/sort.h"

extern "C"
{

    cudaArray *noiseArray;

    // 主机更新一份 SimParams 到设备常量内存。时间、重力、噪声参数在这次粒子更新中共用。
    void setParameters(SimParams *hostParams)
    {
        // copy parameters to constant memory
        checkCudaErrors(cudaMemcpyToSymbol(cudaParams, hostParams, sizeof(SimParams)));
    }

    // Round a / b to nearest higher integer value
    int iDivUp(int a, int b) { return (a % b != 0) ? (a / b + 1) : (a / b); }

    // compute grid and thread block size for a given number of elements
    void computeGridSize(int n, int blockSize, int &numBlocks, int &numThreads)
    {
        numThreads = min(blockSize, n);
        numBlocks  = iDivUp(n, numThreads);
    }

    inline float frand() { return rand() / (float)RAND_MAX; }

    // create 3D texture containing random values
    // 每个纹素放四个 [-1,1] 的随机分量。下面开启三线性采样和循环寻址，
    // 使附近的粒子查询到相关的扰动，noise3D 取前三个分量作为方向增量。
    void createNoiseTexture(int w, int h, int d)
    {
        cudaExtent size     = make_cudaExtent(w, h, d);
        size_t     elements = size.width * size.height * size.depth;

        float *volumeData = (float *)malloc(elements * 4 * sizeof(float));
        float *ptr        = volumeData;

        for (size_t i = 0; i < elements; i++) {
            *ptr++ = frand() * 2.0f - 1.0f;
            *ptr++ = frand() * 2.0f - 1.0f;
            *ptr++ = frand() * 2.0f - 1.0f;
            *ptr++ = frand() * 2.0f - 1.0f;
        }

        cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float4>();
        checkCudaErrors(cudaMalloc3DArray(&noiseArray, &channelDesc, size));

        cudaMemcpy3DParms copyParams = {0};
        copyParams.srcPtr =
            make_cudaPitchedPtr((void *)volumeData, size.width * sizeof(float4), size.width, size.height);
        copyParams.dstArray = noiseArray;
        copyParams.extent   = size;
        copyParams.kind     = cudaMemcpyHostToDevice;
        checkCudaErrors(cudaMemcpy3D(&copyParams));

        free(volumeData);

        cudaResourceDesc texRes;
        memset(&texRes, 0, sizeof(cudaResourceDesc));

        texRes.resType         = cudaResourceTypeArray;
        texRes.res.array.array = noiseArray;

        cudaTextureDesc texDescr;
        memset(&texDescr, 0, sizeof(cudaTextureDesc));

        texDescr.normalizedCoords = true;
        texDescr.filterMode       = cudaFilterModeLinear;
        texDescr.addressMode[0]   = cudaAddressModeWrap;
        texDescr.addressMode[1]   = cudaAddressModeWrap;
        texDescr.addressMode[2]   = cudaAddressModeWrap;
        texDescr.readMode         = cudaReadModeElementType;

        checkCudaErrors(cudaCreateTextureObject(&noiseTex, &texRes, &texDescr, NULL));
    }

    void
    integrateSystem(float4 *oldPos, float4 *newPos, float4 *oldVel, float4 *newVel, float deltaTime, int numParticles)
    {
        thrust::device_ptr<float4> d_newPos(newPos);
        thrust::device_ptr<float4> d_newVel(newVel);
        thrust::device_ptr<float4> d_oldPos(oldPos);
        thrust::device_ptr<float4> d_oldVel(oldVel);

        // zip 只把四个数组的同一下标组合给函数对象，不新建交错排列的粒子数组。
        // 例如编号 7 得到 (新位置[7],新速度[7],旧位置[7],旧速度[7])，顺序与外层形参有差别。
        thrust::for_each(
            thrust::make_zip_iterator(d_newPos, d_newVel, d_oldPos, d_oldVel),
            thrust::make_zip_iterator(
                d_newPos + numParticles, d_newVel + numParticles, d_oldPos + numParticles, d_oldVel + numParticles),
            integrate_functor(deltaTime, noiseTex));
    }

    void calcDepth(float4 *pos,
                   float  *keys,    // output
                   uint   *indices, // output
                   float3  sortVector,
                   int     numParticles)
    {
        thrust::device_ptr<float4> d_pos(pos);
        thrust::device_ptr<float>  d_keys(keys);
        thrust::device_ptr<uint>   d_indices(indices);

        // 这里每个元素计算一个键。跟到 particles_kernel_device.cuh 看取负号的点积，
        // 再看 sequence 将每个键和原始粒子编号配对。
        thrust::for_each(thrust::make_zip_iterator(d_pos, d_keys),
                         thrust::make_zip_iterator(d_pos + numParticles, d_keys + numParticles),
                         calcDepth_functor(sortVector));

        thrust::sequence(d_indices, d_indices + numParticles);
    }

    // 假设三颗粒子的投影是 2、5、1，键就是 -2、-5、-1。升序排序后索引变成 1、0、2。
    // GL 按这张索引表取顶点。更换观察方向时只要重新算键和顺序，不必重排完整粒子记录。
    void sortParticles(float *sortKeys, uint *indices, uint numParticles)
    {
        thrust::sort_by_key(thrust::device_ptr<float>(sortKeys),
                            thrust::device_ptr<float>(sortKeys + numParticles),
                            thrust::device_ptr<uint>(indices));
    }

} // extern "C"

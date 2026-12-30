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

#ifndef _VOLUMEFILTER_KERNEL_CU_
#define _VOLUMEFILTER_KERNEL_CU_

#include <helper_cuda.h>
#include <helper_math.h>

#include "volumeFilter.h"

typedef unsigned int   uint;
typedef unsigned char  uchar;
typedef unsigned short ushort;

// 系数表的 xyz 是相对体素偏移，w 是权重。27 个 float4 共 432 字节，所有线程共用。
__constant__ float4 c_filterData[VOLUMEFILTER_MAXWEIGHTS];

// 滤波阶段一个线程对应一个输出体素。与 volumeRender_kernel.cu 的每线程一条视线分开看。
__global__ void d_filter_surface3d(int                 filterSize,
                                   float               filter_offset,
                                   cudaExtent          volumeSize,
                                   cudaTextureObject_t volumeTexIn,
                                   cudaSurfaceObject_t volumeTexOut)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= volumeSize.width || y >= volumeSize.height || z >= volumeSize.depth) {
        return;
    }

    float  filtered  = 0;
    float4 basecoord = make_float4(x, y, z, 0);

    // 以 (3,4,5) 为例，表项 13、14 构造的坐标依次为 (3,4,5)、(4,4,5)。
    // 要特别核对 volume.cpp 的 normalizedCoords=true 和 Wrap。按这个配置，整数坐标取小数部分后
    // 都回到 0，不能采到期望的不同邻居。若按归一化坐标采样，宽 32 时第 3、4 列的中心应为
    // (3+0.5)/32 和 (4+0.5)/32，相差 1/32。这里保留原样，区分预期邻域与实际传参。
    for (int i = 0; i < filterSize; i++) {
        float4 coord = basecoord + c_filterData[i];
        filtered += tex3D<float>(volumeTexIn, coord.x, coord.y, coord.z) * c_filterData[i].w;
    }

    filtered += filter_offset;

    VolumeType output = VolumeTypeInfo<VolumeType>::convert(filtered);

    // surface writes need byte offsets for x!
    // surface 的 x 按字节，y、z 按行和层。若 VolumeType 改为 unsigned short，
    // 第 3 列要传 6，写入仍在第 4 行、第 5 层，不能把三个坐标全乘 2。
    surf3Dwrite(output, volumeTexOut, x * sizeof(VolumeType), y, z);
}

static unsigned int iDivUp(size_t a, size_t b)
{
    size_t val = (a % b != 0) ? (a / b + 1) : (a / b);
    if (val > UINT_MAX) {
        fprintf(stderr, "\nUINT_MAX limit exceeded in iDivUp() exiting.....\n");
        exit(EXIT_FAILURE); // val exceeds limit
    }

    return static_cast<unsigned int>(val);
}

extern "C" Volume *VolumeFilter_runFilter(Volume *input,
                                          Volume *output0,
                                          Volume *output1,
                                          int     iterations,
                                          int     numWeights,
                                          float4 *weights,
                                          float   postWeightOffset)
{
    Volume      *swap = 0;
    cudaExtent   size = input->size;
    // 默认元素 1 字节，线程块为 (32,32,1)。处理 32³ 的卷时网格是 (1,1,32)，块号 z 选切片。
    unsigned int dim  = 32 / sizeof(VolumeType);
    dim3         blockSize(dim, dim, 1);
    dim3 gridSize(iDivUp(size.width, blockSize.x), iDivUp(size.height, blockSize.y), iDivUp(size.depth, blockSize.z));

    // set weights
    checkCudaErrors(cudaMemcpyToSymbol(c_filterData, weights, sizeof(float4) * numWeights));

    // 同一轮读旧卷、写另一卷，避免某线程刚写完就改变邻居本轮的输入。前后启动在同一流里依次执行。
    for (int i = 0; i < iterations; i++) {
        d_filter_surface3d<<<gridSize, blockSize>>>(
            numWeights, postWeightOffset, size, input->volumeTex, output0->volumeSurf);

        getLastCudaError("filter kernel failed");

        // 只交换主机侧指针。首轮交换后 output0 暂时指向原始卷，所以下面特地换成 output1，
        // 保证后续只在两个可写卷间交替。0 轮返回原始卷，奇数轮返回首个工作卷，正偶数轮返回第二个。
        swap    = input;
        input   = output0;
        output0 = swap;

        if (i == 0) {
            output0 = output1;
        }
    }

    return input;
}
#endif

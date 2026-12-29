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

#ifndef _BINDLESSTEXTURE_CU_
#define _BINDLESSTEXTURE_CU_

// includes, cuda
#include <cuda_runtime.h>
#include <vector_types.h>

// CUDA utilities and system includes
#include <helper_cuda.h>
#include <vector_types.h>

typedef unsigned int  uint;
typedef unsigned char uchar;

// 这个描述在 .cpp 与 .cu 的主机代码之间传递，#pragma pack(push, 4) 与 pop 限定结构体字段的对齐范围。
// 它与 cudaArray 的排布、主机图像的行跨度、纹理采样方式分别由不同的机制控制。
#pragma pack(push, 4)
// 同一个 Image 在三个地方承担不同职责。沿字段看清楚对象的归属。
// loadImageData 的 images[i] 持有读图得到的主机指针和尺寸。contentImages[i] 记录整套多级纹理。
// atlasImage 则管理一张 4 × 4 的句柄表。GPU 核函数收到 textureObject 的值，不会直接访问这个 C++ 对象。
struct Image
{
    // 主机缓冲区。输入图指向 uchar4 格式的像素，句柄表则指向 16 个 uint2。类型要看创建它的代码。
    void                *h_data;
    // 这里描述二维资源，宽高按元素计，depth 为 0。用于 cudaMemcpy3D 时再指定拷贝一层。
    cudaExtent           size;
    cudaResourceType     type;
    // 本例根据 type 使用其中一个数组字段。句柄表用普通二维 dataArray，内容图用多级 mipmapArray。
    cudaArray_t          dataArray;
    cudaMipmappedArray_t mipmapArray;
    // 纹理对象把资源和读取规则联系起来。句柄占 8 字节，复制它不复制图像，也不延长底层资源的生命周期。
    cudaTextureObject_t  textureObject;

    // 初始为空，字段由创建者逐一填写。这个结构没有自动回收裸指针或 CUDA 资源的析构函数。
    Image() { memset(this, 0, sizeof(Image)); }
};
#pragma pack(pop)

// 在 CPU 上检查示例自己的前提，例如实际层尺寸等于上一层各边整除 2 后钳到至少 1 的结果。
// 宏里的 #condition 把表达式变成可打印的字符串，便于定位失败条件。CUDA API 返回码另由 checkCudaErrors 检查。
inline void _checkHost(bool test, const char *condition, const char *file, int line, const char *func)
{
    if (!test) {
        fprintf(stderr, "HOST error at %s:%d (%s) \"%s\" \n", file, line, condition, func);
        exit(EXIT_FAILURE);
    }
}

#define checkHost(condition) _checkHost(condition, #condition, __FILE__, __LINE__, __FUNCTION__)

#endif

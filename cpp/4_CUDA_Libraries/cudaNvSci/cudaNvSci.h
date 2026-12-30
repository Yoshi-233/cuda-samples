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

#ifndef CUDANVSCI_H
#define CUDANVSCI_H

#include <cuda_runtime.h>
#include <helper_cuda.h>
// 这两个头来自独立的 NvSci 开发环境。CUDA Runtime 提供导入接口，实际 NvSci 对象由平台库创建。
#include <nvscibuf.h>
#include <nvscisync.h>
#include <vector>

// 这是 NvSciError 的检查宏。CUDA Runtime 的返回值则由 checkCudaErrors 处理。
#define checkNvSciErrors(call)                                   \
    do {                                                         \
        NvSciError _status = call;                               \
        if (NvSciError_Success != _status) {                     \
            printf("NVSCI call in file '%s' in line %i returned" \
                   " %d, expected %d\n",                         \
                   __FILE__,                                     \
                   __LINE__,                                     \
                   _status,                                      \
                   NvSciError_Success);                          \
            fflush(stdout);                                      \
            exit(EXIT_FAILURE);                                  \
        }                                                        \
    } while (0)

// imageKernels.cu 定义下面两个普通主机函数，分别往传入的流里提交旋转和灰度核函数。
extern void rotateKernel(cudaTextureObject_t &texObj,
                         const float          angle,
                         unsigned int        *d_outputData,
                         const int            imageWidth,
                         const int            imageHeight,
                         cudaStream_t         stream);
// 这里的 d_rgbaImage 指向旋转结果。灰度处理会直接修改这份线性数据，并在保存前等待回拷完成。
extern void launchGrayScaleKernel(unsigned int *d_rgbaImage,
                                  std::string   image_filename,
                                  size_t        imageWidth,
                                  size_t        imageHeight,
                                  cudaStream_t  stream);

// 【主线程持有的对象】先读 runCudaNvSci，再回来对照这些成员。两个工作对象的类定义在 cudaNvSci.cpp 内。
class cudaNvSci
{
private:
    // 设备编号用于 cudaSetDevice，同一张卡上的两个任务仍会各自创建流和导入句柄。
    int            m_isMultiGPU;
    int            m_cudaNvSciSignalDeviceId;
    int            m_cudaNvSciWaitDeviceId;
    // 原始 PPM 展开后的主机指针，与 rawBufObj 对应的 CUDA 映射分开。m_bufSize 表示线性像素数据的字节数。
    unsigned char *image_data;
    size_t         m_bufSize;
    size_t         imageWidth;
    size_t         imageHeight;

public:
    // 两个 Module 提供各自的对象管理环境。AttrList 描述要求，Reconcile 得到兼容要求，ObjAlloc 才分配实际对象。
    NvSciSyncModule   syncModule;
    NvSciBufModule    buffModule;
    // 同步属性由发信号和等待的两端分别提出。若约束无法兼容，检查下方的冲突列表和返回码。
    NvSciSyncAttrList syncUnreconciledList[2];
    NvSciSyncAttrList syncReconciledList;
    NvSciSyncAttrList syncConflictList;

    // raw 两端使用，收集两份列表。image 只有旋转端使用，虽然预留两个位置，实际协调时只传第一份。
    NvSciBufAttrList rawBufUnreconciledList[2];
    NvSciBufAttrList imageBufUnreconciledList[2];
    NvSciBufAttrList rawBufReconciledList;
    NvSciBufAttrList buffConflictList;
    NvSciBufAttrList imageBufReconciledList;
    NvSciBufAttrList imageBufConflictList;
    NvSciBufAttrList buffAttrListOut;

    // syncObj 负责两端协调，rawBufObj 存两端交接的像素，imageBufObj 存供纹理采样的输入。
    NvSciSyncObj    syncObj;
    NvSciBufObj     rawBufObj;
    NvSciBufObj     imageBufObj;
    // fence 表示一次具体的同步点。这里用同一进程中的指针交给两个 CPU 线程，不能把这个指针直接传到其他进程。
    NvSciSyncFence *fence;

    cudaNvSci(int               isMultiGPU,
              std::vector<int> &deviceIds,
              unsigned char    *image_data,
              size_t            imageWidth,
              size_t            imageHeight);

    void initNvSci();

    // 调用返回前会 join 两个工作线程。本例的输出文件由 imageKernels.cu 中的 launchGrayScaleKernel 保存。
    void runCudaNvSci(std::string &image_filename);

    void createNvSciRawBufObj();

    void createNvSciSyncObj();

    void createNvSciBufImageObj();
};

#endif // CUDANVSCI_H

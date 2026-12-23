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

//
// DESCRIPTION:   Simple cuda producer header file
//

#ifndef _CUDA_PRODUCER_H_
#define _CUDA_PRODUCER_H_
#include <EGL/egl.h>
#include <EGL/eglext.h>

#include "cudaEGL.h"
#include "eglstrm_common.h"

extern EGLStreamKHR eglStream;
extern EGLDisplay   g_display;

// 生产者有两类状态。上下文、连接和存储在多轮测试之间保留，文件名与本轮布局由 cudaProducerInit 更新。
typedef struct _test_cuda_producer_s
{
    //  Stream params
    char                 *fileName1;
    char                 *fileName2;
    // CPU 端整帧暂存区。按较大的 ARGB 分配 1382400 字节，YUV 文件只用前 518400 字节。
    unsigned char        *pBuff;
    int                   frameCount;
    bool                  isARGB;
    bool                  pitchLinearOutput;
    unsigned int          width;
    unsigned int          height;
    // context 决定在哪个 CUDA 上下文工作，cudaConn 是本端提交和取回帧时传入的连接。
    CUcontext             context;
    CUeglStreamConnection cudaConn;
    // 第一组是可按字节寻址的设备指针，第二组是需要用数组 API 访问的 CUarray 句柄。
    // 数组长度按图像平面数确定。ARGB 四个通道交织在同一平面，平面式 YUV420 则有三个平面。
    CUdeviceptr           cudaPtrARGB[1];
    CUdeviceptr           cudaPtrYUV[3];
    CUarray               cudaArrARGB[1];
    CUarray               cudaArrYUV[3];
    EGLStreamKHR          eglStream;
    EGLDisplay            eglDisplay;
} test_cuda_producer_s;

// main 先调用 cudaDeviceCreateProducer 分配资源，再按轮 Init、按文件 Test，最后 Deinit。
void     cudaProducerInit(test_cuda_producer_s *cudaProducer,
                          EGLDisplay            eglDisplay,
                          EGLStreamKHR          eglStream,
                          TestArgs             *args);
CUresult cudaProducerTest(test_cuda_producer_s *parserArg, char *file);
CUresult cudaProducerDeinit(test_cuda_producer_s *cudaProducer);
CUresult cudaDeviceCreateProducer(test_cuda_producer_s *cudaProducer, CUdevice device);
#endif

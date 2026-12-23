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
#include <cuda.h>
#include <cuda_runtime.h>

#include "cudaEGL.h"
#include "eglstrm_common.h"

// 生产者进程持有显存，交接时把描述符提交给 EGLStream。消费者会从本端映射取得访问入口。
typedef struct _test_cuda_producer_s
{
    //  Stream params
    // context 是本进程的 CUDA 上下文。cudaConn 是 CUDA 生产端接入 EGLStream 后取得的连接。
    CUcontext             context;
    CUeglStreamConnection cudaConn;
    int                   cudaDevId;
    // 本地 EGLDisplay 表示选中的 EGL 平台连接。eglStream 是由接收的 fd 导入的流句柄。
    EGLStreamKHR          eglStream;
    EGLDisplay            eglDisplay;
    unsigned int          charCnt;
    bool                  profileAPI;
    // tempBuff 是 CPU 端的初始化数据。下面两份线性显存对应 A 和 B，默认各有 256 MiB。
    char                 *tempBuff;
    CUdeviceptr           cudaPtr;
    CUdeviceptr           cudaPtr1;
    // CUDA 执行流串起检查、写入、提交和收回。另一进程使用自己的执行流，跨进程依赖由 EGLStream 交接建立。
    CUstream              prodCudaStream;
} test_cuda_producer_s;

CUresult    cudaProducerInit(test_cuda_producer_s *cudaProducer, TestArgs *args);
// cudaEgl 按值传递，拷贝描述信息时不会拷贝一整帧像素。最后的 t 是轮次，一轮提交两帧。
CUresult    cudaProducerPresentFrame(test_cuda_producer_s *parserArg, CUeglFrame cudaEgl, int t);
CUresult    cudaProducerReturnFrame(test_cuda_producer_s *parserArg, CUeglFrame cudaEgl, int t);
CUresult    cudaProducerDeinit(test_cuda_producer_s *cudaProducer);
CUresult    cudaDeviceCreateProducer(test_cuda_producer_s *cudaProducer);
// filter 定义在 kernel.cu。宽度参数按每行字节数传入，expectedVal 和 newVal 分别表示检查值与写入值。
cudaError_t cudaProducer_filter(CUstream cStream,
                                char    *pSrc,
                                int      width,
                                int      height,
                                char     expectedVal,
                                char     newVal,
                                int      frameNumber);
void        cudaProducerPrepareFrame(CUeglFrame *cudaEgl, CUdeviceptr cudaPtr, int bufferSize);
#endif

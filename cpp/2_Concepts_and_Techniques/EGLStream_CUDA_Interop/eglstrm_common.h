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
// DESCRIPTION:   Common EGL stream functions header file
//

#ifndef _EGLSTRM_COMMON_H_
#define _EGLSTRM_COMMON_H_

#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include "cuda.h"
#include "cudaEGL.h"
#include "helper_cuda_drvapi.h"

// 同一份扩展名清单有多种用法。以第一项为例，tx 是函数指针类型，x 是 eglCreateStreamKHR。
// eglstrm_common.cpp 用它定义函数指针、生成查找表，其他文件用它声明外部变量。
// 清单还包含 GL 纹理消费者和跨进程 FD 入口。加载这些符号不代表本次传帧实际调用了它们。
#define EXTENSION_LIST(T)                                                                  \
    T(PFNEGLCREATESTREAMKHRPROC, eglCreateStreamKHR)                                       \
    T(PFNEGLDESTROYSTREAMKHRPROC, eglDestroyStreamKHR)                                     \
    T(PFNEGLQUERYSTREAMKHRPROC, eglQueryStreamKHR)                                         \
    T(PFNEGLQUERYSTREAMU64KHRPROC, eglQueryStreamu64KHR)                                   \
    T(PFNEGLQUERYSTREAMTIMEKHRPROC, eglQueryStreamTimeKHR)                                 \
    T(PFNEGLSTREAMATTRIBKHRPROC, eglStreamAttribKHR)                                       \
    T(PFNEGLSTREAMCONSUMERACQUIREKHRPROC, eglStreamConsumerAcquireKHR)                     \
    T(PFNEGLSTREAMCONSUMERRELEASEKHRPROC, eglStreamConsumerReleaseKHR)                     \
    T(PFNEGLSTREAMCONSUMERGLTEXTUREEXTERNALKHRPROC, eglStreamConsumerGLTextureExternalKHR) \
    T(PFNEGLGETSTREAMFILEDESCRIPTORKHRPROC, eglGetStreamFileDescriptorKHR)                 \
    T(PFNEGLQUERYDEVICESEXTPROC, eglQueryDevicesEXT)                                       \
    T(PFNEGLGETPLATFORMDISPLAYEXTPROC, eglGetPlatformDisplayEXT)                           \
    T(PFNEGLQUERYDEVICEATTRIBEXTPROC, eglQueryDeviceAttribEXT)                             \
    T(PFNEGLQUERYDEVICESTRINGEXTPROC, eglQueryDeviceStringEXT)                             \
    T(PFNEGLCREATESTREAMFROMFILEDESCRIPTORKHRPROC, eglCreateStreamFromFileDescriptorKHR)

// 读到 eglCreateStreamKHR(...) 时，预处理器会将函数名换成 my_eglCreateStreamKHR。
// 该指针在 eglSetupExtensions 里被填入真实地址，和加载 OpenGL 扩展函数的做法相似。
#define eglCreateStreamKHR                    my_eglCreateStreamKHR
#define eglDestroyStreamKHR                   my_eglDestroyStreamKHR
#define eglQueryStreamKHR                     my_eglQueryStreamKHR
#define eglQueryStreamu64KHR                  my_eglQueryStreamu64KHR
#define eglQueryStreamTimeKHR                 my_eglQueryStreamTimeKHR
#define eglStreamAttribKHR                    my_eglStreamAttribKHR
#define eglStreamConsumerAcquireKHR           my_eglStreamConsumerAcquireKHR
#define eglStreamConsumerReleaseKHR           my_eglStreamConsumerReleaseKHR
#define eglStreamConsumerGLTextureExternalKHR my_eglStreamConsumerGLTextureExternalKHR
#define eglGetStreamFileDescriptorKHR         my_eglGetStreamFileDescriptorKHR
#define eglCreateStreamFromFileDescriptorKHR  my_eglCreateStreamFromFileDescriptorKHR
#define eglQueryDevicesEXT                    my_eglQueryDevicesEXT
#define eglGetPlatformDisplayEXT              my_eglGetPlatformDisplayEXT
#define eglQueryDeviceAttribEXT               my_eglQueryDeviceAttribEXT
#define eglQueryDeviceStringEXT               my_eglQueryDeviceStringEXT

// ## 拼出变量名，#x 则保留需要向驱动查询的原始函数名字符串，例如 "eglCreateStreamKHR"。
#define EXTLST_DECL(tx, x)   tx my_##x = NULL;
#define EXTLST_EXTERN(tx, x) extern tx my_##x;
#define EXTLST_ENTRY(tx, x)  {(extlst_fnptr_t *)&my_##x, #x},

#define MAX_STRING_SIZE 256
// 720×480 是整张图的像素尺寸。每行占多少字节还取决于通道数、数据类型和行尾对齐。
#define WIDTH           720
#define HEIGHT          480

// 每轮 main 填一份参数，两端共用同一组参考文件与尺寸。数据本身由生产者另行读取。
// isARGB 选择如何解释像素，pitchLinearOutput 选择线性指针或 CUDA array，两者独立组合。
typedef struct _TestArgs
{
    char        *infile1;
    char        *infile2;
    bool         isARGB;
    unsigned int inputWidth;
    unsigned int inputHeight;
    bool         pitchLinearOutput;
} TestArgs;

int  eglSetupExtensions(void);
int  EGLStreamInit(int *dev);
void EGLStreamFini(void);
#endif

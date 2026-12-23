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
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "cuda.h"
#include "cudaEGL.h"
// 耗时以微秒为单位。这里采的是主机单调时钟，统计 CPU 调用接口花了多久，不直接给出 GPU 核函数耗时。
#define TIME_DIFF(end, start) (getMicrosecond(end) - getMicrosecond(start))

// extern 让一个进程中的多个翻译单元引用同一组变量。启动第二个进程后，这些变量仍然各有一份。
// 让两端引用同一条流靠的是导出、传递和导入文件描述符，单靠全局变量名做不到跨进程共享。
extern EGLStreamKHR g_producerEglStream;
extern EGLStreamKHR g_consumerEglStream;
extern EGLDisplay   g_producerEglDisplay;
extern EGLDisplay   g_consumerEglDisplay;
extern int          cudaDevIndexCons;
extern int          cudaDevIndexProd;
extern bool         verbose;

// 把扩展函数类型和名字列一次。与上一例相比，重点看 GetStreamFileDescriptor 和 CreateStreamFromFileDescriptor。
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
    T(PFNEGLQUERYDEVICESEXTPROC, eglQueryDevicesEXT)                                       \
    T(PFNEGLGETPLATFORMDISPLAYEXTPROC, eglGetPlatformDisplayEXT)                           \
    T(PFNEGLGETSTREAMFILEDESCRIPTORKHRPROC, eglGetStreamFileDescriptorKHR)                 \
    T(PFNEGLQUERYDEVICEATTRIBEXTPROC, eglQueryDeviceAttribEXT)                             \
    T(PFNEGLQUERYDEVICESTRINGEXTPROC, eglQueryDeviceStringEXT)                             \
    T(PFNEGLCREATESTREAMFROMFILEDESCRIPTORKHRPROC, eglCreateStreamFromFileDescriptorKHR)

// DECL 定义函数指针，EXTERN 在其他文件声明，ENTRY 把变量地址和原始名字组成 eglGetProcAddress 的查找表。
#define EXTLST_DECL(tx, x)   tx x = NULL;
#define EXTLST_EXTERN(tx, x) extern tx x;
#define EXTLST_ENTRY(tx, x)  {(extlst_fnptr_t *)&x, #x},

#define MAX_STRING_SIZE 256
// 下面三个常量都是单字节的测试值。初始为 1，j=0 时生产者写 7、消费者写 4，收回后重置为 2。
// 第 j 轮两块缓冲区走同样的变化，单卡时为 1+j → 7+j → 4+j → 2+j。j 表示轮号，取值 0 到 9。
#define INIT_DATA       0x01
#define PROD_DATA       0x07
#define CONS_DATA       0x04

// 这是 Unix 域 socket 的路径前缀。main 再拼上消费者 PID，让同时运行的不同进程对各自通信。
#define SOCK_PATH "/tmp/tegra_sw_egl_socket"

// charCnt 统计一帧的字节总数。isProducer 选角色。socketPath 告诉两端用哪个本机地址会合。
// 这份结构体只在进程内部传参，另一个进程从命令行取得路径，图像本身不放在这里。
typedef struct _TestArgs
{
    unsigned int charCnt;
    bool         isProducer;
    const char  *socketPath;
} TestArgs;

extern int WIDTH, HEIGHT;

int  eglSetupExtensions(bool is_dgpu);
int  EGLStreamInit(bool isCrossDevice, int isConsumer, EGLNativeFileDescriptorKHR fileDesc);
void EGLStreamFini(void);

int EGLStreamSetAttr(EGLDisplay display, EGLStreamKHR eglStream);
// 按角色看，消费者调用 Connect 和 Sendfd，生产者调用 Create 和 Receivefd。图像的方向恰好相反。
int UnixSocketConnect(const char *socket_name);
int EGLStreamSendfd(int send_fd, int fd_to_send);
int UnixSocketCreate(const char *socket_name);
int EGLStreamReceivefd(int connect_fd);

// tv_sec 乘 1000000，tv_nsec 除 1000，统一换算成微秒再取差值。
static clockid_t clock_id = CLOCK_MONOTONIC; // CLOCK_PROCESS_CPUTIME_ID;
static double    getMicrosecond(struct timespec t) { return ((t.tv_sec) * 1000000.0 + (t.tv_nsec) / 1.0e3); }

static inline void getTime(struct timespec *t) { clock_gettime(clock_id, t); }
#endif

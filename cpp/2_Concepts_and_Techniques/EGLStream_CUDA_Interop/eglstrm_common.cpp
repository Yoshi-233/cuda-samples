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
// DESCRIPTION:   Common egl stream functions
//

#include "eglstrm_common.h"

// 两端在同一个进程，直接共用这条 EGLStream。各自的 CUcontext 和连接句柄保存在另两个结构体中。
EGLStreamKHR eglStream;
EGLDisplay   g_display;
EGLAttrib    cudaIndex;

#if defined(EXTENSION_LIST)
// 先为每个入口定义一个初值为 NULL 的函数指针，下面再用同一清单生成“指针的地址、函数名”对照表。
EXTENSION_LIST(EXTLST_DECL)
typedef void (*extlst_fnptr_t)(void);
static struct
{
    extlst_fnptr_t *fnptr;
    char const     *name;
} extensionList[] = {EXTENSION_LIST(EXTLST_ENTRY)};

// 先看 eglstrm_common.h 的 EXTENSION_LIST。循环给每个变量填函数地址，任一查找失败就返回 0。
// 拿到地址只说明入口可以解析，具体设备能否使用还要看扩展支持与后面的调用结果。
int eglSetupExtensions(void)
{
    unsigned int i;

    for (i = 0; i < (sizeof(extensionList) / sizeof(*extensionList)); i++) {
        *extensionList[i].fnptr = eglGetProcAddress(extensionList[i].name);
        if (*extensionList[i].fnptr == NULL) {
            printf("Couldn't get address of %s()\n", extensionList[i].name);
            return 0;
        }
    }

    return 1;
}

// 从 EGL 这边枚举设备，反查 CUDA 编号并写给 main 的 devId。函数返回值 1 / 0 单独表示成功 / 失败。
int EGLStreamInit(int *cuda_device)
{
    // 这里有两件事。没有指定非零 FIFO 长度，默认 mailbox 只保留最新的待取帧，生产过快可能丢帧。
    // REUSE 设为假控制的是没有新帧时能否把上一帧再交给消费者。它不负责让生产者回收显存。
    static const EGLint streamAttrMailboxMode[] = {EGL_SUPPORT_REUSE_NV, EGL_FALSE, EGL_NONE};
    EGLBoolean          eglStatus;
#define MAX_EGL_DEVICES 4
    EGLint       numDevices = 0;
    EGLDeviceEXT devices[MAX_EGL_DEVICES];
    // 4 是本地 devices 数组的容量，实际写入的设备数放在 numDevices。EGL 设备也可能来自其他实现。
    eglStatus = eglQueryDevicesEXT(MAX_EGL_DEVICES, devices, &numDevices);
    if (eglStatus != EGL_TRUE) {
        printf("Error querying EGL devices\n");
        exit(EXIT_FAILURE);
    }

    if (numDevices == 0) {
        printf("No EGL devices found.. Waiving\n");
        eglStatus = EGL_FALSE;
        exit(EXIT_WAIVED);
    }

    int egl_device_id = 0;
    for (egl_device_id = 0; egl_device_id < numDevices; egl_device_id++) {
        // egl_device_id 是 EGL 列表的下标，cudaIndex 才是通过 NVIDIA 扩展查出的 CUDA 设备编号。
        // 例如本机 T400 对应 CUDA 0。不能假定 EGL 列表第 i 项就对应 CUDA i。
        eglStatus = eglQueryDeviceAttribEXT(devices[egl_device_id], EGL_CUDA_DEVICE_NV, &cudaIndex);
        if (eglStatus == EGL_TRUE) {
            *cuda_device = cudaIndex; // We select first EGL-CUDA Capable device.
            printf("Found EGL-CUDA Capable device with CUDA Device id = %d\n", (int)cudaIndex);
            break;
        }
    }

    if (egl_device_id >= numDevices) {
        printf("No CUDA Capable EGL Device found.. Waiving execution\n");
        exit(EXIT_WAIVED);
    }

    // 直接以 EGLDevice 为入口取得 EGLDisplay。这里的 display 是 EGL 连接句柄，不要求插显示器或创建窗口。
    // 在 Linux 上 EGL 可由 Mesa 或厂商库实现。本例只用 EGL 的设备和帧通道接口，不建 GL / ES 上下文。
    g_display = eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT, (void *)devices[egl_device_id], NULL);
    if (g_display == EGL_NO_DISPLAY) {
        printf("Could not get EGL display from device. \n");
        eglStatus = EGL_FALSE;
        exit(EXIT_FAILURE);
    }

    // 同一块 GPU 上 cuInit 成功仍可能无法初始化 EGL。这里再查询 DRM 设备节点，区分跳过和报错。
    eglStatus = eglInitialize(g_display, 0, 0);
    if (!eglStatus) {
        // A GPU built without graphics support is CUDA capable and is offered as an
        // EGL device, but has no DRM device for EGL to reach it through. Any other
        // reason for EGL not to initialize is a real failure.
        if (eglQueryDeviceStringEXT(devices[egl_device_id], EGL_DRM_DEVICE_FILE_EXT) == NULL
            && eglQueryDeviceStringEXT(devices[egl_device_id], EGL_DRM_RENDER_NODE_FILE_EXT) == NULL) {
            printf("This GPU has no graphics support, EGL is unavailable.. Waiving execution\n");
            exit(EXIT_WAIVED);
        }
        printf("EGL failed to initialize. \n");
        eglStatus = EGL_FALSE;
        exit(EXIT_FAILURE);
    }

    // 只创建一条空通道，后面由 main 把 CUDA 消费者和生产者接上。此处没有为 720×480 图像分配显存。
    eglStream = eglCreateStreamKHR(g_display, streamAttrMailboxMode);
    if (eglStream == EGL_NO_STREAM_KHR) {
        printf("Could not create EGL stream.\n");
        eglStatus = EGL_FALSE;
        exit(EXIT_FAILURE);
    }

    printf("Created EGLStream %p\n", eglStream);

    // Set stream attribute
    // 单位都是微秒。第一个 16000 表示消费者的延迟提示，第二个设置 EGL 获取帧的超时属性。
    // CUDA 端 AcquireFrame 还会显式传入自己的 16000。它们都不要求每帧固定等待 16 ms。
    if (!eglStreamAttribKHR(g_display, eglStream, EGL_CONSUMER_LATENCY_USEC_KHR, 16000)) {
        printf("Consumer: eglStreamAttribKHR EGL_CONSUMER_LATENCY_USEC_KHR failed\n");
        return 0;
    }
    if (!eglStreamAttribKHR(g_display, eglStream, EGL_CONSUMER_ACQUIRE_TIMEOUT_USEC_KHR, 16000)) {
        printf("Consumer: eglStreamAttribKHR EGL_CONSUMER_ACQUIRE_TIMEOUT_USEC_KHR "
               "failed\n");
        return 0;
    }
    printf("EGLStream initialized\n");
    return 1;
}

// 销毁这个 EGLStream 句柄。main 只在特定状态下调用这里，各端的连接与图像资源另行管理。
void EGLStreamFini(void) { eglDestroyStreamKHR(g_display, eglStream); }
#endif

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

// 两个进程都加载这份代码。消费者负责给 g_consumer* 赋值，生产者负责给 g_producer* 赋值。
// 即使两端选择同一张 T400，也要各自创建本地 EGLDisplay 和可用的 EGLStreamKHR 句柄。
EGLStreamKHR g_producerEglStream  = EGL_NO_STREAM_KHR;
EGLStreamKHR g_consumerEglStream  = EGL_NO_STREAM_KHR;
EGLDisplay   g_producerEglDisplay = EGL_NO_DISPLAY;
EGLDisplay   g_consumerEglDisplay = EGL_NO_DISPLAY;
int          cudaDevIndexProd     = -1;
int          cudaDevIndexCons     = -1;

#if defined(EXTENSION_LIST)
// 先用清单定义扩展函数指针，再生成下方查找表。每个进程各自解析入口地址。
EXTENSION_LIST(EXTLST_DECL)
typedef void (*extlst_fnptr_t)(void);
static struct
{
    extlst_fnptr_t *fnptr;
    char const     *name;
    bool            is_dgpu; // This function is need only for dgpu case
} extensionList[] = {EXTENSION_LIST(EXTLST_ENTRY)};

// 参数决定是否需要加载仅供跨设备使用的入口。本例宏生成的表项只有前两个字段，is_dgpu 默认是 false。
int eglSetupExtensions(bool isCrossDevice)
{
    unsigned int i;

    for (i = 0; i < (sizeof(extensionList) / sizeof(*extensionList)); i++) {
        // load the dgpu function only if we are running cross device test
        if ((!extensionList[i].is_dgpu) || (extensionList[i].is_dgpu == isCrossDevice)) {
            // 指针可解析不等于当前设备支持所有操作。设备查询、建流、连接等返回值仍然要分别检查。
            *extensionList[i].fnptr = eglGetProcAddress(extensionList[i].name);
            if (*extensionList[i].fnptr == NULL) {
                printf("Couldn't get address of %s()\n", extensionList[i].name);
                return 0;
            }
        }
    }

    return 1;
}

// 同一个初始化函数有两个入口。消费者传入无效 fd 新建一条流，生产者从 socket 取得有效 fd 再导入。
// 成功返回 1，main 根据角色从本进程的全局变量取得句柄，部分不满足设备条件的路径会直接退出。
int EGLStreamInit(bool isCrossDevice, int isConsumer, EGLNativeFileDescriptorKHR fileDesc)
{
    // 上个样例使用 mailbox，此处请求长度为 5 的 FIFO。待取帧按提交顺序排队，队列已满时生产者可能要等。
    // 5 是队列容量。生产者实际轮换 2 块缓冲区，默认跑 10 轮，共 20 帧。这三个数字各自控制不同的事。
    // EGL_SUPPORT_REUSE_NV 设为假，消费者在没有新帧时不能重新取得上一次的旧帧。
    static const EGLint streamAttrFIFOMode[] = {
        EGL_STREAM_FIFO_LENGTH_KHR, 5, EGL_SUPPORT_REUSE_NV, EGL_FALSE, EGL_NONE};
    EGLDisplay   eglDisplay[2] = {0};
    EGLStreamKHR eglStream[2]  = {0};
    EGLBoolean   eglStatus;

#define MAX_EGL_DEVICES 4

    EGLDeviceEXT devices[MAX_EGL_DEVICES];
    EGLint       numDevices = 0;

    // 数组最多容纳 4 个 EGL 设备。EGL 的设备数可能包含无法通过 CUDA 使用的设备。
    eglStatus = eglQueryDevicesEXT(MAX_EGL_DEVICES, devices, &numDevices);
    if (eglStatus != EGL_TRUE) {
        printf("Error querying EGL devices\n");
        goto Done;
    }

    if (numDevices == 0) {
        printf("No EGL devices found\n");
        eglStatus = EGL_FALSE;
        goto Done;
    }

    // If cross device, create discrete GPU stream first and then create the
    // integrated GPU stream to connect to it via fd. The other way round fails
    // in producer connect.
    //
    // TODO: Find out if this EGL behavior is by design.
    // 消费者在两种模式下都选第一个能查出 CUDA 编号的 EGL 设备。跨卡时样例预期它是独显。
    if (isConsumer) {
        int egl_device_id = 0;
        for (egl_device_id = 0; egl_device_id < numDevices; egl_device_id++) {
            EGLAttrib cuda_device;
            // egl_device_id 是 EGL 列表下标，cuda_device 是通过扩展查出的 CUDA 设备编号。两者没有固定相等关系。
            eglStatus = eglQueryDeviceAttribEXT(devices[egl_device_id], EGL_CUDA_DEVICE_NV, &cuda_device);
            if (eglStatus == EGL_TRUE) {
                cudaDevIndexCons = cuda_device; // We select first EGL-CUDA Capable
                                                // device for consumer.
                printf("Found EGL-CUDA Capable device with CUDA Device id = %d out of "
                       "egl_device_id = %d\n",
                       (int)cudaDevIndexCons,
                       egl_device_id);
                break;
            }
        }

        if (egl_device_id >= numDevices) {
            printf("No CUDA Capable EGL Device found.. Waiving execution\n");
            exit(2);
        }

        // 从 EGLDevice 直接取得 EGLDisplay，无需 X11 或 Wayland 窗口。本例两个端点都接 CUDA，也不创建 GL 上下文。
        g_consumerEglDisplay = eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT, (void *)devices[egl_device_id], NULL);
        if (g_consumerEglDisplay == EGL_NO_DISPLAY) {
            printf("Could not get EGL display from device. \n");
            eglStatus = EGL_FALSE;
            goto Done;
        }

        // 若初始化失败，继续区分设备没有图形支持和其他错误。能执行 CUDA 核函数的设备未必能建立 EGL 连接。
        eglStatus = eglInitialize(g_consumerEglDisplay, 0, 0);
        if (!eglStatus) {
            // A GPU built without graphics support is CUDA capable and is offered
            // as an EGL device, but has no DRM device for EGL to reach it through.
            // Any other reason is a real failure.
            if (eglQueryDeviceStringEXT(devices[egl_device_id], EGL_DRM_DEVICE_FILE_EXT) == NULL
                && eglQueryDeviceStringEXT(devices[egl_device_id], EGL_DRM_RENDER_NODE_FILE_EXT) == NULL) {
                printf("This GPU has no graphics support, EGL is unavailable.. Waiving execution\n");
                // 2 reports an unmet hardware requirement, which run_tests.py does
                // not count as a failure.
                exit(2);
            }
            printf("EGL failed to initialize. \n");
            eglStatus = EGL_FALSE;
            goto Done;
        }

        // 在消费者进程新建这条通道。之后先导出 EGLStream fd，再连接 CUDA 消费端，顺序见 main.cpp。
        g_consumerEglStream = eglCreateStreamKHR(g_consumerEglDisplay, streamAttrFIFOMode);
        if (g_consumerEglStream == EGL_NO_STREAM_KHR) {
            printf("Could not create EGL stream.\n");
            eglStatus = EGL_FALSE;
            goto Done;
        }

        // 16000 微秒等于 16 毫秒。第一个属性描述消费者延迟，第二个描述获取帧的超时，均不表示固定帧率。
        eglStatus = eglStreamAttribKHR(g_consumerEglDisplay, g_consumerEglStream, EGL_CONSUMER_LATENCY_USEC_KHR, 16000);
        if (eglStatus != EGL_TRUE) {
            printf("eglStreamAttribKHR EGL_CONSUMER_LATENCY_USEC_KHR failed\n");
            goto Done;
        }

        eglStatus =
            eglStreamAttribKHR(g_consumerEglDisplay, g_consumerEglStream, EGL_CONSUMER_ACQUIRE_TIMEOUT_USEC_KHR, 16000);
        if (eglStatus != EGL_TRUE) {
            printf("eglStreamAttribKHR EGL_CONSUMER_ACQUIRE_TIMEOUT_USEC_KHR failed\n");
            goto Done;
        }
    }

    // 第二个进程从这里开始处理收到的描述符。它只导入已有流，没有另外新建一条独立的传输通道。
    if (!isConsumer) { // Producer

        if (fileDesc == EGL_NO_FILE_DESCRIPTOR_KHR) {
            printf("Cuda Producer received bad file descriptor\n");
            eglStatus = EGL_FALSE;
            goto Done;
        }

        int egl_device_id    = 0;
        int egl_cuda_devices = 0;
        for (egl_device_id = 0; egl_device_id < numDevices; egl_device_id++) {
            EGLAttrib cuda_device = -1;
            eglStatus             = eglQueryDeviceAttribEXT(devices[egl_device_id], EGL_CUDA_DEVICE_NV, &cuda_device);
            if (eglStatus == EGL_TRUE) {
                // 只累计能查出 CUDA 编号的 EGL 设备。默认取第一个，-crossdev 时取第二个。
                // helper.h 只判断过机器上有没有集显。这里依赖设备枚举顺序，没有按设备属性重新排序。
                egl_cuda_devices++;
                if (isCrossDevice && (egl_cuda_devices > 1)) {
                    // We select second EGL-CUDA Capable device for producer.
                    cudaDevIndexProd = (int)cuda_device;
                    printf("Found EGL-CUDA Capable device with CUDA Device id = %d "
                           "egl_device_id = %d \n",
                           (int)cudaDevIndexProd,
                           egl_device_id);
                    break;
                }
                if (!isCrossDevice) {
                    // We select first EGL-CUDA Capable device for producer same as
                    // consumer.
                    cudaDevIndexProd = (int)cuda_device;
                    printf("Found EGL-CUDA Capable device with CUDA Device id = %d "
                           "egl_device_id = %d \n",
                           (int)cudaDevIndexProd,
                           egl_device_id);
                    break;
                }
            }
        }

        if (egl_device_id >= numDevices) {
            printf("No CUDA Capable EGL Device found.. Waiving execution\n");
            exit(2);
        }

        // 先为生产者选中的设备建立本地 EGLDisplay，再在该 display 上导入接收的流。
        g_producerEglDisplay = eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT, (void *)devices[egl_device_id], NULL);
        if (g_producerEglDisplay == EGL_NO_DISPLAY) {
            printf("Could not get EGL display from device. \n");
            eglStatus = EGL_FALSE;
            goto Done;
        }

        eglStatus = eglInitialize(g_producerEglDisplay, 0, 0);
        if (!eglStatus) {
            // A GPU built without graphics support is CUDA capable and is offered
            // as an EGL device, but has no DRM device for EGL to reach it through.
            // Any other reason is a real failure.
            if (eglQueryDeviceStringEXT(devices[egl_device_id], EGL_DRM_DEVICE_FILE_EXT) == NULL
                && eglQueryDeviceStringEXT(devices[egl_device_id], EGL_DRM_RENDER_NODE_FILE_EXT) == NULL) {
                printf("This GPU has no graphics support, EGL is unavailable.. Waiving execution\n");
                // 2 reports an unmet hardware requirement, which run_tests.py does
                // not count as a failure.
                exit(2);
            }
            printf("EGL failed to initialize. \n");
            eglStatus = EGL_FALSE;
            goto Done;
        }

        // 从生产者自己的 fd 恢复出 EGLStreamKHR 句柄。两端的句柄值可以不同，操作的仍是同一条流。
        g_producerEglStream = eglCreateStreamFromFileDescriptorKHR(g_producerEglDisplay, fileDesc);
        // 导入调用结束后关闭本进程的临时 fd。成功时 EGL 持有流的引用，后续可继续用 g_producerEglStream。
        close(fileDesc);

        if (g_producerEglStream == EGL_NO_STREAM_KHR) {
            printf("CUDA Producer Could not create EGL stream.\n");
            eglStatus = EGL_FALSE;
            goto Done;
        }
        else {
            printf("Producer created EGLStream for the GPU.\n");
        }
    }

Done:
    return eglStatus == EGL_TRUE ? 1 : 0;
}

// 销毁本进程实际创建或导入的流句柄。正常路径直接从 main 返回，DoneCons 和 DoneProd 才调用此函数。
void EGLStreamFini(void)
{
    if (g_producerEglStream != EGL_NO_STREAM_KHR) {
        eglDestroyStreamKHR(g_producerEglDisplay, g_producerEglStream);
    }
    if (g_consumerEglStream != g_producerEglStream) {
        if (g_consumerEglStream != EGL_NO_STREAM_KHR) {
            eglDestroyStreamKHR(g_consumerEglDisplay, g_consumerEglStream);
        }
    }
}

// 消费者是 Unix 域 socket 客户端。生产者才负责监听，这和谁最先启动、谁负责创建 EGLStream 分开看。
int UnixSocketConnect(const char *socket_name)
{
    int                sock_fd = -1;
    struct sockaddr_un sock_addr;
    int                wait_loop = 0;

    // 在同一台 Linux 主机上建立面向连接的字节流。SOCK_STREAM、EGLStream 与 CUDA 执行流是三种对象。
    sock_fd = socket(PF_UNIX, SOCK_STREAM, 0);
    if (sock_fd < 0) {
        printf("%s: socket create failed.\n", __func__);
        return -1;
    }

    if (verbose)
        printf("%s: send_fd: sock_fd: %d\n", __func__, sock_fd);

    memset(&sock_addr, 0, sizeof(struct sockaddr_un));
    sock_addr.sun_family = AF_UNIX;
    strncpy(sock_addr.sun_path, socket_name, sizeof(sock_addr.sun_path) - 1);

    // 后台进程可能还没来得及 bind。这里每隔 1 秒再试一次，最多等待约 60 秒，和取图像帧的超时无关。
    while (connect(sock_fd, (const struct sockaddr *)&sock_addr, sizeof(struct sockaddr_un))) {
        if (wait_loop < 60) {
            if (!wait_loop)
                printf("Waiting for EGL stream producer ");
            else
                printf(".");
            fflush(stdout);
            sleep(1);
            wait_loop++;
        }
        else {
            printf("\n%s: Waiting timed out\n", __func__);
            return -1;
        }
    }
    if (wait_loop)
        printf("\n");

    if (verbose)
        printf("%s: Wait is done\n", __func__);

    // 返回已连接的 socket fd。下面的发送函数还需要第二个 fd，后者才代表想传给对端的对象。
    return sock_fd;
}

/* Send <fd_to_send> (a file descriptor) to another process */
/* over a unix domain socket named <socket_name>.           */
/* <socket_name> can be any nonexistant filename.           */
// 用一次真实跟踪作例子，send_fd=45 是通信 socket，fd_to_send=47 是消费者刚导出的 EGLStream。
// 下列数字只代表那次运行。换个进程或换个打开文件的顺序，描述符编号都可能变化。
int EGLStreamSendfd(int send_fd, int fd_to_send)
{
    struct msghdr   msg;
    struct iovec    iov[1];
    // CMSG_SPACE 预留控制头、一个 int 和对齐的空间。msg_iov 放普通载荷，msg_control 放控制消息。
    char            ctrl_buf[CMSG_SPACE(sizeof(int))];
    struct cmsghdr *cmsg = NULL;
    void           *data;
    int             res;
    memset(&msg, 0, sizeof(msg));

    // Unix 流式 socket 发送辅助数据时一并携带至少 1 个普通字节。这个 x 仅作占位，和图像内容无关。
    iov[0].iov_len  = 1;           // must send at least 1 byte
    iov[0].iov_base = (void *)"x"; // any byte value (value ignored)
    msg.msg_iov     = iov;
    msg.msg_iovlen  = 1;

    memset(ctrl_buf, 0, sizeof(ctrl_buf));
    msg.msg_control    = ctrl_buf;
    msg.msg_controllen = sizeof(ctrl_buf);

    // CMSG_FIRSTHDR 找到控制头。SOL_SOCKET 和 SCM_RIGHTS 告诉内核接下来这组整数是需要传递的 fd。
    cmsg             = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type  = SCM_RIGHTS;
    // CMSG_LEN 给出头部及有效数据的长度。CMSG_DATA 指向放置 fd 的区域，本例只传 1 个。
    cmsg->cmsg_len   = CMSG_LEN(sizeof(int));
    data             = CMSG_DATA(cmsg);
    // 将 47 填到控制消息中。若只用普通 write 发送整数 47，接收进程不会自动建立对应的文件引用。
    *(int *)data     = fd_to_send;

    msg.msg_controllen = cmsg->cmsg_len;

    // 成功时本例 sendmsg 返回 1，计数只包含普通载荷 x。内核另把打开文件的引用传给接收方。
    // 传递一次后所有帧都走 EGLStream。单凭这 1 字节不能推断跨 GPU 时驱动内部是否发生图像复制。
    res = sendmsg(send_fd, &msg, 0);
    if (res <= 0) {
        printf("%s: sendmsg failed", __func__);
        return -1;
    }

    return 0;
}

/* Listen on a unix domain socket named <socket_name>.     */
/* Connect to it and return connect_fd                     */
// 生产者在传入的路径监听。listen_fd 负责等待连接，accept 返回的 connect_fd 负责与已接入的一端通信。
int UnixSocketCreate(const char *socket_name)
{
    int                listen_fd;
    struct sockaddr_un sock_addr;
    int                connect_fd;
    struct sockaddr_un connect_addr;
    socklen_t          connect_addr_len = 0;

    listen_fd = socket(PF_UNIX, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        printf("%s: socket create failed", __func__);
        return -1;
    }

    if (verbose)
        printf("%s: listen_fd: %d\n", __func__, listen_fd);

    // 清理本次监听地址可能遗留的同名路径。正常启动时 main 会为每一对进程生成不同的路径。
    unlink(socket_name);

    memset(&sock_addr, 0, sizeof(struct sockaddr_un));
    sock_addr.sun_family = AF_UNIX;
    strncpy(sock_addr.sun_path, socket_name, sizeof(sock_addr.sun_path) - 1);

    if (bind(listen_fd, (const struct sockaddr *)&sock_addr, sizeof(struct sockaddr_un))) {
        printf("i%s: bind error", __func__);
        return -1;
    }

    // 这里的 1 是等待接受的连接队列参数，与 EGLStream 的 FIFO 长度 5 没有关系。
    if (listen(listen_fd, 1)) {
        printf("%s: listen error", __func__);
        return -1;
    }

    // 跟踪中监听用 20，accept 成功后连接用 21。消费者的通信 socket 是 45，因此发送和接收分别走 45 和 21。
    connect_fd = accept(listen_fd, (struct sockaddr *)&connect_addr, &connect_addr_len);

    if (verbose)
        printf("%s: connect_fd: %d\n", __func__, connect_fd);

    // 这次只接一个消费者，关闭监听 fd 并移除路径不会拆掉已经建立的连接。此时编号 20 可被再次分配。
    close(listen_fd);
    unlink(socket_name);
    if (connect_fd < 0) {
        printf("%s: accept failed\n", __func__);
        return -1;
    }

    return connect_fd;
}

/* receive a file descriptor from another process.         */
/* Returns the file descriptor.  Note: the integer value   */
/* of the file descriptor may be different from the        */
/* integer value in the other process, but the file        */
/* descriptors in each process will refer to the same file */
/* object in the kernel.                                   */
// 生产者接收的是一条流的引用。若传的是 DMA-BUF，也能用 SCM_RIGHTS，但后续导入接口要按对象类型选择。
int EGLStreamReceivefd(int connect_fd)
{
    struct msghdr   msg;
    struct iovec    iov[1];
    char            msg_buf[1];
    char            ctrl_buf[CMSG_SPACE(sizeof(int))];
    struct cmsghdr *cmsg;
    void           *data;
    int             recvfd;

    memset(&msg, 0, sizeof(msg));

    // 普通数据缓冲只装占位字节 x，下面的控制缓冲区才用来接收辅助数据。
    iov[0].iov_base = msg_buf;
    iov[0].iov_len  = sizeof(msg_buf);
    msg.msg_iov     = iov;
    msg.msg_iovlen  = 1;

    msg.msg_control    = ctrl_buf;
    msg.msg_controllen = sizeof(ctrl_buf);

    // recvmsg 从连接 21 收到数据。返回值 1 是普通载荷长度，真正要使用的 fd 从控制头后面取。
    if (recvmsg(connect_fd, &msg, 0) <= 0) {
        printf("%s: recvmsg failed", __func__);
        return -1;
    }

    // 先检查是否存在控制头，再核对层级和类型。确认是 SCM_RIGHTS 后才能按文件描述符解释数据。
    cmsg = CMSG_FIRSTHDR(&msg);
    if (!cmsg) {
        printf("%s: NULL message header\n", __func__);
        return -1;
    }
    if (cmsg->cmsg_level != SOL_SOCKET) {
        printf("%s: Message level is not SOL_SOCKET\n", __func__);
        return -1;
    }
    if (cmsg->cmsg_type != SCM_RIGHTS) {
        printf("%s: Message type is not SCM_RIGHTS\n", __func__);
        return -1;
    }

    // 接收进程在本地描述符表里得到新条目。跟踪中恰好又用了 20，现在它指向发送者 47 引用的对象。
    // main 将该值交给上方 EGLStreamInit，经 eglCreateStreamFromFileDescriptorKHR 导入后关闭它。
    data   = CMSG_DATA(cmsg);
    recvfd = *(int *)data;

    return recvfd;
}

#endif

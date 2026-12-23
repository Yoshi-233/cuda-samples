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

#include "cudaEGL.h"
#include "cuda_consumer.h"
#include "cuda_producer.h"
#include "eglstrm_common.h"
#include "helper.h"
#if defined(EXTENSION_LIST)
EXTENSION_LIST(EXTLST_EXTERN)
#endif

bool        signal_stop = 0;
extern bool verbose;

static void sig_handler(int sig)
{
    signal_stop = 1;
    printf("Signal: %d\n", sig);
}

// 这两个 Done 函数在本文件的错误分支中调用。这里用普通 recv 读取对方发来的 int 状态码。
// 正常运行时两端直接走到 main 末尾，因此成功日志里不一定出现下面的 PASSED。
void DoneCons(int consumerStatus, int send_fd)
{
    EGLStreamFini();
    // get the final status from producer, combine and print
    int producerStatus = -1;
    if (-1 == recv(send_fd, (void *)&producerStatus, sizeof(int), 0)) {
        printf("%s: Cuda Consumer could not receive status from producer.\n", __func__);
    }
    close(send_fd);

    if (producerStatus == 0 && consumerStatus == 0) {
        printf("&&&& EGLStream_CUDA_CrossGPU PASSED\n");
        exit(EXIT_SUCCESS);
    }
    else {
        printf("&&&& EGLStream_CUDA_CrossGPU FAILED\n");
        exit(EXIT_FAILURE);
    }
}

// 这里的 socket 仍是建连时那一条。这次发送的是数值状态码，传文件描述符时才要用 SCM_RIGHTS。
void DoneProd(int producerStatus, int connect_fd)
{
    EGLStreamFini();
    if (-1 == send(connect_fd, (void *)&producerStatus, sizeof(int), 0)) {
        printf("%s: Cuda Producer could not send status to consumer.\n", __func__);
    }
    close(connect_fd);
    if (producerStatus == 0) {
        exit(EXIT_SUCCESS);
    }
    else {
        exit(EXIT_FAILURE);
    }
}

// 默认 ARGB 图像为 8192×8192 像素，单个像素 4 字节，因此一帧 268435456 字节，恰好 256 MiB。
int WIDTH = 8192, HEIGHT = 8192;
// 阅读顺序可对照同目录 EGLStream_CUDA_CrossGPU.html。先看消费者怎样把通道交给生产者，
// 再看生产者如何反向送回图像。两个进程默认使用同一块 GPU，只有 -crossdev 才尝试分卡。
int main(int argc, char **argv)
{
    // args.isProducer 初值为 false。另一个进程也从这个 main 开始，由 -proctype prod 切到生产者分支。
    TestArgs                   args           = {0, false, NULL};
    CUresult                   curesult       = CUDA_SUCCESS;
    unsigned int               j              = 0;
    cudaError_t                err            = cudaSuccess;
    // fileDescriptor 用于导出或导入一条 EGLStream。send_fd 和后面的 connect_fd 是应用通信的 socket。
    // 三者在程序里都用整数表示。判断一个 fd 能用来做什么，先看创建它的接口。
    EGLNativeFileDescriptorKHR fileDescriptor = EGL_NO_FILE_DESCRIPTOR_KHR;
    struct timespec            start, end;
    CUeglFrame                 cudaEgl1, cudaEgl2;
    int                        consumerStatus = 0;
    int                        send_fd        = -1;
    char                       socketPath[sizeof(sockaddr_un::sun_path)];

    // 参数、默认轮数与选卡条件在 helper.h。设备条件不满足时可能直接跳过，不能只按退出码判断是否传了帧。
    if (parseCmdLine(argc, argv, &args) < 0) {
        printUsage();
        return EXIT_FAILURE;
    }

    if (!args.isProducer) {
        // Use the consumer PID to keep concurrent process pairs separate.
        // 在路径末尾加消费者 PID，同时运行多对进程也能各自找到对应的 socket。这串路径会传给后台生产者。
        int written = snprintf(socketPath, sizeof(socketPath), "%s_%ld", SOCK_PATH, (long)getpid());
        if (written < 0 || (size_t)written >= sizeof(socketPath)) {
            printf("Socket path is too long\n");
            return EXIT_FAILURE;
        }
        args.socketPath = socketPath;
    }

    printf("Width : %u, height: %u and iterations: %u\n", WIDTH, HEIGHT, NUMTRIALS);

    // 消费者先创建 EGLStream，负责把流的引用送出去。名字里的“消费”说的是后面图像的传递方向。
    if (!args.isProducer) // Consumer code
    {
        test_cuda_consumer_s cudaConsumer;
        memset(&cudaConsumer, 0, sizeof(test_cuda_consumer_s));
        cudaConsumer.profileAPI = profileAPIs;

        // Hook up Ctrl-C handler
        signal(SIGINT, sig_handler);

        // isConsumer 为真，最后一个参数表示没有待导入的 fd。跟进 eglstrm_common.cpp 看新建流的分支。
        if (!EGLStreamInit(isCrossDevice, !args.isProducer, EGL_NO_FILE_DESCRIPTOR_KHR)) {
            printf("EGLStream Init failed.\n");
            curesult       = CUDA_ERROR_UNKNOWN;
            consumerStatus = -1;
            DoneCons(consumerStatus, send_fd);
        }

        // EGL 设备与 CUDA 设备已建立对应关系。这里用查到的 CUDA 编号创建本进程的上下文。
        cudaConsumer.cudaDevId = cudaDevIndexCons;
        curesult               = cudaDeviceCreateConsumer(&cudaConsumer);
        if (curesult != CUDA_SUCCESS) {
            consumerStatus = -1;
            DoneCons(consumerStatus, send_fd);
        }

        cuCtxPushCurrent(cudaConsumer.context);

        // helper.h 用 system 启动另一个可执行实例。生产者负责监听，当前进程稍后主动连接它。
        launchProducer(&args);

        // 这个参数是字节总数。原例不再像上一例那样把整帧回读到 CPU 后写文件。
        args.charCnt = WIDTH * HEIGHT * 4;

        curesult = cuda_consumer_init(&cudaConsumer, &args);
        if (curesult != CUDA_SUCCESS) {
            printf("Cuda Consumer: Init failed, status: %d\n", curesult);
            consumerStatus = -1;
            DoneCons(consumerStatus, send_fd);
        }

        // Pop 解除当前线程的绑定，保留上下文。下方 socket 连接是 CPU 侧的操作。
        cuCtxPopCurrent(&cudaConsumer.context);

        // 主动连接带 PID 的路径。生产者尚未监听时会重试。成功返回的是通信 socket，例如实测的 45。
        send_fd = UnixSocketConnect(args.socketPath);
        if (-1 == send_fd) {
            printf("%s: Cuda Consumer cannot create socket %s\n", __func__, args.socketPath);
            consumerStatus = -1;
            DoneCons(consumerStatus, send_fd);
        }

        cuCtxPushCurrent(cudaConsumer.context);
        cudaConsumer.eglStream  = g_consumerEglStream;
        cudaConsumer.eglDisplay = g_consumerEglDisplay;

        // Send the EGL stream FD to producer
        // 在 ConsumerConnect 之前导出，流此时须处于 CREATED 状态，同一条流最多导出一次。
        // 本次跟踪导出值为 47。它代表能传多帧的 EGLStream，和 ISP 导出单份缓冲区的 dma-buf fd 用途不同。
        fileDescriptor = eglGetStreamFileDescriptorKHR(cudaConsumer.eglDisplay, cudaConsumer.eglStream);
        if (EGL_NO_FILE_DESCRIPTOR_KHR == fileDescriptor) {
            printf("%s: Cuda Consumer could not get EGL file descriptor.\n", __func__);
            eglDestroyStreamKHR(cudaConsumer.eglDisplay, cudaConsumer.eglStream);
            consumerStatus = -1;
            DoneCons(consumerStatus, send_fd);
        }

        if (verbose)
            printf("%s: Cuda Consumer EGL stream FD obtained : %d.\n", __func__, fileDescriptor);

        int res = -1;
        // 让内核经由 socket 45 传递 47 所引用的对象。此处在循环外，只传一次引用，随后交接全部 20 帧。
        res     = EGLStreamSendfd(send_fd, fileDescriptor);
        if (-1 == res) {
            printf("%s: Cuda Consumer could not send EGL file descriptor.\n", __func__);
            consumerStatus = -1;
            close(fileDescriptor);
        }

        // 两端可独立执行。发送后本进程连接 CUDA 消费者，另一进程导入后还会等这里接入成功。
        if (CUDA_SUCCESS != (curesult = cuEGLStreamConsumerConnect(&(cudaConsumer.cudaConn), cudaConsumer.eglStream))) {
            printf("FAILED Connect CUDA consumer with error %d\n", curesult);
            consumerStatus = -1;
            DoneCons(consumerStatus, send_fd);
        }

        j = 0;
        // j 表示轮号，从 0 开始。一轮连续收两帧，配对生产者提交的 A 和 B，两次都传同一个 j。
        for (j = 0; j < NUMTRIALS; j++) {
            // 第一次取帧。跟进 cuda_consumer.cpp，获取资源后在 GPU 上检查 7+j，再写入 4+j。
            curesult = cudaConsumerAcquireFrame(&cudaConsumer, j);
            if (curesult != CUDA_SUCCESS) {
                printf("Cuda Consumer Test failed for frame = %d\n", j + 1);
                consumerStatus = -1;
                DoneCons(consumerStatus, send_fd);
            }
            // 将 Release 排在同一条消费者 CUDA 流的写入之后。结束这次访问，下一次 Acquire 才复用资源变量。
            curesult = cudaConsumerReleaseFrame(&cudaConsumer, j);
            if (curesult != CUDA_SUCCESS) {
                printf("Cuda Consumer Test failed for frame = %d\n", j + 1);
                consumerStatus = -1;
                DoneCons(consumerStatus, send_fd);
            }

            // 第二帧也用当前轮号。例如 j=0 时两帧都读到 7、写成 4。到 j=1 才会改成读 8、写 5。
            curesult = cudaConsumerAcquireFrame(&cudaConsumer, j);
            if (curesult != CUDA_SUCCESS) {
                printf("Cuda Consumer Test failed for frame = %d\n", j + 1);
                consumerStatus = -1;
                DoneCons(consumerStatus, send_fd);
            }
            curesult = cudaConsumerReleaseFrame(&cudaConsumer, j);
            if (curesult != CUDA_SUCCESS) {
                printf("Cuda Consumer Test failed for frame = %d\n", j + 1);
                consumerStatus = -1;
                DoneCons(consumerStatus, send_fd);
            }
        }
        // 此处 CPU 等本进程当前 CUDA 上下文先前提交的工作完成。另一个进程的进度由帧交接协议协调。
        cuCtxSynchronize();
        // 关闭消费者当初导出的 fd。生产者在导入后已关掉自己的那份。两端的 EGLStream 句柄各自管理。
        close(fileDescriptor);
        // 回读的是消费者自己的设备错误计数，详见 kernel.cu。生产者也会独立查一次。
        err = cudaGetValueMismatch();
        if (err != cudaSuccess) {
            printf("Consumer: App failed with value mismatch\n");
            curesult       = CUDA_ERROR_UNKNOWN;
            consumerStatus = -1;
            DoneCons(consumerStatus, send_fd);
        }

        EGLint streamState = 0;
        if (!eglQueryStreamKHR(cudaConsumer.eglDisplay, cudaConsumer.eglStream, EGL_STREAM_STATE_KHR, &streamState)) {
            printf("Main, eglQueryStreamKHR EGL_STREAM_STATE_KHR failed\n");
            curesult       = CUDA_ERROR_UNKNOWN;
            consumerStatus = -1;
            DoneCons(consumerStatus, send_fd);
        }

        // 检查双方共用通道的状态。若对方已断开，原例跳过此处的消费者清理函数。
        if (streamState != EGL_STREAM_STATE_DISCONNECTED_KHR) {
            if (CUDA_SUCCESS != (curesult = cuda_consumer_Deinit(&cudaConsumer))) {
                printf("Consumer Disconnect FAILED.\n");
                consumerStatus = -1;
                DoneCons(consumerStatus, send_fd);
            }
        }
    }
    else // Producer
    {
        // 从 helper.h 的 launchProducer 跳回这里。该进程重新解析命令行，全局变量也有独立的一份。
        test_cuda_producer_s cudaProducer;
        memset(&cudaProducer, 0, sizeof(test_cuda_producer_s));
        cudaProducer.profileAPI = profileAPIs;
        int producerStatus      = 0;

        setenv("CUDA_EGL_PRODUCER_RETURN_WAIT_TIMEOUT", "1600", 0);

        int connect_fd = -1;
        // Hook up Ctrl-C handler
        signal(SIGINT, sig_handler);

        // Create connection to Consumer
        // 此处 bind、listen、accept。返回的 connect_fd 用来接收控制消息，和最初监听的 fd 分开。
        connect_fd = UnixSocketCreate(args.socketPath);
        if (-1 == connect_fd) {
            printf("%s: Cuda Producer could not create socket: %s.\n", __func__, args.socketPath);
            producerStatus = -1;
            DoneProd(producerStatus, connect_fd);
        }

        // Get the file descriptor of the stream from the consumer process
        // and re-create the EGL stream from it
        // 生产者拿到一个本进程可用的 fd。示例跟踪中为 20，即使发送者用 47，两边仍引用同一个对象。
        fileDescriptor = EGLStreamReceivefd(connect_fd);
        if (-1 == fileDescriptor) {
            printf("%s: Cuda Producer could not receive EGL file descriptor \n", __func__);
            producerStatus = -1;
            DoneProd(producerStatus, connect_fd);
        }

        // isConsumer 传 0，走导入分支。用刚收到的 fd 在本进程取得同一条 EGLStream 的句柄。
        if (!EGLStreamInit(isCrossDevice, 0, fileDescriptor)) {
            printf("EGLStream Init failed.\n");
            producerStatus = -1;
            curesult       = CUDA_ERROR_UNKNOWN;
            DoneProd(producerStatus, connect_fd);
        }

        // 生产者有自己的 EGLDisplay、EGLStreamKHR 和 CUDA 上下文。另一进程的指针不能直接拿来解引用。
        cudaProducer.eglDisplay = g_producerEglDisplay;
        cudaProducer.eglStream  = g_producerEglStream;
        cudaProducer.cudaDevId  = cudaDevIndexProd;

        curesult = cudaDeviceCreateProducer(&cudaProducer);
        if (curesult != CUDA_SUCCESS) {
            producerStatus = -1;
            DoneProd(producerStatus, connect_fd);
        }

        // 两个进程各自按本地宽高算字节数，必须约定一致。自定义尺寸时需留意 helper.h 的参数转发。
        args.charCnt = WIDTH * HEIGHT * 4;
        cuCtxPushCurrent(cudaProducer.context);
        curesult = cudaProducerInit(&cudaProducer, &args);
        if (curesult != CUDA_SUCCESS) {
            printf("Cuda Producer: Init failed, status: %d\n", curesult);
            producerStatus = -1;
            DoneProd(producerStatus, connect_fd);
        }

        // 导入成功只表明拿到了流的引用。生产者还要等消费者连接，状态进入 CONNECTING 才继续。
        // wait for consumer to connect first
        int    err         = 0;
        int    wait_loop   = 0;
        EGLint streamState = 0;
        // 每次查询成功但状态还没就绪时休眠 1 秒，最多这样等待 10 次。这里等的是端点接入，尚未传图。
        do {
            err =
                eglQueryStreamKHR(cudaProducer.eglDisplay, cudaProducer.eglStream, EGL_STREAM_STATE_KHR, &streamState);
            if ((0 != err) && (EGL_STREAM_STATE_CONNECTING_KHR != streamState)) {
                sleep(1);
                wait_loop++;
            }
        } while ((wait_loop < 10) && (0 != err) && (streamState != EGL_STREAM_STATE_CONNECTING_KHR));

        if ((0 == err) || (wait_loop >= 10)) {
            printf("%s: Cuda Producer eglQueryStreamKHR EGL_STREAM_STATE_KHR failed.\n", __func__);
            producerStatus = -1;
            DoneProd(producerStatus, connect_fd);
        }

        // 连接成功后写出生产者自己的 cudaConn。连接宽高的单位都是像素，后面的 pitch 才按字节计。
        if (CUDA_SUCCESS
            != (curesult =
                    cuEGLStreamProducerConnect(&(cudaProducer.cudaConn), cudaProducer.eglStream, WIDTH, HEIGHT))) {
            printf("Connect CUDA producer FAILED with error %d\n", curesult);
            producerStatus = -1;
            DoneProd(producerStatus, connect_fd);
        }

        printf("main - Cuda Producer and Consumer Initialized.\n");

        // cudaEgl1 和 cudaEgl2 分别描述已分配的 A、B 两块显存，共 512 MiB 图像数据。此处只填写描述符。
        cudaProducerPrepareFrame(&cudaEgl1, cudaProducer.cudaPtr, args.charCnt);
        cudaProducerPrepareFrame(&cudaEgl2, cudaProducer.cudaPtr1, args.charCnt);

        j = 0;
        // 每轮在本进程按 Present A、Present B、Return 两次的顺序调用。另一个进程的取帧和释放可穿插其中。
        for (j = 0; j < NUMTRIALS; j++) {
            // 第一轮写入前的值是 1。生产者先检查它，再把每个字节写成 7，最后提交 A。
            curesult = cudaProducerPresentFrame(&cudaProducer, cudaEgl1, j);
            if (curesult != CUDA_SUCCESS) {
                printf("Cuda Producer Test failed for frame = %d with cuda error:%d\n", j + 1, curesult);
                producerStatus = -1;
                DoneProd(producerStatus, connect_fd);
            }

            // B 有自己的存储，可以在 A 还没收回时提交。两次调用使用同一轮号，因此写入相同的测试值。
            curesult = cudaProducerPresentFrame(&cudaProducer, cudaEgl2, j);
            if (curesult != CUDA_SUCCESS) {
                printf("Cuda Producer Test failed for frame = %d with cuda error:%d\n", j + 1, curesult);
                producerStatus = -1;
                DoneProd(producerStatus, connect_fd);
            }

            // ReturnFrame 通过输出参数告诉生产者实际收回了哪一帧。这里预期按 A、B 的顺序取回，详见封装函数。
            curesult = cudaProducerReturnFrame(&cudaProducer, cudaEgl1, j);
            if (curesult != CUDA_SUCCESS) {
                printf("Cuda Producer Test failed for frame = %d with cuda error:%d\n", j + 1, curesult);
                producerStatus = -1;
                DoneProd(producerStatus, connect_fd);
            }

            // 同卡模式下两帧都应看到消费者写的 4+j。重置后都为 2+j，下一轮再从这个值开始。
            curesult = cudaProducerReturnFrame(&cudaProducer, cudaEgl2, j);
            if (curesult != CUDA_SUCCESS) {
                printf("Cuda Producer Test failed for frame = %d with cuda error:%d\n", j + 1, curesult);
                producerStatus = -1;
                DoneProd(producerStatus, connect_fd);
            }
        }

        // 两块显存都已收回，等生产者上下文中的检查和重置结束，再把本端错误计数拷到 CPU。
        cuCtxSynchronize();
        err = cudaGetValueMismatch();
        if (err != cudaSuccess) {
            printf("Prod: App failed with value mismatch\n");
            curesult       = CUDA_ERROR_UNKNOWN;
            producerStatus = -1;
            DoneProd(producerStatus, connect_fd);
        }

        printf("Tear Down Start.....\n");
        if (!eglQueryStreamKHR(cudaProducer.eglDisplay, cudaProducer.eglStream, EGL_STREAM_STATE_KHR, &streamState)) {
            printf("Main, eglQueryStreamKHR EGL_STREAM_STATE_KHR failed\n");
            curesult       = CUDA_ERROR_UNKNOWN;
            producerStatus = -1;
            DoneProd(producerStatus, connect_fd);
        }

        // 实际工程需让已提交的存储在断开生产者前保持有效。对照 cuda_producer.cpp 的清理顺序阅读。
        if (streamState != EGL_STREAM_STATE_DISCONNECTED_KHR) {
            if (CUDA_SUCCESS != (curesult = cudaProducerDeinit(&cudaProducer))) {
                printf("Producer Disconnect FAILED with %d\n", curesult);
                producerStatus = -1;
                DoneProd(producerStatus, connect_fd);
            }
        }
        unsetenv("CUDA_EGL_PRODUCER_RETURN_WAIT_TIMEOUT");
    }

    // 这是正常路径的返回位置。生产者在后台运行，排查时还要核对它的结果，前台退出码只代表消费者。
    return 0;
}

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
// DESCRIPTION:   Simple EGL stream sample app
//
//

// #define EGL_EGLEXT_PROTOTYPES

#include "cudaEGL.h"
#include "cuda_consumer.h"
#include "cuda_producer.h"
#include "eglstrm_common.h"

/* ------  globals ---------*/

#if defined(EXTENSION_LIST)
EXTENSION_LIST(EXTLST_EXTERN)
#endif

// 两种像素格式 × 两种存储方式，共 4 轮。每轮再用两个文件各传一帧，完整运行应看到 8 次帧校验。
#define NUM_TRAILS 4

bool signal_stop = 0;

static void sig_handler(int sig)
{
    signal_stop = 1;
    printf("Signal: %d\n", sig);
}

// 建议先跟 i=0、j=0 走一遍，再对照同目录 EGLStream_CUDA_Interop.html 切到数组或 ARGB。
// 一个 CPU 线程按顺序调用两端，两个 CUDA 上下文位于同一块 GPU。这里没有跨进程传文件描述符。
int main(int argc, char **argv)
{
    TestArgs     args;
    CUresult     curesult = CUDA_SUCCESS;
    unsigned int i, j;
    EGLint       streamState = 0;

    test_cuda_consumer_s cudaConsumer;
    test_cuda_producer_s cudaProducer;

    memset(&cudaProducer, 0, sizeof(test_cuda_producer_s));
    memset(&cudaConsumer, 0, sizeof(test_cuda_consumer_s));

    // Hook up Ctrl-C handler
    signal(SIGINT, sig_handler);
    // 加载 EGL 扩展函数指针。要看函数名如何映射到驱动入口，跳到 eglstrm_common.cpp。
    if (!eglSetupExtensions()) {
        printf("SetupExtentions failed \n");
        curesult = CUDA_ERROR_UNKNOWN;
        goto done;
    }

    // 初始化 CUDA Driver API。下面 count 只用来报告数量，实际选卡还要查 EGL 设备与 CUDA 的对应关系。
    checkCudaErrors(cuInit(0));

    int count;

    checkCudaErrors(cuDeviceGetCount(&count));
    printf("Found %d cuda devices\n", count);

    CUdevice devId;

    // 成功时写回 devId，同时在 eglstrm_common.cpp 中建立全局 g_display 和 eglStream。
    if (!EGLStreamInit(&devId)) {
        printf("EGLStream Init failed.\n");
        curesult = CUDA_ERROR_UNKNOWN;
        goto done;
    }
    // 两次传入同一 devId。生产者预分配各个平面的存储，消费者稍后通过 EGLStream 获取访问权。
    curesult = cudaDeviceCreateProducer(&cudaProducer, devId);
    if (curesult != CUDA_SUCCESS) {
        goto done;
    }
    curesult = cudaDeviceCreateConsumer(&cudaConsumer, devId);
    if (curesult != CUDA_SUCCESS) {
        goto done;
    }
    // 先接消费者。Push 将这个上下文放到当前 CPU 线程栈顶，使后面的 Driver API 在该上下文中工作。
    // 成功后写出的 cudaConn 只属于消费端。它和两端共用的 eglStream 是不同的句柄。
    checkCudaErrors(cuCtxPushCurrent(cudaConsumer.context));
    if (CUDA_SUCCESS != (curesult = cuEGLStreamConsumerConnect(&(cudaConsumer.cudaConn), eglStream))) {
        printf("FAILED Connect CUDA consumer  with error %d\n", curesult);
        goto done;
    }
    else {
        printf("Connected CUDA consumer, CudaConsumer %p\n", cudaConsumer.cudaConn);
    }
    // Pop 恢复先前的当前上下文，并把弹出的句柄写回变量。上下文及其中的资源仍然有效。
    checkCudaErrors(cuCtxPopCurrent(&cudaConsumer.context));

    // 再切到生产端，接到同一条 EGLStream。这里约定的图像宽高为 720×480 像素。
    // 对照 CUstream 理解，CUDA 执行流安排 GPU 工作顺序，EGLStream 在两端之间交接图像帧。
    checkCudaErrors(cuCtxPushCurrent(cudaProducer.context));
    if (CUDA_SUCCESS == (curesult = cuEGLStreamProducerConnect(&(cudaProducer.cudaConn), eglStream, WIDTH, HEIGHT))) {
        printf("Connect CUDA producer Done, CudaProducer %p\n", cudaProducer.cudaConn);
    }
    else {
        printf("Connect CUDA producer FAILED with error %d\n", curesult);
        goto done;
    }
    checkCudaErrors(cuCtxPopCurrent(&cudaProducer.context));

    // Initialize producer
    // i=0 为 YUV 指针，i=1 为 ARGB 指针，i=2 为 YUV 数组，i=3 为 ARGB 数组。
    // 这里的 i 选择测试组合，和 cudaProducerTest 内部遍历平面的局部 i 无关。
    for (i = 0; i < NUM_TRAILS; i++) {
        if (streamState != EGL_STREAM_STATE_CONNECTING_KHR) {
            if (!eglQueryStreamKHR(g_display, eglStream, EGL_STREAM_STATE_KHR, &streamState)) {
                printf("main: eglQueryStreamKHR EGL_STREAM_STATE_KHR failed\n");
                curesult = CUDA_ERROR_UNKNOWN;
                goto done;
            }
        }
        args.inputWidth  = WIDTH;
        args.inputHeight = HEIGHT;
        // 奇数轮的 cuda_f_*.yuv 虽然也叫 .yuv，程序按每像素 4 字节的 ARGB 原始数据读取。
        if (i % 2 != 0) {
            args.isARGB  = 1;
            args.infile1 = sdkFindFilePath("cuda_f_1.yuv", argv[0]);
            args.infile2 = sdkFindFilePath("cuda_f_2.yuv", argv[0]);
        }
        else {
            args.isARGB  = 0;
            args.infile1 = sdkFindFilePath("cuda_yuv_f_1.yuv", argv[0]);
            args.infile2 = sdkFindFilePath("cuda_yuv_f_2.yuv", argv[0]);
        }
        // 前两轮走 pPitch，后两轮的日志写 BlockLinear，CUDA 端通过 pArray 访问，不能直接做指针加法。
        if ((i % 4) < 2) {
            args.pitchLinearOutput = 1;
        }
        else {
            args.pitchLinearOutput = 0;
        }

        // 将这一轮的输入和布局交给两端。这里复用已建的上下文、图像存储和连接。
        checkCudaErrors(cuCtxPushCurrent(cudaProducer.context));
        cudaProducerInit(&cudaProducer, g_display, eglStream, &args);
        checkCudaErrors(cuCtxPopCurrent(&cudaProducer.context));

        checkCudaErrors(cuCtxPushCurrent(cudaConsumer.context));
        cuda_consumer_init(&cudaConsumer, &args);
        checkCudaErrors(cuCtxPopCurrent(&cudaConsumer.context));

        printf("main - Cuda Producer and Consumer Initialized.\n");

        // j 选择第一个或第二个文件。读到下一次 cudaProducerTest 时，上一帧的消费者调用已经返回。
        for (j = 0; j < 2; j++) {
            printf("Running for %s frame and %s input\n",
                   args.isARGB ? "ARGB" : "YUV",
                   args.pitchLinearOutput ? "Pitchlinear" : "BlockLinear");
            if (j == 0) {
                checkCudaErrors(cuCtxPushCurrent(cudaProducer.context));
                // 第一轮在 cuda_producer.cpp 读 cuda_yuv_f_1.yuv，把 Y 和两个色度平面分别上传，再 Present。
                curesult = cudaProducerTest(&cudaProducer, cudaProducer.fileName1);
                if (curesult != CUDA_SUCCESS) {
                    printf("Cuda Producer Test failed for frame = %d\n", j + 1);
                    goto done;
                }
                checkCudaErrors(cuCtxPopCurrent(&cudaProducer.context));
                checkCudaErrors(cuCtxPushCurrent(cudaConsumer.context));
                // 跟进 cuda_consumer.cpp，按 Acquire、取描述符、逐平面回读、文件比对、Release 的顺序阅读。
                curesult = cudaConsumerTest(&cudaConsumer, cudaConsumer.outFile1);
                if (curesult != CUDA_SUCCESS) {
                    printf("Cuda Consumer Test failed for frame = %d\n", j + 1);
                    goto done;
                }
                checkCudaErrors(cuCtxPopCurrent(&cudaConsumer.context));
            }
            else {
                checkCudaErrors(cuCtxPushCurrent(cudaProducer.context));
                // 第二个文件沿用相同布局。此时生产者还要通过 ReturnFrame 收回前一次提交的帧。
                curesult = cudaProducerTest(&cudaProducer, cudaProducer.fileName2);
                if (curesult != CUDA_SUCCESS) {
                    printf("Cuda Producer Test failed for frame = %d\n", j + 1);
                    goto done;
                }

                checkCudaErrors(cuCtxPopCurrent(&cudaProducer.context));
                checkCudaErrors(cuCtxPushCurrent(cudaConsumer.context));
                curesult = cudaConsumerTest(&cudaConsumer, cudaConsumer.outFile2);
                if (curesult != CUDA_SUCCESS) {
                    printf("Cuda Consumer Test failed for frame = %d\n", j + 1);
                    goto done;
                }
                checkCudaErrors(cuCtxPopCurrent(&cudaConsumer.context));
            }
        }
    }

    // 正常路径提交了 8 帧。ReturnFrame 在下次提交之前调用，最后一帧没有第 9 次调用来收回它。
    // 继续看 cudaProducerDeinit，特别留意已提交缓冲区的有效期和断开连接的先后关系。
    checkCudaErrors(cuCtxPushCurrent(cudaProducer.context));
    if (CUDA_SUCCESS != (curesult = cudaProducerDeinit(&cudaProducer))) {
        printf("Producer Disconnect FAILED. \n");
        goto done;
    }
    checkCudaErrors(cuCtxPopCurrent(&cudaProducer.context));

    // 生产者已断开，再查通道状态。样例仅在还没看到 DISCONNECTED 时显式断开消费者。
    if (!eglQueryStreamKHR(g_display, eglStream, EGL_STREAM_STATE_KHR, &streamState)) {
        printf("Cuda consumer, eglQueryStreamKHR EGL_STREAM_STATE_KHR failed\n");
        curesult = CUDA_ERROR_UNKNOWN;
        goto done;
    }
    if (streamState != EGL_STREAM_STATE_DISCONNECTED_KHR) {
        if (CUDA_SUCCESS != (curesult = cuda_consumer_deinit(&cudaConsumer))) {
            printf("Consumer Disconnect FAILED.\n");
            goto done;
        }
    }
    printf("Producer and Consumer Disconnected \n");

// 正常路径和上面的错误跳转在这里汇合。流状态决定是否调用 EGLStreamFini。
done:
    if (!eglQueryStreamKHR(g_display, eglStream, EGL_STREAM_STATE_KHR, &streamState)) {
        printf("Cuda consumer, eglQueryStreamKHR EGL_STREAM_STATE_KHR failed\n");
        curesult = CUDA_ERROR_UNKNOWN;
    }
    if (streamState != EGL_STREAM_STATE_DISCONNECTED_KHR) {
        EGLStreamFini();
    }

    // 注意校验和 CUDA 接口有各自的结果。原例中某帧比较失败仍可能在 Release 成功后走到 PASSED。
    // 且走到函数末尾总返回 0。复核时要数满 8 条 Frame check Passed 并排查 FAILED，不能只看退出码。
    if (curesult == CUDA_SUCCESS) {
        printf("&&&& EGLStream interop test PASSED\n");
    }
    else {
        printf("&&&& EGLStream interop test FAILED\n");
    }
    return 0;
}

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
// DESCRIPTION:   Simple cuda EGL stream producer app
//

#include "cuda_producer.h"

#include <helper_cuda_drvapi.h>

#include "cudaEGL.h"
#include "eglstrm_common.h"

#if defined(EXTENSION_LIST)
EXTENSION_LIST(EXTLST_EXTERN)
#endif

// 从一个文件读一帧到 CPU 的 pBuff。先看三个平面的起点，再看 cudaProducerTest 怎样把它们分别上传。
static CUresult cudaProducerReadYUVFrame(FILE          *file,
                                         unsigned int   frameNum,
                                         unsigned int   width,
                                         unsigned int   height,
                                         unsigned char *pBuff)
{
    int            bOrderUV = 0;
    unsigned char *pYBuff, *pUBuff, *pVBuff, *pChroma;
    // 8 位平面式 4:2:0。亮度 720×480，两个色度平面各 360×240，一帧共 518400 字节。
    unsigned int   frameSize = (width * height * 3) / 2;
    CUresult       ret       = CUDA_SUCCESS;
    unsigned int   i;

    if (!pBuff || !file)
        return CUDA_ERROR_FILE_NOT_FOUND;

    // pYBuff 等是会随读入行数前移的局部指针。调用方保存的 pBuff 始终指向整帧开头。
    pYBuff = pBuff;

    // YVU order in the buffer
    // 三段在主机缓冲区中的起点依次是 0、345600、432000。这里的指针按单字节递增。
    pVBuff = pYBuff + width * height;
    pUBuff = pVBuff + width * height / 4;

    // 支持定位多帧文件中的第 frameNum 帧，本例每次传 0，由 main 通过文件名切换第一帧和第二帧。
    if (fseek(file, frameNum * frameSize, SEEK_SET)) {
        printf("ReadYUVFrame: Error seeking file: %p\n", file);
        ret = CUDA_ERROR_NOT_PERMITTED;
        goto done;
    }
    // read Y U V separately
    // 下标从 0 开始。Y(101, 51) 在第 51 行偏移 101 的位置，文件偏移为 51×720+101=36821。
    for (i = 0; i < height; i++) {
        if (fread(pYBuff, width, 1, file) != 1) {
            printf("ReadYUVFrame: Error reading file: %p\n", file);
            ret = CUDA_ERROR_NOT_PERMITTED;
            goto done;
        }
        pYBuff += width;
    }

    // bOrderUV 为 0，先读到命名为 V 的区域，再读到命名为 U 的区域。每个色度平面 240 行，每行 360 字节。
    // 亮度坐标 (101, 51) 对应色度坐标 (50, 25)，平面内偏移都是 25×360+50=9050。
    pChroma = bOrderUV ? pUBuff : pVBuff;
    for (i = 0; i < height / 2; i++) {
        if (fread(pChroma, width / 2, 1, file) != 1) {
            printf("ReadYUVFrame: Error reading file: %p\n", file);
            ret = CUDA_ERROR_NOT_PERMITTED;
            goto done;
        }
        pChroma += width / 2;
    }

    // 第一张 cuda_yuv_f_1.yuv 中，两处文件偏移是 354650 和 441050，读到的字节分别为 157 和 111。
    // 对比 ISP 常见的 NV12，后者会把 U、V 交错装进第二个平面，这里的两个色度平面各自独立。
    pChroma = bOrderUV ? pVBuff : pUBuff;
    for (i = 0; i < height / 2; i++) {
        if (fread(pChroma, width / 2, 1, file) != 1) {
            printf("ReadYUVFrame: Error reading file: %p\n", file);
            ret = CUDA_ERROR_NOT_PERMITTED;
            goto done;
        }
        pChroma += width / 2;
    }
done:
    return ret;
}

// 输入虽也以 .yuv 结尾，这条分支直接读一整幅四通道交织图像，既不拆平面也不做颜色转换。
static CUresult cudaProducerReadARGBFrame(FILE          *file,
                                          unsigned int   frameNum,
                                          unsigned int   width,
                                          unsigned int   height,
                                          unsigned char *pBuff)
{
    // 每个像素 4 字节，一行 2880 字节，一帧 1382400 字节。像素 (101, 51) 从字节 147284 开始。
    unsigned int frameSize = width * height * 4;
    CUresult     ret       = CUDA_SUCCESS;

    if (!pBuff || !file)
        return CUDA_ERROR_FILE_NOT_FOUND;

    if (fseek(file, frameNum * frameSize, SEEK_SET)) {
        printf("ReadYUVFrame: Error seeking file: %p\n", file);
        ret = CUDA_ERROR_NOT_PERMITTED;
        goto done;
    }

    // read ARGB data
    if (fread(pBuff, frameSize, 1, file) != 1) {
        if (feof(file))
            printf("ReadARGBFrame: file read to the end\n");
        else
            printf("ReadARGBFrame: Error reading file: %p\n", file);
        ret = CUDA_ERROR_NOT_PERMITTED;
        goto done;
    }
done:
    return ret;
}

// main 每调一次就处理一个文件。依次选择已分配的资源、读文件、上传、描述本帧、收回旧帧、提交本帧。
CUresult cudaProducerTest(test_cuda_producer_s *cudaProducer, char *file)
{
    // framenum 只指文件内的帧号。下方 static 的 numFramesPresented 才会在两次函数调用之间保留数值。
    int              framenum   = 0;
    CUarray          cudaArr[3] = {0};
    CUdeviceptr      cudaPtr[3] = {0, 0, 0};
    unsigned int     bufferSize;
    CUresult         cuStatus = CUDA_SUCCESS;
    unsigned int     i, surfNum, uvOffset[3] = {0};
    unsigned int     copyWidthInBytes[3] = {0, 0, 0}, copyHeight[3] = {0, 0, 0};
    CUeglColorFormat eglColorFormat;
    FILE            *file_p;
    CUeglFrame       cudaEgl;
    CUcontext        oldContext;

    file_p = fopen(file, "rb");
    if (!file_p) {
        printf("CudaProducer: Error opening file: %s\n", file);
        goto done;
    }

    // 这里只把所选设备指针或数组句柄复制到局部变量，像素尚未上传。实际分配见 cudaDeviceCreateProducer。
    if (cudaProducer->pitchLinearOutput) {
        if (cudaProducer->isARGB) {
            cudaPtr[0] = cudaProducer->cudaPtrARGB[0];
        }
        else { // YUV case
            for (i = 0; i < 3; i++) {
                if (i == 0) {
                    bufferSize = cudaProducer->width * cudaProducer->height;
                }
                else {
                    bufferSize = cudaProducer->width * cudaProducer->height / 4;
                }

                cudaPtr[i] = cudaProducer->cudaPtrYUV[i];
            }
        }
    }
    else {
        if (cudaProducer->isARGB) {
            cudaArr[0] = cudaProducer->cudaArrARGB[0];
        }
        else {
            for (i = 0; i < 3; i++) {
                cudaArr[i] = cudaProducer->cudaArrYUV[i];
            }
        }
    }
    // uvOffset 是 pBuff 中各平面的字节起点。copyWidthInBytes 以字节计，copyHeight 以行计。
    uvOffset[0] = 0;
    if (cudaProducer->isARGB) {
        if (CUDA_SUCCESS
            != cudaProducerReadARGBFrame(
                file_p, framenum, cudaProducer->width, cudaProducer->height, cudaProducer->pBuff)) {
            printf("cuda producer, read ARGB frame failed\n");
            goto done;
        }
        // ARGB 的 4 是每像素 4 个 8 位通道，整帧仍然只用 1 个平面。
        copyWidthInBytes[0] = cudaProducer->width * 4;
        copyHeight[0]       = cudaProducer->height;
        surfNum             = 1;
        eglColorFormat      = CU_EGL_COLOR_FORMAT_ARGB;
    }
    else {
        if (CUDA_SUCCESS
            != cudaProducerReadYUVFrame(
                file_p, framenum, cudaProducer->width, cudaProducer->height, cudaProducer->pBuff)) {
            printf("cuda producer, reading YUV frame failed\n");
            goto done;
        }
        // 三个平面的有效行宽依次是 720、360、360 字节。元数据声明 YUV420_PLANAR，含义是 Y、U、V。
        // 读文件的函数把后两段命名成 V、U。后面按原顺序复制并比对字节，测试不能证明显示时 U、V 顺序正确。
        surfNum             = 3;
        eglColorFormat      = CU_EGL_COLOR_FORMAT_YUV420_PLANAR;
        copyWidthInBytes[0] = cudaProducer->width;
        copyHeight[0]       = cudaProducer->height;
        copyWidthInBytes[1] = cudaProducer->width / 2;
        copyHeight[1]       = cudaProducer->height / 2;
        copyWidthInBytes[2] = cudaProducer->width / 2;
        copyHeight[2]       = cudaProducer->height / 2;
        // 加的是前面各段的总字节数。第二段从 Y 结束处开始，第三段从第一个色度平面结束处开始。
        uvOffset[1]         = cudaProducer->width * cudaProducer->height;
        uvOffset[2]         = uvOffset[1] + cudaProducer->width / 2 * cudaProducer->height / 2;
    }
    // 线性路径每平面一次 cuMemcpy。这里各行紧密排列，带行尾填充的图像要分别考虑源、目标的 pitch。
    if (cudaProducer->pitchLinearOutput) {
        for (i = 0; i < surfNum; i++) {
            // 例如 i=1，从主机 pBuff+345600 取 86400 字节，写到独立的 cudaPtr[1] 起点。
            // 原文件偏移 354650 的字节落在设备地址 cudaPtr[1]+9050，不能再加一次 345600。
            cuStatus = cuMemcpy(
                cudaPtr[i], (CUdeviceptr)(cudaProducer->pBuff + uvOffset[i]), copyWidthInBytes[i] * copyHeight[i]);

            if (cuStatus != CUDA_SUCCESS) {
                printf("Cuda producer: cuMemCpy pitchlinear failed, cuStatus =%d\n", cuStatus);
                goto done;
            }
        }
    }
    else {
        // copy cudaProducer->pBuff to cudaArray
        // 数组路径用拷贝描述符指定主机源地址和目标 CUarray。Depth=1，每次只搬当前平面的一层。
        CUDA_MEMCPY3D cpdesc;
        for (i = 0; i < surfNum; i++) {
            memset(&cpdesc, 0, sizeof(cpdesc));
            cpdesc.srcXInBytes = cpdesc.srcY = cpdesc.srcZ = cpdesc.srcLOD = 0;
            cpdesc.srcMemoryType                                           = CU_MEMORYTYPE_HOST;
            cpdesc.srcHost     = (void *)(cudaProducer->pBuff + uvOffset[i]);
            cpdesc.dstXInBytes = cpdesc.dstY = cpdesc.dstZ = cpdesc.dstLOD = 0;
            cpdesc.dstMemoryType                                           = CU_MEMORYTYPE_ARRAY;
            cpdesc.dstArray                                                = cudaArr[i];
            // WidthInBytes 是每行需要复制的有效字节数。它和创建 CUDA array 时按元素计的 Width 单位不同。
            cpdesc.WidthInBytes                                            = copyWidthInBytes[i];
            cpdesc.Height                                                  = copyHeight[i];
            cpdesc.Depth                                                   = 1;
            cuStatus                                                       = cuMemcpy3D(&cpdesc);
            if (cuStatus != CUDA_SUCCESS) {
                printf("Cuda producer: cuMemCpy failed, cuStatus =%d\n", cuStatus);
                goto done;
            }
        }
    }
    // CUeglFrame 的 frame 是联合体。每个平面只填当前布局对应的入口，接收方先看 frameType 再解释它。
    for (i = 0; i < surfNum; i++) {
        if (cudaProducer->pitchLinearOutput)
            cudaEgl.frame.pPitch[i] = (void *)cudaPtr[i];
        else
            cudaEgl.frame.pArray[i] = cudaArr[i];
    }
    // 易混点在 ARGB。图像宽度是 720 像素，但原例直接把 每行的 2880 字节也填进 width。
    // 对照下方四通道数组的 desc.Width 和上游 issue #475，写自己的描述符时要分清像素、元素和字节。
    cudaEgl.width          = copyWidthInBytes[0];
    cudaEgl.depth          = 1;
    cudaEgl.height         = copyHeight[0];
    // pitch 表示线性布局下首平面相邻行起点相差多少字节。这里线性图无行尾填充，数组提交时填 0。
    cudaEgl.pitch          = cudaProducer->pitchLinearOutput ? cudaEgl.width : 0;
    cudaEgl.frameType      = cudaProducer->pitchLinearOutput ? CU_EGL_FRAME_TYPE_PITCH : CU_EGL_FRAME_TYPE_ARRAY;
    // ARGB 是 1 平面、每元素 4 通道。这里的 YUV 是 3 平面、各平面每元素 1 通道。每通道 8 位。
    cudaEgl.planeCount     = surfNum;
    cudaEgl.numChannels    = (eglColorFormat == CU_EGL_COLOR_FORMAT_ARGB) ? 4 : 1;
    cudaEgl.eglColorFormat = eglColorFormat;
    cudaEgl.cuFormat       = CU_AD_FORMAT_UNSIGNED_INT8;

    // 计数含义是“已经提交且尚未收回的帧数”。正常流程第一次到这里为 0，后续到这里都为 1。
    static int numFramesPresented = 0;
    // If there is a frame presented before we check if consumer
    // is done with it using cuEGLStreamProducerReturnFrame.
    // 注意原例已先上传新数据。main 在同一线程顺序调用，前一次消费者回读和 Release 已经返回。
    // 改成并发生产时，要在覆盖某个缓冲区之前确认收回了它。用多块缓冲区时还要辨认归还的是哪一块。
    while (numFramesPresented) {
        CUeglFrame returnedCudaEgl;
        // 生产者调用 ReturnFrame，成功时由第二个参数写出收回的帧描述符。第三个参数未指定额外的 CUDA 流。
        cuStatus = cuEGLStreamProducerReturnFrame(&cudaProducer->cudaConn, &returnedCudaEgl, NULL);
        // 消费者可能尚未交回帧。遇到超时再试，成功才从未收回的计数中减 1。
        if (cuStatus == CUDA_ERROR_LAUNCH_TIMEOUT) {
            continue;
        }
        else if (cuStatus != CUDA_SUCCESS) {
            printf("cuda Producer return frame FAILED with custatus= %d\n", cuStatus);
            return cuStatus;
        }
        else {
            numFramesPresented--;
        }
    }

    // 将本端连接与填好的 CUeglFrame 交给 CUDA。Present 的对象是 EGLStream，这里没有把图像送去屏幕扫描。
    // 成功后切回 main，跟到 cuda_consumer.cpp 的 cudaConsumerTest 看另一端如何取得资源。
    cuStatus = cuEGLStreamProducerPresentFrame(&cudaProducer->cudaConn, cudaEgl, NULL);
    if (cuStatus != CUDA_SUCCESS) {
        printf("cuda Producer present frame FAILED with custatus= %d\n", cuStatus);
        goto done;
    }
    numFramesPresented++;

done:
    if (file_p) {
        fclose(file_p);
        file_p = NULL;
    }

    return cuStatus;
}

// 这段只在启动时做一次。为四种测试组合预先准备设备存储，因此切换文件不需要反复申请显存。
CUresult cudaDeviceCreateProducer(test_cuda_producer_s *cudaProducer, CUdevice device)
{
    CUresult status = CUDA_SUCCESS;
    if (CUDA_SUCCESS != (status = cuInit(0))) {
        printf("Failed to initialize CUDA\n");
        return status;
    }

    int  major = 0, minor = 0;
    char deviceName[256];
    checkCudaErrors(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
    checkCudaErrors(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
    checkCudaErrors(cuDeviceGetName(deviceName, 256, device));
    printf("CUDA Producer on GPU Device %d: \"%s\" with compute capability "
           "%d.%d\n\n",
           device,
           deviceName,
           major,
           minor);

    // 这是样例自己的计算能力门槛，本机 T400 的计算能力为 7.5。
    if (major < 6) {
        printf("EGLStream_CUDA_Interop requires SM 6.0 or higher arch GPU.  "
               "Exiting...\n");
        exit(2); // EXIT_WAIVED
    }

    // cuCtxCreate 将新上下文设为当前上下文。下面的内存和数组创建都发生在生产者这一侧。
    CUctxCreateParams ctxCreateParams = {};
    if (CUDA_SUCCESS != (status = cuCtxCreate(&cudaProducer->context, &ctxCreateParams, 0, device))) {
        printf("failed to create CUDA context\n");
        return status;
    }

    // cuMemAlloc 接收字节数。ARGB 申请 1382400 字节，Y 和两个色度平面分别申请 345600、86400、86400。
    status = cuMemAlloc(&cudaProducer->cudaPtrARGB[0], (WIDTH * HEIGHT * 4));
    if (status != CUDA_SUCCESS) {
        printf("Create CUDA pointer failed, cuStatus=%d\n", status);
        return status;
    }

    status = cuMemAlloc(&cudaProducer->cudaPtrYUV[0], (WIDTH * HEIGHT));
    if (status != CUDA_SUCCESS) {
        printf("Create CUDA pointer failed, cuStatus=%d\n", status);
        return status;
    }
    status = cuMemAlloc(&cudaProducer->cudaPtrYUV[1], (WIDTH * HEIGHT) / 4);
    if (status != CUDA_SUCCESS) {
        printf("Create CUDA pointer failed, cuStatus=%d\n", status);
        return status;
    }
    status = cuMemAlloc(&cudaProducer->cudaPtrYUV[2], (WIDTH * HEIGHT) / 4);
    if (status != CUDA_SUCCESS) {
        printf("Create CUDA pointer failed, cuStatus=%d\n", status);
        return status;
    }

    // 另一组是 CUDA array。句柄不能当作线性首地址使用，上传和回读都经由 cuMemcpy3D。
    CUDA_ARRAY3D_DESCRIPTOR desc = {0};

    desc.Format      = CU_AD_FORMAT_UNSIGNED_INT8;
    desc.Depth       = 1;
    desc.Flags       = CUDA_ARRAY3D_SURFACE_LDST;
    // 每个元素由 4 个 unsigned char 组成。下面的 Width 又乘了 4，实际描述的是每行 2880 个四通道元素。
    // 这相当于每行 11520 字节的元素容量。本例拷贝时只使用每行前 2880 字节，两者不要混用。
    desc.NumChannels = 4;
    desc.Width       = WIDTH * 4;
    desc.Height      = HEIGHT;
    status           = cuArray3DCreate(&cudaProducer->cudaArrARGB[0], &desc);
    if (status != CUDA_SUCCESS) {
        printf("Create CUDA array failed, cuStatus=%d\n", status);
        return status;
    }

    // Y、U、V 各建一个单通道数组，尺寸分别为 720×480、360×240、360×240。
    for (int i = 0; i < 3; i++) {
        if (i == 0) {
            desc.NumChannels = 1;
            desc.Width       = WIDTH;
            desc.Height      = HEIGHT;
        }
        else { // U/V surface as planar
            desc.NumChannels = 1;
            desc.Width       = WIDTH / 2;
            desc.Height      = HEIGHT / 2;
        }
        status = cuArray3DCreate(&cudaProducer->cudaArrYUV[i], &desc);
        if (status != CUDA_SUCCESS) {
            printf("Create CUDA array failed, cuStatus=%d\n", status);
            return status;
        }
    }

    // CPU 缓冲区只申请一份，按较大的 ARGB 大小分配。它由 free 释放，设备资源有各自的释放接口。
    cudaProducer->pBuff = (unsigned char *)malloc((WIDTH * HEIGHT * 4));
    if (!cudaProducer->pBuff) {
        printf("CudaProducer: Failed to allocate image buffer\n");
    }

    // 弹出并保留上下文句柄，main 再用 cuCtxPushCurrent 切回这一端。
    checkCudaErrors(cuCtxPopCurrent(&cudaProducer->context));
    return status;
}

// 每轮只换文件名、格式和访问方式。两份文件依次借用同一组存储。
void cudaProducerInit(test_cuda_producer_s *cudaProducer, EGLDisplay eglDisplay, EGLStreamKHR eglStream, TestArgs *args)
{
    cudaProducer->fileName1 = args->infile1;
    cudaProducer->fileName2 = args->infile2;

    cudaProducer->frameCount        = 2;
    cudaProducer->width             = args->inputWidth;
    cudaProducer->height            = args->inputHeight;
    cudaProducer->isARGB            = args->isARGB;
    cudaProducer->pitchLinearOutput = args->pitchLinearOutput;

    // Set cudaProducer default parameters
    cudaProducer->eglDisplay = eglDisplay;
    cudaProducer->eglStream  = eglStream;
}

// 清理时要区分“可再次写入”和“可销毁分配”。前者看 ReturnFrame，后者还要满足生产者断开的要求。
CUresult cudaProducerDeinit(test_cuda_producer_s *cudaProducer)
{
    if (cudaProducer->pBuff)
        free(cudaProducer->pBuff);

    // 注意原例先释放设备存储，最后才 Disconnect。cudaEGL.h 对 PresentFrame 明确要求已提交的帧在
    // 生产者断开前保持有效。工程里应先完成使用并断开生产者，再释放这些指针和数组。
    checkCudaErrors(cuMemFree(cudaProducer->cudaPtrARGB[0]));
    checkCudaErrors(cuMemFree(cudaProducer->cudaPtrYUV[0]));
    checkCudaErrors(cuMemFree(cudaProducer->cudaPtrYUV[1]));
    checkCudaErrors(cuMemFree(cudaProducer->cudaPtrYUV[2]));
    checkCudaErrors(cuArrayDestroy(cudaProducer->cudaArrARGB[0]));
    checkCudaErrors(cuArrayDestroy(cudaProducer->cudaArrYUV[0]));
    checkCudaErrors(cuArrayDestroy(cudaProducer->cudaArrYUV[1]));
    checkCudaErrors(cuArrayDestroy(cudaProducer->cudaArrYUV[2]));

    return cuEGLStreamProducerDisconnect(&cudaProducer->cudaConn);
}

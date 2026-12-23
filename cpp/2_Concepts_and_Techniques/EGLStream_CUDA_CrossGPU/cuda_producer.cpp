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

#include <cuda_runtime.h>

#include "cudaEGL.h"
#include "eglstrm_common.h"
#if defined(EXTENSION_LIST)
EXTENSION_LIST(EXTLST_EXTERN)
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cuda_runtime.h"
#include "math.h"

// 生产者在下一次提交前希望看到的旧值。启动时是 INIT_DATA，每轮收回第一帧时加 1，第二帧沿用新值。
int         cudaPresentReturnData = INIT_DATA;
int         fakePresent           = 0;
CUeglFrame  fakeFrame;
CUdeviceptr cudaPtrFake;
extern bool isCrossDevice;

// 只填写帧描述，不分配新显存。传入 cudaPtr 或 cudaPtr1 就能让两份描述符分别指向 A 或 B。
void cudaProducerPrepareFrame(CUeglFrame *cudaEgl, CUdeviceptr cudaPtr, int bufferSize)
{
    // pPitch[0] 是首平面设备地址。尽管每像素有 4 个通道，ARGB 的通道交织在同一个平面里。
    cudaEgl->frame.pPitch[0] = (void *)cudaPtr;
    cudaEgl->width           = WIDTH;
    cudaEgl->depth           = 0;
    cudaEgl->height          = HEIGHT;
    // width 填像素数 8192，pitch 填相邻行起点相差的字节数 32768。这里没有行尾填充。
    cudaEgl->pitch           = WIDTH * 4;
    // 本例选 PITCH。cudaEGL.h 指出集显与独显跨设备交接时不支持 CU_EGL_FRAME_TYPE_ARRAY。
    cudaEgl->frameType       = CU_EGL_FRAME_TYPE_PITCH;
    cudaEgl->planeCount      = 1;
    cudaEgl->numChannels     = 4;
    cudaEgl->eglColorFormat  = CU_EGL_COLOR_FORMAT_ARGB;
    cudaEgl->cuFormat        = CU_AD_FORMAT_UNSIGNED_INT8;
}

// 时间戳在 CPU 侧包围 CUDA API。即使打开计时，接口耗时也不能直接解释为 GPU 处理一帧的时间。
static int    count_present = 0, count_return = 0;
static double present_time[25000] = {0}, total_time_present = 0;
static double return_time[25000] = {0}, total_time_return = 0;

void presentApiStat(void);
// 进程退出时经 atexit 调用。没有采到 Present 时直接返回。原例的均值、方差取样范围并不完全一致。
void presentApiStat(void)
{
    int    i   = 0;
    double min = 10000000, max = 0;
    double average_launch_time = 0, standard_deviation = 0;
    if (count_present == 0)
        return;
    // lets compute the standard deviation
    min = max           = present_time[1];
    average_launch_time = (total_time_present) / count_present;
    for (i = 1; i < count_present; i++) {
        standard_deviation += (present_time[i] - average_launch_time) * (present_time[i] - average_launch_time);
        if (present_time[i] < min)
            min = present_time[i];
        if (present_time[i] > max)
            max = present_time[i];
    }
    standard_deviation = sqrt(standard_deviation / count_present);
    printf("present Avg: %lf\n", average_launch_time);
    printf("present  SD: %lf\n", standard_deviation);
    printf("present min: %lf\n", min);
    printf("present max: %lf\n", max);

    min = max           = return_time[1];
    average_launch_time = (total_time_return - return_time[0]) / count_return;
    for (i = 1; i < count_return; i++) {
        standard_deviation += (return_time[i] - average_launch_time) * (return_time[i] - average_launch_time);
        if (return_time[i] < min)
            min = return_time[i];
        if (return_time[i] > max)
            max = return_time[i];
    }
    standard_deviation = sqrt(standard_deviation / count_return);
    printf("return  Avg: %lf\n", average_launch_time);
    printf("return   SD: %lf\n", standard_deviation);
    printf("return  min: %lf\n", min);
    printf("return  max: %lf\n", max);
}
// main 在同一轮各传一次 A 和 B。t 从 0 开始，两块缓冲区各自独立，但这一轮的期望值相同。
CUresult cudaProducerPresentFrame(test_cuda_producer_s *cudaProducer, CUeglFrame cudaEgl, int t)
{
    // 这是函数内的静态计数器，专用于跳过前 10 次 Present 的计时，与下面控制重置值的全局 flag 分开。
    static int      flag   = 0;
    CUresult        status = CUDA_SUCCESS;
    struct timespec start, end;
    double          curTime;
    // 取出首平面的本地设备指针。交给 filter 的宽度要乘 4，因为后面的线程在 char 数组中按字节寻址。
    CUdeviceptr     pDevPtr = (CUdeviceptr)cudaEgl.frame.pPitch[0];
    // 同卡 j=0 时预期旧值为 1，写入 PROD_DATA+0=7。下一轮则预期为 2，写入 8。
    // 这里借用 Driver API 创建的 CUstream，在 kernel.cu 中通过 Runtime 的启动语法提交核函数。
    cudaProducer_filter(
        cudaProducer->prodCudaStream, (char *)pDevPtr, WIDTH * 4, HEIGHT, cudaPresentReturnData, PROD_DATA + t, t);
    if (cudaProducer->profileAPI) {
        getTime(&start);
    }
    // Present 使用同一条 prodCudaStream。检查、写值、提交按流顺序衔接，无需 CPU 在每个核函数后同步。
    // CUDA_SUCCESS 表示本次提交调用成功。生产者尚不能据此覆盖该缓冲区，先等对应帧被归还。
    status = cuEGLStreamProducerPresentFrame(&cudaProducer->cudaConn, cudaEgl, &cudaProducer->prodCudaStream);
    if (status != CUDA_SUCCESS) {
        printf("Cuda Producer: Present frame failed, status:%d\n", status);
        goto done;
    }
    flag++;
    if (cudaProducer->profileAPI && flag > 10) {
        getTime(&end);
        curTime                       = TIME_DIFF(end, start);
        present_time[count_present++] = curTime;
        if (count_present == 25000)
            count_present = 0;
        total_time_present += curTime;
    }
done:
    return status;
}

// 这个 flag 记录已经成功处理了多少次收回。第一轮处理 A、B 之前分别是 0 和 1，下一轮是 2 和 3。
int      flag = 0;
// main 先后传入 A、B 的描述符。下面 CUDA 接口的第二个实参是输出参数，实际归还的帧由接口写回。
CUresult cudaProducerReturnFrame(test_cuda_producer_s *cudaProducer, CUeglFrame cudaEgl, int t)
{
    CUresult        status = CUDA_SUCCESS;
    struct timespec start, end;
    double          curTime;
    CUdeviceptr     pDevPtr = 0;

    // 原例提前从传入描述符取了指针，后面仍用它访问。这依赖实际收回顺序与预期一致。
    // 本次额外跟踪的 20 次归还地址都相符。通用写法应在成功收回后核对或直接使用返回描述符里的地址。
    pDevPtr = (CUdeviceptr)cudaEgl.frame.pPitch[0];
    if (cudaProducer->profileAPI) {
        getTime(&start);
    }

    while (1) {
        // 若消费者还未释放，调用可能超时。只有 CUDA_ERROR_LAUNCH_TIMEOUT 会重试，其他错误返回上层。
        // 生产者通过 Return 收回可复用的缓冲区，消费者通过 Release 结束自己那次访问，两个接口各有调用端。
        status = cuEGLStreamProducerReturnFrame(&cudaProducer->cudaConn, &cudaEgl, &cudaProducer->prodCudaStream);
        if (status == CUDA_ERROR_LAUNCH_TIMEOUT) {
            continue;
        }
        else if (status != CUDA_SUCCESS) {
            printf("Cuda Producer: Return frame failed, status:%d\n", status);
            goto done;
        }
        break;
    }
    if (cudaProducer->profileAPI) {
        getTime(&end);
        curTime                     = TIME_DIFF(end, start);
        return_time[count_return++] = curTime;
        if (count_return == 25000)
            count_return = 0;
        total_time_return += curTime;
    }
    // cudaPresentReturnData 从 1 开始。收回 A 时原 flag=0，重置值递增为 2。收回 B 时原 flag=1，沿用 2。
    // 每轮成功收回两次，flag 增加 2，cudaPresentReturnData 只增加 1。因此两份缓冲区下一轮都从 2 开始。
    if (flag % 2 == 0) {
        cudaPresentReturnData++;
    }
    // 同卡 j=0 时先检查消费者留下的 CONS_DATA+0=4，再写入重置值 2。跨卡为何跳过检查见 kernel.cu。
    cudaProducer_filter(
        cudaProducer->prodCudaStream, (char *)pDevPtr, WIDTH * 4, HEIGHT, CONS_DATA + t, cudaPresentReturnData, t);
    flag++;
done:
    return status;
}

// cudaDevId 来自生产端自己的 EGL 设备映射。即使两进程使用同一 GPU，仍各自建立 CUDA 上下文。
CUresult cudaDeviceCreateProducer(test_cuda_producer_s *cudaProducer)
{
    CUdevice          device;
    CUresult          status          = CUDA_SUCCESS;
    CUctxCreateParams ctxCreateParams = {};

    if (CUDA_SUCCESS != (status = cuInit(0))) {
        printf("Failed to initialize CUDA\n");
        return status;
    }

    if (CUDA_SUCCESS != (status = cuDeviceGet(&device, cudaProducer->cudaDevId))) {
        printf("failed to get CUDA device\n");
        return status;
    }

    if (CUDA_SUCCESS != (status = cuCtxCreate(&cudaProducer->context, &ctxCreateParams, 0, device))) {
        printf("failed to create CUDA context\n");
        return status;
    }

    int  major = 0, minor = 0;
    char deviceName[256];
    cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
    cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
    cuDeviceGetName(deviceName, 256, device);
    printf("CUDA Producer on GPU Device %d: \"%s\" with compute capability "
           "%d.%d\n\n",
           device,
           deviceName,
           major,
           minor);

    // 把所建上下文从当前 CPU 线程栈顶弹出并保存。回到 main，分配显存前会重新 Push。
    cuCtxPopCurrent(&cudaProducer->context);

    if (major < 6) {
        printf("EGLStream_CUDA_CrossGPU requires SM 6.0 or higher arch GPU.  "
               "Exiting...\n");
        exit(2); // EXIT_WAIVED
    }

    return status;
}

// 每个进程只在启动时初始化一次。每轮仅重写字节和交接缓冲区，不反复申请整帧存储。
CUresult cudaProducerInit(test_cuda_producer_s *cudaProducer, TestArgs *args)
{
    CUresult status = CUDA_SUCCESS;
    int      bufferSize;

    cudaProducer->charCnt = args->charCnt;
    bufferSize            = cudaProducer->charCnt;

    // 这里的 256 MiB 是 CPU 端暂存。随后分别拷入两块显存，GPU 端两份图像合计 512 MiB。
    cudaProducer->tempBuff = (char *)malloc(bufferSize);
    if (!cudaProducer->tempBuff) {
        printf("Cuda Producer: Failed to allocate image buffer\n");
        status = CUDA_ERROR_UNKNOWN;
        goto done;
    }
    // memset 按字节填入 0x01，所以 char 指针看到每个字节都是 1。一个像素的四个字节也全是 1。
    memset((void *)cudaProducer->tempBuff, INIT_DATA, cudaProducer->charCnt);

    // Fill this init data
    // A 分配后通过 cuMemcpyHtoD 从 CPU 复制整帧。生产者第一次进入 filter 就能逐字节校验 INIT_DATA。
    status = cuMemAlloc(&cudaProducer->cudaPtr, bufferSize);
    if (status != CUDA_SUCCESS) {
        printf("Cuda Producer: cuda Malloc failed, status:%d\n", status);
        goto done;
    }
    status = cuMemcpyHtoD(cudaProducer->cudaPtr, (void *)(cudaProducer->tempBuff), bufferSize);
    if (status != CUDA_SUCCESS) {
        printf("Cuda Producer: cuMemCpy failed, status:%d\n", status);
        goto done;
    }

    // Fill this init data
    // B 与 A 的初值相同，地址不同。生产者提交 A 后还能继续向 B 写，避免覆盖消费者正在处理的 A。
    status = cuMemAlloc(&cudaProducer->cudaPtr1, bufferSize);
    if (status != CUDA_SUCCESS) {
        printf("Cuda Producer: cuda Malloc failed, status:%d\n", status);
        goto done;
    }
    status = cuMemcpyHtoD(cudaProducer->cudaPtr1, (void *)(cudaProducer->tempBuff), bufferSize);
    if (status != CUDA_SUCCESS) {
        printf("Cuda Producer: cuMemCpy failed, status:%d\n", status);
        goto done;
    }

    // cuStreamCreate 的第二个参数是创建标志，0 为默认标志。输出的是一条新流，后续保存在 prodCudaStream。
    status = cuStreamCreate(&cudaProducer->prodCudaStream, 0);
    if (status != CUDA_SUCCESS) {
        printf("Cuda Producer: cuStreamCreate failed, status:%d\n", status);
        goto done;
    }

    // Fill this init data
    // 额外的 100 字节不参与主循环的 A、B 两帧交接。看实际参与 Present 的帧，应回到 main 的 PrepareFrame。
    status = cuMemAlloc(&cudaPtrFake, 100);
    if (status != CUDA_SUCCESS) {
        printf("Cuda Producer: cuda Malloc failed, status:%d\n", status);
        goto done;
    }

    atexit(presentApiStat);
done:
    return status;
}

// 注意原例只显式释放了部分分配，且先释放 cudaPtr 才断开。cudaEGL.h 要求已提交的存储保持到生产端断开。
// 实际工程应等相关工作完成、断开生产者，再逐一释放两块帧存储及其他分配，并清理执行流和上下文。
CUresult cudaProducerDeinit(test_cuda_producer_s *cudaProducer)
{
    if (cudaProducer->tempBuff) {
        free(cudaProducer->tempBuff);
    }
    if (cudaProducer->cudaPtr) {
        cuMemFree(cudaProducer->cudaPtr);
    }
    return cuEGLStreamProducerDisconnect(&cudaProducer->cudaConn);
}

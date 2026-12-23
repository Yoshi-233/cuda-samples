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
// DESCRIPTION:   Simple CUDA consumer rendering sample app
//

#include "cuda_consumer.h"

#include <cuda_runtime.h>
#include <math.h>
#include <unistd.h>

#include "eglstrm_common.h"

#if defined(EXTENSION_LIST)
EXTENSION_LIST(EXTLST_EXTERN)
#endif
// 每个消费者进程只保存当前取得的资源。主循环每次先 Release，才用下一次 Acquire 改写这个变量。
CUgraphicsResource cudaResource;

// -profile 时使用主机时钟包围获取和释放调用。等待流状态的轮询在获取计时区间之外。
static int    count_acq           = 0;
static double acquire_time[25000] = {0}, total_time_acq = 0;

static int    count_rel       = 0;
static double rel_time[25000] = {0}, total_time_rel = 0;

void acquireApiStat(void);
// atexit 注册的退出统计。原例部分计算跳过首个样本，分母仍用总次数，复习重点放在测量范围。
void acquireApiStat(void)
{
    int    i   = 0;
    double min = 10000000, max = 0;
    double average_launch_time = 0, standard_deviation = 0;
    if (count_acq == 0)
        return;
    // lets compute the standard deviation
    min = max           = acquire_time[1];
    average_launch_time = (total_time_acq - acquire_time[0]) / count_acq;
    for (i = 1; i < count_acq; i++) {
        standard_deviation += (acquire_time[i] - average_launch_time) * (acquire_time[i] - average_launch_time);
        if (acquire_time[i] < min)
            min = acquire_time[i];
        if (acquire_time[i] > max)
            max = acquire_time[i];
    }
    standard_deviation = sqrt(standard_deviation / count_acq);
    printf("acquire Avg: %lf\n", average_launch_time);
    printf("acquire  SD: %lf\n", standard_deviation);
    printf("acquire min: %lf\n", min);
    printf("acquire max: %lf\n", max);

    min = max           = rel_time[1];
    average_launch_time = (total_time_rel - rel_time[0]) / count_rel;
    for (i = 1; i < count_rel; i++) {
        standard_deviation += (rel_time[i] - average_launch_time) * (rel_time[i] - average_launch_time);
        if (rel_time[i] < min)
            min = rel_time[i];
        if (rel_time[i] > max)
            max = rel_time[i];
    }
    standard_deviation = sqrt(standard_deviation / count_rel);
    printf("release Avg: %lf\n", average_launch_time);
    printf("release  SD: %lf\n", standard_deviation);
    printf("release min: %lf\n", min);
    printf("release max: %lf\n", max);
}
// 在同一轮里会调用两次，frameNumber 是 main 的 j。第一次操作 A，第二次操作 B，预期字节一致。
CUresult cudaConsumerAcquireFrame(test_cuda_consumer_s *cudaConsumer, int frameNumber)
{
    CUresult        cuStatus = CUDA_SUCCESS;
    CUeglFrame      cudaEgl;
    struct timespec start, end;
    EGLint          streamState = 0;
    double          curTime;

    if (!cudaConsumer) {
        printf("%s: Bad parameter\n", __func__);
        goto done;
    }

    // 另一个进程可能还在准备数据。这里 CPU 连续查询状态，出现断开就报错，直到有新帧才离开循环。
    // 这个循环没有设置总超时。下方的 16000 微秒只传给 AcquireFrame，不限制前面的轮询时长。
    while (1) {
        if (!eglQueryStreamKHR(cudaConsumer->eglDisplay, cudaConsumer->eglStream, EGL_STREAM_STATE_KHR, &streamState)) {
            printf("Cuda Consumer: eglQueryStreamKHR EGL_STREAM_STATE_KHR failed\n");
            cuStatus = CUDA_ERROR_UNKNOWN;
            goto done;
        }
        if (streamState == EGL_STREAM_STATE_DISCONNECTED_KHR) {
            printf("Cuda Consumer: EGL_STREAM_STATE_DISCONNECTED_KHR received\n");
            cuStatus = CUDA_ERROR_UNKNOWN;
            goto done;
        }

        if (streamState == EGL_STREAM_STATE_NEW_FRAME_AVAILABLE_KHR) {
            break;
        }
    }
    if (cudaConsumer->profileAPI) {
        getTime(&start);
    }
    // 第一个实参是本端连接，第二个写出 CUgraphicsResource，第三个指定同步使用的 CUDA 流。
    // 成功后才可以访问这次映射。最后的 16000 等于 16 毫秒，表示等待新帧的超时参数。
    cuStatus =
        cuEGLStreamConsumerAcquireFrame(&(cudaConsumer->cudaConn), &cudaResource, &cudaConsumer->consCudaStream, 16000);
    if (cudaConsumer->profileAPI) {
        getTime(&end);
        curTime                   = TIME_DIFF(end, start);
        acquire_time[count_acq++] = curTime;
        if (count_acq == 25000)
            count_acq = 0;
        total_time_acq += curTime;
    }
    if (cuStatus == CUDA_SUCCESS) {
        CUdeviceptr pDevPtr = 0;
        cudaError_t err;

        // 由资源取得 CUeglFrame。两个 0 分别指定立方体贴图面索引和 mip 层级，平面编号要看 pPitch 的下标。
        cuStatus = cuGraphicsResourceGetMappedEglFrame(&cudaEgl, cudaResource, 0, 0);
        if (cuStatus != CUDA_SUCCESS) {
            printf("Cuda get resource failed with %d\n", cuStatus);
            goto done;
        }
        // 两端约定图像是一个平面的 ARGB。此处取本进程可用的映射地址，无需将整帧复制给 CPU。
        pDevPtr = (CUdeviceptr)cudaEgl.frame.pPitch[0];

        // 传入每行 8192×4 字节和 8192 行。第一轮预期每字节都为 7，随后改写为 4，第二轮则是读 8、写 5。
        // 这里按无填充布局处理。若接 ISP 图像，需先核实实际格式、平面数和各平面的行距，不能照搬 WIDTH×4。
        err = cudaConsumer_filter(cudaConsumer->consCudaStream,
                                  (char *)pDevPtr,
                                  WIDTH * 4,
                                  HEIGHT,
                                  PROD_DATA + frameNumber,
                                  CONS_DATA + frameNumber,
                                  frameNumber);
        if (err != cudaSuccess) {
            printf("Cuda Consumer: kernel failed with: %s\n", cudaGetErrorString(err));
            goto done;
        }
    }

done:
    return cuStatus;
}

// 从 cudaConsumerAcquireFrame 返回 main 后就会调用这里。CPU 提交 Release 时，前面的核函数可能还在运行。
CUresult cudaConsumerReleaseFrame(test_cuda_consumer_s *cudaConsumer, int frameNumber)
{
    CUresult        cuStatus = CUDA_SUCCESS;
    struct timespec start, end;
    double          curTime;

    if (!cudaConsumer) {
        printf("%s: Bad parameter\n", __func__);
        goto done;
    }
    if (cudaConsumer->profileAPI) {
        getTime(&start);
    }
    // Release 与检查、写入使用同一条 consCudaStream，按流顺序结束这次访问。之后不要再用旧帧的映射指针。
    // 生产者需要在另一端 Return，才能复用相应缓冲区。释放访问权不会替生产者释放显存。
    cuStatus = cuEGLStreamConsumerReleaseFrame(&cudaConsumer->cudaConn, cudaResource, &cudaConsumer->consCudaStream);
    if (cudaConsumer->profileAPI) {
        getTime(&end);
        curTime               = TIME_DIFF(end, start);
        rel_time[count_rel++] = curTime;
        if (count_rel == 25000)
            count_rel = 0;
        total_time_rel += curTime;
    }
    if (cuStatus != CUDA_SUCCESS) {
        printf("cuEGLStreamConsumerReleaseFrame failed, status:%d\n", cuStatus);
        goto done;
    }

done:
    return cuStatus;
}

// 与上一例类似，先选 CUDA 设备再建上下文。这里单独运行在消费者进程里。
CUresult cudaDeviceCreateConsumer(test_cuda_consumer_s *cudaConsumer)
{
    CUdevice          device;
    CUresult          status          = CUDA_SUCCESS;
    CUctxCreateParams ctxCreateParams = {};

    if (CUDA_SUCCESS != (status = cuInit(0))) {
        printf("Failed to initialize CUDA\n");
        return status;
    }

    if (CUDA_SUCCESS != (status = cuDeviceGet(&device, cudaConsumer->cudaDevId))) {
        printf("failed to get CUDA device\n");
        return status;
    }

    if (CUDA_SUCCESS != (status = cuCtxCreate(&cudaConsumer->context, &ctxCreateParams, 0, device))) {
        printf("failed to create CUDA context\n");
        return status;
    }

    int  major = 0, minor = 0;
    char deviceName[256];
    cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
    cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
    cuDeviceGetName(deviceName, 256, device);
    printf("CUDA Consumer on GPU Device %d: \"%s\" with compute capability "
           "%d.%d\n\n",
           device,
           deviceName,
           major,
           minor);

    // 将上下文保存在结构体里，回到 main 后在合适的 CPU 线程上重新设为当前。
    cuCtxPopCurrent(&cudaConsumer->context);
    if (major < 6) {
        printf("EGLStream_CUDA_CrossGPU requires SM 6.0 or higher arch GPU.  "
               "Exiting...\n");
        exit(2); // EXIT_WAIVED
    }

    return status;
}

// 这时只准备应用侧资源。真正的 cuEGLStreamConsumerConnect 要放在导出流 fd 之后，见 main.cpp。
CUresult cuda_consumer_init(test_cuda_consumer_s *cudaConsumer, TestArgs *args)
{
    CUresult status = CUDA_SUCCESS;
    int      bufferSize;

    cudaConsumer->charCnt = args->charCnt;
    bufferSize            = args->charCnt;

    // 原例仍按整帧大小申请 CPU 空间，但后续调用的核函数读写的是映射显存，没有向这个缓冲区回读图像。
    cudaConsumer->pCudaCopyMem = (unsigned char *)malloc(bufferSize);
    if (cudaConsumer->pCudaCopyMem == NULL) {
        printf("Cuda Consumer: malloc failed\n");
        goto done;
    }

    // 创建本端独立的 CUDA 流。两进程并不共享 CUstream，交接图像靠各自接入的同一条 EGLStream。
    status = cuStreamCreate(&cudaConsumer->consCudaStream, 0);
    if (status != CUDA_SUCCESS) {
        printf("Cuda Consumer: cuStreamCreate failed, status:%d\n", status);
        goto done;
    }

    atexit(acquireApiStat);
done:
    return status;
}

// 释放本端主机缓冲区并断开消费者。单帧 Release 与整个连接 Disconnect 的生命周期不同。
CUresult cuda_consumer_Deinit(test_cuda_consumer_s *cudaConsumer)
{
    if (cudaConsumer->pCudaCopyMem) {
        free(cudaConsumer->pCudaCopyMem);
    }
    return cuEGLStreamConsumerDisconnect(&cudaConsumer->cudaConn);
}

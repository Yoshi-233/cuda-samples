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

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

#include "eglstrm_common.h"

extern bool isCrossDevice;

// 两个进程各有自己的 CUDA 上下文和这组设备变量。它们通过 EGLStream 交接图像，各自统计本端看到的错误。
// errorFound 用来尽量少打日志。读写标志和 numErrors++ 都没有原子保护，多线程同时发现错误时，不能依赖精确计数。
__device__ static unsigned int numErrors = 0, errorFound = 0;
// 同卡时两处都会走到这里。提交前检查上次重置的值，收回后检查消费者改写的值。默认第 0 轮分别期待 1 和 4。
__device__ void                checkProducerDataGPU(char *data, int size, char expectedVal, int frameNumber)
{
    // frameNumber 只是报错时打印的轮次。真正的字节下标由一维块号、块大小、块内线程号算出，从 0 开始。
    if ((data[blockDim.x * blockIdx.x + threadIdx.x] != expectedVal) && (!errorFound)) {
        printf("Producer FOUND:%d expected: %d at %d for trial %d %d\n",
               data[blockDim.x * blockIdx.x + threadIdx.x],
               expectedVal,
               (blockDim.x * blockIdx.x + threadIdx.x),
               frameNumber,
               numErrors);
        numErrors++;
        errorFound = 1;
        return;
    }
}

// 消费者只检查生产者刚刚提交的值。第 j 轮中 A、B 两份缓冲区的每个字节都应该等于 7+j。
__device__ void checkConsumerDataGPU(char *data, int size, char expectedVal, int frameNumber)
{
    // 检查核函数只读图像。后面由同一条流中的另一个核函数统一写入新值，保证先检查完整帧。
    if ((data[blockDim.x * blockIdx.x + threadIdx.x] != expectedVal) && (!errorFound)) {
        printf("Consumer FOUND:%d expected: %d at %d for trial %d %d\n",
               data[blockDim.x * blockIdx.x + threadIdx.x],
               expectedVal,
               (blockDim.x * blockIdx.x + threadIdx.x),
               frameNumber,
               numErrors);
        numErrors++;
        errorFound = 1;
        return;
    }
}

// 以默认帧为例，8192×8192 像素，每像素 4 字节，每行 32768 字节。一个线程写一个 char。
// 坐标从 0 开始。像素 (x=101, y=51) 的第一个字节在 51×32768 + 101×4 = 1671572。
// 1671572 = 1632×1024 + 404，所以由第 1632 块的 404 号线程写入，其余三个字节归线程 405～407。
// 同卡的第 0 轮，跟踪 A 中这个字节就能看到初值 1 → 生产者写 7 → 消费者写 4 → 生产者重置为 2。
__global__ void writeDataToBuffer(char *pSrc, char newVal) { pSrc[blockDim.x * blockIdx.x + threadIdx.x] = newVal; }

// 两个测试核函数的 size 参数类型是 char，放不下整帧字节数。当前检查函数未使用 size，也未做越界判断。
// newVal 也留给单独的写入核函数使用。若修改帧大小，需同时考虑下面网格整除和尾部边界的问题。
__global__ void testKernelConsumer(char *pSrc, char size, char expectedVal, char newVal, int frameNumber)
{
    checkConsumerDataGPU(pSrc, size, expectedVal, frameNumber);
}

__global__ void testKernelProducer(char *pSrc, char size, char expectedVal, char newVal, int frameNumber)
{
    checkProducerDataGPU(pSrc, size, expectedVal, frameNumber);
}
// 启动一个线程，将本端的设备全局计数写进 cudaMalloc 分配的单个 int，供主机回读。
__global__ void getNumErrors(int *numErr) { *numErr = numErrors; }

// 从 cuda_producer.cpp 的 Present 和 Return 两处进来。width 已经是每行字节数，height 仍按行计算。
cudaError_t cudaProducer_filter(cudaStream_t pStream,
                                char        *pSrc,
                                int          width,
                                int          height,
                                char         expectedVal,
                                char         newVal,
                                int          frameNumber)
{
    // in case where consumer is on dgpu and producer is on igpu when return is
    // called the frame is not copied back to igpu. So the consumer changes is not
    // visible to producer
    // 此例跨卡时生产者跳过两处旧值检查。缓冲区已收回只表示可以复用，未保证独显改写的字节又被复制回集显。
    if (isCrossDevice == 0) {
        // 默认共 268435456 个字节，恰好分成 262144 个块，每块 1024 线程。启动参数 1 预留每块 1 字节动态共享内存，
        // 这里的核函数没有用到它。网格用了整数除法，若总字节数不能整除 1024，最后不足一块的字节不会被处理。
        testKernelProducer<<<(width * height) / 1024, 1024, 1, pStream>>>(
            pSrc, width * height, expectedVal, newVal, frameNumber);
    }
    // 在 pStream 上排在检查之后，跨卡时仍执行写入。此处直接返回 cudaSuccess，未在这里等待 GPU 或核查启动错误。
    writeDataToBuffer<<<(width * height) / 1024, 1024, 1, pStream>>>(pSrc, newVal);
    return cudaSuccess;
};

// 从 cuda_consumer.cpp 的 AcquireFrame 进来，pSrc 是消费者在本地映射得到的首平面地址。
cudaError_t cudaConsumer_filter(cudaStream_t cStream,
                                char        *pSrc,
                                int          width,
                                int          height,
                                char         expectedVal,
                                char         newVal,
                                int          frameNumber)
{
    // 第 0 轮先检查 7，再写 4。两个核函数在同一个 cStream 上依次执行，后续 Release 也使用这条流。
    testKernelConsumer<<<(width * height) / 1024, 1024, 1, cStream>>>(
        pSrc, width * height, expectedVal, newVal, frameNumber);
    // 另一个进程的生产者通过 Return 收回帧。这里不需要把 256 MiB 的图像先拷回 CPU 再返回。
    writeDataToBuffer<<<(width * height) / 1024, 1024, 1, cStream>>>(pSrc, newVal);
    return cudaSuccess;
};

// 结束测试时，进程各自读回本端的错误标志。这里仅为了判定是否发生不匹配，拷回一个整数就够了。
cudaError_t cudaGetValueMismatch()
{
    int         numErr_h;
    int        *numErr_d = NULL;
    cudaError_t err      = cudaSuccess;
    err                  = cudaMalloc(&numErr_d, sizeof(int));
    if (err != cudaSuccess) {
        printf("Cuda Main: cudaMalloc failed with %s\n", cudaGetErrorString(err));
        return err;
    }
    // 一个块、一个线程读取 numErrors。下面的同步等待当前设备上下文中的前序工作，包括刚提交的 getNumErrors。
    getNumErrors<<<1, 1>>>(numErr_d);
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("Cuda Main: cudaDeviceSynchronize failed with %s\n", cudaGetErrorString(err));
    }
    // 从 numErr_d 读到 CPU 栈上的 numErr_h，拷贝长度是 sizeof(int)。随后就可以释放这个临时设备缓冲区。
    err = cudaMemcpy(&numErr_h, numErr_d, sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        printf("Cuda Main: cudaMemcpy failed with %s\n", cudaGetErrorString(err));
        cudaFree(numErr_d);
        return err;
    }
    err = cudaFree(numErr_d);
    if (err != cudaSuccess) {
        printf("Cuda Main: cudaFree failed with %s\n", cudaGetErrorString(err));
        return err;
    }
    // 原例用大于 0 表示检测到数据错误，把它转为上层能判断的 CUDA 错误码。
    if (numErr_h > 0) {
        return cudaErrorUnknown;
    }
    return cudaSuccess;
}

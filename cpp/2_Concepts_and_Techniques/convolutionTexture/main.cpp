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

/*
 * This sample implements the same algorithm as the convolutionSeparable
 * CUDA Sample, but without using the shared memory at all.
 * Instead, it uses textures in exactly the same way an OpenGL-based
 * implementation would do.
 * Refer to the "Performance" section of convolutionSeparable whitepaper.
 */

/*
 * 对照上一例 convolutionSeparable 阅读。这一版依然把二维卷积分成横向、纵向两遍。
 * 每个有效线程只写一个输出，邻居用 tex2D 逐个取。相邻窗口重叠时，输入数据可由纹理缓存复用。
 * 本例不再由一组线程把 Halo 搬到共享内存里，因而也省掉了那次块内同步。
 *
 * 同目录的 convolutionTexture.html 可以逐步切换这三个阶段。用 (列,行)=(782,132) 跟踪一次。
 *     阶段完成后                  a_Src 中对应的纹素       线性显存 d_Output[406286]
 *     上传原始图像                        13                       未写入
 *     行卷积                              13                         864
 *     设备内复制                         864                         864
 *     列卷积                             864                      141854
 * texSrc 从创建到最后一次采样一直指向同一个 a_Src。中间改变的是这块存储中的内容。
 */

#include <cuda_runtime.h>
#include <helper_cuda.h>
#include <helper_functions.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "convolutionTexture_common.h"

////////////////////////////////////////////////////////////////////////////////
// Main program
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    // CPU 对照走 h_Input → h_Buffer → h_OutputCPU。另一块主机内存 h_OutputGPU 接收 GPU 的最终结果。
    float *h_Kernel, *h_Input, *h_Buffer, *h_OutputCPU, *h_OutputGPU;

    // a_Src 保存二维图像，texSrc 描述怎样读取它。句柄本身不再保存一份图像。
    // floatTex 指定单通道、32 位浮点格式，与后面的 tex2D<float> 匹配。
    cudaArray            *a_Src;
    cudaTextureObject_t   texSrc;
    cudaChannelFormatDesc floatTex = cudaCreateChannelDesc<float>();

    // 普通线性显存。第一次写横向中间图，完成复制后允许第二遍覆盖成最终图。
    float *d_Output;

    float gpuTime;

    StopWatchInterface *hTimer = NULL;

    // 3072×1536 = 4,718,592 个像素，按每像素 4 字节算每张图为 18 MiB。
    // 上一例高为 3072，随机种子和边界规则也不同。直接拿两个程序的毫秒数比较会混入这些差异。
    const int          imageW     = 3072;
    const int          imageH     = 3072 / 2;
    const unsigned int iterations = 10;

    printf("[%s] - Starting...\n", argv[0]);

    // use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    // 先选定运行设备，下面创建的资源、常量符号和核函数启动都使用该设备。
    findCudaDevice(argc, (const char **)argv);

    // 主机侧 SDK 计时器返回毫秒。各段计时在启动和停止计时器前用设备同步划定边界。
    sdkCreateTimer(&hTimer);

    printf("Initializing data...\n");
    // 权重表只有 17 个 float，其余 4 个主机缓冲区各能放一整张图。
    h_Kernel    = (float *)malloc(KERNEL_LENGTH * sizeof(float));
    h_Input     = (float *)malloc(imageW * imageH * sizeof(float));
    h_Buffer    = (float *)malloc(imageW * imageH * sizeof(float));
    h_OutputCPU = (float *)malloc(imageW * imageH * sizeof(float));
    h_OutputGPU = (float *)malloc(imageW * imageH * sizeof(float));
    // cudaMallocArray 通过 &a_Src 返回数组句柄，宽高按元素数传入，格式由 floatTex 提供。
    checkCudaErrors(cudaMallocArray(&a_Src, &floatTex, imageW, imageH));
    // cudaMalloc 的第二个参数以字节计。d_Output 按行连续排放，可以直接用 d_Output[y*imageW+x]。
    checkCudaErrors(cudaMalloc((void **)&d_Output, imageW * imageH * sizeof(float)));

    // 资源描述回答“去哪里读”。清零结构体后指定资源类型，并填入对应联合体成员。
    cudaResourceDesc texRes;
    memset(&texRes, 0, sizeof(cudaResourceDesc));

    texRes.resType         = cudaResourceTypeArray;
    texRes.res.array.array = a_Src;

    // 纹理描述回答“怎样读”。下面这几项一起决定浮点坐标如何落到数组里的纹素上。
    cudaTextureDesc texDescr;
    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    /*
     * normalizedCoords=false 时按纹素单位寻址，沿 x 加 1.0 就向右移动一格。
     * Linear 允许插值。核函数在整数下标上加 0.5f，采样点落在中心，能准确取出一个原始值。
     * readModeElementType 直接返回这里的 float。坐标归一化和读取值的转换是两个独立选项。
     *
     * 注意两个 Wrap。CUDA 不支持在这种非归一化坐标下做 Wrap 或 Mirror，实际按 Clamp 处理。
     * 例如 tex2D(texSrc,-4.5f,132.5f) 请求第 -5 列。实测读到第 0 列的 4。
     * 如果真的回绕，会读到第 3067 列的 1。CPU 对照也把越界下标夹到最近一列或一行。
     * 判断实际效果可以直接测采样值。即便查询描述符仍看到 Wrap，越界读取也受 normalizedCoords 限制。
     */
    texDescr.normalizedCoords = false;
    texDescr.filterMode       = cudaFilterModeLinear;
    texDescr.addressMode[0]   = cudaAddressModeWrap;
    texDescr.addressMode[1]   = cudaAddressModeWrap;
    texDescr.readMode         = cudaReadModeElementType;

    // 返回的 cudaError_t 由 checkCudaErrors 检查。第一个参数接收纹理对象句柄，末尾 NULL 表示不另设资源视图。
    // 可以先创建对象、再上传图像，因为 texSrc 引用 a_Src。等原图写入完成后才开始采样。
    checkCudaErrors(cudaCreateTextureObject(&texSrc, &texRes, &texDescr, NULL));

    // 先生成 17 个权重，再生成原图，均为 0～15 的伪随机数。示例说明提到高斯滤波，实际用的是这组随机系数。
    // 本次 K[0..16] 为 11、5、14、5、5、3、9、9、10、13、14、13、12、0、3、5、4。
    // 种子从上一例的 200 换成 2009。两次 (782,132) 的输入碰巧都是 13，邻居和系数随之变化。
    // 不同平台的 C 标准库可能生成不同的 rand() 序列。
    srand(2009);

    for (unsigned int i = 0; i < KERNEL_LENGTH; i++) {
        h_Kernel[i] = (float)(rand() % 16);
    }

    for (unsigned int i = 0; i < imageW * imageH; i++) {
        h_Input[i] = (float)(rand() % 16);
    }

    // 将 68 字节系数复制给 GPU 常量符号 c_Kernel。之后两遍卷积都通过这个符号读同一份权重。
    setConvolutionKernel(h_Kernel);
    // 两个 0 分别为目标的水平字节偏移和垂直行偏移，复制量为整张图的字节数。这次从主机写入设备数组。
    // CUDA 13.2 对本例两处 cudaMemcpyToArray 给出弃用警告。新代码可用 cudaMemcpy2DToArray，
    // 对这里的连续源图，源行跨度和每行复制宽度均为 imageW*sizeof(float) 字节，高度则传 imageH 行。
    checkCudaErrors(cudaMemcpyToArray(a_Src, 0, 0, h_Input, imageW * imageH * sizeof(float), cudaMemcpyHostToDevice));

    printf("Running GPU rows convolution (%u identical iterations)...\n", iterations);
    checkCudaErrors(cudaDeviceSynchronize());
    sdkResetTimer(&hTimer);
    sdkStartTimer(&hTimer);

    // 10 次都从同一份原图采样，反复写 d_Output。这里的循环只用于测量横向的平均耗时。
    for (unsigned int i = 0; i < iterations; i++) {
        // 跳到 convolutionTexture.cu 的 convolutionRowsGPU，再看 convolutionRowsKernel。
        // 块 (48,11) 的线程 (14,0) 读原图第 132 行的第 774～790 列，将 864 写入 d_Output[406286]。
        convolutionRowsGPU(d_Output, a_Src, imageW, imageH, texSrc);
    }

    // 核函数可以异步提交。等这 10 次都执行完再停表，避免只计到主机提交命令的时间。
    checkCudaErrors(cudaDeviceSynchronize());
    sdkStopTimer(&hTimer);
    // 平均一次耗时仍是毫秒。打印吞吐时分子按百万像素计，分母乘 0.001 换成秒。
    gpuTime = sdkGetTimerValue(&hTimer) / (float)iterations;
    printf("Average convolutionRowsGPU() time: %f msecs; //%f Mpix/s\n",
           gpuTime,
           imageW * imageH * 1e-6 / (0.001 * gpuTime));

    // While CUDA kernels can't write to textures directly, this copy is
    // inevitable
    /*
     * 两个核函数都只通过 texSrc 读 a_Src，都通过普通指针写 d_Output。
     * 行卷积已经结束，但 864 位于 d_Output，此时同一个纹理坐标仍读到原图的 13。
     * 若跳过下方复制，即便反复调用 cudaDeviceSynchronize，列卷积也只会对原图做纵向处理。
     *
     * 在这种输入输出布局下，需要把横向结果转回列核函数能采样的资源。上方英文说明针对这个设计。
     * 纹理对象提供采样接口。若采用 Surface 写入另一份合适的数组，可以另行设计两遍之间的数据传递。
     */
    printf("Copying convolutionRowGPU() output back to the texture...\n");
    checkCudaErrors(cudaDeviceSynchronize());
    sdkResetTimer(&hTimer);
    sdkStartTimer(&hTimer);
    // 第一个参数是目标 a_Src，第四个参数是源 d_Output。DeviceToDevice 表示 18 MiB 全程留在设备内。
    // 完成后原图在 a_Src 中被覆盖，texSrc 无需重新创建。d_Output 仍保存副本，接下来可以安全覆盖。
    checkCudaErrors(
        cudaMemcpyToArray(a_Src, 0, 0, d_Output, imageW * imageH * sizeof(float), cudaMemcpyDeviceToDevice));
    checkCudaErrors(cudaDeviceSynchronize());
    sdkStopTimer(&hTimer);
    // 整个程序中这次中间图复制只有一次，所以这一段不除以 iterations。
    gpuTime = sdkGetTimerValue(&hTimer);
    printf("cudaMemcpyToArray() time: %f msecs; //%f Mpix/s\n", gpuTime, imageW * imageH * 1e-6 / (0.001 * gpuTime));

    printf("Running GPU columns convolution (%i iterations)\n", iterations);
    checkCudaErrors(cudaDeviceSynchronize());
    sdkResetTimer(&hTimer);
    sdkStartTimer(&hTimer);

    // 每次都读相同的横向结果，取第 782 列的第 124～140 行。中心已从 13 变成 864。
    // 纵向结果为 69520 + 864×10 + 63694 = 141854，写到同一个 d_Output[406286]。
    for (int i = 0; i < iterations; i++) {
        convolutionColumnsGPU(d_Output, a_Src, imageW, imageH, texSrc);
    }

    checkCudaErrors(cudaDeviceSynchronize());
    sdkStopTimer(&hTimer);
    // 课堂 T400 实测行平均 2.853 ms、复制 0.752 ms、列平均 2.792 ms。
    // 三段相加约 6.397 ms，估算一次行、一次复制、一次列的设备处理，不包括主机上传或最终回读。
    gpuTime = sdkGetTimerValue(&hTimer) / (float)iterations;
    printf("Average convolutionColumnsGPU() time: %f msecs; //%f Mpix/s\n",
           gpuTime,
           imageW * imageH * 1e-6 / (0.001 * gpuTime));

    printf("Reading back GPU results...\n");
    // 这里才把最后一遍的结果送回 CPU。用 h_OutputGPU 和独立算出的 h_OutputCPU 比较。
    checkCudaErrors(cudaMemcpy(h_OutputGPU, d_Output, imageW * imageH * sizeof(float), cudaMemcpyDeviceToHost));

    printf("Checking the results...\n");
    printf("...running convolutionRowsCPU()\n");
    // CPU 参考路径没有纹理对象。它直接在代码里限制每个邻居的整数坐标，写入 h_Buffer。
    convolutionRowsCPU(h_Buffer, h_Input, h_Kernel, imageW, imageH, KERNEL_RADIUS);

    printf("...running convolutionColumnsCPU()\n");
    // 第二遍直接把 h_Buffer 作为输入即可。与 GPU 版对照时要分清两条路径中间图各存在哪里。
    convolutionColumnsCPU(h_OutputCPU, h_Buffer, h_Kernel, imageW, imageH, KERNEL_RADIUS);

    // 相对 L2 误差为 ||CPU-GPU||₂ / ||CPU||₂。delta 累加逐点差的平方，sum 累加参考图平方。
    // 这里的 L2 表示向量范数。若通用测试允许参考图全为 0，还需另行处理分母为 0 的情况。
    double delta = 0;
    double sum   = 0;

    for (unsigned int i = 0; i < imageW * imageH; i++) {
        sum += h_OutputCPU[i] * h_OutputCPU[i];
        delta += (h_OutputGPU[i] - h_OutputCPU[i]) * (h_OutputGPU[i] - h_OutputCPU[i]);
    }

    double L2norm = sqrt(delta / sum);
    printf("Relative L2 norm: %E\n", L2norm);
    printf("Shutting down...\n");

    // 原例在此收尾。复用时要补两处资源释放，下面保留原程序以便对照。
    // ① 在最后一次采样结束后、cudaFreeArray(a_Src) 之前调用 cudaDestroyTextureObject(texSrc)。
    //    销毁句柄与释放底层数组各有自己的 API。普通指针 d_Output 则由 cudaFree 释放。
    checkCudaErrors(cudaFree(d_Output));
    checkCudaErrors(cudaFreeArray(a_Src));
    // ② h_OutputCPU 也来自 malloc，应和下面四个主机缓冲区一起 free，原例缺少 free(h_OutputCPU)。
    free(h_OutputGPU);
    free(h_Buffer);
    free(h_Input);
    free(h_Kernel);

    sdkDeleteTimer(&hTimer);

    // 程序只检查最终图。课堂另外逐点核对了两遍结果，模板路径和普通循环路径都与 CPU 一致。
    if (L2norm > 1e-6) {
        printf("Test failed!\n");
        exit(EXIT_FAILURE);
    }

    printf("Test passed\n");
    exit(EXIT_SUCCESS);
}

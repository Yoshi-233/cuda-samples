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

#include <cuda.h>
#include <helper_cuda.h>
#include <helper_image.h>

// 【像素对照】下文默认图为 teapot1024.ppm。数值来自 T400 上普通 CUDA 数组与 Event 的对照，直接运行本文件两个核函数。
// 完整外部内存和信号量流程见 cudaNvSci.cpp，交互图见同目录 cudaNvSci.html。坐标写作 (x,y)，从 0 开始。
// convert floating point rgba color to 32-bit integer
__device__ unsigned int rgbaFloatToInt(float4 rgba)
{
    // 归一化采样后各通道先限制在 [0,1]，乘 255 再转无符号整数。这里对非负数直接截去小数部分。
    rgba.x = __saturatef(rgba.x); // clamp to [0.0, 1.0]
    rgba.y = __saturatef(rgba.y);
    rgba.z = __saturatef(rgba.z);
    rgba.w = __saturatef(rgba.w);
    // R 放最低 8 位，G、B、A 依次向高位移动。在本机小端字节序上，后面按 uchar4 访问依次读到 R、G、B、A。
    // 输出像素 (512,512) 实测分量 (194,196,188,0)，打包后整数为 0x00BCC4C2。别把整数打印顺序当作字节排列。
    return ((unsigned int)(rgba.w * 255.0f) << 24) | ((unsigned int)(rgba.z * 255.0f) << 16)
         | ((unsigned int)(rgba.y * 255.0f) << 8) | ((unsigned int)(rgba.x * 255.0f));
}

////////////////////////////////////////////////////////////////////////////////
//! Rotate an image using texture lookups
//! @param outputData  output data in global memory
////////////////////////////////////////////////////////////////////////////////
// 【旋转】每个线程负责一个输出像素。反查它应该读取的输入纹理坐标，输入纹理和线性输出分开。
static __global__ void
transformKernel(unsigned int *outputData, int width, int height, float theta, cudaTextureObject_t tex)
{
    // calculate normalized texture coordinates
    // 8×8 的块中，块 (64,64) 的线程 (0,0) 负责 (512,512)。x 对应列，y 对应行。
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    // 先以图像中点为原点。例如 (640,512) 对应 (128,0)，按 theta = 0.5 弧度变换后除以宽高。
    float u  = (float)x - (float)width / 2;
    float v  = (float)y - (float)height / 2;
    float tu = u * cosf(theta) - v * sinf(theta);
    float tv = v * cosf(theta) + u * sinf(theta);

    // 除以宽高完成尺度变换。真正采样前再分别加 0.5，将中点移回归一化纹理坐标系。
    tu /= (float)width;
    tv /= (float)height;

    // read from texture and write to global memory
    // (640,512) 查 (0.609698,0.559928) 附近。输出 (0,0) 的第二个采样坐标约为 -0.178504，会按 Wrap 折回。
    // (512,512) 则查 (0.5,0.5)。在 1024×1024 纹理中，线性过滤会混合 x、y 各为 511 或 512 的四个纹素。
    // 原图 RGB 均值为 (194.25,196.5,188.5)，纹理返回归一化的 float4。经下方打包得到 (194,196,188,0)。
    float4       pix          = tex2D<float4>(tex, tu + 0.5f, tv + 0.5f);
    unsigned int pixelInt     = rgbaFloatToInt(pix);
    // 按行连续存放。中心元素下标 512×1024+512=524800，乘 4 得到距 rawBufObj 映射起点 2099200 字节。
    outputData[y * width + x] = pixelInt;
}

// 【灰度】这次是一维线程编号。通过流中的外部 Wait 后才能读到旋转结果。一个线程在原地址读完就写回。
static __global__ void rgbToGrayscaleKernel(unsigned int *rgbaImage, size_t imageWidth, size_t imageHeight)
{
    // 同一元素由块 512 的线程 512 处理。编号 512×1024+512=524800，与旋转端得到的线性下标相同。
    size_t gidX = blockDim.x * blockIdx.x + threadIdx.x;

    // 同一份 4 字节像素换一个类型来解读。指针转换不移动数据，pixArray[pixId].x、y、z 分别用作 R、G、B。
    uchar4 *pixArray = (uchar4 *)rgbaImage;

    // 默认有 1024 块、每块 1024 个线程，正好覆盖所有像素。若线程数较少且网格非空，就按总线程数跨步。
    for (int pixId = gidX; pixId < imageWidth * imageHeight; pixId += gridDim.x * blockDim.x) {
        uchar4        dataA     = pixArray[pixId];
        // 中心像素 194×0.30 + 196×0.59 + 188×0.11 = 194.52，转 unsigned char 得 194。
        unsigned char grayscale = (unsigned char)(dataA.x * 0.3 + dataA.y * 0.59 + dataA.z * 0.11);
        // 结果写成 (194,194,194,0)。这一步覆盖同一地址的彩色值，后续若还要使用彩色图需另行保存。
        uchar4        dataB     = make_uchar4(grayscale, grayscale, grayscale, 0);
        pixArray[pixId]         = dataB;
    }
}

void launchGrayScaleKernel(unsigned int *d_rgbaImage,
                           std::string   image_filename,
                           size_t        imageWidth,
                           size_t        imageHeight,
                           cudaStream_t  stream)
{
    // 这里按像素数整除 1024。非整倍数时上面的跨步循环能补尾部，但不足一整块时这里会算出 0 个块。
    int numThreadsPerBlock = 1024;
    int numOfBlocks        = (imageWidth * imageHeight) / numThreadsPerBlock;

    // 与 Wait 在同一条消费者流中。提交核函数的 CPU 线程可以先往下排队，由流保证执行顺序。
    rgbToGrayscaleKernel<<<numOfBlocks, numThreadsPerBlock, 0, stream>>>(d_rgbaImage, imageWidth, imageHeight);

    unsigned int *outputData;
    // 单独申请锁页主机数组接收最终结果。两端共用中间缓冲区，但开头的 H2D 与这里的 D2H 依然存在。
    checkCudaErrors(cudaMallocHost((void **)&outputData, sizeof(unsigned int) * imageWidth * imageHeight, 0));
    checkCudaErrors(cudaMemcpyAsync(
        outputData, d_rgbaImage, sizeof(unsigned int) * imageWidth * imageHeight, cudaMemcpyDeviceToHost, stream));
    // 这次由 CPU 等消费者流里排在前面的 Wait、灰度核函数和回拷，之后才可让文件助手读取 outputData。
    checkCudaErrors(cudaStreamSynchronize(stream));

    char outputFilename[1024];
    strcpy(outputFilename, image_filename.c_str());
    strcpy(outputFilename + image_filename.length() - 4, "_out.ppm");
    // sdkSavePPM4ub 去掉每个像素的第 4 字节，保存为三通道 PPM。默认输出名 teapot1024_out.ppm。
    sdkSavePPM4ub(outputFilename, (unsigned char *)outputData, imageWidth, imageHeight);
    printf("Wrote '%s'\n", outputFilename);

    // 文件助手已完成读取，用 cudaFreeHost 释放这片锁页内存。它与外部对象的设备映射各自独立。
    checkCudaErrors(cudaFreeHost(outputData));
}

void rotateKernel(cudaTextureObject_t &texObj,
                  const float          angle,
                  unsigned int        *d_outputData,
                  const int            imageWidth,
                  const int            imageHeight,
                  cudaStream_t         stream)
{
    // 默认启动 128×128 个块，每块 8×8 个线程。总线程数 1048576，正好覆盖 1024×1024。
    dim3 dimBlock(8, 8, 1);
    // 注意这里是向下整除且核函数没有边界判断。换成任意图像尺寸时，应同时处理网格向上取整和越界保护。
    dim3 dimGrid(imageWidth / dimBlock.x, imageHeight / dimBlock.y, 1);

    // 只提交，不在这里等待。函数返回后，旋转端会在本条流中紧跟着提交 Signal。
    transformKernel<<<dimGrid, dimBlock, 0, stream>>>(d_outputData, imageWidth, imageHeight, angle, texObj);
}

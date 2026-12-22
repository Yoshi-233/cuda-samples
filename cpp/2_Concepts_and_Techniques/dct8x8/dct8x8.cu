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

/**
**************************************************************************
* \file dct8x8.cu
* \brief Contains entry point, wrappers to host and device code and benchmark.
*
* This sample implements forward and inverse Discrete Cosine Transform to blocks
* of image pixels (of 8x8 size), as in JPEG standard. The typical work flow is
*as
* follows:
* 1. Run CPU version (Host code) and measure execution time;
* 2. Run CUDA version (Device code) and measure execution time;
* 3. Output execution timings and calculate CUDA speedup.
*/

// 阅读路线   main 找到五个入口 → WrapperGold1 看完整流程 → 两个浮点 GPU 版本 → short → main 看 PSNR。
// 同目录 dct8x8.html 可点选像素和系数。举例用原版 LoadBmpAsGray 读出的图，坐标写作 (列,行)，从 0 开始。
// 先记住 (72,208) 这个图块的左上角。三版 GPU 都把 F[1][0] 放到整图第 209 行、第 72 列。
#include "BmpUtil.h"
#include "Common.h"
#include "DCT8x8_Gold.h"

/**
 *  The number of DCT kernel calls
 */
// 这个次数只控制两个 CPU 版本和 CUDA 1 的正变换。CUDA 2 自设 100 次，short 版原地处理一次。
#define BENCHMARK_SIZE 10

/**
 *  The PSNR values over this threshold indicate images equality
 */
// 单位 dB。对 8 位灰度，PSNR > 40 相当于全图均方根误差小于 2.55 个灰度级，允许局部差异。
#define PSNR_THRESHOLD_EQUAL 40

// includes kernels
#include "dct8x8_kernel1.cuh"
#include "dct8x8_kernel2.cuh"
#include "dct8x8_kernel_quantization.cuh"
#include "dct8x8_kernel_short.cuh"

/**
**************************************************************************
*  Wrapper function for 1st gold version of DCT, quantization and IDCT
*implementations
*
* \param ImgSrc         [IN] - Source byte image plane
* \param ImgDst         [IN] - Quantized result byte image plane
* \param Stride         [IN] - Stride for both source and result planes
* \param Size           [IN] - Size of both planes
*
* \return Execution time in milliseconds
*/
// 第一讲沿这条路径读。两个指针都指向主机内存，调用者保留输入，函数填好输出并返回正变换的平均毫秒数。
float WrapperGold1(byte *ImgSrc, byte *ImgDst, int Stride, ROI Size)
{
    // allocate float buffers for DCT and other data
    // ImgF1 先放平移后的灰度，逆变换时再用来接收重建值。ImgF2 存系数，量化直接覆盖它。
    // 两块浮点图的规格相同。这里用元素数寻址，默认 StrideF=512，每行占 2048 字节。
    int    StrideF;
    float *ImgF1 = MallocPlaneFloat(Size.width, Size.height, &StrideF);
    float *ImgF2 = MallocPlaneFloat(Size.width, Size.height, &StrideF);

    // convert source image to float representation
    // 先把 byte 转成 float，减去 128 后范围为 −128～127，避免在无符号字节里表示负数。
    // 例如 (72,209) 从 254 变成 126。对全块减同一个常数，理想 DCT 只有直流项会变。
    CopyByte2Float(ImgSrc, Stride, ImgF1, StrideF, Size);
    AddFloatPlane(-128.0f, ImgF1, StrideF, Size);

    // create and start CUDA timer
    StopWatchInterface *timerGold = 0;
    sdkCreateTimer(&timerGold);
    sdkResetTimer(&timerGold);

    // perform block-wise DCT processing and benchmarking
    // 每次读取相同的 ImgF1，重新写入 ImgF2，重复 10 次用于计时。详见 DCT8x8_Gold.cpp。
    for (int i = 0; i < BENCHMARK_SIZE; i++) {
        sdkStartTimer(&timerGold);
        computeDCT8x8Gold1(ImgF1, ImgF2, StrideF, Size);
        sdkStopTimer(&timerGold);
    }

    // stop and destroy CUDA timer
    float TimerGoldSpan = sdkGetAverageTimerValue(&timerGold);
    sdkDeleteTimer(&timerGold);

    // perform quantization
    // 对最后一次的系数做一遍量化并乘回步长。F[1][0] 约 24.8248，步长 33，取整得到 1，写回 33。
    quantizeGoldFloat(ImgF2, StrideF, Size);

    // perform block-wise IDCT processing
    // 逆变换把 64 个图案的贡献叠加回 64 个像素。量化时被舍掉的尾数和归零的细节已无法恢复。
    computeIDCT8x8Gold1(ImgF2, ImgF1, StrideF, Size);

    // convert image back to byte representation
    // 加回 128 再取整、限幅。左下角 (72,215) 原来是 242，这里约 246.27844，存成 246。
    AddFloatPlane(128.0f, ImgF1, StrideF, Size);
    CopyFloat2Byte(ImgF1, StrideF, ImgDst, Stride, Size);

    // free float buffers
    // 释放的是这次调用内部的两张浮点图。外面的字节输入、输出仍由 main 保存和比较。
    FreePlane(ImgF1);
    FreePlane(ImgF2);

    // return time taken by the operation
    return TimerGoldSpan;
}

/**
**************************************************************************
*  Wrapper function for 2nd gold version of DCT, quantization and IDCT
*implementations
*
* \param ImgSrc         [IN] - Source byte image plane
* \param ImgDst         [IN] - Quantized result byte image plane
* \param Stride         [IN] - Stride for both source and result planes
* \param Size           [IN] - Size of both planes
*
* \return Execution time in milliseconds
*/
// Gold 2 仍是 CPU 参考。与 Gold 1 的主要区别藏在一维变换里，行与列共用一套和差计算。
float WrapperGold2(byte *ImgSrc, byte *ImgDst, int Stride, ROI Size)
{
    // allocate float buffers for DCT and other data
    int    StrideF;
    float *ImgF1 = MallocPlaneFloat(Size.width, Size.height, &StrideF);
    float *ImgF2 = MallocPlaneFloat(Size.width, Size.height, &StrideF);

    // convert source image to float representation
    CopyByte2Float(ImgSrc, Stride, ImgF1, StrideF, Size);
    AddFloatPlane(-128.0f, ImgF1, StrideF, Size);

    // create and start CUDA timer
    StopWatchInterface *timerGold = 0;
    sdkCreateTimer(&timerGold);
    sdkResetTimer(&timerGold);

    // perform block-wise DCT processing and benchmarking
    for (int i = 0; i < BENCHMARK_SIZE; i++) {
        sdkStartTimer(&timerGold);
        // 先按行处理，再按列原地更新结果。对照 CUDA 2 时跟踪同一行或列的 8 个数即可。
        computeDCT8x8Gold2(ImgF1, ImgF2, StrideF, Size);
        sdkStopTimer(&timerGold);
    }

    // stop and destroy CUDA timer
    float TimerGoldSpan = sdkGetAverageTimerValue(&timerGold);
    sdkDeleteTimer(&timerGold);

    // perform quantization
    // 两个 CPU 版本共用同一张 Q_GOLD 表。main 还会拿这份重建图和 GPU 定点版比较。
    quantizeGoldFloat(ImgF2, StrideF, Size);

    // perform block-wise IDCT processing
    computeIDCT8x8Gold2(ImgF2, ImgF1, StrideF, Size);

    // convert image back to byte representation
    AddFloatPlane(128.0f, ImgF1, StrideF, Size);
    CopyFloat2Byte(ImgF1, StrideF, ImgDst, Stride, Size);

    // free float buffers
    FreePlane(ImgF1);
    FreePlane(ImgF2);

    // return time taken by the operation
    return TimerGoldSpan;
}

/**
**************************************************************************
*  Wrapper function for 1st CUDA version of DCT, quantization and IDCT
*implementations
*
* \param ImgSrc         [IN] - Source byte image plane
* \param ImgDst         [IN] - Quantized result byte image plane
* \param Stride         [IN] - Stride for both source and result planes
* \param Size           [IN] - Size of both planes
*
* \return Execution time in milliseconds
*/
// 第二讲先看 CUDA 1。输入通过纹理对象读取，输出通过带行跨度的指针写入。
float WrapperCUDA1(byte *ImgSrc, byte *ImgDst, int Stride, ROI Size)
{
    // prepare channel format descriptor for passing texture into kernels
    // 一个纹素对应一个 float。描述符只说明格式，真正的存储由下面的 cudaMallocArray 分配。
    cudaChannelFormatDesc floattex = cudaCreateChannelDesc<float>();

    // allocate device memory
    cudaArray *Src;
    float     *Dst;
    size_t     DstStride;
    // cudaMallocArray 的宽度按元素数传入，cudaMallocPitch 的请求宽度与返回跨度都以字节计。
    // 本机每行 512 个 float，返回 2048 字节。除以 4 后传给内核做 Dst[行号 × DstStride + 列号]。
    checkCudaErrors(cudaMallocArray(&Src, &floattex, Size.width, Size.height));
    checkCudaErrors(cudaMallocPitch((void **)(&Dst), &DstStride, Size.width * sizeof(float), Size.height));
    DstStride /= sizeof(float);

    // convert source image to float representation
    int    ImgSrcFStride;
    float *ImgSrcF = MallocPlaneFloat(Size.width, Size.height, &ImgSrcFStride);
    CopyByte2Float(ImgSrc, Stride, ImgSrcF, ImgSrcFStride, Size);
    AddFloatPlane(-128.0f, ImgSrcF, ImgSrcFStride, Size);

    // copy from host memory to device
    // 前两个 0 是目标数组的横向字节偏移和纵向行偏移。源跨度包含填充，有效行宽只含像素。
    // 复制 512 行，每行 2048 字节。此时 Src 已经装入 CPU 上减过 128 的灰度。
    checkCudaErrors(cudaMemcpy2DToArray(Src,
                                        0,
                                        0,
                                        ImgSrcF,
                                        ImgSrcFStride * sizeof(float),
                                        Size.width * sizeof(float),
                                        Size.height,
                                        cudaMemcpyHostToDevice));

    // setup execution parameters
    // threads=(8,8)，grid=(64,64)。每块两个 warp，64 个线程各负责一个最终系数。
    dim3 threads(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid(Size.width / BLOCK_SIZE, Size.height / BLOCK_SIZE);

    // create and start CUDA timer
    StopWatchInterface *timerCUDA = 0;
    sdkCreateTimer(&timerCUDA);
    sdkResetTimer(&timerCUDA);

    // execute DCT kernel and benchmark
    cudaTextureObject_t TexSrc;
    cudaResourceDesc    texRes;
    memset(&texRes, 0, sizeof(cudaResourceDesc));

    // TexSrc 记住对 Src 的绑定。换一组数据只需更新这个数组，后面的 IDCT 仍能沿用同一个句柄。
    texRes.resType         = cudaResourceTypeArray;
    texRes.res.array.array = Src;

    cudaTextureDesc texDescr;
    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    // 非归一化坐标用像素作单位。虽然开启线性过滤，内核用 (x+0.5,y+0.5) 对准纹素中心。
    // 完整图块的读取都在图内，计算不依赖 Wrap。非归一化坐标下超界寻址按 Clamp 处理。
    texDescr.normalizedCoords = false;
    texDescr.filterMode       = cudaFilterModeLinear;
    texDescr.addressMode[0]   = cudaAddressModeWrap;
    texDescr.addressMode[1]   = cudaAddressModeWrap;
    texDescr.readMode         = cudaReadModeElementType;

    checkCudaErrors(cudaCreateTextureObject(&TexSrc, &texRes, &texDescr, NULL));

    // 用主机计时器包住每次启动和 cudaDeviceSynchronize。CPU 等 GPU 执行完这次任务才停止计时。
    // 这组数字包含每次启动、等待的开销。与后面批量提交的 CUDA 2 对比时要把计时方式也考虑进去。
    for (int i = 0; i < BENCHMARK_SIZE; i++) {
        sdkStartTimer(&timerCUDA);
        // 这两个 0 是图块坐标偏移 OffsetXBlocks、OffsetYBlocks，和 <<<...>>> 中的共享内存配置无关。
        CUDAkernel1DCT<<<grid, threads>>>(Dst, (int)DstStride, 0, 0, TexSrc);
        checkCudaErrors(cudaDeviceSynchronize());
        sdkStopTimer(&timerCUDA);
    }

    getLastCudaError("Kernel execution failed");

    // finalize CUDA timer
    float TimerCUDASpan = sdkGetAverageTimerValue(&timerCUDA);
    sdkDeleteTimer(&timerCUDA);

    // execute Quantization kernel
    // 量化是另一次启动，此时 Dst 内放的是正变换系数。每个线程原地处理一项，布局仍用 (8,8)。
    CUDAkernelQuantizationFloat<<<grid, threads>>>(Dst, (int)DstStride);
    getLastCudaError("Kernel execution failed");

    // copy quantized coefficients from host memory to device array
    // 看最后一个参数可知实际方向是设备到设备。这里的中间复制和 convolutionTexture 一样。
    // 纹理读的是 Src，量化修改的是 Dst。仅仅等 GPU 完成不会让两份存储内容自动相同。
    // 默认流中的量化、复制和逆变换依次执行，拷入新系数后同一个 TexSrc 就能供 IDCT 采样。
    checkCudaErrors(cudaMemcpy2DToArray(
        Src, 0, 0, Dst, DstStride * sizeof(float), Size.width * sizeof(float), Size.height, cudaMemcpyDeviceToDevice));

    // execute IDCT kernel
    CUDAkernel1IDCT<<<grid, threads>>>(Dst, (int)DstStride, 0, 0, TexSrc);
    getLastCudaError("Kernel execution failed");

    // copy quantized image block to host
    // 这里复制的是逆变换后的浮点灰度，尚未加回 128。CPU 可复用最初上传输入的 ImgSrcF。
    checkCudaErrors(cudaMemcpy2D(ImgSrcF,
                                 ImgSrcFStride * sizeof(float),
                                 Dst,
                                 DstStride * sizeof(float),
                                 Size.width * sizeof(float),
                                 Size.height,
                                 cudaMemcpyDeviceToHost));

    // convert image back to byte representation
    AddFloatPlane(128.0f, ImgSrcF, ImgSrcFStride, Size);
    CopyFloat2Byte(ImgSrcF, ImgSrcFStride, ImgDst, Stride, Size);

    // clean up memory
    // 读回完成后先销毁纹理对象，再释放它绑定的数组。cudaFree 单独释放 Dst，FreePlane 释放主机图。
    checkCudaErrors(cudaDestroyTextureObject(TexSrc));
    checkCudaErrors(cudaFreeArray(Src));
    checkCudaErrors(cudaFree(Dst));
    FreePlane(ImgSrcF);

    // return time taken by the operation
    return TimerCUDASpan;
}

/**
**************************************************************************
*  Wrapper function for 2nd CUDA version of DCT, quantization and IDCT
*implementations
*
* \param ImgSrc         [IN] - Source byte image plane
* \param ImgDst         [IN] - Quantized result byte image plane
* \param Stride         [IN] - Stride for both source and result planes
* \param Size           [IN] - Size of both planes
*
* \return Execution time in milliseconds
*/

// CUDA 2 改用两块带行跨度的线性显存。每个线程执行完整的 8 点一维变换，再用共享内存交换中间值。
float WrapperCUDA2(byte *ImgSrc, byte *ImgDst, int Stride, ROI Size)
{
    // allocate host buffers for DCT and other data
    int    StrideF;
    float *ImgF1 = MallocPlaneFloat(Size.width, Size.height, &StrideF);

    // convert source image to float representation
    CopyByte2Float(ImgSrc, Stride, ImgF1, StrideF, Size);
    AddFloatPlane(-128.0f, ImgF1, StrideF, Size);

    // allocate device memory
    float *src, *dst;
    size_t DeviceStride;
    // 此处用同一个变量接收两次分配的 pitch，后续按两者相同处理。本机实测均为 2048 字节。
    // 若推广到不同尺寸或类型的两张图，应各自保存和使用返回的 pitch。
    checkCudaErrors(cudaMallocPitch((void **)&src, &DeviceStride, Size.width * sizeof(float), Size.height));
    checkCudaErrors(cudaMallocPitch((void **)&dst, &DeviceStride, Size.width * sizeof(float), Size.height));
    DeviceStride /= sizeof(float);

    // copy from host memory to device
    checkCudaErrors(cudaMemcpy2D(src,
                                 DeviceStride * sizeof(float),
                                 ImgF1,
                                 StrideF * sizeof(float),
                                 Size.width * sizeof(float),
                                 Size.height,
                                 cudaMemcpyHostToDevice));

    // create and start CUDA timer
    StopWatchInterface *timerCUDA = 0;
    sdkCreateTimer(&timerCUDA);

    // setup execution parameters
    // 一个 block 覆盖 32 列、16 行，即横向 4 块、纵向 2 块，每个小图块仍独立做 8×8 DCT。
    // grid=(16,32)，threads=(8,4,2)。每块还是 64 个线程，但现在每个线程最终写回 8 个数。
    dim3 GridFullWarps(Size.width / KER2_BLOCK_WIDTH, Size.height / KER2_BLOCK_HEIGHT, 1);
    dim3 ThreadsFullWarps(8, KER2_BLOCK_WIDTH / 8, KER2_BLOCK_HEIGHT / 8);

    // perform block-wise DCT processing and benchmarking
    const int numIterations = 100;

    // i=−1 先预热。i=0 时等预热结束并开始计时，接着提交 i=0～99，循环外只等一次。
    // 正变换读 src、写 dst，每次都有原始输入。量化和逆变换都不在这个计时区间内。
    for (int i = -1; i < numIterations; i++) {
        if (i == 0) {
            checkCudaErrors(cudaDeviceSynchronize());
            sdkResetTimer(&timerCUDA);
            sdkStartTimer(&timerCUDA);
        }

        CUDAkernel2DCT<<<GridFullWarps, ThreadsFullWarps>>>(dst, src, (int)DeviceStride);
        getLastCudaError("Kernel execution failed");
    }

    checkCudaErrors(cudaDeviceSynchronize());
    sdkStopTimer(&timerCUDA);

    // finalize timing of CUDA Kernels
    // 用总毫秒数除以 100 得单次平均。下一行把图像像素数换成百万像素，平均时间换成秒。
    float avgTime = (float)sdkGetTimerValue(&timerCUDA) / (float)numIterations;
    sdkDeleteTimer(&timerCUDA);
    printf("%f MPix/s //%f ms\n", (1E-6 * (float)Size.width * (float)Size.height) / (1E-3 * avgTime), avgTime);

    // setup execution parameters for quantization
    // 量化时每个线程只需一个系数，重新切到 8×8 线程和 64×64 网格。两种浮点实现共用该核函数。
    dim3 ThreadsSmallBlocks(BLOCK_SIZE, BLOCK_SIZE);
    dim3 GridSmallBlocks(Size.width / BLOCK_SIZE, Size.height / BLOCK_SIZE);

    // execute Quantization kernel
    CUDAkernelQuantizationFloat<<<GridSmallBlocks, ThreadsSmallBlocks>>>(dst, (int)DeviceStride);
    getLastCudaError("Kernel execution failed");

    // perform block-wise IDCT processing
    // 正向调用 (dst,src)，这里换成 (src,dst)。第一个形参接收输出，第二个提供输入。
    // 量化后的 dst 直接供逆变换读取，原始 src 已用完，可用来装重建灰度，省去一次图内复制。
    CUDAkernel2IDCT<<<GridFullWarps, ThreadsFullWarps>>>(src, dst, (int)DeviceStride);
    checkCudaErrors(cudaDeviceSynchronize());
    getLastCudaError("Kernel execution failed");

    // 因为 IDCT 的输出是 src，这里取回 src。写完调用者的字节图后释放两块显存和临时浮点图。
    // copy quantized image block to host
    checkCudaErrors(cudaMemcpy2D(ImgF1,
                                 StrideF * sizeof(float),
                                 src,
                                 DeviceStride * sizeof(float),
                                 Size.width * sizeof(float),
                                 Size.height,
                                 cudaMemcpyDeviceToHost));

    // convert image back to byte representation
    AddFloatPlane(128.0f, ImgF1, StrideF, Size);
    CopyFloat2Byte(ImgF1, StrideF, ImgDst, Stride, Size);

    // clean up memory
    checkCudaErrors(cudaFree(dst));
    checkCudaErrors(cudaFree(src));
    FreePlane(ImgF1);

    // return time taken by the operation
    return avgTime;
}

/**
**************************************************************************
*  Wrapper function for short CUDA version of DCT, quantization and IDCT
*implementations
*
* \param ImgSrc         [IN] - Source byte image plane
* \param ImgDst         [IN] - Quantized result byte image plane
* \param Stride         [IN] - Stride for both source and result planes
* \param Size           [IN] - Size of both planes
*
* \return Execution time in milliseconds
*/
// 第三讲看定点运算。像素和系数用有符号 16 位整数存储，中间计算主要用 int。不要按 FP16 解读。
float WrapperCUDAshort(byte *ImgSrc, byte *ImgDst, int Stride, ROI Size)
{
    // allocate host buffers for DCT and other data
    int    StrideS;
    short *ImgS1 = MallocPlaneShort(Size.width, Size.height, &StrideS);

    // convert source image to short representation centered at 128
    for (int i = 0; i < Size.height; i++) {
        for (int j = 0; j < Size.width; j++) {
            // 先扩展再减，结果在 −128～127 之间。整张主机图从 float 换到 short 后有效字节数减半。
            ImgS1[i * StrideS + j] = (short)ImgSrc[i * Stride + j] - 128;
        }
    }

    // allocate device memory
    short *SrcDst;
    size_t DeviceStride;
    // 三个核函数先后更新同一个 SrcDst。每块读写独立区域，变换前先装入共享内存，原地覆盖不会破坏邻块输入。
    // 本机 pitch=1024 字节。除以 sizeof(short) 后每行 512 个元素，给 cudaMemcpy2D 时再乘回字节。
    checkCudaErrors(cudaMallocPitch((void **)(&SrcDst), &DeviceStride, Size.width * sizeof(short), Size.height));
    DeviceStride /= sizeof(short);

    // copy from host memory to device
    checkCudaErrors(cudaMemcpy2D(SrcDst,
                                 DeviceStride * sizeof(short),
                                 ImgS1,
                                 StrideS * sizeof(short),
                                 Size.width * sizeof(short),
                                 Size.height,
                                 cudaMemcpyHostToDevice));

    // create and start CUDA timer
    StopWatchInterface *timerLibJpeg = 0;
    sdkCreateTimer(&timerLibJpeg);
    sdkResetTimer(&timerLibJpeg);

    // setup execution parameters
    // grid=(16,16)，threads=(8,4,4)。一个线程块有 128 个线程，覆盖 32×32 的区域，内含 16 个图块。
    dim3 GridShort(Size.width / KERS_BLOCK_WIDTH, Size.height / KERS_BLOCK_HEIGHT, 1);
    dim3 ThreadsShort(8, KERS_BLOCK_WIDTH / 8, KERS_BLOCK_HEIGHT / 8);

    // perform block-wise DCT processing and benchmarking
    // 这里只执行一次正向 DCT。原地运算结束后 SrcDst 已变成系数，直接重复启动会对系数再做变换。
    // 若测多轮吞吐量，每次都要准备相同的原输入，并把重置输入的开销放在计时区间外。
    sdkStartTimer(&timerLibJpeg);
    CUDAkernelShortDCT<<<GridShort, ThreadsShort>>>(SrcDst, (int)DeviceStride);
    checkCudaErrors(cudaDeviceSynchronize());
    sdkStopTimer(&timerLibJpeg);
    getLastCudaError("Kernel execution failed");

    // stop and destroy CUDA timer
    float TimerLibJpegSpan16b = sdkGetAverageTimerValue(&timerLibJpeg);
    sdkDeleteTimer(&timerLibJpeg);

    // setup execution parameters for quantization
    // 切回每块 8×8 个线程做量化。F[1][0] 在 short 版为 24，步长 33，最终也写回 33。
    dim3 ThreadsSmallBlocks(BLOCK_SIZE, BLOCK_SIZE);
    dim3 GridSmallBlocks(Size.width / BLOCK_SIZE, Size.height / BLOCK_SIZE);

    // execute Quantization kernel
    CUDAkernelQuantizationShort<<<GridSmallBlocks, ThreadsSmallBlocks>>>(SrcDst, (int)DeviceStride);
    getLastCudaError("Kernel execution failed");

    // perform block-wise IDCT processing
    // 默认流保证前面的量化先完成。逆变换也在 SrcDst 中原地处理，先按列、再按行还原。
    CUDAkernelShortIDCT<<<GridShort, ThreadsShort>>>(SrcDst, (int)DeviceStride);
    checkCudaErrors(cudaDeviceSynchronize());
    getLastCudaError("Kernel execution failed");

    // copy quantized image block to host
    checkCudaErrors(cudaMemcpy2D(ImgS1,
                                 StrideS * sizeof(short),
                                 SrcDst,
                                 DeviceStride * sizeof(short),
                                 Size.width * sizeof(short),
                                 Size.height,
                                 cudaMemcpyDeviceToHost));

    // convert image back to byte representation
    // short 结果已在设备端取整。加回 128 后要限制在 0～255，避免越界值转成 byte 后回绕。
    // 例如 (72,209) 还原成 129，129+128=257，最后写 255。左下角 (72,215) 为 118+128=246。
    for (int i = 0; i < Size.height; i++) {
        for (int j = 0; j < Size.width; j++) {
            ImgDst[i * Stride + j] = clamp_0_255(ImgS1[i * StrideS + j] + 128);
        }
    }

    // free float buffers
    // 实际释放的是 short 类型的两张图，SrcDst 在 GPU，ImgS1 在 CPU。ImgDst 留给 main。
    checkCudaErrors(cudaFree(SrcDst));
    FreePlane(ImgS1);

    // return time taken by the operation
    return TimerLibJpegSpan16b;
}

/**
**************************************************************************
*  Program entry point
*
* \param argc       [IN] - Number of command-line arguments
* \param argv       [IN] - Array of command-line arguments
*
* \return Status code
*/

// 从这里看全局。五种算法分别读取同一份 ImgSrc，各自完成正变换、量化与反量化、逆变换。
// 每个版本都独立生成一张重建图。示例没有把非零系数继续编码成 JPEG 文件。
int main(int argc, char **argv)
{
    //
    // Sample initialization
    //
    printf("%s Starting...\n\n", argv[0]);

    // initialize CUDA
    findCudaDevice(argc, (const char **)argv);

    // source and results image filenames
    // 默认输入来自 data/teapot512.bmp，结果用相对文件名写到程序当前工作目录。
    char SampleImageFname[]             = "teapot512.bmp";
    char SampleImageFnameResGold1[]     = "teapot512_gold1.bmp";
    char SampleImageFnameResGold2[]     = "teapot512_gold2.bmp";
    char SampleImageFnameResCUDA1[]     = "teapot512_cuda1.bmp";
    char SampleImageFnameResCUDA2[]     = "teapot512_cuda2.bmp";
    char SampleImageFnameResCUDAshort[] = "teapot512_cuda_short.bmp";

    char *pSampleImageFpath = sdkFindFilePath(SampleImageFname, argv[0]);

    if (pSampleImageFpath == NULL) {
        printf("dct8x8 could not locate Sample Image <%s>\nExiting...\n", pSampleImageFpath);
        exit(EXIT_FAILURE);
    }

    // preload image (acquire dimensions)
    int ImgWidth, ImgHeight;
    ROI ImgSize;
    // 第一次打开只为检查格式和读取尺寸。ImgSize.width 是列数，height 是行数，默认均为 512。
    int res        = PreLoadBmp(pSampleImageFpath, &ImgWidth, &ImgHeight);
    ImgSize.width  = ImgWidth;
    ImgSize.height = ImgHeight;

    // CONSOLE INFORMATION: saying hello to user
    printf("CUDA sample DCT/IDCT implementation\n");
    printf("===================================\n");
    printf("Loading test image: %s... ", SampleImageFname);

    if (res) {
        printf("\nError: Image file not found or invalid!\n");
        exit(EXIT_FAILURE);
        return 1;
    }

    // check image dimensions are multiples of BLOCK_SIZE
    // 这里检查 8×8 图块能否完整覆盖图像。还要看后面 CUDA 2 和 short 的网格用整数除法。
    // 两者分别按 32×16 和 32×32 划分，没为尾部单独补块。用五种实现对照时选宽高都是 32 的倍数。
    if (ImgWidth % BLOCK_SIZE != 0 || ImgHeight % BLOCK_SIZE != 0) {
        printf("\nError: Input image dimensions must be multiples of 8!\n");
        exit(EXIT_FAILURE);
        return 1;
    }

    printf("[%d x %d]... ", ImgWidth, ImgHeight);

    // allocate image buffers
    int   ImgStride;
    // 这六块主机内存规格一致，一张输入加五张输出。ImgStride 是包含行末填充的步长。
    byte *ImgSrc          = MallocPlaneByte(ImgWidth, ImgHeight, &ImgStride);
    byte *ImgDstGold1     = MallocPlaneByte(ImgWidth, ImgHeight, &ImgStride);
    byte *ImgDstGold2     = MallocPlaneByte(ImgWidth, ImgHeight, &ImgStride);
    byte *ImgDstCUDA1     = MallocPlaneByte(ImgWidth, ImgHeight, &ImgStride);
    byte *ImgDstCUDA2     = MallocPlaneByte(ImgWidth, ImgHeight, &ImgStride);
    byte *ImgDstCUDAshort = MallocPlaneByte(ImgWidth, ImgHeight, &ImgStride);

    // load sample image
    // 所有数值例子都基于这里实际读到的 ImgSrc。随附 BMP 的像素起点与固定结构体长度有差异，
    // 对应原因见 BmpUtil.cpp。所有实现共享同一输入，彼此比较无法检查输入是否正确解码。
    LoadBmpAsGray(pSampleImageFpath, ImgStride, ImgSize, ImgSrc);

    //
    // RUNNING WRAPPERS
    //

    // compute Gold 1 version of DCT/quantization/IDCT
    printf("Success\nRunning Gold 1 (CPU) version... ");
    // 第一对看 Gold 1 与 CUDA 1 的逐项矩阵乘法。Gold 2 的快速一维变换是另两种 GPU 实现的参考。
    float TimeGold1 = WrapperGold1(ImgSrc, ImgDstGold1, ImgStride, ImgSize);

    // compute Gold 2 version of DCT/quantization/IDCT
    printf("Success\nRunning Gold 2 (CPU) version... ");
    float TimeGold2 = WrapperGold2(ImgSrc, ImgDstGold2, ImgStride, ImgSize);

    // compute CUDA 1 version of DCT/quantization/IDCT
    printf("Success\nRunning CUDA 1 (GPU) version... ");
    float TimeCUDA1 = WrapperCUDA1(ImgSrc, ImgDstCUDA1, ImgStride, ImgSize);

    // compute CUDA 2 version of DCT/quantization/IDCT
    printf("Success\nRunning CUDA 2 (GPU) version... ");
    float TimeCUDA2 = WrapperCUDA2(ImgSrc, ImgDstCUDA2, ImgStride, ImgSize);

    // compute CUDA short version of DCT/quantization/IDCT
    printf("Success\nRunning CUDA short (GPU) version... ");
    float TimeCUDAshort = WrapperCUDAshort(ImgSrc, ImgDstCUDAshort, ImgStride, ImgSize);
    //
    // Execution statistics, result saving and validation
    //

    // 到这里五张输出都已加回 128 并限幅。下面另存为 BMP，校验直接使用内存中这些字节图。
    // dump result of Gold 1 processing
    printf("Success\nDumping result to %s... ", SampleImageFnameResGold1);
    DumpBmpAsGray(SampleImageFnameResGold1, ImgDstGold1, ImgStride, ImgSize);

    // dump result of Gold 2 processing
    printf("Success\nDumping result to %s... ", SampleImageFnameResGold2);
    DumpBmpAsGray(SampleImageFnameResGold2, ImgDstGold2, ImgStride, ImgSize);

    // dump result of CUDA 1 processing
    printf("Success\nDumping result to %s... ", SampleImageFnameResCUDA1);
    DumpBmpAsGray(SampleImageFnameResCUDA1, ImgDstCUDA1, ImgStride, ImgSize);

    // dump result of CUDA 2 processing
    printf("Success\nDumping result to %s... ", SampleImageFnameResCUDA2);
    DumpBmpAsGray(SampleImageFnameResCUDA2, ImgDstCUDA2, ImgStride, ImgSize);

    // dump result of CUDA short processing
    printf("Success\nDumping result to %s... ", SampleImageFnameResCUDAshort);
    DumpBmpAsGray(SampleImageFnameResCUDAshort, ImgDstCUDAshort, ImgStride, ImgSize);
    // print speed info
    printf("Success\n");

    // 各 Wrapper 返回的是正变换的计时。比较整条图像处理流程时还需另计拷贝、量化、逆变换等开销。
    printf("Processing time (CUDA 1)    : %f ms \n", TimeCUDA1);
    printf("Processing time (CUDA 2)    : %f ms \n", TimeCUDA2);
    printf("Processing time (CUDA short): %f ms \n", TimeCUDAshort);

    // calculate PSNR between each pair of images
    // 第一组用输入对重建图，能看到量化等步骤带来的总损失。原图对 short 约 32.50 dB，只打印。
    float PSNR_Src_DstGold1        = CalculatePSNR(ImgSrc, ImgDstGold1, ImgStride, ImgSize);
    float PSNR_Src_DstGold2        = CalculatePSNR(ImgSrc, ImgDstGold2, ImgStride, ImgSize);
    float PSNR_Src_DstCUDA1        = CalculatePSNR(ImgSrc, ImgDstCUDA1, ImgStride, ImgSize);
    float PSNR_Src_DstCUDA2        = CalculatePSNR(ImgSrc, ImgDstCUDA2, ImgStride, ImgSize);
    float PSNR_Src_DstCUDAshort    = CalculatePSNR(ImgSrc, ImgDstCUDAshort, ImgStride, ImgSize);
    // 第二组用 CPU 重建图对 GPU 重建图，检查算法实现的差异。三项参考依次是 Gold 1、Gold 2、Gold 2。
    float PSNR_DstGold1_DstCUDA1   = CalculatePSNR(ImgDstGold1, ImgDstCUDA1, ImgStride, ImgSize);
    float PSNR_DstGold2_DstCUDA2   = CalculatePSNR(ImgDstGold2, ImgDstCUDA2, ImgStride, ImgSize);
    float PSNR_DstGold2_DstCUDA16b = CalculatePSNR(ImgDstGold2, ImgDstCUDAshort, ImgStride, ImgSize);

    printf("PSNR Original    <---> CPU(Gold 1)    : %f\n", PSNR_Src_DstGold1);
    printf("PSNR Original    <---> CPU(Gold 2)    : %f\n", PSNR_Src_DstGold2);
    printf("PSNR Original    <---> GPU(CUDA 1)    : %f\n", PSNR_Src_DstCUDA1);
    printf("PSNR Original    <---> GPU(CUDA 2)    : %f\n", PSNR_Src_DstCUDA2);
    printf("PSNR Original    <---> GPU(CUDA short): %f\n", PSNR_Src_DstCUDAshort);
    printf("PSNR CPU(Gold 1) <---> GPU(CUDA 1)    : %f\n", PSNR_DstGold1_DstCUDA1);
    printf("PSNR CPU(Gold 2) <---> GPU(CUDA 2)    : %f\n", PSNR_DstGold2_DstCUDA2);
    printf("PSNR CPU(Gold 2) <---> GPU(CUDA short): %f\n", PSNR_DstGold2_DstCUDA16b);

    // 三项都要严格大于 40 dB。T400 上实测依次约 62.85、66.98、40.96 dB，三项通过。
    // Gold 2 与 short 有 142441 个像素值不同，均方根误差约 2.28，因此全图达标不代表每个像素相等。
    bool bTestResult = (PSNR_DstGold1_DstCUDA1 > PSNR_THRESHOLD_EQUAL && PSNR_DstGold2_DstCUDA2 > PSNR_THRESHOLD_EQUAL
                        && PSNR_DstGold2_DstCUDA16b > PSNR_THRESHOLD_EQUAL);

    //
    // Finalization
    //

    // release byte planes
    // 所有分数已由主机计算完毕，此时才释放共同输入及五张重建图。
    FreePlane(ImgSrc);
    FreePlane(ImgDstGold1);
    FreePlane(ImgDstGold2);
    FreePlane(ImgDstCUDA1);
    FreePlane(ImgDstCUDA2);
    FreePlane(ImgDstCUDAshort);

    // finalize
    printf("\nTest Summary...\n");

    if (!bTestResult) {
        printf("Test failed!\n");
        exit(EXIT_FAILURE);
    }

    printf("Test passed\n");
    exit(EXIT_SUCCESS);
}

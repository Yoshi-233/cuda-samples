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
  This sample has two kernels, one doing the rendering every frame, and
  another one used to generate the mip map levels at startup.

  For rendering we use a "virtual" texturing approach, where one 2d texture
  stores pointers to the actual textures used. This can be achieved by the
  new cudaTextureObject introduced in CUDA 5.0 and requiring sm3+ hardware.

  The mipmap generation kernel uses cudaSurfaceObject and cudaTextureObject
  passed as kernel arguments to compute the higher mip map level based on
  the lower.
*/

#ifndef _BINDLESSTEXTURE_KERNEL_CU_
#define _BINDLESSTEXTURE_KERNEL_CU_

#include <helper_cuda.h>
#include <helper_math.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "bindlessTexture.h"

// 建议先读 d_render 的两次采样，然后逆着找数据来源。renderAtlasImage 提交核函数，randomizeAtlas
// 填映射表，initAtlasAndImages 建立纹理，generateMipMaps 逐层调用 d_mipmap。配合 bindlessTexture.html
// 可换表、选像素、观察 LOD。下标均从 0 开始，(x,y) 表示 (列,行)，二维数组则写成 [行][列]。
// set this to just see the mipmap chain of first image
// #define SHOW_MIPMAPS

// local references to resources

// 这些变量位于主机端。contentImages 中有 3 份内容图描述，atlasImage 描述 1 张 4 × 4 的索引表。
// 表项存纹理对象的句柄。kernel 只接收表的纹理句柄，就能在设备上间接选择另一张纹理。
// 例如光线追踪时，同一 warp 的光线可能命中不同材质，各线程可按命中结果选取不同的颜色纹理。
// 本例没有做缺页处理或按需加载。三张原图及其各个分辨率的层级在绘制前都已准备好。
Image              atlasImage;
std::vector<Image> contentImages;
float              highestLod = 1.0f;

#ifndef MAX
#define MAX(a, b) ((a > b) ? a : b)
#endif

//////////////////////////////////////////////////////////////////////////

// 【句柄写入】CPU 在 randomizeAtlas 中调用。把 64 位不透明句柄拆为 uint2，x 是低 32 位，y 是高 32 位。
// 用 0x12345678ABCDEF01 演算，得到 (0xABCDEF01, 0x12345678)。这个数只用来演示拆位。
// 无需也不应从句柄里推算图像显存地址。像素的存储和采样规则都由纹理对象关联的资源与描述决定。
__host__ __device__ __inline__ uint2 encodeTextureObject(cudaTextureObject_t obj)
{
    return make_uint2((uint)(obj & 0xFFFFFFFF), (uint)(obj >> 32));
}

// 【句柄读回】GPU 在 d_render 中调用。先把高半部提升到 64 位，再左移 32 位并与低半部按位或。
// 不能直接在 32 位 obj.y 上左移 32 位。编码和解码保存原始位，整个过程没有浮点归一化或插值。
__host__ __device__ __inline__ cudaTextureObject_t decodeTextureObject(uint2 obj)
{
    return (((cudaTextureObject_t)obj.x) | ((cudaTextureObject_t)obj.y) << 32);
}

__device__ __inline__ float4 to_float4(uchar4 vec) { return make_float4(vec.x, vec.y, vec.z, vec.w); }

// 输入颜色已乘 255。对范围内的非负分量，转成 uchar 会截去小数，例如 167.67 变成 167。
__device__ __inline__ uchar4 to_uchar4(float4 vec)
{
    return make_uchar4((uchar)vec.x, (uchar)vec.y, (uchar)vec.z, (uchar)vec.w);
}

//////////////////////////////////////////////////////////////////////////
// Rendering

// the atlas texture stores the 64 bit cudaTextureObjects
// we use it for "virtual" texturing

// 【1】跟踪 T400 本次无窗口输出的 (300,160)。画面为 512 × 512，线程块大小为 16 × 16。
// 该线程先读表项选择图片，再用同一画面的 UV 去读颜色。两个 tex 调用之间存在数据依赖，
// 第二次采样需要第一次返回的句柄。每个线程独立写一个像素，这里没有跨线程交换，故无需块同步。
__global__ void d_render(uchar4 *d_output, uint imageW, uint imageH, float lod, cudaTextureObject_t atlasTexture)
{
    // blockIdx = (18,10)，threadIdx = (12,0)。x = 18 × 16 + 12 = 300，y = 10 × 16 + 0 = 160。
    uint x = blockIdx.x * blockDim.x + threadIdx.x;
    uint y = blockIdx.y * blockDim.y + threadIdx.y;

    // u = 300 / 512 = 0.5859375，v = 160 / 512 = 0.3125。源码使用 x / W、y / H，没有加半个像素。
    // x、y 是输出图的索引，不能直接拿去当作 4 × 4 表或 600 × 450 花朵图的像素坐标。
    float u = x / (float)imageW;
    float v = y / (float)imageH;

    if ((x < imageW) && (y < imageH)) {
        // read from 2D atlas texture and decode texture object
        // 【1.1】先读 4 × 4 句柄表。归一化坐标配合点采样，列 = floor(4u) = 2，行 = floor(4v) = 1。
        // 对应主机表 h_data[1 × 4 + 2] = h_data[6]，表内字节偏移 6 × 8 = 48。此处还没有读到 RGBA。
        // 这个表项负责输出 x = 256～383、y = 128～255。初始表在此处放 H0，解码后选择 flower.ppm。
        // 跨过 x = 384 时列号变为 3，本次同一行的下一格指向 H2，即 sponge.ppm。
        uint2               texCoded = tex2D<uint2>(atlasTexture, u, v);
        cudaTextureObject_t tex      = decodeTextureObject(texCoded);

        // read from cuda texture object, use template to specify what data will be
        // returned. tex2DLod allows us to pass the lod (mip map level) directly.
        // There is other functions with CUDA 5, e.g. tex2DGrad, that allow you
        // to pass derivatives to perform automatic mipmap/anisotropic filtering.
        // 【1.2】再读内容图。采样位置是 (u, 1-v) = (0.5859375, 0.6875)，只在这次读取翻转纵轴。
        // 仍是全画面 UV，所以一个格子展示原图对应的局部。试想表里 16 项全是 H0，最终会拼成一张完整的花朵图。
        // 若想在每格重复一整张图，需另算 localU = 4u - floor(4u)，localV = 4v - floor(4v)，
        // 这个像素将改采 (localU, 1-localV) = (0.34375, 0.75)。原例没有做这一步。
        //
        // tex2DLod 的最后一个参数显式指定层级。花朵 L0 为 600 × 450，L1 为 300 × 225。
        // 每层内用双线性过滤，在 LOD = 0.5 时再按各 50% 混合两层，合起来就是三线性过滤。
        // 临时副本固定这个位置，采出的 RGB 乘 255 后，L0 约 (168.05,135.74,0.94)，L1 约 (167.30,134.12,1.59)，
        // LOD 0.5 实测约 (167.67,134.93,1.26)。硬件插值有精度限制，手算的最后几位可能不同。
        float4 color = tex2DLod<float4>(tex, u, 1 - v, lod);
        // In our sample tex is always valid, but for something like your own
        // sparse texturing you would need to make sure to handle the zero case.

        // write output color
        // 【1.3】写回的宽度仍是 512。i = 160 × 512 + 300 = 82220，从起点偏移 82220 × 4 = 328880 字节。
        // 实测写入 (167,134,1,0)。第四个通道为 0 来自 sdkLoadPPM4 补的字节。表下标 6 和输出下标 82220 各有用途。
        uint i      = y * imageW + x;
        d_output[i] = to_uchar4(color * 255.0);
    }
}

// 【2】从 bindlessTexture.cpp 的 render 或 runAutoTest 调进来。这里在 CPU 上运行，
// 它接受的是输出地址和一帧共用的 LOD。实际选择哪张纹理的工作留给 GPU 上每个 d_render 线程。
// .cpp 的声明写 uint*，这里定义写 uchar4*。二者都按 4 字节组织一像素，但 C++ 声明应使用一致类型。
extern "C" void renderAtlasImage(dim3 gridSize, dim3 blockSize, uchar4 *d_output, uint imageW, uint imageH, float lod)
{
    // psuedo animate lod
    // 本例 highestLod = 9。对非负输入先按 18 取余，再折成 0 → 9 → 0 的往返变化。
    // 例如 0.5 → 0.5，10 → 8，18 → 0，18.5 → 0.5。这里 lod 按值传入，不会改写 .cpp 的全局变量。
    lod = fmodf(lod, highestLod * 2);
    lod = highestLod - fabs(lod - highestLod);

#ifdef SHOW_MIPMAPS
    // 调试宏默认关闭。打开时下方会把各级缩小图复制进第 0 层，表的所有格子都选择第一张图。
    lod = 0.0f;
#endif

    // gridSize = (32,32)，blockSize = (16,16)，总共 262144 个线程。第五个实参是句柄表自己的纹理对象。
    // 每个线程拿到相同的入口句柄，读哪个表项由 UV 决定。这里没有把主机端的 vector 或原始图片逐个传入。
    d_render<<<gridSize, blockSize>>>(d_output, imageW, imageH, lod, atlasImage.textureObject);

    // 检查启动错误后返回主机调用者。实际完成的顺序由后续 CUDA 解映射操作或无窗口路径的同步保证。
    checkCudaErrors(cudaGetLastError());
}

//////////////////////////////////////////////////////////////////////////
// MipMap Generation

//  A key benefit of using the new surface objects is that we don't need any
//  global binding points anymore. We can directly pass them as function
//  arguments.

// 【3.2】在 generateMipMaps 的每一轮启动一次。mipInput 读取上一层，mipOutput 写入下一层。
// imageW、imageH 表示本轮要写的目标尺寸。例如海绵 L0 → L1 时，输入 640 × 480，目标 320 × 240。
__global__ void d_mipmap(cudaSurfaceObject_t mipOutput, cudaTextureObject_t mipInput, uint imageW, uint imageH)
{
    uint x = blockIdx.x * blockDim.x + threadIdx.x;
    uint y = blockIdx.y * blockDim.y + threadIdx.y;

    // 此时 px = 1/320、py = 1/240，是目标像素在归一化坐标中的宽高。使用目标尺寸作分母，
    // 即使上一级宽高是奇数，也能按比例覆盖整幅图。最右或最下的采样点可到达 1，地址模式为 Clamp。
    float px = 1.0 / float(imageW);
    float py = 1.0 / float(imageH);

    if ((x < imageW) && (y < imageH)) {
        // take the average of 4 samples

        // we are using the normalized access to make sure non-power-of-two textures
        // behave well when downsized.
        // 以目标 L1 的 (10,20) 为例，四个位置由 u ∈ {10/320,11/320} 和 v ∈ {20/240,21/240} 组合而成。
        // 每个 tex2D 都可能先混合源层的多个相邻纹素。这里平均的是四次过滤结果，不能直接当成四个整数像素。
        // 与 d_render 区分开来。这里从单个输入层生成新图，没有混合两个已有层级。
        float4 color = (tex2D<float4>(mipInput, (x + 0) * px, (y + 0) * py))
                     + (tex2D<float4>(mipInput, (x + 1) * px, (y + 0) * py))
                     + (tex2D<float4>(mipInput, (x + 1) * px, (y + 1) * py))
                     + (tex2D<float4>(mipInput, (x + 0) * px, (y + 1) * py));

        // 输入纹理使用归一化浮点读取。求平均后放大到字节范围，再限制上界、转为 uchar4。
        color /= 4.0;
        color *= 255.0;
        color = fminf(color, make_float4(255.0));

        // Surface 的横坐标以字节计，纵坐标以行计。目标 (10,20) 传 (40,20)，每个线程写四个字节。
        // cudaArray 的实际排布由 CUDA 管理，此处不用自己构造一维行跨度。
        surf2Dwrite(to_uchar4(color), mipOutput, x * sizeof(uchar4), y);
    }
}

// 【3.1】从 initAtlasAndImages 进入。第 0 层已有原始数据，后续每轮从 level 读，写到 level + 1。
// 每张图有 10 层，生成剩余 9 层需要 9 次 d_mipmap，三张图一共 27 次。按 r 换表无需重做。
void generateMipMaps(cudaMipmappedArray_t mipmapArray, cudaExtent size)
{
    size_t width  = size.width;
    size_t height = size.height;

#ifdef SHOW_MIPMAPS
    cudaArray_t levelFirst;
    checkCudaErrors(cudaGetMipmappedArrayLevel(&levelFirst, mipmapArray, 0));
#endif

    uint level = 0;

    // 宽高各做整数除法，缩到 1 后保持 1。只要还有一边大于 1 就继续，直到二者都等于 1。
    // 海绵图各层为 640×480 → 320×240 → 160×120 → 80×60 → 40×30 → 20×15 → 10×7 → 5×3 → 2×1 → 1×1。
    while (width != 1 || height != 1) {
        width /= 2;
        width = MAX((size_t)1, width);
        height /= 2;
        height = MAX((size_t)1, height);

        // 从同一份 mipmapped array 取得两层的数组句柄。这里既没有重新分配像素存储，也没有复制图片。
        // 两层可以同时分别作为输入和输出。它们由所属的整套多级数组统一管理，不对每层单独 cudaFreeArray。
        cudaArray_t levelFrom;
        checkCudaErrors(cudaGetMipmappedArrayLevel(&levelFrom, mipmapArray, level));
        cudaArray_t levelTo;
        checkCudaErrors(cudaGetMipmappedArrayLevel(&levelTo, mipmapArray, level + 1));

        cudaExtent levelToSize;
        // 核对 CUDA 返回的目标宽高。对于这种二维数组，depth 为 0，后面复制一幅二维图时 extent.depth 填 1。
        checkCudaErrors(cudaArrayGetInfo(NULL, &levelToSize, NULL, levelTo));
        checkHost(levelToSize.width == width);
        checkHost(levelToSize.height == height);
        checkHost(levelToSize.depth == 0);

        // generate texture object for reading
        cudaTextureObject_t texInput;
        cudaResourceDesc    texRes;
        memset(&texRes, 0, sizeof(cudaResourceDesc));

        // 只把 levelFrom 包装成暂时的二维纹理。描述符分别回答“从哪里取”和“用什么规则取”。
        texRes.resType         = cudaResourceTypeArray;
        texRes.res.array.array = levelFrom;

        cudaTextureDesc texDescr;
        memset(&texDescr, 0, sizeof(cudaTextureDesc));

        // 归一化 UV 配合层内线性过滤。越界访问钳在边缘，避免把图像另一边的颜色混进来。
        // readMode 决定颜色数值的范围，normalizedCoords 决定坐标单位，两个“归一化”互相独立。
        texDescr.normalizedCoords = 1;
        texDescr.filterMode       = cudaFilterModeLinear;

        texDescr.addressMode[0] = cudaAddressModeClamp;
        texDescr.addressMode[1] = cudaAddressModeClamp;
        texDescr.addressMode[2] = cudaAddressModeClamp;

        texDescr.readMode = cudaReadModeNormalizedFloat;

        checkCudaErrors(cudaCreateTextureObject(&texInput, &texRes, &texDescr, NULL));

        // generate surface object for writing

        cudaSurfaceObject_t surfOutput;
        cudaResourceDesc    surfRes;
        memset(&surfRes, 0, sizeof(cudaResourceDesc));
        // 写端只关联 levelTo。Surface 按给定位置写入，下一轮再把刚写完的层当作读取纹理。
        surfRes.resType         = cudaResourceTypeArray;
        surfRes.res.array.array = levelTo;

        checkCudaErrors(cudaCreateSurfaceObject(&surfOutput, &surfRes));

        // run mipmap kernel
        // 花朵第一轮的目标为 300 × 225，向上取整得到 19 × 15 个线程块，覆盖 304 × 240 个线程位置。
        // 多出来的线程被 d_mipmap 中的 x、y 边界判断挡住。
        dim3 blockSize(16, 16, 1);
        dim3 gridSize(((uint)width + blockSize.x - 1) / blockSize.x, ((uint)height + blockSize.y - 1) / blockSize.y, 1);

        d_mipmap<<<gridSize, blockSize>>>(surfOutput, texInput, (uint)width, (uint)height);

        // 主机等待本轮设备工作完成，再销毁两个临时访问对象。此时核函数已不会继续使用它们。
        // 同一默认流内提交的核函数本就按序执行，这里的同步也让 CPU 能安全地在本轮回收对象。
        // 销毁对象没有释放层内的像素，下一轮仍可使用刚写好的数据。
        checkCudaErrors(cudaDeviceSynchronize());
        checkCudaErrors(cudaGetLastError());

        checkCudaErrors(cudaDestroySurfaceObject(surfOutput));

        checkCudaErrors(cudaDestroyTextureObject(texInput));

#ifdef SHOW_MIPMAPS
        // we blit the current mipmap back into first level
        // 调试显示才走这里。把每一层复制到第 0 层的同一角，下一张更小的图又占据其中一部分。
        // 配合上方强制 LOD 0 和下方全选 H0，就能在一张图里观察逐级缩小的过程。
        cudaMemcpy3DParms copyParams = {0};
        copyParams.dstArray          = levelFirst;
        copyParams.srcArray          = levelTo;
        copyParams.extent            = make_cudaExtent(width, height, 1);
        copyParams.kind              = cudaMemcpyDeviceToDevice;
        checkCudaErrors(cudaMemcpy3D(&copyParams));
#endif

        level++;
    }
}

// 按最长边计数，包含原图和最后的 1 × 1。花朵最长边依次是 600、300、150、75、37、18、9、4、2、1。
// 共 10 层，层号为 0～9，所以最大可选 LOD 是 levels - 1。
uint getMipMapLevels(cudaExtent size)
{
    size_t sz = MAX(MAX(size.width, size.height), size.depth);

    uint levels = 0;

    while (sz) {
        sz /= 2;
        levels++;
    }

    return levels;
}

//////////////////////////////////////////////////////////////////////////
// Initalization

// 【4】初始化和键盘 r 都调用此函数。CPU 选择每格的纹理对象，GPU 之后按位置查表。
// 初始布局实测如下，按内存行从 y = 0 写起。数字是 contentImages 的下标，用来代表句柄，并非句柄的实际值。
//   2  1  0  2
//   1  0  0  2     第 1 行、第 2 列对应下标 6，选择 0，即花朵。
//   0  0  1  0
//   2  1  0  2
// OpenGL 的第 0 行显示在窗口下方。随机序列与 C 库有关，换平台时应以实际查到的表为准。
extern "C" void randomizeAtlas()
{
    uint2 *h_data = (uint2 *)atlasImage.h_data;

    // assign random texture object handles to our atlas image tiles
    for (size_t i = 0; i < atlasImage.size.width * atlasImage.size.height; i++) {
#ifdef SHOW_MIPMAPS
        // 调试时每格填同一个句柄，第二次采样仍用全画面 UV，因此能看到第 0 张图的不同区域。
        h_data[i] = encodeTextureObject(contentImages[0].textureObject);
#else
        // rand() % 3 选一张已有内容图。把它的 64 位句柄编码为两个 32 位整数，写在 CPU 的表中。
        // 同一张图可以被许多格子引用，不会因为出现多次就把整张图片复制多份。
        h_data[i] = encodeTextureObject(contentImages[rand() % contentImages.size()].textureObject);
#endif
    }

    // copy data to atlas array
    // 主机这一行有 4 个 uint2，pitch = 4 × 8 = 32 字节。目标是 CUDA 数组，复制宽度按数组元素计。
    // 只复制一幅二维表，所以拷贝的 depth 设为 1。16 项合计 128 字节。目标数组没换，原有表纹理仍有效。
    cudaMemcpy3DParms copyParams = {0};
    copyParams.srcPtr            = make_cudaPitchedPtr(
        atlasImage.h_data, atlasImage.size.width * sizeof(uint2), atlasImage.size.width, atlasImage.size.height);
    copyParams.dstArray     = atlasImage.dataArray;
    copyParams.extent       = atlasImage.size;
    copyParams.extent.depth = 1;
    copyParams.kind         = cudaMemcpyHostToDevice;
    checkCudaErrors(cudaMemcpy3D(&copyParams));
};

// 【6】停止使用纹理后再清理。先销毁内容图的纹理对象，再释放它依赖的整套 mipmap 存储。
// contentImages 的 h_data 在初始化中没有接收 images[i].h_data，此处分支不会代为释放读图时的那份数据。
extern "C" void deinitAtlasAndImages()
{
    for (size_t i = 0; i < contentImages.size(); i++) {
        Image &image = contentImages[i];

        if (image.h_data) {
            free(image.h_data);
        }

        if (image.textureObject) {
            checkCudaErrors(cudaDestroyTextureObject(image.textureObject));
        }

        if (image.mipmapArray) {
            checkCudaErrors(cudaFreeMipmappedArray(image.mipmapArray));
        }
    }

    // 表有自己的一份主机镜像、一个纹理对象和一份普通二维 CUDA 数组。依次回收。
    // 表里放的是句柄的位模式，不能按每一个表项销毁内容纹理，重复引用会导致同一对象被销毁多次。
    if (atlasImage.h_data) {
        free(atlasImage.h_data);
    }

    if (atlasImage.textureObject) {
        checkCudaErrors(cudaDestroyTextureObject(atlasImage.textureObject));
    }

    if (atlasImage.dataArray) {
        checkCudaErrors(cudaFreeArray(atlasImage.dataArray));
    }
}

// 【5】从 .cpp 的 loadImageData 进入，按“内容图 → 各层 → 内容纹理 → 句柄表”的顺序准备。
// 两份 Image 数组各有用途。images 指向临时 CPU 输入，contentImages 在函数返回后仍保留 GPU 资源。
extern "C" void initAtlasAndImages(const Image *images, size_t numImages, cudaExtent atlasSize)
{
    // create individual textures
    contentImages.resize(numImages);

    for (size_t i = 0; i < numImages; i++) {
        Image &image     = contentImages[i];
        image.size       = images[i].size;
        image.size.depth = 0;
        image.type       = cudaResourceTypeMipmappedArray;

        // how many mipmaps we need
        // highestLod 记录所有图片中最大的合法层号，用于绘制时来回调节 LOD。
        // 这三张图都恰好是 10 层，每个最终纹理对象还会独立设置自己的最大层号。
        uint levels = getMipMapLevels(image.size);
        highestLod  = MAX(highestLod, (float)levels - 1);

        // 一个内容纹素有四个无符号 8 位分量。一次申请整套层级的存储，只分配空间，低分辨率的内容稍后生成。
        cudaChannelFormatDesc desc = cudaCreateChannelDesc<uchar4>();
        checkCudaErrors(cudaMallocMipmappedArray(&image.mipmapArray, &desc, image.size, levels));

        // upload level 0
        // 先定位到最清晰的第 0 层，作为唯一从 CPU 上传的层。花朵图的宽高为 600 × 450。
        // 主机 pitch 为 600 × sizeof(uchar4) = 2400 字节。目标是数组，extent.width = 600 个纹素。
        cudaArray_t level0;
        checkCudaErrors(cudaGetMipmappedArrayLevel(&level0, image.mipmapArray, 0));

        cudaMemcpy3DParms copyParams = {0};
        copyParams.srcPtr            = make_cudaPitchedPtr(
            images[i].h_data, image.size.width * sizeof(uchar4), image.size.width, image.size.height);
        copyParams.dstArray     = level0;
        copyParams.extent       = image.size;
        copyParams.extent.depth = 1;
        copyParams.kind         = cudaMemcpyHostToDevice;
        checkCudaErrors(cudaMemcpy3D(&copyParams));

        // compute rest of mipmaps based on level 0
        // 同步上传完第 0 层后，GPU 自行生成其余各层。相当于把图形 API 中常见的生成 mipmap 步骤拆出来看。
        // 进入 generateMipMaps，逐层创建读写对象并启动 d_mipmap，全部完成后回到这里。
        generateMipMaps(image.mipmapArray, image.size);

        // generate bindless texture object

        cudaResourceDesc resDescr;
        memset(&resDescr, 0, sizeof(cudaResourceDesc));

        // 最终给 d_render 使用的内容纹理引用整套多级数组。生成各层用的临时读纹理只引用其中某一层。
        resDescr.resType           = cudaResourceTypeMipmappedArray;
        resDescr.res.mipmap.mipmap = image.mipmapArray;

        cudaTextureDesc texDescr;
        memset(&texDescr, 0, sizeof(cudaTextureDesc));

        // filterMode 负责同一层内的双线性过滤。mipmapFilterMode 负责两个相邻层之间的线性过滤。
        // 例如 LOD = 1.25 时第 1 层占 75%，第 2 层占 25%。显式指定 LOD 的是 d_render 内的 tex2DLod。
        texDescr.normalizedCoords = 1;
        texDescr.filterMode       = cudaFilterModeLinear;
        texDescr.mipmapFilterMode = cudaFilterModeLinear;

        texDescr.addressMode[0] = cudaAddressModeClamp;
        texDescr.addressMode[1] = cudaAddressModeClamp;
        texDescr.addressMode[2] = cudaAddressModeClamp;

        // 允许访问最高层 9。readMode 将 uchar4 中的 0～255 读为 float4 中的 0～1，供插值和后续运算使用。
        texDescr.maxMipmapLevelClamp = float(levels - 1);

        texDescr.readMode = cudaReadModeNormalizedFloat;

        checkCudaErrors(cudaCreateTextureObject(&image.textureObject, &resDescr, &texDescr, NULL));
    }

    // create atlas array
    // 最后创建用于间接寻址的二维表。CPU 上用 malloc 保存编辑中的句柄，设备端 cudaArray 用于点采样。
    // 这份数组的元素类型是 uint2，之前内容图的是 uchar4。两种采样返回类型要分别匹配。
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<uint2>();
    checkCudaErrors(cudaMallocArray(&atlasImage.dataArray, &channelDesc, atlasSize.width, atlasSize.height));
    atlasImage.h_data = malloc(atlasSize.width * atlasSize.height * sizeof(uint2));
    atlasImage.type   = cudaResourceTypeArray;
    atlasImage.size   = atlasSize;

    cudaResourceDesc texRes;
    memset(&texRes, 0, sizeof(cudaResourceDesc));

    texRes.resType         = cudaResourceTypeArray;
    texRes.res.array.array = atlasImage.dataArray;

    cudaTextureDesc texDescr;
    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    // 坐标同样归一化，但这里必须原样取整数位。Point 只选中一个表项，ElementType 保留 uint2。
    // 句柄没有可插值的几何含义，几个句柄的平均值无法代表中间的图片。实际颜色才在第二次采样时过滤。
    // 原例重复设置了一次 addressMode[1]，二维表只用 [0]、[1]，两次给同一个值不改变结果。
    texDescr.normalizedCoords = true;
    texDescr.filterMode       = cudaFilterModePoint;
    texDescr.addressMode[0]   = cudaAddressModeClamp;
    texDescr.addressMode[1]   = cudaAddressModeClamp;
    texDescr.addressMode[1]   = cudaAddressModeClamp;
    texDescr.readMode         = cudaReadModeElementType;

    checkCudaErrors(cudaCreateTextureObject(&atlasImage.textureObject, &texRes, &texDescr, NULL));

    // 第 0 帧前先填好所有表项。返回 .cpp，等待 renderAtlasImage 把 atlasImage.textureObject 传给 d_render。
    randomizeAtlas();
}

#endif // #ifndef _SIMPLETEXTURE3D_KERNEL_CU_

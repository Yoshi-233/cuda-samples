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

#include "cudaNvSci.h"

#include <condition_variable>
#include <cuda.h>
#include <iostream>
#include <thread>

// 【先分清两种“等”】m_condVar 只约束两个 CPU 线程提交命令的顺序。GPU 上的读写依赖由另外一对 Signal/Wait 保护。
// 阅读顺序：先看文件末尾 runCudaNvSci 的对象分配，再看 thread_rotateAndSignal 和 thread_waitAndGrayscale。
// 同目录 cudaNvSci.html 可以分别回放两条流和两条 CPU 线程。图中像素来自普通 CUDA 运行对照，NvSci 路径按源码推演。
std::mutex              m_mutex;
std::condition_variable m_condVar;
// true 表示发信号的调用已经返回，等待方可以拿这次的 fence 去提交 Wait。GPU 此时可能还在执行旋转。
bool                    workSubmitted = false;

// 【生产者】从 imageBufObj 建立纹理，读输入并旋转，写 rawBufObj，随后在同一个 CUDA 流发出信号。
class cudaNvSciSignal
{
private:
    NvSciSyncModule m_syncModule;
    NvSciBufModule  m_bufModule;

    NvSciSyncAttrList m_syncAttrList;
    // 这块存储由主线程传入，两个对象中的 m_fence 指向同一个位置。它描述一次完成点，不存像素。
    NvSciSyncFence   *m_fence;

    NvSciBufAttrList         m_rawBufAttrList;
    NvSciBufAttrList         m_imageBufAttrList;
    NvSciBufAttrList         m_buffAttrListOut[2];
    NvSciBufAttrKeyValuePair pairArrayOut[10];

    // 同一端可以导入两个不同的内存对象。extMemImageBuf 对应图像，extMemRawBuf 对应旋转输出的线性存储。
    cudaExternalMemory_t    extMemRawBuf, extMemImageBuf;
    // 下面依次是映射后的 mipmapped 数组、其中的第 0 层、引用这一层的纹理对象。这里只申请一层。
    cudaMipmappedArray_t    d_mipmapArray;
    cudaArray_t             d_mipLevelArray;
    cudaTextureObject_t     texObject;
    cudaExternalSemaphore_t signalSem;

    cudaStream_t streamToRun;
    int          m_cudaDeviceId;
    CUuuid       m_devUUID;
    uint64_t     m_imageWidth;
    uint64_t     m_imageHeight;
    // 这是旋转端看到的线性设备地址。灰度端有自己的同名成员，两个地址的数值不必一致。
    void        *d_outputBuf;
    size_t       m_bufSize;

public:
    cudaNvSciSignal(NvSciBufModule  bufModule,
                    NvSciSyncModule syncModule,
                    int             cudaDeviceId,
                    int             bufSize,
                    uint64_t        imageWidth,
                    uint64_t        imageHeight,
                    NvSciSyncFence *fence)
        : m_syncModule(syncModule)
        , m_bufModule(bufModule)
        , m_cudaDeviceId(cudaDeviceId)
        , d_outputBuf(NULL)
        , m_bufSize(bufSize)
        , m_imageWidth(imageWidth)
        , m_imageHeight(imageHeight)
        , m_fence(fence)
    {
        initCuda();

        // 这里只创建属性列表，实际缓冲区和同步对象要等主线程收齐相关使用方的约束后再创建。
        checkNvSciErrors(NvSciSyncAttrListCreate(m_syncModule, &m_syncAttrList));
        checkNvSciErrors(NvSciBufAttrListCreate(m_bufModule, &m_rawBufAttrList));
        checkNvSciErrors(NvSciBufAttrListCreate(m_bufModule, &m_imageBufAttrList));

        setRawBufAttrList(m_bufSize);
        setImageBufAttrList(m_imageWidth, m_imageHeight);

        // 让 CUDA 按本端的设备能力和 Signal 角色填入同步要求。等待端用 cudaNvSciSyncAttrWait 提出另一份要求。
        checkCudaErrors(cudaDeviceGetNvSciSyncAttributes(m_syncAttrList, m_cudaDeviceId, cudaNvSciSyncAttrSignal));
    }

    // 【资源层次】映射得到的数组用 cudaFreeMipmappedArray，线性地址用 cudaFree，导入句柄用 cudaDestroyExternal*。
    // 复用到长期服务时先等工作结束，按依赖关系先销毁使用数组的纹理，再释放映射和导入句柄。留意本例下方的原始顺序。
    ~cudaNvSciSignal()
    {
        checkCudaErrors(cudaSetDevice(m_cudaDeviceId));
        checkCudaErrors(cudaFreeMipmappedArray(d_mipmapArray));
        checkCudaErrors(cudaFree(d_outputBuf));
        checkCudaErrors(cudaDestroyExternalSemaphore(signalSem));
        checkCudaErrors(cudaDestroyExternalMemory(extMemRawBuf));
        checkCudaErrors(cudaDestroyExternalMemory(extMemImageBuf));
        checkCudaErrors(cudaDestroyTextureObject(texObject));
        checkCudaErrors(cudaStreamDestroy(streamToRun));
    }

    void initCuda()
    {
        // 两个对象各选自己的设备和非阻塞流。即使设备编号相同，这两条流也不会自动按主机调用顺序串行。
        checkCudaErrors(cudaSetDevice(m_cudaDeviceId));
        checkCudaErrors(cudaStreamCreateWithFlags(&streamToRun, cudaStreamNonBlocking));

        int major = 0, minor = 0;
        checkCudaErrors(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, m_cudaDeviceId));
        checkCudaErrors(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, m_cudaDeviceId));
        printf("[cudaNvSciSignal] GPU Device %d: \"%s\" with compute capability "
               "%d.%d\n\n",
               m_cudaDeviceId,
               _ConvertSMVer2ArchName(major, minor),
               major,
               minor);

// 使用 Driver API 获取设备 UUID，后面在 NvSciBuf 的 GpuId 属性中说明哪些 GPU 会访问缓冲区。
#ifdef cuDeviceGetUuid_v2
        CUresult res = cuDeviceGetUuid_v2(&m_devUUID, m_cudaDeviceId);
#else
        CUresult res = cuDeviceGetUuid(&m_devUUID, m_cudaDeviceId);
#endif

        if (res != CUDA_SUCCESS) {
            fprintf(stderr, "Driver API error = %04d \n", res);
            exit(EXIT_FAILURE);
        }
    }

    // 【线性缓冲区要求】默认 1024 × 1024 × 4 = 4194304 字节。它装的是旋转后的四通道像素，RawBuffer 与相机 RAW 格式无关。
    void setRawBufAttrList(uint64_t size)
    {
        NvSciBufType              bufType       = NvSciBufType_RawBuffer;
        // 这里不需要 CPU 直接映射原对象。最终保存文件走 CUDA 的 D2H，目标是另行分配的锁页主机数组。
        bool                      cpuAccess     = false;
        NvSciBufAttrValAccessPerm perm          = NvSciBufAccessPerm_ReadWrite;
        // 每一项包含属性键、值的地址和值占用的字节数。两端都提供自己使用的 GPU UUID 与读写要求。
        NvSciBufAttrKeyValuePair  rawBufAttrs[] = {
            {NvSciBufRawBufferAttrKey_Size, &size, sizeof(size)},
            {NvSciBufGeneralAttrKey_Types, &bufType, sizeof(bufType)},
            {NvSciBufGeneralAttrKey_NeedCpuAccess, &cpuAccess, sizeof(cpuAccess)},
            {NvSciBufGeneralAttrKey_RequiredPerm, &perm, sizeof(perm)},
            {NvSciBufGeneralAttrKey_GpuId, &m_devUUID, sizeof(m_devUUID)},
        };

        checkNvSciErrors(NvSciBufAttrListSetAttrs(
            m_rawBufAttrList, rawBufAttrs, sizeof(rawBufAttrs) / sizeof(NvSciBufAttrKeyValuePair)));
    }

    // 【图像要求】只有旋转端要把原图作为二维纹理读取。给出格式、平面、布局、边缘留白等条件，实际占用后面再查询。
    void setImageBufAttrList(uint32_t width, uint32_t height)
    {
        NvSciBufType                   bufType = NvSciBufType_Image;
        // BlockLinear 描述图像在内存中的排布，和 CUDA 的线程块尺寸是两个概念。不要按线性指针的行宽直接访问它。
        NvSciBufAttrValImageLayoutType layout  = NvSciBufImage_BlockLinearType;
        NvSciBufAttrValAccessPerm      perm    = NvSciBufAccessPerm_ReadWrite;

        uint32_t planeCount     = 1;
        uint32_t planeWidths[]  = {width};
        uint32_t planeHeights[] = {height};
        // 左右留白为 0，上下各请求 100。这里的存储约束不会把核函数的可见图像尺寸改为 1024 × 1224。
        uint64_t lrpad = 0, tbpad = 100;

        bool cpuAccessFlag = false;

        // 这里设置 NvSci 图像格式属性。上传函数按字节拷贝，纹理的四个 8 位通道和核函数怎样解释各分量要另看后面的代码。
        NvSciBufAttrValColorFmt      planecolorfmts[] = {NvSciColor_B8G8R8A8};
        NvSciBufAttrValColorStd      planecolorstds[] = {NvSciColorStd_SRGB};
        NvSciBufAttrValImageScanType planescantype[]  = {NvSciBufScan_InterlaceType};

        NvSciBufAttrKeyValuePair imgBufAttrs[] = {
            {NvSciBufGeneralAttrKey_Types, &bufType, sizeof(bufType)},
            {NvSciBufImageAttrKey_PlaneCount, &planeCount, sizeof(planeCount)},
            {NvSciBufImageAttrKey_Layout, &layout, sizeof(layout)},
            {NvSciBufImageAttrKey_TopPadding, &tbpad, sizeof(tbpad)},
            {NvSciBufImageAttrKey_BottomPadding, &tbpad, sizeof(tbpad)},
            {NvSciBufImageAttrKey_LeftPadding, &lrpad, sizeof(lrpad)},
            {NvSciBufImageAttrKey_RightPadding, &lrpad, sizeof(lrpad)},
            {NvSciBufImageAttrKey_PlaneColorFormat, planecolorfmts, sizeof(planecolorfmts)},
            {NvSciBufImageAttrKey_PlaneColorStd, planecolorstds, sizeof(planecolorstds)},
            {NvSciBufImageAttrKey_PlaneWidth, planeWidths, sizeof(planeWidths)},
            {NvSciBufImageAttrKey_PlaneHeight, planeHeights, sizeof(planeHeights)},
            {NvSciBufGeneralAttrKey_NeedCpuAccess, &cpuAccessFlag, sizeof(cpuAccessFlag)},
            {NvSciBufGeneralAttrKey_RequiredPerm, &perm, sizeof(perm)},
            {NvSciBufImageAttrKey_PlaneScanType, planescantype, sizeof(planescantype)},
            {NvSciBufGeneralAttrKey_GpuId, &m_devUUID, sizeof(m_devUUID)},
        };

        checkNvSciErrors(NvSciBufAttrListSetAttrs(
            m_imageBufAttrList, imgBufAttrs, sizeof(imgBufAttrs) / sizeof(NvSciBufAttrKeyValuePair)));
    }

    NvSciSyncAttrList getNvSciSyncAttrList() { return m_syncAttrList; }

    NvSciBufAttrList getNvSciRawBufAttrList() { return m_rawBufAttrList; }

    NvSciBufAttrList getNvSciImageBufAttrList() { return m_imageBufAttrList; }

    // 【线程 A 的提交路径】分配和导入由主线程完成。切到生产者设备后，往它的流中提交拷贝、旋转和发信号。
    void runRotateImageAndSignal(unsigned char *imageData)
    {
        int numOfGPUs = 0;
        checkCudaErrors(cudaGetDeviceCount(&numOfGPUs)); // For cuda init purpose
        // CUDA 当前设备与调用的主机线程相关，所以新 CPU 线程要重新选择设备。
        checkCudaErrors(cudaSetDevice(m_cudaDeviceId));

        // 从 PPM 展开后的 CPU 地址拷入输入图像。createTexture 配置采样方式，纹理不会再复制一张图。
        copyDataToImageArray(imageData);
        createTexture();

        // 0.5 是弧度，约为 28.65 度。按输出坐标反查输入采样点，具体坐标换算见 imageKernels.cu。
        float angle = 0.5f; // angle to rotate image by (in radians)
        rotateKernel(texObject, angle, (unsigned int *)d_outputBuf, m_imageWidth, m_imageHeight, streamToRun);

        // 旋转核函数排在 Signal 之前。这里没有在 CPU 上等待整幅图转完，提交返回后才置 workSubmitted。
        signalExternalSemaphore();
    }

    // 【导入同步对象】主线程把同一个 syncObj 交给两端。此端获得 signalSem，另一端获得 waitSem。
    void cudaImportNvSciSemaphore(NvSciSyncObj syncObj)
    {
        checkCudaErrors(cudaSetDevice(m_cudaDeviceId));

        cudaExternalSemaphoreHandleDesc extSemDesc;
        memset(&extSemDesc, 0, sizeof(extSemDesc));
        extSemDesc.type                = cudaExternalSemaphoreHandleTypeNvSciSync;
        extSemDesc.handle.nvSciSyncObj = (void *)syncObj;

        // 导入得到 CUDA 可用的信号量句柄，调用本身不会触发任何一轮信号。应用仍须管理原 NvSciSyncObj 的生命周期。
        checkCudaErrors(cudaImportExternalSemaphore(&signalSem, &extSemDesc));
    }

    void signalExternalSemaphore()
    {
        cudaExternalSemaphoreSignalParams signalParams;
        memset(&signalParams, 0, sizeof(signalParams));
        // For cross-process signaler-waiter applications need to use NvSciIpc
        // and NvSciSync[Export|Import] utilities to share the NvSciSyncFence
        // across process. This step is optional in single-process.
        // m_fence 指向本次 Signal 的输出存储。单进程直接共用它，跨进程时需传输可导入的 fence 信息，而非传递这个指针值。
        signalParams.params.nvSciSync.fence = (void *)m_fence;
        // flags 为 0，保留默认的 NvSciBuf 内存同步操作。跳过它需要先确认平台的缓存一致性要求。
        signalParams.flags                  = 0;

        // 第三个参数 1 表示有一个信号量。CPU 调用负责提交并提供本次的 fence，生产者流执行到这里时才真正发出信号。
        checkCudaErrors(cudaSignalExternalSemaphoresAsync(&signalSem, &signalParams, 1, streamToRun));
    }

    // 【导入共享结果】取到 NvSciBuf 对象的最终属性，从对象读取大小，按这个大小设置 CUDA 导入描述符。
    void cudaImportNvSciRawBuf(NvSciBufObj inputBufObj)
    {
        checkCudaErrors(cudaSetDevice(m_cudaDeviceId));
        checkNvSciErrors(NvSciBufObjGetAttrList(inputBufObj, &m_buffAttrListOut[0]));

        memset(pairArrayOut, 0, sizeof(NvSciBufAttrKeyValuePair) * 10);
        pairArrayOut[0].key = NvSciBufRawBufferAttrKey_Size;

        checkNvSciErrors(NvSciBufAttrListGetAttrs(m_buffAttrListOut[0], pairArrayOut, 1));

        // 这里查询的是 RawBuffer 的大小。图像对象的布局和大小要用图像属性键另查。
        uint64_t size = *(uint64_t *)pairArrayOut[0].value;

        cudaExternalMemoryHandleDesc memHandleDesc;
        memset(&memHandleDesc, 0, sizeof(memHandleDesc));
        memHandleDesc.type                  = cudaExternalMemoryHandleTypeNvSciBuf;
        memHandleDesc.handle.nvSciBufObject = inputBufObj;
        memHandleDesc.size                  = size;
        // 第一步，导入得到 extMemRawBuf。这个句柄不能拿去做数组下标运算。
        checkCudaErrors(cudaImportExternalMemory(&extMemRawBuf, &memHandleDesc));

        cudaExternalMemoryBufferDesc bufferDesc;
        memset(&bufferDesc, 0, sizeof(bufferDesc));
        // 第二步，从字节偏移 0 映射整段。d_outputBuf 可作为 unsigned int* 传给核函数，每个像素占一个元素。
        bufferDesc.offset = 0;
        bufferDesc.size   = size;
        m_bufSize         = size;
        // 第 (512,512) 个坐标对应线性下标 524800，距本端映射起点 2099200 字节，另一端会在同一偏移读到旋转结果。
        checkCudaErrors(cudaExternalMemoryGetMappedBuffer(&d_outputBuf, extMemRawBuf, &bufferDesc));
    }

    // 【导入输入图像】查询带布局和对齐约束的实际大小、平面数及尺寸，随后按二维数组映射。
    void cudaImportNvSciImage(NvSciBufObj inputBufObj)
    {
        checkCudaErrors(cudaSetDevice(m_cudaDeviceId));
        checkNvSciErrors(NvSciBufObjGetAttrList(inputBufObj, &m_buffAttrListOut[1]));

        memset(pairArrayOut, 0, sizeof(NvSciBufAttrKeyValuePair) * 10);
        pairArrayOut[0].key = NvSciBufImageAttrKey_Size;
        pairArrayOut[1].key = NvSciBufImageAttrKey_Alignment;
        pairArrayOut[2].key = NvSciBufImageAttrKey_PlaneCount;
        pairArrayOut[3].key = NvSciBufImageAttrKey_PlaneWidth;
        pairArrayOut[4].key = NvSciBufImageAttrKey_PlaneHeight;

        checkNvSciErrors(NvSciBufAttrListGetAttrs(m_buffAttrListOut[1], pairArrayOut, 5));

        // 复习时注意核对属性类型和返回长度。例如 DRIVE OS 6.0.10 的 PlaneWidth、PlaneHeight 为 uint32_t 数组。
        // 下面保留示例统一按 uint64_t 解引用的写法。读取时应依据实际 SDK 的键类型选取第 0 平面的值。
        uint64_t size        = *(uint64_t *)pairArrayOut[0].value;
        uint64_t alignment   = *(uint64_t *)pairArrayOut[1].value;
        uint64_t planeCount  = *(uint64_t *)pairArrayOut[2].value;
        uint64_t imageWidth  = *(uint64_t *)pairArrayOut[3].value;
        uint64_t imageHeight = *(uint64_t *)pairArrayOut[4].value;

        cudaExternalMemoryHandleDesc memHandleDesc;
        memset(&memHandleDesc, 0, sizeof(memHandleDesc));
        memHandleDesc.type                  = cudaExternalMemoryHandleTypeNvSciBuf;
        memHandleDesc.handle.nvSciBufObject = inputBufObj;
        memHandleDesc.size                  = size;
        checkCudaErrors(cudaImportExternalMemory(&extMemImageBuf, &memHandleDesc));

        cudaExtent extent = {};
        memset(&extent, 0, sizeof(extent));
        // 二维数组的 extent.width 和 height 按元素计。二维情形下 depth 填 0，和复制接口的字节宽度分开看。
        extent.width  = imageWidth;
        extent.height = imageHeight;
        extent.depth  = 0;

        cudaChannelFormatDesc desc;
        desc.x = 8;
        desc.y = 8;
        desc.z = 8;
        desc.w = 8;
        // 四个无符号 8 位分量。创建纹理时让硬件转换成 [0,1] 浮点数，以便线性过滤。
        desc.f = cudaChannelFormatKindUnsigned;

        cudaExternalMemoryMipmappedArrayDesc mipmapDesc = {0};
        mipmapDesc.offset                               = 0;
        mipmapDesc.formatDesc                           = desc;
        mipmapDesc.extent                               = extent;
        mipmapDesc.flags                                = 0;

        // 只有一层，仍经由 mipmapped array 接口映射。后面用 cudaGetMipmappedArrayLevel 取出 level 0。
        mipmapDesc.numLevels = 1;
        checkCudaErrors(cudaExternalMemoryGetMappedMipmappedArray(&d_mipmapArray, extMemImageBuf, &mipmapDesc));
    }

    void copyDataToImageArray(unsigned char *imageData)
    {
        uint32_t mipLevelId = 0;
        // level 0 是原尺寸图像的数组句柄，后续二维复制和纹理都引用这一层。
        checkCudaErrors(cudaGetMipmappedArrayLevel(&d_mipLevelArray, d_mipmapArray, mipLevelId));

        // 目的偏移 (0,0)。源行距和每行有效宽度在本例均为 1024 × 4 = 4096 字节，共拷 1024 行。
        // 核函数与这次拷贝在同一条流里，保证先拷后读。主机输入来自 malloc，Async 后缀不保证 CPU 一定立即返回。
        checkCudaErrors(cudaMemcpy2DToArrayAsync(d_mipLevelArray,
                                                 0,
                                                 0,
                                                 imageData,
                                                 m_imageWidth * sizeof(unsigned int),
                                                 m_imageWidth * sizeof(unsigned int),
                                                 m_imageHeight,
                                                 cudaMemcpyHostToDevice,
                                                 streamToRun));
    }

    void createTexture()
    {
        cudaResourceDesc texRes;
        memset(&texRes, 0, sizeof(cudaResourceDesc));

        texRes.resType         = cudaResourceTypeArray;
        texRes.res.array.array = d_mipLevelArray;

        cudaTextureDesc texDescr;
        memset(&texDescr, 0, sizeof(cudaTextureDesc));

        // 归一化坐标、线性过滤、两个方向都 Wrap。中心 (0.5,0.5) 落在四个纹素之间，采样越界时坐标循环折回。
        texDescr.normalizedCoords = true;
        texDescr.filterMode       = cudaFilterModeLinear;
        texDescr.addressMode[0]   = cudaAddressModeWrap;
        texDescr.addressMode[1]   = cudaAddressModeWrap;
        // 这个选项决定返回的颜色分量范围，normalizedCoords 决定采样坐标单位，两个“归一化”分别控制不同的量。
        texDescr.readMode         = cudaReadModeNormalizedFloat;

        checkCudaErrors(cudaCreateTextureObject(&texObject, &texRes, &texDescr, NULL));
    }
};

// 【消费者】不需要原图的纹理，只导入共享的线性 rawBufObj 和同步对象。等信号后原地改写为灰度。
class cudaNvSciWait
{
private:
    NvSciSyncModule m_syncModule;
    NvSciBufModule  m_bufModule;

    NvSciSyncAttrList        m_syncAttrList;
    NvSciBufAttrList         m_rawBufAttrList;
    NvSciBufAttrList         m_buffAttrListOut;
    NvSciBufAttrKeyValuePair pairArrayOut[10];
    NvSciSyncFence          *m_fence;

    cudaExternalMemory_t    extMemRawBuf;
    cudaExternalSemaphore_t waitSem;
    cudaStream_t            streamToRun;
    int                     m_cudaDeviceId;
    CUuuid                  m_devUUID;
    void                   *d_outputBuf;
    size_t                  m_bufSize;
    size_t                  imageWidth;
    size_t                  imageHeight;

public:
    cudaNvSciWait(NvSciBufModule  bufModule,
                  NvSciSyncModule syncModule,
                  int             cudaDeviceId,
                  int             bufSize,
                  NvSciSyncFence *fence)
        : m_bufModule(bufModule)
        , m_syncModule(syncModule)
        , m_cudaDeviceId(cudaDeviceId)
        , m_bufSize(bufSize)
        , m_fence(fence)
    {
        initCuda();
        checkNvSciErrors(NvSciSyncAttrListCreate(m_syncModule, &m_syncAttrList));
        checkNvSciErrors(NvSciBufAttrListCreate(m_bufModule, &m_rawBufAttrList));

        // 灰度核函数先读彩色再写灰色，所以这个使用方也要申请读写权限。
        setRawBufAttrList(m_bufSize);
        // 与生产端的 Signal 属性一起参与同步对象协商。到这里还没有实际提交等待操作。
        checkCudaErrors(cudaDeviceGetNvSciSyncAttributes(m_syncAttrList, m_cudaDeviceId, cudaNvSciSyncAttrWait));
    }

    // 映射地址 d_outputBuf 要显式 cudaFree，导入的内存和信号量也分别要销毁。所有在途使用都应在清理前完成。
    ~cudaNvSciWait()
    {
        checkCudaErrors(cudaStreamDestroy(streamToRun));
        checkCudaErrors(cudaDestroyExternalSemaphore(waitSem));
        checkCudaErrors(cudaDestroyExternalMemory(extMemRawBuf));
        checkCudaErrors(cudaFree(d_outputBuf));
    }

    void initCuda()
    {
        checkCudaErrors(cudaSetDevice(m_cudaDeviceId));
        // 这条流与生产者流独立，由 waitExternalSemaphore 给后面的灰度操作建立跨流依赖。
        checkCudaErrors(cudaStreamCreateWithFlags(&streamToRun, cudaStreamNonBlocking));
#ifdef cuDeviceGetUuid_v2
        CUresult res = cuDeviceGetUuid_v2(&m_devUUID, m_cudaDeviceId);
#else
        CUresult res = cuDeviceGetUuid(&m_devUUID, m_cudaDeviceId);
#endif
        if (res != CUDA_SUCCESS) {
            fprintf(stderr, "Driver API error = %04d \n", res);
            exit(EXIT_FAILURE);
        }

        int major = 0, minor = 0;
        checkCudaErrors(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, m_cudaDeviceId));
        checkCudaErrors(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, m_cudaDeviceId));
        printf("[cudaNvSciWait] GPU Device %d: \"%s\" with compute capability "
               "%d.%d\n\n",
               m_cudaDeviceId,
               _ConvertSMVer2ArchName(major, minor),
               major,
               minor);
    }

    void setRawBufAttrList(uint64_t size)
    {
        NvSciBufType              bufType       = NvSciBufType_RawBuffer;
        bool                      cpuAccess     = false;
        NvSciBufAttrValAccessPerm perm          = NvSciBufAccessPerm_ReadWrite;
        NvSciBufAttrKeyValuePair  rawBufAttrs[] = {
            {NvSciBufRawBufferAttrKey_Size, &size, sizeof(size)},
            {NvSciBufGeneralAttrKey_Types, &bufType, sizeof(bufType)},
            {NvSciBufGeneralAttrKey_NeedCpuAccess, &cpuAccess, sizeof(cpuAccess)},
            {NvSciBufGeneralAttrKey_RequiredPerm, &perm, sizeof(perm)},
            {NvSciBufGeneralAttrKey_GpuId, &m_devUUID, sizeof(m_devUUID)},
        };

        checkNvSciErrors(NvSciBufAttrListSetAttrs(
            m_rawBufAttrList, rawBufAttrs, sizeof(rawBufAttrs) / sizeof(NvSciBufAttrKeyValuePair)));
    }

    NvSciSyncAttrList getNvSciSyncAttrList() { return m_syncAttrList; }

    NvSciBufAttrList getNvSciRawBufAttrList() { return m_rawBufAttrList; }

    // 【线程 B 的提交路径】被条件变量唤醒时可以取得本轮 fence，随后在自己的 CUDA 流里排入等待和灰度任务。
    void runImageGrayscale(std::string image_filename, size_t imageWidth, size_t imageHeight)
    {
        int numOfGPUs = 0;
        checkCudaErrors(cudaGetDeviceCount(&numOfGPUs)); // For cuda init purpose
        checkCudaErrors(cudaSetDevice(m_cudaDeviceId));

        // Wait 排在灰度核函数前。CPU 可以先把后续工作入队，GPU 上的灰度读取要等到目标 fence 已经满足。
        waitExternalSemaphore();
        // 灰度核函数和回拷在同一条流上。函数内部等回拷完成才由 CPU 读像素并写出文件。
        launchGrayScaleKernel((unsigned int *)d_outputBuf, image_filename, imageWidth, imageHeight, streamToRun);
    }

    void cudaImportNvSciSemaphore(NvSciSyncObj syncObj)
    {
        checkCudaErrors(cudaSetDevice(m_cudaDeviceId));

        cudaExternalSemaphoreHandleDesc extSemDesc;
        memset(&extSemDesc, 0, sizeof(extSemDesc));
        extSemDesc.type                = cudaExternalSemaphoreHandleTypeNvSciSync;
        extSemDesc.handle.nvSciSyncObj = (void *)syncObj;

        // waitSem 来自同一个 syncObj，与生产者的 signalSem 配对。两边无需交换各自的 CUDA 句柄。
        checkCudaErrors(cudaImportExternalSemaphore(&waitSem, &extSemDesc));
    }

    void waitExternalSemaphore()
    {
        checkCudaErrors(cudaSetDevice(m_cudaDeviceId));

        cudaExternalSemaphoreWaitParams waitParams;
        memset(&waitParams, 0, sizeof(waitParams));
        // For cross-process signaler-waiter applications need to use NvSciIpc
        // and NvSciSync[Export|Import] utilities to share the NvSciSyncFence
        // across process. This step is optional in single-process.
        // 使用本次 Signal 填好的 fence。若未来改成多帧并行，必须区分每帧的 fence 和缓冲区复用时机。
        waitParams.params.nvSciSync.fence = (void *)m_fence;
        waitParams.flags                  = 0;

        // 第三个参数仍为 1。调用将等待插入消费者流，真正保护的依赖是旋转写 rawBufObj 在前、灰度读写它在后。
        checkCudaErrors(cudaWaitExternalSemaphoresAsync(&waitSem, &waitParams, 1, streamToRun));
    }

    // 复用同一个 rawBufObj，消费者自己做导入和映射。两端都从偏移 0 开始，约定图像宽和每像素字节数一致。
    void cudaImportNvSciRawBuf(NvSciBufObj inputBufObj)
    {
        checkCudaErrors(cudaSetDevice(m_cudaDeviceId));

        checkNvSciErrors(NvSciBufObjGetAttrList(inputBufObj, &m_buffAttrListOut));

        memset(pairArrayOut, 0, sizeof(NvSciBufAttrKeyValuePair) * 10);
        pairArrayOut[0].key = NvSciBufRawBufferAttrKey_Size;

        checkNvSciErrors(NvSciBufAttrListGetAttrs(m_buffAttrListOut, pairArrayOut, 1));

        uint64_t size = *(uint64_t *)pairArrayOut[0].value;

        cudaExternalMemoryHandleDesc memHandleDesc;
        memset(&memHandleDesc, 0, sizeof(memHandleDesc));
        memHandleDesc.type                  = cudaExternalMemoryHandleTypeNvSciBuf;
        memHandleDesc.handle.nvSciBufObject = inputBufObj;
        memHandleDesc.size                  = size;
        checkCudaErrors(cudaImportExternalMemory(&extMemRawBuf, &memHandleDesc));

        cudaExternalMemoryBufferDesc bufferDesc;
        memset(&bufferDesc, 0, sizeof(bufferDesc));
        bufferDesc.offset = 0;
        bufferDesc.size   = size;
        m_bufSize         = size;

        // 这里没有 cudaMemcpy。两端通过各自的地址访问同一段存储，灰度端不会再分配或复制一份旋转结果。
        checkCudaErrors(cudaExternalMemoryGetMappedBuffer(&d_outputBuf, extMemRawBuf, &bufferDesc));
    }
};

// 【先看这两个入口】CPU 线程 A 进入后先加锁。线程 B 可能先启动，这个程序用谓词防止它提前提交 Wait。
void thread_rotateAndSignal(cudaNvSciSignal *cudaNvSciSignalObj, unsigned char *imageData)
{
    std::lock_guard<std::mutex> guard(m_mutex);
    cudaNvSciSignalObj->runRotateImageAndSignal(imageData);
    // 至此已有可供等待的 fence，GPU 进度仍可能落后于 CPU。workSubmitted 只用在主机线程之间。
    workSubmitted = true;
    // 通知一个等待者，离开作用域后 lock_guard 释放锁。线程 B 要重新得到锁才能通过 wait。
    m_condVar.notify_one();
}

void thread_waitAndGrayscale(cudaNvSciWait *cudaNvSciWaitObj,
                             std::string    image_filename,
                             size_t         imageWidth,
                             size_t         imageHeight)
{
    // Acquire the lock
    // 如果生产者先发出了通知，下面会直接检查到 true。如果还没有，wait 睡眠时会释放锁，让线程 A 能进入。
    std::unique_lock<std::mutex> mlock(m_mutex);
    // 谓词循环也处理虚假唤醒。这里等的是 CPU 已经提交 Signal，进入 runImageGrayscale 后还要提交流上的 Wait。
    m_condVar.wait(mlock, [] { return workSubmitted; });
    cudaNvSciWaitObj->runImageGrayscale(image_filename, imageWidth, imageHeight);
}

// 【设备分工】一张合格卡时两个角色都用 deviceIds[0]，有多张卡时分别选前两张。这是同一进程的两个 CPU 线程。
cudaNvSci::cudaNvSci(int isMultiGPU, std::vector<int> &deviceIds, unsigned char *imageData, size_t width, size_t height)
    : m_isMultiGPU(isMultiGPU)
    , image_data(imageData)
    , imageWidth(width)
    , imageHeight(height)
{
    if (isMultiGPU) {
        m_cudaNvSciSignalDeviceId = deviceIds[0];
        m_cudaNvSciWaitDeviceId   = deviceIds[1];
    }
    else {
        m_cudaNvSciSignalDeviceId = m_cudaNvSciWaitDeviceId = deviceIds[0];
    }

    // 本例用一个 32 位整数装一个四通道像素。这里得到的是线性输出区长度，不包括输入图像的内部对齐和留白。
    m_bufSize = imageWidth * imageHeight * sizeof(unsigned int);
}

// 打开两个模块，分配一份共用的 fence 存储。此时还没有任何 GPU 一方写完图像。
void cudaNvSci::initNvSci()
{
    checkNvSciErrors(NvSciSyncModuleOpen(&syncModule));
    checkNvSciErrors(NvSciBufModuleOpen(&buffModule));
    fence = (NvSciSyncFence *)calloc(1, sizeof(NvSciSyncFence));
}

// 【主流程】按“各端提要求 → 协商并分配 → 分别导入 → 线程提交”阅读。两个名字里带 Buf 的对象用途不同。
void cudaNvSci::runCudaNvSci(std::string &image_filename)
{
    initNvSci();

    // 在主线程构造两个对象。构造时创建各自的流和属性列表，两条 CPU 工作线程在导入都完成后才创建。
    cudaNvSciSignal rotateAndSignal(
        buffModule, syncModule, m_cudaNvSciSignalDeviceId, m_bufSize, imageWidth, imageHeight, fence);
    cudaNvSciWait waitAndGrayscale(buffModule, syncModule, m_cudaNvSciWaitDeviceId, m_bufSize, fence);

    // ① rawBufObj 是交接区。旋转端要写，灰度端要读写，所以用两份要求协商出一份双方都能用的分配。
    rawBufUnreconciledList[0] = rotateAndSignal.getNvSciRawBufAttrList();
    rawBufUnreconciledList[1] = waitAndGrayscale.getNvSciRawBufAttrList();

    createNvSciRawBufObj();

    // ② imageBufObj 只作为旋转端的纹理输入，灰度端无需导入。这里只有一份属性列表参与协调。
    imageBufUnreconciledList[0] = rotateAndSignal.getNvSciImageBufAttrList();

    createNvSciBufImageObj();

    // 两端导入同一个 rawBufObj，各自得到本端 d_outputBuf。另一个 imageBufObj 只交给生产者并映射成数组。
    rotateAndSignal.cudaImportNvSciRawBuf(rawBufObj);
    rotateAndSignal.cudaImportNvSciImage(imageBufObj);

    waitAndGrayscale.cudaImportNvSciRawBuf(rawBufObj);

    // ③ syncObj 收集 Signal 和 Wait 两份属性。它负责同步，像素始终保存在前面分配的缓冲区里。
    syncUnreconciledList[0] = rotateAndSignal.getNvSciSyncAttrList();
    syncUnreconciledList[1] = waitAndGrayscale.getNvSciSyncAttrList();

    createNvSciSyncObj();

    // 两个角色各自导入同一个 syncObj。各自取得 CUDA 外部信号量句柄，即使单卡运行也有两次导入。
    rotateAndSignal.cudaImportNvSciSemaphore(syncObj);
    waitAndGrayscale.cudaImportNvSciSemaphore(syncObj);

    // ④ 主机创建两个工作线程。先调用哪个构造函数不能保证对应线程先运行，依赖由条件变量和外部信号量明确表达。
    std::thread rotateThread(&thread_rotateAndSignal, &rotateAndSignal, image_data);

    std::thread grayscaleThread(&thread_waitAndGrayscale, &waitAndGrayscale, image_filename, imageWidth, imageHeight);

    // join 等待的是两个 CPU 函数返回。最终 GPU 回拷完成由 launchGrayScaleKernel 里的 cudaStreamSynchronize 保证。
    // 移植到循环服务时还应补全 NvSci 对象、列表、fence 和模块的生命周期管理，等所有设备使用结束后再回收底层资源。
    rotateThread.join();
    grayscaleThread.join();
}

void cudaNvSci::createNvSciRawBufObj()
{
    // 【Reconcile 与 Alloc】两端各有要求，先求出兼容的属性表，再用它分配一个 RawBuffer。冲突列表供排查不兼容要求。
    int numAttrList = 2;
    checkNvSciErrors(
        NvSciBufAttrListReconcile(rawBufUnreconciledList, numAttrList, &rawBufReconciledList, &buffConflictList));
    checkNvSciErrors(NvSciBufObjAlloc(rawBufReconciledList, &rawBufObj));
    printf("created NvSciBufObj\n");
}

void cudaNvSci::createNvSciBufImageObj()
{
    // 旋转输入只传一份要求，仍要协调出可以用来分配的属性列表。
    int numAttrList = 1;
    checkNvSciErrors(NvSciBufAttrListReconcile(
        imageBufUnreconciledList, numAttrList, &imageBufReconciledList, &imageBufConflictList));
    checkNvSciErrors(NvSciBufObjAlloc(imageBufReconciledList, &imageBufObj));
    printf("created NvSciBufImageObj\n");
}

void cudaNvSci::createNvSciSyncObj()
{
    // 同步对象也有属性协调过程，不过描述的是两端如何发信号与等待。最终分配一次，导入两次。
    int numAttrList = 2;
    checkNvSciErrors(
        NvSciSyncAttrListReconcile(syncUnreconciledList, numAttrList, &syncReconciledList, &syncConflictList));
    checkNvSciErrors(NvSciSyncObjAlloc(syncReconciledList, &syncObj));
    printf("created NvSciSyncObj\n");
}

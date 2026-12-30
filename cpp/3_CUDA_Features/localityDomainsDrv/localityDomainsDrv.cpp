/* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
 * This sample demonstrates CUDA locality domains using the Driver API.
 * It creates one green context and stream per reported locality domain and
 * maps one virtual-address chunk to each locality domain, then queries the
 * placement back from both the stream resource and the device pointer.
 */

#include <cstring>
#include <cuda.h>
#include <iomanip>
#include <iostream>
#include <vector>

// 对照 localityDomains.cu 看两件事。计算侧仍按域拆分 SM，存储侧用 VMM 把多份分配拼接到连续虚拟区间。
int main()
{
    std::cout << "CUDA Driver API locality domains sample" << std::endl;

    // Driver API 先初始化驱动、选择设备并创建常规上下文。后面各域的 Green Context 另行创建。
    cuInit(0);

    CUdevice dev;
    cuDeviceGet(&dev, 0);

    CUctxCreateParams ctxCreateParams = {};
    CUcontext         context;
    cuCtxCreate(&context, &ctxCreateParams, 0, dev);

    // Device information
    // 原例输出参数初始为 0，调用后应结合 CUresult 解释属性。旧驱动无法识别属性时也可能保留初值。
    int localityDomainCount = 0;
    {
        cuDeviceGetAttribute(&localityDomainCount, CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT, dev);
        int localityDomainSmCount = 0;
        cuDeviceGetAttribute(&localityDomainSmCount, CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT, dev);

        std::cout << "Locality domain count: " << localityDomainCount << std::endl;
        std::cout << "SMs per locality domain: " << localityDomainSmCount << std::endl;
    }

    // 跳过分支会先销毁已创建的上下文。T400 上该路径没有实际创建带局部域属性的分配。
    if (localityDomainCount == 0) {
        std::cout << "Waiving execution as the device does not support locality domains." << std::endl;
        cuCtxDestroy(context);
        return 2;
    }

    // Construct localized green contexts and streams
    std::vector<CUgreenCtx> greenContexts(localityDomainCount);
    std::vector<CUstream>   streams(localityDomainCount);
    {
        CUdevResource smResource;
        // 取得当前设备的 SM 资源作为拆分输入。局部域编号相对于设备编号解释。
        cuDeviceGetDevResource(dev, &smResource, CU_DEV_RESOURCE_TYPE_SM);

        std::vector<CU_DEV_SM_RESOURCE_GROUP_PARAMS> params(localityDomainCount);
        for (size_t i = 0; i < localityDomainCount; i++) {
            // 初始化为 0 后再设标志和域号，按域筛选可用 SM，避免把第 i 个域误解成只取第 i 个 SM。
            std::memset(&params[i], 0, sizeof(params[i]));
            params[i].flags            = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID;
            params[i].localityDomainId = static_cast<unsigned int>(i);
        }

        std::vector<CUdevResource> result(localityDomainCount);
        CUdevResource              remainder = {};

        // result 是一组子资源，remainder 接收未划入这些子组的资源。可看各组的域号和实际 SM 数。
        cuDevSmResourceSplit(result.data(), localityDomainCount, &smResource, &remainder, 0, params.data());
        std::cout << "Device SMs split into " << localityDomainCount << " partitions" << std::endl;
        for (size_t i = 0; i < localityDomainCount; i++) {
            std::cout << " - result[" << i << "]: .localityDomainId = " << result[i].sm.localityDomainId
                      << ", .smCount = " << result[i].sm.smCount << std::endl;
        }
        if (remainder.sm.smCount > 0) {
            std::cout << " - remainder: .localityDomainId = none, .smCount = " << remainder.sm.smCount << std::endl;
        }

        for (size_t i = 0; i < localityDomainCount; i++) {
            CUdevResourceDesc desc;
            // 资源描述符 → Green Context → 流。若在域 1 的流上执行计算，还要让核函数使用对应域的数据。
            cuDevResourceGenerateDesc(&desc, &result[i], 1);
            cuGreenCtxCreate(&greenContexts[i], desc, dev, CU_GREEN_CTX_DEFAULT_STREAM);
            cuGreenCtxStreamCreate(&streams[i], greenContexts[i], CU_STREAM_NON_BLOCKING, 0);
        }
    }

    // Inspect locality of streams
    {
        for (size_t i = 0; i < localityDomainCount; i++) {
            CUdevResource streamSmResource;
            // 先用 flags 判断返回的 SM 资源是否带局部域信息。只有标志有效，localityDomainId 才能据此解释。
            cuStreamGetDevResource(streams[i], &streamSmResource, CU_DEV_RESOURCE_TYPE_SM);
            bool isStreamLocalized = (streamSmResource.sm.flags & CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID) != 0;
            std::cout << "Green context stream " << i << " ";
            if (isStreamLocalized) {
                unsigned int streamLocalityDomain = streamSmResource.sm.localityDomainId;
                std::cout << "is localized to locality domain " << streamLocalityDomain << std::endl;
            }
            else {
                std::cout << "is not localized" << std::endl;
            }
        }
    }

    // Allocate localized memory
    CUdeviceptr              allocationBase        = 0;
    size_t                   allocationGranularity = 0;
    size_t                   allocationSize        = 0;
    std::vector<CUdeviceptr> localizedPtrs(localityDomainCount);
    {
        {
            // 下面用域 0 的属性查询最小分配粒度，记作 G。本例为每个域分配一个 G。G 的单位是字节。
            CUmemAllocationProp prop                 = {};
            prop.type                                = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type                       = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
            prop.location.localized.deviceId         = static_cast<unsigned char>(dev);
            prop.location.localized.localityDomainId = 0;
            cuMemGetAllocationGranularity(&allocationGranularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        }
        std::cout << "Allocation granularity per chunk: " << allocationGranularity << " bytes" << std::endl;
        // 举例：假设两域、G=2 MiB，只预留一次 4 MiB。此时得到连续的虚拟地址，尚未建立物理映射。
        allocationSize = allocationGranularity * localityDomainCount;

        cuMemAddressReserve(&allocationBase, allocationSize, 0, 0, 0);
        std::cout << "Reserved VA range size: " << allocationSize << " bytes" << std::endl;

        for (size_t i = 0; i < localityDomainCount; i++) {
            // 若 base=0x10000000，区间 0 从该基址开始，区间 1 从 0x10200000 开始，右边界是 0x10400000。
            // 在第 1 段按 float 访问下标 518 时，设备地址是 0x10200000 + 518×4 = 0x10200818。
            localizedPtrs[i] = allocationBase + i * allocationGranularity;

            CUmemGenericAllocationHandle handle;
            CUmemAllocationProp          prop        = {};
            prop.type                                = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type                       = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
            prop.location.localized.deviceId         = static_cast<unsigned char>(dev);
            // 先选择第 i 个域放置物理分配，再把这份存储映射到第 i 段地址。句柄和设备地址的含义不同。
            prop.location.localized.localityDomainId = static_cast<unsigned char>(i);
            cuMemCreate(&handle, allocationGranularity, &prop, 0);
            // 第一个参数是虚拟区间的起点。第三个参数是相对当前分配的偏移，始终为 0，因为每段都从自己的开头映射。
            cuMemMap(localizedPtrs[i], allocationGranularity, 0, handle, 0);

            CUmemAccessDesc desc                     = {};
            desc.location.type                       = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
            desc.location.localized.deviceId         = static_cast<unsigned char>(dev);
            desc.location.localized.localityDomainId = static_cast<unsigned char>(i);
            desc.flags                               = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            // 设置映射的读写权限。放置位置能指定局部域，访问权限按设备生效。还需通过流选择在哪组 SM 上执行。
            cuMemSetAccess(localizedPtrs[i], allocationGranularity, &desc, 1);
            // 放弃当前句柄引用，已有映射仍然有效。若打算撤销映射后重排两份分配，需要事先保留对应句柄。
            cuMemRelease(handle);
        }
    }

    // Inspect locality of allocations
    {
        for (CUdeviceptr ptr : localizedPtrs) {
            unsigned int localityDomainId = 0;
            // 本例回查指针属性，未实际运行矩阵计算。单独用普通设备内存做过地址对照，实测 G=2097152 字节。
            // 将 A、B 分别填 0x11、0x22。从 base+G-2 读 4 字节得到 11 11 22 22。撤销并按 B、A 重映射、
            // 重新授权后，同一位置读到 22 22 11 11。这个实验验证了 VMM 地址关系，没有验证局部域放置。
            cuPointerGetAttribute(&localityDomainId, CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL, ptr);
            std::cout << "allocation 0x" << std::hex << ptr << std::dec;
            if (localityDomainId == -1) {
                std::cout << " is not localized." << std::endl;
            }
            else {
                std::cout << " is localized to locality domain " << localityDomainId << std::endl;
            }
        }
    }

    // Clean up
    for (CUstream stream : streams) {
        cuStreamDestroy(stream);
    }
    for (CUgreenCtx greenContext : greenContexts) {
        cuGreenCtxDestroy(greenContext);
    }
    // 每段都要撤销映射。地址只预留过一次，因此最后用初始基址和总长度一次归还，再销毁常规上下文。
    for (CUdeviceptr localizedPtr : localizedPtrs) {
        cuMemUnmap(localizedPtr, allocationGranularity);
    }
    cuMemAddressFree(allocationBase, allocationSize);
    cuCtxDestroy(context);

    return 0;
}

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
 * This sample demonstrates CUDA locality domains using the Runtime API.
 * It creates one green context and stream per reported locality domain and
 * allocates one localized memory-pool chunk per locality domain, then queries the
 * placement back from both the stream resource and the device pointer.
 */

#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <vector>

// 这里有两项独立的选择：流绑定哪组 SM，设备内存池放在哪个局部域。可与 localityDomainsDrv.cpp 的连续映射对照。
// 下文用“设备 0 有两个域，跟踪域 1”举例。实际域数必须查询设备，普通流的数量不代表硬件域的数量。
int main()
{
    std::cout << "CUDA Runtime API locality domains sample" << std::endl;

    int dev = 0;
    cudaSetDevice(dev);

    // 后半段从指定池异步分配内存，所以先检查设备能否使用内存池。具备内存池能力仍需单独检查局部域属性。
    int memoryPoolsSupported = 0;
    cudaDeviceGetAttribute(&memoryPoolsSupported, cudaDevAttrMemoryPoolsSupported, dev);

    if (!memoryPoolsSupported) {
        std::cout << "Waiving execution as the device does not support memory pools." << std::endl;
        return 2;
    }

    // Device information
    // 前者是域数，后者是域内 SM 数相关属性。本例未检查两个查询的返回码，读取值之前要先确认查询成功。
    int localityDomainCount = 0;
    {
        int localityDomainSmCount = 0;
        cudaDeviceGetAttribute(&localityDomainCount, cudaDevAttrLocalityDomainCount, dev);
        cudaDeviceGetAttribute(&localityDomainSmCount, cudaDevAttrLocalityDomainMultiprocessorCount, dev);

        std::cout << "Locality domain count: " << localityDomainCount << std::endl;
        std::cout << "SMs per locality domain: " << localityDomainSmCount << std::endl;
    }

    // 两个输出初值均为 0。T400 上单独换成非零初值复核时，这两个查询返回 cudaErrorInvalidValue，
    // 初值没有变化。运行到此跳过不能单独证明设备成功返回了 0 个域。
    if (localityDomainCount == 0) {
        std::cout << "Waiving execution as the device does not support locality domains." << std::endl;
        return 2;
    }

    // Construct localized green contexts and streams
    std::vector<cudaExecutionContext_t> greenContexts(localityDomainCount);
    std::vector<cudaStream_t>           streams(localityDomainCount);
    {
        cudaDevResource smResource = {};
        // 先取得设备的 SM 资源。后面按硬件局部域筛选，每个 result[i] 是描述后续调度范围的资源对象。
        cudaDeviceGetDevResource(dev, &smResource, cudaDevResourceTypeSm);

        std::vector<cudaDevSmResourceGroupParams> params(localityDomainCount);
        for (size_t i = 0; i < localityDomainCount; i++) {
            // 清零后 smCount 为 0，按域选择时自动发现符合条件的数量。flags 告诉接口应解释 localityDomainId。
            std::memset(&params[i], 0, sizeof(params[i]));
            params[i].flags            = cudaDevSmResourceGroupLocalityDomainId;
            params[i].localityDomainId = static_cast<unsigned int>(i);
        }

        std::vector<cudaDevResource> result(localityDomainCount);
        cudaDevResource              remainder = {};

        // params[1] 请求设备 0 的域 1。实际拆出的组数、每组 SM 数和未分配的 remainder 要分别看。
        cudaDevSmResourceSplit(result.data(), localityDomainCount, &smResource, &remainder, 0, params.data());
        std::cout << "Device SMs split into " << localityDomainCount << " partitions" << std::endl;
        for (size_t i = 0; i < localityDomainCount; i++) {
            std::cout << " - result[" << i << "]: .localityDomainId = " << result[i].sm.localityDomainId
                      << ", .smCount = " << result[i].sm.smCount << std::endl;
        }
        if (remainder.sm.smCount > 0) {
            std::cout << " - remainder: .localityDomainId = none, .smCount = " << remainder.sm.smCount << std::endl;
        }

        for (size_t i = 0; i < localityDomainCount; i++) {
            cudaDevResourceDesc_t desc = nullptr;
            // 把 result[i] 转成资源描述符，创建 Green Context，再从该上下文创建执行流。
            cudaDevResourceGenerateDesc(&desc, &result[i], 1);
            cudaGreenCtxCreate(&greenContexts[i], desc, dev, 0);
            // 若 i=1，后续提交到 streams[1] 的任务使用这组计算资源。到此还没为任务放置任何数据。
            cudaExecutionCtxStreamCreate(&streams[i], greenContexts[i], cudaStreamNonBlocking, 0);
        }
    }

    // Inspect locality of streams
    {
        for (size_t i = 0; i < localityDomainCount; i++) {
            cudaDevResource streamSmResource = {};
            // 从流反查 SM 资源。先检查 flags 中是否有局部域标志，再读域号；域 0 本身也是一个合法编号。
            cudaStreamGetDevResource(streams[i], &streamSmResource, cudaDevResourceTypeSm);
            bool isStreamLocalized = (streamSmResource.sm.flags & cudaDevSmResourceGroupLocalityDomainId) != 0;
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
    // 每域一份 1 MiB。若解释成 float，每份可存 262144 个元素。不同池返回的地址没有相邻保证。
    size_t                     allocationSize = 1 << 20;
    std::vector<void *>        localizedPtrs(localityDomainCount);
    std::vector<cudaMemPool_t> pools(localityDomainCount);
    {
        for (size_t i = 0; i < localityDomainCount; i++) {
            cudaMemPoolProps poolProps                    = {};
            poolProps.allocType                           = cudaMemAllocationTypePinned;
            // 分配位置同时指定设备号和域号。这里的 i 与计算侧同序，便于用同一索引配对，但两者要分别配置。
            poolProps.location.type                       = cudaMemLocationTypeDeviceLocalityDomain;
            poolProps.location.localized.deviceId         = static_cast<unsigned char>(dev);
            poolProps.location.localized.localityDomainId = static_cast<unsigned char>(i);

            cudaMemPoolCreate(&pools[i], &poolProps);
            // pools[i] 指定从哪里分配，streams[i] 定义分配与同流操作的先后顺序。只换流无法替代选择内存池。
            cudaMallocFromPoolAsync(&localizedPtrs[i], allocationSize, pools[i], streams[i]);
            // CPU 等该流的分配完成后再查地址属性。同一条流内继续提交使用它的核函数时，可利用流内顺序。
            cudaStreamSynchronize(streams[i]);
        }
    }

    // Inspect locality of allocations
    {
        for (void *ptr : localizedPtrs) {
            cudaPointerAttributes pointerAttributes = {};
            // 查询成功后，localityDomainOrdinal 为 -1 表示未指定局部域。该信息描述存储，流的计算资源要另外查询。
            cudaPointerGetAttributes(&pointerAttributes, ptr);

            std::cout << "allocation 0x" << std::hex << reinterpret_cast<std::uintptr_t>(ptr) << std::dec;
            if (pointerAttributes.localityDomainOrdinal == -1) {
                std::cout << " is not localized." << std::endl;
            }
            else {
                std::cout << " is localized to locality domain " << pointerAttributes.localityDomainOrdinal
                          << std::endl;
            }
        }
    }

    // Clean up
    for (size_t i = 0; i < localizedPtrs.size(); i++) {
        // 原例只回查属性。实际使用可让 streams[1] 上的核函数访问 localizedPtrs[1]，测量访问延迟或带宽后再判断收益。
        // T400 的独立对照使用普通内存池，按数量划分 SM。两条普通流都观察到 SM 0～5，使用两个 Green Context
        // 后分别观察到 0～1 和 2～5。这验证了软件分组，尚未验证硬件局部域的显存放置和性能。
        cudaFreeAsync(localizedPtrs[i], streams[i]);
    }
    for (cudaStream_t stream : streams) {
        // 等待各流的异步释放完成，再销毁流、执行上下文和内存池。销毁顺序要覆盖最后一次访问的生命周期。
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    }
    for (cudaExecutionContext_t greenContext : greenContexts) {
        cudaExecutionCtxDestroy(greenContext);
    }
    for (cudaMemPool_t pool : pools) {
        cudaMemPoolDestroy(pool);
    }

    return 0;
}

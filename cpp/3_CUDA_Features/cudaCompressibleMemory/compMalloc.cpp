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
#include <cuda_runtime_api.h>
#include <helper_cuda.h>
#include <stdio.h>
#include <string.h>

// 从 saxpy.cu 的 main 进入 allocateCompressible，再回到这里看属性。同目录 cudaCompressibleMemory.html
// 可以逐步观察虚拟地址、物理分配、句柄引用与访问权限。和 vectorAddMMAP 相比，本例每个数组只有一段映射，
// 最值得看的是创建前怎样请求压缩，以及创建后如何确认这次分配实际具备该属性。
// 下面两个辅助函数都调用 setProp。分配时用它创建内存，清理时用它重新查询相应的分配粒度。
cudaError_t setProp(CUmemAllocationProp *prop, bool UseCompressibleMemory)
{
    CUdevice currentDevice;
    // 查询当前主机线程的 CUDA 上下文属于哪块 GPU。调用者已在 main 中通过 findCudaDevice 选好设备。
    // 驱动接口返回 CUresult，本例封装返回 cudaError_t。这里会把多种失败合并成同一个错误码，
    // 实际排查时应保留失败的接口名和原始返回值，避免看到 cudaErrorMemoryAllocation 就断言显存耗尽。
    if (cuCtxGetDevice(&currentDevice) != CUDA_SUCCESS)
        return cudaErrorMemoryAllocation;

    // 先清零未指定的属性，其中 compressionType 的默认值为 CU_MEM_ALLOCATION_COMP_NONE。
    // PINNED 是驱动虚拟内存管理 API 的分配类型。存储位置看 location，这里明确是当前 GPU 的设备内存。
    // 之前 cudaMallocHost 返回的是锁页主机内存，不能只靠看见 PINNED 这个词来判断数据放在哪里。
    memset(prop, 0, sizeof(CUmemAllocationProp));
    prop->type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop->location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop->location.id   = currentDevice;

    // 【1】true 时请求通用计算数据压缩。设备支持、此次分配具备属性、实际数据能压缩是三件事。
    // 合适的数据有机会降低显存带宽和 L2 资源压力。应用仍按完整数组长度申请、映射、寻址和释放。
    // 例如 160 MiB 的数组仍能按 10485760 个 float4 访问，不能根据猜测的压缩比把申请长度砍半。
    if (UseCompressibleMemory)
        prop->allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;

    return cudaSuccess;
}

// 【2】示例自己封装的分配函数。adr 是主机端指针变量的地址。调用者传入 &x、&y 或 &z，
// 成功时把可供 kernel 使用的设备虚拟地址写回 *adr。size 按字节传入，只在本函数内对齐。
// 第一轮和第二轮都走同一套 VMM 接口，以 UseCompressibleMemory 指定本次是否请求压缩。
cudaError_t allocateCompressible(void **adr, size_t size, bool UseCompressibleMemory)
{
    CUmemAllocationProp prop = {};
    cudaError_t         err  = setProp(&prop, UseCompressibleMemory);
    if (err != cudaSuccess)
        return err;

    // 【2.1】先按本次分配属性查询最小粒度，用来约束物理分配和映射的大小。
    // T400 上用普通属性实测为 2097152 字节，即 2 MiB。换设备或属性时重新查，不能把它当作固定页大小。
    size_t granularity = 0;
    if (cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS)
        return cudaErrorMemoryAllocation;
    // 对正数 size 向上取整到粒度的整数倍。先减 1 可避免已经对齐时再多分配一个单位。
    // 160 MiB 正好占 80 个单位，仍是 160 MiB。假设请求 161 MiB，就要 81 个单位即 162 MiB。
    // 原例固定输入大于 0。复用这个公式时需先处理 size 为 0 的情况，并留意 size_t 的运算范围。
    size = ((size - 1) / granularity + 1) * granularity;
    CUdeviceptr dptr;
    // 【2.2】预留一段连续的 GPU 虚拟地址，起点写到 dptr。后三个 0 依次使用默认对齐、不指定首选地址、
    // 保留标志置零。此时没有关联物理存储，即使已经有了地址，kernel 也不能解引用它。
    if (cuMemAddressReserve(&dptr, size, 0, 0, 0) != CUDA_SUCCESS)
        return cudaErrorMemoryAllocation;

    // 【2.3】按 prop 创建物理分配。allocationHandle 标识这份分配，dptr 标识地址范围，不能互换使用。
    // 两者此时还未关联。将来可以把同一份物理分配映射到其他预留地址，但本例只建立一条映射。
    CUmemGenericAllocationHandle allocationHandle;
    if (cuMemCreate(&allocationHandle, size, &prop, 0) != CUDA_SUCCESS)
        return cudaErrorMemoryAllocation;

    // Check if cuMemCreate was able to allocate compressible memory.
    // 【2.4】main 查询的是整块 GPU 的能力，这里回查刚创建的这一份物理分配。
    // 驱动可能因硬件资源限制等原因没有给它压缩属性，所以即便 cuMemCreate 成功也要回查。
    // 原例未单独检查下面的查询返回码。排查时先判断查询是否成功，再解释 allocationProp 的内容。
    if (UseCompressibleMemory) {
        CUmemAllocationProp allocationProp = {};
        cuMemGetAllocationPropertiesFromHandle(&allocationProp, allocationHandle);
        // 没有获得 GENERIC 时，样例直接跳过测试。获得该标志也只说明这份分配可用压缩机制，
        // 没有给出数据的实际压缩率。普通分配不进入这个分支。
        if (allocationProp.allocFlags.compressionType != CU_MEM_ALLOCATION_COMP_GENERIC) {
            printf("Could not allocate compressible memory... so waiving execution\n");
            exit(EXIT_WAIVED);
        }
    }

    // 【2.5】将整个地址区间 [dptr, dptr + size) 和物理分配关联起来。第三个参数 0 为分配内偏移。
    // 新映射还需要设置访问权限。先映射再授权，未授权时不要把 dptr 传给 GPU 读写。
    if (cuMemMap(dptr, size, 0, allocationHandle, 0) != CUDA_SUCCESS)
        return cudaErrorMemoryAllocation;

    // 【2.6】释放当前持有的句柄引用。上一步建立的映射仍引用物理内存，所以此时数据依然有存放位置。
    // 物理分配要等所有映射都解除、所有相关句柄引用都释放后才能回收。本例随后仍用 dptr 操作映射，
    // 后面不再使用 allocationHandle，也不需要把它返回 main。
    if (cuMemRelease(allocationHandle) != CUDA_SUCCESS)
        return cudaErrorMemoryAllocation;

    // 【2.7】授权对象是 location 指定的设备。PROT_READWRITE 允许该设备读写这个地址范围。
    // cuMemSetAccess 的最后一个参数 1 表示传入一条 CUmemAccessDesc，范围长度由第二个参数 size 给出。
    CUmemAccessDesc accessDescriptor;
    accessDescriptor.location.id   = prop.location.id;
    accessDescriptor.location.type = prop.location.type;
    accessDescriptor.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    if (cuMemSetAccess(dptr, size, &accessDescriptor, 1) != CUDA_SUCCESS)
        return cudaErrorMemoryAllocation;

    // 至此才把地址交给调用者。回到 saxpy.cu，核函数用普通的 float4 指针读写，压缩处理对它透明。
    // 若把示例改成长期运行的分配器，失败时还应按实际完成的步骤回收句柄、映射及预留地址。
    // 本例多处提前返回，不能直接把这些失败路径当作完整的生产级清理逻辑。
    *adr = (void *)dptr;
    return cudaSuccess;
}

// 【3】主机调用者应先确保 GPU 已用完数据。这里的 launchSaxpy 在返回前等过 stop 事件。
// 参数 ptr 对应之前返回的 dptr。此处不走 cudaFree，要分别解除映射并归还预留的虚拟地址。
cudaError_t freeCompressible(void *ptr, size_t size, bool UseCompressibleMemory)
{
    CUmemAllocationProp prop = {};
    cudaError_t         err  = setProp(&prop, UseCompressibleMemory);
    if (err != cudaSuccess)
        return err;

    // size 是原请求长度，重新向上对齐才能得到当初映射的长度。需要使用同一设备及匹配的分配属性。
    // 也可以在分配时记录对齐后的长度，避免释放时重新推算。注意 saxpy.cu 第一轮 z 的特殊分支。
    size_t granularity = 0;
    if (cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS)
        return cudaErrorMemoryAllocation;
    size = ((size - 1) / granularity + 1) * granularity;

    if (ptr == NULL)
        return cudaSuccess;
    // 先 cuMemUnmap，映射解除后这段虚拟地址仍被预留。本例已经释放句柄引用，且没有其他映射，
    // 于是物理分配可以回收。再 cuMemAddressFree 归还虚拟地址。前一步失败时 || 会短路，不再执行后一步。
    if (cuMemUnmap((CUdeviceptr)ptr, size) != CUDA_SUCCESS || cuMemAddressFree((CUdeviceptr)ptr, size) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    return cudaSuccess;
}

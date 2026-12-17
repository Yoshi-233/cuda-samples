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

#include "multidevicealloc_memmap.hpp"

// 把 x 向上取整到 y 的整数倍。例如 round_up(200000, 2097152) = 2097152。
// 与计算网格时的向上取整类似，这里最后乘回 y，得到的是字节数。示例假设 y 非零且计算不会溢出。
static size_t round_up(size_t x, size_t y) { return ((x + y - 1) / y) * y; }

/*
 * 跟踪 vectorAddMMAP.cpp 中对 A 的第一次调用。dptr 指向 CPU 上的变量 d_A，
 * cuMemAddressReserve 会把 GPU 虚拟首地址写回 *dptr。整个函数处理一个数组，B、C 稍后分别再调用一次。
 *
 * 同一段虚拟地址在各步骤之后的状态如下。
 *   cuMemAddressReserve   预留一段连续地址，尚未映射任何物理显存。
 *   cuMemCreate           在指定 GPU 上分配一段显存，返回代表这份分配的句柄。
 *   cuMemMap              把这一段挂到预留地址的相应位置，初始访问权限为空。
 *   cuMemRelease          放弃当前句柄引用，已有映射仍持有这份分配。
 *   cuMemSetAccess        给指定的 GPU 设置整段地址的读写权限，随后才能拷贝和计算。
 *
 * 固定大小的单卡数组通常直接用 cuMemAlloc 或 cudaMalloc。若单卡缓冲区需要保持首地址不变且逐渐扩容，
 * 可以预留更大的地址范围，按需在尾部增加映射并授权。本函数演示另一种用法，一次映射全部区段。
 */
CUresult simpleMallocMultiDeviceMmap(CUdeviceptr                 *dptr,
                                     size_t                      *allocationSize,
                                     size_t                       size,
                                     const std::vector<CUdevice> &residentDevices,
                                     const std::vector<CUdevice> &mappingDevices,
                                     size_t                       align)
{
    // status 记录接口返回值。min_granularity 的单位是字节，stripeSize 是每个设备列表项分到的字节数。
    CUresult status          = CUDA_SUCCESS;
    size_t   min_granularity = 0;
    size_t   stripeSize;

    // Setup the properties common for all the chunks
    // The allocations will be device pinned memory.
    // This property structure describes the physical location where the memory
    // will be allocated via cuMemCreate allong with additional properties In this
    // case, the allocation will be pinnded device memory local to a given device.
    // 这里仅填写分配属性，真正分配显存要等到 cuMemCreate。PINNED 要与 location 一起看。
    // DEVICE 表示物理存储位于指定 GPU，location.id 稍后逐卡填写。之前 cudaMallocHost 申请的是主机锁页内存。
    CUmemAllocationProp prop = {};
    prop.type                = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type       = CU_MEM_LOCATION_TYPE_DEVICE;

    // Get the minimum granularity needed for the resident devices
    // (the max of the minimum granularity of each participating device)
    // 第一轮遍历提供显存的设备，按它们各自的物理分配属性查询最小粒度。
    // 驱动把粒度写到 &granularity。本次 T400 查询到 2097152 字节，即 2 MiB，其他配置应重新查询。
    for (int idx = 0; idx < residentDevices.size(); idx++) {
        size_t granularity = 0;

        // get the minnimum granularity for residentDevices[idx]
        prop.location.id = residentDevices[idx];
        status           = cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (status != CUDA_SUCCESS) {
            goto done;
        }
        if (min_granularity < granularity) {
            min_granularity = granularity;
        }
    }

    // Get the minimum granularity needed for the accessing devices
    // (the max of the minimum granularity of each participating device)
    // 第二轮遍历将要访问这些显存的设备，继续保留两轮查询结果中的最大值。
    // 若两个设备分别要求 2 MiB 和 4 MiB 的整数倍，按 4 MiB 对齐就能满足这两者。
    // 本例单卡的两个列表都是 {0}，重复查询同一张卡不会把粒度累加为 4 MiB。
    for (size_t idx = 0; idx < mappingDevices.size(); idx++) {
        size_t granularity = 0;

        // get the minnimum granularity for mappingDevices[idx]
        prop.location.id = mappingDevices[idx];
        status           = cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (status != CUDA_SUCCESS) {
            goto done;
        }
        if (min_granularity < granularity) {
            min_granularity = granularity;
        }
    }

    // Round up the size such that we can evenly split it into a stripe size tha
    // meets the granularity requirements Essentially size = N *
    // residentDevices.size() * min_granularity is the requirement, since each
    // piece of the allocation will be stripeSize = N * min_granularity and the
    // min_granularity requirement applies to each stripeSize piece of the
    // allocation.
    /*
     * 为什么先乘设备数再向上取整？设有 k 个提供显存的列表项，每段都要满足粒度 G，还要等长。
     * 如果只把总长度取整到 G，分成两段后可能每段只剩 G/2。因此总长度要取整到 k × G 的倍数。
     *
     *   情形                     传入 size      取整单位 k × G      取整后的 size       每段 stripeSize
     *   单卡 T400 实测             200000 B          2 MiB               2 MiB                 2 MiB
     *   双卡且 G = 2 MiB 推算      200000 B          4 MiB               4 MiB                 2 MiB
     *   双卡且 G = 2 MiB 推算          12 GiB        4 MiB              12 GiB                 6 GiB
     *
     * 两张 8 GiB 卡各提供 6 GiB 的例子，只计算一个 12 GiB 数组。还要求每张卡有足够可用显存，
     * 两卡支持 VMM，访问方能访问另一张卡的显存。字节数写成 12ULL << 30，避免 32 位溢出。
     */
    size       = round_up(size, residentDevices.size() * min_granularity);
    stripeSize = size / residentDevices.size();

    // Return the rounded up size to the caller for use in the free
    // size 是形参副本。第一次调用把对齐后的长度写回 main 的 allocationSize，main 的 size 仍为 200000。
    // 这一步尚未分配完成，调用者还需要检查整个函数返回的 CUresult。
    if (allocationSize) {
        *allocationSize = size;
    }

    // Reserve the required contiguous VA space for the allocations
    // size 是整段预留长度，align 默认 0。最后两个 0 表示由驱动选择起始地址、保留的 flags 填 0。
    // 成功后 *dptr 已经是这段地址的起点，但还不能从 *dptr 拷贝数据或通过核函数访问 A[0]。
    status = cuMemAddressReserve(dptr, size, align, 0, 0);
    if (status != CUDA_SUCCESS) {
        goto done;
    }

    // Create and map the backings on each gpu
    // note: reusing CUmemAllocationProp prop from earlier with prop.type &
    // prop.location.type already specified.
    // 接下来每个列表项创建一份物理分配，并映射到连续虚拟地址中的一个等长区段。
    for (size_t idx = 0; idx < residentDevices.size(); idx++) {
        CUresult status2 = CUDA_SUCCESS;

        // Set the location for this chunk to this device
        prop.location.id = residentDevices[idx];

        // Create the allocation as a pinned allocation on this device
        // allocationHandle 标识这次物理分配。它提供给 cuMemMap 使用。传给核函数的是映射后的设备地址。
        // 这里传 stripeSize，只在 prop.location.id 这张卡上分配属于它的那一段。
        CUmemGenericAllocationHandle allocationHandle;
        status = cuMemCreate(&allocationHandle, stripeSize, &prop, 0);
        if (status != CUDA_SUCCESS) {
            goto done;
        }

        // Assign the chunk to the appropriate VA range and release the handle.
        // After mapping the memory, it can be referenced by virtual address.
        // Since we do not need to make any other mappings of this memory or export
        // it, we no longer need and can release the allocationHandle. The
        // allocation will be kept live until it is unmapped.
        /*
         * 第一个参数是本段虚拟起点。CUdeviceptr 在这里做字节加法，stripeSize 已是字节数。
         * 第二个参数是映射长度，第三个 0 表示从这份新物理分配的起点映射。最后一个 0 是保留标志。
         * 两次循环用不同句柄，所以虚拟起点会移动，物理分配内的偏移每次都是 0。
         *
         * 假设虚拟首地址为 0x10000000，residentDevices = {0, 1}，每段 2 MiB = 0x200000 字节。
         * 下图右端点不包含在各自区间内，地址仅用于演示。
         *
         *     0x10000000              0x10200000              0x10400000
         *          |------- idx = 0 -------|------- idx = 1 -------|
         *                     |                       |
         *                GPU 0 的分配             GPU 1 的分配
         *
         * 虚拟地址上相邻的 A[524287] 和 A[524288] 只差 4 字节，实际落在不同的分配中。
         * 要用到第二段至少需要 524289 个 float。原样例只有 50000 个，不能越过 N 去读对齐余量。
         */
        status = cuMemMap(*dptr + (stripeSize * idx), stripeSize, 0, allocationHandle, 0);

        // the handle needs to be released even if the mapping failed.
        // cuMemCreate 成功后必须处理句柄。映射成功时，映射本身仍引用物理显存，释放手中的句柄不会断开映射。
        // 映射失败时也要释放句柄，避免泄漏这次分配。先用 status2 保存释放结果，防止覆盖原来的映射错误。
        status2 = cuMemRelease(allocationHandle);
        if (status == CUDA_SUCCESS) {
            // cuMemRelease should not have failed here
            // as the handle was just allocated successfully
            // however return an error if it does.
            status = status2;
        }

        // Cleanup in case of any mapping failures.
        if (status != CUDA_SUCCESS) {
            goto done;
        }
    }

    {
        // Each accessDescriptor will describe the mapping requirement for a single
        // device
        // 每个需要访问的设备对应一条权限描述。即使物理显存来自两张卡，只给 GPU 0 授权时也只需一条。
        std::vector<CUmemAccessDesc> accessDescriptors;
        accessDescriptors.resize(mappingDevices.size());

        // Prepare the access descriptor array indicating where and how the backings
        // should be visible.
        for (size_t idx = 0; idx < mappingDevices.size(); idx++) {
            // Specify which device we are adding mappings for.
            accessDescriptors[idx].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            accessDescriptors[idx].location.id   = mappingDevices[idx];

            // Specify both read and write access.
            accessDescriptors[idx].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        }

        // Apply the access descriptors to the whole VA range.
        // 所有区段都已映射。第二个参数是总字节数，最后一个参数是描述符个数。
        // 在 T400 上用临时副本调用 cuMemGetAccess 查询，映射并释放句柄后权限为 0（NONE），
        // 本调用成功后变为 3（READWRITE）。仅完成 cuMemMap 还不能让 GPU 直接读取数据。
        status = cuMemSetAccess(*dptr, size, &accessDescriptors[0], accessDescriptors.size());
        if (status != CUDA_SUCCESS) {
            goto done;
        }
    }

done:
    // 任一步失败都从这里返回原错误。示例尝试清理整个预留范围，未单独记录成功映射了多少段。
    // 工程中应跟踪已预留的范围和每个成功映射的区段。中途失败时先撤销已有映射，再归还完整地址范围。
    if (status != CUDA_SUCCESS) {
        if (*dptr) {
            simpleFreeMultiDeviceMmap(*dptr, size);
        }
    }

    return status;
}

CUresult simpleFreeMultiDeviceMmap(CUdeviceptr dptr, size_t size)
{
    CUresult status = CUDA_SUCCESS;

    // Unmap the mapped virtual memory region
    // Since the handles to the mapped backing stores have already been released
    // by cuMemRelease, and these are the only/last mappings referencing them,
    // The backing stores will be freed.
    // Since the memory has been unmapped after this call, accessing the specified
    // va range will result in a fault (unitll it is remapped).
    // 结合上面的 cuMemRelease 理解。这里解除的是映射，原函数已释放各段的句柄引用。
    // 本例没有其他映射或句柄，最后一份引用消失后，物理分配随之释放。此时虚拟地址仍处于预留状态。
    status = cuMemUnmap(dptr, size);
    if (status != CUDA_SUCCESS) {
        return status;
    }
    // Free the virtual address region.  This allows the virtual address region
    // to be reused by future cuMemAddressReserve calls.  This also allows the
    // virtual address region to be used by other allocation made through
    // opperating system calls like malloc & mmap.
    // 使用与 cuMemAddressReserve 对应的首地址和完整长度，归还虚拟地址范围。此后不能再使用旧地址。
    status = cuMemAddressFree(dptr, size);
    if (status != CUDA_SUCCESS) {
        return status;
    }

    return status;
}

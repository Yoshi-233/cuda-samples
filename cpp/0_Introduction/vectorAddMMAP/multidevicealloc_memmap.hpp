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

#pragma once
#include <cuda.h>
#include <vector>

/*
 * 从 vectorAddMMAP.cpp 里的 simpleMallocMultiDeviceMmap(&d_A, &allocationSize, size, ...) 读到这里。
 * 这是 NVIDIA 示例在 .cpp 中写的辅助函数。CUDA Driver API 提供了它内部使用的 cuMem* 接口。
 *
 *   dptr             传 &d_A。成功后 d_A 是整段连续 GPU 虚拟地址的起点，核函数用它访问 A[i]。
 *   allocationSize   可选的输出参数，记录向上取整后的总字节数，释放整段地址时要用到它。
 *   size             调用方需要的最少字节数，按值传递。50000 个 float 需要 200000 字节。
 *   residentDevices  顺序指定哪几张卡提供物理显存。main 里的实参叫 backingDevices。
 *   mappingDevices   指定允许读写整段地址的 GPU。这个列表决定访问权限，核函数在哪张卡运行由上下文决定。
 *   align            预留地址时的起点对齐要求，省略时为 0，由驱动选择默认对齐方式。
 *
 * 例如 residentDevices = {0, 1}，mappingDevices = {0}，每张卡各提供一半显存，
 * GPU 0 获得两段的读写权限。下面原图里的 D1、D2、D3 是三个等长区段，右端 rounding 是对齐余量。
 * 返回的 CUresult 等于 CUDA_SUCCESS 时才能使用输出地址。调用方应保留实际分配长度供释放使用。
 */

////////////////////////////////////////////////////////////////////////////
//! Allocate virtually contiguous memory backed on separate devices
//! @return CUresult error code on failure.
//! @param[out] dptr            Virtual address reserved for allocation
//! @param[out] allocationSize  Actual amount of virtual address space reserved.
//!                             AllocationSize is needed in the free operation.
//! @param[in] size             The minimum size to allocate (will be rounded up
//! to accomodate
//!                             required granularity).
//! @param[in] residentDevices  Specifies what devices the allocation should be
//! striped across.
//! @param[in] mappingDevices   Specifies what devices need to read/write to the
//! allocation.
//! @align                      Additional allignment requirement if desired.
//! @note       The VA mappings will look like the following:
//!
//!     v-stripeSize-v                v-rounding -v
//!     +-----------------------------------------+
//!     |      D1     |      D2     |      D3     |
//!     +-----------------------------------------+
//!     ^-- dptr                      ^-- dptr + size
//!
//! Each device in the residentDevices list will get an equal sized stripe.
//! Excess memory allocated will be  that meets the minimum
//! granularity requirements of all the devices.
//!
//! @note uses cuMemGetAllocationGranularity cuMemCreate cuMemMap and
//! cuMemSetAccess
//!   function calls to organize the va space
//!
//! @note uses cuMemRelease to release the allocationHandle.  The allocation
//! handle
//!   is not needed after its mappings are set up.
////////////////////////////////////////////////////////////////////////////
CUresult simpleMallocMultiDeviceMmap(CUdeviceptr                 *dptr,
                                     size_t                      *allocationSize,
                                     size_t                       size,
                                     const std::vector<CUdevice> &residentDevices,
                                     const std::vector<CUdevice> &mappingDevices,
                                     size_t                       align = 0);

/*
 * 复用示例，假设两张卡均支持 VMM、各有至少 6 GiB 可用显存，且 GPU 0 能访问 GPU 1。
 * 在 GPU 0 的上下文中申请一个连续的 12 GiB 缓冲区，按 2 MiB 粒度推算，两段各为 6 GiB。
 *
 *   CUdeviceptr ptr = 0;
 *   size_t mappedBytes = 0;
 *   const std::vector<CUdevice> owners{0, 1}, readersAndWriters{0};
 *   checkCudaErrors(simpleMallocMultiDeviceMmap(&ptr, &mappedBytes, 12ULL << 30, owners, readersAndWriters));
 *   // 使用 ptr，等相关工作全部完成后再执行下一行。
 *   checkCudaErrors(simpleFreeMultiDeviceMmap(ptr, mappedBytes));
 *
 * 此处只说明一个缓冲区的分配。若存满 float，元素数为 3221225472，已超出原核函数的 int N 范围。
 * 实际计算要分批或同时扩宽主机与核函数的长度和下标类型。复用时还需处理分配中途失败的清理。
 */

////////////////////////////////////////////////////////////////////////////
//! Frees resources allocated by simpleMallocMultiDeviceMmap
//! @CUresult CUresult error code on failure.
//! @param[in] dptr  Virtual address reserved by simpleMallocMultiDeviceMmap
//! @param[in] size  allocationSize returned by simpleMallocMultiDeviceMmap
////////////////////////////////////////////////////////////////////////////
// 释放时传地址值 d_A 和整段长度 allocationSize。先等用到这段显存的拷贝、计算全部完成。
// simpleFreeMultiDeviceMmap 先解除映射，再归还虚拟地址，和 simpleMallocMultiDeviceMmap 配套使用。
CUresult simpleFreeMultiDeviceMmap(CUdeviceptr dptr, size_t size);

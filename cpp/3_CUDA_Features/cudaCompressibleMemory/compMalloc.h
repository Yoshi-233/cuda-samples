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

#ifndef COMP_MALLOC_H
#define COMP_MALLOC_H

// 这两个函数由 compMalloc.cpp 实现。saxpy.cu 使用 Runtime 的 cudaError_t 接口风格，
// 内部通过 Driver API 管理地址和物理分配。size 都以字节计，两次传入同一份数组的原始请求长度。
// allocateCompressible 接收设备指针变量的地址，例如 (void **)&x。成功时 x 可供 GPU 使用。
// UseCompressibleMemory 决定是否请求 GENERIC 属性。两种取值都走 VMM，只有 true 时回查压缩属性。
cudaError_t allocateCompressible(void **adr, size_t size, bool UseCompressibleMemory);
// 回收时传入 x 本身。调用者先等待相关 GPU 操作完成，并保持与分配时匹配的设备和属性，
// 根据这些条件重新计算对齐长度，再解除映射、释放地址。函数不会把调用者持有的旧指针自动置空。
cudaError_t freeCompressible(void *ptr, size_t size, bool UseCompressibleMemory);

#endif

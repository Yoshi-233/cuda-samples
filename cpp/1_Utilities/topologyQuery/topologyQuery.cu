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
 * This sample demonstrates how to use query information on the current system
 * topology using a SDK 8.0 API.
 */

/*
 * deviceQuery 主要问一张 GPU 有哪些资源。这里沿两端的连接查能力。
 * 第一段指定源 GPU 和目标 GPU，查询 P2P 访问、相对性能和原子操作支持。
 * 第二段指定一张 GPU，查询它与主机之间的连接是否原生支持原子操作。
 * 两段都由 CPU 调用 Runtime API，只读属性，不分配显存、不发起传输，也没有启动核函数。
 */

// includes CUDA
#include <cuda_runtime.h>

// includes, project
#include <helper_cuda.h>
#include <helper_functions.h> // helper for shared that are common to CUDA Samples

int main(int argc, char **argv)
{
    // deviceCount 是当前进程可见的 CUDA 设备数。checkCudaErrors 检查返回码，结果通过地址写回。
    int deviceCount = 0;
    checkCudaErrors(cudaGetDeviceCount(&deviceCount));

    // Enumerates Device <-> Device links
    /*
     * device1 是发起访问的源设备，device2 是目标设备。相同的两个编号不能用于这个 P2P 查询。
     * 可见两张卡时，按循环顺序考察 (0,0)、(0,1)、(1,0)、(1,1)，跳过首尾两对。
     * 对 0 → 1 和 1 → 0 各查三项，因此会调用六次 cudaDeviceGetP2PAttribute。
     * 只有一张卡时，唯一的 (0,0) 直接 continue。此时仍会执行下方的 GPU 与主机查询。
     */
    for (int device1 = 0; device1 < deviceCount; device1++) {
        for (int device2 = 0; device2 < deviceCount; device2++) {
            if (device1 == device2)
                continue;

            // 这三个局部变量只保存本轮、当前方向的查询结果。换方向后会重新填写。
            int perfRank        = 0;
            int atomicSupported = 0;
            int accessSupported = 0;

            // 参数依次是结果地址、属性枚举、源设备号、目标设备号。
            // 例如源为 0、目标为 1，关心的是 GPU 0 上的线程能否直接访问 GPU 1 的显存。
            // 查询本身不会开通访问权限。回看 simpleP2P，实际使用时另有 cudaDeviceEnablePeerAccess。
            checkCudaErrors(
                cudaDeviceGetP2PAttribute(&accessSupported, cudaDevP2PAttrAccessSupported, device1, device2));
            // 相对性能等级越小越好，0 表示最佳等级。这个数没有 GB/s 或微秒单位，无法换算出实测带宽。
            checkCudaErrors(cudaDeviceGetP2PAttribute(&perfRank, cudaDevP2PAttrPerformanceRank, device1, device2));
            // 远端显存能被读写，并不保证连接支持全部原生原子操作。因此要单独查这一项。
            // 这里的 1 表示全部支持。CUDA 13.2 还可用 cudaDevP2PAttrOnlyPartialNativeAtomicSupported
            // 区分只支持部分操作的情况，本例没有继续细分。
            checkCudaErrors(
                cudaDeviceGetP2PAttribute(&atomicSupported, cudaDevP2PAttrNativeAtomicSupported, device1, device2));

            // 三项都查完才决定是否打印。若 accessSupported 为 0，这一方向整段输出都会省略。
            // 输出中的 <-> 是固定文字，每一组数值只对应本轮的 device1 → device2。
            if (accessSupported) {
                std::cout << "GPU" << device1 << " <-> GPU" << device2 << ":" << std::endl;
                std::cout << "  * Atomic Supported: " << (atomicSupported ? "yes" : "no") << std::endl;
                std::cout << "  * Perf Rank: " << perfRank << std::endl;
            }
        }
    }

    // Enumerates Device <-> Host links
    // 主机这一端已经确定，换用 cudaDeviceGetAttribute，每张卡只查一次。单卡时也会输出 GPU0 <-> CPU。
    for (int device = 0; device < deviceCount; device++) {
        // 这里的 atomicSupported 是新变量，和上面内层循环中的同名变量属于不同作用域。
        // 传入 &atomicSupported，让 Runtime 把 GPU 与主机之间的原生原子操作支持情况写到这个 int 中。
        // cudaSuccess 表示查询成功。即使成功，写回的值也可以是 0，这时下面打印 no。
        int atomicSupported = 0;
        checkCudaErrors(cudaDeviceGetAttribute(&atomicSupported, cudaDevAttrHostNativeAtomicSupported, device));
        // 例如 CPU 和 GPU 都想更新主机内存中的同一个计数器，就要关心跨设备的原子性。
        // 能映射锁页主机内存只说明 GPU 可以访问它。还需核对内存类型、具体操作和原子操作的作用域。
        // 即使这里打印 no，GPU 内部的线程仍可以对本卡显存中的计数器使用 atomicAdd。
        std::cout << "GPU" << device << " <-> CPU:" << std::endl;
        std::cout << "  * Atomic Supported: " << (atomicSupported ? "yes" : "no") << std::endl;
    }

    return 0;
}

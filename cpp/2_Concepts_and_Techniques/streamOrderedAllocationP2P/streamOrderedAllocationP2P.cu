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
 * This sample demonstrates peer-to-peer access of stream ordered memory
 * allocated with cudaMallocAsync and cudaMemPool family of APIs through simple
 * kernel which does peer-to-peer to access & scales vector elements.
 */

// System includes
#include <assert.h>
#include <iostream>
#include <map>
#include <set>
#include <stdio.h>
#include <utility>

// CUDA runtime
#include <cuda_runtime.h>

// helper functions and utilities to work with CUDA
#include <helper_cuda.h>
#include <helper_functions.h>

/*
 * 阅读顺序建议从 memPoolP2PCopy 开始，跟到 copyP2PAndScale，再回头看 getP2PCapableGpuPair 的筛选条件。
 * 上一例用多个进程共享池和分配。本例由一个进程管理两张 GPU，主机代码可以同时保存两张卡上的指针。
 * 以下按选中了 GPU 0 和 GPU 1 推演。实际编号由 p2pDevices.first 和 p2pDevices.second 决定。
 *
 * GPU 0 的 stream1    分配 src → 从 CPU 拷入数据 → 记录事件
 *                                                   ↓
 * GPU 1 的 stream2    分配 dst ────────────────→ 等待事件 → 读 src、写 dst → 回传 → 释放
 *
 * 看懂两条依赖即可。cudaMemPoolSetAccess 决定 GPU 1 能访问哪个池，cudaStreamWaitEvent 决定何时能读输入。
 * 同目录 streamOrderedAllocationP2P.html 可以沿两条流跟踪下标 263，分别观察缺少权限和缺少等待的影响。
 */

// Simple kernel to demonstrate copying cudaMallocAsync memory via P2P to peer
// device
__global__ void copyP2PAndScale(const int *src, int *dst, int N)
{
    // 此核函数在 GPU 1 上执行。下标从 0 开始，块 1 的线程 7 负责 idx = 1 × 256 + 7 = 263。
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        // scale & store src vector.
        // 假设为演示手动设 a[263] = 7。该线程从 GPU 0 的 src 起点偏移 263 × 4 = 1052 字节处读到 7，
        // 在 GPU 1 上计算 2 × 7 = 14，写入 GPU 1 的 dst[263]。两个数组的基地址不同，字节偏移相同。
        // P2P 发生在读取 src[idx] 时。代码没有先把整个 src 复制到 GPU 1，也无需经主机内存中转。
        dst[idx] = 2 * src[idx];
    }
}

// Map of device version to device number
// 名字里的 Identical 指这里按计算能力 (major, minor) 分组，型号和显存容量都没有参与比较。
std::multimap<std::pair<int, int>, int> getIdenticalGPUs()
{
    int numGpus = 0;
    checkCudaErrors(cudaGetDeviceCount(&numGpus));

    std::multimap<std::pair<int, int>, int> identicalGpus;

    for (int i = 0; i < numGpus; i++) {
        int isMemPoolSupported = 0;
        // 函数返回值供 checkCudaErrors 检查，设备是否支持内存池写入第一个参数指向的整数。
        checkCudaErrors(cudaDeviceGetAttribute(&isMemPoolSupported, cudaDevAttrMemoryPoolsSupported, i));

        // Filter unsupported devices
        if (isMemPoolSupported) {
            int major = 0, minor = 0;
            checkCudaErrors(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, i));
            checkCudaErrors(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, i));
            // multimap 允许同一个键出现多次。例如两张计算能力为 7.5 的 GPU 可以分别记录为 (7,5) → 0、1。
            identicalGpus.emplace(std::make_pair(major, minor), i);
        }
    }

    return identicalGpus;
}

std::pair<int, int> getP2PCapableGpuPair()
{
    constexpr size_t kNumGpusRequired = 2;

    auto gpusByArch = getIdenticalGPUs();

    auto it  = gpusByArch.begin();
    auto end = gpusByArch.end();

    auto bestFit = std::make_pair(it, it);
    // use std::distance to find the largest number of GPUs amongst architectures
    auto distance = [](decltype(bestFit) p) { return std::distance(p.first, p.second); };

    // Read each unique key/pair element in order
    // equal_range 返回这一组的左闭右开迭代器区间，distance 数出组内设备数。upper_bound 直接跳到下一组。
    // 先选数量最多的组。数量相同时，下面的 <= 会保留后遇到的组，也就是计算能力较高的那组。
    for (; it != end; it = gpusByArch.upper_bound(it->first)) {
        // first and second are iterators bounded within the architecture group
        auto testFit = gpusByArch.equal_range(it->first);
        // Always use devices with highest architecture version or whichever has the
        // most devices available
        if (distance(bestFit) <= distance(testFit))
            bestFit = testFit;
    }

    // 这是该示例的选卡策略。只有一张 T400 时，即使支持内存池也会在这里跳过，后续双卡数据均为推演。
    if (distance(bestFit) < kNumGpusRequired) {
        printf("No Two or more GPUs with same architecture capable of cuda Memory "
               "Pools found."
               "\nWaiving the sample\n");
        exit(EXIT_WAIVED);
    }

    std::set<int> bestFitDeviceIds;

    // check & select peer-to-peer access capable GPU devices.
    int devIds[2];
    for (auto itr = bestFit.first; itr != bestFit.second; itr++) {
        int deviceId = itr->second;
        checkCudaErrors(cudaSetDevice(deviceId));

        std::for_each(itr, bestFit.second, [&deviceId, &bestFitDeviceIds, &kNumGpusRequired](decltype(*itr) mapPair) {
            if (deviceId != mapPair.second) {
                int access = 0;
                // 第 2 个参数是发起访问的 GPU，第 3 个参数是显存所在的 GPU。access = 1 表示支持该方向。
                // 注意方向。按 0、1 枚举时，此处检查 0 能否访问 1，后面的核函数却在 1 上读 0。
                // 复用时应核实实际所需的 cudaDeviceCanAccessPeer(&access, 1, 0)，单向结果不能代替反向查询。
                checkCudaErrors(cudaDeviceCanAccessPeer(&access, deviceId, mapPair.second));
                printf("Device=%d %s Access Peer Device=%d\n", deviceId, access ? "CAN" : "CANNOT", mapPair.second);
                if (access && bestFitDeviceIds.size() < kNumGpusRequired) {
                    bestFitDeviceIds.emplace(deviceId);
                    bestFitDeviceIds.emplace(mapPair.second);
                }
                else {
                    printf("Ignoring device %i (max devices exceeded)\n", mapPair.second);
                }
            }
        });

        if (bestFitDeviceIds.size() >= kNumGpusRequired) {
            // set 按设备编号升序遍历。返回的 first 放输入，second 放输出并执行核函数。
            printf("Selected p2p capable devices - ");
            int i = 0;
            for (auto devicesItr = bestFitDeviceIds.begin(); devicesItr != bestFitDeviceIds.end(); devicesItr++) {
                devIds[i++] = *devicesItr;
                printf("deviceId = %d  ", *devicesItr);
            }
            printf("\n");
            break;
        }
    }

    // if bestFitDeviceIds.size() == 0 it means the GPUs in system are not p2p
    // capable, hence we add it without p2p capability check.
    // 按实际分支看，选定组中找不到可用组合会直接跳过，程序没有另走主机中转的路径。
    if (!bestFitDeviceIds.size()) {
        printf("No Two or more Devices p2p capable found.. exiting..\n");
        exit(EXIT_WAIVED);
    }

    auto p2pGpuPair = std::make_pair(devIds[0], devIds[1]);

    return p2pGpuPair;
}

int memPoolP2PCopy()
{
    int          *dev0_srcVec, *dev1_dstVec; // Device buffers
    cudaStream_t  stream1, stream2;
    cudaMemPool_t memPool;
    cudaEvent_t   waitOnStream1;

    // Allocate CPU memory.
    // 每个数组 1,048,576 个 int，每项 4 字节，共 4,194,304 字节，即 4 MiB。a 和 output 位于主机内存。
    size_t nelem = 1048576;
    size_t bytes = nelem * sizeof(int);

    int *a      = (int *)malloc(bytes);
    int *output = (int *)malloc(bytes);

    /* Initialize the vectors. */
    // rand() 和 RAND_MAX 都是整数。除非恰好取到 RAND_MAX，否则整除结果为 0。
    // 单独用本机 C 库从种子 1 复现，a[263] = 552473416 / 2147483647 = 0，全部 1,048,576 项都为 0。
    // 这样的输入难以发现读错下标的问题。下面用 7 → 14 解释数据路径，原例的初始化代码保持不变。
    for (int n = 0; n < nelem; n++) {
        a[n] = rand() / (int)RAND_MAX;
    }

    auto p2pDevices = getP2PCapableGpuPair();
    printf("selected devices = %d & %d\n", p2pDevices.first, p2pDevices.second);
    // 先让当前 CPU 线程选中 GPU 0。在这张卡上创建事件和 stream1，事件在这里用来标记输入就绪。
    checkCudaErrors(cudaSetDevice(p2pDevices.first));
    checkCudaErrors(cudaEventCreate(&waitOnStream1));

    checkCudaErrors(cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking));

    // Get the default mempool for device p2pDevices.first from the pair
    // 获取 GPU 0 已有的默认池句柄，留给后面的 cudaMemPoolSetAccess 使用。获取句柄本身不分配这 4 MiB。
    checkCudaErrors(cudaDeviceGetDefaultMemPool(&memPool, p2pDevices.first));

    // Allocate memory in a stream from the pool set above.
    // 三参数版本使用 stream1 所属设备的当前池。程序没有切换当前池，因此这里用的是 GPU 0 的默认池。
    checkCudaErrors(cudaMallocAsync(&dev0_srcVec, bytes, stream1));

    // 同一条流依次执行分配、从主机拷入、记录事件。CPU 调用 cudaEventRecord 返回时，拷入可能仍在执行。
    // a 由普通 malloc 分配，驱动可能在拷贝时暂存数据。判断输入何时就绪依靠流中的事件顺序。
    checkCudaErrors(cudaMemcpyAsync(dev0_srcVec, a, bytes, cudaMemcpyHostToDevice, stream1));
    checkCudaErrors(cudaEventRecord(waitOnStream1, stream1));

    // 切换当前设备不会移动或释放 GPU 0 的数据。dev0_srcVec、memPool、waitOnStream1 仍指向原来的资源。
    checkCudaErrors(cudaSetDevice(p2pDevices.second));
    checkCudaErrors(cudaStreamCreateWithFlags(&stream2, cudaStreamNonBlocking));

    // Allocate memory in p2pDevices.second device
    // GPU 1 为输出单独分配 4 MiB。这一步不读取输入，可排在等待事件之前。
    checkCudaErrors(cudaMallocAsync(&dev1_dstVec, bytes, stream2));

    // Setup peer mappings for p2pDevices.second device
    // 先看两个对象。memPool 来自 GPU 0，desc.location 指定谁要访问它，这里是 GPU 1。
    // 该权限适用于这个池里已有和将来的分配。内存池的跨卡访问需要单独配置，不能只靠 cudaDeviceEnablePeerAccess。
    cudaMemAccessDesc desc;
    memset(&desc, 0, sizeof(cudaMemAccessDesc));
    desc.location.type = cudaMemLocationTypeDevice;
    desc.location.id   = p2pDevices.second;
    desc.flags         = cudaMemAccessFlagsProtReadWrite;
    // 末尾的 1 表示传入一条访问描述。原例允许读写，当前核函数只读取对端的 src。
    checkCudaErrors(cudaMemPoolSetAccess(memPool, &desc, 1));

    printf("> copyP2PAndScale kernel running ...\n");
    // 本例恰好整除，1,048,576 / 256 = 4096 个块。这里先做整数除法，ceil 无法补回已经舍掉的余数。
    // 若推广到任意正长度，常用 (nelem + block.x - 1) / block.x 向上取整，再由 idx < N 保护末块。
    dim3 block(256);
    dim3 grid((unsigned int)ceil(nelem / (int)block.x));
    // GPU 1 的 stream2 等 GPU 0 的事件。只有等待点之后的工作依赖该事件，CPU 可以继续提交命令。
    // 缺少池权限，GPU 1 可能无法读取 src。缺少这条依赖，即使有权限也可能读到尚未拷完的输入。
    checkCudaErrors(cudaStreamWaitEvent(stream2, waitOnStream1));
    // 传入两个不同设备的地址。核函数使用 stream2，在 GPU 1 上运行。0 表示没有额外的动态共享内存。
    copyP2PAndScale<<<grid, block, 0, stream2>>>(dev0_srcVec, dev1_dstVec, nelem);

    // stream2 中核函数先写完 dev1_dstVec，再回传给 CPU 的 output。按教学设值，output[263] 应为 14。
    checkCudaErrors(cudaMemcpyAsync(output, dev1_dstVec, bytes, cudaMemcpyDeviceToHost, stream2));
    // 为什么两次释放都能放在 stream2？输入在 stream1 分配，经事件传递依赖，最后一次读取在 stream2 的核函数中。
    // 输出最后一次读取是上面的回传。两个释放都排在对应的最后一次使用之后，输入仍归还给 GPU 0 的池。
    checkCudaErrors(cudaFreeAsync(dev0_srcVec, stream2));
    checkCudaErrors(cudaFreeAsync(dev1_dstVec, stream2));
    // CPU 在此等 stream2 完成回传和释放，随后才能检查 output。无需在提交核函数前让 CPU 先等 GPU 0 空闲。
    checkCudaErrors(cudaStreamSynchronize(stream2));

    /* Compare the results */
    printf("> Checking the results from copyP2PAndScale() ...\n");

    for (int n = 0; n < nelem; n++) {
        if ((2 * a[n]) != output[n]) {
            printf("mismatch i = %d expected = %d val = %d\n", n, 2 * a[n], output[n]);
            return EXIT_FAILURE;
        }
    }

    // 主机数组用 free，设备数组已通过 cudaFreeAsync 归还各自的池。默认池由 CUDA 管理。
    // 原例销毁了两条流，未显式销毁事件。若在常驻服务中反复调用，还应在用完后销毁 waitOnStream1。
    free(a);
    free(output);
    checkCudaErrors(cudaStreamDestroy(stream1));
    checkCudaErrors(cudaStreamDestroy(stream2));
    printf("PASSED\n");

    return EXIT_SUCCESS;
}

int main(int argc, char **argv)
{
    int ret = memPoolP2PCopy();
    return ret;
}

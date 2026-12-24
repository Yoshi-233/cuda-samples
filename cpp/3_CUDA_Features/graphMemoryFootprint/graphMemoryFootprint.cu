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

// System includes
#include <assert.h>
#include <stdio.h>

// helper functions and utilities to work with CUDA
#include <helper_cuda.h>
#include <helper_functions.h>

// 从 main 的四次调用顺着看。先比较指针，再比较物理内存读数，最后区分图结束、分配释放和驱动回收。
// 同目录的 graphMemoryFootprint.html 可以逐步查看四组读数，还能切换分配先后顺序和逐流同步对照。
// 下面的数字来自 T400、CUDA 13.2。每次分配 64 MiB。NUM_GRAPHS 是创建数量，实际启动次数要看每个循环。
#define NUM_GRAPHS        8
#define THREADS_PER_BLOCK 512

void printMemoryFootprint(int device)
{
    // footprint 是主机上的输出变量。这里读的是当前进程在指定设备上的图内存统计值，单位为字节。
    size_t footprint;
    // 对照 CUDA 13.2 的 driver_types.h，枚举 0 对应 cudaGraphMemAttrUsedMemCurrent。
    // 它表示当前至少被一张图映射的物理内存量。同一份物理空间映射给多张图时，不能把虚拟地址范围简单相加。
    // 枚举 2 对应 cudaGraphMemAttrReservedMemCurrent，表示驱动为图分配保留的物理内存量。
    // 1、3 分别是前两项自上次重置以来的峰值。原例只查询 0，运行时的上下文、其他普通分配另计。
    checkCudaErrors(cudaDeviceGetGraphMemAttribute(device, (cudaGraphMemAttributeType)0, &footprint));
    // 返回值由 checkCudaErrors 检查，实际读数写入 footprint。例如 67,108,864 字节除以 1024² 得到 64 MiB。
    printf("    FOOTPRINT: %lu bytes\n", footprint);
}

// 四组图共用这套分配要求。先清零未用字段，再指定每次的字节数、设备编号和位置类型。
void prepareAllocParams(cudaMemAllocNodeParams *allocParams, size_t bytes, int device)
{
    memset(allocParams, 0, sizeof(*allocParams));

    allocParams->bytesize                = bytes;
    // Pinned 与下面的 Device 组合表示在指定设备上分配。这里传给图节点的参数描述 GPU 显存。
    allocParams->poolProps.allocType     = cudaMemAllocationTypePinned;
    allocParams->poolProps.location.id   = device;
    allocParams->poolProps.location.type = cudaMemLocationTypeDevice;
}

// 实验一的整张图只有四个节点，依次是分配 A → 释放 A → 分配 B → 释放 B。
void createVirtAddrReuseGraph(cudaGraphExec_t *graphExec, size_t bytes, int device)
{
    cudaGraph_t            graph;
    cudaGraphNode_t        allocNodeA, allocNodeB, freeNodeA, freeNodeB;
    cudaMemAllocNodeParams allocParams;
    float                 *d_a, *d_b;

    checkCudaErrors(cudaGraphCreate(&graph, 0));
    prepareAllocParams(&allocParams, bytes, device);

    // NULL 和 0 说明分配 A 是起点。添加节点时 CUDA 把设备虚拟地址写回 allocParams.dptr。
    checkCudaErrors(cudaGraphAddMemAllocNode(&allocNodeA, graph, NULL, 0, &allocParams));
    // 复用同一份参数结构之前先保存 A 的地址。此时还在建图，尚未执行设备上的分配和释放。
    d_a = (float *)allocParams.dptr;
    // 把释放 A 排在分配 A 之后。这里故意省去计算，专门观察两次分配的地址能否复用。
    checkCudaErrors(cudaGraphAddMemFreeNode(&freeNodeA, graph, &allocNodeA, 1, (void *)d_a));

    // The dependency between the allocation of d_b and the free of d_a allows d_b
    // to reuse the same VA.
    // 关键是 B 直接依赖 freeNodeA。图的执行顺序保证 A 的生存期先结束，然后 B 才开始。
    // 临时对照把顺序改为分配 A → 分配 B → 释放 A → 释放 B，A、B 同时有效时需要各自的空间。
    checkCudaErrors(cudaGraphAddMemAllocNode(&allocNodeB, graph, &freeNodeA, 1, &allocParams));
    d_b = (float *)allocParams.dptr;

    // 这次比较在实例化之前就能进行。相等说明两个设备指针数值相同，不能单凭它判断底层物理页。
    // 原例在 T400 上地址相同，临时对照中地址不同。即使地址复用，也不能依赖上次分配的旧内容。
    if (d_a == d_b) {
        printf("Check confirms that d_a and d_b share a virtual address.\n");
    }
    else {
        printf("Check shows that d_a and d_b DO NOT share a virtual address.\n");
    }

    // B 也有自己的释放节点。地址即使相同，A 和 B 仍是先后两次独立的分配，各自释放一次。
    checkCudaErrors(cudaGraphAddMemFreeNode(&freeNodeB, graph, &allocNodeB, 1, (void *)d_b));

    // 销毁构图对象后，调用者通过 graphExec 启动实例。两个指针变量只在上面的地址比较中使用。
    checkCudaErrors(cudaGraphInstantiate(graphExec, graph, NULL, NULL, 0));
    checkCudaErrors(cudaGraphDestroy(graph));
}

void virtualAddressReuseSingleGraph(size_t bytes, int device)
{
    cudaStream_t    stream;
    cudaGraphExec_t graphExec;

    printf("================================\n");
    printf("Running virtual address reuse example.\n");
    printf("Sequential allocations & frees within a single graph enable CUDA to "
           "reuse virtual addresses.\n\n");

    // 先取得可执行图，再创建启动用的流。普通实例化时本例尚未在目标流上启动或上传该图。
    createVirtAddrReuseGraph(&graphExec, bytes, device);
    checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // 运行时在这条流上提交整张图。等流完成后，两个释放节点都已经执行，随后再读内存统计。
    checkCudaErrors(cudaGraphLaunch(graphExec, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));
    // 实测原例 64 MiB，对照组 128 MiB。两个分配都已释放，驱动仍保留了刚才用过的物理映射。
    printMemoryFootprint(device);

    // 补充查询显示，销毁实例和流后读数仍可不变。返回 main 后由 cleanupMemory 请求回收空闲内存。
    checkCudaErrors(cudaGraphExecDestroy(graphExec));
    checkCudaErrors(cudaStreamDestroy(stream));
}

// This is a kernel that does no real work but runs at least for a specified
// number of clocks
// 实验二和三共用这个核函数，故意在分配和释放之间停留一段时间，让多张图有机会同时占用显存。
__global__ void clockBlock(clock_t clock_count)
{
    // 以第 1 号块的线程 3 为例，它只读取所在 SM 的周期计数器。这里没有传入数组，也没有访问下标 515。
    unsigned int start_clock = (unsigned int)clock();

    clock_t clock_offset = 0;

    // 每个线程各自忙等，并不要求 512 个线程在同一个周期退出。经过的周期还会包含等待调度等时间。
    while (clock_offset < clock_count) {
        unsigned int end_clock = (unsigned int)clock();

        // The code below should work like
        // this (thanks to modular arithmetics):
        //
        // clock_offset = (clock_t) (end_clock > start_clock ?
        //                           end_clock - start_clock :
        //                           end_clock + (0xffffffffu - start_clock));
        //
        // Indeed, let m = 2^32 then
        // end - start = end + m - start (mod m).

        // 两个操作数均为 32 位无符号数，减法按 2 的 32 次方取模。起点 0xFFFFFFFE，终点 3，实际差值为 5。
        // 上方手写分支若按十六进制上限计算回绕还要补上跨零的一步。这里的无符号减法自动处理这一步。
        clock_offset = (clock_t)(end_clock - start_clock);
    }
}

// A pointer to the allocated device buffer is returned in dPtr so the caller
// can compare virtual addresses. The kernel node is added to increase the
// graph's runtime.
// 每次调用生成独立实例。三节点按分配 → clockBlock → 释放串联，故意把分配保留到核函数执行完。
void createSimpleAllocFreeGraph(cudaGraphExec_t *graphExec, float **dPtr, size_t bytes, int device)
{
    cudaGraph_t            graph;
    cudaGraphNode_t        allocNodeA, freeNodeA, blockDeviceNode;
    cudaMemAllocNodeParams allocParams;
    cudaKernelNodeParams   blockDeviceNodeParams = {0};
    // 64 MiB ÷ sizeof(float) = 16,777,216。用这个值确定线程总量，内核本身不做数组计算。
    int                    numElements           = bytes / sizeof(float);
    float                  kernelTime            = 5; // time for each thread to run in microseconds

    checkCudaErrors(cudaGraphCreate(&graph, 0));
    prepareAllocParams(&allocParams, bytes, device);

    // 分配节点没有前驱。填完 dPtr 后，调用者可以在主机上比较各图的虚拟地址是否相同。
    checkCudaErrors(cudaGraphAddMemAllocNode(&allocNodeA, graph, NULL, 0, &allocParams));
    // dPtr 指向调用者的 dPtrs[i]。这里写回设备指针值，主机不访问它所指向的设备数据。
    *dPtr = (float *)allocParams.dptr;

    int clockRate;
    // clockRate 单位为 kHz，即每毫秒的峰值周期数。本机查询到 1,425,000 kHz。
    checkCudaErrors(cudaDeviceGetAttribute(&clockRate, cudaDevAttrClockRate, device));
    // 将目标 5 微秒除以 1000 得到 0.005 毫秒，再乘 1,425,000 得到 7,125 个周期。
    // 这是每个线程判断退出的目标周期数。频率会变化，整个 grid 还要分批调度，不能当成整张图只用 5 微秒。
    clock_t time_clocks = (clock_t)((kernelTime / 1000.0) * clockRate);

    // 参数表只有一个主机实参地址。GPU 上的 clockBlock 收到周期数，设备虚拟地址没有传给它。
    void *blockDeviceArgs[1] = {(void *)&time_clocks};

    // 16,777,216 ÷ 512 正好是 32,768 个块。一维 grid 和一维 block，未使用动态共享内存。
    size_t numBlocks                     = numElements / (size_t)THREADS_PER_BLOCK;
    blockDeviceNodeParams.gridDim        = dim3(numBlocks, 1, 1);
    blockDeviceNodeParams.blockDim       = dim3(THREADS_PER_BLOCK, 1, 1);
    blockDeviceNodeParams.sharedMemBytes = 0;
    blockDeviceNodeParams.extra          = NULL;
    blockDeviceNodeParams.func           = (void *)clockBlock;
    blockDeviceNodeParams.kernelParams   = (void **)blockDeviceArgs;
    // 核函数的前驱是分配节点。虽然没有读取数组，这条边仍要求它等分配完成。
    checkCudaErrors(cudaGraphAddKernelNode(&blockDeviceNode, graph, &allocNodeA, 1, &blockDeviceNodeParams));

    // 释放节点依赖核函数。只要核函数还在运行，这次图分配就不能提前结束。
    checkCudaErrors(cudaGraphAddMemFreeNode(&freeNodeA, graph, &blockDeviceNode, 1, (void *)*dPtr));

    checkCudaErrors(cudaGraphInstantiate(graphExec, graph, NULL, NULL, 0));
    checkCudaErrors(cudaGraphDestroy(graph));
}

// 实验二只用一条流。不同图的虚拟地址可以不同，分配的有效时间不重叠时可以共享物理内存。
void physicalMemoryReuseSingleStream(size_t bytes, int device)
{
    cudaStream_t    stream;
    cudaGraphExec_t graphExecs[NUM_GRAPHS];
    float          *dPtrs[NUM_GRAPHS];
    bool            virtualAddrDiffer = true;

    printf("================================\n");
    printf("Running physical memory reuse example.\n");
    printf("CUDA reuses the same physical memory for allocations from separate "
           "graphs when the allocation lifetimes don't overlap.\n\n");

    // 循环创建 G0 到 G7，graphExecs[i] 保存可执行实例，dPtrs[i] 保存其分配节点返回的地址。
    for (int i = 0; i < NUM_GRAPHS; i++) {
        createSimpleAllocFreeGraph(&graphExecs[i], &dPtrs[i], bytes, device);
    }

    printf("Creating the graph execs does not reserve any physical memory.\n");
    // 本例到此只完成建图和实例化，T400 上读到 0。这里只描述图分配所需的物理内存，进程还有其他开销。
    printMemoryFootprint(device);

    checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // 先提交 G0。CUDA 为这次启动准备物理内存及映射，第一次查询得到 67,108,864 字节。
    checkCudaErrors(cudaGraphLaunch(graphExecs[0], stream));
    printf("\nThe first graph launched reserves the memory it needs.\n");
    // 此处没有先同步。CPU 在提交后取样，读数并不能告诉我们任意一个线程当前执行到了哪条指令。
    printMemoryFootprint(device);

    // 在同一条流上再次提交 G0。前一次的释放先于后一次的分配，GPU 不需要两份同时有效的存储。
    checkCudaErrors(cudaGraphLaunch(graphExecs[0], stream));
    printf("A subsequent launch of the same graph in the same stream reuses the "
           "same physical memory. ");
    printf("Thus the memory footprint does not grow here.\n");
    printMemoryFootprint(device);

    printf("\nSubsequent launches of other graphs in the same stream also reuse the "
           "physical memory. ");
    printf("Thus the memory footprint does not grow here.\n");
    // 接着从 G1 启动到 G7。G0 已经提交两次，所以本组是 8 张不同的图、9 次提交。
    for (int i = 1; i < NUM_GRAPHS; i++) {
        // 以 G1 为例，它和 G0 的虚拟地址不同。由于同流执行且图内释放，CUDA 可以把同一份物理内存映射给它们。
        checkCudaErrors(cudaGraphLaunch(graphExecs[i], stream));
        printf("%02d: ", i);
        // 从首次提交到第九次提交，本机每次都读到 64 MiB。不要用虚拟地址的个数乘分配大小来推算物理占用。
        printMemoryFootprint(device);
    }

    // CPU 到这里才等待流中的九次执行完成。接下来只比较保存的地址值，不再拿已释放的地址访问数据。
    checkCudaErrors(cudaStreamSynchronize(stream));

    // 每个 i 只和后面的 j 比较，8 个地址共检查 8 × 7 ÷ 2 = 28 对，实测均不同。
    for (int i = 0; i < NUM_GRAPHS; i++) {
        for (int j = i + 1; j < NUM_GRAPHS; j++) {
            if (dPtrs[i] == dPtrs[j]) {
                virtualAddrDiffer = false;
                // 原例错误日志传入了 i - 1 和 i。定位冲突时以 if 里实际比较的下标 i 和 j 为准。
                printf("Error: Graph exec %d and %d have the same virtual address!\n", i - 1, i);
            }
        }
        // 已经与它后面的每个实例比较过，可以销毁当前实例。还没比较的地址所对应的实例仍然保留。
        checkCudaErrors(cudaGraphExecDestroy(graphExecs[i]));
    }
    if (virtualAddrDiffer) {
        printf("\nCheck confirms all graphs use a different virtual address.\n");
    }
    else {
        printf("\nAll graphs do NOT use different virtual addresses. Exiting test.\n");
        exit(EXIT_FAILURE);
    }

    checkCudaErrors(cudaStreamDestroy(stream));
}

// 实验三保留同样的三节点图，只把提交方式改为每张图有一条独立的流。
void simultaneousStreams(size_t bytes, int device)
{
    cudaStream_t    streams[NUM_GRAPHS];
    cudaGraphExec_t graphExecs[NUM_GRAPHS];
    float          *dPtrs[NUM_GRAPHS];

    printf("================================\n");
    printf("Running simultaneous streams example.\n");
    printf("Graphs that can run concurrently need separate physical memory. ");
    printf("In this example, each graph launched in a separate stream increases the "
           "total memory footprint.\n\n");

    printf("When launching a new graph, CUDA may reuse physical memory from a graph "
           "whose execution has already ");
    printf("finished -- even if the new graph is being launched in a different "
           "stream from the completed graph. ");
    printf("Therefore, a kernel node is added to the graphs to increase "
           "runtime.\n\n");

    // 先创建 8 个实例和 8 条流。各条流之间没有用事件规定谁先结束，分配的生存期可能重叠。
    for (int i = 0; i < NUM_GRAPHS; i++) {
        createSimpleAllocFreeGraph(&graphExecs[i], &dPtrs[i], bytes, device);
        checkCudaErrors(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
    }

    printf("Initial footprint:\n");
    printMemoryFootprint(device);

    printf("\nEach graph launch in a seperate stream grows the memory footprint:\n");
    // 前面这组还没有单独启动过 G0。循环从 1 开始，所以这里只启动 G1 到 G7，共 7 次。
    for (int i = 1; i < NUM_GRAPHS; i++) {
        // 和实验二对比，第二个参数现在是 streams[i]。仍在使用的物理空间不能同时给另一份独立分配使用。
        checkCudaErrors(cudaGraphLaunch(graphExecs[i], streams[i]));
        printf("%02d: ", i);
        // T400 上连续提交，七次查询依次为 64、128、192、256、320、384、448 MiB。换个调度节奏结果可能不同。
        // 临时对照在每次启动后立即同步该流，七次就都只有 64 MiB。换流本身不要求每次一定新增物理内存。
        printMemoryFootprint(device);
    }

    // 提交结束后再逐流同步，先等对应工作完成再销毁实例和流。0 号资源虽然没有启动，也要在这里清理。
    for (int i = 0; i < NUM_GRAPHS; i++) {
        checkCudaErrors(cudaStreamSynchronize(streams[i]));
        checkCudaErrors(cudaGraphExecDestroy(graphExecs[i]));
        checkCudaErrors(cudaStreamDestroy(streams[i]));
    }
}

// 实验四把图缩减到一个分配节点，不再添加 clockBlock 或释放节点。图运行结束后，分配仍然有效。
void createSimpleAllocNoFreeGraph(cudaGraphExec_t *graphExec, float **dPtr, size_t bytes, int device)
{
    cudaGraph_t            graph;
    cudaGraphNode_t        allocNodeA;
    cudaMemAllocNodeParams allocParams;

    checkCudaErrors(cudaGraphCreate(&graph, 0));
    prepareAllocParams(&allocParams, bytes, device);

    // 这里和上一例把 d_negSquare 传回 main 的思路相同，设备地址通过二级指针交给调用者。
    checkCudaErrors(cudaGraphAddMemAllocNode(&allocNodeA, graph, NULL, 0, &allocParams));
    *dPtr = (float *)allocParams.dptr;

    // 实例化之后只销毁构图对象。这两行既不启动图，也没有在图里安排释放动作。
    checkCudaErrors(cudaGraphInstantiate(graphExec, graph, NULL, NULL, 0));
    checkCudaErrors(cudaGraphDestroy(graph));
}

// 本组重新使用一条流，专门对照实验二。即使执行不并发，前一张图留给外部的数组仍要保留。
void unfreedAllocations(size_t bytes, int device)
{
    cudaStream_t    stream;
    cudaGraphExec_t graphExecs[NUM_GRAPHS];
    float          *dPtrs[NUM_GRAPHS];

    printf("================================\n");
    printf("Running unfreed streams example.\n");
    printf("CUDA cannot reuse phyiscal memory from graphs which do not free their "
           "allocations.\n\n");

    // 每次把地址写到 dPtrs 的不同槽位，后面由主机逐个释放。如果只保留最后一个，将找不到之前的分配。
    for (int i = 0; i < NUM_GRAPHS; i++) {
        createSimpleAllocNoFreeGraph(&graphExecs[i], &dPtrs[i], bytes, device);
    }

    checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    printf("Despite being launched in the same stream, each graph launch grows the "
           "memory footprint. ");
    printf("Since the allocation is not freed, CUDA keeps the memory valid for "
           "use.\n");
    // 这次从 0 到 7 共启动 8 张图。G1 开始时 G0 虽已执行完，dPtrs[0] 对应的空间仍要留给后续访问。
    for (int i = 0; i < NUM_GRAPHS; i++) {
        checkCudaErrors(cudaGraphLaunch(graphExecs[i], stream));
        printf("%02d: ", i);
        // 每轮多保留 64 MiB，最后共 8 × 64 MiB = 512 MiB，即 536,870,912 字节。
        printMemoryFootprint(device);
    }

    // 先让 CPU 确认八次图执行全部完成。同步负责等待，八份图外仍可使用的分配都没有被释放。
    checkCudaErrors(cudaStreamSynchronize(stream));

    // 第一次 trim 请求收回空闲的图内存。八个分配仍有效，即使没有核函数在跑，也不能收回这些空间。
    checkCudaErrors(cudaDeviceGraphMemTrim(device));
    printf("\nTrimming does not impact the memory footprint since the un-freed "
           "allocations are still holding onto the memory.\n");
    // 此时原例查询的映射量为 512 MiB。临时对照额外查了保留量，同样为 512 MiB。
    printMemoryFootprint(device);

    // 此前已经同步，可以在主机上逐个调用 cudaFree，结束这八个分配的生存期。旧指针不能再读写。
    for (int i = 0; i < NUM_GRAPHS; i++) {
        checkCudaErrors(cudaFree(dPtrs[i]));
    }
    printf("\nFreeing the allocations does not shrink the footprint.\n");
    // 实测映射量和保留量仍各为 512 MiB。驱动可以保留映射供后续复用，有效数组数此时已经是 0。
    printMemoryFootprint(device);

    // 第二次 trim 才有空闲空间可回收。此时还没有销毁下面的八个可执行图，两个读数都降到 0。
    checkCudaErrors(cudaDeviceGraphMemTrim(device));
    printf("\nSince the allocations are now freed, trimming does reduce the "
           "footprint even when the graph execs are not yet destroyed.\n");
    printMemoryFootprint(device);

    // 收回空闲物理内存与销毁图实例是两项操作。再次启动被清理过的图可能需要重新分配和映射。
    for (int i = 0; i < NUM_GRAPHS; i++) {
        checkCudaErrors(cudaGraphExecDestroy(graphExecs[i]));
    }
    checkCudaErrors(cudaStreamDestroy(stream));
}

// main 在各组实验后调用这里，避免前一组缓存影响下一组。连续处理帧时通常希望复用内存，不必每帧都 trim。
void cleanupMemory(int device)
{
    // 这个 API 针对图内存。普通流有序分配使用的内存池另有 cudaMemPoolTrimTo，二者管理的池不同。
    checkCudaErrors(cudaDeviceGraphMemTrim(device));
    printf("\nCleaning up example by trimming device memory.\n");
    // 查询值归零只说明本进程在该设备上的这项图内存统计归零，不能据此推断整卡显存已空。
    printMemoryFootprint(device);
    printf("\n");
}

int main(int argc, char **argv)
{
    // 所有实验统一用 64 × 1024 × 1024 字节。每个分配节点申请 64 MiB，图的数量和启动次数各组不同。
    size_t bytes  = 64 * 1024 * 1024;
    int    device = findCudaDevice(argc, (const char **)argv);

    int driverVersion             = 0;
    int deviceSupportsMemoryPools = 0;

    cudaDriverGetVersion(&driverVersion);
    printf("Driver version is: %d.%d\n", driverVersion / 1000, (driverVersion % 100) / 10);

    // 版本编码 11040 代表 CUDA 11.4。原例还会查询设备的内存池支持，两道检查都通过才进入实验。
    if (driverVersion < 11040) {
        printf("Waiving execution as driver does not support Graph Memory Nodes\n");
        exit(EXIT_WAIVED);
    }

    cudaDeviceGetAttribute(&deviceSupportsMemoryPools, cudaDevAttrMemoryPoolsSupported, device);
    if (!deviceSupportsMemoryPools) {
        printf("Waiving execution as device does not support Memory Pools\n");
        exit(EXIT_WAIVED);
    }
    else {
        printf("Running sample.\n");
    }

    // 第 1 组在一张图内先后分配两次，看 d_a 与 d_b 能否复用同一虚拟地址。
    virtualAddressReuseSingleGraph(bytes, device);
    cleanupMemory(device);

    // 第 2 组对比不同图的地址和实际物理占用。8 个不同的虚拟地址，本次只需一份 64 MiB 的空间。
    physicalMemoryReuseSingleStream(bytes, device);
    cleanupMemory(device);

    // 第 3 组换成多流，观察可能重叠的分配。本次启动 7 张图，读数增加到 448 MiB。
    simultaneousStreams(bytes, device);
    cleanupMemory(device);

    // 第 4 组仍用单流，图内不释放。观察先 trim、逐个 cudaFree、再次 trim 分别改变了什么。
    unfreedAllocations(bytes, device);
    cleanupMemory(device);

    printf("================================\n");
    printf("Sample complete.\n");
}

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

/**
 * CUDA dma-buf interoperability.
 *
 * Three demos exercise CUDA's ability to export a host allocation as a Linux
 * dma-buf file descriptor and to import a dma-buf fd back as a CUDA-mappable
 * buffer: (1) same-process round-trip, (2) cross-process IPC via fork() and
 * SCM_RIGHTS with both sides on one GPU, and (3) cross-GPU sharing across
 * processes -- the same fork+SCM_RIGHTS path as demo 2, but the producer
 * child runs on one GPU and the consumer parent imports the fd into a
 * different GPU's context. Demo 3 self-skips when the system does not have
 * two GPUs that satisfy the dma-buf capability attributes.
 *
 * Producer allocations are always pinned host memory; using a single
 * allocator keeps the producer path identical across all three demos.
 *
 * See README.md for build instructions, expected output, and the full list
 * of APIs the sample exercises.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include "dmabufInterop_helpers.h"

// 先到 main 区分同进程、跨进程、跨进程且跨 GPU 三条路径。再沿 exportHostAllocAsDmabuf → importDmabuf
// → verifyPatternKernel 追一格数据。跨进程传 fd 的细节在 dmabufInterop_helpers.h。
#define NUM_ELEMENTS  4096
#define BLOCK_SIZE    256
#define PATTERN_BASE  0x1000

/* Kernel: writes ptr[i] = base + i. */
__global__ void writePatternKernel(int *ptr, int base, int count)
{
    // 4096 个 int 分给 16 个块，每块 256 个线程。块 2 的线程 6 得到下标 518，字节偏移 2072，
    // 写入 0x1000 + 518 = 4614。消费者用自己的地址读取同一偏移，两个进程的指针数值不必一致。
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        ptr[idx] = base + idx;
    }
}

/* Kernel: counts elements that do not match base + i. */
__global__ void verifyPatternKernel(int *ptr, int base, int count, int *errors)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        // 多线程可能同时发现错误，atomicAdd 保留全部错误计数。CPU 先等核函数结束，再读取锁页内存中的计数。
        if (ptr[idx] != base + idx) {
            atomicAdd(errors, 1);
        }
    }
}

/* Align v up to the next multiple of a. */
// 向上取整时长度和起点都要满足页边界。已经对齐时直接返回，避免额外跳过一页。
static size_t alignUp(size_t v, size_t a)
{
    size_t r = v % a;
    return (r == 0) ? v : v + (a - r);
}

/* Result of a producer-side export: the allocation base (for cuMemFreeHost),
 * the page-aligned pointer usable as both host and device pointer, the
 * dma-buf fd, and the aligned size. */
// allocBase 是释放凭据，alignedPtr 供生产者访问，fd 表示可共享的底层对象。三者各有用途。
struct DmabufExport
{
    void  *allocBase;
    void  *alignedPtr;
    int    fd;
    size_t size;
};

/* Allocate page-aligned pinned host memory and export it as a dma-buf fd.
 * cuMemGetHandleForAddressRange requires a page-aligned base, so we allocate
 * an extra page of headroom and round up. */
static DmabufExport exportHostAllocAsDmabuf(size_t size)
{
    long pageSize = sysconf(_SC_PAGESIZE);

    DmabufExport e = {};
    // 数据区共 4096×4=16384 字节。若系统页长为 4096，向上取整后仍是 16 KiB。
    e.size = alignUp(size, (size_t)pageSize);

    // 这里申请锁页主机内存。多申请一页，为起点向上对齐预留空间，实际导出的长度仍为 e.size。
    cuMemAllocHost(&e.allocBase, e.size + (size_t)pageSize);
    e.alignedPtr = (void *)alignUp((size_t)e.allocBase, (size_t)pageSize);

    // 按地址范围导出 DMA-BUF 文件描述符。类比 DRM PRIME 的导出端，跨进程分享的是内存引用，
    // 图像的格式、行跨度和各平面偏移仍需另外约定。本例两端直接共用相同的元素数、类型和填充公式。
    cuMemGetHandleForAddressRange(&e.fd,
                                  (CUdeviceptr)e.alignedPtr,
                                  e.size,
                                  CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                  0ULL);
    return e;
}

/* Import a dma-buf fd into the current CUDA context and obtain a CUdeviceptr
 * that kernels can read and write. */
static void importDmabuf(int fd, size_t size, CUexternalMemory *outExtMem, CUdeviceptr *outDevPtr)
{
    // 对照 drmPrimeFDToHandle，导入只建立本地对象。下面的 cuImportExternalMemory 得到 CUexternalMemory，
    // 还要用 cuExternalMemoryGetMappedBuffer 得到当前上下文可用的设备地址，才能交给消费者核函数。
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC memDesc = {};
    memDesc.type      = CU_EXTERNAL_MEMORY_HANDLE_TYPE_DMABUF_FD;
    memDesc.handle.fd = fd;
    memDesc.size      = size;
    cuImportExternalMemory(outExtMem, &memDesc);

    // bufDesc 零初始化，offset 为 0。这里从对象开头映射 size 字节，没有再复制 4096 个 int。
    CUDA_EXTERNAL_MEMORY_BUFFER_DESC bufDesc = {};
    bufDesc.size = size;
    cuExternalMemoryGetMappedBuffer(outDevPtr, *outExtMem, &bufDesc);
}

/* Same-process round-trip: one context exports a host allocation as a
 * dma-buf fd and imports it back. Producer writes the pattern; consumer
 * reads via the imported mapping and verifies. */
// 同进程基线省去了套接字，依然经历导出、写数据、导入、映射和核对。区分外部内存 API 与 IPC 传输。
static int runSameProcess(int device)
{
    cudaSetDevice(device);

    DmabufExport e = exportHostAllocAsDmabuf(NUM_ELEMENTS * sizeof(int));
    printf("  producer: allocated %zu bytes, exported as dma-buf fd %d\n", e.size, e.fd);

    int blocks = (NUM_ELEMENTS + BLOCK_SIZE - 1) / BLOCK_SIZE;
    writePatternKernel<<<blocks, BLOCK_SIZE>>>((int *)e.alignedPtr, PATTERN_BASE, NUM_ELEMENTS);
    // CPU 在此等本设备之前的工作完成，确保后面的消费者能读到写好的模式。fd 本身不报告 GPU 写入进度。
    cudaDeviceSynchronize();
    printf("  producer: wrote pattern\n");

    CUexternalMemory extMem = NULL;
    CUdeviceptr      importedPtr = 0;
    importDmabuf(e.fd, e.size, &extMem, &importedPtr);
    printf("  consumer: imported dma-buf as device pointer\n");

    // errors 是单独的锁页计数器，供 GPU 发现不匹配时累加。它与被共享的模式缓冲区各自管理。
    int *errors = NULL;
    cudaMallocHost(&errors, sizeof(int));
    *errors = 0;
    verifyPatternKernel<<<blocks, BLOCK_SIZE>>>(
        (int *)importedPtr, PATTERN_BASE, NUM_ELEMENTS, errors);
    cudaDeviceSynchronize();

    int rc = (*errors == 0) ? 0 : -1;
    printf("  consumer: %s (%d mismatches)\n", rc == 0 ? "verified" : "Error", *errors);

    /* Free up resources. */
    cudaFreeHost(errors);
    // 资源复习：成功映射的 importedPtr 用完应先 cuMemFree，再销毁外部内存对象。原例三条清理路径均漏了这一步。
    // 原始主机分配最后交给 cuMemFreeHost，传 allocBase，不能用可能经过偏移的 alignedPtr 代替。
    cuDestroyExternalMemory(extMem);
    close(e.fd);
    cuMemFreeHost(e.allocBase);
    return rc;
}

/* Cross-process child: producer. Allocates, exports, writes the pattern,
 * sends the fd to the parent, waits for a one-byte ack so it does not free
 * the underlying memory before the parent finishes reading.
 *
 * The child waits for a one-byte "go" from the parent before doing any
 * CUDA work, so that the parent can serialise output across the same-process
 * demo and the two cross-process demos. If the parent closes the socket
 * without writing (because some upstream gate failed), the child exits
 * cleanly. */
// 单卡 IPC 中，子进程充当生产者。它在自己的进程内初始化 CUDA，收到父进程的 G 后才分配数据区。
static int runCrossProcessChild(int device, int sock)
{
    cuInit(0);
    cudaSetDevice(device);

    char go = 0;
    if (read(sock, &go, 1) <= 0) return 0;

    DmabufExport e = exportHostAllocAsDmabuf(NUM_ELEMENTS * sizeof(int));
    printf("  child:  allocated %zu bytes, exported as dma-buf fd %d\n", e.size, e.fd);

    int blocks = (NUM_ELEMENTS + BLOCK_SIZE - 1) / BLOCK_SIZE;
    writePatternKernel<<<blocks, BLOCK_SIZE>>>((int *)e.alignedPtr, PATTERN_BASE, NUM_ELEMENTS);
    cudaDeviceSynchronize();
    printf("  child:  wrote pattern\n");

    // 上面的同步保护生产者写入。sendFd 将内核中的文件引用交给对端，不能只把本进程的 fd 整数写到 socket。
    sendFd(sock, e.fd);
    printf("  child:  sent fd to parent\n");

    char ack = 0;
    // 生产者等到读端的确认再回收。这里示例只发起 read，实际项目还应检查返回字节数和确认内容。
    [[maybe_unused]] ssize_t r = read(sock, &ack, 1);

    /* Free up resources. */
    close(e.fd);
    cuMemFreeHost(e.allocBase);
    return 0;
}

/* Cross-process parent: consumer. Signals the child to start producing,
 * receives the fd, imports it, verifies the pattern, and acks the child so
 * it can clean up. */
// 父进程在消费者一侧。G 表示开始，带 SCM_RIGHTS 的消息交接内存，A 表示消费端 GPU 已经读完。
static int runCrossProcessParent(int device, int sock)
{
    cudaSetDevice(device);

    char go = 'G';
    [[maybe_unused]] ssize_t r_go = write(sock, &go, 1);

    /* fd is the dma-buf that the producer child just wrote to; it refers to
     * the same underlying memory the child exported, just a different fd
     * number in this process. */
    // 父进程只使用 recvFd 返回的本地描述符。子进程发送的 fd 号在父进程中可能已指向其他文件。
    int fd = recvFd(sock);
    printf("  parent: received dma-buf fd %d from child\n", fd);

    const size_t size = alignUp(NUM_ELEMENTS * sizeof(int), (size_t)sysconf(_SC_PAGESIZE));

    CUexternalMemory extMem = NULL;
    CUdeviceptr      importedPtr = 0;
    importDmabuf(fd, size, &extMem, &importedPtr);
    printf("  parent: imported dma-buf as device pointer\n");

    int *errors = NULL;
    cudaMallocHost(&errors, sizeof(int));
    *errors = 0;
    int blocks = (NUM_ELEMENTS + BLOCK_SIZE - 1) / BLOCK_SIZE;
    verifyPatternKernel<<<blocks, BLOCK_SIZE>>>(
        (int *)importedPtr, PATTERN_BASE, NUM_ELEMENTS, errors);
    // 等消费者读取结束，才能查看 errors 并通知生产者。即使发现不匹配也会回 A，通过 rc 另行报告校验结果。
    cudaDeviceSynchronize();

    int rc = (*errors == 0) ? 0 : -1;
    printf("  parent: %s (%d mismatches)\n", rc == 0 ? "verified" : "Error", *errors);

    char ack = 'A';
    [[maybe_unused]] ssize_t r_ack = write(sock, &ack, 1);

    /* Free up resources. */
    cudaFreeHost(errors);
    cuDestroyExternalMemory(extMem);
    close(fd);
    return rc;
}

/* Cross-process orchestration. The fork() must happen BEFORE either side
 * calls cuInit: the CUDA driver does not survive fork-after-init, so child
 * and parent each initialise CUDA independently after the fork. main()
 * spawns the child here and drives the parent side later. */
// socketpair 建立两个相连的 Unix 域套接字。fork 之后父、子进程分别关闭自己不用的那一端。
static pid_t spawnCrossProcessChild(int device, int *outParentSocket)
{
    int sockets[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0) {
        perror("socketpair");
        return -1;
    }

    /* Flush stdio before fork() so the child does not inherit a buffer that
     * would then be flushed twice. */
    fflush(stdout);
    fflush(stderr);

    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        close(sockets[0]);
        close(sockets[1]);
        return -1;
    }
    if (pid == 0) {
        close(sockets[1]);
        int rc = runCrossProcessChild(device, sockets[0]);
        close(sockets[0]);
        fflush(stdout);
        fflush(stderr);
        _exit(rc == 0 ? 0 : 1);
    }

    close(sockets[0]);
    *outParentSocket = sockets[1];
    return pid;
}

/* Find any pair of GPUs where one supports producing a dma-buf fd from a
 * host allocation and the other supports importing a dma-buf fd. Iteration
 * is device-order so the result is deterministic -- child and parent each
 * call this independently after the fork and arrive at the same (producer,
 * consumer) pair. Both outputs are -1 if no qualifying pair is present. */
// 跨卡时分别查询生产者能否导出主机分配、另一张卡能否导入。支持普通显存导出不代表支持本例的主机分配。
static void findCrossGpuPair(int *outProducer, int *outConsumer)
{
    *outProducer = -1;
    *outConsumer = -1;

    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount < 2) return;

    for (int p = 0; p < deviceCount; ++p) {
        int hostAllocOk = 0;
        cuDeviceGetAttribute(&hostAllocOk,
                             CU_DEVICE_ATTRIBUTE_HOST_ALLOC_DMA_BUF_SUPPORTED, p);
        if (!hostAllocOk) continue;
        for (int c = 0; c < deviceCount; ++c) {
            if (c == p) continue;
            int importOk = 0;
            cuDeviceGetAttribute(&importOk,
                                 CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, c);
            if (importOk) { *outProducer = p; *outConsumer = c; return; }
        }
    }
}

/* Cross-GPU cross-process child: producer on the discovered producer GPU.
 * Mirrors runCrossProcessChild but runs on a specific device chosen by
 * findCrossGpuPair. The parent is the arbiter for skip decisions: child
 * waits for a "go" byte from the parent (or an EOF if the parent decided
 * to skip the demo) before allocating anything. */
// 生产者在选出的设备写同一份主机缓冲区。跨 GPU 改变的是参与者，数据依然来自 cuMemAllocHost。
static int runCrossProcCrossGpuChild(int sock)
{
    cuInit(0);

    char go = 0;
    if (read(sock, &go, 1) <= 0) return 0;

    int producer = -1, consumer = -1;
    findCrossGpuPair(&producer, &consumer);
    if (producer < 0) return 0;

    cudaSetDevice(producer);

    DmabufExport e = exportHostAllocAsDmabuf(NUM_ELEMENTS * sizeof(int));
    printf("  child:  on device %d, allocated %zu bytes, exported as dma-buf fd %d\n",
           producer, e.size, e.fd);

    int blocks = (NUM_ELEMENTS + BLOCK_SIZE - 1) / BLOCK_SIZE;
    writePatternKernel<<<blocks, BLOCK_SIZE>>>((int *)e.alignedPtr, PATTERN_BASE, NUM_ELEMENTS);
    cudaDeviceSynchronize();
    printf("  child:  wrote pattern\n");

    sendFd(sock, e.fd);
    printf("  child:  sent fd to parent\n");

    char ack = 0;
    [[maybe_unused]] ssize_t r = read(sock, &ack, 1);

    /* Free up resources. */
    close(e.fd);
    cuMemFreeHost(e.allocBase);
    return 0;
}

/* Cross-GPU cross-process parent: consumer on the discovered consumer GPU.
 * Decides whether the demo proceeds: signals "go" to the child if a
 * qualifying pair exists, otherwise prints a skip message and returns
 * (closing the socket without writing, which the child sees as EOF). */
// 接收方要先选定消费设备，再在自己的上下文中导入。若找不到配对设备，这个分支会跳过。
static int runCrossProcCrossGpuParent(int sock)
{
    int producer = -1, consumer = -1;
    findCrossGpuPair(&producer, &consumer);
    if (producer < 0) {
        printf("  no GPU pair satisfies the dma-buf capability attributes. Skipping.\n");
        return 0;
    }

    cudaSetDevice(consumer);

    char go = 'G';
    [[maybe_unused]] ssize_t r_go = write(sock, &go, 1);

    /* fd is the dma-buf that the producer child just wrote to on its own GPU;
     * import it into this parent's context on the consumer GPU below to
     * access the same underlying memory. */
    int fd = recvFd(sock);
    printf("  parent: on device %d, received dma-buf fd %d from child\n", consumer, fd);

    const size_t size = alignUp(NUM_ELEMENTS * sizeof(int), (size_t)sysconf(_SC_PAGESIZE));

    CUexternalMemory extMem = NULL;
    CUdeviceptr      importedPtr = 0;
    importDmabuf(fd, size, &extMem, &importedPtr);
    printf("  parent: imported dma-buf as device pointer\n");

    int *errors = NULL;
    cudaMallocHost(&errors, sizeof(int));
    *errors = 0;
    int blocks = (NUM_ELEMENTS + BLOCK_SIZE - 1) / BLOCK_SIZE;
    verifyPatternKernel<<<blocks, BLOCK_SIZE>>>(
        (int *)importedPtr, PATTERN_BASE, NUM_ELEMENTS, errors);
    cudaDeviceSynchronize();

    int rc = (*errors == 0) ? 0 : -1;
    printf("  parent: %s (%d mismatches)\n", rc == 0 ? "verified" : "Error", *errors);

    // 同样先等 GPU 完成读取再回 A。发送标志、确认读完、比较数据内容是三件不同的事。
    char ack = 'A';
    [[maybe_unused]] ssize_t r_ack = write(sock, &ack, 1);

    /* Free up resources. */
    cudaFreeHost(errors);
    cuDestroyExternalMemory(extMem);
    close(fd);
    return rc;
}

/* Cross-GPU cross-process orchestration: spawn the producer child the same
 * way as spawnCrossProcessChild. Like the single-GPU IPC demo, this fork
 * must happen before any cuInit in the parent process. */
static pid_t spawnCrossProcCrossGpuChild(int *outParentSocket)
{
    int sockets[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0) {
        perror("socketpair");
        return -1;
    }

    fflush(stdout);
    fflush(stderr);

    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        close(sockets[0]);
        close(sockets[1]);
        return -1;
    }
    if (pid == 0) {
        close(sockets[1]);
        int rc = runCrossProcCrossGpuChild(sockets[0]);
        close(sockets[0]);
        fflush(stdout);
        fflush(stderr);
        _exit(rc == 0 ? 0 : 1);
    }

    close(sockets[0]);
    *outParentSocket = sockets[1];
    return pid;
}

int main()
{
    /* Make stdout line-buffered so printf output from the parent and the
     * fork()ed children appears in temporal order even when stdout is
     * redirected to a pipe (e.g. via ssh) rather than a terminal. */
    setvbuf(stdout, NULL, _IOLBF, 0);

    const int device = 0;

    /* Spawn both children before any cuInit in this process. Each child runs
     * a producer-side role and blocks waiting for its parent to drive the
     * import. fork() must precede cuInit -- the CUDA driver does not survive
     * fork-after-init, so each child does its own cuInit independently. */
    // 父进程在 cuInit 之前创建两条 IPC 路径的子进程，避免把已初始化的 CUDA 运行状态直接带进 fork 子进程。
    int   sockIpc = -1, sockCrossGpu = -1;
    pid_t childIpcPid      = spawnCrossProcessChild(device, &sockIpc);
    if (childIpcPid < 0) return 1;
    pid_t childCrossGpuPid = spawnCrossProcCrossGpuChild(&sockCrossGpu);
    if (childCrossGpuPid < 0) {
        close(sockIpc);
        reapCrossProcessChild(childIpcPid);
        return 1;
    }

    cuInit(0);

    int dmabufExportSupported = 0;
    // T400 上主机内存导出能力查询为 0，原例在这里跳过。另用设备显存测试过 fd 传递，
    // 导入时返回 801，所以可确认传递机制，不能把该对照当成三条路径全部运行成功。
    cuDeviceGetAttribute(&dmabufExportSupported,
                         CU_DEVICE_ATTRIBUTE_HOST_ALLOC_DMA_BUF_SUPPORTED, device);
    if (!dmabufExportSupported) {
        printf("Device %d does not report CU_DEVICE_ATTRIBUTE_HOST_ALLOC_DMA_BUF_SUPPORTED. "
               "Skipping sample.\n", device);
        close(sockIpc);
        close(sockCrossGpu);
        reapCrossProcessChild(childIpcPid);
        reapCrossProcessChild(childCrossGpuPid);
        return 0;
    }

    cudaDeviceProp props;
    cudaGetDeviceProperties(&props, device);
    printf("Device %d: %s (Compute Capability %d.%d)\n\n",
           device, props.name, props.major, props.minor);

    printf("Same-process round-trip\n");
    // 前一轮失败时不再启动下一轮消费。关闭套接字会让等待读取的子进程看到对端关闭，父进程随后回收子进程。
    int rc = runSameProcess(device);

    printf("\nCross-process IPC (fork + SCM_RIGHTS)\n");
    int ipcParentRc = (rc == 0) ? runCrossProcessParent(device, sockIpc) : -1;
    close(sockIpc);
    int ipcChildRc = reapCrossProcessChild(childIpcPid);
    if (rc == 0 && (ipcParentRc != 0 || ipcChildRc != 0)) rc = -1;

    printf("\nCross-GPU sharing across processes\n");
    int crossGpuParentRc = (rc == 0) ? runCrossProcCrossGpuParent(sockCrossGpu) : -1;
    close(sockCrossGpu);
    int crossGpuChildRc = reapCrossProcessChild(childCrossGpuPid);
    if (rc == 0 && (crossGpuParentRc != 0 || crossGpuChildRc != 0)) rc = -1;

    if (rc == 0) printf("\nDone\n");
    return rc == 0 ? 0 : 1;
}

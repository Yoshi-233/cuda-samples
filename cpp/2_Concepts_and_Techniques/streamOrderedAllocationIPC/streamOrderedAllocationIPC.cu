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
 * This sample demonstrates Inter Process Communication
 * using one process per GPU for computation.
 */

#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#define CUDA_DRIVER_API 1
#include "helper_cuda.h"
#include "helper_cuda_drvapi.h"
#include "helper_multiprocess.h"

/*
 * 阅读顺序建议从末尾的 main 开始。父进程负责分配和导出，每个计算子进程固定使用一张入选的 GPU。
 * 即使只有一张卡，也能练习在两个进程里访问同一份显存。多卡时还可轮流写其他卡上的缓冲区。
 * 同目录的 streamOrderedAllocationIPC.html 可以切换卡数，逐轮跟踪每块缓冲区的第 263 号字节。
 *
 * 先分清父进程交给子进程的两样东西。
 *   1. 池的共享句柄。Linux 上用 Unix 域套接字传文件描述符，子进程据此导入池。
 *   2. 池中某份分配的导出记录。父进程写入主机共享内存，子进程用它和导入的池取得设备指针。
 * 64 MiB 数据留在 GPU 上。父子进程各自持有能访问它的指针，地址数值无需相同。
 */
static const char shmName[] = "streamOrderedAllocationIPCshm";
static const char ipcName[] = "streamOrderedAllocationIPC_pipe";
// For direct NVLINK and PCI-E peers, at max 8 simultaneous peers are allowed
// For NVSWITCH connected peers like DGX-2, simultaneous peers are not limited
// in the same way.
#define MAX_DEVICES (32)
// 每张入选的卡分配一块 64 × 2^20 = 67,108,864 字节的缓冲区。核函数按 char 逐字节写。
#define DATA_SIZE   (64ULL << 20ULL) // 64MB

#if defined(__linux__)
#define cpu_atomic_add32(a, x) __sync_add_and_fetch(a, x)
#elif defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
#define cpu_atomic_add32(a, x) InterlockedAdd((volatile LONG *)a, x)
#else
#error Unsupported system
#endif

// 各进程用 mmap 映射同一个主机共享内存对象。这个区域由多个 CPU 进程访问。块内的 __shared__ 则由同一块的 GPU 线程访问。
// 本次 Linux 实测整个结构体占 2200 字节，其中 exportPtrData 有 32 项，每项 64 字节。
typedef struct shmStruct_st
{
    // 只统计计算子进程。devices[id] 把连续的进程编号映射到实际 GPU 编号，两者可能不同。
    size_t                      nprocesses;
    // barrier 记录到达或正在离开的进程数，sense 是供进程轮询的放行标志。
    int                         barrier;
    int                         sense;
    cudaMemAllocationHandleType handleType;
    int                         devices[MAX_DEVICES];
    cudaMemPoolPtrExportData    exportPtrData[MAX_DEVICES];
} shmStruct;

__global__ void simpleKernel(char *ptr, int sz, char val)
{
    // ptr 指向本轮选中的缓冲区，val 是写入者的进程编号。假设进程 1 写缓冲区 0，每个字节都填 1。
    // T400 单卡实测启动 48 个块，每块 128 个线程。下标从 0 开始，块 2 的线程 7 首先写 2 × 128 + 7 = 263。
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // 全网格共有 6144 个线程。同一线程接着写 6407、12551……相邻线程各自的起点相差 1。
    for (; idx < sz; idx += (gridDim.x * blockDim.x)) {
        ptr[idx] = val;
    }
}

// 主机上的可复用进程屏障。它只知道有几个进程走到了这里，无法判断任何 GPU 的任务是否完成。
// 以两个子进程为例，启动时父进程也参加，n = 3。进入计算循环后父进程在等子进程退出，n = 2。
static void barrierWait(volatile int *barrier, volatile int *sense, unsigned int n)
{
    int count;

    // Check-in
    // 原子加返回更新后的计数。n = 2 时，先到的进程得到 1 并等待，后到的得到 2，把 sense 置为 1。
    count = cpu_atomic_add32(barrier, 1);
    if (count == n) // Last one in
        *sense = 1;
    while (!*sense)
        ;

    // Check-out
    // 每个进程确认放行后再减 1。最后一个把 sense 恢复为 0，大家才可离开并复用同一组字段。
    count = cpu_atomic_add32(barrier, -1);
    if (count == 0) // Last one out
        *sense = 0;
    while (*sense)
        ;
}

static void childProcess(int id)
{
    volatile shmStruct *shm = NULL;
    cudaStream_t        stream;
    sharedMemoryInfo    info;
    size_t              procCount, i;
    int                 blocks  = 0;
    int                 threads = 128;
    cudaDeviceProp      prop;
    std::vector<void *> ptrs;
    pid_t               pid;
    char                pidString[20] = {0};
    char                lshmName[40]  = {0};

    // 本子进程私有的 CPU 数组。最后只回读与 id 同号的那一块显存，用于校验所有字节。
    std::vector<char> verification_buffer(DATA_SIZE);

    // 父进程用 getpid() 拼出共享内存名，子进程用 getppid() 拼出同一个名字。
    pid = getppid();
    snprintf(pidString, sizeof(pidString), "%d", pid);
    strcat(lshmName, shmName);
    strcat(lshmName, pidString);

    printf("CP: lshmName = %s\n", lshmName);

    ipcHandle *ipcChildHandle = NULL;
    // 套接字则用子进程自己的 PID 区分收件人。父进程稍后会把所有池的句柄分别发给每个子进程。
    checkIpcErrors(ipcOpenSocket(ipcChildHandle));

    if (sharedMemoryOpen(lshmName, sizeof(shmStruct), &info) != 0) {
        printf("Failed to create shared memory slab\n");
        exit(EXIT_FAILURE);
    }
    shm       = (volatile shmStruct *)info.addr;
    procCount = shm->nprocesses;

    // 告诉父进程，接收端已绑定好，主机共享内存也已映射好。单卡时这里仍有 1 + 1 = 2 个参与者。
    barrierWait(&shm->barrier, &shm->sense, (unsigned int)(procCount + 1));

    // Receive all allocation handles shared by Parent.
    // 一次实验中父进程发出的描述符为 40，子进程收到的是 5。两个编号分别属于各自的描述符表。
    std::vector<ShareableHandle> shHandle(shm->nprocesses);
    checkIpcErrors(ipcRecvShareableHandles(ipcChildHandle, shHandle));

    checkCudaErrors(cudaSetDevice(shm->devices[id]));
    checkCudaErrors(cudaGetDeviceProperties(&prop, shm->devices[id]));
    checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    // 先求这个核函数每个 SM 最多能驻留多少块，再乘 SM 数得到此次启动的块数。最后的 0 表示无动态共享内存。
    checkCudaErrors(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, simpleKernel, threads, 0));
    blocks *= prop.multiProcessorCount;

    std::vector<cudaMemPool_t> pools(shm->nprocesses);

    cudaMemAllocationHandleType handleType = shm->handleType;

    // Import mem pools from all the devices created in the master
    // process using shareable handles received via socket
    // and import the pointer to the allocated buffer using
    // exportData filled in shared memory by the master process.
    // 此处 i 是池编号，id 始终是当前子进程编号。为了让每个进程都能轮流写所有缓冲区，要导入所有池。
    for (i = 0; i < procCount; i++) {
        // 先拿到本进程的 CUDA 池句柄，最后的 flags 传 0。具体缓冲区的指针还要用下面的导出记录换取。
        checkCudaErrors(cudaMemPoolImportFromShareableHandle(&pools[i], (void *)shHandle[i], handleType, 0));

        cudaMemAccessFlags accessFlags;
        cudaMemLocation    location;
        location.type = cudaMemLocationTypeDevice;
        // 假设 devices = {0, 1}，id = 0、i = 1。查询的是 GPU 0 对池 1 中分配的访问权限。
        // 导入的池不继承导出进程设置的跨卡访问权限，所以要在这个子进程里检查。
        location.id   = shm->devices[id];
        checkCudaErrors(cudaMemPoolGetAccess(&accessFlags, pools[i], &location));
        if (accessFlags != cudaMemAccessFlagsProtReadWrite) {
            cudaMemAccessDesc desc;
            memset(&desc, 0, sizeof(cudaMemAccessDesc));
            desc.location.type = cudaMemLocationTypeDevice;
            desc.location.id   = shm->devices[id];
            desc.flags         = cudaMemAccessFlagsProtReadWrite;
            // 末尾的 1 表示只有一条访问描述，desc.location 指定获准读写这个池的 GPU。
            checkCudaErrors(cudaMemPoolSetAccess(pools[i], &desc, 1));
        }

        // Import the allocation from each memory pool by iterating over exportData
        // until import is success.
        // 固定池 i，逐条尝试共享内存中的记录 j。原例每池只导出一份分配，成功一次即可退出内层循环。
        // 例如两卡时，池 1 可能先遇到池 0 的记录。只有导入成功，ptr 才能用作本进程里的设备地址。
        for (int j = 0; j < procCount; j++) {
            void *ptr = NULL;
            // Import the allocation using the opaque export data retrieved through
            // the shared memory".
            cudaError_t ret =
                cudaMemPoolImportPointer(&ptr, pools[i], (cudaMemPoolPtrExportData *)&shm->exportPtrData[j]);

            if (ret == cudaSuccess) {
                // Pointer import is successful hence add it to the ptrs bag.
                ptrs.push_back(ptr);
                break;
            }
            else {
                // Reset failure error received from cudaMemPoolImportPointer
                // for further try.
                // 清除本次尝试留下的错误状态。后面按下标访问 ptrs 的前提是每个池都成功导入了一份分配。
                cudaGetLastError();
            }
        }
        // Since we have imported allocations shared by the parent with us, we can
        // close this ShareableHandle.
        // 关闭接收来的文件描述符即可，已经导入的 CUDA 映射仍可用。最后才对 ptrs[i] 调用 cudaFreeAsync。
        checkIpcErrors(ipcCloseShareableHandle(shHandle[i]));
    }

    // Since we have imported allocations shared by the parent with us, we can
    // close the socket.
    checkIpcErrors(ipcCloseSocket(ipcChildHandle));

    // At each iteration of the loop, each sibling process will push work on
    // their respective devices accessing the next peer mapped buffer allocated
    // by the master process (these can come from other sibling processes as
    // well). To coordinate each process' access, we force the stream to wait for
    // the work already accessing this buffer.
    /*
     * 这里 i 改为从 0 开始的轮次。GPU 固定，目标是 (i + id) % procCount，写入值始终是 id。
     * 假设两张卡各有一块缓冲区 B0、B1，下面按源码推演。每轮内两个进程选中的目标不同。
     *
     *   轮次       进程 0         进程 1         本轮结束后的 B0[263]、B1[263]
     *    0        B0 写 0        B1 写 1                      0、1
     *    1        B1 写 0        B0 写 1                      1、0
     *
     * 单卡时只有第 0 轮。额外的 T400 实验中，父进程预写 42 并同步，子进程读到 42，
     * 原核函数把它改成 0，父进程最后读到 0。预写和额外的回读只在临时实验中进行。
     */
    for (i = 0; i < procCount; i++) {
        size_t bufferId = (i + id) % procCount;

        // Push a simple kernel on it
        simpleKernel<<<blocks, threads, 0, stream>>>((char *)ptrs[bufferId], DATA_SIZE, id);
        // 检查启动错误不会等 GPU 写完。下面让当前 CPU 线程等自己的流完成，才可向其他进程报告本轮写完。
        checkCudaErrors(cudaGetLastError());
        checkCudaErrors(cudaStreamSynchronize(stream));

        // Wait for all my sibling processes to push this stage of their work
        // before proceeding to the next. This prevents siblings from racing
        // ahead and clobbering the recorded event or waiting on the wrong
        // recorded event.
        // 上面的英文注释提到了事件，本循环实际通过流同步和进程屏障协调。父进程不参加这里的屏障。
        // 只等自己的流，进程 0 可能过早开始第 1 轮写 B1，此时进程 1 还在写第 0 轮的 B1。
        // 只等进程到齐，则可能大家都提交了核函数，GPU 还没写完。两处等待一起保证跨轮写入有顺序。
        barrierWait(&shm->barrier, &shm->sense, (unsigned int)procCount);
        if (id == 0) {
            printf("Step %lld done\n", (unsigned long long)i);
        }
    }

    // Now wait for my buffer to be ready so I can copy it locally and verify it
    // 最后一轮的屏障已保证所有写入完成。双卡时进程 0 回读 B0，即使它自己最后写的是 B1。
    checkCudaErrors(cudaMemcpyAsync(&verification_buffer[0], ptrs[id], DATA_SIZE, cudaMemcpyDeviceToHost, stream));

    // And wait for all the queued up work to complete
    checkCudaErrors(cudaStreamSynchronize(stream));

    printf("Process %d: verifying...\n", id);

    // The contents should have the id of the sibling just after me
    // 设 N = procCount。最后一轮 i = N - 1，进程 w 写的是 (w + N - 1) % N 号缓冲区。
    // 反推编号为 id 的缓冲区，最后的写入者 w = (id + 1) % N。双卡时 B0 全是 1，B1 全是 0。
    // 原例遇到不匹配只打印位置和值，检查运行结果时还要查看输出中是否出现 Verification mismatch。
    char compareId = (char)((id + 1) % procCount);
    for (unsigned long long j = 0; j < DATA_SIZE; j++) {
        if (verification_buffer[j] != compareId) {
            printf("Process %d: Verification mismatch at %lld: %d != %d\n",
                   id,
                   j,
                   (int)verification_buffer[j],
                   (int)compareId);
        }
    }

    // Clean up!
    for (i = 0; i < procCount; i++) {
        // Free the memory before the exporter process frees it
        // 释放当前进程导入的每一份映射，包括其他 GPU 上的。下面同步完成后，子进程才退出。
        checkCudaErrors(cudaFreeAsync(ptrs[i], stream));
    }

    // And wait for all the queued up work to complete
    checkCudaErrors(cudaStreamSynchronize(stream));
    checkCudaErrors(cudaStreamDestroy(stream));

    printf("Process %d complete!\n", id);
}

static void parentProcess(char *app)
{
    // 父进程保留原始设备指针和子进程的 PID，直到确认所有导入者都用完了这些分配。
    sharedMemoryInfo            info;
    int                         devCount, i;
    volatile shmStruct         *shm = NULL;
    std::vector<void *>         ptrs;
    std::vector<Process>        processes;
    cudaMemAllocationHandleType handleType = cudaMemHandleTypeNone;
    pid_t                       pid;
    char                        pidString[20] = {0};
    char                        lshmName[40]  = {0};

    pid = getpid();
    snprintf(pidString, sizeof(pidString), "%d", pid);
    strcat(lshmName, shmName);
    strcat(lshmName, pidString);

    printf("PP: lshmName = %s\n", lshmName);

    checkCudaErrors(cudaGetDeviceCount(&devCount));
    // cuDeviceGet 是 Driver API。后面的筛选和分配使用 Runtime API，实际入选的设备号写进 shm->devices。
    std::vector<CUdevice> devices(devCount);
    for (i = 0; i < devCount; i++) {
        cuDeviceGet(&devices[i], i);
    }

    // 这里仅创建主机上的控制信息区。Linux 路径见 Common/helper_multiprocess.cpp 中的
    // shm_open、ftruncate 和 mmap。真正的 GPU 缓冲区稍后才用 cudaMallocAsync 分配。
    if (sharedMemoryCreate(lshmName, sizeof(*shm), &info) != 0) {
        printf("Failed to create shared memory slab\n");
        exit(EXIT_FAILURE);
    }
    shm = (volatile shmStruct *)info.addr;
    memset((void *)shm, 0, sizeof(*shm));

    // Pick all the devices that can access each other's memory for this test
    // Keep in mind that CUDA has minimal support for fork() without a
    // corresponding exec() in the child process, but in this case our
    // spawnProcess will always exec, so no need to worry.
    for (i = 0; i < devCount; i++) {
        bool           allPeers = true;
        cudaDeviceProp prop;
        checkCudaErrors(cudaGetDeviceProperties(&prop, i));

        // 第一步检查设备能否用流有序内存池，第二步检查能用哪种操作系统句柄把池交给其他进程。
        int isMemPoolSupported = 0;
        checkCudaErrors(cudaDeviceGetAttribute(&isMemPoolSupported, cudaDevAttrMemoryPoolsSupported, i));
        // CUDA IPC is only supported on devices with unified addressing
        if (!isMemPoolSupported) {
            printf("Device %d does not support cuda memory pools, skipping...\n", i);
            continue;
        }
        int supportedHandleTypes = 0;
        checkCudaErrors(cudaDeviceGetAttribute(&supportedHandleTypes, cudaDevAttrMemoryPoolSupportedHandleTypes, i));
        if (supportedHandleTypes == 0) {
            printf("Device %d does not support Memory pool based IPC, skipping...\n", i);
            continue;
        }

        // supportedHandleTypes 是位掩码。T400 实测为 9，9 & 1 = 1，支持 POSIX 文件描述符。
        // 首次选定类型后，后续设备也要支持它。所有子进程从共享区读取同一个 handleType。
        if (handleType == cudaMemHandleTypeNone) {
            if (supportedHandleTypes & cudaMemHandleTypePosixFileDescriptor) {
                handleType = cudaMemHandleTypePosixFileDescriptor;
            }
            else if (supportedHandleTypes & cudaMemHandleTypeWin32) {
                handleType = cudaMemHandleTypeWin32;
            }
            else {
                printf("Device %d does not support any supported handle types, skipping...\n", i);
                continue;
            }
        }
        else {
            if ((supportedHandleTypes & handleType) != handleType) {
                printf("Mixed handle types are not supported, waiving test\n");
                exit(EXIT_WAIVED);
            }
        }
        // This sample requires two processes accessing each device, so we need
        // to ensure exclusive or prohibited mode is not set
        // 单卡时也有父子两个进程使用这张卡，示例只接收默认计算模式。
        int computeMode;
        checkCudaErrors(cudaDeviceGetAttribute(&computeMode, cudaDevAttrComputeMode, i));
        if (computeMode != cudaComputeModeDefault) {
            printf("Device %d is in an unsupported compute mode for this sample\n", i);
            continue;
        }
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
        // CUDA IPC on Windows is only supported on TCC
        if (!prop.tccDriver) {
            printf("Device %d is not in TCC mode\n", i);
            continue;
        }
#endif

        // 当前候选卡 i 必须能访问每张已选卡，反方向也要成立，因为轮转时双方都会写对方的显存。
        // 第一张卡还没有比较对象，循环执行 0 次，所以单卡也有机会入选。
        for (int j = 0; j < shm->nprocesses; j++) {
            int canAccessPeerIJ, canAccessPeerJI;
            checkCudaErrors(cudaDeviceCanAccessPeer(&canAccessPeerJI, shm->devices[j], i));
            checkCudaErrors(cudaDeviceCanAccessPeer(&canAccessPeerIJ, i, shm->devices[j]));
            if (!canAccessPeerIJ || !canAccessPeerJI) {
                allPeers = false;
                break;
            }
        }
        if (allPeers) {
            // Enable peers here.  This isn't necessary for IPC, but it will
            // setup the peers for the device.  For systems that only allow 8
            // peers per GPU at a time, this acts to remove devices from CanAccessPeer
            // 这里在父进程中建立普通的双向 peer 访问。池分配的访问权限由 cudaMemPoolSetAccess 单独控制。
            for (int j = 0; j < shm->nprocesses; j++) {
                checkCudaErrors(cudaSetDevice(i));
                checkCudaErrors(cudaDeviceEnablePeerAccess(shm->devices[j], 0));
                checkCudaErrors(cudaSetDevice(shm->devices[j]));
                checkCudaErrors(cudaDeviceEnablePeerAccess(i, 0));
            }
            // 假设物理设备 0 被跳过，设备 1 首先入选，就有 devices[0] = 1，子进程 0 将使用设备 1。
            shm->devices[shm->nprocesses++] = i;
            if (shm->nprocesses >= MAX_DEVICES)
                break;
        }
        else {
            printf("Device %d is not peer capable with some other selected peers, "
                   "skipping\n",
                   i);
        }
    }

    if (shm->nprocesses == 0) {
        printf("No CUDA devices support IPC\n");
        exit(EXIT_WAIVED);
    }

    if (handleType == cudaMemHandleTypeNone) {
        printf("No supported handle types found, waiving test\n");
        exit(EXIT_WAIVED);
    }

    std::vector<ShareableHandle> shareableHandles(shm->nprocesses);
    std::vector<cudaStream_t>    streams(shm->nprocesses);
    std::vector<cudaMemPool_t>   pools(shm->nprocesses);

    // Now allocate memory for each process and fill the shared
    // memory buffer with the export data and get memPool handles to communicate
    // 每个 i 对应一条父进程创建的流、一个独立的池和一份 64 MiB 分配。子进程稍后会创建自己的流。
    for (i = 0; i < shm->nprocesses; i++) {
        void *ptr = NULL;
        checkCudaErrors(cudaSetDevice(shm->devices[i]));
        checkCudaErrors(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
        // Allocate an explicit pool with IPC capabilities
        // 默认设备池不能导出给其他进程，这里显式指定支持导出的 handleTypes。
        // Pinned 表示分配的位置固定。location.type 和 id 把位置指定为某张 GPU，和 cudaMallocHost 有区别。
        cudaMemPoolProps poolProps;
        memset(&poolProps, 0, sizeof(cudaMemPoolProps));
        poolProps.allocType   = cudaMemAllocationTypePinned;
        poolProps.handleTypes = handleType;

        poolProps.location.type = cudaMemLocationTypeDevice;
        poolProps.location.id   = shm->devices[i];

        checkCudaErrors(cudaMemPoolCreate(&pools[i], &poolProps));

        // Query the shareable handle for the pool
        // Allocate memory in a stream from the pool just created
        // 对照上一个示例，本行多了第三个参数 pools[i]。CUDA 13.2 的 cuda_runtime.h 把这个 C++ 重载
        // 转给 cudaMallocFromPoolAsync。&ptr 接收父进程里的设备地址，分配操作排进 streams[i]。
        checkCudaErrors(cudaMallocAsync(&ptr, DATA_SIZE, pools[i], streams[i]));

        // 第一步，导出整个池的操作系统句柄。先放进父进程的数组，等子进程绑定好套接字以后再发送。
        checkCudaErrors(cudaMemPoolExportToShareableHandle(&shareableHandles[i], pools[i], handleType, 0));

        // Memset handle to 0 to make sure call to `cudaMemPoolImportPointer` in
        // childProcess will fail if the following call to
        // `cudaMemPoolExportPointer` fails.
        memset((void *)&shm->exportPtrData[i], 0, sizeof(cudaMemPoolPtrExportData));
        // Get the opaque ‘bag-of-bits’ representing the allocation
        // 第二步，为 ptr 指向的这一份分配生成导出记录，直接写入共享内存。子进程把该记录交还给 CUDA 解析。
        // 例如图像处理进程想与另一个进程共享某帧图像，两者还要约定帧何时已写好、何时可以复用。
        checkCudaErrors(cudaMemPoolExportPointer((cudaMemPoolPtrExportData *)&shm->exportPtrData[i], ptr));
        ptrs.push_back(ptr);
    }

    shm->handleType = handleType;

    // Launch the child processes!
    // Linux 下 spawnProcess 先 fork，再用 execvp 重新执行 app。如 args = {程序路径, "0", NULL}，
    // 新进程进入 main 时 argc = 2，调用 childProcess(0)。父进程保留它的 PID 以便寻址和等待。
    for (i = 0; i < shm->nprocesses; i++) {
        char        devIdx[10];
        char *const args[] = {app, devIdx, NULL};
        Process     process;

        SPRINTF(devIdx, "%d", i);

        if (spawnProcess(&process, app, args)) {
            printf("Failed to create process\n");
            exit(EXIT_FAILURE);
        }

        processes.push_back(process);
    }

    // 这个 +1 是父进程自己。等所有子进程准备好接收端，再发句柄。屏障只协调 CPU 进程。
    // CUDA 要求子进程首次访问前，父进程的分配已经完成。复用这段代码时应显式建立这个顺序，
    // 例如先同步各分配流再通知子进程。这里的主机屏障本身没有等待任何 CUDA 流。
    barrierWait(&shm->barrier, &shm->sense, (unsigned int)(shm->nprocesses + 1));

    ipcHandle *ipcParentHandle = NULL;
    checkIpcErrors(ipcCreateSocket(ipcParentHandle, ipcName, processes));
    // 每个子进程都要能写每块缓冲区。两卡时每个子进程收到两个池句柄，父进程共发送四次。
    checkIpcErrors(ipcSendShareableHandles(ipcParentHandle, shareableHandles, processes));

    // Close the shareable handles as they are not needed anymore.
    // 此处关闭发送方的描述符和套接字，原始显存及内存池保留到子进程全部退出。
    for (int i = 0; i < shm->nprocesses; i++) {
        checkIpcErrors(ipcCloseShareableHandle(shareableHandles[i]));
    }
    checkIpcErrors(ipcCloseSocket(ipcParentHandle));

    // And wait for them to finish
    // 对应子进程末尾的 cudaFreeAsync 和流同步。waitProcess 等待指定 PID 退出并取回退出码。
    for (i = 0; i < processes.size(); i++) {
        if (waitProcess(&processes[i]) != EXIT_SUCCESS) {
            printf("Process %d failed!\n", i);
            exit(EXIT_FAILURE);
        }
    }

    // Clean up!
    // 所有导入者都已释放后，父进程切回每张卡，在原流上释放原始分配，等释放完成再销毁池。
    for (i = 0; i < shm->nprocesses; i++) {
        checkCudaErrors(cudaSetDevice(shm->devices[i]));
        checkCudaErrors(cudaFreeAsync(ptrs[i], streams[i]));
        checkCudaErrors(cudaStreamSynchronize(streams[i]));
        checkCudaErrors(cudaMemPoolDestroy(pools[i]));
    }

    sharedMemoryClose(&info);
}

// Host code
// 从无额外参数的 main 进入父进程。子进程编号由父进程传入，单独在命令行传 0 会缺少配套的共享对象。
int main(int argc, char **argv)
{
#if defined(__arm__) || defined(__aarch64__) || defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
    printf("Not supported on ARM or Windows\n");
    return EXIT_WAIVED;
#else
    if (argc == 1) {
        parentProcess(argv[0]);
    }
    else {
        childProcess(atoi(argv[1]));
    }
    return EXIT_SUCCESS;
#endif
}

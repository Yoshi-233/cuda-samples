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
#include <stdio.h>
#include <stdlib.h>
#include <vector>

#include "helper_cuda.h"
#include "helper_multiprocess.h"
/*
 * 从文件末尾的 main 开始读。父进程选卡并分配显存，每张入选的 GPU 对应一个计算子进程。
 * Linux 上父子进程用相同的名字找到主机共享内存，再通过其中的 CUDA IPC 句柄共享显存和事件。
 */
static const char shmName[] = "simpleIPCshm";
// For direct NVLINK and PCI-E peers, at max 8 simultaneous peers are allowed
// For NVSWITCH connected peers like DGX-2, simultaneous peers are not limited
// in the same way.
#define MAX_DEVICES (32)
// 每张入选的卡分配一块 64 MiB 的显存。下面按 char 写入，共 67,108,864 个字节。
#define DATA_SIZE   (64ULL << 20ULL) // 64MB

#if defined(__linux__)
// 原子地加上 x，返回更新后的值。屏障用 +1 统计到达人数，用 -1 统计离开人数。
#define cpu_atomic_add32(a, x) __sync_add_and_fetch(a, x)
#elif defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
#define cpu_atomic_add32(a, x) InterlockedAdd((volatile LONG *)a, x)
#else
#error Unsupported system
#endif

typedef struct shmStruct_st
{
    // 只统计参与轮转的子进程。父进程不执行核函数，也不参加每一轮的屏障。
    size_t               nprocesses;
    // 所有子进程共同读写这两个 CPU 变量。barrier 是计数，sense 控制当前能否放行。
    int                  barrier;
    int                  sense;
    // 下标 i 是逻辑编号。若选中 GPU 0 和 GPU 2，devices[1] 就是 2。
    int                  devices[MAX_DEVICES];
    // 下标 i 相同的两个句柄对应第 i 块显存和保护它的事件。64 MiB 数据留在 GPU 上。
    cudaIpcMemHandle_t   memHandle[MAX_DEVICES];
    cudaIpcEventHandle_t eventHandle[MAX_DEVICES];
} shmStruct;

__global__ void simpleKernel(char *ptr, int sz, char val)
{
    // 块 0 的线程 5 先写 ptr[5]，再写 ptr[5 + blocks * 128]，每次跨过整个网格的线程数。
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (; idx < sz; idx += (gridDim.x * blockDim.x)) {
        // val 是发起这次计算的子进程编号。编号 1 写入字节 0x01，与字符 '1' 的编码不同。
        ptr[idx] = val;
    }
}

static void barrierWait(volatile int *barrier, volatile int *sense, unsigned int n)
{
    int count;

    // Check-in
    // 两个子进程时，先到的拿到 1 并等待，后到的拿到 2 并把 sense 设为 1，双方才能离开。
    // volatile 让循环反复读取共享变量。计数更新的原子性由 cpu_atomic_add32 提供。
    count = cpu_atomic_add32(barrier, 1);
    if (count == n) // Last one in
        *sense = 1;
    while (!*sense)
        ;

    // Check-out
    // 最后一个把计数减到 0 的进程复位 sense。先离开的也要等复位，防止两轮计数混在一起。
    count = cpu_atomic_add32(barrier, -1);
    if (count == 0) // Last one out
        *sense = 0;
    while (*sense)
        ;
}

static void childProcess(int id)
{
    volatile shmStruct      *shm = NULL;
    cudaStream_t             stream;
    sharedMemoryInfo         info;
    size_t                   procCount, i;
    int                      blocks  = 0;
    int                      threads = 128;
    cudaDeviceProp           prop;
    // 每个子进程都保存自己导入的全部指针和事件，但只回读编号为 id 的一块显存。
    std::vector<void *>      ptrs;
    std::vector<cudaEvent_t> events;
    // vector<char> 在本进程的主机内存中预留整块校验空间，离开函数时自动释放。
    std::vector<char>        verification_buffer(DATA_SIZE);
    char                     pidString[20] = {0};
    char                     lshmName[40]  = {0};

    // Use parent process ID to create a unique shared memory name for Linux multi-process
#ifdef __linux__
    pid_t pid;
    // 例如父进程的 PID 为 1234，所有子进程都拼出 simpleIPCshm1234。
    pid = getppid();
    snprintf(pidString, sizeof(pidString), "%d", pid);
#endif
    strcat(lshmName, shmName);
    strcat(lshmName, pidString);

    printf("CP: lshmName = %s\n", lshmName);

    // helper_multiprocess.cpp 把已有的主机共享内存映射到本进程，起始地址写入 info.addr。
    if (sharedMemoryOpen(lshmName, sizeof(shmStruct), &info) != 0) {
        printf("Failed to create shared memory slab\n");
        exit(EXIT_FAILURE);
    }
    shm       = (volatile shmStruct *)info.addr;
    procCount = shm->nprocesses;

    printf("Process %d: Starting on device %d...\n", id, shm->devices[id]);

    // id 来自命令行。先查表选定执行核函数的 GPU，后续切换缓冲区时执行设备保持不变。
    checkCudaErrors(cudaSetDevice(shm->devices[id]));
    checkCudaErrors(cudaGetDeviceProperties(&prop, shm->devices[id]));
    // 这条流免去与传统默认流之间的隐式同步，流内的等待、写入、记录事件仍按顺序执行。
    checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    // 每块 128 个线程，动态共享内存为 0 字节。先求每个 SM 最多能同时驻留多少个这样的块，
    // 再乘 SM 数得到本次网格大小。剩余字节由 simpleKernel 里的跨步循环覆盖。
    checkCudaErrors(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, simpleKernel, threads, 0));
    blocks *= prop.multiProcessorCount;

    // Open and track all the allocations and events created in the master
    // process for use later
    for (i = 0; i < procCount; i++) {
        void       *ptr = NULL;
        cudaEvent_t event;

        // Notice, we don't need to explicitly enable peer access for
        // allocations on other devices.
        /*
         * 每个子进程都要轮流写所有缓冲区，所以这里遍历全部 i。
         * *(cudaIpcMemHandle_t *)&... 取出句柄值传入，&ptr 接收本进程能用的设备指针。
         * 它映射父进程分配的同一块显存，指针数值可以不同。跨卡时按需尝试开启 P2P。
         */
        checkCudaErrors(
            cudaIpcOpenMemHandle(&ptr, *(cudaIpcMemHandle_t *)&shm->memHandle[i], cudaIpcMemLazyEnablePeerAccess));
        // event 是本进程访问共享事件的本地句柄。一个进程记录它，另一个进程就能在流里等它。
        checkCudaErrors(cudaIpcOpenEventHandle(&event, *(cudaIpcEventHandle_t *)&shm->eventHandle[i]));

        ptrs.push_back(ptr);
        events.push_back(event);
    }

    // At each iteration of the loop, each sibling process will push work on
    // their respective devices accessing the next peer mapped buffer allocated
    // by the master process (these can come from other sibling processes as
    // well). To coordinate each process' access, we force the stream to wait for
    // the work already accessing this buffer asynchronously through IPC events,
    // allowing the CPU processes to continue to queue more work.
    for (i = 0; i < procCount; i++) {
        /*
         * 同一轮各进程的目标互不相同。下一轮每个进程的目标向后移动一格，到末尾就绕回 0。
         * i = 0 时，进程 0 往缓冲区 0 写 0，进程 1 往缓冲区 1 写 1。
         * i = 1 时，进程 0 往缓冲区 1 写 0，进程 1 往缓冲区 0 写 1。以上按两个子进程推算。
         */
        size_t bufferId = (i + id) % procCount;
        // Wait for the buffer to be accessed to be ready
        // 流中后续工作要等调用时该事件最近一次记录的工作完成。第一轮还没有记录，直接通过。
        // 第二轮进程 0 等 events[1]，保证进程 1 上一轮写完缓冲区 1，自己才开始覆盖它。
        checkCudaErrors(cudaStreamWaitEvent(stream, events[bufferId], 0));
        // Push a simple kernel on it
        // bufferId 选写入地址，id 决定写入的值。启动后立即检查提交错误，CPU 仍可继续排队。
        simpleKernel<<<blocks, threads, 0, stream>>>((char *)ptrs[bufferId], DATA_SIZE, id);
        checkCudaErrors(cudaGetLastError());
        // Signal that this buffer is ready for the next consumer
        // 将事件记录排在核函数之后。调用返回时写入可能还在进行，事件完成才代表写完。
        checkCudaErrors(cudaEventRecord(events[bufferId], stream));
        // Wait for all my sibling processes to push this stage of their work
        // before proceeding to the next. This prevents siblings from racing
        // ahead and clobbering the recorded event or waiting on the wrong
        // recorded event.
        // 这里等的是所有 CPU 子进程都已提交本轮的事件记录。否则快进程可能过早发出下一轮
        // 的等待，看到旧记录甚至空事件。打印 Step done 时，GPU 上的写入仍可能正在执行。
        barrierWait(&shm->barrier, &shm->sense, (unsigned int)procCount);
        if (id == 0) {
            printf("Step %lld done\n", (unsigned long long)i);
        }
    }

    // Now wait for my buffer to be ready so I can copy it locally and verify it
    // 回到自己的缓冲区。进程 0 最后写的是缓冲区 1，回读缓冲区 0 前要等进程 1 写完它。
    checkCudaErrors(cudaStreamWaitEvent(stream, events[id], 0));
    // 同一条流接着把 DATA_SIZE 字节从显存复制到本进程的主机数组。
    checkCudaErrors(cudaMemcpyAsync(&verification_buffer[0], ptrs[id], DATA_SIZE, cudaMemcpyDeviceToHost, stream));
    // And wait for all the queued up work to complete
    // 这次是 CPU 等自己的流完成，保证下面逐字节读取时，回传的数据已经可用。
    checkCudaErrors(cudaStreamSynchronize(stream));

    printf("Process %d: verifying...\n", id);

    // The contents should have the id of the sibling just after me
    // 设子进程数为 n。最后一轮 i = n - 1，写入者 p 满足 (n - 1 + p) % n = id，
    // 解得 p = (id + 1) % n。两个子进程时，缓冲区 0 应全为 1，缓冲区 1 应全为 0。
    char compareId = (char)((id + 1) % procCount);
    for (unsigned long long j = 0; j < DATA_SIZE; j++) {
        // 此处分支只打印不匹配的位置和值，发现差异不会主动把子进程退出码改为失败。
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
        // 子进程关闭导入的映射、销毁本地事件句柄。原始显存留给父进程统一 cudaFree。
        checkCudaErrors(cudaIpcCloseMemHandle(ptrs[i]));
        checkCudaErrors(cudaEventDestroy(events[i]));
    }

    checkCudaErrors(cudaStreamDestroy(stream));

    printf("Process %d complete!\n", id);
}

static void parentProcess(char *app)
{
    sharedMemoryInfo         info;
    int                      devCount, i;
    volatile shmStruct      *shm = NULL;
    // 父进程自己保留原始设备指针、事件和子进程标识，最后按创建顺序逐个回收。
    std::vector<void *>      ptrs;
    std::vector<cudaEvent_t> events;
    std::vector<Process>     processes;
    char                     pidString[20] = {0};
    char                     lshmName[40]  = {0};

    // Use current process ID to create a unique shared memory name for Linux multi-process
#ifdef __linux__
    pid_t pid;
    // 父进程用自己的 PID 命名。子进程通过 getppid() 得到相同的编号。
    pid = getpid();
    snprintf(pidString, sizeof(pidString), "%d", pid);
#endif
    strcat(lshmName, shmName);
    strcat(lshmName, pidString);

    printf("PP: lshmName = %s\n", lshmName);

    checkCudaErrors(cudaGetDeviceCount(&devCount));

    // sizeof(*shm) 求的是整个 shmStruct 的大小，求值时无须访问当前为空的指针。
    // 创建成功返回 0。info.addr 指向主机映射，先清零设备计数、屏障状态和句柄数组。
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

        // CUDA IPC is only supported on devices with unified addressing
        // 先检查统一虚拟寻址（UVA）。跨进程仍需导出和导入句柄，不能直接传父进程的指针。
        if (!prop.unifiedAddressing) {
            printf("Device %d does not support unified addressing, skipping...\n", i);
            continue;
        }
        // This sample requires two processes accessing each device, so we need
        // to ensure exclusive or prohibited mode is not set
        int computeMode;
        // 父进程分配显存，子进程在同一张卡上计算。本例只接受允许多个进程使用的默认模式。
        checkCudaErrors(cudaDeviceGetAttribute(&computeMode, cudaDevAttrComputeMode, i));
        if (computeMode != cudaComputeModeDefault) {
            printf("Device %d is in an unsupported compute mode for this sample\n", i);
            continue;
        }

        // 每个子进程都要写其他卡上的显存。候选卡 i 要与每张已选卡双向互访才会入选。
        // 第一张合格的卡无需检查其他卡，因此只有一张卡时也有机会运行本例。
        for (int j = 0; j < shm->nprocesses; j++) {
            int canAccessPeerIJ, canAccessPeerJI;
            // 第一个输出记录已选卡能否访问 i，第二个记录 i 能否访问已选卡。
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
            // 父进程切换当前设备，分别开启两个方向。子进程稍后导入句柄时可按需开启访问。
            for (int j = 0; j < shm->nprocesses; j++) {
                checkCudaErrors(cudaSetDevice(i));
                checkCudaErrors(cudaDeviceEnablePeerAccess(shm->devices[j], 0));
                checkCudaErrors(cudaSetDevice(shm->devices[j]));
                checkCudaErrors(cudaDeviceEnablePeerAccess(i, 0));
            }
            // 后置 ++ 先用原计数作下标保存真实设备号，再给参与计算的子进程数加 1。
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

    // 只有一张卡入选时，父进程仍会创建一个子进程。它只写缓冲区 0，预期每个字节都是 0。
    if (shm->nprocesses == 0) {
        printf("No CUDA devices support IPC\n");
        exit(EXIT_WAIVED);
    }

    // Now allocate memory and an event for each process and fill the shared
    // memory buffer with the IPC handles to communicate
    for (i = 0; i < shm->nprocesses; i++) {
        void       *ptr = NULL;
        cudaEvent_t event;

        checkCudaErrors(cudaSetDevice(shm->devices[i]));
        // cudaMalloc 把本进程的设备指针写入 ptr。导出时把可传递的句柄直接写到共享结构里。
        checkCudaErrors(cudaMalloc(&ptr, DATA_SIZE));
        checkCudaErrors(cudaIpcGetMemHandle((cudaIpcMemHandle_t *)&shm->memHandle[i], ptr));
        // 每块显存配一个事件，记录最近一次写入。跨进程事件必须同时指定禁用计时的标志。
        checkCudaErrors(cudaEventCreate(&event, cudaEventDisableTiming | cudaEventInterprocess));
        // 导出后，其他进程通过同一下标 i 找到这块显存及对应的事件。
        checkCudaErrors(cudaIpcGetEventHandle((cudaIpcEventHandle_t *)&shm->eventHandle[i], event));

        ptrs.push_back(ptr);
        events.push_back(event);
    }

    // Launch the child processes!
    for (i = 0; i < shm->nprocesses; i++) {
        char        devIdx[12]; // Increased size to ensure enough space for formatted integer
        // args[1] 保存 devIdx 数组的地址。下面填入字符串后，子进程就能从 argv[1] 读到它。
        char *const args[] = {app, devIdx, NULL};
        Process     process;

        snprintf(devIdx, sizeof(devIdx), "%d", i);

        // Linux 下 fork 后用 execvp 重新执行 app，带上逻辑编号 i，再次进入文件末尾的 main。
        if (spawnProcess(&process, app, args)) {
            printf("Failed to create process\n");
            exit(EXIT_FAILURE);
        }

        processes.push_back(process);
    }

    // And wait for them to finish
    // 全部启动后再逐个等待，保证各子进程有机会一起进入屏障。等它们关闭映射后才能释放显存。
    for (i = 0; i < processes.size(); i++) {
        if (waitProcess(&processes[i]) != EXIT_SUCCESS) {
            printf("Process %d failed!\n", i);
            exit(EXIT_FAILURE);
        }
    }

    // Clean up!
    for (i = 0; i < shm->nprocesses; i++) {
        // 切回最初分配资源的卡，等待最后一次记录完成，再销毁原始事件并释放显存。
        checkCudaErrors(cudaSetDevice(shm->devices[i]));
        checkCudaErrors(cudaEventSynchronize(events[i]));
        checkCudaErrors(cudaEventDestroy(events[i]));
        checkCudaErrors(cudaFree(ptrs[i]));
    }

    // 最后解除父进程对主机共享区的映射。
    sharedMemoryClose(&info);
}

int main(int argc, char **argv)
{
#if defined(__arm__) || defined(__aarch64__)
    // 这是本示例针对 ARM 目标的跳过条件。
    printf("Not supported on ARM\n");
    return EXIT_WAIVED;
#else
    // 同一个可执行文件有两条路径。正常启动时只有程序名，父进程负责准备资源并启动子进程。
    if (argc == 1) {
        parentProcess(argv[0]);
    }
    else {
        // 子进程把字符串转为从 0 开始的逻辑编号，实际使用的 GPU 还要查 devices 表。
        childProcess(atoi(argv[1]));
    }
    return EXIT_SUCCESS;
#endif
}

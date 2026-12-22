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

/******************************************************************************
 *
 *   Module: threadMigration.cpp
 *
 *   Description:
 *     Simple sample demonstrating multi-GPU/multithread functionality using
 *     the CUDA Context Management API.  This API allows the a CUDA context to
 *     be associated with a CPU process. A host thread may have only one device
 *     context current at a time.
 *
 *    Refer to the CUDA programming guide 4.5.3.3 on Context Management
 *
 ******************************************************************************/

/*
 * 建议先读文件末尾的 runTest，再沿 InitCUDAContext → ThreadProc → FinalErrorCheck 看一次正常运行。
 * 同目录 threadMigration.html 可以逐步观察三个 CPU 线程的栈顶、两份显存和共享上下文的生命周期。
 *
 * 用单卡 T400 的默认参数推演，C0 表示主线程为 GPU 0 创建的上下文，A 和 B 表示两次显存分配。
 *   主线程     创建 C0 → 加载模块、查找核函数 → 弹出 C0 → 创建两个工作线程 → 等它们退出 → 销毁 C0
 *   工作线程 0  压入 C0 → 分配 A → 启动核函数写 A → 回读、校验、释放 A → 弹出 C0
 *   工作线程 1  压入 C0 → 分配 B → 启动核函数写 B → 回读、校验、释放 B → 弹出 C0
 *
 * 每个 CPU 线程各有一份当前上下文栈。栈顶指明这条线程接下来的 Driver API 调用使用哪个执行环境。
 * 同一时刻，每个线程只能有一个当前上下文，多个线程可以同时选中同一个 C0。加载的模块和函数属于 C0。
 */
// MAXTHREADS 是整个程序存放工作线程参数和线程句柄的容量。NUM_INTS 是每次核函数要写的整数个数。
#define MAXTHREADS 256
#define NUM_INTS   32

#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
// Windows threads use different data structures
#include <windows.h>
DWORD            rgdwThreadIds[MAXTHREADS];
HANDLE           rghThreads[MAXTHREADS];
CRITICAL_SECTION g_cs;

#define ENTERCRITICALSECTION EnterCriticalSection(&g_cs);
#define LEAVECRITICALSECTION LeaveCriticalSection(&g_cs);
#define STRICMP              stricmp
#else

// Includes POSIX thread headers for Linux thread support
#include <pthread.h>
#include <stdint.h>
pthread_t       rghThreads[MAXTHREADS];
pthread_mutex_t g_mutex;

#define ENTERCRITICALSECTION pthread_mutex_lock(&g_mutex);
#define LEAVECRITICALSECTION pthread_mutex_unlock(&g_mutex);
#define STRICMP              strcasecmp
#endif

#include <cstring>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <helper_cuda_drvapi.h>
#include <iostream>
#include <stdio.h>
#include <stdlib.h>

using namespace std;

// NumThreads 是每张 GPU 对应的 CPU 工作线程数。ThreadLaunchCount 统计已通过回读校验的工作线程数。
int NumThreads;
int ThreadLaunchCount;

// CUDAContext 是示例定义的主机结构体，其中的 CUcontext 才是 CUDA 驱动提供的上下文句柄。
// 这个结构体用在两处。pContext 每张卡一份，保存初始化结果。g_ThreadParams 每个工作线程一份。
typedef struct _CUDAContext_st
{
    // 同一张卡上的工作线程拿到相同的三个句柄，分别指向上下文、已加载模块和其中的核函数。
    CUcontext   hcuContext;
    CUmodule    hcuModule;
    CUfunction  hcuFunction;
    // 每个工作线程单独调用 cuMemAlloc，将返回的设备地址写入自己那份参数的 dptr。
    CUdeviceptr dptr;
    // deviceID 是设备序号，threadNum 是本设备上的 CPU 工作线程编号。GPU 线程下标见另一个 .cu 文件。
    int         deviceID;
    int         threadNum;
} CUDAContext;

CUDAContext g_ThreadParams[MAXTHREADS];

// define input fatbin file
// 对照 CMakeLists.txt 的 CUDA_FATBIN_FILE。程序在运行时读取这个文件，构建时由 nvcc 单独生成。
#ifndef FATBIN_FILE
#define FATBIN_FILE "threadMigration_kernel64.fatbin"
#endif

bool gbAutoQuit = false;

////////////////////////////////////////////////////////////////////////////////
// declaration, forward
bool runTest(int argc, char **argv);

#define CLEANUP_ON_ERROR(dptr, hcuModule, hcuContext, status) \
    if (dptr)                                                 \
        cuMemFree(dptr);                                      \
    if (hcuModule)                                            \
        cuModuleUnload(hcuModule);                            \
    if (hcuContext)                                           \
        cuCtxDestroy(hcuContext);                             \
    return status;

#define THREAD_QUIT    \
    printf("Error\n"); \
    return 0;

// This sample uses the Driver API interface.  The CUDA context needs
// to be setup and the CUDA module (CUBIN) is built by NVCC
static CUresult InitCUDAContext(CUDAContext *pContext, CUdevice hcuDevice, int deviceID, char **argv)
{
    // pContext 指向主线程为当前设备预留的一个参数包。这里创建共享资源，实际计算所需的数组留给工作线程分配。
    CUcontext         hcuContext      = 0;
    CUmodule          hcuModule       = 0;
    CUfunction        hcuFunction     = 0;
    CUdeviceptr       dptr            = 0;
    CUctxCreateParams ctxCreateParams = {};

    // cuCtxCreate: Function works on floating contexts and current context
    // 主线程创建 C0。&hcuContext 接收句柄，ctxCreateParams 零初始化，flags 为 0，hcuDevice 指定设备。
    // 成功返回 CUDA_SUCCESS 后，C0 已在当前线程的上下文栈顶。因此后续加载模块时无需再次传入设备编号。
    CUresult status = cuCtxCreate(&hcuContext, &ctxCreateParams, 0, hcuDevice);

    if (CUDA_SUCCESS != status) {
        fprintf(stderr, "cuCtxCreate for <deviceID=%d> failed %d\n", deviceID, status);
        CLEANUP_ON_ERROR(dptr, hcuModule, hcuContext, status);
    }

    status = CUDA_ERROR_INVALID_IMAGE;

    string             module_path, ptx_source;
    std::ostringstream fatbin;

    // Common/helper_cuda_drvapi.h 中的 findFatbinPath 将路径写进 module_path，将二进制内容读进 fatbin。
    // 找到路径后还要检查内容是否为空。此时数据在 CPU 内存里，尚未交给驱动加载。
    if (!findFatbinPath(FATBIN_FILE, module_path, argv, fatbin)) {
        exit(EXIT_FAILURE);
    }
    else {
        printf("> initCUDA loading module: <%s>\n", module_path.c_str());
    }

    if (!fatbin.str().size()) {
        printf("fatbin file empty. exiting..\n");
        exit(EXIT_FAILURE);
    }

    // Create module from binary file (FATBIN)
    // 把 fatbin 中适合当前设备的代码加载到 C0，取得模块句柄。两条工作线程可以复用这一次加载的结果。
    checkCudaErrors(cuModuleLoadData(&hcuModule, fatbin.str().c_str()));

    // 按名称取核函数句柄。threadMigration_kernel.cu 用 extern "C" 保留了 kernelFunction 这个符号名。
    status = cuModuleGetFunction(&hcuFunction, hcuModule, "kernelFunction");

    if (CUDA_SUCCESS != status) {
        fprintf(stderr, "cuModuleGetFunction failed %d\n", status);
        CLEANUP_ON_ERROR(dptr, hcuModule, hcuContext, status);
    }

    // Here we must release the CUDA context from the thread context
    // Pop 只改变调用线程的栈顶。例如原栈为 [C旧, C0]，弹出后 C旧 再次成为当前上下文。
    // T400 单卡实验里，主线程原来没有当前上下文，弹出后 cuCtxGetCurrent 返回的句柄为空。
    // NULL 表示无需再接收被弹出的句柄。局部变量 hcuContext 仍然保存 C0，模块和核函数也仍然有效。
    status = cuCtxPopCurrent(NULL);

    if (CUDA_SUCCESS != status) {
        fprintf(stderr, "cuCtxPopCurrent failed %d\n", status);
        CLEANUP_ON_ERROR(dptr, hcuModule, hcuContext, status);
    }

    // 把仍然有效的句柄写回主线程的 pContext[iDevice]。runTest 随后把这些值复制给各个工作线程。
    pContext->hcuContext  = hcuContext;
    pContext->hcuModule   = hcuModule;
    pContext->hcuFunction = hcuFunction;
    pContext->deviceID    = deviceID;

    return CUDA_SUCCESS;
}

// ThreadProc launches the CUDA kernel on a CUDA context.
// We have more than one thread that talks to a CUDA context
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
DWORD WINAPI ThreadProc(CUDAContext *pParams)
#else
void *ThreadProc(CUDAContext *pParams)
#endif
{
    int  wrong = 0;
    int *pInt  = 0;

    // 这里打印的是主线程传来的句柄，打印时还没有 Push。要查本 CPU 线程实际选中了谁，可以用 cuCtxGetCurrent。
    printf("<CUDA Device=%d, Context=%p, Thread=%d> - ThreadProc() Launched...\n",
           pParams->deviceID,
           pParams->hcuContext,
           pParams->threadNum);

    // cuCtxPushCurrent: Attach the caller CUDA context to the thread context.
    // 从自己的参数包取出 C0，压到当前工作线程的栈顶。线程 0 和线程 1 各自压入一次，栈彼此独立。
    // 两个线程可以同时让 C0 成为当前上下文。Push 不会把 C0 从另一个线程的栈上拿走，也没有独占这张 GPU。
    CUresult status = cuCtxPushCurrent(pParams->hcuContext);

    if (CUDA_SUCCESS != status) {
        THREAD_QUIT;
    }
    // 每次分配 32 × 4 = 128 字节。两个数组都属于 C0，靠各自的地址区分。共享 C0 本身不提供线程间内存隔离。
    // 临时实验中让两个工作线程在分配后等齐，确认两份分配同时存在、地址不同，两个栈顶均为 C0。
    // 原例没有这道实验屏障。若一份显存已释放，后一次分配有可能复用同一地址。
    checkCudaErrors(cuMemAlloc(&pParams->dptr, NUM_INTS * sizeof(int)));

    // There are two ways to launch CUDA kernels via the Driver API.
    // In this CUDA Sample, we illustrate both ways to pass parameters
    // and specify parameters.  By default we use the simpler method.

    if (1) {
        // This is the new CUDA 4.0 API for Kernel Parameter passing and Kernel
        // Launching (simpler method)
        // 原例固定走这一支。kernelFunction 只有一个 int * 参数，所以虽然数组长度为 5，实际只用 args[0]。
        // pParams->dptr 保存设备地址 A 或 B。&pParams->dptr 是主机上存放该地址的变量的地址，
        // 驱动从这里复制参数值，核函数的 input 最终得到 A 或 B。
        void *args[5] = {&pParams->dptr};

        // new CUDA 4.0 Driver API Kernel launch call
        // 网格 1×1×1，每块 32×1×1 个 GPU 线程，动态共享内存 0 字节，流为 NULL，参数由 args 提供。
        // 两个 CPU 工作线程各提交一次启动。两次都使用默认流，不能从 CPU 线程的并发推断两个核函数执行重叠。
        status = cuLaunchKernel(pParams->hcuFunction, 1, 1, 1, 32, 1, 1, 0, NULL, args, NULL);

        if (CUDA_SUCCESS != status) {
            fprintf(stderr, "cuLaunch failed %d\n", status);
            THREAD_QUIT;
        }
    }
    else {
        // This is the new CUDA 4.0 API for Kernel Parameter passing and Kernel
        // Launching (advanced method)
        // 备用写法把参数值按布局装入一段缓冲区，通过 cuLaunchKernel 最后一个 extra 参数传入。
        // 这里仅需放一个 CUdeviceptr。复用时要保证写入对齐，并注意 BUFFER_SIZE 要求指向 size_t，
        // 下方示例用的是 int offset，该分支在当前程序中不会执行。
        int  offset = 0;
        char argBuffer[256];

        // pass in launch parameters (not actually de-referencing CUdeviceptr).
        // CUdeviceptr is storing the value of the parameters
        *((CUdeviceptr *)&argBuffer[offset]) = pParams->dptr;
        offset += sizeof(CUdeviceptr);

        void *kernel_launch_config[5] = {
            CU_LAUNCH_PARAM_BUFFER_POINTER, argBuffer, CU_LAUNCH_PARAM_BUFFER_SIZE, &offset, CU_LAUNCH_PARAM_END};

        // new CUDA 4.0 Driver API Kernel launch call
        status = cuLaunchKernel(pParams->hcuFunction, 1, 1, 1, 32, 1, 1, 0, 0, NULL, (void **)&kernel_launch_config);

        if (CUDA_SUCCESS != status) {
            fprintf(stderr, "cuLaunch failed %d\n", status);
            THREAD_QUIT;
        }
    }

    // pInt 指向本工作线程用于接收结果的 128 字节主机内存。dptr 指向核函数刚才写入的设备内存。
    pInt = (int *)malloc(NUM_INTS * sizeof(int));

    if (!pInt)
        return 0;

    // 同步回读成功时，主机可以直接读取结果。两个工作线程都应读到 [32, 31, ..., 1]。
    // 例如 GPU 线程 7 写入 32 - 7 = 25。临时副本实测两份回读的下标 0、7、31 均为 32、25、1。
    if (CUDA_SUCCESS == cuMemcpyDtoH(pInt, pParams->dptr, NUM_INTS * sizeof(int))) {
        for (int i = 0; i < NUM_INTS; i++) {
            if (pInt[i] != 32 - i) {
                printf("<CUDA Device=%d, Context=%p, Thread=%d> error [%d]=%d!\n",
                       pParams->deviceID,
                       pParams->hcuContext,
                       pParams->threadNum,
                       i,
                       pInt[i]);
                wrong++;
            }
        }

        // wrong 是每个工作线程的局部变量，ThreadLaunchCount 则由所有线程共享。Linux 下这里锁住 g_mutex。
        // 若两个线程都从 0 开始做未保护的读、改、写，可能丢失一次加法。锁只保护成功计数，不包围核函数启动。
        ENTERCRITICALSECTION

        if (!wrong)
            ThreadLaunchCount += 1;

        LEAVECRITICALSECTION
    }

    // 正常路径中，各工作线程先释放各自的 CPU 数组，再趁 C0 仍是当前上下文时释放自己的设备数组。
    free(pInt);
    fflush(stdout);
    checkCudaErrors(cuMemFree(pParams->dptr));

    // cuCtxPopCurrent: Detach the current CUDA context from the calling thread.
    // 假设线程 0 先到此处，它弹出 C0 后，线程 1 仍可在自己的栈顶使用 C0。由主线程统一负责销毁。
    checkCudaErrors(cuCtxPopCurrent(NULL));

    printf("<CUDA Device=%d, Context=%p, Thread=%d> - ThreadProc() Finished!\n\n",
           pParams->deviceID,
           pParams->hcuContext,
           pParams->threadNum);

    return 0;
}

bool FinalErrorCheck(CUDAContext *pContext, int NumThreads, int deviceCount)
{
    // 统计的是整份数组校验成功的工作线程数。一张卡 × 每卡两条工作线程，期望计数为 2。
    if (ThreadLaunchCount != NumThreads * deviceCount) {
        printf("<Expected=%d, Actual=%d> ThreadLaunchCounts(s)\n", NumThreads * deviceCount, ThreadLaunchCount);
        return false;
    }
    else {
        for (int iDevice = 0; iDevice < deviceCount; iDevice++) {
            // cuCtxDestroy called on current context or a floating context
            // 正常收尾时主线程已经等到所有工作线程退出，每张卡的上下文只销毁一次。
            // Destroy 结束 C0 的生命周期，关联的模块和函数句柄随之失效。仅 Pop 不会产生这个效果。
            if (CUDA_SUCCESS != cuCtxDestroy(pContext[iDevice].hcuContext))
                return false;
        }

        return true;
    }
}

int main(int argc, char **argv)
{
    printf("Starting threadMigration\n");

    bool bTestResult = runTest(argc, argv);

    exit(bTestResult ? EXIT_SUCCESS : EXIT_FAILURE);
}

bool runTest(int argc, char **argv)
{
    // 先准备保护成功计数器的主机锁。主线程接下来要为每张卡创建上下文，再分派 CPU 工作线程。
    printf("[ threadMigration ] API test...\n");
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
    InitializeCriticalSection(&g_cs);
#else
    pthread_mutex_init(&g_mutex, NULL);
#endif
    // By default, we will launch 2 CUDA threads for each device
    // 从后面的 pthread_create 可以看到，2 指每张卡上的 CPU 工作线程数。每次核函数启动另有 32 个 GPU 线程。
    NumThreads = 2;

    if (argc > 1) {
        // If we are doing the QAtest or automated testing, we quit without
        // prompting
        if (checkCmdLineFlag(argc, (const char **)argv, "qatest")
            || checkCmdLineFlag(argc, (const char **)argv, "noprompt")) {
            gbAutoQuit = true;
        }

        // 实际解析的选项是 -numthreads=4 这样的形式。下方用法提示里的 -n 与这里的名字不一致。
        if (checkCmdLineFlag(argc, (const char **)argv, "numthreads")) {
            NumThreads = getCmdLineArgumentInt(argc, (const char **)argv, "numthreads");

            if (NumThreads < 1 || NumThreads > 15) {
                printf("Usage: \"threadMigration -n=<threads>\", <threads> ranges 1-15\n");
                return 1;
            }
        }
    }

    int      deviceCount;
    int      hcuDevice = 0;
    CUresult status;
    // Driver API 从 cuInit(0) 开始，接着枚举可见设备。单卡 T400 上 deviceCount = 1，设备号为 0。
    status = cuInit(0);

    if (CUDA_SUCCESS != status)
        return false;

    status = cuDeviceGetCount(&deviceCount);

    if (CUDA_SUCCESS != status)
        return false;

    printf("> %d CUDA device(s), %d Thread(s)/device to launched\n\n", deviceCount, NumThreads);

    if (deviceCount == 0) {
        return false;
    }

    int ihThread    = 0;
    int ThreadIndex = 0;

    // 主机端为每张卡留一份初始化结果。此时只分配了保存句柄的空间，稍后由 InitCUDAContext 创建上下文。
    CUDAContext *pContext = (CUDAContext *)malloc(sizeof(CUDAContext) * deviceCount);

    for (int iDevice = 0; iDevice < deviceCount; iDevice++) {
        char szName[256];
        status = cuDeviceGet(&hcuDevice, iDevice);

        if (CUDA_SUCCESS != status)
            return false;

        status = cuDeviceGetName(szName, 256, hcuDevice);

        if (CUDA_SUCCESS != status)
            return false;

        {
            int major = 0, minor = 0;
            checkCudaErrors(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, hcuDevice));
            checkCudaErrors(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, hcuDevice));
            int sharedMemPerBlock;
            checkCudaErrors(
                cuDeviceGetAttribute(&sharedMemPerBlock, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, hcuDevice));
            int totalConstantMemory;
            checkCudaErrors(
                cuDeviceGetAttribute(&totalConstantMemory, CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY, hcuDevice));
            int regsPerBlock;
            checkCudaErrors(
                cuDeviceGetAttribute(&regsPerBlock, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, hcuDevice));
            int clockRate;
            checkCudaErrors(cuDeviceGetAttribute(&clockRate, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, hcuDevice));
            printf("Device %d: \"%s\" (Compute %d.%d)\n", iDevice, szName, major, minor);
            printf("\tsharedMemPerBlock: %d\n", sharedMemPerBlock);
            printf("\tconstantMemory   : %d\n", totalConstantMemory);
            printf("\tregsPerBlock     : %d\n", regsPerBlock);
            printf("\tclockRate        : %d\n", clockRate);
            printf("\n");
        }

        // 初始化在内层线程循环之外，同一张卡上的多个工作线程只需创建一次上下文、加载一次模块。
        if (CUDA_SUCCESS != InitCUDAContext(&pContext[iDevice], hcuDevice, iDevice, argv)) {
            return FinalErrorCheck(pContext, NumThreads, deviceCount);
        }
        else {
            // iThread 是当前设备上的线程编号，ThreadIndex 是整个参数数组的下标。两张卡、每卡两线程时，
            // 设备 0 使用数组项 0、1，设备 1 使用数组项 2、3。每张卡内部的 threadNum 都从 0 重新开始。
            for (int iThread = 0; iThread < NumThreads; iThread++, ihThread++) {
                // 只复制句柄。单卡默认有两份参数包，二者的上下文、模块和核函数相同，dptr 留给各自的线程填写。
                g_ThreadParams[ThreadIndex].hcuContext  = pContext[iDevice].hcuContext;
                g_ThreadParams[ThreadIndex].hcuModule   = pContext[iDevice].hcuModule;
                g_ThreadParams[ThreadIndex].hcuFunction = pContext[iDevice].hcuFunction;
                g_ThreadParams[ThreadIndex].deviceID    = pContext[iDevice].deviceID;
                g_ThreadParams[ThreadIndex].threadNum   = iThread;
                // Launch (NumThreads) for each CUDA context
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
                rghThreads[ThreadIndex] = CreateThread(NULL,
                                                       0,
                                                       (LPTHREAD_START_ROUTINE)ThreadProc,
                                                       &g_ThreadParams[ThreadIndex],
                                                       0,
                                                       &rgdwThreadIds[ThreadIndex]);
#else // Assume we are running linux
                // Linux 从 ThreadProc 进入工作线程。最后一个参数传入对应数组项的地址，数组一直存活到线程退出。
                // 新线程可能立即运行，所以先把本项填好，再创建线程。两条线程打印日志的先后顺序没有保证。
                pthread_create(
                    &rghThreads[ThreadIndex], NULL, (void *(*)(void *))ThreadProc, &g_ThreadParams[ThreadIndex]);
#endif
                ThreadIndex += 1;
            }
        }
    }

    // Wait until all workers are done
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
    WaitForMultipleObjects(ThreadIndex, rghThreads, TRUE, INFINITE);
#else

    for (int i = 0; i < ThreadIndex; i++) {
        // join 等指定 CPU 工作线程结束。线程内已经回读校验、释放自己的分配并弹出上下文。
        // 必须等所有使用者都结束后再销毁共享上下文，先启动的线程未必先完成。
        pthread_join(rghThreads[i], NULL);
    }

#endif

    // 正常路径先在 FinalErrorCheck 中按设备销毁上下文，再由 free 释放主机端存放句柄的数组。
    bool ret_status = FinalErrorCheck(pContext, NumThreads, deviceCount);
    free(pContext);
    return ret_status;
}

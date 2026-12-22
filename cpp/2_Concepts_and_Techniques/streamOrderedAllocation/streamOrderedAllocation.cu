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
 * This sample demonstrates stream ordered memory allocation on a GPU using
 * cudaMallocAsync and cudaMemPool family of APIs.
 *
 * basicStreamOrderedAllocation(): demonstrates stream ordered allocation using
 * cudaMallocAsync/cudaFreeAsync APIs with default settings.
 *
 * streamOrderedAllocationPostSync(): demonstrates if there's a synchronization
 * in between allocations, then setting the release threshold on the pool will
 * make sure the synchronize will not free memory back to the OS.
 */

// System includes
#include <assert.h>
#include <climits>
#include <stdio.h>

// CUDA runtime
#include <cuda_runtime.h>

// helper functions and utilities to work with CUDA
#include <helper_cuda.h>
#include <helper_functions.h>

/*
 * 阅读时分开看两个问题。同目录的 streamOrderedAllocation.html 可以逐步回放 T400 上的实测数据。
 *
 * 1. 每块显存最后被谁使用？先读 basicStreamOrderedAllocation，跟踪 d_a、d_b 和 d_c。
 *    同一条流按提交顺序执行，分配、使用、释放都有各自的位置。CPU 提交完命令时，GPU 可能还没做完。
 * 2. 三个数组都释放了，显存为什么还在池里？再读 streamOrderedAllocationPostSync。
 *    旧分配的使用期已经结束。底层显存可以留给内存池，供下一轮重新分配。
 *
 * 两个函数都做相同的向量加法。只有第二个函数循环 20 次，并用一对事件记录整段时间。
 */
#define MAX_ITER 20

/* Add two vectors on the GPU */
__global__ void vectorAddGPU(const float *a, const float *b, float *c, int N)
{
    // 核函数形参 a、b、c 接收的是启动时传入的设备地址 d_a、d_b、d_c。
    // 下标从 0 开始。块 1 的 T7 负责 idx = 1 × 256 + 7 = 263，每个线程只写自己的一个结果。
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 当 N 不是每块线程数的整数倍时，最后一块中多出的线程跳过读写。本例 N 恰好是 256 的整数倍。
    // 一次实测中 a[263] 约为 0.637770951，b[263] 约为 0.759323597，写入 c[263] 的结果约为 1.39709449。
    if (idx < N) {
        c[idx] = a[idx] + b[idx];
    }
}

int basicStreamOrderedAllocation(const int dev, const int nelem, const float *a, const float *b, float *c)
{
    // 这里的 a、b、c 来自 main 的主机内存。下列三个局部变量用于接收设备地址，声明指针尚未申请显存。
    float *d_a, *d_b, *d_c; // Device buffers
    float  errorNorm, refNorm, ref, diff;
    size_t bytes = nelem * sizeof(float);

    cudaStream_t stream;
    printf("Starting basicStreamOrderedAllocation()\n");
    // 在选定设备上创建新流。NonBlocking 取消它与传统默认流之间的隐式同步，流内部仍按顺序执行。
    checkCudaErrors(cudaSetDevice(dev));
    checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    /*
     * cudaMallocAsync(&d_a, bytes, stream)
     *   &d_a   传入指针变量的地址，成功返回时 CPU 已拿到设备指针 d_a，可立即用它提交后续命令。
     *   bytes  每个数组需要 1048576 × 4 = 4194304 字节，即 4 MiB，三个数组共 12 MiB。
     *   stream 分配排入这条流，使用流所属设备的当前内存池。本例没有另选池，因此用的是默认池。
     *
     * 返回值是交给 checkCudaErrors 检查的 cudaError_t。GPU 真正访问 d_a 之前，分配必须完成。
     * 本例分配、拷贝和核函数都在同一条流里，流保证执行次序，不必让 CPU 在每两步之间等待。
     * 若改用另一条流计算，可以在拷入后记录事件，让计算流等待。核函数结束后再记录一个事件，
     * 让原流先等待这个事件，再释放输入并拷回结果。这样两个方向的数据依赖都有保障。
     */
    checkCudaErrors(cudaMallocAsync(&d_a, bytes, stream));
    checkCudaErrors(cudaMallocAsync(&d_b, bytes, stream));
    checkCudaErrors(cudaMallocAsync(&d_c, bytes, stream));
    // cudaMemcpyAsync 的前两个参数依次是目的地址、源地址。只拷入 A、B，C 的每一项都会由核函数写入。
    // main 用 malloc 申请普通可分页内存，驱动可能需要暂存数据，调用也可能让 CPU 等待。
    checkCudaErrors(cudaMemcpyAsync(d_a, a, bytes, cudaMemcpyHostToDevice, stream));
    checkCudaErrors(cudaMemcpyAsync(d_b, b, bytes, cudaMemcpyHostToDevice, stream));

    // 1048576 / 256 = 4096 个块。第三个启动参数 0 表示无需动态共享内存，第四个参数沿用同一条流。
    dim3 block(256);
    dim3 grid((unsigned int)ceil(nelem / (float)block.x));
    vectorAddGPU<<<grid, block, 0, stream>>>(d_a, d_b, d_c, nelem);

    /*
     * 下表按流完成各项操作后的状态统计三份设备分配。主机数组仍由 main 持有。
     *
     *   已完成的操作             仍在使用的设备数组       合计
     *   分配、拷入、向量加法     d_a   d_b   d_c          12 MiB
     *   释放 d_a                       d_b   d_c           8 MiB
     *   释放 d_b                             d_c           4 MiB
     *   将结果拷回主机                       d_c           4 MiB
     *   释放 d_c                             无            0 MiB
     *
     * CPU 提交下面两次释放时，GPU 可能还在读 A、B。流会先执行完核函数，再执行两次释放。
     * 每次 cudaFreeAsync 成功返回后，主机都要停止用对应的旧指针提交新的访问。
     */
    checkCudaErrors(cudaFreeAsync(d_a, stream));
    checkCudaErrors(cudaFreeAsync(d_b, stream));
    // d_c 的最后一个读者是这次设备到主机的拷贝。若提前释放 d_c，拷贝就会访问已释放的分配。
    checkCudaErrors(cudaMemcpyAsync(c, d_c, bytes, cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaFreeAsync(d_c, stream));
    // 调用线程在这里等本流前面的工作完成，随后 CPU 可以读取主机数组 c，不必再依赖 d_c。
    // 默认释放阈值为 0。本次 T400 实验在同步后读到池的在用量和持有量都为 0，后面再看高阈值的情况。
    checkCudaErrors(cudaStreamSynchronize(stream));

    /* Compare the results */
    // 在 CPU 上重新计算参考结果，累加误差平方和与参考值平方和，再分别开平方。
    // 这里比较的是整个向量的相对 L2 误差。下标 263 处的 c[263] 取自刚拷回的主机数组。
    printf("> Checking the results from vectorAddGPU() ...\n");
    errorNorm = 0.f;
    refNorm   = 0.f;

    for (int n = 0; n < nelem; n++) {
        ref  = a[n] + b[n];
        diff = c[n] - ref;
        errorNorm += diff * diff;
        refNorm += ref * ref;
    }

    errorNorm = (float)sqrt((double)errorNorm);
    refNorm   = (float)sqrt((double)refNorm);
    if (errorNorm / refNorm < 1.e-6f)
        printf("basicStreamOrderedAllocation PASSED\n");

    // 此函数创建的流到这里就用完了。设备默认池归 CUDA 管理，下一函数创建的新流仍可使用它。
    checkCudaErrors(cudaStreamDestroy(stream));

    return errorNorm / refNorm < 1.e-6f ? EXIT_SUCCESS : EXIT_FAILURE;
}

// streamOrderedAllocationPostSync(): demonstrates If the application wants the
// memory to persist in the pool beyond synchronization, then it sets the
// release threshold on the pool. This way, when the application reaches the
// "steady state", it is no longer allocating/freeing memory from the OS.
/*
 * 这一版故意让 CPU 每轮都等流执行完，再开始下一轮。关注两轮之间池里还保留了什么。
 * 例如图像去噪把结果写入临时数组，缩放读完它后就可以把释放排在同一流里。下一帧需要临时数组时，
 * 可以由内存池复用底层显存。若尺寸固定且缓冲区一直要用，也可以在初始化时分配，退出时再释放。
 */
int streamOrderedAllocationPostSync(const int dev, const int nelem, const float *a, const float *b, float *c)
{
    float *d_a, *d_b, *d_c; // Device buffers
    float  errorNorm, refNorm, ref, diff;
    size_t bytes = nelem * sizeof(float);

    cudaStream_t  stream;
    cudaMemPool_t memPool;
    cudaEvent_t   start, end;
    printf("Starting streamOrderedAllocationPostSync()\n");
    checkCudaErrors(cudaSetDevice(dev));
    checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    // start 和 end 是两个独立的计时事件，只需创建一次，放在循环两端记录时间戳。
    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&end));

    // 取回设备 dev 已有的默认池句柄，供下面设置属性。这里没有创建新池，也没有为某条流独占一个池。
    // 本例从未切换当前池。若其他代码已替换当前池，需用 cudaDeviceGetMemPool 确认实际使用的是哪个池。
    checkCudaErrors(cudaDeviceGetDefaultMemPool(&memPool, dev));
    // 释放阈值按字节计。此次 64 位 Linux 环境的 ULONG_MAX 为 18446744073709551615。
    // 在 Windows 上 unsigned long 是 32 位，最大值 4294967295 赋给 uint64_t 后数值不变。
    // 若要明确使用 64 位无符号整数的最大值，可以直接写 UINT64_MAX。
    uint64_t thresholdVal = ULONG_MAX;
    // set high release threshold on the default pool so that cudaFreeAsync will
    // not actually release memory to the system. By default, the release
    // threshold for a memory pool is set to zero. This implies that the CUDA
    // driver is allowed to release a memory chunk back to the system as long as
    // it does not contain any active suballocations.
    /*
     * 第一个参数选择池，第二个选择释放阈值，第三个传入存放该数值的主机变量地址。
     * 当池持有的底层显存超过阈值，分配器会在后续流、事件或设备同步时尝试向系统归还可释放的部分。
     * 默认阈值为 0，允许同步时尽量缩池。这里提高阈值，让后续分配有机会复用池里的空闲空间。
     * 调整阈值本身不会预先申请显存，也不限制池能增长到多大，更不会让已经释放的旧指针继续有效。
     */
    checkCudaErrors(cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReleaseThreshold, (void *)&thresholdVal));

    // Record the start event
    // 起点放在设置属性之后。下面 20 轮都使用同一条流，向量规模和第一个函数相同。
    checkCudaErrors(cudaEventRecord(start, stream));
    for (int i = 0; i < MAX_ITER; i++) {
        // 每轮都重新取得有效的设备指针。即使返回地址碰巧与上轮一样，也不能沿用上轮分配的内容。
        checkCudaErrors(cudaMallocAsync(&d_a, bytes, stream));
        checkCudaErrors(cudaMallocAsync(&d_b, bytes, stream));
        checkCudaErrors(cudaMallocAsync(&d_c, bytes, stream));
        checkCudaErrors(cudaMemcpyAsync(d_a, a, bytes, cudaMemcpyHostToDevice, stream));
        checkCudaErrors(cudaMemcpyAsync(d_b, b, bytes, cudaMemcpyHostToDevice, stream));

        dim3 block(256);
        dim3 grid((unsigned int)ceil(nelem / (float)block.x));
        vectorAddGPU<<<grid, block, 0, stream>>>(d_a, d_b, d_c, nelem);

        checkCudaErrors(cudaFreeAsync(d_a, stream));
        checkCudaErrors(cudaFreeAsync(d_b, stream));
        checkCudaErrors(cudaMemcpyAsync(c, d_c, bytes, cudaMemcpyDeviceToHost, stream));
        checkCudaErrors(cudaFreeAsync(d_c, stream));
        /*
         * 第 1 轮结束时三个分配均已归还，为什么第 2 轮申请时池持有量可以保持不变？
         * 临时副本用 cudaMemPoolGetAttribute 读取两个计数器，将字节数除以 1024 × 1024 得到 MiB。
         *   cudaMemPoolAttrUsedMemCurrent       池中当前被应用使用的容量
         *   cudaMemPoolAttrReservedMemCurrent   池持有的底层显存总量，包含在用部分
         *
         *   T400、CUDA 13.2 实测                     在用       池持有
         *   设置高阈值后，尚未申请                      0            0
         *   第 1 轮申请 A 后                           4           32
         *   第 1 轮申请 A、B、C 后                    12           32
         *   第 1 轮释放 A、B 后                        4           32
         *   第 1 轮拷回 C、释放 C 并同步后              0           32
         *   第 2 轮再次申请三个数组后                  12           32
         *   第 2、20 轮各自同步后                       0           32
         *
         * 为了观察轮内状态，临时副本在对应位置额外同步。原循环每轮只在下方显式同步一次。
         * 32 MiB 是本次观测到的池容量，换设备或驱动可能不同。反复 20 轮也没有同时占用 20 × 12 MiB。
         */
        checkCudaErrors(cudaStreamSynchronize(stream));
    }
    // 循环最后一次流同步完成时，end 还没有记录。提交 end 后让 CPU 等它完成，再读取时间差。
    checkCudaErrors(cudaEventRecord(end, stream));
    // Wait for the end event to complete
    checkCudaErrors(cudaEventSynchronize(end));

    float msecTotal = 0.0f;
    // 事件之间的时间包括分配、两次拷入、加法、拷回、释放，以及轮间等待和重新提交期间的空隙。
    // 一次原例实测 20 轮共约 30.23 ms，平均每轮约 1.51 ms。第一个函数没有做同样的计时，无法算出加速比。
    checkCudaErrors(cudaEventElapsedTime(&msecTotal, start, end));
    printf("Total elapsed time = %f ms over %d iterations\n", msecTotal, MAX_ITER);

    /* Compare the results */
    // 每轮都写到同一个主机数组 c。循环外这次 CPU 校验检查的是第 20 轮留下的结果。
    printf("> Checking the results from vectorAddGPU() ...\n");
    errorNorm = 0.f;
    refNorm   = 0.f;

    for (int n = 0; n < nelem; n++) {
        ref  = a[n] + b[n];
        diff = c[n] - ref;
        errorNorm += diff * diff;
        refNorm += ref * ref;
    }

    errorNorm = (float)sqrt((double)errorNorm);
    refNorm   = (float)sqrt((double)refNorm);
    if (errorNorm / refNorm < 1.e-6f)
        printf("streamOrderedAllocationPostSync PASSED\n");

    // 销毁流不会销毁设备默认池，也不会自动恢复池的释放阈值。原例随后退出，若集成到长期运行的程序，
    // 应考虑同一池的其他使用者。需要主动缩池时，可在相关工作完成后调用 cudaMemPoolTrimTo(memPool, 0)。
    // 这次临时实验销毁流后池仍持有 32 MiB，额外调用 TrimTo 后降至 0。原例没有执行这一步。
    // 计时事件也有独立的生命周期。原例只销毁了流，配对清理还应分别对 start、end 调用 cudaEventDestroy。
    checkCudaErrors(cudaStreamDestroy(stream));

    return errorNorm / refNorm < 1.e-6f ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char **argv)
{
    int    nelem;
    int    dev = 0; // use default device 0
    size_t bytes;
    float *a, *b, *c; // Host

    if (checkCmdLineFlag(argc, (const char **)argv, "help")) {
        printf("Usage:  streamOrderedAllocation [OPTION]\n\n");
        printf("Options:\n");
        printf("  --device=[device #]  Specify the device to be used\n");
        return EXIT_SUCCESS;
    }

    dev = findCudaDevice(argc, (const char **)argv);

    // 先查询选中设备是否支持内存池。API 返回值交给 checkCudaErrors 检查，
    // 能力值通过第一个参数写入 isMemPoolSupported。查询成功但能力值为 0 时跳过整个样例。
    int isMemPoolSupported = 0;
    checkCudaErrors(cudaDeviceGetAttribute(&isMemPoolSupported, cudaDevAttrMemoryPoolsSupported, dev));
    if (!isMemPoolSupported) {
        printf("Waiving execution as device does not support Memory Pools\n");
        exit(EXIT_WAIVED);
    }

    // Allocate CPU memory.
    // nelem 是元素个数，bytes 是单个数组的字节数。核函数接收元素个数，分配和拷贝接口接收字节数。
    // a、b、c 各占 4 MiB 主机内存。两个测试各自申请同样大小的三块设备内存，分先后使用。
    nelem = 1048576;
    bytes = nelem * sizeof(float);

    a = (float *)malloc(bytes);
    b = (float *)malloc(bytes);
    c = (float *)malloc(bytes);
    /* Initialize the vectors. */
    // 两个输入在 CPU 上生成，供两次 GPU 测试和 CPU 校验重复使用。输出 c 由每次拷回操作填满。
    for (int n = 0; n < nelem; n++) {
        a[n] = rand() / (float)RAND_MAX;
        b[n] = rand() / (float)RAND_MAX;
    }

    // 从这两行分别进入两种写法。第一种只做一轮，第二种先调整默认池属性，再循环 20 轮。
    // 两个函数都等各自的设备工作结束、读完主机结果后才返回，因而可以安全地复用同一个 c。
    int ret1 = basicStreamOrderedAllocation(dev, nelem, a, b, c);
    int ret2 = streamOrderedAllocationPostSync(dev, nelem, a, b, c);

    /* Memory clean up */
    // main 负责释放自己用 malloc 分配的三个主机数组。各轮设备分配已在对应流里用 cudaFreeAsync 释放。
    free(a);
    free(b);
    free(c);

    return ((ret1 == EXIT_SUCCESS && ret2 == EXIT_SUCCESS) ? EXIT_SUCCESS : EXIT_FAILURE);
}

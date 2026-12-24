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

// std::system includes
#include <cstdio>

// CUDA-C includes
#include <cuda_runtime.h>
#include <helper_cuda.h>

// 先从 main 看优先级的两个端点，再对照四次提交与四个计时事件，最后跟踪 memcpy_kernel 的一个线程。
// 要观察的是两条流同时有计算任务等待调度时，改变优先级对完成时间的影响。
// 同目录 StreamPriorities.html 可切换 3 组实测结果，也能查看前后两段的数组下标。
// TOTAL_SIZE、EACH_SIZE 的单位都是字节。每条流处理 256 MiB，分两次启动，每次处理 128 MiB。
#define TOTAL_SIZE 256 * 1024 * 1024
#define EACH_SIZE  128 * 1024 * 1024

// # threadblocks
// 一次启动 1024 个块，每块 512 个线程，共 524288 个逻辑线程。GPU 会随资源释放分批调度这些块。
#define TBLOCKS 1024
#define THREADS 512

// 下面两个宏检查失败时都会输出位置并退出。ERR_EQ 用于 malloc 返回 NULL 的情况，
// ERR_NE 用于 memcmp 返回非零的情况。CUDA 接口的返回码则由 helper_cuda.h 中的 checkCudaErrors 检查。
// throw error on equality
#define ERR_EQ(X, Y)                                                                 \
    do {                                                                             \
        if ((X) == (Y)) {                                                            \
            fprintf(stderr, "Error in %s at %s:%d\n", __func__, __FILE__, __LINE__); \
            exit(-1);                                                                \
        }                                                                            \
    } while (0)

// throw error on difference
#define ERR_NE(X, Y)                                                                 \
    do {                                                                             \
        if ((X) != (Y)) {                                                            \
            fprintf(stderr, "Error in %s at %s:%d\n", __func__, __FILE__, __LINE__); \
            exit(-1);                                                                \
        }                                                                            \
    } while (0)

// 这里故意让 SM 上的线程从一份显存读、往另一份显存写。虽然名字里有 memcpy，提交的是计算核函数。
// 这样可以观察流优先级对待调度计算的影响。主机和设备之间的 cudaMemcpy 在计时区间外。
// copy from source -> destination arrays
__global__ void memcpy_kernel(int *dst, int *src, size_t n)
{
    // num 是整个网格的线程数，也是每次前进的元素数。id 从本次传入的 src、dst 起点算起。
    // 下标从 0 开始，Block 1 的线程 3 得到 id = 1 × 512 + 3 = 515。
    int num = gridDim.x * blockDim.x;
    int id  = blockDim.x * blockIdx.x + threadIdx.x;

    // n = 128 MiB = 134217728 字节，除以 4 得到 33554432 个 int。每线程处理 33554432 / 524288 = 64 项。
    // 线程 515 依次处理局部下标 515、524803、1049091、…、33030659。同一 warp 的相邻线程访问相邻元素。
    // 处理后半段时主机已把两个指针都前移 33554432 个 int，局部下标仍然从 515 开始。
    // 对应整条数组的第一次读写是 dst[33554947] = src[33554947]，最后一次是下标 66585091。
    for (int i = id; i < n / sizeof(int); i += num) {
        dst[i] = src[i];
    }
}

// initialise memory
// 每个源数组填入整条数组的下标。第二段的第一个值是 33554432，核函数内的局部下标却从 0 开始。
void mem_init(int *buf, size_t n)
{
    for (int i = 0; i < n / sizeof(int); i++) {
        buf[i] = i;
    }
}

int main(int argc, char **argv)
{
    cudaDeviceProp device_prop;
    int            dev_id;

    printf("Starting [%s]...\n", argv[0]);

    // set device
    dev_id = findCudaDevice(argc, (const char **)argv);
    checkCudaErrors(cudaGetDeviceProperties(&device_prop, dev_id));

    // 把主、次版本合到一个数中进行比较。T400 的 7.5 对应 0x75，通过本例的 0x35 检查。
    // 这是源码设置的门槛，能否区分不同优先级还要看下面查询到的实际范围。
    if ((device_prop.major << 4) + device_prop.minor < 0x35) {
        fprintf(stderr,
                "%s requires Compute Capability of SM 3.5 or higher to "
                "run.\nexiting...\n",
                argv[0]);
        exit(EXIT_WAIVED);
    }

    // get the range of priorities available
    // [ greatest_priority, lowest_priority ]
    int priority_low;
    int priority_hi;
    // 第一个输出参数接收最低优先级，第二个接收最高优先级。数值越小，调度优先级越高。
    // 本机 T400 实测 priority_low = 0、priority_hi = -5。0 也是默认优先级。
    // 其他设备请先查询。两个端点相同就没有高低差异，指定范围外的值会被限制到相应端点。
    checkCudaErrors(cudaDeviceGetStreamPriorityRange(&priority_low, &priority_hi));

    printf("CUDA stream priority range: LOW: %d to HIGH: %d\n", priority_low, priority_hi);

    // create streams with highest and lowest available priorities
    cudaStream_t st_low;
    cudaStream_t st_hi;
    // 第 1 个参数用于写回流句柄，第 2 个参数控制与传统默认流之间的隐式同步，第 3 个参数设置优先级。
    // 两条流都用了 NonBlocking。它不改变各自流内的先后顺序，也不保证两条流一定能同时运行。
    // 当已有的块占满资源时，后来提交的高优先级工作仍要等。资源腾出后，就绪的高优先级工作有机会先调度。
    // 优先级不会强制抢占已经执行的工作，也不能用来建立跨流的数据依赖或保证截止时间。
    checkCudaErrors(cudaStreamCreateWithPriority(&st_low, cudaStreamNonBlocking, priority_low));
    checkCudaErrors(cudaStreamCreateWithPriority(&st_hi, cudaStreamNonBlocking, priority_hi));

    size_t size;
    size = TOTAL_SIZE;

    // initialise host data
    // 两条流各有独立的输入和输出，不读写对方的数据。四份主机数组每份 256 MiB，合计 1 GiB。
    // 这里使用普通 malloc，后面的源数据拷入和结果拷回都通过同步形式的 cudaMemcpy 提交。
    int *h_src_low;
    int *h_src_hi;
    ERR_EQ(h_src_low = (int *)malloc(size), NULL);
    ERR_EQ(h_src_hi = (int *)malloc(size), NULL);
    mem_init(h_src_low, size);
    mem_init(h_src_hi, size);

    // initialise device data
    // 注意 h_dst_low 和 h_dst_hi 仍是主机上的目标数组，结束时接收从显存拷回的两份结果。
    int *h_dst_low;
    int *h_dst_hi;
    ERR_EQ(h_dst_low = (int *)malloc(size), NULL);
    ERR_EQ(h_dst_hi = (int *)malloc(size), NULL);
    memset(h_dst_low, 0, size);
    memset(h_dst_hi, 0, size);

    // copy source data -> device
    // 在选定的 GPU 上各自申请源数组，主机初始化的内容只需拷入一次。
    // 这两次 HostToDevice 调用都在记录开始事件之前，测试不靠提高流优先级来加速主机到设备的传输。
    int *d_src_low;
    int *d_src_hi;
    checkCudaErrors(cudaMalloc(&d_src_low, size));
    checkCudaErrors(cudaMalloc(&d_src_hi, size));
    checkCudaErrors(cudaMemcpy(d_src_low, h_src_low, size, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_src_hi, h_src_hi, size, cudaMemcpyHostToDevice));

    // allocate memory for memcopy destination
    // 再申请两份目标显存，连同 d_src_low 和 d_src_hi 共 1 GiB。每个目标位置都将被核函数写入。
    int *d_dst_low;
    int *d_dst_hi;
    checkCudaErrors(cudaMalloc(&d_dst_low, size));
    checkCudaErrors(cudaMalloc(&d_dst_hi, size));

    // create some events
    // 每条流使用一对支持计时的事件。分别记录开始和结束，得到两段可能重叠的时间区间。
    // 同一条流的两个事件之间有两次核函数启动。没有给每个核函数分别计时。
    cudaEvent_t ev_start_low;
    cudaEvent_t ev_start_hi;
    cudaEvent_t ev_end_low;
    cudaEvent_t ev_end_hi;
    checkCudaErrors(cudaEventCreate(&ev_start_low));
    checkCudaErrors(cudaEventCreate(&ev_start_hi));
    checkCudaErrors(cudaEventCreate(&ev_end_low));
    checkCudaErrors(cudaEventCreate(&ev_end_hi));

    /* */

    // call pair of kernels repeatedly (with different priority streams)
    // cudaEventRecord 向指定流提交一个标记。CPU 依次提交两个开始标记，它们在设备上各自记录时间。
    // 两个流没有共用同一个起点，也没有借此相互等待。
    checkCudaErrors(cudaEventRecord(ev_start_low, st_low));
    checkCudaErrors(cudaEventRecord(ev_start_hi, st_hi));

    // CPU 按 A₀、B₀、A₁、B₁ 提交。A 代表 st_low，B 代表 st_hi，下标 0、1 表示前后两段。
    // 流内 A₀ 在 A₁ 之前，B₀ 在 B₁ 之前。两流之间没有依赖，所以 B₀ 无需等 A₀ 完成。
    for (int i = 0; i < TOTAL_SIZE; i += EACH_SIZE) {
        // i 表示字节偏移，两轮分别是 0 和 134217728。int * 加 1 会前移 4 字节，
        // 所以要先除以 sizeof(int)，得到 j = 0 和 33554432。传给核函数的最后一个参数仍按字节计。
        int j = i / sizeof(int);
        memcpy_kernel<<<TBLOCKS, THREADS, 0, st_low>>>(d_dst_low + j, d_src_low + j, EACH_SIZE);
        memcpy_kernel<<<TBLOCKS, THREADS, 0, st_hi>>>(d_dst_hi + j, d_src_hi + j, EACH_SIZE);
    }

    // 每条流的结束事件都排在本流两段复制之后。标记完成时，该流的两个核函数都已经结束。
    checkCudaErrors(cudaEventRecord(ev_end_low, st_low));
    checkCudaErrors(cudaEventRecord(ev_end_hi, st_hi));

    // 这两个调用等待的是设备上的结束事件，阻塞的是当前 CPU 线程。此时四次核函数启动均已提交。
    // CPU 先等 ev_end_low 不会让 st_hi 排在 st_low 后面。若高优先级流已完成，第二次等待可直接返回。
    // 如果 B 改为读取 A 的输出，就应在 A 写完的位置记录事件，在 B 读之前用 cudaStreamWaitEvent 等它。
    // 优先级只在任务满足依赖、具备运行条件后影响调度。
    checkCudaErrors(cudaEventSynchronize(ev_end_low));
    checkCudaErrors(cudaEventSynchronize(ev_end_hi));

    /* */

    // 两个结束事件都已完成，可以把每条流的整段结果拷回主机。这两次传输不会计入前面的事件区间。
    size = TOTAL_SIZE;
    checkCudaErrors(cudaMemcpy(h_dst_low, d_dst_low, size, cudaMemcpyDeviceToHost));
    checkCudaErrors(cudaMemcpy(h_dst_hi, d_dst_hi, size, cudaMemcpyDeviceToHost));

    // check results of kernels
    // memcmp 按字节比较整份 256 MiB 数据，相同返回 0。程序检查两份数据是否复制正确，
    // 没有把高优先级流必须更快作为通过条件。
    ERR_NE(memcmp(h_dst_low, h_src_low, size), 0);
    ERR_NE(memcmp(h_dst_hi, h_src_hi, size), 0);

    // check timings
    float ms_low;
    float ms_hi;
    // cudaEventElapsedTime 以毫秒为单位，分别计算本流结束事件与开始事件的时间差。
    // 区间中可能有资源等待和另一条流的工作。两个结果相加不能代表总耗时，横条重叠也不能证明同一 SM 上并发执行。
    // 在 T400、CUDA 13.2 上运行本例 5 次，低、高优先级流的耗时中位数分别是 16.278 和 8.311 ms。
    checkCudaErrors(cudaEventElapsedTime(&ms_low, ev_start_low, ev_end_low));
    checkCudaErrors(cudaEventElapsedTime(&ms_hi, ev_start_hi, ev_end_hi));

    // 同目录演示另用临时副本记录公共参考事件，固定提交顺序，每组运行 5 次。以下是两条流的耗时中位数。
    // A = 0、B = -5 时，分别为 16.787、8.551 ms，5 次都是 B 先结束。
    // A = -5、B = 0 时，分别为 8.286、16.363 ms，5 次都是 A 先结束。
    // 两者都为 0 时，分别为 12.025、15.992 ms。单机观测不能推出固定加速比或同级流的先后保证。
    // 例如相机预览和后台批处理共享 GPU 时，可提高预览短核函数的优先级，再实测帧延迟是否改善。
    printf("elapsed time of kernels launched to LOW priority stream: %.3lf ms\n", ms_low);
    printf("elapsed time of kernels launched to HI  priority stream: %.3lf ms\n", ms_hi);

    // 本例到此退出进程。若移入长期运行的程序，两条流完成且校验结束后还需回收资源。
    // 四个事件用 cudaEventDestroy，两条流用 cudaStreamDestroy，四份设备数组用 cudaFree，主机数组用 free。
    exit(EXIT_SUCCESS);
}

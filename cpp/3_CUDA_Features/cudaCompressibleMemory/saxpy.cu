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

//
// This sample uses the compressible memory allocation if device supports it
// and performs saxpy on it.
// Compressible memory may give better performance if the data is amenable to
// compression.

// 这份代码比较两组分配的有效带宽。建议从 main 看设备检查和分配参数，再跳到 compMalloc.cpp，
// 返回后依次读 launchSaxpy、saxpy 和末尾的回收。可用同目录 cudaCompressibleMemory.html 逐步复习。
// 内容适合压缩时，硬件有机会减少 DRAM 传输量、L2 读带宽需求及缓存容量占用。逻辑数组大小保持不变。
// 两轮计算复用同一个核函数。是否请求压缩在分配时指定，核函数不需要显式解压或重新编码数据。
#include <cuda.h>
#include <stdio.h>
#define CUDA_DRIVER_API
#include "compMalloc.h"
#include "helper_cuda.h"

// 【4】SAXPY 是单精度的标量乘向量再加向量。这里把结果单独写入 z，保留输入 x、y。
// 一个 float4 对应 4 个 float，.x、.y、.z、.w 各算一次 a × x + y，四个分量之间不用做归约。
// 以下具体启动配置来自 T400 上独立运行的普通显存路径。该设备上的原例在 main 提前跳过。
__global__ void saxpy(const float a, const float4 *x, const float4 *y, float4 *z, const size_t n)
{
    // 网格跨步循环的 i 以 float4 为单位。实测网格 6 块、每块 1024 个线程，一轮跨过 6144 项。
    // 以块 0、线程 6 为例，依次处理 i = 6、6150、12294、18438……相邻线程在同一轮处理连续项。
    // n = 10485760 = 1706 × 6144 + 4096。前 4096 个全局线程各处理 1707 项，其余各处理 1706 项。
    // 线程 6 的最后一项是 10481670，再加 6144 就越过 n。每个 i 恰好由一个线程写，无需块内同步。
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        // 首轮 x[6] 相对 x 起点的字节偏移为 6 × 16 = 96。y[6] 相对 y 的起点也偏移 96 字节。
        // 每项读取 x、y 各 16 字节，写 z 16 字节。这里算的是程序请求的逻辑字节数。
        const float4 x4 = x[i];
        const float4 y4 = y[i];
        // a = 1，x4、y4 的四个分量也都为 1。线程 6 把 (2,2,2,2) 写到 z[6]，仍然从 z 的偏移 96 开始。
        // float4 让源码一次描述四个分量，不能据此推断硬件只用一条指令就完成四次乘加。
        z[i]            = make_float4(a * x4.x + y4.x, a * x4.y + y4.y, a * x4.z + y4.z, a * x4.w + y4.w);
    }
}

// 【3.2】允许使用 GPU 初始化的分支把输入 x、y 的每一项填入相同的四分量值。
// 大量重复值便于展示适合压缩的一类数据。换成真实业务输入，压缩收益要重新测量。z 会被后面的核函数完整覆盖。
__global__ void init(float4 *x, float4 *y, const float val, const size_t n)
{
    const float4 val4 = make_float4(val, val, val, val);
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        x[i] = y[i] = val4;
    }
}

// 【3】两轮都进入这个主机函数。先初始化 x、y，再为 saxpy 选择启动配置，最后只给一次 saxpy 计时。
// 数据指针已在 main 分配好。这里的 compressibleZbuf 决定如何初始化输入，不会改变任何现有内存的属性。
void launchSaxpy(const float  a,
                 float4      *x,
                 float4      *y,
                 float4      *z,
                 const size_t n,
                 const float  init_val,
                 const bool   compressibleZbuf)
{
    cudaEvent_t start, stop;
    float       ms;
    int         blockSize;
    int         minGridSize;
    dim3        threads, blocks;

    // 【3.1】按本例对 SM 8.0 和 8.6 的处理，先在 CPU 填好 x、y，再分别拷入 GPU。
    // 第一轮在这个分支里把输入分配为可压缩内存，输出 z 用普通内存，供 saxpy 直接写入。
    // 第二轮的三个数组都是普通分配，但这个布尔值沿用第一轮，仍走相同的输入初始化路径。
    if (!compressibleZbuf) {
        // We are on config where compressible buffer can only be initialized through cudaMemcpy
        // hence, x & y buffers are allocated as compressible and initialized via cudaMemcpy
        // whereas z buffer is allocated as non-compressible.
        // 两个临时主机数组各 160 MiB，共 320 MiB。两次同步拷贝后可以释放源缓冲区。
        // 循环中的 i 仍按 float4 计数，需要分别初始化四个分量。
        float4 *h_x = (float4 *)malloc(sizeof(float4) * n);
        float4 *h_y = (float4 *)malloc(sizeof(float4) * n);
        for (int i = 0; i < n; i++) {
            h_x[i].x = h_x[i].y = h_x[i].z = h_x[i].w = init_val;
            h_y[i].x = h_y[i].y = h_y[i].z = h_y[i].w = init_val;
        }
        checkCudaErrors(cudaMemcpy(x, h_x, sizeof(float4) * n, cudaMemcpyHostToDevice));
        checkCudaErrors(cudaMemcpy(y, h_y, sizeof(float4) * n, cudaMemcpyHostToDevice));
        free(h_x);
        free(h_y);
    }
    else {
        // 另一条路径直接在设备上初始化。按 init 自身的资源占用估算线程块大小和达到目标占用率的最小网格。
        // init 与后面的计时事件、saxpy 都在同一默认流。先写完 x、y，后面的 saxpy 才能读，CPU 无需在此等待。
        checkCudaErrors(cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, (void *)init));
        threads = dim3(blockSize, 1, 1);
        blocks  = dim3(minGridSize, 1, 1);
        init<<<blocks, threads>>>(x, y, init_val, n);
    }

    // 【3.3】saxpy 和 init 是不同的核函数，要分别查询启动建议。即便线程总数远少于元素个数，
    // 上面的跨步循环也会继续遍历。T400 普通分配的 6 × 1024 仅对应这次查询，其他 GPU 的配置可以不同。
    checkCudaErrors(cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, (void *)saxpy));
    threads = dim3(blockSize, 1, 1);
    blocks  = dim3(minGridSize, 1, 1);

    // 【3.4】两个默认事件支持计时。流中的先后顺序为输入初始化、start、saxpy、stop。
    // 对齐、分配内存和初始化均在计时区间之外。saxpy 启动后，CPU 可以继续向同一流提交 stop。
    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));
    checkCudaErrors(cudaEventRecord(start));
    saxpy<<<blocks, threads>>>(a, x, y, z, n);
    checkCudaErrors(cudaEventRecord(stop));
    // 主机在这里等 stop 完成，同一流中先前的 saxpy 已写完 z，此后才能读取有效时间并安全回收数组。
    // cudaEventElapsedTime 返回的时间单位是毫秒。原例没有销毁这两个事件，长期复用应配对销毁或复用事件。
    checkCudaErrors(cudaEventSynchronize(stop));
    checkCudaErrors(cudaEventElapsedTime(&ms, start, stop));

    // 【3.5】size 是一份数组的字节数。一次计算读 x、读 y、写 z，所以有效访问量是 3 × size。
    // n × sizeof(float4) = 10485760 × 16 = 167772160 字节。三份共 503316480 字节，即 480 MiB。
    // 用毫秒做分母，B/ms 换算成十进制 TB/s 要乘 1000 再除 10^12，合起来就是再除 10^9。
    // T400 普通显存路径一次记录为 6.771 ms，故 503316480 / 6.771 / 10^9 ≈ 0.0743 TB/s。
    // 这是有效带宽。缓存命中和压缩等会改变总线上实际传输的字节数，不能由该值直接推出压缩比。
    const size_t size = n * sizeof(float4);
    printf("Running saxpy with %d blocks x %d threads = %.3f ms %.3f TB/s\n",
           blocks.x,
           threads.x,
           ms,
           (size * 3) / ms / 1e9);
}

// 【1】主机入口。先看设备能力，再看两轮对照。若没有通过任一能力检查，本程序连普通分配那轮也不会运行。
int main(int argc, char **argv)
{
    // 这里 n 表示 float4 的个数，等价于 41943040 个单精度分量。用 sizeof(float4) 换算字节数。
    const size_t n = 10485760;

    if (checkCmdLineFlag(argc, (const char **)argv, "help") || checkCmdLineFlag(argc, (const char **)argv, "?")) {
        printf("Usage -device=n (n >= 0 for deviceID)\n");
        exit(EXIT_SUCCESS);
    }

    // 由样例助手选择当前设备。接下来用 Driver API 查询当前上下文所在设备，后续各次分配也按该设备设置位置。
    findCudaDevice(argc, (const char **)argv);
    CUdevice currentDevice;
    checkCudaErrors(cuCtxGetDevice(&currentDevice));

    // Check that the selected device supports virtual memory management
    // 第一项能力是虚拟内存管理。两轮都用 cuMemAddressReserve、cuMemCreate、cuMemMap 和 cuMemSetAccess，
    // 即使关闭压缩也需要设备支持这些接口。
    int vmm_supported = -1;
    checkCudaErrors(
        cuDeviceGetAttribute(&vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED, currentDevice));
    if (vmm_supported == 0) {
        printf("Device %d doesn't support Virtual Memory Management, waiving the execution.\n", currentDevice);
        exit(EXIT_WAIVED);
    }

    // 第二项能力才是通用计算数据压缩。这里问设备是否支持，稍后还要检查每次物理分配实际得到的属性。
    // T400 实测 VMM = 1，通用压缩 = 0，原例在此打印跳过信息并返回 EXIT_WAIVED（2）。
    // 本文件的普通内存实测来自独立临时入口，复用了本例的函数。未在这块卡上运行压缩路径或测出加速比。
    int isCompressionAvailable;
    checkCudaErrors(cuDeviceGetAttribute(
        &isCompressionAvailable, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, currentDevice));
    if (isCompressionAvailable == 0) {
        printf("Device %d doesn't support Generic memory compression, waiving the execution.\n", currentDevice);
        exit(EXIT_WAIVED);
    }

    printf("Generic memory compression support is available\n");

    // 只有通过能力检查后才按计算能力区分初始化方式。不能仅凭架构号推断上述两个属性一定为真。
    int major, minor;
    checkCudaErrors(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, currentDevice));
    checkCudaErrors(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, currentDevice));
    float4      *x, *y, *z;
    const size_t size = n * sizeof(float4);

    // Allocating compressible memory
    // 【2】第一轮，x、y 都申请压缩属性。跟进 compMalloc.cpp 的 allocateCompressible。
    // 传 &x 是为了让分配函数写回设备指针，传入核函数时直接用 x。size 只是一份数组的长度。
    checkCudaErrors(allocateCompressible((void **)&x, size, true));
    checkCudaErrors(allocateCompressible((void **)&y, size, true));
    bool compressibleZbuf = 0;
    // 留意 z 和 x、y 扮演的角色不同。x、y 只需在计算前写入一次，z 必须由 GPU 核函数直接输出。
    // 按本例对 SM 8.0、8.6 的分支，前两者用 cudaMemcpy 初始化，z 走普通分配。其他通过检查的设备走 else。
    if ((major == 8 && minor == 0) || (major == 8 && minor == 6)) {
        // On SM 8.0 and 8.6 GPUs compressible buffer can only be initialized
        // through cudaMemcpy.
        printf("allocating non-compressible Z buffer\n");
        checkCudaErrors(allocateCompressible((void **)&z, size, false));
        compressibleZbuf = 0;
    }
    else {
        // 这里给三个数组都请求压缩，输入可用 init 核函数填充。每份分配都单独回查压缩属性。
        checkCudaErrors(allocateCompressible((void **)&z, size, true));
        compressibleZbuf = 1;
    }

    // 这行打印的 167772160 是单个数组的逻辑字节数。第一轮的 z 可能是普通分配，不能把这行理解为
    // 已经测出了三个数组的实际压缩后大小。
    printf("Running saxpy on %zu bytes of Compressible memory\n", size);

    const float a        = 1.0f;
    const float init_val = 1.0f;
    // 转到【3】。对应数学式 z = a × x + y。这里把 a 和每个输入分量都设为 1，便于逐项核对。
    launchSaxpy(a, x, y, z, n, init_val, compressibleZbuf);

    // 【5】第一轮只做计时，原例没有拷回 z 校验。launchSaxpy 已等过 stop，这里可以解除映射。
    checkCudaErrors(freeCompressible(x, size, true));
    checkCudaErrors(freeCompressible(y, size, true));
    // 一个容易漏看的细节。第一轮的 z 在 SM 8.0、8.6 分支用 false 分配，这里统一传 true。
    // freeCompressible 用这个参数重新查询粒度。若两种条件得到相同的对齐长度，结果可以一致，
    // 若长度不同则存在风险。复用代码时应保留原分配属性或实际映射长度。此处保留原例供对照。
    checkCudaErrors(freeCompressible(z, size, true));

    printf("Running saxpy on %zu bytes of Non-Compressible memory\n", size);
    // Allocating non-compressible memory
    // 【6】第二轮重新申请，三次都传 false，仍然使用同一套 VMM 封装。同样的计算量和逻辑访问字节数便于比较。
    checkCudaErrors(allocateCompressible((void **)&x, size, false));
    checkCudaErrors(allocateCompressible((void **)&y, size, false));
    checkCudaErrors(allocateCompressible((void **)&z, size, false));

    // 继续用第一轮选中的初始化方法。即使这里传入的 compressibleZbuf 为 true，当前 z 也仍是普通分配。
    // 在 T400 临时入口中，三个数组都以 false 分配，给本函数最后一项传 true 走 GPU 初始化，
    // 读回全部 10485760 个 float4 均为 (2,2,2,2)。这个对照也能说明分配属性和初始化方式是两件事。
    launchSaxpy(a, x, y, z, n, init_val, compressibleZbuf);

    checkCudaErrors(freeCompressible(x, size, false));
    checkCudaErrors(freeCompressible(y, size, false));
    checkCudaErrors(freeCompressible(z, size, false));

    // 两轮各只计一次。要评估具体业务收益，还应分别预热、多次测量、验证输出，并用相同尺寸的真实输入对照。
    // 若要判断 DRAM 流量是否下降，需要另看硬件计数器。
    printf("\nNOTE: The CUDA Samples are not meant for performance measurements. "
           "Results may vary when GPU Boost is enabled.\n");
    return EXIT_SUCCESS;
}

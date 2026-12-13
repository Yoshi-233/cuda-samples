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

// CUDA runtime
#include <cuda_runtime.h>

// helper functions and utilities to work with CUDA
/* 这两个头文件来自样例工程的 Common 目录，提供错误检查、设备查询和命令行解析工具。 */
#include <helper_cuda.h>
#include <helper_functions.h>

/* #ifndef 避免重复定义。三目运算符在 a > b 时取 a，否则取 b。本例没有用到 MAX。 */
#ifndef MAX
#define MAX(a, b) (a > b ? a : b)
#endif

/* Add two vectors on the GPU */
/*
 * __global__ 标记在 GPU 上执行的核函数。这里由 CPU 启动，每个线程负责一个元素。
 * 形参 a、b、c 接收 main 传来的 d_a、d_b、d_c，分别指向两组输入和一组输出。
 * 零拷贝的关键在于这些指针指向映射后的主机内存，核函数仍然用普通的数组下标读写。
 */
__global__ void vectorAddGPU(float *a, float *b, float *c, int N)
{
    /*
     * blockIdx.x 从 0 开始，乘以每块的线程数 blockDim.x，得到本块的起始下标。
     * 再加上块内编号 threadIdx.x。例如第 2 个块的第 4 个线程处理 1 × 256 + 3 = 259。
     */
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    /* 最后一块可能只有部分线程有数据可算。只有下标落在 [0, N) 内的线程才能访问数组。 */
    if (idx < N) {
        /*
         * 每个线程各读一次 a[idx]、b[idx]，再写一次 c[idx]，线程之间没有数据依赖。
         * 同一 warp 的 32 个线程访问连续的 float，GPU 可以把相邻的读写合并，减少访存次数。
         * 这种顺序访问、数据只用一次的向量加法，正好适合演示零拷贝。
         */
        c[idx] = a[idx] + b[idx];
    }
}

// Allocate generic memory with malloc() and pin it laster instead of using
// cudaHostAlloc()
/*
 * 两条路径都让 GPU 直接访问主机内存，区别在于谁分配这块内存。
 * false（默认）  由 cudaHostAlloc 一次完成分配、锁页和映射。
 * true           先用 malloc 分配，再用 cudaHostRegister 注册并映射已有的缓冲区。
 */
bool bPinGenericMemory = false;

// Macro to aligned up to the memory size in question
/* 这个样例把 malloc 得到的起始地址向上对齐到 4 KiB 边界。 */
#define MEMORY_ALIGNMENT  4096

/*
 * ALIGN_UP 在 size 为 2 的幂时适用。这里把指针转成 size_t，按字节计算地址。
 * 4096 = 2^12，所以对齐后的地址最低 12 位全为 0。
 *
 * 假设原地址 x = 0x1234，size = 4096 = 0x1000。
 *   先加 size - 1       0x1234 + 0x0FFF = 0x2233
 *   再用 & 清低 12 位   0x2233 & ~0x0FFF = 0x2000
 * 已对齐的 0x2000 先变成 0x2FFF，再清低位仍为 0x2000，不会多跳一页。
 */
#define ALIGN_UP(x, size) (((size_t)x + (size - 1)) & (~(size - 1)))

/*
 * argc 统计命令行字符串的个数，程序名也算一个。argv 指向字符串指针数组的首元素。
 * 例如 ./simpleZeroCopy --device=0，argc 为 2，argv[0] 是程序名，argv[1] 是 "--device=0"。
 */
int main(int argc, char **argv)
{
    /* n 是循环下标，nelem 是每个向量的元素个数，deviceCount 是可见的 CUDA 设备数。 */
    int            n, nelem, deviceCount;
    int            idev   = 0; // use default device 0
    char          *device = NULL;

    /* flags 存放分配选项。size_t 是 sizeof 返回的无符号整数类型，bytes 记录字节数。 */
    unsigned int   flags;
    size_t         bytes;

    /*
     * 以输入向量 a 为例。声明 float * 只给指针变量留出空间，数组稍后才分配。
     *   a       CPU 读写数组时使用的首地址。
     *   a_UA    仅在 malloc 路径中保留的原始地址，对齐前的地址要留给 free。
     *   d_a     GPU 访问同一段数据时使用的地址。前缀 d_ 并不意味着另分配了显存。
     * b 和 c 也各有这样一组指针。声明中的每个 * 都修饰紧随其后的变量。
     */
    float         *a, *b, *c;          // Pinned memory allocated on the CPU
    float         *a_UA, *b_UA, *c_UA; // Non-4K Aligned Pinned memory on the CPU
    float         *d_a, *d_b, *d_c;    // Device pointers for mapped memory
    float          errorNorm, refNorm, ref, diff;
    cudaDeviceProp deviceProp;

    /*
     * checkCmdLineFlag 只检查有没有指定开关。样例把 argv 转成辅助函数接收的 const char **。
     * 运行 ./simpleZeroCopy --help 时只打印用法，return EXIT_SUCCESS 让 main 正常结束。
     */
    if (checkCmdLineFlag(argc, (const char **)argv, "help")) {
        printf("Usage:  simpleZeroCopy [OPTION]\n\n");
        printf("Options:\n");
        printf("  --device=[device #]  Specify the device to be used\n");
        printf("  --use_generic_memory (optional) use generic page-aligned for system "
               "memory\n");
        return EXIT_SUCCESS;
    }

    /* Get the device selected by the user or default to 0, and then set it. */
    /*
     * 例如 --device=1。device 是 char *，&device 是 char **，允许函数把字符串 "1"
     * 的地址写回 device。省略 --device 时跳过整个分支，idev 保持初始值 0。
     */
    if (getCmdLineArgumentString(argc, (const char **)argv, "device", &device)) {
        /* & 取变量的地址，让 CUDA 把设备数量写入 deviceCount。atoi 把十进制字符串转成 int。 */
        cudaGetDeviceCount(&deviceCount);
        idev = atoi(device);

        /* 编号从 0 开始。超出 [0, deviceCount) 时向标准错误流 stderr 打印提示，改用 0 号卡。 */
        if (idev >= deviceCount || idev < 0) {
            fprintf(stderr, "Device number %d is invalid, will use default CUDA device 0.\n", idev);
            idev = 0;
        }
    }

    // if GPU found supports SM 1.2, then continue, otherwise we exit
    /*
     * 1 和 2 是计算能力的主、次版本号。这个早期示例把 SM 1.2 设为最低门槛。
     * Common/helper_cuda.h 里实际判断的是 major > 1 || (major == 1 && minor >= 2)。
     * 例如 RTX 4070 Ti SUPER 的计算能力为 8.9，主版本 8 > 1，直接通过。
     * ! 表示取反，检查未通过时以 EXIT_SUCCESS 跳过示例。
     *
     * 这里的辅助函数通过 cudaGetDevice 查询当前设备。此时还没执行 cudaSetDevice(idev)，
     * 所以多卡环境下，当前设备和 --device 指定的设备可能不同。
     */
    if (!checkCudaCapabilities(1, 2)) {
        exit(EXIT_SUCCESS);
    }

    /* 加上 --use_generic_memory 时，选用先 malloc 再注册主机内存的路径。 */
    if (checkCmdLineFlag(argc, (const char **)argv, "use_generic_memory")) {
        /* #if 在编译时选取代码。这个样例在 macOS 上忽略该开关，保留 cudaHostAlloc 路径。 */
#if defined(__APPLE__) || defined(MACOSX)
        bPinGenericMemory = false; // Generic Pinning of System Paged memory is not
                                   // currently supported on Mac OSX
#else
        bPinGenericMemory = true;
#endif
    }

    /* 这里仅打印选中的分配方式。两种方式都使用零拷贝，实际分配发生在算出 bytes 之后。 */
    if (bPinGenericMemory) {
        printf("> Using Generic System Paged Memory (malloc)\n");
    }
    else {
        printf("> Using CUDA Host Allocated (cudaHostAlloc)\n");
    }

    /*
     * cudaSetDevice 为当前 CPU 线程选定 GPU，后面的分配和核函数启动都使用它。
     * 外层 checkCudaErrors 是样例封装的宏，检查括号内 API 的返回值，失败时报告位置并退出。
     */
    checkCudaErrors(cudaSetDevice(idev));

    /* Verify the selected device supports mapped memory and set the device
       flags for mapping host memory. */

    /* 按编号 idev 查询设备属性，结果写入 cudaDeviceProp 结构体，随后用 . 读取其中的成员。 */
    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, idev));

    /*
     * CUDART_VERSION 取自编译时的 CUDA Runtime 头文件，编码为 主版本 × 1000 + 次版本 × 10。
     * 2020 对应 CUDA 2.2，4000 对应 CUDA 4.0。它们与上面 GPU 的计算能力是两套版本号。
     */
#if CUDART_VERSION >= 2020

    /* 这里直接检查所选 GPU 能否映射主机内存。RTX 4070 Ti SUPER 上该字段为 1，继续执行。 */
    if (!deviceProp.canMapHostMemory) {
        fprintf(stderr, "Device %d does not support mapping CPU host memory!\n", idev);

        exit(EXIT_SUCCESS);
    }

    /*
     * cudaDeviceMapHost 表示允许将主机内存映射给 GPU。现代 CUDA Runtime 创建的上下文
     * 已隐含这个标志。此处沿用示例的显式设置，具体映射哪段内存由后面的分配或注册调用决定。
     */
    checkCudaErrors(cudaSetDeviceFlags(cudaDeviceMapHost));
#else
    fprintf(stderr,
            "CUDART version %d.%d does not support "
            "<cudaDeviceProp.canMapHostMemory> field\n",
            ,
            CUDART_VERSION / 1000,
            (CUDART_VERSION % 100) / 10);

    exit(EXIT_SUCCESS);
#endif

    /* CUDA 4.0 才引入 cudaHostRegister。更早的版本只有选了 malloc 路径才会在这里退出。 */
#if CUDART_VERSION < 4000

    if (bPinGenericMemory) {
        fprintf(stderr,
                "CUDART version %d.%d does not support <cudaHostRegister> function\n",
                CUDART_VERSION / 1000,
                (CUDART_VERSION % 100) / 10);

        exit(EXIT_SUCCESS);
    }

#endif

    /* Allocate mapped CPU memory. */

    /*
     * nelem 按元素计数，供循环和核函数使用。CUDA 分配与注册接口则按字节计数。
     * 这里 sizeof(float) 为 4，每个向量占 1,048,576 × 4 = 4,194,304 字节，即 4 MiB。
     * 三个向量的有效数据合计 12 MiB。下面的 malloc 路径还会为每个向量预留对齐空间。
     */
    nelem = 1048576;
    bytes = nelem * sizeof(float);

    if (bPinGenericMemory) {
#if CUDART_VERSION >= 4000
        /*
         * 路径一（--use_generic_memory）  先用 malloc 申请普通内存，再交给 CUDA 注册。
         *
         * malloc 返回 void *，(float *) 将返回地址转成可以按 float 访问的指针。
         * 起点向上对齐最多会跳过 4095 字节。多申请 4096 字节，保证移动起点后
         * 仍能从新地址开始连续使用 bytes 字节。此时还没有向 CUDA 注册这段内存。
         */
        a_UA = (float *)malloc(bytes + MEMORY_ALIGNMENT);
        b_UA = (float *)malloc(bytes + MEMORY_ALIGNMENT);
        c_UA = (float *)malloc(bytes + MEMORY_ALIGNMENT);

        // We need to ensure memory is aligned to 4K (so we will need to padd memory
        // accordingly)
        /*
         * 例如 a_UA = 0x1234，经上面的宏得到 a = 0x2000，再由 (float *) 转回指针。
         * 这里只计算地址，没有移动数据。保留 a_UA，后面用 a 注册，用 a_UA 释放。
         * 4 KiB 是这个样例采用的对齐方式，现代 CUDA 的普通主机内存注册通常无需手动对齐。
         */
        a = (float *)ALIGN_UP(a_UA, MEMORY_ALIGNMENT);
        b = (float *)ALIGN_UP(b_UA, MEMORY_ALIGNMENT);
        c = (float *)ALIGN_UP(c_UA, MEMORY_ALIGNMENT);

        /*
         * cudaHostRegister 直接接收已有的起始地址 a 和长度 bytes，注册这段主机内存。
         * 在本例的独立显卡上，锁页使这些内存页在注册期间驻留于物理内存中。
         * 第三个参数 cudaHostRegisterMapped 还要求将这段内存映射到 GPU 地址空间。
         * 如果上游库已经提供了可注册的输入缓冲区，就能沿用现有数据，省去再复制一份。
         */
        checkCudaErrors(cudaHostRegister(a, bytes, cudaHostRegisterMapped));
        checkCudaErrors(cudaHostRegister(b, bytes, cudaHostRegisterMapped));
        checkCudaErrors(cudaHostRegister(c, bytes, cudaHostRegisterMapped));
#endif
    }
    else {
#if CUDART_VERSION >= 2020
        /*
         * 路径二（默认）  直接让 CUDA 申请锁页主机内存。
         *
         * cudaHostAllocMapped 显式请求映射。它是 cudaHostAlloc 的分配标志，
         * 上面的 cudaHostRegisterMapped 则用于注册已经分配好的内存。
         */
        flags = cudaHostAllocMapped;

        /*
         * cudaHostAlloc 的返回值是错误码，分配到的地址通过第一个参数写回。
         * a 的类型是 float *，取地址得到 float **，示例再将它转换成接口接收的 void **。
         * 第二个参数 bytes 是本次分配的字节数，第三个参数 flags 指定分配选项。
         */
        checkCudaErrors(cudaHostAlloc((void **)&a, bytes, flags));
        checkCudaErrors(cudaHostAlloc((void **)&b, bytes, flags));
        checkCudaErrors(cudaHostAlloc((void **)&c, bytes, flags));
#endif
    }

    /* Initialize the vectors. */

    /* CPU 按下标依次填充两个输入。c 的每个有效元素都会由核函数覆盖，无需提前清零。 */
    for (n = 0; n < nelem; n++) {
        /* 先把 RAND_MAX 转为 float，让除法保留小数，结果落在 [0, 1]。整数相除几乎总会得到 0。 */
        a[n] = rand() / (float)RAND_MAX;
        b[n] = rand() / (float)RAND_MAX;
    }

    /* Get the device pointers for the pinned CPU memory mapped into the GPU
       memory space. */

#if CUDART_VERSION >= 2020
    /*
     * cudaHostGetDevicePointer 查询已经映射的主机内存对应的设备地址。
     *   (void **)&d_a   输出参数。传入指针变量 d_a 自己的地址，CUDA 才能修改 d_a 的值。
     *   (void *)a       输入参数。a 已经指向 CPU 填好的数组，直接传数组首地址即可。
     *   0               预留的 flags 参数，按接口要求填 0。这里没有选择 stream。
     *
     * C++ 中可以用下面的例子理解为什么输出参数要多一层指针。
     *   void setPtr(float **out, float *addr) { *out = addr; }
     *   float *p = nullptr;
     *   setPtr(&p, a);   // 函数里的 *out 就是调用者的 p，赋值后 p 指向 a 所指的数组。
     * CUDA 会查询可供设备使用的地址并写回。即使 a 和 d_a 的数值不同，底层数据仍是同一份。
     */
    checkCudaErrors(cudaHostGetDevicePointer((void **)&d_a, (void *)a, 0));
    checkCudaErrors(cudaHostGetDevicePointer((void **)&d_b, (void *)b, 0));

    /*
     * GPU 通过 d_c 写结果，CPU 同步后就能通过 c 读取。少量结果只需回传一次时也可这样做。
     * 三次查询都只获取地址。真正读写数组的是下面启动的核函数。
     */
    checkCudaErrors(cudaHostGetDevicePointer((void **)&d_c, (void *)c, 0));
#endif

    /* Call the GPU kernel using the CPU pointers residing in CPU mapped memory.
     */
    printf("> vectorAddGPU kernel will add vectors using mapped CPU memory...\n");

    /* dim3 是 CUDA 的三维尺寸类型。只传 x 时，y 和 z 默认为 1。每个 block 有 256 个线程。 */
    dim3 block(256);

    /*
     * 每个线程算一个元素，grid.x 就是覆盖 nelem 个元素至少需要的 block 数。
     *   (float)block.x  让除法保留小数。若先做整数除法，余数会在调用 ceil 前丢失。
     *   ceil(...)       向上取整，剩下几个元素也要为它们再启动一个完整的 block。
     *   (unsigned int)  将取整后的结果转为 dim3 构造函数接收的无符号整数。
     *
     * 本例  1,048,576 / 256 = 4096，得到 grid(4096, 1, 1)，刚好覆盖所有元素。
     * 换成  1000 / 256.0 = 3.90625，向上取整为 4。共启动 1024 个线程，
     *       下标 1000 到 1023 的 24 个线程会被核函数中的 idx < N 拦住。
     * 这些数值下也可以只用整数计算块数，写成 (nelem + block.x - 1) / block.x。
     */
    dim3 grid((unsigned int)ceil(nelem / (float)block.x));

    /*
     * <<<grid, block>>> 在默认流启动核函数，额外的动态共享内存大小默认为 0。
     * GPU 直接读写映射的主机数组，省去了单独的 cudaMalloc 和显式的双向 cudaMemcpy。
     * 在 RTX 4070 Ti SUPER 上，GPU 仍要通过 PCIe 读取两组输入（共 8 MiB）并写回 4 MiB 结果。
     *
     * 独立显卡上，先看 GPU 会怎样访问数据，再比较包含传输在内的总耗时。
     *   只用一次   例如顺序处理一帧图像，每个像素只读一次，结果马上交还 CPU，可试零拷贝。
     *   反复使用   PCIe 带宽通常远低于显存带宽。矩阵乘法或训练中多个核函数复用输入时，
     *              通常先用 cudaMemcpyAsync 拷入显存，把中间结果也留在显存里。
     * 对于和 CPU 共享物理内存的集成 GPU，直接映射还能省去同一物理内存中的额外复制。
     */
    vectorAddGPU<<<grid, block>>>(d_a, d_b, d_c, nelem);

    /*
     * 核函数启动后 CPU 可以继续往下执行。共享同一份数据仍要保证读写顺序。
     * cudaDeviceSynchronize 让 CPU 等待当前设备上此前提交的工作完成，再读取 c 或释放内存。
     * 等待期间若发现异步执行错误，外层 checkCudaErrors 会检查到它。
     */
    checkCudaErrors(cudaDeviceSynchronize());

    /* 样例宏内部调用 cudaGetLastError，读取并清除当前 CPU 线程的 CUDA 错误状态。 */
    getLastCudaError("vectorAddGPU() execution failed");

    /* Compare the results */

    printf("> Checking the results from vectorAddGPU() ...\n");

    /* 0.f 是 float 类型的零。两个累加器分别存放误差平方和、参考值平方和。 */
    errorNorm = 0.f;
    refNorm   = 0.f;

    for (n = 0; n < nelem; n++) {
        /* CPU 用相同的两个输入重新算出参考值。c[n] 就是 GPU 刚才写入的结果。 */
        ref  = a[n] + b[n];
        diff = c[n] - ref;

        /* 误差先平方再累加，避免正负误差相互抵消。参考值也按相同方式累加，供后面归一化。 */
        errorNorm += diff * diff;
        refNorm += ref * ref;
    }

    /*
     * 对平方和开方得到两个向量的 L2 范数，即向量长度。
     * (double) 把累加值转为双精度交给 sqrt，(float) 再把结果转回单精度保存。
     */
    errorNorm = (float)sqrt((double)errorNorm);
    refNorm   = (float)sqrt((double)refNorm);

    /* Memory clean up */

    printf("> Releasing CPU memory...\n");

    if (bPinGenericMemory) {
#if CUDART_VERSION >= 4000
        /* 先用注册时的地址撤销映射和注册。cudaHostUnregister 不会释放 malloc 申请的内存。 */
        checkCudaErrors(cudaHostUnregister(a));
        checkCudaErrors(cudaHostUnregister(b));
        checkCudaErrors(cudaHostUnregister(c));

        /* 对齐后的 a 可能指向分配区内部，free 必须使用 malloc 返回的原始指针 a_UA。 */
        free(a_UA);
        free(b_UA);
        free(c_UA);
#endif
    }
    else {
#if CUDART_VERSION >= 2020
        /* cudaHostAlloc 与 cudaFreeHost 配对。这条路径由 CUDA 直接解除映射并释放主机内存。 */
        checkCudaErrors(cudaFreeHost(a));
        checkCudaErrors(cudaFreeHost(b));
        checkCudaErrors(cudaFreeHost(c));
#endif
    }

    /*
     * 两条路径释放主机内存后，d_a、d_b、d_c 对应的映射都已失效，无需再调用 cudaFree。
     * 此时只剩两个标量参与判断。误差向量长度除以参考向量长度，得到相对 L2 误差。
     * 1.e-6f 表示 0.000001。三目运算符在误差小于阈值时选 EXIT_SUCCESS，否则选 EXIT_FAILURE。
     */
    exit(errorNorm / refNorm < 1.e-6f ? EXIT_SUCCESS : EXIT_FAILURE);
}

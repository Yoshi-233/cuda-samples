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

/* Vector addition: C = A + B.
 *
 * This sample is a very basic sample that implements element by element
 * vector addition. It is the same as the sample illustrating Chapter 3
 * of the programming guide with some additions like error checking.
 *
 */

/*
 * 和上一例 simpleDrvRuntime 一起读。两者都加载 fatbin，按名字找 VecAdd_kernel，
 * 再用 cuLaunchKernel 计算 50000 个数的向量加法。区别主要在核函数启动前后。
 *
 *                         simpleDrvRuntime（混用两套 API）    vectorAddDrv（CUDA 操作全用 Driver）
 *   主机数组              cudaMallocHost / cudaFreeHost       malloc / free
 *   设备数组              cudaMalloc / cudaFree               cuMemAlloc / cuMemFree
 *   输入和输出            cudaMemcpyAsync 指定传输方向         cuMemcpyHtoD / cuMemcpyDtoH
 *   提交到哪条流          自建的非阻塞流 stream                默认流 NULL
 *   CPU 何时可以读 h_C    cudaStreamSynchronize 成功返回后     cuMemcpyDtoH 成功返回后
 *
 * 先顺着 if (1) 走到 CPU 校验，再回来看 else 中的 offset。原样例不会进入 else。
 * 该分支里的数组下标和 extra 参数格式都有问题，下方注释保留了推算过程和完整参考写法。
 */

// Includes
#include <cstring>
#include <cuda.h>
#include <iostream>
#include <stdio.h>
#include <string.h>

// includes, project
// 这里的 checkCudaErrors 来自 helper_cuda_drvapi.h。它检查 Driver API 返回的 CUresult，
// 成功值是 CUDA_SUCCESS。失败时会用 cuGetErrorString 获取错误信息，打印文件和行号后退出。
#include <helper_cuda_drvapi.h>
#include <helper_functions.h>

// includes, CUDA
#include <builtin_types.h>

using namespace std;

// Variables
CUdevice    cuDevice;
CUcontext   cuContext;
CUmodule    cuModule;
CUfunction  vecAdd_kernel;
// h_A 等指向 CPU 可访问的 float 数组。d_A 等是保存在 CPU 端的设备地址值，
// 用 Driver API 的 CUdeviceptr 表示。CPU 可以复制这个地址值，GPU 用它访问显存中的数组。
float      *h_A;
float      *h_B;
float      *h_C;
CUdeviceptr d_A;
CUdeviceptr d_B;
CUdeviceptr d_C;

// Functions
int  CleanupNoFailure();
void RandomInit(float *, int);
bool findModulePath(const char *, string &, char **, string &);

// define input fatbin file
#ifndef FATBIN_FILE
#define FATBIN_FILE "vectorAdd_kernel64.fatbin"
#endif

// Host code
int main(int argc, char **argv)
{
    printf("Vector Addition (Driver API)\n");
    // N 按元素计数，size 按字节计数。每个数组 50000 × sizeof(float) = 200000 字节。
    int               N = 50000, devID = 0;
    size_t            size            = N * sizeof(float);
    CUctxCreateParams ctxCreateParams = {};

    // Initialize
    // cuInit(0) 初始化驱动，0 是保留标志。findCudaDeviceDRV 通过 cuDeviceGet 取得设备句柄。
    // 上一例的 findCudaDevice 调用了 Runtime 的 cudaSetDevice。本例由下面的 cuCtxCreate
    // 显式创建上下文，使它成为当前 CPU 线程加载模块、分配显存和提交工作的上下文。
    checkCudaErrors(cuInit(0));

    cuDevice = findCudaDeviceDRV(argc, (const char **)argv);
    // Create context
    checkCudaErrors(cuCtxCreate(&cuContext, &ctxCreateParams, 0, cuDevice));

    // first search for the module path before we load the results
    string module_path;

    std::ostringstream fatbin;

    // 实际调用的是 helper_cuda_drvapi.h 中的 findFatbinPath。它把文件路径写入 module_path，
    // 把二进制内容读入 fatbin。下面的 cuModuleLoadData 接收这份内容，cuModuleGetFunction
    // 按 vectorAdd_kernel.cu 导出的名字取回核函数句柄。到这里 GPU 还没有开始做加法。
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
    checkCudaErrors(cuModuleLoadData(&cuModule, fatbin.str().c_str()));

    // Get function handle from module
    checkCudaErrors(cuModuleGetFunction(&vecAdd_kernel, cuModule, "VecAdd_kernel"));

    // Allocate input vectors h_A and h_B in host memory
    // malloc 分配普通可分页主机内存，最后用 free 释放。CPU 只填 A 和 B，C 留给结果拷回。
    h_A = (float *)malloc(size);
    h_B = (float *)malloc(size);
    h_C = (float *)malloc(size);

    // Initialize input vectors
    RandomInit(h_A, N);
    RandomInit(h_B, N);

    // Allocate vectors in device memory
    // 第一个参数 &d_A 是主机变量的地址，cuMemAlloc 在这里写回设备首地址。
    // 这时显存里还没有 A 的数据，下一步拷贝时才会用 d_A 作为目的地址。
    checkCudaErrors(cuMemAlloc(&d_A, size));

    checkCudaErrors(cuMemAlloc(&d_B, size));

    checkCudaErrors(cuMemAlloc(&d_C, size));

    // Copy vectors from host memory to device memory
    // HtoD 表示从主机到设备，参数依次是目的地址、源地址、字节数。两次拷入都使用默认流。
    // 对可分页内存，函数返回时数据可能只到了中转缓冲区。后面的核函数排在同一默认流中，
    // 所以 GPU 要等 A 和 B 的数据都到达显存，才会开始读它们。
    checkCudaErrors(cuMemcpyHtoD(d_A, h_A, size));

    checkCudaErrors(cuMemcpyHtoD(d_B, h_B, size));

    // 条件恒为真，实际执行的是 kernelParams 传参。两种传参方式只需选一种。
    if (1) {
        // This is the new CUDA 4.0 API for Kernel Parameter Passing and Kernel
        // Launch (simpler method)

        // Grid/Block configuration
        // 50000 除以 256 向上取整得到 196。最后一块有 80 个有效线程，边界判断见 VecAdd_kernel。
        int threadsPerBlock = 256;
        int blocksPerGrid   = (N + threadsPerBlock - 1) / threadsPerBlock;

        /*
         * 每一项都指向主机上存放实参值的位置。驱动从核函数镜像中取得各参数的大小和偏移。
         *   args[0] = &d_A   从这里读 8 字节，得到 A 的设备地址，传给 const float *A
         *   args[1] = &d_B   从这里读 8 字节，得到 B 的设备地址，传给 const float *B
         *   args[2] = &d_C   从这里读 8 字节，得到 C 的设备地址，传给 float *C
         *   args[3] = &N     从这里读 4 字节，得到整数 50000，传给 int N
         *
         * 在当前 64 位环境中，args 本身占 4 × 8 = 32 字节。取出的四个值合计 28 字节。
         * A 的 200000 字节内容已经单独交给 cuMemcpyHtoD 搬运，这里只传它的首地址。
         */
        void *args[] = {&d_A, &d_B, &d_C, &N};

        // Launch the CUDA kernel
        // 对照上一例，末尾的 (0, stream, args, NULL) 变成了 (0, NULL, args, NULL)。
        // 0 表示每块额外动态共享内存为 0 字节。第一个 NULL 指定默认流，args 交给 kernelParams，
        // 最后的 NULL 表示不用 extra。启动成功返回只说明已提交工作，CPU 此时还不能读 h_C。
        checkCudaErrors(cuLaunchKernel(vecAdd_kernel, blocksPerGrid, 1, 1, threadsPerBlock, 1, 1, 0, NULL, args, NULL));
    }
    else {
        // This is the new CUDA 4.0 API for Kernel Parameter Passing and Kernel
        // Launch (advanced method)
        /*
         * 这个分支想把四个实参值预先放进一块连续的主机内存，再通过 extra 告诉驱动如何找到它。
         * VecAdd_kernel 的签名与上一例相同，在这里三个设备地址各占 8 字节，N 占 4 字节。
         * 假设 d_A、d_B、d_C 的值依次为 0x10000000、0x20000000、0x30000000，仅用于演示。
         *
         *   字节偏移       0             8             16            24       28
         *                 |     d_A     |     d_B     |     d_C     |   N    |
         *   要写入的值      0x10000000    0x20000000    0x30000000    50000
         *
         * offset 记录下一次写入的字节偏移。写完 d_A 后为 8，再加 8、8、4，最终为 28。
         * 此时最后一个有效字节的下标是 27。这个 28 描述的是参数缓冲区中使用的字节数。
         *
         * 第一个问题出在下标的单位。offset 按字节增加，argBuffer 却声明为 void * 数组。
         * 看第一条赋值时，从内往外读。&argBuffer[offset] 先按数组元素大小算地址，
         * (CUdeviceptr *) 再转换指针类型，最外层 * 试图把 d_A 的值写到那个地址。
         * 强转发生在下标运算之后，无法改变已经算好的位置。
         *
         *   实参    offset    应写入的字节范围    原下标换算的起始字节（每个 void * 占 8 字节）
         *   d_A        0          0～7               0 × 8 =   0
         *   d_B        8          8～15              8 × 8 =  64，已经偏离目标
         *   d_C       16         16～23             16 × 8 = 128，写入越界
         *   N         24         24～27             24 × 8 = 192，超出数组
         *
         * void *argBuffer[16] 共有 128 字节，合法元素下标是 0～15。表中是静态推算，
         * 执行越界写会产生未定义行为。不要直接把 if (1) 改为 if (0) 来运行这个分支。
         */
        int   offset = 0;
        void *argBuffer[16];
        *((CUdeviceptr *)&argBuffer[offset]) = d_A;
        offset += sizeof(d_A);
        *((CUdeviceptr *)&argBuffer[offset]) = d_B;
        offset += sizeof(d_B);
        *((CUdeviceptr *)&argBuffer[offset]) = d_C;
        offset += sizeof(d_C);
        // N 是 int，目标布局要求从字节偏移 24 开始写 4 字节。
        *((int *)&argBuffer[offset]) = N;
        offset += sizeof(N);

        // Grid/Block configuration
        int threadsPerBlock = 256;
        int blocksPerGrid   = (N + threadsPerBlock - 1) / threadsPerBlock;

        // Launch the CUDA kernel
        /*
         * 第二个问题出在最后一个参数 extra。原代码把原始 argBuffer 直接传给了它。
         * 驱动会把 extra 解析为配置项列表，需要从中读出缓冲区地址、有效字节数和结束标记。
         * 即使改成字节数组解决了偏移问题，也仍需构造这张配置表。
         *
         * 以下为完整的替代写法，仅供对照。保留上面的网格配置，用这段代替原来的打包与启动。
         * unsigned char 让下标按字节计数。std::memcpy 复制值的字节，避免强转写入时的对齐和类型别名问题。
         *
         *   unsigned char packed[28] = {};
         *   size_t used = 0;
         *   std::memcpy(packed + used, &d_A, sizeof(d_A));
         *   used += sizeof(d_A);   // 8
         *   std::memcpy(packed + used, &d_B, sizeof(d_B));
         *   used += sizeof(d_B);   // 16
         *   std::memcpy(packed + used, &d_C, sizeof(d_C));
         *   used += sizeof(d_C);   // 24
         *   std::memcpy(packed + used, &N, sizeof(N));
         *   used += sizeof(N);     // 28
         *
         *   void *config[] = {
         *       CU_LAUNCH_PARAM_BUFFER_POINTER, packed,  // 第一个参数值所在的地址
         *       CU_LAUNCH_PARAM_BUFFER_SIZE,    &used,   // 指向 size_t 变量，变量里存了 28
         *       CU_LAUNCH_PARAM_END                      // 配置结束
         *   };
         *   checkCudaErrors(cuLaunchKernel(vecAdd_kernel, blocksPerGrid, 1, 1,
         *                                  threadsPerBlock, 1, 1, 0, NULL, NULL, config));
         *
         * 在这个调用中，第一个 NULL 仍表示默认流，第二个 NULL 让 kernelParams 留空，
         * config 交给 extra。驱动从 packed 取出参数值，核函数最终收到的 A、B、C、N 与 if 分支相同。
         * packed 和 config 都是 CPU 局部数组，启动调用返回后可以结束其生命周期。
         * 参数中设备地址指向的显存则要保留到 GPU 完成相关读写。
         *
         * 28 字节的写法针对这里的 64 位参数布局。换签名时要考虑每个形参的对齐和填充，
         * 可以用 cuFuncGetParamInfo 查询偏移与大小。已有打包数据的算子框架可考虑 extra，
         * 直接调用已知签名的核函数时，用上面的 args 数组更简单。
         */
        checkCudaErrors(
            cuLaunchKernel(vecAdd_kernel, blocksPerGrid, 1, 1, threadsPerBlock, 1, 1, 0, NULL, NULL, argBuffer));
    }

#ifdef _DEBUG
    // 仅在定义 _DEBUG 时由 CPU 等待当前上下文中先前提交的工作，便于在这里发现异步错误。
    checkCudaErrors(cuCtxSynchronize());
#endif

    // Copy result from device memory to host memory
    // h_C contains the result in host memory
    // 没有定义 _DEBUG 时也能正确校验。默认流依次执行拷入 A、拷入 B、向量加法和拷回 C。
    // cuMemcpyDtoH 等待这次设备到主机的拷贝完成才成功返回。此时 CPU 才能安全读取 h_C，
    // 上一例用 cudaMemcpyAsync 拷回后还需要显式等待那条非阻塞流。
    checkCudaErrors(cuMemcpyDtoH(h_C, d_C, size));

    // Verify result
    // 从下标 0 逐一复算，绝对误差超过 1e-7f 时停下。全部 50000 项通过时 i == N。
    int i;

    for (i = 0; i < N; ++i) {
        float sum = h_A[i] + h_B[i];

        if (fabs(h_C[i] - sum) > 1e-7f) {
            break;
        }
    }

    CleanupNoFailure();
    printf("%s\n", (i == N) ? "Result = PASS" : "Result = FAIL");

    exit((i == N) ? EXIT_SUCCESS : EXIT_FAILURE);
}

int CleanupNoFailure()
{
    // Free device memory
    // cuMemAlloc 分配的三个设备数组用 cuMemFree 释放，主机端 malloc 的三个数组用 free 释放。
    checkCudaErrors(cuMemFree(d_A));
    checkCudaErrors(cuMemFree(d_B));
    checkCudaErrors(cuMemFree(d_C));

    // Free host memory
    if (h_A) {
        free(h_A);
    }

    if (h_B) {
        free(h_B);
    }

    if (h_C) {
        free(h_C);
    }

    // 卸载模块后 vecAdd_kernel 句柄失效。最后销毁 cuCtxCreate 创建的上下文，默认流无需单独销毁。
    checkCudaErrors(cuModuleUnload(cuModule));
    checkCudaErrors(cuCtxDestroy(cuContext));

    return EXIT_SUCCESS;
}
// Allocates an array with random float entries.
void RandomInit(float *data, int n)
{
    for (int i = 0; i < n; ++i) {
        data[i] = rand() / (float)RAND_MAX;
    }
}

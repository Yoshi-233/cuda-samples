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

/* Matrix multiplication: C = A * B.
 * Host code.
 *
 * This sample implements matrix multiplication using the CUDA driver API.
 * It has been written for clarity of exposition to illustrate various CUDA
 * programming principles, not with the goal of providing the most
 * performant generic kernel for matrix multiplication.
 *
 * CUBLAS provides high-performance matrix multiplication.
 * See also:
 * V. Volkov and J. Demmel, "Benchmarking GPUs to tune dense linear algebra,"
 * in Proc. 2008 ACM/IEEE Conf. on Supercomputing (SC '08),
 * Piscataway, NJ: IEEE Press, 2008, pp. Art. 31:1-11.
 *
 * Volkov, V. 2010. Better performance at lower occupancy,
 * GPU Technology Conference 2~010 (GTC 2010).
 *
 */

// includes, system
#include <builtin_types.h>
#include <cstring>
#include <iostream>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// includes, project, CUDA
#include <cstring>
#include <cuda.h>
#include <helper_cuda_drvapi.h>
#include <helper_image.h>
#include <helper_string.h>
#include <helper_timer.h>
#include <iostream>
#include <string>

#include "matrixMul.h"

/*
 * 沿一次矩阵乘法阅读，配套图在仓库的 notes/diagrams/matrixMulDrv.html。
 *   1. main 进入 runTest，在 initCUDA 里加载 fatbin，取得核函数句柄和块边长。
 *   2. 回到 runTest，对照 matrixMul.h 展开矩阵尺寸，查看 A、B 的初值与启动参数。
 *   3. 从 cuLaunchKernel 跳到 matrixMul_kernel.cu 末尾选中的入口，再进入文件上半部的设备函数。
 *   4. 沿线程 (3, 7) 跟踪 C[39][35]，最后回到这里的 cuMemcpyDtoH 和 CPU 校验。
 *
 * 与 vectorAddDrv 一样，主机通过 Driver API 分配显存、加载模块和提交计算。向量加法每项只需一对输入，
 * 这里每个输出都要做一次完整的行列点积，同一块的线程会复用输入数据。
 * 本例侧重展示分块算法。工程中处理常规单精度稠密矩阵乘法，可以先看 cuBLAS 的 cublasSgemm。
 * 对接时注意本例按行存放，传统 cuBLAS GEMM 按列解释数据。换算方法见 notes/knowledge.md。
 */

////////////////////////////////////////////////////////////////////////////////
// declaration, forward
void runTest(int argc, char **argv);
void randomInit(float *, int);

extern "C" void computeGold(float *, const float *, const float *, unsigned int, unsigned int, unsigned int);

static int initCUDA(int argc, char **argv, CUfunction *pMatrixMul, int *blk_size);

#ifndef FATBIN_FILE
#define FATBIN_FILE "matrixMul_kernel64.fatbin"
#endif

////////////////////////////////////////////////////////////////////////////////
// Globals
////////////////////////////////////////////////////////////////////////////////
CUdevice  cuDevice;
CUcontext cuContext;
CUmodule  cuModule;
size_t    totalGlobalMem;

const char *sSDKsample = "matrixMulDrv (Driver API)";

void constantInit(float *data, int size, float val)
{
    for (int i = 0; i < size; ++i) {
        data[i] = val;
    }
}

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    printf("[ %s ]\n", sSDKsample);

    runTest(argc, argv);
}

////////////////////////////////////////////////////////////////////////////////
//! Run a simple test for CUDA
////////////////////////////////////////////////////////////////////////////////
void runTest(int argc, char **argv)
{
    // initialize CUDA
    // matrixMul 在这里是 CUfunction 句柄，与 .cu 中同名的 __device__ 函数处于不同作用域。
    // 传入两个主机变量的地址。T400 上返回的句柄对应 matrixMul_bs32_64bit，block_size 为 32。
    CUfunction matrixMul  = NULL;
    int        block_size = 0;

    initCUDA(argc, argv, &matrixMul, &block_size);

    // set seed for rand()
    // 实际输入由下方 constantInit 生成。这里虽然设置了随机种子，但本例没有调用文件末尾的 randomInit。
    srand(2006);

    // allocate host memory for matrices A and B
    // 选好块边长后再看 matrixMul.h。按行数 × 列数，A 为 192 × 128，B 为 128 × 128。
    // size_A 和 size_B 分别计 24576、16384 个 float。乘以 4 才是 malloc 所需的 98304、65536 字节。
    unsigned int size_A     = WA * HA;
    unsigned int mem_size_A = sizeof(float) * size_A;
    float       *h_A        = reinterpret_cast<float *>(malloc(mem_size_A));
    unsigned int size_B     = WB * HB;
    unsigned int mem_size_B = sizeof(float) * size_B;
    float       *h_B        = reinterpret_cast<float *>(malloc(mem_size_B));

    // initialize host memory
    // C[row][col] 取 A 的一行和 B 的一列做点积。全 1 和全 0.01 的输入让每个输出都有同一个理论值。
    // 以 C[39][35] 为例，从 A[39][0] × B[0][35] 加到 A[39][127] × B[127][35]，共 128 项，得到 1.28。
    const float valB = 0.01f;
    constantInit(h_A, size_A, 1.0f);
    constantInit(h_B, size_B, valB);

    // allocate device memory
    // 在 initCUDA 创建的当前上下文中分配显存，d_A 和 d_B 保存设备地址。实际数据在下面两次拷贝中写入。
    CUdeviceptr d_A;
    checkCudaErrors(cuMemAlloc(&d_A, mem_size_A));
    CUdeviceptr d_B;
    checkCudaErrors(cuMemAlloc(&d_B, mem_size_B));

    // copy host memory to device
    checkCudaErrors(cuMemcpyHtoD(d_A, h_A, mem_size_A));
    checkCudaErrors(cuMemcpyHtoD(d_B, h_B, mem_size_B));

    // allocate device memory for result
    // C 有 HA 行、WB 列，共 24576 项、98304 字节。每个线程从零累加并完整写回一项，无需把 h_C 拷入。
    size_t size_C     = WC * HC;
    size_t mem_size_C = sizeof(float) * size_C;

    CUdeviceptr d_C;
    checkCudaErrors(cuMemAlloc(&d_C, mem_size_C));

    // allocate mem for the result on host side
    float *h_C = reinterpret_cast<float *>(malloc(mem_size_C));

    // create and start timer
    // Common/helper_timer.h 中的主机计时器。开始时已调用过输入拷贝，结束点在同步拷回 C 之后。
    // 区间包括设置参数、提交、等待和结果拷回等，不能当作纯 GPU 乘法耗时。原例只启动一次，没有 300 次循环。
    StopWatchInterface *timer = NULL;
    sdkCreateTimer(&timer);

    // start the timer
    sdkStartTimer(&timer);

    // There are two ways to launch CUDA kernels via the Driver API.
    // In this CUDA Sample, we illustrate both ways to pass parameters
    // and specify parameters.  By default we use the simpler method.
    // x 按 C 的列数计算，y 按行数计算。本次 block = (32, 32, 1)，grid = (4, 6, 1)。
    // 共 24 个块，每块 1024 个线程，覆盖 24576 个输出。块 (1, 1) 负责行 32～63、列 32～63。
    // 不同块的调度由 GPU 决定，整张网格无需同时驻留。这里用整数除法，依赖头文件保证没有残缺的边缘块。
    dim3 block(block_size, block_size, 1);
    dim3 grid(WC / block_size, HC / block_size, 1);

    if (1) {
        // This is the new CUDA 4.0 API for Kernel Parameter passing and Kernel
        // Launching (simplier method)
        // 实际执行这个分支。按核函数签名 C、A、B、wA、wB 排列，输出 C 放在首位。宽度单位为元素。
        // args 存的是五个实参在主机上的地址，驱动从中读取三个设备地址值和两个 size_t 值。
        // wA 给出点积长度，wB 也是 C 每行的跨度。行数由启动网格覆盖，核函数不另外接收高度。
        size_t Matrix_Width_A = (size_t)WA;
        size_t Matrix_Width_B = (size_t)WB;
        void  *args[5]        = {&d_C, &d_A, &d_B, &Matrix_Width_A, &Matrix_Width_B};
        // new CUDA 4.0 Driver API Kernel launch call
        /*
         * 对应 matrixMul_bs32_64bit<<<grid, block, 8192, 0>>>(d_C, d_A, d_B, 128, 128)。
         * grid 和 block 后依次为每块动态共享内存字节数、默认流、参数数组和未使用的 extra。
         * 核函数还声明了两张静态共享表。T400 上查得静态用量 8192 字节，这里额外请求 8192 字节。
         * 设备函数没有使用 extern __shared__ 动态区。用同一 fatbin 只把额外字节数改成 0 再启动，
         * 得到的 24576 个输出与原例逐项相同。额外预留仍可能影响并发驻留的块数。
         */
        checkCudaErrors(cuLaunchKernel(matrixMul,
                                       grid.x,
                                       grid.y,
                                       grid.z,
                                       block.x,
                                       block.y,
                                       block.z,
                                       2 * block_size * block_size * sizeof(float),
                                       NULL,
                                       args,
                                       NULL));
    }
    else {
        // This is the new CUDA 4.0 API for Kernel Parameter passing and Kernel
        // Launching (advanced method)
        // if (1) 使这个分支不会运行。它演示如何用 extra 交付连续参数值，argBuffer 的下标按字节移动。
        // 本次 64 位构建中，cuFuncGetParamInfo 查得五个实参各占 8 字节，起点为 0、8、16、24、32。
        // 复用时应按参数实际类型和对齐要求打包，可用 memcpy 写字节，避免对 char 数组做未对齐的类型访问。
        int  offset = 0;
        char argBuffer[256];

        // pass in launch parameters (not actually de-referencing CUdeviceptr).
        // CUdeviceptr is storing the value of the parameters
        *(reinterpret_cast<CUdeviceptr *>(&argBuffer[offset])) = d_C;
        offset += sizeof(d_C);
        *(reinterpret_cast<CUdeviceptr *>(&argBuffer[offset])) = d_A;
        offset += sizeof(d_A);
        *(reinterpret_cast<CUdeviceptr *>(&argBuffer[offset])) = d_B;
        offset += sizeof(d_B);

        size_t Matrix_Width_A = (size_t)WA;
        size_t Matrix_Width_B = (size_t)WB;

        *(reinterpret_cast<CUdeviceptr *>(&argBuffer[offset])) = Matrix_Width_A;
        offset += sizeof(Matrix_Width_A);
        *(reinterpret_cast<CUdeviceptr *>(&argBuffer[offset])) = Matrix_Width_B;
        offset += sizeof(Matrix_Width_B);

        // 这张配置表说明参数值放在哪里、总共用了多少字节，以及何处结束。当前布局合计 40 字节。
        // 按 Driver API 约定，BUFFER_SIZE 后应传 size_t 的地址。原例的 offset 是 int，不能直接照搬到 64 位程序。
        void *kernel_launch_config[5] = {
            CU_LAUNCH_PARAM_BUFFER_POINTER, argBuffer, CU_LAUNCH_PARAM_BUFFER_SIZE, &offset, CU_LAUNCH_PARAM_END};

        // new CUDA 4.0 Driver API Kernel launch call
        checkCudaErrors(cuLaunchKernel(matrixMul,
                                       grid.x,
                                       grid.y,
                                       grid.z,
                                       block.x,
                                       block.y,
                                       block.z,
                                       2 * block_size * block_size * sizeof(float),
                                       NULL,
                                       NULL,
                                       reinterpret_cast<void **>(&kernel_launch_config)));
    }

    // copy result from device to host
    // 核函数与拷回按默认流顺序执行。cuMemcpyDtoH 成功返回时，CPU 已能读取 h_C，无需另加 cuCtxSynchronize。
    checkCudaErrors(cuMemcpyDtoH(reinterpret_cast<void *>(h_C), d_C, mem_size_C));

    // stop and destroy timer
    sdkStopTimer(&timer);
    printf("Processing time: %f (ms)\n", sdkGetTimerValue(&timer));
    sdkDeleteTimer(&timer);

    printf("Checking computed result for correctness: ");
    bool correct = true;

    // A、B 取常数时参考值可简写为 WA * valB。T400 上 h_C[5027] 约为 1.279999137，参考值约为 1.279999971。
    // 二者分别经过多次浮点累加和一次乘法，差约 8.34 × 10^-7，低于阈值。这个常数校验无法排除所有下标错误。
    // 改用离线图里的稀疏输入时，校验条件也要换成“只有下标 5027 为 6，其他元素全为 0”。
    for (int i = 0; i < static_cast<int>(WC * HC); i++) {
        if (fabs(h_C[i] - (WA * valB)) > 1e-5) {
            printf("Error! Matrix[%05d]=%.8f, ref=%.8f error term is > 1e-5\n", i, h_C[i], WA * valB);
            correct = false;
        }
    }

    printf("%s\n", correct ? "Result = PASS" : "Result = FAIL");

    printf("\nNOTE: The CUDA Samples are not meant for performance measurements. "
           "Results may vary when GPU Boost is enabled.\n");

    // clean up memory
    // 拷回和校验已经结束。主机数组配对 free，设备数组配对 cuMemFree，再卸载模块并销毁自行创建的上下文。
    free(h_A);
    free(h_B);
    free(h_C);
    checkCudaErrors(cuMemFree(d_A));
    checkCudaErrors(cuMemFree(d_B));
    checkCudaErrors(cuMemFree(d_C));
    checkCudaErrors(cuModuleUnload(cuModule));
    checkCudaErrors(cuCtxDestroy(cuContext));
}

// Allocates a matrix with random float entries.
void randomInit(float *data, int size)
{
    for (int i = 0; i < size; ++i) {
        data[i] = rand() / static_cast<float>(RAND_MAX);
    }
}

static int initCUDA(int argc, char **argv, CUfunction *pMatrixMul, int *blk_size)
{
    // runTest 传入 &matrixMul、&block_size。这里先用局部变量试选入口，末尾再写回两个结果。
    CUfunction        cuFunction = 0;
    int               major = 0, minor = 0;
    char              deviceName[100];
    CUctxCreateParams ctxCreateParams = {};

    // Common/helper_cuda_drvapi.h 先初始化驱动，再按 -device 参数或设备性能估计值选卡。
    cuDevice = findCudaDeviceDRV(argc, (const char **)argv);

    // get compute capabilities and the devicename
    checkCudaErrors(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuDevice));
    checkCudaErrors(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuDevice));
    checkCudaErrors(cuDeviceGetName(deviceName, sizeof(deviceName), cuDevice));
    printf("> GPU Device has SM %d.%d compute capability\n", major, minor);

    // 查询设备的全局内存总量，只用于显示。它不能表示当前还剩多少可用显存。
    checkCudaErrors(cuDeviceTotalMem(&totalGlobalMem, cuDevice));
    printf("  Total amount of global memory:     %llu bytes\n", (long long unsigned int)totalGlobalMem);

    // 创建上下文并设为当前 CPU 线程的当前上下文。后续加载的模块和 cuMemAlloc 分配的显存都属于它。
    checkCudaErrors(cuCtxCreate(&cuContext, &ctxCreateParams, 0, cuDevice));

    // first search for the module path before we load the results
    // CMake 已调用 nvcc -fatbin 生成 matrixMul_kernel64.fatbin。这里读取二进制内容，无需像上一例那样调用 NVRTC。
    // 找不到模块时先看当前工作目录。从仓库根目录运行 (cd build/matrixMulDrv && ./matrixMulDrv)。
    std::string        module_path;
    std::ostringstream fatbin;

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
    // 模块加载成功后，可以在其中按名称取得多个 CUfunction。取得函数句柄本身不会执行矩阵乘法。
    checkCudaErrors(cuModuleLoadData(&cuModule, fatbin.str().c_str()));

    // select the suitable kernel function
    // 对照 matrixMul_kernel.cu 末尾的三个 extern "C" 入口，按边长 32、16、8 的顺序试选。
    // 选择的同时，块内线程总数依次为 1024、256、64。函数名中的边长必须和主机启动配置匹配。
    const char *kernels[] = {"matrixMul_bs32_64bit", "matrixMul_bs16_64bit", "matrixMul_bs8_64bit"};

    int idx        = 0;
    int block_size = 32;
    while (idx < 3) {
        int threadsPerBlock = 0;
        int blocksPerGrid   = 0;

        checkCudaErrors(cuModuleGetFunction(&cuFunction, cuModule, kernels[idx]));
        /*
         * 下面的 API 按资源用量估算占用率。对本轮候选函数，动态共享内存参数与后面的实际启动一致。
         * 第四个参数 0 表示没有提供动态大小回调，第五个参数按字节指定本轮用量，最后的 0 表示不另设线程数上限。
         *
         * 在 T400 上第一次查询得到 blocksPerGrid = 6、threadsPerBlock = 1024。
         * 前者是建议配置达到最大理论占用率所需的最少块数。后者是建议的每块线程总数，与边长 32 要分清。
         * 32 × 32 <= 1024 成立，直接选中第一个入口。回到 runTest 后，真正的网格仍由 C 的尺寸决定，共 24 块。
         * 这里只用建议值筛选候选项，没有测量三个版本谁最快。改选其他边长时，本例连矩阵尺寸也会一起改变。
         */
        checkCudaErrors(cuOccupancyMaxPotentialBlockSize(
            &blocksPerGrid, &threadsPerBlock, cuFunction, 0, 2 * block_size * block_size * sizeof(float), 0));
        if (block_size * block_size <= threadsPerBlock) {
            printf("> %d block size selected\n", block_size);
            break;
        }
        else {
            block_size /= 2;
        }
        idx++;
    }

    // 原样例假定至少有一项匹配。若三次判断都失败，边长会继续减到 4 而最后的入口仍是 bs8，
    // 复用这段逻辑时应检查是否确实选中，避免把不匹配的句柄和边长交给调用者。
    *pMatrixMul = cuFunction;
    *blk_size   = block_size;

    return 0;
}

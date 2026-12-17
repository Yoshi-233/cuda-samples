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
 * This sample revisits matrix multiplication with CUDA task. The code of matrix
 * multiplication is exactly the same as in matrixMulDrv sample of this SDK.
 * This sample, however, demonstrates how to link CUDA driver at runtime and
 * how to perform JIT (just-in-time) compilation of CUDA kernel from PTX image,
 * stored in memory.
 *
 * For more details on acquiring auto-generated sources refer README.TXT file
 * in "extras" directory.
 *
 * Unlike CUBLAS, the sample doesn't address high-performance matrix
 * multiplication.
 */

/*
 * 本例的主线是两次按名字找入口。矩阵乘法沿用上一例的分块点积。
 *   ① 从 main 进入 initCUDA。先到 cuda_drvapi_dynlink.c，看 CPU 怎样取得驱动函数的地址。
 *   ② 回到这里的 cuModuleLoadDataEx，看驱动怎样接收内存中的 PTX，生成适合当前 GPU 的机器码。
 *   ③ cuModuleGetFunction 选中 matrixMul_bs32_32bit，回到 main，cuLaunchKernel 才提交计算。
 *   ④ 在 extras/matrixMul_kernel_64.ptx 搜索 .entry matrixMul_bs32_32bit。每个线程算 C 的一项。
 *   ⑤ 对照 sm75/matrixMul_bs32_32bit.sass 和 matrixMulDynlinkJIT.html，再回到 matrixMul_gold.cpp 看 CPU 校验。
 *
 * 以下实测值来自一次 64 位 Linux、NVIDIA T400 的运行。矩阵下标 [行][列]、线程坐标 (x, y) 均从 0 开始。
 * 跟踪块 (1, 1) 的线程 (3, 7)。它和 matrixMulDrv 中一样负责 C[39][35]，这一次输入换成了伪随机数。
 */
// includes, system
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// includes, CUDA
// 引号包含的是本目录的头文件。先看 cuda_drvapi_dynlink.h 引入的函数类型和指针声明，
// 再看本地 helper_cuda_drvapi.h 的 checkCudaErrors，它会报告出错的主机调用位置。
#include "cuda_drvapi_dynlink.h"
#include "helper_cuda_drvapi.h"

// includes, project
#include "matrixMul.h"
// 两个头文件只声明数组，定义在对应的 *_ptxdump.c 中，由 CMake 直接编进程序。
// extras/ptx2c.py 演示如何将文本变成带结尾 0 的字节数组。运行时无需打开 .ptx 文件。
#include "matrixMul_kernel_32_ptxdump.h"
#include "matrixMul_kernel_64_ptxdump.h"

extern "C" void computeGold(float *, const float *, const float *, unsigned int, unsigned int, unsigned int);

#if defined _MSC_VER
#pragma warning(disable : 4312)
#endif


////////////////////////////////////////////////////////////////////////////////
// Globals
////////////////////////////////////////////////////////////////////////////////
// 上下文管理本次设备资源，模块装在这个上下文里。main 结束时先卸载模块，再销毁上下文。
CUcontext g_cuContext;
CUmodule  g_cuModule;
bool      noprompt = false;

static const char *sSDKsample = "matrixMulDynlinkJIT (CUDA dynamic linking)";


////////////////////////////////////////////////////////////////////////////////
// Allocates a matrix with random float entries
////////////////////////////////////////////////////////////////////////////////
// rand() 返回整数。先把 RAND_MAX 转成 float，做浮点除法，把每个输入缩放到 [0, 1]。
void randomInit(float *data, size_t size)
{
    for (size_t i = 0; i < size; ++i) {
        data[i] = rand() / (float)RAND_MAX;
    }
}

////////////////////////////////////////////////////////////////////////////////
// CUDA driver runtime linking and initialization
////////////////////////////////////////////////////////////////////////////////
// 返回值 CUresult 报告调用状态。pMatrixMul 和 block_size_out 指向 main 中的两个变量，
// 成功时分别写回核函数句柄和线程块边长。函数指针 cuLaunchKernel 与它接收的 CUfunction 用途不同。
CUresult initCUDA(int argc, char **argv, CUfunction *pMatrixMul, int *block_size_out)
{
    CUresult   status;
    CUdevice   cuDevice;
    CUfunction cuFunction;
    int        major, minor, block_size, devID = 0;
    char       deviceName[256];

    // link to cuda driver dynamically
    // 这个双参数 cuInit 是示例自己写的包装函数，定义在 cuda_drvapi_dynlink.c。
    // 本目录的 __CUDA_API_VERSION 为 5000，帮助包装层选择要查找的 API 符号版本。
    // 包装层通过 dlsym 找到驱动真正的 cuInit，再用 _cuInit(0) 初始化。实测 cuDriverGetVersion 返回 13020。
    checkCudaErrors(cuInit(0, __CUDA_API_VERSION));

    // This assumes that the user is attempting to specify a explicit device -device=n
    // 本次不传参数，默认选设备 0。指定设备时可用 ./matrixMulDynlinkJIT -device=0。
    // 注意原例虽然遍历 argv[param]，取值却始终读 argv[1]，而且假定能找到等号。复用时要检查位置和格式。
    if (argc > 1) {
        bool bFound = false;

        for (int param = 0; param < argc; param++) {
            if (!strncmp(argv[param], "-device", 7)) {
                int i = (int)strlen(argv[1]);

                while (argv[1][i] != '=') {
                    i--;
                }

                devID  = atoi(&argv[1][++i]);
                bFound = true;
            }

            if (bFound)
                break;
        }
    }

    // get cuda-capable device count
    int deviceCount = 0;
    // cuInit 已经填好这个函数指针。调用 cuDeviceGetCount 时，CPU 经由该指针进入用户态驱动。
    checkCudaErrors(cuDeviceGetCount(&deviceCount));

    if (deviceCount == 0) {
        fprintf(stderr, "No devices supporting CUDA detected, exiting...\n");
        exit(EXIT_SUCCESS);
    }

    if (devID < 0)
        devID = 0;

    if (devID > deviceCount - 1) {
        fprintf(stderr, "initCUDA (Device=%d) invalid GPU device.  %d GPU device(s) detected.\n\n", devID, deviceCount);
        status = CUDA_ERROR_NOT_FOUND;

        cuCtxDestroy(g_cuContext);
        exit(EXIT_FAILURE);
    }

    // pick up device with zero ordinal (default, or devID)
    // devID 是从 0 开始的设备序号。cuDeviceGet 取得 CUdevice，随后查询代号和设备名，T400 的计算能力为 7.5。
    checkCudaErrors(cuDeviceGet(&cuDevice, devID));

    // get compute capabilities and the devicename
    checkCudaErrors(cuDeviceComputeCapability(&major, &minor, cuDevice));
    checkCudaErrors(cuDeviceGetName(deviceName, 256, cuDevice));
    printf("> Device %d: \"%s\" with Compute %d.%d capability\n", cuDevice, deviceName, major, minor);

    // 上例用占用率建议值挑选入口。这里固定选边长 32，写回 main，后面启动时 x、y 两维也要各传 32。
    block_size      = 32;
    *block_size_out = block_size;

    // create context for picked device
    // 本地动态加载层为这份三参数函数声明查找 cuCtxCreate_v2。成功后新上下文成为调用线程的当前上下文。
    // 这个旧样例在创建失败时也可能以成功状态退出。确认跑通时要看末尾的 Test run success!。
    status = cuCtxCreate(&g_cuContext, 0, cuDevice);

    if (CUDA_SUCCESS != status) {
        cuCtxDestroy(g_cuContext);
        exit(EXIT_SUCCESS);
    }

    // setup JIT compilation options and perform compilation
    {
        // in this branch we use compilation with parameters
        /*
         * 相同下标把选项名与取值配成一对。三个槽都存在主机内存，交给加载模块时的编译器读取。
         * 注意 void * 只是这里统一放值的槽。遇到某个选项，先查它需要数值还是缓冲区地址。
         *   [0] 日志容量，传入数值 1024，单位字节，驱动可回填实际使用量。
         *   [1] 日志首地址，驱动向这块可写的主机内存填信息日志。
         *   [2] 每线程寄存器数量上限，传入数值 32。
         */
        const unsigned int jitNumOptions = 3;
        CUjit_option      *jitOptions    = new CUjit_option[jitNumOptions];
        void             **jitOptVals    = new void *[jitNumOptions];

        // set up size of compilation log buffer
        jitOptions[0]        = CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES;
        int jitLogBufferSize = 1024;
        // 这里将整数放入指针大小的槽，不会去读地址 1024。对比 main 的 args，那里每项都放实参的地址。
        jitOptVals[0]        = (void *)(size_t)jitLogBufferSize;

        // set up pointer to the compilation log buffer
        jitOptions[1]      = CU_JIT_INFO_LOG_BUFFER;
        // INFO_LOG 用于普通信息。排查编译错误时还可另外设置 ERROR_LOG_BUFFER 及其容量，并检查返回的 status。
        char *jitLogBuffer = new char[jitLogBufferSize];
        jitOptVals[1]      = jitLogBuffer;

        // set up pointer to set the Maximum # of registers for a particular kernel
        /*
         * PTX 的 .reg .f32 %f<100> 声明一组虚拟编号，不能据此认定每线程同时需要 100 个硬件寄存器。
         * 同一份 PTX 在 T400 上的独立对照中，不指定上限、上限 32、上限 24 分别用了 45、30、24 个寄存器。
         * 三个版本每个 SM 都最多驻留 1 个这样的块。每块已有 1024 个线程，达到这张卡每个 SM 的线程上限。
         * 把上限设成 16 时编译日志提示调到 24。限制过紧还可能产生溢出访存，性能须另外测量。
         */
        jitOptions[2]   = CU_JIT_MAX_REGISTERS;
        int jitRegCount = 32;
        jitOptVals[2]   = (void *)(size_t)jitRegCount;

        // compile with set parameters
        printf("> Compiling CUDA module\n");

        /*
         * 64 位 Linux 定义 __LP64__，选中长度 26489 字节的数组，含末尾的 0。前三个字节 09 2e 76 对应制表符、点和 v。
         * 驱动接收的是整段 PTX 文本。与 vectorAdd_nvrtc 对照，这里从 PTX 开始，不再调用 NVRTC 编译 CUDA C++。
         * cuModuleLoadData 和 cuModuleLoadDataEx 都能接受 PTX。Ex 多出下面三项编译选项相关的参数。
         *
         * 读取文件时留意两个版本。extras 中可读 PTX 的 .target 是 sm_20，原数组内是 sm_10，还含旧的 .file 信息。
         * 对照过本次入口的指令，正文相同。JIT 为当前 GPU 生成了 sm_75 机器码，也可能复用驱动缓存。
         * 编译成功后的模块通过 &g_cuModule 返回。SASS 是机器指令的汇编表示，见同目录 sm75 下的记录。
         */
#if defined(_WIN64) || defined(__LP64__)
        status = cuModuleLoadDataEx(
            &g_cuModule, matrixMul_kernel_64_ptxdump, jitNumOptions, jitOptions, (void **)jitOptVals);
#else
        status = cuModuleLoadDataEx(
            &g_cuModule, matrixMul_kernel_32_ptxdump, jitNumOptions, jitOptions, (void **)jitOptVals);
#endif

        // 本次信息日志为空，加载成功。应根据 status 判断加载结果。实际工程打印字符串前还要确保缓冲区已正确终止。
        printf("> PTX JIT log:\n%s\n", jitLogBuffer);

        // 这里只释放选项表和日志的主机内存。PTX 数组有静态存储期，已加载的模块由 cuModuleUnload 管理。
        delete[] jitOptions;
        delete[] jitOptVals;
        delete[] jitLogBuffer;
    }

    if (CUDA_SUCCESS != status) {
        printf("Error while compiling PTX\n");
        cuCtxDestroy(g_cuContext);
        exit(EXIT_FAILURE);
    }

    // retrieve CUDA function from the compiled module
    /*
     * 第一层找的是 CPU 动态库里的函数地址，这一层找的是 CUDA 模块里的 GPU 核函数入口。
     * 矩阵尺寸参数在 main 中声明为 int，所选名字末尾的 32bit 对应这里的两个 32 位宽度参数。
     *   文件名 _64.ptx      C、A、B 三个设备地址都是 .u64。
     *   入口名 bs32         线程块为 32 × 32。
     *   入口名 _32bit       wA、wB 是 .s32。矩阵元素始终是 .f32。
     * 函数名必须与 PTX 的 .entry 精确对应。只取得句柄时，尚未执行任何点积。
     */
    status = cuModuleGetFunction(
        &cuFunction, g_cuModule, (block_size == 16) ? "matrixMul_bs16_32bit" : "matrixMul_bs32_32bit");

    if (CUDA_SUCCESS != status) {
        cuModuleUnload(g_cuModule);
        cuCtxDestroy(g_cuContext);
        exit(EXIT_FAILURE);
    }

    // 把句柄写回 main 中的 matrixMul。离开 initCUDA 后，模块和上下文仍有效，可以用该句柄提交计算。
    *pMatrixMul = cuFunction;
    return CUDA_SUCCESS;
}


////////////////////////////////////////////////////////////////////////////////
// Entry point
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    printf("[ %s ]\n", sSDKsample);

    // initialize CUDA
    CUfunction matrixMul  = NULL;
    int        block_size = 0;
    // 阅读入口。第一次读到这里就进入上面的 initCUDA，返回时 matrixMul 指向 bs32_32bit 入口，block_size 为 32。
    checkCudaErrors(initCUDA(argc, argv, &matrixMul, &block_size));

    // set seed for rand()
    // 让同一 C 库下的输入序列可以重复。不同平台的 rand 实现可能不同，下面的数值是本机这次运行的记录。
    srand(2006);

    // allocate host memory for matrices A and B
    // 对照 matrixMul.h。A 为 192 行 × 128 列，B 为 128 行 × 128 列。
    // size_A = 24576，mem_size_A = 98304 字节。size_B = 16384，mem_size_B = 65536 字节。
    size_t size_A     = WA * HA;
    size_t mem_size_A = sizeof(float) * size_A;
    size_t size_B     = WB * HB;
    size_t mem_size_B = sizeof(float) * size_B;

    float *h_A = (float *)malloc(mem_size_A);
    float *h_B = (float *)malloc(mem_size_B);

    // initialize host memory
    // 先生成全部 A，再接着生成 B。第二轮 k = 5 时，目标线程需要的 A[5029] 约为 0.843488455，
    // B[4771] 约为 0.726605535。两个值分别来自同块的线程 (5, 7) 和 (3, 5)。
    randomInit(h_A, size_A);
    randomInit(h_B, size_B);

    // allocate device memory
    // h_A、h_B 是 CPU 可以解引用的指针。cuMemAlloc 把设备地址分别写进 d_A、d_B，再把输入从主机拷入显存。
    CUdeviceptr d_A;
    checkCudaErrors(cuMemAlloc(&d_A, mem_size_A));
    CUdeviceptr d_B;
    checkCudaErrors(cuMemAlloc(&d_B, mem_size_B));

    // copy host memory to device
    checkCudaErrors(cuMemcpyHtoD(d_A, h_A, mem_size_A));
    checkCudaErrors(cuMemcpyHtoD(d_B, h_B, mem_size_B));

    // allocate device memory for result
    // C 为 192 × 128，共 24576 个 float。核函数内把每个线程自己的累加器清零，最终覆盖它负责的那一项。
    size_t size_C     = WC * HC;
    size_t mem_size_C = sizeof(float) * size_C;

    CUdeviceptr d_C;
    checkCudaErrors(cuMemAlloc(&d_C, mem_size_C));

    // allocate mem for the result on host side
    float *h_C = (float *)malloc(mem_size_C);

// 本地头文件把 API 版本定义为 5000，预处理时保留下方的 cuLaunchKernel 分支。
#if __CUDA_API_VERSION >= 4000
    {
        // This is the new CUDA 4.0 API for Kernel Parameter passing and Kernel Launching (simpler method)
        /*
         * args 的顺序要和 PTX 的五个 .param 一致。驱动从这些主机地址读出值，传给 GPU。
         * 本次 cuFuncGetParamInfo 查得的布局如下，偏移量和长度都以字节计。
         *           d_C   d_A   d_B   wA   wB
         *   偏移      0     8    16   24   28
         *   长度      8     8     8    4    4
         * 合计 32 字节。上一例用两个 size_t，共 40 字节。地址位宽相同，仍要核对最后两个参数类型。
         */
        int   Matrix_Width_A = WA;
        int   Matrix_Width_B = WB;
        void *args[5]        = {&d_C, &d_A, &d_B, &Matrix_Width_A, &Matrix_Width_B};

        /*
         * 对应本次 grid = (4, 6, 1)，block = (32, 32, 1)，共 24 块，每块 1024 个线程。
         * 两个 1 后的启动配置还包括 0 字节额外动态共享内存、默认流、参数数组和空的 extra。
         * PTX 已静态声明 As、Bs 各 4096 字节。T400 上每个 SM 同时最多驻留一个这样的块，全卡有 6 个 SM。
         * 核函数由 GPU 调度。CPU 提交成功后会继续到下方的 cuCtxSynchronize。
         */
        checkCudaErrors(cuLaunchKernel(
            matrixMul, (WC / block_size), (HC / block_size), 1, block_size, block_size, 1, 0, NULL, args, NULL));
    }
#else // __CUDA_API_VERSION <= 3020
    {
        // This is the older CUDA Driver API for Kernel Parameter passing and Kernel Launching
        // 旧接口演示。按字节填写参数区，先写三个设备地址，再写两个 int，offset 始终指向下一项。
        // 这段由预处理器排除，本次没有运行。与 vectorAddDrv 的 extra 参数缓冲区可以对照阅读。
        int offset = 0;
        {
            // setup execution parameters
            checkCudaErrors(cuParamSetv(matrixMul, offset, &d_C, sizeof(d_C)));
            offset += sizeof(d_C);

            checkCudaErrors(cuParamSetv(matrixMul, offset, &d_A, sizeof(d_A)));
            offset += sizeof(d_A);

            checkCudaErrors(cuParamSetv(matrixMul, offset, &d_B, sizeof(d_B)));
            offset += sizeof(d_B);
        }

        int Matrix_Width_A = WA;
        int Matrix_Width_B = WB;

        checkCudaErrors(cuParamSeti(matrixMul, offset, Matrix_Width_A));
        offset += sizeof(Matrix_Width_A);

        checkCudaErrors(cuParamSeti(matrixMul, offset, Matrix_Width_B));
        offset += sizeof(Matrix_Width_B);

        // 把参数区总长度、块形状和动态共享内存用量分开设置，最后用 cuLaunchGrid 提交。
        // 这一支另申请两张表大小的动态内存，当前选中的新接口分支传的是 0。
        checkCudaErrors(cuParamSetSize(matrixMul, offset));
        checkCudaErrors(cuFuncSetBlockShape(matrixMul, block_size, block_size, 1));
        checkCudaErrors(cuFuncSetSharedSize(matrixMul, 2 * block_size * block_size * sizeof(float)));

        // set execution configuration for the CUDA kernel
        checkCudaErrors(cuLaunchGrid(matrixMul, WC / block_size, HC / block_size));
    }
#endif

    // 调用它的 CPU 线程等待当前上下文此前提交的工作完成，也能在这里发现异步执行错误。
    // 它与核函数内部两次 bar.sync 的范围不同，后者只协调同一线程块中的线程。
    checkCudaErrors(cuCtxSynchronize());

    // copy result from device to host
    // 把 C 拷回 h_C。成功返回时 CPU 才从这个主机数组读结果，目标元素是 h_C[39 × 128 + 35] 即 h_C[5027]。
    checkCudaErrors(cuMemcpyDtoH((void *)h_C, d_C, mem_size_C));

    // compute reference solution
    float *reference = (float *)malloc(mem_size_C);
    // 跳到 matrixMul_gold.cpp 的三层循环。输入为随机矩阵，需要重新求每个点积。CPU 使用 double 累加再转 float。
    computeGold(reference, h_A, h_B, HA, WA, WB);

    // check result
    // 对所有输出的差值先平方再求平均，正负误差不会相互抵消。这里没有开平方，也没有逐个元素设阈值。
    // 本次 h_C[5027] 和 reference[5027] 都约为 26.44959259，全部元素的均方误差约为 2.73 × 10^-11。
    float diff = 0.0f;

    for (unsigned int i = 0; i < size_C; i++) {
        float tmp = reference[i] - h_C[i];
        diff += tmp * tmp;
    }

    int res = (diff / (float)size_C < 1e-6f);

    // clean up memory
    // 计算和回读都已经结束。主机数组配对 free，设备数组配对 cuMemFree。
    // 先卸载模块再销毁上下文，之后 matrixMul 句柄不再可用。CPU 侧动态库句柄的生命周期另见 cuda_drvapi_dynlink.c。
    free(h_A);
    free(h_B);
    free(h_C);
    free(reference);
    checkCudaErrors(cuMemFree(d_A));
    checkCudaErrors(cuMemFree(d_B));
    checkCudaErrors(cuMemFree(d_C));
    checkCudaErrors(cuModuleUnload(g_cuModule));
    checkCudaErrors(cuCtxDestroy(g_cuContext));

    printf("Test run %s\n", (1 == res) ? "success!" : "failed!");

    exit((1 == res) ? EXIT_SUCCESS : EXIT_FAILURE);
}

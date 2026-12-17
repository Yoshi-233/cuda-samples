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
 * vector addition. It loads a cuda fatbinary and runs vector addition kernel.
 * Uses both Driver and Runtime CUDA APIs for different purposes.
 */

/*
 * 阅读顺序建议先看 CMakeLists.txt 中的两个产物，再顺着 main 走一遍。
 *   1. CPU 主程序 simpleDrvRuntime 选择设备、创建上下文，读入 vectorAdd_kernel64.fatbin。
 *   2. 用 Driver API 取得 VecAdd_kernel 的句柄，用 Runtime API 为 A、B、C 各分配一对主机和设备数组。
 *   3. 在同一条流中排入两次拷入、一次核函数启动和一次拷回。到 cuLaunchKernel 时跳到
 *      vectorAdd_kernel.cu 看一个线程做的加法，再回到这里看 CPU 何时可以读 h_C。
 *
 * 这里的两套 API 都由 CPU 调用。Linux 下可以从库名理解它们的分工。
 *   <cuda_runtime.h> 里的 cuda* 接口主要由 libcudart.so 提供，这里用它管理内存和流。
 *   <cuda.h> 里的 cu* 接口由用户态驱动库 libcuda.so 提供，可以显式操作上下文、模块和函数。
 * Runtime 在驱动之上提供更高层的接口。Linux ioctl 是用户态与内核驱动通信的一种系统调用。
 * 一个 cuLaunchKernel 调用与底层 ioctl 没有一一对应关系。
 * 实际项目如何选 API、NVRTC 与游戏着色器编译有什么联系，见 notes/knowledge.md 的“Runtime 与 Driver 混用”。
 */

// Includes
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <iostream>
#include <stdio.h>
#include <string.h>

// includes, project
#include <helper_cuda.h>
#include <helper_functions.h>

// includes, CUDA
#include <builtin_types.h>

using namespace std;

// 这个名字要与 CMake 中 nvcc -fatbin 的输出一致。主程序运行时会打开这个独立文件。
#ifndef FATBIN_FILE
#define FATBIN_FILE "vectorAdd_kernel64.fatbin"
#endif

// Variables
// h_A、h_B、h_C 指向 CPU 可读写的锁页内存。d_A、d_B、d_C 这三个变量也定义在 CPU 端，
// 但 cudaMalloc 填进它们的是 GPU 上各数组的首地址。后文传参要区分 d_A 和 &d_A。
float *h_A;
float *h_B;
float *h_C;
float *d_A;
float *d_B;
float *d_C;

// Functions
int  CleanupNoFailure(CUcontext &cuContext);
void RandomInit(float *, int);
bool findModulePath(const char *, string &, char **, ostringstream &);

// Driver API 返回 CUresult，成功值 CUDA_SUCCESS 等于 0。这里遇到非零值就打印出错位置并退出。
// Runtime API 返回 cudaError_t，本例用 Common/helper_cuda.h 的 checkCudaErrors 检查它。
static void check(CUresult result, char const *const func, const char *const file, int const line)
{
    if (result) {
        fprintf(stderr, "CUDA error at %s:%d code=%d \"%s\" \n", file, line, static_cast<unsigned int>(result), func);
        exit(EXIT_FAILURE);
    }
}

// 例如 checkCudaDrvErrors(cuInit(0)) 中，(val) 执行一次 cuInit(0)，#val 生成文本 "cuInit(0)"。
// __FILE__ 和 __LINE__ 记录宏的调用位置，出错时能定位到具体的 API 和行号。
#define checkCudaDrvErrors(val) check((val), #val, __FILE__, __LINE__)

// Host code
int main(int argc, char **argv)
{
    printf("simpleDrvRuntime..\n");
    // 每个向量有 50000 个 float，各占 50000 × 4 = 200000 字节。下面的 size 是单个向量的字节数。
    int               N = 50000, devID = 0;
    size_t            size = N * sizeof(float);
    // CUdevice 标识选中的 GPU。CUcontext 管理本次使用的设备资源。CUmodule 代表加载的设备代码，
    // CUfunction 是其中一个核函数的句柄，CPU 通过它提交任务，不能像普通 C++ 函数那样直接调用。
    CUdevice          cuDevice;
    CUfunction        vecAdd_kernel;
    CUmodule          cuModule = 0;
    CUcontext         cuContext;
    CUctxCreateParams ctxCreateParams = {};

    // Initialize
    // cuInit 的 0 是保留的 flags。选择第几块 GPU 要看下一步 findCudaDevice 的返回值。
    checkCudaDrvErrors(cuInit(0));

    // 这里已经用到了 Runtime。Common/helper_cuda.h 中的 findCudaDevice 会调用 cudaSetDevice。
    // 在本例的 CUDA 13.2 环境里，函数返回后当前 CPU 线程就关联了所选 GPU 的主上下文（primary context）。
    cuDevice = findCudaDevice(argc, (const char **)argv);
    // Create context
    /*
     * 在同一块 GPU 上新建一个上下文。&cuContext 接收句柄，ctxCreateParams 用 {} 零初始化，
     * 第三个参数 0 使用默认标志，最后一个参数指定设备。创建成功后，新上下文位于当前线程的栈顶。
     *
     * 这是两套 API 能一起工作的关键。后面的 cuModuleLoadData 在这个上下文中加载模块，
     * cudaMalloc 和 cudaStreamCreateWithFlags 也使用当前上下文，因而启动时可以把它们交给
     * cuLaunchKernel。即便设备号相同，换了上下文也要重新核对指针能否访问、句柄归谁管理。
     * 混用两套 API 本身不要求创建第二个上下文，直接在已有的主上下文中加载模块也可以。
     */
    checkCudaDrvErrors(cuCtxCreate(&cuContext, &ctxCreateParams, 0, cuDevice));

    // first search for the module path before we load the results
    // findModulePath 在文件末尾。module_path 接收路径，fatbin 接收整份二进制内容。
    string        module_path;
    ostringstream fatbin;

    if (!findModulePath(FATBIN_FILE, module_path, argv, fatbin)) {
        exit(EXIT_FAILURE);
    }
    else {
        printf("> initCUDA loading module: <%s>\n", module_path.c_str());
    }

    // 找到路径后还要确认读到了内容。size() 统计全部字节，二进制数据中间出现 0 也会计入。
    if (!fatbin.str().size()) {
        printf("fatbin file empty. exiting..\n");
        exit(EXIT_FAILURE);
    }

    // Create module from binary file (FATBIN)
    /*
     * 类比 Linux 插件的 dlopen 和 dlsym，先加载模块，再按名字查入口。
     * cuModuleLoadData 的第二个参数指向 CPU 内存中的设备代码，直接传文件名可用 cuModuleLoad。
     * str() 返回的临时 string 在本次调用结束前一直有效。驱动按镜像格式解析其中的二进制内容。
     *
     * 本例在构建时已经用 nvcc 生成了 fatbin。以 code=sm_75 为例，T400 能直接用包里的 CUBIN。
     * 若加载的是 PTX，驱动还需要为目标 GPU 生成机器码，或复用已有的编译缓存。
     * 运行时从 CUDA C++ 源码开始编译则可以用 NVRTC，见同级目录 vectorAdd_nvrtc。
     */
    checkCudaDrvErrors(cuModuleLoadData(&cuModule, fatbin.str().c_str()));

    // Get function handle from module
    // 第三个参数是大小写敏感的导出名，对照 vectorAdd_kernel.cu 的 extern "C" 声明。
    // 第一个参数接收查到的句柄。变量 vecAdd_kernel 首字母小写，字符串 "VecAdd_kernel" 要与导出名一致。
    checkCudaDrvErrors(cuModuleGetFunction(&vecAdd_kernel, cuModule, "VecAdd_kernel"));

    // Allocate input vectors h_A and h_B in host memory
    // cudaMallocHost 分配锁页内存，便于后面的异步传输。h_C 用来接收计算结果，三者都用 cudaFreeHost 释放。
    checkCudaErrors(cudaMallocHost(&h_A, size));
    checkCudaErrors(cudaMallocHost(&h_B, size));
    checkCudaErrors(cudaMallocHost(&h_C, size));

    // Initialize input vectors
    // CPU 只填 A 和 B。每个有效的 GPU 线程会完整写入一个 C[i]，无需预先给 C 清零。
    RandomInit(h_A, N);
    RandomInit(h_B, N);

    // Allocate vectors in device memory
    // cudaMalloc 通过 &d_A 写回设备地址。此时只是分配了空间，稍后的 cudaMemcpyAsync 才填入输入数据。
    checkCudaErrors(cudaMalloc((void **)(&d_A), size));
    checkCudaErrors(cudaMalloc((void **)(&d_B), size));
    checkCudaErrors(cudaMalloc((void **)(&d_C), size));

    // cudaStream_t 和 Driver API 的 CUstream 可以互用。NonBlocking 取消与传统默认流的隐式同步，
    // 同一条 stream 中各项操作仍按提交顺序执行。CPU 可以在拷贝尚未完成时继续提交后面的工作。
    cudaStream_t stream;
    checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    // Copy vectors from host memory to device memory
    checkCudaErrors(cudaMemcpyAsync(d_A, h_A, size, cudaMemcpyHostToDevice, stream));
    checkCudaErrors(cudaMemcpyAsync(d_B, h_B, size, cudaMemcpyHostToDevice, stream));

    // 向上取整得到 196 个块。前 195 个块处理 49920 个元素，最后一块还要处理 80 个。
    int threadsPerBlock = 256;
    int blocksPerGrid   = (N + threadsPerBlock - 1) / threadsPerBlock;

    /*
     * 为什么给 d_A 再加一层 &？cuLaunchKernel 的 kernelParams 要求每一项都指向
     * “存放实参值的主机内存”。驱动按核函数签名，从这些位置取出相应字节，作为参数传给 GPU。
     *
     *   args 的元素    从该地址读取的值       VecAdd_kernel 收到的形参      本次 64 位环境中的参数偏移和大小
     *   [0] = &d_A     A 的设备首地址         const float *A                偏移  0，8 字节
     *   [1] = &d_B     B 的设备首地址         const float *B                偏移  8，8 字节
     *   [2] = &d_C     C 的设备首地址         float *C                      偏移 16，8 字节
     *   [3] = &N       整数 50000             int N                         偏移 24，4 字节
     *
     * 这些偏移来自 cuFuncGetParamInfo 查询的核函数参数布局。主机上的 args 数组本身有四个
     * void *，在这里每项都占 8 字节。传给核函数的最后一个参数却只取出一个 4 字节的 int。
     * cudaMalloc(&d_A, ...) 借这个地址写回指针，cuLaunchKernel 则从同一个地址读出指针。
     * A 的 200000 字节数组数据已经交给上面的 cudaMemcpyAsync 搬运，启动时只需传指针值。
     */
    void *args[] = {&d_A, &d_B, &d_C, &N};

    // Launch the CUDA kernel
    /*
     * 如果在能直接看到核函数声明且已链接设备代码的 .cu 文件里写，下面这次启动相当于
     *     VecAdd_kernel<<<196, 256, 0, stream>>>(d_A, d_B, d_C, N)
     * 这里的 .cpp 拿到的是运行时查出来的 CUfunction，所以把各项启动参数依次传给驱动。
     *   vecAdd_kernel            由 cuModuleGetFunction 查到的入口
     *   blocksPerGrid, 1, 1      网格为 (196, 1, 1)，单位是块
     *   threadsPerBlock, 1, 1    每块为 (256, 1, 1)，单位是线程
     *   0, stream                每块额外动态共享内存为 0 字节，排到两次拷入所在的流
     *   args, NULL               选用上面的参数指针数组，另一种整块打包的传参方式 extra 留空
     * 启动调用成功返回时，GPU 可能还在执行前面的拷贝。此时 CPU 仍可继续排入下面的拷回操作。
     */
    checkCudaDrvErrors(
        cuLaunchKernel(vecAdd_kernel, blocksPerGrid, 1, 1, threadsPerBlock, 1, 1, 0, stream, args, NULL));

    // Copy result from device memory to host memory
    // h_C contains the result in host memory
    // 同一条流保证 h_A → d_A、h_B → d_B、VecAdd_kernel、d_C → h_C 按此顺序执行。
    // 中间切换 API 无需额外插入事件。最后由当前 CPU 线程等待这条流，等拷回完成后再读 h_C。
    checkCudaErrors(cudaMemcpyAsync(h_C, d_C, size, cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));
    // Verify result
    // CPU 从下标 0 逐个复算。绝对误差超过 1e-7f 时停在第一个出错的下标，全部通过才有 i == N。
    int i;

    for (i = 0; i < N; ++i) {
        float sum = h_A[i] + h_B[i];

        if (fabs(h_C[i] - sum) > 1e-7f) {
            break;
        }
    }

    // 流同步后核函数已执行完。卸载模块会使从中取得的 vecAdd_kernel 句柄失效。
    checkCudaDrvErrors(cuModuleUnload(cuModule));
    CleanupNoFailure(cuContext);
    printf("%s\n", (i == N) ? "Result = PASS" : "Result = FAIL");

    exit((i == N) ? EXIT_SUCCESS : EXIT_FAILURE);
}

int CleanupNoFailure(CUcontext &cuContext)
{
    // Free device memory
    // 趁创建它们的上下文仍是当前上下文，先释放三个 cudaMalloc 分配的设备数组。
    checkCudaErrors(cudaFree(d_A));
    checkCudaErrors(cudaFree(d_B));
    checkCudaErrors(cudaFree(d_C));

    // Free host memory
    // 与 cudaMallocHost 配对，释放的是 CPU 端的锁页内存。
    if (h_A) {
        checkCudaErrors(cudaFreeHost(h_A));
    }

    if (h_B) {
        checkCudaErrors(cudaFreeHost(h_B));
    }

    if (h_C) {
        checkCudaErrors(cudaFreeHost(h_C));
    }

    // 本例没有单独调用 cudaStreamDestroy。销毁这个自建上下文时，它拥有的流也随之释放，
    // 当前 CPU 线程恢复到之前的主上下文。若复用已有上下文，应在用完流后显式销毁自己的流，
    // 并把上下文的生命周期留给所有者管理。
    checkCudaDrvErrors(cuCtxDestroy(cuContext));

    return EXIT_SUCCESS;
}
// Allocates an array with random float entries.
void RandomInit(float *data, int n)
{
    for (int i = 0; i < n; ++i) {
        data[i] = rand() / (float)RAND_MAX;
    }
}

bool inline findModulePath(const char *module_file, string &module_path, char **argv, ostringstream &ostrm)
{
    // sdkFindFilePath 从预设的相对路径中查找，先试当前工作目录的 "./"。argv[0] 用于提取程序名。
    // 若构建在 build/simpleDrvRuntime 下，从仓库根目录执行 (cd build/simpleDrvRuntime && ./simpleDrvRuntime)。
    char *actual_path = sdkFindFilePath(module_file, argv[0]);

    if (actual_path) {
        // Common/helper_string.h 用 malloc 分配了路径。赋给 string 会复制文字，原样例在这里
        // 没有释放 actual_path。把这个函数用于反复加载时，应在复制后调用 free(actual_path)。
        module_path = actual_path;
    }
    else {
        printf("> findModulePath file not found: <%s> \n", module_file);
        return false;
    }

    if (module_path.empty()) {
        printf("> findModulePath could not find file: <%s> \n", module_file);
        return false;
    }
    else {
        printf("> findModulePath found file at <%s>\n", module_path.c_str());
        // rfind 只检查路径里是否出现 "fatbin"。ios::binary 按二进制打开，rdbuf() 让 ostrm
        // 接收文件的全部内容。ostrm 引用的就是 main 里的 fatbin，文件关闭后仍能用这些字节加载模块。
        if (module_path.rfind("fatbin") != string::npos) {
            ifstream fileIn(module_path.c_str(), ios::binary);
            ostrm << fileIn.rdbuf();
        }
        return true;
    }
}

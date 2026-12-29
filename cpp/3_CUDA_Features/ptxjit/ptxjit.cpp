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
 * This sample uses the Driver API to just-in-time compile (JIT) a Kernel from
 * PTX code. Additionally, this sample demonstrates the seamless
 * interoperability capability of CUDA runtime Runtime and CUDA Driver API
 * calls. This sample requires Compute Capability 2.0 and higher.
 *
 */

// 阅读顺序见同目录 ptxjit.html。先读 ptxjit_kernel.cu 的两行计算，再看 CMakeLists.txt 的 -ptx。
// 【3】main 准备数据和上下文 → 【4】ptxJIT 读 PTX、链接并取入口 → 【5】回到 main 启动、拷回、校验。
// 本例与 vectorAdd_nvrtc 的分界在于输入。那里运行时还要编译 CUDA C++，这里构建时已经得到 PTX。
// PTX 是虚拟指令集的文本。驱动对它做即时编译和链接，得到面向目标 GPU 的 cubin 二进制映像。
// 用 nvdisasm 反汇编这份 cubin 能看到 SASS。程序实际加载的是二进制映像，无须先生成汇编清单。
// System includes
#include <iostream>
#include <math.h>
#include <stdio.h>
#include <string.h>

// CUDA driver & runtime
#include <cuda.h>
#include <cuda_runtime.h>

// helper functions and utilities to work with CUDA
#define CUDA_DRIVER_API
#include <helper_cuda.h>
#include <helper_cuda_drvapi.h>
#include <helper_functions.h> // helper for shared that are common to CUDA Samples

// 文件名里的 64 对应这里的主机编译条件。它既不代表 GPU 的计算能力，也不代表每块的线程数。
#if defined(_WIN64) || defined(__LP64__)
#define PTX_FILE "ptxjit_kernel64.ptx"
#else
#define PTX_FILE "ptxjit_kernel32.ptx"
#endif

const char *sSDKname = "PTX Just In Time (JIT) Compilation (no-qatest)";

// 【4.2】module_file 是文件名，argv[0] 提供查找线索。两个引用分别把路径和文件内容传回 ptxJIT。
// 找不到路径时返回 false。这里判断了路径，实际工程还应核对打开、定位、读取是否成功。
bool inline findModulePath(const char *module_file, std::string &module_path, char **argv, std::string &ptx_source)
{
    // Common/helper_string.h 里的 sdkFindFilePath 会尝试多个目录。调试时先核对下方打印的实际路径，
    // 尤其注意旧构建目录中有同名 PTX 的情况。助手用 malloc 复制路径，调用者复制完应 free(actual_path)。
    // 本例把路径复制到 string 后没有释放这份原始路径。它与下文读取文件用的 buf 是两次独立分配。
    char *actual_path = sdkFindFilePath(module_file, argv[0]);

    if (actual_path) {
        module_path = actual_path;
    }
    else {
        printf("> findModulePath file not found: <%s> \n", module_file);
        return false;
    }

    if (module_path.empty()) {
        printf("> findModulePath file not found: <%s> \n", module_file);
        return false;
    }
    else {
        printf("> findModulePath <%s>\n", module_path.c_str());

        // rfind 这里只判断路径中能找到 ".ptx"。本例传入的文件名固定，随后把其中的 PTX 当文本读取。
        if (module_path.rfind(".ptx") != std::string::npos) {
            FILE *fp = fopen(module_path.c_str(), "rb");
            // 先移到文件末尾，ftell 得到字节数。再回到开头，fread 只读文件本身的字节。
            // 这次 PTX 文件有 592 字节，buf 留 593 字节，合法下标为 0～592。
            fseek(fp, 0, SEEK_END);
            int   file_size = ftell(fp);
            char *buf       = new char[file_size + 1];
            fseek(fp, 0, SEEK_SET);
            fread(buf, sizeof(char), file_size, fp);
            fclose(fp);
            // 下标 592 放结束符，前 592 字节是正文。赋给 std::string 时已复制文本，随后可以释放 buf。
            // 稍后 ptx_source.c_str() 返回 string 自己持有的以空字符结尾的内容。
            buf[file_size] = '\0';
            ptx_source     = buf;
            delete[] buf;
        }

        return true;
    }
}

// 【4】main 把三个句柄变量的地址传进来。phModule 指向 hModule，phKernel 指向 hKernel，
// lState 指向 main 里的链接状态变量。驱动的 CUresult 表示成败，句柄通过输出参数写回。
// 函数返回时只继续使用前两个句柄。链接状态会在这里销毁，main 里留下的旧值不能再使用。
void ptxJIT(int argc, char **argv, CUmodule *phModule, CUfunction *phKernel, CUlinkState *lState)
{
    // 【4.1】options[i] 指定选项，optionVals[i] 给出同一项的值或输出地址。6 是选项对数。
    // 先按各选项的约定区分数值和地址，别看到 void* 就一律取地址。日志与计时的存储都在 CPU 端，
    // 其生命周期覆盖整个链接过程。cuOut 另有所有者，等 cuLinkComplete 返回才有可读的映像。
    CUjit_option options[6];
    void        *optionVals[6];
    float        walltime;
    char         error_log[8192], info_log[8192];
    unsigned int logSize = 8192;
    void        *cuOut;
    size_t       outSize;
    int          myErr = 0;
    std::string  module_path, ptx_source;

    // Setup linker options
    // Return walltime from JIT compilation
    // 第 0 项给出 float 变量的地址，接收 JIT 编译与链接耗时，单位为毫秒。GPU 核函数此时尚未启动。
    options[0]    = CU_JIT_WALL_TIME;
    optionVals[0] = (void *)&walltime;
    // Pass a buffer for info messages
    // 第 1、3 项分别传普通日志和错误日志的首地址。第 2、4 项填各自的容量，单位为字节。
    // 例如 info_log 指向可写缓冲区，(void *)(long)logSize 把整数 8192 放进选项槽位，不能解引用它。
    options[1]    = CU_JIT_INFO_LOG_BUFFER;
    optionVals[1] = (void *)info_log;
    // Pass the size of the info buffer
    options[2]    = CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES;
    optionVals[2] = (void *)(long)logSize;
    // Pass a buffer for error message
    options[3]    = CU_JIT_ERROR_LOG_BUFFER;
    optionVals[3] = (void *)error_log;
    // Pass the size of the error buffer
    options[4]    = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES;
    optionVals[4] = (void *)(long)logSize;
    // Make the linker verbose
    // 第 5 项传值 1 开启详细日志，用来核对目标架构、每线程寄存器用量和 spill 等编译信息。
    options[5]    = CU_JIT_LOG_VERBOSE;
    optionVals[5] = (void *)1;

    // Create a pending linker invocation
    // 创建一次待完成的链接操作。lState 已是输出地址，后续用 *lState 取出刚写入的句柄。
    // 这里没有另传 CU_JIT_TARGET，默认按当前 CUDA 上下文选择目标。PTX 的版本和目标也要受驱动支持。
    checkCudaErrors(cuLinkCreate(6, options, optionVals, lState));

    // first search for the module path before we load the results
    // 拿到的是路径字符串和 PTX 正文。下面传给驱动的是正文，路径只用于查找和打印。
    if (!findModulePath(PTX_FILE, module_path, argv, ptx_source)) {
        printf("> findModulePath could not find <ptxjit_kernel> ptx\n");
        exit(EXIT_FAILURE);
    }
    else {
        printf("> initCUDA loading module: <%s>\n", module_path.c_str());
    }

    // Load the PTX from the ptx file
    printf("Loading ptxjit_kernel[] program\n");
    // 【4.3】向这次链接添加一份输入。CU_JIT_INPUT_PTX 告诉驱动按 PTX 解析，链接多个输入可多次调用。
    // PTX 输入要求包含结尾的空字符。strlen 不计它，所以长度是 592 + 1 = 593 字节。
    // 后四个 0 依次表示无可选输入名称、无本输入专属选项、无选项数组、无值数组。
    // cuLinkAddData 返回后无需继续为驱动保留输入缓冲区。这里的 string 会在函数退出时自动销毁。
    myErr = cuLinkAddData(
        *lState, CU_JIT_INPUT_PTX, (void *)ptx_source.c_str(), strlen(ptx_source.c_str()) + 1, 0, 0, 0, 0);

    // 这里保存并检查返回码，失败时打印上面配置的 error_log。原例打印后仍会尝试完成链接，
    // 排查时先看第一条错误，避免把后续找不到入口也当成新的根因。
    if (myErr != CUDA_SUCCESS) {
        // Errors will be put in error_log, per CU_JIT_ERROR_LOG_BUFFER option
        // above.
        fprintf(stderr, "PTX Linker Error:\n%s\n", error_log);
    }

    // Complete the linker step
    // 【4.4】完成链接。&cuOut 接收 CPU 可访问的 cubin 首地址，&outSize 接收映像的字节数。
    // 本次在 T400 上用临时副本测得 3240 字节，其中还包含符号和元数据，不能按指令条数换算。
    // 要做离线反汇编，可在此处把 cuOut 所指的 outSize 字节另存成文件，务必在 cuLinkDestroy 之前完成。
    checkCudaErrors(cuLinkComplete(*lState, &cuOut, &outSize));

    // Linker walltime and info_log were requested in options above.
    // 本次原例打印 walltime = 0.000000 ms，同一份日志里的 ptxas Compile time = 1.869 ms。
    // 不要据此断言编译零开销。要测 myKernel 的执行时间，应该在后面的启动位置单独计时。
    printf("CUDA Link Completed in %fms. Linker Output:\n%s\n", walltime, info_log);

    // Load resulting cuBin into module
    // 【4.5】可以类比 dlopen。把有效的 cubin 加载到当前 CUDA 上下文的模块里，句柄写到 *phModule。
    // 输入是内存中的映像，故无需临时文件。加载成功后模块有自己的生命周期。此处尚未执行 myKernel。
    checkCudaErrors(cuModuleLoadData(phModule, cuOut));

    // Locate the kernel entry poin
    // 类似 dlsym，按导出名查找入口。返回的 CUfunction 属于这个模块，交给 cuLaunchKernel 启动。
    // 它不能当普通 CPU 函数指针直接调用。名字来自 ptxjit_kernel.cu 的 extern "C" 声明。
    checkCudaErrors(cuModuleGetFunction(phKernel, *phModule, "myKernel"));

    // Destroy the linker invocation
    // 链接状态拥有 cuOut。销毁状态后，cuOut 不可再读，也不要对它调用 free 或 cudaFree。
    // 这一步没有卸载 hModule。返回 main 后 hKernel 仍可用，直到 cuModuleUnload 所属模块。
    checkCudaErrors(cuLinkDestroy(*lState));
}

// 【3】从这里看主机部分。先解决数据和上下文，再进入上面的 ptxJIT，回来后才启动 GPU 工作。
int main(int argc, char **argv)
{
    // 一维网格 64 个块，每块 256 个线程。每线程写一个 int，总共 16384 项，每份数组占 65536 字节。
    // 这些长度来自本例的启动配置，和 PTX 文件大小、cubin 大小都没有关系。
    const unsigned int nThreads = 256;
    const unsigned int nBlocks  = 64;
    const size_t       memSize  = nThreads * nBlocks * sizeof(int);

    // 前三个是驱动管理的对象句柄。其后的 d_data、h_data 是两个主机变量，
    // 一个保存设备数组地址，一个保存主机数组地址。模块的卸载和数组的释放各自独立。
    CUmodule    hModule = 0;
    CUfunction  hKernel = 0;
    CUlinkState lState;
    int        *d_data = 0;
    int        *h_data = 0;

    int cuda_device = 0;

    printf("[%s] - Starting...\n", sSDKname);

    // Common/helper_cuda_drvapi.h 的这个助手初始化驱动并选出一个 CUdevice。
    // 注意返回的 dev 后文没有使用。多卡时不能只凭打印的设备号断定 Runtime 已切到该卡。
    // 要指定运行设备，还要确保调用 Runtime 和 Driver API 时当前设备、上下文与所选设备一致。
    CUdevice dev = findCudaDeviceDRV(argc, (const char **)argv);
    int      driverVersion;
    // 比较驱动所支持的 CUDA 版本和编译时的 CUDART_VERSION。低于后者时按本例规则跳过执行。
    // 这两个数字与 T400 的计算能力 7.5、PTX 文件的 .version 9.2 分属不同概念。
    cudaDriverGetVersion(&driverVersion);
    if (driverVersion < CUDART_VERSION) {
        printf("driverVersion = %d < CUDART_VERSION = %d \n"
               "Enhanced compatibility is not supported for this sample.. waving "
               "execution\n",
               driverVersion,
               CUDART_VERSION);
        exit(EXIT_WAIVED);
    }

    // Allocate memory on host and device (Runtime API)
    // NOTE: The runtime API will create the GPU Context implicitly here
    // 这行 malloc 只申请 CPU 端内存，得到 h_data。真正用到 GPU 上下文的是下面的 cudaMalloc。
    if ((h_data = (int *)malloc(memSize)) == NULL) {
        std::cerr << "Could not allocate host memory" << std::endl;
        exit(EXIT_FAILURE);
    }

    // Runtime 将设备地址写进 d_data。当前线程尚无 CUDA 上下文时，Runtime 可隐式使用当前设备的主上下文。
    // 此后驱动接口在同一上下文加载和启动模块，能直接使用这块设备内存，两个 API 之间无需再拷贝数据。
    checkCudaErrors(cudaMalloc(&d_data, memSize));

    // JIT Compile the Kernel from PTX and get the Handles (Driver API)
    // 跳到【4】。等这个普通 C++ 函数返回，hModule 和 hKernel 就能用于下面的启动流程。
    ptxJIT(argc, argv, &hModule, &hKernel, &lState);

    // Set the kernel parameters (Driver API)
    // 【5.1】构造时先写 block 再写 grid，调用 cuLaunchKernel 时参数顺序是先网格、后线程块。
    dim3 block(nThreads, 1, 1);
    dim3 grid(nBlocks, 1, 1);

    // 核函数只有一个参数 int *data，所以 args 只有一项。args[0] 指向主机变量 d_data 的存储位置。
    // 假设 d_data 的值为 0x10000000，驱动从 &d_data 处复制这 8 字节的指针值作为 64 位参数。
    // GPU 收到的是 data = 0x10000000，形参仍是 int*。数组里的 65536 字节没有随参数打包上传。
    // cudaMalloc(&d_data, ...) 是向该变量写入指针值，提交参数时则是从同一个位置读出指针值。
    void *args[1] = {&d_data};

    // Launch the kernel (Driver API_)
    // 依次是入口、网格 (64,1,1)、块 (256,1,1)、每块额外动态共享内存 0 字节、默认流、
    // 参数地址表 args 和空的 extra。这里选参数地址表，未使用 extra 的手工打包方式。
    // 启动成功只说明提交成功。下一行 CPU 打印消息时，GPU 不一定已经写完所有 data[tid]。
    checkCudaErrors(cuLaunchKernel(hKernel, grid.x, grid.y, grid.z, block.x, block.y, block.z, 0, NULL, args, NULL));
    std::cout << "CUDA kernel launched" << std::endl;

    // Copy the result back to the host
    // 【5.2】本例的核函数与拷贝按默认流顺序执行，设备到主机的这次同步拷贝返回后 CPU 才读 h_data。
    // 例如 block 2 的线程 6 写完 d_data[518]，拷回后 CPU 在 h_data[518] 处应读到 518。
    checkCudaErrors(cudaMemcpy(h_data, d_data, memSize, cudaMemcpyDeviceToHost));

    // Check the result
    bool dataGood = true;

    // 按下标逐一校验。发现第一处不相等就打印下标并停止循环。全部相等时不额外打印 PASS，
    // 最末行会返回 EXIT_SUCCESS。仅看到 CUDA kernel launched 还不能判断校验通过。
    for (unsigned int i = 0; dataGood && i < nBlocks * nThreads; i++) {
        if (h_data[i] != (int)i) {
            std::cerr << "Error at " << i << std::endl;
            dataGood = false;
        }
    }

    // Cleanup
    // 【5.3】两块数据按各自的分配接口配对释放。链接状态在 ptxJIT 内已经销毁，无需再次销毁。
    if (d_data) {
        checkCudaErrors(cudaFree(d_data));
        d_data = 0;
    }

    if (h_data) {
        free(h_data);
        h_data = 0;
    }

    // 此时已用完入口。卸载模块会使从它查到的 hKernel 一起失效，无需给 CUfunction 另配释放调用。
    if (hModule) {
        checkCudaErrors(cuModuleUnload(hModule));
        hModule = 0;
    }

    return dataGood ? EXIT_SUCCESS : EXIT_FAILURE;
}

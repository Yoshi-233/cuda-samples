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

#include <cstring>
#include <cuda.h>
#include <iostream>
#include <nvJitLink.h>
#include <nvrtc.h>

// 【读法】先找下方两段字符串里的 compute，再去 main 跟着 ltoIR1、ltoIR2 找到 nvJitLinkComplete。
// 两段源码分别编译，在链接时才一起优化。最后只启动一次 saxpy，每个线程负责一个 out 元素。
// 同目录 jitLto.html 可切换普通设备链接、LTO、禁止内联和漏加一个输入，对照 T400 上的实际指令。
// 所有下标从 0 开始。32 个 block × 每块 128 个线程，正好处理 4096 个 float。
#define NUM_THREADS 128
#define NUM_BLOCKS  32

// 三组宏按调用方区分错误。NVRTC 负责编译单份源码，nvJitLink 负责设备链接，cu 开头的 Driver API 管理加载和执行。
// 形参 x 是一条 API 调用，#x 把原表达式转为字符串，便于从日志找到返回错误的语句。
#define NVRTC_SAFE_CALL(x)                                                                            \
    do {                                                                                              \
        nvrtcResult result = x;                                                                       \
        if (result != NVRTC_SUCCESS) {                                                                \
            std::cerr << "\nerror: " #x " failed with error " << nvrtcGetErrorString(result) << '\n'; \
            exit(1);                                                                                  \
        }                                                                                             \
    } while (0)
#define CUDA_SAFE_CALL(x)                                                     \
    do {                                                                      \
        CUresult result = x;                                                  \
        if (result != CUDA_SUCCESS) {                                         \
            const char *msg;                                                  \
            cuGetErrorName(result, &msg);                                     \
            std::cerr << "\nerror: " #x " failed with error " << msg << '\n'; \
            exit(1);                                                          \
        }                                                                     \
    } while (0)
// h 是本次链接的句柄。如果 nvJitLinkComplete 失败，可从它的日志查出缺了哪个设备函数。
// 下面的错误路径直接退出。main 中成功返回后再查的日志，覆盖不到这里已经退出的路径。
#define NVJITLINK_SAFE_CALL(h, x)                                                \
    do {                                                                         \
        nvJitLinkResult result = x;                                              \
        if (result != NVJITLINK_SUCCESS) {                                       \
            std::cerr << "\nerror: " #x " failed with error " << result << '\n'; \
            size_t lsize;                                                        \
            result = nvJitLinkGetErrorLogSize(h, &lsize);                        \
            if (result == NVJITLINK_SUCCESS && lsize > 0) {                      \
                char *log = (char *)malloc(lsize);                               \
                result    = nvJitLinkGetErrorLog(h, log);                        \
                if (result == NVJITLINK_SUCCESS) {                               \
                    std::cerr << "error log: " << log << '\n';                   \
                    free(log);                                                   \
                }                                                                \
            }                                                                    \
            exit(1);                                                             \
        }                                                                        \
    } while (0)

// 【1.1】先读调用者。lto_saxpy 指向主机内存中的 CUDA C++ 源码，行尾的反斜杠接续宿主字符串，
// 字符串里的 \n 才是交给 NVRTC 的换行。这里的代码在程序运行后才交给设备编译器。
// ① extern __device__ 给出 compute 的声明。编译器据此检查三个 float 实参和 float 返回值，
//    可以暂时留下一个待解析的引用。函数体在下一段源码中，后面用可重定位设备代码完成分开编译。
// ② extern "C" 修饰的是 saxpy，方便主机按字符串 "saxpy" 查入口。__global__ 表明它是核函数。
// ③ 取 blockIdx.x=1、threadIdx.x=3，tid=1×128+3=131。先检查 tid<n，再分别读 x[131] 和 y[131]，
//    用这两个值和标量 a 调 compute，仅这个线程写 out[131]。线程之间没有传值或等待。
const char *lto_saxpy = "                                       \n\
extern __device__ float compute(float a, float x, float y);     \n\
                                                                \n\
extern \"C\" __global__                                         \n\
void saxpy(float a, float *x, float *y, float *out, size_t n)   \n\
{                                                               \n\
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;           \n\
  if (tid < n) {                                                \n\
    out[tid] = compute(a, x[tid], y[tid]);                      \n\
  }                                                             \n\
}                                                               \n";

// 【1.2】这里才给出 compute 的定义。参数 x、y 是刚才读出的两个标量，和 saxpy 的数组指针同名。
// __device__ 函数由设备代码调用。同一个线程计算 a*x+y，不需要 CPU 再启动一个 grid。
// 本例 compute 使用 C++ 链接，T400 对照实验中符号为 _Z7computefff，可用 c++filt 还原它的函数签名。
// 如果链接时内联，saxpy 内就会出现这条乘加，最终机器码可以省掉独立的 compute 调用。
const char *lto_compute = "                                     \n\
__device__  float compute(float a, float x, float y) {          \n\
  return a * x + y;                                             \n\
}                                                               \n";

// compile code into LTOIR, returning the IR and its size
// 【2】main 调两次这个函数。每次独立创建并销毁一个编译对象，输出两样东西给调用者。
// char **ltoIR 接收 main 中指针变量的地址，size_t *ltoIRSize 接收长度变量的地址，长度单位为字节。
static void getLTOIR(const char *code, const char *name, char **ltoIR, size_t *ltoIRSize)
{
    // Create an instance of nvrtcProgram with the code string.
    // code 是源码内容，name 是给这次编译取的文件名，便于报错定位。这里不从磁盘读取那两个 .cu 文件。
    // 本例没有额外传入头文件，所以后三项为头文件数 0 和两张空表。
    nvrtcProgram prog;
    NVRTC_SAFE_CALL(nvrtcCreateProgram(&prog,  // prog
                                       code,   // buffer
                                       name,   // name
                                       0,      // numHeaders
                                       NULL,   // headers
                                       NULL)); // includeNames

    // specify that LTO IR should be generated for LTO operation
    // -dlto 要求保留供链接时优化的中间表示 LTO IR，这一步用 nvrtcGetLTOIR 取结果。
    // --relocatable-device-code=true 允许设备函数跨编译单元引用，简写为 -rdc=true。
    // CUDA 13.2 的 NVRTC 中，-dlto 已隐含 -rdc=true。保留显式选项便于看清分开编译这一层。
    const char *opts[]        = {"-dlto", "--relocatable-device-code=true"};
    // 2 是 opts 数组里的选项个数。编译结果留在 prog，返回值只报告编译状态。
    nvrtcResult compileResult = nvrtcCompileProgram(prog,  // prog
                                                    2,     // numOptions
                                                    opts); // options
    // Obtain compilation log from the program.
    // 编译失败也要先读日志，才能看到错误出在哪段源码的哪一行。两次编译各自有一份日志。
    size_t logSize;
    NVRTC_SAFE_CALL(nvrtcGetProgramLogSize(prog, &logSize));
    char *log = new char[logSize];
    NVRTC_SAFE_CALL(nvrtcGetProgramLog(prog, log));
    std::cout << log << '\n';
    delete[] log;
    if (compileResult != NVRTC_SUCCESS) {
        exit(1);
    }
    // Obtain generated LTO IR from the program.
    // 两步取二进制数据。先问需要多少字节，再把编译结果复制到调用者持有的主机内存。
    // 以第一次为例，*ltoIRSize 就是 main 的 ltoIR1Size，*ltoIR 就是 ltoIR1。不能用 strlen 量这个缓冲区。
    NVRTC_SAFE_CALL(nvrtcGetLTOIRSize(prog, ltoIRSize));
    *ltoIR = new char[*ltoIRSize];
    NVRTC_SAFE_CALL(nvrtcGetLTOIR(prog, *ltoIR));
    // Destroy the program.
    // prog 销毁后外面的副本仍然有效。两份 LTO IR 都会用到链接阶段，最后由 main 用 delete[] 释放。
    NVRTC_SAFE_CALL(nvrtcDestroyProgram(&prog));
}

// 【3】沿 main 读实际调用顺序。构建可执行文件时，C++ 链接器让它能调用 NVRTC、nvJitLink 和 Driver API。
// 运行可执行文件后，还要在下面解析 GPU 端 saxpy 对 compute 的引用。这是另一次链接。
int main(int argc, char *argv[])
{
    unsigned int    cuda_major = 0;
    unsigned int    cuda_minor = 0;
    // 此处打印的 CUDA 13.2 来自 nvJitLink 库版本。后面查 GPU 才能知道目标计算能力为 7.5。
    nvJitLinkResult res        = nvJitLinkVersion(&cuda_major, &cuda_minor);
    if (res != NVJITLINK_SUCCESS) {
        std::cerr << "Version check failed" << '\n';
    }
    else {
        std::cout << "CUDA " << cuda_major << "." << cuda_minor << '\n';
    }


    char  *ltoIR1;
    char  *ltoIR2;
    size_t ltoIR1Size;
    size_t ltoIR2Size;
    // getLTOIR uses nvrtc to get the LTOIR.
    // We could also use nvcc offline with -dlto -fatbin
    // to generate the IR, but using nvrtc keeps the build simpler.
    // 第一次得到「调用 compute 的内核」，第二次得到「compute 的函数体」。此时尚未向 GPU 提交任何核函数。
    // 第 0 章 vectorAdd_nvrtc 的单份代码可以直接取 cubin。这里先保留两份 IR，让链接器同时看见调用点和定义。
    getLTOIR(lto_saxpy, "lto_saxpy.cu", &ltoIR1, &ltoIR1Size);
    getLTOIR(lto_compute, "lto_compute.cu", &ltoIR2, &ltoIR2Size);

    CUdevice          cuDevice;
    CUcontext         context;
    CUmodule          module;
    CUfunction        kernel;
    // 【3.1】在设备 0 上创建上下文。后面的模块、设备指针与启动都在这个上下文中使用。
    // ctxCreateParams 用 {} 零初始化，flags 传 0。cuDeviceGet 的 0 是可见设备序号。
    CUctxCreateParams ctxCreateParams = {};
    CUDA_SAFE_CALL(cuInit(0));
    CUDA_SAFE_CALL(cuDeviceGet(&cuDevice, 0));
    CUDA_SAFE_CALL(cuCtxCreate(&context, &ctxCreateParams, 0, cuDevice));

    // Dynamically determine the arch to link for
    int major = 0;
    int minor = 0;
    // T400 返回 major=7、minor=5。7×10+5=75，smbuf 中最终是 "-arch=sm_75"。
    // 这个值由运行时查询得到，即使构建时给 CMake 指定过架构，这里仍会查询实际选中的 GPU。
    CUDA_SAFE_CALL(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuDevice));
    CUDA_SAFE_CALL(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuDevice));
    int  arch = major * 10 + minor;
    char smbuf[16];
    memset(smbuf, 0, 16);
    sprintf(smbuf, "-arch=sm_%d", arch);

    // Load the generated LTO IR and link them together
    // 【3.2】创建一次链接会话。-lto 指示链接器在合并的 IR 上做优化，第二个选项指定输出机器码的目标架构。
    // 注意分清两个开关。给 NVRTC 的 -dlto 决定中间产物，给 nvJitLink 的 -lto 决定如何处理它们。
    nvJitLinkHandle handle;
    const char     *lopts[] = {"-lto", smbuf};
    NVJITLINK_SAFE_CALL(handle, nvJitLinkCreate(&handle, 2, lopts));

    // 两次 AddData 使用同一个 handle。依次传输入格式、主机缓冲区地址、字节数和诊断名。
    // 诊断名 "lto_compute" 方便辨别输入，真正匹配调用和定义的是设备符号。改这个名字不能补上函数体。
    NVJITLINK_SAFE_CALL(handle,
                        nvJitLinkAddData(handle, NVJITLINK_INPUT_LTOIR, (void *)ltoIR1, ltoIR1Size, "lto_saxpy"));
    // 只省略第二次 AddData 的实测结果很有用。两次 NVRTC 编译仍成功，但链接器只收到调用者。
    // 到 Complete 才报告 Unresolved extern function '_Z7computefff'，此时还没加载模块。
    NVJITLINK_SAFE_CALL(handle,
                        nvJitLinkAddData(handle, NVJITLINK_INPUT_LTOIR, (void *)ltoIR2, ltoIR2Size, "lto_compute"));

    // The call to nvJitLinkComplete causes linker to link together the two
    // LTO IR modules, do optimization on the linked LTO IR,
    // and generate cubin from it.
    // 【3.3】本例的关键。解析跨单元引用，优化合并后的 IR，针对 sm_75 生成一个可以加载的 cubin。
    // T400、CUDA 13.2.51 实测，saxpy 中读两次全局内存后有 FFMA 和一次写回，没有 CALL。
    // 临时对照用普通可重定位 cubin 做设备链接，saxpy 中出现 CALL，进入 compute 执行 FFMA 后 RET 返回。
    // 两条路径都能做融合乘加。差别在于乘加位于哪里、还要不要跳转。内联由优化器决定，不能据此推算加速比。
    NVJITLINK_SAFE_CALL(handle, nvJitLinkComplete(handle));

    // check error log
    size_t logSize;
    NVJITLINK_SAFE_CALL(handle, nvJitLinkGetErrorLogSize(handle, &logSize));
    if (logSize > 0) {
        char *log = (char *)malloc(logSize + 1);
        NVJITLINK_SAFE_CALL(handle, nvJitLinkGetErrorLog(handle, log));
        std::cout << "Error log: " << log << std::endl;
        free(log);
    }

    // get linked cubin
    // 先问最终映像大小，再把它复制到主机自己申请的内存。cubinSize 衡量代码映像，后面的 bufferSize 衡量数组。
    size_t cubinSize;
    NVJITLINK_SAFE_CALL(handle, nvJitLinkGetLinkedCubinSize(handle, &cubinSize));
    void *cubin = malloc(cubinSize);
    NVJITLINK_SAFE_CALL(handle, nvJitLinkGetLinkedCubin(handle, cubin));

    // 这里可销毁链接句柄和两份输入 IR，因为已经单独取出了 cubin。到这一步输入向量都还没分配。
    NVJITLINK_SAFE_CALL(handle, nvJitLinkDestroy(&handle));
    delete[] ltoIR1;
    delete[] ltoIR2;

    // cubin is linked, so now load it
    // 【4】加载 cubin 得到 CUmodule，按核函数入口名得到 CUfunction。前面 extern "C" 保留了查找用的 saxpy 名。
    // 如果输入相同代码、只更换 a 或向量内容，程序可以复用已加载的 kernel 多次发射。本例只发射一次。
    CUDA_SAFE_CALL(cuModuleLoadData(&module, cubin));
    CUDA_SAFE_CALL(cuModuleGetFunction(&kernel, module, "saxpy"));

    // Generate input for execution, and create output buffers.
    // 【4.1】SAXPY 是单精度标量乘向量再加向量。这份实现单独写 out，保留了 x 和 y。
    // n=4096 是元素数，bufferSize=4096×4=16384 字节。每个设备数组各 16 KiB，三份合计 48 KiB。
    size_t n          = NUM_THREADS * NUM_BLOCKS;
    size_t bufferSize = n * sizeof(float);
    float  a          = 5.1f;
    float *hX = new float[n], *hY = new float[n], *hOut = new float[n];
    // hX[131]=131，hY[131]=262。a=5.1f 是运行时传入的标量，改系数无需改变两段源码。
    for (size_t i = 0; i < n; ++i) {
        hX[i] = static_cast<float>(i);
        hY[i] = static_cast<float>(i * 2);
    }
    // dX、dY、dOut 是主机变量，值为各自的设备地址。拷入的是 X 和 Y 的内容，dOut 由核函数逐项覆盖。
    CUdeviceptr dX, dY, dOut;
    CUDA_SAFE_CALL(cuMemAlloc(&dX, bufferSize));
    CUDA_SAFE_CALL(cuMemAlloc(&dY, bufferSize));
    CUDA_SAFE_CALL(cuMemAlloc(&dOut, bufferSize));
    CUDA_SAFE_CALL(cuMemcpyHtoD(dX, hX, bufferSize));
    CUDA_SAFE_CALL(cuMemcpyHtoD(dY, hY, bufferSize));
    // Execute SAXPY.
    // 【4.2】Driver API 需要一个主机地址数组，顺序必须对应 saxpy(a,x,y,out,n)。驱动据此取得每个实参的值。
    // 例如 &dX 指向存放设备地址的主机变量，传进核函数的是 dX 的值。取 &dX 不会把它变成设备端 float **。
    void *args[] = {&a, &dX, &dY, &dOut, &n};
    // grid=(32,1,1)，block=(128,1,1)，动态共享内存 0 字节，使用默认流。最后的 0 表示没用 extra 的打包传参方式。
    // block 1 的线程 3 从 dX、dY 各自基址偏移 131×4=524 字节处读 131、262，算 5.1f×131+262，
    // 将结果写到 dOut 基址偏移 524 字节处。程序显示 930.1，T400 上取出的实际 float 为 930.0999755859375。
    CUDA_SAFE_CALL(cuLaunchKernel(kernel,
                                  NUM_BLOCKS,
                                  1,
                                  1, // grid dim
                                  NUM_THREADS,
                                  1,
                                  1, // block dim
                                  0,
                                  NULL, // shared mem and stream
                                  args,
                                  0)); // arguments
    // 发射返回时计算可能还在进行。这里调用的 CPU 线程等待当前上下文之前提交的任务完成，再回拷整个 dOut。
    // 这个例子只有一次发射。cuCtxSynchronize 的等待范围覆盖当前上下文，和只等一条流的 cuStreamSynchronize 有区别。
    CUDA_SAFE_CALL(cuCtxSynchronize());
    // Retrieve and print output.
    CUDA_SAFE_CALL(cuMemcpyDtoH(hOut, dOut, bufferSize));

    // 原程序会打印 4096 项。单独查看最后的校验，可以在仓库根目录运行 ./build/jitLto/jitLto | tail -n 2
    for (size_t i = 0; i < n; ++i) {
        std::cout << a << " * " << hX[i] << " + " << hY[i] << " = " << hOut[i] << '\n';
    }
    // check last value to verify
    // 【4.3】最后一个线程位于 block 31、thread 127，下标 31×128+127=4095。
    // 代入 x=4095、y=8190，最终 float 为 29074.5。这里只判最后一项，中间任一错误都可能被漏过。
    // 数值不符的分支也会走到底部 return 0。检查输出时要看 PASSED!，单看退出码不够。
    if (hOut[n - 1] == 29074.5) {
        std::cout << "PASSED!\n";
    }
    else {
        std::cout << "values not expected?\n";
    }
    // Release resources.
    // 设备内存用 cuMemFree，模块卸载后其 kernel 句柄随之失效，最后销毁上下文。
    CUDA_SAFE_CALL(cuMemFree(dX));
    CUDA_SAFE_CALL(cuMemFree(dY));
    CUDA_SAFE_CALL(cuMemFree(dOut));
    CUDA_SAFE_CALL(cuModuleUnload(module));
    CUDA_SAFE_CALL(cuCtxDestroy(context));
    // 原来 malloc 出的 cubin 用 free，new[] 得到的三个主机数组用 delete[]。这些和设备内存分别管理。
    free(cubin);
    delete[] hX;
    delete[] hY;
    delete[] hOut;
    return 0;
}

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

#ifndef COMMON_NVRTC_HELPER_H_

#define COMMON_NVRTC_HELPER_H_ 1

#include <cuda.h>
#include <helper_cuda_drvapi.h>
#include <nvrtc.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

/*
 * 从 cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp 的 main 跳到这里，按两个函数的返回位置跟读。
 *
 *   主机上的 .cu 路径 → 源码字符串 → nvrtcProgram → 编译后的 CUBIN 字节数组
 *                       compileFileToCUBIN 在这里结束，回到 main，交出 cubin 和 cubinSize。
 *   CUBIN 字节数组 → 当前 CUDA 上下文中的 CUmodule → 名为 vectorAdd 的 CUfunction
 *                    loadCUBIN 返回模块句柄，最后一步由 main 调用 cuModuleGetFunction 完成。
 *
 * 前半段调用 NVRTC 编译 CUDA C++ 设备源码。后半段调用 Driver API 建立上下文、加载模块。
 * 两个函数都是样例的辅助函数，到这里尚未提交任何向量加法任务。
 */

// x 可以是返回 nvrtcResult 的调用，也可以是之前保存的状态码。失败时打印接口名和错误描述。
// do ... while (0) 把整个宏包成一条语句，x 只求值一次。成功时继续执行，失败时这个示例直接退出。
#define NVRTC_SAFE_CALL(Name, x)                                \
  do {                                                          \
    nvrtcResult result = x;                                     \
    if (result != NVRTC_SUCCESS) {                              \
      std::cerr << "\nerror: " << Name << " failed with error " \
                << nvrtcGetErrorString(result);                 \
      exit(1);                                                  \
    }                                                           \
  } while (0)

/*
 * 对应主程序中的 compileFileToCUBIN(kernel_file, argc, argv, &cubin, &cubinSize, 0)。
 *   filename          已找到的 .cu 文件路径。argc、argv 传给选卡函数，argv[0] 还可用于查找头文件。
 *   cubinResult       输出参数，传入 char * 变量 cubin 的地址，所以这里的类型是 char **。
 *   cubinResultSize   输出参数，接收二进制结果的字节数。调用者的 size_t 变量会被直接写入。
 *   requiresCGheaders 决定是否为 Cooperative Groups 头文件再加一个搜索目录。本例为 0。
 * 函数返回类型为 void。成功时通过两个输出参数交回结果，具体错误由下面的检查分支处理。
 */
void compileFileToCUBIN(char *filename, int argc, char **argv, char **cubinResult,
                      size_t *cubinResultSize, int requiresCGheaders) {
  if (!filename) {
    std::cerr << "\nerror: filename is empty for compileFileToCUBIN()!\n";
    exit(1);
  }

  // 第一步，得到主机内存中的源码字符串。ate 让打开后的初始位置在文件末尾，binary 保留原始字节。
  // 先判断路径是否为空，再判断文件能否打开。这两种失败都发生在调用 NVRTC 之前。
  std::ifstream inputFile(filename,
                          std::ios::in | std::ios::binary | std::ios::ate);

  if (!inputFile.is_open()) {
    std::cerr << "\nerror: unable to open " << filename << " for reading!\n";
    exit(1);
  }

  // 加中文注释前实测文件长 1929 字节，因而需要 1930 字节放下源码和末尾的空字符。
  // 修改注释也会改变文件字节数，实际长度以本次 tellg() 为准。
  std::streampos pos = inputFile.tellg();
  size_t inputSize = (size_t)pos;
  char *memBlock = new char[inputSize + 1];

  // 刚才位于文件末尾，必须先回到开头。read 按长度读入，最后手动写入字符串结束符。
  inputFile.seekg(0, std::ios::beg);
  inputFile.read(memBlock, inputSize);
  inputFile.close();
  memBlock[inputSize] = '\x0';

  int numCompileOptions = 0;

  // 最多两个编译选项，分别给目标架构和可选的头文件目录。实际传几个由 numCompileOptions 决定。
  char *compileParams[2];

  int major = 0, minor = 0;
  char deviceName[256];

  // Picks the best CUDA device available
  // 第二步，在 helper_cuda_drvapi.h 中选出设备。这里要知道目标 GPU 的架构，编译工作由主机上的库完成。
  CUdevice cuDevice = findCudaDeviceDRV(argc, (const char **)argv);

  // get compute capabilities and the devicename
  // 本次 T400 的 major = 7、minor = 5。设备编号 0、计算能力 7.5 和工具链版本 13.2 是三个不同的量。
  checkCudaErrors(cuDeviceGetAttribute(
      &major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuDevice));
  checkCudaErrors(cuDeviceGetAttribute(
      &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuDevice));
  
  {
  // Compile cubin for the GPU arch on which are going to run cuda kernel.
  // 两个平台都用 %s%d%d 拼出 "--gpu-architecture=sm_75"，数字中间不带小数点。
  // sm_75 指定实际架构，后面可以取 CUBIN。若改用虚拟架构 compute_75，CUBIN 大小会是 0，应改为提取 PTX。
  std::string compileOptions;
  compileOptions = "--gpu-architecture=sm_";

  compileParams[numCompileOptions] = reinterpret_cast<char *>(
                  malloc(sizeof(char) * (compileOptions.length() + 10)));
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
  sprintf_s(compileParams[numCompileOptions], sizeof(char) * (compileOptions.length() + 10),
            "%s%d%d", compileOptions.c_str(), major, minor);
#else
  snprintf(compileParams[numCompileOptions], compileOptions.size() + 10, "%s%d%d",
           compileOptions.c_str(), major, minor);
#endif
  }

  numCompileOptions++;

  // 第一个选项已经就位。vectorAdd_nvrtc 传 0，跳过整个分支，所以编译时只使用 compileParams[0]。
  // 若需要 cooperative_groups.h，先定位文件，去掉文件名，再用 --include-path=目录 让编译器能找到它。
  if (requiresCGheaders) {
    std::string compileOptions;
    char HeaderNames[256];
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
    sprintf_s(HeaderNames, sizeof(HeaderNames), "%s", "cooperative_groups.h");
#else
    snprintf(HeaderNames, sizeof(HeaderNames), "%s", "cooperative_groups.h");
#endif

    compileOptions = "--include-path=";

    char *strPath = sdkFindFilePath(HeaderNames, argv[0]);
    if (!strPath) {
      std::cerr << "\nerror: header file " << HeaderNames << " not found!\n";
      exit(1);
    }
    std::string path = strPath;
    // path 已经复制了字符串。复用时还应释放 sdkFindFilePath 用 malloc 返回的 strPath。
    if (!path.empty()) {
      std::size_t found = path.find(HeaderNames);
      path.erase(found);
    } else {
      printf(
          "\nCooperativeGroups headers not found, please install it in %s "
          "sample directory..\n Exiting..\n",
          argv[0]);
      exit(1);
    }
    compileOptions += path.c_str();
    compileParams[numCompileOptions] = reinterpret_cast<char *>(
        malloc(sizeof(char) * (compileOptions.length() + 1)));
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
    sprintf_s(compileParams[numCompileOptions], sizeof(char) * (compileOptions.length() + 1),
              "%s", compileOptions.c_str());
#else
    // 移植时注意这里的 snprintf 容量应包含结尾的空字符。原写法少传 1，会截掉路径的最后一个字符。
    snprintf(compileParams[numCompileOptions], compileOptions.size(), "%s",
             compileOptions.c_str());
#endif
    numCompileOptions++;
  }

  // compile
  /*
   * 第三步，创建编译对象。prog 供后续编译、查询日志和提取代码使用，无法拿它启动核函数。
   * nvrtcCreateProgram 的第一个参数接收句柄，memBlock 提供源码，filename 用来标识这份源码。
   * 例如拼错变量名时，编译器可以在日志中指出对应的文件和行号。
   * 最后三个参数表示额外提供 0 份内存头文件，头文件内容数组和名称数组都为空。
   * 上面的 --include-path 则是让编译器在磁盘目录中查找头文件，两种机制可以独立使用。
   *
   * 这里与 OpenGL 的 glShaderSource 很像。调用者先准备文本，编译器直接接收文本。
   * 如果图像框架运行时才确定要融合哪些逐像素运算，也可以直接构造源码字符串，省去文件读写。
   */
  nvrtcProgram prog;
  NVRTC_SAFE_CALL("nvrtcCreateProgram",
                  nvrtcCreateProgram(&prog, memBlock, filename, 0, NULL, NULL));

  // 第四步，真正编译。此次传入 prog、1 和仅含 "--gpu-architecture=sm_75" 的选项列表。
  // res 只表示编译状态。编译产物还在 prog 中，接下来先看日志，再取二进制代码。
  nvrtcResult res = nvrtcCompileProgram(prog, numCompileOptions, compileParams);

  // dump log
  // 先问日志有多少字节，再提供可写的主机缓冲区。成功时也可能有警告，失败时往往有具体的语法错误。
  // 先保存 res 而没有立即用宏检查它，就是为了在失败退出前仍有机会显示诊断信息。
  size_t logSize;
  NVRTC_SAFE_CALL("nvrtcGetProgramLogSize",
                  nvrtcGetProgramLogSize(prog, &logSize));
  char *log = reinterpret_cast<char *>(malloc(sizeof(char) * logSize + 1));
  NVRTC_SAFE_CALL("nvrtcGetProgramLog", nvrtcGetProgramLog(prog, log));
  log[logSize] = '\x0';

  if (strlen(log) >= 2) {
    std::cerr << "\n compilation log ---\n";
    std::cerr << log;
    std::cerr << "\n end log ---\n";
  }

  free(log);

  // 此处只检查已经拿到的返回值，不会再编译一次。若失败，就没有后面的取码、加载和启动。
  NVRTC_SAFE_CALL("nvrtcCompileProgram", res);

  /*
   * 第五步，从 prog 取出 CUBIN。先查字节数，按这个数在 CPU 分配缓冲区，再把二进制内容写进去。
   * 本例加注释前用 NVRTC 13.2.51 为 T400 编译，codeSize 实测为 3112 字节，开头为 7f 45 4c 46。
   * 这是 ELF 标识。这段数据包含 GPU 机器码，不能当作主机函数调用。长度会随代码、目标和工具链改变。
   * 二进制中间可能有 0，必须用 codeSize 记录长度，不能像读源码那样对它调用 strlen。
   */
  size_t codeSize;
  NVRTC_SAFE_CALL("nvrtcGetCUBINSize", nvrtcGetCUBINSize(prog, &codeSize));
  char *code = new char[codeSize];
  NVRTC_SAFE_CALL("nvrtcGetCUBIN", nvrtcGetCUBIN(prog, code));
  // main 传了 &cubin 和 &cubinSize，所以下面两行相当于给 main 的两个变量分别赋值。
  // code 是局部指针，指向的数组由 new[] 创建，函数返回后仍然有效。无需把 CUBIN 另存到磁盘。
  *cubinResult = code;
  *cubinResultSize = codeSize;

  // 这里只释放用 malloc 分配的编译选项。若程序长期运行，取完结果后还应调用 nvrtcDestroyProgram(&prog)
  // 并用 delete[] 释放 memBlock。已经复制到 code 的二进制数据有自己的生命周期，后面加载时还要用。
  for (int i = 0; i < numCompileOptions; i++) {
    free(compileParams[i]);
  }
}

/*
 * 回到 vectorAdd.cpp，main 把刚取出的 cubin 传到这里。接下来全是 Driver API 操作。
 * 可把 cuModuleLoadData 类比为从内存加载一个库，之后由 main 用 cuModuleGetFunction 按名称查找入口。
 * 输入是主机上的二进制数据，输出是当前 CUDA 上下文里的模块句柄，两个对象的用途和释放方式不同。
 */
CUmodule loadCUBIN(char *cubin, int argc, char **argv) {
  CUmodule module;
  CUcontext context;
  int major = 0, minor = 0;
  char deviceName[256];
  CUctxCreateParams ctxCreateParams = {};

  // Picks the best CUDA device available
  // 再次用相同的命令行选卡。前一次决定编译目标，这一次决定在哪张卡上创建上下文。
  // 多卡项目要确保二者兼容。例如专为 sm_75 生成的这份 CUBIN 不能直接交给 sm_86 设备执行。
  CUdevice cuDevice = findCudaDeviceDRV(argc, (const char **)argv);

  // get compute capabilities and the devicename
  checkCudaErrors(cuDeviceGetAttribute(
      &major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuDevice));
  checkCudaErrors(cuDeviceGetAttribute(
      &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuDevice));
  checkCudaErrors(cuDeviceGetName(deviceName, 256, cuDevice));
  printf("> GPU Device has SM %d.%d compute capability\n", major, minor);

  // 选卡函数内部已经调用过 cuInit，前面才能查询设备属性。这里再次初始化驱动，随后创建上下文。
  // cuCtxCreate 把新上下文设为当前 CPU 线程的当前上下文。返回 main 后，cuMemAlloc 等调用继续使用它。
  checkCudaErrors(cuInit(0));
  checkCudaErrors(cuCtxCreate(&context, &ctxCreateParams, 0, cuDevice));

  // 从内存加载已经编译好的模块。若此步失败，先核对目标架构与实际设备。此时还没有按名称查找函数。
  checkCudaErrors(cuModuleLoadData(&module, cubin));
  // 加载成功后可以释放主机上的字节数组，模块仍可使用。注意原样例此处 free 与前面的 new[] 不匹配，
  // 属于 C++ 未定义行为。复用时应在这里配对使用 delete[] cubin，调用方也不要再读取或释放旧指针。
  free(cubin);

  // 局部句柄变量离开作用域不会卸载模块。长期运行的程序应保存上下文句柄，等所有相关任务完成后，
  // 先释放设备资源并用 cuModuleUnload 卸载模块，最后用 cuCtxDestroy 销毁这个自行创建的上下文。
  return module;
}

#endif  // COMMON_NVRTC_HELPER_H_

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

/* This sample queries the properties of the CUDA devices present in the system
 * via CUDA Runtime API. */

/*
 * 从 main 开始读。当前进程能看到几张卡？每张卡有什么资源？哪些限制会影响核函数启动？
 * 本例由 CPU 调用 CUDA Runtime 读取设备信息，全程没有启动用户核函数。
 * 下面的例子取自一次 NVIDIA T400、CUDA 13.2 的运行。换卡后请以各自的查询结果为准。
 */

// std::system includes

#include <cuda_runtime.h>
#include <helper_cuda.h>
#include <iostream>
#include <memory>
#include <string>

int   *pArgc = NULL;
char **pArgv = NULL;

// CUDART_VERSION 来自编译时的 Runtime 头文件。13.2 对应 13020，编译时会跳过这段旧版兼容代码。
// 早期 Runtime 没有暴露下文的部分属性，这里用 Driver API 的 cuDeviceGetAttribute 单独取值。
#if CUDART_VERSION < 5000

// CUDA-C includes
#include <cuda.h>

// This function wraps the CUDA Driver API into a template function
template <class T> inline void getCudaAttribute(T *attribute, CUdevice_attribute device_attribute, int device)
{
    CUresult error = cuDeviceGetAttribute(attribute, device_attribute, device);

    if (CUDA_SUCCESS != error) {
        fprintf(
            stderr, "cuSafeCallNoSync() Driver API error = %04d from file <%s>, line %i.\n", error, __FILE__, __LINE__);

        exit(EXIT_FAILURE);
    }
}

#endif /* CUDART_VERSION < 5000 */


////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    // 这里只保存参数。本例遍历所有可见设备，没有按命令行参数挑选某一张卡。
    pArgc = &argc;
    pArgv = argv;

    printf("%s Starting...\n\n", argv[0]);
    // 下一行写死了 static linking。判断实际链接方式要看 CMakeLists.txt 和生成的可执行文件。
    printf(" CUDA Device Query (Runtime API) version (CUDART static linking)\n\n");

    // 一次调用得到两个值。返回值 error_id 表示调用状态，Runtime 通过 &deviceCount 写回设备数。
    // 本次 error_id = cudaSuccess（0），deviceCount = 1，所以后面的循环只处理 dev = 0。
    int         deviceCount = 0;
    cudaError_t error_id    = cudaGetDeviceCount(&deviceCount);

    // 先判断查询是否成功。用 CUDA_VISIBLE_DEVICES=-1 临时隐藏所有设备时，本次返回了
    // cudaErrorNoDevice（100）。cudaGetErrorString 给出错误说明，程序在这里退出。
    if (error_id != cudaSuccess) {
        printf("cudaGetDeviceCount returned %d\n-> %s\n", static_cast<int>(error_id), cudaGetErrorString(error_id));
        printf("Result = FAIL\n");
        exit(EXIT_FAILURE);
    }

    // This function call returns 0 if there are no CUDA capable devices.
    // 只有调用成功才会走到这里。此处检查写回的数量，不能把上面表示成功的 0 当成设备数。
    if (deviceCount == 0) {
        printf("There are no available device(s) that support CUDA\n");
    }
    else {
        printf("Detected %d CUDA Capable device(s)\n", deviceCount);
    }

    int dev, driverVersion = 0, runtimeVersion = 0;

    for (dev = 0; dev < deviceCount; ++dev) {
        // dev 是进程可见列表中的编号，从 0 开始。cudaSetDevice 为当前 CPU 线程选卡，
        // 后续 cudaMalloc、创建流、启动核函数等操作会用到这项选择。其他 CPU 线程可以各自选卡。
        cudaSetDevice(dev);
        // 查询目标由第二个参数 dev 明确指定。Runtime 将整组属性填进主机局部变量 deviceProp，
        // 离开本轮循环时变量自动销毁，无需 cudaFree。实际项目应检查这两次调用的返回值再读字段。
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, dev);

        printf("\nDevice %d: \"%s\"\n", dev, deviceProp.name);

        // Console log
        // driverVersion 表示驱动支持的最高 CUDA 版本，runtimeVersion 表示所用 Runtime 的版本。
        // 本次都读到 13020。按主版本 × 1000 + 次版本 × 10 编码，13020 / 1000 得 13，
        // (13020 % 100) / 10 得 2。系统安装的 NVIDIA 驱动软件包有它自己的版本号。
        cudaDriverGetVersion(&driverVersion);
        cudaRuntimeGetVersion(&runtimeVersion);
        printf("  CUDA Driver Version / Runtime Version          %d.%d / %d.%d\n",
               driverVersion / 1000,
               (driverVersion % 100) / 10,
               runtimeVersion / 1000,
               (runtimeVersion % 100) / 10);
        // 这里的 7.5 是 GPU 的计算能力。回想编译 matrixMul 时选择 sm_75，
        // 对应设备代码里的 __CUDA_ARCH__ 为 750，和上面 Runtime 的版本号用途不同。
        printf("  CUDA Capability Major/Minor version number:    %d.%d\n", deviceProp.major, deviceProp.minor);

        // totalGlobalMem 是 CUDA 报告的全局内存总字节数。除以 2^20 后的单位是 MiB。
        // 本次 1760100352 字节按 %.0f 显示为 1679。要看当前还剩多少空闲显存，可查询 cudaMemGetInfo。
        char msg[256];
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
        sprintf_s(msg,
                  sizeof(msg),
                  "  Total amount of global memory:                 %.0f MBytes "
                  "(%llu bytes)\n",
                  static_cast<float>(deviceProp.totalGlobalMem / 1048576.0f),
                  (unsigned long long)deviceProp.totalGlobalMem);
#else
        snprintf(msg,
                 sizeof(msg),
                 "  Total amount of global memory:                 %.0f MBytes "
                 "(%llu bytes)\n",
                 static_cast<float>(deviceProp.totalGlobalMem / 1048576.0f),
                 (unsigned long long)deviceProp.totalGlobalMem);
#endif
        printf("%s", msg);

        // multiProcessorCount 直接给出 SM 数量。每个 SM 的核心数由 helper_cuda.h 按计算能力查表。
        // T400 有 6 个 SM，7.5 查到每个 SM 有 64 个 CUDA Core，合计 6 × 64 = 384。
        // Core 是硬件运算单元。线程可以驻留在 SM 上等待发射指令，线程数量可以远大于核心数。
        printf("  (%03d) Multiprocessors, (%03d) CUDA Cores/MP:    %d CUDA Cores\n",
               deviceProp.multiProcessorCount,
               _ConvertSMVer2Cores(deviceProp.major, deviceProp.minor),
               _ConvertSMVer2Cores(deviceProp.major, deviceProp.minor) * deviceProp.multiProcessorCount);
        // 如果只关心一项属性，可以直接指定“写到哪里、查哪一项、查哪张卡”。
        // 例如将第二个参数换成 cudaDevAttrMultiProcessorCount，就能单独读出上面的 6。
        // 本次查到峰值频率 1425000 kHz，换算为 1425 MHz 或 1.425 GHz。运行中的频率会变化。
        int clockRate;
        checkCudaErrors(cudaDeviceGetAttribute(&clockRate, cudaDevAttrClockRate, dev));
        printf("  GPU Max Clock rate:                            %.0f MHz (%0.2f "
               "GHz)\n",
               clockRate * 1e-3f,
               clockRate * 1e-6f);
#if CUDART_VERSION >= 5000
        int memoryClockRate;
        // CUDA 13.2 走属性查询分支。下面的 #else 为旧版头文件保留直接读取结构体字段的写法。
#if CUDART_VERSION >= 13000
        checkCudaErrors(cudaDeviceGetAttribute(&memoryClockRate, cudaDevAttrMemoryClockRate, dev));
#else
        memoryClockRate = deviceProp.memoryClockRate;
#endif
        printf("  Memory Clock rate:                             %.0f Mhz\n", memoryClockRate * 1e-3f);
        // 显存时钟和 GPU 核心时钟各有自己的数值。这里的 64 bit 表示显存总线位宽。
        printf("  Memory Bus Width:                              %d-bit\n", deviceProp.memoryBusWidth);

        // T400 的 L2 为 524288 字节（512 KiB）。在 simpleAttributes 里设置持久化缓存前，
        // 还要看 persistingL2CacheMaxSize。本机这一项是 0，有 L2 的设备也可能无法预留空间。
        if (deviceProp.l2CacheSize) {
            printf("  L2 Cache Size:                                 %d bytes\n", deviceProp.l2CacheSize);
        }

#else
        // This only available in CUDA 4.0-4.2 (but these were only exposed in the
        // CUDA Driver API)
        int memoryClock;
        getCudaAttribute<int>(&memoryClock, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, dev);
        printf("  Memory Clock rate:                             %.0f Mhz\n", memoryClock * 1e-3f);
        int memBusWidth;
        getCudaAttribute<int>(&memBusWidth, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, dev);
        printf("  Memory Bus Width:                              %d-bit\n", memBusWidth);
        int L2CacheSize;
        getCudaAttribute<int>(&L2CacheSize, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev);

        if (L2CacheSize) {
            printf("  L2 Cache Size:                                 %d bytes\n", L2CacheSize);
        }

#endif

        // 对照 simpleTexture 和 simpleTexture3D。2D 按宽、高读，3D 再加深度。
        // 这些值限制各维的长度，实际创建 CUDA 数组时还要考虑每个纹素的字节数和可用显存。
        printf("  Maximum Texture Dimension Size (x,y,z)         1D=(%d), 2D=(%d, "
               "%d), 3D=(%d, %d, %d)\n",
               deviceProp.maxTexture1D,
               deviceProp.maxTexture2D[0],
               deviceProp.maxTexture2D[1],
               deviceProp.maxTexture3D[0],
               deviceProp.maxTexture3D[1],
               deviceProp.maxTexture3D[2]);
        // 分层纹理最后一个数表示层数。例如 2D Layered 按 [宽, 高, 层数] 读取，
        // tex2DLayered 用整数选层，和 tex3D 沿深度方向采样的含义不同。
        printf("  Maximum Layered 1D Texture Size, (num) layers  1D=(%d), %d layers\n",
               deviceProp.maxTexture1DLayered[0],
               deviceProp.maxTexture1DLayered[1]);
        printf("  Maximum Layered 2D Texture Size, (num) layers  2D=(%d, %d), %d "
               "layers\n",
               deviceProp.maxTexture2DLayered[0],
               deviceProp.maxTexture2DLayered[1],
               deviceProp.maxTexture2DLayered[2]);

        // 常量内存用于 __constant__ 数据。下面两个共享内存字段分别约束单块和同一 SM 上的所有驻留块。
        // T400 每块默认上限 49152 字节（48 KiB），每个 SM 共有 65536 字节（64 KiB）。
        // 若想给单块申请更大的动态共享内存，还要查看 sharedMemPerBlockOptin 并为核函数显式设置。
        printf("  Total amount of constant memory:               %zu bytes\n", deviceProp.totalConstMem);
        printf("  Total amount of shared memory per block:       %zu bytes\n", deviceProp.sharedMemPerBlock);
        printf("  Total shared memory per multiprocessor:        %zu bytes\n", deviceProp.sharedMemPerMultiprocessor);
        // regsPerBlock 以 32 位寄存器的个数计量。用 cudaFuncGetAttributes 查到本次编译的
        // MatrixMulCUDA<32> 每线程用 44 个寄存器，按 1024 个线程算需 45056 个，还要考虑分配粒度。
        printf("  Total number of registers available per block: %d\n", deviceProp.regsPerBlock);
        printf("  Warp size:                                     %d\n", deviceProp.warpSize);
        /*
         * 下面两个字段在 T400 上恰好都是 1024，各自限制谁？
         * maxThreadsPerBlock 限制一个块的线程总数。maxThreadsPerMultiProcessor 限制同一 SM
         * 上所有驻留块的线程总数。一个块在一个 SM 上执行，一个 SM 可以同时容纳多个块。
         *
         * 用 matrixMul 的 C 矩阵（320 行、640 列）对照，warpSize = 32。
         *   32×32 块有 1024 个线程、32 个 warp。grid 为 20×10，共 200 块。每个 SM 最多放 1 块。
         *   16×16 块有  256 个线程、 8 个 warp。grid 为 40×20，共 800 块。每个 SM 最多放 4 块。
         * 前一种配置中，As 和 Bs 只用了 2×32×32×4 = 8192 字节，线程数已经达到 SM 的上限。
         * 6 个 SM 最多同时驻留 6 个这样的块，后续块等资源释放后再调度。驻留的 warp 中，
         * 有的可能正在等显存数据，调度器可以先选其他就绪的 warp 执行指令。
         *
         * 1 和 4 是另用 cudaOccupancyMaxActiveBlocksPerMultiprocessor 对这两个核函数配置
         * 查到的上限。换核函数还要考虑寄存器、共享内存等限制，单看线程数无法预测速度。
         */
        printf("  Maximum number of threads per multiprocessor:  %d\n", deviceProp.maxThreadsPerMultiProcessor);
        printf("  Maximum number of threads per block:           %d\n", deviceProp.maxThreadsPerBlock);
        // 每一维和三维乘积要同时满足限制。T400 的各维上限为 (1024, 1024, 64)。
        // (16,16,4) 的乘积为 1024，符合这两项限制。(64,32,1) 的乘积超限，(1,1,128) 的 z 超限。
        printf("  Max dimension size of a thread block (x,y,z): (%d, %d, %d)\n",
               deviceProp.maxThreadsDim[0],
               deviceProp.maxThreadsDim[1],
               deviceProp.maxThreadsDim[2]);
        // gridDim 各维的单位是块。例如 grid.x = 20 表示横向排 20 个块，允许分批执行。
        printf("  Max dimension size of a grid size    (x,y,z): (%d, %d, %d)\n",
               deviceProp.maxGridSize[0],
               deviceProp.maxGridSize[1],
               deviceProp.maxGridSize[2]);
        // pitch 是相邻两行起点之间的字节距离，可能含填充。memPitch 是上限，实际行跨度看分配结果。
        printf("  Maximum memory pitch:                          %zu bytes\n", deviceProp.memPitch);
        printf("  Texture alignment:                             %zu bytes\n", deviceProp.textureAlignment);
        // 本次报告支持拷贝与计算重叠，有 3 个异步引擎。能否真正重叠还取决于流和数据依赖。
        // 例如 matrixMul 把输入拷贝和使用它的核函数放在同一条流中，核函数仍会等拷贝完成。
        int gpuOverlap;
        checkCudaErrors(cudaDeviceGetAttribute(&gpuOverlap, cudaDevAttrGpuOverlap, dev));
        printf("  Concurrent copy and kernel execution:          %s with %d copy "
               "engine(s)\n",
               (gpuOverlap ? "Yes" : "No"),
               deviceProp.asyncEngineCount);
        // 查询当前设备是否对单次核函数执行设有时间限制。结果是开关，不含具体秒数。
        int kernelExecTimeout;
        checkCudaErrors(cudaDeviceGetAttribute(&kernelExecTimeout, cudaDevAttrKernelExecTimeout, dev));
        printf("  Run time limit on kernels:                     %s\n", kernelExecTimeout ? "Yes" : "No");
        // T400 是独显，integrated 为 0，仍支持将锁页主机内存映射给 GPU，见 simpleZeroCopy。
        printf("  Integrated GPU sharing Host Memory:            %s\n", deviceProp.integrated ? "Yes" : "No");
        printf("  Support host page-locked memory mapping:       %s\n", deviceProp.canMapHostMemory ? "Yes" : "No");
        // surfaceAlignment 表示按字节计的对齐要求。本次读到 512，这里的三目运算只打印 Yes。
        printf("  Alignment requirement for Surfaces:            %s\n", deviceProp.surfaceAlignment ? "Yes" : "No");
        // ECCEnabled 表示当前是否启用显存纠错。单凭 Disabled 无法区分硬件不支持和支持但未开启。
        printf("  Device has ECC support:                        %s\n", deviceProp.ECCEnabled ? "Enabled" : "Disabled");
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
        printf("  CUDA Device Driver Mode (TCC or WDDM):         %s\n",
               deviceProp.tccDriver ? "TCC (Tesla Compute Cluster Driver)" : "WDDM (Windows Display Driver Model)");
#endif
        // UVA 让主机和设备共享一套虚拟地址空间。managedMemory 则对应 cudaMallocManaged，
        // 由系统管理这类分配的访问和驻留。CPU 读 GPU 刚写过的结果前仍要保证写入已完成。
        printf("  Device supports Unified Addressing (UVA):      %s\n", deviceProp.unifiedAddressing ? "Yes" : "No");
        printf("  Device supports Managed Memory:                %s\n", deviceProp.managedMemory ? "Yes" : "No");
        // 计算抢占允许系统暂停执行中的计算任务，之后再恢复。这个字段只报告设备能力。
        printf("  Device supports Compute Preemption:            %s\n",
               deviceProp.computePreemptionSupported ? "Yes" : "No");
        // 对照 simpleAWBarrier。支持协作启动后，还要按每个 SM 能驻留的块数和 SM 数量限制网格大小，
        // 这样核函数中的 cg::sync(grid) 才能等到整个网格的线程。
        printf("  Supports Cooperative Kernel Launch:            %s\n", deviceProp.cooperativeLaunch ? "Yes" : "No");
        // The property cooperativeMultiDeviceLaunch is deprecated in CUDA 13.0
#if CUDART_VERSION < 13000
        printf("  Supports MultiDevice Co-op Kernel Launch:      %s\n",
               deviceProp.cooperativeMultiDeviceLaunch ? "Yes" : "No");
#endif
        // PCI 信息用于和系统枚举出的硬件位置对应。CUDA 设备编号 dev 会受可见设备列表及顺序影响。
        printf("  Device PCI Domain ID / Bus ID / location ID:   %d / %d / %d\n",
               deviceProp.pciDomainID,
               deviceProp.pciBusID,
               deviceProp.pciDeviceID);

        // Compute Mode 描述哪些进程可以使用设备。下面用枚举值作下标，选择对应的说明字符串。
        const char *sComputeMode[] = {"Default (multiple host threads can use ::cudaSetDevice() with device "
                                      "simultaneously)",
                                      "Exclusive (only one host thread in one process is able to use "
                                      "::cudaSetDevice() with this device)",
                                      "Prohibited (no host thread can use ::cudaSetDevice() with this "
                                      "device)",
                                      "Exclusive Process (many threads in one process is able to use "
                                      "::cudaSetDevice() with this device)",
                                      "Unknown",
                                      NULL};
        int         computeMode;
        checkCudaErrors(cudaDeviceGetAttribute(&computeMode, cudaDevAttrComputeMode, dev));
        printf("  Compute Mode:\n");
        printf("     < %s >\n", sComputeMode[computeMode]);
    }

    // If there are 2 or more GPUs, query to determine whether RDMA is supported
    // 本次只看到一张卡，跳过此段。这里实际检查的是同一台主机上两张 GPU 之间的 P2P 访问能力。
    if (deviceCount >= 2) {
        // prop 用设备编号索引，gpuid 紧凑保存通过初筛的编号。两个固定数组都只留了 64 个位置。
        cudaDeviceProp prop[64];
        int            gpuid[64]; // we want to find the first two GPUs that can support P2P
        int            gpu_p2p_count = 0;

        for (int i = 0; i < deviceCount; i++) {
            checkCudaErrors(cudaGetDeviceProperties(&prop[i], i));

            // Only boards based on Fermi or later can support P2P
            if ((prop[i].major >= 2)
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
                // on Windows (64-bit), the Tesla Compute Cluster driver for windows
                // must be enabled to support this
                && prop[i].tccDriver
#endif
            ) {
                // This is an array of P2P capable GPUs
                gpuid[gpu_p2p_count++] = i;
            }
        }

        // Show all the combinations of support P2P GPUs
        int can_access_peer;

        // 假设设备 0 和 2 通过初筛，gpuid[0] = 0，gpuid[1] = 2。
        // i = 0、j = 1 时问 GPU 0 能否直接访问 GPU 2 的显存，交换 i、j 后再查反方向。
        if (gpu_p2p_count >= 2) {
            for (int i = 0; i < gpu_p2p_count; i++) {
                for (int j = 0; j < gpu_p2p_count; j++) {
                    if (gpuid[i] == gpuid[j]) {
                        continue;
                    }
                    // checkCudaErrors 检查查询状态，can_access_peer 接收 0 或 1。
                    // 此处没有开启访问权限。simpleP2P 里另有 cudaDeviceEnablePeerAccess。
                    checkCudaErrors(cudaDeviceCanAccessPeer(&can_access_peer, gpuid[i], gpuid[j]));
                    printf("> Peer access from %s (GPU%d) -> %s (GPU%d) : %s\n",
                           prop[gpuid[i]].name,
                           gpuid[i],
                           prop[gpuid[j]].name,
                           gpuid[j],
                           can_access_peer ? "Yes" : "No");
                }
            }
        }
    }

    // csv masterlog info
    // *****************************
    // exe and CUDA driver name
    // 汇总版本号和设备数，便于从批量运行日志中提取。PASS 表示走到了末尾，
    // 本例没有验证矩阵计算结果，也没有测量 GPU 性能。
    printf("\n");
    std::string sProfileString = "deviceQuery, CUDA Driver = CUDART";
    char        cTemp[16];

    // driver version
    sProfileString += ", CUDA Driver Version = ";
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
    sprintf_s(cTemp, 10, "%d.%d", driverVersion / 1000, (driverVersion % 100) / 10);
#else
    snprintf(cTemp, sizeof(cTemp), "%d.%d", driverVersion / 1000, (driverVersion % 100) / 10);
#endif
    sProfileString += cTemp;

    // Runtime version
    sProfileString += ", CUDA Runtime Version = ";
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
    sprintf_s(cTemp, 10, "%d.%d", runtimeVersion / 1000, (runtimeVersion % 100) / 10);
#else
    snprintf(cTemp, sizeof(cTemp), "%d.%d", runtimeVersion / 1000, (runtimeVersion % 100) / 10);
#endif
    sProfileString += cTemp;

    // Device count
    sProfileString += ", NumDevs = ";
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
    sprintf_s(cTemp, 10, "%d", deviceCount);
#else
    snprintf(cTemp, sizeof(cTemp), "%d", deviceCount);
#endif
    sProfileString += cTemp;
    sProfileString += "\n";
    printf("%s", sProfileString.c_str());

    printf("Result = PASS\n");

    // finish
    exit(EXIT_SUCCESS);
}

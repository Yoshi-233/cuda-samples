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

/* This sample queries the properties of the CUDA devices present
 * in the system.
 */

/*
 * 和 deviceQuery.cpp 对照着看。两份程序都由 CPU 查询硬件，本例直接调用 cuda.h 中的 Driver API。
 * 先看 cuInit 和 cuDeviceGetCount，再跟一次 cuDeviceGetAttribute，最后看两张卡之间的查询。
 * 本例没有分配显存、加载模块或启动核函数。下面的实测数据来自一张 NVIDIA T400 和 CUDA 13.2。
 */

// includes, system
#include <cuda.h>
#include <helper_cuda_drvapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    // CUdevice 标识查询哪张卡。CUcontext 则管理执行环境，回想 vectorAddDrv 用它加载模块、分配显存。
    // 下面的计数、版本号和名称缓冲区都在主机上，离开作用域后自动销毁，无需调用 cuMemFree。
    CUdevice dev;
    int      major = 0, minor = 0;
    int      deviceCount = 0;
    char     deviceName[256];

    printf("%s Starting...\n\n", argv[0]);

    // note your project will need to link with cuda.lib files on windows
    // 这条提示是固定字符串。实际依赖看 CMakeLists.txt 和生成的程序，本次 Linux 构建链接 libcuda.so.1。
    printf("CUDA Device Query (Driver API) statically linked version \n");

    // 初始化当前进程使用的 Driver API。这个 0 是保留的 flags，哪怕准备查第 2 张卡也要传 0。
    // checkCudaErrors 检查 CUresult。用 CUDA_VISIBLE_DEVICES=-1 隐藏设备时，本机在这里就返回
    // CUDA_ERROR_NO_DEVICE（100），辅助函数打印错误并退出，后面的设备枚举不会执行。
    checkCudaErrors(cuInit(0));

    // 和 cudaGetDeviceCount 一样，状态与结果分开。正常运行时返回 CUDA_SUCCESS（0），
    // 驱动通过 &deviceCount 写回 1，表示当前进程可见一张卡。
    checkCudaErrors(cuDeviceGetCount(&deviceCount));

    // This function call returns 0 if there are no CUDA capable devices.
    if (deviceCount == 0) {
        printf("There are no available device(s) that support CUDA\n");
    }
    else {
        printf("Detected %d CUDA Capable device(s)\n", deviceCount);
    }

    // CUDA 13.2 的 cuda.h 将 CUdevice 定义为整数类型，本例直接用可见设备编号遍历。
    // 也可以先用 cuDeviceGet(&dev, ordinal) 从序号取得句柄。拿到句柄不会切换当前上下文。
    for (dev = 0; dev < deviceCount; ++dev) {
        /*
         * cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev)
         * 三个参数依次指定 CPU 上的输出地址、查询哪项属性、查询哪张卡。
         * 以 dev = 0 为例。第一次写入 major = 7，第二次写入 minor = 5，合起来是计算能力 7.5。
         * 头文件中这两个枚举的值为 75、76，它们标识查询项目。驱动把查询结果写到指针所指的位置。
         * 只凭这些枚举值，无法推断内核驱动的 ioctl 命令号或 GPU 寄存器地址。
         */
        checkCudaErrors(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
        checkCudaErrors(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));

        // 字符数组名在这里转换成首元素地址。256 是缓冲区容量，驱动将 "NVIDIA T400" 写进这个数组。
        checkCudaErrors(cuDeviceGetName(deviceName, 256, dev));

        printf("\nDevice %d: \"%s\"\n", dev, deviceName);

        // cuDriverGetVersion 报告驱动支持的最高 CUDA 版本。本次读到 13020，下面拆出 13 和 2。
        // 这个值和上面的硬件计算能力 7.5 各有用途。这里没有调用 Runtime 的 cudaRuntimeGetVersion。
        int driverVersion = 0;
        checkCudaErrors(cuDriverGetVersion(&driverVersion));
        printf("  CUDA Driver Version:                           %d.%d\n",
               driverVersion / 1000,
               (driverVersion % 100) / 10);
        printf("  CUDA Capability Major/Minor version number:    %d.%d\n", major, minor);

        /*
         * 为什么这里没有像 vectorAddDrv 那样先调用 cuCtxCreate？
         * cuDeviceTotalMem(&totalGlobalMem, dev) 已通过 dev 指定设备，查询其可用全局内存总量。
         * cuMemGetInfo(&freeBytes, &totalBytes) 没有设备参数，要通过当前 CPU 线程的上下文确定设备。
         *
         * 另用临时程序对照过这两个接口。cuInit 之后和查完设备属性后，cuCtxGetCurrent 都写回 NULL。
         * 此时 cuDeviceTotalMem 成功，cuMemGetInfo 返回 CUDA_ERROR_INVALID_CONTEXT（201）。
         * cuCtxCreate 创建并设为当前上下文后，cuMemGetInfo 成功。最后用 cuCtxDestroy 销毁该上下文。
         * 本例只执行第一种查询，没有创建需要自己销毁的上下文。
         */
        size_t totalGlobalMem;
        checkCudaErrors(cuDeviceTotalMem(&totalGlobalMem, dev));

        // 这张独显物理显存为 2048 MiB，NVML 报告预留 369.4375 MiB，差值为 1678.5625 MiB。
        // 正好对应这里的 1760100352 字节。除以 2^20 后按 %.0f 打印为 1679，当前空闲量另查。
        char msg[256];
        SPRINTF(msg,
                "  Total amount of global memory:                 %.0f MBytes "
                "(%llu bytes)\n",
                (float)totalGlobalMem / 1048576.0f,
                (unsigned long long)totalGlobalMem);
        printf("%s", msg);

        // 从这里开始改用示例仓库的包装函数。跟进 helper_cuda_drvapi.h，里面仍然调用
        // cuDeviceGetAttribute 并检查返回码。回到这里，multiProcessorCount 已由驱动写成 6。
        int multiProcessorCount;
        getCudaAttribute<int>(&multiProcessorCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);

        // 只有 SM 数是上一步查到的。_ConvertSMVer2CoresDRV 用 7.5 查到每个 SM 有 64 个核心，
        // 再乘以 6 得出整卡 384 个 CUDA Core。每个 SM 能驻留多少线程在后面单独查询。
        printf("  (%2d) Multiprocessors, (%3d) CUDA Cores/MP:     %d CUDA Cores\n",
               multiProcessorCount,
               _ConvertSMVer2CoresDRV(major, minor),
               _ConvertSMVer2CoresDRV(major, minor) * multiProcessorCount);

        // 后面的调用都沿用“结果地址、属性枚举、设备句柄”这个顺序。频率以 kHz 返回，
        // 本次核心峰值 1425000 kHz，乘 10^-3 得 1425 MHz，乘 10^-6 得 1.425 GHz。
        int clockRate;
        getCudaAttribute<int>(&clockRate, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev);
        printf("  GPU Max Clock rate:                            %.0f MHz (%0.2f "
               "GHz)\n",
               clockRate * 1e-3f,
               clockRate * 1e-6f);
        // 显存时钟、总线位宽和 L2 容量是三个独立属性。本机依次为 5001 MHz、64 bit、512 KiB。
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

        // Runtime 版的 deviceProp.maxTexture2D 已包含宽、高。这里每次只填一个 int，
        // 依次把宽写到 maxTex2D[0]，把高写到 maxTex2D[1]。三维纹理再查一次深度。
        int maxTex1D, maxTex2D[2], maxTex3D[3];
        getCudaAttribute<int>(&maxTex1D, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_WIDTH, dev);
        getCudaAttribute<int>(&maxTex2D[0], CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_WIDTH, dev);
        getCudaAttribute<int>(&maxTex2D[1], CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_HEIGHT, dev);
        getCudaAttribute<int>(&maxTex3D[0], CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH, dev);
        getCudaAttribute<int>(&maxTex3D[1], CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT, dev);
        getCudaAttribute<int>(&maxTex3D[2], CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH, dev);
        printf("  Max Texture Dimension Sizes                    1D=(%d) 2D=(%d, %d) "
               "3D=(%d, %d, %d)\n",
               maxTex1D,
               maxTex2D[0],
               maxTex2D[1],
               maxTex3D[0],
               maxTex3D[1],
               maxTex3D[2]);

        // 分层纹理的最后一项是层数。二维分层纹理用整数选层，三维纹理则可沿深度方向插值。
        int maxTex1DLayered[2];
        getCudaAttribute<int>(&maxTex1DLayered[0], CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_WIDTH, dev);
        getCudaAttribute<int>(&maxTex1DLayered[1], CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_LAYERS, dev);
        printf("  Maximum Layered 1D Texture Size, (num) layers  1D=(%d), %d layers\n",
               maxTex1DLayered[0],
               maxTex1DLayered[1]);

        int maxTex2DLayered[3];
        getCudaAttribute<int>(&maxTex2DLayered[0], CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_WIDTH, dev);
        getCudaAttribute<int>(&maxTex2DLayered[1], CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_HEIGHT, dev);
        getCudaAttribute<int>(&maxTex2DLayered[2], CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_LAYERS, dev);
        printf("  Maximum Layered 2D Texture Size, (num) layers  2D=(%d, %d), %d "
               "layers\n",
               maxTex2DLayered[0],
               maxTex2DLayered[1],
               maxTex2DLayered[2]);

        // 这几组值要连同单位一起读。T400 的常量内存为 65536 字节，每块默认共享内存上限
        // 为 49152 字节，regsPerBlock 的 65536 表示每块可用的 32 位寄存器个数。
        int totalConstantMemory;
        getCudaAttribute<int>(&totalConstantMemory, CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY, dev);
        printf("  Total amount of constant memory:               %u bytes\n", totalConstantMemory);
        int sharedMemPerBlock;
        getCudaAttribute<int>(&sharedMemPerBlock, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, dev);
        printf("  Total amount of shared memory per block:       %u bytes\n", sharedMemPerBlock);
        int regsPerBlock;
        getCudaAttribute<int>(&regsPerBlock, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, dev);
        printf("  Total number of registers available per block: %d\n", regsPerBlock);
        // warpSize = 32。下面两个上限恰好都是 1024，分别限制一个 SM 的驻留线程总数和单块线程总数。
        // 复习 matrixMul。32×32 的块占 32 个 warp，16×16 的块占 8 个 warp。
        // 对这两个核函数配置，前一节另用驻留查询接口得到了每个 SM 最多 1 块和 4 块。
        int warpSize;
        getCudaAttribute<int>(&warpSize, CU_DEVICE_ATTRIBUTE_WARP_SIZE, dev);
        printf("  Warp size:                                     %d\n", warpSize);
        int maxThreadsPerMultiProcessor;
        getCudaAttribute<int>(&maxThreadsPerMultiProcessor, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, dev);
        printf("  Maximum number of threads per multiprocessor:  %d\n", maxThreadsPerMultiProcessor);
        int maxThreadsPerBlock;
        getCudaAttribute<int>(&maxThreadsPerBlock, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, dev);
        printf("  Maximum number of threads per block:           %d\n", maxThreadsPerBlock);

        // blockDim、gridDim 在这里是 CPU 端的局部数组，保存各维上限。
        // 例如 (64,32,1) 各维都没超出 (1024,1024,64)，但乘积 2048 超出单块的 1024 个线程。
        int blockDim[3];
        getCudaAttribute<int>(&blockDim[0], CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, dev);
        getCudaAttribute<int>(&blockDim[1], CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y, dev);
        getCudaAttribute<int>(&blockDim[2], CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, dev);
        printf("  Max dimension size of a thread block (x,y,z): (%d, %d, %d)\n", blockDim[0], blockDim[1], blockDim[2]);
        int gridDim[3];
        getCudaAttribute<int>(&gridDim[0], CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, dev);
        getCudaAttribute<int>(&gridDim[1], CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, dev);
        getCudaAttribute<int>(&gridDim[2], CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, dev);
        printf("  Max dimension size of a grid size (x,y,z):    (%d, %d, %d)\n", gridDim[0], gridDim[1], gridDim[2]);

        // textureAlign 是纹理数据的对齐要求。memPitch 限制相邻两行起始地址之间的字节距离。
        int textureAlign;
        getCudaAttribute<int>(&textureAlign, CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT, dev);
        printf("  Texture alignment:                             %u bytes\n", textureAlign);

        int memPitch;
        getCudaAttribute<int>(&memPitch, CU_DEVICE_ATTRIBUTE_MAX_PITCH, dev);
        printf("  Maximum memory pitch:                          %u bytes\n", memPitch);

        // gpuOverlap 查询拷贝能否与计算重叠，asyncEngineCount 查询异步引擎数。
        // 本次返回 Yes 和 3。若把一次拷贝和使用它的核函数放在同一条流里，二者仍按顺序执行。
        int gpuOverlap;
        getCudaAttribute<int>(&gpuOverlap, CU_DEVICE_ATTRIBUTE_GPU_OVERLAP, dev);

        int asyncEngineCount;
        getCudaAttribute<int>(&asyncEngineCount, CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT, dev);
        printf("  Concurrent copy and kernel execution:          %s with %d copy "
               "engine(s)\n",
               (gpuOverlap ? "Yes" : "No"),
               asyncEngineCount);

        int kernelExecTimeoutEnabled;
        getCudaAttribute<int>(&kernelExecTimeoutEnabled, CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT, dev);
        printf("  Run time limit on kernels:                     %s\n", kernelExecTimeoutEnabled ? "Yes" : "No");
        // 注意屏幕上 No 回答的是“是否为集成 GPU”。T400 的 integrated = 0，属于独显。
        // canMapHostMemory = 1 说明它能映射锁页主机内存。访问这块内存仍要通过主机与 GPU 的互连。
        int integrated;
        getCudaAttribute<int>(&integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, dev);
        printf("  Integrated GPU sharing Host Memory:            %s\n", integrated ? "Yes" : "No");
        int canMapHostMemory;
        getCudaAttribute<int>(&canMapHostMemory, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, dev);
        printf("  Support host page-locked memory mapping:       %s\n", canMapHostMemory ? "Yes" : "No");

        // 这里问两个核函数能否并发执行。实际能否重叠还取决于流间依赖和可用的 SM 资源。
        int concurrentKernels;
        getCudaAttribute<int>(&concurrentKernels, CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS, dev);
        printf("  Concurrent kernel execution:                   %s\n", concurrentKernels ? "Yes" : "No");

        // surfaceAlignment 的单位是字节。三目运算只保留了是否为非零值，打印 Yes 看不到具体对齐值。
        int surfaceAlignment;
        getCudaAttribute<int>(&surfaceAlignment, CU_DEVICE_ATTRIBUTE_SURFACE_ALIGNMENT, dev);
        printf("  Alignment requirement for Surfaces:            %s\n", surfaceAlignment ? "Yes" : "No");

        int eccEnabled;
        getCudaAttribute<int>(&eccEnabled, CU_DEVICE_ATTRIBUTE_ECC_ENABLED, dev);
        printf("  Device has ECC support:                        %s\n", eccEnabled ? "Enabled" : "Disabled");

#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
        int tccDriver;
        getCudaAttribute<int>(&tccDriver, CU_DEVICE_ATTRIBUTE_TCC_DRIVER, dev);
        printf("  CUDA Device Driver Mode (TCC or WDDM):         %s\n",
               tccDriver ? "TCC (Tesla Compute Cluster Driver)" : "WDDM (Windows Display Driver Model)");
#endif

        // UVA 描述主机与设备统一的虚拟地址空间。managedMemory 对应托管内存能力，
        // 例如之前 vectorAdd 使用的 cudaMallocManaged。查询这些属性本身不会分配或迁移数据。
        int unifiedAddressing;
        getCudaAttribute<int>(&unifiedAddressing, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, dev);
        printf("  Device supports Unified Addressing (UVA):      %s\n", unifiedAddressing ? "Yes" : "No");

        int managedMemory;
        getCudaAttribute<int>(&managedMemory, CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY, dev);
        printf("  Device supports Managed Memory:                %s\n", managedMemory ? "Yes" : "No");

        int computePreemption;
        getCudaAttribute<int>(&computePreemption, CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED, dev);
        printf("  Device supports Compute Preemption:            %s\n", computePreemption ? "Yes" : "No");

        // 单卡协作式启动对应 simpleAWBarrier 的网格同步。多卡协作启动是另一项能力，
        // CUDA 13.2 头文件已将下面的多卡属性标为弃用。即使打印 Yes 也不能据此推断有多张卡。
        int cooperativeLaunch;
        getCudaAttribute<int>(&cooperativeLaunch, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, dev);
        printf("  Supports Cooperative Kernel Launch:            %s\n", cooperativeLaunch ? "Yes" : "No");

        int cooperativeMultiDevLaunch;
        getCudaAttribute<int>(&cooperativeMultiDevLaunch, CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH, dev);
        printf("  Supports MultiDevice Co-op Kernel Launch:      %s\n", cooperativeMultiDevLaunch ? "Yes" : "No");

        // PCI 域号、总线号和设备号用于核对硬件位置。进程里的 dev 编号会受可见设备顺序影响。
        int pciDomainID, pciBusID, pciDeviceID;
        getCudaAttribute<int>(&pciDomainID, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, dev);
        getCudaAttribute<int>(&pciBusID, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, dev);
        getCudaAttribute<int>(&pciDeviceID, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, dev);
        printf("  Device PCI Domain ID / Bus ID / location ID:   %d / %d / %d\n", pciDomainID, pciBusID, pciDeviceID);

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

        // computeMode 是枚举值，用它选择上面的说明。字符串里出现 cudaSetDevice 只是描述使用限制，
        // 这段程序并没有调用 Runtime 选卡。
        int computeMode;
        getCudaAttribute<int>(&computeMode, CU_DEVICE_ATTRIBUTE_COMPUTE_MODE, dev);
        printf("  Compute Mode:\n");
        printf("     < %s >\n", sComputeMode[computeMode]);
    }

    // If there are 2 or more GPUs, query to determine whether RDMA is supported
    // 这里检查同一台主机上两张 GPU 之间的 P2P 访问能力。本次 deviceCount = 1，整个分支跳过。
    if (deviceCount >= 2) {
        int gpuid[64]; // we want to find the first two GPUs that can support P2P
        int gpu_p2p_count = 0;
        int tccDriver     = 0;

        // 按计算能力初筛，Windows 分支还检查 TCC 模式。gpuid 按顺序收集符合条件的设备号，
        // 后面遍历所有候选设备对。此处固定数组只预留了 64 个位置。
        for (int i = 0; i < deviceCount; i++) {
            checkCudaErrors(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, i));
            checkCudaErrors(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, i));
            getCudaAttribute<int>(&tccDriver, CU_DEVICE_ATTRIBUTE_TCC_DRIVER, i);

            // Only boards based on Fermi or later can support P2P
            if ((major >= 2)
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
                // on Windows (64-bit), the Tesla Compute Cluster driver for windows
                // must be enabled to support this
                && tccDriver
#endif
            ) {
                // This is an array of P2P capable GPUs
                gpuid[gpu_p2p_count++] = i;
            }
        }

        // Show all the combinations of support P2P GPUs
        int  can_access_peer;
        char deviceName0[256], deviceName1[256];

        // 假设筛出设备 0 和 2。i = 0、j = 1 时，gpuid[i] = 0、gpuid[j] = 2，
        // 查询 GPU 0 能否访问 GPU 2 的显存。反方向要交换参数再查一次，跳过设备访问自身的组合。
        if (gpu_p2p_count >= 2) {
            for (int i = 0; i < gpu_p2p_count; i++) {
                for (int j = 0; j < gpu_p2p_count; j++) {
                    if (gpuid[i] == gpuid[j]) {
                        continue;
                    }
                    // CUDA_SUCCESS 表示查询成功。can_access_peer 为 1 才表示支持这个方向的访问。
                    // 查询不会开通访问权限，也不会拷贝数据。后两次调用只为日志取两个设备的名称。
                    checkCudaErrors(cuDeviceCanAccessPeer(&can_access_peer, gpuid[i], gpuid[j]));
                    checkCudaErrors(cuDeviceGetName(deviceName0, 256, gpuid[i]));
                    checkCudaErrors(cuDeviceGetName(deviceName1, 256, gpuid[j]));
                    printf("> Peer-to-Peer (P2P) access from %s (GPU%d) -> %s (GPU%d) : "
                           "%s\n",
                           deviceName0,
                           gpuid[i],
                           deviceName1,
                           gpuid[j],
                           can_access_peer ? "Yes" : "No");
                }
            }
        }
    }

    // PASS 表示程序走到了这里。单卡跳过 P2P 查询也会打印 PASS。
    printf("Result = PASS\n");

    exit(EXIT_SUCCESS);
}

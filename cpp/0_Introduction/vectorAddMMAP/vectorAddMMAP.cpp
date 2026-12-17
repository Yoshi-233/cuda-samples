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
 * This sample replaces the device allocation in the vectorAddDrvsample with
 * cuMemMap-ed allocations.  This sample demonstrates that the cuMemMap api
 * allows the user to specify the physical properties of their memory while
 * retaining the contiguos nature of their access, thus not requiring a change
 * in their program structure.
 *
 */

/*
 * 对照上一例 vectorAddDrv。两例都用 Driver API 启动同一个向量加法核函数。这里换了分配与释放方式，
 * 让 A 的一段连续虚拟地址可以映射到多份物理显存，即使它们分布在不同 GPU 上，核函数仍然只收到一个 A。
 *
 * 建议跟着 d_A 读一遍。
 *   1. 在 main 中确定哪张卡运行核函数，进入 getBackingDevices 看哪些设备能提供显存。
 *   2. 在 simpleMallocMultiDeviceMmap(&d_A, ...) 处跳到 multidevicealloc_memmap.hpp 看参数，
 *      再到 multidevicealloc_memmap.cpp 看预留地址、分配物理显存、逐段映射和设置权限。
 *   3. 回到 cuMemcpyHtoD 和 cuLaunchKernel，在 vectorAdd_kernel.cu 中跟踪 A[49999]。
 *   4. 回到 CleanupNoFailure，比较拷贝时的 size 和解除映射时的 allocationSize。
 * 仓库中的 notes/diagrams/vectorAddMMAP.html 可以切换单卡和双卡，查看分段边界两侧的元素。
 */

// Includes
#include <cstring>
#include <cuda.h>
#include <iostream>
#include <stdio.h>
#include <string.h>

// includes, project
#include <helper_cuda_drvapi.h>
#include <helper_functions.h>

// includes, CUDA
#include <builtin_types.h>

#include "multidevicealloc_memmap.hpp"

using namespace std;

// Variables
CUdevice    cuDevice;
CUcontext   cuContext;
CUmodule    cuModule;
CUfunction  vecAdd_kernel;
float      *h_A;
float      *h_B;
float      *h_C;
// 每个向量有自己的设备虚拟首地址。三次分配的条件相同，因而可共用一份实际长度 allocationSize。
CUdeviceptr d_A;
CUdeviceptr d_B;
CUdeviceptr d_C;
size_t      allocationSize = 0;

// Functions
int  CleanupNoFailure();
void RandomInit(float *, int);

// define input fatbin file
#ifndef FATBIN_FILE
#define FATBIN_FILE "vectorAdd_kernel64.fatbin"
#endif

// collect all of the devices whose memory can be mapped from cuDevice.
// cuDevice 是执行向量加法的 GPU。返回列表的顺序决定每个向量的第 0 段、第 1 段……由谁提供。
vector<CUdevice> getBackingDevices(CUdevice cuDevice)
{
    int num_devices;

    checkCudaErrors(cuDeviceGetCount(&num_devices));

    vector<CUdevice> backingDevices;
    // 先把当前设备放在第 0 段。只有一张卡时，下面的循环会跳过自己，最终列表中只有这张卡。
    backingDevices.push_back(cuDevice);
    for (int dev = 0; dev < num_devices; dev++) {
        int capable      = 0;
        int attributeVal = 0;

        // The mapping device is already in the backingDevices vector
        if (dev == cuDevice) {
            continue;
        }

        // Only peer capable devices can map each others memory
        // 查询有方向性。cuDevice = 0、dev = 1 时问的是 GPU 0 能否直接访问 GPU 1 的显存。
        // 这里只查询能力，能访问才继续考虑这张候选卡。实际读写权限由后面的 cuMemSetAccess 设置。
        checkCudaErrors(cuDeviceCanAccessPeer(&capable, cuDevice, dev));
        if (!capable) {
            continue;
        }

        // The device needs to support virtual address management for the required
        // apis to work
        // 阅读原样例时注意最后一个参数。这里再次检查了主设备 cuDevice，main 已对它做过检查。
        // 在多卡工程中还应以 dev 为参数逐一检查候选设备的 VMM 能力。单卡时不会走到这里。
        checkCudaErrors(
            cuDeviceGetAttribute(&attributeVal, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED, cuDevice));
        if (attributeVal == 0) {
            continue;
        }

        backingDevices.push_back(dev);
    }
    return backingDevices;
}

// Host code
int main(int argc, char **argv)
{
    printf("Vector Addition (Driver API)\n");
    // N 是元素个数。每个向量的有效长度 size = 50000 × 4 = 200000 字节，后面的拷贝只用这个长度。
    int    N            = 50000;
    size_t size         = N * sizeof(float);
    int    attributeVal = 0;

    // Initialize
    checkCudaErrors(cuInit(0));

    cuDevice = findCudaDeviceDRV(argc, (const char **)argv);

    // Check that the selected device supports virtual address management
    // 查询所选 GPU 是否支持虚拟内存管理（VMM）。T400 上本次实测为 1，值为 0 时跳过整个示例。
    checkCudaErrors(
        cuDeviceGetAttribute(&attributeVal, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED, cuDevice));
    printf("Device %d VIRTUAL ADDRESS MANAGEMENT SUPPORTED = %d.\n", cuDevice, attributeVal);
    if (attributeVal == 0) {
        printf("Device %d doesn't support VIRTUAL ADDRESS MANAGEMENT.\n", cuDevice);
        exit(EXIT_WAIVED);
    }

    // The vector addition happens on cuDevice, so the allocations need to be
    // mapped there.
    // mappingDevices 回答“谁需要读写”。本例只给运行核函数的 GPU 授权。
    vector<CUdevice> mappingDevices;
    mappingDevices.push_back(cuDevice);

    // Collect devices accessible by the mapping device (cuDevice) into the
    // backingDevices vector.
    // backingDevices 回答“谁出显存”。传进分配函数后，这个参数叫 residentDevices。
    // 单卡实测两个列表都是 {0}。假设 GPU 0 能访问 GPU 1，可以有 backingDevices = {0, 1}，mappingDevices = {0}。
    // 即使第二张卡贡献了显存，程序也只在 cuDevice 上建一个计算上下文、启动一次核函数。
    vector<CUdevice>  backingDevices  = getBackingDevices(cuDevice);
    CUctxCreateParams ctxCreateParams = {};

    // Create context
    checkCudaErrors(cuCtxCreate(&cuContext, &ctxCreateParams, 0, cuDevice));

    // first search for the module path before we load the results
    // 和 vectorAddDrv 一样，先找到构建时生成的 fatbin，加载后再按 "VecAdd_kernel" 查入口。
    string module_path;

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
    checkCudaErrors(cuModuleLoadData(&cuModule, fatbin.str().c_str()));

    // Get function handle from module
    checkCudaErrors(cuModuleGetFunction(&vecAdd_kernel, cuModule, "VecAdd_kernel"));

    // Allocate input vectors h_A and h_B in host memory
    // CPU 上仍用 malloc 分配三个普通数组。下方的 VMM 操作针对 d_A、d_B、d_C 对应的设备内存。
    h_A = (float *)malloc(size);
    h_B = (float *)malloc(size);
    h_C = (float *)malloc(size);


    // Initialize input vectors
    RandomInit(h_A, N);
    RandomInit(h_B, N);

    // Allocate vectors in device memory
    // note that a call to cuCtxEnablePeerAccess is not needed even though
    // the backing devices and mapping device are not the same.
    // This is because the cuMemSetAccess call explicitly specifies
    // the cross device mapping.
    // cuMemSetAccess is still subject to the constraints of cuDeviceCanAccessPeer
    // for cross device mappings (hence why we checked cuDeviceCanAccessPeer earlier).
    /*
     * 这一段替换了上一例的 cuMemAlloc(&d_A, size) 等三次调用。
     * &d_A 接收虚拟首地址，&allocationSize 接收整段映射的长度。size 按值传递，main 中一直是 200000。
     * B、C 仍各自申请独立的地址和物理显存。第二个参数传 NULL，只是省去重复写回相同的长度。
     * 如果三个数组大小或参与的设备不同，应分别保存每次返回的长度。
     *
     * 本次 T400 单卡的最小粒度为 2097152 字节。每个向量实际映射 2 MiB，三个合计 6 MiB。
     * 假设两张卡的粒度都为 2 MiB，每个向量就会分成两个 2 MiB 的区段。由于 GPU 0 在列表最前，
     * 50000 个 float 全部落在 GPU 0 的第一段。第二段虽然分配好了，本例的计算不会用到它。
     *
     * 跨卡时，cuMemSetAccess 针对这段地址授权，因此这里无需为整个上下文调用 cuCtxEnablePeerAccess。
     * 如果只想让两张卡分别计算不同的数据，可对照同级 simpleMultiGPU，各自在本地分配即可。
     */
    checkCudaErrors(simpleMallocMultiDeviceMmap(&d_A, &allocationSize, size, backingDevices, mappingDevices));
    checkCudaErrors(simpleMallocMultiDeviceMmap(&d_B, NULL, size, backingDevices, mappingDevices));
    checkCudaErrors(simpleMallocMultiDeviceMmap(&d_C, NULL, size, backingDevices, mappingDevices));

    // Copy vectors from host memory to device memory
    // 到这里整段地址已映射并获得读写权限。按 size 拷贝有效数据，若传 allocationSize 会读过主机数组末尾。
    checkCudaErrors(cuMemcpyHtoD(d_A, h_A, size));
    checkCudaErrors(cuMemcpyHtoD(d_B, h_B, size));

    // This is the new CUDA 4.0 API for Kernel Parameter Passing and Kernel Launch (simpler method)

    // Grid/Block configuration
    // 仍按 N 向上取整得到 196 个块，每块 256 个线程。对齐余量不会产生额外的计算任务。
    int threadsPerBlock = 256;
    int blocksPerGrid   = (N + threadsPerBlock - 1) / threadsPerBlock;

    // 参数列表和上一例一样。核函数只需要三个设备地址和有效元素个数，无需传入每段的物理分配句柄。
    void *args[] = {&d_A, &d_B, &d_C, &N};

    // Launch the CUDA kernel
    checkCudaErrors(cuLaunchKernel(vecAdd_kernel, blocksPerGrid, 1, 1, threadsPerBlock, 1, 1, 0, NULL, args, NULL));

    // Copy result from device memory to host memory
    // h_C contains the result in host memory
    // 拷回与核函数都走默认流，先算完再拷回。cuMemcpyDtoH 成功返回后 CPU 可读 h_C，显存也已用完。
    checkCudaErrors(cuMemcpyDtoH(h_C, d_C, size));

    // Verify result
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
    // 这里传 d_A 的值和预留的完整长度。单卡实测每次释放 2097152 字节，不能只传有效数据长度 200000。
    // 进入 multidevicealloc_memmap.cpp 的 simpleFreeMultiDeviceMmap，先解除映射，再释放地址空间。
    checkCudaErrors(simpleFreeMultiDeviceMmap(d_A, allocationSize));
    checkCudaErrors(simpleFreeMultiDeviceMmap(d_B, allocationSize));
    checkCudaErrors(simpleFreeMultiDeviceMmap(d_C, allocationSize));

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

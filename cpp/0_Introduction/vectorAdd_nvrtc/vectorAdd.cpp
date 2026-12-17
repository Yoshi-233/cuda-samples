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

/**
 * Vector addition: C = A + B.
 *
 * This sample is a very basic sample that implements element by element
 * vector addition. It is the same as the sample illustrating Chapter 2
 * of the programming guide with some additions like error checking.
 */

#include <cmath>
#include <stdio.h>

// For the CUDA runtime routines (prefixed with "cuda_")
#include <cuda.h>
#include <cuda_runtime.h>

// helper functions and utilities to work with CUDA
#include <helper_functions.h>
#include <nvrtc_helper.h>

/*
 * 先对照 vectorAddDrv。两例都用 Driver API 启动向量加法，区别在于设备代码从哪里来。
 * vectorAddDrv 在构建时生成 fatbin。这里 CMake 只把 vectorAdd_kernel.cu 复制到输出目录，
 * 运行时由主机上的 NVRTC 库将源码编译成适合所选 GPU 的 CUBIN。
 *
 * 建议按变量的流向读，先跟代码，再跟数据。
 *   kernel_file  → 路径，先看 Common/helper_string.h 中的 sdkFindFilePath。
 *   cubin        → 主机内存中的二进制代码，进入 Common/nvrtc_helper.h 的 compileFileToCUBIN。
 *   module       → loadCUBIN 返回的模块句柄，模块属于新建的 CUDA 上下文。
 *   kernel_addr  → 模块中 vectorAdd 的函数句柄，交给下方的 cuLaunchKernel。
 *   d_A、d_B、d_C → GPU 处理的数据，最后再去 vectorAdd_kernel.cu 追踪一个线程。
 *
 * 固定的向量加法可以提前编译。这里用熟悉的运算演示运行时编译，便于单独观察代码加载过程。
 * 若只是改变输入数据或元素数量，可以重复使用已有的函数句柄，无需每批数据都编译一次。
 */

/**
 * Host main routine
 */
int main(int argc, char **argv)
{
    char  *cubin, *kernel_file;
    size_t cubinSize;
    // 先找文件，返回的是路径。进入构建目录启动时，本次找到的是 "./vectorAdd_kernel.cu"。
    // 若修改源码后运行结果不变，先检查 kernel_file 是否仍指向构建目录里的旧副本。
    kernel_file = sdkFindFilePath("vectorAdd_kernel.cu", argv[0]);
    // 传入两个变量的地址，辅助函数把代码缓冲区的地址和字节数分别写回 cubin、cubinSize。
    // 末尾的 0 表示无需额外查找 cooperative_groups.h。编译目标另由选中的 GPU 决定，本次为 sm_75。
    compileFileToCUBIN(kernel_file, argc, argv, &cubin, &cubinSize, 0);
    // 到这里源码已经编译完。下一步创建上下文并加载二进制，loadCUBIN 内部会处理 cubin 的释放。
    // 返回后使用 module。路径 kernel_file 是独立的 malloc 分配，用完应 free，原例省略了这一步。
    CUmodule module = loadCUBIN(cubin, argc, argv);

    // 可以把加载模块和查找入口分别类比成 Linux 的 dlopen 和 dlsym。这里返回的是驱动使用的 CUfunction。
    // 查找字符串要与 .cu 中 extern "C" 导出的名字一致。若报 named symbol not found，先对照这两处。
    // 查找只取回一个句柄，真正要执行哪个函数，要看 cuLaunchKernel 的第一个参数。
    CUfunction kernel_addr;
    checkCudaErrors(cuModuleGetFunction(&kernel_addr, module, "vectorAdd"));

    // Print the vector length to be used, and compute its size
    // numElements 是本次运行的元素数。每个数组占 50000 × 4 = 200000 字节，和代码的 cubinSize 无关。
    int    numElements = 50000;
    size_t size        = numElements * sizeof(float);
    printf("[Vector addition of %d elements]\n", numElements);

    // Allocate the host input vector A
    // h_A、h_B、h_C 是 CPU 上的三个普通数组，前两个生成输入，第三个接收从 GPU 拷回的结果。
    float *h_A = reinterpret_cast<float *>(malloc(size));

    // Allocate the host input vector B
    float *h_B = reinterpret_cast<float *>(malloc(size));

    // Allocate the host output vector C
    float *h_C = reinterpret_cast<float *>(malloc(size));

    // Verify that allocations succeeded
    if (h_A == NULL || h_B == NULL || h_C == NULL) {
        fprintf(stderr, "Failed to allocate host vectors!\n");
        exit(EXIT_FAILURE);
    }

    // Initialize the host input vectors
    for (int i = 0; i < numElements; ++i) {
        h_A[i] = rand() / static_cast<float>(RAND_MAX);
        h_B[i] = rand() / static_cast<float>(RAND_MAX);
    }

    // Allocate the device input vector A
    // 在 loadCUBIN 创建的上下文中分配三个设备数组，每个变量保存一个 GPU 地址。
    CUdeviceptr d_A;
    checkCudaErrors(cuMemAlloc(&d_A, size));

    // Allocate the device input vector B
    CUdeviceptr d_B;
    checkCudaErrors(cuMemAlloc(&d_B, size));

    // Allocate the device output vector C
    CUdeviceptr d_C;
    checkCudaErrors(cuMemAlloc(&d_C, size));

    // Copy the host input vectors A and B in host memory to the device input
    // vectors in device memory
    printf("Copy input data from the host memory to the CUDA device\n");
    checkCudaErrors(cuMemcpyHtoD(d_A, h_A, size));
    checkCudaErrors(cuMemcpyHtoD(d_B, h_B, size));

    // Launch the Vector Add CUDA Kernel
    // 向上取整得到 196 个块，每块 256 个线程，总共 50176 个线程。核函数里的边界判断让最后 176 个线程跳过读写。
    int threadsPerBlock = 256;
    int blocksPerGrid   = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    printf("CUDA kernel launch with %d blocks of %d threads\n", blocksPerGrid, threadsPerBlock);
    dim3 cudaBlockSize(threadsPerBlock, 1, 1);
    dim3 cudaGridSize(blocksPerGrid, 1, 1);

    // 按 vectorAdd(A, B, C, numElements) 的顺序提供四个实参在 CPU 上的地址。
    // 例如 arr[0] 指向主机变量 d_A，驱动从中取出设备地址值，GPU 线程收到的 A 就是这个值。
    // arr[3] 则指向一个普通 int，驱动取出的值为 50000。这里无需把整个数组 arr 拷到显存。
    void *arr[] = {reinterpret_cast<void *>(&d_A),
                   reinterpret_cast<void *>(&d_B),
                   reinterpret_cast<void *>(&d_C),
                   reinterpret_cast<void *>(&numElements)};
    // 启动配置相当于 vectorAdd<<<196, 256, 0, 0>>>(d_A, d_B, d_C, numElements)。
    // 网格和块的三个维度之后，依次是每块额外动态共享内存 0 字节、默认流、参数数组和未使用的 extra。
    // 从这里进入 vectorAdd_kernel.cu。提交成功表示驱动已接受启动请求，GPU 此刻可能仍在计算。
    checkCudaErrors(cuLaunchKernel(kernel_addr,
                                   cudaGridSize.x,
                                   cudaGridSize.y,
                                   cudaGridSize.z, /* grid dim */
                                   cudaBlockSize.x,
                                   cudaBlockSize.y,
                                   cudaBlockSize.z, /* block dim */
                                   0,
                                   0,       /* shared mem, stream */
                                   &arr[0], /* arguments */
                                   0));
    // 当前 CPU 线程等待这个上下文此前提交的任务完成，范围覆盖其中所有流。执行期错误也可能在此报告。
    // 等待完成后结果还在 d_C，下面的 cuMemcpyDtoH 才把 200000 字节写入 h_C。
    checkCudaErrors(cuCtxSynchronize());

    // Copy the device result vector in device memory to the host result vector
    // in host memory.
    printf("Copy output data from the CUDA device to the host memory\n");
    checkCudaErrors(cuMemcpyDtoH(h_C, d_C, size));

    // Verify that the result vector is correct
    // CPU 重新做一次加法，检查每项绝对误差是否超过 0.00001。可以用这个循环验证读到的是哪份源码。
    // 实验时保持主程序不变，只在临时 .cu 副本里让 i == 49999 的线程改做减法。
    // 再启动时 h_C[49999] 从约 0.972583234 变为 0.357297242，恰好在这一项报错。恢复加法后再次通过。
    for (int i = 0; i < numElements; ++i) {
        if (fabs(h_A[i] + h_B[i] - h_C[i]) > 1e-5) {
            fprintf(stderr, "Result verification failed at element %d!\n", i);
            exit(EXIT_FAILURE);
        }
    }

    printf("Test PASSED\n");

    // Free device global memory
    // 以下只清理三个设备数组和三个主机数组。模块、上下文与编译对象各有自己的释放接口，见 nvrtc_helper.h。
    checkCudaErrors(cuMemFree(d_A));
    checkCudaErrors(cuMemFree(d_B));
    checkCudaErrors(cuMemFree(d_C));

    // Free host memory
    free(h_A);
    free(h_B);
    free(h_C);

    printf("Done\n");

    return 0;
}

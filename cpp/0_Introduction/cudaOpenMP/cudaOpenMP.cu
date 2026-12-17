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
 * Multi-GPU sample using OpenMP for threading on the CPU side
 * needs a compiler that supports OpenMP 2.0
 */

#include <helper_cuda.h>
// omp_* 函数管理同一个进程内的 CPU 线程。GPU 上的线程由下面的核函数启动参数决定。
#include <omp.h>
#include <stdio.h> // stdio functions are used since C++ streams aren't necessarily thread safe

using namespace std;

// a simple kernel that simply increments each array element by b
__global__ void kernelAddConstant(int *g_a, const int b)
{
    /*
     * 每次启动从自己那段显存的下标 0 开始。以两张 GPU、两个 CPU 线程为例，
     * GPU 1 上块 1 的线程 5 得到 idx = 1 × 128 + 5 = 133。
     * 这段数据从主机 a[8192] 开始，所以 g_a[133] 读到的是 a[8325] 的初值 8325。
     */
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // 加上 b = 3，写回同一个 g_a[133]，得到 8328。回传时它会落到 a[8325]。
    g_a[idx] += b;
}

// a predicate that checks whether each array element is set to its index plus b
int correctResult(int *data, const int n, const int b)
{
    // 并行区结束后只检查一次完整数组。这里的 i 是全局下标，预期 data[8325] 为 8328。
    // 任意一项不符就返回 0，全部通过才返回 1，main 用它决定程序退出码。
    for (int i = 0; i < n; i++)
        if (data[i] != i + b)
            return 0;

    return 1;
}

int main(int argc, char *argv[])
{
    /*
     * 一个进程分配一份主机数组 a。OpenMP 让多个 CPU 线程分别选卡、处理各自的一段。
     * 每个线程自行分配显存并把结果拷回原位置，最后主线程检查整个 a。
     */
    int num_gpus = 0; // number of CUDA GPUs

    printf("%s Starting...\n\n", argv[0]);

    /////////////////////////////////////////////////////////////////
    // determine the number of CUDA capable GPUs
    //
    // 接口返回 CUDA 状态码，可见的设备数写入 num_gpus。单卡也能走完整个流程。
    cudaGetDeviceCount(&num_gpus);

    if (num_gpus < 1) {
        printf("no CUDA capable devices were detected\n");
        return 1;
    }

    /////////////////////////////////////////////////////////////////
    // display CPU and GPU configuration
    //
    // omp_get_num_procs() 查询运行时可用的处理器数量。实际参加并行区的线程数要在区内查询。
    printf("number of host CPUs:\t%d\n", omp_get_num_procs());
    printf("number of CUDA devices:\t%d\n", num_gpus);

    for (int i = 0; i < num_gpus; i++) {
        cudaDeviceProp dprop;
        // 按设备编号读取属性并打印名称。每个 CPU 线程稍后单独选卡。
        cudaGetDeviceProperties(&dprop, i);
        printf("   %d: %s\n", i, dprop.name);
    }

    printf("---------------------------\n");

    /////////////////////////////////////////////////////////////////
    // initialize data
    //
    // 每多一张卡，输入增加 8192 个 int。两张卡共 16384 个元素，按每个 int 4 字节共 64 KiB。
    unsigned int n      = num_gpus * 8192;
    unsigned int nbytes = n * sizeof(int);
    int         *a      = 0; // pointer to data on the CPU
    int          b      = 3; // value by which the array is incremented
    // 主线程只分配一次主机数组。后面的 sub_a 指向它的不同位置，无需再为每段分配主机内存。
    a                   = (int *)malloc(nbytes);

    if (0 == a) {
        printf("couldn't allocate CPU memory\n");
        return 1;
    }

    // 先让每个元素等于它的全局下标，这样回读时还能检查分段偏移是否正确。
    for (unsigned int i = 0; i < n; i++)
        a[i] = i;

    ////////////////////////////////////////////////////////////////
    // run as many CPU threads as there are CUDA devices
    //   each CPU thread controls a different device, processing its
    //   portion of the data.  It's possible to use more CPU threads
    //   than there are CUDA devices, in which case several CPU
    //   threads will be allocating resources and launching kernels
    //   on the same device.  For example, try omp_set_num_threads(2*num_gpus);
    //   Recall that all variables declared inside an "omp parallel" scope are
    //   local to each CPU thread
    //
    // 这里设置后续并行区请求的 CPU 线程数。两张卡时请求 2 个线程，包含进入并行区的主线程。
    omp_set_num_threads(num_gpus); // create as many CPU threads as there are CUDA devices
// omp_set_num_threads(2*num_gpus);// create twice as many CPU threads as there
// are CUDA devices
    /*
     * parallel 让每个 CPU 线程都执行一遍下面的花括号。这里没有 for 指令，分段由代码自己做。
     * 外部的 a、n、nbytes、b 和 num_gpus 由线程共享。区内声明的普通局部变量各有一份。
     */
#pragma omp parallel
    {
        // 编号范围是 0 到实际线程数减 1。运行时可能调整线程数，分段以实际值为准。
        unsigned int cpu_thread_id   = omp_get_thread_num();
        unsigned int num_cpu_threads = omp_get_num_threads();

        // set and check the CUDA device for this CPU thread
        int gpu_id = -1;
        /*
         * cudaSetDevice 设置调用它的主机线程的当前设备，决定接下来在哪张卡分配显存和计算。
         * 两张卡、两个线程时分别选 GPU 0 和 1。若改用上面的四线程配置，编号 0、1、2、3
         * 依次选 GPU 0、1、0、1。两个线程即使选中同一张卡，也各自处理不同的数据段。
         */
        checkCudaErrors(
            cudaSetDevice(cpu_thread_id % num_gpus)); // "% num_gpus" allows more CPU threads than GPU devices
        // 返回状态由 checkCudaErrors 检查，当前设备号写入 gpu_id。各线程的打印顺序不固定。
        checkCudaErrors(cudaGetDevice(&gpu_id));
        printf("CPU thread %d (of %d) uses CUDA device %d\n", cpu_thread_id, num_cpu_threads, gpu_id);

        // d_a 保存本线程稍后申请的显存地址，sub_a 指向共享主机数组中由本线程负责的起点。
        int         *d_a   = 0; // pointer to memory on the device associated with this CPU thread
        // 两线程平分 16384 个元素。线程 0 取 a[0..8191]，线程 1 取 a[8192..16383]。
        // int * 加 8192 会自动跨过 8192 个 int，得到 &a[8192]，这里不用再乘 sizeof(int)。
        int         *sub_a = a + cpu_thread_id * n / num_cpu_threads; // pointer to this CPU thread's portion of data
        // cudaMalloc 和 cudaMemcpy 的长度按字节算。每段 8192 × 4 = 32768 字节，即 32 KiB。
        unsigned int nbytes_per_kernel = nbytes / num_cpu_threads;
        // 每段单独启动一个一维网格，每块 128 个 GPU 线程。两卡两线程时每段 8192 / 128 = 64 块。
        dim3         gpu_threads(128); // 128 threads per block
        // 块数使用整数除法，核函数也没有越界判断。本例要完整覆盖，n 必须能被 128 × 实际线程数整除。
        dim3         gpu_blocks(n / (gpu_threads.x * num_cpu_threads));

        // 在本线程选定的 GPU 上只申请一段的空间。下面先清零，随后上传的整段输入会覆盖这些零。
        checkCudaErrors(cudaMalloc((void **)&d_a, nbytes_per_kernel));
        checkCudaErrors(cudaMemset(d_a, 0, nbytes_per_kernel));
        // 以线程 1 为例，从 sub_a 开始上传，主机 a[8192] 对应设备 d_a[0]。
        checkCudaErrors(cudaMemcpy(d_a, sub_a, nbytes_per_kernel, cudaMemcpyHostToDevice));
        // 当前设备的默认流按提交顺序执行。传入的是分段后的指针，核函数无需知道 CPU 线程编号。
        kernelAddConstant<<<gpu_blocks, gpu_threads>>>(d_a, b);

        // 同一流先算完再拷回。这里的 D2H cudaMemcpy 返回时，该 CPU 线程负责的结果已写入 sub_a。
        // 例如 d_a[133] 回到 sub_a[133]，也就是 a[8325]。各线程写回的区间互不重叠。
        checkCudaErrors(cudaMemcpy(sub_a, d_a, nbytes_per_kernel, cudaMemcpyDeviceToHost));
        // 回传完成后，本线程释放自己申请的显存。主机上的 a 还要留给主线程校验。
        checkCudaErrors(cudaFree(d_a));
        // 并行区末尾有隐式屏障。所有 CPU 线程都完成自己的回传和清理后，主线程才继续往下走。
    }
    printf("---------------------------\n");

    // cudaGetLastError 只读取并清除调用线程的错误状态。这里第二次调用可能已取不到原错误，
    // 也无法汇总其他线程的启动错误。排查时应在各自启动核函数后立即检查并保存返回值。
    if (cudaSuccess != cudaGetLastError())
        printf("%s\n", cudaGetErrorString(cudaGetLastError()));

    ////////////////////////////////////////////////////////////////
    // check the result
    //
    // 各段已回到 a 的原位置，直接从下标 0 检查到 n - 1，最后只需对 a 调用一次 free。
    bool bResult = correctResult(a, n, b);

    if (a)
        free(a); // free CPU memory

    exit(bResult ? EXIT_SUCCESS : EXIT_FAILURE);
}

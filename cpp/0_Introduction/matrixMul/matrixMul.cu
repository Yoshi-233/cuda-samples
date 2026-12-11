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
 * Matrix multiplication: C = A * B.
 * Host code.
 *
 * 阅读顺序：从文件末尾的 main 看矩阵尺寸，再到 MatrixMultiply 看内存和启动配置，
 * 最后读 MatrixMulCUDA 看每个线程怎样算出 C 的一个元素。
 *
 * This sample implements matrix multiplication which makes use of shared memory
 * to ensure data reuse, the matrix multiplication is done using tiling approach.
 * It has been written for clarity of exposition to illustrate various CUDA programming
 * principles, not with the goal of providing the most performant generic kernel for matrix multiplication.
 * See also:
 * V. Volkov and J. Demmel, "Benchmarking GPUs to tune dense linear algebra,"
 * in Proc. 2008 ACM/IEEE Conf. on Supercomputing (SC '08),
 * Piscataway, NJ: IEEE Press, 2008, pp. Art. 31:1-11.
 */

// System includes
#include <assert.h>
#include <stdio.h>

// CUDA runtime
#include <cuda_runtime.h>
// The CUDA Safe runtime does not ship the profiler API; gate it on header availability.
#if defined(__has_include) && __has_include(<cuda_profiler_api.h>)
#include <cuda_profiler_api.h>
#define HAVE_CUDA_PROFILER_API 1
#endif

// Helper functions and utilities to work with CUDA
#include <helper_cuda.h>
#include <helper_functions.h>

/**
 * Matrix multiplication (CUDA Kernel) on the device: C = A * B
 * wA is A's width and wB is B's width
 */
template <int BLOCK_SIZE> __global__ void MatrixMulCUDA(float *C, float *A, float *B, int wA, int wB)
{
    // 数组按行连续存储，元素 (row, col) 的下标是 row * width + col。
    // 一个块负责 C 的一块正方形区域。线程 (tx, ty) 最终写入
    // 第 by * BLOCK_SIZE + ty 行、第 bx * BLOCK_SIZE + tx 列（行列号从 0 开始）。
    // Block index
    int bx = blockIdx.x;
    int by = blockIdx.y;

    // Thread index
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Index of the first sub-matrix of A processed by the block
    // 计算 C 的这个区域，需要 A 中对应的若干行和 B 中对应的若干列。
    // a 从 A 的这组行的最左端开始，每轮向右移 BLOCK_SIZE 个元素。
    int aBegin = wA * BLOCK_SIZE * by;

    // Index of the last sub-matrix of A processed by the block
    int aEnd = aBegin + wA - 1;

    // Step size used to iterate through the sub-matrices of A
    int aStep = BLOCK_SIZE;

    // Index of the first sub-matrix of B processed by the block
    // b 从 B 的这组列的顶端开始，每轮向下移 BLOCK_SIZE 行，所以步长要乘行宽 wB。
    int bBegin = BLOCK_SIZE * bx;

    // Step size used to iterate through the sub-matrices of B
    int bStep = BLOCK_SIZE * wB;

    // Csub is used to store the element of the block sub-matrix
    // that is computed by the thread
    // 每个线程保有自己的部分和 Csub。每轮只算一段点积，循环结束才得到完整的 C[row, col]。
    float Csub = 0;

    // Loop over all the sub-matrices of A and B
    // required to compute the block sub-matrix
    for (int a = aBegin, b = bBegin; a <= aEnd; a += aStep, b += bStep) {
        // Declaration of the shared memory array As used to
        // store the sub-matrix of A
        __shared__ float As[BLOCK_SIZE][BLOCK_SIZE];

        // Declaration of the shared memory array Bs used to
        // store the sub-matrix of B
        __shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];

        // Load the matrices from device memory
        // to shared memory; each thread loads
        // one element of each matrix
        // 每个线程各搬一个 A 元素和一个 B 元素。同一块的线程共同填满 As、Bs 两张小表。
        As[ty][tx] = A[a + wA * ty + tx];
        Bs[ty][tx] = B[b + wB * ty + tx];

        // Synchronize to make sure the matrices are loaded
        // 第一次同步等本块所有线程写完 As、Bs，接下来才能读取其他线程搬进来的元素。
        __syncthreads();

        // Multiply the two matrices together;
        // each thread computes one element
        // of the block sub-matrix
        // 取 As 的第 ty 行和 Bs 的第 tx 列做点积。BLOCK_SIZE 编译时已知，允许展开内层循环。
#pragma unroll

        for (int k = 0; k < BLOCK_SIZE; ++k) {
            Csub += As[ty][k] * Bs[k][tx];
        }

        // Synchronize to make sure that the preceding
        // computation is done before loading two new
        // sub-matrices of A and B in the next iteration
        // 第二次同步等本块所有线程用完当前数据，避免快线程提前用下一轮数据覆盖 As、Bs。
        __syncthreads();
    }

    // Write the block sub-matrix to device memory;
    // each thread writes one element
    // c 是当前输出块左上角的一维下标。C 和 B 的列数相同，所以这里也用 wB 作行宽。
    int c               = wB * BLOCK_SIZE * by + BLOCK_SIZE * bx;
    C[c + wB * ty + tx] = Csub;
}

void ConstantInit(float *data, int size, float val)
{
    // 在 CPU 上初始化输入。所有元素取同一常数，后面就能直接算出 C 的理论值。
    for (int i = 0; i < size; ++i) {
        data[i] = val;
    }
}

/**
 * Run a simple test of matrix multiplication using CUDA
 */
int MatrixMultiply(int argc, char **argv, int block_size, const dim3 &dimsA, const dim3 &dimsB)
{
    // Allocate host memory for matrices A and B
    // size_A 的单位是元素，mem_size_A 的单位是字节。h_ 开头的缓冲区由 CPU 使用。
    // cudaMallocHost 分配锁页主机内存，供后面的 cudaMemcpyAsync 传输数据。
    unsigned int size_A     = dimsA.x * dimsA.y;
    unsigned int mem_size_A = sizeof(float) * size_A;
    float       *h_A;
    checkCudaErrors(cudaMallocHost(&h_A, mem_size_A, 0));
    unsigned int size_B     = dimsB.x * dimsB.y;
    unsigned int mem_size_B = sizeof(float) * size_B;
    float       *h_B;
    checkCudaErrors(cudaMallocHost(&h_B, mem_size_B, 0));
    cudaStream_t stream;

    // Initialize host memory
    const float valB = 0.01f;
    ConstantInit(h_A, size_A, 1.0f);
    ConstantInit(h_B, size_B, valB);

    // Allocate device memory
    float *d_A, *d_B, *d_C;

    // Allocate host matrix C
    // C 取 A 的行数、B 的列数。dim3 在这里仅记录形状，取 x 为列数、y 为行数。
    dim3         dimsC(dimsB.x, dimsA.y, 1);
    unsigned int mem_size_C = dimsC.x * dimsC.y * sizeof(float);
    float       *h_C;
    checkCudaErrors(cudaMallocHost(&h_C, mem_size_C, 0));

    if (h_C == NULL) {
        fprintf(stderr, "Failed to allocate host matrix C!\n");
        exit(EXIT_FAILURE);
    }

    // d_ 开头的是单独分配的设备缓冲区。GPU 读 d_A、d_B，写 d_C，CPU 通过拷贝取回结果。
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&d_A), mem_size_A));
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&d_B), mem_size_B));
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&d_C), mem_size_C));
    // Allocate CUDA events that we'll use for timing
    // 创建两个支持计时的事件。稍后 GPU 在同一条流中执行到各自的标记时，才记录相应的时间点。
    cudaEvent_t start, stop;
    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));

    checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // copy host memory to device
    // 拷贝和后面的核函数被提交到同一个流，GPU 会先完成两次拷入，再执行乘法。
    checkCudaErrors(cudaMemcpyAsync(d_A, h_A, mem_size_A, cudaMemcpyHostToDevice, stream));
    checkCudaErrors(cudaMemcpyAsync(d_B, h_B, mem_size_B, cudaMemcpyHostToDevice, stream));

    // Setup execution parameters
    // threads 指一个块内的线程布局，grid 指整个网格的块数。默认每块 32×32 个线程。
    // 默认 C 有 640 列、320 行，所以 grid.x = 640/32 = 20，grid.y = 320/32 = 10。
    // grid 用整数除法，内核也没有给边缘补零。自定义尺寸时，行数、列数和点积长度都要取块边长的正整数倍。
    dim3 threads(block_size, block_size);
    dim3 grid(dimsB.x / threads.x, dimsA.y / threads.y);

    // Create and start timer
    printf("Computing result using CUDA Kernel...\n");

    // Performs warmup operation using matrixMul CUDA kernel
    // <32> 选用编译期的块边长。<<<grid, threads, 0, stream>>> 依次指定网格、线程块、
    // 动态共享内存字节数和流。As、Bs 已按模板大小静态声明，此处额外申请 0 字节。
    if (block_size == 16) {
        MatrixMulCUDA<16><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
    }
    else {
        MatrixMulCUDA<32><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
    }

    printf("done\n");
    // 核函数启动是异步的。这里等第一次乘法真正完成，再开始正式计时，把首次运行的开销留在预热阶段。
    checkCudaErrors(cudaStreamSynchronize(stream));

    // Record the start event
    // 流中的顺序：拷入 A、B → 预热一次 → start → 正式乘法 300 次 → stop → 拷回 C。
    checkCudaErrors(cudaEventRecord(start, stream));

    // Execute the kernel
    // CPU 连续提交 nIter 次，GPU 在同一条流里依次执行。重复计时可以减小单次运行波动对平均值的影响。
    // 每次都用同一份 A、B 重新计算完整的 C，并覆盖 d_C。循环结束后保留的是最后一次的结果。
    int nIter = 300;

    for (int j = 0; j < nIter; j++) {
        if (block_size == 16) {
            MatrixMulCUDA<16><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
        }
        else {
            MatrixMulCUDA<32><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x);
        }
    }

    // Record the stop event
    // 把 stop 排在第 300 次乘法之后。CPU 提交这个标记时，GPU 可能还在做前面的乘法。
    checkCudaErrors(cudaEventRecord(stop, stream));

    // Wait for the stop event to complete
    // CPU 等 GPU 执行到 stop，再读取两个事件的时间差。这样量到的是流中这段工作的实际经过时间。
    checkCudaErrors(cudaEventSynchronize(stop));

    float msecTotal = 0.0f;
    // CUDA 通过 &msecTotal 写回总毫秒数。两端的内存拷贝、预热以及后续的 CPU 结果校验都在区间之外。
    checkCudaErrors(cudaEventElapsedTime(&msecTotal, start, stop));

    // Compute and print the performance
    // Time 是平均每次矩阵乘法的毫秒数。例如总共耗时 300 ms，除以 300 次就是 1 ms/次。
    float  msecPerMatrixMul = msecTotal / nIter;
    // Size 按浮点运算次数（FLOP）计。C 有 hA × wB 个元素，每个元素是长度为 wA 的点积。
    // 每步 Csub += a * b 按 1 乘 + 1 加计作 2 FLOP，即使用一条融合乘加指令执行，也沿用这个计数。
    // 默认 C 有 320 行、640 列，点积长度为 320，所以每次乘法有 320 × 640 × 320 × 2 = 131072000 FLOP。
    double flopsPerMatrixMul =
        2.0 * static_cast<double>(dimsA.x) * static_cast<double>(dimsA.y) * static_cast<double>(dimsB.x);
    // Performance 是每秒完成多少十亿次浮点运算。分子乘 10^-9 把 FLOP 换成 GFLOP，分母除以 1000 把 ms 换成 s。
    // 沿用上面假设的 1 ms/次，默认尺寸的吞吐量就是 0.131072 GFLOP ÷ 0.001 s = 131.072 GFLOP/s。
    double gigaFlops = (flopsPerMatrixMul * 1.0e-9f) / (msecPerMatrixMul / 1000.0f);
    // WorkgroupSize 是每个线程块的线程数。默认 threads.x × threads.y = 32 × 32 = 1024。
    printf("Performance= %.2f GFlop/s, Time= %.3f msec, Size= %.0f Ops,"
           " WorkgroupSize= %u threads/block\n",
           gigaFlops,
           msecPerMatrixMul,
           flopsPerMatrixMul,
           threads.x * threads.y);

    // Copy result from device to host
    // 等待这个流的拷回操作完成后，CPU 才能读取 h_C 做校验。
    checkCudaErrors(cudaMemcpyAsync(h_C, d_C, mem_size_C, cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));

    printf("Checking computed result for correctness: ");
    bool correct = true;

    // test relative error by the formula
    //     |<x, y>_cpu - <x,y>_gpu|/<|x|, |y|>  < eps
    double eps = 1.e-6; // machine zero

    // A 元素全是 1，B 元素全是 valB，所以 C 的每个元素理论上都是 wA * valB。
    // 下面把绝对误差除以结果绝对值和点积长度，再与本示例设定的容差 eps 比较。
    for (int i = 0; i < static_cast<int>(dimsC.x * dimsC.y); i++) {
        double abs_err    = fabs(h_C[i] - (dimsA.x * valB));
        double dot_length = dimsA.x;
        double abs_val    = fabs(h_C[i]);
        double rel_err    = abs_err / abs_val / dot_length;

        if (rel_err > eps) {
            printf("Error! Matrix[%05d]=%.8f, ref=%.8f error term is > %E\n", i, h_C[i], dimsA.x * valB, eps);
            correct = false;
        }
    }

    printf("%s\n", correct ? "Result = PASS" : "Result = FAIL");

    // Clean up memory
    // 锁页主机缓冲区用 cudaFreeHost 释放，设备缓冲区用 cudaFree 释放，计时事件用 cudaEventDestroy 销毁。
    checkCudaErrors(cudaFreeHost(h_A));
    checkCudaErrors(cudaFreeHost(h_B));
    checkCudaErrors(cudaFreeHost(h_C));
    checkCudaErrors(cudaFree(d_A));
    checkCudaErrors(cudaFree(d_B));
    checkCudaErrors(cudaFree(d_C));
    checkCudaErrors(cudaEventDestroy(start));
    checkCudaErrors(cudaEventDestroy(stop));
    printf("\nNOTE: The CUDA Samples are not meant for performance "
           "measurements. Results may vary when GPU Boost is enabled.\n");

    if (correct) {
        return EXIT_SUCCESS;
    }
    else {
        return EXIT_FAILURE;
    }
}


/**
 * Program main
 */
int main(int argc, char **argv)
{
    printf("[Matrix Multiply Using CUDA] - Starting...\n");

    // argc 是参数个数（含程序名），argv[0] 是程序名，argv[1] 起是用户输入的各个参数。
    // checkCmdLineFlag 是 CUDA Samples 的辅助函数（Common/helper_string.h），返回指定选项是否出现。
    // 例如运行 ./build/matrixMul/matrixMul -help 会进入此分支，打印用法后退出。
    if (checkCmdLineFlag(argc, (const char **)argv, "help") || checkCmdLineFlag(argc, (const char **)argv, "?")) {
        printf("Usage -device=n (n >= 0 for deviceID)\n");
        printf("      -wA=WidthA -hA=HeightA (Width x Height of Matrix A)\n");
        printf("      -wB=WidthB -hB=HeightB (Width x Height of Matrix B)\n");
        printf("  Note: Outer matrix dimensions of A & B matrices"
               " must be equal.\n");

        exit(EXIT_SUCCESS);
    }

    // This will pick the best possible CUDA capable device, otherwise
    // override the device ID based on input provided at the command line
    int dev = findCudaDevice(argc, (const char **)argv);

    int block_size = 32;

    // dim3(x, y, z) 只保存三个尺寸值。这里 x 是矩阵宽度（列数），y 是高度（行数），二维矩阵取 z=1。
    // 默认 A 宽 320、高 320，B 宽 640、高 320。按数学上的“行数 × 列数”写，就是 A(320×320) 乘 B(320×640)。
    dim3 dimsA(5 * 2 * block_size, 5 * 2 * block_size, 1);
    dim3 dimsB(5 * 4 * block_size, 5 * 2 * block_size, 1);

    // width of Matrix A
    // 例如从仓库根目录运行 ./build/matrixMul/matrixMul -wA=96 -hA=64 -wB=128 -hB=96
    // 对于参数 "-wA=96"，checkCmdLineFlag(..., "wA") 返回 true，getCmdLineArgumentInt 再读出整数 96。
    // 下面四个 if 分别覆盖 A、B 的宽和高。省略哪个选项，那个尺寸就沿用上面的默认值。
    if (checkCmdLineFlag(argc, (const char **)argv, "wA")) {
        dimsA.x = getCmdLineArgumentInt(argc, (const char **)argv, "wA");
    }

    // height of Matrix A
    if (checkCmdLineFlag(argc, (const char **)argv, "hA")) {
        dimsA.y = getCmdLineArgumentInt(argc, (const char **)argv, "hA");
    }

    // width of Matrix B
    if (checkCmdLineFlag(argc, (const char **)argv, "wB")) {
        dimsB.x = getCmdLineArgumentInt(argc, (const char **)argv, "wB");
    }

    // height of Matrix B
    if (checkCmdLineFlag(argc, (const char **)argv, "hB")) {
        dimsB.y = getCmdLineArgumentInt(argc, (const char **)argv, "hB");
    }

    // 相乘条件是 A 的列数 wA 等于 B 的行数 hB，也就是两个矩阵的内维相等。
    // 上例按行×列是 (64×96) 乘 (96×128)，得到 C(64×128)。下面的检查只验证公共维度是否相等。
    if (dimsA.x != dimsB.y) {
        printf("Error: outer matrix dimensions must be equal. (%d != %d)\n", dimsA.x, dimsB.y);
        exit(EXIT_FAILURE);
    }

    printf("MatrixA(%d,%d), MatrixB(%d,%d)\n", dimsA.x, dimsA.y, dimsB.x, dimsB.y);

#ifdef HAVE_CUDA_PROFILER_API
    checkCudaErrors(cudaProfilerStart());
#endif
    int matrix_result = MatrixMultiply(argc, argv, block_size, dimsA, dimsB);
#ifdef HAVE_CUDA_PROFILER_API
    checkCudaErrors(cudaProfilerStop());
#endif

    exit(matrix_result);
}

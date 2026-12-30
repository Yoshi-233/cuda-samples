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
 * This sample implements a conjugate gradient solver on GPU
 * using CUBLAS and CUSPARSE with CUDA Graphs
 *
 */

// includes, system
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Using updated (v2) interfaces to cublas */
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>

// Utilities and system includes
#include <helper_cuda.h>      // helper function CUDA error checking and initialization
#include <helper_functions.h> // helper for shared functions common to CUDA Samples

const char *sSDKname = "conjugateGradientCudaGraphs";

// 【第 1 讲】先读 main 中的 N 和 nz，再看 genTridiag，最后从 initVectors 跟到首次打印 residual。
// 同目录 conjugateGradientCudaGraphs.html 能切换手算矩阵与 T400 的首轮记录。下标都从 0 开始。
// 打开图捕获时，初始化和第一次迭代仍照常执行。后续迭代如何复用图留给第 2 讲。
#ifndef WITH_GRAPH
#define WITH_GRAPH 1
#endif

/* genTridiag: generate a random tridiagonal symmetric matrix */
// 【把 A 压成三个数组】每行只保存主对角线及左右紧邻的位置。取固定主对角为 10、两侧为 1 的小例子，
// 第 0 行 [10,1,0,0]，第 1 行 [1,10,1,0]，第 2 行 [0,1,10,1]，第 3 行 [0,0,1,10]。
// 压缩后 I = [0,2,5,8,10]，J = [0,1, 0,1,2, 1,2,3, 2,3]，val = [10,1, 1,10,1, 1,10,1, 1,10]。
// I 给出行边界，J 给出所在列，val 存系数。原程序实际用 rand() 生成系数，小例子仅供手算对照。
void genTridiag(int *I, int *J, float *val, int N, int nz)
{
    // 第 0 行没有左邻居，先填第 0、1 列两个位置。第 1 行就从压缩数组下标 2 开始。
    I[0] = 0, J[0] = 0, J[1] = 1;
    val[0] = (float)rand() / RAND_MAX + 10.0f;
    val[1] = (float)rand() / RAND_MAX;
    int start;

    for (int i = 1; i < N; i++) {
        if (i > 1) {
            // 中间行各有三个位置。I[2] = I[1] + 3 = 5，I[3] = 8，故第 2 行占用 [5, 8)，即 5、6、7。
            I[i] = I[i - 1] + 3;
        }
        else {
            I[1] = 2;
        }

        // start 与 I[i] 指向同一行的开头。i = 2 时得到 5。J[5] = 1、J[6] = 2、J[7] = 3。
        start        = (i - 1) * 3 + 2;
        J[start]     = i - 1;
        J[start + 1] = i;

        // 最后一行没有右邻居，若再写一项就会超过 nz。
        if (i < N - 1) {
            J[start + 2] = i + 1;
        }

        // A[2][1] 直接取上一行的 A[1][2]。每对上下对角元素这样共用同一个随机值，使整个矩阵对称。
        val[start]     = val[start - 1];
        // 主对角在 [10,11]，其余两项各在 [0,1]。对称、对角为正并且严格对角占优，保证 A 正定，适合 CG。
        val[start + 1] = (float)rand() / RAND_MAX + 10.0f;

        if (i < N - 1) {
            val[start + 2] = (float)rand() / RAND_MAX;
        }
    }

    // 额外的 I[N] 表示最后一行的结束位置，数值等于总存储项数。这样最后一行也能用 I[i+1] 作右界。
    I[N] = nz;
}

// 【初始状态】注意调用处给 rhs 形参传的是 d_r。先让残差数组装下右端向量 b，再原地减掉 A*x。
__global__ void initVectors(float *rhs, float *x, int N)
{
    size_t gid = blockIdx.x * blockDim.x + threadIdx.x;

    // 本次 T400 选到 6 块 × 1024 线程。块 0 的线程 2 从下标 2 开始，下一次处理 2 + 6144 = 6146。
    // 这个编号只解释自定义初始化核函数。后面 cuSPARSE 和 cuBLAS 各自决定怎样给线程分工。
    for (size_t i = gid; i < N; i += gridDim.x * blockDim.x) {
        rhs[i] = 1.0;
        x[i]   = 0.0;
    }
}

// 【一个标量除法】看调用处的三个实参。首轮传入 d_r1、d_dot、d_a，写出本轮步长。
// 后续迭代还会用同一函数计算方向更新系数。这里形参 b 指向一个 float，与方程右端向量 b 分开理解。
__global__ void r1_div_x(float *r1, float *r0, float *b)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid == 0) {
        b[0] = r1[0] / r0[0];
    }
}

// 算出负步长，供后面的加法接口做减法。一个线程就够，数值留在显存中，同流的下一步可直接使用。
__global__ void a_minus(float *a, float *na)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid == 0) {
        na[0] = -(a[0]);
    }
}

// 【目标】给出稀疏矩阵 A 和右端 b，求一个向量 x，使 A*x 尽量接近 b。首轮从全零的 x 开始。
int main(int argc, char **argv)
{
    int         N = 0, nz = 0, *I = NULL, *J = NULL;
    float      *val      = NULL;
    // 循环拿残差的平方和与 tol² 比较。打印时开平方，所以屏幕上的 residual 和 tol 在同一尺度。
    const float tol      = 1e-5f;
    const int   max_iter = 10000;
    float      *x;
    float      *rhs;
    float       r1;

    int   *d_col, *d_row;
    float *d_val, *d_x;
    // d_r 保存每行还差多少，d_p 保存搜索方向，d_Ax 是临时向量。首轮中它会先后存 A*x 和 A*p。
    float *d_r, *d_p, *d_Ax;
    int    k;
    float  alpha, beta, alpham1;

    cudaStream_t stream1, streamForGraph;

    // This will pick the best possible CUDA capable device
    cudaDeviceProp deviceProp;
    int            devID = findCudaDevice(argc, (const char **)argv);

    if (devID < 0) {
        printf("exiting...\n");
        exit(EXIT_SUCCESS);
    }

    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, devID));

    // Statistics about the GPU device
    printf("> GPU device has %d Multi-Processors, SM %d.%d compute capabilities\n\n",
           deviceProp.multiProcessorCount,
           deviceProp.major,
           deviceProp.minor);

    /* Generate a random tridiagonal symmetric matrix in CSR format */
    // N 同时是矩阵的行数、列数和每个向量的长度。若把所有零也存成 float，A 需要 2^20 × 2^20 × 4 字节，即 4 TiB。
    N  = 1048576;
    // 首尾各 2 项，中间每行 3 项，nz = 3,145,726。仅 I、J、val 合计 29,360,116 字节，约 28 MiB。
    nz = (N - 2) * 3 + 4;
    // 这三个是主机锁页数组，生成后复制到 d_row、d_col、d_val。使用完分别配对 cudaFreeHost 与 cudaFree。
    checkCudaErrors(cudaMallocHost(&I, sizeof(int) * (N + 1)));
    checkCudaErrors(cudaMallocHost(&J, sizeof(int) * nz));
    checkCudaErrors(cudaMallocHost(&val, sizeof(float) * nz));
    genTridiag(I, J, val, N, nz);

    checkCudaErrors(cudaMallocHost(&x, sizeof(float) * N));
    rhs = (float *)malloc(sizeof(float) * N);

    // CPU 保留 rhs 用于最后逐行验证，x 之后接收设备端返回的解。设备上另有 initVectors 生成初值。
    for (int i = 0; i < N; i++) {
        rhs[i] = 1.0;
        x[i]   = 0.0;
    }

    /* Get handle to the CUBLAS context */
    // 两个库各有句柄，各自保存流、标量指针模式等状态。函数的状态码交给 checkCudaErrors 检查。
    cublasHandle_t cublasHandle = 0;
    cublasStatus_t cublasStatus;
    cublasStatus = cublasCreate(&cublasHandle);

    checkCudaErrors(cublasStatus);

    /* Get handle to the CUSPARSE context */
    cusparseHandle_t cusparseHandle = 0;
    cusparseStatus_t cusparseStatus;
    cusparseStatus = cusparseCreate(&cusparseHandle);

    checkCudaErrors(cusparseStatus);

    checkCudaErrors(cudaStreamCreate(&stream1));

    checkCudaErrors(cudaMalloc((void **)&d_col, nz * sizeof(int)));
    checkCudaErrors(cudaMalloc((void **)&d_row, (N + 1) * sizeof(int)));
    checkCudaErrors(cudaMalloc((void **)&d_val, nz * sizeof(float)));
    checkCudaErrors(cudaMalloc((void **)&d_x, N * sizeof(float)));
    checkCudaErrors(cudaMalloc((void **)&d_r, N * sizeof(float)));
    checkCudaErrors(cudaMalloc((void **)&d_p, N * sizeof(float)));
    checkCudaErrors(cudaMalloc((void **)&d_Ax, N * sizeof(float)));

    // 注意单个标量与整条向量的区别。d_r 有 N 个 float，而 d_r1 和 d_r0 分别只存新、旧的一份平方和。
    // d_dot 存 p 与 A*p 的点积，d_a 和 d_na 存步长与负步长，d_b 是后续要用的方向系数。
    float *d_r1, *d_r0, *d_dot, *d_a, *d_na, *d_b;
    checkCudaErrors(cudaMalloc((void **)&d_r1, sizeof(float)));
    checkCudaErrors(cudaMalloc((void **)&d_r0, sizeof(float)));
    checkCudaErrors(cudaMalloc((void **)&d_dot, sizeof(float)));
    checkCudaErrors(cudaMalloc((void **)&d_a, sizeof(float)));
    checkCudaErrors(cudaMalloc((void **)&d_na, sizeof(float)));
    checkCudaErrors(cudaMalloc((void **)&d_b, sizeof(float)));

    /* Wrap raw data into cuSPARSE generic API objects */
    cusparseSpMatDescr_t matA = NULL;
    // 【描述符】matA 指明形状、索引格式及三个已有设备地址。这里只描述如何解释显存，数据还没拷进去。
    checkCudaErrors(cusparseCreateCsr(&matA,
                                      N,
                                      N,
                                      nz,
                                      d_row,
                                      d_col,
                                      d_val,
                                      // 行偏移和列号都用 32 位整数，下标从 0 开始，系数用 32 位实数。
                                      CUSPARSE_INDEX_32I,
                                      CUSPARSE_INDEX_32I,
                                      CUSPARSE_INDEX_BASE_ZERO,
                                      CUDA_R_32F));
    cusparseDnVecDescr_t vecx = NULL;
    // vecx、vecp、vecAx 各自引用一段长为 N 的设备向量。写 vecAx 的结果可直接通过 d_Ax 交给 cuBLAS。
    // 销毁这些描述符和释放实际显存是两件事。参见末尾的 cusparseDestroyDnVec 和 cudaFree。
    checkCudaErrors(cusparseCreateDnVec(&vecx, N, d_x, CUDA_R_32F));
    cusparseDnVecDescr_t vecp = NULL;
    checkCudaErrors(cusparseCreateDnVec(&vecp, N, d_p, CUDA_R_32F));
    cusparseDnVecDescr_t vecAx = NULL;
    checkCudaErrors(cusparseCreateDnVec(&vecAx, N, d_Ax, CUDA_R_32F));

    /* Allocate workspace for cuSPARSE */
    size_t bufferSize = 0;
    // 先查询 SpMV 需要的临时空间字节数，后面多次乘法共用这块 buffer。本次 T400 配套库返回 12292 字节。
    // 原例在查询之后才给 alpha、beta 赋值。自己写时可提前初始化，保持查询和后面执行时参数一致。
    checkCudaErrors(cusparseSpMV_bufferSize(cusparseHandle,
                                            CUSPARSE_OPERATION_NON_TRANSPOSE,
                                            &alpha,
                                            matA,
                                            vecx,
                                            &beta,
                                            vecAx,
                                            CUDA_R_32F,
                                            CUSPARSE_SPMV_ALG_DEFAULT,
                                            &bufferSize));
    void *buffer = NULL;
    checkCudaErrors(cudaMalloc(&buffer, bufferSize));

    // 这里还创建了一份旧式 descr。下方通用接口实际传入的是 matA，跟踪数据流时认准参数名。
    cusparseMatDescr_t descr = 0;
    checkCudaErrors(cusparseCreateMatDescr(&descr));

    checkCudaErrors(cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL));
    checkCudaErrors(cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO));

    int numBlocks = 0, blockSize = 0;
    checkCudaErrors(cudaOccupancyMaxPotentialBlockSize(&numBlocks, &blockSize, initVectors));

    // 连续把列号、行偏移和系数送到同一条流。下面两个库也绑定 stream1，第一次读 A 时拷贝已按序完成。
    checkCudaErrors(cudaMemcpyAsync(d_col, J, nz * sizeof(int), cudaMemcpyHostToDevice, stream1));
    checkCudaErrors(cudaMemcpyAsync(d_row, I, (N + 1) * sizeof(int), cudaMemcpyHostToDevice, stream1));
    checkCudaErrors(cudaMemcpyAsync(d_val, val, nz * sizeof(float), cudaMemcpyHostToDevice, stream1));

    // d_r 的内容先设成全 1，d_x 全 0。以第 2 行为例，此时两个数分别为 1 和 0。
    initVectors<<<numBlocks, blockSize, 0, stream1>>>(d_r, d_x, N);

    // 这三个主机常数控制库调用。这里的 alpha = 1、beta = 0 与迭代中计算出来的 d_a、d_b 用途不同。
    alpha   = 1.0;
    alpham1 = -1.0;
    beta    = 0.0;

    checkCudaErrors(cusparseSetStream(cusparseHandle, stream1));
    // 【第一次稀疏乘】Y = alpha * A * X + beta * Y。此处 X 是 vecx，Y 是 vecAx，直接用 A*x 覆盖输出。
    // 例如第 2 行只取 x[1]、x[2]、x[3]。x 全为 0，所以 d_Ax[2] = 0。可对照末尾 CPU 的逐行累加。
    checkCudaErrors(cusparseSpMV(cusparseHandle,
                                 CUSPARSE_OPERATION_NON_TRANSPOSE,
                                 &alpha,
                                 matA,
                                 vecx,
                                 &beta,
                                 vecAx,
                                 CUDA_R_32F,
                                 CUSPARSE_SPMV_ALG_DEFAULT,
                                 buffer));

    checkCudaErrors(cublasSetStream(cublasHandle, stream1));
    // SAXPY 对每个元素做 Y = a*X + Y。这里 a = -1，两个步长 1 表示连续取数，d_r 变为 b - A*x。
    checkCudaErrors(cublasSaxpy(cublasHandle, N, &alpham1, d_Ax, 1, d_r, 1));

    // 只改 cuBLAS 句柄的标量指针模式。前一行从主机读 &alpham1，下一行把点积写到设备地址 d_r1。
    // cuSPARSE 的句柄仍用自己的主机指针模式，所以稍后继续接收 &alpha 和 &beta。
    checkCudaErrors(cublasSetPointerMode(cublasHandle, CUBLAS_POINTER_MODE_DEVICE));
    // 把残差与自身做点积。初始有 N 个 1，所以 d_r1[0] = N，初始残差范数是 sqrt(N) = 1024。
    checkCudaErrors(cublasSdot(cublasHandle, N, d_r, 1, d_r, 1, d_r1));

    k = 1;
    // First Iteration when k=1 starts
    // 【第一轮】初始方向 p = r。向量复制后有独立的 d_p，后续更新 d_r 时仍可使用原来的方向。
    checkCudaErrors(cublasScopy(cublasHandle, N, d_r, 1, d_p, 1));
    // 【第二次稀疏乘】输入换成 vecp，输出仍写 vecAx。第一次的 A*x 已被消耗，现在 d_Ax 表示 q = A*p。
    // 本机跟踪的第 2 行约为 0.798440 × 1 + 10.911648 × 1 + 0.197551 × 1，得到 q[2] ≈ 11.90764。
    // 若换成开头的四行小例子，则 q = [11,12,12,11]。只看一行能算出 q[2]，还不能决定全局步长。
    checkCudaErrors(cusparseSpMV(cusparseHandle,
                                 CUSPARSE_OPERATION_NON_TRANSPOSE,
                                 &alpha,
                                 matA,
                                 vecp,
                                 &beta,
                                 vecAx,
                                 CUDA_R_32F,
                                 CUSPARSE_SPMV_ALG_DEFAULT,
                                 buffer));

    // p 与 q 在所有行上做点积。四行小例子为 11 + 12 + 12 + 11 = 46。原始规模本次得到 12058323。
    checkCudaErrors(cublasSdot(cublasHandle, N, d_p, 1, d_Ax, 1, d_dot));

    // 步长 a = (r·r)/(p·q)。小例子为 4/46 = 2/23，原例本次为 1048576/12058323 ≈ 0.08695869。
    r1_div_x<<<1, 1, 0, stream1>>>(d_r1, d_dot, d_a);

    // x ← x + a*p。首轮所有方向分量都为 1，原来的 x 全为 0，每个新分量都等于同一个步长。
    checkCudaErrors(cublasSaxpy(cublasHandle, N, d_a, d_p, 1, d_x, 1));

    // 自定义核函数给显存里的步长取负号，不需要把点积拷回 CPU 做一次除法再传回来。
    a_minus<<<1, 1, 0, stream1>>>(d_a, d_na);

    // r ← r - a*q，因为 b - A*(x+a*p) = (b-A*x) - a*A*p。q 已经算过，不用再启动一次稀疏乘。
    // 小例子第 2 行为 1 - 12 × 2/23 = -1/23。原例对应 d_r[2] ≈ -0.03547275，负号表示这行算高了。
    checkCudaErrors(cublasSaxpy(cublasHandle, N, d_na, d_Ax, 1, d_r, 1));

    // 先把旧平方和保存到 d_r0 再覆盖 d_r1。下一轮要同时用到这两个标量的值。
    checkCudaErrors(cudaMemcpyAsync(d_r0, d_r1, sizeof(float), cudaMemcpyDeviceToDevice, stream1));

    // 小例子 r = [1,-1,-1,1]/23，平方和为 4/529。本次原例 d_r1[0] ≈ 1980.144775。
    checkCudaErrors(cublasSdot(cublasHandle, N, d_r, 1, d_r, 1, d_r1));

    // 本轮只回传 4 字节，主机等待 stream1 已提交的工作完成后再读 r1。完整解向量稍后才回传。
    checkCudaErrors(cudaMemcpyAsync(&r1, d_r1, sizeof(float), cudaMemcpyDeviceToHost, stream1));
    checkCudaErrors(cudaStreamSynchronize(stream1));
    // 打印的是整个残差向量的二范数。小例子为 2/23，原例本轮约 44.49882。单行的正负残差不能直接拿来比较。
    printf("iteration = %3d, residual = %e\n", k, sqrt(r1));
    // First Iteration when k=1 ends
    k++;

    // 【第 2 讲】配合本目录 conjugateGradientCudaGraphs.html 的“回放”部分，跟踪下标 2。
    // 首轮没有更早的搜索方向可用，直接用 p = r 起步。此时才同时有了上轮方向和两次残差平方和。
    // WITH_GRAPH 是编译期开关，默认值为 1。编译时传 -DWITH_GRAPH=0 才会改走后面的 #else。
#if WITH_GRAPH
    // 上次同步后 k 已加到 2。四行手算例中 x 全是 2/23，r = [1,-1,-1,1]/23，p 仍全是 1。
    cudaGraph_t initGraph;
    // stream1 先执行第一轮，随后用于捕获。streamForGraph 接收实例化后的整图启动。
    // 两条流分开便于看清用途，CUDA 也允许结束捕获后用原流启动图。
    checkCudaErrors(cudaStreamCreate(&streamForGraph));
    // 两个库都把后续 GPU 工作提交到 stream1，才能和自定义核函数、拷贝一起进入同一张图。
    checkCudaErrors(cublasSetStream(cublasHandle, stream1));
    checkCudaErrors(cusparseSetStream(cusparseHandle, stream1));
    // 从这里到 EndCapture，主机仍逐句调用 API，但提交到捕获流的 GPU 工作只被记录。第 2 轮还没算。
    // Global 约束捕获期间其他主机线程也要遵守的部分 API 使用限制。不会自动把其他流的工作全录进来。
    checkCudaErrors(cudaStreamBeginCapture(stream1, cudaStreamCaptureModeGlobal));

    // 【更新方向 1/3】回放时只有块 0 的线程 0 做这次除法，把系数写入显存中的单个 float。
    // d_b[0] = 新残差平方和 / 旧残差平方和。分子和分母都没有开方。不要把它和方程的右端向量 b 混淆。
    // 四行例中为 (4/529)/4 = 1/529。原始规模的第 2 轮约为 1980.144775/1048576 = 0.001888413。
    r1_div_x<<<1, 1, 0, stream1>>>(d_r1, d_r0, d_b);
    // 【更新方向 2/3】设置的是 cuBLAS 句柄解释标量指针的方式。这里 d_b 是设备地址，要在每次回放时读值。
    // 切换模式本身由 CPU 在捕获时完成。本次实测这几次 SetPointerMode 没有新增图节点。
    cublasSetPointerMode(cublasHandle, CUBLAS_POINTER_MODE_DEVICE);
    // Sscal 按步长 1 访问 N 个连续分量，原地计算 d_p[i] *= d_b[0]。四行例中 d_p[2] 从 1 变为 1/529。
    checkCudaErrors(cublasSscal(cublasHandle, N, d_b, d_p, 1));
    // 【更新方向 3/3】这里给 SAXPY 的系数是 CPU 变量 alpha 的地址，切回 HOST。捕获时记下它的值 1。
    // 模式切换只涉及标量的来源。两个长度为 N 的向量 d_r、d_p 始终在 GPU 上。
    cublasSetPointerMode(cublasHandle, CUBLAS_POINTER_MODE_HOST);
    // SAXPY 的最后一个向量是输出，d_p[i] = 1 * d_r[i] + d_p[i]。结合上一行缩放，p新 = r + d_b * p旧。
    // 四行例中 d_p[2] = -1/23 + 1/529 = -22/529，得到新方向 [24,-22,-22,24]/529。
    // T400 跟踪的原例第 2 轮中，d_p[2] ≈ -0.03547275 + 0.001888413 × 1 = -0.03358434。
    checkCudaErrors(cublasSaxpy(cublasHandle, N, &alpha, d_r, 1, d_p, 1));
    // 后面 Sdot 把标量结果写到 d_dot 或 d_r1，SAXPY 也要读取步长 d_a 和 d_na，所以恢复 DEVICE。
    // 让 Sdot 直接返回主机标量会要求同步。此处先在 GPU 完成整轮，末尾另录一次回传。
    cublasSetPointerMode(cublasHandle, CUBLAS_POINTER_MODE_DEVICE);

    // cuSPARSE 独立管理自己的指针模式。SpMV 仍用主机的 &alpha、&beta，即 1、0。
    checkCudaErrors(cusparseSetPointerMode(cusparseHandle, CUSPARSE_POINTER_MODE_HOST));
    // 【方向已更新】仍然使用相同的 vecp 和 vecAx 描述符。p 地址没变，内容已被本轮的两次向量运算改写。
    // 四行例中第 2 行取 p[1]、p[2]、p[3]，q[2] = (-22 - 220 + 24)/529 = -218/529，结果落到 d_Ax[2]。
    checkCudaErrors(cusparseSpMV(cusparseHandle,
                                 CUSPARSE_OPERATION_NON_TRANSPOSE,
                                 &alpha,
                                 matA,
                                 vecp,
                                 &beta,
                                 vecAx,
                                 CUDA_R_32F,
                                 CUSPARSE_SPMV_ALG_DEFAULT,
                                 buffer));

    // 图路径在两个点积前显式清零。Sdot 会写出完整的点积，下面的普通路径没有这两条 memset。
    checkCudaErrors(cudaMemsetAsync(d_dot, 0, sizeof(float), stream1));
    // 对所有行求 p·q。四行例中 q = [218,-218,-218,218]/529，点积为 20056/529²。
    // 本机 CUDA 12.1.1 实测一次 Sdot 录到分配、两个核函数、释放共 4 个节点。节点数可能随库和输入变化。
    checkCudaErrors(cublasSdot(cublasHandle, N, d_p, 1, d_Ax, 1, d_dot));

    // 同一个除法核函数换了实参。现在用当前残差平方和除以 p·q，写出的 d_a 是前进步长，四行例中为 23/218。
    r1_div_x<<<1, 1, 0, stream1>>>(d_r1, d_dot, d_a);

    // 更新解 x += a*p。第 2 行 x[2] = 2/23 + (23/218) × (-22/529) = 9/109，初始的大方向得到修正。
    checkCudaErrors(cublasSaxpy(cublasHandle, N, d_a, d_p, 1, d_x, 1));

    // 设备线程 0 写 d_na[0] = -d_a[0]，供下一条 SAXPY 做减法，主机不必取回步长。
    a_minus<<<1, 1, 0, stream1>>>(d_a, d_na);

    // r -= a*q。第 2 行得到 -1/23 - (23/218) × (-218/529) = 0，实际 FP32 有舍入残差。
    checkCudaErrors(cublasSaxpy(cublasHandle, N, d_na, d_Ax, 1, d_r, 1));

    // 【为下一次回放准备数据】先保存本轮更新前的平方和，再覆盖 d_r1。D2D 只复制 4 字节。
    checkCudaErrors(cudaMemcpyAsync(d_r0, d_r1, sizeof(float), cudaMemcpyDeviceToDevice, stream1));
    // 两个点积的结果各占一个 float。清零 d_r1 不会清空 N 个分量组成的 d_r。
    checkCudaErrors(cudaMemsetAsync(d_r1, 0, sizeof(float), stream1));

    // 原例第 2 轮结束后 d_r0[0] ≈ 1980.144775，d_r1[0] ≈ 10.531438。下一次回放用二者相除得约 0.00531852。
    checkCudaErrors(cublasSdot(cublasHandle, N, d_r, 1, d_r, 1, d_r1));

    // 回传也是图的一部分。每轮把同一个设备地址的最新 4 字节写回 main 的局部变量 r1，供 CPU 判断是否继续。
    // 回放期间这些地址都要保持有效。这里 r1 的生命周期覆盖全部回放，所有 GPU 工作完成后才离开 main。
    checkCudaErrors(cudaMemcpyAsync((float *)&r1, d_r1, sizeof(float), cudaMemcpyDeviceToHost, stream1));

    // 【结束捕获】initGraph 描述工作和依赖。本机跟踪到 21 个节点、20 条边，包含核函数、复制、清零和内存管理。
    checkCudaErrors(cudaStreamEndCapture(stream1, &initGraph));
    cudaGraphExec_t graphExec;
    // graphExec 是可反复启动的执行实例。到此时 x、r、p 仍保持第 1 轮的值，实例化没有多做一次迭代。
    checkCudaErrors(cudaGraphInstantiate(&graphExec, initGraph, NULL, NULL, 0));
#endif

    // 下面两行影响后续直接通过句柄提交的工作。已录好的图由 cudaGraphLaunch 的流参数指定提交位置。
    checkCudaErrors(cublasSetStream(cublasHandle, stream1));
    checkCudaErrors(cusparseSetStream(cusparseHandle, stream1));

    // 【主机循环】r1 是残差平方和。tol = 1e-5，故比较 r1 与约 1e-10，打印时才开方。k 从 2 开始。
    // 原始规模这次总共 8 轮，其中第 1 轮单独运行，后 7 轮各启动一次同一份 graphExec。
    while (r1 > tol * tol && k <= max_iter) {
#if WITH_GRAPH
        // 这一次调用提交一整轮。复用的是任务和依赖，d_b、d_p、d_x 等相同地址里的数据随回放改变。
        checkCudaErrors(cudaGraphLaunch(graphExec, streamForGraph));
        // CPU 等 streamForGraph 里这次图执行和最后的 D2H 完成，才可以打印 r1 或用它检查下一次循环。
        // 单独同步捕获用的 stream1 不能替代这里的等待。当前代码仍需要 CPU 每轮判断一次收敛。
        checkCudaErrors(cudaStreamSynchronize(streamForGraph));
#else
        // 【普通路径】数学步骤与上面相同。这里 CPU 每一轮都重新调用各库和核函数，把工作依次提交到 stream1。
        r1_div_x<<<1, 1, 0, stream1>>>(d_r1, d_r0, d_b);
        cublasSetPointerMode(cublasHandle, CUBLAS_POINTER_MODE_DEVICE);
        // 缩放使用 GPU 上的 d_b，随后的加法使用主机上的常数 1。两步原地更新 d_p，和捕获路径对应。
        checkCudaErrors(cublasSscal(cublasHandle, N, d_b, d_p, 1));

        cublasSetPointerMode(cublasHandle, CUBLAS_POINTER_MODE_HOST);
        checkCudaErrors(cublasSaxpy(cublasHandle, N, &alpha, d_r, 1, d_p, 1));

        // cuSPARSE 此处沿用自己的主机标量模式，读取的输入向量已变成最新的搜索方向。
        checkCudaErrors(cusparseSpMV(cusparseHandle,
                                     CUSPARSE_OPERATION_NON_TRANSPOSE,
                                     &alpha,
                                     matA,
                                     vecp,
                                     &beta,
                                     vecAx,
                                     CUDA_R_32F,
                                     CUSPARSE_SPMV_ALG_DEFAULT,
                                     buffer));

        // 切换 cuBLAS 后，点积写进显存，除法、更新解和更新残差依次使用同一轮的值。
        cublasSetPointerMode(cublasHandle, CUBLAS_POINTER_MODE_DEVICE);
        checkCudaErrors(cublasSdot(cublasHandle, N, d_p, 1, d_Ax, 1, d_dot));

        r1_div_x<<<1, 1, 0, stream1>>>(d_r1, d_dot, d_a);

        checkCudaErrors(cublasSaxpy(cublasHandle, N, d_a, d_p, 1, d_x, 1));

        a_minus<<<1, 1, 0, stream1>>>(d_a, d_na);
        checkCudaErrors(cublasSaxpy(cublasHandle, N, d_na, d_Ax, 1, d_r, 1));

        // 保存旧值、计算新值、拷给主机的顺序与图路径一致。这里不用先清零，点积输出覆盖原来的值。
        checkCudaErrors(cudaMemcpyAsync(d_r0, d_r1, sizeof(float), cudaMemcpyDeviceToDevice, stream1));

        checkCudaErrors(cublasSdot(cublasHandle, N, d_r, 1, d_r, 1, d_r1));
        checkCudaErrors(cudaMemcpyAsync((float *)&r1, d_r1, sizeof(float), cudaMemcpyDeviceToHost, stream1));
        // 普通路径全部提交到 stream1，CPU 就等这条流。两条路径都由 CPU 在 while 条件中判断是否继续。
        checkCudaErrors(cudaStreamSynchronize(stream1));
#endif
        // 屏幕上的 residual 是更新得到的残差向量的二范数。四行例第 2 轮约 1.14e-8，原例第 8 轮约 1.60e-6。
        printf("iteration = %3d, residual = %e\n", k, sqrt(r1));
        // 此处自增后 k 表示下一轮编号。若刚完成第 8 轮，退出循环时 k 已是 9。
        k++;
    }

#if WITH_GRAPH
    // 【取回解并独立验算】每轮只回传一个 float，求解结束后才把整条 x 拷给 CPU。原例为 1048576 × 4 字节。
    checkCudaErrors(cudaMemcpyAsync(x, d_x, N * sizeof(float), cudaMemcpyDeviceToHost, streamForGraph));
    checkCudaErrors(cudaStreamSynchronize(streamForGraph));
#else
    checkCudaErrors(cudaMemcpyAsync(x, d_x, N * sizeof(float), cudaMemcpyDeviceToHost, stream1));
    checkCudaErrors(cudaStreamSynchronize(stream1));
#endif

    float rsum, diff, err = 0.0;

    // CPU 用原始 CSR 和最终 x 重算 A*x。这里不依赖迭代过程中反复更新的 d_r，可观察累计舍入误差。
    for (int i = 0; i < N; i++) {
        rsum = 0.0;

        // 第 2 行取 val[5..7] 和 x[J[5..7]]。四行例的精确解为 [10,9,9,10]/109，第 2 行得到 (9+90+10)/109 = 1。
        for (int j = I[i]; j < I[i + 1]; j++) {
            rsum += val[j] * x[J[j]];
        }

        // 比较每行 Ax 与右端 rhs 的绝对差并取最大值。这个指标和上面打印的二范数定义不同。
        diff = fabs(rsum - rhs[i]);

        if (diff > err) {
            err = diff;
        }
    }

#if WITH_GRAPH
    // 先销毁图的可执行实例和图定义，再销毁两条流。销毁图不会替应用释放手工分配的输入输出。
    checkCudaErrors(cudaGraphExecDestroy(graphExec));
    checkCudaErrors(cudaGraphDestroy(initGraph));
    checkCudaErrors(cudaStreamDestroy(streamForGraph));
#endif
    checkCudaErrors(cudaStreamDestroy(stream1));
    cusparseDestroy(cusparseHandle);
    cublasDestroy(cublasHandle);

    // 描述符和实际数据分开管理。上面的句柄、这里的描述符、下面的数组分别有自己的释放接口。
    if (matA) {
        checkCudaErrors(cusparseDestroySpMat(matA));
    }
    if (vecx) {
        checkCudaErrors(cusparseDestroyDnVec(vecx));
    }
    if (vecAx) {
        checkCudaErrors(cusparseDestroyDnVec(vecAx));
    }
    if (vecp) {
        checkCudaErrors(cusparseDestroyDnVec(vecp));
    }

    checkCudaErrors(cudaFreeHost(I));
    checkCudaErrors(cudaFreeHost(J));
    checkCudaErrors(cudaFreeHost(val));
    checkCudaErrors(cudaFreeHost(x));
    free(rhs);
    // 原样例还留有未显式释放的 d_r1、d_r0、d_dot、d_a、d_na、d_b 和工作区 buffer，以及旧式 descr。
    // 复用到常驻进程时应配对 cudaFree 和 cusparseDestroyMatDescr。这里保留原算法和释放代码供对照。
    checkCudaErrors(cudaFree(d_col));
    checkCudaErrors(cudaFree(d_row));
    checkCudaErrors(cudaFree(d_val));
    checkCudaErrors(cudaFree(d_x));
    checkCudaErrors(cudaFree(d_r));
    checkCudaErrors(cudaFree(d_p));
    checkCudaErrors(cudaFree(d_Ax));

    // 这里用 %f 默认显示六位小数，实测约 2.98e-7 的误差显示成 0.000000。
    printf("Test Summary:  Error amount = %f\n", err);
    // 返回码只检查自增后的 k。若恰在 max_iter 那轮收敛，k 已经多加一次。四行对照将上限设为 2 即可复现。
    exit((k <= max_iter) ? 0 : 1);
}

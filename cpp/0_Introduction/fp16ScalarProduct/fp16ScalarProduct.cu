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
 * 向量点积就是对应位置相乘，再把所有乘积加起来。例如 (1, 2, 3, 4) 和 (5, 6, 7, 8)
 * 的点积为 1×5 + 2×6 + 3×7 + 4×8 = 70。这里把相邻两个数装进一个 half2，分两路累加。
 *   x 这一路算 1×5 + 3×7 = 26，y 这一路算 2×6 + 4×8 = 44，最后 26 + 44 = 70。
 *
 * 先从 main 看输入和启动参数。程序先跑 native，再跑 intrinsics，两次使用同一对向量。
 * 读计算过程时，可以先看 scalarProductKernel_intrinsics 和 reduceInShared_intrinsics，
 * 再对照 native 版本的 * 和 +，最后回到 main 看 CPU 怎样将 128 个块的部分和合成一个数。
 *
 * 为了从头算到尾，下文用一组固定输入做演算，假设每个 a[i] = (2, 1)，b[i] = (3, 1)。
 * 每组贡献 2×3 + 1×1 = 7。实际程序由 generateInput 随机填数，输出会随输入改变。
 */

#include <cstdio>
#include <cstdlib>
#include <ctime>

// half 是 16 位浮点数，占 2 字节。half2 的低 16 位是 x，高 16 位是 y，合计 4 字节。
// 一个线程可以同时计算这两个分量。这里的 x、y 是数据分量，和 threadIdx.x、threadIdx.y 无关。
#include "cuda_fp16.h"
#include "helper_cuda.h"

#define NUM_OF_BLOCKS  128
#define NUM_OF_THREADS 128

/*
 * 块内归约。核函数里现有的 128 个线程一起调用这个 __device__ 函数，__forceinline__ 指示编译器内联。
 * v 指向调用方的共享数组 shArray。half2 *const v 固定了指针本身，仍能通过 v[i] 修改原数组。
 * __hadd2 按分量相加，例如 (35, 4) + (30, 3) = (65, 7)。整个归约过程中 x 和 y 始终各算各的。
 *
 * 这 7 轮按每块 128 个线程展开。每轮只让前半部分线程做加法，将结果写回前半段。
 * 用上面的固定输入，每个线程先完成 16 次乘加，交给本函数的初值都是 (96, 16)。
 *
 *   偏移量    做加法的线程    本轮用到的两段下标       本轮结束后的 v[0]    还剩几组部分和
 *     64         0～63           0～63 和 64～127           (192,   32)            64
 *     32         0～31           0～31 和 32～63            (384,   64)            32
 *     16         0～15           0～15 和 16～31            (768,  128)            16
 *      8         0～7            0～7  和  8～15           (1536,  256)             8
 *      4         0～3            0～3  和  4～7            (3072,  512)             4
 *      2         0～1            0～1  和  2～3            (6144, 1024)             2
 *      1         只有 0            0   和   1             (12288, 2048)             1
 *
 * 只有参与加法的线程数在减少，全部 128 个线程都要执行每个 if 外面的 __syncthreads()。
 * 最终 v[0] 对应本块全部 128 × 16 = 2048 个 half2 位置的乘积之和。其他块有各自的 v[0]。
 */
__forceinline__ __device__ void reduceInShared_intrinsics(half2 *const v)
{
    // 第一轮，0 号线程合并 v[0] 和 v[64]，32 号线程同时负责合并 v[32] 和 v[96]。
    if (threadIdx.x < 64)
        v[threadIdx.x] = __hadd2(v[threadIdx.x], v[threadIdx.x + 64]);
    // 第二轮的 0 号线程需要读取 32 号线程刚更新的 v[32]。它们属于不同 warp，在这里等全块写完。
    __syncthreads();
    if (threadIdx.x < 32)
        v[threadIdx.x] = __hadd2(v[threadIdx.x], v[threadIdx.x + 32]);
    // 此时 v[0] 已经包含原来 0、64、32、96 号线程的贡献。后续各轮继续将范围减半。
    __syncthreads();
    if (threadIdx.x < 16)
        v[threadIdx.x] = __hadd2(v[threadIdx.x], v[threadIdx.x + 16]);
    __syncthreads();
    if (threadIdx.x < 8)
        v[threadIdx.x] = __hadd2(v[threadIdx.x], v[threadIdx.x + 8]);
    __syncthreads();
    if (threadIdx.x < 4)
        v[threadIdx.x] = __hadd2(v[threadIdx.x], v[threadIdx.x + 4]);
    __syncthreads();
    if (threadIdx.x < 2)
        v[threadIdx.x] = __hadd2(v[threadIdx.x], v[threadIdx.x + 2]);
    __syncthreads();
    /*
     * 最后一轮也可能丢精度。换一组输入，假设此时 v[0].x = 2048，v[1].x = 1。
     * 数学上的和是 2049，但 FP16 从 2048 到 4096 之间相邻可表示数的间距已经是 2。
     * 2049 恰好在 2048 和 2050 中间，按最近偶数舍入，选有效数最低位为 0 的 2048。
     * 所以这次 __hadd2 写回的 x 仍为 2048。之后转为 float，只能得到 2048.0f。
     * 如果在相加前就把这两个分量分别转为 float，FP32 加法可以保留 2049.0f。
     */
    if (threadIdx.x < 1)
        v[threadIdx.x] = __hadd2(v[threadIdx.x], v[threadIdx.x + 1]);
    __syncthreads();
}

// 相同的 7 轮归约，改用 half2 的 + 运算符。CUDA 头文件为 half2 重载了 +，内部调用 __hadd2。
// 例如 v[0] + v[64] 得到一个 half2，两个分量分别相加，仍然保留在各自的分量中。
__forceinline__ __device__ void reduceInShared_native(half2 *const v)
{
    if (threadIdx.x < 64)
        v[threadIdx.x] = v[threadIdx.x] + v[threadIdx.x + 64];
    __syncthreads();
    if (threadIdx.x < 32)
        v[threadIdx.x] = v[threadIdx.x] + v[threadIdx.x + 32];
    __syncthreads();
    if (threadIdx.x < 16)
        v[threadIdx.x] = v[threadIdx.x] + v[threadIdx.x + 16];
    __syncthreads();
    if (threadIdx.x < 8)
        v[threadIdx.x] = v[threadIdx.x] + v[threadIdx.x + 8];
    __syncthreads();
    if (threadIdx.x < 4)
        v[threadIdx.x] = v[threadIdx.x] + v[threadIdx.x + 4];
    __syncthreads();
    if (threadIdx.x < 2)
        v[threadIdx.x] = v[threadIdx.x] + v[threadIdx.x + 2];
    __syncthreads();
    if (threadIdx.x < 1)
        v[threadIdx.x] = v[threadIdx.x] + v[threadIdx.x + 1];
    __syncthreads();
}

/*
 * half2 const *const a 中，第一个 const 限制通过 a 修改元素，第二个 const 限制改变指针本身。
 * b 同理。float *const results 固定了指针，允许把本块算出的 float 写入 results[blockIdx.x]。
 * size 表示一个输入向量里有多少个 half2。下标每加 1，就跳过两个半精度数。
 */
__global__ void
scalarProductKernel_intrinsics(half2 const *const a, half2 const *const b, float *const results, size_t const size)
{
    // 一轮中全网格的线程一共处理 128 × 128 = 16384 个 half2 位置，下一轮整体向后移这么多。
    const int        stride = gridDim.x * blockDim.x;
    /*
     * 一个块里谁能读写 shArray？本块 128 个线程都能访问同一份数组，每个块各有一份。
     * 例如 block 0 的 64 号线程写 shArray[64]，同步后本块 0 号线程就能读到这个值。
     * block 1 的 shArray[64] 属于 block 1。两个块即便下标一样，读写的也是各自的存储空间。
     *
     * 这里的静态共享内存大小在编译时确定，每块 128 × sizeof(half2) = 512 字节。
     * 如果改成动态共享内存，声明和启动参数要配套改，下面两行仅展示写法。
     *   核函数内    extern __shared__ half2 shArray[];
     *   主机端      scalarProductKernel_intrinsics<<<128, 128, 512>>>(devVec[0], devVec[1], devResults, size);
     * 第三个启动参数以字节为单位，表示每块额外申请的动态共享内存。两种写法的共享范围和生命周期相同，
     * 都由本块共享，块执行完毕后这部分空间即可复用，无需 cudaFree。
     * 保留原静态数组再传 512，则每块有静态 512 和动态 512 两部分，原数组仍然只有 128 个元素。
     *
     * 对照之前的 matrixMul。两张 32 × 32 的小表用 float 时需 2 × 32 × 32 × 4 = 8192 字节，
     * 同样多的标量改存 half 只需 4096 字节。若原本限制 SM 驻留块数的是共享内存，就有机会多放几个块。
     * 能放多少还取决于寄存器和线程数等限制。本例的 half2 本身和 float 一样宽，但每格能放两个数。
     */
    __shared__ half2 shArray[NUM_OF_THREADS];

    // __float2half2_rn 把一个 float 转成 half，按最接近值舍入，正好居中时取偶数，再复制到 x、y。
    // 例如传 3.f 得到 (3, 3)，传 0.f 得到 (0, 0)。value 是每个线程自己的累加器，必须从零开始。
    // 这里还清零了自己的共享内存格子。后面第一次读取前该格会被 value 整体覆盖，保留原示例的写法。
    shArray[threadIdx.x] = __float2half2_rn(0.f);
    half2 value          = __float2half2_rn(0.f);

    /*
     * 起点是全局线程号，步长是整个网格的线程数。下标从 0 开始，最后一个有效下标是 262143。
     *   blockIdx.x   threadIdx.x    第 1 轮     第 2 轮     第 3 轮     第 16 轮
     *        0            0              0       16384       32768       245760
     *        0            1              1       16385       32769       245761
     *        3          100            484       16868       33252       246244
     *      127          127          16383       32767       49151       262143
     * block 3 的 100 号线程第一次读 a[484]、b[484]，因为 3 × 128 + 100 = 484。
     * 每线程做 16 轮，每轮形成两项标量乘积。各线程可以并行，同一线程下一轮要用上一轮的 value。
     */
    for (int i = threadIdx.x + blockDim.x * blockIdx.x; i < size; i += stride) {
        /*
         * __hfma2 执行两路融合乘加。每路把乘积加上旧值，再将结果舍入为 half，乘积不单独舍入。
         *   新 x = a[i].x × b[i].x + 旧 x
         *   新 y = a[i].y × b[i].y + 旧 y
         *
         * 先看一个输入会变化的例子。跟踪 block 0 的 0 号线程，三行是连续三轮。
         *      i        a[i]    b[i]    旧 value       新 value
         *      0       (2,1)   (3,1)     (0,0)          (6,1)
         *  16384       (3,1)   (2,0)     (6,1)         (12,1)
         *  32768       (1,1)   (3,1)    (12,1)         (15,2)
         *
         * 回到文件开头的固定输入，每轮都加 (6, 1)，16 轮后得到 (96, 16)。
         *
         * 计算速度可能从哪里提升？在支持的 GPU 上，一条 half2 指令就能完成这两路融合乘加。
         * 虽然有两路，下一轮依然要等本线程的 value 算好。访存、块内同步等开销也不会因此减半。
         * 这里每个线程算自己的一对数，使用 __hfma2 并不意味着启用了 Tensor Core。
         * 对照 cudaTensorCoreGemm，那里由一个 warp 协作，用 wmma::mma_sync 做矩阵块乘加，
         * A、B 可以用 FP16 存储，累加器用 FP32。这是神经网络矩阵乘法常用的混合精度方案。
         */
        value = __hfma2(a[i], b[i], value);
    }

    // 各线程只写自己的格子。全块到齐后，前 64 个线程才能安全读取后 64 个线程搬进来的部分和。
    shArray[threadIdx.x] = value;
    __syncthreads();
    reduceInShared_intrinsics(shArray);

    // 归约结束，shArray[0] 保存本块的两路总和。此时才分别把低 16 位 x、高 16 位 y 转成 float 相加。
    // 固定输入下为 12288 + 2048 = 14336。每块只有 0 号线程写回，block 3 写到 results[3]。
    /*
     * 如果担心长向量累加时丢掉小数值，可以保留 half2 输入，提前用 float 算部分和。
     * 下面只展示一种替代思路，sum 在线程循环前初始化，两行乘加放在每次循环内部。
     *   float sum = 0.0f;
     *   sum += __low2float(a[i])  * __low2float(b[i]);
     *   sum += __high2float(a[i]) * __high2float(b[i]);
     * 后续共享数组和块内归约也相应改用 float，避免把部分和又舍入到 half。
     * 这样输入依旧只占原来 FP32 的一半空间。多出的类型转换和 FP32 运算是否划算，需要计时比较。
     */
    if (threadIdx.x == 0) {
        half2 result        = shArray[0];
        float f_result      = __low2float(result) + __high2float(result);
        results[blockIdx.x] = f_result;
    }
}

/*
 * main 首先调用这个版本。对照上面的 intrinsics 版本看，输入下标、块内同步和输出位置完全相同。
 * native 使用 C++ 的 half2 运算符，intrinsics 显式指定 CUDA 内建函数。两种写法都在 GPU 上执行。
 */
__global__ void
scalarProductKernel_native(half2 const *const a, half2 const *const b, float *const results, size_t const size)
{
    const int        stride = gridDim.x * blockDim.x;
    __shared__ half2 shArray[NUM_OF_THREADS];

    // 直接构造 (0, 0)，与上面的 __float2half2_rn(0.f) 得到相同的初值。
    half2 value(0.f, 0.f);
    shArray[threadIdx.x] = value;

    for (int i = threadIdx.x + blockDim.x * blockIdx.x; i < size; i += stride) {
        // half2 的 * 和 + 分别对应 __hmul2 和 __hadd2。编译器可能将相邻的乘法和加法融合。
        // __hfma2 明确要求融合乘加。若先将乘积舍入再加，某些输入的结果可能与融合乘加不同。
        value = a[i] * b[i] + value;
    }

    shArray[threadIdx.x] = value;
    __syncthreads();
    reduceInShared_native(shArray);

    // result.y 对应 __high2float 提取的分量，result.x 对应 __low2float 提取的分量。
    // 两次 (float) 转换都在加法前完成。先前在线程内和块内归约时仍使用半精度。
    if (threadIdx.x == 0) {
        half2 result        = shArray[0];
        float f_result      = (float)result.y + (float)result.x;
        results[blockIdx.x] = f_result;
    }
}

void generateInput(half2 *a, size_t size)
{
    // CPU 给每个 half2 填两个小整数。x 可能是 0、1、2、3，y 可能是 0、1。
    // rand() 取余后先转成 float，赋给 temp.x、temp.y 时再转成 half。这些小整数都能精确表示。
    for (size_t i = 0; i < size; ++i) {
        half2 temp;
        temp.x = static_cast<float>(rand() % 4);
        temp.y = static_cast<float>(rand() % 2);
        a[i]   = temp;
    }
}

int main(int argc, char *argv[])
{
    // 用当前时间设置随机数种子。同一次运行只生成一对向量，两个核函数都用这一对输入。
    srand((unsigned int)time(NULL));
    // 128 个块 × 每块 128 个线程 × 每线程 16 轮 = 每个向量 262144 个 half2，即 524288 个 half。
    // 每块有 4 个 warp。全网格 16384 个线程，每个线程负责点积中的 16 × 2 = 32 项标量乘积。
    size_t size = NUM_OF_BLOCKS * NUM_OF_THREADS * 16;

    // vec 是含两个指针的数组。vec[0] 指向主机上的向量 A，vec[1] 指向向量 B。
    // devVec[0] 和 devVec[1] 分别指向它们在 GPU 上的副本。
    half2 *vec[2];
    half2 *devVec[2];

    // 两个版本共用这对结果缓冲区。核函数写 devResults，CPU 拷回 results 后才做最后一次求和。
    float *results;
    float *devResults;

    int devID = findCudaDevice(argc, (const char **)argv);

    cudaDeviceProp devProp;
    checkCudaErrors(cudaGetDeviceProperties(&devProp, devID));

    // 示例要求计算能力至少为 5.3。这里检查的是 GPU 的计算能力，T400 的 7.5 满足条件。
    if (devProp.major < 5 || (devProp.major == 5 && devProp.minor < 3)) {
        printf("ERROR: fp16ScalarProduct requires GPU devices with compute SM 5.3 or "
               "higher.\n");
        return EXIT_WAIVED;
    }

    // vec[i] 是 half2*，所以 sizeof *vec[i] 即 sizeof(*vec[i])，取一个 half2 的大小 4 字节。
    // 每个向量占 262144 × 4 = 1048576 字节，正好 1 MiB。CPU 申请锁页内存，GPU 申请显存。
    /*
     * 比较显存和带宽时先固定标量个数。两个向量各有 524288 个数，合计占用如下。
     *   FP32    2 × 524288 个 float × 4 字节 = 4 MiB
     *   FP16    2 × 262144 个 half2 × 4 字节 = 2 MiB
     * 这里每个输入位置只参与一次点积。每次启动读一遍 A、B，输入字节数减半，
     * 在主要受显存带宽限制时尤其有用。实际显存流量还受缓存命中和访存方式影响。
     *
     * 模型权重也可以这样估算。假设有 70 亿个权重，按十进制 GB 计算，FP32 占 28 GB，
     * FP16 占 14 GB。这个数字只算权重，推理时的中间结果和临时工作区还要另算。
     * 若进一步量化为 INT8 或紧密打包的 INT4，权重本身分别约占 7 GB 和 3.5 GB。
     * 整数量化还要考虑缩放参数、额外存储和模型精度，不能直接把浮点值强转成整数来替代。
     */
    for (int i = 0; i < 2; ++i) {
        checkCudaErrors(cudaMallocHost((void **)&vec[i], size * sizeof *vec[i]));
        checkCudaErrors(cudaMalloc((void **)&devVec[i], size * sizeof *devVec[i]));
    }

    // 每块只输出一个 float，128 个块总共输出 512 字节。这里存放所有块的结果，
    // 而核函数里的 shArray 是每个块各有 512 字节，两者碰巧一样大。
    checkCudaErrors(cudaMallocHost((void **)&results, NUM_OF_BLOCKS * sizeof *results));
    checkCudaErrors(cudaMalloc((void **)&devResults, NUM_OF_BLOCKS * sizeof *devResults));

    for (int i = 0; i < 2; ++i) {
        generateInput(vec[i], size);
        checkCudaErrors(cudaMemcpy(devVec[i], vec[i], size * sizeof *vec[i], cudaMemcpyHostToDevice));
    }

    // 第一次计算使用运算符。省略第三个启动参数表示每块额外动态共享内存为 0，静态 shArray 仍然存在。
    scalarProductKernel_native<<<NUM_OF_BLOCKS, NUM_OF_THREADS>>>(devVec[0], devVec[1], devResults, size);

    checkCudaErrors(cudaMemcpy(results, devResults, NUM_OF_BLOCKS * sizeof *results, cudaMemcpyDeviceToHost));

    // 同一默认流里的拷回排在核函数之后。cudaMemcpy 成功返回后，CPU 可以读取这 128 个部分和。
    // 固定输入下，每块输出 14336，CPU 合计 14336 × 128 = 1835008。直接算 262144 × 7 也得到这个数。
    float result_native = 0;
    for (int i = 0; i < NUM_OF_BLOCKS; ++i) {
        result_native += results[i];
    }
    printf("Result native operators\t: %f \n", result_native);

    // 第二次计算显式调用内建函数。第一次的总和已经存进 result_native，
    // 因此这里可以覆盖 devResults，接下来的拷回也可以覆盖主机端的 results。
    scalarProductKernel_intrinsics<<<NUM_OF_BLOCKS, NUM_OF_THREADS>>>(devVec[0], devVec[1], devResults, size);

    checkCudaErrors(cudaMemcpy(results, devResults, NUM_OF_BLOCKS * sizeof *results, cudaMemcpyDeviceToHost));

    float result_intrinsics = 0;
    for (int i = 0; i < NUM_OF_BLOCKS; ++i) {
        result_intrinsics += results[i];
    }
    printf("Result intrinsics\t: %f \n", result_intrinsics);

    // 两种写法的总和绝对差小于 0.00001 就打印 PASSED。这里比较的是两种实现的一致性。
    // 两者都可能在 FP16 归约时发生舍入，程序没有用更高精度的参考点积评估误差，也没有比较耗时。
    // 要测 FP16 比 FP32 快多少，可给相同标量输入另写一个 FP32 版本，预热后使用同一条流的 CUDA 事件
    // 分别计时。两个现有版本都用 FP16，直接比较它们的耗时无法回答这个问题。
    printf("&&&& fp16ScalarProduct %s\n", (fabs(result_intrinsics - result_native) < 0.00001) ? "PASSED" : "FAILED");

    /*
     * 实际开发中怎样选精度？
     *
     * 1. 摄像头预处理。把 8 位 RGB 图像归一化到 [0, 1]，可以用 float 做除法，写出时转成 half。
     *      output[i] = __float2half(input[i] / 255.0f);
     *    3840 × 2160 × 3 = 24883200 个通道值。每帧原始数据约 24.88 MB，归一化后若用 float
     *    需写约 99.53 MB，用 half 需写约 49.77 MB。8 路相机每路每秒 30 帧，仅归一化输出的写入量
     *    就从约 23.89 GB/s 降为 11.94 GB/s。这里按字节数估算，未计输入读取和后续算子的访存。
     *
     * 2. 神经网络。目标检测、车道线识别等模型的卷积和矩阵乘法可用低精度输入、高精度累加。
     *    归一化也可分开选精度。仓库的 tileLayerNorm 读入 half 数据，转为 float 再求均值和方差。
     *
     * 3. 信号处理。对多路音频做频谱分析时，若误差和数值范围允许，可以考虑 cuFFT 的半精度变换。
     *    先核对 GPU 和变换长度等限制，例如半精度变换要求各维长度为 2 的幂。
     */

    // GPU 的向量和结果用 cudaFree 释放。CPU 的锁页内存用 cudaFreeHost 释放。
    for (int i = 0; i < 2; ++i) {
        checkCudaErrors(cudaFree(devVec[i]));
        checkCudaErrors(cudaFreeHost(vec[i]));
    }

    checkCudaErrors(cudaFree(devResults));
    checkCudaErrors(cudaFreeHost(results));

    return EXIT_SUCCESS;
}

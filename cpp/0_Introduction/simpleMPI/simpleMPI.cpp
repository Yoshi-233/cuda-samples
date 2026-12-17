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

/* Simple example demonstrating how to use MPI with CUDA
 *
 *  Generate some random numbers on one node.
 *  Dispatch them to all nodes.
 *  Compute their square root on each node's GPU.
 *  Compute the average of the results using MPI.
 *
 *  simpleMPI.cpp: main program, compiled with mpicxx on linux/Mac platforms
 *                 on Windows, please download the Microsoft HPC Pack SDK 2008
 */

// MPI include
#include <mpi.h>

// System includes
#include <iostream>

using std::cerr;
using std::cout;
using std::endl;

// User include
#include "simpleMPI.h"

// Error handling macros
// MPI 函数返回状态码，查询到的值通过指针写回。调用返回错误时，#call 把调用表达式转成
// 字符串，方便定位出错的接口，随后进入文件末尾的 my_abort。
#define MPI_CHECK(call)                              \
    if ((call) != MPI_SUCCESS) {                     \
        cerr << "MPI error calling \"" #call "\"\n"; \
        my_abort(-1);                                \
    }

// Host code
// No CUDA here, only MPI
int main(int argc, char *argv[])
{
    /*
     * 假设用 mpirun -np 2 ./simpleMPI 启动两个进程。两个进程各自从 main 开始执行，
     * 拥有独立的主机地址空间。它们可以在同一台机器上，也可以分布在不同机器上。
     * 先看 rank 0 怎样分发数据，再跟着 rank 1 的一段输入进入 simpleMPI.cu。
     */
    // Dimensions of the dataset
    // 每个进程各启动一个网格，10000 个块 × 每块 256 个线程，恰好处理 2560000 个 float。
    int blockSize       = 256;
    int gridSize        = 10000;
    int dataSizePerNode = gridSize * blockSize;

    // Initialize MPI state
    // 每个已启动的进程都要初始化自己的 MPI 环境，才能调用后面的通信接口。
    MPI_CHECK(MPI_Init(&argc, &argv));

    // Get our MPI node number and node count
    int commSize, commRank;
    // MPI_COMM_WORLD 是本次任务中所有进程所在的通信器。两个进程查到的 commSize 都是 2。
    // 下方打印的 nodes 实际统计进程数，同一台机器上可以有多个进程。
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &commSize));
    // commRank 是当前进程在通信器内从 0 开始的编号。这里分别为 0 和 1，与 GPU 编号无关。
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &commRank));

    // Generate some random numbers on the root node (node 0)
    // 每个进程都能算出总长度 2560000 × 2 = 5120000，但只有根进程会分配完整数组。
    int    dataSizeTotal = dataSizePerNode * commSize;
    float *dataRoot      = NULL;

    // Are we the root node?
    if (commRank == 0) {
        cout << "Running on " << commSize << " nodes" << endl;
        // new float[N] 的 N 是元素个数。initData 在 simpleMPI.cu 中由 CPU 生成随机输入。
        dataRoot = new float[dataSizeTotal];
        initData(dataRoot, dataSizeTotal);
    }

    // Allocate a buffer on each node
    // 这行在 if 外面，连同 rank 0 在内，每个进程都有自己的一段主机内存 dataNode。
    float *dataNode = new float[dataSizePerNode];

    // Dispatch a portion of the input data to each node
    /*
     * 所有进程都调用 MPI_Scatter。前三个参数指定根进程的发送数组、给每个进程的元素数和类型。
     * 接下来三个参数指定本进程的接收数组、接收元素数和类型。最后的 0 指定根进程的 rank，
     * MPI_COMM_WORLD 指定参与通信的进程。这里按 MPI_FLOAT 计数，长度不用乘 sizeof(float)。
     *
     * rank 0 收到 dataRoot[0..2559999]，      放到自己的 dataNode[0..2559999]。
     * rank 1 收到 dataRoot[2560000..5119999]，放到自己的 dataNode[0..2559999]。
     * rank 1 的 dataRoot 仍为 NULL。MPI 只使用根进程提供的发送缓冲区。
     */
    MPI_CHECK(
        MPI_Scatter(dataRoot, dataSizePerNode, MPI_FLOAT, dataNode, dataSizePerNode, MPI_FLOAT, 0, MPI_COMM_WORLD));

    if (commRank == 0) {
        // No need for root data any more
        // 根进程从阻塞式 MPI_Scatter 返回后即可释放发送数组，自己收到的那段仍在 dataNode 中。
        delete[] dataRoot;
    }

    // On each node, run computation on GPU
    // 各进程独立调用 simpleMPI.cu 中的 computeGPU。返回时 dataNode 中的每个数都已换成它的平方根。
    computeGPU(dataNode, blockSize, gridSize);

    // Reduction to the root node, computing the sum of output elements
    // 第一次求和发生在各进程的 CPU 上。sum 把本段 2560000 个平方根累加成一个 float。
    float sumNode = sum(dataNode, dataSizePerNode);
    float sumRoot;

    /*
     * 第二次求和发生在进程之间。所有进程都传入 &sumNode，参数 1 表示每个进程贡献一个 float。
     * MPI_SUM 把这些局部和相加，最后两个参数指定由 MPI_COMM_WORLD 中的 rank 0 接收总和。
     * 假设两个局部和为 1700000 和 1710000，只有 rank 0 可以从 sumRoot 读出总和 3410000。
     * 若要对各进程提供的值取最大值、最小值或乘积，可分别使用 MPI_MAX、MPI_MIN、MPI_PROD。
     */
    MPI_CHECK(MPI_Reduce(&sumNode, &sumRoot, 1, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD));

    if (commRank == 0) {
        // 分母是全部输入的元素数。按上例计算，平方根的平均值为 3410000 / 5120000 ≈ 0.6660。
        float average = sumRoot / dataSizeTotal;
        cout << "Average of square roots is: " << average << endl;
    }

    // Cleanup
    // 每个进程各自释放用 new[] 申请的接收数组，随后结束 MPI 环境。
    delete[] dataNode;
    MPI_CHECK(MPI_Finalize());

    if (commRank == 0) {
        // 这里直接打印 PASSED。源码没有把 average 和参考值比较，不能据此判断数值精度。
        cout << "PASSED\n";
    }

    return 0;
}

// Shut down MPI cleanly if something goes wrong
void my_abort(int err)
{
    cout << "Test FAILED\n";
    // 出错时请求终止整个通信器内的进程，避免其他进程继续等待已经退出的参与者。
    MPI_Abort(MPI_COMM_WORLD, err);
}

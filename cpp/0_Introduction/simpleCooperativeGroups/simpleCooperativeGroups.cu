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
 *
 * This sample is a simple code that illustrates basic usage of
 * cooperative groups within the thread block. The code launches a single
 * thread block, creates a cooperative group of all threads in the block,
 * and a set of tiled partition cooperative groups. For each, it uses a
 * generic reduction function to calculate the sum of all the ranks in
 * that group. In each case the result is printed, together with the
 * expected answer (which is calculated using the analytical formula
 * (n-1)*n)/2, noting that the ranks start at zero).
 *
 */

/*
 * 本例只启动一次核函数。同一个 block 的 64 个线程用同一个 sumReduction 做两次归约。
 *   第一次    整个 block 合作，把 0 到 63 加起来，得到 1 个结果 2016。
 *   第二次    每 16 个线程组成一个 tile，各自把组内编号 0 到 15 加起来，得到 4 个结果 120。
 * 可以跟着 block 中的 20 号线程看。它的 threadIdx.x 始终是 20，在 tile 中的编号却是 4。
 */
#include <cooperative_groups.h>
#include <stdio.h>

/* 引入协作组的命名空间。下文的 thread_block 就是 cooperative_groups::thread_block。 */
using namespace cooperative_groups;

/**
 * CUDA device function
 *
 * calculates the sum of val across the group g. The workspace array, x,
 * must be large enough to contain g.size() integers.
 */
/*
 * 把 __device__ int 拆开看。__device__ 指定这个函数在 GPU 上执行，int 是 C++ 返回值类型。
 * 普通 C++ 函数默认是 __host__ 函数，在 CPU 上执行。这里给辅助函数加上 __device__，
 * 就能在核函数中调用它。若从 main 直接调用，nvcc 会报错，提示主机函数不能调用设备函数。
 *   调用者    核函数或其他设备函数。这里只写了 __device__，CPU 上的 main 不能直接调用它。
 *   调用方式  当前 GPU 线程像调用普通函数一样写 sumReduction(g, x, val)，无需 <<<...>>>。
 *   返回值    每个调用线程各自收到一个 int，赋给自己的 output。调用本身不会创建新线程。
 *
 * g 是协作组，决定有哪些线程一起求和与同步。thread_group 可以接收本例的整个 block 或一个 tile。
 * x 指向这一组可用的共享内存起点，至少要能放下 g.size() 个 int。
 * val 按值传入。每个线程用自己的 val 保存部分和，修改它不会改变调用者的 input。
 */
__device__ int sumReduction(thread_group g, int *x, int val)
{
    // rank of this thread in the group
    /*
     * lane 是当前线程在 g 内从 0 开始的编号，取值取决于传进来的组。
     * 对 20 号线程，传入整个 block 时 lane = 20，传入它所属的 16 线程小组时 lane = 4。
     */
    int lane = g.thread_rank();

    // for each iteration of this loop, the number of threads active in the
    // reduction, i, is halved, and each active thread (with index [lane])
    // performs a single summation of it's own value with that
    // of a "partner" (with index [lane+i]).
    /*
     * 归约就是把多份输入逐轮合并为一个结果。i 既是本轮配对间距，也是本轮执行加法的线程数。
     *   g.size() = 64    i 依次为 32、16、8、4、2、1，共 6 轮。
     *   g.size() = 16    i 依次为        8、4、2、1，共 4 轮。
     * i /= 2 是整数除法，最后 1 / 2 得到 0，循环结束。这种直接对半配对的写法要求组大小为 2 的幂。
     */
    for (int i = g.size() / 2; i > 0; i /= 2) {
        // store value for this thread in temporary array
        /*
         * ① 每轮先把各自的部分和写出来。组内 lane 各不相同，所以每个线程有自己的写入位置。
         *    val 由当前线程独享。写入共享内存后，同组的其他线程才能通过 x 读到这份数据。
         *    第一轮写入原始输入，以后各轮写入上轮计算后的值。
         */
        x[lane] = val;

        // synchronize all threads in group
        /*
         * ② 等待组内所有线程写完，保证接下来能读到本轮的数据。
         *    g 是整个 block 时，g.sync() 同步 64 个线程。g 是一个 tile 时，只同步本组的 16 个线程。
         */
        g.sync();

        /*
         * ③ 只有 lane < i 的线程做加法，其余线程仍要执行循环里的两次同步。
         *    以 16 个线程为例，第一轮 i = 8，配对为 0 和 8、1 和 9、……、7 和 15。
         *    第二轮 i = 4，组内 0 号加上组内 4 号的部分和，得到 (0 + 8) + (4 + 12) = 24。
         *
         *    每轮结束时，前 i 个线程的 val 依次为
         *      i = 8      8   10   12   14   16   18   20   22
         *      i = 4     24   28   32   36
         *      i = 2     56   64
         *      i = 1    120
         */
        if (lane < i)
            // active threads perform summation of their value with
            // their partner's value
            /*
             * 看 block 中的 20 号线程如何把数据交给 16 号线程。它们共用的 x 指向 workspace[16]。
             *   i = 8 时，20 号的 lane 为 4，读取 x[12] 即 workspace[28]，算出 4 + 12 = 16。
             *   i = 4 时，20 号先把 16 写入 x[4] 即 workspace[20]，随后由组内 0 号线程读走。
             *   这里的组内 0 号就是 block 中的 16 号。它把自己的 8 和读到的 16 加成 24。
             */
            val += x[lane + i];

        // synchronize all threads in group
        /*
         * ④ 等待组内所有线程读完，才能在下一轮重新写 x。前一次同步管写完再读，这次管读完再写。
         *    这行在 if 外面。即使某个线程本轮不再做加法，它也要到达同一个同步点。
         */
        g.sync();
    }

    // master thread in group returns result, and others return -1.
    /*
     * 最后一轮，组内 0 号线程把两个部分和加到自己的 val 中，完整结果由它返回。
     * 以 16 线程小组为例，x[0] 和 x[1] 中还存着 56 和 64，val 已经是 120。
     * 其他线程返回 -1 是本例约定的占位值。调用处只让各组的 0 号线程打印结果。
     */
    if (g.thread_rank() == 0)
        return val;
    else
        return -1;
}

/**
 * CUDA kernel device code
 *
 * Creates cooperative groups and performs reductions
 */
/*
 * __global__ 将 cgkernel 声明为核函数。这里由 CPU 启动它，GPU 上的 64 个线程都从这里开始执行。
 * 核函数的返回类型必须是 void。下面的 output 接收的是设备函数返回给当前 GPU 线程的 int。
 */
__global__ void cgkernel()
{
    // threadBlockGroup includes all threads in the block
    /*
     * 第一次归约用整个 block。thread_block 是类型，threadBlockGroup 是变量名。
     * this_thread_block() 取得当前线程所在 block 的协作组对象，组成员就是已有的 64 个线程。
     * size() 返回组内线程总数。本例是一维 block，所以这里等于 blockDim.x，即 64。
     */
    thread_block threadBlockGroup     = this_thread_block();
    int          threadBlockGroupSize = threadBlockGroup.size();

    // workspace array in shared memory required for reduction
    /*
     * __shared__ 让同一个 block 中的线程共用这一份数组。extern 和空方括号 [] 配合使用，
     * 数组占多少字节由 main 启动核函数时的第三个参数指定。这里可以存放 64 个 int。
     * 不同下标让各线程写入各自的位置，共享内存让它们能读到同伴写入的数据。
     * 两次归约复用这一份 workspace，每次第一轮都会先写入输入值，所以无需事先清零。
     */
    extern __shared__ int workspace[];

    /* 这三个局部变量每个线程各有一份，分别保存自己的输入、函数返回值和公式算出的参考值。 */
    int input, output, expectedOutput;

    // input to reduction, for each thread, is its' rank in the group
    /*
     * thread_rank() 返回当前线程在组内的线性编号。在本例的一维 block 中等于 threadIdx.x。
     * 64 个线程分别提供 0 到 63 这 64 个输入。例如 20 号线程的 input = 20。
     */
    input = threadBlockGroup.thread_rank();

    // expected output from analytical formula (n-1)(n)/2
    // (noting that indexing starts at 0 rather than 1)
    /* 从 0 加到 n - 1 的等差数列共有 n 项。这里的期望值是 (0 + 63) × 64 / 2 = 2016。 */
    expectedOutput = (threadBlockGroupSize - 1) * threadBlockGroupSize / 2;

    // perform reduction
    /*
     * 全部 64 个线程都调用这个设备函数，共用 workspace[0] 到 workspace[63]。
     * 第一轮间距为 32，20 号线程读到 52 号线程的输入，得到 20 + 52 = 72。
     * 0 号线程的 val 经过 6 轮依次变成 32、96、224、480、992、2016。
     */
    output = sumReduction(threadBlockGroup, workspace, input);

    // master thread in group prints out result
    /*
     * 只有 block 中的 0 号线程拿到了完整的和，所以只打印一次。%d 对应一个 int。
     * (int) 将 size() 的结果转成 int，再减 1 得到末尾编号 63。64 / 16 得到下一阶段的组数 4。
     * printf 把实际值和期望值并排打印，方便核对，代码没有自动判断二者是否相等。
     */
    if (threadBlockGroup.thread_rank() == 0) {
        printf(" Sum of all ranks 0..%d in threadBlockGroup is %d (expected %d)\n\n",
               (int)threadBlockGroup.size() - 1,
               output,
               expectedOutput);

        printf(" Now creating %d groups, each of size 16 threads:\n\n", (int)threadBlockGroup.size() / 16);
    }

    /*
     * 让整个 block 的 64 个线程在这里会合，再进入分组阶段，作用等同于 __syncthreads()。
     * 只有 0 号线程执行了上面的 printf，所以需要把这个全组同步点放在 if 外。
     */
    threadBlockGroup.sync();

    // each tiledPartition16 group includes 16 threads
    /*
     * 第二次归约改用小组。左边的 thread_block_tile<16> 是固定含 16 个线程的协作组类型。
     * 右边的 tiled_partition<16> 是函数模板调用，<16> 指定每组有 16 个线程，组数为 64 / 16 = 4。
     * 全部 64 个线程一起执行划分，每个线程取得自己所属小组的对象。线程总数和 threadIdx.x 都不变。
     *
     *   小组     block 内编号      小组内编号      workspace 下标       打印结果的线程
     *    0          0 ~ 15           0 ~ 15           0 ~ 15              0
     *    1         16 ~ 31           0 ~ 15          16 ~ 31             16
     *    2         32 ~ 47           0 ~ 15          32 ~ 47             32
     *    3         48 ~ 63           0 ~ 15          48 ~ 63             48
     */
    thread_block_tile<16> tiledPartition16 = tiled_partition<16>(threadBlockGroup);

    // This offset allows each group to have its own unique area in the workspace
    // array
    /*
     * 用 block 内编号减去小组内编号，得到这一组在 workspace 中的起始下标。
     *   16 号线程    16 -  0 = 16
     *   20 号线程    20 -  4 = 16
     *   31 号线程    31 - 15 = 16
     * 同组 16 个线程算出的偏移量完全相同。四组的偏移量依次为 0、16、32、48。
     * 如果都从 workspace[0] 开始，四组就会同时读写前 16 个元素，组内同步无法避免组间冲突。
     */
    int workspaceOffset = threadBlockGroup.thread_rank() - tiledPartition16.thread_rank();

    // input to reduction, for each thread, is its' rank in the group
    /*
     * 这里重新给 input 赋值，四组各自从 0 数到 15。20 号线程的输入由 20 变为 4。
     * 16、32、48 这些数是后面三组的内存偏移量，各组的第一个输入都是 0。
     */
    input = tiledPartition16.thread_rank();

    // expected output from analytical formula (n-1)(n)/2
    // (noting that indexing starts at 0 rather than 1)
    /* 每组的输入相同，期望值都是 0 + 1 + ... + 15 = 15 × 16 / 2 = 120。 */
    expectedOutput = 15 * 16 / 2;

    // Perform reduction
    /*
     * 这行只写了一次，64 个线程都会执行。每个线程只参与自己所在小组的归约，合计完成 4 次求和。
     * 每组传入不同的数组起点，sumReduction 内部可以统一用 x[0] 到 x[15] 访问本组的 16 个元素。
     *
     * 以 20 号线程为例，workspace + 16 等价于 &workspace[16]。指针加法以 int 为单位，
     * 跳过 16 个 int 就是跳过 64 字节。传到函数里的 x 指向编号为 1 的小组的起点。
     *   第一轮写入    x[4]  就是 workspace[16 + 4]  即 workspace[20]，写入自己的输入 4。
     *   第一轮读取    x[12] 就是 workspace[16 + 12] 即 workspace[28]，读到同伴的输入 12。
     */
    output = sumReduction(tiledPartition16, workspace + workspaceOffset, input);

    // each master thread prints out result
    /*
     * 这次检查的是小组内编号。block 中的 0、16、32、48 号线程各打印一次 120。
     * 四组之间没有约定谁先打印。其余 60 个线程的 output 为 -1，跳过下面的 printf。
     */
    if (tiledPartition16.thread_rank() == 0)
        printf("   Sum of all ranks 0..15 in this tiledPartition16 group is %d "
               "(expected %d)\n",
               output,
               expectedOutput);

    /* 当前 GPU 线程结束 cgkernel 的执行。void 函数可用不带值的 return。 */
    return;
}

/**
 * Host main routine
 */
/*
 * main 在 CPU 上执行。顺着下面两层调用看，就能区分核函数和设备函数。
 *   CPU    main()        用 cgkernel<<<1, 64, 256>>>() 启动核函数。
 *   GPU    cgkernel()    每个线程在核函数内直接调用 sumReduction(...)，接收各自的 int 返回值。
 */
int main()
{
    // Error code to check return values for CUDA calls
    /* cudaError_t 是 CUDA 运行时的错误码类型，下面用 err 保存等待 GPU 完成时返回的状态。 */
    cudaError_t err;

    // Launch the kernel

    /* 启动 1 个 block，每个 block 有 64 个线程。后面的 4 个小组都在这同一个 block 内。 */
    int blocksPerGrid   = 1;
    int threadsPerBlock = 64;

    printf("\nLaunching a single block with %d threads...\n\n", threadsPerBlock);

    // we use the optional third argument to specify the size
    // of shared memory required in the kernel
    /*
     * main 不能直接调用只标了 __device__ 的 sumReduction。这里需要启动 __global__ 核函数，
     * 由它提供执行归约的 GPU 线程和共享内存。<<<...>>> 中的三个参数按顺序分别是
     *   blocksPerGrid                   网格中的 block 数量，本例为 1。
     *   threadsPerBlock                 每个 block 的线程数量，本例为 64。
     *   threadsPerBlock * sizeof(int)   每个 block 的动态共享内存字节数，64 × 4 = 256。
     * 最后的 () 才是传给 cgkernel 的函数实参列表。这里没有形参，所以括号为空。
     */
    cgkernel<<<blocksPerGrid, threadsPerBlock, threadsPerBlock * sizeof(int)>>>();

    /*
     * 启动核函数后 CPU 可以继续往下执行。这里让 CPU 等待 GPU 完成本次工作，再检查执行状态。
     * 对照设备端的 g.sync()，后者只让同一组的 GPU 线程互相等待。
     */
    err = cudaDeviceSynchronize();

    /* 同步返回错误时，用 cudaGetErrorString 将错误码转为可读文本，输出到标准错误流并退出。 */
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to launch kernel (error code %s)!\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }

    printf("\n...Done.\n\n");

    return 0;
}

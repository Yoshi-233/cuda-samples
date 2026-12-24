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
 * This sample illustrates basic usage of binary partition cooperative groups
 * within the thread block tile when divergent path exists.
 * 1.) Each thread loads a value from random array.
 * 2.) then checks if it is odd or even.
 * 3.) create binary partition group based on the above predicate
 * 4.) we count the number of odd/even in the group based on size of the binary
       groups
 * 5.) write it global counter of odd.
 * 6.) sum the values loaded by individual threads(using reduce) and write it to
       global even & odd elements sum.
 *
 * **NOTE** :
 *    binary_partition results in splitting warp into divergent thread groups
 *    this is not good from performance perspective, but in cases where warp
 *    divergence is inevitable one can use binary_partition group.
*/

// 先看 main 准备的三个统计量，再跟着 oddEvenCountAndSumCG 中一个 warp 的 32 个线程走两轮。
// 同目录的 binaryPartitionCG.html 可以点选 lane，比较原编号、子组编号、归约结果和写回线程。
// 下面的数值来自 T400、CUDA 13.2 的临时对照程序。原例只打印启动配置和整个数组的统计结果。
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <helper_cuda.h>
#include <stdio.h>

namespace cg = cooperative_groups;

// 在 CPU 上生成 0～49 的整数。rand() 的具体序列取决于 C 运行库，分组依据是读到的值的最低位。
// 这次前 8 项为 33、36、27、15、43、35、36、42。下标 3 对应 15，下标 6 对应 36。
void initOddEvenArr(int *inputArr, unsigned int size)
{
    for (int i = 0; i < size; i++) {
        inputArr[i] = rand() % 50;
    }
}

/**
 * CUDA kernel device code
 *
 * Creates cooperative groups and performs odd/even counting & summation.
 */
// 每个有效元素只参加一组求和。numOfOdds 指向一个全局计数器，sumOfOddAndEvens 指向两个全局累加器。
// 下标 0 保存奇数和，下标 1 保存偶数和。偶数个数等于总元素数减去奇数个数，省去一个原子计数器。
__global__ void oddEvenCountAndSumCG(int *inputArr, int *numOfOdds, int *sumOfOddAndEvens, unsigned int size)
{
    // cta 是当前线程块，grid 用来取得全网格的线性编号和总线程数。本例没有跨块的 grid 同步。
    // tiled_partition<32> 由块内所有线程一起调用。一维块中，每连续 32 个线程形成一个 tile。
    // 本次每块 1024 个线程，分成 32 个 tile。下面跟踪 Block 0 内第一个 tile，下标和编号都从 0 开始。
    cg::thread_block          cta    = cg::this_thread_block();
    cg::grid_group            grid   = cg::this_grid();
    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

    // 6 个块共 6144 个线程。第一个 warp 先读下标 0～31，下一轮读 6144～6175，线程编号不变。
    // 102400 = 16 × 6144 + 4096。最后一轮还有 128 个完整 warp 参与，首个 warp 一共走 17 轮。
    // 若改成任意长度，需处理不满一个 tile 的尾部，避免有的成员提前退出、其余成员却仍调用集体操作。
    for (int i = grid.thread_rank(); i < size; i += grid.size()) {
        int  elem    = inputArr[i];
        // 全体 32 个成员先执行分组，再进入各自的 if 分支。elem & 1 对奇数为 1，对偶数为 0。
        // 每个线程得到自己所在的 coalesced_group。相同判断结果的成员在各自子组里从 0 连续编号。
        // 这个操作保留原来的 lane 和数组位置。它不会把输入元素搬到新的数组，也不会改变 threadIdx.x。
        // 首轮奇数来自 lane 0、2、3、4、5、8、9、11、13、14、20、22、23、27、28、29、30。
        // 其中 lane 3 读到 15，前面已有 lane 0 和 2 两个奇数，所以它在奇数组中 rank = 2，size = 17。
        // 下一轮 lane 3 读到 inputArr[6147] = 14。它进入 15 个成员的偶数组，前面是 lane 0、1，rank 也恰好为 2。
        auto subTile = cg::binary_partition(tile32, elem & 1);
        if (elem & 1) // Odd numbers group
        {
            // subTile 限定参与归约的线程，elem 是本线程提供的值，cg::plus<int>() 指定整数加法。
            // 首轮的 17 个奇数相加得到 433。包括 lane 3 在内的每个奇数组成员都得到这个结果。
            int oddGroupSum = cg::reduce(subTile, elem, cg::plus<int>());

            // 每个非空子组都有自己的 0 号成员。只允许它写回一次整组的贡献，防止 17 个成员重复累加同一个和。
            // 首轮奇数组由原 lane 0 代表，第二轮变为 lane 2。其他 warp 也会更新同一地址，所以仍然需要原子加。
            if (subTile.thread_rank() == 0) {
                // Add number of odds present in this group of Odds.
                // 首轮给全局奇数个数加 17。这里加的是成员数量，不能只给计数器加 1。
                atomicAdd(numOfOdds, subTile.size());

                // Add local reduction of odds present in this group of Odds.
                // 首轮另给全局奇数和加 433。两个数是当前 warp 本轮的增量，全网格的最终结果还包含其他贡献。
                atomicAdd(&sumOfOddAndEvens[0], oddGroupSum);
            }
        }
        else // Even numbers group
        {
            // 首轮剩下的 15 个线程各提供一个偶数，组内和为 410。lane 1 虽然在原 warp 中编号为 1，
            // 却是本轮第一个读到偶数的线程，所以它在偶数组中 rank = 0。下一轮偶数组的和为 452。
            int evenGroupSum = cg::reduce(subTile, elem, cg::plus<int>());

            if (subTile.thread_rank() == 0) {
                // Add local reduction of even present in this group of evens.
                // 只更新偶数和。首轮两个组总共执行 3 次全局原子加，分别加 17、433、410。
                // 若逐元素提交，按源码逻辑需要 17 × 2 + 15 = 49 次。分组、分支和归约也有成本，耗时要实际测量。
                atomicAdd(&sumOfOddAndEvens[1], evenGroupSum);
            }
        }
        // 全偶时只有偶数组，执行 1 次原子加。全奇时只有奇数组，执行 2 次。两个分支都存在时共 3 次。
        // 例如临时输入中只有 lane 3 读到奇数 7，它自己就是组内 0 号，分别给奇数个数加 1、奇数和加 7。
        // reconverge warp so for next loop iteration we ensure convergence of
        // above diverged threads to perform coalesced loads of inputArr.
        // 这里同步的是分组之前的 tile32。等两个分支都结束，原来的 32 个线程再一起进入下一轮连续读取。
        // 只等当前子组无法让另一个分支也到达这里。这个同步不等待其他 warp，跨 warp 的共享计数仍靠原子操作。
        cg::sync(tile32);
    }
}

/**
 * Host main routine
 */
int main(int argc, const char **argv)
{
    int          deviceId = findCudaDevice(argc, argv);
    // 主机端 h_ 和设备端 d_ 各有一份输入及两份输出。arrSize 按元素计，102400 个 int 占 400 KiB。
    // 输出只用 3 个 int 共 12 字节。CPU 无需收回每个元素的组别，也不需要在主机上再做一次归约。
    int         *h_inputArr, *d_inputArr;
    int         *h_numOfOdds, *d_numOfOdds;
    int         *h_sumOfOddEvenElems, *d_sumOfOddEvenElems;
    unsigned int arrSize = 1024 * 100;

    // cudaMallocHost 分配锁页主机内存，便于后面使用异步拷贝。initOddEvenArr 只填主机输入。
    checkCudaErrors(cudaMallocHost(&h_inputArr, sizeof(int) * arrSize));
    checkCudaErrors(cudaMallocHost(&h_numOfOdds, sizeof(int)));
    checkCudaErrors(cudaMallocHost(&h_sumOfOddEvenElems, sizeof(int) * 2));
    initOddEvenArr(h_inputArr, arrSize);

    cudaStream_t stream;
    // 这条流不与传统默认流隐式同步。下面所有拷贝、清零和核函数都在同一条流内，按提交顺序执行。
    checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    checkCudaErrors(cudaMalloc(&d_inputArr, sizeof(int) * arrSize));
    checkCudaErrors(cudaMalloc(&d_numOfOdds, sizeof(int)));
    checkCudaErrors(cudaMalloc(&d_sumOfOddEvenElems, sizeof(int) * 2));

    // 先拷入 400 KiB 输入，再把设备端的 1 个计数器、2 个求和位置清零。atomicAdd 会累加到已有值，
    // 若重用这些缓冲区做一次独立统计，启动前也要再次清零。无需为这三项操作分别阻塞 CPU。
    checkCudaErrors(cudaMemcpyAsync(d_inputArr, h_inputArr, sizeof(int) * arrSize, cudaMemcpyHostToDevice, stream));
    checkCudaErrors(cudaMemsetAsync(d_numOfOdds, 0, sizeof(int), stream));
    checkCudaErrors(cudaMemsetAsync(d_sumOfOddEvenElems, 0, 2 * sizeof(int), stream));

    // Launch the kernel
    int threadsPerBlock = 0;
    int blocksPerGrid   = 0;
    // 根据这个核函数的资源用量估算有利于提高占用率的启动配置。前两个地址依次接收最小网格块数和建议块大小。
    // 末尾两个 0 表示无额外动态共享内存、调用方不另设块大小上限。本例直接使用建议值，实际结果随设备和编译而变。
    checkCudaErrors(cudaOccupancyMaxPotentialBlockSize(&blocksPerGrid, &threadsPerBlock, oddEvenCountAndSumCG, 0, 0));

    printf("\nLaunching %d blocks with %d threads...\n\n", blocksPerGrid, threadsPerBlock);

    // 本次 6 × 1024 = 6144 个线程，合计 192 个 warp。每个线程按网格步长继续取数据，一次启动覆盖整个数组。
    oddEvenCountAndSumCG<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
        d_inputArr, d_numOfOdds, d_sumOfOddEvenElems, arrSize);

    // 核函数结束之后，依次拷回奇数计数（4 字节）和两组求和结果（共 8 字节）。CPU 等到 stream 完成才读取三项输出。
    checkCudaErrors(cudaMemcpyAsync(h_numOfOdds, d_numOfOdds, sizeof(int), cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(
        cudaMemcpyAsync(h_sumOfOddEvenElems, d_sumOfOddEvenElems, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));

    // 本机原例输出奇数 50945 个，奇数和 1272565，偶数和 1233938，可推得偶数 51455 个。
    // 原程序只打印统计量。学习时另用临时副本比对 CPU 结果，逐项核对了两个输入集的组内编号、组大小和归约值。
    printf("Array size = %d Num of Odds = %d Sum of Odds = %d Sum of Evens %d\n",
           arrSize,
           h_numOfOdds[0],
           h_sumOfOddEvenElems[0],
           h_sumOfOddEvenElems[1]);
    printf("\n...Done.\n\n");

    // 同步后可以释放本次拷贝和计算使用的数组。锁页内存配对 cudaFreeHost，设备内存配对 cudaFree。
    // 原例随后退出。移入长期运行的程序时，流不再使用后也要调用 cudaStreamDestroy 回收句柄。
    checkCudaErrors(cudaFreeHost(h_inputArr));
    checkCudaErrors(cudaFreeHost(h_numOfOdds));
    checkCudaErrors(cudaFreeHost(h_sumOfOddEvenElems));

    checkCudaErrors(cudaFree(d_inputArr));
    checkCudaErrors(cudaFree(d_numOfOdds));
    checkCudaErrors(cudaFree(d_sumOfOddEvenElems));

    return EXIT_SUCCESS;
}

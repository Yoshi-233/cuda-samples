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

#ifndef SIMPLEVOTE_KERNEL_CU
#define SIMPLEVOTE_KERNEL_CU

////////////////////////////////////////////////////////////////////////////////
// Vote Any/All intrinsic kernel function tests are supported only by CUDA
// capable devices that are CUDA hardware that has SM1.2 or later
// Vote Functions (refer to section 4.4.5 in the CUDA Programming Guide)
////////////////////////////////////////////////////////////////////////////////

/*
 * 读这三个核函数时，先分清三件事。谁参加投票？我投了什么？整个组的结论是什么？
 *
 * 本例每次只启动一个一维 block。GPU 按块内线性编号，每 32 个线程组成一个 warp（线程束）。
 * warp 内的位置叫 lane，编号为 0～31。前两个测试各启动 128 个线程，第三个只启动前 96 个。
 *
 *   warp 编号       0           1           2           3
 *   threadIdx.x     0～31       32～63      64～95      96～127
 *   lane            0～31       0～31       0～31       0～31
 *
 * 例如 tx = 100，100 / 32 = 3，100 % 32 = 4。它只和 96～127 号线程一起投票。
 * 硬件知道当前线程属于哪个 warp，无需把 tx 或数组首地址传给投票指令。
 * 对照 matrixMul 的二维块，线性编号是 threadIdx.y * blockDim.x + threadIdx.x。
 * 当 blockDim.x = 32 时，每行恰好一个 warp。若宽度是 16，一个 warp 就跨两行。
 *
 * 上面的 SM1.2 和章节号是早期投票接口的历史说明。这里使用带 _sync 的接口，
 * 参见 CUDA Programming Guide 的 Warp Vote Functions 和 Warp __sync Intrinsic Constraints。
 */

// Kernel #1 tests the across-the-warp vote(any) intrinsic.
// If ANY one of the threads (within the warp) of the predicated condition
// returns a non-zero value, then all threads within this warp will return a
// non-zero value
__global__ void VoteAnyKernel1(unsigned int *input, unsigned int *result, int size)
{
    // 只启动一个块，tx 就是数组下标。main 保证线程数等于数组长度，前两个核函数都没有用 size 检查越界。
    int tx = threadIdx.x;

    /*
     * 第一个参数 mask 指定谁投票。最低位对应 lane 0，最高位对应 lane 31。
     *   0xffffffff    32 位全为 1，整个 warp 都参加。本例所有 warp 都是完整的。
     *   0x0000ffff    只有 lane 0～15 参加。此时也必须让调用范围与掩码一致。
     *   0xffff0000    只有 lane 16～31 参加。位编号在下一个 warp 中重新从 0 开始。
     * 每个调用者自己的位必须为 1。掩码点名且尚未退出的线程都要用相同掩码执行这次投票。
     * 例如只有奇数 lane 的输入非零时，仍然要让偶数 lane 也来投假票，不能只让真票调用全掩码投票。
     *
     * _sync 会等本次参与的线程到达投票点。投票指令本身不保证其他内存读写的先后顺序。
     * 需要通过共享内存交换数据时，按范围使用 __syncwarp 或 __syncthreads，不能拿投票替代它们。
     */
    int mask   = 0xffffffff;
    /*
     * 第二个参数是当前线程读到的一个数。0 算假，非零算真。__any_sync 等价于对大家的真假做逻辑或。
     * 只要有一张真票，所有参与者就收到非零值。本例实测为 1。全是假票时，每个人都收到 0。
     *
     * 跟着 32 号线程走一遍。它读到 input[32] = 0，相邻线程读到 input[33] = 33。
     * 在 32～63 号线程中，奇数号投真、偶数号投假。16 张真票已经足够，哪怕只有 1 张也一样。
     * 32 号把 1 写到 result[32]，33 号把 1 写到 result[33]。结论相同，写入地址各自独立。
     * 用在异常检测时，先让大家投票，再让 lane 0 代表整个 warp 上报，即使它自己没有发现异常。
     */
    result[tx] = __any_sync(mask, input[tx]);
}

// Kernel #2 tests the across-the-warp vote(all) intrinsic.
// If ALL of the threads (within the warp) of the predicated condition returns
// a non-zero value, then all threads within this warp will return a non-zero
// value
__global__ void VoteAllKernel2(unsigned int *input, unsigned int *result, int size)
{
    int tx = threadIdx.x;

    int mask   = 0xffffffff;
    /*
     * __all_sync 对大家的真假做逻辑与。任何一张假票都会让所有参与者得到 0。
     * 仍用刚才的输入。即使 33 号自己投了真，32 号的假票也足以让 result[33] 变成 0。
     *
     *   线程范围      非零输入数     第一次测试 any     第二次测试 all
     *     0～31           0             全 0              全 0
     *    32～63          16             全 1              全 0
     *    64～95          16             全 1              全 0
     *    96～127         32             全 1              全 1
     *
     * 100 号读到的 input[100] 也是 0xffffffff。放在第二个参数时，它只代表一张真票。
     * 96～127 号全投真，所以 result[100] = 1。95 号的输入为 0，属于另一个 warp，影响不到它。
     * 迭代求解时可以让每个线程提交 finished，等全组都完成了再一起停止迭代。
     */
    result[tx] = __all_sync(mask, input[tx]);
}

// Kernel #3 is a directed test for the across-the-warp vote(all) intrinsic.
// This kernel will test for conditions across warps, and within half warps
__global__ void VoteAnyKernel3(bool *info, int warp_size)
{
    // main 启动 1 个块、3 × 32 = 96 个线程，tx 为 0～95。这次直接用线程编号构造条件。
    int          tx   = threadIdx.x;
    unsigned int mask = 0xffffffff;
    /*
     * 为什么乘 3？每个线程要保存三项结果，按 [any, 自己的条件, all] 排成一行。
     * 可以把 info 想成 bool 表格 [96][3]。行首下标 = 行号 tx × 每行 3 个元素。
     *   tx = 0    写入位置为 info[0]、info[1]、info[2]
     *   tx = 1    写入位置为 info[3]、info[4]、info[5]
     *   tx = 50   写入位置为 info[150]、info[151]、info[152]
     *   tx = 95   写入位置为 info[285]、info[286]、info[287]
     * 若只加 tx，线程 0 和 1 就会争用下标 1、2。指针加法以 bool 元素为单位，无需再乘 sizeof(bool)。
     * main 中 32 × 3 × 3 的第一个 3 表示 warp 数，第二个 3 才是这里每行的宽度。
     */
    bool        *offs = info + (tx * 3);

    // The following should hold true for the second and third warp
    // offs[0] 保存 any。阈值是 (32 × 3) / 2 = 48。32～63 号中有 16 人满足，因此从 32 号起就得到真。
    *offs = __any_sync(mask, (tx >= (warp_size * 3) / 2));
    // The following should hold true for the "upper half" of the second warp,
    // and all of the third warp
    // offs[1] 只看自己。表达式等价于 tx >= 48。32 号得到假，50 号得到真。
    *(offs + 1) = (tx >= (warp_size * 3) / 2 ? true : false);

    // The following should hold true for the third warp only
    /*
     * offs[2] 保存 all。每个线程都先执行条件里的投票，只有 64～95 号所在的 warp 会进入 if。
     * 没有 else，是因为主机先用 calloc 清零，再把这 288 个 bool 拷到 dinfo。未写入的格子仍为假。
     * 只用 cudaMalloc 分配显存不能保证初值为 0。重复使用缓冲区时也要考虑旧数据。
     *
     *   tx 范围       any   自己   all      例子
     *    0～31         0     0      0       31 号对应 info[93..95]
     *   32～47         1     0      0       32 号对应 info[96..98]
     *   48～63         1     1      0       50 号对应 info[150..152]
     *   64～95         1     1      1       64 号对应 info[192..194]
     *
     * 接着看 simpleVoteIntrinsics.cu 里的 checkResultsVoteAnyKernel3。读代码时可用 i / 3 还原线程号，
     * CPU 用 i % 3 识别这三列。实际应用和 35 个点的分批处理见仓库根目录下的 notes/simpleVoteIntrinsics.md。
     */
    if (__all_sync(mask, (tx >= (warp_size * 3) / 2))) {
        *(offs + 2) = true;
    }
}

#endif

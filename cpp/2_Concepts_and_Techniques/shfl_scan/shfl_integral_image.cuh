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

#include <cooperative_groups.h>

namespace cg = cooperative_groups;

/*
 * 在 shfl_scan.cu 的 shuffle_integral_image_test 中依次启动下面两个核函数。
 *   ① shfl_intimage_rows 一块一行。先读它的 scanline[id]，再进 get_prefix_sum 看 16 个值怎么相加。
 *   ② shfl_vertical_shfl 一块负责 32 列。沿列累加这些行结果，原地写出积分图。
 * 同目录的 shfl_scan.html 可以切换线程、像素和计算轮次。这里的下标都从 0 开始。
 */

// Utility function to extract unsigned chars from an
// unsigned integer
// 一个 unsigned int 装了 4 个相邻的灰度像素。掩码取出对应字节，右移到最低 8 位。
// 例如 0x04030201 拆成 (1, 2, 3, 4)。本例 cudaMemset 按字节填 1，所以实际读到的是 0x01010101。
__device__ uchar4 uint_to_uchar4(const unsigned int in)
{
    return make_uchar4(
        (in & 0x000000ff) >> 0, (in & 0x0000ff00) >> 8, (in & 0x00ff0000) >> 16, (in & 0xff000000) >> 24);
}

// Utility for dealing with vector data at different levels.
// 输入一个 uint4 共 16 字节。输出的每个前缀和扩大为 32 位，16 项共 64 字节，要用四个 uint4。
// 外层的 x、y、z、w 分别保存 result[0..3]、[4..7]、[8..11]、[12..15]。
struct packed_result
{
    uint4 x, y, z, w;
};

__device__ packed_result get_prefix_sum(const uint4 &data, const cg::thread_block &cta)
{
    // 这里和调用者都按 32 个线程划分 tile。thread_rank 给组内编号，meta_group_rank 给组在块内的编号。
    // 以 T37 为例，组号是 1，组内编号是 5。后面的 shfl_up 只在本组内取值。
    // 注意静态 tiled_partition<32> 要求父组大小能被 32 整除。原例启动 120 个线程，尾组只有
    // T96～T119 共 24 个线程。以下按原例追踪计算，不能从一次测试通过推断这种分组总是有效。
    const auto tile = cg::tiled_partition<32>(cta);

    // 这 128 个 unsigned int 由整个块共享，存放跨 warp 的中间结果。下面的 result[16] 则每线程独有。
    __shared__ unsigned int sums[128];
    const unsigned int      lane_id = tile.thread_rank();
    const unsigned int      warp_id = tile.meta_group_rank();

    unsigned int result[16] = {};
    {
        // T37 处理列 592～607。a、b、c、d 各拆出 4 个像素，b.y 就是列 592 + 4 + 1 = 597。
        // 四组各自做包含当前位置的前缀和。全 1 输入使每组都得到 [1, 2, 3, 4]。
        const uchar4 a = uint_to_uchar4(data.x);
        const uchar4 b = uint_to_uchar4(data.y);
        const uchar4 c = uint_to_uchar4(data.z);
        const uchar4 d = uint_to_uchar4(data.w);

        result[0] = a.x;
        result[1] = a.x + a.y;
        result[2] = a.x + a.y + a.z;
        result[3] = a.x + a.y + a.z + a.w;

        result[4] = b.x;
        result[5] = b.x + b.y;
        result[6] = b.x + b.y + b.z;
        result[7] = b.x + b.y + b.z + b.w;

        result[8]  = c.x;
        result[9]  = c.x + c.y;
        result[10] = c.x + c.y + c.z;
        result[11] = c.x + c.y + c.z + c.w;

        result[12] = d.x;
        result[13] = d.x + d.y;
        result[14] = d.x + d.y + d.z;
        result[15] = d.x + d.y + d.z + d.w;
    }

    // 把四组接起来。第二组加第一组末项 4，第三组加已经更新的末项 8，第四组再加 12。
    // 现在 result 为 1～16。列 597 对应 result[5]，它在 b 组内原为 2，现在是 2 + 4 = 6。
#pragma unroll
    for (unsigned int i = 4; i <= 7; i++)
        result[i] += result[3];

#pragma unroll
    for (unsigned int i = 8; i <= 11; i++)
        result[i] += result[7];

#pragma unroll
    for (unsigned int i = 12; i <= 15; i++)
        result[i] += result[11];

    // 用最后一项代表整个线程的 16 个输入之和，只需把这一个数传给同组的其他线程。
    unsigned int sum = result[15];

    // the prefix sum for each thread's 16 value is computed,
    // now the final sums (result[15]) need to be shared
    // with the other threads and add.  To do this,
    // the __shfl_up() instruction is used and a shuffle scan
    // operation is performed to distribute the sums to the correct
    // threads

    /*
     * 仍是前面的一维 shuffle 扫描，本轮从左边拿到的 n 属于更早的一段像素。
     * 这段像素位于自己全部 16 项之前，所以每一项都要加 n。sum 也加 n，供下一轮邻居取用。
     *
     * 以 T37 跟踪列 597。每轮先取得对方更新前的 sum。
     *   i      来自        n       本线程的 result[0..15]     result[5]     sum
     *   初始                             1～16                   6          16
     *   1      T36         16           17～32                  22          32
     *   2      T35         32           49～64                  54          64
     *   4      T33         32           81～96                  86          96
     * T33 前面只有同组的 T32，所以第三轮取到的是两份 16。偏移 8、16 时 lane 5 都不再加。
     */
#pragma unroll
    for (unsigned int i = 1; i < 32; i *= 2) {
        const unsigned int n = tile.shfl_up(sum, i);

        if (lane_id >= i) {
#pragma unroll
            for (unsigned int j = 0; j < 16; j++) {
                result[j] += n;
            }

            sum += n;
        }
    }

    // Now the final sum for the warp must be shared
    // between warps.  This is done by each warp
    // having a thread store to shared memory, then
    // having some other warp load the values and
    // compute a prefix sum, again by using __shfl_up.
    // The results are uniformly added back to the warps.
    // last thread in the warp holding sum of the warp
    // places that in shared
    // 完整 warp 的 lane 31 把覆盖 32 × 16 个像素的末项写到共享内存。
    // 按原例的 120 线程布局，T31、T63、T95 分别写入 sums[0..2]，全 1 时每项都是 512。
    if (tile.thread_rank() == (tile.size() - 1)) {
        sums[warp_id] = result[15];
    }

    // 等前面的 warp 写完，再由 warp 0 读。同步只保证已有写入可见，不会自动清零其他位置。
    __syncthreads();

    // 这一段有 32 个 lane 去读，而 T127 并不存在，sums[3..31] 在本次读取前都没有被赋值。
    // 本例实际需要的前 3 个累计值为 512、1024、1536，向上取数时它们只依赖编号更小的 lane。
    // 移植时要同时处理尾组和未初始化的槽位，不能把这些槽位当成天然为 0。
    if (warp_id == 0) {
        unsigned int warp_sum = sums[lane_id];

#pragma unroll
        for (unsigned int i = 1; i <= 16; i *= 2) {
            const unsigned int n = tile.shfl_up(warp_sum, i);

            if (lane_id >= i)
                warp_sum += n;
        }

        sums[lane_id] = warp_sum;
    }

    // 等 warp 0 把累计值写回。下面每个 warp 只需要它前面所有完整 warp 的和。
    __syncthreads();

    // fold in unused warp
    // T37 读 sums[0] 的 512，整段 81～96 变成 593～608。列 597 得到 86 + 512 = 598。
    // 最后 24 个线程需要的是 sums[2] 的 1536，最后一项将覆盖整行 1920 个像素。
    if (warp_id > 0) {
        const unsigned int blockSum = sums[warp_id - 1];

#pragma unroll
        for (unsigned int i = 0; i < 16; i++) {
            result[i] += blockSum;
        }
    }

    // 在设备函数内部将 16 个 32 位整数按原顺序复制到四个向量。这里没有主机与显存之间的传输。
    // T37 的 out.y = (597, 598, 599, 600)，所以要跟踪的是 out.y.y。
    packed_result out;
    memcpy(&out, result, sizeof(out));
    return out;
}

// This function demonstrates some uses of the shuffle instruction
// in the generation of an integral image (also
// called a summed area table)
// The approach is two pass, a horizontal (scanline) then a vertical
// (column) pass.
// This is the horizontal pass kernel.
__global__ void shfl_intimage_rows(const uint4 *img, uint4 *integral_image)
{
    // 横向扫描只在一行内进行。这里的 blockIdx.x 表示图像行号 y，threadIdx.x 决定一段连续的列。
    const auto cta  = cg::this_thread_block();
    const auto tile = cg::tiled_partition<32>(cta);

    const unsigned int id = threadIdx.x;
    // pointer to head of current scanline
    // 一行输入有 1920 个字节，按 uint4 寻址是 1920 / 16 = 120 项。
    // 第 2 行 T37 读取 img[2 × 120 + 37] = img[277]，即这一行的列 592～607。
    // 跟进上面的 get_prefix_sum 看 16 项如何求和，返回后这里只重新分配写回任务。
    const uint4  *scanline = &img[blockIdx.x * 120];
    packed_result result   = get_prefix_sum(scanline[id], cta);

    // This access helper allows packed_result to stay optimized as registers
    // rather than spill to stack
    // Lambda 的 idx 为 0、1、2、3 时分别选 x、y、z、w，每次返回整个 uint4。
    // [&result] 按引用捕获，因此下面每次调用看到的都是完成当轮交换后的字段。
    auto idxToElem = [&result](unsigned int idx) -> const uint4 {
        switch (idx) {
        case 0:
            return result.x;
        case 1:
            return result.y;
        case 2:
            return result.z;
        case 3:
            return result.w;
        }
        return {};
    };

    // assemble result
    // Each thread has 16 values to write, which are
    // now integer data (to avoid overflow).  Instead of
    // each thread writing consecutive uint4s, the
    // approach shown here experiments using
    // the shuffle command to reformat the data
    // inside the registers so that each thread holds
    // consecutive data to be written so larger contiguous
    // segments can be assembled for writing.
    /*
      For example data that needs to be written as

      GMEM[16] <- x0 x1 x2 x3 y0 y1 y2 y3 z0 z1 z2 z3 w0 w1 w2 w3
      but is stored in registers (r0..r3), in four threads (0..3) as:

      threadId   0  1  2  3
        r0      x0 y0 z0 w0
        r1      x1 y1 z1 w1
        r2      x2 y2 z2 w2
        r3      x3 y3 z3 w3

        after apply __shfl_xor operations to move data between registers r1..r3:

      threadId  00 01 10 11
                x0 y0 z0 w0
       xor(01)->y1 x1 w1 z1
       xor(10)->z2 w2 x2 y2
       xor(11)->w3 z3 y3 x3

       and now x0..x3, and z0..z3 can be written out in order by all threads.

       In the current code, each register above is actually representing
       four integers to be written as uint4's to GMEM.
    */

    /*
     * 为什么还要交换已经算好的数？合并访存看同一个 warp 执行同一条写指令时访问的地址。
     * 把一行输出的第 q 个 uint4 记为 Vq，里面是列 4q～4q+3 的四个前缀和。
     * 若 T0～T3 同时写各自的 x，将写 V0、V4、V8、V12，地址间隔 64 字节。
     * 交换后让四个线程在同一条指令中写相邻的四个向量。例如第一次写 V0、V1、V2、V3。
     * 对齐时这四次 16 字节写入覆盖两个连续的 32 字节区间。这里讨论地址分布，实际收益还要计入交换开销。
     *
     * 下面只写 V 的编号，各格依次对应 result.x、y、z、w。每四个相邻线程重复这一规律。
     *           刚算完              第一次交换后          第二次交换后
     *   T0      0  1  2  3          0  5 10 15             4  1 14 11
     *   T1      4  5  6  7          4  1 14 11             0  5 10 15
     *   T2      8  9 10 11          8 13  2  7            12  9  6  3
     *   T3     12 13 14 15         12  9  6  3             8 13  2  7
     */
    // idMask 是组内编号 0、1、2、3。idSwizzle 将它变成 2、3、0、1，让线程选中另一批字段。
    // idShift = (id / 4) × 16，每四线程写 16 个向量。输出一行有 1920 / 4 = 480 个向量。
    const unsigned int idMask      = id & 3;
    const unsigned int idSwizzle   = (id + 2) & 3;
    const unsigned int idShift     = (id >> 2) << 4;
    const unsigned int blockOffset = blockIdx.x * 480;

    // Use CG tile to warp shuffle vector types
    // shfl_xor 取来源 lane = 自己的 lane ^ 掩码。x 保持原位，y、z、w 分别异或 1、2、3。
    // 例如 T0 从 T1 取 y，从 T2 取 z，从 T3 取 w。只翻转低两位，值始终在这四个线程中流动。
    result.y = tile.shfl_xor(result.y, 1);
    result.z = tile.shfl_xor(result.z, 2);
    result.w = tile.shfl_xor(result.w, 3);

    // First batch
    // 写入①  T0～T3 选 x、y、z、w，依次写 V0、V1、V2、V3。
    integral_image[blockOffset + idMask + idShift] = idxToElem(idMask);
    // Second batch offset by 2
    // 写入②  T0～T3 选 z、w、x、y，依次写 V10、V11、V8、V9。地址覆盖相邻四项，顺序可以打乱。
    // 例如 T0 选 z 得到 V10，落在 0 + 2 + 8 = 10。T2 选 x 得到 V8，落在 0 + 0 + 8 = 8。
    integral_image[blockOffset + idSwizzle + idShift + 8] = idxToElem(idSwizzle);

    // continuing from the above example,
    // this use of __shfl_xor() places the y0..y3 and w0..w3 data
    // in order.
    // 第二次四个字段都异或 1。T0 与 T1 对换整组数据，T2 与 T3 也对换，准备写余下的两批。
    result.x = tile.shfl_xor(result.x, 1);
    result.y = tile.shfl_xor(result.y, 1);
    result.z = tile.shfl_xor(result.z, 1);
    result.w = tile.shfl_xor(result.w, 1);

    // First batch
    // 写入③  T0～T3 写 V4、V5、V6、V7。回到第 2 行 T37 的例子。
    // T37 的 y 原来是 V149，第一次交给 T36，第二次又回到 T37。此时 idMask=1，idShift=144。
    // 全局 uint4 下标 = 2 × 480 + 1 + 144 + 4 = 1109。其中分量 y 的值是 598。
    // 换回 unsigned int 下标 = 1109 × 4 + 1 = 4437，恰好是 2 × 1920 + 597。
    integral_image[blockOffset + idMask + idShift + 4] = idxToElem(idMask);
    // Second batch offset by 2
    // 写入④  T0～T3 写 V14、V15、V12、V13。四次合起来覆盖 V0～V15，每项恰好写一次。
    integral_image[blockOffset + idSwizzle + idShift + 12] = idxToElem(idSwizzle);
}

// This kernel computes columnwise prefix sums.  When the data input is
// the row sums from above, this completes the integral image.
// The approach here is to have each block compute a local set of sums.
// First , the data covered by the block is loaded into shared memory,
// then instead of performing a sum in shared memory using __syncthreads
// between stages, the data is reformatted so that the necessary sums
// occur inside warps and the shuffle scan operation is used.
// The final set of sums from the block is then propagated, with the block
// computing "down" the image and adding the running sum to the local
// block sums.
__global__ void shfl_vertical_shfl(unsigned int *img, int width, int height)
{
    /*
     * 线程坐标记作 (tx, ty)，像素坐标记作 (x, y)。块大小为 (32, 8)，因此 ty 正好是 warp 编号。
     * 读写显存时，一个 warp 横向处理同一行连续的 32 列。可同一列的 8 个线程分属 8 个 warp，
     * 它们不能直接用 shuffle 互相取值。先把 32 × 8 个值放在共享内存，再换一组线程按列取数。
     *
     * 为什么是 [32][9]？第一个下标选列，第二个下标选这批中的行。每列多留 1 个字做填充。
     * 假设首字在 Bank 0，固定 ty 时，sums[tx][ty] 的 Bank 编号为 (tx × 步长 + ty) % 32。
     *   步长 8，warp 0 依次写 Bank 0、8、16、24、0、…，每个 Bank 上有 8 个不同地址。
     *   步长 9，warp 0 依次写 Bank 0、9、18、27、4、…，32 个线程刚好分到 32 个 Bank。
     * 代价是每块从 1024 字节增到 1152 字节。这一结论只针对固定第二个下标的访问。
     * 下方 sums[k][j] 访问模式不同。例如 warp 0 的 lane 0 和 29 访问字下标 0 和 32，仍在同一 Bank。
     */
    __shared__ unsigned int sums[32][9];
    // tidx 是原图列号。块 18 负责 576～607 列，线程 (21, 2) 负责 18 × 32 + 21 = 597 列。
    int                     tidx = blockIdx.x * blockDim.x + threadIdx.x;
    // int warp_id = threadIdx.x / warpSize ;
    // 这里的 lane_id 是 8 线程小组的局部编号 0～7。块起点为 32 的倍数，所以它等于 tx % 8。
    unsigned int lane_id = tidx % 8;
    // int rows_per_thread = (height / blockDim. y) ;
    // int start_row = rows_per_thread * threadIdx.y;
    // stepSum 属于每个线程，定义在循环外，累积同一列之前所有完整批次的和。
    unsigned int stepSum = 0;
    unsigned int mask    = 0xffffffff;

    // 只清零实际使用的 8 个位置。第 9 个位置只负责错开地址，不存像素。
    sums[threadIdx.x][threadIdx.y] = 0;
    __syncthreads();

    // 每批向下移动 8 行。step 0、1、…、134 对应行 0～7、8～15、…、1072～1079。
    // 原例把 1080 / 8 = 135 写在循环中，没有根据 height 限制最后一批，也没有处理不完整的列块。
    for (int step = 0; step < 135; step++) {
        // sum 只保存本轮自己从显存读到的行前缀。p 一直指向将由自己原地更新的那个像素。
        // 块 18 的线程 (21, 2) 第一轮读 img[2 × 1920 + 597] = img[4437]，得到 598。
        unsigned int  sum = 0;
        unsigned int *p   = img + (threadIdx.y + step * 8) * width + tidx;

        sum                            = *p;
        sums[threadIdx.x][threadIdx.y] = sum;
        // ① 全块先写完。稍后 (10, 5) 会读取 (21, 2) 刚写到 sums[21][2] 的 598。
        __syncthreads();

        // place into SMEM
        // shfl scan reduce the SMEM, reformating so the column
        // sums are computed in a warp
        // then read out properly
        /*
         * 一个 warp 分成四个 8 线程小组。k 选块内哪一列，j 选这一列的哪一行。
         * 对于 ty=5，k = tx / 8 + 20。这个 warp 能同时扫描块内的第 20～23 列。
         *   tx         0～7         8～15         16～23         24～31
         *   k            20            21             22             23
         *   j           0～7          0～7           0～7           0～7
         *
         * 因此 (8, 5)～(15, 5) 现在拿到同一列的 8 个数。其中 (10, 5) 取 k=21、j=2。
         * 原线程 (21, 2) 此时也在计算。它取 k=10、j=5，处理全局列 586 的前 6 行，
         * 本轮扫描后 partial_sum = 587 × 6 = 3522。它自己负责写回的 sum 仍为 598。
         */
        int partial_sum = 0;
        int j           = threadIdx.x % 8;
        int k           = threadIdx.x / 8 + threadIdx.y * 4;

        partial_sum = sums[k][j];

        // width 仍是 32，取数时可能越过 8 线程小组边界，只有 lane_id >= i 才采用这个值。
        // 例如 lane 8 在 i=1 时从 lane 7 取到另一列的数据，但组内编号是 0，会跳过这次加法。
        // 下面按 warp 5 的 lane 8～15 排列。i=8 时每组的编号都小于 8，没有线程再累加。
        //   读入     598    598    598    598    598    598    598    598
        //   i=1      598   1196   1196   1196   1196   1196   1196   1196
        //   i=2      598   1196   1794   2392   2392   2392   2392   2392
        //   i=4      598   1196   1794   2392   2990   3588   4186   4784
        for (int i = 1; i <= 8; i *= 2) {
            int n = __shfl_up_sync(mask, partial_sum, i, 32);

            if (lane_id >= i)
                partial_sum += n;
        }

        // 每个计算线程写回自己刚取出的那格。② 等所有 warp 写好本批的列前缀，再换回原来的分工。
        sums[k][j] = partial_sum;
        __syncthreads();

        // 自己的 sum 已含当前行，只加前一行结尾的前缀。ty=0 前面没有行，也不能访问下标 -1。
        // (21, 2) 加的是 (9, 5) 写出的 sums[21][1] = 1196。加上自己的 598 就得到 1794。
        // (10, 5) 写出的 sums[21][2] 已经是 1794，若再加给 sum 就会把当前行算两次。
        if (threadIdx.y > 0) {
            sum += sums[threadIdx.x][threadIdx.y - 1];
        }

        // 先用旧的 stepSum 补齐之前的批次，再用本批最后一行的局部前缀更新它，顺序不能颠倒。
        // 块 18 的线程 (21, 2) 每一轮都向下移动 8 行，各轮的读写都在同一列。
        //   step=0   y=2    598 + 1196 +    0 = 1794，下一批带上    0 + 4784 = 4784。
        //   step=1   y=10   598 + 1196 + 4784 = 6578，下一批带上 4784 + 4784 = 9568。
        // 第二次的 4784 是行 0～7 的和，1196 是行 8～9 的和，598 来自行 10。共 11 行。
        sum += stepSum;
        stepSum += sums[threadIdx.x][blockDim.y - 1];
        // ③ 等所有线程读完本批的前缀和与最后一行，避免快线程下一轮提前覆盖共享内存。
        // 各线程保留的 p 指向不同的显存位置。原地写回后，下一轮去读取还未更新的下一批。
        __syncthreads();
        *p = sum;
    }
}

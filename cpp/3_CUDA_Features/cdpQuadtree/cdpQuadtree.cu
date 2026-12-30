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

#include <iostream>

#include <cooperative_groups.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/random.h>

// for cuda::std::tuple
#include <cuda/std/tuple>

namespace cg = cooperative_groups;
#include <helper_cuda.h>

////////////////////////////////////////////////////////////////////////////////
// A structure of 2D points (structure of arrays).
////////////////////////////////////////////////////////////////////////////////
// 【阅读顺序】先看主机 cdpQuadtree 创建根节点，再跟 build_quadtree_kernel 里的输入 582。
// 同目录 HTML 可以查看每次投票、共享表的变化和逐层去向。后面称两对坐标数组为 A 和 B。
class Points
{
    // 一个 Points 对象只保存两个设备指针。A[582] 表示由 x_d0[582]、y_d0[582] 组成的一个点。
    float *m_x;
    float *m_y;

public:
    // Constructor.
    __host__ __device__ Points()
        : m_x(NULL)
        , m_y(NULL)
    {
    }

    // Constructor.
    __host__ __device__ Points(float *x, float *y)
        : m_x(x)
        , m_y(y)
    {
    }

    // Get a point.
    __host__ __device__ __forceinline__ float2 get_point(int idx) const { return make_float2(m_x[idx], m_y[idx]); }

    // Set a point.
    // 重排时 x、y 一起写到同一目标下标。点的空间坐标没变，它在数组里的位置会变。
    __host__ __device__ __forceinline__ void set_point(int idx, const float2 &p)
    {
        m_x[idx] = p.x;
        m_y[idx] = p.y;
    }

    // Set the pointers.
    __host__ __device__ __forceinline__ void set(float *x, float *y)
    {
        m_x = x;
        m_y = y;
    }
};

////////////////////////////////////////////////////////////////////////////////
// A 2D bounding box
////////////////////////////////////////////////////////////////////////////////
class Bounding_box
{
    // Extreme points of the bounding box.
    float2 m_p_min;
    float2 m_p_max;

public:
    // Constructor. Create a unit box.
    // 根区域覆盖 [0, 1) × [0, 1)，中心是 (0.5, 0.5)。后续每个孩子都要用自己的边界重新算中心。
    __host__ __device__ Bounding_box()
    {
        m_p_min = make_float2(0.0f, 0.0f);
        m_p_max = make_float2(1.0f, 1.0f);
    }

    // Compute the center of the bounding-box.
    __host__ __device__ void compute_center(float2 &center) const
    {
        center.x = 0.5f * (m_p_min.x + m_p_max.x);
        center.y = 0.5f * (m_p_min.y + m_p_max.y);
    }

    // The points of the box.
    __host__ __device__ __forceinline__ const float2 &get_max() const { return m_p_max; }

    __host__ __device__ __forceinline__ const float2 &get_min() const { return m_p_min; }

    // Does a box contain a point.
    __host__ __device__ bool contains(const float2 &p) const
    {
        // 每个维度都包含下界、排除上界。恰好压在垂直或水平中线上的点分别归右边、上边。
        return p.x >= m_p_min.x && p.x < m_p_max.x && p.y >= m_p_min.y && p.y < m_p_max.y;
    }

    // Define the bounding box.
    __host__ __device__ void set(float min_x, float min_y, float max_x, float max_y)
    {
        m_p_min.x = min_x;
        m_p_min.y = min_y;
        m_p_max.x = max_x;
        m_p_max.y = max_y;
    }
};

////////////////////////////////////////////////////////////////////////////////
// A node of a quadree.
////////////////////////////////////////////////////////////////////////////////
class Quadtree_node
{
    // The identifier of the node.
    // id 是本层从 0 开始的编号。底层一组四兄弟在各自启动的网格里，blockIdx.x 总从 0 重新开始。
    int m_id;
    // The bounding box of the tree.
    Bounding_box m_bounding_box;
    // The range of points.
    // 一个节点只记连续区间 [m_begin, m_end)，点的实际数据存在两对坐标数组中。
    int m_begin, m_end;

public:
    // Constructor.
    __host__ __device__ Quadtree_node()
        : m_id(0)
        , m_begin(0)
        , m_end(0)
    {
    }

    // The ID of a node at its level.
    __host__ __device__ int id() const { return m_id; }

    // The ID of a node at its level.
    __host__ __device__ void set_id(int new_id) { m_id = new_id; }

    // The bounding box.
    __host__ __device__ __forceinline__ const Bounding_box &bounding_box() const { return m_bounding_box; }

    // Set the bounding box.
    __host__ __device__ __forceinline__ void set_bounding_box(float min_x, float min_y, float max_x, float max_y)
    {
        m_bounding_box.set(min_x, min_y, max_x, max_y);
    }

    // The number of points in the tree.
    __host__ __device__ __forceinline__ int num_points() const { return m_end - m_begin; }

    // The range of points in the tree.
    __host__ __device__ __forceinline__ int points_begin() const { return m_begin; }

    __host__ __device__ __forceinline__ int points_end() const { return m_end; }

    // Define the range for that node.
    __host__ __device__ __forceinline__ void set_range(int begin, int end)
    {
        m_begin = begin;
        m_end   = end;
    }
};

////////////////////////////////////////////////////////////////////////////////
// Algorithm parameters.
////////////////////////////////////////////////////////////////////////////////
struct Parameters
{
    // Choose the right set of points to use as in/out.
    // 0 表示本层读 A 写 B，1 表示本层读 B 写 A。最终希望主机只需取回 A。
    int point_selector;
    // The number of nodes at a given level (2^k for level k).
    // 这一项用来定位下一层的首地址，存的是整层预留槽数。某个分支提前停止也不改变其他节点的编号。
    int num_nodes_at_this_level;
    // The recursion depth.
    int depth;
    // The max value for depth.
    const int max_depth;
    // The minimum number of points in a node to stop recursion.
    const int min_points_per_node;

    // Constructor set to default values.
    __host__ __device__ Parameters(int max_depth, int min_points_per_node)
        : point_selector(0)
        , num_nodes_at_this_level(1)
        , depth(0)
        , max_depth(max_depth)
        , min_points_per_node(min_points_per_node)
    {
    }

    // Copy constructor. Changes the values for next iteration.
    // 调用 Parameters(params, true) 时进入这个构造函数。第二个参数只区分重载，函数体不根据其值分支。
    __host__ __device__ Parameters(const Parameters &params, bool)
        // 切换读写方向，层容量乘 4，深度加 1。传给四个子块的是新的参数副本。
        : point_selector((params.point_selector + 1) % 2)
        , num_nodes_at_this_level(4 * params.num_nodes_at_this_level)
        , depth(params.depth + 1)
        , max_depth(params.max_depth)
        , min_points_per_node(params.min_points_per_node)
    {
    }
};

////////////////////////////////////////////////////////////////////////////////
// Build a quadtree on the GPU. Use CUDA Dynamic Parallelism.
//
// The algorithm works as follows. The host (CPU) launches one block of
// NUM_THREADS_PER_BLOCK threads. That block will do the following steps:
//
// 1- Check the number of points and its depth.
//
// We impose a maximum depth to the tree and a minimum number of points per
// node. If the maximum depth is exceeded or the minimum number of points is
// reached. The threads in the block exit.
//
// Before exiting, they perform a buffer swap if it is needed. Indeed, the
// algorithm uses two buffers to permute the points and make sure they are
// properly distributed in the quadtree. By design we want all points to be
// in the first buffer of points at the end of the algorithm. It is the reason
// why we may have to swap the buffer before leavin (if the points are in the
// 2nd buffer).
//
// 2- Count the number of points in each child.
//
// If the depth is not too high and the number of points is sufficient, the
// block has to dispatch the points into four geometrical buckets: Its
// children. For that purpose, we compute the center of the bounding box and
// count the number of points in each quadrant.
//
// The set of points is divided into sections. Each section is given to a
// warp of threads (32 threads). Warps use __ballot and __popc intrinsics
// to count the points. See the Programming Guide for more information about
// those functions.
//
// 3- Scan the warps' results to know the "global" numbers.
//
// Warps work independently from each other. At the end, each warp knows the
// number of points in its section. To know the numbers for the block, the
// block has to run a scan/reduce at the block level. It's a traditional
// approach. The implementation in that sample is not as optimized as what
// could be found in fast radix sorts, for example, but it relies on the same
// idea.
//
// 4- Move points.
//
// Now that the block knows how many points go in each of its 4 children, it
// remains to dispatch the points. It is straightforward.
//
// 5- Launch new blocks.
//
// The block launches four new blocks: One per children. Each of the four blocks
// will apply the same algorithm.
////////////////////////////////////////////////////////////////////////////////
// 【第一遍计数，第二遍搬点，最后启动四个孩子】每个块负责一个节点，只有根网格只含一个块。
template <int NUM_THREADS_PER_BLOCK>
__global__ void build_quadtree_kernel(Quadtree_node *nodes, Points *points, Parameters params)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // The number of warps in a block.
    const int NUM_WARPS_PER_BLOCK = NUM_THREADS_PER_BLOCK / warpSize;

    // Shared memory to store the number of points.
    // 动态共享内存有 4 象限 × 4 Warp = 16 个 int。先存点数，随后改存起点，最后存下一个可写位置。
    extern __shared__ int smem[];

    // s_num_pts[4][NUM_WARPS_PER_BLOCK];
    // Addresses of shared memory.
    // 每个线程各有四个指针，指向同一块共享内存的四行。行号是象限，列号是处理原始输入的 Warp。
    volatile int *s_num_pts[4];

    for (int i = 0; i < 4; ++i)
        // 以右上角为例，s_num_pts[1][2] 对应 smem[1 × 4 + 2]，即 smem[6]。
        s_num_pts[i] = (volatile int *)&smem[i * NUM_WARPS_PER_BLOCK];

    // Compute the coordinates of the threads in the block.
    // 跟踪块内线程 70。它属于 Warp 2，在组内编号为 6。
    const int warp_id = threadIdx.x / warpSize;
    const int lane_id = threadIdx.x % warpSize;

    // Mask for compaction.
    // Same as: asm( "mov.u32 %0, %%lanemask_lt;" : "=r"(lane_mask_lt) );
    // 只看编号比自己小的 lane。lane 6 对应 (1 << 6) - 1 = 0x3f，后面用来算组内写入次序。
    int lane_mask_lt = (1 << lane_id) - 1;

    // The current node.
    // nodes 指向本次子网格负责的四兄弟中的第一个。根网格从整棵树的第 0 个槽开始。
    Quadtree_node &node = nodes[blockIdx.x];

    // The number of points in the node.
    int num_points = node.num_points();

    float2 center;
    int    range_begin, range_end;
    int    warp_cnts[4] = {0, 0, 0, 0};
    //
    // 1- Check the number of points and its depth.
    //

    // Stop the recursion here. Make sure points[0] contains all the points.
    // 【叶子】只要深度到上限或点数不超过 16 就停止。整个块都在处理同一节点，判断结果一致。
    if (params.depth >= params.max_depth || num_points <= params.min_points_per_node) {
        // 停在奇数深度时最新数据在 B，需复制回 A。偶数深度的数据已在 A，可直接返回。
        if (params.point_selector == 1) {
            int it = node.points_begin(), end = node.points_end();

            // 对跟踪点的叶子 [279, 295)，线程 9 将 B[279 + 9] 原位复制到 A[288]，不再重排。
            for (it += threadIdx.x; it < end; it += NUM_THREADS_PER_BLOCK)
                if (it < end)
                    points[0].set_point(it, points[1].get_point(it));
        }

        return;
    }

    // Compute the center of the bounding box of the points.
    const Bounding_box &bbox = node.bounding_box();

    bbox.compute_center(center);

    // Find how many points to give to each warp.
    // 【按输入区间分工】根节点有 1024 个点，每个 Warp 分 256 个，四个 Warp 均会遇到所有象限。
    int num_points_per_warp = max(warpSize, (num_points + NUM_WARPS_PER_BLOCK - 1) / NUM_WARPS_PER_BLOCK);

    // Each warp of threads will compute the number of points to move to each
    // quadrant.
    // Warp 2 处理 [512, 768)。线程 70 第三次读 512 + 6 + 2 × 32 = 582。
    range_begin = node.points_begin() + warp_id * num_points_per_warp;
    // 小节点每组至少分配 32 个候选位置。最后一组可能只剩部分有效点，有些组甚至没有数据。
    range_end   = min(range_begin + num_points_per_warp, node.points_end());

    //
    // 2- Count the number of points in each child.
    //

    // Input points.
    const Points &in_points = points[params.point_selector];

    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);
    // Compute the number of points.
    // tile32.any 让组内线程一起判断本轮是否继续。即使只剩几个点，其他 lane 也一起执行投票。
    for (int range_it = range_begin + tile32.thread_rank(); tile32.any(range_it < range_end); range_it += warpSize) {
        // Is it still an active thread?
        bool is_active = range_it < range_end;

        // Load the coordinates of the point.
        // 无效 lane 不读越界的点。临时填入的 (0, 0) 还要靠 is_active 排除，否则会被算进左下区。
        float2 p = is_active ? in_points.get_point(range_it) : make_float2(0.0f, 0.0f);

        // Count top-left points.
        // ballot 把 32 个谓词打包成位图，__popc 统计置位数量。各 lane 累积相同的四项局部计数。
        int num_pts = __popc(tile32.ballot(is_active && p.x < center.x && p.y >= center.y));
        warp_cnts[0] += tile32.shfl(num_pts, 0);

        // Count top-right points.
        // A[582] ≈ (0.607401, 0.853004)，在根中心的右上方，对应表的第 1 行。
        num_pts = __popc(tile32.ballot(is_active && p.x >= center.x && p.y >= center.y));
        warp_cnts[1] += tile32.shfl(num_pts, 0);

        // Count bottom-left points.
        num_pts = __popc(tile32.ballot(is_active && p.x < center.x && p.y < center.y));
        warp_cnts[2] += tile32.shfl(num_pts, 0);

        // Count bottom-right points.
        num_pts = __popc(tile32.ballot(is_active && p.x >= center.x && p.y < center.y));
        warp_cnts[3] += tile32.shfl(num_pts, 0);
    }

    // 只有每个 Warp 的 lane 0 写一列。右上一行四个数为 69、53、62、52，其中 62 来自 Warp 2。
    if (tile32.thread_rank() == 0) {
        s_num_pts[0][warp_id] = warp_cnts[0];
        s_num_pts[1][warp_id] = warp_cnts[1];
        s_num_pts[2][warp_id] = warp_cnts[2];
        s_num_pts[3][warp_id] = warp_cnts[3];
    }

    // Make sure warps have finished counting.
    // 等四列都写好才可以按行读取。写表时每组管一列，下一步每组管一行。
    cg::sync(cta);

    //
    // 3- Scan the warps' results to know the "global" numbers.
    //

    // First 4 warps scan the numbers of points per child (inclusive scan).
    // 【计数变起点】Warp 1 取右上一行，前 4 个 lane 分别代表刚才处理输入的 4 个 Warp。
    if (warp_id < 4) {
        int num_pts = tile32.thread_rank() < NUM_WARPS_PER_BLOCK ? s_num_pts[warp_id][tile32.thread_rank()] : 0;
#pragma unroll

        // 先按距离 1 取左邻居，再按距离 2。右上行从 [69,53,62,52] 变成 [69,122,115,114]，
        // 再变成 [69,122,184,236]。这是包含自己的前缀和，最后一格 236 是整个右上区的点数。
        for (int offset = 1; offset < NUM_WARPS_PER_BLOCK; offset *= 2) {
            int n = tile32.shfl_up(num_pts, offset);

            if (tile32.thread_rank() >= offset)
                num_pts += n;
        }

        if (tile32.thread_rank() < NUM_WARPS_PER_BLOCK)
            s_num_pts[warp_id][tile32.thread_rank()] = num_pts;
    }

    // 等四行均计算完成，Warp 0 才能读取其他组写好的行尾。
    cg::sync(cta);

    // Compute global offsets.
    // 左上共 256 个，给右上整行加 256 得 [325,378,440,492]。它们是各段的结束位置，右端不包含。
    if (warp_id == 0) {
        int sum = s_num_pts[0][NUM_WARPS_PER_BLOCK - 1];

        for (int row = 1; row < 4; ++row) {
            // 先保存当前象限原来的总数，下一行需要在累计量中加上它。
            int tmp = s_num_pts[row][NUM_WARPS_PER_BLOCK - 1];
            // 让同组线程先读完旧行尾再修改。第二次组内同步把修改和下一轮隔开。
            cg::sync(tile32);

            if (tile32.thread_rank() < NUM_WARPS_PER_BLOCK)
                s_num_pts[row][tile32.thread_rank()] += sum;

            cg::sync(tile32);
            sum += tmp;
        }
    }

    cg::sync(cta);

    // Make the scan exclusive.
    // 把 16 格当成一维表整体向右移一格，首格补 0，再加上当前节点在整个点数组中的起始下标。
    int val = 0;
    if (threadIdx.x < 4 * NUM_WARPS_PER_BLOCK) {
        // 右上一行于是变成 [256,325,378,440]。根节点 Warp 2 负责把自己的 62 个右上点放进 [378,440)。
        val = threadIdx.x == 0 ? 0 : smem[threadIdx.x - 1];
        val += node.points_begin();
    }

    // 所有参与线程先把前一格旧值保存在各自的 val。若过早覆盖，后一个线程就会读到新值。
    cg::sync(cta);

    if (threadIdx.x < 4 * NUM_WARPS_PER_BLOCK) {
        smem[threadIdx.x] = val;
    }

    // 等新的起点全部写好，全块再按列读取。
    cg::sync(cta);

    //
    // 4- Move points.
    //
    if (!(params.depth >= params.max_depth || num_points <= params.min_points_per_node)) {
        // Output points.
        // 【再次遍历同一批点】从另一对数组写出，避免把还没读到的输入提前覆盖。
        Points &out_points = points[(params.point_selector + 1) % 2];

        // 现在 warp_cnts 是本组在四个象限中的下一写入位置。每处理 32 个候选点就按各自命中数推进。
        warp_cnts[0] = s_num_pts[0][warp_id];
        warp_cnts[1] = s_num_pts[1][warp_id];
        warp_cnts[2] = s_num_pts[2][warp_id];
        warp_cnts[3] = s_num_pts[3][warp_id];

        const Points &in_points = points[params.point_selector];
        // Reorder points.
        for (int range_it = range_begin + tile32.thread_rank(); tile32.any(range_it < range_end);
             range_it += warpSize) {
            // Is it still an active thread?
            bool is_active = range_it < range_end;

            // Load the coordinates of the point.
            float2 p = is_active ? in_points.get_point(range_it) : make_float2(0.0f, 0.0f);

            // Count top-left points.
            bool pred = is_active && p.x < center.x && p.y >= center.y;
            int  vote = tile32.ballot(pred);
            // 对每个象限都算一次编号。只有 pred 为真的线程写入，四个互斥条件保证有效点只写一次。
            int  dest = warp_cnts[0] + __popc(vote & lane_mask_lt);

            if (pred)
                out_points.set_point(dest, p);

            warp_cnts[0] += tile32.shfl(__popc(vote), 0);

            // Count top-right points.
            // 第三轮读 576～607。前两轮 Warp 2 在右上分别写了 5、8 个，本轮起点为 378 + 5 + 8 = 391。
            pred = is_active && p.x >= center.x && p.y >= center.y;
            vote = tile32.ballot(pred);
            // 这轮右上位图为 0x2000c26d。lane 6 之前有 0、2、3、5 命中，__popc(vote & 0x3f) = 4。
            dest = warp_cnts[1] + __popc(vote & lane_mask_lt);

            if (pred)
                // 线程 70 把 A[582] 写到 B[391 + 4]，即 x_d1[395] 和 y_d1[395]。
                out_points.set_point(dest, p);

            // 本轮 9 个命中，所以全组下次从 391 + 9 = 400 开始写右上区，当前点的组内序号只用一次。
            warp_cnts[1] += tile32.shfl(__popc(vote), 0);

            // Count bottom-left points.
            pred = is_active && p.x < center.x && p.y < center.y;
            vote = tile32.ballot(pred);
            dest = warp_cnts[2] + __popc(vote & lane_mask_lt);

            if (pred)
                out_points.set_point(dest, p);

            warp_cnts[2] += tile32.shfl(__popc(vote), 0);

            // Count bottom-right points.
            pred = is_active && p.x >= center.x && p.y < center.y;
            vote = tile32.ballot(pred);
            dest = warp_cnts[3] + __popc(vote & lane_mask_lt);

            if (pred)
                out_points.set_point(dest, p);

            warp_cnts[3] += tile32.shfl(__popc(vote), 0);
        }
    }

    // 等全块搬完所有点、用完起点，才允许各组把共享表改成新的结束位置。
    cg::sync(cta);

    // 每组的 lane 0 写回自己的列。根节点最后一列为 256、492、754、1024。
    if (tile32.thread_rank() == 0) {
        s_num_pts[0][warp_id] = warp_cnts[0];
        s_num_pts[1][warp_id] = warp_cnts[1];
        s_num_pts[2][warp_id] = warp_cnts[2];
        s_num_pts[3][warp_id] = warp_cnts[3];
    }

    // 等最后一列的写入也完成，下面的启动线程才会读出四个子区间的边界。
    cg::sync(cta);

    //
    // 5- Launch new blocks.
    //
    if (!(params.depth >= params.max_depth || num_points <= params.min_points_per_node)) {
        // The last thread launches new blocks.
        // 【创建孩子】用固定编号 127 来启动。它是 Warp 3 的 lane 31，写本列的 lane 0 是线程 96。
        if (threadIdx.x == NUM_THREADS_PER_BLOCK - 1) {
            // The children.
            // 记整个节点数组为 tree。当前 nodes 指向本组兄弟之首，id & ~3 抹去低两位，得到组首的层内编号。
            // 先减去组首编号回到本层开头，再跳过整层容量。children 此时指向下一整层的开头。
            Quadtree_node *children = &nodes[params.num_nodes_at_this_level - (node.id() & ~3)];

            // The offsets of the children at their level.
            // 深度 2 的节点 4 收到 nodes = tree + 9。本层有 16 个槽，children = tree + 9 + 16 - 4 = tree + 21。
            // child_offset = 4 × 4 = 16，于是该节点四个孩子的首地址为 tree + 37。
            int child_offset = 4 * node.id();

            // Set IDs.
            children[child_offset + 0].set_id(4 * node.id() + 0);
            children[child_offset + 1].set_id(4 * node.id() + 1);
            children[child_offset + 2].set_id(4 * node.id() + 2);
            children[child_offset + 3].set_id(4 * node.id() + 3);

            const Bounding_box &bbox = node.bounding_box();
            // Points of the bounding-box.
            const float2 &p_min = bbox.get_min();
            const float2 &p_max = bbox.get_max();

            // Set the bounding boxes of the children.
            // 由本节点中心切成左上、右上、左下、右下。每个孩子只是改包围盒和区间，没有重复分配点数组。
            children[child_offset + 0].set_bounding_box(p_min.x, center.y, center.x,
                                                        p_max.y); // Top-left.
            children[child_offset + 1].set_bounding_box(center.x, center.y, p_max.x,
                                                        p_max.y); // Top-right.
            children[child_offset + 2].set_bounding_box(p_min.x, p_min.y, center.x,
                                                        center.y); // Bottom-left.
            children[child_offset + 3].set_bounding_box(center.x, p_min.y, p_max.x,
                                                        center.y); // Bottom-right.

            // Set the ranges of the children.

            // 根节点四段依次是 [0,256)、[256,492)、[492,754)、[754,1024)。B[395] 交给第 1 个子块。
            children[child_offset + 0].set_range(node.points_begin(), s_num_pts[0][warp_id]);
            children[child_offset + 1].set_range(s_num_pts[0][warp_id], s_num_pts[1][warp_id]);
            children[child_offset + 2].set_range(s_num_pts[1][warp_id], s_num_pts[2][warp_id]);
            children[child_offset + 3].set_range(s_num_pts[2][warp_id], s_num_pts[3][warp_id]);

            // Launch 4 children.
            // 一个父块发出一次 <<<4,128,64>>>，子网格四个块分别接手一个孩子，每块都有独立的共享表。
            // 深度 1 的右上节点以 (0.75,0.75) 为中心。线程 85 读 B[395]，这次点在左上，写 A[256 + 25 + 7]。
            // 深度 2 的线程 32 把 A[288] 写到 B[288]，深度 3 有 16 个点，按叶子逻辑由线程 9 复制回来。
            build_quadtree_kernel<NUM_THREADS_PER_BLOCK>
                <<<4, NUM_THREADS_PER_BLOCK, 4 * NUM_WARPS_PER_BLOCK * sizeof(int)>>>(
                    &children[child_offset], points, Parameters(params, true));
        }
    }
}

////////////////////////////////////////////////////////////////////////////////
// Make sure a Quadtree is properly defined.
////////////////////////////////////////////////////////////////////////////////
// 【主机验证】此处 nodes 指向一整层的起点，idx 用层内编号。注意与 GPU 收到的兄弟组首区分。
bool check_quadtree(const Quadtree_node *nodes, int idx, int num_pts, Points *pts, Parameters params)
{
    const Quadtree_node &node       = nodes[idx];
    int                  num_points = node.num_points();

    if (!(params.depth == params.max_depth || num_points <= params.min_points_per_node)) {
        int num_points_in_children = 0;

        // 内部节点将四个孩子的点数相加，检查是否等于父节点点数。再转到下一层递归。
        num_points_in_children += nodes[params.num_nodes_at_this_level + 4 * idx + 0].num_points();
        num_points_in_children += nodes[params.num_nodes_at_this_level + 4 * idx + 1].num_points();
        num_points_in_children += nodes[params.num_nodes_at_this_level + 4 * idx + 2].num_points();
        num_points_in_children += nodes[params.num_nodes_at_this_level + 4 * idx + 3].num_points();

        if (num_points_in_children != node.num_points())
            return false;

        return check_quadtree(
                   &nodes[params.num_nodes_at_this_level], 4 * idx + 0, num_pts, pts, Parameters(params, true))
            && check_quadtree(
                   &nodes[params.num_nodes_at_this_level], 4 * idx + 1, num_pts, pts, Parameters(params, true))
            && check_quadtree(
                   &nodes[params.num_nodes_at_this_level], 4 * idx + 2, num_pts, pts, Parameters(params, true))
            && check_quadtree(
                   &nodes[params.num_nodes_at_this_level], 4 * idx + 3, num_pts, pts, Parameters(params, true));
    }

    const Bounding_box &bbox = node.bounding_box();

    // 叶子逐点检查下标上界和包围盒。原版没有逐个追踪输入编号，图里给出的路径来自额外跟踪。
    for (int it = node.points_begin(); it < node.points_end(); ++it) {
        if (it >= num_pts)
            return false;

        float2 p = pts->get_point(it);

        if (!bbox.contains(p))
            return false;
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////
// Parallel random number generator.
////////////////////////////////////////////////////////////////////////////////
struct Random_generator
{
    int count;

    __host__ __device__ Random_generator()
        : count(0)
    {
    }
    __host__ __device__ unsigned int hash(unsigned int a)
    {
        a = (a + 0x7ed55d16) + (a << 12);
        a = (a ^ 0xc761c23c) ^ (a >> 19);
        a = (a + 0x165667b1) + (a << 5);
        a = (a + 0xd3a2646c) ^ (a << 9);
        a = (a + 0xfd7046c5) + (a << 3);
        a = (a ^ 0xb55a4f09) ^ (a >> 16);
        return a;
    }

    __host__ __device__ __forceinline__ cuda::std::tuple<float, float> operator()()
    {
#ifdef __CUDA_ARCH__
        // 依照线程全局编号与当前计数取种子，借助 Thrust 生成一对坐标。
        unsigned seed = hash(blockIdx.x * blockDim.x + threadIdx.x + count);
        // thrust::generate may call operator() more than once per thread.
        // Hence, increment count by grid size to ensure uniqueness of seed
        count += blockDim.x * gridDim.x;
#else
        unsigned seed = hash(0);
#endif
        thrust::default_random_engine                    rng(seed);
        thrust::random::uniform_real_distribution<float> distrib;
        return cuda::std::make_tuple(distrib(rng), distrib(rng));
    }
};

////////////////////////////////////////////////////////////////////////////////
// Allocate GPU structs, launch kernel and clean up
////////////////////////////////////////////////////////////////////////////////
bool cdpQuadtree(int warp_size)
{
    // Constants to control the algorithm.
    // 【主机入口】输入 1024 个点，最多递归到深度 8，节点至多 16 个点时提前停止。
    const int num_points          = 1024;
    const int max_depth           = 8;
    const int min_points_per_node = 16;

    // Allocate memory for points.
    // 这四个 device_vector 拥有坐标存储，离开作用域时释放。用两对数组轮流读写，供各层重排。
    thrust::device_vector<float> x_d0(num_points);
    thrust::device_vector<float> x_d1(num_points);
    thrust::device_vector<float> y_d0(num_points);
    thrust::device_vector<float> y_d1(num_points);

    // Generate random points.
    Random_generator rnd;
    thrust::generate(
        thrust::make_zip_iterator(x_d0.begin(), y_d0.begin()), thrust::make_zip_iterator(x_d0.end(), y_d0.end()), rnd);

    // Host structures to analyze the device ones.
    Points points_init[2];
    points_init[0].set(thrust::raw_pointer_cast(&x_d0[0]), thrust::raw_pointer_cast(&y_d0[0]));
    points_init[1].set(thrust::raw_pointer_cast(&x_d1[0]), thrust::raw_pointer_cast(&y_d1[0]));

    // Allocate memory to store points.
    Points *points;
    // 这里只复制两个 Points 描述对象，里面保存设备指针，没有再复制 1024 个点。
    checkCudaErrors(cudaMalloc((void **)&points, 2 * sizeof(Points)));
    checkCudaErrors(cudaMemcpy(points, points_init, 2 * sizeof(Points), cudaMemcpyHostToDevice));

    // We could use a close form...
    int max_nodes = 0;

    // 本循环预留深度 0～7，共 21845 个槽。若深度 7 仍有节点超过 16 个点，还会创建深度 8 的孩子，
    // 完整预留到深度 8 需要 87381 个槽。这次实测最深到 4，没有触发这一边界。
    for (int i = 0, num_nodes_at_level = 1; i < max_depth; ++i, num_nodes_at_level *= 4)
        max_nodes += num_nodes_at_level;

    // Allocate memory to store the tree.
    Quadtree_node root;
    // 根节点起初负责完整的 [0, 1024)，之后孩子只在分给自己的子区间里调整顺序。
    root.set_range(0, num_points);
    Quadtree_node *nodes;
    checkCudaErrors(cudaMalloc((void **)&nodes, max_nodes * sizeof(Quadtree_node)));
    checkCudaErrors(cudaMemcpy(nodes, &root, sizeof(Quadtree_node), cudaMemcpyHostToDevice));

    // Build the quadtree.
    Parameters params(max_depth, min_points_per_node);
    std::cout << "Launching CDP kernel to build the quadtree" << std::endl;
    const int    NUM_THREADS_PER_BLOCK = 128; // Do not use less than 128 threads.
    const int    NUM_WARPS_PER_BLOCK   = NUM_THREADS_PER_BLOCK / warp_size;
    // 动态共享内存按块计算。4 个象限 × (128 / 32) 个 Warp × 4 字节 = 64 字节。
    const size_t smem_size             = 4 * NUM_WARPS_PER_BLOCK * sizeof(int);
    // 主机只启动根网格，后续子网格由需要继续细分的块启动。实测 48 个内部节点、145 个叶子。
    build_quadtree_kernel<NUM_THREADS_PER_BLOCK><<<1, NUM_THREADS_PER_BLOCK, smem_size>>>(nodes, points, params);
    checkCudaErrors(cudaGetLastError());

    // Copy points to CPU.
    // 最终只取 A。奇数深度停止的 502 个点由叶子从 B 复制回来，其余 522 个点已经在 A。
    thrust::host_vector<float> x_h(x_d0);
    thrust::host_vector<float> y_h(y_d0);
    Points                     host_points;
    host_points.set(thrust::raw_pointer_cast(&x_h[0]), thrust::raw_pointer_cast(&y_h[0]));

    // Copy nodes to CPU.
    Quadtree_node *host_nodes = new Quadtree_node[max_nodes];
    checkCudaErrors(cudaMemcpy(host_nodes, nodes, max_nodes * sizeof(Quadtree_node), cudaMemcpyDeviceToHost));

    // Validate the results.
    bool ok = check_quadtree(host_nodes, 0, num_points, &host_points, params);
    std::cout << "Results: " << (ok ? "OK" : "FAILED") << std::endl;

    // Free CPU memory.
    delete[] host_nodes;

    // Free memory.
    // 这里释放节点和两个 Points 描述对象。坐标缓冲区仍归上面的 device_vector 管理。
    checkCudaErrors(cudaFree(nodes));
    checkCudaErrors(cudaFree(points));

    return ok;
}

////////////////////////////////////////////////////////////////////////////////
// Main entry point.
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    // Find/set the device.
    // The test requires an architecture SM35 or greater (CDP capable).
    int            cuda_device = findCudaDevice(argc, (const char **)argv);
    cudaDeviceProp deviceProps;
    checkCudaErrors(cudaGetDeviceProperties(&deviceProps, cuda_device));
    int cdpCapable = (deviceProps.major == 3 && deviceProps.minor >= 5) || deviceProps.major >= 4;

    printf(
        "GPU device %s has compute capabilities (SM %d.%d)\n", deviceProps.name, deviceProps.major, deviceProps.minor);

    if (!cdpCapable) {
        std::cerr << "cdpQuadTree requires SM 3.5 or higher to use CUDA Dynamic "
                     "Parallelism.  Exiting...\n"
                  << std::endl;
        exit(EXIT_WAIVED);
    }

    bool ok = cdpQuadtree(deviceProps.warpSize);

    return (ok ? EXIT_SUCCESS : EXIT_FAILURE);
}

/* Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

/* This sample demonstrates two mdspan-centric features from CCCL 3.3:
 *
 *   1. DLPack <-> cuda::std::mdspan bridging through
 *      cuda::to_device_mdspan<T, Rank>(DLTensor)  ->  cuda::device_mdspan
 *      cuda::to_dlpack_tensor(device_mdspan)      ->  DLManagedTensor
 *      The DLPack format is the interchange protocol used by PyTorch,
 *      JAX, CuPy, and other frameworks; cuda::device_mdspan is the
 *      device-side view with rich shape/stride metadata for kernels.
 *
 *   2. cuda::shared_memory_mdspan: a multi-dimensional view over a
 *      shared-memory tile. The accessor guarantees shared-memory
 *      load/store instructions and adds address-space safety checks.
 *
 * A sample matrix is built on the device, wrapped in a DLTensor,
 * converted to a cuda::device_mdspan, and two kernels run against it:
 * scale_rows_kernel multiplies row i by (i + 1), and
 * shared_tile_transpose_kernel uses a cuda::shared_memory_mdspan to
 * transpose a block-sized tile through shared memory. The output
 * mdspan is then converted back to DLPack metadata and printed.
 */

// 学习路线：从 main 的两块显存出发，先看 make_row_major_dltensor 和 scale_rows_kernel，
// 再进 shared_tile_transpose_kernel 跟踪 [2][3]。同目录 libcuxxMdspan.html 可切换四种视图。
// 本工程配套的 CCCL 3.3.3 中，末尾的 to_dlpack_tensor 返回保管形状和步长的包装对象。
// 开头提到的 DLManagedTensor 与这条路径的实际类型有区别，dl_wrapper.get() 按值返回 DLTensor。
/* Includes, system */
#include <stdio.h>
#include <stdlib.h>
#include <vector>

/* Includes, cuda */
#include <cuda_runtime.h>
#include <helper_cuda.h>

/* Includes, cccl */
#include <cuda/mdspan>
#include <cuda/std/array>
#include <cuda/std/cstdint>
#include <cuda/std/mdspan>

// 行、列和分块边长碰巧都是 8。本例矩阵能放进一个块，转置后形状和转置前相同。
#define ROWS 8
#define COLS 8
#define TILE 8 /* matches ROWS / COLS for simplicity */

// dextents 的第二个模板参数是维数 2，两个方向的长度在构造时传入。坐标下标统一从 0 开始。
using extents2d = cuda::std::dextents<cuda::std::size_t, 2>;

/* Kernel A: multiply row i of a 2-D device_mdspan by (i + 1).  Templated
 * on the mdspan type so it accepts the exact type produced by
 * cuda::to_device_mdspan (which uses layout_stride_relaxed and int64_t
 * extents). */
// 上方注释的布局名要对照实际版本。CCCL 3.3.3 的 to_device_mdspan 默认采用 layout_stride，
// 维度大小的类型为 int64_t。用模板接收返回类型，调用者可以保留 DLPack 给出的真实步长。
template <typename Tensor>
__global__ void scale_rows_kernel(Tensor tensor)
{
    // 线程用 (x,y)，矩阵用 (行,列)。本例块 (0,0) 的线程 (3,2) 对应 r=2、c=3，块内线性编号 2×8+3=19。
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    // extent(0) 是行数，extent(1) 是列数。两个判断都在范围内才读写，下标最大为 7。
    if (r < static_cast<int>(tensor.extent(0)) && c < static_cast<int>(tensor.extent(1))) {
        // 地址由视图的映射计算。这里偏移为 2×8+3×1=19 个 float，距起点 76 字节。
        // 线程 19 把初值 19 乘以行号加一，得到 57，写回 d_in[19]。各线程只读写自己的元素。
        tensor(r, c) *= static_cast<float>(r + 1);
    }
}

/* Kernel B: block-tile transpose driven by a shared_memory_mdspan.
 * Each block loads a TILE x TILE tile from the input into shared memory
 * through a cuda::shared_memory_mdspan, transposes in shared, and writes
 * to the output. */
template <typename InTensor, typename OutTensor>
__global__ void shared_tile_transpose_kernel(InTensor in, OutTensor out)
{
    // 真正分配存储的是 __shared__ 数组。每块有 8×8×4=256 字节，块结束时自动回收。
    __shared__ float smem_storage[TILE * TILE];
    // smem 为这块存储提供二维访问和共享内存访问器。默认行优先，smem(2,3) 对应 smem_storage[19]。
    cuda::shared_memory_mdspan smem(smem_storage, cuda::std::dextents<cuda::std::size_t, 2>{TILE, TILE});

    // tr、tc 是块内的行列坐标，r、c 是全局输入坐标。只有一块时两套坐标相等。
    const int tr = threadIdx.y;
    const int tc = threadIdx.x;
    const int r  = blockIdx.y * TILE + tr;
    const int c  = blockIdx.x * TILE + tc;

    // 写入阶段，线程 19 (x=3,y=2) 写 smem(2,3)=57，线程 26 (x=2,y=3) 写 smem(3,2)=104。
    if (r < static_cast<int>(in.extent(0)) && c < static_cast<int>(in.extent(1))) {
        smem(tr, tc) = in(r, c);
    }
    // 屏障放在条件外，整个块的 64 个线程都必须到达。读共享内存前，先等相应写入全部完成。
    // 线程 19 和 26 恰好都在 warp 0。换看 [2][5]，线程 21 写入 63，线程 42（warp 1）要读它，
    // 只在各自 warp 内等待无法覆盖这对读写。该核函数不会用下一轮输入覆盖 smem，因此只需这一次屏障。
    __syncthreads();

    // 转置分两层。第一层交换块的位置，输入块 (bx,by) 在输出中变成 (by,bx)，块内写入仍用 tr、tc。
    // 本例块号 (0,0) 交换后不变。如果推广到非方阵，还要相应调换输出形状、行跨度和校验下标。
    const int r_out = blockIdx.x * TILE + tr;
    const int c_out = blockIdx.y * TILE + tc;
    if (r_out < static_cast<int>(out.extent(0)) && c_out < static_cast<int>(out.extent(1))) {
        // 第二层交换块内的读取坐标。线程 26 的 tr=3、tc=2，所以读 smem(2,3)=57，写 out(3,2)=d_out[26]。
        // 线程 19 则读 smem(3,2)=104，写 d_out[19]。跟着数值走才能看清同一元素由哪两个线程交接。
        // 这样输入和输出两端都可以让相邻的 tc 访问相邻列，跨行的读取交给块内共享内存。
        out(r_out, c_out) = smem(tc, tr);
    }
}

// DLTensor 里的 shape 和 strides 都是指针。这两个小数组保存在主机端的同一对象中，矩阵数据仍留在显存。
struct DLTensorStorage
{
    ::DLTensor                              tensor{};
    cuda::std::array<cuda::std::int64_t, 2> shape{};
    cuda::std::array<cuda::std::int64_t, 2> strides{};

    DLTensorStorage() = default;

    /* tensor.shape / tensor.strides point back into this object's own shape /
     * strides members, so the object is self-referential. Any copy or move
     * (including the by-value return from make_row_major_dltensor) must re-seat
     * those pointers at the new location. Relying on NRVO to elide the copy is
     * not portable -- NRVO is not guaranteed for named returns -- and a stale
     * pointer into a moved-from temporary makes cuda::to_device_mdspan read
     * garbage extents and abort. */
    // 按值返回具名局部对象时，不能依赖编译器一定消去复制。即使返回时复制，也要让新对象的元数据有效。
    DLTensorStorage(const DLTensorStorage &other) { *this = other; }
    DLTensorStorage &operator=(const DLTensorStorage &other)
    {
        // 先复制描述符，tensor.data 继续指向原设备缓冲区。接着复制两个小数组，最后重绑它们的指针。
        tensor         = other.tensor;
        shape          = other.shape;
        strides        = other.strides;
        // 如果省去下面两行，复制品可能仍指向原对象内部的数组，原对象离开作用域后就会出现悬空指针。
        tensor.shape   = shape.data();
        tensor.strides = strides.data();
        return *this;
    }
};

static DLTensorStorage make_row_major_dltensor(float *device_ptr, int rows, int cols, int device_ordinal)
{
    DLTensorStorage s;
    // shape 表示各维长度，strides 表示该维坐标加 1 时跨过多少个元素。连续的 8×8 行优先矩阵取 {8,1}。
    // 对照带行填充的图像：若每行有效 1920 个 float，实际 pitch 为 8192 字节，行步长应为 2048。
    s.shape              = {rows, cols};
    s.strides            = {cols, 1};
    // data 借用调用者的设备指针。设备类型和编号让接收方知道指针属于哪张 CUDA 卡，封装过程不搬运像素。
    s.tensor.data        = device_ptr;
    s.tensor.device      = ::DLDevice{::kDLCUDA, device_ordinal};
    s.tensor.ndim        = 2;
    // 32 表示标量位宽，1 表示每个元素含一个标量。这里的 lanes 是数据类型的一部分，与 warp 的 lane 无关。
    s.tensor.dtype       = ::DLDataType{::DLDataTypeCode::kDLFloat, 32, 1};
    s.tensor.shape       = s.shape.data();
    s.tensor.strides     = s.strides.data();
    // byte_offset 单位为字节，strides 单位为元素。FP32 字节偏移 = byte_offset + 4×(行×行步长 + 列×列步长)。
    // 例如从原图 [1][1] 裁出 4×4 区域，shape 改为 {4,4}，保留 {8,1}，byte_offset=9×4=36。
    // 局部 [1][2] 的总偏移是 36+4×(1×8+2)=76 字节，仍对应原图的 [2][3]。图中可对照这一实验。
    s.tensor.byte_offset = 0;
    return s;
}

int main(int argc, char **argv)
{
    int devID = findCudaDevice(argc, (const char **)argv);
    cudaDeviceProp props;
    checkCudaErrors(cudaGetDeviceProperties(&props, devID));
    printf("Device: %s (Compute Capability %d.%d)\n\n", props.name, props.major, props.minor);

    // 主机程序负责两次 cudaMalloc 和最后的两次 cudaFree。每块设备存储有 64 个 float，各占 256 字节。
    float       *d_in  = nullptr;
    float       *d_out = nullptr;
    const size_t nelem = static_cast<size_t>(ROWS) * COLS;
    checkCudaErrors(cudaMalloc(&d_in, nelem * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_out, nelem * sizeof(float)));

    // 用一维下标作初始值，便于反查读到了哪一格。host[2×8+3] 写入 19，随后整块拷到 d_in。
    std::vector<float> host(nelem);
    for (int r = 0; r < ROWS; ++r) {
        for (int c = 0; c < COLS; ++c) {
            host[r * COLS + c] = static_cast<float>(r * COLS + c);
        }
    }
    checkCudaErrors(cudaMemcpy(d_in, host.data(), nelem * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemset(d_out, 0, nelem * sizeof(float)));

    // 这一步生成两个张量描述。实际程序也可以由上游框架提供 DLPack 描述，接收前要确认数据已就绪。
    DLTensorStorage in_dl  = make_row_major_dltensor(d_in, ROWS, COLS, devID);
    DLTensorStorage out_dl = make_row_major_dltensor(d_out, ROWS, COLS, devID);

    // <float,2> 要求类型是 float、维数是 2。转换在主机端检查类型、设备和维数等，保存起点与坐标映射。
    // 本例 byte_offset=0，in_md.data_handle()==d_in，out_md.data_handle()==d_out，均未复制矩阵。
    auto in_md  = cuda::to_device_mdspan<float, 2>(in_dl.tensor);
    auto out_md = cuda::to_device_mdspan<float, 2>(out_dl.tensor);

    printf("cuda::to_device_mdspan produced a 2-D device_mdspan of shape (%zu, %zu)\n\n",
           in_md.extent(0),
           in_md.extent(1));

    // 一个 8×8 块正好覆盖 64 个元素。把视图按值传给核函数，只复制访问所需的描述，底层数据仍然共享。
    dim3 block(8, 8);
    dim3 grid((COLS + block.x - 1) / block.x, (ROWS + block.y - 1) / block.y);
    scale_rows_kernel<<<grid, block>>>(in_md);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());

    // CPU 等第一个核函数完成，再拷回 d_in。按原始下标和行号重新计算期望值，可独立排查缩放阶段。
    std::vector<float> scaled(nelem);
    checkCudaErrors(cudaMemcpy(scaled.data(), d_in, nelem * sizeof(float), cudaMemcpyDeviceToHost));
    bool scale_ok = true;
    for (int r = 0; r < ROWS && scale_ok; ++r) {
        for (int c = 0; c < COLS && scale_ok; ++c) {
            const float expect = static_cast<float>((r * COLS + c) * (r + 1));
            if (scaled[r * COLS + c] != expect) {
                printf("scale_rows mismatch at (%d,%d): got %g expected %g\n",
                       r,
                       c,
                       scaled[r * COLS + c],
                       expect);
                scale_ok = false;
            }
        }
    }
    if (scale_ok) {
        printf("scale_rows kernel: OK (row i scaled by i+1 via cuda::device_mdspan)\n");
    }

    // 再从原指针直接构造两个稠密视图。in_md_const 限制经它写入，却能读到上一步改好的 d_in[19]=57。
    // out_md_rw 和 out_md 也指向同一个 d_out。这里可以省略步长，因为两块显存都是连续行优先。
    cuda::device_mdspan<const float, extents2d> in_md_const(d_in, extents2d{ROWS, COLS});
    cuda::device_mdspan<float, extents2d>       out_md_rw(d_out, extents2d{ROWS, COLS});

    // 第二个核函数将元素实际写到新数组。若下游接受非连续步长，另一个办法是仅创建转置视图。
    // 对照实验中将 d_in 的步长换为 {1,8}，视图 [3][2] 仍读 d_in[3×1+2×8]=d_in[19]，数值同样是 57。
    dim3 tile_block(TILE, TILE);
    dim3 tile_grid((COLS + TILE - 1) / TILE, (ROWS + TILE - 1) / TILE);
    shared_tile_transpose_kernel<<<tile_grid, tile_block>>>(in_md_const, out_md_rw);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());

    std::vector<float> transposed(nelem);
    checkCudaErrors(cudaMemcpy(transposed.data(), d_out, nelem * sizeof(float), cudaMemcpyDeviceToHost));
    bool tp_ok = true;
    for (int r = 0; r < ROWS && tp_ok; ++r) {
        for (int c = 0; c < COLS && tp_ok; ++c) {
            // 按输出坐标反查输入。r=3、c=2 时，输出下标为 26，期望值从缩放后的下标 19 取得。
            const float expect = scaled[c * COLS + r];
            if (transposed[r * COLS + c] != expect) {
                printf("transpose mismatch at (%d,%d): got %g expected %g\n",
                       r,
                       c,
                       transposed[r * COLS + c],
                       expect);
                tp_ok = false;
            }
        }
    }
    if (tp_ok) {
        printf("shared_tile_transpose kernel: OK (tile transpose via cuda::shared_memory_mdspan)\n");
    }

    // 用 out_md 导出上一步写进 d_out 的结果。包装对象保管 shape、strides，使用它们期间需保持包装对象存活。
    auto        dl_wrapper = cuda::to_dlpack_tensor(out_md);
    // 这里取到的 DLTensor 只描述原有存储，data 仍指向 d_out。原例只打印元数据，没有把所有权移交给其他框架。
    const auto &dltensor   = dl_wrapper.get();
    printf("\ncuda::to_dlpack_tensor metadata:\n");
    printf("  device       : kDLCUDA (ordinal %d)\n", dltensor.device.device_id);
    printf("  ndim         : %d\n", dltensor.ndim);
    printf("  dtype        : code=%u bits=%u lanes=%u\n",
           static_cast<unsigned>(dltensor.dtype.code),
           static_cast<unsigned>(dltensor.dtype.bits),
           static_cast<unsigned>(dltensor.dtype.lanes));
    printf("  shape        : [%lld, %lld]\n",
           static_cast<long long>(dltensor.shape[0]),
           static_cast<long long>(dltensor.shape[1]));
    if (dltensor.strides != nullptr) {
        printf("  strides      : [%lld, %lld]\n",
               static_cast<long long>(dltensor.strides[0]),
               static_cast<long long>(dltensor.strides[1]));
    }

    // 最后一次使用已经完成。释放后即使相应视图仍在作用域内，也不能再用它访问那块设备存储。
    checkCudaErrors(cudaFree(d_in));
    checkCudaErrors(cudaFree(d_out));

    if (!scale_ok || !tp_ok) {
        return EXIT_FAILURE;
    }
    printf("\nDone\n");
    return EXIT_SUCCESS;
}

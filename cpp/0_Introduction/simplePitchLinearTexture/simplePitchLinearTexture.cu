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

/* pitchLinearTexture
 *
 * This example demonstrates how to use textures bound to pitch linear memory.
 * It performs a shift of matrix elements using wrap addressing mode (aka
 * periodic boundary conditions) on two arrays, a pitch linear and a CUDA array,
 * in order to highlight the differences in using each.
 *
 * Textures binding to pitch linear memory is a new feature in CUDA 2.2,
 * and allows use of texture features such as wrap addressing mode and
 * filtering which are not possible with textures bound to regular linear memory
 */

/*
 * 建议先从 main 读起，进入 runTest 准备数据，遇到 <<<...>>> 再回来看对应的核函数。
 * 同一张图在 GPU 上存两份，分别绑定到纹理对象。两条路径用相同的坐标做循环平移，
 * 再与 CPU 参考结果比较，最后分别统计有效带宽和纹理采样速率。
 *
 * 用浏览器打开 ../../../notes/diagrams/simplePitchLinearTexture.html，
 * 可以对照 cudaMemcpy2D 看行尾填充，再移动输出坐标，观察越界时从哪里取数。
 */

// includes, system
#include <stdio.h>

#ifdef _WIN32
#define WINDOWS_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

// Includes CUDA
#include <cuda_runtime.h>

// Utilities and timing functions
#include <helper_functions.h> // includes cuda.h and cuda_runtime_api.h

// CUDA helper functions
#include <helper_cuda.h> // helper functions for CUDA error check

// 每种核函数各执行 100 次求平均耗时。TILE_DIM 同时决定块的宽和高，每块有 16 × 16 个线程。
#define NUM_REPS 100 // number of repetitions performed
#define TILE_DIM 16  // tile/block size

const char *sSDKsample = "simplePitchLinearTexture";

// Auto-Verification Code
// 两次校验共用这个标记。只要其中一条路径失败，main 最后就会报告失败。
bool bTestResult = true;

////////////////////////////////////////////////////////////////////////////////
// NB: (1) The second argument "pitch" is in elements, not bytes
//     (2) normalized coordinates are used (required for wrap address mode)
////////////////////////////////////////////////////////////////////////////////
//! Shifts matrix elements using pitch linear array
//! @param odata  output data in global memory
////////////////////////////////////////////////////////////////////////////////
__global__ void
shiftPitchLinear(float *odata, int pitch, int width, int height, int shiftX, int shiftY, cudaTextureObject_t texRefPL)
{
    // 跟踪最后一个块 (127, 127) 中的线程 (14, 13)。下面的 x、y 始终按列、行的顺序书写。
    // xid = 127 × 16 + 14 = 2046，yid = 127 × 16 + 13 = 2045，这是它负责写入的位置。
    int xid = blockIdx.x * blockDim.x + threadIdx.x;
    int yid = blockIdx.y * blockDim.y + threadIdx.y;

    /*
     * 先看等号右边。读取位置相对输出位置向右偏 5 列、向下偏 7 行。
     *   ① 除以宽、高得到归一化坐标 u = 2051 / 2048，v = 2052 / 2048。
     *      强制转换成 float 才能保留小数部分。这里若用整数除法，两个商都会变成 1。
     *   ② Wrap 保留小数部分，u 回绕到 3 / 2048，v 回绕到 4 / 2048。
     *   ③ Point 取 floor(u × width) 和 floor(v × height) 所在的纹素，即输入 (3, 4)。
     *      读到的 float 为 4 × 2048 + 3 = 8195。这里不做线性插值，无需像上一例那样
     *      加 0.5 去避开相邻纹素混合。
     *
     * 再看等号左边。输入的行跨度已经记录在 texRefPL 中，参数 pitch 只负责输出寻址。
     *   odata[2045 × pitch + 2046] = 8195。若输出行跨度为 8192 字节，传入的 pitch
     *   就是 8192 / 4 = 2048 个 float，此时写入的数组下标为 4190206。
     */
    odata[yid * pitch + xid] = tex2D<float>(texRefPL, (xid + shiftX) / (float)width, (yid + shiftY) / (float)height);
}

////////////////////////////////////////////////////////////////////////////////
//! Shifts matrix elements using regular array
//! @param odata  output data in global memory
////////////////////////////////////////////////////////////////////////////////
__global__ void
shiftArray(float *odata, int pitch, int width, int height, int shiftX, int shiftY, cudaTextureObject_t texRefArray)
{
    // 第二轮仍按输出列、行给线程分工。块 (127, 127) 中的线程 (14, 13) 仍写 (2046, 2045)。
    int xid = blockIdx.x * blockDim.x + threadIdx.x;
    int yid = blockIdx.y * blockDim.y + threadIdx.y;

    // 这次 texRefArray 指向 CUDA 数组，tex2D 仍从 (3, 4) 读出 8195。输出依旧是线性显存，
    // 所以左边照常用 pitch 跳到目标行，核函数无需知道 CUDA 数组内部怎样排列。
    odata[yid * pitch + xid] = tex2D<float>(texRefArray, (xid + shiftX) / (float)width, (yid + shiftY) / (float)height);
}

////////////////////////////////////////////////////////////////////////////////
// Declaration, forward
// 前向声明让 main 可以调用定义在后面的 runTest。
void runTest(int argc, char **argv);

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    printf("%s starting...\n\n", sSDKsample);

    // 从这里进入示例。runTest 接收命令行参数来选择设备，并把两次校验的结果记在 bTestResult 中。
    runTest(argc, argv);

    // 条件运算符按同一个布尔值选择提示文字和进程退出码。
    printf("%s completed, returned %s\n", sSDKsample, bTestResult ? "OK" : "ERROR!");
    exit(bTestResult ? EXIT_SUCCESS : EXIT_FAILURE);
}

////////////////////////////////////////////////////////////////////////////////
//! Run a simple test for CUDA
////////////////////////////////////////////////////////////////////////////////
void runTest(int argc, char **argv)
{
    // Set array size
    // 下标从 0 开始，x 表示列，y 表示行。整张图共 4194304 个 float，有效数据为 16 MiB。
    const int nx = 2048;
    const int ny = 2048;

    // Setup shifts applied to x and y data
    // 固定输出位置 (x, y)，向右找 5 列、向下找 7 行取输入值。整张图的内容就向左、向上移动。
    const int x_shift = 5;
    const int y_shift = 7;

    // 后面用整数除法计算块数，核函数也没有边界判断，所以这里要求宽、高都能被 16 整除。
    if ((nx % TILE_DIM != 0) || (ny % TILE_DIM != 0)) {
        printf("nx and ny must be multiples of TILE_DIM\n");
        exit(EXIT_FAILURE);
    }

    // Setup execution configuration parameters
    // grid 为 (128, 128, 1)，block 为 (16, 16, 1)。每个线程只负责一个输出元素。
    dim3 dimGrid(nx / TILE_DIM, ny / TILE_DIM), dimBlock(TILE_DIM, TILE_DIM);

    // This will pick the best possible CUDA capable device
    // 处理命令行指定的设备编号，未指定时由示例的辅助函数选设备。
    int devID = findCudaDevice(argc, (const char **)argv);

    // CUDA events for timing
    // 后面两轮测试复用同一对事件，第一轮的毫秒数先存入 timePL，再重新记录事件。
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Host allocation and initialization
    // CPU 端分别保存原始输入、从 GPU 拷回的输出和 CPU 计算的参考答案。每行紧密连续。
    float *h_idata = (float *)malloc(sizeof(float) * nx * ny);
    float *h_odata = (float *)malloc(sizeof(float) * nx * ny);
    float *gold    = (float *)malloc(sizeof(float) * nx * ny);

    // 用一维下标当纹素值，可以从采样结果反查原位置。例如输入 (3, 4) 的值是 4 × 2048 + 3。
    for (int i = 0; i < nx * ny; ++i) {
        h_idata[i] = (float)i;
    }

    // Device memory allocation
    // Pitch linear input data
    float *d_idataPL;
    size_t d_pitchBytes;

    /*
     * 路径一，申请可以用 float * 访问的二维线性显存。pitch 就是显示缓冲区中的行跨度。
     *   第 1 个参数接收显存首地址，第 2 个参数接收相邻两行起点之间的实际字节数。
     *   第 3 个参数指定每行有效字节数 2048 × 4 = 8192，第 4 个参数指定行数 2048。
     * CUDA 可能为对齐在行尾留出空隙，因此实际 pitch 要看返回值。
     *
     * 假设一行只有 5 个 float，实际跨度为 32 字节。下图每格占 4 字节，点号表示填充。
     *   第 0 行   A0 A1 A2 A3 A4  ·  ·  ·
     *   第 1 行   B0 B1 B2 B3 B4  ·  ·  ·
     * B2 在显存中的 float 下标为 1 × (32 / 4) + 2 = 10。若用有效宽度 5 算，得到的
     * 下标 7 会落在上一行的填充区。这个小例子只用于说明布局，实际行跨度由设备返回。
     */
    checkCudaErrors(cudaMallocPitch((void **)&d_idataPL, &d_pitchBytes, nx * sizeof(float), ny));

    // Array input data
    // 路径二，申请 CUDA 数组。d_idataArray 是数组句柄，不能像 float * 那样用下标解引用。
    cudaArray            *d_idataArray;
    // 通道描述符指定每个纹素存一个 32 位 float，后面绑定线性显存时也会用到它。
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float>();

    // 元素格式已知，这里的 nx 表示每行的元素数 2048。上面 cudaMallocPitch 的宽度按字节计。
    checkCudaErrors(cudaMallocArray(&d_idataArray, &channelDesc, nx, ny));

    // Pitch linear output data
    float *d_odata;
    /*
     * 两条路径轮流写同一块输出显存。这里再次传入 &d_pitchBytes，会覆盖输入的行跨度。
     * 后面 cudaMemcpy2D 仍把它当作输入跨度，依赖两次分配返回相同的 pitch。
     * 通用写法应分别保存 inPitchBytes、outPitchBytes，让每个指针始终配自己的跨度。
     */
    checkCudaErrors(cudaMallocPitch((void **)&d_odata, &d_pitchBytes, nx * sizeof(float), ny));

    // Copy host data to device
    // Pitch linear
    // CPU 的 malloc 数组每行紧密排列，行跨度恰好为 8192 字节。
    size_t h_pitchBytes = nx * sizeof(float);

    /*
     * cudaMemcpy2D 依次接收目标地址和跨度、源地址和跨度、每行拷贝字节数、行数、方向。
     * 每行只复制 8192 字节。换行时源地址按 h_pitchBytes 前进，目标地址按显存跨度前进。
     * 在上面 5 列的例子里，每行复制 20 字节，CPU 走 20 字节，GPU 走 32 字节。
     */
    checkCudaErrors(
        cudaMemcpy2D(d_idataPL, d_pitchBytes, h_idata, h_pitchBytes, nx * sizeof(float), ny, cudaMemcpyHostToDevice));

    // Array
    // 同一份 CPU 输入再上传给 CUDA 数组。两个 0 表示从数组左上角开始，拷贝量按总字节数计。
    checkCudaErrors(cudaMemcpyToArray(d_idataArray, 0, 0, h_idata, nx * ny * sizeof(float), cudaMemcpyHostToDevice));

    cudaTextureObject_t texRefPL;
    cudaTextureObject_t texRefArray;
    // texRes 描述数据存在哪里，texDescr 描述怎样采样。先将结构体清零，再填本例用到的字段。
    cudaResourceDesc    texRes;
    memset(&texRes, 0, sizeof(cudaResourceDesc));

    // 路径一，用 Pitch2D 将现有二维显存绑定为纹理。devPtr 指向刚才上传数据的 GPU 输入区。
    texRes.resType                  = cudaResourceTypePitch2D;
    texRes.res.pitch2D.devPtr       = d_idataPL;
    // desc 表示每个元素的格式。width、height 是有效列数和行数，均为 2048。
    texRes.res.pitch2D.desc         = channelDesc;
    texRes.res.pitch2D.width        = nx;
    texRes.res.pitch2D.height       = ny;
    /*
     * pitchInBytes 应描述 d_idataPL 的实际行跨度。示例在这里填了 CPU 行跨度 h_pitchBytes，
     * 只有 GPU 输入跨度也为 8192 字节时才匹配。若将第一次 cudaMallocPitch 返回的跨度
     * 单独保存为 inPitchBytes，就可以在这里和上传时的目标跨度处都使用 inPitchBytes。
     */
    texRes.res.pitch2D.pitchInBytes = h_pitchBytes;
    cudaTextureDesc texDescr;
    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    // Wrap 需要归一化坐标，所以核函数传入的列号和行号要分别除以宽和高。
    texDescr.normalizedCoords = true;
    // 点采样只取一个纹素。这里的分母 2048 是 2 的幂，整数格点除以它可精确表示。
    texDescr.filterMode       = cudaFilterModePoint;
    // 维度 0 对应 x，维度 1 对应 y。两轴独立回绕，越过右边从左边读，越过下边从上边读。
    texDescr.addressMode[0]   = cudaAddressModeWrap;
    texDescr.addressMode[1]   = cudaAddressModeWrap;
    // 保持原来的 float 数值。归一化作用于采样坐标，读出的纹素值仍然是 CPU 填入的编号。
    texDescr.readMode         = cudaReadModeElementType;

    // 创建纹理对象，句柄保存在 texRefPL 里。最后的 NULL 表示不附加其他资源视图。
    checkCudaErrors(cudaCreateTextureObject(&texRefPL, &texRes, &texDescr, NULL));
    // 第一个对象已经创建，可以复用两个描述符变量。只清空描述符，显存和纹理对象都还在。
    memset(&texRes, 0, sizeof(cudaResourceDesc));
    memset(&texDescr, 0, sizeof(cudaTextureDesc));
    // 路径二，CUDA 数组已经记录了格式和尺寸，直接指定数组句柄即可，无需再传行跨度。
    texRes.resType            = cudaResourceTypeArray;
    texRes.res.array.array    = d_idataArray;
    // 两条路径使用相同的采样规则，只改变输入纹理绑定的存储方式。
    texDescr.normalizedCoords = true;
    texDescr.filterMode       = cudaFilterModePoint;
    texDescr.addressMode[0]   = cudaAddressModeWrap;
    texDescr.addressMode[1]   = cudaAddressModeWrap;
    texDescr.readMode         = cudaReadModeElementType;
    checkCudaErrors(cudaCreateTextureObject(&texRefArray, &texRes, &texDescr, NULL));

    // Reference calculation
    // CPU 按输出行 j、输出列 i 计算参考答案。两轴分别取模，对照纹理单元的 Wrap 寻址。
    for (int j = 0; j < ny; ++j) {
        // 同一输出行只需算一次源行号。输出行 2045 对应输入行 (2045 + 7) % 2048 = 4。
        int jshift = (j + y_shift) % ny;

        for (int i = 0; i < nx; ++i) {
            // 输出列 2046 对应输入列 (2046 + 5) % 2048 = 3。先回绕列号，避免串到下一行。
            int ishift       = (i + x_shift) % nx;
            // CPU 两个数组都紧密排列，因此 gold[2045 × 2048 + 2046] = h_idata[4 × 2048 + 3]。
            gold[j * nx + i] = h_idata[jshift * nx + ishift];
        }
    }

    // Run ShiftPitchLinear kernel
    // 按输出跨度逐行清零，每行只清有效的 8192 字节。在 start 之前提交，清零不计入耗时。
    checkCudaErrors(cudaMemset2D(d_odata, d_pitchBytes, 0, nx * sizeof(float), ny));

    // 在默认流记录起点。这一对事件之间只有第一条路径的 100 次核函数启动。
    checkCudaErrors(cudaEventRecord(start, 0));

    for (int i = 0; i < NUM_REPS; ++i) {
        // 现在看 shiftPitchLinear。输出指针类型为 float *，所以先把输出字节跨度换成元素数。
        // 100 次都从同一个 texRefPL 读取，覆盖相同的 d_odata，平移量不会累积。
        shiftPitchLinear<<<dimGrid, dimBlock>>>(
            d_odata, (int)(d_pitchBytes / sizeof(float)), nx, ny, x_shift, y_shift, texRefPL);
    }

    // CPU 等待默认流到达 stop，再读取两个事件之间的总毫秒数。后面的拷回和校验在计时区外。
    checkCudaErrors(cudaEventRecord(stop, 0));
    checkCudaErrors(cudaEventSynchronize(stop));
    float timePL;
    checkCudaErrors(cudaEventElapsedTime(&timePL, start, stop));

    // Check results
    // 拷回时目标是 CPU，源是 GPU。两端的跨度跟着各自的指针换位置，跳过显存中的行尾填充。
    checkCudaErrors(
        cudaMemcpy2D(h_odata, h_pitchBytes, d_odata, d_pitchBytes, nx * sizeof(float), ny, cudaMemcpyDeviceToHost));

    // Common/helper_image.h 中的 compareData 先按 0.0f 绝对误差判断每个元素是否相等，
    // 再按 0.15f 判断整体验证。只要不相等的元素占比小于 15%，本例仍然会通过。
    bool res = compareData(gold, h_odata, nx * ny, 0.0f, 0.15f);

    bTestResult = true;

    if (res == false) {
        printf("*** shiftPitchLinear failed ***\n");
        bTestResult = false;
    }

    // Run ShiftArray kernel
    // 第一轮已校验完，清空并复用输出显存。第二轮换用绑定 CUDA 数组的 texRefArray。
    checkCudaErrors(cudaMemset2D(d_odata, d_pitchBytes, 0, nx * sizeof(float), ny));
    checkCudaErrors(cudaEventRecord(start, 0));

    for (int i = 0; i < NUM_REPS; ++i) {
        // 进入 shiftArray。网格、输出跨度、平移量和重复次数都与第一轮相同。
        shiftArray<<<dimGrid, dimBlock>>>(
            d_odata, (int)(d_pitchBytes / sizeof(float)), nx, ny, x_shift, y_shift, texRefArray);
    }

    checkCudaErrors(cudaEventRecord(stop, 0));
    checkCudaErrors(cudaEventSynchronize(stop));
    float timeArray;
    checkCudaErrors(cudaEventElapsedTime(&timeArray, start, stop));

    // Check results
    // 两种存储路径应该算出同一张图。复用 gold，第二次通过也不会覆盖第一次的失败标记。
    checkCudaErrors(
        cudaMemcpy2D(h_odata, h_pitchBytes, d_odata, d_pitchBytes, nx * sizeof(float), ny, cudaMemcpyDeviceToHost));
    res = compareData(gold, h_odata, nx * ny, 0.0f, 0.15f);

    if (res == false) {
        printf("*** shiftArray failed ***\n");
        bTestResult = false;
    }

    /*
     * 每次执行读一张图、写一张图，2 × 2048 × 2048 × 4 = 33554432 字节，即 32 MiB。
     * 总毫秒数除以 100 得到单次平均毫秒数。乘 1000 换算到每秒，再除以 10^9 得到 GB/s。
     * 这里统计有效读写量，缓存命中等因素会使实际显存总线流量与该数值不同。
     */
    float bandwidthPL    = 2.f * 1000.f * nx * ny * sizeof(float) / (1.e+9f) / (timePL / NUM_REPS);
    float bandwidthArray = 2.f * 1000.f * nx * ny * sizeof(float) / (1.e+9f) / (timeArray / NUM_REPS);

    printf("\nBandwidth (GB/s) for pitch linear: %.2e; for array: %.2e\n", bandwidthPL, bandwidthArray);

    // 每个线程只调用一次 tex2D，每次共 4194304 次采样。采样次数除以单次平均秒数，
    // 再除以一百万得到 Mpix/s。输出写入不计作第二次采样，所以这里没有乘 2。
    float fetchRatePL    = nx * ny / 1.e+6f / (timePL / (1000.0f * NUM_REPS));
    float fetchRateArray = nx * ny / 1.e+6f / (timeArray / (1000.0f * NUM_REPS));

    printf("\nTexture fetch rate (Mpix/s) for pitch linear: "
           "%.2e; for array: %.2e\n\n",
           fetchRatePL,
           fetchRateArray);

    // Cleanup
    // CPU 上用 malloc 申请的三块内存由 free 释放。
    free(h_idata);
    free(h_odata);
    free(gold);

    // 销毁纹理对象后，底层资源仍需分别释放。线性显存用 cudaFree，CUDA 数组用 cudaFreeArray。
    checkCudaErrors(cudaDestroyTextureObject(texRefPL));
    checkCudaErrors(cudaDestroyTextureObject(texRefArray));
    checkCudaErrors(cudaFree(d_idataPL));
    checkCudaErrors(cudaFreeArray(d_idataArray));
    checkCudaErrors(cudaFree(d_odata));

    // 释放两轮共用的计时事件，函数结束后返回 main。
    checkCudaErrors(cudaEventDestroy(start));
    checkCudaErrors(cudaEventDestroy(stop));
}

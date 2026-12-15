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
 * This sample demonstrates how to use texture fetches from layered 2D textures
 * in CUDA C
 *
 * This sample first generates a 3D input data array for the layered texture
 * and the expected output. Then it starts CUDA C kernels, one for each layer,
 * which fetch their layer's texture data (using normalized texture coordinates)
 * transform it to the expected output, and write it to a 3D output data array.
 */

/*
 * simpleTexture 用 tex2D(tex, u, v) 从一张图上采样。这里把 5 张同尺寸、同格式的图放进一个纹理对象，
 * tex2DLayered 按 layer 选图，再按 (u, v) 采样。可以类比 OpenGL 的 GL_TEXTURE_2D_ARRAY。
 * 例如 5 路摄像头各提供一张同尺寸的灰度图，layer 选相机，(u, v) 选这台相机画面中的位置。
 * 本例由 CPU 生成 5 层测试数据，所有层号、行号、列号都从 0 开始。
 */

// includes, system
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// includes, kernels
#include <cuda_runtime.h>

// includes, project
#include <helper_cuda.h>
#include <helper_functions.h> // helper for shared that are common to CUDA Samples

static const char *sSDKname = "simpleLayeredTexture";

////////////////////////////////////////////////////////////////////////////////
//! Transform a layer of a layered 2D texture using texture lookups
//! @param g_odata  output data in global memory
////////////////////////////////////////////////////////////////////////////////
/*
 * 一次启动处理一层。main 在正式计时期间启动 5 次核函数，每次都传入同一个 tex 和输出指针 d_data。
 * 对一次启动中的全部线程，layer 是相同的整数。每个线程再用自己的 (x, y) 确定层内位置。
 * 下面跟踪 layer = 2 时，块 (37, 32) 内的线程 (4, 0)。数值按 main 中的输入和启动参数推算。
 */
__global__ void transformKernel(float *g_odata, int width, int height, int layer, cudaTextureObject_t tex)
{
    // calculate this thread's data point
    // 每块 8 × 8 个线程。x = 37 × 8 + 4 = 300，y = 32 × 8 + 0 = 256，即第 300 列、第 256 行。
    // 先跳过 256 个完整行，再向右走 300 格。层内下标 i = 256 × 512 + 300 = 131372。
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    // 0.5f offset and division are necessary to access the original data points
    // in the texture (such that bilinear interpolation will not be activated).
    // For details, see also CUDA Programming Guide, Appendix D
    /*
     * 为什么这次把 0.5f 写在除法里面？第 300 列覆盖 [300, 301)，中心在 300.5。
     *   先加再除    (x + 0.5f) / width    在像素坐标中前进半个像素，再换成归一化坐标。
     *   先除再加    tu / width + 0.5f     上一例 simpleTexture 把相对图心的偏移平移半张图。
     *
     * 本线程的 u = 300.5 / 512 = 0.5869140625，v = 256.5 / 512 = 0.5009765625。
     * 按双线性过滤的规则换回纹素下标，u × 512 - 0.5 = 300，v × 512 - 0.5 = 256。
     * 两个小数部分都为 0。线性过滤仍然开启，这一格权重为 1，其余邻点权重为 0。
     */
    float u = (x + 0.5f) / (float)width;
    float v = (y + 0.5f) / (float)height;

    // read from texture, do expected transformation and write to global memory
    /*
     * 同一行里的 layer 出现了三次，作用各不相同。
     *   选输入层    tex2DLayered<float> 用整数 2 选中第 3 张图，在 (u, v) 读取一个 float。
     *               CPU 把每层的第 i 个元素都设为 i，因此这里读到 131372.0f。
     *   算输出值    先对采样值取负，再加层号，得到 -131372 + 2 = -131370。
     *   找输出层    g_odata 是一维 float 数组，先跨过 2 层，再加上层内下标。
     *               2 × 512 × 512 + 256 × 512 + 300 = 524288 + 131372 = 655660。
     * 本线程最终写 g_odata[655660]。数组下标按 float 计，C++ 指针运算会自动处理每个元素的字节数。
     */
    g_odata[layer * width * height + y * width + x] = -tex2DLayered<float>(tex, u, v, layer) + layer;
}

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    printf("[%s] - Starting...\n", sSDKname);

    // use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    // findCudaDevice 处理命令行里的设备选择，返回当前 GPU 的编号，供下面查询设备属性。
    int devID = findCudaDevice(argc, (const char **)argv);

    bool bResult = true;

    // get number of SMs on this GPU
    cudaDeviceProp deviceProps;

    // &deviceProps 让 CUDA 把属性写回主机变量。下面分别打印设备名、SM 数量和计算能力的主次版本号。
    checkCudaErrors(cudaGetDeviceProperties(&deviceProps, devID));
    printf("CUDA device [%s] has %d Multi-Processors ", deviceProps.name, deviceProps.multiProcessorCount);
    printf("SM %d.%d\n", deviceProps.major, deviceProps.minor);

    // generate input data for layered texture
    /*
     * 每层 512 × 512 = 262144 个 float，占 1048576 字节，即 1 MiB。
     * 五层共 1310720 个元素。size 以字节计，值为 5242880，即 5 MiB。
     * malloc 在主机上为 h_data 分配一块连续空间，5 层依次存放，层与层之间没有空隙。
     */
    unsigned int width = 512, height = 512, num_layers = 5;
    unsigned int size   = width * height * num_layers * sizeof(float);
    float       *h_data = (float *)malloc(size);

    /*
     * 外层循环选择一张图，内层循环每次都从 i = 0 开始。左边的下标包含层偏移，右边的值只取 i。
     *   层号 layer      h_data 中的起始下标      本层依次填入的值
     *       0                     0              0、1、2、…、262143
     *       1                262144              0、1、2、…、262143
     *       2                524288              0、1、2、…、262143
     *       3                786432              0、1、2、…、262143
     *       4               1048576              0、1、2、…、262143
     */
    for (unsigned int layer = 0; layer < num_layers; layer++)
        for (int i = 0; i < (int)(width * height); i++) {
            h_data[layer * width * height + i] = (float)i;
        }

    // this is the expected transformation of the input data (the expected output)
    /*
     * CPU 用普通数组直接算出参考答案，供最后与 GPU 的纹理采样结果逐项比较。
     * 每层 i = 100 的输入都是 100。取负再加层号，五层输出依次为 -100、-99、-98、-97、-96。
     * 取负再加层号是样例选定的测试公式，实际使用时可以换成图像处理算法。
     */
    float *h_data_ref = (float *)malloc(size);

    for (unsigned int layer = 0; layer < num_layers; layer++)
        for (int i = 0; i < (int)(width * height); i++) {
            h_data_ref[layer * width * height + i] = -h_data[layer * width * height + i] + layer;
        }

    // allocate device memory for result
    // cudaMalloc 分配 5 MiB 线性显存存放输出，将首地址写回 d_data。它对应核函数的 g_odata。
    float *d_data = NULL;
    checkCudaErrors(cudaMalloc((void **)&d_data, size));

    // allocate array and copy image data
    /*
     * 输入使用 CUDA 数组，纹理对象从这里取样。先描述一个纹素怎样存储。
     * 前四个参数是各通道占用的位数，32、0、0、0 表示只用一个 32 位通道。
     * 最后一个参数指定浮点格式，所以每个纹素存一个 float，与图形 API 中的 R32F 类似。
     */
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
    cudaArray            *cu_3darray;
    /*
     * 为什么二维纹理要用 cudaMalloc3DArray？这里需要同时描述宽度、高度和层数。
     * make_cudaExtent(512, 512, 5) 配合 cudaArrayLayered，分配 5 张 512 × 512 的二维图。
     *   分层二维纹理    tex2DLayered 用整数 layer 选图，线性过滤只在选中的层内进行。
     *   普通三维纹理    同样的尺寸去掉分层标志，第三维就表示体数据的深度。
     *                   tex3D 用浮点坐标 w 定位深度，线性过滤时可以混合相邻切片的值。
     * 函数通过 &cu_3darray 写回数组句柄。下一步用 cudaMemcpy3D 把输入数据填进去。
     */
    checkCudaErrors(
        cudaMalloc3DArray(&cu_3darray, &channelDesc, make_cudaExtent(width, height, num_layers), cudaArrayLayered));

    // {0} 将拷贝参数清零。源和目标都从第 0 层、第 0 行、第 0 列开始，覆盖整组图片。
    cudaMemcpy3DParms myparms = {0};
    myparms.srcPos            = make_cudaPos(0, 0, 0);
    myparms.dstPos            = make_cudaPos(0, 0, 0);
    /*
     * make_cudaPitchedPtr 只描述已有的主机内存布局。参数依次为首地址、行跨度、逻辑宽度和高度。
     * pitch 与 framebuffer 的行跨度含义相同，表示从一行起点到下一行起点要跳过多少字节。
     *   跨一行    pitch = 512 × sizeof(float) = 2048 字节。本例每行紧密排列，行尾没有填充。
     *   跨一层    pitch × height = 2048 × 512 = 1048576 字节。
     * 若源图每行末尾还有对齐填充，pitch 要包含填充字节，有效图像宽度仍可为 512 个纹素。
     */
    myparms.srcPtr            = make_cudaPitchedPtr(h_data, width * sizeof(float), width, height);
    myparms.dstArray          = cu_3darray;
    /*
     * 这次拷贝的目标是 CUDA 数组，因此 extent.width 按数组元素计，填 512，每行实际拷贝 2048 字节。
     * 如果两端都是线性指针，cudaMemcpy3D 的 extent.width 就按字节计。同一行的宽度要填 2048。
     */
    myparms.extent            = make_cudaExtent(width, height, num_layers);
    myparms.kind              = cudaMemcpyHostToDevice;
    // 到这里才发起拷贝。一次调用从 h_data 传入全部 5 层，后面的核函数复用这份输入。
    checkCudaErrors(cudaMemcpy3D(&myparms));

    // texRes 指明从哪里读。先清零未用字段，再用 resType 选择数组类型，填入上面分配的数组句柄。
    cudaTextureObject_t tex;
    cudaResourceDesc    texRes;
    memset(&texRes, 0, sizeof(cudaResourceDesc));

    texRes.resType         = cudaResourceTypeArray;
    texRes.res.array.array = cu_3darray;

    // texDescr 指明怎样读。同一个数组可以搭配不同的采样设置，这里 5 层共用一套设置。
    cudaTextureDesc texDescr;
    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    // 归一化只作用于 u、v。横纵坐标分别除以宽、高，层号仍直接传 0、1、2、3 或 4。
    texDescr.normalizedCoords = true;
    // 线性过滤在一层内做双线性插值。上面核函数用半像素偏移让采样点恰好落在纹素中心。
    texDescr.filterMode       = cudaFilterModeLinear;
    // U、V 越界时按周期回绕，例如 U = 1.25 对应 0.25。本例采样点都在图内。
    texDescr.addressMode[0]   = cudaAddressModeWrap;
    texDescr.addressMode[1]   = cudaAddressModeWrap;
    // 读取值保持原来的 float 类型和量级。坐标归一化与纹素数值是两件事，仍能读到 131372.0f。
    texDescr.readMode         = cudaReadModeElementType;

    // 将数据来源和采样规则组合成一个纹理对象，句柄写回 tex。NULL 表示不另设资源视图。
    checkCudaErrors(cudaCreateTextureObject(&tex, &texRes, &texDescr, NULL));

    /*
     * 每块 8 × 8 = 64 个线程，每个网格 64 × 64 = 4096 个块，共 262144 个线程，刚好覆盖一层。
     * 宽高都能被 8 整除，所以核函数里可以直接读写。换成任意尺寸时，要向上取整计算块数，
     * 并在核函数里让 x >= width 或 y >= height 的线程提前返回，避免写到行尾或整张图以外。
     */
    dim3 dimBlock(8, 8, 1);
    dim3 dimGrid(width / dimBlock.x, height / dimBlock.y, 1);

    printf("Covering 2D data array of %d x %d: Grid size is %d x %d, each block has "
           "8 x 8 threads\n",
           width,
           height,
           dimGrid.x,
           dimGrid.y);

    // 先用第 0 层预热。这里的 0 在圆括号里，是传给 transformKernel 的层号。
    transformKernel<<<dimGrid, dimBlock>>>(d_data, width, height, 0,
                                           tex); // warmup (for better timing)

    // check if kernel execution generated an error
    // getLastCudaError 检查最近的 CUDA 错误。下面的同步让 CPU 等到预热结束，再开始计时。
    getLastCudaError("warmup Kernel execution failed");

    checkCudaErrors(cudaDeviceSynchronize());

    // SDK 的主机计时器记录从启动计时到 CPU 等待完成的总耗时。之前上传 5 层数据的时间也已排除。
    StopWatchInterface *timer = NULL;
    sdkCreateTimer(&timer);
    sdkStartTimer(&timer);

    // execute the kernel
    /*
     * CPU 循环提交 5 次核函数，layer 从 0 到 4。同一默认流按提交顺序执行，第 0 层会覆盖预热结果。
     * 这次 <<<...>>> 里的第三个参数 0 表示每块额外申请 0 字节动态共享内存，层号仍在圆括号里。
     * 也可以把 grid.z 设为 5，只启动一次，在核函数内用 blockIdx.z 取得层号，替换这里传入的 layer。
     */
    for (unsigned int layer = 0; layer < num_layers; layer++)
        transformKernel<<<dimGrid, dimBlock, 0>>>(d_data, width, height, layer, tex);

    // check if kernel execution generated an error
    getLastCudaError("Kernel execution failed");

    // 启动核函数可以先返回给主机。这里等 5 层都处理完才停表，避免只计到 CPU 提交任务的时间。
    checkCudaErrors(cudaDeviceSynchronize());
    sdkStopTimer(&timer);
    printf("Processing time: %.3f msec\n", sdkGetTimerValue(&timer));
    // 每个线程采样一次。计时器的毫秒数除以 1000 得到秒数，1310720 / 秒数 / 1e6 得到百万次/秒。
    printf("%.2f Mtexlookups/sec\n", (width * height * num_layers / (sdkGetTimerValue(&timer) / 1000.0f) / 1e6));
    sdkDeleteTimer(&timer);

    // allocate mem for the result on host side
    float *h_odata = (float *)malloc(size);
    // copy result from device to host
    // d_data 和 h_odata 都按层连续存放，直接用 cudaMemcpy 拷回 5 MiB，拷贝不计入上面的时间。
    checkCudaErrors(cudaMemcpy(h_odata, d_data, size, cudaMemcpyDeviceToHost));

    // write regression file if necessary
    if (checkCmdLineFlag(argc, (const char **)argv, "regression")) {
        // write file for regression test
        // 指定 --regression 时只写 width × height 个元素，即第 0 层。这个分支跳过下面的五层比较。
        sdkWriteFile<float>("./data/regression.dat", h_odata, width * height, 0.0f, false);
    }
    else {
        printf("Comparing kernel output to expected data\n");

#define MIN_EPSILON_ERROR 5e-3f
        /*
         * 默认路径比较全部 1310720 个元素。5e-3f 是允许的绝对误差 0.005，最后的 0.0f 表示
         * 每个元素都必须满足容差。比如 h_odata[655660] 要与 h_data_ref[655660] 中的 -131370 比较。
         *
         * 这组测试有个局限。5 层的输入完全相同，假如只把 tex2DLayered 的层号固定为 0，
         * 输出下标和加法仍用原来的 layer，结果依旧相同。要验证确实读对了层，可给每层填不同的数据，
         * 例如将输入改成 layer × 1000000 + i，CPU 参考公式继续读取 h_data 就能区分各层。
         */
        bResult = compareData(h_odata, h_data_ref, width * height * num_layers, MIN_EPSILON_ERROR, 0.0f);
    }

    // cleanup memory
    // 三个 malloc 分别申请了 CPU 输入、参考值和 GPU 结果的主机副本，使用完毕后逐一 free。
    free(h_data);
    free(h_data_ref);
    free(h_odata);

    // 销毁 tex 只释放纹理对象。用 cudaFree 释放线性输出显存，再用 cudaFreeArray 释放输入数组。
    checkCudaErrors(cudaDestroyTextureObject(tex));
    checkCudaErrors(cudaFree(d_data));
    checkCudaErrors(cudaFreeArray(cu_3darray));

    exit(bResult ? EXIT_SUCCESS : EXIT_FAILURE);
}

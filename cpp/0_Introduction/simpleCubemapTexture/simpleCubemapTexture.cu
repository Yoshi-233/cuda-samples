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
 * 上面的英文概述沿用了二维分层纹理的写法。读本例时留意两处区别。
 *   simpleLayeredTexture   主机按层启动核函数，tex2DLayered 显式接收层号和二维坐标。
 *   simpleCubemapTexture   正式计时只启动一次，每个线程遍历六个面。texCubemap 接收
 *                          一个三维方向，由采样器选面，再确定面内的二维采样位置。
 *
 * 可以联系 OpenGL 天空盒的 texture(skybox, direction)。给定观察方向就能查到颜色。
 * 这里用编号代替颜色，先指定想读的面和纹素，再反推方向，方便逐项核对读到了哪里。
 *
 * 用浏览器打开 ../../../notes/diagrams/simpleCubemapTexture.html 可对照下方的核函数。
 * 在展开图上选一个面，拖动采样点，观察 (u, v)、方向分量和数组下标怎样一起变化。
 */

// includes, system
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// includes CUDA
#include <cuda_runtime.h>

// helper functions and utilities to work with CUDA
#include <helper_cuda.h>
#include <helper_functions.h>

static const char *sSDKname = "simpleCubemapTexture";

// includes, kernels

////////////////////////////////////////////////////////////////////////////////
//! Transform a cubemap face of a linear buffe using cubemap texture lookups
//! @param g_odata  output data in global memory
////////////////////////////////////////////////////////////////////////////////
/*
 * 把立方体想成以 O = (0, 0, 0) 为中心、边长为 2 的盒子。方向从 O 出发，
 * 射线先碰到哪个面，就在那个面上查纹理。选边长 2 是为了让六个面恰好落在
 * x = ±1、y = ±1、z = ±1 上。给方向乘同一个正数，射线仍会穿过同一个点。
 *
 * 一个线程负责六张图上相同的列和行。下面跟踪块 (4, 4) 内的线程 (4, 0)，
 * 下标都从 0 开始。g_odata 指向线性输出数组，tex 供六次采样共用。
 */
__global__ void transformKernel(float *g_odata, int width, cudaTextureObject_t tex)
{
    // calculate this thread's data point
    // 每块 8 × 8 个线程。x = 4 × 8 + 4 = 36，y = 4 × 8 + 0 = 32，面内下标为 2084。
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    // 0.5f offset and division are necessary to access the original data points
    // in the texture (such that bilinear interpolation will not be activated).
    // For details, see also CUDA Programming Guide, Appendix D

    /*
     * 先只看一张正方形图片，宽高都为 64。按第 0 行画在最上方的习惯，列号 x 向右
     * 增大，行号 y 向下增大。下面两步都保持原来的增大方向，纵轴没有在这里翻转。
     *
     *   ① 取纹素中心，再除以边长。用大写 U、V 表示这两个中间值。
     *      U = (36 + 0.5) / 64 = 0.5703125，V = (32 + 0.5) / 64 = 0.5078125。
     *   ② 乘 2 再减 1，把图的左边界、中心、右边界从 0、0.5、1 映射到 -1、0、1。
     *      u = 2U - 1 = 9/64，v = 2V - 1 = 1/64。这个点在图心稍偏右、偏下的位置。
     *
     * 小写 (u, v) 表示相对当前面中心的偏移，稍后拿它构造方向。渲染里的 NDC
     * 来自裁剪坐标除以 w，描述投影后的位置。这里只是取值范围相似，未做投影。
     * 64 是偶数，中间两列的 u 分别为 -1/64 和 +1/64，图心恰好落在两列之间。
     */
    float u = ((x + 0.5f) / (float)width) * 2.f - 1.f;
    float v = ((y + 0.5f) / (float)width) * 2.f - 1.f;

    float cx, cy, cz;

    /*
     * CUDA 规定了立方体数组中各面的编号和面内朝向。把盒子剪开画成十字形只是
     * 一种画法，展开图上从左到右的顺序不决定数组面号。下面按数组面号依次遍历。
     *
     *   方向 D = 面中心方向 + u × 该面向右的单位向量 + v × 该面向下的单位向量
     *
     * 每轮只固定一个分量为 +1 或 -1，另外两个分量由 u、v 决定。纹素中心的
     * u、v 都在 [-63/64, 63/64] 内，所以固定的分量绝对值最大，选面没有歧义。
     */
    for (unsigned int face = 0; face < 6; face++) {
        // Layer 0 is positive X face
        if (face == 0) {
            /*
             * 面 0 朝 +X。面内 (0, 0) 对应三维点 (1, 0, 0)，与立方体中心 O 相距 1。
             * 只说朝 +X 看，还能绕视线转动。贴图约定补上了这个面怎样摆放的信息。
             * 按第 0 行在上的画法，上边接 +Y，右边接 -Z，下边接 -Y，左边接 +Z。
             *
             *   从面中心向右走，u 增大，Z 减小，所以 cz = -u。
             *   从面中心向下走，v 增大，Y 减小，所以 cy = -v。
             *   靠近上边时 v 接近 -1，cy 就接近 +1。这解释了为什么上方是 +Y。
             */
            cx = 1;
            cy = -v;
            cz = -u;
        }
        // Layer 1 is negative X face
        else if (face == 1) {
            // 面 1 朝 -X。向右沿 +Z，向下沿 -Y。与面 0 相比，左右对应的 Z 方向反过来。
            cx = -1;
            cy = -v;
            cz = u;
        }
        // Layer 2 is positive Y face
        else if (face == 2) {
            // 面 2 朝 +Y。向右沿 +X，向下沿 +Z。Y 已固定，图中的上下由 Z 表示。
            cx = u;
            cy = 1;
            cz = v;
        }
        // Layer 3 is negative Y face
        else if (face == 3) {
            // 面 3 朝 -Y。向右仍沿 +X，向下改为沿 -Z，所以这里用 -v。
            cx = u;
            cy = -1;
            cz = -v;
        }
        // Layer 4 is positive Z face
        else if (face == 4) {
            // 面 4 朝 +Z。向右沿 +X，向下沿 -Y。用这个面作展开图中心时，右边接面 0。
            cx = u;
            cy = -v;
            cz = 1;
        }
        // Layer 4 is negative Z face
        else if (face == 5) {
            // 上一条英文注释的面号有笔误。面 5 朝 -Z，向右沿 -X，向下沿 -Y。
            cx = -u;
            cy = -v;
            cz = -1;
        }

        // read from texture, do expected transformation and write to global memory
        /*
         * 看等号右边。texCubemap 只收到 tex 和方向 (cx, cy, cz)，没有收到 face。
         * 采样器找出绝对值最大的分量，按它的轴和正负号选面。设该分量的绝对值为 m。
         * 以面 0 为例，本线程给出 (1, -1/64, -9/64)，所以选 +X，m = 1。
         *   U = (-cz / m + 1) / 2 = 36.5 / 64，V = (-cy / m + 1) / 2 = 32.5 / 64。
         *   换回纹素下标 (U × 64 - 0.5, V × 64 - 0.5) = (36, 32)，正好命中中心。
         *   线性过滤仍开启，目标纹素权重为 1。从 CUDA 数组读到 2084，取负得 -2084。
         *
         * 再看等号左边。face 用来跨过前面的整张图，每张占 4096 个 float。
         *   面 0 写 g_odata[2084] = -2084，面 1 写 g_odata[6180] = -6180，
         *   直到面 5 写 g_odata[5 × 4096 + 2084] = -22564。六次写入互不覆盖。
         */
        g_odata[face * width * width + y * width + x] = -texCubemap<float>(tex, cx, cy, cz);
    }
}

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    // use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    int devID = findCudaDevice(argc, (const char **)argv);

    bool bResult = true;

    // get number of SMs on this GPU
    cudaDeviceProp deviceProps;

    checkCudaErrors(cudaGetDeviceProperties(&deviceProps, devID));
    printf("CUDA device [%s] has %d Multi-Processors ", deviceProps.name, deviceProps.multiProcessorCount);
    printf("SM %d.%d\n", deviceProps.major, deviceProps.minor);

    // 立方体纹理要求计算能力至少为 2.0。major 是主版本号，低于 2 时跳过这个测试。
    if (deviceProps.major < 2) {
        printf("%s requires SM 2.0 or higher for support of Texture Arrays.  Test "
               "will exit... \n",
               sSDKname);

        exit(EXIT_WAIVED);
    }

    // generate input data for layered texture
    /*
     * num_layers = 1 表示一个完整的立方体贴图，num_faces = 6 表示它有六张正方形图片。
     * 一张图有 64 × 64 = 4096 个 float，六张共 24576 个 float，size 按字节计为 98304。
     * 若要存多个立方体，还需改分配标志、深度、采样接口和输出寻址，单改层数不够。
     */
    unsigned int width = 64, num_faces = 6, num_layers = 1;
    unsigned int cubemap_size = width * width * num_faces;
    unsigned int size         = cubemap_size * num_layers * sizeof(float);
    float       *h_data       = (float *)malloc(size);

    // 从 0 一直填到 24575，换面时继续编号。面 0 的第一个值是 0，面 1 则是 4096。
    // 如果方向分量的符号写反导致选错面，即使面内坐标正确，最终比较也能发现差异。
    for (int i = 0; i < (int)(cubemap_size * num_layers); i++) {
        h_data[i] = (float)i;
    }

    // this is the expected transformation of the input data (the expected output)
    float *h_data_ref = (float *)malloc(size);

    // CPU 计算参考答案。这里 layer 只有 0，i 扫过全部六个面，所以每个期望值都是 -h_data[i]。
    // 例如面 1 的 (36, 32) 对应 i = 4096 + 2084 = 6180，参考值为 -6180，无须再加面号。
    for (unsigned int layer = 0; layer < num_layers; layer++) {
        for (int i = 0; i < (int)(cubemap_size); i++) {
            h_data_ref[layer * cubemap_size + i] = -h_data[layer * cubemap_size + i] + layer;
        }
    }

    // allocate device memory for result
    // GPU 向这块线性显存写结果。下方的 cu_3darray 另存输入数据，供纹理对象读取。
    float *d_data = NULL;
    checkCudaErrors(cudaMalloc((void **)&d_data, size));

    // allocate array and copy image data
    // 四个通道的位数依次为 32、0、0、0，每个纹素只存一个 32 位浮点数。
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
    cudaArray            *cu_3darray;
    //    checkCudaErrors(cudaMalloc3DArray( &cu_3darray, &channelDesc,
    //    make_cudaExtent(width, height, num_layers), cudaArrayLayered ));
    /*
     * cudaArrayCubemap 让 CUDA 把 (64, 64, 6) 解释成六个正方形面。第三个尺寸表示面数。
     * 把 h_data 连续拷入时，各面在源数组中的位置如下，起点按 float 计。
     *
     *   面号         0       1       2       3       4       5
     *   面中心      +X      -X      +Y      -Y      +Z      -Z
     *   起点         0    4096    8192   12288   16384   20480
     */
    checkCudaErrors(
        cudaMalloc3DArray(&cu_3darray, &channelDesc, make_cudaExtent(width, width, num_faces), cudaArrayCubemap));
    // 结构体先清零，源和目标都从 (0, 0, 0) 开始。一次 cudaMemcpy3D 上传全部六个面。
    cudaMemcpy3DParms myparms = {0};
    myparms.srcPos            = make_cudaPos(0, 0, 0);
    myparms.dstPos            = make_cudaPos(0, 0, 0);
    // 源行跨度 pitch 按字节计，每行 64 × 4 = 256 字节，跨一个面要走 256 × 64 字节。
    myparms.srcPtr            = make_cudaPitchedPtr(h_data, width * sizeof(float), width, width);
    myparms.dstArray          = cu_3darray;
    // 目标为 CUDA 数组，extent 的宽度按数组元素计。每行拷 64 个 float，每面 64 行。
    myparms.extent            = make_cudaExtent(width, width, num_faces);
    myparms.kind              = cudaMemcpyHostToDevice;
    checkCudaErrors(cudaMemcpy3D(&myparms));

    cudaTextureObject_t tex;
    cudaResourceDesc    texRes;
    memset(&texRes, 0, sizeof(cudaResourceDesc));

    // texRes 指定数据来源。数组在分配时已带有 cudaArrayCubemap 标志。
    texRes.resType         = cudaResourceTypeArray;
    texRes.res.array.array = cu_3darray;

    cudaTextureDesc texDescr;
    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    /*
     * texDescr 描述采样方式。normalizedCoords 对应选面后归一化的面内坐标 U、V。
     * 传给 texCubemap 的三个方向分量允许为负，向量也无须是单位长度。
     * 例如 (1, 0, 0) 与 (2, 0, 0) 都指向 +X 面中心，投到面上都是 (0.5, 0.5)。
     */
    texDescr.normalizedCoords = true;
    // 开启线性过滤。核函数里加 0.5f 是为了采到纹素中心，避免混入相邻纹素的值。
    texDescr.filterMode       = cudaFilterModeLinear;
    // 这里配置了回绕寻址。本例的采样点都在面内，选面由方向决定。
    texDescr.addressMode[0]   = cudaAddressModeWrap;
    texDescr.addressMode[1]   = cudaAddressModeWrap;
    texDescr.addressMode[2]   = cudaAddressModeWrap;
    // 保持元素原有类型，texCubemap<float> 可以直接读回 CPU 填入的浮点编号。
    texDescr.readMode         = cudaReadModeElementType;

    // 将资源和采样方式组合为句柄 tex。最后一个参数为 NULL，使用数组原有的资源视图。
    checkCudaErrors(cudaCreateTextureObject(&tex, &texRes, &texDescr, NULL));

    // 8 × 8 个块，每块 8 × 8 个线程，恰好覆盖 64 × 64 个位置。每个线程循环采样六次。
    dim3 dimBlock(8, 8, 1);
    dim3 dimGrid(width / dimBlock.x, width / dimBlock.y, 1);

    // 打印格式中的 ~3 容易让人误读成 64 的立方。实际元素数由 width × width × 6 决定。
    printf("Covering Cubemap data array of %d~3 x %d: Grid size is %d x %d, each "
           "block has 8 x 8 threads\n",
           width,
           num_layers,
           dimGrid.x,
           dimGrid.y);

    // 第一次启动用于预热。先检查启动错误，再等 GPU 完成，避免把预热时间算进去。
    transformKernel<<<dimGrid, dimBlock>>>(d_data, width,
                                           tex); // warmup (for better timing)

    // check if kernel execution generated an error
    getLastCudaError("warmup Kernel execution failed");

    checkCudaErrors(cudaDeviceSynchronize());

    StopWatchInterface *timer = NULL;
    sdkCreateTimer(&timer);
    sdkStartTimer(&timer);

    // execute the kernel
    // 正式启动一次，覆盖全部六个面。第三个参数 0 表示额外申请的动态共享内存为 0 字节。
    transformKernel<<<dimGrid, dimBlock, 0>>>(d_data, width, tex);

    // check if kernel execution generated an error
    getLastCudaError("Kernel execution failed");

    // SDK 计时器在 CPU 上计时。同步后再停表，测得的时间包括提交、GPU 执行和等待的开销。
    checkCudaErrors(cudaDeviceSynchronize());
    sdkStopTimer(&timer);
    printf("Processing time: %.3f msec\n", sdkGetTimerValue(&timer));
    // 4096 × 6 次采样除以耗时（秒），再除以一百万，得到每秒多少百万次纹理查询。
    printf("%.2f Mtexlookups/sec\n", (cubemap_size / (sdkGetTimerValue(&timer) / 1000.0f) / 1e6));
    sdkDeleteTimer(&timer);

    // allocate mem for the result on host side
    float *h_odata = (float *)malloc(size);
    // copy result from device to host
    checkCudaErrors(cudaMemcpy(h_odata, d_data, size, cudaMemcpyDeviceToHost));

    // write regression file if necessary
    // --regression 分支只写出开头 width × width 个元素，即 +X 面，并跳过下方的完整比较。
    if (checkCmdLineFlag(argc, (const char **)argv, "regression")) {
        // write file for regression test
        sdkWriteFile<float>("./data/regression.dat", h_odata, width * width, 0.0f, false);
    }
    else {
        printf("Comparing kernel output to expected data\n");

#define MIN_EPSILON_ERROR 5e-3f
        // 默认逐项核对六个面。绝对误差允许到 0.005，最后的 0.0f 表示不允许任何一项超差。
        bResult = compareData(h_odata, h_data_ref, cubemap_size, MIN_EPSILON_ERROR, 0.0f);
    }

    // cleanup memory
    free(h_data);
    free(h_data_ref);
    free(h_odata);

    // 销毁纹理对象不会释放底层数组。再分别释放 cudaMalloc 的输出和 cudaMalloc3DArray 的输入。
    checkCudaErrors(cudaDestroyTextureObject(tex));
    checkCudaErrors(cudaFree(d_data));
    checkCudaErrors(cudaFreeArray(cu_3darray));

    exit(bResult ? EXIT_SUCCESS : EXIT_FAILURE);
}

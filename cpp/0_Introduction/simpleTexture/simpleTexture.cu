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
 * This sample demonstrates how use texture fetches in CUDA
 *
 * This sample takes an input PGM image (image_filename) and generates
 * an output PGM image (image_filename_out).  This CUDA kernel performs
 * a simple 2D transform (rotation) on the texture coordinates (u,v).
 */

/*
 * 建议从 main → runTest 开始读。先看图片放在哪里、怎样取样，遇到核函数启动再回来看 transformKernel。
 *
 *   输入    teapot512.pgm → CPU 的 hData → GPU 的 cuArray
 *   采样    tex 把 cuArray 和采样规则关联起来。每个线程负责输出图的一格，反查原图的连续坐标。
 *   输出    tex2D 返回一个灰度值 → GPU 的 dData → CPU 的 hOutputData → teapot512_out.pgm
 *   对照    默认流程把保存后的图片重新读入，与 ref_rotated.pgm 比较。
 *
 * 本例的 PGM 从上往下逐行存放。下标从 0 开始，x 表示列，向右增大，y 表示行，向下增大。
 * 跟踪 (300, 256) 可以看清旋转过程，跟踪 (256, 256) 可以算清纹理硬件怎样混合四个像素。
 */

// Includes, system
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

#define MAX_EPSILON_ERROR 5e-3f

// Define the files that are to be save and the reference images for validation
// 输入和参考图都在示例的 data 目录。参考图只在 CPU 上用于比较，核函数读取的是原图。
const char *imageFilename = "teapot512.pgm";
const char *refFilename   = "ref_rotated.pgm";

const char *sampleName = "simpleTexture";

////////////////////////////////////////////////////////////////////////////////
// Constants
// cosf 和 sinf 接受弧度。0.5 弧度约为 0.5 × 180 / π = 28.65 度。
const float angle = 0.5f; // angle to rotate image by (in radians)

// Auto-Verification Code
bool testResult = true;

////////////////////////////////////////////////////////////////////////////////
//! Transform an image using texture lookups
//! @param outputData  output data in global memory
////////////////////////////////////////////////////////////////////////////////
__global__ void transformKernel(float *outputData, int width, int height, float theta, cudaTextureObject_t tex)
{
    // calculate normalized texture coordinates
    /*
     * 逆向映射。先确定自己要写的输出像素 (x, y)，再算这格的灰度应该去原图哪里取。
     * 这样每个输出像素都由一个线程负责，即使原图的采样位置落在几个像素之间，也能插值得到结果。
     * block (37, 32) 中的线程 (4, 0) 负责 x = 37 × 8 + 4 = 300，y = 32 × 8 + 0 = 256。
     * 它最终写 outputData[256 × 512 + 300]，也就是 outputData[131372]。旋转只改变读取位置。
     */
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    // 第一步，把旋转中心移到坐标原点。这里 u、v 仍以像素为单位，允许为负。
    // 对 512 × 512 的图，(300, 256) 减去 (256, 256) 得到 (44, 0)，即中心向右 44。
    float u  = (float)x - (float)width / 2;
    float v  = (float)y - (float)height / 2;
    // 第二步，用二维旋转矩阵旋转这个偏移量。theta = 0.5 时，cos ≈ 0.877583，sin ≈ 0.479426。
    // tu = 44 × cos - 0 × sin ≈ 38.6136，tv = 0 × cos + 44 × sin ≈ 21.0947。
    // 公式把输出位置映射到输入采样位置，所以图像内容的旋转方向与采样坐标的旋转方向相反。
    float tu = u * cosf(theta) - v * sinf(theta);
    float tv = v * cosf(theta) + u * sinf(theta);

    /*
     * 第三步，将偏移量换算成宽、高的比例。此时坐标原点还在图片中心。
     *   tu ≈ 38.6136 / 512 ≈ 0.075417，tv ≈ 21.0947 / 512 ≈ 0.041201。
     *
     * 第四步，在下面调用 tex2D 时，各加 0.5f，把中心放回归一化纹理坐标 (0.5, 0.5)。
     * 本例把左上边界当作 UV 的 (0, 0)，U 向右，V 向下。以水平方向为例，下面两种写法等价。
     *   先平移回去，再归一化    U = (38.6136 + 256) / 512
     *   先归一化，再平移回去    U = 38.6136 / 512 + 0.5
     * 传给 tex2D 的最终 (U, V) ≈ (0.575417, 0.541201)，对应原图连续位置 (294.6136, 277.0947)。
     */
    tu /= (float)width;
    tv /= (float)height;

    // read from texture and write to global memory
    /*
     * tex2D<float> 按 tex 的配置读取一个 float。这里启用了双线性插值，纹理硬件会处理邻点和权重。
     * 要手算出它取了哪四格，先分清两个 0.5 的单位。
     *   代码里的 +0.5f       是半张图，在这张图上相当于平移 256 个像素。
     *   取样时的半像素偏移   第 0 格覆盖 [0, 1)，中心在 0.5，第 1 格中心在 1.5。
     *                        若要正好采到第 x 列的中心，归一化横坐标应为 (x + 0.5) / width。
     *
     * 例一，沿用输出 (300, 256)。把采样位置换成以像素中心为整数的数组下标坐标。
     *   X = U × 512 - 0.5 ≈ 294.1136，Y = V × 512 - 0.5 ≈ 276.5947。
     *   向下取整得到左上邻点 (294, 276)。小数部分 0.1136、0.5947 分别是向右和向下的权重。
     *   以下用 teapot512.pgm 的原始灰度演算，实际纹理中存的是这些灰度除以 255 后的 float。
     *                     第 294 列    第 295 列
     *      第 276 行          194          193       横向插值得到约 193.8864
     *      第 277 行          196          193       横向插值得到约 195.6591
     *   再沿纵向插值，193.8864 × (1 - 0.5947) + 195.6591 × 0.5947 ≈ 194.94。
     *   因而输出约为 194.94 / 255。硬件的插值权重精度有限，和手算的小数可能有细微差别。
     *
     * 例二，输出 (256, 256)。中心偏移为 (0, 0)，无论 theta 是多少，最终 UV 都是 (0.5, 0.5)。
     *   X = Y = 0.5 × 512 - 0.5 = 255.5，正好在第 255、256 列和第 255、256 行的中心之间。
     *                     第 255 列    第 256 列
     *      第 255 行          196          196
     *      第 256 行          194          196
     *   四格各占 1/4，灰度均值为 195.5。线程写 outputData[131328] ≈ 195.5 / 255 ≈ 0.766667。
     *   sdkSavePGM 转回 8 位灰度时截去小数，得到 195，与仓库参考图的这个像素一致。
     */
    outputData[y * width + x] = tex2D<float>(tex, tu + 0.5f, tv + 0.5f);
}

////////////////////////////////////////////////////////////////////////////////
// Declaration, forward
void runTest(int argc, char **argv);

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    printf("%s starting...\n", sampleName);

    // Process command-line arguments
    // 不传参数时，用 teapot512.pgm 做输入，用 ref_rotated.pgm 检查旋转结果。
    // 换图时要成对传入，例如 -input=test.pgm -reference=ref.pgm。只传一个会在这里退出。
    // 参考图要与输入图同宽同高，内容应当是用同一角度和采样规则旋转后的结果。
    if (argc > 1) {
        if (checkCmdLineFlag(argc, (const char **)argv, "input")) {
            getCmdLineArgumentString(argc, (const char **)argv, "input", (char **)&imageFilename);

            if (checkCmdLineFlag(argc, (const char **)argv, "reference")) {
                getCmdLineArgumentString(argc, (const char **)argv, "reference", (char **)&refFilename);
            }
            else {
                printf("-input flag should be used with -reference flag");
                exit(EXIT_FAILURE);
            }
        }
        else if (checkCmdLineFlag(argc, (const char **)argv, "reference")) {
            printf("-reference flag should be used with -input flag");
            exit(EXIT_FAILURE);
        }
    }

    runTest(argc, argv);

    printf("%s completed, returned %s\n", sampleName, testResult ? "OK" : "ERROR!");
    exit(testResult ? EXIT_SUCCESS : EXIT_FAILURE);
}

////////////////////////////////////////////////////////////////////////////////
//! Run a simple test for CUDA
////////////////////////////////////////////////////////////////////////////////
void runTest(int argc, char **argv)
{
    int devID = findCudaDevice(argc, (const char **)argv);

    // load image from disk
    float       *hData = NULL;
    unsigned int width, height;
    // imageFilename 是文件名，imagePath 是找到的文件路径，hData 才指向解码后的像素。
    // Common/helper_string.h 里的 sdkFindFilePath 从 argv[0] 提取程序名 simpleTexture，
    // 将它代入候选目录中的 <executable_name>，按顺序尝试相对于当前工作目录的路径。
    // 例如在本示例的源码目录中启动，可以找到 ./data/teapot512.pgm。找不到时返回 NULL。
    char        *imagePath = sdkFindFilePath(imageFilename, argv[0]);

    if (imagePath == NULL) {
        printf("Unable to source image file: %s\n", imageFilename);
        exit(EXIT_FAILURE);
    }

    // sdkLoadPGM 返回读取是否成功，通过三个地址写回像素指针、宽和高。
    // hData 初始为空，函数内部用 malloc 分配主机内存。像素 (x, y) 存在 hData[y * width + x]。
    // 因为这里传入 float **，加载时把灰度从 0～255 映射到 0～1。例如 194 变成 194 / 255.0f。
    sdkLoadPGM(imagePath, &hData, &width, &height);

    // 原图像素占 512 × 512 × 1 字节。转成 float 后，size = 262144 × 4 = 1048576 字节，即 1 MiB。
    unsigned int size = width * height * sizeof(float);
    printf("Loaded '%s', %d x %d pixels\n", imageFilename, width, height);

    // Load reference image from image (output)
    // hDataRef 已按输入图的 size 分配。第二次读取会复用这块内存并再次写入 width 和 height，
    // 所以这里依赖两张图尺寸相同。参考图留在 CPU 上，稍后用于 compareData。
    float *hDataRef = (float *)malloc(size);
    char  *refPath  = sdkFindFilePath(refFilename, argv[0]);

    if (refPath == NULL) {
        printf("Unable to find reference image file: %s\n", refFilename);
        exit(EXIT_FAILURE);
    }

    sdkLoadPGM(refPath, &hDataRef, &width, &height);

    // Allocate device memory for result
    // 输出用普通的线性显存。把 dData 传给核函数后，线程直接按一维下标写 outputData。
    float *dData = NULL;
    checkCudaErrors(cudaMalloc((void **)&dData, size));

    // Allocate array and copy image data
    /*
     * 输入用二维 CUDA 数组 cuArray，稍后通过纹理对象读取。配置时分清像素格式、图片尺寸和拷贝量。
     *
     * 1. cudaCreateChannelDesc 描述一个纹素（纹理中的一个像素）怎么存。
     *    前四个数是 x、y、z、w 四个通道各占的位数。这里仅第一个通道占 32 位，类型为浮点数，
     *    所以一个纹素就是一个 float 灰度值，等价于 cudaCreateChannelDesc<float>()。
     * 2. cudaMallocArray 按纹素个数接收宽、高，填 512、512。cuArray 由 CUDA 管理布局，
     *    不能像访问 dData 一样直接对它写 cuArray[y * width + x]。
     * 3. cudaMemcpyToArray 的两个 0 是目标列偏移（字节）和行偏移（行）。
     *    从左上角开始，把 hData 里连续的 size 字节拷入 cuArray，正好填满整张图。
     */
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
    cudaArray            *cuArray;
    checkCudaErrors(cudaMallocArray(&cuArray, &channelDesc, width, height));
    checkCudaErrors(cudaMemcpyToArray(cuArray, 0, 0, hData, size, cudaMemcpyHostToDevice));

    // tex 是传进核函数的纹理对象句柄。创建它需要两份描述，分别说明“从哪里读”和“怎样读”。
    cudaTextureObject_t tex;
    cudaResourceDesc    texRes;
    // 先把描述结构体清零，让未设置的字段保持为 0。这里不会清空已经拷入 cuArray 的像素。
    memset(&texRes, 0, sizeof(cudaResourceDesc));

    // 从哪里读。resType 选 CUDA 数组，res.array 选中对应的资源描述，最后的 .array 指向这张图。
    texRes.resType         = cudaResourceTypeArray;
    texRes.res.array.array = cuArray;

    cudaTextureDesc texDescr;
    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    // 怎样读。normalizedCoords 控制坐标单位，U 增加 1 相当于向右走一整张图的宽度。
    // 对 512 列的图，横向移动一格只需让 U 增加 1/512。灰度值的归一化已在 CPU 读图时完成。
    texDescr.normalizedCoords = true;
    // Linear 在二维纹理上做双线性插值。如果改成 Point，每次只取采样位置所在的一个纹素。
    // 例如 UV = (0.5, 0.5)，Linear 得到四格的平均灰度 195.5，Point 取 (256, 256) 的灰度 196。
    texDescr.filterMode       = cudaFilterModeLinear;
    // addressMode[0] 管 U，[1] 管 V。旋转后四角可能越界，Wrap 让图像像平铺的瓷砖一样周期重复。
    // 例如输出 (0, 0) 反查得到 UV ≈ (0.30092, -0.17850)，V 加 1 后约为 0.82150，从原图下方取样。
    // 其他模式中，Clamp 重复边缘像素，Mirror 镜像重复，Border 使用边框色（这里清零后为黑色）。
    // Wrap 和 Mirror 要配合归一化坐标使用。
    texDescr.addressMode[0]   = cudaAddressModeWrap;
    texDescr.addressMode[1]   = cudaAddressModeWrap;
    // readMode 管返回值。cuArray 已存 float，ElementType 让 tex2D<float> 以 float 返回采样结果。
    // 若底层存的是 8 位无符号整数，可用 cudaReadModeNormalizedFloat 在读取时转换到 [0, 1]。
    texDescr.readMode         = cudaReadModeElementType;

    // 创建对象时关联 cuArray 和上述采样规则，通过 &tex 写回句柄。最后的 NULL 表示不另设资源视图。
    // 像素仍在 cuArray 中，传递 tex 句柄无需再复制一份图片。
    checkCudaErrors(cudaCreateTextureObject(&tex, &texRes, &texDescr, NULL));

    // 一块负责 8 × 8 个输出像素。默认网格有 64 × 64 个块，共 4096 × 64 = 262144 个线程。
    // 这里用整数除法，核函数也没做边界检查。换图时宽和高都应是 8 的倍数，否则边缘会漏算。
    dim3 dimBlock(8, 8, 1);
    dim3 dimGrid(width / dimBlock.x, height / dimBlock.y, 1);

    // Warmup
    // 先让 GPU 做一遍完整旋转。启动参数中的 0 表示每块额外申请 0 字节动态共享内存。
    transformKernel<<<dimGrid, dimBlock, 0>>>(dData, width, height, angle, tex);

    // CPU 在这里等当前设备上先前提交的工作完成，确保预热不会落入下面的计时区间。
    checkCudaErrors(cudaDeviceSynchronize());
    StopWatchInterface *timer = NULL;
    sdkCreateTimer(&timer);
    sdkStartTimer(&timer);

    // Execute the kernel
    // 正式计时只做一次旋转。输入仍是原来的 cuArray，写入 dData 时直接覆盖预热结果。
    transformKernel<<<dimGrid, dimBlock, 0>>>(dData, width, height, angle, tex);

    // Check if kernel execution generated an error
    getLastCudaError("Kernel execution failed");

    // 核函数启动对 CPU 是异步的。这里等 GPU 算完再停主机计时器，耗时包含启动和等待的开销，
    // 后面的结果拷回、写文件和比对都在计时区间之外。
    checkCudaErrors(cudaDeviceSynchronize());
    sdkStopTimer(&timer);
    printf("Processing time: %f (ms)\n", sdkGetTimerValue(&timer));
    // 毫秒除以 1000 换成秒。假设耗时 0.1 ms，吞吐量为 262144 / 0.0001 / 10^6 = 2621.44 百万像素/秒。
    printf("%.2f Mpixels/sec\n", (width * height / (sdkGetTimerValue(&timer) / 1000.0f)) / 1e6);
    sdkDeleteTimer(&timer);

    // Allocate mem for the result on host side
    float *hOutputData = (float *)malloc(size);
    // copy result from device to host
    // 拷回的是 float 灰度图。以中心像素为例，hOutputData[131328] 现在约为 0.766667。
    checkCudaErrors(cudaMemcpy(hOutputData, dData, size, cudaMemcpyDeviceToHost));

    // Write result to file
    // 从原路径末尾向前退 4 个字符，覆盖 ".pgm"，在原图旁边生成 teapot512_out.pgm。
    // sdkSavePGM 把每个 float 乘以 255 再转成 unsigned char。中心像素的 195.5 在文件里变成 195。
    char outputFilename[1024];
    strcpy(outputFilename, imagePath);
    strcpy(outputFilename + strlen(imagePath) - 4, "_out.pgm");
    sdkSavePGM(outputFilename, hOutputData, width, height);
    printf("Wrote '%s'\n", outputFilename);

    // Write regression file if necessary
    // 传入 -regression 时，另存 GPU 返回的浮点结果并跳过下面的图像比对。前面仍会加载参考图。
    if (checkCmdLineFlag(argc, (const char **)argv, "regression")) {
        // Write file for regression test
        sdkWriteFile<float>("./data/regression.dat", hOutputData, width * height, 0.0f, false);
    }
    else {
        // We need to reload the data from disk,
        // because it is inverted upon output
        // 对照当前 Common/helper_image.h，__savePPM 按原顺序写出灰度字节，没有翻转行。
        // 重新读入后，中心像素变为 195 / 255.0f。这样输出图和参考图都经历了相同的 8 位灰度转换。
        sdkLoadPGM(outputFilename, &hOutputData, &width, &height);

        printf("Comparing files\n");
        printf("\toutput:    <%s>\n", outputFilename);
        printf("\treference: <%s>\n", refPath);

        // compareData 先逐像素检查，再看整张图有多少个像素超差。
        //   单个像素的绝对误差超过 0.005 才算超差。灰度差 1 级约为 0.00392，差 2 级约为 0.00784。
        //   超差像素数要严格小于总数的 15%。默认 262144 × 0.15 ≈ 39321.6，最多允许 39321 个。
        testResult = compareData(hOutputData, hDataRef, width * height, MAX_EPSILON_ERROR, 0.15f);
    }

    // GPU 已经用完纹理，先销毁句柄。输入数组和输出显存各自独立分配，仍需分别释放。
    checkCudaErrors(cudaDestroyTextureObject(tex));
    checkCudaErrors(cudaFree(dData));
    checkCudaErrors(cudaFreeArray(cuArray));
    // 两条路径由 sdkFindFilePath 用 malloc 分配。原示例在 runTest 返回后就退出进程，
    // 若改成循环处理多张图，每轮还应 free(hData)、free(hDataRef) 和 free(hOutputData)。
    free(imagePath);
    free(refPath);
}

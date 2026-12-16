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
 * This sample takes an input PGM image (imageFilename) and generates
 * an output PGM image (imageFilename_out).  This CUDA kernel performs
 * a simple 2D transform (rotation) on the texture coordinates (u,v).
 */

/*
 * 从 main 进入 runTest，读到两次不同的核函数启动时，再分别回来看它们的定义。
 * 这次沿用 simpleTexture 的茶壶图，重点看 GPU 怎样把原图写进供纹理采样的 CUDA 数组。
 *
 *   CPU 的 hData ──拷入──► dData ──surfaceWriteKernel 写入──► cuArray
 *   CPU 的 hOData ◄─拷回── dData ◄─transformKernel 旋转采样── cuArray
 *
 * 上下两行的 dData 是同一块线性显存，先放原图，再放结果。两行的 cuArray 也是同一个数组。
 * outputSurface 和 tex 都关联这个数组。前一个核函数通过 Surface 写，后一个通过 Texture 读。
 * 用浏览器打开 ../../../notes/diagrams/simpleSurfaceWrite.html，可以点选四个写入线程，
 * 观察第一个核函数写入的灰度怎样影响第二个核函数的输出像素 (300, 256)。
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

// 默认校验允许每个像素的灰度差绝对值不超过 0.005。灰度已缩放到 [0, 1]。
#define MIN_EPSILON_ERROR 5e-3f

////////////////////////////////////////////////////////////////////////////////
// Define the files that are to be save and the reference images for validation
// 输入和参考图都是 512 × 512 的 PGM 灰度图。旋转角 0.5 弧度约为 28.65 度。
const char *imageFilename = "teapot512.pgm";
const char *refFilename   = "ref_rotated.pgm";
float       angle         = 0.5f; // angle to rotate image by (in radians)

// Auto-Verification Code
bool testResult = true;

static const char *sampleName = "simpleSurfaceWrite";

////////////////////////////////////////////////////////////////////////////////
// Kernels
////////////////////////////////////////////////////////////////////////////////
//! Write to a cuArray (texture data source) using surface writes
//! @param gIData input data in global memory
////////////////////////////////////////////////////////////////////////////////
__global__ void surfaceWriteKernel(float *gIData, int width, int height, cudaSurfaceObject_t outputSurface)
{
    // calculate surface coordinates
    // 这次调用中 gIData 指向 dData。每个线程把一个输入像素原样写到 cuArray 的同一行、同一列。
    // 下标从 0 开始，(x, y) 按列、行书写。跟踪块 (36, 34) 中的线程 (6, 4)。
    // x = 36 × 8 + 6 = 294，y = 34 × 8 + 4 = 276。
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    // read from global memory and write to cuarray (via surface reference)
    /*
     * 同一个像素，读取和写入时分别用什么单位？
     *
     * 读取 gIData[276 × 512 + 294]，即 gIData[141606]。float 指针的下标以元素为单位，
     * 编译器会按 sizeof(float) 换算地址。原图这格灰度为 194，读到的值约为 194 / 255 = 0.760784。
     *
     * 写入时，surf2Dwrite 依次接收值、Surface 句柄、行内字节偏移、行号和越界处理方式。
     * 它返回 void。CUDA 根据数组布局定位第 y 行，我们只需算出在这一行内跳过多少字节。
     *
     *   列号 x             0      1      2    ...     294      295    ...     511
     *   字节偏移 x × 4     0      4      8    ...    1176     1180    ...    2044
     *
     * 本线程写第 276 行的字节 1176～1179，右邻线程从 1180 开始。下一行同一列仍传 1176，
     * 只把 y 换成 277。这里的 4 来自 sizeof(float)。若要写第 300 列却只传 300 字节，
     * 实际会落到第 75 列。该地址还在行内，越界检查发现不了这个单位错误。
     *
     * Trap 遇到越界的 Surface 访问会使核函数执行失败。另两种策略中，Clamp 取最近的合法位置，
     * Zero 对越界读返回 0、对越界写忽略操作。这些规则只约束 Surface，不能保护 gIData 的读取。
     */
    surf2Dwrite(gIData[y * width + x], outputSurface, x * 4, y, cudaBoundaryModeTrap);
}

////////////////////////////////////////////////////////////////////////////////
//! Transform an image using texture lookups
//! @param gOData  output data in global memory
////////////////////////////////////////////////////////////////////////////////
__global__ void transformKernel(float *gOData, int width, int height, float theta, cudaTextureObject_t tex)
{
    // calculate normalized texture coordinates
    // 现在 gOData 指向复用的 dData。选块 (37, 32) 中的线程 (4, 0)，它负责输出像素 (300, 256)。
    // 这个位置由线程编号固定。接下来反推原图采样位置，看看会用到上一个核函数写入的哪几格。
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    // u = 300 / 512 = 0.5859375，v = 256 / 512 = 0.5。
    float u = x / (float)width;
    float v = y / (float)height;

    // transform coordinates
    // 先把 UV 原点移到图心，得到 (0.0859375, 0)。旋转 0.5 弧度再平移回去，
    // 得到 (tu, tv) ≈ (0.575417, 0.541201)。这里加减 0.5 表示半张图的宽、高。
    u -= 0.5f;
    v -= 0.5f;
    float tu = u * cosf(theta) - v * sinf(theta) + 0.5f;
    float tv = v * cosf(theta) + u * sinf(theta) + 0.5f;

    // read from texture and write to global memory
    /*
     * tex2D 用归一化 UV 采样。按纹素中心反推数组下标，得到
     *   X = tu × 512 - 0.5 ≈ 294.1136，Y = tv × 512 - 0.5 ≈ 276.5947。
     * 这里减去的是半个纹素。双线性插值会用到下列四格，全部由上一轮块 (36, 34) 中的线程写入。
     *
     *   写入线程 (tx, ty)    纹素 (列, 行)    Surface (字节, 行)    teapot512.pgm 灰度
     *        (6, 4)           (294, 276)         (1176, 276)                194
     *        (7, 4)           (295, 276)         (1180, 276)                193
     *        (6, 5)           (294, 277)         (1176, 277)                196
     *        (7, 5)           (295, 277)         (1180, 277)                193
     *
     * 用原始灰度手算，向右的权重约 0.1136，两行分别得到 193.8864 和 195.6591。
     * 再按向下的权重 0.5947 插值，得到约 194.94。实际数组里存的是灰度除以 255 后的 float，
     * 因此这个线程写 gOData[256 × 512 + 300]，也就是 dData[131372] ≈ 0.76447。
     * 硬件插值权重精度有限，小数可能与推算略有差别。返回 runTest 继续看预热和计时。
     */
    gOData[y * width + x] = tex2D<float>(tex, tu, tv);
}

////////////////////////////////////////////////////////////////////////////////
// Declaration, forward
void runTest(int argc, char **argv);

extern "C" void computeGold(float *reference, float *idata, const unsigned int len);

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    printf("%s starting...\n", sampleName);

    // Process command-line arguments
    // 默认用 teapot512.pgm 和 ref_rotated.pgm。换图时要同时传 -input=原图.pgm 和
    // -reference=参考图.pgm，参考图应与输入同尺寸，并已按这里的角度和采样规则旋转。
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

    // 沿着 runTest 往下读。默认路径会把图像比较结果写入 testResult，回到这里打印 OK 或 ERROR!。
    runTest(argc, argv);

    printf("%s completed, returned %s\n", sampleName, testResult ? "OK" : "ERROR!");
    exit(testResult ? EXIT_SUCCESS : EXIT_FAILURE);
}

////////////////////////////////////////////////////////////////////////////////
//! Run a simple test for CUDA
////////////////////////////////////////////////////////////////////////////////
void runTest(int argc, char **argv)
{
    // Use command-line specified CUDA device,
    // otherwise use device with highest Gflops/s
    int devID = findCudaDevice(argc, (const char **)argv);

    // Get number of SMs on this GPU
    // 查询设备名称、SM 数量和计算能力用于打印。下面的网格大小由图片尺寸决定。
    cudaDeviceProp deviceProps;

    checkCudaErrors(cudaGetDeviceProperties(&deviceProps, devID));
    printf("CUDA device [%s] has %d Multi-Processors, SM %d.%d\n",
           deviceProps.name,
           deviceProps.multiProcessorCount,
           deviceProps.major,
           deviceProps.minor);

    // Load image from disk
    float       *hData = NULL;
    unsigned int width, height;
    char        *imagePath = sdkFindFilePath(imageFilename, argv[0]);

    if (imagePath == NULL) {
        printf("Unable to source image input file: %s\n", imageFilename);
        exit(EXIT_FAILURE);
    }

    // hData 初始为空。sdkLoadPGM 在 CPU 上分配 float 数组，写回宽、高，把每个灰度字节除以 255。
    // 例如原图 (294, 276) 的 194 存入 hData[141606] 时约为 0.760784。
    sdkLoadPGM(imagePath, &hData, &width, &height);

    // 512 × 512 个像素，每个 float 占 4 字节，共 1048576 字节，即 1 MiB。
    unsigned int size = width * height * sizeof(float);
    printf("Loaded '%s', %d x %d pixels\n", imageFilename, width, height);

    // Load reference image from image (output)
    // hDataRef 按原图大小分配，读入参考图时又会写入 width 和 height，所以依赖两张图尺寸一致。
    // 参考图留在 CPU 上，只参与末尾的比较。
    float *hDataRef = (float *)malloc(size);
    char  *refPath  = sdkFindFilePath(refFilename, argv[0]);

    if (refPath == NULL) {
        printf("Unable to find reference image file: %s\n", refFilename);
        exit(EXIT_FAILURE);
    }

    sdkLoadPGM(refPath, &hDataRef, &width, &height);

    // Allocate device memory for result
    // dData 可以用 float 下标直接访问。下面两个核函数分别把它当作输入 gIData 和输出 gOData。
    float *dData = NULL;
    checkCudaErrors(cudaMalloc((void **)&dData, size));

    // Allocate array and copy image data
    // 一个纹素只有一个 32 位浮点通道。cudaMallocArray 这里的宽、高用元素数，传 512、512。
    // 和 simpleTexture 对照，多出的 cudaArraySurfaceLoadStore 让 cuArray 可以绑定 Surface 对象。
    // 分配完成时尚未写入任何像素。后面的 Surface 写入和 Texture 采样都使用这一个数组。
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
    cudaArray            *cuArray;
    checkCudaErrors(cudaMallocArray(&cuArray, &channelDesc, width, height, cudaArraySurfaceLoadStore));

    // 每块 8 × 8 = 64 个线程，网格 64 × 64 个块，合计 262144 个线程，每个线程负责一个像素。
    // 网格用整数除法，两个核函数也没有边界判断。换图时宽和高都要是 8 的倍数才能覆盖完整图片。
    dim3 dimBlock(8, 8, 1);
    dim3 dimGrid(width / dimBlock.x, height / dimBlock.y, 1);

    // ① 建立写入用的 Surface。outputSurface 是句柄，surfRes 描述它访问哪块存储。
    // memset 只清零描述结构体。resType 指定 CUDA 数组，res.array.array 选中上面分配的 cuArray。
    cudaSurfaceObject_t outputSurface;
    cudaResourceDesc    surfRes;
    memset(&surfRes, 0, sizeof(cudaResourceDesc));
    surfRes.resType         = cudaResourceTypeArray;
    surfRes.res.array.array = cuArray;

    // cudaCreateSurfaceObject 通过 &outputSurface 写回句柄，返回的 cudaError_t 交给 checkCudaErrors。
    // Surface 支持按指定位置读写。创建时只提供资源描述，读写时在调用处指定越界策略。
    checkCudaErrors(cudaCreateSurfaceObject(&outputSurface, &surfRes));
#if 1
    // ② 编译时选中这条路径。先把原图从 hData 拷入 dData，再让每个线程向 cuArray 写一个 float。
    checkCudaErrors(cudaMemcpy(dData, hData, size, cudaMemcpyHostToDevice));
    // 现在进入 surfaceWriteKernel，跟踪第 276 行第 294 列。看完回到 #endif 后创建纹理对象。
    surfaceWriteKernel<<<dimGrid, dimBlock>>>(dData, width, height, outputSurface);
#else // This is what differs from the example simpleTexture
    // 若改成 #if 0，则像 simpleTexture 那样从 CPU 直接拷到 cuArray，跳过上面的拷贝和写入核函数。
    checkCudaErrors(cudaMemcpyToArray(cuArray, 0, 0, hData, size, cudaMemcpyHostToDevice));
#endif

    // ③ 建立采样用的 Texture。对照 surfRes.res.array.array，下面的 texRes 也指向同一个 cuArray。
    // 创建 tex 只关联资源与采样规则，无需从 outputSurface 向 tex 再拷一遍图片。
    cudaTextureObject_t tex;
    cudaResourceDesc    texRes;
    memset(&texRes, 0, sizeof(cudaResourceDesc));

    texRes.resType         = cudaResourceTypeArray;
    texRes.res.array.array = cuArray;

    cudaTextureDesc texDescr;
    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    // tex2D 按归一化 UV 取样，Linear 在二维图上做双线性插值，Wrap 让越界的 U、V 循环回绕。
    // Wrap 只管纹理采样，前面的 Surface 写入仍按 Trap 处理越界。元素已是 float，按原类型返回。
    texDescr.normalizedCoords = true;
    texDescr.filterMode       = cudaFilterModeLinear;
    texDescr.addressMode[0]   = cudaAddressModeWrap;
    texDescr.addressMode[1]   = cudaAddressModeWrap;
    texDescr.readMode         = cudaReadModeElementType;

    checkCudaErrors(cudaCreateTextureObject(&tex, &texRes, &texDescr, NULL));

    /*
     * 实际什么时候值得这样写？
     *   摄像头去噪时，核函数可用 surf2Dwrite 直接把每个计算结果写入 cuArray。后面的畸变校正、
     *   缩放或鸟瞰图生成可以共用这张图，各自通过 tex2D 按需要的坐标采样。
     *   做可分离高斯模糊时，第一遍横向滤波，把结果写入中间数组。第二遍纵向滤波，从这个数组
     *   采样相邻行，写入另一个输出。这样可以省去从线性中间结果再复制到 CUDA 数组的步骤。
     *   本例的第一个核函数只做原样搬运，用来演示写法。只想从 CPU 上传原图时，#else 路径更直接。
     */

    // Warmup
    // ④ 两个核函数由同一主机线程提交到同一个默认流。GPU 先完成整张图的 Surface 写入，
    // 再开始下面的纹理读取。此时 dData 中的原图已用完，可以安全地用旋转结果覆盖它。
    // 若在同一次核函数调用中先写 Surface 再用 Texture 读刚写的地址，缓存一致性没有保证，
    // 即使加块内 __syncthreads() 也不能代替这里的两次有序启动。现在进入 transformKernel。
    transformKernel<<<dimGrid, dimBlock, 0>>>(dData, width, height, angle, tex);

    // CPU 等当前设备上先前提交的工作完成，把上传、Surface 写入和预热全部排除在计时区间外。
    checkCudaErrors(cudaDeviceSynchronize());

    StopWatchInterface *timer = NULL;
    sdkCreateTimer(&timer);
    sdkStartTimer(&timer);

    // Execute the kernel
    // 正式计时只旋转一次。tex 仍指向原始的 cuArray，预热结果留在 dData 中，随后会被覆盖。
    transformKernel<<<dimGrid, dimBlock, 0>>>(dData, width, height, angle, tex);

    // Check if kernel execution generated an error
    getLastCudaError("Kernel execution failed");

    // 先等 GPU 算完再停 CPU 计时器。耗时包含启动和等待开销，像素数除以秒数再除以一百万得 Mpixels/sec。
    cudaDeviceSynchronize();
    sdkStopTimer(&timer);
    printf("Processing time: %f (ms)\n", sdkGetTimerValue(&timer));
    printf("%.2f Mpixels/sec\n", (width * height / (sdkGetTimerValue(&timer) / 1000.0f)) / 1e6);
    sdkDeleteTimer(&timer);

    // Allocate mem for the result on host side
    float *hOData = (float *)malloc(size);
    // copy result from device to host
    // 从 dData 拷回旋转结果，hOData[131372] 对应输出 (300, 256)，浮点值推算约为 0.76447。
    checkCudaErrors(cudaMemcpy(hOData, dData, size, cudaMemcpyDeviceToHost));

    // Write result to file
    // 文件写到当前工作目录的 output.pgm。sdkSavePGM 将灰度乘以 255 后转为 unsigned char，
    // 例如 194.94 会截去小数得到 194，与 ref_rotated.pgm 在 (300, 256) 的灰度一致。
    char outputFilename[1024];
    strcpy(outputFilename, "output.pgm");
    sdkSavePGM("output.pgm", hOData, width, height);
    printf("Wrote '%s'\n", outputFilename);

    // Write regression file if necessary
    // 带 -regression 时另存浮点结果，跳过下方的图片比较。
    if (checkCmdLineFlag(argc, (const char **)argv, "regression")) {
        // Write file for regression test
        sdkWriteFile<float>("./data/regression.dat", hOData, width * height, 0.0f, false);
    }
    else {
        // We need to reload the data from disk,
        // because it is inverted upon output
        // 当前 Common/helper_image.h 按原顺序写出像素，保留了行序。读回文件后，用量化过的
        // 194 / 255.0f 与参考图对应位置比较。上面的英文注释与当前保存实现有出入。
        sdkLoadPGM(outputFilename, &hOData, &width, &height);

        printf("Comparing files\n");
        printf("\toutput:    <%s>\n", outputFilename);
        printf("\treference: <%s>\n", refPath);
        // 最后的 0.0f 要求所有像素都满足误差限制。单个像素仍允许 0.005 以内的绝对误差。
        // 灰度差 1 级约为 0.00392，可以通过。只要一格差 2 级，约为 0.00784，整张图就失败。
        testResult = compareData(hOData, hDataRef, width * height, MIN_EPSILON_ERROR, 0.0f);
    }

    // 两个句柄分别销毁。底层 cuArray 只分配了一次，也只释放一次。dData 用 cudaFree 单独释放。
    checkCudaErrors(cudaDestroySurfaceObject(outputSurface));
    checkCudaErrors(cudaDestroyTextureObject(tex));
    checkCudaErrors(cudaFree(dData));
    checkCudaErrors(cudaFreeArray(cuArray));
    // 两条路径由 sdkFindFilePath 分配。原例返回 main 后即退出。若改为逐帧处理，还需复用
    // 或释放 CPU 上的 hData、hDataRef 和 hOData，避免每帧都留下三块内存。
    free(imagePath);
    free(refPath);
}

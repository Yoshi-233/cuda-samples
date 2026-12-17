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
 * The results between simpleTexture and simpleTextureDrv are identical.
 * The main difference is the implementation.  simpleTextureDrv makes calls
 * to the CUDA driver API and demonstrates how to use cuModuleLoad to load
 * the CUDA ptx (*.ptx) kernel just prior to kernel launch.
 *
 */

/*
 * 和 simpleTexture 一样，每个线程固定写一个输出像素，再按旋转后的 UV 去原图取样。
 * 这次用 Driver API 管理模块、数组和纹理对象。可以沿下面两条路径读。
 *
 *   找核函数    main → runTest → initCUDA → cuModuleGetFunction → 回到 runTest 的 cuLaunchKernel
 *   跟踪像素    h_data → cu_array → 通过 TexObject 采样 → d_data → h_odata → 输出 PGM
 *
 * 上面的英文注释提到 PTX。当前 CMakeLists.txt 把 simpleTexture_kernel.cu 单独编成 fatbin。
 * 本次在 T400 上读到的是 sm_75 机器码。可在 .cu 中跟踪块 (37, 32) 的线程 (4, 0)。
 */
// includes, system
#include <cstring>
#include <iostream>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// includes, CUDA
#include <builtin_types.h>
#include <cuda.h>
// includes, project
#include <helper_cuda_drvapi.h>
#include <helper_functions.h>

using namespace std;

const char *image_filename = "teapot512.pgm";
const char *ref_filename   = "ref_rotated.pgm";
// 0.5 弧度约为 28.65°。核函数末尾也有 0.5f，那里表示把 UV 原点从图片中心移回左上边界。
float       angle          = 0.5f; // angle to rotate image by (in radians)

#define MIN_EPSILON_ERROR 5e-3f

////////////////////////////////////////////////////////////////////////////////
// declaration, forward
void runTest(int argc, char **argv);

extern "C" void computeGold(float *reference, float *idata, const unsigned int len);

static CUresult initCUDA(int argc, char **argv, CUfunction *);

const char *sSDKsample = "simpleTextureDrv (Driver API)";

// define input fatbin file
#ifndef FATBIN_FILE
#define FATBIN_FILE "simpleTexture_kernel64.fatbin"
#endif

////////////////////////////////////////////////////////////////////////////////
// Globals
////////////////////////////////////////////////////////////////////////////////
CUdevice  cuDevice;
CUcontext cuContext;
CUmodule  cuModule;

void showHelp()
{
    printf("\n> [%s] Command line options\n", sSDKsample);
    printf("\t-device=n          (where n=0,1,2.... for the GPU device)\n\n");
}

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    if (checkCmdLineFlag(argc, (const char **)argv, "help")) {
        showHelp();
        return 0;
    }

    runTest(argc, argv);
}

////////////////////////////////////////////////////////////////////////////////
//! Run a simple test for CUDA
////////////////////////////////////////////////////////////////////////////////
void runTest(int argc, char **argv)
{
    bool bTestResults = true;

    // initialize CUDA
    CUfunction transform = NULL;

    // &transform 接收模块中 transformKernel 的句柄。此时只找到入口，计算要等到下面的 cuLaunchKernel。
    if (initCUDA(argc, argv, &transform) != CUDA_SUCCESS) {
        exit(EXIT_FAILURE);
    }

    // load image from disk
    float       *h_data = NULL;
    unsigned int width, height;
    char        *image_path = sdkFindFilePath(image_filename, argv[0]);

    if (image_path == NULL) {
        printf("Unable to find image file: '%s'\n", image_filename);
        exit(EXIT_FAILURE);
    }

    // Common/helper_image.h 按 h_data 的类型选择 float 转换，把原图中每个灰度字节除以 255。
    // 512 × 512 个 float 在主机上占 1048576 字节。后面 cuMemcpy2D 拷贝的也是这些浮点值。
    sdkLoadPGM(image_path, &h_data, &width, &height);

    size_t size = width * height * sizeof(float);
    printf("Loaded '%s', %d x %d pixels\n", image_filename, width, height);

    // load reference image from image (output)
    float *h_data_ref = (float *)malloc(size);
    char  *ref_path   = sdkFindFilePath(ref_filename, argv[0]);

    if (ref_path == NULL) {
        printf("Unable to find reference file %s\n", ref_filename);
        exit(EXIT_FAILURE);
    }

    // h_data_ref 只用于 CPU 校验。原例复用 width、height，假定参考图和输入尺寸一致。
    sdkLoadPGM(ref_path, &h_data_ref, &width, &height);

    // allocate device memory for result
    // 输出用普通线性显存，对应 Runtime API 的 cudaMalloc。核函数里 g_odata 就是这个设备地址。
    CUdeviceptr d_data = (CUdeviceptr)NULL;
    checkCudaErrors(cuMemAlloc(&d_data, size));

    // allocate array and copy image data
    // 输入用二维 CUDA Array，对应 cudaMallocArray。单通道 float 可类比图形学里的 R32_FLOAT。
    // 这里的 Width、Height 都按纹素数填写。CUDA 管理底层布局，后面用纹理对象读取。
    CUarray               cu_array;
    CUDA_ARRAY_DESCRIPTOR desc;
    desc.Format      = CU_AD_FORMAT_FLOAT;
    desc.NumChannels = 1;
    desc.Width       = width;
    desc.Height      = height;
    checkCudaErrors(cuArrayCreate(&cu_array, &desc));
    // cuMemcpy2D 用同一份描述指定源和目标。清零后，两边的起点都是左上角，横向偏移为 0 字节，纵向为 0 行。
    CUDA_MEMCPY2D copyParam;
    memset(&copyParam, 0, sizeof(copyParam));
    copyParam.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    copyParam.dstArray      = cu_array;
    copyParam.srcMemoryType = CU_MEMORYTYPE_HOST;
    copyParam.srcHost       = h_data;
    // srcPitch 是相邻两行行首的字节距离，WidthInBytes 是一行实际拷多少字节。这里两者恰好都是 2048。
    // 假设每行末尾另有 256 字节填充，就应填 srcPitch = 2304、WidthInBytes = 2048，Height 仍为 512。
    copyParam.srcPitch      = width * sizeof(float);
    copyParam.WidthInBytes  = copyParam.srcPitch;
    copyParam.Height        = height;
    checkCudaErrors(cuMemcpy2D(&copyParam));

    // set texture parameters
    // ResDesc 回答“从哪里读”。hArray 关联刚填好的 cu_array，创建纹理对象时无需再复制一张图。
    CUtexObject        TexObject;
    CUDA_RESOURCE_DESC ResDesc;
    memset(&ResDesc, 0, sizeof(CUDA_RESOURCE_DESC));
    ResDesc.resType          = CU_RESOURCE_TYPE_ARRAY;
    ResDesc.res.array.hArray = cu_array;

    // TexDesc 回答“怎样读”。可对照 OpenGL 的 GL_REPEAT 和 GL_LINEAR。
    CUDA_TEXTURE_DESC TexDesc;
    memset(&TexDesc, 0, sizeof(CUDA_TEXTURE_DESC));
    // [0] 管 U，[1] 管 V，二维采样用不到 [2]。输出 (0, 0) 反查得到 V ≈ -0.17850，
    // WRAP 让它回到约 0.82150，从原图靠下的位置取样。
    TexDesc.addressMode[0] = CU_TR_ADDRESS_MODE_WRAP;
    TexDesc.addressMode[1] = CU_TR_ADDRESS_MODE_WRAP;
    TexDesc.addressMode[2] = CU_TR_ADDRESS_MODE_WRAP;
    // LINEAR 让硬件对相邻四个纹素做双线性插值。归一化坐标下 U 增加 1/512 就横移一格。
    // flags 管坐标单位。灰度值已经在 sdkLoadPGM 里除过 255，这里不会再除一次。
    TexDesc.filterMode     = CU_TR_FILTER_MODE_LINEAR;
    TexDesc.flags          = CU_TRSF_NORMALIZED_COORDINATES;

    // cuTexObjectCreate 返回 CUresult，成功时通过第一个参数写回句柄。最后的 NULL 表示不另设资源视图。
    checkCudaErrors(cuTexObjectCreate(&TexObject, &ResDesc, &TexDesc, NULL));

    // There are two ways to launch CUDA kernels via the Driver API.
    // In this CUDA Sample, we illustrate both ways to pass parameters
    // and specify parameters.  By default we use the simpler method.
    // 每块 8 × 8 个线程，网格 64 × 64 个块，合计 262144 个线程，正好覆盖 512 × 512 个输出像素。
    // 网格使用整数除法，核函数也没有边界判断。换成非整倍数的尺寸时，需要同时处理这两处。
    int                 block_size = 8;
    StopWatchInterface *timer      = NULL;

    if (1) {
        // This is the new CUDA 4.0 API for Kernel Parameter passing and Kernel
        // Launching (simpler method)
        // 默认执行这一支。按 .cu 的形参顺序传入五个主机变量的地址，驱动读取各自的值并安排对齐。
        // &d_data 让驱动取出输出设备地址，&TexObject 让它取出输入纹理句柄。GPU 收到的是这两个值。
        void *args[5] = {&d_data, &width, &height, &angle, &TexObject};

        // 先预热一次。0 表示每块额外动态共享内存为 0 字节，随后的 NULL 选择默认流。
        // 调用线程在 cuCtxSynchronize 等待当前上下文此前的工作完成，预热结束后才开始计时。
        checkCudaErrors(cuLaunchKernel(
            transform, (width / block_size), (height / block_size), 1, block_size, block_size, 1, 0, NULL, args, NULL));
        checkCudaErrors(cuCtxSynchronize());
        sdkCreateTimer(&timer);
        sdkStartTimer(&timer);

        // launch kernel again for performance measurement
        checkCudaErrors(cuLaunchKernel(
            transform, (width / block_size), (height / block_size), 1, block_size, block_size, 1, 0, NULL, args, NULL));
    }
    else {
        // This is the new CUDA 4.0 API for Kernel Parameter passing and Kernel
        // Launching (advanced method)
        /*
         * 原例固定走 if (1)，下面的手工打包分支不会执行。读这段时注意参数对齐。
         * 用 cuFuncGetParamInfo 查询本次 64 位构建的 transformKernel，以下数字均为字节。
         *
         *               d_data  width  height  angle  TexObject
         *   大小            8      4       4      4          8
         *   核函数偏移      0      8      12     16         24
         *   下方实际偏移    0      8      12     16         20
         *
         * args 方式由驱动布局。这里通过 extra 传整块缓冲区，调用者必须自行留出填充并给出正确总长度。
         */
        int  offset = 0;
        char argBuffer[256];

        // pass in launch parameters (not actually de-referencing CUdeviceptr).
        // CUdeviceptr is
        // storing the value of the parameters
        *((CUdeviceptr *)&argBuffer[offset]) = d_data;
        offset += sizeof(d_data);
        *((unsigned int *)&argBuffer[offset]) = width;
        offset += sizeof(width);
        *((unsigned int *)&argBuffer[offset]) = height;
        offset += sizeof(height);
        *((float *)&argBuffer[offset]) = angle;
        offset += sizeof(angle);
        // 此时 offset = 20。原例漏掉了偏移 20～23 的填充，句柄应从 24 开始，整段占 32 字节。
        // 手动打包时可按查询到的偏移用 memcpy 写入，避免对 char 数组做未对齐的类型化写入。
        *((CUtexObject *)&argBuffer[offset]) = TexObject;
        offset += sizeof(TexObject);

        // 原例此时只计入 28 字节，且 offset 是 int。CU_LAUNCH_PARAM_BUFFER_SIZE 后应传指向 size_t 的指针。
        void *kernel_launch_config[5] = {
            CU_LAUNCH_PARAM_BUFFER_POINTER, argBuffer, CU_LAUNCH_PARAM_BUFFER_SIZE, &offset, CU_LAUNCH_PARAM_END};

        // new CUDA 4.0 Driver API Kernel launch call (warmup)
        checkCudaErrors(cuLaunchKernel(transform,
                                       (width / block_size),
                                       (height / block_size),
                                       1,
                                       block_size,
                                       block_size,
                                       1,
                                       0,
                                       NULL,
                                       NULL,
                                       (void **)&kernel_launch_config));
        checkCudaErrors(cuCtxSynchronize());
        sdkCreateTimer(&timer);
        sdkStartTimer(&timer);

        // launch kernel again for performance measurement
        checkCudaErrors(cuLaunchKernel(transform,
                                       (width / block_size),
                                       (height / block_size),
                                       1,
                                       block_size,
                                       block_size,
                                       1,
                                       0,
                                       0,
                                       NULL,
                                       (void **)&kernel_launch_config));
    }

    // 主机计时包含第二次提交和等 GPU 完成的时间。下面拷回、保存、比较图片都在计时区间外。
    checkCudaErrors(cuCtxSynchronize());
    sdkStopTimer(&timer);
    printf("Processing time: %f (ms)\n", sdkGetTimerValue(&timer));
    printf("%.2f Mpixels/sec\n", (width * height / (sdkGetTimerValue(&timer) / 1000.0f)) / 1e6);
    sdkDeleteTimer(&timer);

    // allocate mem for the result on host side
    float *h_odata = (float *)malloc(size);
    // copy result from device to host
    // T400 上回读的 h_odata[256 × 512 + 300] 约为 0.76447612。到 .cu 末尾可看到它取了哪四个邻点。
    checkCudaErrors(cuMemcpyDtoH(h_odata, d_data, size));

    // write result to file
    char output_filename[1024];
    strcpy(output_filename, image_path);
    strcpy(output_filename + strlen(image_path) - 4, "_out.pgm");
    // 输出路径沿用输入图的目录。保存 teapot512_out.pgm 时，示例像素乘 255 得到约 194.9414，截断为 194。
    sdkSavePGM(output_filename, h_odata, width, height);
    printf("Wrote '%s'\n", output_filename);

    // write regression file if necessary
    if (checkCmdLineFlag(argc, (const char **)argv, "regression")) {
        // write file for regression test
        // 这一支直接使用回读的 float 数据，跳过下面的 PGM 重读与参考图比较。
        sdkWriteFile<float>("./data/regression.dat", h_odata, width * height, 0.0f, false);
    }
    else {
        // We need to reload the data from disk, because it is inverted upon output
        // 当前 helper_image.h 顺序保存像素。重读后比较的是 8 位文件还原出的 float，例如此处变成 194/255。
        sdkLoadPGM(output_filename, &h_odata, &width, &height);

        printf("Comparing files\n");
        printf("\toutput:    <%s>\n", output_filename);
        printf("\treference: <%s>\n", ref_path);
        // 单个像素的绝对误差超过 0.005 就计为不匹配。所有不匹配像素占比严格小于 15% 才通过。
        bTestResults = compareData(h_odata, h_data_ref, width * height, MIN_EPSILON_ERROR, 0.15f);
    }

    // cleanup memory
    // 先销毁纹理对象，随后再销毁它引用的 cu_array。输出 d_data 是单独分配的线性显存，配对 cuMemFree。
    checkCudaErrors(cuTexObjectDestroy(TexObject));
    checkCudaErrors(cuMemFree(d_data));
    checkCudaErrors(cuArrayDestroy(cu_array));

    // 下方只释放了路径字符串。原例还留下 h_data、h_data_ref 和 h_odata，复用这段代码时应在用完后逐一 free。
    free(image_path);
    free(ref_path);

    checkCudaErrors(cuModuleUnload(cuModule));
    checkCudaErrors(cuCtxDestroy(cuContext));

    exit(bTestResults ? EXIT_SUCCESS : EXIT_FAILURE);
}

////////////////////////////////////////////////////////////////////////////////
//! This initializes CUDA, and loads the *.ptx CUDA module containing the
//! kernel function.  After the module is loaded, cuModuleGetFunction
//! retrieves the CUDA function pointer "cuFunction"
////////////////////////////////////////////////////////////////////////////////
static CUresult initCUDA(int argc, char **argv, CUfunction *transform)
{
    CUfunction        cuFunction = 0;
    int               major = 0, minor = 0, devID = 0;
    char              deviceName[100];
    string            module_path;
    CUctxCreateParams ctxCreateParams = {};

    // 从 runTest 进入。Common/helper_cuda_drvapi.h 负责初始化驱动和选卡，本次选中 T400，计算能力 7.5。
    cuDevice = findCudaDeviceDRV(argc, (const char **)argv);

    // get compute capabilities and the devicename
    checkCudaErrors(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuDevice));
    checkCudaErrors(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuDevice));
    checkCudaErrors(cuDeviceGetName(deviceName, sizeof(deviceName), cuDevice));
    printf("> GPU Device has SM %d.%d compute capability\n", major, minor);

    checkCudaErrors(cuCtxCreate(&cuContext, &ctxCreateParams, 0, cuDevice));

    // first search for the module_path before we try to load the results
    std::ostringstream fatbin;

    // 在构建目录运行时，这里读到 ./simpleTexture_kernel64.fatbin。module_path 存路径，fatbin 存二进制内容。
    if (!findFatbinPath(FATBIN_FILE, module_path, argv, fatbin)) {
        exit(EXIT_FAILURE);
    }
    else {
        printf("> initCUDA loading module: <%s>\n", module_path.c_str());
    }

    if (!fatbin.str().size()) {
        printf("fatbin file empty. exiting..\n");
        exit(EXIT_FAILURE);
    }

    // Create module from binary file (FATBIN)
    // 这里加载的是上面读到的 fatbin。本次构建已包含 sm_75 机器码，与上一例传入内嵌 PTX 的路径不同。
    checkCudaErrors(cuModuleLoadData(&cuModule, fatbin.str().c_str()));

    // 名字与 simpleTexture_kernel.cu 中 extern "C" 导出的入口一致。把句柄写回 runTest 中的 transform。
    // 核函数在模块卸载前可重复启动。对应的 cuModuleUnload 和 cuCtxDestroy 在 runTest 末尾。
    checkCudaErrors(cuModuleGetFunction(&cuFunction, cuModule, "transformKernel"));

    *transform = cuFunction;

    return CUDA_SUCCESS;
}

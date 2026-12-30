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

#include <cuda.h>
#include <cuda_runtime.h>
#include <helper_cuda.h>
#include <helper_image.h>
#include <vector>

#include "cudaNvSci.h"

// 【输入】sdkLoadPPM4 负责把 PPM 的 RGB 三字节展开为 R、G、B、0 四字节。第四个分量为 0，不能当作不透明的 255。
void loadImageData(const std::string &filename,
                   const char       **argv,
                   unsigned char    **image_data,
                   uint32_t          &imageWidth,
                   uint32_t          &imageHeight)
{
    // load image (needed so we can get the width and height before we create
    // the window
    // 通过可执行文件路径与样例数据目录查找文件。默认输入 teapot1024.ppm 的分辨率为 1024 × 1024。
    char *image_path = sdkFindFilePath(filename.c_str(), argv[0]);

    if (image_path == 0) {
        printf("Error finding image file '%s'\n", filename.c_str());
        exit(EXIT_FAILURE);
    }

    // 成功后 *image_data 指向助手用 malloc 分配的主机数组，后面还会从这个数组拷到单独的 CUDA 图像中。
    sdkLoadPPM4(image_path, image_data, &imageWidth, &imageHeight);

    // 阅读提醒：这里判断的是二级指针形参。生产代码应检查 sdkLoadPPM4 的返回值和实际输出 *image_data。
    if (!image_data) {
        printf("Error opening file '%s'\n", image_path);
        exit(EXIT_FAILURE);
    }

    printf("Loaded '%s', %d x %d pixels\n", image_path, imageWidth, imageHeight);
}

// 【阅读入口】先看最后的 runCudaNvSci，再去 cudaNvSci.cpp 对照两个线程，最后在 imageKernels.cu 跟一个像素。
// 同目录 cudaNvSci.html 能切换导入对象、回放两条流的等待顺序，并查看像素下标与 GPU 对照值。
int main(int argc, const char **argv)
{
    int              numOfGPUs = 0;
    std::vector<int> deviceIds;
    // 编译阶段另需 NvSciBuf、NvSciSync 的头文件和库。这里仅在程序已成功构建并启动后查询 CUDA 设备。
    checkCudaErrors(cudaGetDeviceCount(&numOfGPUs));

    printf("%d GPUs found\n", numOfGPUs);
    if (!numOfGPUs) {
        exit(EXIT_WAIVED);
    }
    else {
        for (int devID = 0; devID < numOfGPUs; devID++) {
            int major = 0, minor = 0;
            checkCudaErrors(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, devID));
            checkCudaErrors(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, devID));
            // 这是示例对计算能力的初筛。即使 major 满足条件，也还需要平台和驱动实际支持相应的 NvSci 互操作。
            if (major >= 6) {
                deviceIds.push_back(devID);
            }
        }
        if (deviceIds.size() == 0) {
            printf("cudaNvSci requires one or more GPUs of Pascal(SM 6.0) or higher "
                   "archs\nWaiving..\n");
            exit(EXIT_WAIVED);
        }
    }

    // 本次学习沿用默认文件名。下方助手需要 char** 输出参数，实际开发可先用 char* 接收，再赋给 std::string。
    std::string image_filename = "teapot1024.ppm";

    if (checkCmdLineFlag(argc, (const char **)argv, "file")) {
        getCmdLineArgumentString(argc, (const char **)argv, "file", (char **)&image_filename);
    }

    uint32_t       imageWidth  = 0;
    uint32_t       imageHeight = 0;
    unsigned char *image_data  = NULL;

    // 载入后图像像素有效载荷为 1024 × 1024 × 4 = 4194304 字节。文件头与 PPM 中三字节的像素布局不计入这里。
    loadImageData(image_filename, argv, &image_data, imageWidth, imageHeight);

    // 一张合格卡也可以把两个任务都交给它。至少两张时用前两张。无论用几张卡，本例都只处理同一张图。
    cudaNvSci cudaNvSciApp(deviceIds.size() > 1, deviceIds, image_data, imageWidth, imageHeight);
    // 主线程负责分配和导入对象、启动两个 CPU 线程、等待线程退出。灰度线程负责把最终像素拷回并写文件。
    cudaNvSciApp.runCudaNvSci(image_filename);

    return EXIT_SUCCESS;
}

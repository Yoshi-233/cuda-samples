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

//
// DESCRIPTION:   Simple CUDA consumer rendering sample app
//

#include "cuda_consumer.h"

#include <helper_cuda_drvapi.h>

#include "eglstrm_common.h"

#if defined(EXTENSION_LIST)
EXTENSION_LIST(EXTLST_EXTERN)
#endif

int checkbuf(FILE *fp1, FILE *fp2);

// 先看资源的有效期。查询状态 → Acquire → 取帧描述符 → 逐平面回读和比对 → Release。
// 真正的图像处理可以放在取得描述符和释放帧之间，只有需要 CPU 处理或文件比对时才需要回读。
CUresult cudaConsumerTest(test_cuda_consumer_s *data, const char *fileName)
{
    CUresult           cuStatus = CUDA_SUCCESS;
    CUarray            cudaArr  = NULL;
    // cudaResource 是本次取得的资源句柄，cudaEgl 描述图像和各平面的访问入口，二者都不是 CPU 像素数组。
    CUeglFrame         cudaEgl;
    CUgraphicsResource cudaResource;
    unsigned int       i;
    int                check_result;
    FILE              *pInFile1 = NULL, *pInFile2 = NULL, *file_p = NULL;
    EGLint             streamState = 0;

    if (!data) {
        printf("%s: Bad parameter\n", __func__);
        goto done;
    }

    // 这里只取一次状态快照。查询成功说明读到了状态，接下来仍要确认有没有可取的新帧。
    if (!eglQueryStreamKHR(g_display, eglStream, EGL_STREAM_STATE_KHR, &streamState)) {
        printf("Cuda consumer, eglQueryStreamKHR EGL_STREAM_STATE_KHR failed\n");
    }
    if (streamState == EGL_STREAM_STATE_DISCONNECTED_KHR) {
        printf("CUDA Consumer: - EGL_STREAM_STATE_DISCONNECTED_KHR received\n");
    }

    // 原例只在 NEW_FRAME_AVAILABLE 时尝试获取。若跳过此分支，函数可能直接返回初始的 CUDA_SUCCESS。
    if (streamState == EGL_STREAM_STATE_NEW_FRAME_AVAILABLE_KHR) {
        // 从消费者连接取得资源，第三个参数未指定额外的 CUDA 流，16000 微秒是等新帧的超时参数。
        // 成功取得后应安排配对的 Release，包括后续文件打开或处理出错的路径。原例有些 goto done 会跳过它。
        cuStatus = cuEGLStreamConsumerAcquireFrame(&(data->cudaConn), &cudaResource, NULL, 16000);

        if (cuStatus == CUDA_SUCCESS) {
            CUdeviceptr    pDevPtr = 0;
            int            bufferSize;
            unsigned char *pCudaCopyMem     = NULL;
            unsigned int   copyWidthInBytes = 0, copyHeight = 0;

            // wb+ 每次截断旧文件，允许写入后 rewind 再读。四轮都用同一对输出名，最后磁盘上只留下两帧。
            file_p = fopen(fileName, "wb+");
            if (!file_p) {
                printf("WriteFrame: file open failed %s\n", fileName);
                cuStatus = CUDA_ERROR_UNKNOWN;
                goto done;
            }
            // 从句柄取出 CUeglFrame，末尾两个 0 指定立方体贴图的面索引和 mip 层级。平面编号是下面循环中的 i。
            // 这一步取得 GPU 访问入口，像素真正到达主机内存要等后面的 cuMemcpyDtoH 或 cuMemcpy3D。
            cuStatus = cuGraphicsResourceGetMappedEglFrame(&cudaEgl, cudaResource, 0, 0);
            if (cuStatus != CUDA_SUCCESS) {
                printf("Cuda get resource failed with %d\n", cuStatus);
                goto done;
            }
            // CPU 线程在此等当前消费者上下文中已提交的工作完成。作用域不包含另一个生产者上下文。
            cuStatus = cuCtxSynchronize();
            if (cuStatus != CUDA_SUCCESS) {
                printf("cuCtxSynchronize failed \n");
                goto done;
            }
            if (!(cudaEgl.planeCount >= 1 && cudaEgl.planeCount <= 3)) {
                printf("Plane count is invalid\nExiting\n");
                goto done;
            }

            // 先根据收到的 frameType 选择联合体成员，再根据平面数量和下标计算本次回读的尺寸。
            for (i = 0; i < cudaEgl.planeCount; i++) {
                // pPitch[i] 已经指向本平面起点。Y(101, 51) 对应本例首平面地址加 36821，第一张输入在这里为 80。
                if (cudaEgl.frameType == CU_EGL_FRAME_TYPE_PITCH) {
                    pDevPtr = (CUdeviceptr)cudaEgl.frame.pPitch[i];
                    // 单平面的测试是 ARGB。线性行距为 2880 字节，高度 480 行，一共读回 1382400 字节。
                    if (cudaEgl.planeCount == 1) {
                        bufferSize       = cudaEgl.pitch * cudaEgl.height;
                        copyWidthInBytes = cudaEgl.pitch;
                        copyHeight       = data->height;
                    }
                    // 保留的双平面分支可对照 NV12 的交织 UV 来读，宽度按字节计、高度减半。本例没有送双平面数据。
                    else if (i == 1 && cudaEgl.planeCount == 2) { // YUV 420
                                                                  // semi-planar
                        bufferSize       = cudaEgl.pitch * cudaEgl.height / 2;
                        copyWidthInBytes = cudaEgl.pitch;
                        copyHeight       = data->height / 2;
                    }
                    else {
                        bufferSize       = data->width * data->height;
                        copyWidthInBytes = data->width;
                        copyHeight       = data->height;
                        // 三平面时 i=0 保持 720×480。i=1、2 宽高各除以 2，总量除以 4，分别回读 86400 字节。
                        if (i > 0) {
                            bufferSize >>= 2;
                            copyWidthInBytes >>= 1;
                            copyHeight >>= 1;
                        }
                    }
                }
                else {
                    // 数组布局读的是 CUarray 句柄。下面按已知图像尺寸指定有效拷贝区域，不对句柄做地址加法。
                    cudaArr = cudaEgl.frame.pArray[i];
                    if (cudaEgl.planeCount == 1) {
                        // ARGB 使用 data->width 的 720 个像素算出每行 2880 字节。不能把原例收到的 width 再乘 4。
                        bufferSize       = data->width * data->height * 4;
                        copyWidthInBytes = data->width * 4;
                        copyHeight       = data->height;
                    }
                    else if (i == 1 && cudaEgl.planeCount == 2) { // YUV 420
                                                                  // semi-planar
                        bufferSize       = data->width * data->height / 2;
                        copyWidthInBytes = data->width;
                        copyHeight       = data->height / 2;
                    }
                    else {
                        bufferSize       = data->width * data->height;
                        copyWidthInBytes = data->width;
                        copyHeight       = data->height;
                        if (i > 0) {
                            bufferSize >>= 2;
                            copyWidthInBytes >>= 1;
                            copyHeight >>= 1;
                        }
                    }
                }
                // 首个平面在本测试中最大，分配一次主机缓冲区，后续平面依次复用。每次写完文件再覆盖它。
                if (i == 0) {
                    pCudaCopyMem = (unsigned char *)malloc(bufferSize);
                    if (pCudaCopyMem == NULL) {
                        printf("pCudaCopyMem malloc failed\n");
                        goto done;
                    }
                }
                memset(pCudaCopyMem, 0, bufferSize);
                // 上面拿入口看实际 frameType，此处选择拷贝接口却看预设配置。本测试约定两者匹配。
                if (data->pitchLinearOutput) {
                    // 线性路径把一个平面整体读回。若 ISP 输出带行尾对齐，应按实际 pitch 逐行取有效区域。
                    cuStatus = cuMemcpyDtoH(pCudaCopyMem, pDevPtr, bufferSize);
                    if (cuStatus != CUDA_SUCCESS) {
                        printf("cuda_consumer: pitch linear Memcpy failed, bufferSize =%d\n", bufferSize);
                        goto done;
                    }
                    // cuMemcpyDtoH 返回时这次同步回读已经完成。这里又等待整个当前上下文，范围更大。
                    cuStatus = cuCtxSynchronize();
                    if (cuStatus != CUDA_SUCCESS) {
                        printf("cuda_consumer: cuCtxSynchronize failed after memcpy \n");
                        goto done;
                    }
                }
                else {
                    // 和生产者的上传方向相反，源端是 CUDA array，目标端为 CPU 缓冲区。一次只拷一个平面。
                    CUDA_MEMCPY3D cpdesc;
                    memset(&cpdesc, 0, sizeof(cpdesc));
                    cpdesc.srcXInBytes = cpdesc.srcY = cpdesc.srcZ = cpdesc.srcLOD = 0;
                    cpdesc.srcMemoryType                                           = CU_MEMORYTYPE_ARRAY;
                    cpdesc.srcArray                                                = cudaArr;
                    cpdesc.dstXInBytes = cpdesc.dstY = cpdesc.dstZ = cpdesc.dstLOD = 0;
                    cpdesc.dstMemoryType                                           = CU_MEMORYTYPE_HOST;
                    cpdesc.dstHost                                                 = (void *)pCudaCopyMem;
                    cpdesc.WidthInBytes = copyWidthInBytes; // data->width * 4;
                    cpdesc.Height       = copyHeight;       // data->height;
                    cpdesc.Depth        = 1;

                    // 在 main 的第 3 轮 YUV 数组测试中，三次拷贝的宽度和高度分别为 720×480、360×240、360×240。
                    cuStatus = cuMemcpy3D(&cpdesc);
                    if (cuStatus != CUDA_SUCCESS) {
                        printf("Cuda consumer: cuMemCpy3D failed,  copyWidthInBytes=%d, "
                               "copyHight=%d\n",
                               copyWidthInBytes,
                               copyHeight);
                    }
                    cuStatus = cuCtxSynchronize();
                    if (cuStatus != CUDA_SUCCESS) {
                        printf("cuCtxSynchronize failed after memcpy \n");
                    }
                }
                if (cuStatus == CUDA_SUCCESS) {
                    // 文件位置随写入前进。三平面依次写入 345600、86400、86400 字节，还原成紧密排列的一帧。
                    if (fwrite(pCudaCopyMem, bufferSize, 1, file_p) != 1) {
                        printf("Cuda consumer: output file write failed\n");
                        cuStatus = CUDA_ERROR_UNKNOWN;
                        goto done;
                    }
                }
            }
            pInFile1 = fopen(data->fileName1, "rb");
            if (!pInFile1) {
                printf("Failed to open file :%s\n", data->fileName1);
                goto done;
            }
            pInFile2 = fopen(data->fileName2, "rb");
            if (!pInFile2) {
                printf("Failed to open file :%s\n", data->fileName2);
                goto done;
            }
            // 先把刚写完的输出倒回开头，和输入 1 比。若不匹配，再从开头和输入 2 比。任意一个相同就通过。
            // 因此这只能说明收到的字节与某一份参考相同。要查丢帧、重复或顺序，还得逐帧核对预期的文件。
            rewind(file_p);
            check_result = checkbuf(file_p, pInFile1);
            if (check_result == -1) {
                rewind(file_p);
                check_result = checkbuf(file_p, pInFile2);
                if (check_result == -1) {
                    // 这里仅打印失败，未将 check_result 传给 main。下方 Release 成功时 cuStatus 仍会是 CUDA_SUCCESS。
                    printf("Frame received does not match any valid image: FAILED\n");
                }
                else {
                    printf("Frame check Passed\n");
                }
            }
            else {
                printf("Frame check Passed\n");
            }
            // free 只释放自己的 CPU 暂存区。生产者分配的显存不归消费者销毁。
            if (pCudaCopyMem) {
                free(pCudaCopyMem);
                pCudaCopyMem = NULL;
            }
            // Release 结束本次访问，之后不再使用该资源的映射。生产者还要用 ReturnFrame 取回可复用的帧。
            // 实际工程中，若另一个 CUDA 执行流仍在读这一帧，应先建立完成依赖，再允许生产者覆盖该缓冲区。
            cuStatus = cuEGLStreamConsumerReleaseFrame(&data->cudaConn, cudaResource, NULL);
            if (cuStatus != CUDA_SUCCESS) {
                printf("cuEGLStreamConsumerReleaseFrame failed with cuStatus = %d\n", cuStatus);
                goto done;
            }
        }
        else {
            printf("cuda AcquireFrame FAILED with  cuStatus=%d\n", cuStatus);
            goto done;
        }
    }

done:
    if (file_p) {
        fclose(file_p);
        file_p = NULL;
    }
    if (pInFile1) {
        fclose(pInFile1);
        pInFile1 = NULL;
    }
    // 原例此处重复检查刚清空的 pInFile1，导致 pInFile2 没有被关闭。相关校验和清理见上游 PR #497。
    if (pInFile1) {
        fclose(pInFile2);
        pInFile2 = NULL;
    }
    return cuStatus;
}

// 每次比较一个字节。读到不同字节或任一文件结束就退出，内容相同且同时到达 EOF 时返回 1。
// 一份提前结束而另一份还有内容也会返回 -1。这个字节比较没有进行色彩转换或图像解码。
int checkbuf(FILE *fp1, FILE *fp2)
{
    int match = 0;
    int ch1, ch2;
    if (fp1 == NULL) {
        printf("Invalid file pointer for first file\n");
        return -1;
    }
    else if (fp2 == NULL) {
        printf("Invalid file pointer for second file\n");
        return -1;
    }
    else {
        ch1 = getc(fp1);
        ch2 = getc(fp2);
        while ((ch1 != EOF) && (ch2 != EOF) && (ch1 == ch2)) {
            ch1 = getc(fp1);
            ch2 = getc(fp2);
        }
        if (ch1 == ch2) {
            match = 1;
        }
        else if (ch1 != ch2) {
            match = -1;
        }
    }
    return match;
}

// 与生产者传入相同的设备编号，在消费者一侧新建上下文。这里不额外申请一份与生产者同样的显存。
CUresult cudaDeviceCreateConsumer(test_cuda_consumer_s *cudaConsumer, CUdevice device)
{
    CUresult status = CUDA_SUCCESS;
    if (CUDA_SUCCESS != (status = cuInit(0))) {
        printf("Failed to initialize CUDA\n");
        return status;
    }

    int  major = 0, minor = 0;
    char deviceName[256];
    checkCudaErrors(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
    checkCudaErrors(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
    checkCudaErrors(cuDeviceGetName(deviceName, 256, device));
    printf("CUDA Consumer on GPU Device %d: \"%s\" with compute capability "
           "%d.%d\n\n",
           device,
           deviceName,
           major,
           minor);

    CUctxCreateParams ctxCreateParams = {};
    if (CUDA_SUCCESS != (status = cuCtxCreate(&cudaConsumer->context, &ctxCreateParams, 0, device))) {
        printf("failed to create CUDA context\n");
        return status;
    }
    // 保存新上下文供 main 在连接、收帧时切入。Pop 不会销毁上下文。
    checkCudaErrors(cuCtxPopCurrent(&cudaConsumer->context));
    return status;
}

// 只保存本轮预期布局、输入尺寸和用于校验的参考路径，真正的图像从 EGLStream 取得。
void cuda_consumer_init(test_cuda_consumer_s *cudaConsumer, TestArgs *args)
{
    cudaConsumer->pitchLinearOutput = args->pitchLinearOutput;
    cudaConsumer->width             = args->inputWidth;
    cudaConsumer->height            = args->inputHeight;
    cudaConsumer->fileName1         = args->infile1;
    cudaConsumer->fileName2         = args->infile2;

    // j=0 和 j=1 分别写到下列两个名字。下一轮 i 变化时也沿用它们。
    cudaConsumer->outFile1 = const_cast<char *>("cuda_out1.yuv");
    cudaConsumer->outFile2 = const_cast<char *>("cuda_out2.yuv");
}

// Disconnect 断开消费者连接。ReleaseFrame 则是每次成功取得一帧之后结束对该帧的访问。
CUresult cuda_consumer_deinit(test_cuda_consumer_s *cudaConsumer)
{
    return cuEGLStreamConsumerDisconnect(&cudaConsumer->cudaConn);
}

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

#include "eglstrm_common.h"
#if defined(EXTENSION_LIST)
EXTENSION_LIST(EXTLST_EXTERN)
#endif
#include <cuda.h>

int  parseCmdLine(int argc, char *argv[], TestArgs *args);
void printUsage(void);
// 默认跑 10 轮，每轮用两份缓冲区，总计交接 20 帧。两个进程中的 NUMTRIALS 互相独立。
int  NUMTRIALS   = 10;
int  profileAPIs = 0;

bool verbose       = 0;
// 是否分卡和是否分进程是两个问题。默认就是两进程，isCrossDevice 初值为 0 表示共用一块卡。
bool isCrossDevice = 0;

// Parse the command line options. Returns FAILURE on a parse error, SUCCESS
// otherwise.
// main 的两个实例分别调用这里。只带 -v 时便于跟踪设备编号、socket 角色和导出的 fd。
int parseCmdLine(int argc, char *argv[], TestArgs *args)
{
    int i;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0) {
            printUsage();
            exit(0);
        }
        // -n 后是轮数。生产者与消费者必须使用相同轮数，否则一端可能还在等帧，另一端已经退出。
        else if (strcmp(argv[i], "-n") == 0) {
            ++i;
            if (sscanf(argv[i], "%d", &NUMTRIALS) != 1 || NUMTRIALS <= 0) {
                printf("Invalid trial count: %s should be > 0\n", argv[i]);
                return -1;
            }
        }
        else if (strcmp(argv[i], "-profile") == 0) {
            profileAPIs = 1;
        }
        else if (strcmp(argv[i], "-crossdev") == 0) {
            isCrossDevice = 1;
        }
        else if (strcmp(argv[i], "-width") == 0) {
            ++i;
            if (sscanf(argv[i], "%d", &WIDTH) != 1 || (WIDTH <= 0)) {
                printf("Width should be greater than 0\n");
                return -1;
            }
        }
        else if (strcmp(argv[i], "-height") == 0) {
            ++i;
            if (sscanf(argv[i], "%d", &HEIGHT) != 1 || (HEIGHT <= 0)) {
                printf("Width should be greater than 0\n");
                return -1;
            }
        }
        // 由 -proctype prod 切换为生产者，参数缺省的第一个进程保留消费者身份。
        else if (0 == strcmp(&argv[i][1], "proctype")) {
            ++i;
            if (!strcasecmp(argv[i], "prod")) {
                args->isProducer = 1;
            }
            else if (!strcasecmp(argv[i], "cons")) {
                args->isProducer = 0;
            }
            else {
                printf("%s: Bad Process Type: %s\n", __func__, argv[i]);
                return 1;
            }
        }
        else if (strcmp(argv[i], "-v") == 0) {
            verbose = 1;
        }
        // 生产者需要知道本次配对的路径。长度按 sockaddr_un.sun_path 的容量检查，还要给结尾的 0 留位置。
        else if (strcmp(argv[i], "-socket") == 0) {
            if (++i >= argc || argv[i][0] == '\0'
                || strlen(argv[i]) >= sizeof(sockaddr_un::sun_path)) {
                printf("Invalid producer socket path\n");
                return -1;
            }
            args->socketPath = argv[i];
        }
        else {
            printf("Unknown option: %s\n", argv[i]);
            return -1;
        }
    }

    if (args->isProducer && args->socketPath == NULL) {
        printf("Producer socket path is required\n");
        return -1;
    }

    // -crossdev 的目标是集显生产、独显消费。先查 CUDA 设备列表里是否存在集成 GPU。
    if (isCrossDevice) {
        int deviceCount = 0;

        CUresult error_id = cuInit(0);
        if (error_id != CUDA_SUCCESS) {
            printf("cuInit(0) returned %d\n", error_id);
            printf("Result = FAIL\n");
            exit(EXIT_FAILURE);
        }

        error_id = cuDeviceGetCount(&deviceCount);
        if (error_id != CUDA_SUCCESS) {
            printf("cuDeviceGetCount returned %d\n", (int)error_id);
            printf("Result = FAIL\n");
            exit(EXIT_FAILURE);
        }

        int      iGPUexists = 0;
        CUdevice dev;
        for (dev = 0; dev < deviceCount; ++dev) {
            int      integrated   = 0;
            // 这个属性只判定当前 CUDA 设备是否集成。EGLStreamInit 还会另行枚举 EGL 设备并决定使用哪个编号。
            CUresult error_result = cuDeviceGetAttribute(&integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, dev);

            if (error_result != CUDA_SUCCESS) {
                printf("cuDeviceGetAttribute returned error : %d\n", (int)error_result);
                exit(EXIT_FAILURE);
            }

            if (integrated) {
                iGPUexists = 1;
            }
        }

        // 只有 T400 时会走这里。虽然返回 EXIT_SUCCESS，日志写的是 Waiving，这次没有执行跨卡交接。
        if (!iGPUexists) {
            printf("No Integrated GPU found in the system.\n");
            printf("-crossdev option is only supported on systems with an Integrated "
                   "GPU and a Discrete GPU\n");
            printf("Waiving the execution\n");
            exit(EXIT_SUCCESS);
        }
    }

    // 先加载 EGL 扩展并检查能否找到兼容设备，真正创建或导入 EGLStream 在 eglstrm_common.cpp。
    if (!eglSetupExtensions(isCrossDevice)) {
        printf("SetupExtentions failed \n");
        exit(EXIT_FAILURE);
    }
#define MAX_EGL_DEVICES 4
    EGLDeviceEXT devices[MAX_EGL_DEVICES];
    EGLint       numDevices = 0;
    EGLBoolean   eglStatus  = eglQueryDevicesEXT(MAX_EGL_DEVICES, devices, &numDevices);
    if (eglStatus != EGL_TRUE) {
        printf("Error querying EGL devices\n");
        exit(EXIT_FAILURE);
    }

    if (numDevices == 0) {
        printf("No EGL devices found\n");
        eglStatus = EGL_FALSE;
        exit(2); // EXIT_WAIVED
    }

    int egl_device_id = 0;
    for (egl_device_id = 0; egl_device_id < numDevices; egl_device_id++) {
        EGLAttrib cuda_device;
        // EGL 枚举列表也可能包含其他厂商或软件设备，查询 EGL_CUDA_DEVICE_NV 成功才建立了 CUDA 对应关系。
        eglStatus = eglQueryDeviceAttribEXT(devices[egl_device_id], EGL_CUDA_DEVICE_NV, &cuda_device);
        if (eglStatus == EGL_TRUE) {
            break;
        }
    }

    if (egl_device_id >= numDevices) {
        printf("No CUDA Capable EGL Device found.. Waiving execution\n");
        exit(2); // EXIT_WAIVED
    }

    // EGL 设备总数足够只是初步条件，生产者实际还要找到第二个能查到 CUDA 编号的 EGL 设备。
    if (isCrossDevice) {
        if (numDevices == 1) {
            printf("Found only one EGL device, cannot setup cross GPU streams. "
                   "Waiving\n");
            eglStatus = EGL_FALSE;
            exit(2); // EXIT_WAIVED
        }
    }

    return 0;
}

// 从可执行文件所在目录运行。下方使用 ./EGLStream_CUDA_CrossGPU，并未依据 argv[0] 计算绝对路径。
void launchProducer(TestArgs *args)
{
    /* Cross-process creation of producer */
    char argsProducer[1024];
    char str[256];

    // 命令行只传角色、socket 路径和下方附加的选项。原例漏传了 -n、-width、-height。
    // 例如前台指定 -n 11，后台仍用默认 10 轮，消费者在第 11 轮等不到帧。独立修复见上游 PR #498。
    snprintf(argsProducer, sizeof(argsProducer),
             "./EGLStream_CUDA_CrossGPU -proctype prod -socket %s ", args->socketPath);

    if (isCrossDevice) {
        sprintf(str, "-crossdev ");
        strcat(argsProducer, str);
    }

    if (verbose) {
        sprintf(str, "-v ");
        strcat(argsProducer, str);
    }

    /*Make the process run in bg*/
    // 末尾的 & 让 shell 后台运行生产者。若等生产者退出再继续，双方会卡在等待对方建立连接的地方。
    strcat(argsProducer, "& ");

    printf("\n%s: Crossproc Producer command: %s \n", __func__, argsProducer);

    /*Create crossproc Producer*/
    // 进程启动不代表已经监听成功，因此消费者的 UnixSocketConnect 仍然会重试。
    system(argsProducer);

    /*Enable crossproc Consumer in the same process */
    // 当前进程继续走消费者路径。后台进程凭自己的命令行进入 main 的另一个分支。
    args->isProducer = 0;
}

void printUsage(void)
{
    printf("Usage:\n");
    printf("  -h           Print this help message\n");
    printf("  -n n         Exit after running n trials. Set to 10 by default\n");
    printf("  -profile     Profile time taken by ReleaseAPI. Not set by default\n");
    printf("  -crossdev    Run with producer on idgpu and consumer on dgpu\n");
    printf("  -dgpu        (same as -crossdev, deprecated)\n");
    printf("  -v           verbose output\n");
    printf("  -socket path Producer socket path, set by the consumer\n");
}

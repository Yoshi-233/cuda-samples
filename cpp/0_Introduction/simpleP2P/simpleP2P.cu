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
 * This sample demonstrates a combination of Peer-to-Peer (P2P) and
 * Unified Virtual Address Space (UVA) features new to SDK 4.0
 */

/*
 * 从 main 开始，先选一对设备并开启双向访问，再分两段看。
 *   拷贝测速    cudaMemcpy 在两块显存之间来回搬运整块缓冲区。
 *   计算校验    SimpleKernel 在本卡运行，直接读另一张卡的显存，乘 2 后写回本卡。
 *
 * 下面假设选中 GPU 0 和 GPU 1。用浏览器打开同目录的 simpleP2P.html，
 * 切换两次核函数调用，观察哪张卡发起访问、数据从哪里来、结果写到哪里。
 */

// includes, system
#include <stdio.h>
#include <stdlib.h>

// CUDA includes
#include <cuda_runtime.h>

// includes, project
#include <helper_cuda.h>
#include <helper_functions.h> // helper for shared that are common to CUDA Samples

__global__ void SimpleKernel(float *src, float *dst)
{
    // Just a dummy kernel, doing enough for us to verify that everything
    // worked
    // 两次启动都跟踪块 8 的线程 5。下标从 0 开始，idx = 8 × 512 + 5 = 4101。
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    /*
     * 哪张卡执行由主机启动前的 cudaSetDevice 决定，读写哪块显存由传进来的指针决定。
     *   第一次，GPU 1 执行，远端读 g0[4101] = 5， 本地写 g1[4101] = 10。
     *   第二次，GPU 0 执行，远端读 g1[4101] = 10，本地写 g0[4101] = 20。
     * 代码里是普通的指针下标访问。远端读仍要经硬件互连传输数据，实际路径取决于设备拓扑。
     */
    dst[idx]      = src[idx] * 2.0f;
}

// 检查当前程序的指针宽度。64 位程序的 void * 占 8 字节。
inline bool IsAppBuiltAs64() { return sizeof(void *) == 8; }

int main(int argc, char **argv)
{
    printf("[%s] - Starting...\n", argv[0]);

    // 本例使用统一虚拟地址空间（UVA），先检查程序是否按 64 位目标构建。
    if (!IsAppBuiltAs64()) {
        printf("%s is only supported with on 64-bit OSs and the application must be "
               "built as a 64-bit target.  Test is being waived.\n",
               argv[0]);
        exit(EXIT_WAIVED);
    }

    // Number of GPUs
    printf("Checking for multiple GPUs...\n");
    int gpu_n;
    checkCudaErrors(cudaGetDeviceCount(&gpu_n));
    printf("CUDA-capable device count: %i\n", gpu_n);

    // 至少需要两张可见的 GPU。EXIT_WAIVED 表示跳过测试，后面的带宽和结果都没有验证。
    if (gpu_n < 2) {
        printf("Two or more GPUs with Peer-to-Peer access capability are required for "
               "%s.\n",
               argv[0]);
        printf("Waiving test.\n");
        exit(EXIT_WAIVED);
    }

    // Query device properties
    // prop 按设备编号保存属性，后面用 name 打印设备名。gpuid 只存实际参与测试的两个编号。
    cudaDeviceProp prop[64];
    int            gpuid[2]; // we want to find the first two GPU's that can support P2P

    for (int i = 0; i < gpu_n; i++) {
        checkCudaErrors(cudaGetDeviceProperties(&prop[i], i));
    }
    // Check possibility for peer access
    printf("\nChecking GPU(s) for support of peer to peer memory access...\n");

    int can_access_peer;
    int p2pCapableGPUs[2]; // We take only 1 pair of P2P capable GPUs
    // 设备编号从 0 开始，先用 -1 表示还没有找到可用的组合。
    p2pCapableGPUs[0] = p2pCapableGPUs[1] = -1;

    // Show all the combinations of supported P2P GPUs
    // 遍历有方向的设备对，跳过自己。两张卡就分别检查 0 访问 1、1 访问 0。
    for (int i = 0; i < gpu_n; i++) {
        for (int j = 0; j < gpu_n; j++) {
            if (i == j) {
                continue;
            }
            // i 是运行核函数的卡，j 是目标显存所属的卡。返回值是 API 状态码，
            // can_access_peer 为 1 才表示支持 i 直接访问 j。这里只查询能力，还没有开通权限。
            checkCudaErrors(cudaDeviceCanAccessPeer(&can_access_peer, i, j));
            printf("> Peer access from %s (GPU%d) -> %s (GPU%d) : %s\n",
                   prop[i].name,
                   i,
                   prop[j].name,
                   j,
                   can_access_peer ? "Yes" : "No");
            /*
             * 只记下第一组查询成功的 (i, j)，后面仍会打印其他组合的能力。
             * 这里选中时只检查了 i 到 j。下方两次核函数会分别用到两个方向，
             * 若要保证这对卡满足要求，选卡时还应确认 j 到 i 也支持。
             */
            if (can_access_peer && p2pCapableGPUs[0] == -1) {
                p2pCapableGPUs[0] = i;
                p2pCapableGPUs[1] = j;
            }
        }
    }

    if (p2pCapableGPUs[0] == -1 || p2pCapableGPUs[1] == -1) {
        printf("Two or more GPUs with Peer-to-Peer access capability are required for "
               "%s.\n",
               argv[0]);
        printf("Peer to Peer access is not available amongst GPUs in the system, "
               "waiving test.\n");

        exit(EXIT_WAIVED);
    }

    // Use first pair of p2p capable GPUs detected.
    // gpuid[0]、gpuid[1] 是选中设备的实际编号。机器有多张卡时也可能选中 1 和 3 等组合。
    gpuid[0] = p2pCapableGPUs[0];
    gpuid[1] = p2pCapableGPUs[1];

    // Enable peer access
    printf("Enabling peer access between GPU%d and GPU%d...\n", gpuid[0], gpuid[1]);
    /*
     * cudaDeviceEnablePeerAccess(peerDevice, flags) 只开通一个方向。
     * 当前设备是访问方，peerDevice 是显存所属设备。第二个参数 flags 是保留位，必须传 0。
     * 这里先开权限，再申请显存。权限也覆盖对端后续用 cudaMalloc 申请的普通显存。
     */
    // GPU 0 可以访问 GPU 1 的显存。第二次启动时，GPU 0 要读 g1。
    checkCudaErrors(cudaSetDevice(gpuid[0]));
    checkCudaErrors(cudaDeviceEnablePeerAccess(gpuid[1], 0));
    // GPU 1 可以访问 GPU 0 的显存。第一次启动时，GPU 1 要读 g0。
    checkCudaErrors(cudaSetDevice(gpuid[1]));
    checkCudaErrors(cudaDeviceEnablePeerAccess(gpuid[0], 0));

    // Allocate buffers
    // 每个缓冲区有 16777216 个 float，占 67108864 字节，即 64 MiB。
    const size_t buf_size = 1024 * 1024 * 16 * sizeof(float);
    printf(
        "Allocating buffers (%iMB on GPU%d, GPU%d and CPU Host)...\n", int(buf_size / 1024 / 1024), gpuid[0], gpuid[1]);
    // cudaSetDevice 选择当前设备。g0 和 g1 分别指向两块独立的显存，开启 P2P 后归属仍然不变。
    checkCudaErrors(cudaSetDevice(gpuid[0]));
    float *g0;
    checkCudaErrors(cudaMalloc(&g0, buf_size));
    checkCudaErrors(cudaSetDevice(gpuid[1]));
    float *g1;
    checkCudaErrors(cudaMalloc(&g1, buf_size));
    // h0 指向 CPU 锁页内存，先作为输入，最后复用来接收结果。支持 UVA 的两张卡都可以使用它。
    float *h0;
    checkCudaErrors(cudaMallocHost(&h0, buf_size)); // Automatically portable with UVA

    // Create CUDA event handles
    printf("Creating event handles...\n");
    cudaEvent_t start_event, stop_event;
    float       time_memcpy;
    // 当前设备仍是 GPU 1。BlockingSync 让调用 cudaEventSynchronize 的 CPU 线程阻塞等待事件。
    int         eventflags = cudaEventBlockingSync;
    checkCudaErrors(cudaEventCreateWithFlags(&start_event, eventflags));
    checkCudaErrors(cudaEventCreateWithFlags(&stop_event, eventflags));

    // P2P memcopy() benchmark
    // 先只测整块拷贝带宽，缓冲区内容此时没有校验意义。两个事件只包围下面的 100 次拷贝。
    checkCudaErrors(cudaEventRecord(start_event, 0));

    for (int i = 0; i < 100; i++) {
        // With UVA we don't need to specify source and target devices, the
        // runtime figures this out by itself from the pointers
        // Ping-pong copy between GPUs
        /*
         * cudaMemcpy 的前两个参数依次是目标、源。UVA 下，cudaMemcpyDefault 允许
         * CUDA Runtime 根据指针判断内存归属和拷贝方向。这里不涉及托管内存的自动迁移。
         * 偶数轮 g0 → g1，奇数轮 g1 → g0，各 50 次，每次 64 MiB。
         */
        if (i % 2 == 0) {
            checkCudaErrors(cudaMemcpy(g1, g0, buf_size, cudaMemcpyDefault));
        }
        else {
            checkCudaErrors(cudaMemcpy(g0, g1, buf_size, cudaMemcpyDefault));
        }
    }

    checkCudaErrors(cudaEventRecord(stop_event, 0));
    checkCudaErrors(cudaEventSynchronize(stop_event));
    checkCudaErrors(cudaEventElapsedTime(&time_memcpy, start_event, stop_event));
    // 100 次共 6.25 GiB。time_memcpy 除以 1000 换成秒。打印标签写作 GB/s，
    // 下面实际除以了三次 1024，所以按 GiB/s 计算。这里没有计入后面的两次核函数执行。
    printf("cudaMemcpyPeer / cudaMemcpy between GPU%d and GPU%d: %.2fGB/s\n",
           gpuid[0],
           gpuid[1],
           (1.0f / (time_memcpy / 1000.0f)) * ((100.0f * buf_size)) / 1024.0f / 1024.0f / 1024.0f);

    // Prepare host buffer and copy to GPU 0
    printf("Preparing host buffer and memcpy to GPU%d...\n", gpuid[0]);

    // 从这里开始验证跨卡读写。输入循环取 0～4095，h0[4101] = float(4101 % 4096) = 5。
    for (int i = 0; i < buf_size / sizeof(float); i++) {
        h0[i] = float(i % 4096);
    }

    checkCudaErrors(cudaSetDevice(gpuid[0]));
    // 仍用 cudaMemcpyDefault，这次识别为 CPU → GPU 0。只有 g0 收到这份校验输入。
    checkCudaErrors(cudaMemcpy(g0, h0, buf_size, cudaMemcpyDefault));

    // Kernel launch configuration
    // 每块 512 个线程，16777216 / 512 = 32768 个块。正好每个元素一个线程，无多余线程越界。
    const dim3 threads(512, 1);
    const dim3 blocks((buf_size / sizeof(float)) / threads.x, 1);

    // Run kernel on GPU 1, reading input from the GPU 0 buffer, writing
    // output to the GPU 1 buffer
    printf("Run kernel on GPU%d, taking source data from GPU%d and writing to "
           "GPU%d...\n",
           gpuid[1],
           gpuid[0],
           gpuid[1]);
    /*
     * 第一次计算。当前设备决定核函数在 GPU 1 上运行。这里的参数顺序是 (src, dst)，
     * 与 cudaMemcpy(dst, src, ...) 的前两个参数正好相反。
     *   访问权限    GPU 1 → GPU 0，GPU 1 上的线程可以解引用 g0。
     *   读取的数据  GPU 0 → GPU 1，线程从 g0[4101] 取回 5，乘 2 后写入自己的 g1[4101]。
     * 从上传校验输入到这次启动，中间没有先把整个 g0 拷到 GPU 1 的步骤。
     */
    checkCudaErrors(cudaSetDevice(gpuid[1]));
    SimpleKernel<<<blocks, threads>>>(g0, g1);

    // CPU 等当前设备 GPU 1 完成写入 g1，才能让 GPU 0 读取它。仅切换设备不会建立这种依赖。
    checkCudaErrors(cudaDeviceSynchronize());

    // Run kernel on GPU 0, reading input from the GPU 1 buffer, writing
    // output to the GPU 0 buffer
    printf("Run kernel on GPU%d, taking source data from GPU%d and writing to "
           "GPU%d...\n",
           gpuid[0],
           gpuid[1],
           gpuid[0]);
    // 第二次计算。切回 GPU 0，交换源和目标。GPU 0 从 GPU 1 的 g1[4101] 读出 10，
    // 再乘 2，把 20 写回本地 g0[4101]，覆盖最初的 5。
    checkCudaErrors(cudaSetDevice(gpuid[0]));
    SimpleKernel<<<blocks, threads>>>(g1, g0);

    // 这次 CPU 等的是 GPU 0，确保下面拷回的是第二次核函数写完的结果。
    checkCudaErrors(cudaDeviceSynchronize());

    // Copy data back to host and verify
    printf("Copy data back to host from GPU%d and verify results...\n", gpuid[0]);
    // GPU 0 → CPU。h0 中的原始输入被覆盖了，校验时通过 i % 4096 重新生成期望值。
    checkCudaErrors(cudaMemcpy(h0, g0, buf_size, cudaMemcpyDefault));

    int error_count = 0;

    for (int i = 0; i < buf_size / sizeof(float); i++) {
        // Re-generate input data and apply 2x '* 2.0f' computation of both
        // kernel runs
        // 两次乘 2 后最大为 4095 × 4 = 16380。这些整数都能用 float 精确表示，可直接比较。
        if (h0[i] != float(i % 4096) * 2.0f * 2.0f) {
            printf("Verification error @ element %i: val = %f, ref = %f\n", i, h0[i], (float(i % 4096) * 2.0f * 2.0f));

            if (error_count++ > 10) {
                break;
            }
        }
    }

    // Disable peer access (also unregisters memory for non-UVA cases)
    printf("Disabling peer access...\n");
    // 按开启时的两个方向分别取消访问权限。显存仍由各自的设备持有，接下来再释放。
    checkCudaErrors(cudaSetDevice(gpuid[0]));
    checkCudaErrors(cudaDeviceDisablePeerAccess(gpuid[1]));
    checkCudaErrors(cudaSetDevice(gpuid[1]));
    checkCudaErrors(cudaDeviceDisablePeerAccess(gpuid[0]));

    // Cleanup and shutdown
    printf("Shutting down...\n");
    // 此时当前设备是创建事件的 GPU 1。销毁事件后，分别选回两张卡释放各自的显存。
    checkCudaErrors(cudaEventDestroy(start_event));
    checkCudaErrors(cudaEventDestroy(stop_event));
    checkCudaErrors(cudaSetDevice(gpuid[0]));
    checkCudaErrors(cudaFree(g0));
    checkCudaErrors(cudaSetDevice(gpuid[1]));
    checkCudaErrors(cudaFree(g1));
    // cudaMallocHost 对应 cudaFreeHost。
    checkCudaErrors(cudaFreeHost(h0));

    // 末尾这个循环只依次切换当前设备，没有再次启用 P2P 或搬运数据。
    for (int i = 0; i < gpu_n; i++) {
        checkCudaErrors(cudaSetDevice(i));
    }

    if (error_count != 0) {
        printf("Test failed!\n");
        exit(EXIT_FAILURE);
    }
    else {
        printf("Test passed\n");
        exit(EXIT_SUCCESS);
    }
}

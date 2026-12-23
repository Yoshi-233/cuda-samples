/* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
 * Demonstrates CUDA Graph construction via stream capture.
 *
 * Operations are issued to a stream between cudaStreamBeginCapture and
 * cudaStreamEndCapture. Instead of executing, they are recorded and the
 * runtime automatically builds this graph:
 *
 *   memcpy (H2D) -> reduce -> reduceFinal -> memcpy (D2H) -> host callback
 *
 * The workload is a two-pass reduction: an input float vector is reduced to
 * per-block partial sums (reduce), then to a single double result (reduceFinal).
 * The graph is instantiated once and launched GRAPH_LAUNCH_ITERATIONS times,
 * then cloned and launched again.
 */

// 先看本文件的 main 和 cudaGraphsUsingStreamCapture，再去 simpleCudaGraphs.cuh 跟踪数据。
// 同目录 simpleCudaGraphs.html 可切换六次启动。对照 simpleCudaGraphs_explicit.cu 看同一条链如何手动建立。
#include "simpleCudaGraphs.cuh"

#include <cuda_runtime.h>
#include <cstdio>

// 这是每个可执行图的启动次数。原图 3 次，克隆图再 3 次，合计打印 6 个结果。
#define GRAPH_LAUNCH_ITERATIONS 3

// H2D 拷入 → reduce → reduceFinal → D2H 回拷 → CPU 回调。这五步每次都相同，适合先建图再多次提交。
// 旧代码已有流和核函数调用时，可以先尝试流捕获。需要直接指定前驱列表时可用另一个示例的显式接口。
void cudaGraphsUsingStreamCapture(float  *inputVec_h,
                                  float  *inputVec_d,
                                  double *outputVec_d,
                                  double *result_d,
                                  size_t  inputSize,
                                  size_t  numOfBlocks)
{
    // stream1 用于记录，streamForGraph 用于启动。角色由传给哪个 API 决定，结束捕获后也能用原流启动图。
    cudaStream_t stream1, streamForGraph;
    // graph 描述节点和边。稍后实例化得到 graphExec，cudaGraphLaunch 接收的是后者。
    cudaGraph_t  graph;
    // CPU 栈上的一个 double。拷贝节点写这里，主机回调再读这里，函数返回之前必须等它们都用完。
    double       result_h = 0.0;

    cudaStreamCreate(&stream1);
    cudaStreamCreate(&streamForGraph);

    // Begin capture: operations issued to stream1 are recorded, not executed.
    // 开始捕获。下面向 stream1 提交的工作会写入图，暂时不拷贝数据、不计算，也不打印回调结果。
    // Global 限制捕获期间其他主机线程也可能发起的不安全操作。它不会自动把所有流的工作收进这张图。
    // 本例的五项操作都在同一条流里，CUDA 根据流内的先后关系建立四条完成依赖。
    cudaStreamBeginCapture(stream1, cudaStreamCaptureModeGlobal);

    // 节点 1。记录从 inputVec_h 到 inputVec_d 的地址和长度。cudaMemcpyDefault 根据指针判断方向。
    // 当前只确定每次要拷 16777216 个 float，即 64 MiB。真正的输入值由下面每轮 init_input 决定。
    cudaMemcpyAsync(inputVec_d, inputVec_h, sizeof(float) * inputSize, cudaMemcpyDefault, stream1);

    // 节点 2。等本轮输入拷完，512 块各用 512 个线程求一个部分和，写入 outputVec_d 的 512 个位置。
    // 启动配置的 0 表示额外动态共享内存为 0 字节。块内归约另用头文件中静态声明的 CUB 临时存储。
    reduce<<<numOfBlocks, THREADS_PER_BLOCK, 0, stream1>>>(inputVec_d, outputVec_d, inputSize, numOfBlocks);

    // 节点 3。全部 512 个部分和就绪后，启动 1 块 512 个线程，合并成 result_d[0] 这一个 double。
    reduceFinal<<<1, THREADS_PER_BLOCK, 0, stream1>>>(outputVec_d, result_d, numOfBlocks);
    // 节点 4。CPU 只取回最后 8 字节。两次求和之间的 4 KiB 部分和一直留在显存里。
    cudaMemcpyAsync(&result_h, result_d, sizeof(double), cudaMemcpyDefault, stream1);

    // 下面三句普通 C++ 代码在捕获期间就会执行一次。图只记录随后的回调任务，启动时不会重跑这几句赋值。
    callBackData_t hostFnData = {0};
    // data 指向 result_h，fn_name 标明打印来自哪个版本。回调拿到 &hostFnData，再间接读出 result_h。
    hostFnData.data           = &result_h;
    hostFnData.fn_name        = "cudaGraphsUsingStreamCapture";
    // 节点 5。登记 CPU 回调。每次图运行到这里，D2H 已经完成，CPU 可以打印本轮的总和。
    // hostFnData 和 result_h 都是局部变量，图保存的指针需要在每轮回调实际执行时仍然有效。
    cudaLaunchHostFunc(stream1, myHostNodeCallback, &hostFnData);

    // End capture: the runtime builds a graph from everything recorded above.
    // The resulting graph is structurally identical to the one built manually.
    // 结束录制，输出参数 &graph 接收图句柄。原来的 stream1 离开捕获状态，五个节点仍未执行。
    cudaStreamEndCapture(stream1, &graph);

    size_t numNodes = 0;
    // 第二个参数传 NULL 表示只取数量。numNodes 是 5。若要核对箭头，可以另用 cudaGraphGetEdges 查询。
    cudaGraphGetNodes(graph, NULL, &numNodes);
    printf("Graph node count: %zu\n", numNodes);

    // Instantiate the captured graph into an executable form.
    // 实例化时检查图并完成启动前的准备工作。此处还没有处理输入，临时副本在此查到回调次数仍为 0。
    cudaGraphExec_t graphExec;
    // 第一个参数接收可执行图，第二个参数提供已建好的图。最后三个参数未提供额外的诊断信息存储。
    // 这些 API 返回 cudaError_t。原例省略多数状态检查，实际排障要先确认捕获和实例化都成功。
    cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

    // Demonstrates cudaGraphClone — in practice, cloning is useful when multiple CPU
    // threads need to launch the same graph concurrently, each with its own independent graphExec.
    // 本例只为演示克隆。若仅想连续执行六次，复用上面的 graphExec 即可，无需重新捕获或克隆。
    cudaGraph_t     clonedGraph;
    cudaGraphExec_t clonedGraphExec;
    // 克隆得到另一张图，再单独实例化。图中的指针仍指向同一批输入、输出和回调数据，未另拷一份显存。
    // 真要并发处理不同帧，还要安排独立的输入输出和回调存储，或用依赖保护复用，避免两帧相互覆盖。
    cudaGraphClone(&clonedGraph, graph);
    cudaGraphInstantiate(&clonedGraphExec, clonedGraph, NULL, NULL, 0);

    // Refill the host input before each launch so the graph's H2D copy processes
    // new data every time — one instantiated graph reused for different data.
    // The per-iteration sync ensures that copy finishes before we overwrite the buffer.
    // 用 TensorFlow 1.x 的经验理解，两者都可先描述计算，再重复给数据运行。这里记录的是具体 CUDA 工作。
    // 图外的 CPU 循环负责准备每轮输入、提交和等待。这三个动作不会自动成为图内节点。
    for (int i = 0; i < GRAPH_LAUNCH_ITERATIONS; i++) {
        // 对照实验中，临时副本在同一地址先全填 1，首次总和为 16777216。再全填 2，第二次得到 33554432。
        // 本例生成伪随机数。CPU 每轮重新写 inputVec_h，地址相同而内容改变，拷贝长度不变。
        init_input(inputVec_h, inputSize);
        // 一次调用提交五项工作。若循环 1000 次，逐项提交需调用 5000 次，复用图需 1000 次图启动。
        // 这里只数提交任务的 API，不含一次性建图、填数和同步。不能据此推算 ioctl 次数或加速倍数。
        cudaGraphLaunch(graphExec, streamForGraph);
        // cudaGraphLaunch 返回时图可能还在运行。这里阻塞当前 CPU 线程，等执行流上本轮工作完成，包含回调。
        // 图内的边能保证先拷入再求和，但管不到下一轮 CPU 填数。若删掉同步，CPU 可能覆盖 H2D 尚未读完的输入。
        cudaStreamSynchronize(streamForGraph);
    }

    printf("\nCloned graph:\n");
    // 克隆图仍用 streamForGraph 并逐轮等待，因此这里与原图三次启动顺序执行，六次回调都读到了各自的结果。
    for (int i = 0; i < GRAPH_LAUNCH_ITERATIONS; i++) {
        init_input(inputVec_h, inputSize);
        // 第二组只更换可执行图句柄，拷贝端点和两个核函数都不变。每次仍有五个节点的工作量。
        cudaGraphLaunch(clonedGraphExec, streamForGraph);
        cudaStreamSynchronize(streamForGraph);
    }

    // 到这里最后一次回调已经返回。分别销毁两份可执行图、两张图和两条流，数据缓冲区由 main 释放。
    cudaGraphExecDestroy(graphExec);
    cudaGraphExecDestroy(clonedGraphExec);
    cudaGraphDestroy(graph);
    cudaGraphDestroy(clonedGraph);
    cudaStreamDestroy(stream1);
    cudaStreamDestroy(streamForGraph);
}

// 运行入口。可从这里看数据的归属，再顺着 cudaGraphsUsingStreamCapture 看图何时读取这些数据。
int main()
{
    // size 按元素计数。1 << 24 是 16777216，乘 sizeof(float) 后才是申请和拷贝使用的字节数。
    size_t size      = 1 << 24; // number of elements to reduce, 16M elements
    // 第一层的块数固定为 512，也决定中间数组长度。每块线程数由头文件里的 THREADS_PER_BLOCK 另行指定。
    size_t maxBlocks = 512;

    int devID = 0;
    cudaSetDevice(devID);

    // 查询计算能力和 SM 数供打印。T400 实测为 7.5、6 个 SM。512 个线程块由硬件调度到这些 SM 上。
    int major, minor, smCount;
    cudaDeviceGetAttribute(&major,   cudaDevAttrComputeCapabilityMajor, devID);
    cudaDeviceGetAttribute(&minor,   cudaDevAttrComputeCapabilityMinor, devID);
    cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount,    devID);
    printf("GPU Device %d: compute capability %d.%d, %d SMs\n\n", devID, major, minor, smCount);

    printf("Reducing %zu elements\n", size);
    printf("Threads per block   : %d\n", THREADS_PER_BLOCK);
    printf("Graph launch iterations: %d\n\n", GRAPH_LAUNCH_ITERATIONS);

    float  *inputVec_h = NULL, *inputVec_d = NULL;
    double *outputVec_d = NULL, *result_d = NULL;

    // inputVec_h 是 CPU 可写的锁页内存，每轮用作 H2D 源。对应的设备输入 inputVec_d 同样占 64 MiB。
    cudaMallocHost(&inputVec_h, sizeof(float) * size);
    cudaMalloc(&inputVec_d, sizeof(float) * size);
    // outputVec_d 保存 512 个 double，共 4096 字节。result_d 只容纳最终的 1 个 double，共 8 字节。
    cudaMalloc(&outputVec_d, sizeof(double) * maxBlocks);
    cudaMalloc(&result_d, sizeof(double));

    printf("=== Stream Capture ===\n");
    // 进入时已分配内存、尚未填入本轮数据。返回时原图和克隆图的三次启动都已结束。
    cudaGraphsUsingStreamCapture(inputVec_h, inputVec_d, outputVec_d, result_d, size, maxBlocks);

    // 三次 cudaMalloc 对应三次 cudaFree。主机锁页内存由 cudaMallocHost 分配，用 cudaFreeHost 释放。
    cudaFree(inputVec_d);
    cudaFree(outputVec_d);
    cudaFree(result_d);
    cudaFreeHost(inputVec_h);
    return EXIT_SUCCESS;
}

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
 * Demonstrates explicit CUDA Graph construction using the unified cudaGraphAddNode API.
 *
 * Nodes and edges are added one at a time to build this graph:
 *
 *   memcpy (H2D) -> reduce -> reduceFinal -> memcpy (D2H) -> host callback
 *
 * The workload is a two-pass reduction: an input float vector is reduced to
 * per-block partial sums (reduce), then to a single double result (reduceFinal).
 * The graph is instantiated once and launched GRAPH_LAUNCH_ITERATIONS times,
 * then cloned and launched again.
 */

// 建议先对照 simpleCudaGraphs_capture.cu，再看本文件的 cudaGraphsManual。两个程序共用头文件里的核函数。
// 同目录 simpleCudaGraphs.html 可以逐步查看 nodeDependencies 的内容、图里已有的边，以及省略 clear 的影响。
#include "simpleCudaGraphs.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

// 每个可执行图用三次。克隆只是演示结构复用，六次启动仍按顺序进行。
#define GRAPH_LAUNCH_ITERATIONS 3

// 手动建图的关键是把任务描述和直接前驱交给 CUDA。只有前驱都完成，依赖它们的节点才可以开始。
// 例如图像处理时，缩放和直方图统计都读原始图像，可以分别处理。若合并需要两路结果，就显式指定两个前驱。
void cudaGraphsManual(float  *inputVec_h,
                      float  *inputVec_d,
                      double *outputVec_d,
                      double *result_d,
                      size_t  inputSize,
                      size_t  numOfBlocks)
{
    // 直接向 graph 加节点省去了捕获用的 stream1。这里保留的 streamForGraph 用于提交整张图。
    cudaStream_t                 streamForGraph;
    cudaGraph_t                  graph;
    // CPU 端的临时列表。里面存即将添加的节点要等谁。push_back 和 clear 都只操作这个 vector。
    std::vector<cudaGraphNode_t> nodeDependencies;
    // 句柄用于引用图里创建的节点。后面复用这两个变量，只会改写它们保存的句柄，之前的节点仍在 graph 里。
    cudaGraphNode_t              memcpyNode, kernelNode;
    // D2H 的目标和回调读取的位置。主机栈上这个 double 要一直有效到最后一次回调结束。
    double                       result_h = 0.0;

    cudaStreamCreate(&streamForGraph);

    // cudaGraphAddNode is the unified node-creation API: one call for every node type,
    // driven by a cudaGraphNodeParams struct (a .type tag + a union of per-type params).
    // It replaces the previously used cudaGraphAddMemcpyNode/cudaGraphAddKernelNode calls. The struct
    // has reserved fields that must be zero, so it is re-zeroed with "= {}" before each node below.
    // type 指明当前填写 memcpy、kernel 还是 host。每次先用 {} 清零未使用的字段，避免带入上个节点的参数。
    cudaGraphNodeParams nodeParams   = {};
    // 这里用三维拷贝描述符表示一段连续内存。读代码时先看 srcPtr、dstPtr、extent 和 kind。
    cudaMemcpy3DParms   memcpyParams = {0};

    // 两侧都是线性地址，Array 为空，源和目标的起始偏移都是 (0,0,0)。
    memcpyParams.srcArray = NULL;
    memcpyParams.srcPos   = make_cudaPos(0, 0, 0);
    // 指针指向锁页主机输入。pitch 表示相邻行起点之间的字节数，这里设置为一行的 67108864 字节。
    memcpyParams.srcPtr   = make_cudaPitchedPtr(inputVec_h, sizeof(float) * inputSize, inputSize, 1);
    memcpyParams.dstArray = NULL;
    memcpyParams.dstPos   = make_cudaPos(0, 0, 0);
    // 目标是同样大小的设备输入缓冲区。make_cudaPitchedPtr 只填写布局信息，内存在 main 中已经申请。
    memcpyParams.dstPtr   = make_cudaPitchedPtr(inputVec_d, sizeof(float) * inputSize, inputSize, 1);
    // 两端都是指针时 extent 的宽度按字节计算。高和深都为 1，整次 H2D 因此搬运 64 MiB。
    memcpyParams.extent   = make_cudaExtent(sizeof(float) * inputSize, 1, 1);
    memcpyParams.kind     = cudaMemcpyHostToDevice;

    // Create an empty graph; nodes and edges will be added below.
    // 第二个参数为预留标志，传 0。成功时输出参数 &graph 得到空图，此时节点和边都是 0。
    cudaGraphCreate(&graph, 0);

    // Node 1: H2D memcpy — no dependencies (NULL, 0), so it can start immediately.
    // For a memcpy node the cudaMemcpy3DParms goes into nodeParams.memcpy.copyParams
    // (the .memcpy union member is a wrapper struct, so the copy descriptor nests one level deeper).
    // 节点 A。把上面准备的拷贝描述放入对应字段，方向为 CPU → GPU。添加节点时还没有读取输入。
    nodeParams                   = {};
    nodeParams.type              = cudaGraphNodeTypeMemcpy;
    nodeParams.memcpy.copyParams = memcpyParams;
    // 六个参数依次为输出句柄、所属图、前驱数组、每条边的属性、前驱数、节点描述。返回值是 CUDA 状态码。
    // 此处前驱数组为 NULL，前驱数为 0，A 是起点。第四个参数 NULL 表示使用默认完成依赖，下文也沿用它。
    cudaGraphAddNode(&memcpyNode, graph, NULL, /*dependencyData=*/NULL, 0, &nodeParams);

    // Make the next node wait for this memcpy to finish before starting.
    // 列表从 [] 变成 [A]。这里只为添加 B 做准备。调用下一次 cudaGraphAddNode 后，图里才会出现 A → B。
    nodeDependencies.push_back(memcpyNode);

    // 和 cuLaunchKernel 的参数数组类似，每一项提供一个主机实参变量的地址，顺序对应 reduce 的四个形参。
    // 例如 &inputVec_d 指向主机上保存设备地址的变量。CUDA 由此取出指针值，输入数据本身由 A 搬运。
    void *kernelArgs[4] = {(void *)&inputVec_d, (void *)&outputVec_d, &inputSize, &numOfBlocks};

    // Node 2: first reduction kernel — depends on the H2D memcpy completing.
    // Kernel params are set directly on the .kernel union member.
    // 节点 B。对照捕获版的 reduce<<<512, 512, 0, stream1>>>，前 3 项配置拆开写在下面，流在提交整图时指定。
    nodeParams                       = {};
    nodeParams.type                  = cudaGraphNodeTypeKernel;
    nodeParams.kernel.func           = (void *)reduce;
    // 第一层启动 512 块，每块 512 个线程。sharedMemBytes 为额外动态共享内存字节数，CUB 静态存储另计。
    nodeParams.kernel.gridDim        = dim3(numOfBlocks, 1, 1);
    nodeParams.kernel.blockDim       = dim3(THREADS_PER_BLOCK, 1, 1);
    nodeParams.kernel.sharedMemBytes = 0;
    // 用 kernelParams 逐个传参时 extra 留空。传入的 inputSize 为 16777216，numOfBlocks 为 512。
    nodeParams.kernel.kernelParams   = (void **)kernelArgs;
    nodeParams.kernel.extra          = NULL;
    // data() 指向保存 A 句柄的数组，size() 为 1。调用成功后 B 得等 A 完成，防止读取还在拷入的数据。
    // 实测把这里的前驱数改成 0 后，A、B 都成了起点。即使把图交给同一条流，也不会按添加顺序补回这条边。
    cudaGraphAddNode(
        &kernelNode, graph, nodeDependencies.data(), /*dependencyData=*/NULL, nodeDependencies.size(), &nodeParams);

    // Move dependency forward: the next node waits for this kernel.
    // 先看图，再看列表。图里已保存 A → B，两节点一条边。下面把列表从 [A] 清成 []，那条边仍在图里。
    // 留意只跳过这一次 clear 的情况。push_back 后会得到 [A,B]，下个节点 C 就同时直接等待 A、B。
    // 此时已有 A → B → C，又多了 A → C。先后关系不变，多出一条冗余边。所有箭头都向后，没有成环。
    nodeDependencies.clear();
    // 正常路径列表变为 [B]，只需指定 C 的直接前驱。B 已经等过 A，C 通过 B 也会等到 A 完成。
    nodeDependencies.push_back(kernelNode);

    // 节点 C 的输入改成了 outputVec_d。第三个参数传上一层产生的 512 个部分和的数量。
    void *kernelArgs2[3] = {(void *)&outputVec_d, (void *)&result_d, &numOfBlocks};

    // Node 3: final reduction kernel — depends on Node 2.
    nodeParams                       = {};
    nodeParams.type                  = cudaGraphNodeTypeKernel;
    // 第二次归约只用一个块。块内 1 号线程读 outputVec_d[1]，最终 0 号线程把总和写进 result_d[0]。
    nodeParams.kernel.func           = (void *)reduceFinal;
    nodeParams.kernel.gridDim        = dim3(1, 1, 1);
    nodeParams.kernel.blockDim       = dim3(THREADS_PER_BLOCK, 1, 1);
    nodeParams.kernel.sharedMemBytes = 0;
    nodeParams.kernel.kernelParams   = kernelArgs2;
    nodeParams.kernel.extra          = NULL;
    // 再次使用 &kernelNode 接收的是 C 的句柄。列表里早已按值保存 B 的句柄，因而仍能正确建立 B → C。
    cudaGraphAddNode(
        &kernelNode, graph, nodeDependencies.data(), /*dependencyData=*/NULL, nodeDependencies.size(), &nodeParams);
    // 把列表从 [B] 换成 [C]。下一个拷贝只需等总和产生，A、B 都已通过 C 间接包含在依赖关系里。
    nodeDependencies.clear();
    nodeDependencies.push_back(kernelNode);

    // 从这里开始描述反向拷贝。可以复用 CPU 参数结构，第一条 H2D 节点的方向、地址和长度已经保存在图里。
    memset(&memcpyParams, 0, sizeof(memcpyParams));

    memcpyParams.srcArray = NULL;
    memcpyParams.srcPos   = make_cudaPos(0, 0, 0);
    // 这次从 GPU 的 result_d 读取。CPU 端地址 &result_h 与稍后传给回调的 data 指向同一个 double。
    memcpyParams.srcPtr   = make_cudaPitchedPtr(result_d, sizeof(double), 1, 1);
    memcpyParams.dstArray = NULL;
    memcpyParams.dstPos   = make_cudaPos(0, 0, 0);
    memcpyParams.dstPtr   = make_cudaPitchedPtr(&result_h, sizeof(double), 1, 1);
    // 对比第一次的 64 MiB，D2H 只回传最终的 8 字节。512 个部分和仍留在设备端。
    memcpyParams.extent   = make_cudaExtent(sizeof(double), 1, 1);
    memcpyParams.kind     = cudaMemcpyDeviceToHost;

    // Node 4: D2H memcpy — copies the scalar result back to the host.
    // Again the copy descriptor nests in nodeParams.memcpy.copyParams.
    // 节点 D。把 D2H 描述交给通用的 cudaGraphAddNode。前驱为 C，保证 result_d[0] 先写完再拷回。
    nodeParams                   = {};
    nodeParams.type              = cudaGraphNodeTypeMemcpy;
    nodeParams.memcpy.copyParams = memcpyParams;
    // 下面 memcpyNode 接收 D 的句柄。尽管这里重用了变量，最初的 A 节点和 A → B 依赖都保留。
    cudaGraphAddNode(&memcpyNode, graph, nodeDependencies.data(), /*dependencyData=*/NULL, nodeDependencies.size(), &nodeParams);
    // 第三次 clear 后压入 D，回调只需等 D。若三次 clear 全部跳过，五个节点的直接前驱数依次是 0、1、2、3、4。
    // 累加得到 10 条边，原链只有 4 条。多出的 6 条都是已能间接保证的顺序，节点数和求和次数仍然相同。
    nodeDependencies.clear();
    nodeDependencies.push_back(memcpyNode);

    // 节点 E。CPU 回调通过 hostFnData.data 取得 result_h，打印本轮结果后将其清零。实现见 simpleCudaGraphs.cuh。
    cudaGraphNode_t hostNode;
    callBackData_t  hostFnData;
    hostFnData.data    = &result_h;
    hostFnData.fn_name = "cudaGraphsManual";

    // Node 5: host callback — runs on the CPU after the D2H copy completes.
    // The .host member is cudaHostNodeParamsV2 (fn + userData, plus a syncMode field
    // left at 0 by the zero-init above).
    // 记录要调用的 CPU 函数及其参数指针。hostFnData 是局部变量，后面必须保证回调结束后再离开本函数。
    nodeParams               = {};
    nodeParams.type          = cudaGraphNodeTypeHost;
    nodeParams.host.fn       = myHostNodeCallback;
    nodeParams.host.userData = &hostFnData;
    // E 等 D 拷回完成。正常建图到此得到 A → B → C → D → E，和流捕获版一致。
    // 若合并需要两个独立分支的结果，可以让 data() 指向两个不同的前驱句柄，size() 为 2，两者完成才能合并。
    cudaGraphAddNode(&hostNode, graph, nodeDependencies.data(), /*dependencyData=*/NULL, nodeDependencies.size(), &nodeParams);

    size_t numNodes = 0;
    // 第二个参数传 NULL 时只查节点数量。无论是 3、4 还是 10 条边，节点都是 5 个，查依赖要用 cudaGraphGetEdges。
    cudaGraphGetNodes(graph, NULL, &numNodes);
    printf("Graph node count: %zu\n", numNodes);

    // Instantiate: compile the graph into an executable form (one-time cost).
    // This is where CUDA optimizes the schedule; repeated launches reuse this.
    cudaGraphExec_t graphExec;
    // 实例化用 graph 中的节点和依赖准备可执行图。此处仍未启动，&graphExec 接收后面反复提交的对象。
    cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

    // Demonstrates cudaGraphClone — in practice, cloning is useful when multiple CPU
    // threads need to launch the same graph concurrently, each with its own independent graphExec.
    cudaGraph_t     clonedGraph;
    cudaGraphExec_t clonedGraphExec;
    // 复制图结构并单独实例化。两个实例仍指向同一批输入、输出和回调数据，若并发使用需另行安排数据隔离。
    cudaGraphClone(&clonedGraph, graph);
    cudaGraphInstantiate(&clonedGraphExec, clonedGraph, NULL, NULL, 0);

    // Refill the host input before each launch so the graph's H2D copy processes
    // new data every time — one instantiated graph reused for different data.
    // The per-iteration sync ensures that copy finishes before we overwrite the buffer.
    // 从这里起和捕获版相同。每轮 CPU 先在同一地址填新值，H2D 节点运行时才读取这批数据。
    for (int i = 0; i < GRAPH_LAUNCH_ITERATIONS; i++) {
        init_input(inputVec_h, inputSize);
        // 一次提交整张图，执行流上有五个节点的工作。少了每轮逐个提交的开销，两个归约核函数仍分别执行。
        cudaGraphLaunch(graphExec, streamForGraph);
        // 等待 streamForGraph 上这轮的工作及回调结束。CPU 才能安全复用上一轮 H2D 仍可能正在读取的输入。
        cudaStreamSynchronize(streamForGraph);
    }

    printf("\nCloned graph:\n");
    // 后三轮换成 clonedGraphExec，使用相同的执行流。打印在 Cloned graph 之后的正是这三轮的结果。
    for (int i = 0; i < GRAPH_LAUNCH_ITERATIONS; i++) {
        init_input(inputVec_h, inputSize);
        cudaGraphLaunch(clonedGraphExec, streamForGraph);
        cudaStreamSynchronize(streamForGraph);
    }

    // 所有回调都已结束。销毁执行实例、图和流，vector 离开函数时自行析构，main 继续释放输入输出内存。
    cudaGraphExecDestroy(graphExec);
    cudaGraphExecDestroy(clonedGraphExec);
    cudaGraphDestroy(graph);
    cudaGraphDestroy(clonedGraph);
    cudaStreamDestroy(streamForGraph);
}

// 两个程序的输入规模和核函数相同。从这里进入 cudaGraphsManual 时，重点对照建图方式。
int main()
{
    // size 是 float 元素数。maxBlocks 同时给出第一层网格大小、中间 double 数组的长度和第二层的输入个数。
    size_t size      = 1 << 24; // number of elements to reduce, 16M elements
    size_t maxBlocks = 512;

    int devID = 0;
    cudaSetDevice(devID);

    // 打印算力与 SM 数。图节点的依赖是任务级的顺序，具体线程块在哪个 SM 上执行由硬件调度。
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

    // CPU 锁页输入和 GPU 输入各 64 MiB。GPU 中间结果为 512 个 double，共 4 KiB。最终标量只占 8 字节。
    cudaMallocHost(&inputVec_h, sizeof(float) * size);
    cudaMalloc(&inputVec_d, sizeof(float) * size);
    cudaMalloc(&outputVec_d, sizeof(double) * maxBlocks);
    cudaMalloc(&result_d, sizeof(double));

    printf("=== Explicit Graph Construction ===\n");
    // 这些指针在建图前一次分配，供两组各三次启动复用。运行阶段不会重新建图或重新分配输入。
    cudaGraphsManual(inputVec_h, inputVec_d, outputVec_d, result_d, size, maxBlocks);

    // 释放三个设备缓冲区和一块主机锁页内存，分别与上面的 cudaMalloc 和 cudaMallocHost 配对。
    cudaFree(inputVec_d);
    cudaFree(outputVec_d);
    cudaFree(result_d);
    cudaFreeHost(inputVec_h);
    return EXIT_SUCCESS;
}
